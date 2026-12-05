"""L3 라벨 도구: 사람 메모로 기록 프레임에 상태 라벨을 붙이고, kNN 자료를 만들고, 보류 라벨로 정확도를 잰다.

prototype-local-qa/qa 에서 (..\\.venv\\Scripts\\python -m agent.spikes.l3_labels ...):

  import  --game gta5 --session <세션 폴더> --memo <메모.tsv> [--wall] [--split both|train|holdout]
          [--hz 2] [--holdout 0.3] [--gap 3.0] [--trim 1.0]
          메모의 구간마다 프레임을 hz로 골라 artifacts/labels/<game>/{train,holdout}/<상태>/로 복사한다.
          split both: 구간 앞쪽은 학습, 뒤 holdout 비율은 보류, 그 사이 gap초는 버린다(이웃 프레임이 거의 같다).
          split train/holdout: 그 세션 전체를 학습 또는 보류로(두 번째 수집 세션을 통째로 보류로 쓰는 것이 더 정직하다).
          구간 양 끝 trim초는 버린다(메모 시각의 오차). 같은 세션을 다시 import하면 그 세션의 옛 사본을 먼저 지운다.
          메모 사본을 qa/games/<game>/labels/<세션 이름>.tsv에 남긴다(커밋 대상, 다시 만들 근거).
  build   --game gta5
          학습 폴더로 ThumbnailKnn을 만들어 qa/games/<game>/knn.npz에 저장한다.
  eval    --game gta5 [--knn <npz 또는 폴더>]
          런타임과 같은 체인(카드 규칙 → kNN, min_confidence는 카드 값 또는 0.6)으로 보류 프레임을 분류한다.
          kNN은 --knn, 카드 perception.knn.path, knn.npz 순으로 찾는다.
          통과: 정확도 >= 0.95 이고 금지 상태 프레임을 gameplay 부류로 본 경우 0 (92 §5 L3 완료 기준).
  crop    --game gta5 --frame <프레임.jpg> --rect x0 y0 x1 y1 --name <이름>
          템플릿을 qa/games/<game>/templates/<이름>.png로 자르고 detect 규칙 조각을 출력한다.
          보류 폴더의 프레임은 거부한다(보류에서 자른 템플릿은 그 프레임에 자기 자신과 맞아 정확도를 부풀린다).

메모 형식(TSV, # 줄은 주석): 시작<TAB>끝<TAB>상태[<TAB>메모]. 상태는 카드의 상태 이름이어야 한다. 구간은 겹치면 안 된다.
  기본: 시각은 세션 시작(timeline의 session_start)부터의 'mm:ss' 또는 초.
  --wall: 시각은 PC 시계의 'HH:MM:SS'(사람이 작업 표시줄 시계를 보고 적는다). session_start의 started_utc로 바꾼다.
  세션 범위 밖이거나 고른 프레임이 0장인 구간이 있으면 오류다(시각 기준이 틀렸을 가능성이 크다).

라벨 프레임 원본은 artifacts 아래(저장소에 넣지 않음)에 두고, 저장소에는 knn.npz, 메모, 템플릿만 넣는다.
import·build·eval은 이미지 일괄 처리라 AP 측정 창 밖에서, 논리 CPU 16–31에 묶은 셸에서 한 번에 하나만 돌린다(12-11까지).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

PASS_ACCURACY = 0.95
DEFAULT_MIN_CONFIDENCE = 0.6
DEFAULT_K = 3
MOTION_KEYS = ('motion_lt', 'motion_gt')


@dataclass(frozen=True)
class Segment:
    start_s: float
    end_s: float
    state: str
    note: str = ''


# ---------------------------------------------------------------- 순수 함수

def parse_time(text: str) -> float:
    """'mm:ss', 'h:mm:ss', '12.5' → 초."""
    parts = text.strip().split(':')
    if not parts or any(p.strip() == '' for p in parts) or len(parts) > 3:
        raise ValueError(f'시각 형식이 아님: {text!r}')
    total = 0.0
    for p in parts:
        total = total * 60 + float(p)
    if total < 0:
        raise ValueError(f'음수 시각: {text!r}')
    return total


def wall_offset(start_local: datetime) -> float:
    """세션 시작의 PC 시계 시각을 그날 0시부터의 초로."""
    return start_local.hour * 3600 + start_local.minute * 60 + start_local.second + start_local.microsecond / 1e6


def to_session_seconds(wall_s: float, start_wall_s: float) -> float:
    """PC 시계(그날 0시부터 초)를 세션 시작부터의 초로. 자정을 넘긴 메모는 하루를 더한다."""
    d = wall_s - start_wall_s
    return d + 86400 if d < -3600 else d


def parse_memo(text: str, states: Optional[set] = None, start_wall_s: Optional[float] = None) -> list[Segment]:
    """메모 TSV를 구간 목록으로. start_wall_s를 주면 시각을 PC 시계로 읽어 세션 초로 바꾼다.
    형식 오류·모르는 상태·끝 <= 시작·겹치는 구간이면 줄 번호와 함께 ValueError."""
    out, problems = [], []
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        cols = line.split('\t')
        if len(cols) < 3:
            problems.append(f'{n}행: 시작, 끝, 상태가 탭으로 나뉘어야 함')
            continue
        try:
            a, b = parse_time(cols[0]), parse_time(cols[1])
        except ValueError as exc:
            problems.append(f'{n}행: {exc}')
            continue
        if start_wall_s is not None:
            a, b = to_session_seconds(a, start_wall_s), to_session_seconds(b, start_wall_s)
        state = cols[2].strip()
        if b <= a:
            problems.append(f'{n}행: 끝이 시작보다 늦어야 함')
        elif states is not None and state not in states:
            problems.append(f'{n}행: 카드에 없는 상태 {state!r}')
        else:
            out.append((n, Segment(a, b, state, cols[3].strip() if len(cols) > 3 else '')))
    ordered = sorted(out, key=lambda x: x[1].start_s)
    for (n1, s1), (n2, s2) in zip(ordered, ordered[1:]):
        if s2.start_s < s1.end_s:
            problems.append(f'{n1}행과 {n2}행의 구간이 겹침')
    if problems:
        raise ValueError('; '.join(problems))
    return [s for _, s in out]


def pick_frames(frames: list[tuple[int, Path]], t0_ns: int, seg: Segment, hz: float, holdout: float,
                trim_s: float, gap_s: float = 0.0, split: str = 'both') -> tuple[list[Path], list[Path]]:
    """구간 안 프레임을 hz 간격으로 골라 (학습, 보류)로 나눈다. frames는 (t_ns, 경로), 시각순.
    split both면 앞쪽 학습, 뒤 holdout 비율 보류, 그 사이 gap_s초는 버린다. train/holdout이면 전부 그쪽."""
    a = seg.start_s + trim_s
    b = seg.end_s - trim_s
    if b <= a:
        return [], []
    hold_from = a + (b - a) * (1.0 - holdout)
    train_until = hold_from - gap_s
    step = 1.0 / hz
    train, hold = [], []
    next_t = a
    for t_ns, path in frames:
        t = (t_ns - t0_ns) / 1e9
        if t < next_t or t >= b:
            continue
        if split == 'train':
            train.append(path)
        elif split == 'holdout':
            hold.append(path)
        elif t < train_until:
            train.append(path)
        elif t >= hold_from:
            hold.append(path)
        else:
            continue                              # 학습과 보류 사이 간격
        next_t = t + step
    return train, hold


def score(pairs: list[tuple[str, str]], state_class: dict) -> dict:
    """(정답, 예측) 목록으로 정확도·상태별 재현율·혼동·금지→게임플레이 수를 계산한다."""
    total = len(pairs)
    right = sum(1 for t, p in pairs if t == p)
    confusion: dict = defaultdict(Counter)
    for t, p in pairs:
        confusion[t][p] += 1
    per_state = {s: {'n': sum(c.values()), 'recall': round(c[s] / sum(c.values()), 4)} for s, c in confusion.items()}
    forbidden_as_gameplay = sum(1 for t, p in pairs
                                if state_class.get(t) == 'forbidden' and state_class.get(p) == 'gameplay')
    accuracy = right / total if total else 0.0
    ok = total > 0 and accuracy >= PASS_ACCURACY and forbidden_as_gameplay == 0
    return {'n': total, 'accuracy': round(accuracy, 4), 'per_state': per_state,
            'confusion': {t: dict(c) for t, c in confusion.items()},
            'forbidden_as_gameplay': forbidden_as_gameplay, 'pass': ok}


def template_rule(name: str, rect: list[float], frame_width: int, gt: float = 0.8, pad: float = 0.03) -> dict:
    """자른 템플릿의 detect 규칙 조각. 찾는 영역은 자른 영역보다 pad만큼 넓힌다(창 위치 흔들림)."""
    x0, y0, x1, y1 = rect
    area = [max(0.0, x0 - pad), max(0.0, y0 - pad), min(1.0, x1 + pad), min(1.0, y1 + pad)]
    return {'template': {'path': f'templates/{name}.png', 'rect': [round(v, 4) for v in area],
                         'gt': gt, 'ref_width': int(frame_width)}}


def motion_rule_states(states: dict) -> list[str]:
    """motion 조건을 쓰는 상태. eval은 한 장씩 보므로 motion 신호가 없어 그 규칙이 거짓이 된다."""
    return [name for name, st in states.items()
            if any(k in rule for rule in st.get('detect') or [] for k in MOTION_KEYS)]


# ---------------------------------------------------------------- 경로·입출력

def paths(game: str) -> dict:
    from agent.runtime.session import PROTOTYPE_DIR, QA_DIR
    root = PROTOTYPE_DIR / 'artifacts' / 'labels' / game
    card_dir = QA_DIR / 'games' / game
    return {'root': root, 'train': root / 'train', 'holdout': root / 'holdout', 'card_dir': card_dir,
            'card': card_dir / 'gamecard.json', 'npz': card_dir / 'knn.npz', 'memos': card_dir / 'labels',
            'templates': card_dir / 'templates'}


def load_card_data(game: str) -> dict:
    from agent.perception.registry import flatten      # 아래 코드는 평평한 perception 자리를 읽는다
    return flatten(json.loads(paths(game)['card'].read_text(encoding='utf-8')))[0]


def session_frames(session: Path) -> tuple[dict, list[tuple[int, Path]]]:
    """(session_start 사건, [(t_ns, 프레임 경로)] 시각순)."""
    from agent.harness.recorder import _parse
    from agent.timeline.store import read_events
    events = read_events(str(session / 'timeline.jsonl'))
    starts = [e for e in events if e.get('kind') == 'session_start']
    if not starts:
        raise ValueError(f'{session}: timeline에 session_start가 없음')
    frames = []
    for p in (session / 'frames').glob('*.jpg'):
        parsed = _parse(p)
        if parsed is not None:
            frames.append((parsed[0], p))
    frames.sort()
    return starts[0], frames


def start_wall_seconds(start_event: dict) -> float:
    """session_start의 started_utc(ISO, 시간대 포함)를 이 PC의 지역 시각으로 바꿔 그날 0시부터의 초로."""
    text = (start_event.get('data') or {}).get('started_utc')
    if not text:
        raise ValueError('session_start에 started_utc가 없어 --wall을 쓸 수 없음')
    return wall_offset(datetime.fromisoformat(text).astimezone())


def clear_session_copies(p: dict, session_name: str) -> int:
    """같은 세션의 옛 사본을 학습·보류 양쪽에서 지운다(다시 import할 때 겹침·옛 라벨이 남지 않게)."""
    n = 0
    for split in ('train', 'holdout'):
        if not p[split].exists():
            continue
        for f in p[split].glob(f'*/{session_name}_*'):
            f.unlink()
            n += 1
    return n


def cmd_import(args) -> int:
    p = paths(args.game)
    data = load_card_data(args.game)
    session = Path(args.session)
    memo_text = Path(args.memo).read_text(encoding='utf-8')
    start, frames = session_frames(session)
    t0 = start['t_ns']
    segments = parse_memo(memo_text, set(data['states']), start_wall_seconds(start) if args.wall else None)
    if not frames:
        raise ValueError(f'{session}: 프레임이 없음')
    last_s = (frames[-1][0] - t0) / 1e9
    picked = []
    problems = []
    for seg in segments:
        train, hold = pick_frames(frames, t0, seg, args.hz, args.holdout, args.trim, args.gap, args.split)
        if seg.start_s < 0 or seg.end_s > last_s + 1:
            problems.append(f'{seg.state} {seg.start_s:.0f}-{seg.end_s:.0f}초: 세션 범위(0-{last_s:.0f}초) 밖')
        elif not train and not hold:
            problems.append(f'{seg.state} {seg.start_s:.0f}-{seg.end_s:.0f}초: 고른 프레임 0장(구간이 trim보다 짧다)')
        picked.append((seg, train, hold))
    if problems:
        raise ValueError('메모 시각 기준을 확인한다(--wall 여부): ' + '; '.join(problems))
    removed = clear_session_copies(p, session.name)
    counts: Counter = Counter()
    for seg, train, hold in picked:
        for split, chosen in (('train', train), ('holdout', hold)):
            dest = p[split] / seg.state
            dest.mkdir(parents=True, exist_ok=True)
            for src in chosen:
                shutil.copy2(src, dest / f'{session.name}_{src.name}')
            counts[(split, seg.state)] += len(chosen)
    p['memos'].mkdir(parents=True, exist_ok=True)
    (p['memos'] / f'{session.name}.tsv').write_text(memo_text, encoding='utf-8')
    if removed:
        print(f'이 세션의 옛 사본 {removed}장을 지웠다')
    for (split, state), n in sorted(counts.items()):
        print(f'{split:8s} {state:20s} {n}')
    if args.split == 'both':
        empty = sorted({s.state for s in segments} - {st for (sp, st), n in counts.items() if sp == 'holdout' and n})
        if empty:
            print(f'보류 프레임이 없는 상태: {empty} (구간이 짧다. --holdout이나 메모를 고친다)')
    return 0


def cmd_build(args) -> int:
    from agent.perception.classifier import ThumbnailKnn
    p = paths(args.game)
    data = load_card_data(args.game)
    k = ((data.get('perception') or {}).get('knn') or {}).get('k', DEFAULT_K)
    knn = ThumbnailKnn(k=k)
    n = knn.fit_dir(p['train'])
    bad = [lab for lab in knn.labels() if lab not in data['states']]
    if n == 0 or bad:
        print(f'만들지 않음: 프레임 {n}장, 카드에 없는 라벨 {bad}')
        return 1
    knn.save(p['npz'])
    print(f"{p['npz']}: {n}장, 라벨 {knn.labels()}, k={k}")
    return 0


def make_classifier(data: dict, card_dir: Path, knn_path: Path):
    """런타임 체인과 같은 구성: 카드 규칙(신뢰 0.9) → kNN. 규칙이 기본 상태(0.5)만 주면 kNN이 답한다.
    kNN 신뢰도가 0.5 이하이면 체인은 규칙의 기본 상태(gameplay)를 돌려준다. 확신 없는 금지 화면도 그렇게 된다."""
    from agent.perception import classifier as C
    spec = (data.get('perception') or {}).get('knn') or {}
    if knn_path.is_dir():
        knn = C.ThumbnailKnn(k=spec.get('k', DEFAULT_K))
        knn.fit_dir(knn_path)
    else:
        knn = C.ThumbnailKnn.load(knn_path)
        if 'k' in spec:
            knn.k = int(spec['k'])
    rules = C.RuleClassifier(data['states'], base_dir=card_dir)         # 템플릿 경로는 카드 폴더 기준(런타임과 같다)
    return C.ChainClassifier([rules, knn], min_confidence=spec.get('min_confidence', DEFAULT_MIN_CONFIDENCE),
                             rules_only=spec.get('rules_only') or ())


def frame_signals(image, extra=()) -> dict:
    """규칙이 쓰는 한 장짜리 신호. motion·self_motion은 앞 프레임이 필요해 넣지 않는다.
    extra는 런타임 지각이 더하는 한 장짜리 신호 함수들(route_signals: 미니맵 경로의 route_visible 등)이다."""
    from agent.perception import signals as sg
    out = {'dark': sg.darkness(sg.thumbnail(image)), 'letterbox': sg.letterbox(image)}
    for fn in extra:
        out.update(fn(image))
    return out


def route_signals(data: dict, card_dir: Path) -> tuple:
    """카드에 perception.minimap_route가 있으면 런타임과 같은 route_visible·route_bearing 함수 하나, 없으면 빈 튜플."""
    from agent.perception import minimap_route
    from agent.world.gamecard import GameCard
    if (data.get('perception') or {}).get('minimap_route') is None:
        return ()
    return (minimap_route.make_signals(GameCard.from_dict(data, card_dir).minimap_route()),)


def resolve_knn(args, p: dict, data: dict) -> Path:
    if args.knn:
        return Path(args.knn)
    card_path = ((data.get('perception') or {}).get('knn') or {}).get('path')
    if card_path:
        q = Path(card_path)
        return q if q.is_absolute() else p['card_dir'] / q
    return p['npz']


def cmd_eval(args) -> int:
    import numpy as np
    from PIL import Image
    p = paths(args.game)
    data = load_card_data(args.game)
    knn_path = resolve_knn(args, p, data)
    clf = make_classifier(data, p['card_dir'], knn_path)
    extra = route_signals(data, p['card_dir'])
    moving = motion_rule_states(data['states'])
    if moving:
        print(f'주의: motion 규칙을 쓰는 상태 {moving}는 eval에서 그 규칙이 거짓이다(런타임과 다를 수 있다)')
    classes = {name: st['class'] for name, st in data['states'].items()}
    pairs, misses = [], []
    for state_dir in sorted(d for d in p['holdout'].iterdir() if d.is_dir()):
        for f in sorted(state_dir.iterdir()):
            if f.suffix.lower() not in ('.jpg', '.jpeg', '.png'):
                continue
            with Image.open(f) as im:
                image = np.asarray(im.convert('RGB'))
            pred, conf = clf.predict(image, frame_signals(image, extra))
            pairs.append((state_dir.name, pred))
            if pred != state_dir.name:
                misses.append({'frame': str(f), 'truth': state_dir.name, 'pred': pred, 'conf': round(conf, 3)})
    result = score(pairs, classes)
    result.update({'game': args.game, 'knn': str(knn_path), 'motion_rule_states': moving, 'misses': misses[:200]})
    out = p['root'] / f"eval-{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: result[k] for k in ('n', 'accuracy', 'forbidden_as_gameplay', 'pass', 'per_state')},
                     ensure_ascii=False, indent=2))
    print(f'틀린 프레임 {len(misses)}장. 자세히: {out}')
    return 0 if result['pass'] else 1


def cmd_crop(args) -> int:
    from PIL import Image
    p = paths(args.game)
    frame = Path(args.frame).resolve()
    if p['holdout'].exists() and frame.is_relative_to(p['holdout'].resolve()):
        print('보류 프레임에서는 템플릿을 자르지 않는다(학습 폴더나 세션 frames의 학습 구간 프레임을 쓴다)')
        return 2
    rect = [float(v) for v in args.rect]
    if not (len(rect) == 4 and all(0 <= v <= 1 for v in rect) and rect[0] < rect[2] and rect[1] < rect[3]):
        print('rect는 0..1 비율의 x0 y0 x1 y1 (x0<x1, y0<y1)')
        return 2
    with Image.open(frame) as im:
        w, h = im.size
        box = (round(rect[0] * w), round(rect[1] * h), round(rect[2] * w), round(rect[3] * h))
        crop = im.convert('RGB').crop(box)
    p['templates'].mkdir(parents=True, exist_ok=True)
    dest = p['templates'] / f'{args.name}.png'
    crop.save(dest)
    print(f'{dest} ({crop.size[0]}x{crop.size[1]}, 원본 {w}x{h})')
    print(json.dumps(template_rule(args.name, rect, w, args.gt), ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog='agent.spikes.l3_labels', description='L3 라벨·kNN·정확도 도구')
    sub = ap.add_subparsers(dest='cmd', required=True)
    i = sub.add_parser('import')
    i.add_argument('--game', required=True)
    i.add_argument('--session', required=True)
    i.add_argument('--memo', required=True)
    i.add_argument('--wall', action='store_true', help='메모 시각이 PC 시계(HH:MM:SS)')
    i.add_argument('--split', choices=['both', 'train', 'holdout'], default='both')
    i.add_argument('--hz', type=float, default=2.0)
    i.add_argument('--holdout', type=float, default=0.3)
    i.add_argument('--gap', type=float, default=3.0, help='학습과 보류 사이에 버리는 초')
    i.add_argument('--trim', type=float, default=1.0)
    b = sub.add_parser('build')
    b.add_argument('--game', required=True)
    e = sub.add_parser('eval')
    e.add_argument('--game', required=True)
    e.add_argument('--knn')
    c = sub.add_parser('crop')
    c.add_argument('--game', required=True)
    c.add_argument('--frame', required=True)
    c.add_argument('--rect', nargs=4, required=True)
    c.add_argument('--name', required=True)
    c.add_argument('--gt', type=float, default=0.8)
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return {'import': cmd_import, 'build': cmd_build, 'eval': cmd_eval, 'crop': cmd_crop}[args.cmd](args)


if __name__ == '__main__':
    sys.exit(main())
