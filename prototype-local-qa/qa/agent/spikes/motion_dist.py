"""세션 기록에서 걷는 구간과 안 걷는 구간의 화면 변화 분포를 낸다(카드 perception.motion_roi.low·ok, stat 고르기).

    python -m agent.spikes.motion_dist <세션 폴더> --game gta5 [--card 카드.json] [--stride 1] [--out 결과.json]

- 세션 폴더의 frames/(기록기가 10 Hz로 저장한 JPEG)에서 이웃한 두 장마다 다시 계산한다:
  motion(32x18 화면 전체, 지금 판정과 같은 값), self_motion_mean·self_motion_median(64x36, 카드의 motion_roi 가림).
  실행 때의 stat과 상관없이 mean과 median을 함께 내므로 둘 중 무엇을 쓸지 고를 수 있다.
- 구간 표지는 timeline.jsonl에서 읽는다.
  walking  이동 키(카드 controls의 forward·back·left·right)가 눌려 있고 최근 TURN_MS 안에 시점 이동이 없다
  still    게임플레이이고 이동 키가 STILL_AFTER_MS 넘게 떼어져 있고 시점 이동도 없다
  turning  최근 TURN_MS 안에 시점 이동(마우스 move)이 있었다
  other    게임플레이가 아니거나(메뉴·로딩 등) 위에 들지 않는다
  눌림은 input_sent(OS 입력)의 down/up으로 안다. 사람이 플레이한 --dry-input 기록에는 input_sent가 없어 모두
  unlabelled로 묶인다(전체 분포만 쓸 수 있다).
- 결과: 무리·신호마다 표본 수와 분위수(p5..p95), 카드 low 미만 비율, ok 초과 비율, walking과 still을 가장 잘
  가르는 문턱(균형 정확도)을 낸다. JPEG 압축 때문에 실행 중의 값보다 조금 크게 나올 수 있다.
- 읽기만 한다. --out을 주면 그 파일 하나만 쓴다.
"""
from __future__ import annotations

import argparse
import bisect
import json
import re
import sys
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np

TURN_MS = 400.0
"""시점 이동 뒤 이만큼은 화면이 제자리에서도 변한다(감시기의 look_grace_ms와 같다)."""
STILL_AFTER_MS = 600.0
"""이동 키를 뗀 뒤 이만큼 지나야 still로 본다(감시기의 active_recently 유예와 같다)."""
MAX_GAP_MS = 250.0
"""두 프레임 사이가 이보다 길면 그 쌍은 버린다(빠진 프레임). 지각은 약 100 ms 간격의 이웃 프레임을 비교한다."""
QUANTILES = (5, 10, 25, 50, 75, 90, 95)
SIGNALS = ('motion', 'self_motion_mean', 'self_motion_median', 'self_motion_logged')
GROUPS = ('walking', 'still', 'turning', 'other', 'unlabelled')
_FRAME_RE = re.compile(r'^(\d{19})_(\d+)\.jpg$')


# ---------------------------------------------------------------- 순수 함수(시험 대상)

def key_intervals(events: Iterable[dict], keys: Iterable[str]) -> dict[str, list[tuple[int, int]]]:
    """input_sent의 down/up으로 키별 눌린 구간 [(t0, t1)]. 끝까지 안 떼어진 키는 마지막 사건 시각에서 닫는다.
    시각은 proc_ns(입력 프로세스 시계)가 있으면 그것, 없으면 t_ns."""
    keys = set(keys)
    down: dict[str, int] = {}
    out: dict[str, list[tuple[int, int]]] = {k: [] for k in keys}
    last = 0
    for ev in events:
        t = int(ev.get('t_ns') or 0)
        last = max(last, t)
        if ev.get('kind') != 'input_sent':
            continue
        data = ev.get('data') or {}
        key = data.get('key')
        if key not in keys:
            continue
        t = int(data.get('proc_ns') or t)
        if data.get('down') is True:
            down.setdefault(key, t)
        elif data.get('down') is False and key in down:
            out[key].append((down.pop(key), t))
    for key, t0 in down.items():
        out[key].append((t0, max(last, t0)))
    return out


def look_times(events: Iterable[dict]) -> list[int]:
    """시점 이동(input_sent에서 key가 없고 dx·dy가 0이 아닌 것)의 시각. 정렬된 목록."""
    out = []
    for ev in events:
        if ev.get('kind') != 'input_sent':
            continue
        data = ev.get('data') or {}
        if data.get('key') is None and (data.get('dx') or data.get('dy')):
            out.append(int(data.get('proc_ns') or ev.get('t_ns') or 0))
    return sorted(out)


def class_timeline(events: Iterable[dict]) -> list[tuple[int, str]]:
    """belief_change로 [(t, 부류)]. 정렬된 목록."""
    out = []
    for ev in events:
        if ev.get('kind') == 'belief_change':
            data = ev.get('data') or {}
            out.append((int(ev.get('t_ns') or 0), str(data.get('state_class') or 'unknown')))
    return sorted(out)


def class_at(timeline: list[tuple[int, str]], t: int) -> Optional[str]:
    """t 시점의 믿음 부류. 첫 믿음 전이면 None."""
    i = bisect.bisect_right([x[0] for x in timeline], t) - 1
    return timeline[i][1] if i >= 0 else None


def label_at(t: int, held: dict[str, list[tuple[int, int]]], looks: list[int], classes: list[tuple[int, str]],
             have_input: bool) -> str:
    """t 시점의 무리 이름(GROUPS 중 하나)."""
    if not have_input:
        return 'unlabelled'
    cls = class_at(classes, t) if classes else 'gameplay'
    if cls != 'gameplay':
        return 'other'
    i = bisect.bisect_right(looks, t) - 1
    if i >= 0 and (t - looks[i]) / 1e6 < TURN_MS:
        return 'turning'
    still_ns = int(STILL_AFTER_MS * 1e6)
    pressed = recent = False
    for spans in held.values():
        for t0, t1 in spans:
            if t0 <= t <= t1:
                pressed = True
            elif t1 < t <= t1 + still_ns:
                recent = True
    if pressed:
        return 'walking'
    return 'other' if recent else 'still'


def summarize(values: list[float], low: float, ok: float) -> dict:
    """표본 수, 분위수, low 미만·ok 초과 비율. 표본이 없으면 n만."""
    if not values:
        return {'n': 0}
    a = np.asarray(values, dtype=np.float64)
    q = np.percentile(a, QUANTILES)
    return {'n': int(a.size), **{f'p{p}': round(float(v), 6) for p, v in zip(QUANTILES, q)},
            'below_low': round(float((a < low).mean()), 4), 'above_ok': round(float((a > ok).mean()), 4)}


def best_split(walking: list[float], still: list[float]) -> Optional[dict]:
    """walking은 문턱 이상, still은 문턱 미만으로 가를 때 균형 정확도가 가장 높은 문턱. 한쪽이 비면 None."""
    if not walking or not still:
        return None
    w = np.sort(np.asarray(walking, dtype=np.float64))
    s = np.sort(np.asarray(still, dtype=np.float64))
    best = None
    for thr in np.unique(np.concatenate([w, s])):
        tpr = 1.0 - np.searchsorted(w, thr, side='left') / w.size     # walking >= thr
        tnr = np.searchsorted(s, thr, side='left') / s.size            # still < thr
        score = (tpr + tnr) / 2
        if best is None or score > best['balanced_accuracy']:
            best = {'threshold': round(float(thr), 6), 'balanced_accuracy': round(float(score), 4),
                    'walking_at_or_above': round(float(tpr), 4), 'still_below': round(float(tnr), 4)}
    return best


def report(samples: list[dict], low: float, ok: float) -> dict:
    """samples: [{'group', 'motion', 'self_motion_mean', ...}] → 무리·신호별 요약과 가르는 문턱."""
    out: dict[str, Any] = {'low': low, 'ok': ok, 'groups': {}, 'split': {}}
    for g in GROUPS:
        rows = [s for s in samples if s['group'] == g]
        if not rows:
            continue
        out['groups'][g] = {sig: summarize([r[sig] for r in rows if r.get(sig) is not None], low, ok)
                            for sig in SIGNALS}
    for sig in SIGNALS:
        out['split'][sig] = best_split([s[sig] for s in samples if s['group'] == 'walking' and s.get(sig) is not None],
                                       [s[sig] for s in samples if s['group'] == 'still' and s.get(sig) is not None])
    return out


# ---------------------------------------------------------------- 읽기와 계산

def _frames(folder: Path) -> list[tuple[int, Path]]:
    found = []
    for p in folder.glob('*.jpg'):
        m = _FRAME_RE.match(p.name)
        if m:
            found.append((int(m.group(1)), p))
    return sorted(found)


def _logged_self_motion(events: list[dict]) -> tuple[list[int], list[float]]:
    """실행 중 observation 표본(2 Hz)의 self_motion. (시각, 값) 정렬 목록."""
    pts = []
    for ev in events:
        if ev.get('kind') == 'observation':
            v = ((ev.get('data') or {}).get('signals') or {}).get('self_motion')
            if isinstance(v, (int, float)):
                pts.append((int(ev.get('t_ns') or 0), float(v)))
    pts.sort()
    return [p[0] for p in pts], [p[1] for p in pts]


def collect(session: Path, card, stride: int = 1) -> tuple[list[dict], dict]:
    """세션 폴더에서 표본을 만든다. (표본 목록, 메타)."""
    from PIL import Image

    from agent.perception import signals as sg
    from agent.runtime.monitors import _move_keys
    from agent.timeline.store import read_events

    tl = session / 'timeline.jsonl'
    events = read_events(str(tl)) if tl.exists() else []
    keys = _move_keys(card)
    held = key_intervals(events, keys)
    looks = look_times(events)
    classes = class_timeline(events)
    have_input = any(ev.get('kind') == 'input_sent' for ev in events)
    log_t, log_v = _logged_self_motion(events)

    roi = card.motion_roi() or {'include': [0.0, 0.0, 1.0, 1.0], 'exclude': []}
    mask = sg.cell_mask((sg.SELF_MOTION_SIZE[1], sg.SELF_MOTION_SIZE[0]), roi['include'], roi['exclude'])
    frames = _frames(session / 'frames')
    samples: list[dict] = []
    skipped = 0

    def thumbs(path: Path):
        try:
            with Image.open(path) as im:
                img = np.asarray(im.convert('RGB'))
        except OSError:
            return None
        return sg.thumbnail(img), sg.thumbnail(img, sg.SELF_MOTION_SIZE)

    # stride를 줘도 비교는 늘 이웃한 두 장(약 100 ms)이다. 실행 중 지각과 같은 간격이어야 문턱에 쓸 수 있다
    cache: dict[int, Any] = {}
    for i in range(1, len(frames), max(1, stride)):
        (t0, p0), (t, p1) = frames[i - 1], frames[i]
        if (t - t0) / 1e6 > MAX_GAP_MS:
            continue
        prev = cache.pop(i - 1, None) or thumbs(p0)
        cur = thumbs(p1)
        if stride == 1:
            cache[i] = cur
        if prev is None or cur is None:
            skipped += 1
            continue
        j = bisect.bisect_right(log_t, t) - 1
        logged = log_v[j] if j >= 0 and (t - log_t[j]) / 1e6 <= 600 else None
        samples.append({
            't_ns': t, 'group': label_at(t, held, looks, classes, have_input),
            'motion': sg.motion(prev[0], cur[0]),
            'self_motion_mean': sg.masked_motion(prev[1], cur[1], mask, 'mean'),
            'self_motion_median': sg.masked_motion(prev[1], cur[1], mask, 'median'),
            'self_motion_logged': logged,
        })
    meta = {'session': str(session), 'frames': len(frames), 'pairs': len(samples), 'unreadable': skipped,
            'move_keys': keys, 'input_events': have_input, 'roi': roi, 'stride': stride,
            'mask_cells': int(mask.sum())}
    return samples, meta


def _text(rep: dict, meta: dict) -> str:
    lines = [f"세션 {meta['session']}  프레임 {meta['frames']}  쌍 {meta['pairs']}  이동 키 {meta['move_keys']}"
             f"  입력 기록 {'있음' if meta['input_events'] else '없음(unlabelled)'}  마스크 칸 {meta['mask_cells']}",
             f"카드 문턱 low {rep['low']}  ok {rep['ok']}   (JPEG 기준이라 실행 값보다 조금 클 수 있다)", '']
    head = f"{'무리':<10} {'신호':<20} {'n':>6} " + ' '.join(f'{"p" + str(p):>8}' for p in QUANTILES) \
        + f" {'<low':>6} {'>ok':>6}"
    lines.append(head)
    for g, sigs in rep['groups'].items():
        for sig, s in sigs.items():
            if not s.get('n'):
                continue
            qs = ' '.join(f"{s[f'p{p}']:>8.4f}" for p in QUANTILES)
            lines.append(f"{g:<10} {sig:<20} {s['n']:>6} {qs} {s['below_low']:>6.2f} {s['above_ok']:>6.2f}")
    lines.append('')
    for sig, sp in rep['split'].items():
        if sp:
            lines.append(f"가르는 문턱 {sig:<20} {sp['threshold']:.4f}  균형 정확도 {sp['balanced_accuracy']:.3f}"
                         f"  (walking ≥ {sp['walking_at_or_above']:.2f}, still < {sp['still_below']:.2f})")
    if not any(rep['split'].values()):
        lines.append('walking·still 표본이 둘 다 있어야 가르는 문턱을 낸다(에이전트가 입력한 기록에서 돌릴 것)')
    return '\n'.join(lines)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog='motion_dist', description=__doc__.split('\n')[0])
    ap.add_argument('session', help='세션 폴더(frames/, timeline.jsonl)')
    ap.add_argument('--game', help='qa/games/<game>/gamecard.json의 게임 이름')
    ap.add_argument('--card', help='카드 파일 경로(--game 대신)')
    ap.add_argument('--stride', type=int, default=1,
                    help='이웃한 쌍을 이만큼 건너뛰며 쓴다(빠르게 볼 때). 비교 간격은 늘 이웃한 두 장이다')
    ap.add_argument('--out', help='결과 JSON을 쓸 파일')
    args = ap.parse_args(argv)
    from agent.world.gamecard import GameCard
    if not args.card and not args.game:
        ap.error('--game이나 --card가 필요하다')
    path = Path(args.card) if args.card else Path(__file__).resolve().parents[2] / 'games' / args.game / 'gamecard.json'
    card = GameCard.load(path)
    roi = card.motion_roi() or {'low': 0.01, 'ok': 0.03}
    samples, meta = collect(Path(args.session), card, args.stride)
    rep = report(samples, roi['low'], roi['ok'])
    print(_text(rep, meta))
    if args.out:
        Path(args.out).write_text(json.dumps({'meta': meta, **rep}, ensure_ascii=False, indent=2), encoding='utf-8')
    return 0 if samples else 1


if __name__ == '__main__':
    sys.exit(main())
