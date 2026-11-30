"""장소 인식 채점 도구. 녹화 프레임과 정답 로그로 '지금 화면이 전에 본 그곳인가'를 서술자별로 잰다.

60초 블록을 번갈아 기억(짝수)과 질문(홀수)으로 쓴다. 질문 앞뒤 20초의 기억 프레임은 후보에서 뺀다.
가장 가까운 기억 프레임이 같은 방인지, 몇 m 떨어져 있는지를 정답 로그로 채점한다.
방법은 11-21 임시 스크립트(spikes/place_check_1121.py, 46_맵_학습_설계.md §3)와 같다.
서술자는 채택 전이라 이 파일 안에만 둔다.

방식마다 기존 키(same_room, within_3m, median_m, n)에 더해 아래를 낸다.
- within_5m: 가장 가까운 기억이 실제로 5 m 이내인 질문의 비율.
- accept: "서술자 거리가 τ 이하일 때만 같은 곳으로 수락"의 곡선 요약. 질문을 서술자 거리 오름차순으로 놓고
  앞에서 k개를 수락했을 때 정밀도(수락한 것 중 실제 5 m(p90_3m은 3 m) 이내 비율)가 기준(0.90/0.95) 이상인
  가장 큰 k를 찾아 {rate: k/전체 질문 수, threshold: 그 k번째의 서술자 거리(소수 넷째 자리), precision}으로 적는다.
  rate의 분모는 방식별 n이 아니라 후보가 없는 질문까지 센 전체 질문 수다(ceiling의 n과 같다. pooled는 녹화의 합).
  k는 20 이상만 본다(질문이 20개 미만이면 rate 0.0). 서술자 거리가 같은 질문은 한꺼번에 수락한다.
  만족하는 k가 없으면 rate 0.0, threshold·precision None.
녹화 결과 최상위의 ceiling은 서술자와 무관한 천장이다. 질문마다 고를 수 있는 기억(자기 녹화의 기억 중 질문 앞뒤
20초 밖)에 실제 3 m(5 m) 이내 장면이 하나라도 있는 질문의 비율이고, within_3m_yaw22는 방향 차 ±22.5도 이내 기억으로
좁혔을 때의 비율이다. 분모는 후보가 없는 질문까지 센 질문 수 n이다.

인코더 서술자: `encoders=('dinov2_vits14', 'dinov2_vitb14')`를 주면 프레임(HUD 띠를 자르고 224x224로 줄인 RGB,
ImageNet 정규화, fp16)을 인코딩해 이름마다 `<이름>:cls`(CLS 토큰)와 `<이름>:mean`(패치 토큰 평균)을 만든다.
둘 다 L2 정규화하고 거리는 제곱 L2다. 방식은 기존 8개 뒤에 인코더마다 cls/mean 각각 방향 제한 없음과 +-22.5도로 붙는다.
`extra_compass=True`면 'color histogram, compass +-22.5'를 기존 8개 뒤, 인코더 방식 앞에 넣는다.
torch/timm은 인코더를 요청했을 때만 늦게 불러온다. CUDA나 torch/timm이 없으면 ValueError.
시험에서는 `encoder_factory(name)`로 인코더를 갈아 끼운다. 인코더는 (N,224,224,3) uint8 RGB를 받아
{'cls': (N,D), 'mean': (N,D)}를 돌려주는 함수다(정규화는 이 파일이 한다).

`score_many(runs, ...)`는 [(session_dir, truth_path), ...]를 채점해 {'sessions': [...], 'pooled': {...}}를 낸다.
pooled는 녹화마다의 질문별 기록(질문은 자기 녹화의 기억하고만 비교)을 이어 붙여 다시 계산한다. 인코더는 한 번만 올린다.

실행: qa 폴더에서 `python -m agent.eval.place_eval <session_dir> <truth.jsonl> [--step 3] [--out path]
  [--more <session_dir>:<truth.jsonl>]... [--encoders dinov2_vits14,dinov2_vitb14] [--extra-compass]`
--more가 하나라도 있으면 score_many 모양(sessions, pooled)으로, 없으면 한 녹화 결과로 출력한다.
"""
import argparse
import bisect
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from agent.eval import oracle_arena
from agent.harness.recorder import list_frames

DESCRIPTORS = ('ahash', 'gray', 'color', 'hist')
_HUD_FRAC = 0.14                       # 위쪽 HUD 띠
_BLOCK_NS = 60_000_000_000             # 기억/질문 블록 길이
_EXCLUDE_NS = 20_000_000_000           # 질문 앞뒤로 기억에서 뺄 시간
_LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)

# (이름, 서술자, 방향 제한(도). 없으면 None). 이름과 순서는 스파이크의 출력과 같다.
_METHODS = (
    ('8x8 hash (now), no compass', 'ahash', None),
    ('8x8 hash, compass +-15', 'ahash', 15),
    ('color histogram, no compass', 'hist', None),
    ('gray 32x16, no compass', 'gray', None),
    ('gray 32x16, compass +-15', 'gray', 15),
    ('color 32x16, no compass', 'color', None),
    ('color 32x16, compass +-15', 'color', 15),
    ('color 32x16, compass +-5', 'color', 5),
)
_EXTRA_COMPASS = ('color histogram, compass +-22.5', 'hist', 22.5)
_ENCODER_COMPASS = 22.5
_CEILING_YAW = 22.5                    # 천장의 방향 차 한계
_ENCODER_BATCH = 32
_ENCODER_SIZE = 224
_TIMM_NAMES = {
    'dinov2_vits14': 'vit_small_patch14_dinov2.lvd142m',
    'dinov2_vitb14': 'vit_base_patch14_dinov2.lvd142m',
}
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)
_ACCEPT_MIN_K = 20                     # 수락 곡선에서 보는 최소 수락 수
_ACCEPT_LINES = (('p90_5m', 0.90, 5), ('p95_5m', 0.95, 5), ('p90_3m', 0.90, 3))


def _describe_all(image):
    """HUD 띠를 자른 뒤 서술자 넷을 한 번에 계산한다."""
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f'(H,W,3) 이미지가 필요합니다: shape={arr.shape}')
    h, w = arr.shape[:2]
    im = Image.fromarray(np.ascontiguousarray(arr, dtype=np.uint8)).crop((0, int(h * _HUD_FRAC), w, h))
    small = np.asarray(im.resize((32, 16), Image.Resampling.BOX), dtype=np.float32) / 255.0
    gray = small @ _LUMA
    g8 = np.asarray(im.convert('L').resize((8, 8), Image.Resampling.BOX), dtype=np.float32)
    hist = np.concatenate([np.histogram(small[..., c], bins=8, range=(0, 1))[0] for c in range(3)]).astype(np.float32)
    hist /= hist.sum()
    return {'ahash': (g8 > g8.mean()).reshape(-1), 'gray': gray.reshape(-1),
            'color': small.reshape(-1), 'hist': hist}


def describe(image, kind):
    """서술자 벡터. image는 (H,W,3) uint8 RGB. 모르는 kind면 ValueError."""
    if kind not in DESCRIPTORS:
        raise ValueError(f'모르는 서술자: {kind!r} (가능: {", ".join(DESCRIPTORS)})')
    return _describe_all(image)[kind]


def _l2(M, v):
    return ((M - v) ** 2).sum(axis=1)


def _ham(M, v):
    return (M != v).sum(axis=1).astype(np.float32)


def _l1(M, v):
    return np.abs(M - v).sum(axis=1)


_DIST = {'ahash': _ham, 'gray': _l2, 'color': _l2, 'hist': _l1}


def _load_encoder(name):
    """timm DINOv2를 fp16으로 올려 encode((N,224,224,3) uint8 RGB) -> {'cls': (N,D), 'mean': (N,D)}를 돌려준다."""
    if name not in _TIMM_NAMES:
        raise ValueError(f'모르는 인코더: {name!r} (가능: {", ".join(_TIMM_NAMES)})')
    try:
        import timm
        import torch
    except ImportError as ex:
        raise ValueError(f'인코더를 쓰려면 torch와 timm이 필요합니다: {ex}')
    if not torch.cuda.is_available():
        raise ValueError('인코더를 쓰려면 CUDA가 필요합니다: torch.cuda.is_available()이 False')
    model = timm.create_model(_TIMM_NAMES[name], pretrained=True, num_classes=0,
                              img_size=_ENCODER_SIZE).eval().cuda().half()
    mean = torch.tensor(_IMAGENET_MEAN, device='cuda').view(1, 3, 1, 1)
    std = torch.tensor(_IMAGENET_STD, device='cuda').view(1, 3, 1, 1)

    def encode(batch):
        with torch.inference_mode():
            x = torch.from_numpy(np.ascontiguousarray(batch)).cuda().permute(0, 3, 1, 2).float() / 255.0
            f = model.forward_features(((x - mean) / std).half())
            return {'cls': f[:, 0].float().cpu().numpy(),
                    'mean': f[:, model.num_prefix_tokens:].float().mean(dim=1).cpu().numpy()}
    return encode


def _load_encoders(names, factory):
    """이름마다 (이름, encode). 이름이 없으면 factory를 부르지 않는다."""
    factory = factory or _load_encoder
    return [(n, factory(n)) for n in names]


def _encoder_input(arr):
    """HUD 띠를 자르고 224x224로 줄인 (224,224,3) uint8."""
    h, w = arr.shape[:2]
    im = Image.fromarray(np.ascontiguousarray(arr, dtype=np.uint8)).crop((0, int(h * _HUD_FRAC), w, h))
    return np.asarray(im.resize((_ENCODER_SIZE, _ENCODER_SIZE), Image.Resampling.BOX), dtype=np.uint8)


def _encode_rows(encoders, rows, images):
    """images(rows와 같은 순서의 (224,224,3) 한 배치)를 인코딩해 rows에 '<이름>:cls/mean'(L2 정규화 float32)을 넣는다."""
    batch = np.stack(images)
    for name, encode in encoders:
        out = encode(batch)
        for kind in ('cls', 'mean'):
            v = np.asarray(out[kind], dtype=np.float32)
            if not np.isfinite(v).all():
                raise ValueError(f'인코더 {name!r}의 {kind} 출력에 NaN/inf가 있습니다')
            v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
            if not np.isfinite(v).all():
                raise ValueError(f'인코더 {name!r}의 {kind} 출력을 정규화하면 NaN/inf가 됩니다')
            for r, vec in zip(rows, v):
                r[f'{name}:{kind}'] = vec


def _rows(session_dir, truth_path, step, encoders=(), keep_unroomed=False):
    """쓸 프레임마다 {'t','room','x','z','yaw', 서술자...}를 시각순으로 만든다.

    encoders는 [(이름, encode)]. 있으면 인코더 서술자도 넣는다(배치 단위로 인코딩해 프레임을 오래 쥐지 않는다).
    room이 null인 프레임(문간·통로)은 버린다. keep_unroomed가 True면 room이 None인 행으로 남긴다."""
    header, poses, _ = oracle_arena.load(truth_path)
    if oracle_arena.header_clock(header) != 'qpc_raw':
        raise ValueError('정답 로그의 시계가 qpc_raw가 아니다. 프레임 시각과 맞출 수 없다')
    pt = [oracle_arena.qpc_to_ns(p['qpc'], header) for p in poses]
    files = list_frames(Path(session_dir) / 'frames', 0, 2 ** 63 - 1)[::step]
    rows = []
    pending, images = [], []
    for f in files:
        t = int(f.name.split('_')[0])
        i = bisect.bisect_left(pt, t)
        if i <= 0 or i >= len(pt):
            continue
        p = poses[i]
        if p.get('room') is None and not keep_unroomed:
            continue
        with Image.open(f) as im:
            arr = np.asarray(im.convert('RGB'))
        d = _describe_all(arr)
        d.update(t=t, room=p['room'], x=p['pos'][0], z=p['pos'][2], yaw=p['yaw'] % 360)
        rows.append(d)
        if encoders:
            pending.append(d)
            images.append(_encoder_input(arr))
            if len(pending) == _ENCODER_BATCH:
                _encode_rows(encoders, pending, images)
                pending, images = [], []
    if pending:
        _encode_rows(encoders, pending, images)
    return rows


def _collect(mem, qry, key, compass):
    """한 방식의 질문별 기록 [(가장 가까운 기억까지의 서술자 거리, 그 기억까지의 실제 거리 m, 같은 방)].

    후보가 없던 질문은 기록하지 않는다."""
    M = np.stack([r[key] for r in mem]).astype(np.float32)
    mt = np.array([r['t'] for r in mem])
    myaw = np.array([r['yaw'] for r in mem])
    mroom = [r['room'] for r in mem]
    dist = _l2 if key.endswith((':cls', ':mean')) else _DIST[key]
    recs = []
    for q in qry:
        d = dist(M, q[key].astype(np.float32))
        d = np.where(np.abs(mt - q['t']) > _EXCLUDE_NS, d, np.inf)
        if compass is not None:
            dy = np.abs((myaw - q['yaw'] + 180) % 360 - 180)
            d = np.where(dy <= compass, d, np.inf)
        j = int(np.argmin(d))
        if not np.isfinite(d[j]):
            continue
        recs.append((float(d[j]), math.hypot(mem[j]['x'] - q['x'], mem[j]['z'] - q['z']), mroom[j] == q['room']))
    return recs


def _accept(recs, total):
    """수락 곡선 요약. 서술자 거리 오름차순으로 앞에서 k개를 수락했을 때의 정밀도가 _ACCEPT_LINES를 만족하는 가장 큰 k.

    서술자 거리가 같은 질문은 같이 수락되므로 동점 묶음의 끝에서만 k를 본다. rate의 분모는 전체 질문 수 total이다."""
    recs = sorted(recs, key=lambda r: r[0])
    n = len(recs)
    out = {}
    for name, prec, lim in _ACCEPT_LINES:
        best = None
        hits = 0
        for k in range(1, n + 1):
            hits += recs[k - 1][1] <= lim
            if k >= _ACCEPT_MIN_K and (k == n or recs[k][0] > recs[k - 1][0]) and hits / k >= prec - 1e-9:
                best = (k, recs[k - 1][0], hits / k)
        out[name] = ({'rate': 0.0, 'threshold': None, 'precision': None} if best is None else
                     {'rate': round(best[0] / total, 3), 'threshold': round(best[1], 4), 'precision': round(best[2], 3)})
    return out


def _summarize(recs, total):
    """질문별 기록에서 방식 결과 dict. 기록이 없으면 값은 None. total은 후보 없는 질문까지 센 전체 질문 수(accept의 분모)."""
    n = len(recs)
    if n == 0:
        return {'same_room': None, 'within_3m': None, 'median_m': None, 'n': 0, 'within_5m': None,
                'accept': _accept(recs, total)}
    near = sorted(r[1] for r in recs)
    same = sum(1 for r in recs if r[2])
    return {'same_room': round(same / n, 3), 'within_3m': round(sum(1 for v in near if v <= 3) / n, 3),
            'median_m': round(near[n // 2], 3), 'n': n, 'within_5m': round(sum(1 for v in near if v <= 5) / n, 3),
            'accept': _accept(recs, total)}


def _ceiling_flags(mem, qry):
    """질문마다 (3 m 이내 기억 있음, 방향 차 ±22.5도 이내 기억 중 3 m 이내 있음, 5 m 이내 있음).

    후보는 자기 녹화의 기억 중 질문 앞뒤 20초 밖이다."""
    if not mem:
        return [(False, False, False) for _ in qry]
    mt = np.array([r['t'] for r in mem])
    myaw = np.array([r['yaw'] for r in mem])
    mx = np.array([r['x'] for r in mem])
    mz = np.array([r['z'] for r in mem])
    flags = []
    for q in qry:
        ok = np.abs(mt - q['t']) > _EXCLUDE_NS
        m = np.hypot(mx - q['x'], mz - q['z'])
        dy = np.abs((myaw - q['yaw'] + 180) % 360 - 180)
        flags.append((bool(np.any(ok & (m <= 3))), bool(np.any(ok & (dy <= _CEILING_YAW) & (m <= 3))),
                      bool(np.any(ok & (m <= 5)))))
    return flags


def _ceiling(flags):
    """_ceiling_flags 결과(이어 붙여도 된다)에서 ceiling dict. 분모는 후보가 없던 질문까지 센 질문 수."""
    n = len(flags)
    if n == 0:
        return {'within_3m': None, 'within_3m_yaw22': None, 'within_5m': None, 'n': 0}
    return {'within_3m': round(sum(f[0] for f in flags) / n, 3),
            'within_3m_yaw22': round(sum(f[1] for f in flags) / n, 3),
            'within_5m': round(sum(f[2] for f in flags) / n, 3), 'n': n}


def _methods(encoders, extra_compass):
    """(이름, 서술자 키, 방향 제한). 기존 8개 뒤에 extra_compass, 인코더 방식 순."""
    methods = list(_METHODS)
    if extra_compass:
        methods.append(_EXTRA_COMPASS)
    for name, _ in encoders:
        for kind in ('cls', 'mean'):
            methods.append((f'{name} {kind}, no compass', f'{name}:{kind}', None))
            methods.append((f'{name} {kind}, compass +-{_ENCODER_COMPASS}', f'{name}:{kind}', _ENCODER_COMPASS))
    return methods


def _score_run(session_dir, truth_path, step, encoders, extra_compass):
    """한 녹화의 (결과 dict, 방식별 질문별 기록, 천장 기록). encoders는 [(이름, encode)]."""
    if step < 1:
        raise ValueError(f'step은 1 이상이어야 합니다: {step}')
    rows = _rows(session_dir, truth_path, step, encoders)
    t0 = rows[0]['t'] if rows else 0
    blk = lambda r: (r['t'] - t0) // _BLOCK_NS
    mem = [r for r in rows if blk(r) % 2 == 0]
    mem_rooms = {r['room'] for r in mem}
    qry = [r for r in rows if blk(r) % 2 == 1 and r['room'] in mem_rooms]
    result = {'session': Path(session_dir).name, 'frames': len(rows), 'memory': len(mem), 'queries': len(qry),
              'rooms': len(mem_rooms), 'step': step, 'baseline': {'most_common_room': None}, 'methods': []}
    if mem and qry:
        vals, counts = np.unique([r['room'] for r in mem], return_counts=True)
        major = vals[np.argmax(counts)]
        result['baseline']['most_common_room'] = round(sum(1 for q in qry if q['room'] == major) / len(qry), 3)
    all_recs = []
    for name, desc, compass in _methods(encoders, extra_compass):
        recs = _collect(mem, qry, desc, compass) if mem and qry else []
        result['methods'].append({'name': name, 'descriptor': desc, 'compass_deg': compass, **_summarize(recs, len(qry))})
        all_recs.append(recs)
    flags = _ceiling_flags(mem, qry)
    result['ceiling'] = _ceiling(flags)
    return result, all_recs, flags


def score(session_dir, truth_path, step=3, encoders=(), extra_compass=False, encoder_factory=None):
    """session_dir/frames의 프레임을 truth_path 정답으로 채점한 dict."""
    if step < 1:
        raise ValueError(f'step은 1 이상이어야 합니다: {step}')
    return _score_run(session_dir, truth_path, step, _load_encoders(encoders, encoder_factory), extra_compass)[0]


def score_many(runs, step=3, encoders=(), extra_compass=False, encoder_factory=None):
    """runs=[(session_dir, truth_path), ...]를 채점해 {'sessions': [...], 'pooled': {...}}.

    pooled는 녹화마다의 질문별 기록을 이어 붙여 다시 계산한다. 질문은 자기 녹화의 기억하고만 비교한다."""
    if step < 1:
        raise ValueError(f'step은 1 이상이어야 합니다: {step}')
    encs = _load_encoders(encoders, encoder_factory)
    methods = _methods(encs, extra_compass)
    sessions, pooled_recs, pooled_flags = [], [[] for _ in methods], []
    for session_dir, truth_path in runs:
        result, recs, flags = _score_run(session_dir, truth_path, step, encs, extra_compass)
        sessions.append(result)
        pooled_recs = [a + b for a, b in zip(pooled_recs, recs)]
        pooled_flags += flags
    queries = sum(s['queries'] for s in sessions)
    pooled = [{'name': name, 'descriptor': desc, 'compass_deg': compass, **_summarize(recs, queries)}
              for (name, desc, compass), recs in zip(methods, pooled_recs)]
    return {'sessions': sessions,
            'pooled': {'queries': queries, 'methods': pooled,
                       'ceiling': _ceiling(pooled_flags)}}


def _split_more_arg(arg):
    """'<session_dir>:<truth.jsonl>'을 (폴더, truth)로 나눈다. cue_eval의 --run처럼 ':' 위치마다
    왼쪽이 폴더이고 오른쪽이 파일인 곳을 구분자로 쓴다(드라이브 글자의 ':'를 건너뛴다). 없으면 ValueError."""
    for i, ch in enumerate(arg):
        if ch == ':' and Path(arg[:i]).is_dir() and Path(arg[i + 1:]).is_file():
            return arg[:i], arg[i + 1:]
    raise ValueError(f'--more는 <session_dir>:<truth.jsonl> 형식이어야 하고 둘 다 있어야 합니다: {arg}')


def main(argv=None):
    ap = argparse.ArgumentParser(prog='place_eval', description='장소 인식 서술자 채점')
    ap.add_argument('session_dir', help='frames 폴더가 든 녹화 폴더')
    ap.add_argument('truth', help='truth.jsonl 경로')
    ap.add_argument('--step', type=int, default=3, help='프레임을 몇 장에 1장씩 쓸지(기본 3)')
    ap.add_argument('--out', help='결과 JSON을 저장할 경로')
    ap.add_argument('--more', action='append', default=[], help='<session_dir>:<truth.jsonl> (여러 번). 있으면 녹화들을 합쳐 낸다')
    ap.add_argument('--encoders', default='', help='인코더 이름을 쉼표로(dinov2_vits14,dinov2_vitb14)')
    ap.add_argument('--extra-compass', action='store_true', help="'color histogram, compass +-22.5'를 더한다")
    args = ap.parse_args(argv)
    if not Path(args.session_dir).is_dir():
        print(f'오류: 폴더가 없습니다: {args.session_dir}', file=sys.stderr)
        return 2
    if not Path(args.truth).is_file():
        print(f'오류: 파일이 없습니다: {args.truth}', file=sys.stderr)
        return 2
    encoders = tuple(n.strip() for n in args.encoders.split(',') if n.strip())
    try:
        if args.more:
            runs = [(args.session_dir, args.truth)] + [_split_more_arg(a) for a in args.more]
            result = score_many(runs, args.step, encoders, args.extra_compass)
        else:
            result = score(args.session_dir, args.truth, args.step, encoders, args.extra_compass)
    except ValueError as ex:
        print(f'오류: {ex}', file=sys.stderr)
        return 2
    text = json.dumps(result, ensure_ascii=False, indent=2, sort_keys=False)
    print(text)
    if args.out:
        Path(args.out).write_text(text + '\n', encoding='utf-8')
    return 0


if __name__ == '__main__':
    sys.exit(main())
