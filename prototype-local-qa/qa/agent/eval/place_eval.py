"""장소 인식 채점 도구. 녹화 프레임과 정답 로그로 '지금 화면이 전에 본 그곳인가'를 서술자별로 잰다.

60초 블록을 번갈아 기억(짝수)과 질문(홀수)으로 쓴다. 질문 앞뒤 20초의 기억 프레임은 후보에서 뺀다.
가장 가까운 기억 프레임이 같은 방인지, 몇 m 떨어져 있는지를 정답 로그로 채점한다.
방법은 11-21 임시 스크립트(spikes/place_check_1121.py, 46_맵_학습_설계.md §3)와 같다.
서술자는 채택 전이라 이 파일 안에만 둔다.

실행: qa 폴더에서 `python -m agent.eval.place_eval <session_dir> <truth.jsonl> [--step 3] [--out path]`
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


def _rows(session_dir, truth_path, step):
    """쓸 프레임마다 {'t','room','x','z','yaw', 서술자...}를 시각순으로 만든다."""
    header, poses, _ = oracle_arena.load(truth_path)
    if oracle_arena.header_clock(header) != 'qpc_raw':
        raise ValueError('정답 로그의 시계가 qpc_raw가 아니다. 프레임 시각과 맞출 수 없다')
    pt = [oracle_arena.qpc_to_ns(p['qpc'], header) for p in poses]
    files = list_frames(Path(session_dir) / 'frames', 0, 2 ** 63 - 1)[::step]
    rows = []
    for f in files:
        t = int(f.name.split('_')[0])
        i = bisect.bisect_left(pt, t)
        if i <= 0 or i >= len(pt):
            continue
        p = poses[i]
        if p.get('room') is None:
            continue
        with Image.open(f) as im:
            d = _describe_all(np.asarray(im.convert('RGB')))
        d.update(t=t, room=p['room'], x=p['pos'][0], z=p['pos'][2], yaw=p['yaw'] % 360)
        rows.append(d)
    return rows


def _evaluate(mem, qry, key, compass):
    """한 방식의 채점. 후보가 있던 질문이 없으면 값은 None."""
    M = np.stack([r[key] for r in mem]).astype(np.float32)
    mt = np.array([r['t'] for r in mem])
    myaw = np.array([r['yaw'] for r in mem])
    mroom = [r['room'] for r in mem]
    dist = _DIST[key]
    same = 0
    near = []
    for q in qry:
        d = dist(M, q[key].astype(np.float32))
        d = np.where(np.abs(mt - q['t']) > _EXCLUDE_NS, d, np.inf)
        if compass is not None:
            dy = np.abs((myaw - q['yaw'] + 180) % 360 - 180)
            d = np.where(dy <= compass, d, np.inf)
        j = int(np.argmin(d))
        if not np.isfinite(d[j]):
            continue
        same += mroom[j] == q['room']
        near.append(math.hypot(mem[j]['x'] - q['x'], mem[j]['z'] - q['z']))
    n = len(near)
    if n == 0:
        return {'same_room': None, 'within_3m': None, 'median_m': None, 'n': 0}
    near.sort()
    return {'same_room': round(same / n, 3), 'within_3m': round(sum(1 for v in near if v <= 3) / n, 3),
            'median_m': round(near[n // 2], 3), 'n': n}


def score(session_dir, truth_path, step=3):
    """session_dir/frames의 프레임을 truth_path 정답으로 채점한 dict."""
    if step < 1:
        raise ValueError(f'step은 1 이상이어야 합니다: {step}')
    rows = _rows(session_dir, truth_path, step)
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
    for name, desc, compass in _METHODS:
        m = {'name': name, 'descriptor': desc, 'compass_deg': compass}
        m.update(_evaluate(mem, qry, desc, compass) if mem and qry
                 else {'same_room': None, 'within_3m': None, 'median_m': None, 'n': 0})
        result['methods'].append(m)
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(prog='place_eval', description='장소 인식 서술자 채점')
    ap.add_argument('session_dir', help='frames 폴더가 든 녹화 폴더')
    ap.add_argument('truth', help='truth.jsonl 경로')
    ap.add_argument('--step', type=int, default=3, help='프레임을 몇 장에 1장씩 쓸지(기본 3)')
    ap.add_argument('--out', help='결과 JSON을 저장할 경로')
    args = ap.parse_args(argv)
    if not Path(args.session_dir).is_dir():
        print(f'오류: 폴더가 없습니다: {args.session_dir}', file=sys.stderr)
        return 2
    if not Path(args.truth).is_file():
        print(f'오류: 파일이 없습니다: {args.truth}', file=sys.stderr)
        return 2
    try:
        result = score(args.session_dir, args.truth, args.step)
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
