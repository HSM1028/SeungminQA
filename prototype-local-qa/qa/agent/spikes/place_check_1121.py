"""녹화 프레임으로 '여기가 전에 본 그곳인가'(장소 인식)가 얼마나 되는지 본다. 인자: 실행 폴더 접두.

60초 블록을 번갈아 기억과 질문으로 쓴다(질문 앞뒤 20초의 프레임은 기억에서 뺀다). 가장 가까운 기억
프레임이 같은 방인지, 몇 m 떨어져 있는지를 정답 로그로 채점한다. 방향(나침반)을 아는 경우와 모르는 경우를 비교한다.
11-21 측정(46_맵_학습_설계.md §3)에 쓴 그대로다. 정식 도구는 agent/eval/place_eval.py.
"""
import bisect
import io
import json
import math
import os
import sys

import numpy as np
from PIL import Image

run = sys.argv[1]
step = int(sys.argv[2]) if len(sys.argv) > 2 else 3
tr = [json.loads(l) for l in io.open(run + '-truth.jsonl', encoding='utf-8')]
poses = [t for t in tr if t['type'] == 'pose']
pt = [p['qpc'] * 100 for p in poses]
files = sorted(os.listdir(run + '/frames'))[::step]

rows = []
for f in files:
    t = int(f.split('_')[0])
    i = bisect.bisect_left(pt, t)
    if i <= 0 or i >= len(pt):
        continue
    p = poses[i]
    if p['room'] is None:
        continue
    im = Image.open(os.path.join(run, 'frames', f)).convert('RGB')
    w, h = im.size
    im = im.crop((0, int(h * 0.14), w, h))                       # HUD 띠 제외
    small = np.asarray(im.resize((32, 16), Image.Resampling.BOX), dtype=np.float32) / 255.0
    gray = small @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    ahash = (np.asarray(im.convert('L').resize((8, 8), Image.Resampling.BOX), dtype=np.float32))
    ahash = (ahash > ahash.mean()).reshape(-1)
    hist = np.concatenate([np.histogram(small[..., c], bins=8, range=(0, 1))[0] for c in range(3)]).astype(np.float32)
    hist /= hist.sum()
    rows.append({'t': t, 'room': p['room'], 'x': p['pos'][0], 'z': p['pos'][2], 'yaw': p['yaw'] % 360,
                 'thumb': small.reshape(-1), 'gray': gray.reshape(-1), 'ahash': ahash, 'hist': hist})

blk = lambda r: int((r['t'] - rows[0]['t']) / 60e9)
mem = [r for r in rows if blk(r) % 2 == 0]
mem_rooms = {r['room'] for r in mem}
qry = [r for r in rows if blk(r) % 2 == 1 and r['room'] in mem_rooms]
mt = np.array([r['t'] for r in mem])
print(run, 'frames', len(rows), 'memory', len(mem), 'queries', len(qry),
      'rooms in memory', sorted({r['room'] for r in mem}), 'rooms in queries', sorted({r['room'] for r in qry}))
myaw = np.array([r['yaw'] for r in mem])
mroom = np.array([r['room'] for r in mem])
mx = np.array([r['x'] for r in mem])
mz = np.array([r['z'] for r in mem])


def evaluate(name, key, dist, compass):
    M = np.stack([r[key] for r in mem]).astype(np.float32)
    same = 0
    near = []
    dists_ok, dists_bad = [], []
    for q in qry:
        d = dist(M, q[key].astype(np.float32))
        d = np.where(np.abs(mt - q['t']) > 20e9, d, np.inf)       # 바로 앞뒤 프레임은 기억에서 뺀다
        if compass is not None:
            dy = np.abs((myaw - q['yaw'] + 180) % 360 - 180)
            d = np.where(dy <= compass, d, np.inf)
        j = int(np.argmin(d))
        if not np.isfinite(d[j]):
            continue
        ok = mroom[j] == q['room']
        same += ok
        near.append(math.hypot(mx[j] - q['x'], mz[j] - q['z']))
        (dists_ok if ok else dists_bad).append(float(d[j]))
    n = len(near)
    near.sort()
    print(f'  {name:34s} same room {same / n:.2f}  median dist to match {near[n // 2]:.1f} m  within 3 m {sum(1 for v in near if v <= 3) / n:.2f}'
          f'  (n={n})')
    return dists_ok, dists_bad


l2 = lambda M, v: ((M - v) ** 2).sum(axis=1)
ham = lambda M, v: (M != v).sum(axis=1).astype(np.float32)
l1 = lambda M, v: np.abs(M - v).sum(axis=1)
# 기준선: 기억에서 가장 많은 방을 찍는다
vals, counts = np.unique(mroom, return_counts=True)
major = vals[np.argmax(counts)]
print(f'  {"always the most common room":34s} same room {sum(1 for q in qry if q["room"] == major) / len(qry):.2f}')
evaluate('8x8 hash (now), no compass', 'ahash', ham, None)
evaluate('8x8 hash, compass +-15', 'ahash', ham, 15)
evaluate('color histogram, no compass', 'hist', l1, None)
evaluate('gray 32x16, no compass', 'gray', l2, None)
evaluate('gray 32x16, compass +-15', 'gray', l2, 15)
evaluate('color 32x16, no compass', 'thumb', l2, None)
ok, bad = evaluate('color 32x16, compass +-15', 'thumb', l2, 15)
evaluate('color 32x16, compass +-5', 'thumb', l2, 5)
ok.sort(); bad.sort()
if ok and bad:
    print('  color+compass15 match distance: same-room p50/p90', round(ok[len(ok) // 2], 2), round(ok[int(len(ok) * .9)], 2),
          '| wrong-room p10/p50', round(bad[len(bad) // 10], 2), round(bad[len(bad) // 2], 2))
