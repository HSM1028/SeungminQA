"""색 분포만으로 '구역'을 온라인으로 나누면 방과 얼마나 맞는지 본다. 인자: 실행 폴더 접두, 프레임 간격.

온라인 규칙: 지금 구역의 대표값과 거리가 tau를 넘는 프레임이 k장 이어지면 구역이 바뀐 것으로 본다.
기존 구역 가운데 가까운 것이 있으면 그리로, 없으면 새 구역을 만든다. 대표값은 그 구역 프레임의 이동 평균이다.
"""
import bisect
import collections
import io
import json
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
    if i <= 0 or i >= len(pt) or poses[i]['room'] is None:
        continue
    im = Image.open(os.path.join(run, 'frames', f)).convert('RGB')
    w, h = im.size
    small = np.asarray(im.crop((0, int(h * 0.14), w, h)).resize((32, 16), Image.Resampling.BOX), dtype=np.float32) / 255.0
    hist = np.concatenate([np.histogram(small[..., c], bins=8, range=(0, 1))[0] for c in range(3)]).astype(np.float32)
    rows.append((t, poses[i]['room'], hist / hist.sum()))
print(run, 'frames', len(rows), 'true rooms', len({r[1] for r in rows}),
      'true room changes', sum(1 for a, b in zip(rows, rows[1:]) if a[1] != b[1]))


def run_online(tau, k, alpha=0.05, window=1):
    protos = []
    cur = None
    off = 0
    labels = []
    for idx, (t, room, h) in enumerate(rows):
        if window > 1:                                    # 최근 window장의 평균(시점에 따른 흔들림을 줄인다)
            h = np.mean([r[2] for r in rows[max(0, idx - window + 1):idx + 1]], axis=0)
        if cur is None:
            protos.append(h.copy())
            cur = 0
        d = np.abs(protos[cur] - h).sum()
        if d <= tau:
            off = 0
            protos[cur] = (1 - alpha) * protos[cur] + alpha * h
        else:
            off += 1
            if off >= k:
                ds = [np.abs(p - h).sum() for p in protos]
                j = int(np.argmin(ds))
                if ds[j] <= tau:
                    cur = j
                else:
                    protos.append(h.copy())
                    cur = len(protos) - 1
                off = 0
        labels.append(cur)
    by_node = collections.defaultdict(collections.Counter)
    by_room = collections.defaultdict(collections.Counter)
    for lab, (t, room, h) in zip(labels, rows):
        by_node[lab][room] += 1
        by_room[room][lab] += 1
    purity = sum(c.most_common(1)[0][1] for c in by_node.values()) / len(rows)
    # 방마다 그 방을 가장 많이 덮는 구역이 차지하는 비율(한 방이 여러 구역으로 쪼개졌는가)
    cover = sum(c.most_common(1)[0][1] for c in by_room.values()) / len(rows)
    changes = sum(1 for a, b in zip(labels, labels[1:]) if a != b)
    return len(protos), purity, cover, changes


for window in (1, 5):
    for tau in (0.4, 0.6, 0.8, 1.0):
        for k in (3, 6):
            n, purity, cover, changes = run_online(tau, k, window=window)
            print(f'  window {window} tau {tau} k {k}: nodes {n:3d}  purity {purity:.2f}  room coverage {cover:.2f}  region changes {changes}')
