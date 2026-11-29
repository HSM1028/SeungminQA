"""단안 깊이 모델 간략 채점. 녹화 프레임에 깊이 모델을 돌려 "어느 쪽이 멀리 트였는가"를 정답 배치와 비교한다.

python -m agent.spikes.depth_probe --run <세션 폴더> --truth <truth.jsonl> [--run ... --truth ...] --out 결과.json

정답 로그는 채점에만 쓴다. 모델 입력은 화면뿐이다. 모델은 상대 깊이(값이 클수록 가깝다)를 낸다.
정답의 정면 자유 거리는 방·문 배치에 수평 광선을 쏴서 구한다(소품과 시점의 위아래 각도는 무시한다).
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

MODEL = 'depth-anything/Depth-Anything-V2-Small-hf'
HFOV_DEG = 107.5            # 세로 시야 75도, 16:9
STRIPS = 8
FRAME_LAG_NS = 30_000_000   # 프레임이 정답 자세보다 늦는 정도(추정)
DX, DZ = [0, 1, 0, -1], [1, 0, -1, 0]


def _box(cx, cz, side, lo, hi, d0, d1):
    if side == 0:
        return (cx + lo, cx + hi, cz + d0, cz + d1)
    if side == 2:
        return (cx + lo, cx + hi, cz - d1, cz - d0)
    if side == 1:
        return (cx + d0, cx + d1, cz + lo, cz + hi)
    return (cx - d1, cx - d0, cz + lo, cz + hi)


class Geometry:
    """정답 로그의 방·문 배치. 닫힌 문은 열린 시각부터 뺀다."""

    def __init__(self, rows):
        hdr = rows[0]
        self.opened = {}
        for e in rows:
            if e.get('type') == 'event' and e.get('name') == 'interact' and e['detail'].get('target') == 'door':
                self.opened.setdefault(e['detail']['door'], e['qpc'] * 100)
        self.cells = {tuple(r['cell']): r for r in hdr['rooms']}
        self.conn = {}
        for d in hdr['doors']:
            ca, cb = tuple(hdr['rooms'][d['a']]['cell']), tuple(hdr['rooms'][d['b']]['cell'])
            for side in range(4):
                if (ca[0] + DX[side], ca[1] + DZ[side]) == cb:
                    self.conn[(ca, side)] = d
                    self.conn[(cb, (side + 2) % 4)] = d
        self._cache = {}

    def boxes(self, t_ns):
        key = tuple(sorted(k for k, v in self.opened.items() if v <= t_ns))
        if key not in self._cache:
            out = []
            for c, r in self.cells.items():
                cx, cz = c[0] * 12, c[1] * 12
                for side in range(4):
                    segs = [(-6, 6)] if (c, side) not in self.conn else [(-6, -1.2), (1.2, 6)]
                    out += [_box(cx, cz, side, lo, hi, 5.7, 6.0) for lo, hi in segs]
                    d = self.conn.get((c, side))
                    if d and d['door'] and d['id'] not in key:
                        out.append(_box(cx, cz, side, -1.2, 1.2, 5.9, 6.1))
                if r['module'] == 'junction':
                    out += [(cx + sx * 2.0, cx + sx * 5.7, cz + sz * 2.0, cz + sz * 5.7)
                            for sx in (1, -1) for sz in (1, -1)]
            self._cache[key] = [(min(a, b), max(a, b), min(c2, d2), max(c2, d2)) for a, b, c2, d2 in out]
        return self._cache[key]

    def ray(self, x, z, yaw, t_ns, far=30.0):
        dx, dz = math.sin(math.radians(yaw)), math.cos(math.radians(yaw))
        best = far
        for x0, x1, z0, z1 in self.boxes(t_ns):
            tmin, tmax = -1e9, 1e9
            for p, dd, lo, hi in ((x, dx, x0, x1), (z, dz, z0, z1)):
                if abs(dd) < 1e-9:
                    if p < lo or p > hi:
                        tmin, tmax = 1, 0
                        break
                else:
                    t1, t2 = (lo - p) / dd, (hi - p) / dd
                    tmin, tmax = max(tmin, min(t1, t2)), min(tmax, max(t1, t2))
            if tmax >= max(tmin, 0) and tmin > 0:
                best = min(best, tmin)
        return best


def auroc(score, label):
    score, label = np.asarray(score, dtype=np.float64), np.asarray(label, dtype=bool)
    pos, neg = score[label], score[~label]
    if len(pos) == 0 or len(neg) == 0:
        return None
    order = np.argsort(np.concatenate([pos, neg]), kind='mergesort')
    ranks = np.empty(len(order))
    ranks[order] = np.arange(len(order))
    return round(float((ranks[:len(pos)].sum() - len(pos) * (len(pos) - 1) / 2) / (len(pos) * len(neg))), 3)


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return round(float(np.corrcoef(ra, rb)[0, 1]), 3)


RAYS = 5


def strip_offsets():
    """띠마다 광선 RAYS개의 각도(도, 정면 기준, 왼쪽이 음수). 띠의 정답 거리는 그중 가장 먼 것이다
    (점수가 띠 안의 가장 먼 곳을 보기 때문에 정답도 같은 것을 본다)."""
    half = math.tan(math.radians(HFOV_DEG / 2))
    return [[math.degrees(math.atan(((k + (j + 0.5) / RAYS) / STRIPS * 2 - 1) * half)) for j in range(RAYS)]
            for k in range(STRIPS)]


def strip_scores(disp):
    """띠마다 '가장 먼 곳'의 점수(값이 클수록 멀다). disp는 상대 역깊이 2차원 배열(값이 클수록 가깝다).

    과제 문구 상자와 안내 상자가 있는 맨 위·맨 아래 띠는 빼고, 띠 안의 낮은 5 % 값을 쓴다.
    화면마다 눈금이 달라 바닥 가까운 쪽(아래 가운데)의 값으로 나눈다.
    """
    h, w = disp.shape
    body = disp[int(h * 0.12):int(h * 0.90)]
    ref = float(np.median(disp[int(h * 0.85):int(h * 0.97), int(w * 0.35):int(w * 0.65)])) + 1e-6
    out = []
    for k in range(STRIPS):
        col = body[:, int(w * k / STRIPS):int(w * (k + 1) / STRIPS)]
        out.append(1.0 - float(np.quantile(col, 0.05)) / ref)
    return out


def run_one(run_dir, truth_path, model, processor, step, short_side):
    rows = [json.loads(line) for line in open(truth_path, encoding='utf-8') if line.strip().startswith('{')]
    geo = Geometry(rows)
    poses = [r for r in rows if r.get('type') == 'pose']
    pt = [p['qpc'] * 100 for p in poses]
    frames = sorted(os.listdir(Path(run_dir) / 'frames'))[::step]
    offs = strip_offsets()
    truth, score, ms = [], [], []
    for f in frames:
        t_ns = int(f.split('_')[0]) - FRAME_LAG_NS
        i = bisect.bisect_left(pt, t_ns)
        if i <= 2 or i >= len(pt) - 2:
            continue
        if abs((poses[i + 1]['yaw'] - poses[i - 2]['yaw'] + 180) % 360 - 180) > 2:
            continue                                        # 도는 중의 프레임은 뺀다
        p = poses[i]
        image = Image.open(Path(run_dir) / 'frames' / f).convert('RGB')
        t0 = time.perf_counter()
        inputs = processor(images=image, return_tensors='pt', size={'height': short_side, 'width': short_side},
                           keep_aspect_ratio=True).to('cuda')
        with torch.inference_mode():
            disp = model(**inputs).predicted_depth[0].float().cpu().numpy()
        ms.append((time.perf_counter() - t0) * 1000)
        score.append(strip_scores(disp))
        truth.append([max(geo.ray(p['pos'][0], p['pos'][2], p['yaw'] + o, t_ns) for o in group) for group in offs])
    truth, score = np.array(truth), np.array(score)
    mid = [STRIPS // 2 - 1, STRIPS // 2]
    front_d, front_s = truth[:, mid].min(axis=1), score[:, mid].min(axis=1)
    flat_d, flat_s = truth.ravel(), score.ravel()
    band = (flat_d > 4)
    best = score.argmax(axis=1)
    return {
        'run': str(run_dir), 'frames': int(len(truth)), 'infer_ms_p50': round(float(np.median(ms[5:])), 2),
        'infer_ms_p95': round(float(np.quantile(ms[5:], 0.95)), 2),
        'front_near_1p5_auroc': auroc(-front_s, front_d < 1.5),
        'front_spearman': spearman(front_s, front_d),
        'strip_open_4m_auroc': auroc(flat_s, flat_d > 4),
        'strip_beyond_8m_vs_4to8_auroc': auroc(flat_s[band], flat_d[band] > 8),
        'best_strip_true_m_p50': round(float(np.median(truth[np.arange(len(truth)), best])), 2),
        'best_strip_is_true_farthest': round(float(np.mean(truth[np.arange(len(truth)), best] >= truth.max(axis=1) - 1.0)), 3),
        'random_strip_true_m_p50': round(float(np.median(truth)), 2),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description='단안 깊이 모델 간략 채점')
    ap.add_argument('--run', action='append', required=True)
    ap.add_argument('--truth', action='append', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--step', type=int, default=6)
    ap.add_argument('--short-side', type=int, default=308, help='모델 입력의 짧은 변(14의 배수로 맞춰진다)')
    args = ap.parse_args(argv)
    processor = AutoImageProcessor.from_pretrained(MODEL)
    model = AutoModelForDepthEstimation.from_pretrained(MODEL).eval().cuda()
    result = {'model': MODEL, 'short_side': args.short_side, 'strips': STRIPS, 'hfov_deg': HFOV_DEG,
              'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(0),
              'rows': [run_one(r, t, model, processor, args.step, args.short_side)
                       for r, t in zip(args.run, args.truth)],
              'vram_peak_mb': round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
