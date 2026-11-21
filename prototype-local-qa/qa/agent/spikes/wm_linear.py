"""월드모델 간략 시험: 행동을 알면 다음 화면을 더 잘 맞히는가.

아레나 자동 주행 기록(10 Hz 프레임 + 정답 로그의 좌표)으로, 다음 프레임의 썸네일을 예측하는
가장 단순한 선형 모델 셋을 견준다.
  copy        다음 화면 = 지금 화면
  no_action   지금 화면만 보고 변화를 예측
  with_action 지금 화면과 행동(전진량, 회전량)을 함께 보고 변화를 예측
학습형 월드모델(잠재 행동 조건 예측기)이 넘어야 할 최소 기준을 확인하는 용도다. 탐색 코드다.

python -m agent.spikes.wm_linear --train <세션폴더>:<정답로그> ... --test <세션폴더>:<정답로그> --out 결과.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from agent.perception.signals import thumbnail

PCA_DIM = 24
RIDGE = 1.0


def _load_truth(path: Path):
    rows = [json.loads(line) for line in open(path, encoding='utf-8') if line.strip().endswith('}')]
    header = rows[0]
    freq = header['qpc_freq']
    poses = [(r['qpc'] * 1_000_000_000 // freq, r['pos'][0], r['pos'][2], r['yaw'])
             for r in rows if r.get('type') == 'pose']
    return header, np.array(poses, dtype=np.float64)


def _pose_at(poses: np.ndarray, t_ns: float):
    """정답 좌표를 프레임 시각으로 선형 보간한다. 범위 밖이면 None."""
    ts = poses[:, 0]
    if t_ns < ts[0] or t_ns > ts[-1]:
        return None
    i = int(np.searchsorted(ts, t_ns))
    if i == 0:
        return poses[0, 1:]
    a, b = poses[i - 1], poses[i]
    w = (t_ns - a[0]) / max(1.0, b[0] - a[0])
    yaw = a[3] + ((b[3] - a[3] + 180) % 360 - 180) * w
    return np.array([a[1] + (b[1] - a[1]) * w, a[2] + (b[2] - a[2]) * w, yaw])


def load_run(session_dir: Path, truth_path: Path):
    """(지금 썸네일, 다음 썸네일, 행동[전진 m, 회전 도]) 묶음."""
    _, poses = _load_truth(truth_path)
    frames = sorted((session_dir / 'frames').glob('*.jpg'))
    items = []
    for f in frames:
        t_ns = int(f.name.split('_')[0])
        pose = _pose_at(poses, t_ns)
        if pose is not None:
            thumb = thumbnail(np.asarray(Image.open(f).convert('RGB'))).reshape(-1)
            items.append((t_ns, thumb, pose))
    xs, ys, acts = [], [], []
    for (t0, x0, p0), (t1, x1, p1) in zip(items, items[1:]):
        if not 50e6 <= t1 - t0 <= 250e6:               # 프레임이 빠진 구간은 뺀다
            continue
        heading = math.radians(p0[2])
        dx, dz = p1[0] - p0[0], p1[1] - p0[1]
        forward = dx * math.sin(heading) + dz * math.cos(heading)
        turn = (p1[2] - p0[2] + 180) % 360 - 180
        xs.append(x0)
        ys.append(x1)
        acts.append((forward, turn))
    return np.array(xs), np.array(ys), np.array(acts)


def _ridge(features: np.ndarray, targets: np.ndarray, lam: float) -> np.ndarray:
    gram = features.T @ features + lam * np.eye(features.shape[1])
    return np.linalg.solve(gram, features.T @ targets)


def _features(z: np.ndarray, acts, scale) -> np.ndarray:
    ones = np.ones((len(z), 1))
    if acts is None:
        return np.hstack([ones, z])
    a = acts / scale
    cross = (a[:, :, None] * z[:, None, :]).reshape(len(z), -1)      # 행동 × 화면
    return np.hstack([ones, z, a, cross])


def evaluate(train, test) -> dict:
    x_tr, y_tr, a_tr = train
    x_te, y_te, a_te = test
    mean = x_tr.mean(axis=0)
    _, _, vt = np.linalg.svd(x_tr - mean, full_matrices=False)
    basis = vt[:PCA_DIM].T
    z_tr, z_te = (x_tr - mean) @ basis, (x_te - mean) @ basis
    scale = np.abs(a_tr).mean(axis=0) + 1e-6
    out = {}
    out['copy'] = float(np.abs(y_te - x_te).mean())
    for name, a_train, a_test in (('no_action', None, None), ('with_action', a_tr, a_te)):
        w = _ridge(_features(z_tr, a_train, scale), y_tr - x_tr, RIDGE)
        pred = x_te + _features(z_te, a_test, scale) @ w
        out[name] = float(np.abs(y_te - pred).mean())
    moving = np.abs(a_te[:, 0]) > 0.05                 # 실제로 걸은 구간만
    turning = np.abs(a_te[:, 1]) > 2.0
    for label, mask in (('moving', moving & ~turning), ('turning', turning)):
        if mask.sum() >= 10:
            w_n = _ridge(_features(z_tr, None, scale), y_tr - x_tr, RIDGE)
            w_a = _ridge(_features(z_tr, a_tr, scale), y_tr - x_tr, RIDGE)
            out[f'{label}_n'] = int(mask.sum())
            out[f'{label}_copy'] = float(np.abs(y_te[mask] - x_te[mask]).mean())
            out[f'{label}_no_action'] = float(np.abs(
                y_te[mask] - x_te[mask] - _features(z_te[mask], None, scale) @ w_n).mean())
            out[f'{label}_with_action'] = float(np.abs(
                y_te[mask] - x_te[mask] - _features(z_te[mask], a_te[mask], scale) @ w_a).mean())
    return out


def _pair(text: str):
    session, truth = text.rsplit('::', 1)
    return Path(session), Path(truth)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--train', nargs='+', required=True, help='<세션폴더>::<정답로그>')
    parser.add_argument('--test', nargs='+', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args(argv)
    train_runs = [load_run(*_pair(t)) for t in args.train]
    test_runs = [load_run(*_pair(t)) for t in args.test]
    train = tuple(np.concatenate(parts) for parts in zip(*train_runs))
    test = tuple(np.concatenate(parts) for parts in zip(*test_runs))
    result = evaluate(train, test)
    result.update({'train_pairs': int(len(train[0])), 'test_pairs': int(len(test[0])),
                   'pca_dim': PCA_DIM, 'ridge': RIDGE,
                   'train': args.train, 'test': args.test,
                   'mean_abs_forward_m': float(np.abs(test[2][:, 0]).mean()),
                   'mean_abs_turn_deg': float(np.abs(test[2][:, 1]).mean())})
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
