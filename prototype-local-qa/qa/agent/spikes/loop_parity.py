"""묶음 크기가 서술자와 돌아온 곳 보정을 얼마나 바꾸는지 본다(GPU 필요, 한 번 돌려 보는 확인용).

loop_eval의 캐시(npz)는 서술자를 32장 묶음으로 계산했다. 실행 중에는 프레임이 한 장씩 들어오므로, 같은 프레임 파일을
1장 묶음으로 다시 인코딩해 (1) 캐시 서술자와의 제곱 L2 차이(최대, 중앙값)를 재고 (2) 캐시 서술자로 돌린 재생과
1장 묶음 서술자로 돌린 재생의 보정 목록((t_ns, keyframe) 쌍)이 같은지 본다. 설정은 고른 설정(accept 0.08, confirm 2,
gate-rate 0.1, gate-max 10, fix-noise 2.0, refit 꺼짐)이다.

python -m agent.spikes.loop_parity --npz runs/a.npz --frames <세션>/frames [--key dinov2_vitb14:mean] [--step 3] --out parity.json

--step은 캐시를 만들 때의 값과 같아야 한다(프레임 파일을 list_frames(...)[::step]로 고른다). 캐시의 시각 가운데
그 목록에 없는 것이 있으면 오류로 멈춘다. --out이 있으면 JSON은 파일에만 쓰고 표준 출력에는 한 줄 요약만 낸다.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from agent.eval import loop_eval
from agent.harness.recorder import list_frames
from agent.perception import encoder
from agent.world.loopclose import LoopConfig


def _config():
    return LoopConfig(accept_dist=0.08, gate_rate_mps=0.1, gate_max_m=10, confirm=2, fix_noise_m=2.0, refit=False)


def _single_vectors(run, key, frames_dir, step):
    """캐시 run의 프레임마다 1장 묶음으로 인코딩한 정규화 서술자 (N,D) float32. 파일이 없는 시각이 있으면 ValueError."""
    name, kind = key.rsplit(':', 1)
    files = {int(f.name.split('_')[0]): f for f in list_frames(frames_dir, 0, 2 ** 63 - 1)[::step]}
    missing = [int(t) for t in run['t'] if int(t) not in files]
    if missing:
        raise ValueError(f'캐시의 시각 {len(missing)}개가 프레임 폴더(step={step})에 없습니다(첫 번째 {missing[0]})')
    encode = encoder.load_encoder(name)
    out = []
    for t in run['t']:
        with Image.open(files[int(t)]) as im:
            arr = np.asarray(im.convert('RGB'))
        batch = encoder.encoder_input(arr)[None]
        out.append(encoder.normalize_rows(encode(batch)[kind])[0])
    return np.stack(out).astype(np.float32)


def _pairs(run, key):
    """replay의 보정 목록 [(t_ns, keyframe)]."""
    _, closures, _ = loop_eval.replay(run, key, _config())
    return [(int(c['t_ns']), int(c['keyframe'])) for c in closures]


def parity(npz, frames_dir, key, step):
    run = loop_eval.read_run(npz)
    if key not in run['vecs']:
        raise ValueError(f'서술자 키가 없습니다: {key!r} (있는 것: {", ".join(run["vecs"]) or "없음"})')
    single = _single_vectors(run, key, frames_dir, step)
    diff = ((run['vecs'][key] - single) ** 2).sum(axis=1)
    single_run = {**run, 'vecs': {**run['vecs'], key: single}}
    cached, solo = _pairs(run, key), _pairs(single_run, key)
    only_cached, only_solo = sorted(set(cached) - set(solo)), sorted(set(solo) - set(cached))
    return {'npz': str(npz), 'frames': str(frames_dir), 'key': key, 'step': step, 'n': len(run['t']),
            'sq_l2_diff': {'max': float(diff.max()), 'median': float(statistics.median(diff.tolist()))},
            'closures': {'same': cached == solo, 'n_cached': len(cached), 'n_single': len(solo),
                         'n_different': len(only_cached) + len(only_solo),
                         'only_cached': only_cached, 'only_single': only_solo,
                         'cached': cached, 'single': solo}}


def main(argv=None):
    ap = argparse.ArgumentParser(prog='loop_parity', description='묶음 크기가 서술자와 보정에 주는 영향')
    ap.add_argument('--npz', required=True, help='loop_eval cache가 쓴 npz')
    ap.add_argument('--frames', required=True, help='세션의 frames 폴더')
    ap.add_argument('--key', default='dinov2_vitb14:mean', help="서술자 키(기본 dinov2_vitb14:mean)")
    ap.add_argument('--step', type=int, default=3, help='캐시를 만들 때의 --step(기본 3)')
    ap.add_argument('--out', help='결과 JSON을 저장할 경로(있으면 표준 출력에는 한 줄 요약만 낸다)')
    args = ap.parse_args(argv)
    if args.step < 1:
        print(f'오류: step은 1 이상이어야 합니다: {args.step}', file=sys.stderr)
        return 2
    if not Path(args.npz).is_file():
        print(f'오류: 파일이 없습니다: {args.npz}', file=sys.stderr)
        return 2
    if not Path(args.frames).is_dir():
        print(f'오류: 폴더가 없습니다: {args.frames}', file=sys.stderr)
        return 2
    try:
        result = parity(args.npz, args.frames, args.key, args.step)
    except ValueError as ex:
        print(f'오류: {ex}', file=sys.stderr)
        return 2
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).write_text(text + '\n', encoding='utf-8')
        c, d = result['closures'], result['sq_l2_diff']
        print(f'n={result["n"]} sq_l2_diff max={d["max"]:.3g} median={d["median"]:.3g} '
              f'closures same={c["same"]} cached={c["n_cached"]} single={c["n_single"]} different={c["n_different"]}')
    else:
        print(text)
    return 0


if __name__ == '__main__':
    sys.exit(main())
