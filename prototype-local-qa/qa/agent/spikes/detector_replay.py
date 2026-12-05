"""저장 프레임에 탐지기를 오프라인으로 돌려 bb['targets']와 같은 형식의 JSON을 만든다(제어기 재생용). 입력은 보내지 않는다. GPU를 쓴다.

사용(qa 폴더, .venv python, 부르는 쪽이 heavy.lock):
  python -m agent.spikes.detector_replay --model <가중치 폴더> --out <폴더> <세션 폴더> [<세션 폴더> ...]

출력 <폴더>/replay_<세션>.json:
  {'session', 'model', 'hfov_deg', 'threshold', 'frames': [{'file', 'frame_id', 't_ns', 'frame_w', 'frame_h', 'items': [...]}]}
t_ns·frame_id는 저장 파일 이름(<t_ns>_<frame_id>.jpg)에서 읽는다. items는 perception.detector.targets_from과 같다.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--threshold', type=float, default=0.3)
    ap.add_argument('--hfov', type=float, default=80.0)
    ap.add_argument('--input', type=int, default=640)
    ap.add_argument('--viewmodel', nargs=2, type=float, metavar=('TOP', 'BOTTOM'))
    ap.add_argument('sessions', nargs='+')
    args = ap.parse_args(argv)

    from agent.perception.detector import DetectorModel, DetectorParams, targets_from

    spec = {'model_dir': args.model, 'hfov_deg': args.hfov, 'threshold': args.threshold,
            'input': [args.input, args.input], 'max_targets': 20}
    if args.viewmodel:
        spec['viewmodel'] = {'top': args.viewmodel[0], 'bottom': args.viewmodel[1]}
    params = DetectorParams.from_spec(spec)
    model = DetectorModel(params)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for session in map(Path, args.sessions):
        files = sorted((session / 'frames').glob('*.jpg'), key=lambda p: int(p.stem.split('_')[0]))
        frames = []
        for p in files:
            image = np.array(Image.open(p).convert('RGB'))
            t_ns, frame_id = (int(v) for v in p.stem.split('_'))
            h, w = image.shape[:2]
            frames.append({'file': p.name, 'frame_id': frame_id, 't_ns': t_ns, 'frame_w': w, 'frame_h': h,
                           'items': targets_from(model.infer(image), w, h, params)})
        doc = {'session': session.name, 'model': Path(args.model).name, 'hfov_deg': args.hfov,
               'threshold': args.threshold, 'frames': frames}
        dest = out / f'replay_{session.name}.json'
        dest.write_text(json.dumps(doc), encoding='utf-8')
        print(dest, len(frames), 'frames', sum(bool(f['items']) for f in frames), 'with targets',
              'graph', model.graph_active, model.graph_fallback_reason, flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
