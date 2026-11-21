"""SLM 간략 시험. LM Studio의 로컬 모델에 닫힌 어휘 요청을 보내 지연과 형식 준수를 잰다.

python -m agent.spikes.slm_smoke --frames <frames 폴더> --out 결과.json [--n 10] [--model qwen3.5-4b]
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
from PIL import Image

from agent.slm import requests as slm_requests
from agent.slm.client import LmStudioClient, SlmError


def _pct(values, q):
    if not values:
        return None
    s = sorted(values)
    return s[min(len(s) - 1, int(round(q * (len(s) - 1))))]


def _run(client, name, request, images, n):
    system, text, schema, validate = request
    rows = []
    for i in range(n):
        image = images[i % len(images)] if images else None
        t0 = time.perf_counter()
        try:
            data = client.ask(system, text, schema, image=image)
            problem = validate(data)
            rows.append({'ms': (time.perf_counter() - t0) * 1000, 'ok': problem is None,
                         'data': data, 'problem': problem})
        except SlmError as exc:
            rows.append({'ms': (time.perf_counter() - t0) * 1000, 'ok': False, 'data': None,
                         'problem': f'error: {exc}'})
    ms = [r['ms'] for r in rows]
    return {
        'request': name, 'n': n, 'valid': sum(r['ok'] for r in rows),
        'ms_p50': statistics.median(ms), 'ms_p95': _pct(ms, 0.95), 'ms_max': max(ms),
        'answers': [r['data'] for r in rows][:5], 'problems': [r['problem'] for r in rows if r['problem']][:5],
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--frames', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--n', type=int, default=10)
    parser.add_argument('--model', default='qwen3.5-4b')
    parser.add_argument('--timeout', type=float, default=30.0)
    args = parser.parse_args(argv)

    paths = sorted(Path(args.frames).glob('*.jpg'))
    step = max(1, len(paths) // 5)
    images = [np.asarray(Image.open(p).convert('RGB')) for p in paths[::step][:5]]
    client = LmStudioClient(model=args.model, timeout_s=args.timeout)
    states = ['gameplay', 'menu', 'loading', 'dialog', 'dead']
    results = [
        _run(client, 'classify_screen(image)', slm_requests.classify_screen(states), images, args.n),
        _run(client, 'interpret_objective(text)', slm_requests.interpret_objective(
            {'reach_place': {'description': 'go to a named place'},
             'activate': {'description': 'use or switch on an object'},
             'talk_to': {'description': 'talk to a character'}},
            'Activate the terminal, then find the exit.'), [], args.n),
        _run(client, 'choose_subtree(image)', slm_requests.choose_subtree(
            ['explore_forward', 'recover_menu', 'wait_idle'], 'The player stands in a corridor.'),
            images, args.n),
    ]
    report = {'model': args.model, 'frames': len(images),
              'resolution': list(images[0].shape[:2]) if images else None, 'results': results}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    for r in results:
        print(r['request'], 'valid %d/%d' % (r['valid'], r['n']),
              'p50 %.0f ms p95 %.0f ms' % (r['ms_p50'], r['ms_p95']), r['answers'][:2], r['problems'][:1])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
