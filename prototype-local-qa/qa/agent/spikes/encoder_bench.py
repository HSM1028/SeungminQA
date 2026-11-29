"""화면 인코더 간략 시험. 녹화 프레임을 224×224로 줄여 한 장씩 인코딩하고 걸린 시간과 VRAM을 잰다.

python -m agent.spikes.encoder_bench --frames <frames 폴더> --out 결과.json [--n 200]

가중치는 처음 한 번 Hugging Face에서 받아 사용자 캐시에 둔다.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import cv2
import numpy as np
import timm
import torch

MODELS = {
    'dinov2_vits14': 'vit_small_patch14_dinov2.lvd142m',
    'dinov2_vitb14': 'vit_base_patch14_dinov2.lvd142m',
}
SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _pct(values, q):
    s = sorted(values)
    return s[min(len(s) - 1, int(round(q * (len(s) - 1))))]


def _prep(bgr):
    rgb = cv2.cvtColor(cv2.resize(bgr, (SIZE, SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    x = (rgb.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0)


def _bench(name, images, half):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    model = timm.create_model(MODELS[name], pretrained=True, num_classes=0, img_size=SIZE).eval().cuda()
    if half:
        model = model.half()
    load_s = time.perf_counter() - t0
    prep_ms, enc_ms, dim = [], [], None
    with torch.inference_mode():
        for i, bgr in enumerate(images):
            t0 = time.perf_counter()
            x = _prep(bgr)
            t1 = time.perf_counter()
            x = x.cuda()
            z = model(x.half() if half else x)
            z = z.float().cpu()  # 결과를 CPU로 가져와야 GPU 작업이 끝난 시각이다
            t2 = time.perf_counter()
            dim = int(z.shape[-1])
            if i >= 10:  # 처음 10장은 준비 구간이라 뺀다
                prep_ms.append((t1 - t0) * 1000)
                enc_ms.append((t2 - t1) * 1000)
    return {
        'model': name, 'timm_name': MODELS[name], 'precision': 'fp16' if half else 'fp32',
        'params_m': round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
        'dim': dim, 'n': len(enc_ms), 'load_s': round(load_s, 2),
        'prep_ms_p50': round(statistics.median(prep_ms), 3), 'prep_ms_p95': round(_pct(prep_ms, 0.95), 3),
        'encode_ms_p50': round(statistics.median(enc_ms), 3), 'encode_ms_p95': round(_pct(enc_ms, 0.95), 3),
        'encode_ms_max': round(max(enc_ms), 3),
        'vram_peak_mb': round(torch.cuda.max_memory_allocated() / 2 ** 20, 1),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description='화면 인코더 간략 시험')
    ap.add_argument('--frames', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=200)
    args = ap.parse_args(argv)

    paths = sorted(Path(args.frames).glob('*.jpg'))
    step = max(1, len(paths) // (args.n + 10))
    images = [cv2.imread(str(p)) for p in paths[::step][:args.n + 10]]
    result = {
        'frames': str(Path(args.frames).resolve()), 'input': f'{SIZE}x{SIZE}', 'batch': 1,
        'torch': torch.__version__, 'timm': timm.__version__, 'gpu': torch.cuda.get_device_name(0),
        'rows': [_bench(name, images, half) for name in MODELS for half in (False, True)],
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
