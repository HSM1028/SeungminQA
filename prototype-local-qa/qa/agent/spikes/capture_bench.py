"""캡처 백엔드 벤치.

python -m agent.spikes.capture_bench --backend dxcam|wgc|gdi --seconds 60
    (--hwnd N | --title 제목 | --fullscreen) --out 결과.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from agent.harness import capture as cap


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description='캡처 백엔드 벤치')
    p.add_argument('--backend', required=True, choices=['dxcam', 'wgc', 'gdi'])
    p.add_argument('--seconds', type=float, default=60.0)
    p.add_argument('--fps', type=float, default=30.0)
    target = p.add_mutually_exclusive_group(required=True)
    target.add_argument('--hwnd', type=int)
    target.add_argument('--title', help='창 제목(정확히 일치)')
    target.add_argument('--fullscreen', action='store_true', help='주 모니터 전체')
    p.add_argument('--out', required=True, type=Path)
    return p


def make_target_backend(args) -> cap.CaptureBackend:
    hwnd = args.hwnd
    if args.title is not None:
        hwnd = cap.find_window(args.title)
        if not hwnd:
            raise SystemExit(f'창을 찾지 못했다: {args.title!r}')
    if args.fullscreen:
        if args.backend == 'wgc':
            return cap.WgcBackend()                      # 창을 안 주면 기본 모니터
        return cap.make_backend(args.backend, rect_fn=cap.primary_screen_rect)
    return cap.make_backend(args.backend, hwnd=hwnd)


def run_bench(backend: cap.CaptureBackend, seconds: float, fps: float) -> dict:
    events = []
    ct = cap.CaptureThread(backend, fps=fps, emit=lambda src, kind, data: events.append((kind, dict(data))))
    wall0, cpu0 = time.perf_counter(), time.process_time()
    ct.start()
    try:
        time.sleep(seconds)
    finally:
        ct.stop()
    wall = time.perf_counter() - wall0
    cpu = time.process_time() - cpu0
    s = ct.stats()
    last = ct.latest()
    errors = [d['error'] for k, d in events if k == 'capture_error']
    return {
        'backend': s['backend'],
        'seconds': round(wall, 3),
        'frames': s['frames'],
        'fps': s['fps'],
        'grab_ms_p50': s['grab_ms_p50'],
        'grab_ms_p95': s['grab_ms_p95'],
        'unchanged': s['unchanged'],
        'errors': s['errors'],
        'cpu_percent': 100.0 * cpu / wall if wall > 0 else 0.0,
        'resolution': [int(last.image.shape[1]), int(last.image.shape[0])] if last is not None else None,
        # 아래는 추가 정보: 새 이미지 수(변화 없음 재발행 제외), stale 사건 수, 첫 오류 문구
        'grabbed': s['grabbed'],
        'stale_events': sum(1 for k, _ in events if k == 'capture_stale'),
        'first_error': errors[0] if errors else None,
    }


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    cap.enable_dpi_awareness()
    backend = make_target_backend(args)
    try:
        result = run_bench(backend, args.seconds, args.fps)
    finally:
        backend.close()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
