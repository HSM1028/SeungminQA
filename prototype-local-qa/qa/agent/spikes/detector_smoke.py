"""게임과 함께 돌리는 탐지기 스모크. 게임 창을 캡처해 탐지(와 깊이) 추론을 돌리며 게임 프레임 시간·추론 시간·VRAM을 단계별로 적는다.
**입력은 하나도 보내지 않는다.** 단계: base(추가 GPU 일 없음) -> depth(깊이만) -> both(깊이 + 탐지). 단계마다 --seconds.

게임을 gameplay 상태(일시정지 메뉴가 아닌 화면)로 둔 채 돌려야 게임 프레임 비교가 뜻이 있다. heavy.lock은 부르는 쪽이 잡는다.

사용(qa 폴더에서, .venv python):
  python -m agent.spikes.detector_smoke --model C:/.../d60-detector/rtdetr_v2_r18vd --title "Cyberpunk 2077" --seconds 60 --out smoke.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

NO_WINDOW = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
SETTLE_S = 8.0      # 단계 앞부분(모델 적재·그래프 잡기)은 집계에서 뺀다


def vram_mb() -> int | None:
    try:
        r = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
                           capture_output=True, text=True, timeout=10, creationflags=NO_WINDOW)
        return int(r.stdout.split()[0])
    except Exception:  # noqa: BLE001
        return None


def summarize(windows: list[dict]) -> dict:
    """perf_frame 창(500 ms)들의 요약: 프레임 수, 창 ft_p50의 중앙값, 창 ft_p95의 중앙값."""
    if not windows:
        return {'windows': 0}
    return {'windows': len(windows), 'frames': sum(w.get('n', 0) for w in windows),
            'ft_p50_ms': statistics.median(w['ft_p50'] for w in windows),
            'ft_p95_ms': statistics.median(w['ft_p95'] for w in windows)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--title', default='Cyberpunk 2077')
    ap.add_argument('--seconds', type=float, default=60.0)
    ap.add_argument('--hz', type=float, default=10.0)
    ap.add_argument('--threshold', type=float, default=0.5)
    ap.add_argument('--input', type=int, default=640)
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)

    from agent.contracts import Blackboard, default_clock
    from agent.harness import capture as cap
    from agent.harness.winapi import RealWinBackend, find_window_by_title
    from agent.perception.depth import DepthPerception, GRID
    from agent.perception.detector import DetectorPerception
    from agent.timeline.sources.presentmon import PresentMonSource
    from agent.world.gamecard import GameCard

    cap.enable_dpi_awareness()
    hwnd = find_window_by_title(args.title)
    if not hwnd:
        print('창 없음 또는 둘 이상')
        return 1
    card_dir = Path(__file__).resolve().parents[2] / 'games' / 'cyberpunk2077'
    card = GameCard.from_dict(json.loads((card_dir / 'gamecard.json').read_text(encoding='utf-8')), card_dir)
    dcfg = card.depth()

    perf: list[dict] = []
    missing: list = []

    def emit(src, kind, data):
        if kind == 'perf_frame':
            perf.append({'wall': time.monotonic(), **data})
        elif kind in ('perf_missing', 'capture_error', 'capture_stale'):
            missing.append((kind, dict(data)))

    ident = RealWinBackend().identity(hwnd)
    if not ident:
        print('창의 프로세스를 읽지 못함')
        return 1
    pid = ident[0]
    backend = cap.make_backend('wgc', hwnd=hwnd)
    capture = cap.CaptureThread(backend, emit=emit)
    present = PresentMonSource(pid, emit, default_clock, session_name=f'sqa-smoke-{pid}')
    result = {'started_utc': datetime.now(timezone.utc).isoformat(), 'args': vars(args), 'phases': {}}
    depth = detector = None
    try:
        present.start()
        capture.start()
        bb = Blackboard()
        for phase in ('base', 'depth', 'both'):
            if phase == 'depth':
                depth = DepthPerception(capture, bb, hz=dcfg['hz'], strips=dcfg['strips'],
                                        hfov_deg=dcfg.get('hfov_deg', 80), model_name=dcfg['model'],
                                        short_side=dcfg['short_side'], grid=dcfg.get('grid', GRID),
                                        fp16=dcfg.get('fp16', True))
                depth.start()
            if phase == 'both':
                detector = DetectorPerception(capture, bb, {'model_dir': args.model, 'hfov_deg': 80, 'hz': args.hz,
                                                            'threshold': args.threshold,
                                                            'input': [args.input, args.input], 'cuda_graph': False})
                detector.start()
            for part in (depth, detector):               # 적재·그래프 잡기가 끝난 뒤부터 잰다(최대 90초)
                waited = time.monotonic()
                while part is not None and part.available and part.stats()['processed'] == 0 and time.monotonic() - waited < 90:
                    time.sleep(0.5)
            began, began_utc = time.monotonic(), datetime.now(timezone.utc).isoformat()
            vram, counts = [], []
            while time.monotonic() - began < SETTLE_S + args.seconds:
                time.sleep(2.0)
                vram.append(vram_mb())
                if detector is not None and bb.get('targets') is not None:
                    counts.append(len(bb.get('targets')['items']))
            window = [w for w in perf if w['wall'] >= began + SETTLE_S]
            info = {'began_utc': began_utc, 'ended_utc': datetime.now(timezone.utc).isoformat(),
                    'game': summarize(window), 'vram_total_mb_max': max((v for v in vram if v), default=None),
                    'depth': depth.stats() if depth else None, 'detector': detector.stats() if detector else None}
            if counts:
                info['targets_per_read_mean'] = statistics.mean(counts)
            result['phases'][phase] = info
            print(phase, json.dumps(info, ensure_ascii=False), flush=True)
    finally:
        for part in (detector, depth, capture, present, backend):
            if part is not None:
                getattr(part, 'stop', getattr(part, 'close', lambda: None))()
        result['capture'] = capture.stats()
        result['missing'] = missing[:20]
        base = result['phases'].get('base', {}).get('game', {}).get('ft_p95_ms')
        for name in ('depth', 'both'):
            p95 = result['phases'].get(name, {}).get('game', {}).get('ft_p95_ms')
            if base and p95:
                result['phases'][name]['game_p95_worse_pct'] = (p95 / base - 1.0) * 100.0
        Path(args.out).write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding='utf-8')
        print('written', args.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
