"""장소 지각. 따로 도는 스레드가 화면 프레임에서 DINOv2 장면 서술자(패치 평균, L2 정규화)를 뽑아 블랙보드 `place_vec`에 쓴다.

BT 틱은 이 스레드를 기다리지 않는다. 소비자(틱 스레드의 MapMonitor)는 다음 틱에 블랙보드에서 읽는다.
bb['place_vec'] = {'t_ns': 프레임 시각, 'frame_id': int, 'vec': float32 (D,), 노름 1} (통째로 바꿔 쓴다).

프레임은 녹화기와 같은 JPEG 손실을 한 번 거친 뒤 인코더 입력으로 바꾼다. 재생에서 고른 문턱이 JPEG 프레임 기준이기 때문이다.
torch와 timm은 encoder.load_encoder 안에서만 늦게 가져온다. 이 모듈을 가져오는 것만으로는 올라오지 않는다.
"""
from __future__ import annotations

import sys
import threading
import time
from collections import deque
from typing import Any, Optional

import numpy as np

from agent.contracts import Blackboard, Clock, FrameSource, default_clock
from agent.perception import encoder

_WINDOW = 200  # 한 걸음 시간은 최근 이만큼만 남긴다


class PlacePerception:
    """최신 프레임에 장면 인코더를 돌려 서술자를 블랙보드 `place_vec`에 쓴다.

    encode는 (N, 224, 224, 3) uint8 -> {'cls': (N, D), 'mean': (N, D)}인 호출 가능 객체다(시험용 주입).
    None이면 처음 step()(곧 스레드 안)에서 encoder.load_encoder(encoder_name)으로 올린다.
    올리다 어떤 예외가 나도 available이 False가 되고 다시 시도하지 않는다. 그 뒤로 step()은 None,
    start()는 스레드를 시작하지 않는다. step()은 그 밖의 예외를 밖으로 던지지 않고 오류 수만 센다.
    """

    # hz 기본값 2.76은 녹화 재생에서 장면을 넣던 간격(중앙값 362 ms)과 맞춘 값이다.
    # LoopConfig.confirm이 "연속 호출 수"라서 호출 빈도가 달라지면 그 숫자의 뜻이 달라진다.
    def __init__(self, source: FrameSource, bb: Blackboard, encoder_name: str = 'dinov2_vitb14',
                 hz: float = 2.76, clock: Clock = default_clock, encode: Any = None) -> None:
        if hz <= 0:
            raise ValueError('hz는 0보다 커야 한다')
        self._source = source
        self._bb = bb
        self._encoder_name = encoder_name
        self._encode = encode
        self._owns_encoder = encode is None
        self._load_attempted = encode is not None
        self._load_ms: Optional[float] = None
        self._clock = clock
        self._period_ns = int(1e9 / hz)
        self._lock = threading.RLock()
        self._last_frame_id: Optional[int] = None
        self._processed = 0
        self._errors = 0
        self._last_error: Optional[str] = None
        self._available = True
        self._times: deque = deque(maxlen=_WINDOW)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    @property
    def available(self) -> bool:
        return self._available

    def _fail(self, ex: BaseException) -> None:
        self._errors += 1
        self._last_error = f'{type(ex).__name__}: {ex}'

    def _load(self) -> None:
        """인코더를 한 번만 올린다. 실패하면 available을 끄고 다시 시도하지 않는다."""
        self._load_attempted = True
        began = time.perf_counter()
        try:
            self._encode = encoder.load_encoder(self._encoder_name)
        except Exception as ex:
            self._available = False
            self._last_error = f'{type(ex).__name__}: {ex}'
            return
        self._load_ms = (time.perf_counter() - began) * 1000

    # ------------------------------------------------------------ 한 걸음

    def step(self) -> Optional[dict]:
        """새 프레임이 있으면 서술자를 뽑아 블랙보드에 쓰고, 쓴 값을 돌려준다. 건너뛰면 None."""
        with self._lock:
            if not self._load_attempted:
                self._load()
            if not self._available:
                return None
            try:
                frame = self._source.latest()
            except Exception as ex:
                self._fail(ex)
                return None
            if frame is None or frame.frame_id == self._last_frame_id:
                return None
            self._last_frame_id = frame.frame_id
            began = self._clock()
            try:
                arr = encoder.jpeg_roundtrip(np.asarray(frame.image))
                batch = encoder.encoder_input(arr)[None]
                mean = np.asarray(self._encode(batch)['mean'])
                if not np.isfinite(mean).all():
                    raise ValueError('서술자에 유한하지 않은 값이 있다')
                vec = encoder.normalize_rows(mean)[0]
            except Exception as ex:
                self._fail(ex)
                return None
            self._times.append((self._clock() - began) / 1e6)
            place = {'t_ns': int(frame.t_ns), 'frame_id': int(frame.frame_id), 'vec': vec}
            self._bb.set('place_vec', place)
            self._processed += 1
            return place

    # ------------------------------------------------------------ 스레드

    def start(self) -> None:
        """hz로 step()을 도는 스레드를 시작한다. 쓸 수 없거나 이미 돌면 시작하지 않는다."""
        if not self._available:
            return
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name='place-perception', daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        t = self._thread
        if t is not None and t is not threading.current_thread():
            t.join(timeout)

    def _run(self) -> None:
        while not self._stop.is_set() and self._available:
            began = self._clock()
            try:
                self.step()
            except Exception as ex:  # step이 스스로 못 잡은 예외에도 스레드는 산다
                with self._lock:
                    self._fail(ex)
            elapsed = self._clock() - began
            self._stop.wait(max(0.0, (self._period_ns - elapsed) / 1e9))

    # ------------------------------------------------------------ 통계

    def _vram_peak_mb(self) -> Optional[float]:
        """스스로 올린 인코더일 때만 GPU 메모리 최고치(MiB)를 낸다. 못 읽으면 None."""
        if not self._owns_encoder or self._encode is None:
            return None
        try:
            torch = sys.modules.get('torch')
            if torch is None:
                import torch
            return float(torch.cuda.max_memory_allocated() / 2**20)
        except Exception:
            return None

    def stats(self) -> dict[str, Any]:
        with self._lock:
            times = list(self._times)
            p50, p95 = (np.percentile(times, [50, 95]) if times else (0.0, 0.0))
            return {'processed': self._processed, 'errors': self._errors,
                    'last_error': self._last_error, 'available': self._available,
                    'load_ms': self._load_ms, 'ms_p50': float(p50), 'ms_p95': float(p95),
                    'vram_peak_mb': self._vram_peak_mb()}
