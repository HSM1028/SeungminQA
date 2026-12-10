"""느린 지각. 2 Hz쯤으로 화면의 글자 영역을 읽어 블랙보드 `text`에 쓴다.

BT 틱은 이 스레드를 기다리지 않는다. 잎은 다음 틱에 블랙보드에서 읽는다.
bb['text'] = {영역: {'text': 정규화한 글자, 'raw': 원문, 't_ns': 프레임 시각}} (통째로 바꿔 쓴다).
"""
from __future__ import annotations

import re
import threading
from collections import deque
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from agent.contracts import Blackboard, Clock, Emit, FrameSource, default_clock, null_emit
from agent.perception import signals as sg
from agent.perception.ocr import OcrUnavailable, normalize, prepare_bright_strokes

_WORD_RE = re.compile(r'[a-zA-Z0-9]+')

_WINDOW = 200  # OCR 시간은 최근 이만큼만 남긴다


class SlowPerception:
    """최신 프레임의 글자 영역을 OCR로 읽는다.

    rois는 이름 → 비율 좌표 [x0, y0, x1, y1]. ocr는 read(image) -> str을 가진 것이고,
    None이거나 OcrUnavailable을 던지면 available이 False가 되어 글자 없이 계속 돈다.
    step()은 OCR 예외를 밖으로 던지지 않고 오류 수만 센다.
    """

    def __init__(self, source: FrameSource, rois: Mapping[str, Sequence[float]], ocr: Any,
                 bb: Blackboard, clock: Clock = default_clock, emit: Emit = null_emit,
                 hz: float = 2.0) -> None:
        if hz <= 0:
            raise ValueError('hz는 0보다 커야 한다')
        self._source = source
        self._rois = {str(k): list(v) for k, v in dict(rois or {}).items()}
        self._ocr = ocr
        self._bb = bb
        self._clock = clock
        self._emit = emit
        self._period_ns = int(1e9 / hz)
        self._lock = threading.RLock()
        self._last_frame_id: Optional[int] = None
        self._text: dict[str, dict] = {}
        self._processed = 0
        self._errors = 0
        self._last_error: Optional[str] = None
        self._available = ocr is not None
        self._times: deque = deque(maxlen=_WINDOW)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    @property
    def available(self) -> bool:
        return self._available

    def _fail(self, ex: BaseException) -> None:
        self._errors += 1
        self._last_error = f'{type(ex).__name__}: {ex}'

    # ------------------------------------------------------------ 한 걸음

    def step(self) -> Optional[dict]:
        """새 프레임이 있으면 영역마다 읽어 블랙보드에 쓰고, 쓴 값을 돌려준다. 건너뛰면 None."""
        with self._lock:
            if not self._rois or not self._available:
                return None
            try:
                frame = self._source.latest()
            except Exception as ex:
                self._fail(ex)
                return None
            if frame is None or frame.frame_id == self._last_frame_id:
                return None
            self._last_frame_id = frame.frame_id
            fresh: dict[str, dict] = dict(self._text)
            changed: list[tuple[str, str, float]] = []
            for name, rect in self._rois.items():
                began = self._clock()
                errors_before = getattr(self._ocr, 'errors', 0)
                try:
                    crop = sg.roi(np.asarray(frame.image), rect)
                    raw = str(self._ocr.read(crop))
                    if (
                        getattr(self._ocr, 'errors', 0) == errors_before
                        and getattr(self._ocr, 'preprocess', False) is True
                        and callable(getattr(self._ocr, 'read_prepared', None))
                        and crop.ndim >= 2 and crop.shape[0] >= 10 and crop.shape[1] >= 20
                    ):
                        words = _WORD_RE.findall(raw)
                        longest = max((len(w) for w in words), default=0)
                        if longest < 3:
                            alt_img = prepare_bright_strokes(crop)
                            if alt_img is not None:
                                alt_raw = str(self._ocr.read_prepared(alt_img))
                                if getattr(self._ocr, 'errors', 0) == errors_before:
                                    alt_words = _WORD_RE.findall(alt_raw)
                                    alt_longest = max((len(w) for w in alt_words), default=0)
                                    if (alt_longest, sum(len(w) for w in alt_words)) > (longest, sum(len(w) for w in words)):
                                        raw = alt_raw
                except OcrUnavailable:
                    self._available = False
                    break
                except Exception as ex:
                    self._fail(ex)
                    continue                      # 실패한 영역은 지난 값을 그대로 둔다(곧 낡는다)
                if getattr(self._ocr, 'errors', 0) > errors_before:
                    self._errors += 1            # OCR이 스스로 센 실패(시간 초과 등)도 같다
                    self._last_error = str(getattr(self._ocr, 'last_error', None))
                    continue
                ms = (self._clock() - began) / 1e6
                self._times.append(ms)
                text = normalize(raw)
                before = (self._text.get(name) or {}).get('text', '')
                fresh[name] = {'text': text, 'raw': raw, 't_ns': frame.t_ns}
                if text != before:
                    changed.append((name, text, ms))
            self._text = fresh
            self._bb.set('text', {k: dict(v) for k, v in fresh.items()})
            self._processed += 1
            for name, text, ms in changed:
                try:
                    self._emit('perception', 'text_read', {'roi': name, 'text': text, 'ms': ms})
                except Exception as ex:
                    self._fail(ex)
            return fresh

    # ------------------------------------------------------------ 스레드

    def start(self) -> None:
        """hz로 step()을 도는 스레드를 시작한다. 읽을 수 없거나 영역이 없거나 이미 돌면 시작하지 않는다."""
        if not self._available or not self._rois:
            return
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name='slow-perception', daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        t = self._thread
        if t is not None and t is not threading.current_thread():
            t.join(timeout)
        if t is None or not t.is_alive():
            close_fn = getattr(self._ocr, 'close', None)
            if callable(close_fn):
                close_fn()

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

    def stats(self) -> dict[str, Any]:
        with self._lock:
            times = list(self._times)
            p50, p95 = (np.percentile(times, [50, 95]) if times else (0.0, 0.0))
            return {'processed': self._processed, 'errors': self._errors,
                    'last_error': self._last_error, 'available': self._available,
                    'ocr_p50_ms': float(p50), 'ocr_p95_ms': float(p95)}
