"""빠른 지각. 10 Hz로 최신 프레임을 관측(상태, 신뢰도, 신호)으로 바꾼다. 느린 모델은 부르지 않는다."""
from __future__ import annotations

import threading
from collections import deque
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Optional

import numpy as np

from agent.contracts import SELF_MOTION, Clock, Emit, FrameSource, Observation, default_clock, null_emit
from agent.perception import signals as sg

_HSV_TLS = threading.local()


@contextmanager
def hsv_frame_scope(image: np.ndarray) -> Iterator[None]:
    """Scope a 1-frame thread-local RGB->HSV + detector memo cache across detectors on the same immutable frame."""
    prev = getattr(_HSV_TLS, 'entry', None)
    _HSV_TLS.entry = [image, None, {}]
    try:
        yield
    finally:
        _HSV_TLS.entry = prev


def rgb_to_hsv_cached(image_rgb: np.ndarray) -> np.ndarray:
    """Return full-frame OpenCV HSV uint8 array, reusing the scoped conversion inside FastPerception."""
    import cv2

    entry = getattr(_HSV_TLS, 'entry', None)
    if entry is not None and entry[0] is image_rgb:
        cached = entry[1]
        if cached is None:
            cached = cv2.cvtColor(np.ascontiguousarray(image_rgb[..., :3]), cv2.COLOR_RGB2HSV)
            cached.setflags(write=False)
            entry[1] = cached
        return cached
    return cv2.cvtColor(np.ascontiguousarray(image_rgb[..., :3]), cv2.COLOR_RGB2HSV)

def frame_combat_active() -> bool:
    """Return False inside FastPerception when the game card tracks 'combat' and combat is inactive."""
    entry = getattr(_HSV_TLS, 'entry', None)
    if entry is None:
        return True
    val = entry[2].get('combat_active')
    return True if val is None else bool(val)


_STAGES = ('grab', 'signals', 'classify', 'publish', 'total')
_WINDOW = 600  # 단계별로 최근 이만큼의 시간을 남긴다


def _plain(value: Any) -> Any:
    """JSON으로 직렬화되는 파이썬 값으로 바꾼다. numpy 스칼라와 배열도 변환한다."""
    if isinstance(value, np.generic):  # np.float64는 float의 하위 클래스라 먼저 걸러야 한다
        return value.item()
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    return str(value)


class FastPerception:
    """최신 프레임에서 신호와 상태를 계산해 on_observation으로 넘긴다.

    step()은 소스·분류기·추가 신호·콜백의 예외를 밖으로 던지지 않고 오류 수만 센다.
    분류기가 실패한 프레임은 관측 없이 None이다(프레임은 처리한 것으로 친다).
    콜백이 실패해도 관측은 돌려준다.
    Observation.t_ns는 프레임의 t_ns다. extra_signals의 값은 기본 신호를 덮어쓸 수 있다.
    motion_roi(GameCard.motion_roi())가 있으면 self_motion 신호를 더한다: 64x36 회색조 썸네일(sg.SELF_MOTION_SIZE)의
    칸 중 include에서 exclude를 뺀 칸의 칸별 변화(mean 또는 median). 앞 프레임이 없으면 0, 남는 칸이 없으면 신호를 내지 않는다.
    없으면(None) 신호도 동작도 그대로다.
    """

    def __init__(self, source: FrameSource, classifier: Any,
                 on_observation: Callable[[Observation], None],
                 clock: Clock = default_clock, emit: Emit = null_emit,
                 hz: float = 10, event_hz: float = 2,
                 extra_signals: Optional[list[Callable[[np.ndarray], dict]]] = None,
                 motion_roi: Optional[dict] = None) -> None:
        if hz <= 0:
            raise ValueError('hz는 0보다 커야 한다')
        self._source = source
        self._classifier = classifier
        self._on_observation = on_observation
        self._clock = clock
        self._emit = emit
        self._period_ns = int(1e9 / hz)
        self._event_period_ns = int(1e9 / event_hz) if event_hz > 0 else None
        self._extra = list(extra_signals or [])
        self._lock = threading.RLock()
        self._last_frame_id: Optional[int] = None
        self._prev_thumb: Optional[np.ndarray] = None
        self._self_stat = (motion_roi or {}).get('stat', 'mean')
        self._self_mask: Optional[np.ndarray] = None
        if motion_roi is not None:
            shape = (sg.SELF_MOTION_SIZE[1], sg.SELF_MOTION_SIZE[0])
            self._self_mask = sg.cell_mask(shape, motion_roi.get('include', [0.0, 0.0, 1.0, 1.0]),
                                           motion_roi.get('exclude', []))
        self._prev_self_thumb: Optional[np.ndarray] = None
        self._has_combat_signal: bool = False
        self._last_combat: bool = False
        self._last_event_ns: Optional[int] = None
        self._processed = 0
        self._errors = 0
        self._last_error: Optional[str] = None
        self._times: dict[str, deque] = {s: deque(maxlen=_WINDOW) for s in _STAGES}
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------ 한 걸음

    def _fail(self, ex: BaseException) -> None:
        with self._lock:
            self._errors += 1
            self._last_error = f'{type(ex).__name__}: {ex}'

    def _compute_signals(self, image: np.ndarray) -> dict[str, Any]:
        # v5.31 L1: single full-frame INTER_AREA downscale (64x36 -> 32x18 -> 8x8) avoids 3x full-frame PIL resizes
        if self._self_mask is not None:
            self_u8 = sg._resize_gray_u8(image, sg.SELF_MOTION_SIZE)
            self_thumb = self_u8.astype(np.float32) * np.float32(1.0 / 255.0)
            thumb_u8 = sg._resize_gray_u8(self_u8, (32, 18))
            thumb = thumb_u8.astype(np.float32) * np.float32(1.0 / 255.0)
            place = sg.place_fingerprint_from_gray(self_u8)
        else:
            thumb_u8 = sg._resize_gray_u8(image, (32, 18))
            thumb = thumb_u8.astype(np.float32) * np.float32(1.0 / 255.0)
            self_thumb = None
            place = sg.place_fingerprint_from_gray(thumb_u8)
        fx, fy = sg.flow_bias(self._prev_thumb, thumb)
        out: dict[str, Any] = {
            'motion': sg.motion(self._prev_thumb, thumb),
            'dark': sg.darkness(thumb),
            'letterbox': sg.letterbox(image),
            'place': place,
            'flow_x': fx,
            'flow_y': fy,
        }
        self._prev_thumb = thumb
        if self._self_mask is not None and self_thumb is not None:
            value = sg.masked_motion(self._prev_self_thumb, self_thumb, self._self_mask, self._self_stat)
            self._prev_self_thumb = self_thumb
            if value is not None:
                out[SELF_MOTION] = value
        with hsv_frame_scope(image):
            memo = _HSV_TLS.entry[2]
            if self._has_combat_signal:
                memo['combat_active'] = self._last_combat
            for fn in self._extra:
                try:
                    sig_part = fn(image)
                    out.update(sig_part)
                    if 'combat' in sig_part:
                        self._has_combat_signal = True
                        cur_c = bool(sig_part['combat'])
                        memo['combat_active'] = cur_c or self._last_combat
                except Exception as ex:
                    self._fail(ex)
            if self._has_combat_signal and 'combat' in out:
                self._last_combat = bool(out['combat'])
        return {k: _plain(v) for k, v in out.items()}

    def step(self) -> Optional[Observation]:
        """새 프레임이 있으면 관측을 만들어 콜백을 부르고 돌려준다. 없거나 이미 처리한 프레임이면 None."""
        with self._lock:
            t_start = self._clock()
            try:
                frame = self._source.latest()
            except Exception as ex:
                self._fail(ex)
                return None
            if frame is None or frame.frame_id == self._last_frame_id:
                return None
            self._last_frame_id = frame.frame_id
            t_grab = self._clock()
            try:
                signals = self._compute_signals(frame.image)
            except Exception as ex:
                self._fail(ex)
                return None
            t_sig = self._clock()
            try:
                state, conf = self._classifier.predict(frame.image, dict(signals))
                state = str(state)
                conf = min(1.0, max(0.0, float(conf)))
            except Exception as ex:
                self._fail(ex)
                return None
            t_cls = self._clock()

            obs = Observation(frame.t_ns, frame.frame_id, state, conf, signals)
            self._publish(obs, t_start)
            t_end = self._clock()
            self._processed += 1
            for name, a, b in (('grab', t_start, t_grab), ('signals', t_grab, t_sig),
                               ('classify', t_sig, t_cls), ('publish', t_cls, t_end),
                               ('total', t_start, t_end)):
                self._times[name].append((b - a) / 1e6)
            return obs

    def _publish(self, obs: Observation, now_ns: int) -> None:
        """사건 표본을 내고 콜백을 부른다. 실패는 오류 수로만 남긴다."""
        period = self._event_period_ns
        if period is not None and (self._last_event_ns is None or now_ns - self._last_event_ns >= period):
            self._last_event_ns = now_ns
            try:
                self._emit('perception', 'observation', {
                    'frame_id': obs.frame_id, 'state': obs.state,
                    'confidence': obs.confidence, 'signals': dict(obs.signals)})
            except Exception as ex:
                self._fail(ex)
        try:
            self._on_observation(obs)
        except Exception as ex:
            self._fail(ex)

    # ------------------------------------------------------------ 스레드

    def start(self) -> None:
        """hz로 step()을 도는 스레드를 시작한다. 이미 돌고 있으면 아무것도 하지 않는다."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name='fast-perception', daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        self._stop.set()
        t = self._thread
        if t is not None and t is not threading.current_thread():
            t.join(timeout)

    def _run(self) -> None:
        wait_next = getattr(self._source, 'wait_next', None)
        while not self._stop.is_set():
            began = self._clock()
            errs_before = self._errors
            obs = None
            try:
                obs = self.step()
            except Exception as ex:  # step이 스스로 못 잡은 예외에도 스레드는 산다
                self._fail(ex)
            elapsed = self._clock() - began
            if self._errors == errs_before and callable(wait_next):
                if obs is not None:
                    min_rem = (int(self._period_ns * 0.95) - elapsed) / 1e9
                    if min_rem > 0.0:
                        self._stop.wait(min_rem)
                    wait_rem = (self._period_ns - (self._clock() - began)) / 1e9
                    timeout_s = min(0.05, max(0.005, wait_rem))
                else:
                    timeout_s = min(0.05, max(0.005, self._period_ns / 1e9))
                if not self._stop.is_set():
                    nxt = wait_next(self._last_frame_id, timeout_s)
                    rem_s = (self._period_ns - (self._clock() - began)) / 1e9
                    if (nxt is None or nxt.frame_id == self._last_frame_id) and rem_s > 0.0:
                        self._stop.wait(rem_s)
            else:
                rem_s = (self._period_ns - elapsed) / 1e9
                if rem_s > 0.0:
                    self._stop.wait(rem_s)

    # ------------------------------------------------------------ 통계

    def stats(self) -> dict[str, Any]:
        """처리 수, 오류 수, 단계별 시간(ms) p50·p95."""
        with self._lock:
            stages = {}
            for name, times in self._times.items():
                if times:
                    p50, p95 = np.percentile(list(times), [50, 95])
                    stages[name] = {'n': len(times), 'p50_ms': float(p50), 'p95_ms': float(p95)}
                else:
                    stages[name] = {'n': 0, 'p50_ms': 0.0, 'p95_ms': 0.0}
            return {'processed': self._processed, 'errors': self._errors,
                    'last_error': self._last_error, 'stages': stages}
