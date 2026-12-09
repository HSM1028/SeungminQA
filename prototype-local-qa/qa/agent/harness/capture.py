"""화면 캡처: 백엔드(GDI, DXGI, WGC)와 30 Hz 상주 캡처 스레드.

백엔드 패키지(dxcam, windows_capture)는 생성자 안에서 지연 import한다.
이미지는 H x W x 3 uint8 RGB numpy 배열이다.
"""
from __future__ import annotations

import contextlib
import importlib.util
import math
import sys
import threading
from collections import deque
from typing import Callable, Optional, Protocol

from agent.contracts import Clock, Emit, Frame, default_clock, null_emit

Rect = tuple[int, int, int, int]
"""화면 좌표 (left, top, right, bottom)."""

_PER_MONITOR_AWARE_V2 = -4  # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2
_DWMWA_EXTENDED_FRAME_BOUNDS = 9


# ---------------------------------------------------------------- Win32 좌표

_user32_cache = None


def _user32():
    """argtypes를 지정한 user32. 다른 모듈의 ctypes 설정과 섞이지 않게 전용 인스턴스를 쓴다."""
    global _user32_cache
    if _user32_cache is None:
        import ctypes
        from ctypes import wintypes
        u = ctypes.WinDLL('user32', use_last_error=True)
        u.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
        u.GetClientRect.restype = wintypes.BOOL
        u.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
        u.ClientToScreen.restype = wintypes.BOOL
        u.GetSystemMetrics.argtypes = [ctypes.c_int]
        u.GetSystemMetrics.restype = ctypes.c_int
        u.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
        u.FindWindowW.restype = wintypes.HWND
        if hasattr(u, 'SetThreadDpiAwarenessContext'):
            u.SetThreadDpiAwarenessContext.argtypes = [ctypes.c_void_p]
            u.SetThreadDpiAwarenessContext.restype = ctypes.c_void_p
        if hasattr(u, 'SetProcessDpiAwarenessContext'):
            u.SetProcessDpiAwarenessContext.argtypes = [ctypes.c_void_p]
            u.SetProcessDpiAwarenessContext.restype = ctypes.c_int
        _user32_cache = u
    return _user32_cache


@contextlib.contextmanager
def _physical_pixels():
    """이 스레드에서만 잠시 per-monitor DPI 인식으로 바꿔 물리 픽셀 좌표를 받는다."""
    u = _user32()
    prev = None
    if hasattr(u, 'SetThreadDpiAwarenessContext'):
        prev = u.SetThreadDpiAwarenessContext(_PER_MONITOR_AWARE_V2)
    try:
        yield
    finally:
        if prev:
            u.SetThreadDpiAwarenessContext(prev)


def enable_dpi_awareness() -> bool:
    """프로세스를 per-monitor DPI 인식으로 만든다. 이미 정해졌거나 지원하지 않으면 False.

    GdiBackend(PIL)와 GetSystemMetrics는 프로세스 설정을 따르므로 실행 초기에 한 번 부른다.
    """
    u = _user32()
    if not hasattr(u, 'SetProcessDpiAwarenessContext'):
        return False
    return bool(u.SetProcessDpiAwarenessContext(_PER_MONITOR_AWARE_V2))


def client_rect_of(hwnd: int) -> Rect:
    """창 클라이언트 영역의 화면 좌표 (left, top, right, bottom). 물리 픽셀 기준."""
    import ctypes
    from ctypes import wintypes
    u = _user32()
    rect = wintypes.RECT()
    origin = wintypes.POINT(0, 0)
    with _physical_pixels():
        if not u.GetClientRect(hwnd, ctypes.byref(rect)):
            raise OSError(f'GetClientRect 실패: hwnd={hwnd}')
        if not u.ClientToScreen(hwnd, ctypes.byref(origin)):
            raise OSError(f'ClientToScreen 실패: hwnd={hwnd}')
    if rect.right <= 0 or rect.bottom <= 0:
        raise ValueError(f'클라이언트 영역이 비었다(최소화?): hwnd={hwnd}')
    return (origin.x, origin.y, origin.x + rect.right, origin.y + rect.bottom)


def primary_screen_rect() -> Rect:
    """주 모니터 전체의 화면 좌표. 주 모니터는 (0, 0)에서 시작한다."""
    u = _user32()
    with _physical_pixels():
        return (0, 0, u.GetSystemMetrics(0), u.GetSystemMetrics(1))


def find_window(title: str) -> int:
    """창 제목이 정확히 일치하는 최상위 창의 hwnd. 없으면 0."""
    return int(_user32().FindWindowW(None, title) or 0)


# ---------------------------------------------------------------- 백엔드

class CaptureBackend(Protocol):
    name: str

    def grab(self) -> Optional['numpy.ndarray']:  # noqa: F821
        """H x W x 3 uint8 RGB. None은 화면이 바뀌지 않았다는 뜻."""

    def close(self) -> None:
        """자원을 푼다."""


class GdiBackend:
    """PIL ImageGrab. 항상 새 이미지를 준다(변화 감지 없음). 대체용."""
    name = 'gdi'

    def __init__(self, rect_fn: Callable[[], Rect]) -> None:
        from PIL import ImageGrab  # 지연 import
        self._grab = ImageGrab.grab
        self._rect_fn = rect_fn

    def grab(self):
        import numpy as np
        im = self._grab(bbox=self._rect_fn(), all_screens=True)
        return np.asarray(im.convert('RGB'))

    def close(self) -> None:
        pass


class DxcamBackend:
    """dxcam(DXGI Desktop Duplication). 새 프레임이 없으면 None.

    영역은 주 모니터 원점(0, 0) 기준이다. 출력 크기를 넘는 부분은 잘라낸다.
    """
    name = 'dxcam'

    def __init__(self, rect_fn: Callable[[], Rect]) -> None:
        import dxcam  # 지연 import
        self._rect_fn = rect_fn
        self._cam = dxcam.create(output_color='RGB')

    def grab(self):
        left, top, right, bottom = self._rect_fn()
        left, top = max(0, left), max(0, top)
        right, bottom = min(self._cam.width, right), min(self._cam.height, bottom)
        if right <= left or bottom <= top:
            raise ValueError(f'캡처 영역이 화면 밖이다: {self._rect_fn()}')
        return self._cam.grab(region=(left, top, right, bottom))

    def close(self) -> None:
        self._cam.release()


def _bgra_to_rgb(raw):
    """WGC 콜백이 복사한 raw BGRA/BGR 슬라이스를 연속 RGB uint8 배열로 바꾼다."""
    import numpy as np
    arr = np.asarray(raw)
    if arr.ndim == 3 and arr.shape[2] in (3, 4):
        try:
            import cv2
            code = cv2.COLOR_BGRA2RGB if arr.shape[2] == 4 else cv2.COLOR_BGR2RGB
            return cv2.cvtColor(arr, code)
        except Exception:
            pass
    return np.ascontiguousarray(arr[:, :, 2::-1])


class WgcBackend:
    """windows-capture(Windows Graphics Capture). 콜백이 최신 프레임을 보관하고 grab()이 돌려준다.

    hwnd와 window_name이 모두 None이면 라이브러리 기본(주 모니터)을 잡는다.
    hwnd를 주면 창 전체(제목 표시줄 포함)에서 클라이언트 영역만 잘라낸다(crop_client).
    """
    name = 'wgc'
    CROP_CACHE_NS = 1_000_000_000

    def __init__(self, hwnd: Optional[int] = None, window_name: Optional[str] = None,
                 *, crop_client: bool = True, clock: Clock = default_clock) -> None:
        from windows_capture import WindowsCapture  # 지연 import
        self._hwnd = hwnd
        self._crop_client = crop_client and hwnd is not None
        self._clock = clock
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._latest = None
        self._latest_t_ns: Optional[int] = None
        self._crop_cache: Optional[tuple[int, int, int, tuple[int, int, int, int]]] = None
        self._seq = 0
        self._served = 0
        self._error: Optional[BaseException] = None
        self._closed = False
        self._cap = WindowsCapture(cursor_capture=False, draw_border=False,
                                   window_name=window_name, window_hwnd=hwnd)

        @self._cap.event
        def on_frame_arrived(frame, control):
            self._on_frame(frame)

        @self._cap.event
        def on_closed():
            with self._cond:
                self._closed = True
                self._cond.notify_all()

        self._control = self._cap.start_free_threaded()

    def _crop_box(self, width: int, height: int, now_ns: Optional[int] = None):
        """프레임 안에서 클라이언트 영역의 (x0, y0, x1, y1). 못 구하면 전체. 1초 캐시."""
        full = (0, 0, width, height)
        if not self._crop_client:
            return full
        ts = self._clock() if now_ns is None else now_ns
        cached = self._crop_cache
        if cached is not None and cached[0] == width and cached[1] == height and 0 <= ts - cached[2] < self.CROP_CACHE_NS:
            return cached[3]
        try:
            import ctypes
            from ctypes import wintypes
            frame = wintypes.RECT()
            with _physical_pixels():
                hr = ctypes.windll.dwmapi.DwmGetWindowAttribute(
                    wintypes.HWND(self._hwnd), _DWMWA_EXTENDED_FRAME_BOUNDS,
                    ctypes.byref(frame), ctypes.sizeof(frame))
                if hr != 0:
                    return full
                cl, ct, cr, cb = client_rect_of(self._hwnd)
            x0, y0 = max(0, cl - frame.left), max(0, ct - frame.top)
            x1, y1 = min(width, cr - frame.left), min(height, cb - frame.top)
            box = (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else full
            self._crop_cache = (width, height, ts, box)
            return box
        except Exception:
            return full

    def _on_frame(self, frame) -> None:
        """콜백 스레드. 버퍼는 콜백이 끝나면 무효이므로 raw 슬라이스만 복사하고 RGB 변환은 grab()으로 미룬다."""
        import numpy as np
        arrived_ns = self._clock()
        try:
            buf = frame.frame_buffer
            x0, y0, x1, y1 = self._crop_box(buf.shape[1], buf.shape[0], arrived_ns)
            raw = np.array(buf[y0:y1, x0:x1], copy=True)
            with self._cond:
                self._latest = raw
                self._latest_t_ns = arrived_ns
                self._seq += 1
                self._cond.notify_all()
        except Exception as exc:
            with self._cond:
                self._error = exc
                self._cond.notify_all()

    def grab_stamped(self) -> tuple[Any, Optional[int]]:
        with self._cond:
            if self._error is not None:
                exc, self._error = self._error, None
                raise exc
            if self._seq != self._served:
                self._served = self._seq
                raw = self._latest
                t_ns = self._latest_t_ns
            elif self._closed:
                raise RuntimeError('WGC 캡처가 닫혔다(창이 닫혔거나 중단됨)')
            else:
                return None, None
        return (_bgra_to_rgb(raw) if raw is not None else None), t_ns

    def grab(self):
        image, _ = self.grab_stamped()
        return image

    def wait_for_frame(self, timeout_s: float) -> bool:
        """새 콜백 프레임(또는 종료·오류)이 올 때까지 최대 timeout_s초 기다린다."""
        with self._cond:
            if self._seq != self._served or self._closed or self._error is not None:
                return True
            if timeout_s <= 0:
                return False
            self._cond.wait(timeout_s)
            return self._seq != self._served or self._closed or self._error is not None

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        try:
            self._control.stop()
        except Exception:
            pass


def _module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def available_backends() -> list[str]:
    """이 환경에서 쓸 수 있는 백엔드 이름. import하지 않고 설치 여부만 본다."""
    if sys.platform != 'win32':
        return []
    found = []
    if _module_available('dxcam'):
        found.append('dxcam')
    if _module_available('windows_capture'):
        found.append('wgc')
    if _module_available('PIL'):
        found.append('gdi')
    return found


def make_backend(name: str, *, hwnd: Optional[int] = None,
                 rect_fn: Optional[Callable[[], Rect]] = None,
                 window_name: Optional[str] = None) -> CaptureBackend:
    """이름으로 백엔드를 만든다. gdi, dxcam은 rect_fn(없으면 hwnd), wgc는 hwnd 또는 window_name이 필요하다."""
    if name in ('gdi', 'dxcam'):
        if rect_fn is None:
            if hwnd is None:
                raise ValueError(f'{name} 백엔드는 rect_fn 또는 hwnd가 필요하다')
            rect_fn = lambda: client_rect_of(hwnd)  # noqa: E731
        return GdiBackend(rect_fn) if name == 'gdi' else DxcamBackend(rect_fn)
    if name == 'wgc':
        if hwnd is None and window_name is None:
            raise ValueError('wgc 백엔드는 hwnd 또는 window_name이 필요하다')
        return WgcBackend(hwnd=hwnd, window_name=window_name)
    raise ValueError(f'알 수 없는 캡처 백엔드: {name}')


# ---------------------------------------------------------------- 캡처 스레드

def _percentile(sorted_values: list[float], q: float) -> Optional[float]:
    """최근접 순위 백분위. 값이 없으면 None."""
    if not sorted_values:
        return None
    idx = max(0, min(len(sorted_values) - 1, math.ceil(q * len(sorted_values)) - 1))
    return sorted_values[idx]


class CaptureThread:
    """백엔드를 fps로 돌려 최신 프레임 ring장을 보관한다(FrameSource).

    grab()이 None(변화 없음)이면 직전 이미지를 새 t_ns와 frame_id로 다시 낸다(reissue가 참일 때).
    정지 화면에서는 그것이 맞지만, 캡처가 멎은 것과 구분되지 않는다. 실측: 창이 있는 가상 데스크톱을 떠나거나
    전체 화면 앱이 앞에 있으면 WGC가 새 이미지를 주지 않았고, 에이전트는 멈춘 화면을 보며 10분을 돌았다.
    구분은 세션이 한다(게임이 프레임을 내는지 성능 수집으로 안다). 멎었다고 보면 reissue를 끈다.
    백엔드의 소유는 호출한 쪽이다. stop()은 백엔드를 닫지 않는다.
    """
    ERROR_INTERVAL_MS = 1000
    """같은 종류의 capture_error 사건 사이 최소 간격."""
    GRAB_SAMPLES = 4096
    """grab 시간 통계에 쓰는 최근 표본 수."""

    def __init__(self, backend: CaptureBackend, clock: Clock = default_clock,
                 emit: Emit = null_emit, fps: float = 30, ring: int = 3,
                 event_hz: float = 10, stale_ms: float = 200) -> None:
        self._backend = backend
        self._clock = clock
        self._emit = emit
        self._period_ns = int(1e9 / fps)
        self._event_ns = int(1e9 / event_hz)
        self._stale_ns = int(stale_ms * 1e6)
        # 변화가 없을 때 직전 이미지를 다시 낼지. 세션이 "게임은 그리고 있는데 캡처에 새 이미지가 없다"를
        # 확인하면 False로 바꾼다. 그러면 프레임이 낡아 에이전트가 눈먼 상태로 간다(불변식 I7)
        self.reissue = True
        self._lock = threading.Lock()
        self._frame_cond = threading.Condition(self._lock)
        self._ring: deque[Frame] = deque(maxlen=max(1, ring))
        self._frame_id = 0
        self._last_image = None
        self._grab_ms: deque[float] = deque(maxlen=self.GRAB_SAMPLES)
        self._grabbed = 0
        self._unchanged = 0
        self._errors = 0
        self._first_t: Optional[int] = None
        self._last_t: Optional[int] = None
        self._start_ns: Optional[int] = None   # 첫 step 시각. 프레임이 없을 때 stale 기준
        self._stale_sent = False
        self._err_emit_ns: Optional[int] = None
        self._frame_emit_ns: Optional[int] = None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    # ---- 한 틱

    def step(self) -> Optional[Frame]:
        """grab 한 번과 그 뒤처리. 새 프레임을 냈으면 그 프레임을, 아니면 None을 준다."""
        t0 = self._clock()
        if self._start_ns is None:
            self._start_ns = t0
        stamped_ns: Optional[int] = None
        try:
            grab_stamped = getattr(self._backend, 'grab_stamped', None)
            if callable(grab_stamped):
                image, stamped_ns = grab_stamped()
            else:
                image = self._backend.grab()
        except Exception as exc:
            now = self._clock()
            self._on_error(exc, now)
            self._check_stale(now)
            return None
        now = self._clock()
        grab_ms = (now - t0) / 1e6
        use_stamped = (
            image is not None
            and isinstance(stamped_ns, int)
            and 0 <= now - stamped_ns < 5_000_000_000
        )
        frame_t_ns = stamped_ns if use_stamped else now
        frame = None
        with self._lock:
            if image is not None:
                try:
                    image.flags.writeable = False  # 재발행 때 같은 배열을 공유하므로 잠근다
                except AttributeError:
                    pass
                self._last_image = image
                self._grabbed += 1
                self._grab_ms.append(grab_ms)
            else:
                self._unchanged += 1
            if self._last_image is not None and (image is not None or self.reissue):
                if self._last_t is not None and frame_t_ns < self._last_t:
                    frame_t_ns = self._last_t
                self._frame_id += 1
                frame = Frame(self._frame_id, frame_t_ns, self._last_image)
                self._ring.append(frame)
                if self._first_t is None:
                    self._first_t = frame_t_ns
                self._last_t = frame_t_ns
                self._frame_cond.notify_all()
        if frame is not None:
            self._stale_sent = False
            self._err_emit_ns = None
            if self._frame_emit_ns is None or now - self._frame_emit_ns >= self._event_ns:
                self._frame_emit_ns = now
                self._emit('capture', 'frame', {'frame_id': frame.frame_id,
                                                'backend': self._backend.name,
                                                'grab_ms': round(grab_ms, 3)})
        self._check_stale(now)
        return frame

    def _on_error(self, exc: Exception, now: int) -> None:
        with self._lock:
            self._errors += 1
        if self._err_emit_ns is None or now - self._err_emit_ns >= self.ERROR_INTERVAL_MS * 1_000_000:
            self._err_emit_ns = now
            self._emit('capture', 'capture_error', {'error': f'{type(exc).__name__}: {exc}'})

    def _check_stale(self, now: int) -> None:
        if self._stale_sent:
            return
        with self._lock:
            base = self._last_t if self._last_t is not None else self._start_ns
        if base is not None and now - base >= self._stale_ns:
            self._stale_sent = True
            self._emit('capture', 'capture_stale', {'age_ms': round((now - base) / 1e6, 1)})

    # ---- 스레드

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name='capture', daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        self._stop.set()
        with self._lock:
            self._frame_cond.notify_all()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout)
        self._thread = None

    def _run(self) -> None:
        timer = _timer_resolution(1)  # Windows 기본 타이머 해상도(약 15 ms)로는 30 Hz가 안 나온다
        wait_backend = getattr(self._backend, 'wait_for_frame', None)
        try:
            deadline = self._clock()
            while not self._stop.is_set():
                grabbed_before = self._grabbed
                errs_before = self._errors
                self.step()
                got_new = self._grabbed != grabbed_before
                had_err = self._errors != errs_before
                deadline += self._period_ns
                now = self._clock()
                if deadline - now > self._period_ns:   # 시계가 뒤로 갔거나 크게 어긋남
                    deadline = now + self._period_ns
                elif now - deadline > self._period_ns:  # 한 주기 넘게 밀리면 따라잡지 않고 다시 맞춘다
                    deadline = now
                wait = (deadline - now) / 1e9
                if wait > 0:
                    if not had_err and callable(wait_backend):
                        if got_new:
                            min_wait = (deadline - int(self._period_ns * 0.05) - now) / 1e9
                            if min_wait > 0:
                                self._stop.wait(min(wait, min_wait))
                        rem = (deadline - self._clock()) / 1e9
                        if not self._stop.is_set() and rem > 0 and wait_backend(min(rem, 0.05)):
                            deadline = self._clock()
                    else:
                        self._stop.wait(wait)
        finally:
            timer.close()

    # ---- 읽기

    def wait_next(self, after_frame_id: Optional[int], timeout_s: float) -> Optional[Frame]:
        """after_frame_id보다 새로운 프레임(또는 정지 신호)이 올 때까지 기다려 최신 프레임을 돌려준다."""
        with self._lock:
            latest = self._ring[-1] if self._ring else None
            if (latest is not None and latest.frame_id != after_frame_id) or self._stop.is_set():
                return latest
            if timeout_s > 0:
                self._frame_cond.wait(timeout_s)
            return self._ring[-1] if self._ring else None

    def latest(self) -> Optional[Frame]:
        with self._lock:
            return self._ring[-1] if self._ring else None

    def recent(self) -> list[Frame]:
        with self._lock:
            return list(self._ring)

    def stats(self) -> dict:
        """frames(낸 프레임 수), grabbed(새 이미지 수), unchanged, errors, fps(낸 프레임 기준 실측),
        grab_ms_p50/p95(새 이미지를 준 grab만, 최근 GRAB_SAMPLES회)."""
        with self._lock:
            samples = sorted(self._grab_ms)
            span = (self._last_t - self._first_t) if self._first_t is not None else 0
            fps = (self._frame_id - 1) / (span / 1e9) if span > 0 else 0.0
            return {
                'backend': self._backend.name,
                'frames': self._frame_id,
                'grabbed': self._grabbed,
                'unchanged': self._unchanged,
                'errors': self._errors,
                'fps': fps,
                'grab_ms_p50': _percentile(samples, 0.50),
                'grab_ms_p95': _percentile(samples, 0.95),
            }


class _timer_resolution:
    """winmm timeBeginPeriod/timeEndPeriod. Windows가 아니거나 실패하면 아무것도 안 한다."""

    def __init__(self, ms: int) -> None:
        self._ms = ms
        self._on = False
        if sys.platform == 'win32':
            try:
                import ctypes
                self._on = ctypes.windll.winmm.timeBeginPeriod(ms) == 0
            except Exception:
                self._on = False

    def close(self) -> None:
        if self._on:
            import ctypes
            ctypes.windll.winmm.timeEndPeriod(self._ms)
            self._on = False
