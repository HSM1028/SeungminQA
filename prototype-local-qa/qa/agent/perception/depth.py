"""깊이 지각. 5 Hz쯤으로 단안 깊이 모델을 돌려 "화면의 어느 쪽이 멀리 트였는가"를 블랙보드 `view`에 쓴다.

BT 틱은 이 스레드를 기다리지 않는다. 소비자는 다음 틱에 블랙보드에서 읽는다.
bb['view'] = {'t_ns': 프레임 시각, 'frame_id': int, 'strips': [float × N], 'grid': [[float × C] × R], 'hfov_deg': float}
(통째로 바꿔 쓴다). strips[k]는 왼쪽부터 k번째 세로 띠에서 가장 먼 곳의 점수(0..1, 클수록 멀다)다.
grid[r][c]는 위에서 r번째·왼쪽에서 c번째 칸의 상대 역깊이다(grid_from_disparity. 약 1이면 발밑 앞 바닥만큼 가깝고, 클수록 가깝고, 0에 가까우면 멀다).

torch와 transformers는 DepthModel 안에서만 늦게 가져온다. 이 모듈을 가져오는 것만으로는 올라오지 않는다.
"""
from __future__ import annotations

import threading
from collections import deque
from typing import Any, Optional

import numpy as np

from agent.contracts import Blackboard, Clock, Emit, FrameSource, default_clock, null_emit

MODEL_NAME = 'depth-anything/Depth-Anything-V2-Small-hf'
SHORT_SIDE = 308
GRID = (16, 9)
"""view grid의 (열, 행). 카드 perception.depth.grid로 바꾼다."""
GRID_MAX = 10.0
"""grid 칸 값의 상한(ref가 0에 가까운 화면에서 값이 터지지 않게)."""

_WINDOW = 200  # 추론 시간은 최근 이만큼만 남긴다
_EPS = 1e-6


class DepthUnavailable(Exception):
    """깊이 모델을 쓸 수 없다(GPU 없음, 라이브러리 없음, 적재 실패)."""


def strips_from_disparity(disp: np.ndarray, strips: int = 16, top: float = 0.12,
                          bottom: float = 0.90) -> list[float]:
    """상대 역깊이(값이 클수록 가깝다) 2차원 배열에서 띠마다 '가장 먼 곳'의 점수를 낸다.

    점수는 clip(1 - q05/ref, 0, 1)이다. q05는 띠 안(높이 top~bottom 비율)의 낮은 5 % 값이다.
    화면마다 눈금이 달라 ref(아래 가운데 높이 0.85~0.97, 폭 0.35~0.65의 중앙값)로 나눈다.
    NaN은 0으로 보고, ref가 0이어도 죽지 않는다.
    """
    d = _clean(disp)
    h, w = d.shape
    ref = _ref(d)
    t0 = min(int(h * top), h - 1)
    body = d[t0:max(int(h * bottom), t0 + 1)]
    out: list[float] = []
    for k in range(strips):
        lo = min(int(w * k / strips), w - 1)
        col = body[:, lo:max(int(w * (k + 1) / strips), lo + 1)]
        out.append(float(np.clip(1.0 - float(np.quantile(col, 0.05)) / ref, 0.0, 1.0)))
    return out


def grid_from_disparity(disp: np.ndarray, cols: int = GRID[0], rows: int = GRID[1]) -> list[list[float]]:
    """상대 역깊이 2차원 배열을 rows x cols 칸으로 나눠 칸마다 중앙값/ref를 낸다(위 행부터, 왼쪽 칸부터, 소수 셋째 자리).

    ref는 strips_from_disparity와 같은 아래 가운데 중앙값이라 약 1이면 발밑 앞 바닥만큼 가깝고, 클수록 가깝고, 0에 가까우면 멀다.
    값은 0..GRID_MAX로 자른다. NaN은 0으로 보고, ref가 0 이하여도 죽지 않는다(_EPS로 올린다).
    """
    d = _clean(disp)
    h, w = d.shape
    ref = max(_ref(d), _EPS)
    out: list[list[float]] = []
    for r in range(rows):
        r0 = min(int(h * r / rows), h - 1)
        row = d[r0:max(int(h * (r + 1) / rows), r0 + 1)]
        cells = []
        for c in range(cols):
            c0 = min(int(w * c / cols), w - 1)
            cell = row[:, c0:max(int(w * (c + 1) / cols), c0 + 1)]
            cells.append(round(min(GRID_MAX, max(0.0, float(np.median(cell)) / ref)), 3))
        out.append(cells)
    return out


def _clean(disp) -> np.ndarray:
    return np.nan_to_num(np.asarray(disp, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)


def _ref(d: np.ndarray) -> float:
    """눈금 기준: 아래 가운데(높이 0.85~0.97, 폭 0.35~0.65)의 중앙값 + _EPS."""
    h, w = d.shape
    r0 = min(int(h * 0.85), h - 1)
    c0 = min(int(w * 0.35), w - 1)
    return float(np.median(d[r0:max(int(h * 0.97), r0 + 1), c0:max(int(w * 0.65), c0 + 1)])) + _EPS


class DepthModel:
    """Depth Anything V2 계열 깊이 모델. 처음 infer()(또는 load())를 부를 때 적재한다.

    infer(image)는 RGB uint8 배열(H, W, 3)을 받아 상대 역깊이 2차원 배열(값이 클수록 가깝다)을 낸다.
    GPU가 없거나 가져오기·적재에 실패하면 DepthUnavailable을 던진다.
    """

    def __init__(self, model_name: str = MODEL_NAME, short_side: int = SHORT_SIDE, fp16: bool = True) -> None:
        self._name = model_name
        self._short_side = int(short_side)
        self._fp16 = fp16
        self._torch: Any = None
        self._processor: Any = None
        self._model: Any = None
        self.load_ms = 0.0

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        if self._model is not None:
            return
        import time
        began = time.perf_counter()
        try:
            import torch
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation
            if not torch.cuda.is_available():
                raise DepthUnavailable('CUDA GPU가 없다')
            processor = AutoImageProcessor.from_pretrained(self._name)
            model = AutoModelForDepthEstimation.from_pretrained(self._name).eval().cuda()
        except DepthUnavailable:
            raise
        except Exception as ex:
            raise DepthUnavailable(f'{type(ex).__name__}: {ex}') from ex
        self._torch, self._processor, self._model = torch, processor, model
        self.load_ms = (time.perf_counter() - began) * 1000

    def infer(self, image: np.ndarray) -> np.ndarray:
        self.load()
        from PIL import Image
        torch = self._torch
        pil = Image.fromarray(np.ascontiguousarray(image)).convert('RGB')
        inputs = self._processor(images=pil, return_tensors='pt',
                                 size={'height': self._short_side, 'width': self._short_side},
                                 keep_aspect_ratio=True).to('cuda')
        with torch.inference_mode():
            if self._fp16:
                with torch.autocast('cuda', dtype=torch.float16):
                    out = self._model(**inputs).predicted_depth
            else:
                out = self._model(**inputs).predicted_depth
            return out[0].float().cpu().numpy()


class DepthPerception:
    """최신 프레임에 깊이 모델을 돌려 세로 띠마다 먼 정도를 블랙보드 `view`에 쓴다.

    model은 infer(image) -> 2차원 배열을 가진 것이다. None이면 DepthModel(model_name, short_side, fp16)을 쓰고,
    그 적재는 스레드 안에서 처음 step()이 할 때 한 번 한다. 모델이 DepthUnavailable을 던지면
    available이 False가 되고 그 뒤로 step()은 None, start()는 스레드를 시작하지 않는다.
    step()은 그 밖의 예외를 밖으로 던지지 않고 오류 수만 센다.
    """

    def __init__(self, source: FrameSource, bb: Blackboard, model: Any = None,
                 clock: Clock = default_clock, emit: Emit = null_emit, hz: float = 5.0,
                 strips: int = 16, hfov_deg: float = 107.5, event_hz: float = 2.0,
                 model_name: str = MODEL_NAME, short_side: int = SHORT_SIDE, grid: tuple = GRID,
                 fp16: bool = True) -> None:
        if hz <= 0:
            raise ValueError('hz는 0보다 커야 한다')
        if event_hz <= 0:
            raise ValueError('event_hz는 0보다 커야 한다')
        if strips < 1:
            raise ValueError('strips는 1 이상이어야 한다')
        if (not isinstance(grid, (list, tuple)) or len(grid) != 2
                or any(not isinstance(n, int) or isinstance(n, bool) or n < 1 for n in grid)):
            raise ValueError('grid는 1 이상 정수 두 개 (열, 행)이어야 한다')
        if not isinstance(fp16, bool):
            raise ValueError('fp16은 bool이어야 한다')
        if isinstance(hfov_deg, bool) or not isinstance(hfov_deg, (int, float)) or not 0 < hfov_deg < 180:
            raise ValueError('hfov_deg는 0..180 사이 수여야 한다')
        self._source = source
        self._bb = bb
        self._model = model if model is not None else DepthModel(model_name, short_side, fp16)
        self._clock = clock
        self._emit = emit
        self._strips = int(strips)
        self._grid = (grid[0], grid[1])
        self._hfov_deg = float(hfov_deg)
        self._period_ns = int(1e9 / hz)
        self._event_period_ns = int(1e9 / event_hz)
        self._lock = threading.RLock()
        self._last_frame_id: Optional[int] = None
        self._last_event_ns: Optional[int] = None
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

    # ------------------------------------------------------------ 한 걸음

    def step(self) -> Optional[dict]:
        """새 프레임이 있으면 깊이를 추정해 블랙보드에 쓰고, 쓴 값을 돌려준다. 건너뛰면 None."""
        with self._lock:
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
                disp = self._model.infer(np.asarray(frame.image))
                values = strips_from_disparity(disp, self._strips)
                cells = grid_from_disparity(disp, *self._grid)
            except DepthUnavailable as ex:
                self._available = False
                self._last_error = f'{type(ex).__name__}: {ex}'
                return None
            except Exception as ex:
                self._fail(ex)
                return None
            now = self._clock()
            ms = (now - began) / 1e6
            self._times.append(ms)
            view = {'t_ns': int(frame.t_ns), 'frame_id': int(frame.frame_id),
                    'strips': values, 'grid': cells, 'hfov_deg': self._hfov_deg}
            self._bb.set('view', view)
            self._processed += 1
            if self._last_event_ns is None or now - self._last_event_ns >= self._event_period_ns:
                self._last_event_ns = now
                try:
                    self._emit('perception', 'view',
                               {'frame_id': view['frame_id'], 'strips': list(values), 'ms': ms})
                except Exception as ex:
                    self._fail(ex)
            return view

    # ------------------------------------------------------------ 스레드

    def start(self) -> None:
        """hz로 step()을 도는 스레드를 시작한다. 쓸 수 없거나 이미 돌면 시작하지 않는다."""
        if not self._available:
            return
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name='depth-perception', daemon=True)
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

    def stats(self) -> dict[str, Any]:
        with self._lock:
            times = list(self._times)
            p50, p95 = (np.percentile(times, [50, 95]) if times else (0.0, 0.0))
            return {'processed': self._processed, 'errors': self._errors,
                    'last_error': self._last_error, 'available': self._available,
                    'ms_p50': float(p50), 'ms_p95': float(p95)}
