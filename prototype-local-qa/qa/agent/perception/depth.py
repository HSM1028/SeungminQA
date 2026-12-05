"""깊이 지각. 5 Hz쯤으로 단안 깊이 모델을 돌려 "화면의 어느 쪽이 멀리 트였는가"를 블랙보드 `view`에 쓴다.

BT 틱은 이 스레드를 기다리지 않는다. 소비자는 다음 틱에 블랙보드에서 읽는다.
bb['view'] = {'t_ns': 프레임 시각, 'frame_id': int, 'strips': [float × N], 'grid': [[float × C] × R], 'hfov_deg': float}
(통째로 바꿔 쓴다). strips[k]는 왼쪽부터 k번째 세로 띠에서 가장 먼 곳의 점수(0..1, 클수록 멀다)다.
grid[r][c]는 위에서 r번째·왼쪽에서 c번째 칸의 상대 역깊이다(grid_from_disparity. 약 1이면 발밑 앞 바닥만큼 가깝고, 클수록 가깝고, 0에 가까우면 멀다).
view와 함께 한 번에 쓰는 키: front_blocked(bool, 앞이 막혔다), side_open_left·side_open_right(0..1, 클수록 그쪽이 트였다). cues_from_grid가 만들고 depth_cues가 나이를 보며 읽는다.

torch와 transformers는 DepthModel 안에서만 늦게 가져온다. 이 모듈을 가져오는 것만으로는 올라오지 않는다.
"""
from __future__ import annotations

import math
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

FRONT_BLOCK = 0.6
"""가운데 행의 가운데 열 grid 최댓값이 이 이상이면 앞이 막혔다(front_blocked)."""
FRONT_OPEN = 0.5
"""depth_cues의 'front'(가운데 행·가운데 열 grid 최댓값)가 이보다 작으면 앞이 트였다고 본다(route 잎이 썸네일 막힘 오탐을 거른다)."""
CUE_MAX_AGE_MS = 1000
"""view의 t_ns가 now에서 이보다 낡았으면 depth_cues는 None을 준다."""
CUE_FUTURE_TOL_MS = 50
"""view의 t_ns가 now보다 이만큼까지 미래인 것은 신선하게 본다(스냅샷이 틱의 now 뒤에 찍혀 view가 조금 앞설 수 있다). 더 미래면 None이다."""

_WINDOW = 200  # 추론 시간은 최근 이만큼만 남긴다
_EPS = 1e-6
_MULTIPLE = 14  # 모델 입력 변은 14의 배수여야 한다(ViT 패치 크기)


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


def front_score(grid) -> float:
    """grid의 가운데 행(rows // 2)에서 가운데 열(cols의 6/16~10/16, 16열이면 6~9열) 칸들의 최댓값. 클수록 앞이 가깝다."""
    row = grid[len(grid) // 2]
    cols = len(row)
    lo = cols * 6 // 16
    return float(max(float(v) for v in row[lo:max(cols * 10 // 16, lo + 1)]))


def cues_from_grid(grid) -> dict:
    """grid(위 행부터 [[float × cols] × rows])의 가운데 행에서 앞 막힘과 좌우 트임을 낸다.

    front_blocked: 가운데 열(cols의 6/16~10/16, 16열이면 6~9열)의 최댓값 >= FRONT_BLOCK(bool).
    side_open_left·side_open_right: 바깥 q = max(1, cols // 4)열의 중앙값 m으로 round(clip(1 - m, 0, 1), 3). 1에 가까울수록 트였다.
    """
    row = [float(v) for v in grid[len(grid) // 2]]
    cols = len(row)
    q = max(1, cols // 4)
    return {'front_blocked': front_score(grid) >= FRONT_BLOCK,
            'side_open_left': round(min(1.0, max(0.0, 1.0 - float(np.median(row[:q])))), 3),
            'side_open_right': round(min(1.0, max(0.0, 1.0 - float(np.median(row[-q:])))), 3)}


def depth_cues(snap, now_ns: int, max_age_ms: float = CUE_MAX_AGE_MS) -> dict:
    """snap(bb.snapshot())의 깊이 신호 {'front_blocked', 'side_open_left', 'side_open_right', 'front'}. 믿을 수 없으면 값이 None이다.

    snap['view']가 dict가 아니거나, 그 t_ns가 int(bool 아님)가 아니거나, 나이((now_ns - t_ns)/1e6)가 max_age_ms보다 크거나 -CUE_FUTURE_TOL_MS보다 작으면(너무 미래) 모두 None.
    그 밖에는 snap의 값을 그대로 주되 없거나 타입이 틀린 키(front_blocked는 bool, side_open은 유한한 수, bool 아님)는 None이다.
    'front'는 bb 키가 아니라 신선한 view['grid']에서 front_score(grid)로 그때그때 구한다(grid가 없거나 모양이 틀리거나 유한하지 않으면 None).
    """
    none = {'front_blocked': None, 'side_open_left': None, 'side_open_right': None, 'front': None}
    view = snap.get('view')
    if not isinstance(view, dict):
        return none
    t_ns = view.get('t_ns')
    if not isinstance(t_ns, int) or isinstance(t_ns, bool):
        return none
    age_ms = (now_ns - t_ns) / 1e6
    if age_ms < -CUE_FUTURE_TOL_MS or age_ms > max_age_ms:
        return none
    blocked = snap.get('front_blocked')
    out: dict = {'front_blocked': blocked if isinstance(blocked, bool) else None}
    try:
        front = front_score(view.get('grid'))
    except (TypeError, ValueError, IndexError, KeyError):
        front = None
    out['front'] = front if front is not None and math.isfinite(front) else None
    for key in ('side_open_left', 'side_open_right'):
        v = snap.get(key)
        out[key] = v if (isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)) else None
    return out


def input_size(h: int, w: int, short_side: int = SHORT_SIDE) -> tuple[int, int]:
    """h x w 화면에서 모델에 넣을 (높이, 너비). 짧은 변을 short_side에 맞추고 비율을 지키며 각 변을 14의 배수로 반올림한다(최소 14).

    줄일 때(짧은 변 > short_side) HF 이미지 처리기의 keep_aspect_ratio + ensure_multiple_of=14와 같다. 1280x720, 308이면 (308, 546).
    키울 때는 다르다(HF는 1에 가까운 배율이라 긴 변을 맞춘다). 게임 캡처(720p)는 늘 줄이는 쪽이다.
    """
    scale = short_side / min(h, w)
    return (max(_MULTIPLE, round(h * scale / _MULTIPLE) * _MULTIPLE),
            max(_MULTIPLE, round(w * scale / _MULTIPLE) * _MULTIPLE))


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
    전처리(줄이기·정규화)는 HF 이미지 처리기(PIL·CPU) 대신 GPU 텐서로 하고, 모델은 fp16이면 .half()로 직접 돌린다
    (autocast는 쓰지 않는다. 오프라인 추론 15.5 -> 6.0 ms, 출력은 거의 같다). 정규화 평균·표준편차만 처리기 설정에서 읽는다.
    GPU가 없거나 가져오기·적재에 실패하면 DepthUnavailable을 던진다.
    """

    def __init__(self, model_name: str = MODEL_NAME, short_side: int = SHORT_SIDE, fp16: bool = True) -> None:
        self._name = model_name
        self._short_side = int(short_side)
        self._fp16 = fp16
        self._torch: Any = None
        self._mean: Any = None
        self._std: Any = None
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
            if self._fp16:
                model = model.half()
            mean = torch.tensor(list(processor.image_mean), dtype=torch.float32, device='cuda').view(1, 3, 1, 1)
            std = torch.tensor(list(processor.image_std), dtype=torch.float32, device='cuda').view(1, 3, 1, 1)
        except DepthUnavailable:
            raise
        except Exception as ex:
            raise DepthUnavailable(f'{type(ex).__name__}: {ex}') from ex
        self._torch, self._mean, self._std, self._model = torch, mean, std, model
        self.load_ms = (time.perf_counter() - began) * 1000

    def infer(self, image: np.ndarray) -> np.ndarray:
        self.load()
        torch = self._torch
        img = np.asarray(image)
        if img.dtype != np.uint8:
            raise ValueError(f'uint8 RGB 프레임이어야 한다: {img.dtype}')  # 0..1 float 등을 조용히 잘못 읽지 않게(step이 오류로 센다)
        if img.ndim == 2:
            img = np.stack([img] * 3, axis=-1)
        elif img.shape[2] == 4:
            img = img[:, :, :3]
        img = np.array(img, dtype=np.uint8, order='C')  # 쓰기 가능한 연속 복사(읽기 전용 배열에서 torch 경고를 막는다)
        th, tw = input_size(img.shape[0], img.shape[1], self._short_side)
        with torch.inference_mode():
            x = torch.from_numpy(img).cuda().permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
            x = torch.nn.functional.interpolate(x, size=(th, tw), mode='bicubic', align_corners=False, antialias=True)
            x = (x - self._mean) / self._std
            if self._fp16:
                x = x.half()
            out = self._model(pixel_values=x).predicted_depth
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
            self._bb.update({'view': view, **cues_from_grid(cells)})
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
