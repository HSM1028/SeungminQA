"""목표 마커 아래의 거리 글자(예: "500M"). 마커 위치(quest_marker.detect_marker)를 기준으로 글자 상자를 잘라
이진화해 OCR로 읽고, 두 번 연달아 같게 읽힐 때만 믿는다. 느린 지각 스레드에서만 부른다(BT 틱 안에서 부르지 않는다).

게임 카드의 perception.marker_dist가 상자·이진화·해석 값(DistParams)을 준다. 코어는 게임 값을 품지 않는다.

순수 함수: label_crop(프레임에서 글자 상자 자르기), binarize(노란 글자를 검은 글자·흰 바탕으로), parse_dist(글자 -> 미터).
MarkerDistReader가 SlowPerception처럼 스레드로 돌며 블랙보드에 쓴다:
bb['objective_dist'] = {'m': 이번 읽기(int|None), 'raw': OCR 원문, 'valid': 형식에 맞았는가, 't_ns': 프레임 시각,
                        'stable_m': 확정값(int|None), 'stable_t_ns': 확정한 읽기의 프레임 시각, 'reads': OCR을 돌린 횟수}
(통째로 바꿔 쓴다). stable_m은 형식에 맞는 같은 값이 연달아 두 번 읽힐 때 생긴다. 지금 stable_m과 jump_m(100 M)보다
크게 다른 값은 jump_reads(4)번 연달아 읽혀야 한다: 14차(20261205-050046) 1000번 읽기에서 마커가 화면 오른쪽 끝에 붙은 '500M'을
'300M'·'200M'으로 2~3번 연달아 잘못 읽어 두 번 규칙으로는 가짜 확정이 3번 났다. 걸어서는 1~2초에 100 M를 못 간다(목표가 바뀌면 2초 늦게 확정된다).
그 큰 변화가 의심스러운 읽기(마커가 화면 가장자리에 붙어 있다(edge가 'none'이 아님), 또는 읽은 숫자가 지금 stable_m 숫자의 일부라
자리가 빠진 꼴이다: 500 -> '00'·'0'·'50')이면 suspect_reads(10, 2 Hz로 5초)번이 필요하다: 21차(20261205-070830) 382~385초에 오른쪽 끝에
붙은 마커의 '500M'을 상자가 프레임 안인데도 '0M'·'00M'으로 4번 넘게 연달아 읽어 0 M가 확정됐다(앞의 '50'이 베이지 벽 위 이진화에서 사라진다).
막지 않고 늦추기만 하므로 진짜로 그 값이면(목표가 바뀌어 50 M) 5초 뒤 확정된다. 사이에 틀리거나 다른 값이 끼면 짝만 끊기고
지난 stable_m은 그대로 둔다(낡았는지는 읽는 쪽이 stable_t_ns로 본다). 마커가 안 보인 프레임은 OCR을 돌리지 않고 짝도 건드리지 않는다.
stable_m이 바뀔 때 사건 perception/objective_dist{m, raw, t_ns}를 낸다.

시험: python -m unittest agent.tests.test_marker_dist
"""
from __future__ import annotations

import re
import threading
from collections import deque
from dataclasses import dataclass
from typing import Any, Mapping, Optional

import cv2
import numpy as np

from agent.contracts import Blackboard, Clock, Emit, FrameSource, default_clock, null_emit
from agent.perception.ocr import OcrUnavailable
from agent.perception.quest_marker import MarkerObs, MarkerParams, detect_marker

_WINDOW = 200   # OCR 시간은 최근 이만큼만 남긴다
_BORDER = 12    # Tesseract는 글자가 가장자리에 붙으면 못 읽는다. 흰 테두리(px, 확대 뒤)


@dataclass(frozen=True)
class DistParams:
    """게임 카드 perception.marker_dist에서 온 값. 모두 기본값이 있다(GameCard.marker_dist()가 채운다).

    box_px: 마커 원 중심 기준 [x0, y0, x1, y1] 오프셋(ref_width 폭 기준 px, 프레임 폭에 비례해 늘린다).
    scale: 이진화 전 확대 배율. level: 어두운 쪽(5%)과 밝은 쪽(99.5%) 백분위 사이에서 문턱이 놓일 비율.
    chars: OCR이 낼 수 있는 글자(화이트리스트). pattern: 글자 전체가 맞아야 하고 묶음 하나가 미터 수다.
    """
    box_px: tuple[float, float, float, float] = (-24.0, 10.0, 24.0, 27.0)
    ref_width: int = 1280
    scale: int = 5
    level: float = 0.75
    chars: str = '0123456789M'
    pattern: str = r'^(\d{1,4})M$'
    hz: float = 2.0
    jump_m: int = 100           # 아래 다섯은 카드에서 읽지 않는다(실측으로 정한 판정 규칙)
    jump_reads: int = 4
    suspect_reads: int = 10
    near_band_m: int = 100
    near_tol_m: int = 5

    @classmethod
    def from_spec(cls, spec: Mapping) -> "DistParams":
        """GameCard.marker_dist()의 spec에서 만든다. 적지 않은 값은 기본값."""
        d = cls()
        return cls(
            box_px=tuple(float(v) for v in spec.get('box_px', d.box_px)),
            ref_width=int(spec.get('ref_width', d.ref_width)),
            scale=int(spec.get('scale', d.scale)),
            level=float(spec.get('level', d.level)),
            chars=str(spec.get('chars', d.chars)),
            pattern=str(spec.get('pattern', d.pattern)),
            hz=float(spec.get('hz', d.hz)),
        )


# ---------------------------------------------------------------- 순수 함수

def label_crop(image: np.ndarray, obs: MarkerObs, params: DistParams) -> Optional[np.ndarray]:
    """마커 아래 글자 상자를 프레임에서 자른다(프레임 안으로 자른다). 비면(마커가 안 보이거나 상자가 프레임 밖) None."""
    if not obs.seen:
        return None
    h_img, w_img = image.shape[:2]
    k = w_img / params.ref_width
    cx, cy = obs.x * w_img, obs.y * h_img
    x0 = max(0, int(cx + params.box_px[0] * k))
    y0 = max(0, int(cy + params.box_px[1] * k))
    x1 = min(w_img, int(cx + params.box_px[2] * k))
    y1 = min(h_img, int(cy + params.box_px[3] * k))
    if x1 <= x0 or y1 <= y0:
        return None
    return image[y0:y1, x0:x1]


def binarize(crop: np.ndarray, params: DistParams) -> np.ndarray:
    """노란 글자를 흰 바탕의 검은 글자로 바꾼 2차원 uint8 이미지(흰 테두리 포함).

    노란색은 R과 G가 모두 밝아서 min(R, G)를 밝기로 쓴다(배경의 하늘·건물은 한쪽이 낮다).
    확대한 뒤 백분위로 문턱을 잡아 밝은 쪽(글자)을 0, 나머지를 255로 만든다."""
    g = np.ascontiguousarray(crop[..., :2].min(axis=2), dtype=np.uint8)
    h, w = g.shape
    g = cv2.resize(g, (w * params.scale, h * params.scale), interpolation=cv2.INTER_CUBIC)
    lo, hi = np.percentile(g, 5), np.percentile(g, 99.5)
    _, b = cv2.threshold(g, float(lo + params.level * (hi - lo)), 255, cv2.THRESH_BINARY_INV)
    return cv2.copyMakeBorder(b, _BORDER, _BORDER, _BORDER, _BORDER, cv2.BORDER_CONSTANT, value=255)


def dropped_digits(raw: str, stable_m: Optional[int]) -> bool:
    """읽은 숫자가 stable_m 숫자보다 짧고 그 안에 들어 있다(자리가 빠진 꼴: 500 -> '00', '0', '50')."""
    if stable_m is None:
        return False
    digits, ref = re.sub(r'\D', '', str(raw)), str(stable_m)
    return 0 < len(digits) < len(ref) and digits in ref


def parse_dist(text: str, params: DistParams) -> Optional[int]:
    """공백을 뺀 글자 전체가 pattern과 맞으면 첫 묶음의 정수, 아니면 None."""
    s = ''.join(str(text).split())
    m = re.match(params.pattern, s)
    if m is None or m.end() != len(s):
        return None
    try:
        return int(m.group(1))
    except (IndexError, ValueError):
        return None


# ---------------------------------------------------------------- 읽는 스레드

class MarkerDistReader:
    """최신 프레임에서 마커를 찾고 그 아래 거리 글자를 OCR로 읽어 블랙보드 objective_dist에 쓴다.

    ocr는 read(image) -> str을 가진 것(errors 속성이 있으면 늘어난 것을 실패로 센다). None이거나 OcrUnavailable을 던지면
    available이 False가 된다. step()은 OCR 예외를 밖으로 던지지 않고 오류 수만 센다(실패한 프레임은 블랙보드를 건드리지 않는다).
    """

    def __init__(self, source: FrameSource, marker_params: MarkerParams, dist_params: DistParams, ocr: Any,
                 bb: Blackboard, clock: Clock = default_clock, emit: Emit = null_emit) -> None:
        if dist_params.hz <= 0:
            raise ValueError('hz는 0보다 커야 한다')
        self._source = source
        self._marker = marker_params
        self._params = dist_params
        self._ocr = ocr
        self._bb = bb
        self._clock = clock
        self._emit = emit
        self._period_ns = int(1e9 / dist_params.hz)
        self._lock = threading.RLock()
        self._last_frame_id: Optional[int] = None
        self._processed = 0
        self._errors = 0
        self._last_error: Optional[str] = None
        self._available = ocr is not None
        self._times: deque = deque(maxlen=_WINDOW)
        self._reads = 0
        self._run_m: Optional[int] = None        # 연달아 형식에 맞게 읽힌 같은 값
        self._run_len = 0                         # 그 값이 연달아 읽힌 횟수
        self._suspect = 0                         # 큰 변화이면서 의심스러운 읽기 수(가장자리·빠진 자리)
        self._stable_m: Optional[int] = None
        self._stable_t_ns: Optional[int] = None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _agrees(self, m: int, prev: Optional[int]) -> bool:
        """연달아 읽힌 두 값을 같은 값으로 본다. near_band_m 아래(1 M 단위 표시)에서는 near_tol_m 차이까지 같다고 본다:
        걸으면서 2 Hz로 읽으면 가까운 거리는 읽을 때마다 몇 M씩 바뀌어 똑같은 값이 두 번 이어지지 않는다."""
        if prev is None:
            return False
        if m == prev:
            return True
        p = self._params
        return max(m, prev) < p.near_band_m and abs(m - prev) <= p.near_tol_m

    @property
    def available(self) -> bool:
        return self._available

    def _fail(self, ex: BaseException) -> None:
        self._errors += 1
        self._last_error = f'{type(ex).__name__}: {ex}'

    # ------------------------------------------------------------ 한 걸음

    def step(self) -> Optional[dict]:
        """새 프레임이 있으면 읽어 블랙보드에 쓰고, 쓴 값을 돌려준다. 건너뛰거나 읽기에 실패하면 None."""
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
            try:
                image = np.asarray(frame.image)
                obs = detect_marker(image, self._marker)
                crop = label_crop(image, obs, self._params)
                binary = binarize(crop, self._params) if crop is not None else None
            except Exception as ex:
                self._fail(ex)
                return None
            raw, m = '', None
            changed = False
            if binary is not None:
                began = self._clock()
                errors_before = getattr(self._ocr, 'errors', 0)
                try:
                    raw = str(self._ocr.read(binary))
                except OcrUnavailable:
                    self._available = False
                    return None
                except Exception as ex:
                    self._fail(ex)
                    return None
                if getattr(self._ocr, 'errors', 0) > errors_before:
                    self._errors += 1             # OCR이 스스로 센 실패(시간 초과 등)도 같다
                    self._last_error = str(getattr(self._ocr, 'last_error', None))
                    return None
                self._times.append((self._clock() - began) / 1e6)
                self._reads += 1
                m = parse_dist(raw, self._params)
                if m is None:
                    self._run_m, self._run_len = None, 0
                else:
                    self._run_len = self._run_len + 1 if self._agrees(m, self._run_m) else 1
                    self._run_m = m
                    p = self._params
                    far = self._stable_m is not None and abs(m - self._stable_m) > p.jump_m
                    suspect = far and (obs.edge != 'none' or dropped_digits(raw, self._stable_m))
                    self._suspect += suspect
                    if self._run_len >= (p.suspect_reads if suspect else p.jump_reads if far else 2):
                        changed = m != self._stable_m
                        self._stable_m = m
                        self._stable_t_ns = frame.t_ns
            out = {'m': m, 'raw': raw, 'valid': m is not None, 't_ns': frame.t_ns,
                   'stable_m': self._stable_m, 'stable_t_ns': self._stable_t_ns, 'reads': self._reads}
            self._bb.set('objective_dist', out)
            self._processed += 1
            if changed:
                try:
                    self._emit('perception', 'objective_dist', {'m': self._stable_m, 'raw': raw, 't_ns': frame.t_ns})
                except Exception as ex:
                    self._fail(ex)
            return dict(out)

    # ------------------------------------------------------------ 스레드

    def start(self) -> None:
        """hz로 step()을 도는 스레드를 시작한다. 읽을 수 없거나 이미 돌면 시작하지 않는다."""
        if not self._available:
            return
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name='marker-dist', daemon=True)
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
                    'reads': self._reads, 'stable_m': self._stable_m, 'suspect_reads': self._suspect,
                    'ocr_p50_ms': float(p50), 'ocr_p95_ms': float(p95)}
