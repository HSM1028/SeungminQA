"""이동 지각. 미니맵이 흐르는지로 "이동 키를 누르는데 몸이 안 움직인다"(motion_stalled·stalled_ms)를 읽고,
이동 키와 마우스 yaw를 쌓아 최근 걸어온 쪽의 지금 방위(came_from_bearing_deg)를 낸다. DepthPerception이 같은 걸음에 부른다.

미니맵은 카메라와 함께 돌아 시점 회전이 낀 구간의 흐름은 몸의 이동으로 읽지 않는다(모름). 각도는 도, 시계 방향 +다.
상수의 근거: 54-59차 저장 프레임 재생(R12, 12-05).
"""
from __future__ import annotations

import math
from collections import deque
from typing import NamedTuple, Optional, Sequence

import cv2
import numpy as np

CROP_W = 152
CROP_H = 169
"""미니맵 ROI를 맞추는 크기(px). 흐름 문턱(px/s)은 이 폭 기준이다."""
ROW_TOP = 0.14
ROW_BOTTOM = 0.8
"""맞춘 그림에서 남기는 행(높이 비율). 위의 시계와 아래의 글자 띠는 걸어도 안 움직인다."""
DARK_STD = 3.0
"""ROI 회색의 표준편차가 이보다 작으면 암전이라 흐름을 재지 않는다."""
ARROW_R = 14
"""가운데의 이 반지름(px) 원은 중앙값으로 채운다(플레이어 화살표는 늘 그 자리다)."""
HIGHPASS_SIGMA = 4.0
"""이 시그마의 흐림을 빼서 넓은 밝기 얼룩을 지우고 지도 선만 남긴다."""
HISTORY_MS = 2000
"""표본 기록은 지금부터 이만큼만 남긴다."""
REF_MIN_MS = 800
REF_MAX_MS = 1400
"""정체 판정의 기준 표본은 지금보다 이 범위만큼 앞선 것 가운데 가장 최근 것이다."""
STALL_LOOK_MS = 150
"""기준 표본 시각의 이만큼 앞부터 지금까지 시점 회전이 있었으면 정체를 판정하지 않는다."""
STALL_WALK_PX_S = 0.2
"""미니맵 흐름(px/s)이 이보다 느리면 정체다(걷기, 또는 달리기가 섞인 구간)."""
STALL_SPRINT_PX_S = 1.0
"""구간 내내 달리기 키를 눌렀을 때의 정체 문턱(px/s)."""
SEG_MAX_S = 0.5
"""걸어온 구간 하나로 세는 시간의 상한(초). 표본이 끊긴 틈을 걸은 것으로 크게 세지 않는다."""
SPRINT_WEIGHT = 3.0
"""구간 길이는 초 단위 시간이고, 달리기 구간은 이 배로 센다."""
SEG_MAX_AGE_MS = 8000
"""끝난 지 이보다 오래된 구간은 버린다."""
CAME_FROM_MIN_LEN = 1.0
"""구간 길이의 합이 이보다 작으면 걸어온 쪽을 모른다."""
CAME_FROM_MIN_RATIO = 0.6
"""|구간 벡터의 합| / 길이의 합이 이보다 작으면(오락가락) 걸어온 쪽을 모른다."""

_MS = 1_000_000


def minimap_crop(rgb: np.ndarray, roi: Sequence[float]) -> Optional[np.ndarray]:
    """rgb(HxWx3 uint8 프레임)의 roi((x0, y0, x1, y1) 프레임 비율)를 흐름을 재기 좋은 float32 2차원 그림으로 만든다.
    ROI가 비었거나 암전(DARK_STD)이면 None이다."""
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = int(roi[0] * w), int(roi[1] * h), int(roi[2] * w), int(roi[3] * h)
    crop = np.ascontiguousarray(rgb[y0:y1, x0:x1, :3])
    if crop.size == 0:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY).astype(np.float32)
    if float(gray.std()) < DARK_STD:
        return None
    top = int(ROW_TOP * CROP_H)
    g = cv2.resize(gray, (CROP_W, CROP_H), interpolation=cv2.INTER_AREA)[top:int(ROW_BOTTOM * CROP_H)].copy()
    arrow = np.zeros(g.shape, np.uint8)
    cv2.circle(arrow, (CROP_W // 2, CROP_H // 2 - top), ARROW_R, 1, -1)
    g[arrow > 0] = np.median(g)
    return g - cv2.GaussianBlur(g, (0, 0), HIGHPASS_SIGMA)


def shift_px(prev: np.ndarray, cur: np.ndarray) -> float:
    """minimap_crop 두 장 사이의 평행이동 크기(px, 위상 상관)."""
    win = cv2.createHanningWindow((prev.shape[1], prev.shape[0]), cv2.CV_32F)
    (dx, dy), _ = cv2.phaseCorrelate(prev, cur, win)
    return math.hypot(dx, dy)


def _wrap180(deg: float) -> float:
    """각도를 (-180, 180]로 접는다."""
    y = (deg + 180.0) % 360.0 - 180.0
    return 180.0 if y == -180.0 else y


class _Sample(NamedTuple):
    t_ns: int
    crop: Optional[np.ndarray]
    offset: Optional[float]      # 몸 기준 이동 방향(앞 0, 오른쪽 +90, 뒤 180). None이면 안 움직임
    sprint: bool
    yaw_deg: float


class MotionTracker:
    """프레임·몸 yaw·이동 키를 차례로 받아 정체와 걸어온 쪽을 낸다. 스레드 안전하지 않다(DepthPerception.step의 잠금 안에서만 쓴다)."""

    def __init__(self, roi: Sequence[float]) -> None:
        self._roi = tuple(float(v) for v in roi)
        self._samples: deque = deque()                       # _Sample, 오래된 것부터
        self._segs: deque = deque()                          # 걸어온 구간 (끝 t_ns, x, z, 길이). z는 world yaw 0, x는 90도 성분
        self._stall_since: Optional[int] = None              # 이어진 정체의 첫 기준 표본 시각

    def clear(self) -> None:
        self._samples.clear()
        self._segs.clear()
        self._stall_since = None

    def update(self, t_ns: int, rgb: np.ndarray, yaw_deg: float, last_look_ns: int,
               move: tuple[Optional[float], bool]) -> dict:
        """프레임 한 장(t_ns, rgb)과 그때의 몸 yaw·마지막 시점 회전 시각·move(offset_deg | None, sprint)로
        {'motion_stalled': bool | None, 'stalled_ms': int | None, 'came_from_bearing_deg': float | None}를 낸다."""
        offset, sprint = move
        if self._samples:
            self._walk(self._samples[-1], t_ns)
        self._samples.append(_Sample(t_ns, minimap_crop(rgb, self._roi), offset, sprint, yaw_deg))
        while t_ns - self._samples[0].t_ns > HISTORY_MS * _MS:
            self._samples.popleft()
        while self._segs and t_ns - self._segs[0][0] > SEG_MAX_AGE_MS * _MS:
            self._segs.popleft()
        stalled, ref_t = self._stall(last_look_ns)
        stalled_ms: Optional[int] = None
        if stalled:
            if self._stall_since is None:
                self._stall_since = ref_t
            stalled_ms = int((t_ns - self._stall_since) // _MS)
            while self._segs and self._segs[-1][0] > ref_t:  # 정체한 구간은 걸은 게 아니다
                self._segs.pop()
        else:
            self._stall_since = None
            if stalled is False:
                stalled_ms = 0
        return {'motion_stalled': stalled, 'stalled_ms': stalled_ms, 'came_from_bearing_deg': self._came_from(yaw_deg)}

    def _walk(self, prev: _Sample, t_ns: int) -> None:
        """앞 표본이 움직이는 중이었으면 거기서 t_ns까지를 걸어온 구간으로 쌓는다."""
        if prev.offset is None:
            return
        length = min(SEG_MAX_S, (t_ns - prev.t_ns) / 1e9) * (SPRINT_WEIGHT if prev.sprint else 1.0)
        heading = math.radians(prev.yaw_deg + prev.offset)
        self._segs.append((t_ns, length * math.sin(heading), length * math.cos(heading), length))

    def _stall(self, last_look_ns: int) -> tuple[Optional[bool], int]:
        """마지막 표본의 (정체 여부, 기준 표본 시각). 판정할 수 없으면 (None, 0)이다."""
        now = self._samples[-1]
        start = next((i for i in range(len(self._samples) - 1, -1, -1)
                      if REF_MIN_MS * _MS <= now.t_ns - self._samples[i].t_ns <= REF_MAX_MS * _MS), None)
        if start is None:
            return None, 0
        span = list(self._samples)[start:]
        ref = span[0]
        if any(s.offset is None or s.crop is None for s in span) or last_look_ns >= ref.t_ns - STALL_LOOK_MS * _MS:
            return None, 0
        rate = shift_px(ref.crop, now.crop) / ((now.t_ns - ref.t_ns) / 1e9)
        limit = STALL_SPRINT_PX_S if all(s.sprint for s in span) else STALL_WALK_PX_S
        return rate < limit, ref.t_ns

    def _came_from(self, yaw_deg: float) -> Optional[float]:
        total = sum(s[3] for s in self._segs)
        if total < CAME_FROM_MIN_LEN:
            return None
        x = sum(s[1] for s in self._segs)
        z = sum(s[2] for s in self._segs)
        if math.hypot(x, z) / total < CAME_FROM_MIN_RATIO:
            return None
        back = math.degrees(math.atan2(-x, -z))
        bearing = round(_wrap180(back - yaw_deg), 1)
        return 180.0 if bearing <= -180.0 else bearing
