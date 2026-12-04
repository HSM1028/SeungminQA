"""화면 안 퀘스트 목표 마커. 프레임에서 마커(노란 원 안의 어두운 "!")를 찾아 화면 위치와 방향(bearing)을 낸다.
게임 카드의 perception.quest_marker가 색·크기 값(MarkerParams)을 주고, 이 모듈은 값을 인자로만 받는다.

순수 함수 하나(detect_marker)이고 상태가 없다. 입력은 (H, W, 3) uint8 RGB(harness.capture, contracts.Frame과 같다).

알고리즘:
1. HSV(OpenCV)로 바꿔 [lo, hi] 범위(양 끝 포함)로 가르고, exclude 사각형(HUD)은 0으로 만든다.
2. 8-연결 성분 가운데 너비·높이가 size_px(ref_width 대비 프레임 폭에 비례), 가로세로비가 aspect, 채움(넓이/외접사각형)이
   min_fill 이상인 것을 후보로 한다.
3. 후보마다 hole 점수(외접사각형 가운데 세로 1/3 띠에서 색 범위 밖 픽셀 비율. "!"가 뚫린 정도)를 센다.
   min_hole > 0이면 hole >= min_hole인 후보만 남긴다. hole이 가장 큰 후보, 같으면 넓이가 큰 후보를 고른다.
4. 위치는 외접사각형 중심 / 프레임 크기(0..1). bearing = (x - 0.5) * hfov_deg(+ 오른쪽).
   y >= behind_y면 등 뒤(behind, x < 0.5면 -180 아니면 180), 아니면 x <= edge_margin이면 left(-90),
   x >= 1 - edge_margin이면 right(+90)로 본다(behind 판정이 먼저).

시험: python -m unittest agent.tests.test_quest_marker
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Optional, Sequence

import cv2
import numpy as np


@dataclass(frozen=True)
class MarkerParams:
    """게임 카드 perception.quest_marker에서 온 값. 앞쪽 필수 값에는 기본값이 없다(코어가 게임 값을 품지 않는다).

    hsv_lo/hsv_hi: HSV(H는 OpenCV 0..180) 채널마다 lo <= v <= hi(양 끝 포함).
    size_px: 연결 성분 너비·높이가 들어야 하는 범위(ref_width 폭 기준 픽셀, 프레임 폭에 비례해 늘린다).
    hfov_deg: 화면 안 마커의 bearing = (x - 0.5) * hfov_deg.
    """
    hsv_lo: tuple[int, int, int]
    hsv_hi: tuple[int, int, int]
    size_px: tuple[float, float]
    hfov_deg: float
    ref_width: int = 1280
    aspect: tuple[float, float] = (0.75, 1.33)
    min_fill: float = 0.6
    min_hole: float = 0.0
    exclude: tuple[tuple[float, float, float, float], ...] = ()
    edge_margin: float = 0.035
    behind_y: float = 0.9

    @classmethod
    def from_spec(cls, spec: Mapping) -> "MarkerParams":
        """GameCard.quest_marker()의 spec에서 만든다."""
        return cls(
            hsv_lo=tuple(int(v) for v in spec['hsv_lo']),
            hsv_hi=tuple(int(v) for v in spec['hsv_hi']),
            size_px=tuple(float(v) for v in spec['size_px']),
            hfov_deg=float(spec['hfov_deg']),
            ref_width=int(spec.get('ref_width', 1280)),
            aspect=tuple(float(v) for v in spec.get('aspect', (0.75, 1.33))),
            min_fill=float(spec.get('min_fill', 0.6)),
            min_hole=float(spec.get('min_hole', 0.0)),
            exclude=tuple(tuple(float(v) for v in r) for r in spec.get('exclude', ())),
            edge_margin=float(spec.get('edge_margin', 0.035)),
            behind_y=float(spec.get('behind_y', 0.9)),
        )


@dataclass(frozen=True)
class MarkerObs:
    seen: bool
    x: float = -1.0            # 0..1, 없으면 -1.0
    y: float = -1.0
    bearing_deg: float = 0.0   # + 오른쪽, 없으면 0.0
    edge: str = 'none'         # 'none' | 'left' | 'right' | 'behind'


def _in_hsv(hsv: np.ndarray, lo: Sequence[int], hi: Sequence[int]) -> np.ndarray:
    return ((hsv[..., 0] >= lo[0]) & (hsv[..., 0] <= hi[0])
            & (hsv[..., 1] >= lo[1]) & (hsv[..., 1] <= hi[1])
            & (hsv[..., 2] >= lo[2]) & (hsv[..., 2] <= hi[2]))


def _hole(mask: np.ndarray, x: int, y: int, w: int, h: int) -> float:
    """외접사각형의 가운데 1/3 열(세로로 긴 띠, 높이 전체)에서 색 범위 밖 픽셀의 비율. "!"는 세로 막대라 이 띠에 걸린다."""
    c0 = x + w // 3
    c1 = max(c0 + 1, x + w - w // 3)
    band = mask[y:y + h, c0:c1]
    return float(1.0 - np.count_nonzero(band) / band.size)


def _place(x: float, y: float, p: MarkerParams) -> MarkerObs:
    if y >= p.behind_y:
        return MarkerObs(True, x, y, -180.0 if x < 0.5 else 180.0, 'behind')
    if x <= p.edge_margin:
        return MarkerObs(True, x, y, -90.0, 'left')
    if x >= 1.0 - p.edge_margin:
        return MarkerObs(True, x, y, 90.0, 'right')
    return MarkerObs(True, x, y, (x - 0.5) * p.hfov_deg, 'none')


def detect_marker(image_rgb: np.ndarray, params: MarkerParams) -> MarkerObs:
    """image_rgb: HxWx3 uint8 RGB 프레임 전체. 마커를 못 찾으면 MarkerObs(seen=False)."""
    h_img, w_img = image_rgb.shape[:2]
    if h_img == 0 or w_img == 0:
        return MarkerObs(False)
    hsv = cv2.cvtColor(np.ascontiguousarray(image_rgb[..., :3]), cv2.COLOR_RGB2HSV)
    mask = _in_hsv(hsv, params.hsv_lo, params.hsv_hi).astype(np.uint8)
    for x0, y0, x1, y1 in params.exclude:
        mask[int(y0 * h_img):int(np.ceil(y1 * h_img)), int(x0 * w_img):int(np.ceil(x1 * w_img))] = 0

    scale = w_img / params.ref_width
    size_lo, size_hi = params.size_px[0] * scale, params.size_px[1] * scale
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    best: Optional[tuple[float, int, float, float]] = None   # (hole, area, cx, cy)
    for i in range(1, n):
        x, y = int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP])
        w, h = int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])
        if not (size_lo <= w <= size_hi and size_lo <= h <= size_hi):
            continue
        if not (params.aspect[0] <= w / h <= params.aspect[1]):
            continue
        if area / (w * h) < params.min_fill:
            continue
        hole = _hole(mask, x, y, w, h)
        if params.min_hole > 0 and hole < params.min_hole:
            continue
        if best is None or (hole, area) > best[:2]:
            best = (hole, area, x + w / 2.0, y + h / 2.0)
    if best is None:
        return MarkerObs(False)
    return _place(best[2] / w_img, best[3] / h_img, params)


def make_signals(spec: Mapping) -> Callable[[np.ndarray], dict]:
    """카드 perception.quest_marker spec(GameCard.quest_marker())로 프레임 -> 신호 dict 함수를 만든다.

    반환 키: marker_seen(bool), marker_x, marker_y(float 0..1, 없으면 -1.0),
    marker_bearing(float 도. + 오른쪽, 없으면 0.0), marker_edge('none'|'left'|'right'|'behind').
    """
    params = MarkerParams.from_spec(spec)

    def signals(image: np.ndarray) -> dict:
        obs = detect_marker(image, params)
        return {
            'marker_seen': bool(obs.seen),
            'marker_x': float(obs.x),
            'marker_y': float(obs.y),
            'marker_bearing': float(obs.bearing_deg),
            'marker_edge': obs.edge,
        }

    return signals
