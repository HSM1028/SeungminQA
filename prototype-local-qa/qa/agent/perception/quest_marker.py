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
5. ring 절이 있으면 3의 마커가 없을 때만 템플릿으로 고리 아이콘(채움이 낮아 2를 못 넘는 모양)을 찾는다: ring의
   HSV 마스크(exclude는 같다)를 한 번 팽창한 성분 가운데 템플릿 크기에 견줄 만한 것의 둘레에서 회색조
   TM_CCOEFF_NORMED가 gt를 넘고, 맞춘 자리에 그 색이 RING_MIN_FRAC 이상인 것 가운데 점수가 가장 높은 것.
   위치(템플릿 중심)와 bearing·edge는 4와 같다. ring.near가 참이면 고리로 찾은 관측(behind는 빼고)은 close다(게임이 가까운 목표에만
   그 아이콘을 띄운다는 카드의 주장). 신호 objective_close는 ring.near가 참일 때만 낸다(mission의 marker_near가 읽는다).

시험: python -m unittest agent.tests.test_quest_marker
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, Mapping, Optional, Sequence

import cv2
import numpy as np

from agent.perception.prompt_cue import load_template

RING_PAD = 8            # 성분 둘레에 더해 템플릿을 맞추는 여백(ref_width 기준 px)
RING_MIN_FRAC = 0.03    # 맞춘 자리에서 ring 색 화소의 최소 비율(어두운 곳의 우연한 상관을 버린다)


@dataclass(frozen=True, eq=False)
class RingParams:
    """perception.quest_marker.ring: 고리 아이콘의 회색조 템플릿(ref_width 폭에서 오린 것), 색 범위, 점수 문턱."""
    template: np.ndarray
    hsv_lo: tuple[int, int, int]
    hsv_hi: tuple[int, int, int]
    gt: float
    near: bool = False

    @classmethod
    def from_spec(cls, spec: Mapping) -> "RingParams":
        """template은 읽을 수 있는 경로여야 한다(GameCard.quest_marker()가 카드 폴더 기준으로 풀어 준다)."""
        return cls(template=load_template(spec['template']),
                   hsv_lo=tuple(int(v) for v in spec['hsv_lo']),
                   hsv_hi=tuple(int(v) for v in spec['hsv_hi']),
                   gt=float(spec['gt']), near=bool(spec.get('near', False)))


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
    ring: Optional[RingParams] = None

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
            ring=None if spec.get('ring') is None else RingParams.from_spec(spec['ring']),
        )


@dataclass(frozen=True)
class MarkerObs:
    seen: bool
    x: float = -1.0            # 0..1, 없으면 -1.0
    y: float = -1.0
    bearing_deg: float = 0.0   # + 오른쪽, 없으면 0.0
    edge: str = 'none'         # 'none' | 'left' | 'right' | 'behind'
    close: bool = False        # ring.near인 고리 아이콘으로 찾았다


def _in_hsv(hsv: np.ndarray, lo: Sequence[int], hi: Sequence[int]) -> np.ndarray:
    return cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8)) != 0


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


def _mask(hsv: np.ndarray, lo: Sequence[int], hi: Sequence[int], params: MarkerParams) -> np.ndarray:
    """색 범위 마스크(0/255 uint8). exclude 사각형은 0."""
    h_img, w_img = hsv.shape[:2]
    mask = cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
    for x0, y0, x1, y1 in params.exclude:
        mask[int(y0 * h_img):int(np.ceil(y1 * h_img)), int(x0 * w_img):int(np.ceil(x1 * w_img))] = 0
    return mask


def _find_ring(rgb: np.ndarray, hsv: np.ndarray, params: MarkerParams) -> Optional[tuple[float, float]]:
    """고리 아이콘의 중심 (px, py). 없으면 None(모듈 설명 5)."""
    ring = params.ring
    scale = rgb.shape[1] / params.ref_width
    tmpl = ring.template
    if scale != 1:
        tmpl = cv2.resize(tmpl, (max(1, round(tmpl.shape[1] * scale)), max(1, round(tmpl.shape[0] * scale))),
                          interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    th, tw = tmpl.shape
    pad = max(1, round(RING_PAD * scale))
    mask = _mask(hsv, ring.hsv_lo, ring.hsv_hi, params)
    bx, by, bw, bh = cv2.boundingRect(mask)
    if bw == 0 or bh == 0:
        return None
    rx0, ry0 = max(0, bx - 1), max(0, by - 1)
    rx1, ry1 = min(mask.shape[1], bx + bw + 1), min(mask.shape[0], by + bh + 1)
    sub = cv2.dilate(mask[ry0:ry1, rx0:rx1], np.ones((3, 3), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(sub, connectivity=8)
    best: Optional[tuple[float, float, float]] = None   # (score, cx, cy)
    for i in range(1, n):
        x = rx0 + int(stats[i, cv2.CC_STAT_LEFT])
        y = ry0 + int(stats[i, cv2.CC_STAT_TOP])
        w, h = int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT])
        if not (0.3 * tw <= w <= 1.8 * tw and 0.4 * th <= h <= 1.8 * th):
            continue
        x0, y0 = max(0, x - pad), max(0, y - pad)
        win_rgb = rgb[y0:y + h + pad, x0:x + w + pad]
        if win_rgb.shape[0] < th or win_rgb.shape[1] < tw:
            continue
        # v5.31 L1: convert only candidate bounding box instead of full 1280x720 RGB2GRAY
        win = cv2.cvtColor(np.ascontiguousarray(win_rgb), cv2.COLOR_RGB2GRAY)
        _, score, _, (lx, ly) = cv2.minMaxLoc(cv2.matchTemplate(win, tmpl, cv2.TM_CCOEFF_NORMED))
        if not score > ring.gt or (best is not None and score <= best[0]):
            continue
        patch = mask[y0 + ly:y0 + ly + th, x0 + lx:x0 + lx + tw]
        if np.count_nonzero(patch) < RING_MIN_FRAC * patch.size:
            continue
        best = (score, x0 + lx + tw / 2.0, y0 + ly + th / 2.0)
    return None if best is None else best[1:]


def detect_marker(image_rgb: np.ndarray, params: MarkerParams) -> MarkerObs:
    """image_rgb: HxWx3 uint8 RGB 프레임 전체. 마커를 못 찾으면 MarkerObs(seen=False)."""
    from agent.perception.fast import rgb_to_hsv_cached
    h_img, w_img = image_rgb.shape[:2]
    if h_img == 0 or w_img == 0:
        return MarkerObs(False)
    hsv = rgb_to_hsv_cached(image_rgb)
    rgb = image_rgb[..., :3]
    mask = _mask(hsv, params.hsv_lo, params.hsv_hi, params)

    scale = w_img / params.ref_width
    size_lo, size_hi = params.size_px[0] * scale, params.size_px[1] * scale
    bx, by, bw, bh = cv2.boundingRect(mask)
    if bw == 0 or bh == 0:
        n, stats = 1, None
    else:
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask[by:by + bh, bx:bx + bw], connectivity=8)
    best: Optional[tuple[float, int, float, float]] = None   # (hole, area, cx, cy)
    for i in range(1, n):
        x = bx + int(stats[i, cv2.CC_STAT_LEFT])
        y = by + int(stats[i, cv2.CC_STAT_TOP])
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
        found = None if params.ring is None else _find_ring(rgb, hsv, params)
        if found is None:
            return MarkerObs(False)
        obs = _place(found[0] / w_img, found[1] / h_img, params)
        # 아래에 붙은 것(behind)은 close로 치지 않는다: 목표가 발아래면 돌아도 아래에 남아 되풀이해 돌게 된다
        return replace(obs, close=params.ring.near and obs.edge != 'behind')
    return _place(best[2] / w_img, best[3] / h_img, params)


def make_signals(spec: Mapping) -> Callable[[np.ndarray], dict]:
    """카드 perception.quest_marker spec(GameCard.quest_marker())로 프레임 -> 신호 dict 함수를 만든다.

    반환 키: marker_seen(bool), marker_x, marker_y(float 0..1, 없으면 -1.0),
    marker_bearing(float 도. + 오른쪽, 없으면 0.0), marker_edge('none'|'left'|'right'|'behind').
    """
    params = MarkerParams.from_spec(spec)

    def signals(image: np.ndarray) -> dict:
        obs = detect_marker(image, params)
        out = {
            'marker_seen': bool(obs.seen),
            'marker_x': float(obs.x),
            'marker_y': float(obs.y),
            'marker_bearing': float(obs.bearing_deg),
            'marker_edge': obs.edge,
        }
        if params.ring is not None and params.ring.near:
            out['objective_close'] = bool(obs.close)
        return out

    return signals
