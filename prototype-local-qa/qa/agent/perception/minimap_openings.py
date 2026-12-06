"""미니맵 평면도의 문 틈(열린 곳) 방향. 미니맵 안의 회색 벽선에서 벽이 끊긴 곳(점선 문턱·벽 사이 틈)을 찾아,
플레이어 화살표에서 본 방위(deg)와 거리(ROI 픽셀)를 가까운 순으로 낸다. 신호만 낸다. 행동은 바꾸지 않는다.

미니맵은 카메라와 함께 돌아 화살표는 늘 위를 본다(minimap_route와 같다). 각도 0은 정면, +는 오른쪽, -는 왼쪽이다.
게임 카드의 값(화살표 색·벽 색 범위·가장자리 여백·문턱)은 params로만 받는다. 순수 함수 하나(detect_openings)이고 상태가 없다.

알고리즘
1. ROI를 HSV로 바꾼다. 화살표(카드 route.arrow와 같은 값)에서 기준점을 잡는다. 못 찾으면 openings는 비고 arrow는 None.
2. 벽 후보 = 채도 wall_s_max 이하이고 밝기가 wall_v 범위인 픽셀. 가장자리 여백(청록 테두리·시계·AREA 띠)과 화살표 둘레는 뺀다.
   베이지 위협 아이콘·노랑 경로·초록 화살표는 밝기·채도로 걸러진다(경로·아이콘은 wall_v 상한 위).
3. 벽 후보를 8-이웃 연결 성분으로 나눈다. 길이(가로·세로 큰 쪽)가 wall_min_extent 이상이면 벽 조각, 아니면 점(점선의 한 획).
4. 점선 문턱: 점들을 dash_link_px 이내끼리 잇고, 점 dash_min_pieces개 이상이 이은 무리를 문으로 낸다.
   벽 조각+점 수가 max_pieces를 넘는 지도(빽빽한 시가지)는 비용 상한으로 신호 없음(빈 목록)이다.
   자리는 무리 중심, 폭은 무리의 큰 쪽 길이.
5. 벽 사이 틈: 서로 다른 벽 조각의 끝점 쌍이 gap_px 범위 안에서 마주 보고(두 조각의 방향과 이은 선이 align_deg 이내),
   그 사이에 벽 픽셀이 없으면 틈의 중심을 문으로 낸다.
6. 같은 문이 둘로 잡히는 것은 merge_px 이내를 하나로 합친다. 화살표에서 가까운 순으로 max_openings개.

7. 벽 사이 틈의 중심이 경로(노랑, 카드 route 색) 둘레 route_near_px 안이면 kind를 route_gap으로 바꾼다(길이 이미 지나는 곳. 새 방향이 아님).

route_gap 판정의 경로 마스크는 색만 본다(minimap_route의 길이·구역 테두리 걸러내기를 쓰지 않는다). 노랑·주황 구역 테두리 옆의 틈도 route_gap이 될 수 있다.
실측(12-06 세 실행 180프레임, CPU 한 코어): 프레임당 평균 1.35 ms, p95 1.65 ms, 최대 16 ms.

한계(24프레임 육안 대조, 12-06 073716·165319·170418): 검출 정밀도 약 18/20이지만 열린 곳의 재현율은 약 30~40%다.
점선 문턱이 실제로 통과 가능한 문인지는 확인하지 못했다. 점선 상당수·희미한 틈을 놓친다. 그래서 신호는 '없음'이 흔하고,
'있으면 우선하는 힌트'로만 써야 한다(없다고 열린 곳이 없는 것이 아니다).

시험: python -m unittest agent.tests.test_minimap_openings
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Mapping, Optional, Sequence

import cv2
import numpy as np


@dataclass(frozen=True)
class OpeningParams:
    """카드 perception의 minimap_openings 값. 기본값이 없다(코어가 게임 값을 품지 않는다).

    arrow_hsv_lo/hi, arrow_area_px: 화살표(minimap_route와 같은 색·넓이 범위).
    wall_s_max, wall_v_lo, wall_v_hi: 벽 후보의 채도 상한과 밝기 범위.
    margin_px: ROI 가장자리에서 뺄 (왼, 위, 오른, 아래) 픽셀.
    arrow_clear_px: 화살표 중심에서 이 반지름 안은 벽 후보에서 뺀다.
    wall_min_extent_px: 벽 조각이 되는 최소 길이.
    dash_link_px, dash_min_pieces: 점선 문턱의 점 사이 최대 거리와 최소 점 수.
    gap_min_px, gap_max_px, align_deg: 벽 사이 틈의 간격 범위와 정렬 허용각.
    merge_px: 이 거리 안의 문 후보는 하나로 합친다.
    max_openings: 낼 문 수.
    icon_min_px, icon_fill: 두 변이 모두 icon_min_px보다 길고 채움이 icon_fill 이상인 덩어리는 아이콘으로 보고 버린다.
    door_box_px, door_min_area, door_fill: 두 변이 door_box_px 범위이고 넓이·채움이 이 이상인 작은 상자는 문 표시다.
    icon_clear_px: 베이지 위협 아이콘(색: 채도 낮은 주황 계열, 경로선보다 흐림) 둘레 이 반지름 안의 후보는 버린다.
    """
    arrow_hsv_lo: tuple
    arrow_hsv_hi: tuple
    arrow_area_px: tuple
    wall_s_max: int
    wall_v_lo: int
    wall_v_hi: int
    margin_px: tuple
    arrow_clear_px: int
    wall_min_extent_px: int
    dash_link_px: float
    dash_min_pieces: int
    gap_min_px: float
    gap_max_px: float
    align_deg: float
    merge_px: float
    max_openings: int
    icon_min_px: int
    icon_fill: float
    door_box_px: tuple
    door_min_area: int
    door_fill: float
    icon_clear_px: int
    max_pieces: int
    icon_hsv_lo: tuple
    icon_hsv_hi: tuple
    route_hsv_lo: tuple
    route_hsv_hi: tuple
    route_near_px: int

    @classmethod
    def from_spec(cls, spec: Mapping) -> "OpeningParams":
        arrow = spec['arrow']
        return cls(tuple(arrow['hsv_lo']), tuple(arrow['hsv_hi']), tuple(arrow['area_px']),
                   int(spec['wall_s_max']), int(spec['wall_v_lo']), int(spec['wall_v_hi']),
                   tuple(int(v) for v in spec['margin_px']), int(spec['arrow_clear_px']),
                   int(spec['wall_min_extent_px']), float(spec['dash_link_px']), int(spec['dash_min_pieces']),
                   float(spec['gap_min_px']), float(spec['gap_max_px']), float(spec['align_deg']),
                   float(spec['merge_px']), int(spec['max_openings']), int(spec['icon_min_px']),
                   float(spec['icon_fill']), tuple(int(v) for v in spec['door_box_px']), int(spec['door_min_area']),
                   float(spec['door_fill']), int(spec['icon_clear_px']), int(spec['max_pieces']),
                   tuple(int(v) for v in spec['icon_hsv_lo']), tuple(int(v) for v in spec['icon_hsv_hi']),
                   tuple(int(v) for v in spec['route']['hsv_lo']), tuple(int(v) for v in spec['route']['hsv_hi']),
                   int(spec['route_near_px']))


@dataclass(frozen=True)
class Opening:
    bearing_deg: float     # 0 정면, + 오른쪽
    dist_px: float         # 화살표에서 ROI 픽셀
    width_px: float
    kind: str              # dash(점선 문턱) | gap(벽 사이 틈) | door(문 상자) | route_gap(경로가 가로지르는 벽 틈)
    x: float               # ROI 픽셀 좌표
    y: float


@dataclass(frozen=True)
class OpeningObs:
    arrow: Optional[tuple]
    openings: tuple        # Opening, 가까운 순


def _in_hsv(hsv: np.ndarray, lo: Sequence[int], hi: Sequence[int]) -> np.ndarray:
    return ((hsv[..., 0] >= lo[0]) & (hsv[..., 0] <= hi[0]) & (hsv[..., 1] >= lo[1]) & (hsv[..., 1] <= hi[1])
            & (hsv[..., 2] >= lo[2]) & (hsv[..., 2] <= hi[2]))


def _find_arrow(mask: np.ndarray, area: Sequence[int]) -> Optional[tuple]:
    n, _, stats, cent = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    best = None
    cx = mask.shape[1] / 2
    for i in range(1, n):
        if area[0] <= stats[i, cv2.CC_STAT_AREA] <= area[1]:
            score = abs(cent[i][0] - cx)
            if best is None or score < best[0]:
                best = (score, cent[i])
    return None if best is None else (float(best[1][0]), float(best[1][1]))


def wall_mask(roi_rgb: np.ndarray, params: OpeningParams, arrow: Optional[tuple]) -> np.ndarray:
    """벽 후보 마스크(bool). 테스트·시각 확인용으로 따로 낸다."""
    hsv = cv2.cvtColor(np.ascontiguousarray(roi_rgb), cv2.COLOR_RGB2HSV)
    s, v = hsv[..., 1], hsv[..., 2]
    mask = (s <= params.wall_s_max) & (v >= params.wall_v_lo) & (v <= params.wall_v_hi)
    h, w = mask.shape
    ml, mt, mr, mb = params.margin_px
    mask[:, :ml] = False
    mask[:mt, :] = False
    mask[:, max(0, w - mr):] = False
    mask[max(0, h - mb):, :] = False
    if arrow is not None:
        yy, xx = np.ogrid[:h, :w]
        mask &= (xx - arrow[0]) ** 2 + (yy - arrow[1]) ** 2 > params.arrow_clear_px ** 2
    # 밝은 아이콘(베이지 위협 아이콘 등) 둘레 1칸은 번진 가장자리라 뺀다
    bright = cv2.dilate((v > params.wall_v_hi).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return mask & ~bright


def _axis_ends(pts: np.ndarray) -> tuple:
    """점 모음(N,2의 x,y)의 주축 방향 단위벡터와 양 끝점."""
    c = pts.mean(axis=0)
    _, _, vt = np.linalg.svd((pts - c).astype(np.float64), full_matrices=False) if len(pts) > 1 else (None, None, np.array([[1.0, 0.0]]))
    d = vt[0]
    t = (pts - c) @ d
    return d, pts[int(t.argmin())], pts[int(t.argmax())]


def _angle_between(a: np.ndarray, b: np.ndarray) -> float:
    """두 방향(부호 무시) 사이 각(도), 0..90."""
    cosv = abs(float(a @ b)) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-9)
    return math.degrees(math.acos(min(1.0, cosv)))


def detect_openings(rgb: np.ndarray, roi: Sequence[float], *, params: OpeningParams) -> OpeningObs:
    """rgb: HxWx3 uint8 RGB 프레임 전체. roi: (x0, y0, x1, y1) 프레임 비율."""
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = int(roi[0] * w), int(roi[1] * h), int(roi[2] * w), int(roi[3] * h)
    crop = rgb[y0:y1, x0:x1, :3]
    if crop.size == 0:
        return OpeningObs(None, ())
    hsv = cv2.cvtColor(np.ascontiguousarray(crop), cv2.COLOR_RGB2HSV)
    arrow = _find_arrow(_in_hsv(hsv, params.arrow_hsv_lo, params.arrow_hsv_hi), params.arrow_area_px)
    if arrow is None:
        return OpeningObs(None, ())
    mask = wall_mask(crop, params, arrow)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    walls, dots = [], []
    cands: list = []                                        # (x, y, width, kind)
    for i in range(1, n):
        bw, bh, area = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT], stats[i, cv2.CC_STAT_AREA]
        extent = max(bw, bh)
        if area < 2:
            continue
        fill = area / float(bw * bh)
        if min(bw, bh) > params.icon_min_px and fill >= params.icon_fill:     # 위협 아이콘·큰 표시: 벽도 문도 아님
            continue
        lo, hi = params.door_box_px
        if lo <= bw <= hi and lo <= bh <= hi and area >= params.door_min_area and fill >= params.door_fill:
            cands.append((float(cent[i][0]), float(cent[i][1]), float(extent), 'door'))   # 벽에 붙은 문 표시(작은 상자)
            continue
        (walls if extent >= params.wall_min_extent_px else dots).append(i)
    if len(walls) + len(dots) > params.max_pieces:          # 조각이 너무 많은 지도(비용 상한): 신호 없음
        return OpeningObs(arrow, ())
    # 점선 문턱: 점 무리
    if len(dots) >= params.dash_min_pieces:
        dc = np.array([cent[i] for i in dots])
        parent = list(range(len(dots)))

        def find(a: int) -> int:
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a
        for a in range(len(dots)):
            for b in range(a + 1, len(dots)):
                if float(np.hypot(*(dc[a] - dc[b]))) <= params.dash_link_px:
                    parent[find(a)] = find(b)
        groups: dict = {}
        for a in range(len(dots)):
            groups.setdefault(find(a), []).append(a)
        for members in groups.values():
            if len(members) >= params.dash_min_pieces:
                pts = dc[members]
                ext = float(max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1])))
                cands.append((float(pts[:, 0].mean()), float(pts[:, 1].mean()), ext, 'dash'))
    # 벽 사이 틈: 서로 다른 벽 조각의 마주 보는 끝점
    info = []
    for i in walls:
        bx, by = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP]
        ys, xs = np.where(lab[by:by + stats[i, cv2.CC_STAT_HEIGHT], bx:bx + stats[i, cv2.CC_STAT_WIDTH]] == i)
        pts = np.stack([xs + bx, ys + by], axis=1)
        d, p0, p1 = _axis_ends(pts)
        info.append((i, d, p0, p1))
    for a in range(len(info)):
        for b in range(a + 1, len(info)):
            ia, da, a0, a1 = info[a]
            ib, db, b0, b1 = info[b]
            best = None
            for pa in (a0, a1):
                for pb in (b0, b1):
                    dist = float(np.hypot(*(pa - pb)))
                    if params.gap_min_px <= dist <= params.gap_max_px and (best is None or dist < best[0]):
                        best = (dist, pa, pb)
            if best is None:
                continue
            dist, pa, pb = best
            link = (pb - pa).astype(np.float64)
            if _angle_between(da, link) > params.align_deg or _angle_between(db, link) > params.align_deg:
                continue
            steps = np.linspace(0.2, 0.8, 5)
            between = [(int(round(pa[1] + link[1] * t)), int(round(pa[0] + link[0] * t))) for t in steps]
            if any(mask[yy, xx] for yy, xx in between if 0 <= yy < mask.shape[0] and 0 <= xx < mask.shape[1]):
                continue
            mid = (pa + pb) / 2.0
            cands.append((float(mid[0]), float(mid[1]), dist, 'gap'))
    # 가까운 것끼리 합치고 거리순
    beige = _in_hsv(hsv, params.icon_hsv_lo, params.icon_hsv_hi)
    zone = cv2.dilate(beige.astype(np.uint8), np.ones((2 * params.icon_clear_px + 1,) * 2, np.uint8)) > 0
    cands = [c for c in cands if not zone[min(max(int(round(c[1])), 0), zone.shape[0] - 1),
                                         min(max(int(round(c[0])), 0), zone.shape[1] - 1)]]
    cands.sort(key=lambda c: math.hypot(c[0] - arrow[0], c[1] - arrow[1]))
    kept: list = []
    for c in cands:
        if any(math.hypot(c[0] - k[0], c[1] - k[1]) <= params.merge_px for k in kept):
            continue
        kept.append(c)
    # 경로(노랑)가 벽을 가로지르는 곳의 벽 틈은 길이 이미 지나가는 곳이라 새 방향이 아니다: route_gap으로 구분한다
    route = cv2.dilate(_in_hsv(hsv, params.route_hsv_lo, params.route_hsv_hi).astype(np.uint8),
                       np.ones((2 * params.route_near_px + 1,) * 2, np.uint8)) > 0
    out = []
    for x, y, width, kind in kept[:params.max_openings]:
        if kind == 'gap' and route[min(max(int(round(y)), 0), route.shape[0] - 1),
                                   min(max(int(round(x)), 0), route.shape[1] - 1)]:
            kind = 'route_gap'
        dx, dy = x - arrow[0], y - arrow[1]
        out.append(Opening(float(math.degrees(math.atan2(dx, -dy))), float(math.hypot(dx, dy)), float(width), kind,
                           float(x), float(y)))
    return OpeningObs(arrow, tuple(out))


def make_signals(spec: Mapping, roi: Sequence[float]) -> Callable[[np.ndarray], dict]:
    """카드 perception의 minimap_openings spec과 미니맵 ROI로 프레임 -> 신호 dict 함수를 만든다.
    반환 키: minimap_openings(list of {bearing_deg, dist_px, width_px, kind}, 가까운 순, 화살표를 못 찾으면 빈 목록)."""
    params = OpeningParams.from_spec(spec)

    def signals(image: np.ndarray) -> dict:
        obs = detect_openings(image, roi, params=params)
        return {'minimap_openings': [{'bearing_deg': round(o.bearing_deg, 1), 'dist_px': round(o.dist_px, 1),
                                      'width_px': round(o.width_px, 1), 'kind': o.kind} for o in obs.openings]}
    return signals


def build(spec: Mapping, card) -> Callable[[np.ndarray], dict]:
    """등록표용: 화살표 색·경로 색·ROI는 카드의 perception.minimap_route에서 가져온다(없으면 ValueError)."""
    route = card.minimap_route()
    if route is None:
        raise ValueError('minimap_openings에는 카드의 perception.minimap_route가 필요합니다')
    return make_signals({**spec, 'arrow': route['arrow'], 'route': route['route']}, route['roi'])
