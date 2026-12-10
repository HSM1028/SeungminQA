"""미니맵 GPS 경로 방향. 미니맵에서 플레이어 화살표와 경로 선을 찾아 몇 도 돌려야 하는지 낸다.
게임 카드의 perception.minimap_route가 색·픽셀 값(RouteParams)을 주고, 이 모듈은 값을 인자로만 받는다.

미니맵은 카메라와 함께 돌아서 플레이어 화살표는 늘 위를 본다. 그러므로 화면 위가 지금 보는 방향이다.
각도 0은 정면, +는 오른쪽, -는 왼쪽이다. 순수 함수 하나(detect_route)이고 상태가 없다.

알고리즘(실제 프레임 12장에서 눈으로 확인한 시제품 route_v3과 같은 문턱):
1. ROI를 HSV(OpenCV 0..180)로 바꾼다. 화살표와 경로는 각자 채널별 [lo, hi] 범위(양 끝 포함)로 가른다.
2. ROI 아래 bottom_band 비율의 띠(글자 띠 등)는 화살표와 경로 모두에서 뺀다.
3. 화살표는 넓이가 알맞은 연결 성분 가운데 ROI 가로 가운데에 가장 가까운 것의 중심이다.
4. 경로는 너무 작은 덩어리(퀘스트 아이콘 등)를 뺀 연결 성분이다. route_close_px가 있으면 그 뒤에 닫기 연산으로
   작은 틈(아이콘에 가린 자리)을 잇는다.
5. 화살표에서 가장 가까운 경로 픽셀을 시작점으로 삼아 8-이웃 BFS로 가장 먼 픽셀까지의 길을 되짚고,
   시작점에서 look_px칸 앞 픽셀을 겨눈다. 경로가 look_px보다 멀리 떨어져 있으면 가장 가까운 점을 겨눈다.
6. branch_ring_px가 있으면 화살표 중심에서 그 반지름의 원과 만나는 경로 갈래를 모두 낸다(RouteObs.branches).
   갈래마다 5.와 같은 규칙으로 겨눌 점을 잡고, 겨눌 점이 같은 갈래는 하나로 낸다(look_px 안에서 같은 길이고 그 뒤
   원 안에서 갈라지는 갈래는 지금 조향이 같으므로 합친다. 실행 153728 프레임의 약 4분의 1에서 이렇게 합쳐졌다). 지하에서 경로가 화살표 근처에서 여러 갈래로 보여 "가장 멀리
   뻗은 끝" 하나만 고르면 지도가 돌 때마다 다른 갈래를 고르기 때문이다(12-05 실측). 호출자가 갈래를 따라간다.
   바깥 원이 보는 갈래가 하나뿐이고 그 갈래가 뒤(|각도| > INNER_BEHIND_DEG)를 향하면, look_px 반지름의
   안쪽 원과 만나는 호도 갈래로 더한다(주 갈래의 길이 지나는 호는 뺀다). 경로가 앞에서 그리는 작은 닫힌 고리는 통째로
   바깥 원 안에 들어 갈래로 잡히지 않았다(12-05 실행 034856·040056, 주차장 위층에서 [173, -4]가 [173]이 되어 잎이
   21번쯤 뒤돌았다). 화살표가 선을 가려 고리가 따로 떨어진 덩어리가 되므로 화살표 근처의 덩어리를 모두 본다. 이 경우
   (경로를 등지고 섰을 때 등)에는 화살표 옆 구역 테두리도 갈래로 낄 수 있다. 그 밖의 경우는 그대로다.

카드에 stall이 있으면 막힘 감지용 신호 route_thumb(미니맵 16x16 4비트 축소 그림, route_thumb)도 낸다. 걸으면 미니맵이 화살표 밑에서
흐르므로 이 그림이 한동안 안 변하면 벽에 걸린 것이다(화면 움직임은 벽 모서리에서 계속 커서 막힘으로 안 잡혔다).

입력 프레임은 (H, W, 3) uint8 RGB다(harness.capture, contracts.Frame과 같다). roi는 (x0, y0, x1, y1) 프레임 비율.
params는 detect_route의 필수 키워드 인자다. 호출자가 functools.partial(detect_route, params=...)로 감싸 쓴다.

카드에 threat가 있으면 위협 아이콘 신호(threat_icons)도 낸다. 아직 경계 전인 NPC 적은 미니맵에 작은 흐린 베이지 아이콘으로
보이고(경보가 켜지면 붉은 원), 지금까지 적을 알아챈 것은 늘 경로가 그 아이콘 무리 바로 옆을 지난 뒤였다. 가장 가까운 아이콘의
방향과 거리를 내면 잎이 멈추고 그쪽을 볼 수 있다.
threat.alert가 있으면 경보가 켜진 빨간 표시(threat_alerts)도 같은 꼴의 신호(threat_alert_bearing_deg·threat_alert_dist)로 낸다.

시험: python -m unittest agent.tests.test_minimap_route
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Callable, Mapping, Optional, Sequence

import cv2
import numpy as np

THUMB_N = 16              # route_thumb 축소 그림의 한 변(칸)
INNER_BEHIND_DEG = 90.0   # 바깥 원의 유일한 갈래가 이보다 더 뒤(|각도|)를 향할 때만 안쪽 원 갈래를 더한다
CORNER_MIN_STEP_PX = 4    # 급커브·헤어핀 코너 정점 최소 인덱스(ROI 픽셀)
CORNER_MAX_DEV_PX = 3.0   # 시작점→조준점 현(chord)에서 허용할 최대 수직 편차(벽 가로지르기 방지)
CORNER_CHORD_GAP_PX = 3   # 현이 경로 마스크 밖 빈 공간으로 이 반경(픽셀) 초과 이탈할 때 벽 가로지르기로 판정
CORNER_MIN_BEND_COS = 0.25  # 마스크가 없을 때 폴백 꺾임 문턱(약 75도)
ARROW_ANCHOR_BEND_COS = 0.50  # 짧은 실내 경로에서 화살표→시드→끝 꺾임 정지 문턱(약 60도)
SHORT_ROUTE_LOOK_MIN_PX = 6   # 짧은 경로(reach < look_px * HAIRPIN_REACH_MULT) 최소 룩어헤드(ROI 픽셀)
SHORT_ROUTE_LOOK_FRAC = 0.45  # 짧은 경로에서 끝점까지 한 번에 단축하지 않도록 path 길이의 이 비율만 앞을 본다
HAIRPIN_REACH_MULT = 1.5  # 유클리드 도달 거리가 look_px * 이 배수 미만이고 경로가 접혀 있으면 BFS 측지 끝점 사용
HAIRPIN_EXTRA_PX = 4.0

@dataclass(frozen=True)
class RouteParams:
    """게임 카드 perception.minimap_route에서 온 색·픽셀 값. 기본값이 없다(코어가 게임 값을 품지 않는다).

    *_lo/*_hi는 HSV(H는 OpenCV 0..180) 채널마다 lo <= v <= hi(양 끝 포함)다.
    arrow_area: 화살표 연결 성분의 넓이 범위(ROI 픽셀).
    route_min_extent, route_min_area: 경로 덩어리가 되려면 가로나 세로 길이가 route_min_extent 이상이고
        넓이가 route_min_area 이상이어야 한다(작은 아이콘 제거).
    bottom_band: ROI 아래 이 비율은 화살표·경로 후보에서 뺀다(글자 띠의 붉은 가장자리가 섞인다).
    look_px: 경로를 따라 몇 칸 앞을 겨누는가(ROI 픽셀).
    seed_slack_px: 화살표에서 가장 가까운 경로 거리보다 이만큼(ROI 픽셀) 안에 닿는 덩어리를 경로 후보로 본다.
    """
    arrow_lo: tuple[int, int, int]
    arrow_hi: tuple[int, int, int]
    arrow_area: tuple[int, int]
    route_lo: tuple[int, int, int]
    route_hi: tuple[int, int, int]
    route_min_extent: int
    route_min_area: int
    bottom_band: float
    look_px: int
    seed_slack_px: float
    route_close_px: int = 0
    """끊긴 경로를 잇는 닫기 연산의 지름(ROI 픽셀). 0이면 잇지 않는다(선택 값이라 이것만 기본값이 있다).
    경로 선이 차량·NPC 아이콘에 가려 끊기면 화살표 쪽 토막이 짧아져, 옆에 붙은 구역 테두리가 더 멀리 뻗은
    덩어리로 뽑힌다(12-04 실측)."""
    branch_ring_px: int = 0
    """화살표 중심에서 이 반지름(ROI 픽셀)의 원과 만나는 경로 갈래를 낸다(RouteObs.branches, 겨눌 점이 같은 갈래는 하나).
    0이면 내지 않는다."""
    route_max_radius_px: float = 0.0
    """경로 선 두께보다 굵은 원형 퀘스트 아이콘 덩어리를 거리변환(dt > max_radius_px)으로 분리해 시드·끝점 끌림을 막는다.
    0 이하이면 비활성."""

    @classmethod
    def from_spec(cls, spec: Mapping) -> "RouteParams":
        """GameCard.minimap_route()의 spec에서 만든다(roi는 쓰지 않는다)."""
        arrow, route = spec['arrow'], spec['route']
        return cls(
            arrow_lo=tuple(int(v) for v in arrow['hsv_lo']),
            arrow_hi=tuple(int(v) for v in arrow['hsv_hi']),
            arrow_area=tuple(int(v) for v in arrow['area_px']),
            route_lo=tuple(int(v) for v in route['hsv_lo']),
            route_hi=tuple(int(v) for v in route['hsv_hi']),
            route_min_extent=int(route['min_extent_px']),
            route_min_area=int(route['min_area_px']),
            bottom_band=float(spec['bottom_band']),
            look_px=int(spec['look_px']),
            seed_slack_px=float(spec['seed_slack_px']),
            route_close_px=int(route.get('close_px') or 0),
            branch_ring_px=int(spec.get('branch_ring_px') or 0),
            route_max_radius_px=float(route.get('max_radius_px') or 0.0),
        )


@dataclass(frozen=True)
class RouteObs:
    arrow: Optional[tuple[float, float]]   # ROI 픽셀 좌표(x, y). 화살표를 못 찾으면 None
    visible: bool                          # 경로가 보이는가(화살표가 없으면 False)
    angle_deg: float = 0.0                 # 목표 방향. 0 정면, + 오른쪽
    dist_px: float = 0.0                   # 화살표에서 가장 가까운 경로까지(ROI 픽셀)
    path_px: int = 0                       # 되짚은 길의 길이
    branches: tuple[float, ...] = ()       # 화살표 둘레 원과 만나는 갈래들의 방향(도). 비어 있지 않으면 첫 원소가 angle_deg
    reach_px: float = 0.0                  # 화살표에서 주 경로 성분 최원점까지 직선 거리(ROI 픽셀)


def _in_range(a: np.ndarray, lo: int, hi: int) -> np.ndarray:
    return (a >= lo) & (a <= hi)


def _in_hsv(hsv: np.ndarray, lo: Sequence[int], hi: Sequence[int]) -> np.ndarray:
    return cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8)) != 0


def _hsv_roi(rgb: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    """Reuse thread-local full-frame HSV inside FastPerception, or convert only the minimap ROI standalone."""
    from agent.perception.fast import _HSV_TLS
    entry = getattr(_HSV_TLS, 'entry', None)
    if entry is not None and entry[0] is rgb and entry[1] is not None:
        return entry[1][y0:y1, x0:x1]
    return cv2.cvtColor(np.ascontiguousarray(rgb[y0:y1, x0:x1, :3]), cv2.COLOR_RGB2HSV)


def _find_arrow(mask: np.ndarray, area: tuple[int, int]) -> Optional[tuple[float, float]]:
    n, _, stats, cent = cv2.connectedComponentsWithStats(mask, connectivity=8)
    best = None
    cx = mask.shape[1] / 2
    for i in range(1, n):
        if area[0] <= stats[i, cv2.CC_STAT_AREA] <= area[1]:
            score = abs(cent[i][0] - cx)
            if best is None or score < best[0]:
                best = (score, cent[i])
    return None if best is None else (float(best[1][0]), float(best[1][1]))


def _keep_route(mask: np.ndarray, min_extent: int, min_area: int) -> np.ndarray:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros(mask.shape, bool)
    for i in range(1, n):
        extent = max(stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT])
        if extent >= min_extent and stats[i, cv2.CC_STAT_AREA] >= min_area:
            keep |= lab == i
    return keep


def _strip_thick_blobs(mask: np.ndarray, max_radius_px: float) -> np.ndarray:
    """선로 반폭(max_radius_px)을 초과하는 둥근 아이콘 코어(dt > max_radius_px)에서 반경 round(2 * max_radius_px)(테두리·후광 포함)을 덜어낸다."""
    u8 = mask.astype(np.uint8)
    dt = cv2.distanceTransform(u8, cv2.DIST_L2, 5)
    core = (dt > float(max_radius_px)).astype(np.uint8)
    if not core.any():
        return u8
    k = max(3, int(round(float(max_radius_px) * 2.0)) * 2 + 1)
    dil = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return np.where(dil > 0, 0, u8).astype(np.uint8)


def _bfs(mask: np.ndarray, start: tuple[int, int]):
    h, w = mask.shape
    dist = np.full(mask.shape, -1, np.int32)
    prev: dict[tuple[int, int], tuple[int, int]] = {}
    dist[start] = 0
    q = deque([start])
    while q:
        y, x = q.popleft()
        d = dist[y, x] + 1
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and dist[ny, nx] < 0:
                    dist[ny, nx] = d
                    prev[(ny, nx)] = (y, x)
                    q.append((ny, nx))
    return dist, prev


def _chord_leaves_mask(mask: np.ndarray, p0: tuple[int, int], p1: tuple[int, int], gap: int) -> bool:
    """두 점을 잇는 직선 현이 경로 마스크에서 체비쇼프 반경 gap 픽셀을 초과해 벗어나는지 검사한다."""
    y0, x0 = float(p0[0]), float(p0[1])
    y1, x1 = float(p1[0]), float(p1[1])
    steps = max(int(np.hypot(y1 - y0, x1 - x0)), 1)
    h, w = mask.shape
    for s in range(1, steps):
        t = s / steps
        cy = int(round(y0 + (y1 - y0) * t))
        cx = int(round(x0 + (x1 - x0) * t))
        if not mask[max(0, cy - gap):min(h, cy + gap + 1), max(0, cx - gap):min(w, cx + gap + 1)].any():
            return True
    return False


def _aim(path: Sequence[tuple[int, int]], dstart: float, look_px: int,
         mask: Optional[np.ndarray] = None,
         anchor: Optional[tuple[float, float]] = None,
         short_route: bool = False) -> tuple[int, int]:
    """시작점 -> 끝 순서의 길에서 겨눌 픽셀(y, x). 직선·완만한 길은 look_px 앞, 짧은 실내 경로는 초반 비율로 줄이고 급커브는 코너 정점에서 멈춘다."""
    if dstart > look_px or len(path) <= 1:
        return path[0]
    eff_look = min(look_px, max(SHORT_ROUTE_LOOK_MIN_PX, int(len(path) * SHORT_ROUTE_LOOK_FRAC))) if short_route else look_px
    end = min(eff_look, len(path) - 1)
    # 짧은 경로라도 선로 자체가 직선인 옆 오프셋 토막(f56/f87 등)은 화살표 수선으로 접지 않고 선로를 따라 겨눈다.
    use_anchor = False
    if short_route and anchor is not None and end > CORNER_MIN_STEP_PX:
        p0y, p0x = float(path[0][0]), float(path[0][1])
        pey, pex = float(path[end][0]), float(path[end][1])
        pdy, pdx = pey - p0y, pex - p0x
        pseg = float(np.hypot(pdy, pdx))
        if pseg >= 1e-3:
            path_dev = max(abs((py - p0y) * pdx - (px - p0x) * pdy) / pseg for py, px in path[1:end])
            use_anchor = path_dev >= 2.0
    y0, x0 = (float(anchor[0]), float(anchor[1])) if use_anchor else (float(path[0][0]), float(path[0][1]))
    min_apex = 0 if use_anchor else CORNER_MIN_STEP_PX
    for _ in range(2):
        if end <= min_apex:
            break
        ey, ex = float(path[end][0]), float(path[end][1])
        dy, dx = ey - y0, ex - x0
        seg = float(np.hypot(dy, dx))
        apex_i = -1
        max_dev = 0.0
        start_i = 0 if use_anchor else 1
        for i in range(start_i, end):
            py, px = float(path[i][0]), float(path[i][1])
            dev = float(np.hypot(py - y0, px - x0)) if seg < 1e-3 else abs((py - y0) * dx - (px - x0) * dy) / seg
            if dev > max_dev:
                max_dev = dev
                apex_i = i
        if apex_i < min_apex or max_dev <= CORNER_MAX_DEV_PX:
            break
        if use_anchor:
            v1y, v1x = float(path[apex_i][0]) - y0, float(path[apex_i][1]) - x0
            v2y, v2x = ey - float(path[apex_i][0]), ex - float(path[apex_i][1])
            n1, n2 = float(np.hypot(v1y, v1x)), float(np.hypot(v2y, v2x))
            void_cut = bool(mask is not None and apex_i >= CORNER_MIN_STEP_PX and _chord_leaves_mask(mask, path[0], path[end], CORNER_CHORD_GAP_PX))
            if not void_cut and (n1 < 4.0 or n2 < 4.0 or (v1y * v2y + v1x * v2x) / (n1 * n2) > ARROW_ANCHOR_BEND_COS):
                break
        elif mask is not None:
            if not _chord_leaves_mask(mask, path[0], path[end], CORNER_CHORD_GAP_PX):
                break
        else:
            v1y, v1x = float(path[apex_i][0]) - y0, float(path[apex_i][1]) - x0
            v2y, v2x = ey - float(path[apex_i][0]), ex - float(path[apex_i][1])
            n1, n2 = float(np.hypot(v1y, v1x)), float(np.hypot(v2y, v2x))
            if n1 < 4.0 or n2 < 4.0 or (v1y * v2y + v1x * v2x) / (n1 * n2) > CORNER_MIN_BEND_COS:
                break
        end = apex_i
    return path[end]


def detect_route(rgb: np.ndarray, roi: Sequence[float], *, params: RouteParams) -> RouteObs:
    """rgb: HxWx3 uint8 RGB 프레임 전체. roi: (x0, y0, x1, y1) 프레임 비율. params: 카드의 색·픽셀 값."""
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = int(roi[0] * w), int(roi[1] * h), int(roi[2] * w), int(roi[3] * h)
    if y1 <= y0 or x1 <= x0:
        return RouteObs(arrow=None, visible=False)
    hsv = _hsv_roi(rgb, x0, y0, x1, y1)
    cut = int(hsv.shape[0] * (1.0 - params.bottom_band))

    arrow_mask = _in_hsv(hsv, params.arrow_lo, params.arrow_hi).astype(np.uint8)
    arrow_mask[cut:] = 0
    arrow = _find_arrow(arrow_mask, params.arrow_area)
    if arrow is None:
        return RouteObs(arrow=None, visible=False)

    route_mask = _in_hsv(hsv, params.route_lo, params.route_hi).astype(np.uint8)
    route_mask[cut:] = 0
    raw = _keep_route(route_mask, params.route_min_extent, params.route_min_area)
    if params.route_max_radius_px > 0.0 and raw.any():
        stripped = _strip_thick_blobs(raw, params.route_max_radius_px)
        keep = _keep_route(stripped, max(8, params.route_min_extent // 2), max(12, params.route_min_area // 2))
        if not keep.any():
            keep = raw
    else:
        keep = raw
    if params.route_close_px > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (params.route_close_px, params.route_close_px))
        keep = cv2.morphologyEx(keep.astype(np.uint8), cv2.MORPH_CLOSE, kernel).astype(bool)
        keep[cut:] = False
    ys, xs = np.nonzero(keep)
    if len(xs) == 0:
        return RouteObs(arrow=arrow, visible=False)

    ax, ay = arrow
    d = np.hypot(xs - ax, ys - ay)
    dmin = float(d.min())
    # 화살표가 경로 첫머리를 가려 경로가 여러 덩어리로 끊길 수 있다. 화살표 가까이(dmin + seed_slack_px) 닿는
    # 덩어리마다 가장 가까운 점에서 BFS를 돌리고, 직선거리로 가장 멀리 뻗은 덩어리를 경로로 고른다.
    # 경로에 붙은 노란 퀘스트 구역 테두리(작은 닫힌 고리)는 멀리 뻗지 않아 지게 된다(12-04 실측).
    n, labels = cv2.connectedComponents(keep.astype(np.uint8), connectivity=8)
    ring_px = params.branch_ring_px
    if ring_px > 0:
        gy, gx = np.mgrid[0:keep.shape[0], 0:keep.shape[1]]
        ring_r = np.hypot(gx - ax, gy - ay)
        ring_mask = np.abs(ring_r - ring_px) <= 1.0
    aims: list[tuple[tuple[int, int], int, set]] = []  # 덩어리·호 순서의 (갈래 겨눌 점, 덩어리, 호의 픽셀)
    pieces: list = []                                  # 덩어리마다 (번호, 시작점, BFS 거리, BFS 이전 칸, 시작점 거리). 안쪽 원에 쓴다
    best = None
    for c in range(1, n):
        sel = labels[ys, xs] == c
        if not sel.any() or d[sel].min() > dmin + params.seed_slack_px:
            continue
        cy, cx, cd = ys[sel], xs[sel], d[sel]
        j = int(np.argmin(cd))
        cstart = (int(cy[j]), int(cx[j]))
        comp = labels == c
        cdist, cprev = _bfs(comp, cstart)
        ry, rx = np.nonzero(cdist >= 0)
        k = int(np.argmax(np.hypot(rx - ax, ry - ay)))
        reach = float(np.hypot(rx[k] - ax, ry[k] - ay))
        kg = int(np.argmax(cdist[ry, rx]))
        geo_len = float(cdist[ry[kg], rx[kg]])
        end_k = kg if (reach < params.look_px * HAIRPIN_REACH_MULT and geo_len > reach + HAIRPIN_EXTRA_PX) else k
        if best is None or reach > best[0]:
            best = (reach, cstart, (int(ry[end_k]), int(rx[end_k])), cprev, float(cd[j]), c, comp)
        if ring_px > 0:
            pieces.append((c, cstart, cdist, cprev, float(cd[j]), comp))
            # 원과 만나는 픽셀을 8-연결 호로 나누고, 호마다 시작점에 가장 가까운(BFS 거리) 픽셀까지 길을 되짚는다.
            na, arcs = cv2.connectedComponents(((cdist >= 0) & ring_mask).astype(np.uint8), connectivity=8)
            for a in range(1, na):
                py, px = np.nonzero(arcs == a)
                q = int(np.argmin(cdist[py, px]))
                arc_path = [(int(py[q]), int(px[q]))]
                while arc_path[-1] != cstart:
                    arc_path.append(cprev[arc_path[-1]])
                arc_path.reverse()                       # 시작점 -> 호의 픽셀
                aims.append((_aim(arc_path, float(cd[j]), params.look_px, comp), c, set(zip(py.tolist(), px.tolist()))))
    best_reach, start, far, prev, dstart, best_c, best_comp = best
    path = [far]
    while path[-1] != start:
        path.append(prev[path[-1]])
    path.reverse()                                   # 시작점 -> 가장 먼 픽셀
    short_main = best_reach < params.look_px * HAIRPIN_REACH_MULT
    main = _aim(path, dstart, params.look_px, best_comp, anchor=(ay, ax), short_route=short_main)  # 경로가 멀면 가장 가까운 점부터 간다

    def bearing(t: tuple[int, int]) -> float:
        return float(np.degrees(np.arctan2(t[1] - ax, -(t[0] - ay))))

    angle = bearing(main)
    branches: tuple[float, ...] = ()
    if ring_px > 0:
        # 주 갈래가 맨 앞이다. 주 갈래의 길이 지나는 호는 주 갈래 자신이라 뺀다(굵은 비스듬한 선에서 두 길이 굵기 안에서
        # 갈라져 몇 도 차이의 같은 갈래가 둘 나왔다). 같은 픽셀을 겨누는 갈래도 한 번만 낸다.
        on_main = set(path)
        seen = {main}
        out = [angle]
        for t, c, arc in aims:
            if c == best_c and not arc.isdisjoint(on_main):
                continue
            if t not in seen:
                seen.add(t)
                out.append(bearing(t))
        if len(out) == 1 and abs(angle) > INNER_BEHIND_DEG:
            # 바깥 원의 유일한 갈래가 뒤를 향하면 앞으로 이어지는 길이 원 안에 있을 수 있다(작은 닫힌 고리). 덩어리마다
            # look_px 원의 호를 같은 방식으로 더한다. 주 갈래의 길이 지나는 호는 주 갈래 자신이라 뺀다. 화살표가 선을 가려
            # 고리는 주 덩어리와 따로 떨어진 덩어리가 된다(실제 프레임). 그래서 따로 떨어진 덩어리도 보며, 이때 화살표 옆
            # 구역 테두리도 갈래로 낄 수 있다(받아들인 대가. 첫 원소는 그대로 주 판독이다).
            inner_mask = np.abs(ring_r - params.look_px) <= 1.0
            for c, cstart, cdist, cprev, cd0, comp in pieces:
                ni, inner = cv2.connectedComponents(((cdist >= 0) & inner_mask).astype(np.uint8), connectivity=8)
                for a in range(1, ni):
                    py, px = np.nonzero(inner == a)
                    if c == best_c and not set(zip(py.tolist(), px.tolist())).isdisjoint(on_main):
                        continue
                    q = int(np.argmin(cdist[py, px]))
                    arc_path = [(int(py[q]), int(px[q]))]
                    while arc_path[-1] != cstart:
                        arc_path.append(cprev[arc_path[-1]])
                    arc_path.reverse()                   # 시작점 -> 호의 픽셀
                    t = _aim(arc_path, cd0, params.look_px, comp)
                    if t not in seen:
                        seen.add(t)
                        out.append(bearing(t))
        branches = tuple(out)
    return RouteObs(arrow=arrow, visible=True, angle_deg=angle, dist_px=dmin, path_px=len(path), branches=branches, reach_px=float(best_reach))


def route_thumb(rgb: np.ndarray, roi: Sequence[float], arrow: Optional[tuple[float, float]], *,
                top_band: float, bottom_band: float, arrow_r_px: int) -> str:
    """ROI를 흐린 회색 16x16 4비트(0..15) 그림으로 줄여 256자 소문자 16진 문자열(행 우선)로 낸다. 같은 그림이면 같은 문자열이다.
    위 top_band 비율(시계)·아래 bottom_band 비율(글자 띠)의 행과 화살표(ROI 픽셀 (x, y), None이면 ROI 가운데) 둘레 반지름
    arrow_r_px의 원판은 0으로 가린다(걸어도 안 움직이는 부분이라 그림이 늘 같아 보이게 하므로)."""
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = int(roi[0] * w), int(roi[1] * h), int(roi[2] * w), int(roi[3] * h)
    crop = np.ascontiguousarray(rgb[y0:y1, x0:x1, :3])
    if crop.size == 0:
        return '0' * (THUMB_N * THUMB_N)
    ch, cw = crop.shape[:2]
    gray = cv2.GaussianBlur(cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY).astype(np.float32), (3, 3), 0)
    mask = np.ones((ch, cw), np.float32)
    mask[:int(top_band * ch)] = 0
    mask[int((1.0 - bottom_band) * ch):] = 0
    cx, cy = (cw // 2, ch // 2) if arrow is None else (int(round(arrow[0])), int(round(arrow[1])))
    cv2.circle(mask, (cx, cy), int(arrow_r_px), 0, -1)
    small = cv2.resize(gray * mask, (THUMB_N, THUMB_N), interpolation=cv2.INTER_AREA)
    digits = np.clip(small.astype(np.int32) // 16, 0, 15)
    return ''.join('0123456789abcdef'[v] for v in digits.ravel().tolist())


def threat_icons(rgb: np.ndarray, roi: Sequence[float], arrow: Optional[tuple[float, float]], *,
                 hsv_lo: Sequence[int], hsv_hi: Sequence[int], area_px: Sequence[int], min_dist_px: float,
                 top_band: float, bottom_band: float) -> Optional[tuple[float, float]]:
    """미니맵에서 가장 가까운 위협(경계 전 NPC 적) 아이콘의 (방향 도, 거리 ROI 픽셀). 없으면 None.
    arrow는 detect_route가 낸 ROI 픽셀 화살표 중심이고 None이면 None을 낸다(기준점이 없다).
    ROI 픽셀 중 HSV가 [hsv_lo, hsv_hi](양 끝 포함)인 것에서 위 top_band(시계 글자)·아래 bottom_band(AREA 글자 띠) 비율의 행을
    빼고, 넓이가 area_px[0]..area_px[1]인 연결 성분 가운데 중심이 화살표에서 min_dist_px 이상 떨어진 것만 본다(화살표 자신 제외).
    방향은 degrees(atan2(dx, -dy)): 0 정면(위), + 오른쪽(시계 방향), -180..180이다."""
    if arrow is None:
        return None
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = int(roi[0] * w), int(roi[1] * h), int(roi[2] * w), int(roi[3] * h)
    if y1 <= y0 or x1 <= x0:
        return None
    hsv = _hsv_roi(rgb, x0, y0, x1, y1)
    ch = hsv.shape[0]
    mask = cv2.inRange(hsv, np.array(hsv_lo, np.uint8), np.array(hsv_hi, np.uint8))
    mask[:int(top_band * ch)] = 0
    mask[int((1.0 - bottom_band) * ch):] = 0
    n, _, stats, cent = cv2.connectedComponentsWithStats(mask, connectivity=8)
    ax, ay = arrow
    best = None
    for i in range(1, n):
        if not area_px[0] <= stats[i, cv2.CC_STAT_AREA] <= area_px[1]:
            continue
        dx, dy = float(cent[i][0]) - ax, float(cent[i][1]) - ay
        dist = float(np.hypot(dx, dy))
        if dist < min_dist_px:
            continue
        if best is None or dist < best[0]:
            best = (dist, dx, dy)
    if best is None:
        return None
    return float(np.degrees(np.arctan2(best[1], -best[2]))), best[0]


def threat_alerts_all(rgb: np.ndarray, roi: Sequence[float], arrow: Optional[tuple[float, float]], *,
                      hsv_ranges: Sequence[Sequence[Sequence[int]]], area_px: Sequence[int], max_side_px: int,
                      min_dist_px: float, top_band: float, bottom_band: float,
                      limit: int = 8) -> list[tuple[float, float]]:
    """미니맵의 모든 경보(빨간 표시)를 가까운 순으로 최대 ``limit``개의 ``(방향 도, 거리 ROI 픽셀)`` 목록으로 반환."""
    if arrow is None or limit <= 0:
        return []
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = int(roi[0] * w), int(roi[1] * h), int(roi[2] * w), int(roi[3] * h)
    if y1 <= y0 or x1 <= x0:
        return []
    hsv = _hsv_roi(rgb, x0, y0, x1, y1)
    ch = hsv.shape[0]
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lo, hi in hsv_ranges:
        mask |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
    mask[:int(top_band * ch)] = 0
    mask[int((1.0 - bottom_band) * ch):] = 0
    n, _, stats, cent = cv2.connectedComponentsWithStats(mask, connectivity=8)
    ax, ay = arrow
    found: list[tuple[float, float, float]] = []
    for i in range(1, n):
        if not area_px[0] <= stats[i, cv2.CC_STAT_AREA] <= area_px[1]:
            continue
        if max(stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]) > max_side_px:
            continue
        dx, dy = float(cent[i][0]) - ax, float(cent[i][1]) - ay
        dist = float(np.hypot(dx, dy))
        if dist < min_dist_px:
            continue
        found.append((dist, float(np.degrees(np.arctan2(dx, -dy))), dist))
    found.sort(key=lambda item: item[0])
    return [(b, d) for _, b, d in found[:limit]]


def threat_alerts(rgb: np.ndarray, roi: Sequence[float], arrow: Optional[tuple[float, float]], *,
                  hsv_ranges: Sequence[Sequence[Sequence[int]]], area_px: Sequence[int], max_side_px: int,
                  min_dist_px: float, top_band: float, bottom_band: float) -> Optional[tuple[float, float]]:
    """미니맵에서 가장 가까운 경보(빨간 표시)의 (방향 도, 거리 ROI 픽셀). 없으면 None."""
    items = threat_alerts_all(rgb, roi, arrow, hsv_ranges=hsv_ranges, area_px=area_px, max_side_px=max_side_px,
                              min_dist_px=min_dist_px, top_band=top_band, bottom_band=bottom_band, limit=1)
    return items[0] if items else None


def make_signals(spec: Mapping, *, include_reach: bool = False,
                 include_alerts_all: bool = False) -> Callable[[np.ndarray], dict]:
    """카드 perception.minimap_route spec(GameCard.minimap_route())로 프레임 -> 신호 dict 함수를 만든다.

    반환 키: route_visible(bool), route_bearing(float 도. 0 정면, + 오른쪽. 경로가 안 보이면 0.0),
    route_arrow(bool. 미니맵에서 플레이어 화살표를 찾았다 = 경로가 없어도 미니맵 HUD가 그려지고 있다).
    카드에 branch_ring_px(> 0)가 있을 때만 route_branches(list[float] 도. 첫 원소가 route_bearing, 안 보이면 [])를 더한다.
    카드에 stall이 있을 때만 route_thumb(str 256자 16진. route_thumb 참고)을 더한다. 경로가 안 보이는 프레임에도 낸다.
    카드에 threat가 있을 때만 threat_icon_bearing_deg(float 도 또는 None)·threat_icon_dist(float ROI 픽셀 또는 None)를 더한다
    (threat_icons 참고. 화살표를 못 찾았거나 아이콘이 없으면 둘 다 None. 화살표는 detect_route가 찾은 것을 그대로 쓴다).
    카드에 threat.alert가 있을 때만 threat_alert_bearing_deg·threat_alert_dist(가장 가까운 빨간 경보 표시. threat_alerts 참고. 없으면 둘 다 None)를 더한다.
    """
    roi = tuple(float(v) for v in spec['roi'])
    params = RouteParams.from_spec(spec)
    stall = spec.get('stall')
    threat = spec.get('threat')

    def signals(image: np.ndarray) -> dict:
        obs = detect_route(image, roi, params=params)
        out = {
            'route_visible': bool(obs.visible),
            'route_bearing': float(obs.angle_deg) if obs.visible else 0.0,
            'route_arrow': obs.arrow is not None,
        }
        if include_reach:
            out['route_reach_px'] = float(obs.reach_px) if obs.visible else 0.0
        if params.branch_ring_px > 0:
            out['route_branches'] = list(obs.branches) if obs.visible else []
        if stall:
            out['route_thumb'] = route_thumb(image, roi, obs.arrow, top_band=float(stall['top_band']),
                                             bottom_band=params.bottom_band, arrow_r_px=int(stall['arrow_r_px']))
        if threat:
            hit = threat_icons(image, roi, obs.arrow, hsv_lo=threat['hsv_lo'], hsv_hi=threat['hsv_hi'],
                               area_px=threat['area_px'], min_dist_px=float(threat['min_dist_px']),
                               top_band=float(threat['top_band']), bottom_band=params.bottom_band)
            out['threat_icon_bearing_deg'] = None if hit is None else float(hit[0])
            out['threat_icon_dist'] = None if hit is None else float(hit[1])
            alert = threat.get('alert')
            if alert:
                all_red = threat_alerts_all(
                    image, roi, obs.arrow, hsv_ranges=alert['hsv_ranges'], area_px=alert['area_px'],
                    max_side_px=int(alert['max_side_px']), min_dist_px=float(threat['min_dist_px']),
                    top_band=float(threat['top_band']), bottom_band=params.bottom_band,
                    limit=8 if include_alerts_all else 1,
                )
                red = all_red[0] if all_red else None
                out['threat_alert_bearing_deg'] = None if red is None else float(red[0])
                out['threat_alert_dist'] = None if red is None else float(red[1])
                if include_alerts_all:
                    out['threat_alerts'] = tuple((round(float(b), 1), round(float(d), 1)) for b, d in all_red)
        return out

    return signals
