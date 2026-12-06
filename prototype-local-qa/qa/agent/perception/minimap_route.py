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
        )


@dataclass(frozen=True)
class RouteObs:
    arrow: Optional[tuple[float, float]]   # ROI 픽셀 좌표(x, y). 화살표를 못 찾으면 None
    visible: bool                          # 경로가 보이는가(화살표가 없으면 False)
    angle_deg: float = 0.0                 # 목표 방향. 0 정면, + 오른쪽
    dist_px: float = 0.0                   # 화살표에서 가장 가까운 경로까지(ROI 픽셀)
    path_px: int = 0                       # 되짚은 길의 길이
    branches: tuple[float, ...] = ()       # 화살표 둘레 원과 만나는 갈래들의 방향(도). 비어 있지 않으면 첫 원소가 angle_deg


def _in_range(a: np.ndarray, lo: int, hi: int) -> np.ndarray:
    return (a >= lo) & (a <= hi)


def _in_hsv(hsv: np.ndarray, lo: Sequence[int], hi: Sequence[int]) -> np.ndarray:
    return (_in_range(hsv[..., 0], lo[0], hi[0]) & _in_range(hsv[..., 1], lo[1], hi[1])
            & _in_range(hsv[..., 2], lo[2], hi[2]))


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


def _aim(path: Sequence[tuple[int, int]], dstart: float, look_px: int) -> tuple[int, int]:
    """시작점 -> 끝 순서의 길에서 겨눌 픽셀(y, x). 시작점에서 look_px칸 앞, 시작점이 look_px보다 멀면 시작점."""
    if dstart > look_px:
        return path[0]
    return path[min(look_px, len(path) - 1)]


def detect_route(rgb: np.ndarray, roi: Sequence[float], *, params: RouteParams) -> RouteObs:
    """rgb: HxWx3 uint8 RGB 프레임 전체. roi: (x0, y0, x1, y1) 프레임 비율. params: 카드의 색·픽셀 값."""
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = int(roi[0] * w), int(roi[1] * h), int(roi[2] * w), int(roi[3] * h)
    crop = np.ascontiguousarray(rgb[y0:y1, x0:x1, :3])
    if crop.size == 0:
        return RouteObs(arrow=None, visible=False)
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
    cut = int(crop.shape[0] * (1.0 - params.bottom_band))

    arrow_mask = _in_hsv(hsv, params.arrow_lo, params.arrow_hi).astype(np.uint8)
    arrow_mask[cut:] = 0
    arrow = _find_arrow(arrow_mask, params.arrow_area)
    if arrow is None:
        return RouteObs(arrow=None, visible=False)

    route_mask = _in_hsv(hsv, params.route_lo, params.route_hi).astype(np.uint8)
    route_mask[cut:] = 0
    keep = _keep_route(route_mask, params.route_min_extent, params.route_min_area)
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
        cdist, cprev = _bfs(labels == c, cstart)
        ry, rx = np.nonzero(cdist >= 0)
        k = int(np.argmax(np.hypot(rx - ax, ry - ay)))
        reach = float(np.hypot(rx[k] - ax, ry[k] - ay))
        if best is None or reach > best[0]:
            best = (reach, cstart, (int(ry[k]), int(rx[k])), cprev, float(cd[j]), c)
        if ring_px > 0:
            pieces.append((c, cstart, cdist, cprev, float(cd[j])))
            # 원과 만나는 픽셀을 8-연결 호로 나누고, 호마다 시작점에 가장 가까운(BFS 거리) 픽셀까지 길을 되짚는다.
            na, arcs = cv2.connectedComponents(((cdist >= 0) & ring_mask).astype(np.uint8), connectivity=8)
            for a in range(1, na):
                py, px = np.nonzero(arcs == a)
                q = int(np.argmin(cdist[py, px]))
                arc_path = [(int(py[q]), int(px[q]))]
                while arc_path[-1] != cstart:
                    arc_path.append(cprev[arc_path[-1]])
                arc_path.reverse()                       # 시작점 -> 호의 픽셀
                aims.append((_aim(arc_path, float(cd[j]), params.look_px), c, set(zip(py.tolist(), px.tolist()))))
    _, start, far, prev, dstart, best_c = best
    path = [far]
    while path[-1] != start:
        path.append(prev[path[-1]])
    path.reverse()                                   # 시작점 -> 가장 먼 픽셀
    main = _aim(path, dstart, params.look_px)         # 경로가 멀면 가장 가까운 점부터 간다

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
            for c, cstart, cdist, cprev, cd0 in pieces:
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
                    t = _aim(arc_path, cd0, params.look_px)
                    if t not in seen:
                        seen.add(t)
                        out.append(bearing(t))
        branches = tuple(out)
    return RouteObs(arrow=arrow, visible=True, angle_deg=angle, dist_px=dmin, path_px=len(path), branches=branches)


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
    crop = np.ascontiguousarray(rgb[y0:y1, x0:x1, :3])
    if crop.size == 0:
        return None
    ch = crop.shape[0]
    mask = _in_hsv(cv2.cvtColor(crop, cv2.COLOR_RGB2HSV), hsv_lo, hsv_hi).astype(np.uint8)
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


def threat_alerts(rgb: np.ndarray, roi: Sequence[float], arrow: Optional[tuple[float, float]], *,
                  hsv_ranges: Sequence[Sequence[Sequence[int]]], area_px: Sequence[int], max_side_px: int,
                  min_dist_px: float, top_band: float, bottom_band: float) -> Optional[tuple[float, float]]:
    """미니맵에서 가장 가까운 경보(빨간 표시)의 (방향 도, 거리 ROI 픽셀). 없으면 None. threat_icons와 같은 꼴이다.
    마스크는 hsv_ranges([[lo, hi], ...]. 빨강은 H가 0과 180 양쪽 끝에 걸쳐 두 범위)의 합집합이고 top_band·bottom_band 행을 뺀다.
    넓이가 area_px 안이고 가로·세로 중 긴 쪽이 max_side_px 이하인 연결 성분만 본다(전투 중 미니맵 테두리의 빨간 띠는 5x115 px쯤이라 긴 쪽 상한이 거른다).
    중심이 화살표에서 min_dist_px 이상 떨어진 것 중 가장 가까운 것을 낸다. 방향은 threat_icons와 같다."""
    if arrow is None:
        return None
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = int(roi[0] * w), int(roi[1] * h), int(roi[2] * w), int(roi[3] * h)
    crop = np.ascontiguousarray(rgb[y0:y1, x0:x1, :3])
    if crop.size == 0:
        return None
    ch = crop.shape[0]
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
    on = np.zeros(hsv.shape[:2], dtype=bool)
    for lo, hi in hsv_ranges:
        on |= _in_hsv(hsv, lo, hi)
    mask = on.astype(np.uint8)
    mask[:int(top_band * ch)] = 0
    mask[int((1.0 - bottom_band) * ch):] = 0
    n, _, stats, cent = cv2.connectedComponentsWithStats(mask, connectivity=8)
    ax, ay = arrow
    best = None
    for i in range(1, n):
        if not area_px[0] <= stats[i, cv2.CC_STAT_AREA] <= area_px[1]:
            continue
        if max(stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]) > max_side_px:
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


FLOORS = ('up', 'down', 'same', 'unknown')
TICK_SIDE = 4      # 갈매기표 띠 양옆으로 이만큼(px) 더 본다. 바깥에 화소가 있으면 갈매기표가 아니라 가로선 등이다
NECK_TOL = 8       # 붙은 갈매기표의 가는 윗부분이 아이콘 몸통 가운데 x에서 벗어나도 되는 폭(px). 3이면 고리형 ^를 놓친다(저장 프레임 재측정)
MERGED_EXTRA = 3   # 붙은 갈매기표의 가는 윗부분은 tick_rows 높이 + 이만큼(행)까지만(그보다 길면 경로선)


def objective_floor(rgb: np.ndarray, roi: Sequence[float], *, hsv_lo: Sequence[int], hsv_hi: Sequence[int],
                    icon_px: Sequence[int], narrow_w: int, merged_rows: int, tick_rows: Sequence[int],
                    tick_mass: Sequence[int], gap_mass: int, far_rows: int, far_mass: int, dx_px: float,
                    top_band: float, bottom_band: float) -> str:
    """미니맵 목표 아이콘이 지금 층과 같은 층인지: 'up'(위층) / 'down'(아래층) / 'same' / 'unknown'.
    게임은 다른 층의 목표 아이콘 바로 위(또는 아래)에 작은 갈매기표(^ / v)를 붙인다(실제 프레임: 12-06 실행 165319·073716·063535의
    미니맵, 채운 '!' 아이콘과 고리 아이콘 모두 아이콘 위에 ^. 같은 층이면 갈매기표 없는 채운 '!' 아이콘: 034730 60~151초).
    갈매기표는 미니맵이 돌아도 화면 위가 위다.
    HSV [hsv_lo, hsv_hi] 마스크에서 위 top_band(시계·테두리)·아래 bottom_band(AREA 띠) 행을 빼고 연결 성분을 본다.
    아이콘 성분: 가로·세로가 icon_px = (w_min, w_max, h_min, h_max) 안인 성분. 그 위에서
    - 떨어진 갈매기표: 성분 위 tick_rows = (gap, 높이) 행 가운데 gap행은 비고(화소 gap_mass 이하; 아이콘 둥근 윗머리와 갈매기표를 가른다),
      높이 행(성분 가운데 x에서 dx_px 안)에 화소가 tick_mass = (min, max)개, 그 위 far_rows행은 far_mass개 이하(길게 이어진 경로선을 거른다).
    - 붙은 갈매기표: 성분의 맨 윗부분 행이 merged_rows행 넘고 (tick_rows 높이 + MERGED_EXTRA)행 이하로 narrow_w 이하로 가늘다
      (아이콘 둥근 윗머리는 1~2행, 경로선은 더 길다). 그 가는 부분이 아이콘 몸통 가운데 x에서 NECK_TOL 안에 있어야 한다(비스듬히 붙은 경로선 제외).
    둘 중 하나면 'up'. 성분 아래쪽에서 같은 모양(떨어진 것만)이면 'down'. 둘 다 없고 아이콘 성분이 있으면 'same', 없으면 'unknown'
    (아이콘이 경로에 먹혔거나 미니맵 밖). 갈매기표 모양(쐐기)은 확인하지 않는다(덩어리 크기·위치·양옆이 빈 것만 본다).
    한계: 경로선이 몸통 바로 위에서 짧게(merged_rows 초과 ~ tick 높이 + 3행) 곧게 붙으면 갈매기표로 읽힌다."""
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = int(roi[0] * w), int(roi[1] * h), int(roi[2] * w), int(roi[3] * h)
    crop = np.ascontiguousarray(rgb[y0:y1, x0:x1, :3])
    if crop.size == 0:
        return 'unknown'
    ch = crop.shape[0]
    mask = _in_hsv(cv2.cvtColor(crop, cv2.COLOR_RGB2HSV), hsv_lo, hsv_hi).astype(np.uint8)
    mask[:int(top_band * ch)] = 0
    mask[int((1.0 - bottom_band) * ch):] = 0
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    imin_w, imax_w, imin_h, imax_h = icon_px
    gap, tall = tick_rows
    lo, hi = tick_mass
    H = mask.shape[0]
    found = False
    down = False

    def band(r0: int, r1: int, xa: int, xb: int) -> int:
        r0, r1 = max(0, r0), min(H, r1)
        return int(mask[r0:r1, xa:xb].sum()) if r1 > r0 else 0

    for i in range(1, n):
        sx, sy, sw, sh = (int(stats[i, k]) for k in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT))
        if not (imin_w <= sw <= imax_w and imin_h <= sh <= imax_h):
            continue
        found = True
        widths = (lab[sy:sy + sh, sx:sx + sw] == i).sum(axis=1)
        lead = 0
        while lead < len(widths) and widths[lead] <= narrow_w:
            lead += 1
        cx = sx + sw // 2
        if merged_rows < lead <= tall + MERGED_EXTRA and lead < len(widths):
            body = np.nonzero((lab[sy + lead:sy + sh, sx:sx + sw] == i).any(axis=0))[0]
            neck = np.nonzero((lab[sy:sy + lead, sx:sx + sw] == i).any(axis=0))[0]
            bc = sx + (int(body[0]) + int(body[-1]) + 1) / 2.0
            if sx + int(neck[0]) >= bc - NECK_TOL and sx + int(neck[-1]) + 1 <= bc + NECK_TOL:
                return 'up'
        xa, xb = max(0, int(cx - dx_px)), int(cx + dx_px) + 1
        bot = sy + sh
        wa, wb = max(0, xa - TICK_SIDE), xb + TICK_SIDE
        up_rows, dn_rows = (sy - gap - tall, sy - gap), (bot + gap, bot + gap + tall)
        if (band(sy - gap, sy, xa, xb) <= gap_mass and lo <= band(*up_rows, xa, xb) <= hi
                and band(up_rows[0] - far_rows, up_rows[0], xa, xb) <= far_mass
                and band(*up_rows, wa, wb) - band(*up_rows, xa, xb) <= far_mass):
            return 'up'
        if (band(bot, bot + gap, xa, xb) <= gap_mass and lo <= band(*dn_rows, xa, xb) <= hi
                and band(dn_rows[1], dn_rows[1] + far_rows, xa, xb) <= far_mass
                and band(*dn_rows, wa, wb) - band(*dn_rows, xa, xb) <= far_mass):
            down = True
    if down:
        return 'down'
    return 'same' if found else 'unknown'


def make_signals(spec: Mapping) -> Callable[[np.ndarray], dict]:
    """카드 perception.minimap_route spec(GameCard.minimap_route())로 프레임 -> 신호 dict 함수를 만든다.

    반환 키: route_visible(bool), route_bearing(float 도. 0 정면, + 오른쪽. 경로가 안 보이면 0.0),
    route_arrow(bool. 미니맵에서 플레이어 화살표를 찾았다 = 경로가 없어도 미니맵 HUD가 그려지고 있다).
    카드에 branch_ring_px(> 0)가 있을 때만 route_branches(list[float] 도. 첫 원소가 route_bearing, 안 보이면 [])를 더한다.
    카드에 stall이 있을 때만 route_thumb(str 256자 16진. route_thumb 참고)을 더한다. 경로가 안 보이는 프레임에도 낸다.
    카드에 threat가 있을 때만 threat_icon_bearing_deg(float 도 또는 None)·threat_icon_dist(float ROI 픽셀 또는 None)를 더한다
    (threat_icons 참고. 화살표를 못 찾았거나 아이콘이 없으면 둘 다 None. 화살표는 detect_route가 찾은 것을 그대로 쓴다).
    카드에 threat.alert가 있을 때만 threat_alert_bearing_deg·threat_alert_dist(가장 가까운 빨간 경보 표시. threat_alerts 참고. 없으면 둘 다 None)를 더한다.
    카드에 floor가 있을 때만 objective_floor_raw(이 프레임의 'up'/'down'/'same'/'unknown', objective_floor 참고)와
    objective_floor(최근 window개 읽기 가운데 unknown을 뺀 다수결: 한 값이 나머지보다 엄격히 많고 min_known개 이상이면 그 값, 아니면 'unknown')를 더한다.
    objective_floor만 상태(읽기 기록)를 가진다.
    """
    roi = tuple(float(v) for v in spec['roi'])
    params = RouteParams.from_spec(spec)
    stall = spec.get('stall')
    threat = spec.get('threat')
    floor = spec.get('floor')
    if floor:
        floor_args = dict(
            hsv_lo=floor['hsv_lo'], hsv_hi=floor['hsv_hi'], icon_px=floor['icon_px'], narrow_w=int(floor['narrow_w']),
            merged_rows=int(floor['merged_rows']), tick_rows=floor['tick_rows'], tick_mass=floor['tick_mass'],
            gap_mass=int(floor['gap_mass']), far_rows=int(floor['far_rows']), far_mass=int(floor['far_mass']),
            dx_px=float(floor['dx_px']), top_band=float(floor['top_band']), bottom_band=params.bottom_band)
        floor_reads: deque = deque(maxlen=int(floor['window']))
        floor_min_known = int(floor['min_known'])

    def signals(image: np.ndarray) -> dict:
        obs = detect_route(image, roi, params=params)
        out = {
            'route_visible': bool(obs.visible),
            'route_bearing': float(obs.angle_deg) if obs.visible else 0.0,
            'route_arrow': obs.arrow is not None,
        }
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
                red = threat_alerts(image, roi, obs.arrow, hsv_ranges=alert['hsv_ranges'], area_px=alert['area_px'],
                                    max_side_px=int(alert['max_side_px']), min_dist_px=float(threat['min_dist_px']),
                                    top_band=float(threat['top_band']), bottom_band=params.bottom_band)
                out['threat_alert_bearing_deg'] = None if red is None else float(red[0])
                out['threat_alert_dist'] = None if red is None else float(red[1])
        if floor:
            raw = objective_floor(image, roi, **floor_args)
            floor_reads.append(raw)
            counts = sorted(((floor_reads.count(f), f) for f in ('up', 'down', 'same')), reverse=True)
            known = counts[0][0]
            out['objective_floor_raw'] = raw
            out['objective_floor'] = counts[0][1] if known >= floor_min_known and known > counts[1][0] else 'unknown'
        return out

    return signals
