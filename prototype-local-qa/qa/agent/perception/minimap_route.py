"""미니맵 GPS 경로 방향. 사이버펑크 2077 오른쪽 위 미니맵에서 화살표와 경로(주황·노란 선)를 찾아 몇 도 돌려야 하는지 낸다.

미니맵은 카메라와 함께 돌아서 플레이어 화살표는 늘 위를 본다. 그러므로 화면 위가 지금 보는 방향이다.
각도 0은 정면, +는 오른쪽, -는 왼쪽이다. 순수 함수 하나(detect_route)이고 상태가 없다.

알고리즘(실제 프레임 12장에서 눈으로 확인한 시제품 route_v3과 같은 문턱):
1. ROI를 HSV(OpenCV 0..180)로 바꾼다. 화살표는 밝은 초록, 경로는 주황·노란.
2. ROI 아래 띠(AREA: SAFE, COMBAT 글자 띠)는 화살표와 경로 모두에서 뺀다.
3. 화살표는 넓이가 알맞은 연결 성분 가운데 ROI 가로 가운데에 가장 가까운 것의 중심이다.
4. 경로는 너무 작은 덩어리(퀘스트 아이콘 등)를 뺀 연결 성분이다.
5. 화살표에서 가장 가까운 경로 픽셀을 시작점으로 삼아 8-이웃 BFS로 가장 먼 픽셀까지의 길을 되짚고,
   시작점에서 LOOK칸 앞 픽셀을 겨눈다. 경로가 LOOK보다 멀리 떨어져 있으면 가장 가까운 점을 겨눈다.

입력 프레임은 (H, W, 3) uint8 RGB다(harness.capture, contracts.Frame과 같다). roi는 (x0, y0, x1, y1) 프레임 비율.

시험: python -m unittest agent.tests.test_minimap_route
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional, Sequence

import cv2
import numpy as np

ARROW_H = (70, 82)
ARROW_S_MIN = 130
ARROW_V_MIN = 150
"""화살표(밝은 초록) HSV 문턱. H는 OpenCV 0..180."""

ARROW_AREA = (10, 200)
"""화살표 연결 성분의 넓이 범위(ROI 픽셀)."""

ROUTE_H = (10, 30)
ROUTE_S_MIN = 100
ROUTE_V_MIN = 150
"""경로(주황·노란) HSV 문턱."""

ROUTE_MIN_EXTENT = 14
ROUTE_MIN_AREA = 20
"""경로 덩어리가 되려면 가로나 세로 길이가 ROUTE_MIN_EXTENT 이상이고 넓이가 ROUTE_MIN_AREA 이상이어야 한다(작은 아이콘 제거)."""

BOTTOM_BAND = 0.20
"""ROI 아래 이 비율은 화살표·경로 후보에서 뺀다(AREA: SAFE, COMBAT 띠의 붉은 가장자리가 섞인다)."""

LOOK = 22
SEED_SLACK = 12.0
"""화살표에서 가장 가까운 경로 거리보다 이만큼(ROI 픽셀) 안에 닿는 덩어리를 경로 후보로 본다."""
"""경로를 따라 몇 칸 앞을 겨누는가(ROI 픽셀)."""


@dataclass(frozen=True)
class RouteObs:
    arrow: Optional[tuple[float, float]]   # ROI 픽셀 좌표(x, y). 화살표를 못 찾으면 None
    visible: bool                          # 경로가 보이는가(화살표가 없으면 False)
    angle_deg: float = 0.0                 # 목표 방향. 0 정면, + 오른쪽
    dist_px: float = 0.0                   # 화살표에서 가장 가까운 경로까지(ROI 픽셀)
    path_px: int = 0                       # 되짚은 길의 길이


def _in_range(a: np.ndarray, lo: int, hi: int) -> np.ndarray:
    return (a >= lo) & (a <= hi)


def _find_arrow(mask: np.ndarray) -> Optional[tuple[float, float]]:
    n, _, stats, cent = cv2.connectedComponentsWithStats(mask, connectivity=8)
    best = None
    cx = mask.shape[1] / 2
    for i in range(1, n):
        if ARROW_AREA[0] <= stats[i, cv2.CC_STAT_AREA] <= ARROW_AREA[1]:
            score = abs(cent[i][0] - cx)
            if best is None or score < best[0]:
                best = (score, cent[i])
    return None if best is None else (float(best[1][0]), float(best[1][1]))


def _keep_route(mask: np.ndarray) -> np.ndarray:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros(mask.shape, bool)
    for i in range(1, n):
        extent = max(stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT])
        if extent >= ROUTE_MIN_EXTENT and stats[i, cv2.CC_STAT_AREA] >= ROUTE_MIN_AREA:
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


def detect_route(rgb: np.ndarray, roi: Sequence[float]) -> RouteObs:
    """rgb: HxWx3 uint8 RGB 프레임 전체. roi: (x0, y0, x1, y1) 프레임 비율."""
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = int(roi[0] * w), int(roi[1] * h), int(roi[2] * w), int(roi[3] * h)
    crop = np.ascontiguousarray(rgb[y0:y1, x0:x1, :3])
    if crop.size == 0:
        return RouteObs(arrow=None, visible=False)
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    cut = int(crop.shape[0] * (1.0 - BOTTOM_BAND))

    arrow_mask = (_in_range(hue, *ARROW_H) & (sat >= ARROW_S_MIN) & (val >= ARROW_V_MIN)).astype(np.uint8)
    arrow_mask[cut:] = 0
    arrow = _find_arrow(arrow_mask)
    if arrow is None:
        return RouteObs(arrow=None, visible=False)

    route_mask = (_in_range(hue, *ROUTE_H) & (sat >= ROUTE_S_MIN) & (val >= ROUTE_V_MIN)).astype(np.uint8)
    route_mask[cut:] = 0
    keep = _keep_route(route_mask)
    ys, xs = np.nonzero(keep)
    if len(xs) == 0:
        return RouteObs(arrow=arrow, visible=False)

    ax, ay = arrow
    d = np.hypot(xs - ax, ys - ay)
    dmin = float(d.min())
    # 화살표가 경로 첫머리를 가려 경로가 여러 덩어리로 끊길 수 있다. 화살표 가까이(dmin + SEED_SLACK) 닿는
    # 덩어리마다 가장 가까운 점에서 BFS를 돌리고, 직선거리로 가장 멀리 뻗은 덩어리를 경로로 고른다.
    # 경로에 붙은 노란 퀘스트 구역 테두리(작은 닫힌 고리)는 멀리 뻗지 않아 지게 된다(12-04 실측).
    n, labels = cv2.connectedComponents(keep.astype(np.uint8), connectivity=8)
    best = None
    for c in range(1, n):
        sel = labels[ys, xs] == c
        if not sel.any() or d[sel].min() > dmin + SEED_SLACK:
            continue
        cy, cx, cd = ys[sel], xs[sel], d[sel]
        j = int(np.argmin(cd))
        cstart = (int(cy[j]), int(cx[j]))
        cdist, cprev = _bfs(labels == c, cstart)
        ry, rx = np.nonzero(cdist >= 0)
        k = int(np.argmax(np.hypot(rx - ax, ry - ay)))
        reach = float(np.hypot(rx[k] - ax, ry[k] - ay))
        if best is None or reach > best[0]:
            best = (reach, cstart, (int(ry[k]), int(rx[k])), cprev, float(cd[j]))
    _, start, far, prev, dstart = best
    path = [far]
    while path[-1] != start:
        path.append(prev[path[-1]])
    path.reverse()                                   # 시작점 -> 가장 먼 픽셀
    ty, tx = path[min(LOOK, len(path) - 1)]
    if dstart > LOOK:                                # 경로가 멀면 가장 가까운 점부터 간다
        ty, tx = start
    angle = float(np.degrees(np.arctan2(tx - ax, -(ty - ay))))
    return RouteObs(arrow=arrow, visible=True, angle_deg=angle, dist_px=dmin, path_px=len(path))
