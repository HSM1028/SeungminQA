"""피격 방향 읽기: 조준선 둘레 빨간 피격 방향 호(사이버펑크)의 방향을 도로 낸다(카드 perception.hit_direction).

왜 있나(12-05 Head D1): 맞은 쪽으로 돌아서게(main-mission U4b) 표준 이름 신호 hit_direction_deg를 낸다.
정면(화면 위) 0, 시계 방향 +(오른쪽 +90, 왼쪽 -90, 뒤 ±180), 범위 -180..180. 호가 안 보이면 None이다.

호의 모양(40~43차 저장 프레임, 1280x720): 화면 중심을 둘러싼 원의 일부다. 밝은 빨간 안쪽 가장자리가 반지름 128~132 px에
있고, 그 바깥 140 px까지 붉은 띠가 이어진다. 한 번에 40~60도쯤 덮고 맞은 뒤 1~2초에 걸쳐 흐려진다. 여러 쪽에서 맞으면 호가
둘 셋 함께 뜬다. 청록 호(빨강 아님)는 피격이 아니라서 거른다.

읽기(read_direction):
1. 화면 중심(center 비율)을 둘러싼 정사각형을 잘라 ref_width 폭 기준 크기로 맞춘다.
2. R >= red_min이고 R - max(G, B) >= red_over인 화소를 빨강으로 본다.
3. bin_deg도 칸마다 반지름 edge_r 안 빨강 수(edge), ring_r 안 빨강 수(ring), window_r 안 빨강 수(window)를 센다.
   edge >= edge_min이고 ring >= conc x window인 칸을 호 칸으로 한다(반지름이 호 자리에 몰린 빨강만. 넓은 빨간 물체는 window로 샌다).
4. 칸 수 >= min_bins, ring 합 >= min_px인 이어진 호 칸 덩어리(원형으로 잇는다) 가운데 ring 합이 가장 큰 것의 ring 가중
   원형 평균 각을 낸다. 없으면 None. min_bins 4는 32~43차 전투 밖 오탐 7번(빨간 차체·간판, 리스폰 자리 문 위 빨간 조명 띠)이
   모두 칸 3개였던 데서 정했다(진짜 호는 대부분 5칸 이상).
상태가 없다(프레임마다 따로 읽는다). 호가 흐려지는 동안은 읽히다가 끊긴다.

재생(카드 값, 32~43차 모든 저장 프레임): 전투 신호가 꺼진 gameplay 30550장(40~43차 3057장)에서 검출 0. 기록된 확정 체력
하강 322번 가운데 302번은 -1.5..+0.5초 안에 호를 읽었다. 40~43차 체력 하강 프레임 20장을 눈으로 보아 모두 방향이 호의
±30도 안이었다. 놓침은 대부분 흐려진 옛 호였다.
신호: hit_direction_deg(float|None).
시험: python -m unittest agent.tests.test_hit_direction
"""
from __future__ import annotations

from typing import Callable, Mapping, Optional

import cv2
import numpy as np


def _geometry(half: int, bin_deg: int, spec: Mapping):
    """(2*half)^2 상자의 칸 번호와 반지름 띠 마스크(edge, ring, window)."""
    yy, xx = np.mgrid[0:2 * half, 0:2 * half]
    dx, dy = xx + 0.5 - half, yy + 0.5 - half
    r = np.hypot(dx, dy)
    deg = np.degrees(np.arctan2(dx, -dy))
    nb = 360 // bin_deg
    k = np.minimum(((deg + 180.0) // bin_deg).astype(np.int64), nb - 1)
    band = [(r >= lo) & (r < hi) for lo, hi in (spec['edge_r'], spec['ring_r'], spec['window_r'])]
    return k, band, nb


def _groups(on: np.ndarray) -> list[list[int]]:
    """참인 칸의 이어진 덩어리(마지막 칸과 첫 칸도 잇는다)."""
    idx = [int(i) for i in np.flatnonzero(on)]
    if not idx:
        return []
    out, cur = [], [idx[0]]
    for i in idx[1:]:
        if i == cur[-1] + 1:
            cur.append(i)
        else:
            out.append(cur)
            cur = [i]
    out.append(cur)
    if len(out) > 1 and out[0][0] == 0 and out[-1][-1] == len(on) - 1:
        out[0] = out.pop() + out[0]
    return out


class HitDirection:
    """카드 spec(GameCard.hit_direction())으로 만든 읽개. 반지름·개수는 ref_width 폭 기준."""

    def __init__(self, spec: Mapping):
        self.spec = spec
        self.ref_width = int(spec['ref_width'])
        self.bin_deg = int(spec['bin_deg'])
        self.half = int(np.ceil(float(spec['window_r'][1]))) + 2
        self.k, self.band, self.nb = _geometry(self.half, self.bin_deg, spec)

    def read_direction(self, image_rgb: np.ndarray) -> Optional[float]:
        """image_rgb: HxWx3 uint8 RGB 프레임 전체. 호의 방향(도) 또는 None."""
        img = np.asarray(image_rgb)
        if img.ndim != 3 or img.shape[0] == 0 or img.shape[1] == 0:
            return None
        h_img, w_img = img.shape[:2]
        s = self.spec
        scale = w_img / self.ref_width
        cx, cy = float(s['center'][0]) * w_img, float(s['center'][1]) * h_img
        hp = self.half * scale
        x0, y0, x1, y1 = int(round(cx - hp)), int(round(cy - hp)), int(round(cx + hp)), int(round(cy + hp))
        if x0 < 0 or y0 < 0 or x1 > w_img or y1 > h_img:
            return None
        crop = img[y0:y1, x0:x1, :3]
        if crop.size == 0:
            return None
        if crop.shape[0] != 2 * self.half or crop.shape[1] != 2 * self.half:
            crop = cv2.resize(crop, (2 * self.half, 2 * self.half), interpolation=cv2.INTER_AREA)
        c = crop.astype(np.int16)
        r = c[..., 0]
        red = (r >= int(s['red_min'])) & (r - np.maximum(c[..., 1], c[..., 2]) >= int(s['red_over']))
        edge, ring, window = (np.bincount(self.k[red & m], minlength=self.nb).astype(float) for m in self.band)
        on = (edge >= float(s['edge_min'])) & (ring >= float(s['conc']) * np.maximum(window, 1.0))
        best = None
        for g in _groups(on):
            total = ring[g].sum()
            if len(g) >= int(s['min_bins']) and total >= float(s['min_px']) and (best is None or total > best[1]):
                best = (g, total)
        if best is None:
            return None
        g = best[0]
        a = np.radians(-180.0 + (np.array(g) + 0.5) * self.bin_deg)
        w = ring[g]
        return round(float(np.degrees(np.arctan2((w * np.sin(a)).sum(), (w * np.cos(a)).sum()))), 1)


def make_signals(spec: Mapping) -> Callable[[np.ndarray], dict]:
    """카드 perception.hit_direction spec(GameCard.hit_direction())으로 프레임 -> 신호 dict 함수를 만든다.

    반환 키: hit_direction_deg(float 도, 정면 0·시계 방향 +·-180..180, 호가 없으면 None)."""
    reader = HitDirection(spec)

    def signals(image: np.ndarray) -> dict:
        return {'hit_direction_deg': reader.read_direction(image)}

    return signals
