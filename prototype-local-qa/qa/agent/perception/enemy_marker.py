"""화면 안 적 표시(적대 NPC 머리 위 빨간 해골 + 그 아래 작은 빨간 갈매기표). 프레임에서 해골을 찾아 화면 위치와 시선 각도(yaw, pitch)를 낸다.
게임 카드의 perception.enemy_marker가 색·크기 값(EnemyParams)을 주고, 이 모듈은 값을 인자로만 받는다.

순수 함수(find_enemies, detect_enemy)이고 상태가 없다. 입력은 (H, W, 3) uint8 RGB(harness.capture, contracts.Frame과 같다).

알고리즘:
1. HSV(OpenCV)로 바꿔 ranges 각각([lo, hi], 양 끝 포함)으로 가른 마스크의 합집합을 만들고, exclude 사각형(HUD)은 0으로 만든다.
2. 8-연결 성분 가운데 너비 w, 높이 h가 w_px, h_px 안(ref_width 대비 프레임 폭에 비례), 가로세로비 w/h가 aspect 안,
   채움(넓이/(w*h))이 fill 안인 것을 해골 후보로 한다.
3. chevron이 spec에 있으면, 후보 해골마다 그 밖의 성분 중 크기가 chevron w_px/h_px 안(같은 비례)이고
   중심 x 차이 <= dx_px, (성분 중심 y - 해골 중심 y)가 dy_px 안(모두 같은 비례)인 것이 있어야 해골로 센다.
   chevron이 없으면 후보가 곧 해골이다. find_enemies는 이렇게 받아들인 해골 전부를 낸다.
4. 각(핀홀): f = (W/2)/tan(radians(hfov_deg)/2), 조준점 ax = 해골 중심 x(px), ay = 해골 중심 y(px) + aim_dy*H,
   yaw = degrees(atan((ax - W/2)/f)), pitch = degrees(atan((ay - H/2)/f)). yaw + 오른쪽, pitch + 아래.
5. 대상은 yaw^2 + pitch^2이 가장 작은 해골(조준점이 화면 중심에 가장 가까운 것), 같으면 넓이가 큰 것.
   count = 받아들인 해골 수, x, y = 대상 해골 중심 / (W, H) (0..1).
6. cover가 spec에 있으면(선택) 같은 마스크의 성분 중 해골로 받지 않은 것 가운데 크기·채움·가로세로비가 cover 안인 것을
   엄폐물 뒤 적 표시로 본다(find_cover). 38차 20261205-163408 전투 프레임: 근거리 적의 빨간 마름모(16~18x17~19 px, 채움 0.55~0.66)가
   갈매기표 없이 엄폐물 위에 떠 있었다(45장). 해골 조건(갈매기표)에 들지 않으니 enemy_seen이 아니고, 신호 enemy_cover·enemy_cover_yaw로만
   낸다(발사 근거가 아니다, 돌기에만 쓴다). 대상은 yaw가 가장 작은 것.
7. lone_chevron이 spec에 있으면(선택) 해골에 딸리지 않은 갈매기표 하나(크기·채움·가로세로비가 lone_chevron 안, 중심이 region 안)
   가운데 둘레 ring_px 고리 안 느슨한 빨강(loose_ranges) 비율이 ring_max 미만인 것(고립)을 낸다(find_lone_chevrons). 39차
   20261205-165235(쉬움): 근접 갱 머리 위에는 해골·마름모 없이 갈매기표(5~9x3~5 px)만 떠 있어 전투 35초 동안 검출 0이었다. 갈매기표
   크기만으로는 조준선 근처 비전투 11.6%(빨간 차 도장·EXIT 표지·네온)가 걸리고, 고립 조건을 더하면 비전투 표본 11569장 중 4장(0.03%,
   죽는 화면·클럽 조명), 39차 전투 조준선 근처 582장 중 472장이 남는다(눈 확인 18/18 진짜). 조준점은 갈매기표 중심 + aim_dy_px 아래
   (머리). 신호 enemy_chevron·enemy_chevron_x·_y·_w·_h·_ring·_yaw·_pitch. enemy_seen이 아니다: mission_combat의 engage_chevron만
   (전투 신호, 최근 피격, 연속 관측 등 더 좁은 문 뒤에서) 쓴다.
8. crosshair가 spec에 있으면(선택) 조준선 색과 명중 표시를 읽는다(find_crosshair). 게임은 조준선이 적대 대상 위면 빨강, 아니면
   청록으로 그린다. 화면 중심 좌우 가로 눈금(|dy| <= tick_half_px 줄, |dx| tick_dx_px 칸) 두 쪽 모두에서 한 줄의 빨강(red: R, R-G, R-B
   하한)·청록(cyan: G, B, G-R 하한, |G-B| 상한) 화소 수를 세고, 두 쪽 중 작은 값이 min_px 이상이고 다른 색보다 많으면 그 색, 아니면
   'unknown'이다. 명중 표시는 중심 둘레 네 대각선(중심에서 mark_d_px)의 빨간 X다: 대각선마다 빨강 화소가 mark_min개 이상인 쪽이
   mark_quads개 이상이면 hit_confirm. 40·41·42차 20261205-181721·182609·184418 발사 303발 실측(저장 JPEG): 엄폐물(밴 문·방벽·차체)에
   쏜 발사는 청록(222발), 어두운 근접 적 위는 어두운 빨강(R 70~90, G·B 0~30)이다. 청록인데 명중한 발사도 있다(41차 74.7·75.0초 밴 너머
   CRITICAL, 178.3·179.4초 근접 적 HEADSHOT): 발사 문은 mission_combat이 정한다. 신호 reticle_state('red'|'cyan'|'unknown')·hit_confirm(bool).

시험: python -m unittest agent.tests.test_enemy_marker
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Mapping, Optional

import cv2
import numpy as np


@dataclass(frozen=True)
class ChevronParams:
    """해골 아래 갈매기표 조건. 크기·거리는 모두 ref_width 폭 기준 픽셀(프레임 폭에 비례해 늘린다).

    w_px/h_px: 갈매기표 성분 너비·높이 [최소, 최대]. dx_px: 해골 중심 x와의 차이 상한.
    dy_px: (갈매기표 중심 y - 해골 중심 y) [최소, 최대] (+ 아래).
    """
    w_px: tuple[float, float]
    h_px: tuple[float, float]
    dx_px: float
    dy_px: tuple[float, float]


@dataclass(frozen=True)
class CoverParams:
    """갈매기표 없는 마름모(엄폐물 뒤 적) 조건. w_px/h_px는 ref_width 폭 기준 픽셀(프레임 폭에 비례), fill·aspect는 비율."""
    w_px: tuple[float, float]
    h_px: tuple[float, float]
    fill: tuple[float, float]
    aspect: tuple[float, float]


@dataclass(frozen=True)
class LoneChevronParams:
    """해골에 딸리지 않은 고립 갈매기표 조건. w_px/h_px/ring_px/aim_dy_px는 ref_width 폭 기준 픽셀(프레임 폭에 비례).
    region: 중심이 들어야 하는 비율 사각형 [x0, y0, x1, y1]. loose_ranges: 고리 검사용 느슨한 빨강 HSV 범위."""
    w_px: tuple[float, float]
    h_px: tuple[float, float]
    fill: tuple[float, float]
    aspect: tuple[float, float]
    region: tuple[float, float, float, float]
    ring_px: float
    ring_max: float
    loose_ranges: tuple[tuple[tuple[int, int, int], tuple[int, int, int]], ...]
    aim_dy_px: float


@dataclass(frozen=True)
class CrosshairParams:
    """조준선 색·명중 표시 조건. 거리는 ref_width 폭 기준 px(프레임 폭에 비례), 중심은 화면 중심.

    tick_half_px: 가로 눈금 줄 |dy| 상한. tick_dx_px: 눈금 칸 |dx| [최소, 최대]. min_px: 색으로 볼 한 줄 화소 수 하한.
    mark_d_px: 명중 X 대각선 거리 [최소, 최대]. mark_min: 대각선 하나의 빨강 화소 하한. mark_quads: 그런 대각선 수 하한.
    red: (R 하한, R-G 하한, R-B 하한). cyan: (G 하한, B 하한, G-R 하한, |G-B| 상한).
    """
    tick_half_px: float
    tick_dx_px: tuple[float, float]
    min_px: float
    mark_d_px: tuple[float, float]
    mark_min: int
    mark_quads: int
    red: tuple[int, int, int]
    cyan: tuple[int, int, int, int]


@dataclass(frozen=True)
class EnemyParams:
    """게임 카드 perception.enemy_marker에서 온 값. 앞쪽 필수 값에는 기본값이 없다(코어가 게임 값을 품지 않는다).

    ranges: HSV(H는 OpenCV 0..179) 범위 [lo, hi] 목록. 채널마다 lo <= v <= hi(양 끝 포함), 합집합으로 가른다.
    w_px/h_px: 해골 성분 너비·높이 [최소, 최대](ref_width 폭 기준 픽셀, 프레임 폭에 비례).
    hfov_deg: 가로 시야각. aim_dy: 조준점 = 해골 중심 y + aim_dy*H.
    """
    ranges: tuple[tuple[tuple[int, int, int], tuple[int, int, int]], ...]
    w_px: tuple[float, float]
    h_px: tuple[float, float]
    hfov_deg: float
    ref_width: int = 1280
    aspect: tuple[float, float] = (0.5, 1.5)
    fill: tuple[float, float] = (0.6, 1.0)
    aim_dy: float = 0.0
    exclude: tuple[tuple[float, float, float, float], ...] = ()
    chevron: Optional[ChevronParams] = None
    cover: Optional[CoverParams] = None
    lone_chevron: Optional[LoneChevronParams] = None
    crosshair: Optional[CrosshairParams] = None

    @classmethod
    def from_spec(cls, spec: Mapping) -> "EnemyParams":
        """GameCard.enemy_marker()의 spec에서 만든다."""
        chev = spec.get('chevron')
        cov = spec.get('cover')
        lone = spec.get('lone_chevron')
        xh = spec.get('crosshair')
        return cls(
            ranges=tuple((tuple(int(v) for v in lo), tuple(int(v) for v in hi)) for lo, hi in spec['ranges']),
            w_px=tuple(float(v) for v in spec['w_px']),
            h_px=tuple(float(v) for v in spec['h_px']),
            hfov_deg=float(spec['hfov_deg']),
            ref_width=int(spec.get('ref_width', 1280)),
            aspect=tuple(float(v) for v in spec.get('aspect', (0.5, 1.5))),
            fill=tuple(float(v) for v in spec.get('fill', (0.6, 1.0))),
            aim_dy=float(spec.get('aim_dy', 0.0)),
            exclude=tuple(tuple(float(v) for v in r) for r in spec.get('exclude', ())),
            chevron=None if chev is None else ChevronParams(
                w_px=tuple(float(v) for v in chev['w_px']),
                h_px=tuple(float(v) for v in chev['h_px']),
                dx_px=float(chev['dx_px']),
                dy_px=tuple(float(v) for v in chev['dy_px']),
            ),
            cover=None if cov is None else CoverParams(
                w_px=tuple(float(v) for v in cov['w_px']),
                h_px=tuple(float(v) for v in cov['h_px']),
                fill=tuple(float(v) for v in cov['fill']),
                aspect=tuple(float(v) for v in cov['aspect']),
            ),
            lone_chevron=None if lone is None else LoneChevronParams(
                w_px=tuple(float(v) for v in lone['w_px']),
                h_px=tuple(float(v) for v in lone['h_px']),
                fill=tuple(float(v) for v in lone['fill']),
                aspect=tuple(float(v) for v in lone['aspect']),
                region=tuple(float(v) for v in lone['region']),
                ring_px=float(lone['ring_px']),
                ring_max=float(lone['ring_max']),
                loose_ranges=tuple((tuple(int(v) for v in lo), tuple(int(v) for v in hi)) for lo, hi in lone['loose_ranges']),
                aim_dy_px=float(lone['aim_dy_px']),
            ),
            crosshair=None if xh is None else CrosshairParams(
                tick_half_px=float(xh['tick_half_px']),
                tick_dx_px=tuple(float(v) for v in xh['tick_dx_px']),
                min_px=float(xh['min_px']),
                mark_d_px=tuple(float(v) for v in xh['mark_d_px']),
                mark_min=int(xh['mark_min']),
                mark_quads=int(xh['mark_quads']),
                red=tuple(int(v) for v in xh['red']),
                cyan=tuple(int(v) for v in xh['cyan']),
            ),
        )


@dataclass(frozen=True)
class EnemyCandidate:
    """받아들인 해골 하나. 좌표는 모두 프레임 픽셀."""
    x: int            # 외접사각형 왼쪽
    y: int            # 외접사각형 위쪽
    w: int
    h: int
    cx: float         # 외접사각형 중심
    cy: float
    area: int


@dataclass(frozen=True)
class EnemyObs:
    seen: bool
    count: int = 0
    x: float = -1.0        # 대상 해골 중심 0..1, 없으면 -1.0
    y: float = -1.0
    yaw_deg: float = 0.0   # + 오른쪽, 없으면 0.0
    pitch_deg: float = 0.0  # + 아래, 없으면 0.0


def _mask(image_rgb: np.ndarray, params: EnemyParams) -> np.ndarray:
    """ranges 합집합 마스크(uint8 0/255)에서 exclude 사각형을 0으로 만든다."""
    from agent.perception.fast import rgb_to_hsv_cached
    h_img, w_img = image_rgb.shape[:2]
    hsv = rgb_to_hsv_cached(image_rgb)
    mask = np.zeros((h_img, w_img), np.uint8)
    for lo, hi in params.ranges:
        mask |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
    for x0, y0, x1, y1 in params.exclude:
        mask[int(y0 * h_img):int(np.ceil(y1 * h_img)), int(x0 * w_img):int(np.ceil(x1 * w_img))] = 0
    return mask


def _components(image_rgb: np.ndarray, params: EnemyParams) -> list[tuple]:
    """마스크의 8-연결 성분마다 (x, y, w, h, area, cx, cy). 비어 있지 않은 외접 영역만 라벨링한다(결과 동일)."""
    mask = _mask(image_rgb, params)
    bx, by, bw, bh = cv2.boundingRect(mask)
    if bw == 0 or bh == 0:
        return []
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask[by:by + bh, bx:bx + bw], connectivity=8)

    # 성분마다 (x, y, w, h, area, cx, cy)
    comps = []
    for i in range(1, n):
        x = bx + int(stats[i, cv2.CC_STAT_LEFT])
        y = by + int(stats[i, cv2.CC_STAT_TOP])
        w, h = int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])
        comps.append((x, y, w, h, area, x + w / 2.0, y + h / 2.0))
    return comps


def find_enemies(image_rgb: np.ndarray, params: EnemyParams) -> list[EnemyCandidate]:
    """image_rgb: HxWx3 uint8 RGB 프레임 전체. 받아들인 해골 전부(chevron이 spec에 있으면 갈매기표가 딸린 것만)."""
    h_img, w_img = image_rgb.shape[:2]
    if h_img == 0 or w_img == 0:
        return []
    return _skulls(_components(image_rgb, params), w_img / params.ref_width, params)


def _skulls(comps: list[tuple], scale: float, params: EnemyParams) -> list[EnemyCandidate]:
    chev = params.chevron
    chevrons = []   # 갈매기표 크기에 드는 성분의 (성분 번호, 중심 x, 중심 y)
    if chev is not None:
        for k, (x, y, w, h, area, cx, cy) in enumerate(comps):
            if (chev.w_px[0] * scale <= w <= chev.w_px[1] * scale
                    and chev.h_px[0] * scale <= h <= chev.h_px[1] * scale):
                chevrons.append((k, cx, cy))

    found: list[EnemyCandidate] = []
    for k, (x, y, w, h, area, cx, cy) in enumerate(comps):
        if not (params.w_px[0] * scale <= w <= params.w_px[1] * scale
                and params.h_px[0] * scale <= h <= params.h_px[1] * scale):
            continue
        if not (params.aspect[0] <= w / h <= params.aspect[1]):
            continue
        if not (params.fill[0] <= area / (w * h) <= params.fill[1]):
            continue
        if chev is not None:
            ok = any(j != k
                     and abs(ccx - cx) <= chev.dx_px * scale
                     and chev.dy_px[0] * scale <= ccy - cy <= chev.dy_px[1] * scale
                     for j, ccx, ccy in chevrons)
            if not ok:
                continue
        found.append(EnemyCandidate(x, y, w, h, cx, cy, area))
    return found


def find_cover(image_rgb: np.ndarray, params: EnemyParams) -> list[EnemyCandidate]:
    """갈매기표 없는 마름모(엄폐물 뒤 적 표시) 전부: 해골로 받지 않은 성분 중 cover 크기·채움·가로세로비 안인 것. cover가 없으면 []."""
    cov = params.cover
    h_img, w_img = image_rgb.shape[:2]
    if cov is None or h_img == 0 or w_img == 0:
        return []
    comps = _components(image_rgb, params)
    scale = w_img / params.ref_width
    return _cover(comps, _skulls(comps, scale, params), scale, params)


def _cover(comps: list[tuple], skulls: list[EnemyCandidate], scale: float, params: EnemyParams) -> list[EnemyCandidate]:
    cov = params.cover
    taken = {(c.x, c.y, c.w, c.h) for c in skulls}
    out = []
    for x, y, w, h, area, cx, cy in comps:
        if (x, y, w, h) in taken:
            continue
        if (cov.w_px[0] * scale <= w <= cov.w_px[1] * scale and cov.h_px[0] * scale <= h <= cov.h_px[1] * scale
                and cov.fill[0] <= area / (w * h) <= cov.fill[1] and cov.aspect[0] <= w / h <= cov.aspect[1]):
            out.append(EnemyCandidate(x, y, w, h, cx, cy, area))
    return out


@dataclass(frozen=True)
class LoneChevron:
    """고립 갈매기표 하나. 좌표는 프레임 픽셀, ring은 고리 안 느슨한 빨강 비율."""
    x: int
    y: int
    w: int
    h: int
    cx: float
    cy: float
    ring: float


def find_lone_chevrons(image_rgb: np.ndarray, params: EnemyParams) -> list[LoneChevron]:
    """해골에 딸리지 않은 고립 갈매기표 전부. lone_chevron이 없으면 []."""
    h_img, w_img = image_rgb.shape[:2]
    if params.lone_chevron is None or h_img == 0 or w_img == 0:
        return []
    comps = _components(image_rgb, params)
    scale = w_img / params.ref_width
    return _lone(image_rgb, comps, _skulls(comps, scale, params), scale, params)


def _lone(image_rgb: np.ndarray, comps: list[tuple], skulls: list[EnemyCandidate], scale: float,
          params: EnemyParams) -> list[LoneChevron]:
    from agent.perception.fast import rgb_to_hsv_cached
    lc = params.lone_chevron
    h_img, w_img = image_rgb.shape[:2]
    rx0, ry0, rx1, ry1 = lc.region
    chev = params.chevron
    full_hsv: Optional[np.ndarray] = None
    out = []
    for x, y, w, h, area, cx, cy in comps:
        if not (lc.w_px[0] * scale <= w <= lc.w_px[1] * scale and lc.h_px[0] * scale <= h <= lc.h_px[1] * scale
                and lc.fill[0] <= area / (w * h) <= lc.fill[1] and lc.aspect[0] <= w / h <= lc.aspect[1]):
            continue
        if not (rx0 * w_img <= cx <= rx1 * w_img and ry0 * h_img <= cy <= ry1 * h_img):
            continue
        if chev is not None and any(abs(cx - s.cx) <= chev.dx_px * scale and chev.dy_px[0] * scale <= cy - s.cy <= chev.dy_px[1] * scale
                                    for s in skulls):
            continue                                    # 해골에 딸린 갈매기표
        r = max(1, int(round(lc.ring_px * scale)))
        x0, y0, x1, y1 = max(0, x - r), max(0, y - r), min(w_img, x + w + r), min(h_img, y + h + r)
        if full_hsv is None:
            full_hsv = rgb_to_hsv_cached(image_rgb)
        hsv = full_hsv[y0:y1, x0:x1]
        loose = np.zeros(hsv.shape[:2], np.uint8)
        for lo, hi in lc.loose_ranges:
            loose |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
        loose[y - y0:y - y0 + h, x - x0:x - x0 + w] = 0
        n_ring = (y1 - y0) * (x1 - x0) - w * h
        ring = float(np.count_nonzero(loose)) / n_ring if n_ring > 0 else 1.0
        if ring < lc.ring_max:
            out.append(LoneChevron(x, y, w, h, cx, cy, ring))
    return out


_HPBAR_LO1 = np.array((0, 135, 170), np.uint8)
_HPBAR_HI1 = np.array((8, 255, 255), np.uint8)
_HPBAR_LO2 = np.array((172, 135, 170), np.uint8)
_HPBAR_HI2 = np.array((179, 255, 255), np.uint8)
_HPBAR_RING_LO1 = np.array((0, 80, 100), np.uint8)
_HPBAR_RING_HI1 = np.array((10, 255, 255), np.uint8)
_HPBAR_RING_LO2 = np.array((170, 80, 100), np.uint8)
_HPBAR_RING_HI2 = np.array((179, 255, 255), np.uint8)


def _find_hpbar(image_rgb: np.ndarray, params: EnemyParams) -> Optional[tuple[float, float]]:
    """Aim-only horizontal red enemy/turret HP-bar cue (yaw_deg, pitch_deg), or None."""
    from agent.perception.fast import rgb_to_hsv_cached
    h_img, w_img = image_rgb.shape[:2]
    if h_img < 32 or w_img < 32:
        return None
    scale = w_img / params.ref_width
    ry0, ry1 = int(0.12 * h_img), int(0.78 * h_img)
    rx0, rx1 = int(0.10 * w_img), int(0.90 * w_img)
    if ry1 <= ry0 or rx1 <= rx0:
        return None
    full_hsv = rgb_to_hsv_cached(image_rgb)
    sub_hsv = full_hsv[ry0:ry1, rx0:rx1]
    mask = cv2.inRange(sub_hsv, _HPBAR_LO1, _HPBAR_HI1) | cv2.inRange(sub_hsv, _HPBAR_LO2, _HPBAR_HI2)
    for ex0, ey0, ex1, ey1 in params.exclude:
        px0 = max(0, int(ex0 * w_img) - rx0)
        py0 = max(0, int(ey0 * h_img) - ry0)
        px1 = min(rx1 - rx0, int(np.ceil(ex1 * w_img)) - rx0)
        py1 = min(ry1 - ry0, int(np.ceil(ey1 * h_img)) - ry0)
        if px1 > px0 and py1 > py0:
            mask[py0:py1, px0:px1] = 0
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    w_lo, w_hi = 12.0 * scale, 80.0 * scale
    h_lo, h_hi = 2.0 * scale, 6.0 * scale
    pad = max(2, int(round(6.0 * scale)))
    f = (w_img / 2.0) / math.tan(math.radians(params.hfov_deg) / 2.0)
    aim_dy = 16.0 * scale
    best: Optional[tuple[float, float, float]] = None
    def _is_hpbar_red(patch: np.ndarray) -> bool:
        return patch.size > 0 and bool(
            np.any(cv2.inRange(patch, _HPBAR_LO1, _HPBAR_HI1) | cv2.inRange(patch, _HPBAR_LO2, _HPBAR_HI2))
        )

    for i in range(1, n):
        sx = int(stats[i, cv2.CC_STAT_LEFT])
        sy = int(stats[i, cv2.CC_STAT_TOP])
        w = int(stats[i, cv2.CC_STAT_WIDTH])
        h = int(stats[i, cv2.CC_STAT_HEIGHT])
        if not (w_lo <= w <= w_hi and h_lo <= h <= h_hi):
            continue
        if w / h < 2.6:
            continue
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area / (w * h) < 0.55:
            continue
        x = sx + rx0
        y = sy + ry0
        # v5.34: Reject components clipped by ROI borders OR internal exclude rectangles by checking
        # 1px cardinal continuity in unmasked full_hsv (unclipped bars have zero red continuation because
        # connectedComponents already merged contiguous red inside mask; genuine bars adjacent to edges survive).
        if (
            (x > 0 and _is_hpbar_red(full_hsv[y:y + h, x - 1:x]))
            or (x + w < w_img and _is_hpbar_red(full_hsv[y:y + h, x + w:x + w + 1]))
            or (y > 0 and _is_hpbar_red(full_hsv[y - 1:y, x:x + w]))
            or (y + h < h_img and _is_hpbar_red(full_hsv[y + h:y + h + 1, x:x + w]))
        ):
            continue
        gx0, gy0 = max(0, x - pad), max(0, y - pad)
        gx1, gy1 = min(w_img, x + w + pad), min(h_img, y + h + pad)
        n_ring = (gx1 - gx0) * (gy1 - gy0) - w * h
        if n_ring <= 0:
            continue
        rhsv = full_hsv[gy0:gy1, gx0:gx1]
        rmask = cv2.inRange(rhsv, _HPBAR_RING_LO1, _HPBAR_RING_HI1) | cv2.inRange(rhsv, _HPBAR_RING_LO2, _HPBAR_RING_HI2)
        rmask[y - gy0:y - gy0 + h, x - gx0:x - gx0 + w] = 0
        if np.count_nonzero(rmask) / n_ring > 0.20:
            continue
        cx, cy = x + w / 2.0, y + h / 2.0
        yaw = math.degrees(math.atan((cx - w_img / 2.0) / f))
        pitch = math.degrees(math.atan((cy + aim_dy - h_img / 2.0) / f))
        key = yaw * yaw + pitch * pitch
        if best is None or key < best[0]:
            best = (key, yaw, pitch)
    return None if best is None else (best[1], best[2])


MARK_SIDE_PX = 5     # 명중 X 화소의 가로 양옆 표본 거리(ref_width 기준 px). 얇은 대각선이면 양옆이 빨강이 아니다
RED_GB_MAX = 0.5     # 빨강은 G·B가 R의 이 비율 이하다. 41차 벽 베이지(245,190,146)·주황 불길(255,140,0)이 차이 문턱만으로는 빨강이었다
# 청록 눈금의 배경 대비 조건(절대 문턱에 OR). 46차 20261205-202527 2.7~3.9초: 해 비친 베이지 밴(173,149,121 안팎, G-R 음수) 위에서 왼쪽 눈금만
# (172,213,203)으로 옅어 G-R 41~42(문턱 40)에 걸렸다. 오른쪽(어두운 바탕)은 멀쩡해서 한쪽 줄당 개수가 min_px 미만이 되어 unknown이었다.
# 눈금 화소의 (G-R)·(B-R)가 같은 열 바깥 가드 두 줄 가운데 더 높은 쪽보다 REL_GAIN 이상 크면 청록 눈금으로 센다(베이지 바탕 -25·-48 대비
# 눈금 +66·+79). REL_MIN은 색 없는 흰 줄·하이라이트가 바탕 대비만으로 걸리지 않게 하는 절대 하한이다. 빨강에는 쓰지 않는다: 모양을 안 보고
# 색 차이만 보면 벽돌색·피부색·불빛 면·녹슨 띠가 빨강이 되어, 청록(발사 금지)이던 장면이 빨강(발사)으로 뒤집힌다(리뷰 P1).
REL_GAIN = 45        # 눈금 화소의 청록 색 차이가 바깥 가드 줄보다 이만큼 이상 커야 한다
REL_MIN = 15         # 그래도 G-R·B-R 절대 하한


def find_crosshair(image_rgb: np.ndarray, params: EnemyParams) -> Optional[tuple[str, bool]]:
    """(조준선 색 'red'|'cyan'|'unknown', 명중 X 표시가 있다). crosshair가 없거나 프레임이 너무 작으면 None.

    배경 빼기: 눈금은 얇은 가로줄이다. 눈금 칸 바로 위·아래 줄(dy ±(tick_half_px+2), X가 닿지 않는 바깥쪽 dx만) 가운데 색 화소 비율이
    적은 줄의 비율만큼을 칸 너비로 늘려 가장 많은 줄의 수에서 뺀다(한 줄에만 걸친 적 갈매기표·글자는 빼지 않는다: 40차 55.47초). 빨간 차체·불길·네온이 칸을 덮으면 빨강이 0 가까이로 줄어 청록 눈금이 이긴다.
    배경 대비(청록만): 밝은 바탕(해 비친 베이지 벽·밴)에서는 눈금이 옅어져 절대 문턱(G-R 40)에 걸린다. 눈금 화소의 청록 색 차이가 같은 열 바깥 가드 줄
    (cy±guard, X가 닿지 않는 dx g_lo부터)의 더 높은 쪽보다 REL_GAIN 이상 크면 절대 문턱 없이도 청록 화소로 센다(REL_* 상수).
    명중 X도 얇은 대각선이다: 빨간 대각선 화소의 가로 양옆(±MARK_SIDE_PX)이 둘 다 빨강이면 세지 않는다(빨간 면: 40~43차 빨간 손
    벽화, 죽는 화면 SYSTEM CRITICAL 가로 줄무늬). 한쪽 옆만 빨강인 것(명중 피해 숫자 '24 CRITICAL'이 붙은 X)은 센다."""
    xh = params.crosshair
    h_img, w_img = image_rgb.shape[:2]
    if xh is None or h_img == 0 or w_img == 0:
        return None
    s = w_img / params.ref_width
    cx, cy = w_img // 2, h_img // 2
    reach = int(round(max(xh.tick_dx_px[1], xh.mark_d_px[1] + 1 + MARK_SIDE_PX) * s)) + 1   # X 화소의 양옆 표본(±MARK_SIDE_PX)도 영역 안이어야 한다
    half = int(round(xh.tick_half_px * s))
    guard = half + max(2, int(round(2 * s)))
    if cx - reach < 0 or cy - max(guard, reach) < 0 or cx + reach >= w_img or cy + max(guard, reach) >= h_img:
        return None
    # v5.31 L1: crop local reticle patch before int16 cast (~100x faster, bit-exact)
    bound_y = max(guard, reach) + 2
    bound_x = reach + 2
    px0, px1 = max(0, cx - bound_x), min(w_img, cx + bound_x + 1)
    py0, py1 = max(0, cy - bound_y), min(h_img, cy + bound_y + 1)
    z = np.asarray(image_rgb[py0:py1, px0:px1, :3], dtype=np.int16)
    cx, cy = cx - px0, cy - py0
    r, g, b = z[..., 0], z[..., 1], z[..., 2]
    lo, hi = int(round(xh.tick_dx_px[0] * s)), int(round(xh.tick_dx_px[1] * s))
    g_lo = max(lo, int(round((xh.mark_d_px[1] + 3) * s)))     # 바깥 줄은 X 대각선이 닿지 않는 dx만
    if g_lo > hi:
        g_lo = lo

    def masks(rr, gg, bb, ref=None, off=0):
        """ref: 가드 두 줄 (rr, gg, bb)(2 x n). 있으면 눈금 칸의 열 off..off+n에 청록 배경 대비 조건도 OR한다."""
        red = ((rr >= xh.red[0]) & (rr - gg >= xh.red[1]) & (rr - bb >= xh.red[2])
               & (gg <= RED_GB_MAX * rr) & (bb <= RED_GB_MAX * rr))
        cyan = ((gg >= xh.cyan[0]) & (bb >= xh.cyan[1]) & (gg - rr >= xh.cyan[2])
                & (np.abs(gg - bb) <= xh.cyan[3]))
        if ref is not None:
            fr, fg, fb = ref
            n = fr.shape[1]
            tr, tg, tb = rr[:, off:off + n], gg[:, off:off + n], bb[:, off:off + n]
            cyan[:, off:off + n] |= ((tg >= xh.cyan[0]) & (tb >= xh.cyan[1]) & (tg - tr >= REL_MIN) & (tb - tr >= REL_MIN)
                                     & (tg - tr - (fg - fr).max(axis=0) >= REL_GAIN) & (tb - tr - (fb - fr).max(axis=0) >= REL_GAIN)
                                     & (np.abs(tg - tb) <= xh.cyan[3]))
        return red, cyan

    counts = []
    for x0, x1, gx0, gx1 in ((cx - hi, cx - lo, cx - hi, cx - g_lo), (cx + lo, cx + hi, cx + g_lo, cx + hi)):
        rows = [cy - guard, cy + guard]
        red, cyan = masks(*(c[cy - half:cy + half + 1, x0:x1 + 1] for c in (r, g, b)),
                          ref=tuple(c[rows, gx0:gx1 + 1] for c in (r, g, b)), off=gx0 - x0)
        g_red, g_cyan = masks(*(c[rows, gx0:gx1 + 1] for c in (r, g, b)))
        width = x1 - x0 + 1
        bg_red, bg_cyan = (float(m.mean(axis=1).min()) * width for m in (g_red, g_cyan))
        counts.append((int(red.sum(axis=1).max()) - bg_red, int(cyan.sum(axis=1).max()) - bg_cyan))
    need = max(1, int(round(xh.min_px * s)))
    n_red, n_cyan = min(c[0] for c in counts), min(c[1] for c in counts)
    color = ('red' if n_red >= need and n_red > n_cyan
             else 'cyan' if n_cyan >= need and n_cyan > n_red else 'unknown')
    side = max(1, int(round(MARK_SIDE_PX * s)))

    def is_red(y, x):
        rv, gv, bv = int(r[y, x]), int(g[y, x]), int(b[y, x])
        return (rv >= xh.red[0] and rv - gv >= xh.red[1] and rv - bv >= xh.red[2]
                and gv <= RED_GB_MAX * rv and bv <= RED_GB_MAX * rv)

    quads = 0
    for sy in (-1, 1):
        for sx in (-1, 1):
            n = 0
            for d_ref in range(int(xh.mark_d_px[0]), int(xh.mark_d_px[1]) + 1):
                d = int(round(d_ref * s))
                y = cy + sy * d
                for e in (-1, 0, 1):
                    x = cx + sx * (d + e)
                    n += is_red(y, x) and not (is_red(y, x - side) and is_red(y, x + side))
            quads += n >= xh.mark_min
    return color, quads >= xh.mark_quads


def _angles(c: EnemyCandidate, w_img: int, h_img: int, params: EnemyParams) -> tuple[float, float]:
    """핀홀 모델의 (yaw, pitch) 도."""
    f = (w_img / 2.0) / math.tan(math.radians(params.hfov_deg) / 2.0)
    ax = c.cx
    ay = c.cy + params.aim_dy * h_img
    return (math.degrees(math.atan((ax - w_img / 2.0) / f)),
            math.degrees(math.atan((ay - h_img / 2.0) / f)))


def detect_enemy(image_rgb: np.ndarray, params: EnemyParams) -> EnemyObs:
    """image_rgb: HxWx3 uint8 RGB 프레임 전체. 해골을 못 찾으면 EnemyObs(seen=False)."""
    return _obs(find_enemies(image_rgb, params), image_rgb.shape[1], image_rgb.shape[0], params)


def _obs(found: list[EnemyCandidate], w_img: int, h_img: int, params: EnemyParams) -> EnemyObs:
    if not found:
        return EnemyObs(False)
    best = None   # ((yaw^2 + pitch^2, -넓이), 후보, yaw, pitch)
    for c in found:
        yaw, pitch = _angles(c, w_img, h_img, params)
        key = (yaw * yaw + pitch * pitch, -c.area)
        if best is None or key < best[0]:
            best = (key, c, yaw, pitch)
    _, c, yaw, pitch = best
    return EnemyObs(True, len(found), c.cx / w_img, c.cy / h_img, yaw, pitch)


def make_signals(spec: Mapping, *, include_alt_chevron: bool = False) -> Callable[[np.ndarray], dict]:
    """카드 perception.enemy_marker spec(GameCard.enemy_marker())로 프레임 -> 신호 dict 함수를 만든다.

    반환 키: enemy_seen(bool), enemy_count(int), enemy_x, enemy_y(float 0..1, 없으면 -1.0),
    enemy_yaw, enemy_pitch(float 도. yaw + 오른쪽, pitch + 아래, 없으면 0.0).
    spec에 cover가 있을 때만 enemy_cover(bool, 갈매기표 없는 마름모가 있다)·enemy_cover_yaw(float 도, yaw가 가장 작은 것, 없으면 0.0)도 낸다.
    spec에 lone_chevron이 있을 때만 enemy_chevron(bool)·enemy_chevron_x·_y(0..1, 없으면 -1.0)·_w·_h(int 프레임 px, 없으면 0)·_ring(고리 빨강 비율)·
    _yaw·_pitch(조준점 = 갈매기표 중심 + aim_dy_px 아래, 도, 없으면 0.0)도 낸다. 대상은 조준점이 화면 중심에 가장 가까운 것.
    spec에 crosshair가 있을 때만 reticle_state('red'|'cyan'|'unknown', 조준선 색)·hit_confirm(bool, 명중 X 표시)도 낸다.
    """
    params = EnemyParams.from_spec(spec)

    def signals(image: np.ndarray) -> dict:
        h_img, w_img = image.shape[:2]
        cover: list[EnemyCandidate] = []
        lone: list[LoneChevron] = []
        if (params.cover is None and params.lone_chevron is None) or h_img == 0 or w_img == 0:
            obs = detect_enemy(image, params)
        else:                                           # 마스크·성분을 한 번만 구해 해골과 마름모에 같이 쓴다
            comps = _components(image, params)
            scale = w_img / params.ref_width
            skulls = _skulls(comps, scale, params)
            obs = _obs(skulls, w_img, h_img, params)
            if params.cover is not None:
                cover = _cover(comps, skulls, scale, params)
            if params.lone_chevron is not None:
                lone = _lone(np.asarray(image), comps, skulls, scale, params)
        out = {
            'enemy_seen': bool(obs.seen),
            'enemy_count': int(obs.count),
            'enemy_x': float(obs.x),
            'enemy_y': float(obs.y),
            'enemy_yaw': float(obs.yaw_deg),
            'enemy_pitch': float(obs.pitch_deg),
        }
        if params.cover is not None:
            f_cov = (w_img / 2.0) / math.tan(math.radians(params.hfov_deg) / 2.0) if w_img > 0 else 1.0
            best_cov = None
            for c in cover:
                cyaw = math.degrees(math.atan((c.cx - w_img / 2.0) / f_cov))
                cpitch = math.degrees(math.atan((c.cy - h_img / 2.0) / f_cov))
                ckey = (abs(cyaw), abs(cpitch))
                if best_cov is None or ckey < best_cov[0]:
                    best_cov = (ckey, c, cyaw, cpitch)
            out['enemy_cover'] = best_cov is not None
            out['enemy_cover_yaw'] = float(best_cov[2]) if best_cov else 0.0
            out['enemy_cover_pitch'] = float(best_cov[3]) if best_cov else 0.0
            out['enemy_cover_x'] = float(best_cov[1].cx / w_img) if best_cov and w_img > 0 else -1.0
            out['enemy_cover_y'] = float(best_cov[1].cy / h_img) if best_cov and h_img > 0 else -1.0
            from agent.perception.fast import frame_combat_active
            hpbar = (
                _find_hpbar(np.asarray(image), params)
                if (h_img > 0 and w_img > 0 and not obs.seen and not cover and not lone and frame_combat_active())
                else None
            )
            out['enemy_hpbar'] = hpbar is not None
            out['enemy_hpbar_yaw'] = float(hpbar[0]) if hpbar else 0.0
            out['enemy_hpbar_pitch'] = float(hpbar[1]) if hpbar else 0.0
        if params.lone_chevron is not None:
            scored: list[tuple[float, LoneChevron, float, float]] = []
            dy = params.lone_chevron.aim_dy_px * (w_img / params.ref_width)
            f = (w_img / 2.0) / math.tan(math.radians(params.hfov_deg) / 2.0)
            for c in lone:                              # 겨눌 점은 갈매기표 aim_dy_px 아래(해골의 aim_dy는 쓰지 않는다)
                yaw = math.degrees(math.atan((c.cx - w_img / 2.0) / f))
                pitch = math.degrees(math.atan((c.cy + dy - h_img / 2.0) / f))
                scored.append((yaw * yaw + pitch * pitch, c, yaw, pitch))
            scored.sort(key=lambda item: item[0])
            best = scored[0] if scored else None
            out['enemy_chevron'] = best is not None
            c = best[1] if best else None
            out['enemy_chevron_x'] = float(c.cx / w_img) if c else -1.0
            out['enemy_chevron_y'] = float(c.cy / h_img) if c else -1.0
            out['enemy_chevron_w'] = int(c.w) if c else 0
            out['enemy_chevron_h'] = int(c.h) if c else 0
            out['enemy_chevron_ring'] = float(round(c.ring, 3)) if c else 0.0
            out['enemy_chevron_yaw'] = float(best[2]) if best else 0.0
            out['enemy_chevron_pitch'] = float(best[3]) if best else 0.0
            if include_alt_chevron:
                alts: list[tuple[float, float]] = []
                if best is not None:
                    best_yaw = best[2]
                    for _, _, yaw, pitch in scored[1:]:
                        if abs(yaw - best_yaw) < 10.0:
                            continue
                        if any(abs(yaw - ky) < 8.0 for ky, _ in alts):
                            continue
                        alts.append((round(float(yaw), 2), round(float(pitch), 2)))
                        if len(alts) >= 4:
                            break
                out['enemy_chevron_alts'] = tuple(alts)
        if params.crosshair is not None:
            xh = find_crosshair(np.asarray(image), params)
            out['reticle_state'] = xh[0] if xh else 'unknown'
            out['hit_confirm'] = bool(xh[1]) if xh else False
        return out

    return signals
