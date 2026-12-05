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

    @classmethod
    def from_spec(cls, spec: Mapping) -> "EnemyParams":
        """GameCard.enemy_marker()의 spec에서 만든다."""
        chev = spec.get('chevron')
        cov = spec.get('cover')
        lone = spec.get('lone_chevron')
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
    """ranges 합집합 마스크(uint8 0/1)에서 exclude 사각형을 0으로 만든다."""
    h_img, w_img = image_rgb.shape[:2]
    hsv = cv2.cvtColor(np.ascontiguousarray(image_rgb[..., :3]), cv2.COLOR_RGB2HSV)
    mask = np.zeros((h_img, w_img), np.uint8)
    for lo, hi in params.ranges:
        mask |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8)) // 255
    for x0, y0, x1, y1 in params.exclude:
        mask[int(y0 * h_img):int(np.ceil(y1 * h_img)), int(x0 * w_img):int(np.ceil(x1 * w_img))] = 0
    return mask


def _components(image_rgb: np.ndarray, params: EnemyParams) -> list[tuple]:
    """마스크의 8-연결 성분마다 (x, y, w, h, area, cx, cy)."""
    mask = _mask(image_rgb, params)
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

    # 성분마다 (x, y, w, h, area, cx, cy)
    comps = []
    for i in range(1, n):
        x, y = int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP])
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
    lc = params.lone_chevron
    h_img, w_img = image_rgb.shape[:2]
    rx0, ry0, rx1, ry1 = lc.region
    chev = params.chevron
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
        hsv = cv2.cvtColor(np.ascontiguousarray(image_rgb[y0:y1, x0:x1, :3]), cv2.COLOR_RGB2HSV)
        loose = np.zeros(hsv.shape[:2], np.uint8)
        for lo, hi in lc.loose_ranges:
            loose |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8)) // 255
        loose[y - y0:y - y0 + h, x - x0:x - x0 + w] = 0
        n_ring = (y1 - y0) * (x1 - x0) - w * h
        ring = float(loose.sum()) / n_ring if n_ring > 0 else 1.0
        if ring < lc.ring_max:
            out.append(LoneChevron(x, y, w, h, cx, cy, ring))
    return out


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


def make_signals(spec: Mapping) -> Callable[[np.ndarray], dict]:
    """카드 perception.enemy_marker spec(GameCard.enemy_marker())로 프레임 -> 신호 dict 함수를 만든다.

    반환 키: enemy_seen(bool), enemy_count(int), enemy_x, enemy_y(float 0..1, 없으면 -1.0),
    enemy_yaw, enemy_pitch(float 도. yaw + 오른쪽, pitch + 아래, 없으면 0.0).
    spec에 cover가 있을 때만 enemy_cover(bool, 갈매기표 없는 마름모가 있다)·enemy_cover_yaw(float 도, yaw가 가장 작은 것, 없으면 0.0)도 낸다.
    spec에 lone_chevron이 있을 때만 enemy_chevron(bool)·enemy_chevron_x·_y(0..1, 없으면 -1.0)·_w·_h(int 프레임 px, 없으면 0)·_ring(고리 빨강 비율)·
    _yaw·_pitch(조준점 = 갈매기표 중심 + aim_dy_px 아래, 도, 없으면 0.0)도 낸다. 대상은 조준점이 화면 중심에 가장 가까운 것.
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
            yaws = [_angles(c, w_img, h_img, params)[0] for c in cover]
            out['enemy_cover'] = bool(yaws)
            out['enemy_cover_yaw'] = float(min(yaws, key=abs)) if yaws else 0.0
        if params.lone_chevron is not None:
            best = None
            dy = params.lone_chevron.aim_dy_px * (w_img / params.ref_width)
            f = (w_img / 2.0) / math.tan(math.radians(params.hfov_deg) / 2.0)
            for c in lone:                              # 겨눌 점은 갈매기표 aim_dy_px 아래(해골의 aim_dy는 쓰지 않는다)
                yaw = math.degrees(math.atan((c.cx - w_img / 2.0) / f))
                pitch = math.degrees(math.atan((c.cy + dy - h_img / 2.0) / f))
                key = yaw * yaw + pitch * pitch
                if best is None or key < best[0]:
                    best = (key, c, yaw, pitch)
            out['enemy_chevron'] = best is not None
            c = best[1] if best else None
            out['enemy_chevron_x'] = float(c.cx / w_img) if c else -1.0
            out['enemy_chevron_y'] = float(c.cy / h_img) if c else -1.0
            out['enemy_chevron_w'] = int(c.w) if c else 0
            out['enemy_chevron_h'] = int(c.h) if c else 0
            out['enemy_chevron_ring'] = float(round(c.ring, 3)) if c else 0.0
            out['enemy_chevron_yaw'] = float(best[2]) if best else 0.0
            out['enemy_chevron_pitch'] = float(best[3]) if best else 0.0
        return out

    return signals
