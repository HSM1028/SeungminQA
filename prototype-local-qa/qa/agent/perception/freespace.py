"""값싼 화면 단서. 프레임 한 장에서 10 Hz로 계산하는 가벼운 신호들(47 문서 §9). numpy, Pillow, cv2만 쓴다.

이미지는 (H, W, 3) uint8 RGB 배열이다. 영역(roi)은 (x0, y0, x1, y1) 비율 좌표다.
합쳐 3 ms 안이 목표라 큰 프레임은 간격을 두고 뽑아(간격 표본) 쓴다.

- near_wall: 정면이 벽에 가까운 정도. 64x36 썸네일의 평균 기울기를 뒤집어 0..1로 만든다.
- prompt_present: 안내 상자(어두운 반투명 바탕 위 밝은 글자)가 떠 있는가. 글자는 읽지 않는다.
- door_blob: 카드의 색 범위에 드는, 세로로 길게 뻗은 가장 큰 덩어리의 방위와 폭.
- landmark_blobs: 카드의 색 범위로 표지(출구 바닥 판, 단말기 화면 등)를 찾아 방위·크기를 낸다.
- make_signals: 게임 카드로 위 단서들을 묶어 프레임 -> 신호 dict 함수를 만든다.

시험: python -m unittest agent.tests.test_freespace
벤치: python -m agent.perception.freespace <프레임 폴더> [장수]
"""
from __future__ import annotations

import math
from typing import Callable, Optional, Sequence

import cv2
import numpy as np

Roi = Sequence[float]

# --------------------------------------------------------------- 벽 근접

GRID = (64, 36)
"""near_wall 썸네일 크기 (너비, 높이). nearwall.py 진단에서 AUROC 0.91~0.92가 나온 크기다."""

EDGE_NEAR = 0.002
"""평균 기울기가 이 값 이하면 near_wall = 1. 녹화 s0~s4에서 정면 1 m 안(벽 앞)의 중앙값은 0.0012였다."""

EDGE_FAR = 0.014
"""평균 기울기가 이 값 이상이면 near_wall = 0. 사이는 선형이다. 정면 4~8 m일 때의 중앙값은 0.0133이었다."""

# --------------------------------------------------------------- 안내 상자

PROMPT_INNER = (0.10, 0.20, 0.90, 0.80)
"""안내 영역 안에서 상자 안쪽만 보는 비율 구간 (x0, y0, x1, y1). 상자 테두리와 바깥 배경을 피한다."""

PROMPT_TEXT_LUMA = 0.72
"""글자 픽셀의 밝기 하한. 어두운 반투명 바탕은 밝은 바닥 위에서도 0.45를 넘지 않았다."""

PROMPT_TEXT_FRAC = (0.015, 0.10)
"""안쪽 영역에서 글자 픽셀이 차지하는 비율 범위. 실제 상자는 약 0.04~0.065."""

PROMPT_TEXT_ROWS = (0.15, 0.45)
"""글자 픽셀이 걸친 줄 수의 영역 높이 대비 범위. 실제 상자는 약 0.30. 경계선 한 줄을 글자로 보지 않게 한다."""

PROMPT_MAX_FILL = 0.45
"""글자가 아닌 픽셀(바탕)의 중앙 밝기 상한. 실제 상자는 밝은 바닥·상자 위에서도 0.33을 넘지 않았다."""

PROMPT_MAX_SPREAD = 0.25
"""바탕의 하위 10%~상위 90% 밝기 폭 상한. 반투명 바탕은 평평하다."""

PROMPT_MIN_FLIPS = 6.0
"""글자가 있는 줄마다 밝음<->어두움이 바뀐 횟수의 평균 하한. 실제 상자는 12 이상, 바닥의 흐린 경계는 4 안팎이다."""

# --------------------------------------------------------------- 문 덩어리

DOOR_MIN_HEIGHT = 0.3
"""문 덩어리가 화면 높이에서 차지해야 하는 최소 비율. 문은 높이 3 m라 6 m 앞에서도 약 0.37이다."""

_DOOR_TARGET_W = 160


def _sub(image: np.ndarray, target_w: int) -> np.ndarray:
    """간격을 두고 뽑은 연속 배열. 너비가 대략 target_w 칸이 되게 한다."""
    a = np.asarray(image)
    s = max(1, a.shape[1] // target_w)
    return np.ascontiguousarray(a[::s, ::s, :3])


def _cells(rect: Roi, w: int, h: int) -> tuple[int, int, int, int]:
    """비율 영역이 겹치는 칸 범위 (x0, y0, x1, y1). 끝은 포함하지 않고, 화면 안으로 자르며 비어도 한 칸은 준다."""
    x0, y0, x1, y1 = (min(1.0, max(0.0, float(v))) for v in rect)
    px0 = min(int(math.floor(x0 * w)), w - 1)
    py0 = min(int(math.floor(y0 * h)), h - 1)
    px1 = min(w, max(int(math.ceil(x1 * w)), px0 + 1))
    py1 = min(h, max(int(math.ceil(y1 * h)), py0 + 1))
    return px0, py0, px1, py1


def near_wall(image: np.ndarray, rois: Optional[Sequence[Roi]] = None) -> float:
    """정면이 벽에 가까운 정도 0..1. 1이 바로 앞이다.

    벽 앞 화면은 무늬가 사라져 64x36 회색 썸네일의 평균 기울기가 작아진다. 기울기를 EDGE_NEAR..EDGE_FAR에서
    선형으로 뒤집는다. 단조이므로 문턱은 게임 카드가 정한다.
    rois(글자 영역)와 화면 한가운데(조준점) 칸은 기울기를 셀 때 뺀다.
    """
    gray = cv2.cvtColor(_sub(image, GRID[0] * 4), cv2.COLOR_RGB2GRAY)
    t = cv2.resize(gray, GRID, interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    gw, gh = GRID
    hud = np.zeros((gh, gw), dtype=bool)
    hud[gh // 2 - 1:gh // 2 + 1, gw // 2 - 1:gw // 2 + 1] = True
    for r in rois or ():
        x0, y0, x1, y1 = _cells(r, gw, gh)
        hud[y0:y1, x0:x1] = True
    ok_y = ~(hud[1:] | hud[:-1])
    ok_x = ~(hud[:, 1:] | hud[:, :-1])
    gy = np.abs(t[1:] - t[:-1])[ok_y]
    gx = np.abs(t[:, 1:] - t[:, :-1])[ok_x]
    n = gy.size + gx.size
    if n == 0:
        return 0.0
    edge = float(gy.sum() + gx.sum()) / n
    return float(np.clip(1.0 - (edge - EDGE_NEAR) / (EDGE_FAR - EDGE_NEAR), 0.0, 1.0))


# --------------------------------------------------------------- 안내 상자


def prompt_present(image: np.ndarray, roi: Roi) -> bool:
    """roi에 안내 상자가 떠 있으면 참. 글자는 읽지 않는다.

    상자는 어두운 반투명 바탕 위에 밝은 글자가 있다. 상자 안쪽에서 (1) 밝은 픽셀이 조금 있고, (2) 그 픽셀이
    몇 줄에 걸쳐 획처럼 자주 바뀌며, (3) 나머지 바탕이 어둡고 평평하면 참이다. 밝은 단색 바닥은 밝은 픽셀이 너무
    많고, 어두운 단색은 글자가 없으며, 바닥의 밝고 어두운 경계는 줄마다 한두 번만 바뀐다.
    roi는 상자를 둘러싼 영역이어야 한다(아레나는 1280x720에서 상자 220x40 px가 영역 256x54 px 안에 든다).
    """
    a = np.asarray(image)
    h_img, w_img = a.shape[0], a.shape[1]
    px0, py0, px1, py1 = _cells(roi, w_img, h_img)
    crop = a[py0:py1, px0:px1, :3]
    if crop.shape[0] < 8 or crop.shape[1] < 16:
        return False
    luma = cv2.cvtColor(np.ascontiguousarray(crop), cv2.COLOR_RGB2GRAY)
    h, w = luma.shape
    ix0, iy0, ix1, iy1 = PROMPT_INNER
    inner = luma[int(iy0 * h):int(iy1 * h), int(ix0 * w):int(ix1 * w)]
    if inner.size == 0:
        return False
    text = inner > int(PROMPT_TEXT_LUMA * 255)
    frac = float(text.mean())
    if not PROMPT_TEXT_FRAC[0] < frac < PROMPT_TEXT_FRAC[1]:
        return False
    row_hit = text.any(axis=1)
    rows = int(row_hit.sum())
    if not PROMPT_TEXT_ROWS[0] * h <= rows <= PROMPT_TEXT_ROWS[1] * h:
        return False
    flips = int(np.count_nonzero(text[:, 1:] != text[:, :-1]))
    if flips / rows < PROMPT_MIN_FLIPS:
        return False
    back = inner[~text].astype(np.float32) / 255.0
    if back.size < 10:
        return False
    lo, med, hi = np.percentile(back, [10, 50, 90])
    return bool(med <= PROMPT_MAX_FILL and hi - lo <= PROMPT_MAX_SPREAD)


# --------------------------------------------------------------- 문 덩어리


def _fill_hud(mask: np.ndarray, rois: Sequence[Roi]) -> None:
    """글자 영역을 비운 뒤, 영역 위아래가 모두 문 색인 열은 채운다. 영역에 가린 문이 둘로 갈라지지 않게 한다."""
    h, w = mask.shape
    for r in rois:
        x0, y0, x1, y1 = _cells(r, w, h)
        top = np.ones(x1 - x0, dtype=bool) if y0 == 0 else mask[y0 - 1, x0:x1] > 0
        bottom = np.ones(x1 - x0, dtype=bool) if y1 >= h else mask[y1, x0:x1] > 0
        mask[y0:y1, x0:x1] = 0
        mask[y0:y1, x0:x1][:, top & bottom] = 255


def door_blob(image: np.ndarray, hsv_lo: Sequence[float], hsv_hi: Sequence[float], min_width: float,
              rois: Optional[Sequence[Roi]] = None, hfov_deg: float = 107.5,
              min_height: float = DOOR_MIN_HEIGHT) -> tuple[bool, float, float]:
    """색 범위에 드는 가장 큰 문 덩어리를 찾아 (보임, 방위 도, 폭 0..1)을 돌려준다. 못 찾으면 (False, 0.0, 0.0).

    hsv_lo, hsv_hi는 OpenCV 단위(H 0..179, S·V 0..255)다. 문은 높이 3 m라 위로 길게 뻗고 1 m 상자는 낮다.
    시점의 위아래 각도를 모르므로 덩어리의 세로가 화면 높이의 min_height 이상이고 가로가 min_width 이상인
    것만 문으로 본다. 방위는 덩어리 무게 중심의 화면 좌표 u(-1..1)를 atan(u·tan(hfov/2))로 바꾼다
    (정면 0, 왼쪽 음수). rois(글자 영역)가 덩어리를 가려도 위아래가 이어지면 이어서 본다.
    """
    sub = _sub(image, _DOOR_TARGET_W)
    h, w = sub.shape[:2]
    mask = cv2.inRange(cv2.cvtColor(sub, cv2.COLOR_RGB2HSV),
                       np.asarray(hsv_lo, dtype=np.uint8), np.asarray(hsv_hi, dtype=np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))  # 조준점 같은 가는 구멍
    if rois:
        _fill_hud(mask, rois)
    n, _, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    best = -1
    best_area = 0
    for k in range(1, n):
        bw, bh, area = int(stats[k, cv2.CC_STAT_WIDTH]), int(stats[k, cv2.CC_STAT_HEIGHT]), int(stats[k, cv2.CC_STAT_AREA])
        if bh >= min_height * h and bw >= min_width * w and area > best_area:
            best, best_area = k, area
    if best < 0:
        return False, 0.0, 0.0
    u = 2.0 * (float(cents[best][0]) + 0.5) / w - 1.0
    bearing = math.degrees(math.atan(u * math.tan(math.radians(hfov_deg) / 2.0)))
    return True, float(bearing), float(stats[best, cv2.CC_STAT_WIDTH]) / w


# --------------------------------------------------------------- 표지 덩어리

LANDMARK_TARGET_W = 320
"""표지를 찾을 때 줄이는 가로 폭. 문 단서의 160보다 크게 둔 까닭은 먼 바닥 판이 화면에서 몇 화소 높이라서다."""


def landmark_blobs(image: np.ndarray, specs: dict, rois: Optional[Sequence[Roi]] = None) -> dict:
    """종류마다 색 범위에 드는 가장 큰 덩어리를 찾아 {종류: {u, v, area, width}}로 돌려준다. 못 찾은 종류는 뺀다.

    specs는 {종류: {'hsv_lo', 'hsv_hi', 'min_area'}}이고 색은 OpenCV 단위(H 0..179, S·V 0..255)다. 다른 키는 무시한다.
    HSV 변환은 한 번만 한다. rois(글자 영역) 안의 화소는 세지 않는다(이어 붙이지 않고 비운다).
    덩어리 넓이가 줄인 화면 넓이의 min_area배 이상이면 낸다. u, v는 무게 중심의 화면 좌표(-1..1, 오른쪽·아래가 +),
    area는 넓이 / 화면 넓이, width는 경계 상자 가로 / 화면 가로다.
    """
    if not specs:
        return {}
    sub = _sub(image, LANDMARK_TARGET_W)
    h, w = sub.shape[:2]
    hsv = cv2.cvtColor(sub, cv2.COLOR_RGB2HSV)
    out: dict = {}
    for kind, spec in specs.items():
        mask = cv2.inRange(hsv, np.asarray(spec['hsv_lo'], dtype=np.uint8), np.asarray(spec['hsv_hi'], dtype=np.uint8))
        for r in rois or ():
            x0, y0, x1, y1 = _cells(r, w, h)
            mask[y0:y1, x0:x1] = 0
        n, _, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if n < 2:
            continue
        k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        area = float(stats[k, cv2.CC_STAT_AREA]) / (w * h)
        if area < float(spec.get('min_area', 0.0)):
            continue
        out[kind] = {
            'u': 2.0 * (float(cents[k][0]) + 0.5) / w - 1.0,
            'v': 2.0 * (float(cents[k][1]) + 0.5) / h - 1.0,
            'area': area,
            'width': float(stats[k, cv2.CC_STAT_WIDTH]) / w,
        }
    return out


# --------------------------------------------------------------- 카드로 묶기

DEFAULT_HFOV_DEG = 107.5


def make_signals(card_data: dict) -> Callable[[np.ndarray], dict]:
    """게임 카드 dict로 프레임 -> 신호 dict 함수를 만든다. FastPerception의 extra_signals에 그대로 넣는다.

    쓰는 카드 키: screen.text_rois(글자 영역들. 모두 가린다. 'prompt'가 안내 상자 영역), map.camera.hfov_deg
    (없으면 107.5), perception.door(hsv_lo, hsv_hi, min_width, 선택 min_height). 'prompt'가 없으면 prompt_on은
    늘 거짓이고, perception.door가 없으면 door_seen·door_bearing·door_width는 (False, 0.0, 0.0)이다.
    perception.landmarks({종류: {hsv_lo, hsv_hi, min_area}}, 비어 있지 않을 때)가 있으면 landmarks 키를 늘 넣는다.
    반환 키: near_wall(float), prompt_on(bool), door_seen(bool), door_bearing(float 도), door_width(float),
    (선택) landmarks(dict, landmark_blobs의 결과. 못 찾으면 빈 dict).
    """
    card = card_data or {}
    text_rois = ((card.get('screen') or {}).get('text_rois')) or {}
    rois = [tuple(float(v) for v in r) for r in text_rois.values()]
    prompt_roi = text_rois.get('prompt')
    prompt_roi = tuple(float(v) for v in prompt_roi) if prompt_roi else None
    hfov = float(((card.get('map') or {}).get('camera') or {}).get('hfov_deg', DEFAULT_HFOV_DEG))
    door = (card.get('perception') or {}).get('door')
    door_args = None
    if door and door.get('hsv_lo') is not None and door.get('hsv_hi') is not None:
        door_args = (list(door['hsv_lo']), list(door['hsv_hi']), float(door.get('min_width', 0.04)),
                     float(door.get('min_height', DOOR_MIN_HEIGHT)))
    landmarks = (card.get('perception') or {}).get('landmarks') or None

    def signals(image: np.ndarray) -> dict:
        seen, bearing, width = False, 0.0, 0.0
        if door_args is not None:
            lo, hi, min_w, min_h = door_args
            seen, bearing, width = door_blob(image, lo, hi, min_w, rois, hfov, min_h)
        out = {
            'near_wall': near_wall(image, rois),
            'prompt_on': bool(prompt_present(image, prompt_roi)) if prompt_roi is not None else False,
            'door_seen': bool(seen),
            'door_bearing': float(bearing),
            'door_width': float(width),
        }
        if landmarks:
            out['landmarks'] = landmark_blobs(image, landmarks, rois)
        return out

    return signals


# --------------------------------------------------------------- 벤치


def _bench(folder: str, count: int, card_path: Optional[str]) -> None:
    import json
    import os
    import time

    from PIL import Image

    if card_path is None:
        card_path = os.path.join(os.path.dirname(__file__), '..', '..', 'games', 'arena', 'gamecard.json')
    with open(card_path, encoding='utf-8') as f:
        card = json.load(f)
    card.setdefault('perception', {}).setdefault(
        'door', {'hsv_lo': [5, 45, 30], 'hsv_hi': [16, 90, 125], 'min_width': 0.04})
    rois = list(card['screen']['text_rois'].values())
    prompt = card['screen']['text_rois']['prompt']
    d = card['perception']['door']
    names = sorted(n for n in os.listdir(folder) if n.lower().endswith(('.jpg', '.jpeg', '.png')))
    step = max(1, len(names) // count)
    images = [np.asarray(Image.open(os.path.join(folder, n)).convert('RGB')) for n in names[::step][:count]]
    fns = {
        'near_wall': lambda im: near_wall(im, rois),
        'prompt_present': lambda im: prompt_present(im, prompt),
        'door_blob': lambda im: door_blob(im, d['hsv_lo'], d['hsv_hi'], d['min_width'], rois),
        'make_signals': make_signals(card),
    }
    total = 0.0
    for name, fn in fns.items():
        ts = []
        for im in images:
            t0 = time.perf_counter()
            fn(im)
            ts.append((time.perf_counter() - t0) * 1000.0)
        p50, p95 = np.percentile(ts, [50, 95])
        if name != 'make_signals':
            total += p50
        print(f'{name:15s} p50 {p50:6.3f} ms  p95 {p95:6.3f} ms  (n={len(ts)})')
    print(f'세 함수 p50 합 {total:.3f} ms (목표 3 ms 이내)')


if __name__ == '__main__':
    import sys

    if len(sys.argv) < 2:
        print('사용법: python -m agent.perception.freespace <프레임 폴더> [장수] [카드.json]')
        raise SystemExit(2)
    _bench(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 300,
           sys.argv[3] if len(sys.argv) > 3 else None)
