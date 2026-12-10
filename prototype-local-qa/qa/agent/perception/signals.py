"""빠른 지각의 순수 신호 함수. numpy, OpenCV, Pillow를 쓴다.

이미지는 (H, W, 3) uint8 RGB 배열이다. 썸네일은 회색조 float32 0..1 이다.
"""
from __future__ import annotations

from typing import Optional, Sequence

import cv2
import numpy as np
from PIL import Image

_BOX = Image.Resampling.BOX
_LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)

FLOW_MAX_SHIFT = (4, 3)
"""flow_bias가 썸네일을 미는 최대 칸 수 (가로, 세로)."""

SELF_MOTION_SIZE = (64, 36)
"""self_motion용 썸네일 크기 (너비, 높이). 기본 썸네일(32x18, 576칸)은 미니맵·HUD 사각형을 빼면 남는 칸이 거칠다.
64x36은 2304칸으로 1280x720에서 한 칸이 20 px다. 비용은 프레임당 박스 축소 한 번 더다."""


def _resize(image: np.ndarray, size: tuple[int, int]) -> Image.Image:
    """박스 평균으로 size=(너비, 높이)로 줄인다."""
    arr = np.ascontiguousarray(image, dtype=np.uint8)
    return Image.fromarray(arr).resize(size, _BOX)


def _luma_sub(image: np.ndarray, target: int = 160) -> np.ndarray:
    """간격을 두고 뽑은 회색조(0..1). 긴 변이 대략 target 칸이 되게 한다. 큰 프레임에서도 가볍다."""
    a = np.asarray(image)
    s = max(1, max(a.shape[0], a.shape[1]) // target)
    sub = a[::s, ::s]
    if sub.ndim == 3:
        sub = sub[..., :3].astype(np.float32) @ _LUMA
    return sub.astype(np.float32) / 255.0


def mean_luma(image: np.ndarray) -> float:
    """이미지 전체의 평균 밝기 0..1. 규칙 분류기의 roi 판정에 쓴다."""
    return float(_luma_sub(image).mean())


def _resize_gray_u8(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Fast box-area grayscale downscale to size=(w, h) uint8 (v5.31 L1)."""
    arr = np.asarray(image, dtype=np.uint8)
    w, h = int(size[0]), int(size[1])
    if arr.size == 0 or arr.shape[0] == 0 or arr.shape[1] == 0:
        return np.zeros((h, w), dtype=np.uint8)
    if arr.ndim == 3:
        ch = arr.shape[2]
        if ch == 1:
            return cv2.resize(arr[..., 0], (w, h), interpolation=cv2.INTER_AREA)
        if ch == 2:
            return cv2.resize(arr[..., 0], (w, h), interpolation=cv2.INTER_AREA)
        arr = arr[..., :3]
        if arr.shape[0] > h * 2 or arr.shape[1] > w * 2:
            small = cv2.resize(arr, (w, h), interpolation=cv2.INTER_AREA)
            return cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        return cv2.resize(gray, (w, h), interpolation=cv2.INTER_AREA)
    return cv2.resize(arr, (w, h), interpolation=cv2.INTER_AREA)


def thumbnail(image: np.ndarray, size: tuple[int, int] = (32, 18)) -> np.ndarray:
    """size=(너비, 높이)의 회색조 썸네일. float32, 0..1, 모양 (높이, 너비)."""
    gray = _resize_gray_u8(image, size)
    return gray.astype(np.float32) * np.float32(1.0 / 255.0)


def motion(prev_thumb: Optional[np.ndarray], thumb: np.ndarray) -> float:
    """두 썸네일의 평균 절대 차이(0..1). prev가 None이면 0."""
    if prev_thumb is None:
        return 0.0
    return float(np.clip(np.abs(thumb - prev_thumb).mean(), 0.0, 1.0))


def _cells(rect: Sequence[float], shape: tuple[int, int]) -> tuple[slice, slice]:
    """비율 사각형이 조금이라도 겹치는 칸의 (행, 열) 구간. 칸 경계에 걸친 부동소수 오차는 1e-9로 눌러 한 칸이 새지 않게 한다."""
    h, w = shape
    x0, y0, x1, y1 = (min(1.0, max(0.0, float(v))) for v in rect)
    cx0 = min(int(np.floor(x0 * w + 1e-9)), w - 1)
    cy0 = min(int(np.floor(y0 * h + 1e-9)), h - 1)
    cx1 = min(w, max(int(np.ceil(x1 * w - 1e-9)), cx0 + 1))
    cy1 = min(h, max(int(np.ceil(y1 * h - 1e-9)), cy0 + 1))
    return slice(cy0, cy1), slice(cx0, cx1)


def cell_mask(shape: tuple[int, int], include: Sequence[float], exclude: Sequence[Sequence[float]] = ()) -> np.ndarray:
    """썸네일 shape=(높이, 너비)의 칸 마스크(bool). include와 겹치는 칸에서 exclude와 겹치는 칸을 뺀 것이 참이다.
    뺄 영역은 조금이라도 겹치면 뺀다(HUD 가장자리가 움직임으로 새지 않게)."""
    mask = np.zeros(shape, dtype=bool)
    mask[_cells(include, shape)] = True
    for rect in exclude:
        mask[_cells(rect, shape)] = False
    return mask


def masked_motion(prev_thumb: Optional[np.ndarray], thumb: np.ndarray, mask: np.ndarray,
                  stat: str = 'mean') -> Optional[float]:
    """마스크가 참인 칸의 칸별 절대 차이의 mean 또는 median(0..1). 남는 칸이 없으면 None, prev가 None이면 0."""
    if stat not in ('mean', 'median'):
        raise ValueError(f'stat은 mean 또는 median이어야 한다: {stat!r}')
    if not mask.any():
        return None
    if prev_thumb is None:
        return 0.0
    diff = np.abs(thumb - prev_thumb)[mask]
    value = diff.mean() if stat == 'mean' else np.median(diff)
    return float(np.clip(value, 0.0, 1.0))


def darkness(thumb: np.ndarray) -> float:
    """0..1. 1이 완전히 검음."""
    return float(np.clip(1.0 - thumb.mean(), 0.0, 1.0))


def letterbox(image: np.ndarray, band: float = 0.08, dark: float = 0.06) -> bool:
    """위아래 띠(높이 비율 band)가 거의 검고(평균 < dark) 가운데는 dark의 2배보다 밝으면 참."""
    g = _luma_sub(image)
    bh = max(1, int(g.shape[0] * band))
    if g.shape[0] < 2 * bh + 1:
        return False
    top = g[:bh].mean()
    bottom = g[-bh:].mean()
    center = g[bh:-bh].mean()
    return bool(top < dark and bottom < dark and center > 2.0 * dark)


def roi(image: np.ndarray, rect: Sequence[float]) -> np.ndarray:
    """비율 좌표 (x0, y0, x1, y1)로 자른 뷰. 범위를 벗어나면 잘라 맞추고, 비어도 최소 1픽셀을 준다."""
    h, w = image.shape[0], image.shape[1]
    x0, y0, x1, y1 = (min(1.0, max(0.0, float(v))) for v in rect)
    px0 = min(int(np.floor(x0 * w)), w - 1)
    py0 = min(int(np.floor(y0 * h)), h - 1)
    px1 = min(w, max(int(np.ceil(x1 * w)), px0 + 1))
    py1 = min(h, max(int(np.ceil(y1 * h)), py0 + 1))
    return image[py0:py1, px0:px1]


def place_fingerprint_from_gray(gray_u8: np.ndarray, hash_size: int = 8) -> str:
    """평균 해시(aHash)를 이미 축소된 회색조 uint8 배열에서 계산한다(v5.31 L1)."""
    small = gray_u8 if gray_u8.shape == (hash_size, hash_size) else cv2.resize(
        gray_u8, (hash_size, hash_size), interpolation=cv2.INTER_AREA
    )
    v = np.asarray(small, dtype=np.int64).ravel()
    bits = v * v.size > v.sum()  # 평균보다 밝으면 1. 정수 비교라 균일 이미지가 흔들리지 않는다
    value = 0
    for b in bits:
        value = (value << 1) | int(b)
    return format(value, f'0{(v.size + 3) // 4}x')


def place_fingerprint(image: np.ndarray, hash_size: int = 8) -> str:
    """평균 해시(aHash)를 16진 문자열로. hash_size의 제곱 비트. 거친 지문이다."""
    return place_fingerprint_from_gray(_resize_gray_u8(image, (hash_size, hash_size)), hash_size)


def fingerprint_distance(a: str, b: str) -> int:
    """두 지문의 해밍 거리."""
    if len(a) != len(b):
        raise ValueError('지문 길이가 다르다')
    return (int(a, 16) ^ int(b, 16)).bit_count()


def _shift_error(prev: np.ndarray, cur: np.ndarray, dx: int, dy: int) -> float:
    """cur[y, x] ~ prev[y-dy, x-dx] 라고 보고 겹친 부분의 평균 절대 차이를 낸다."""
    h, w = cur.shape
    if abs(dx) >= w or abs(dy) >= h:
        return float('inf')
    c = cur[max(0, dy):h + min(0, dy), max(0, dx):w + min(0, dx)]
    p = prev[max(0, -dy):h - max(0, dy), max(0, -dx):w - max(0, dx)]
    return float(np.abs(c - p).mean())


def flow_bias(prev_thumb: Optional[np.ndarray], thumb: np.ndarray) -> tuple[float, float]:
    """화면 내용이 흐른 방향의 거친 추정 (x, y), -1..1. x>0 오른쪽, y>0 아래로 흐름.

    썸네일을 한 칸씩 밀어 가장 잘 맞는 이동을 찾는다. 움직임이 없거나 뚜렷한 이득이 없으면 (0, 0).
    """
    if prev_thumb is None:
        return 0.0, 0.0
    mx, my = FLOW_MAX_SHIFT
    base = _shift_error(prev_thumb, thumb, 0, 0)
    shifts = sorted(((dx, dy) for dx in range(-mx, mx + 1) for dy in range(-my, my + 1)),
                    key=lambda s: abs(s[0]) + abs(s[1]))
    best, best_err = (0, 0), base
    for dx, dy in shifts:
        err = _shift_error(prev_thumb, thumb, dx, dy)
        if err < best_err:
            best, best_err = (dx, dy), err
    if base - best_err < 0.002 or best_err > 0.85 * base:
        return 0.0, 0.0
    return best[0] / mx, best[1] / my
