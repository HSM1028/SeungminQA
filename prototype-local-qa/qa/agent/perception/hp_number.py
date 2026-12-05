"""체력 숫자(예: 사이버펑크 왼쪽 위 체력 막대 오른쪽의 '200', '78')를 숫자 템플릿으로 읽는 빠른 지각 신호.

게임 카드의 perception.hp_number {rect, template, ref_width, level, match_min, max_hp, tol, stale_reads}가 값을 주고, 이 모듈은
값을 인자로만 받는다. make_signals(spec, base_dir)가 프레임 -> {'hp_read': 이번 읽기(int|None), 'hp': 확정값(int|None),
'hp_frac': 확정값 / max_hp(float|None)} 함수를 만든다(상태를 가진다: 확정 규칙).

왜 OCR이 아닌가: Tesseract(psm 6·7·8·13, 숫자 화이트리스트)는 두 자리 숫자에서 한 자리를 자주 버렸다(32차 20261205-103036
1386~1401초 31장 가운데 '79'→'9', '31'→'3', '80'→''). 글꼴이 고정이라 숫자 모양 템플릿 10개로 읽는다. 1 ms 안이라 빠른 지각(10 Hz)에
둔다.

읽기(read_number):
- rect(비율 사각형)를 자르고 ref_width 폭 기준 크기로 맞춘다.
- 빨간 글자를 R - G/2로 밝힌 뒤 5%·99.5% 백분위 사이 level 지점을 문턱으로 이진화한다. 둘의 차이가 min_contrast보다 작으면
  글자가 없다고 본다. 32·33차 체력 막대가 숨은 프레임은 모두 이 단계나 아래 걸러짐에서 None이 됐다.
- 연결 요소 가운데 영역 가장자리에 닿거나 높이가 영역의 35% 아래인 것을 지운다. 지우는 것은 막대 끝 삼각형, 피격 화면의
  가로 줄무늬 같은 것들이다.
- 남은 글자 줄을 템플릿 높이로 맞추고, 빈 열로 갈라진 덩어리마다 '1'(5 px)과 넓은 숫자(9 px, 숫자마다 ±1 px)로 나누는
  방법을 모두 보아 템플릿 점수(1 - 평균 절대차) 평균이 가장 큰 나눔을 고른다. 글리치 번짐으로 숫자끼리 붙어도 읽게 하려는
  것이다(32차 '200'은 '20'이 한 덩어리였다).
- 가장 낮은 숫자 점수가 match_min 아래면 None이다.
- 첫 글자 덩어리가 영역 왼쪽 끝에서 LEFT_MAX(13 px)보다 오른쪽에서 시작하면 None이다. 숫자는 왼쪽 정렬이라(카드 rect로는
  9~11 px에서 시작한다) 그보다 오른쪽에서 시작한 읽기는 밝은 배경에 앞자리가 묻혀 끝자리만 남은 것이다. 39차 20261205-165235
  283~300초 밝은 하늘 앞에서 실제 HP 172~200을 '4'·'0'(첫 글자 26~30 px)으로 두 번씩 읽어 4·0을 확정했고, 실게임 기록도
  확정 0·1·3·5·8이었다. 32~39차 저장 프레임의 읽기 3734개 가운데 3690개가 9~11 px에서 시작했고, 13 px 넘는 31개는 모두
  한 자리 읽기(16~48 px)였다. 9 px보다 왼쪽인 13개는 그대로 둔다.
- '0'으로 읽은 글자의 가운데(높이 40~60%, 가운데 3열)가 밝으면(밝힘값을 5%·99.5% 백분위 사이 0~1로 폈을 때 평균
  ZERO_CENTER_MAX 0.5 이상) None이다. 8의 가운데 가로획이 밝은 배경에서 흐려 문턱 아래로 빠지면 0과 같은 꼴이 되는데,
  획은 문턱 바로 아래로 남아 있고 진짜 0의 가운데는 비어 있다. 40차 20261205-181721 53.2·57.3·226.8초 밝은 하늘 앞
  화면 186·189·188을 106·109로 두 번씩 읽어 확정했고 두 번 회복 탭을 냈다(실게임 확정값은 그 앞 193·196·195여서 확정값과
  견주는 규칙으로는 막지 못한다). 33·35·39·40차 저장 프레임에서 '0'으로 읽은 글자 1053개 가운데 0.5 이상은 40차
  106·109·160(화면 168)과 39차 160(화면 168), 35차 21.1초 90(화면 98)(모두 0.60~0.73), 그리고 max_hp 밖 '700'(0.51)
  하나였다. 나머지는 모두 0.45 아래였고 그중 0.40~0.45를 눈으로 본 4개(160·0·90·105)는 진짜 0이었다.
- 밝은 바탕(R - G/2의 5% 백분위가 BRIGHT_LO 80 이상, 베이지·흰 바탕)에서는 밝힘식·문턱 BRIGHT_VOTES 여섯 가지로 따로 읽어
  BRIGHT_AGREE(2)개 이상이 같은 값일 때만 그 값을 낸다(가장 많은 값이 하나여야 하고, 한 자리 값은 BRIGHT_AGREE_ONE 3개). 흰색은 R - G/2가 약 120이라 분홍 글자
  (약 160)와 대비가 무너져 글자가 조각난다. 255 - G는 분홍 글자(G 약 90)를 바탕(G 약 190)과 또렷이 가르고(G는 거의 밝기라
  JPEG 색 흐림이 적다), sqrt((255 - G)·(R - G))는 G가 낮은 갈색 그림자를 빨강 정도로 거른다. 어느 하나만 쓰면 '81'을 '8',
  '36'을 '16'으로 읽는 틀림이 섞여(42차 확정 사건 88개 중 5~6개) 둘 이상 맞을 때만 받는다. 42차 20261205-184418 95~250초
  읽기 15 -> 228장(1356장 중), 확정 프레임 40 -> 781장, 확정 사건 47개를 눈으로 보아 틀림 0(옛 읽기 2개는 틀림: 36->16,
  21->7). 40차 239~252초 읽기 14 -> 73장(135장 중), 확정 프레임 47 -> 126장, 확정 사건 13개 틀림 0. 32~42차 저장 프레임
  재생에서 이 구간 밖 새 확정 사건도 눈으로 보아 틀림 0이었고, 33차 라벨 대조·하강 지연 중앙값·살아 있는 hp 0 확정 0은
  그대로였다.

확정(HpStabilizer, objective_dist와 같은 꼴):
- 형식에 맞는(0..max_hp) 읽기가 연달아 두 번, 서로 tol 안이면 뒤 값을 확정한다.
- 연달아 두 번 읽은 값이 서로 tol 밖이어도 둘 다 확정값보다 작고 10 이상이면 둘 중 큰 값을 확정한다(연속 하강). 35차
  20261205-114609 목숨1은 131 확정 뒤 98·12·13이 짝이 안 맞아 22.42초 회복 탭(hp 13)까지 1.2초 늦었다(21.20초 읽기 98).
  아래 자리 빠짐 꼴 읽기는 이 규칙에도 쓰지 않는다(34차 20261205-113256 121.17초 화면 200을 '20'으로 두 번 읽었다).
- 읽기 실패(None)는 짝을 끊지만 확정값은 둔다.
- 확정값보다 자리 수가 적고 그 숫자 안에 들어 있으면서 tol보다 크게 다른 읽기는 확정에 쓰지 않는다(자리가 빠진 꼴,
  marker_dist.dropped_digits와 같다). 33차 157초 밝은 하늘 앞 '112'를 '1'로 읽은 것이 이 꼴이다. 다만 두 자리 이상인 같은
  읽기가 DROP_READS(5)번 잇따르면 실제로 떨어진 값으로 받는다(150 -> 15). 한 자리는 받지 않는다.
- 확정하지 못한 프레임이 stale_reads번 이어지면 확정값을 지운다. 체력 막대가 숨거나 밝은 배경이 이어지면 hp가 None이 되고,
  쓰는 쪽은 옛 값을 쓰지 않는다.

실측(템플릿은 32차 프레임 47장에서 만들었다. 33차 20261205-110337 전투 4번에서 1초마다 뽑아 눈으로 읽은 40장으로 따로 쟀다,
level 0.6, match_min 0.75):
- 맞음 31장(77.5%), 틀림 2장, 못 읽음 7장. 못 읽은 것은 대부분 밝은 하늘·베이지 벽 앞의 숫자다.
- 틀린 2장은 '112'→'1'(자리 빠짐: 확정 규칙이 거른다)과 '65'→'55'다.
- 32차 학습 47장 자체는 맞음 37, 틀림 1, 못 읽음 9였다.

시험: python -m unittest agent.tests.test_hp_number
"""
from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

import cv2
import numpy as np
from PIL import Image

from agent.perception.signals import roi

NARROW = 5            # '1'의 너비(px, ref_width 기준)
WIDE = 9              # 그 밖의 숫자 너비
MAX_DIGITS = 4
MIN_HEIGHT = 0.35     # 글자로 볼 연결 요소의 최소 높이(영역 높이 비율)
DROP_READS = 5        # 자리가 빠진 꼴의 같은 읽기(두 자리 이상)가 이만큼 잇따르면 받는다
MIN_CONTRAST = 40     # 밝힌 값의 5%·99.5% 백분위 차이가 이보다 작으면 글자가 없다
BRIGHT_LO = 80        # 밝힘(R - G/2)의 5% 백분위가 이 값 이상이면 밝은 바탕이다(42차 베이지 구간 80~130, 어두운 바탕·하늘은 대부분 45 아래)
BRIGHT_VOTES = (('rg2', None), ('ng', 0.6), ('ngrg', 0.5), ('ngrg', 0.6), ('ngrg2', 0.5), ('ngrg2', 0.6))  # (밝힘식, 문턱), None은 인자 level
BRIGHT_AGREE = 2      # 밝은 바탕에서 같은 값을 낸 읽기가 이만큼 있어야 받는다
BRIGHT_AGREE_ONE = 3  # 한 자리 값은 이만큼(끝자리를 잃은 '12' -> '1', '86' -> '8'은 서로 닮은 두 식만 맞았다)
ZERO_CENTER_MAX = 0.5  # '0'으로 읽은 글자 가운데의 편 밝힘값(0~1) 평균이 이 값 이상이면 8의 가로획이 흐려진 읽기다
LEFT_MAX = 13         # 첫 글자가 영역 왼쪽 끝에서 이 px(ref_width 기준)보다 오른쪽에서 시작하면 앞자리를 잃은 읽기다(사이버펑크 카드 rect 왼쪽 0.192 기준 값. rect를 옮기면 다시 잰다)


def load_digits(path: Any, base_dir: Optional[Path] = None) -> np.ndarray:
    """숫자 템플릿 띠(0..9를 왼쪽부터 WIDE px씩, '1'은 왼쪽 NARROW px만 쓴다)를 (10, H, WIDE) float 0..1로 읽는다."""
    p = Path(path)
    if not p.is_absolute() and base_dir is not None:
        p = Path(base_dir) / p
    try:
        with Image.open(p) as im:
            gray = np.asarray(im.convert('L'), dtype=np.float32) / 255.0
    except (OSError, ValueError) as e:
        raise ValueError(f'hp_number: 숫자 템플릿을 읽을 수 없다 ({p}): {e}') from e
    if gray.shape[1] != 10 * WIDE:
        raise ValueError(f'hp_number: 숫자 템플릿 폭은 {10 * WIDE} px이어야 한다 ({p}: {gray.shape[1]})')
    return np.stack([gray[:, k * WIDE:(k + 1) * WIDE] for k in range(10)])


def crop_hp(image: np.ndarray, rect, ref_width: int) -> np.ndarray:
    """rect 안을 잘라 ref_width 폭 기준 크기로 맞춘 RGB 상자."""
    crop = np.ascontiguousarray(roi(image, rect), dtype=np.uint8)
    k = ref_width / image.shape[1]
    if abs(k - 1.0) > 1e-3 and crop.size:
        crop = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
    return crop


def digit_mask(crop: np.ndarray, level: float, height: int) -> Optional[np.ndarray]:
    """빨간 글자 줄을 (height, W) float 0/1로. 글자가 없으면 None."""
    bands = _digit_bands(crop, level, height)
    return bands[0] if bands is not None else None


def _feature(crop: np.ndarray, kind: str) -> np.ndarray:
    """글자를 밝히는 값(uint8). rg2: R - G/2, ng: 255 - G, ngrg: sqrt((255 - G)(R - G)), ngrg2: sqrt((255 - G)(R - G/2))."""
    r = crop[..., 0].astype(np.int16)
    g = crop[..., 1].astype(np.int16)
    rg2 = np.clip(r - g // 2, 0, 255)
    if kind == 'ng':
        return (255 - g).astype(np.uint8)
    if kind == 'ngrg':
        return np.sqrt((255 - g).astype(np.float32) * np.clip(r - g, 0, 255)).astype(np.uint8)
    if kind == 'ngrg2':
        return np.sqrt((255 - g).astype(np.float32) * rg2).astype(np.uint8)
    return rg2.astype(np.uint8)


def _digit_bands(crop: np.ndarray, level: float, height: int,
                 kind: str = 'rg2') -> Optional[tuple[np.ndarray, np.ndarray]]:
    """(digit_mask의 글자 줄, 같은 자리의 밝힘값을 5%·99.5% 백분위 사이 0~1로 편 줄). 글자가 없으면 None."""
    if crop.ndim != 3 or crop.shape[0] < 3 or crop.shape[1] < 3:
        return None
    v = _feature(crop, kind)
    lo, hi = np.percentile(v, 5), np.percentile(v, 99.5)
    if hi - lo < MIN_CONTRAST:
        return None
    fg = (v > lo + level * (hi - lo)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(fg, 8)
    keep = np.zeros_like(fg)
    for k in range(1, n):
        x, y, w, h, _ = st[k]
        if x > 0 and y > 0 and y + h < fg.shape[0] and x + w < fg.shape[1] and h >= fg.shape[0] * MIN_HEIGHT:
            keep[lab == k] = 1
    rows = np.where(keep.sum(1) > 0)[0]
    if not len(rows):
        return None
    band = keep[rows.min():rows.max() + 1].astype(np.float32)
    light = np.clip((v[rows.min():rows.max() + 1].astype(np.float32) - lo) / (hi - lo), 0, 1)
    if band.shape[0] != height:
        band = cv2.resize(band, (band.shape[1], height), interpolation=cv2.INTER_AREA)
        light = cv2.resize(light, (light.shape[1], height), interpolation=cv2.INTER_AREA)
    return band, light


def column_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """빈 열로 갈라진 [시작, 끝) 열 구간들(너비 3 px 아래는 버린다)."""
    cols = mask.sum(0) > 0
    out, x, w = [], 0, len(cols)
    while x < w:
        if cols[x]:
            s = x
            while x < w and cols[x]:
                x += 1
            if x - s >= 3:
                out.append((s, x))
        else:
            x += 1
    return out


def width_splits(width: int, max_digits: int = MAX_DIGITS) -> list[tuple[int, ...]]:
    """width px 덩어리를 숫자들로 나누는 방법. 원소 1은 '1'(NARROW), 0은 넓은 숫자(WIDE). 숫자마다 ±1 px을 허용한다."""
    out = []
    for n in range(1, max_digits + 1):
        for kinds in itertools.product((0, 1), repeat=n):
            if abs(sum(NARROW if k else WIDE for k in kinds) - width) <= n:
                out.append(kinds)
    return out


def _fit(sl: np.ndarray, w: int) -> np.ndarray:
    return sl if sl.shape[1] == w else cv2.resize(sl, (w, sl.shape[0]), interpolation=cv2.INTER_AREA)


def _edges(kinds: tuple[int, ...], width: int) -> list[int]:
    """나눔 kinds로 width px 덩어리를 자르는 열 경계들(글자 너비 비율대로)."""
    base = sum(NARROW if k else WIDE for k in kinds)
    edges, acc = [0], 0
    for k in kinds:
        acc += NARROW if k else WIDE
        edges.append(round(acc * width / base))
    return edges


def _zero_center_lit(light: np.ndarray, text: str, kinds: tuple[int, ...]) -> bool:
    """덩어리의 편 밝힘값 light에서 '0'으로 읽은 글자 가운데(높이 40~60%, 가운데 3열) 평균이 ZERO_CENTER_MAX 이상인 것이 있다."""
    edges = _edges(kinds, light.shape[1])
    for ch, a, b in zip(text, edges, edges[1:]):
        if ch == '0':
            g = _fit(light[:, a:b], WIDE)
            h = g.shape[0]
            if float(g[int(h * 0.4):int(h * 0.6) + 1, 3:6].mean()) >= ZERO_CENTER_MAX:
                return True
    return False


def _score_split(run: np.ndarray, kinds: tuple[int, ...], digits: np.ndarray) -> tuple[str, list[float]]:
    edges = _edges(kinds, run.shape[1])
    text, scores = '', []
    for k, a, b in zip(kinds, edges, edges[1:]):
        sl = run[:, a:b]
        if k:
            text += '1'
            scores.append(float(1 - np.abs(_fit(sl, NARROW) - digits[1][:, :NARROW]).mean()))
        else:
            sl = _fit(sl, WIDE)
            sc, d = max((float(1 - np.abs(sl - digits[d]).mean()), d) for d in range(10) if d != 1)
            text += str(d)
            scores.append(sc)
    return text, scores


def read_number(crop: np.ndarray, digits: np.ndarray, level: float, match_min: float) -> tuple[Optional[int], str, float]:
    """(값|None, 읽은 숫자 글자, 가장 낮은 숫자 점수). 글자가 없거나 점수가 match_min 아래거나 MAX_DIGITS를 넘거나
    첫 글자가 LEFT_MAX보다 오른쪽에서 시작하거나 가운데가 밝은 '0'(ZERO_CENTER_MAX)이 있으면 값은 None.
    밝은 바탕(BRIGHT_LO)이면 BRIGHT_VOTES로 따로 읽어 BRIGHT_AGREE개(한 자리는 BRIGHT_AGREE_ONE개) 이상 같은 값
    (가장 많은 값이 하나)일 때만 그 값."""
    if crop.ndim != 3 or crop.shape[0] < 3 or crop.shape[1] < 3:
        return None, '', 0.0
    if np.percentile(_feature(crop, 'rg2'), 5) < BRIGHT_LO:
        return _read(crop, digits, level, match_min, 'rg2')
    reads = [_read(crop, digits, level if lv is None else lv, match_min, kind) for kind, lv in BRIGHT_VOTES]
    vals = [r[0] for r in reads if r[0] is not None]
    if vals:
        counts = {v: vals.count(v) for v in set(vals)}
        top = max(counts.values())
        winners = [v for v, c in counts.items() if c == top]
        if len(winners) == 1 and top >= (BRIGHT_AGREE if winners[0] >= 10 else BRIGHT_AGREE_ONE):
            return next(r for r in reads if r[0] == winners[0])
    return (None,) + reads[0][1:]


def _read(crop: np.ndarray, digits: np.ndarray, level: float, match_min: float,
          kind: str) -> tuple[Optional[int], str, float]:
    """밝힘식 kind 하나로 읽는다(read_number 설명의 None 조건)."""
    bands = _digit_bands(crop, level, digits.shape[1], kind)
    if bands is None:
        return None, '', 0.0
    mask, light = bands
    runs = column_runs(mask)
    left = runs[0][0] if runs else 0
    text, worst, lit = '', 1.0, False
    for a, b in runs:
        run = mask[:, a:b]
        best = None
        for kinds in width_splits(b - a):
            t, sc = _score_split(run, kinds, digits)
            mean = float(np.mean(sc))
            if best is None or mean > best[0]:
                best = (mean, t, min(sc), kinds)
        if best is None:
            return None, text + '?', 0.0
        text += best[1]
        worst = min(worst, best[2])
        lit = lit or _zero_center_lit(light[:, a:b], best[1], best[3])
    if not text or worst < match_min or len(text) > MAX_DIGITS or left > LEFT_MAX or lit:
        return None, text, worst
    return int(text), text, worst


def _digits_inside(v: int, s: int) -> bool:
    """v가 s보다 자리 수가 적고 s의 숫자 안에 들어 있다(자리가 빠진 꼴, 예 200 -> 20, 131 -> 13)."""
    return len(str(v)) < len(str(s)) and str(v) in str(s)


class HpStabilizer:
    """읽기를 받아 확정값을 낸다(모듈 설명의 확정 규칙)."""

    def __init__(self, max_hp: int, tol: int, stale_reads: int) -> None:
        self.max_hp = max_hp
        self.tol = tol
        self.stale_reads = stale_reads
        self.stable: Optional[int] = None
        self._prev: Optional[int] = None
        self._misses = 0
        self._drop_v: Optional[int] = None
        self._drop_n = 0

    def _dropped(self, v: int) -> bool:
        s = self.stable
        if s is None or abs(v - s) <= self.tol:
            return False
        return _digits_inside(v, s)

    def feed(self, v: Optional[int]) -> Optional[int]:
        if v is not None and not 0 <= v <= self.max_hp:
            v = None
        if v is not None and self._dropped(v):
            # 자리가 빠진 꼴이라도 두 자리 이상이 DROP_READS번 잇따라 같으면 실제로 떨어진 값으로 받는다(150 -> 15)
            self._drop_n = self._drop_n + 1 if v == self._drop_v else 1
            self._drop_v = v
            if v >= 10 and self._drop_n >= DROP_READS:
                self.stable, self._prev, self._misses = v, v, 0
                self._drop_v, self._drop_n = None, 0
                return self.stable
            v = None
        else:
            self._drop_v, self._drop_n = None, 0
        if v is None:
            self._prev = None
            confirmed = False
        else:
            p, s = self._prev, self.stable
            confirmed = p is not None and abs(v - p) <= self.tol
            if confirmed:
                self.stable = v
            elif (p is not None and s is not None and min(p, v) >= 10 and max(p, v) < s
                  and not _digits_inside(min(p, v), max(p, v))):
                # 연속 하강: 짝이 안 맞아도 두 읽기가 모두 확정값보다 작으면 둘 중 큰 값으로 확정한다. 작은 읽기가 큰 읽기의
                # 자리 빠짐 꼴(150, 15)이면 받지 않는다: 150을 확정하면 뒤따르는 진짜 15가 자리 빠짐으로 걸려 늦어진다
                self.stable, confirmed = max(p, v), True
            self._prev = v
        self._misses = 0 if confirmed else self._misses + 1
        if self._misses >= self.stale_reads:
            self.stable = None
        return self.stable


def make_signals(spec: Mapping, base_dir: Optional[Path] = None) -> Callable[[np.ndarray], dict]:
    """카드 perception.hp_number spec(GameCard.hp_number())으로 프레임 -> 신호 dict 함수를 만든다(상태를 가진다)."""
    digits = load_digits(spec['template'], base_dir)
    rect = tuple(float(v) for v in spec['rect'])
    ref_width = int(spec['ref_width'])
    level = float(spec['level'])
    match_min = float(spec['match_min'])
    max_hp = int(spec['max_hp'])
    stab = HpStabilizer(max_hp, int(spec['tol']), int(spec['stale_reads']))

    def signals(image: np.ndarray) -> dict:
        value, _, _ = read_number(crop_hp(np.asarray(image), rect, ref_width), digits, level, match_min)
        hp = stab.feed(value)
        return {'hp_read': value, 'hp': hp, 'hp_frac': round(hp / max_hp, 4) if hp is not None else None}

    return signals
