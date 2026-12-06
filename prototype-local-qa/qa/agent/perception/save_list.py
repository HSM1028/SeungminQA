"""세이브 목록 화면 읽기(U3 세이브 불러오기의 지각). 카드를 읽지 않는다. 영역·임계는 모두 인자로 받는다.

모든 좌표·사각형은 프레임 대비 비율(0~1)이다. 사각형 [x0, y0, x1, y1], 점 [x, y].
프레임은 RGB np.ndarray(H, W, 3, uint8). 시각 값은 튜플 (year4, month, day, hour24, minute).
화면 표기 `M/D/YY, h:mm AM|PM`은 YY -> 2000+YY, 12시간제 -> 24시간제(12 AM -> 0, 12 PM -> 12)로 바꾼다.

글자 비교는 ocr.py의 normalize·fuzzy를 재사용한다. 이름은 fuzzy 없이 정확히 비교한다(ManualSave-21과 27은 편집 거리 1).
느린 지각 스레드에서만 부른다(OCR이 하위 프로세스다). BT 틱 안에서 부르지 않는다.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Mapping, Optional, Sequence

import cv2
import numpy as np

from agent.perception.ocr import Word, fuzzy, normalize

# 카드 save_load.time_regex의 초기값과 같다. CLI가 화면 표기를 받을 때만 쓴다.
DEFAULT_TIME_REGEX = r'(\d{1,2})/(\d{1,2})/(\d{2}),?\s+(\d{1,2}):(\d{2})\s*([AaPp][Mm])'
_CLI_ISO = re.compile(r'(\d{4})-(\d{1,2})-(\d{1,2})\s+(\d{1,2}):(\d{2})')
DEFAULT_MARGIN = 0.5      # 카드 save_load.highlight.margin의 초기값과 같다. 카드는 값을 필수로 두고 reader가 넘기니 이 기본값은 spec 없이 부르는 쪽(분석 도구)용이다


@dataclass(frozen=True)
class Row:
    """목록의 한 줄. when은 못 읽으면 None(time_conf 0.0). y는 프레임 대비 행 중심 비율."""
    name: str
    name_conf: float
    when: Optional[tuple]
    time_conf: float
    y: float


# ---------------------------------------------------------------- 자르기·색

def _rect_px(shape: Sequence[int], rect: Sequence[float]) -> tuple[int, int, int, int]:
    """비율 사각형을 그림 안 픽셀 (x0, y0, x1, y1)로. 그림 밖은 잘라 낸다. 비면 x1<=x0 또는 y1<=y0."""
    h, w = int(shape[0]), int(shape[1])
    x0 = min(max(int(round(rect[0] * w)), 0), w)
    y0 = min(max(int(round(rect[1] * h)), 0), h)
    x1 = min(max(int(round(rect[2] * w)), 0), w)
    y1 = min(max(int(round(rect[3] * h)), 0), h)
    return x0, y0, x1, y1


def crop(img: np.ndarray, rect: Sequence[float]) -> np.ndarray:
    """rect(비율)로 자른다. 사각형이 비거나 그림 밖이면 크기 0인 배열."""
    x0, y0, x1, y1 = _rect_px(img.shape, rect)
    if x1 <= x0 or y1 <= y0:
        return img[0:0, 0:0]
    return img[y0:y1, x0:x1]


def title_text(img: np.ndarray, rect: Sequence[float], ocr: Any) -> str:
    """rect를 잘라 ocr.read(...)로 읽은 글자. 영역이 비면 읽지 않고 ''."""
    part = crop(img, rect)
    if part.size == 0:
        return ''
    return str(ocr.read(part) or '')


def item_text(img: np.ndarray, point: Sequence[float], band: Sequence[float], ocr: Any) -> str:
    """point 중심, band=[가로폭 비, 세로높이 비]로 잘라 읽은 글자."""
    bw, bh = float(band[0]), float(band[1])
    x, y = float(point[0]), float(point[1])
    return title_text(img, [x - bw / 2, y - bh / 2, x + bw / 2, y + bh / 2], ocr)


def hsv_frac(img: np.ndarray, rect: Sequence[float], lo: Sequence[int], hi: Sequence[int]) -> float:
    """rect 안에서 HSV가 [lo, hi]인 화소 비율(0~1). OpenCV 규약(h 0~179, s·v 0~255). 영역이 비면 0.0."""
    part = crop(img, rect)
    if part.size == 0:
        return 0.0
    hsv = cv2.cvtColor(np.ascontiguousarray(part[..., :3], dtype=np.uint8), cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, np.array(lo, dtype=np.uint8), np.array(hi, dtype=np.uint8))
    return float(cv2.countNonZero(mask)) / float(hsv.shape[0] * hsv.shape[1])


def hsv_stats(img: np.ndarray, rect: Sequence[float], lo: Sequence[int], hi: Sequence[int]) -> tuple[float, Optional[float]]:
    """(hsv_frac와 같은 비율, 그 화소들의 세로 중심 y). y는 프레임 높이 대비 비율(0~1)이고 화소가 없거나 영역이 비면 None."""
    x0, y0, x1, y1 = _rect_px(img.shape, rect)
    if x1 <= x0 or y1 <= y0:
        return 0.0, None
    part = img[y0:y1, x0:x1]
    hsv = cv2.cvtColor(np.ascontiguousarray(part[..., :3], dtype=np.uint8), cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, np.array(lo, dtype=np.uint8), np.array(hi, dtype=np.uint8))
    per_row = (mask > 0).sum(axis=1)
    total = int(per_row.sum())
    if total == 0:
        return 0.0, None
    cy = float((per_row * (np.arange(per_row.shape[0]) + 0.5)).sum()) / float(total)
    return float(total) / float(mask.shape[0] * mask.shape[1]), (y0 + cy) / float(img.shape[0])


# ---------------------------------------------------------------- 시각

def _make_when(year: int, month: int, day: int, hour12: int, minute: int, ampm: str) -> Optional[tuple]:
    ap = ampm.strip().lower()
    if not 1 <= hour12 <= 12 or ap not in ('am', 'pm'):
        return None
    hour = hour12 % 12 + (12 if ap == 'pm' else 0)
    try:
        datetime(year, month, day, hour, minute)
    except ValueError:
        return None
    return (year, month, day, hour, minute)


def _when_from_match(m: 're.Match') -> Optional[tuple]:
    """time_regex 일치(그룹 1~6: 월, 일, YY, 시, 분, AM|PM)를 튜플로. 맞지 않으면 None."""
    try:
        month, day, yy, hour, minute = (int(m.group(i)) for i in range(1, 6))
        ampm = m.group(6)
    except (IndexError, ValueError, TypeError):
        return None
    if ampm is None:
        return None
    return _make_when(2000 + yy, month, day, hour, minute, ampm)


def parse_when(text: str, time_regex: str) -> Optional[tuple]:
    """화면 표기(예 '12/4/26, 12:22 PM')를 (2026, 12, 4, 12, 22)로. 못 읽거나 없는 날짜·시각이면 None."""
    m = re.search(time_regex, str(text or ''))
    if m is None:
        return None
    return _when_from_match(m)


def parse_cli_when(text: str) -> tuple:
    """CLI 시각. 'YYYY-MM-DD HH:MM'(24시간) 또는 화면 표기. 틀리면 ValueError."""
    t = str(text or '').strip()
    m = _CLI_ISO.fullmatch(t)
    if m is not None:
        year, month, day, hour, minute = (int(g) for g in m.groups())
        try:
            datetime(year, month, day, hour, minute)
        except ValueError as ex:
            raise ValueError(f'시각이 올바르지 않다: {text!r} ({ex})') from None
        return (year, month, day, hour, minute)
    m = re.fullmatch(DEFAULT_TIME_REGEX, t)
    if m is not None:
        when = _when_from_match(m)
        if when is not None:
            return when
    raise ValueError(f"시각을 읽을 수 없다: {text!r} ('YYYY-MM-DD HH:MM' 또는 'M/D/YY, h:mm AM|PM')")


# ---------------------------------------------------------------- 행

def _group_lines(words: Sequence[Word]) -> list[list[Word]]:
    """y가 겹치는 낱말끼리 한 줄로 묶는다(위에서 아래로). 겹침이 두 낱말 중 낮은 쪽 높이의 절반을 넘어야 같은 줄."""
    lines: list[dict] = []
    for w in sorted(words, key=lambda v: (v.y0 + v.y1) / 2):
        if lines:
            ln = lines[-1]
            overlap = min(w.y1, ln['y1']) - max(w.y0, ln['y0'])
            smaller = min(w.y1 - w.y0, ln['y1'] - ln['y0'])
            if overlap > 0 and overlap >= 0.5 * smaller:
                ln['words'].append(w)
                ln['y0'] = min(ln['y0'], w.y0)
                ln['y1'] = max(ln['y1'], w.y1)
                continue
        lines.append({'y0': w.y0, 'y1': w.y1, 'words': [w]})
    return [ln['words'] for ln in lines]


def parse_rows(words: Sequence[Word], list_rect: Sequence[float], frame_shape: Sequence[int],
               name_pattern: str, time_regex: str) -> list[Row]:
    """list_rect를 잘라 읽은 낱말(그 그림 기준 픽셀)을 행 목록으로. 위에서 아래 순서.

    같은 줄(y 겹침)끼리 묶고, 줄 안 낱말 하나가 name_pattern에 맞으면(앞뒤 공백 정리 뒤 re.search) 그 낱말이 name,
    같은 줄의 나머지 낱말을 이어 붙인 글자에서 time_regex에 맞는 곳이 when이다. name_pattern에 맞는 낱말이 없는 줄
    (그룹 머리 'Latest save ...' 등)은 제외한다. name_conf는 이름 낱말의 conf, time_conf는 시각에 걸친 낱말 conf의
    최솟값(시각을 못 읽으면 when None, 0.0). y는 줄 중심의 프레임 대비 비율.
    이름 낱말 바로 오른쪽 낱말이 숫자로 시작하는데 time_regex 일치(시각)의 일부가 아니면 이름이 쪼개졌을 수 있어('ManualSave-2' + '1')
    그 줄은 행으로 치지 않는다(시각 낱말이 깨져 time_regex가 안 맞는 줄도 같다: 확인 못 하는 줄은 행이 아니다).
    """
    frame_h = int(frame_shape[0])
    y_off = _rect_px(frame_shape, list_rect)[1]
    name_re = re.compile(name_pattern)
    rows: list[Row] = []
    for line in _group_lines(words):
        ordered = sorted(line, key=lambda w: w.x0)
        name_word = next((w for w in ordered if name_re.search(w.text.strip())), None)
        if name_word is None:
            continue
        text = ''
        spans: list[tuple[int, int, Word]] = []
        for w in ordered:
            if w is name_word:
                continue
            start = len(text) + (1 if text else 0)
            text = f'{text} {w.text}' if text else w.text
            spans.append((start, len(text), w))
        when: Optional[tuple] = None
        time_conf = 0.0
        m = re.search(time_regex, text)
        # 이름이 쪼개진 줄: OCR이 'ManualSave-21'을 'ManualSave-2' + '1'로 나누면 앞 조각만으로 name_pattern이 맞는다.
        # 이름 바로 오른쪽 낱말이 숫자로 시작하는데 시각(time_regex 일치)의 일부가 아니면 그 줄 전체를 행으로 치지 않는다
        right = next((w for w in ordered if w.x0 > name_word.x0 and w is not name_word), None)
        # 조각이 숫자로 읽히지 않은 경우('1'→'l','I','|')와 앞에 구두점이 붙은 경우도 같이 거른다. 시각 낱말이면 일치 시작 위치에서 시작해야 한다
        if right is not None and right.text.strip()[:1] in _SPLIT_HEADS:
            span = next(((s, e) for (s, e, w) in spans if w is right), None)
            if m is None or span is None or span[0] != m.start():
                continue
        if m is not None:
            when = _when_from_match(m)
            if when is not None:
                hit = [w.conf for (s, e, w) in spans if s < m.end() and e > m.start()]
                time_conf = float(min(hit)) if hit else 0.0
        top = min(w.y0 for w in line)
        bottom = max(w.y1 for w in line)
        y = (y_off + (top + bottom) / 2) / frame_h if frame_h else 0.0
        rows.append(Row(name_word.text.strip(), float(name_word.conf), when, time_conf, float(y)))
    rows.sort(key=lambda r: r.y)
    return rows


_SPLIT_HEADS = frozenset("0123456789lI|.-'")


def _squash(text: str) -> str:
    """이름 비교용: 공백 제거·소문자."""
    return ''.join(normalize(text).split())


def find_save(rows: Sequence[Row], name: str, when: tuple, min_conf: float) -> tuple[str, Optional[Row]]:
    """('unique', row) | ('none', None) | ('ambiguous', None) | ('low_conf', row).

    이름은 공백 제거·대소문자 무시 뒤 정확히 같아야 하고(fuzzy 금지), when은 분 단위까지 같아야 한다.
    일치 줄이 둘 이상이면 ambiguous. 일치하나 이름·시각 conf 중 작은 쪽이 min_conf 미만이면 low_conf.
    """
    want = _squash(name)
    want_when = tuple(when)
    hits = [r for r in rows if r.when is not None and tuple(r.when) == want_when and _squash(r.name) == want]
    if not hits:
        return 'none', None
    if len(hits) > 1:
        return 'ambiguous', None
    row = hits[0]
    if min(row.name_conf, row.time_conf) < min_conf:
        return 'low_conf', row
    return 'unique', row


def _band_frac(img: np.ndarray, spec: Mapping[str, Any], line_y: float) -> float:
    """줄 y(행 글자 줄의 중심) 하나의 띠(목록 가로폭, y + y_offset ± row_h/2)에서 잰 hsv_frac."""
    x0, _y0, x1, _y1 = spec['rect']
    half = float(spec['row_h']) / 2
    c = line_y + float(spec.get('y_offset', 0.0))
    return hsv_frac(img, [x0, c - half, x1, c + half], spec['hsv_lo'], spec['hsv_hi'])


def row_band_scores(img: np.ndarray, spec: Mapping[str, Any], anchor: Optional[float] = None) -> list[tuple[float, float]]:
    """목록 영역을 row_h 간격으로 나눈 모든 줄(이름 패턴에 안 맞는 줄·읽지 못한 줄 포함)의 [(줄 y, 강조 점수)].

    spec = {'rect', 'row_h', 'hsv_lo', 'hsv_hi', 'y_offset'?}. 점수는 그 줄 띠의 hsv_frac다. 줄 y는 anchor + k*row_h(정수 k)이고
    띠 중심(줄 y + y_offset)이 목록 사각형 세로 안에 있는 것만 낸다. anchor를 안 주면 첫 줄의 띠가 목록 맨 위에 붙는 격자다.
    anchor를 대상 행의 y로 주면 대상 행의 띠가 격자에 정확히 놓인다(k=0).
    """
    _x0, y0, _x1, y1 = spec['rect']
    rh = float(spec['row_h'])
    off = float(spec.get('y_offset', 0.0))
    if anchor is None:
        anchor = y0 + rh / 2 - off
    first = anchor + off
    k_lo = math.ceil((y0 - first) / rh - 1e-9)
    k_hi = math.floor((y1 - first) / rh + 1e-9)
    return [(anchor + k * rh, _band_frac(img, spec, anchor + k * rh)) for k in range(k_lo, k_hi + 1)]


STRIP_SIZE = (64, 16)
"""row_strip의 (가로, 세로) 화소 수."""


def rect_strip(img: np.ndarray, rect: Sequence[float]) -> Optional[np.ndarray]:
    """rect(비율)를 회색조·STRIP_SIZE로 줄인 float32 배열(0~1, 모양 (16, 64)). 영역이 비면 None."""
    part = crop(img, rect)
    if part.size == 0:
        return None
    gray = cv2.cvtColor(np.ascontiguousarray(part[..., :3], dtype=np.uint8), cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, STRIP_SIZE, interpolation=cv2.INTER_AREA)
    return small.astype(np.float32) / 255.0


def row_strip(img: np.ndarray, spec: Mapping[str, Any], line_y: float) -> Optional[np.ndarray]:
    """줄 y의 띠(목록 가로폭 × y + y_offset ± row_h/2)를 rect_strip으로 줄인 배열.

    OCR 없이 '그 줄에 무엇이 그려져 있는가'를 비교하는 데 쓴다(strip_diff). 영역이 비면 None.
    """
    x0, _y0, x1, _y1 = spec['rect']
    half = float(spec['row_h']) / 2
    c = float(line_y) + float(spec.get('y_offset', 0.0))
    return rect_strip(img, [x0, c - half, x1, c + half])


def strip_diff(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> float:
    """두 띠의 평균 절대 화소 차이(0~1). 어느 쪽이든 없거나 모양이 다르면 1.0(다르다고 본다)."""
    if a is None or b is None or a.shape != b.shape:
        return 1.0
    return float(np.mean(np.abs(a - b)))


def strip_neighbor_min(img: np.ndarray, spec: Mapping[str, Any], line_y: float) -> Optional[float]:
    """줄 y의 띠가 위·아래 이웃 줄(y ± row_h)의 띠와 얼마나 다른가의 최솟값(자기 보정용). 비교할 쌍이 없으면 None.

    쌍은 (대상, 위), (대상, 아래), (위, 아래)다. 대상 띠는 강조되어 있고 이웃은 아니라 앞의 두 쌍은 강조 색 차이가 섞여 크게 나온다.
    그래서 강조 없는 두 이웃끼리의 차이(위, 아래)까지 넣어 가장 작은 값을 쓴다(보수적으로 '구분이 어렵다' 쪽). 프레임 밖으로 걸친 띠는 뺀다.
    실측(오프라인 프레임)에서 이웃 줄끼리의 차이는 0.026~0.095였고 같은 줄을 다른 프레임에서 본 잡음은 0.0005~0.0006이다.
    """
    pitch = float(spec['row_h'])
    half = pitch / 2
    off = float(spec.get('y_offset', 0.0))
    strips = {}
    for k in (-1, 0, 1):
        y = float(line_y) + k * pitch
        c = y + off
        inside = c - half >= -1e-9 and c + half <= 1.0 + 1e-9
        strips[k] = row_strip(img, spec, y) if inside else None
    diffs = [strip_diff(strips[a], strips[b]) for a, b in ((0, -1), (0, 1), (-1, 1))
             if strips[a] is not None and strips[b] is not None]
    return min(diffs) if diffs else None


def highlighted_target(img: np.ndarray, target_row: Any, spec: Mapping[str, Any]) -> bool:
    """대상 행(.y를 가진 객체 또는 y 숫자)만 강조됐는가. spec = row_band_scores의 키 + 'min_frac', 'margin'(생략하면 0.5).

    대상 줄 띠의 점수가 min_frac 이상이고, 다른 모든 줄(AutoSave·QuickSave·이름을 못 읽은 줄 포함)의 최고 점수와
    margin 이상 벌어질 때만 참이다: (대상 - 2등) >= margin * 대상. 강조가 둘로 갈라졌거나 반 칸 밀려 이웃 줄에 걸치면 거짓이다.
    """
    y = float(getattr(target_row, 'y', target_row))
    target = _band_frac(img, spec, y)
    if target < float(spec['min_frac']):
        return False
    others = [s for ly, s in row_band_scores(img, spec, anchor=y) if abs(ly - y) > 1e-9]
    second = max(others, default=0.0)
    return second < target and (target - second) >= float(spec.get('margin', DEFAULT_MARGIN)) * target - 1e-12


def highlighted_row(img: np.ndarray, rows: Sequence[Row], spec: Mapping[str, Any]) -> Optional[Row]:
    """강조된(청록 띠) 행. spec = {'rect', 'row_h', 'hsv_lo', 'hsv_hi', 'min_frac', 'margin', 'y_offset'?}.

    rows 중 highlighted_target이 참인 행(첫 번째)이다. 이름 패턴에 안 맞는 줄이 강조됐거나 강조가 둘로 갈라지면 어느 행도 아니라 None.
    y_offset(선택, 기본 0)은 행 줄의 y와 행 상자 중심이 다를 때 맞춘다.
    """
    for r in rows:
        if highlighted_target(img, r, spec):
            return r
    return None


# ---------------------------------------------------------------- 제목·메뉴 칸

def is_load_title(text: str, forbid: Sequence[str]) -> bool:
    """fuzzy(text, 'load game', 1)이 참이고 forbid 단어('save' 등)가 text에 없을 때만 참."""
    if not fuzzy(text, 'load game', 1):
        return False
    t = normalize(text)
    return not any(normalize(f) and normalize(f) in t for f in forbid)


def is_menu_entry(text: str, expect: str) -> bool:
    """메뉴 칸 글자가 expect와 fuzzy(편집 거리 1)로 맞는가."""
    return fuzzy(text, expect, 1)
