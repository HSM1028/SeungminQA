"""세이브 목록 화면 읽기(U3 세이브 불러오기의 지각). 카드를 읽지 않는다. 영역·임계는 모두 인자로 받는다.

모든 좌표·사각형은 프레임 대비 비율(0~1)이다. 사각형 [x0, y0, x1, y1], 점 [x, y].
프레임은 RGB np.ndarray(H, W, 3, uint8). 시각 값은 튜플 (year4, month, day, hour24, minute).
화면 표기 `M/D/YY, h:mm AM|PM`은 YY -> 2000+YY, 12시간제 -> 24시간제(12 AM -> 0, 12 PM -> 12)로 바꾼다.

글자 비교는 ocr.py의 normalize·fuzzy를 재사용한다. 이름은 fuzzy 없이 정확히 비교한다(ManualSave-21과 27은 편집 거리 1).
느린 지각 스레드에서만 부른다(OCR이 하위 프로세스다). BT 틱 안에서 부르지 않는다.
"""
from __future__ import annotations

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


def highlighted_row(img: np.ndarray, rows: Sequence[Row], spec: Mapping[str, Any]) -> Optional[Row]:
    """강조된(청록 띠) 행. spec = {'rect', 'row_h', 'hsv_lo', 'hsv_hi', 'min_frac', 'y_offset'?}.

    각 행의 띠(목록 가로폭, 세로 y + y_offset ± row_h/2)에서 hsv_frac를 재 최대인 행이 min_frac 이상이면 그 행.
    동률 최대·행 없음·기준 미달은 None. y_offset(선택, 기본 0)은 행 줄의 y와 행 상자 중심이 다를 때 맞춘다.
    """
    if not rows:
        return None
    x0, _y0, x1, _y1 = spec['rect']
    half = float(spec['row_h']) / 2
    off = float(spec.get('y_offset', 0.0))
    scored = []
    for r in rows:
        c = r.y + off
        scored.append((hsv_frac(img, [x0, c - half, x1, c + half], spec['hsv_lo'], spec['hsv_hi']), r))
    scored.sort(key=lambda s: s[0], reverse=True)
    best = scored[0][0]
    if best < float(spec['min_frac']):
        return None
    if len(scored) > 1 and abs(scored[1][0] - best) < 1e-9:
        return None
    return scored[0][1]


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
