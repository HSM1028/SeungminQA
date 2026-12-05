"""탄약 HUD(사이버펑크 오른쪽 아래)를 숫자 템플릿으로 읽는 빠른 지각 신호(12-05 Head U5, A1a에서 의미 정정).

청록 세 자리는 탄창이고 그 오른쪽 빨간 네 자리가 예비다. 꼴은 둘이다.
- 쌍권총 두 자루: 청록 두 묶음(왼 자루 | 오른 자루의 탄창, 사이 빨간 막대) + 빨간 예비. 예: '012 | 020 0148'.
- 한 자루만 보일 때(치료·운전 중): 청록 탄창 세 자리 + 빨간 예비. 예: '019 0160'.
근거: 43차 20261205-185226에서 빨간 수가 0060 → 0040(-20) → 0028(-12) → 0008 → 0000으로 줄었다.

게임 카드의 perception.ammo {template, red_template, ref_width, cyan, red, glyph_h, glyph_w, red_glyph_h, red_glyph_w, match_min,
margin, red_margin, red_gap, red_inner, low_total}와 영역 rect(카드 accessor가 screen.hud_rois.ammo에서 채운다)가 값을 주고, 이 모듈은
값을 인자로만 받는다. make_signals(spec, base_dir)가 프레임 -> 아래 신호 함수를 만든다. 못 읽으면 여섯 다 None이다.
확정(연속 읽기)은 쓰는 쪽(MissionMonitor)이 한다.
- ammo_mag(int): 탄창 수. 두 자루면 합.
- ammo_reserve(int): 빨간 예비.
- ammo_empty(bool): 탄창 0이고 예비 0.
- ammo_low(bool): 탄창 + 예비가 low_total 이하.
- ammo_mag_left·ammo_mag_right(int|None): 두 자루 꼴의 각 탄창. 한 자루 꼴이면 None.

왜 있나: 빈 총이면 쏘지 않고 자리를 옮기거나 물러나야 하고(mission_combat·mission_relocate), 탄창만 비면 자동 재장전 동안 쏘지 않는다.
글꼴은 앞자리를 0으로 채우고, 카메라 흔들림으로 몇 px씩 움직인다.

읽기(read_ammo):
- rect를 자르고 ref_width 폭 기준 크기로 맞춘다(hp_number.crop_hp).
- 청록 화소(G >= cyan[0], B >= cyan[1], G - R >= cyan[2])의 8-연결 요소 가운데 높이가 glyph_h, 너비가 glyph_w 안인 것을 왼쪽부터
  늘어놓는다. 여섯 개 이상이면 두 자루 꼴로 왼쪽 여섯 개를 보며, 그 사이 간격 가운데 가장 큰 것이 셋째와 넷째 사이여야 한다.
  정확히 세 개면 한 자루 꼴이다. 그 밖의 수면 None.
- 한 자루 꼴인데 첫 청록 글자 왼쪽 BAR_NEAR px 안에 빨간 세로 막대(높이 BAR_H 이상, 너비 BAR_W 이하)가 있으면 None. 두 자루인데
  왼쪽 묶음을 못 읽은 것을 한 자루로 읽지 않는다.
- 빨간 화소(R > red[0], R - G > red[1], R - B > red[2])의 8-연결 요소 가운데 높이가 red_glyph_h, 너비가 red_glyph_w 안이고 마지막
  청록 글자의 오른쪽 끝 이후인 것을 왼쪽부터 네 개 본다. 네 개가 안 되거나, 청록 끝과 첫 빨강의 간격이 red_gap보다 크거나, 빨강
  사이 간격이 하나라도 red_inner보다 크면 None.
- 글자마다 TW x TH로 줄여 템플릿 10개(청록은 template, 빨강은 red_template)와 점수(1 - 평균 절대차)를 매긴다. 가장 높은 점수가
  match_min 아래이거나 둘째와의 차이가 margin(빨강은 red_margin) 아래면 None(40~43차에서 3·8을 서로 바꿔 읽던 것을 거른다).
  청록이나 빨강 가운데 한 글자라도 못 읽으면 전체가 None이다(탄창만 내지 않는다).
- 한 자루 꼴에서 탄창 0·예비 0이면 None. 숨은 다른 자루의 탄을 알 수 없어 '빈 총'으로 확정하지 않는다(두 자루 꼴은 empty True).

청록 숫자 템플릿(ammo_digits.png)은 40~43차 프레임 22장을 눈으로 읽어 만들었다.

실측(12-06, 20261205-181721·182609·184418·185226·235235, 5장마다):
- 청록 여섯 글자가 보인 두 자루 프레임 가운데 읽은 비율 71~92%(예비 빨강을 못 읽으면 None).
- 읽은 값에서 뽑은 78장(드문 값은 모두 넣음, 0000·0008·0000|000 포함)을 눈으로 대조: 틀림 2장(예비 0136 → 736 앞자리 0,
  한 자루 탄창 015 → 016). 예비를 크게 읽는 틀림은 '탄이 남았다'쪽이라 빈 총 판정을 만들지 않는다.
- 구분 막대 가드(BAR_H 8·BAR_W 5, 막대 너비 1~5 px·높이 8~21 px 실측)는 두 자루 프레임 2230장 가운데 1905장(85%)에서 막대를 찾는다
  (14·4였을 때 1696장). 한 자루 프레임 판독 수는 같다.

시험: python -m unittest agent.tests.test_ammo_hud
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Mapping, Optional

import cv2
import numpy as np
from PIL import Image

from agent.perception.hp_number import crop_hp

TW, TH = 12, 19           # 숫자 템플릿 한 칸 크기(px)
DIGITS = 3                # 청록 탄창 한 묶음의 자리 수
RESERVE_DIGITS = 4        # 빨간 예비의 자리 수
BAR_H, BAR_W = 8, 5       # 구분 막대 '|'로 볼 빨간 성분의 최소 높이, 최대 너비(px)
BAR_NEAR = 15             # 한 자루 꼴에서 첫 청록 글자 왼쪽 이 거리(px) 안의 막대를 본다
SIGNALS = ('ammo_mag', 'ammo_reserve', 'ammo_empty', 'ammo_low', 'ammo_mag_left', 'ammo_mag_right')


def load_digits(path: Any, base_dir: Optional[Path] = None) -> np.ndarray:
    """숫자 템플릿 띠(0..9를 왼쪽부터 TW px씩, 높이 TH)를 (10, TH, TW) float 0..1로 읽는다."""
    p = Path(path)
    if not p.is_absolute() and base_dir is not None:
        p = Path(base_dir) / p
    try:
        with Image.open(p) as im:
            gray = np.asarray(im.convert('L'), dtype=np.float32) / 255.0
    except (OSError, ValueError) as e:
        raise ValueError(f'ammo: 숫자 템플릿을 읽을 수 없다 ({p}): {e}') from e
    if gray.shape != (TH, 10 * TW):
        raise ValueError(f'ammo: 숫자 템플릿은 {10 * TW}x{TH} px이어야 한다 ({p}: {gray.shape[1]}x{gray.shape[0]})')
    return np.stack([gray[:, k * TW:(k + 1) * TW] for k in range(10)])


def _components(mask: np.ndarray) -> list[tuple[int, int, int, np.ndarray]]:
    """8-연결 요소 (x, 너비, 높이, 요소 마스크)를 왼쪽부터."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    out = []
    for k in range(1, n):
        x, y, w, h = (int(v) for v in st[k][:4])
        out.append((x, w, h, lab[y:y + h, x:x + w] == k))
    return sorted(out, key=lambda t: t[0])


def glyphs(crop: np.ndarray, spec: Mapping) -> list[tuple[int, int, np.ndarray]]:
    """청록 글자 후보 (x, 너비, 글자 마스크)를 왼쪽부터."""
    z = np.asarray(crop).astype(np.int16)
    r, g, b = z[..., 0], z[..., 1], z[..., 2]
    c = spec['cyan']
    mask = (g >= c[0]) & (b >= c[1]) & (g - r >= c[2])
    (h_lo, h_hi), (w_lo, w_hi) = spec['glyph_h'], spec['glyph_w']
    return [(x, w, m) for x, w, h, m in _components(mask) if h_lo <= h <= h_hi and w_lo <= w <= w_hi]


def red_components(crop: np.ndarray, spec: Mapping) -> list[tuple[int, int, int, np.ndarray]]:
    """빨간 요소 (x, 너비, 높이, 요소 마스크)를 왼쪽부터. 크기로 거르지 않는다(구분 막대도 본다)."""
    z = np.asarray(crop).astype(np.int16)
    r, g, b = z[..., 0], z[..., 1], z[..., 2]
    c = spec['red']
    return _components((r > c[0]) & (r - g > c[1]) & (r - b > c[2]))


def _read_text(masks: list[np.ndarray], digits: np.ndarray, match_min: float, margin: float) -> Optional[str]:
    """글자 마스크들을 숫자 문자열로. 한 글자라도 점수가 모자라면 None."""
    text = ''
    for m in masks:
        v = cv2.resize(m.astype(np.float32), (TW, TH), interpolation=cv2.INTER_AREA)
        scores = 1.0 - np.abs(digits - v).mean(axis=(1, 2))
        order = np.argsort(scores)
        best, second = float(scores[order[-1]]), float(scores[order[-2]])
        if best < match_min or best - second < margin:
            return None
        text += str(int(order[-1]))
    return text


def read_ammo(crop: np.ndarray, digits: np.ndarray, red_digits: np.ndarray,
              spec: Mapping) -> Optional[tuple[tuple[int, ...], int]]:
    """(탄창들, 예비) 또는 None. 탄창들은 두 자루면 (왼, 오른), 한 자루면 (탄창,)."""
    found = glyphs(crop, spec)
    if len(found) >= 2 * DIGITS:
        found = found[:2 * DIGITS]
        gaps = [found[i + 1][0] - (found[i][0] + found[i][1]) for i in range(2 * DIGITS - 1)]
        if int(np.argmax(gaps)) != DIGITS - 1:
            return None
    elif len(found) != DIGITS:
        return None
    red = red_components(crop, spec)
    if len(found) == DIGITS:
        first = found[0][0]
        if any(h >= BAR_H and w <= BAR_W and x < first and first - (x + w) <= BAR_NEAR for x, w, h, _ in red):
            return None
    end = found[-1][0] + found[-1][1]
    (h_lo, h_hi), (w_lo, w_hi) = spec['red_glyph_h'], spec['red_glyph_w']
    right = [t for t in red if t[0] >= end and h_lo <= t[2] <= h_hi and w_lo <= t[1] <= w_hi][:RESERVE_DIGITS]
    if len(right) < RESERVE_DIGITS or right[0][0] - end > spec['red_gap']:
        return None
    if any(right[i + 1][0] - (right[i][0] + right[i][1]) > spec['red_inner'] for i in range(RESERVE_DIGITS - 1)):
        return None
    mag_text = _read_text([m for _, _, m in found], digits, spec['match_min'], spec['margin'])
    reserve_text = _read_text([t[3] for t in right], red_digits, spec['match_min'], spec['red_margin'])
    if mag_text is None or reserve_text is None:
        return None
    mags, reserve = tuple(int(mag_text[i:i + DIGITS]) for i in range(0, len(mag_text), DIGITS)), int(reserve_text)
    if mags == (0,) and reserve == 0:
        return None
    return mags, reserve


def make_signals(spec: Mapping, base_dir: Optional[Path] = None) -> Callable[[np.ndarray], dict]:
    """카드 perception.ammo spec(GameCard.ammo())으로 프레임 -> 신호 dict 함수를 만든다."""
    digits = load_digits(spec['template'], base_dir)
    if not spec.get('red_template'):
        raise ValueError('ammo: perception.ammo.red_template(빨간 예비 숫자 템플릿)이 필요하다')
    red_digits = load_digits(spec['red_template'], base_dir)
    rect = tuple(float(v) for v in spec['rect'])
    ref_width = int(spec['ref_width'])
    low_total = int(spec['low_total'])

    def signals(image: np.ndarray) -> dict:
        got = read_ammo(crop_hp(np.asarray(image), rect, ref_width), digits, red_digits, spec)
        if got is None:
            return dict.fromkeys(SIGNALS)
        mags, reserve = got
        mag = sum(mags)
        left, right = mags if len(mags) == 2 else (None, None)
        return {'ammo_mag': mag, 'ammo_reserve': reserve, 'ammo_empty': mag == 0 and reserve == 0,
                'ammo_low': mag + reserve <= low_total, 'ammo_mag_left': left, 'ammo_mag_right': right}

    return signals
