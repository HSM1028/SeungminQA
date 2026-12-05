"""탄약 HUD(사이버펑크 오른쪽 아래 '탄창 | 예비', 예: '019 | 160')를 숫자 템플릿으로 읽는 빠른 지각 신호(12-05 Head U5).

게임 카드의 perception.ammo {template, ref_width, cyan, glyph_h, glyph_w, match_min, margin, low_total}와 영역 rect(카드 accessor가
screen.hud_rois.ammo에서 채운다)가 값을 주고, 이 모듈은 값을 인자로만 받는다. make_signals(spec, base_dir)가 프레임 ->
{'ammo_mag': 탄창(int|None), 'ammo_reserve': 예비(int|None), 'ammo_empty': 둘 다 0(bool|None), 'ammo_low': 합이 low_total 이하
(bool|None)} 함수를 만든다. 못 읽으면 넷 다 None이다. 확정(연속 읽기)은 쓰는 쪽(MissionMonitor)이 한다.

왜 있나: 43차 20261205-185226은 215초쯤 탄창·예비가 다 떨어진 뒤 실행 끝까지 빈 총을 쐈다(366발 가운데 350발이 조준선 청록).
빈 총이면 쏘지 않고 자리를 옮기거나 물러나야 하고(mission_combat·mission_relocate), 탄창만 비면 자동 재장전 동안 쏘지 않는다.

글꼴: 탄창·예비가 각각 청록 세 자리 숫자이고(앞자리 0을 채운다: '000 | 019') 사이에 빨간 막대, 오른쪽에 빨간 네 자리 수가 있다.
카메라 흔들림으로 몇 px씩 움직인다.

읽기(read_ammo):
- rect를 자르고 ref_width 폭 기준 크기로 맞춘다(hp_number.crop_hp).
- 청록 화소(G >= cyan[0], B >= cyan[1], G - R >= cyan[2])의 8-연결 요소 가운데 높이가 glyph_h, 너비가 glyph_w 안인 것을 왼쪽부터
  늘어놓는다. 여섯 개가 안 되면 None.
- 왼쪽 여섯 개의 사이 간격 가운데 가장 큰 것이 셋째와 넷째 사이여야 한다('탄창 | 예비' 꼴). 아니면 None.
- 글자마다 TW x TH로 줄여 템플릿 10개와 점수(1 - 평균 절대차)를 매긴다. 가장 높은 점수가 match_min 아래이거나 둘째와의 차이가
  margin 아래면 None(40~43차에서 3·8을 서로 바꿔 읽던 것을 거른다).

실측(템플릿은 40~43차 프레임 22장을 눈으로 읽어 만들었다. 저장 JPEG 1280x720):
- gameplay 프레임 읽은 비율: 43차 159/169, 42차 146/169, 41차 133/158, 40차 145/168. gameplay가 아닌 프레임은 0장을 읽었다.
- 학습에 안 쓴 24장 눈 확인: 24장 모두 맞음.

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
DIGITS = 3                # 탄창·예비 각각의 자리 수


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


def glyphs(crop: np.ndarray, spec: Mapping) -> list[tuple[int, int, np.ndarray]]:
    """청록 글자 후보 (x, 너비, 글자 마스크)를 왼쪽부터."""
    z = np.asarray(crop).astype(np.int16)
    r, g, b = z[..., 0], z[..., 1], z[..., 2]
    c = spec['cyan']
    mask = ((g >= c[0]) & (b >= c[1]) & (g - r >= c[2])).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    (h_lo, h_hi), (w_lo, w_hi) = spec['glyph_h'], spec['glyph_w']
    out = []
    for k in range(1, n):
        x, y, w, h = (int(v) for v in st[k][:4])
        if h_lo <= h <= h_hi and w_lo <= w <= w_hi:
            out.append((x, w, lab[y:y + h, x:x + w] == k))
    return sorted(out, key=lambda t: t[0])


def read_ammo(crop: np.ndarray, digits: np.ndarray, spec: Mapping) -> Optional[tuple[int, int]]:
    """(탄창, 예비) 또는 None."""
    found = glyphs(crop, spec)[:2 * DIGITS]
    if len(found) < 2 * DIGITS:
        return None
    gaps = [found[i + 1][0] - (found[i][0] + found[i][1]) for i in range(2 * DIGITS - 1)]
    if int(np.argmax(gaps)) != DIGITS - 1:
        return None
    text = ''
    for _, _, m in found:
        v = cv2.resize(m.astype(np.float32), (TW, TH), interpolation=cv2.INTER_AREA)
        scores = 1.0 - np.abs(digits - v).mean(axis=(1, 2))
        order = np.argsort(scores)
        best, second = float(scores[order[-1]]), float(scores[order[-2]])
        if best < spec['match_min'] or best - second < spec['margin']:
            return None
        text += str(int(order[-1]))
    return int(text[:DIGITS]), int(text[DIGITS:])


def make_signals(spec: Mapping, base_dir: Optional[Path] = None) -> Callable[[np.ndarray], dict]:
    """카드 perception.ammo spec(GameCard.ammo())으로 프레임 -> 신호 dict 함수를 만든다."""
    digits = load_digits(spec['template'], base_dir)
    rect = tuple(float(v) for v in spec['rect'])
    ref_width = int(spec['ref_width'])
    low_total = int(spec['low_total'])

    def signals(image: np.ndarray) -> dict:
        got = read_ammo(crop_hp(np.asarray(image), rect, ref_width), digits, spec)
        if got is None:
            return {'ammo_mag': None, 'ammo_reserve': None, 'ammo_empty': None, 'ammo_low': None}
        mag, reserve = got
        return {'ammo_mag': mag, 'ammo_reserve': reserve, 'ammo_empty': mag == 0 and reserve == 0,
                'ammo_low': mag + reserve <= low_total}

    return signals
