"""전투 표시 신호. 화면 한 구석의 글자 띠 색(예: 평상시 초록 "SAFE", 전투 중 빨강 "COMBAT")으로 전투 중인지 낸다.
게임 카드의 perception.combat(GameCard.combat_hud())가 사각형·색 범위·문턱을 주고, 이 모듈은 값을 spec으로만 받는다.

한 check는 사각형 영역(프레임 비율 좌표)에서 HSV(OpenCV H 0..180) 색 범위들의 합집합에 드는 픽셀 비율이 gt보다 큰지 본다.
모든 check가 참이어야 그 프레임의 원신호가 참이다. 원신호가 on_frames번 연달아 참이면 combat=True,
off_frames번 연달아 거짓이면 combat=False(히스테리시스, 짧은 깜빡임은 무시).

같은 계산을 다른 HUD 표시에도 쓴다: make_signals(spec, name='talk_sub')는 신호 이름만 talk_sub·talk_sub_frac으로 바꾼다
(카드 perception.talk_sub: 사이버펑크 아래 가운데 대사 자막 = 빨간 화자 이름 + 청록 글자).

선택 절 banner(perception.combat만)가 있으면 띠 글자를 템플릿 일치로 읽어 'hostile'(전투가 아닌 적대 구역)과 'combat'을 가른다.
두 띠는 색이 같아 색 비율만으로는 갈리지 않는다. ref_size 크기 회색조의 search_px 영역에서 TM_CCOEFF_NORMED 최댓값을 구하고,
높은 쪽이 match_min 이상이며 다른 쪽과 차가 margin 이상일 때만 읽은 것으로 친다(agent.spikes.esc_once와 같은 방식).
'hostile'은 띠 색 비율(첫 check)이 hostile_max_frac 미만일 때만 인정한다(COMBAT 띠는 더 진하다). 인정한 프레임은 히스테리시스를 기다리지 않고
바로 False로 끄고 on 카운트를 0으로 만들며, 그 뒤 같은 흐린 빨강 띠에서 글자를 못 읽은 프레임도 끈 채 둔다. 'combat'을 읽거나, 비율이
hostile_max_frac 이상이거나, 빨강 띠가 아니면 이 붙잡음을 풀고 색 비율 규칙 그대로 간다.

입력 프레임은 (H, W, 3) uint8 RGB다(contracts.Frame). make_signals가 돌려주는 함수는 상태를 가지므로
지각 스레드 하나만 부른다.

시험: python -m unittest agent.tests.test_combat_hud
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import cv2
import numpy as np

DEFAULT_ON_FRAMES = 3
DEFAULT_OFF_FRAMES = 10
BANNER_KINDS = ('hostile', 'combat')
HOSTILE_HOLD_MIN_SCORE = 0.72                     # 이미 잡은 hostile 띠에서 반투명 배경 붉은 빛이 hostile_max_frac를 넘겨도 강한 글자 일치는 유지
HOSTILE_HOLD_MIN_MARGIN = 0.20


def combat_ratio(image_rgb: np.ndarray, rect: Sequence[float], ranges: Sequence[Sequence[Sequence[int]]]) -> float:
    """rect=(x0, y0, x1, y1) 프레임 비율 영역에서 ranges(각 [[h,s,v],[h,s,v]], 양 끝 포함) 합집합에 드는 픽셀 비율.
    영역이 비었으면 0.0."""
    h, w = image_rgb.shape[:2]
    x0, y0, x1, y1 = int(rect[0] * w), int(rect[1] * h), int(rect[2] * w), int(rect[3] * h)
    crop = np.ascontiguousarray(image_rgb[y0:y1, x0:x1, :3])
    if crop.size == 0:
        return 0.0
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
    hit = np.zeros(hsv.shape[:2], bool)
    for lo, hi in ranges:
        hit |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8)) > 0
    return float(hit.mean())


def load_banner(spec: Mapping, base_dir: Any = None) -> dict:
    """banner 절의 판정 값과 회색조 템플릿을 읽는다. 템플릿 상대 경로는 base_dir 기준.
    템플릿을 읽지 못하거나 단색이거나 검색 영역보다 크면 ValueError."""
    x0, y0, x1, y1 = (int(v) for v in spec['search_px'])
    templates = {}
    for kind in BANNER_KINDS:
        path = Path(base_dir or '.') / spec[f'{kind}_template']
        try:
            t = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_GRAYSCALE)
        except (OSError, cv2.error) as e:
            raise ValueError(f'combat_hud: 템플릿 그림을 읽을 수 없다 ({path}): {e}') from e
        if t is None:
            raise ValueError(f'combat_hud: 템플릿 그림을 읽을 수 없다 ({path})')
        if int(t.min()) == int(t.max()):
            raise ValueError(f'combat_hud: 단색 그림은 템플릿이 될 수 없다 ({path})')
        if t.shape[0] > y1 - y0 or t.shape[1] > x1 - x0:
            raise ValueError(f'combat_hud: 템플릿 그림이 검색 영역보다 크다 ({path})')
        templates[kind] = t
    return {'ref_size': tuple(int(v) for v in spec['ref_size']), 'search_px': (x0, y0, x1, y1),
            'match_min': float(spec['match_min']), 'margin': float(spec['margin']),
            'hostile_max_frac': float(spec['hostile_max_frac']), 'templates': templates}


def banner_scores(image_rgb: np.ndarray, banner: Mapping) -> dict:
    """RGB 프레임의 띠 글자 검색 영역과 각 템플릿의 최대 상관(-1..1). banner는 load_banner의 결과. 유한하지 않은 값은 0.0."""
    x0, y0, x1, y1 = banner['search_px']
    h_img, w_img = image_rgb.shape[:2]
    if (w_img, h_img) == banner['ref_size']:
        # v5.31 L1: crop search_px ROI before RGB2GRAY at native ref_size (~50x fewer pixels)
        crop = cv2.cvtColor(np.ascontiguousarray(image_rgb[y0:y1, x0:x1, :3]), cv2.COLOR_RGB2GRAY)
    else:
        gray = cv2.cvtColor(np.ascontiguousarray(image_rgb[:, :, :3]), cv2.COLOR_RGB2GRAY)
        gray = cv2.resize(gray, banner['ref_size'], interpolation=cv2.INTER_AREA)
        crop = gray[y0:y1, x0:x1]
    out = {}
    for kind, t in banner['templates'].items():
        score = float(cv2.matchTemplate(crop, t, cv2.TM_CCOEFF_NORMED).max())
        out[kind] = score if np.isfinite(score) else 0.0
    return out


def banner_kind(scores: Mapping, match_min: float, margin: float) -> Optional[str]:
    """'hostile' | 'combat' | None(못 읽음)."""
    best, other = BANNER_KINDS if scores['hostile'] >= scores['combat'] else BANNER_KINDS[::-1]
    if scores[best] >= match_min and scores[best] - scores[other] >= margin:
        return best
    return None


def make_signals(spec: Mapping, name: str = 'combat', base_dir: Any = None) -> Callable[[np.ndarray], dict]:
    """카드 perception.combat spec(GameCard.combat_hud())로 프레임 -> 신호 dict 함수를 만든다(상태를 가진다).
    base_dir는 banner 절의 템플릿 상대 경로를 푸는 카드 폴더다. 템플릿을 쓸 수 없으면 ValueError.

    반환 키: name(bool, 히스테리시스를 거친 값, 기본 combat), name_frac(float, 첫 check의 비율),
    area_hostile(bool|None, banner 절이 있을 때만. 띠 글자 'hostile'을 인정한 프레임과 그 붙잡음이 이어지는 프레임은 True,
    'combat'을 읽은 프레임은 False, 그 밖은 None).
    """
    checks = [(tuple(float(v) for v in c['rect']), c['ranges'], float(c['gt'])) for c in spec['checks']]
    banner = None if spec.get('banner') is None else load_banner(spec['banner'], base_dir)
    on_frames = int(spec.get('on_frames', DEFAULT_ON_FRAMES))
    off_frames = int(spec.get('off_frames', DEFAULT_OFF_FRAMES))
    state = {'combat': False, 'on': 0, 'off': 0, 'hostile': False}

    def signals(image: np.ndarray) -> dict:
        fracs = [combat_ratio(image, rect, ranges) for rect, ranges, _ in checks]
        raw = all(f > gt for f, (_, _, gt) in zip(fracs, checks))
        kind = None
        if banner is not None:
            scores = banner_scores(image, banner)
            kind = banner_kind(scores, banner['match_min'], banner['margin'])
            dim = fracs[0] < banner['hostile_max_frac']
            strong_hostile = (
                state['hostile'] and kind == 'hostile'
                and scores['hostile'] >= max(banner['match_min'], HOSTILE_HOLD_MIN_SCORE)
                and (scores['hostile'] - scores['combat']) >= max(banner['margin'], HOSTILE_HOLD_MIN_MARGIN)
            )
            if kind == 'hostile' and not dim and not strong_hostile:
                kind = None
            if kind == 'hostile':
                state['hostile'] = True
            elif kind == 'combat' or not (raw and dim):
                state['hostile'] = False
        if state['hostile']:                      # 방금 읽었거나, 읽은 뒤 같은 흐린 띠에서 글자를 놓친 프레임
            state['combat'] = False
            state['on'] = 0
        elif raw:
            state['on'] += 1
            state['off'] = 0
            if state['on'] >= on_frames:
                state['combat'] = True
        else:
            state['off'] += 1
            state['on'] = 0
            if state['off'] >= off_frames:
                state['combat'] = False
        out = {name: bool(state['combat']), f'{name}_frac': float(fracs[0])}
        if banner is not None:
            out['area_hostile'] = True if state['hostile'] else False if kind == 'combat' else None
        return out

    return signals
