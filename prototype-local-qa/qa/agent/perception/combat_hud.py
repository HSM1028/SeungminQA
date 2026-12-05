"""전투 표시 신호. 화면 한 구석의 글자 띠 색(예: 평상시 초록 "SAFE", 전투 중 빨강 "COMBAT")으로 전투 중인지 낸다.
게임 카드의 perception.combat(GameCard.combat_hud())가 사각형·색 범위·문턱을 주고, 이 모듈은 값을 spec으로만 받는다.

한 check는 사각형 영역(프레임 비율 좌표)에서 HSV(OpenCV H 0..180) 색 범위들의 합집합에 드는 픽셀 비율이 gt보다 큰지 본다.
모든 check가 참이어야 그 프레임의 원신호가 참이다. 원신호가 on_frames번 연달아 참이면 combat=True,
off_frames번 연달아 거짓이면 combat=False(히스테리시스, 짧은 깜빡임은 무시).

같은 계산을 다른 HUD 표시에도 쓴다: make_signals(spec, name='talk_sub')는 신호 이름만 talk_sub·talk_sub_frac으로 바꾼다
(카드 perception.talk_sub: 사이버펑크 아래 가운데 대사 자막 = 빨간 화자 이름 + 청록 글자).

입력 프레임은 (H, W, 3) uint8 RGB다(contracts.Frame). make_signals가 돌려주는 함수는 상태를 가지므로
지각 스레드 하나만 부른다.

시험: python -m unittest agent.tests.test_combat_hud
"""
from __future__ import annotations

from typing import Callable, Mapping, Sequence

import cv2
import numpy as np

DEFAULT_ON_FRAMES = 3
DEFAULT_OFF_FRAMES = 10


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


def make_signals(spec: Mapping, name: str = 'combat') -> Callable[[np.ndarray], dict]:
    """카드 perception.combat spec(GameCard.combat_hud())로 프레임 -> 신호 dict 함수를 만든다(상태를 가진다).

    반환 키: name(bool, 히스테리시스를 거친 값, 기본 combat), name_frac(float, 첫 check의 비율).
    """
    checks = [(tuple(float(v) for v in c['rect']), c['ranges'], float(c['gt'])) for c in spec['checks']]
    on_frames = int(spec.get('on_frames', DEFAULT_ON_FRAMES))
    off_frames = int(spec.get('off_frames', DEFAULT_OFF_FRAMES))
    state = {'combat': False, 'on': 0, 'off': 0}

    def signals(image: np.ndarray) -> dict:
        fracs = [combat_ratio(image, rect, ranges) for rect, ranges, _ in checks]
        raw = all(f > gt for f, (_, _, gt) in zip(fracs, checks))
        if raw:
            state['on'] += 1
            state['off'] = 0
            if state['on'] >= on_frames:
                state['combat'] = True
        else:
            state['off'] += 1
            state['on'] = 0
            if state['off'] >= off_frames:
                state['combat'] = False
        return {name: bool(state['combat']), f'{name}_frac': float(fracs[0])}

    return signals
