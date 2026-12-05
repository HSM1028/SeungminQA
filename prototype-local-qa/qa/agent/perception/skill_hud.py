"""전투 장비(사이버펑크 왼쪽 아래 마우스 휠 가젯 칸)가 쓸 수 있는 상태인지 청록 화소 비율로 보는 빠른 지각 신호(A3).

게임 카드의 perception.skill {rect, cyan, ready_gt}가 값을 주고, 이 모듈은 값을 인자로만 받는다. make_signals(spec)가 프레임 ->
{'gadget_ready': True|None} 함수를 만든다.

읽기: rect를 자르고 청록 화소(G >= cyan[0], B >= cyan[1], G - R >= cyan[2], perception.ammo.cyan과 같은 꼴)의 비율이 ready_gt보다 크면
True, 아니면 None이다. False는 내지 않는다: 청록이 없는 것만으로는 장비 없음과 대기 중을 가르지 못한다. 비율이라 프레임 크기를 맞추지 않는다.

실측(1280x720 x 142~170, y 678~704): 쓸 수 있을 때 0.09~0.19, 빨강·없음 0.00.

시험: python -m unittest agent.tests.test_skill_hud
"""
from __future__ import annotations

from typing import Callable, Mapping, Sequence

import numpy as np

from agent.perception.signals import roi


def cyan_fraction(image: np.ndarray, rect: Sequence[float], cyan: Sequence[int]) -> float:
    """RGB 프레임의 rect(비율 좌표) 안에서 청록 화소가 차지하는 비율 0..1."""
    z = roi(np.asarray(image), rect).astype(np.int16)
    r, g, b = z[..., 0], z[..., 1], z[..., 2]
    return float(np.mean((g >= cyan[0]) & (b >= cyan[1]) & (g - r >= cyan[2])))


def make_signals(spec: Mapping) -> Callable[[np.ndarray], dict]:
    """카드 perception.skill spec(GameCard.skill_hud())으로 프레임 -> 신호 dict 함수를 만든다."""
    rect = tuple(float(v) for v in spec['rect'])
    cyan = tuple(int(v) for v in spec['cyan'])
    ready_gt = float(spec['ready_gt'])

    def signals(image: np.ndarray) -> dict:
        return {'gadget_ready': True if cyan_fraction(image, rect, cyan) > ready_gt else None}

    return signals
