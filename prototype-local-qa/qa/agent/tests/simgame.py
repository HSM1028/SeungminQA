"""시험용 가상 게임. 화면(FrameSource)과 입력(Actuator)만으로 에이전트와 만난다.

1차원 복도(0..100)를 걷는 게임이다. 끝에 벽이 있고, 상태는 gameplay, paused, loading, dead, weird다.
화면은 위치와 시점에 따라 흐르는 줄무늬라서, 움직이거나 돌면 화면 변화가 생긴다.
"""
from __future__ import annotations

import copy
from typing import Optional

import numpy as np

from agent.contracts import Frame, Intent

W, H = 320, 180
UNITS_PER_DEGREE = 200 / 45
SPEED = 10.0                     # 초당 이동 단위
WALL = 100.0

SIM_CARD = {
    'game': 'sim',
    'title': '시험용 가상 게임',
    'build': {'executable': None, 'process': 'sim.exe', 'window_title': 'Sim', 'build_id': None},
    'capabilities': {'pausable': True, 'jump': True},
    'controls': {
        'forward': {'key': 'w'}, 'back': {'key': 's'}, 'left': {'key': 'a'}, 'right': {'key': 'd'},
        'jump': {'key': 'space'}, 'interact': {'key': 'e', 'ms': 100},
        'menu_back': {'key': 'escape'},
        'look': {'units_per_degree': UNITS_PER_DEGREE},
    },
    'states': {
        'loading': {'class': 'loading', 'detect': [{'dark_gt': 0.9}]},
        'paused': {'class': 'menu', 'detect': [
            {'roi_bright_gt': {'rect': [0.4, 0.4, 0.6, 0.6], 'value': 0.9}}]},
        'dead': {'class': 'dead', 'detect': [
            {'roi_bright_gt': {'rect': [0.0, 0.0, 0.1, 0.1], 'value': 0.9}}]},
        'gameplay': {'class': 'gameplay', 'detect': [{'default': True}]},
    },
    'transitions': [
        {'from': 'paused', 'to': 'gameplay', 'action': 'resume',
         'macro': [{'tap': 'escape', 'ms': 80}], 'expect_ms': 1500},
        {'from': 'dead', 'to': 'gameplay', 'action': 'respawn',
         'macro': [{'tap': 'enter', 'ms': 80}], 'expect_ms': 3000},
    ],
    'objective_types': {'reach_end': {'progress': ['motion']}},
    'default_actions': {'gameplay': 'explore_forward', 'menu': 'recover_menu',
                        'loading': 'recover_loading', 'dead': 'recover_dead'},
    'rules': {
        'budgets_ms': {'loading': 5000, 'menu': 10000, 'dead': 10000, 'stuck': 8000, 'unknown': 30000},
        'forbidden_states': [],
        'not_bugs': [],
        'probe': {'allowed': [], 'session_ratio': 0.2, 'max_ms': 5000, 'cooldown_ms': 60000},
    },
}


def sim_card(**probe) -> dict:
    """가상 게임 카드의 사본. probe 인자로 탐침 규칙을 바꾼다."""
    card = copy.deepcopy(SIM_CARD)
    card['rules']['probe'].update(probe)
    return card


class FakeClock:
    def __init__(self, t_ns: int = 1_000_000_000) -> None:
        self.t = t_ns

    def __call__(self) -> int:
        return self.t

    def advance(self, ms: float) -> None:
        self.t += int(ms * 1e6)


class SimGame:
    """FrameSource이자 Actuator. step()으로 게임 시간을 흘린다."""

    def __init__(self, clock: FakeClock, x: float = 10.0, trap: bool = False) -> None:
        self.clock = clock
        self.x = x
        self.yaw = 0.0                       # 도
        self.state = 'gameplay'
        self.trap = trap                     # 벽에 닿으면 영원히 못 움직인다(주입 버그)
        self.trapped = False
        self.accept_escape = True            # False면 일시정지가 풀리지 않는다(소프트락 버그)
        self.frozen_frame: Optional[Frame] = None
        self.is_stopped = False
        self.intents: list[Intent] = []
        self.jumps = 0
        self.interacts = 0
        self._held: dict[str, int] = {}
        self._frame_id = 0
        self._last = clock()
        self._loading_until = 0

    # ---------------------------------------------------------------- Actuator

    def send(self, intent: Intent) -> bool:
        if self.is_stopped or intent.problem():
            return False
        self.intents.append(intent)
        now = self.clock()
        if intent.kind in ('tap', 'hold'):
            if intent.key not in self._held:
                self._pressed(intent.key)
            self._held[intent.key] = now + int(intent.ms * 1e6)
        elif intent.kind == 'release':
            self._held.pop(intent.key, None)
        elif intent.kind == 'release_all':
            self._held.clear()
        elif intent.kind == 'move' and self.state == 'gameplay':
            self.yaw += intent.dx / UNITS_PER_DEGREE
        return True

    def release_all(self) -> None:
        self._held.clear()

    def stopped(self) -> bool:
        return self.is_stopped

    def held(self) -> set[str]:
        now = self.clock()
        return {k for k, until in self._held.items() if until > now}

    def _pressed(self, key: str) -> None:
        if key == 'escape':
            if self.state == 'gameplay':
                self.state = 'paused'
            elif self.state in ('paused', 'weird') and self.accept_escape:
                self.state = 'gameplay'
        elif key == 'enter' and self.state == 'dead':
            self.state = 'gameplay'
            self.x = 10.0
        elif key == 'space' and self.state == 'gameplay':
            self.jumps += 1
        elif key == 'e' and self.state == 'gameplay':
            self.interacts += 1

    # ---------------------------------------------------------------- 게임 시간

    def start_loading(self, ms: float) -> None:
        self.state = 'loading'
        self._loading_until = self.clock() + int(ms * 1e6)

    def step(self) -> None:
        now = self.clock()
        dt = (now - self._last) / 1e9
        self._last = now
        if self.state == 'loading' and now >= self._loading_until:
            self.state = 'gameplay'
        if self.state != 'gameplay' or self.trapped:
            return
        held = self.held()
        facing = 1.0 if abs((self.yaw + 180) % 360 - 180) <= 90 else -1.0
        move = (('w' in held) - ('s' in held)) * facing
        if move:
            self.x = min(WALL, max(0.0, self.x + move * SPEED * dt))
            if self.trap and self.x >= WALL:
                self.trapped = True

    # ---------------------------------------------------------------- FrameSource

    def latest(self) -> Optional[Frame]:
        if self.frozen_frame is not None:
            return self.frozen_frame
        self._frame_id += 1
        return Frame(self._frame_id, self.clock(), self._render())

    def freeze_capture(self) -> None:
        """캡처가 멎은 상황. 같은 프레임만 계속 준다."""
        self.frozen_frame = Frame(self._frame_id + 1, self.clock(), self._render())

    def _render(self) -> np.ndarray:
        if self.state == 'loading':
            return np.zeros((H, W, 3), np.uint8)
        cols = np.arange(W, dtype=np.float32)
        shift = self.x * 3.0 + self.yaw * 2.0
        row = 128 + 80 * np.sin((cols + shift) * 2 * np.pi / 40)
        img = np.repeat(np.repeat(row[None, :, None], H, axis=0), 3, axis=2)
        if self.state == 'weird':
            img = 255 - img                           # 카드에 없는 화면
            img[:, :, 1] = 40
        if self.state == 'paused':
            img *= 0.3
            img[int(H * 0.4):int(H * 0.6), int(W * 0.4):int(W * 0.6)] = 255
        if self.state == 'dead':
            img *= 0.3
            img[:, :, 0] = 150
            img[:int(H * 0.1), :int(W * 0.1)] = 255
        return img.astype(np.uint8)
