"""서비스 층 탐색(QA_FLOOR_EXPLORE=1일 때만, 기본 꺼짐. 12-06 저녁 Head: 목표가 위층이라 미니맵 경로는 짧은 갈고리뿐이고 같은 방 구석을 맴돈다).

  FloorAim (BT 행동 floor_aim)

벗어나기(mission_upper)의 걷기 동안 explore_roam(앞이 막히면 아무 방향으로 돎) 대신, 걷기 앞에 깊이 지각의 열별 트인 정도(bb view.grid의 column_cues, 없으면 strips)에서
가장 트인 방향을 골라 그쪽으로 돈다(문·복도·열린 개구부가 먼 쪽으로 보인다). 이미 가 본 몸 방위(시점 이동 누적값으로 잰 최근 MEMORY개)는
벌점을 줘서 같은 방으로 되돌아가지 않게 한다(좌표를 쓰지 않는다). 트인 곳이 없으면(먼 정도가 OPEN_MIN 미만) 가 본 방향 반대로 BLOCKED_TURN_DEG만큼 돈다.
같은 층에서 방만 옮기는 것은 진척으로 치지 않으므로 종료 판단은 하지 않는다(벗어나기의 시간 제한이 끝낸다).
깊이 view가 없거나 낡았으면 번갈아 가며 NO_VIEW_TURN_DEG만큼 돈다.
시험: python -m unittest agent.tests.test_mission_floor
"""
from __future__ import annotations

import math
from collections import deque
from typing import Optional, Sequence

from agent.bt.registry import Registry
from agent.contracts import Status
from agent.perception.depth import column_cues
from agent.runtime.leaves import _send_look, look_units

MEMORY = 8
"""기억하는 지난 몸 방위 수."""
SAME_DEG = 40.0
"""지난 몸 방위와 이보다 가까운 후보는 벌점을 받는다(0도 차이가 가장 크다)."""
PENALTY = 0.7
"""가장 최근 방위와 같은 방향 후보에 곱해 깎는 비율의 상한. 오래된 방위일수록 줄어든다."""
OPEN_MIN = 0.45
"""고른 후보의 먼 정도(0..1)가 이보다 작으면 트인 곳이 없는 것으로 본다."""
BLOCKED_TURN_DEG = 120.0
NO_VIEW_TURN_DEG = 90.0
VIEW_MAX_AGE_MS = 1500.0
HAND_BIAS = 0.15
"""탐색 손(+1 오른쪽·-1 왼쪽) 쪽 후보에 주는 가산 비율(최대). 상한에서 손을 바꾸면 반대쪽을 더 본다."""
SMOOTH = 3
"""이웃 열 평균 폭(문 폭만 한 개구부가 한두 열이라 좁은 틈 하나가 이기지 않게)."""


def _units_per_degree(card) -> float:
    """카드의 look.units_per_degree를 실수 그대로(정수로 자르지 않는다). 없으면 큰 각도의 단위에서 나눠 구한다."""
    look = (card.control('look') if card is not None else None) or {}
    value = look.get('units_per_degree')
    if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
        return float(value)
    return look_units(card, 360) / 360.0 if card is not None else 0.0


def _circle(a: float, b: float) -> float:
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


def columns_from_view(view) -> list:
    """bb view에서 열마다 (각도, 트인 정도 0..1)를 낸다. 격자(grid, 가까운 정도)가 있으면 column_cues(앞 막힘과 같은 기준: 1 - 가까운 정도),
    없으면 strips(먼 정도)를 쓴다. 모양이 틀리면 []."""
    try:
        hfov = float(view.get('hfov_deg') or 0.0)
        grid = view.get('grid')
        if hfov > 0 and isinstance(grid, list) and grid:
            return column_cues(grid, hfov)
        strips = view.get('strips')
        if hfov > 0 and isinstance(strips, list) and strips:
            n = len(strips)
            return [(((c + 0.5) / n - 0.5) * hfov, float(v)) for c, v in enumerate(strips)]
    except (TypeError, ValueError, IndexError, AttributeError):
        pass
    return []


def choose_heading(columns: Sequence, here_deg: float, memory: Sequence[float], hand: int = 1) -> Optional[float]:
    """columns(열마다 (화면 가운데 기준 각도(오른쪽 +), 트인 정도))에서 가장 점수가 높은 열의 각도를 돌려준다. 트인 곳이 없으면 None.

    memory는 지난 걸음의 걸어간 몸 방위(걷기 직전 방위)다. 점수 = 이웃 평균 트인 정도 x (1 - 벌점)이고, 벌점은 here_deg + 각도가 걸어온 쪽의 반대(방위 + 180)에
    SAME_DEG 안으로 가까울 때(= 왔던 곳으로 되돌아감, 오래될수록 약함) 생긴다. 문 쪽으로 계속 가는 것은 깎지 않는다.
    고른 열의 (벌점 전) 트인 정도가 OPEN_MIN 미만이면 None이다.
    """
    n = len(columns)
    if n == 0:
        return None
    vals = [float(v) if isinstance(v, (int, float)) and math.isfinite(v) else 0.0 for _, v in columns]
    half = SMOOTH // 2
    best = None
    for c in range(n):
        lo, hi = max(0, c - half), min(n, c + half + 1)
        open_ = sum(vals[lo:hi]) / (hi - lo)
        angle = float(columns[c][0])
        pen = 0.0
        for age, past in enumerate(reversed(memory)):
            near = _circle(here_deg + angle, past + 180.0)
            if near < SAME_DEG:
                pen = max(pen, PENALTY * (1.0 - near / SAME_DEG) * (1.0 - age / (MEMORY + 1)))
        score = open_ * (1.0 - pen) * (1.0 + HAND_BIAS * hand * math.sin(math.radians(angle)))
        if best is None or score > best[0]:
            best = (score, angle, open_)
    if best is None or best[2] < OPEN_MIN:
        return None
    return best[1]


class FloorAim:
    """걷기 한 걸음 앞에서 트인 새 방향으로 돈다. 보내면 SUCCESS, 보낼 수 없으면 FAILURE."""

    def __init__(self) -> None:
        self._memory: deque = deque(maxlen=MEMORY)     # 몸 방위(도, 시점 이동 누적값 기준)
        self._flip = 1
        self._hand = 1
        self._seg = None
        self._sent_ns = 0

    def start(self, ctx) -> None:
        pass

    def tick(self, ctx) -> Status:
        card = ctx.services.get('card')
        total = getattr(ctx.actuator, 'look_dx_total', None)
        per_deg = _units_per_degree(card)
        if not isinstance(total, int) or isinstance(total, bool) or per_deg <= 0:
            return Status.FAILURE
        here = total / per_deg
        state = ctx.snap.get('upper_escape')
        hand = state.get('hand') if isinstance(state, dict) and state.get('hand') in (1, -1) else 1
        seg = state.get('seg') if isinstance(state, dict) else None
        if hand != self._hand or (isinstance(seg, int) and isinstance(self._seg, int) and seg < self._seg):
            self._hand = hand                          # 손을 바꿨거나(floor_explore_switch) 벗어나기가 다시 시작됐다: 가 본 방위 기억을 비운다
            self._memory.clear()
        self._seg = seg
        angle = None
        view = ctx.snap.get('view')
        if isinstance(view, dict) and isinstance(view.get('t_ns'), int):
            age = (ctx.now_ns - view['t_ns']) / 1e6
            if -200.0 <= age <= VIEW_MAX_AGE_MS and view['t_ns'] <= self._sent_ns:
                return Status.SUCCESS                   # 마지막으로 돌린 뒤에 찍힌 프레임이 아니다: 낡은 방향으로 고르지 않고 걷는다
            columns = columns_from_view(view) if -200.0 <= age <= VIEW_MAX_AGE_MS else []
            if columns:
                angle = choose_heading(columns, here, list(self._memory), self._hand)
                if angle is None:
                    self._flip = -self._flip
                    angle = self._flip * BLOCKED_TURN_DEG
                return self._turn(ctx, here, angle, per_deg)
        self._flip = -self._flip
        return self._turn(ctx, here, self._flip * NO_VIEW_TURN_DEG, per_deg)

    def _turn(self, ctx, here: float, angle: float, per_deg: float) -> Status:
        """angle도 돌린다. 못 보내도 걷기는 이어 가도록 SUCCESS(기억엔 적지 않는다). 걷기 직전 방위 here를 가 본 방위로 적는다."""
        if _send_look(ctx, int(round(angle * per_deg))):
            self._memory.append(here)
            self._sent_ns = ctx.now_ns
        return Status.SUCCESS

    def halt(self, ctx) -> None:
        pass


def register_floor_leaves(registry: Registry) -> None:
    registry.register_action('floor_aim', FloorAim)
