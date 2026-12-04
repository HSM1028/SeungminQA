"""미니맵 경로를 따라가는 BT 잎 follow_minimap_route.

지각이 내는 신호(snap['obs'].signals의 route_visible, route_bearing)를 읽어 시점을 돌리고 앞으로 걷는다.
조향 규칙은 RouteSteer에 있고(입력을 보내지 않는다), 잎은 그 결과를 입력으로 바꾼다.
갈래 신호 route_branches(후보 각도 목록)가 오면 두 관측 사이 지도 회전을 갈래 묶음 전체로 추정해 따르던 갈래를 계속 따른다
(미니맵은 시점과 함께 돌아 탐지기의 주 갈래가 회전마다 바뀌어도 좌우로 떨지 않는다. 자기 회전량은 쓰지 않는다).
관측 한 장에 한 번만 움직인다(같은 frame_id로는 다시 돌지 않는다). 막힘은 이 잎이 다루지 않고 BT의 stuck 가지가 맡는다.
서비스(ctx.services): card, route_stats(dict, 없으면 통계를 적지 않는다).
"""
from __future__ import annotations

import math
from numbers import Real
from typing import NamedTuple, Optional

from agent.bt.registry import HOLD_LEASE_MS, Registry
from agent.contracts import MAX_MOVE, Intent, Status
from agent.runtime.leaves import _key, look_units

SUCCESS, FAILURE, RUNNING = Status.SUCCESS, Status.FAILURE, Status.RUNNING

TURN_DEADZONE_DEG = 4.0
"""이보다 작은 각도는 돌지 않는다. 카드 perception.minimap_route.turn_deadzone_deg가 있으면 그 값을 쓴다(게임마다 겨눌 각도의
흔들림이 다르다. 사이버펑크는 8)."""
TURN_GAIN = 0.5
"""남은 각도의 몇 할을 한 틱에 돌리는가. 캡처 지연 동안 같은 보정을 겹쳐 보내 지나치는 것을 줄인다."""
MAX_TURN_DEG = 30.0
BEHIND_DEG = 150.0
"""이보다 크면 경로가 등 뒤다. +/-180 근처에서 부호가 틀마다 바뀌어 좌우로 흔들리지 않게 직전 회전 방향을 지킨다."""
JUMP_DEG = 35.0
"""직전에 따르던 각도(이번에 돌린 만큼 뺀 예상값 포함)와 이보다 크게 다른 판독은 다른 가지로 본다.
미니맵에 경로와 같은 색의 구역 테두리가 붙으면 탐지기가 두 가지를 번갈아 골라 좌우로 떨었다. 튀는 판독은 따르지 않는다.
45였을 때는 40도쯤 떨어진 두 가지를 같은 가지로 받아 좌우로 떨었다(12-04 실행 151534의 녹화 재생: 뒤집힘 911 → 124)."""
SWITCH_N = 4
"""다른 가지가 이만큼 연달아 서로 맞게 나오면 그쪽으로 바꾼다(경로가 정말 바뀐 경우)."""
RESYNC_MS = 1000.0
"""따르던 각도를 이보다 오래 받아들이지 못했으면 다음 판독을 그대로 받는다."""
MATCH_DEG = 12.0
"""지도 회전을 맞춘 뒤 두 갈래를 같은 갈래로 보는 각도 차."""
MAX_SHIFT_DEG = 45.0
"""두 관측 사이 지도 회전으로 볼 최대 각도. 이보다 크게 돈 것으로 맞추는 가설은 세우지 않는다."""
FORWARD_MAX_DEG = 60.0
SPRINT_MAX_DEG = 20.0


def _diff(a: float, b: float) -> float:
    """두 각도의 차(0~180). +/-180 근처의 부호 바뀜은 차이로 보지 않는다."""
    return abs((a - b + 180.0) % 360.0 - 180.0)


class Steer(NamedTuple):
    turn_deg: float      # 이번에 돌릴 각도(오른쪽 +). 0이면 돌지 않는다
    forward: bool
    sprint: bool


class RouteSteer:
    """경로 각도 판독을 한 걸음의 조향(Steer)으로 바꾼다. 입력을 보내지 않고 시계도 읽지 않는다(시각은 호출자가 준다).

    튀는 판독은 None이다(이번 관측은 돌지도 걷기를 바꾸지도 않는다). 예상 각도는 돌린 각도(도)를 빼서 센다.
    갈래 묶음(branches)이 두 관측 모두 2개 이상이면 묶음끼리 맞춰 지도 회전을 추정하고, 직전에 따르던 갈래가 그 회전 뒤
    어디 있는지로 이번 갈래를 고른다(주 판독과 달라도 된다). 회전 가설은 직전 묶음의 갈래 두 개 이상이 MATCH_DEG 안에서
    맞아야 세운다. 맞추지 못하면 위의 판독 규칙으로 넘어간다.
    맞추는 동안에는 주 판독이 오래 다른 갈래를 가리켜도 바꾸지 않는다(주 판독이 지도 회전마다 갈래를 바꾸던 것이 떨림의
    원인이었다). 따르던 갈래는 묶음에서 사라지거나(경로가 다시 그려짐), 묶음이 하나 이하가 되거나, RESYNC_MS 동안
    받아들이지 못하면(막힘 돌아가기·배회 뒤) 놓는다. 틀린 갈래에 묶였을 때 빠져나오는 길은 BT의 막힘 돌아가기다.
    """

    def __init__(self, deadzone_deg: float = TURN_DEADZONE_DEG) -> None:
        self.deadzone_deg = float(deadzone_deg)  # 이보다 작은 각도는 돌지 않는다
        self._turn_sign = 0                       # 직전 회전 방향(+1 오른쪽, -1 왼쪽)
        self._track: Optional[float] = None       # 따르는 가지의 각도(이번에 돌린 만큼 뺀 예상값)
        self._prev: Optional[float] = None        # 직전에 받아들인 판독(캡처 지연으로 돌린 것이 아직 안 보일 때)
        self._track_ns: Optional[int] = None      # 따르는 가지를 마지막으로 받아들인 시각
        self._cand: list[float] = []              # 따르는 가지와 다른 판독이 연달아 나온 것
        self._set: tuple[float, ...] = ()         # 마지막으로 받아들인 관측의 갈래 묶음
        self.seen = 0
        self.accepted = 0
        self.jumps = 0
        self.switches = 0
        self.alt = 0                              # 받아들인 조향 가운데 주 판독과 다른 갈래를 따른 수

    def step(self, bearing_deg: float, t_ns: int, branches: tuple[float, ...] = ()) -> Optional[Steer]:
        self.seen += 1
        angle = float(bearing_deg)
        picked = self._match_set(t_ns, branches)
        if picked is not None:
            self.accepted += 1
            if _diff(picked, angle) > 1e-6:
                self.alt += 1
            self._cand = []
            self._prev = picked
            self._track_ns = t_ns
            self._set = tuple(branches)
            return self._steer_to(picked)
        if not self._accept(angle, t_ns):
            return None
        self.accepted += 1
        self._set = tuple(branches)
        return self._steer_to(angle)

    def _match_set(self, t_ns: int, branches: tuple[float, ...]) -> Optional[float]:
        """직전 묶음과 이번 묶음을 맞춰 지도 회전을 추정하고, 따르던 갈래가 이번 묶음 어디 있는지 돌려준다. 못 맞추면 None."""
        fresh = self._track is None or (t_ns - self._track_ns) / 1e6 > RESYNC_MS
        if fresh or len(self._set) < 2 or len(branches) < 2 or self._prev is None:
            return None
        best = None
        for p in self._set:
            for c in branches:
                shift = (c - p + 180.0) % 360.0 - 180.0
                if abs(shift) > MAX_SHIFT_DEG:
                    continue
                miss = [min(_diff(q + shift, x) for x in branches) for q in self._set]
                if sum(m <= MATCH_DEG for m in miss) < 2:    # 갈래 한 쌍이 우연히 맞는 가설은 회전으로 보지 않는다
                    continue
                cost = sum(min(m, MATCH_DEG) for m in miss)
                key = (cost, abs(shift))
                if best is None or key < best[0]:
                    best = (key, shift)
        if best is None:
            return None
        expected = self._prev + best[1]
        picked = min(branches, key=lambda x: _diff(x, expected))
        return picked if _diff(picked, expected) <= MATCH_DEG else None

    def _steer_to(self, angle: float) -> Steer:
        """받아들인 각도를 한 걸음의 조향으로 바꾸고 따르는 각도(_track)를 갱신한다."""
        if abs(angle) > BEHIND_DEG and self._turn_sign:
            angle = self._turn_sign * abs(angle)
        if abs(angle) > self.deadzone_deg:
            turn = max(-MAX_TURN_DEG, min(MAX_TURN_DEG, angle * TURN_GAIN))
            self._turn_sign = 1 if turn > 0 else -1
            self._track = angle - turn
        else:
            turn = 0.0
            self._track = angle
        return Steer(turn, abs(angle) < FORWARD_MAX_DEG, abs(angle) < SPRINT_MAX_DEG)

    def _accept(self, angle: float, t_ns: int) -> bool:
        """이번 판독을 따르는가. 따르던 가지와 맞거나, 다른 가지가 SWITCH_N번 연달아 서로 맞게 나왔으면 True."""
        fresh = self._track is None or (t_ns - self._track_ns) / 1e6 > RESYNC_MS
        near = fresh or any(_diff(angle, ref) <= JUMP_DEG for ref in (self._track, self._prev) if ref is not None)
        if not near:
            self.jumps += 1
            if self._cand and _diff(angle, self._cand[-1]) > JUMP_DEG:
                self._cand = []
            self._cand.append(angle)
            if len(self._cand) < SWITCH_N:
                return False
            self.switches += 1
        self._cand = []
        self._prev = angle
        self._track_ns = t_ns
        return True


STAT_KEYS = ('obs', 'accepted', 'jumps', 'switches', 'alt', 'moves')


def _bump(stats, name: str, n: int = 1) -> None:
    if isinstance(stats, dict):
        stats[name] = stats.get(name, 0) + n


def _branches(raw) -> tuple[float, ...]:
    """route_branches 신호를 갈래 각도 튜플로 거른다. list·tuple이 아니면 빈 튜플, 원소는 bool이 아닌 유한한 숫자만 남긴다."""
    if not isinstance(raw, (list, tuple)):
        return ()
    return tuple(float(x) for x in raw if not isinstance(x, bool) and isinstance(x, Real) and math.isfinite(x))


class FollowMinimapRoute:
    """미니맵 경로를 따라 걷는다. ms가 지나면 SUCCESS(키는 떼지 않는다. 다음 틱에 다시 시작하므로 끊기지 않는다).

    관측은 snap['obs'] 하나만 읽는다. 경로가 안 보이거나 각도가 없거나 전진 조작이 없으면 FAILURE이고 입력은 보내지 않는다
    (누르고 있던 키를 떼는 것만 한다). 게임 상태가 gameplay가 아닌 관측은 소비만 하고 move·hold 없이 RUNNING이다
    (누르고 있던 키는 뗀다).
    같은 관측(frame_id)으로는 시점을 한 번만 돌린다. 걷기 hold는 틱마다 갱신한다: 마지막으로 받아들인 조향의
    걷기 상태(전진·달리기 누름 여부)를 기억해 두고, 새 조향이 없는 틱(같은 관측, 튀는 판독)에도 그 상태의 hold를
    다시 보낸다(임대 갱신. 튀는 판독은 걷기 상태를 바꾸지도 release하지도 않는다). 기억은 halt, FAILURE,
    gameplay가 아닌 관측에서 키를 뗄 때 함께 지우고, 지운 뒤에는 새 조향을 받아들일 때까지 hold를 보내지 않는다.
    조향 상태와 마지막 관측 기록은 halt를 거쳐도 남긴다(낡은 조향 상태는 RESYNC_MS가 정리한다).
    보내기가 거절되면 전진·달리기를 떼고 FAILURE.
    신호 combat이 True(bool)인 관측에서 받아들인 조향이 전진이면 각도와 무관하게 달리기도 누른다(전투 지역을 달려서 지나간다).
    갈래 신호 route_branches가 list나 tuple이면 숫자(bool 아님, 유한)인 원소만 갈래 묶음으로 쓴다. 그 밖의 값은 묶음 없음이고
    갈래 신호 때문에 FAILURE를 내지 않는다.
    통계(services['route_stats']가 dict일 때): obs(소비한 새 관측 수), accepted, jumps, switches,
    alt(받아들인 조향 가운데 주 판독과 다른 갈래를 따른 수), moves.
    """

    def __init__(self, ms: float = 20_000) -> None:
        self.ms = ms
        self._steer = RouteSteer()
        self._last_frame_id: Optional[int] = None
        self._forward: Optional[str] = None
        self._sprint: Optional[str] = None
        self._pressed = False                         # 누른 키가 있을 수 있다(release할 때만 지운다)
        self._walk: Optional[tuple[bool, bool]] = None   # 마지막으로 받아들인 조향의 (전진, 달리기)
        self._t0 = 0

    def start(self, ctx) -> None:
        spec = ctx.services['card'].minimap_route() or {}
        dz = spec.get('turn_deadzone_deg')
        self._steer.deadzone_deg = TURN_DEADZONE_DEG if dz is None else float(dz)
        self._forward = _key(ctx, 'forward')
        self._sprint = _key(ctx, 'sprint')
        self._t0 = ctx.now_ns

    def tick(self, ctx) -> Status:
        obs = ctx.snap.get('obs')
        signals = getattr(obs, 'signals', None) or {}
        bearing = signals.get('route_bearing')
        if (not signals.get('route_visible') or isinstance(bearing, bool) or not isinstance(bearing, Real)
                or not math.isfinite(bearing) or self._forward is None):
            return self._fail(ctx)
        stats = ctx.services.get('route_stats')
        if isinstance(stats, dict):
            for name in STAT_KEYS:
                stats.setdefault(name, 0)
        steer = None
        if obs.frame_id != self._last_frame_id:
            self._last_frame_id = obs.frame_id
            _bump(stats, 'obs')
            if ctx.services['card'].state_class(obs.state) != 'gameplay':
                self._stop(ctx)
                return self._running(ctx)
            jumps, switches, alt = self._steer.jumps, self._steer.switches, self._steer.alt
            steer = self._steer.step(bearing, obs.t_ns, _branches(signals.get('route_branches')))
            _bump(stats, 'jumps', self._steer.jumps - jumps)
            _bump(stats, 'switches', self._steer.switches - switches)
            _bump(stats, 'alt', self._steer.alt - alt)
        if steer is not None:
            _bump(stats, 'accepted')
            if signals.get('combat') is True and steer.forward:
                steer = steer._replace(sprint=True)        # 전투 중에는 걷는 동안 달려서 지나간다(각도와 무관)
            self._walk = (steer.forward, steer.sprint)
            ok = self._send(ctx, steer, stats)
        else:
            ok = self._renew(ctx)
        if not ok:
            self._release(ctx)
            return FAILURE
        return self._running(ctx)

    def halt(self, ctx) -> None:
        self._release(ctx)

    def _running(self, ctx) -> Status:
        return SUCCESS if (ctx.now_ns - self._t0) / 1e6 >= self.ms else RUNNING

    def _send(self, ctx, steer: Steer, stats) -> bool:
        card = ctx.services['card']
        if steer.turn_deg:
            dx = max(-MAX_MOVE, min(MAX_MOVE, look_units(card, steer.turn_deg)))
            if not ctx.actuator.send(Intent('move', dx=dx, tag='route')):
                return False
            _bump(stats, 'moves')
        return self._walk_inputs(ctx, steer.forward, steer.sprint, True)

    def _renew(self, ctx) -> bool:
        """새 조향이 없는 틱: 기억한 걷기 상태의 hold만 다시 보낸다. 기억이 없으면 아무것도 보내지 않는다."""
        if self._walk is None:
            return True
        return self._walk_inputs(ctx, *self._walk, False)

    def _walk_inputs(self, ctx, forward: bool, sprint: bool, releases: bool) -> bool:
        """전진·달리기를 on이면 hold, 아니면(releases일 때만) release한다. hold가 거절되면 False."""
        for key, on, tag in ((self._forward, forward, 'forward'), (self._sprint, sprint, 'sprint')):
            if key is None:
                continue
            if on:
                self._pressed = True
                if not ctx.actuator.send(Intent('hold', key=key, ms=HOLD_LEASE_MS, tag=tag)):
                    return False
            elif releases:
                ctx.actuator.send(Intent('release', key=key, tag=tag))
        return True

    def _fail(self, ctx) -> Status:
        self._stop(ctx)
        return FAILURE

    def _stop(self, ctx) -> None:
        """누르고 있던 키가 있으면 떼고 걷기 상태 기억을 지운다."""
        if self._pressed:
            self._release(ctx)
        self._walk = None

    def _release(self, ctx) -> None:
        for key, tag in ((self._forward, 'forward'), (self._sprint, 'sprint')):
            if key is not None:
                ctx.actuator.send(Intent('release', key=key, tag=tag))
        self._pressed = False
        self._walk = None


def register_route_leaves(registry: Registry) -> None:
    registry.register_action('follow_minimap_route', FollowMinimapRoute)
