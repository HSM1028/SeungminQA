"""런타임이 더하는 BT 잎. 게임 카드의 조작 이름으로 움직이고, 월드모델의 경로를 따라간다.

서비스(ctx.services): card, world, expect, slm, subtrees.
"""
from __future__ import annotations

import random
from typing import Any, Optional

from agent.bt.registry import HOLD_LEASE_MS, Registry
from agent.contracts import MAX_MOVE, Intent, Status
from agent.world.spatial import BLOCKED, OPEN, bearing

SUCCESS, FAILURE, RUNNING = Status.SUCCESS, Status.FAILURE, Status.RUNNING

DEFAULT_TAP_MS = 80
DEFAULT_LOOK = 200
"""시점 보정값이 없을 때 45도로 치는 마우스 단위."""


def _key(ctx, name: str) -> Optional[str]:
    card = ctx.services.get('card')
    control = card.control(name) if card is not None else None
    return control.get('key') if control else None


def look_units(card, degrees: float) -> int:
    """degrees만큼 돌리는 마우스 단위. 게임 카드에 보정값(look.units_per_degree)이 없으면 기본값을 쓴다."""
    look = (card.control('look') if card is not None else None) or {}
    per_degree = look.get('units_per_degree')
    return int(degrees * per_degree) if per_degree else int(DEFAULT_LOOK * degrees / 45)


def noop(ctx) -> Status:
    """아무것도 하지 않는다. 기다리는 것이 맞는 상태(로딩 등)의 기본 행동."""
    return SUCCESS


def control(ctx, name: str, ms: Optional[float] = None) -> Status:
    """게임 카드의 조작을 한 번 누른다. 그 게임에 없는 조작이면 FAILURE."""
    card = ctx.services.get('card')
    spec = card.control(name) if card is not None else None
    if not spec or not spec.get('key'):
        return FAILURE
    if name == 'jump' and ctx.services.get('subgoal_monitor') is not None:
        bb = getattr(ctx, 'bb', None)
        stuck_now = bool((bb is not None and callable(getattr(bb, 'get', None)) and bb.get('stuck') is True)
                         or ctx.snap.get('stuck') is True)
        if stuck_now:
            from agent.world.subgoal_memory import depth_open_sectors
            d = depth_open_sectors(ctx.snap.get('view'), now_ns=ctx.now_ns)
            if d is not None and d.ceiling_close >= 0.88:
                return SUCCESS
    hold_ms = int(ms if ms is not None else spec.get('ms', DEFAULT_TAP_MS))
    return SUCCESS if ctx.actuator.send(Intent('tap', key=spec['key'], ms=hold_ms, tag=name)) else FAILURE


def has_control(ctx, name: str) -> bool:
    return _key(ctx, name) is not None


def _send_look(ctx, dx: int, dy: int = 0) -> bool:
    """시점 이동을 보낸다. 가로가 한 번에 보낼 수 있는 크기(MAX_MOVE)를 넘으면 나눠 보낸다.

    1도당 단위가 큰 게임에서는 180도 같은 큰 회전이 MAX_MOVE를 넘어 통째로 거절된다."""
    dx = int(dx)
    while abs(dx) > MAX_MOVE:
        step = MAX_MOVE if dx > 0 else -MAX_MOVE
        if not ctx.actuator.send(Intent('move', dx=step, dy=0, tag='look')):
            return False
        dx -= step
    return bool(ctx.actuator.send(Intent('move', dx=dx, dy=int(dy), tag='look')))


def look(ctx, dx: int, dy: int = 0) -> Status:
    """시점을 돌린다(마우스 상대 이동)."""
    return SUCCESS if _send_look(ctx, dx, dy) else FAILURE


def ask_slm(ctx, kind: str) -> Status:
    """SLM에 묻는다. 기다리지 않는다. 요청을 넣었으면 SUCCESS."""
    bridge = ctx.services.get('slm')
    if bridge is None:
        return FAILURE
    return SUCCESS if bridge.ask(kind, ctx) else FAILURE


class HoldControl:
    """게임 카드의 조작을 ms 동안 누른다. 끝나거나 선점되면 뗀다."""

    def __init__(self, name: str, ms: float) -> None:
        self.name = name
        self.ms = ms
        self._key: Optional[str] = None
        self._t0 = 0

    def start(self, ctx) -> None:
        self._key = _key(ctx, self.name)
        self._t0 = ctx.now_ns

    def tick(self, ctx) -> Status:
        if self._key is None:
            return FAILURE
        elapsed_ms = (ctx.now_ns - self._t0) / 1e6
        if elapsed_ms >= self.ms:
            self._release(ctx)
            return SUCCESS
        lease = max(1, min(HOLD_LEASE_MS, int(self.ms - elapsed_ms)))
        if not ctx.actuator.send(Intent('hold', key=self._key, ms=lease, tag=self.name)):
            self._release(ctx)
            return FAILURE
        return RUNNING

    def halt(self, ctx) -> None:
        self._release(ctx)

    def _release(self, ctx) -> None:
        if self._key is not None:
            ctx.actuator.send(Intent('release', key=self._key, tag=self.name))


class TurnAway:
    """막힌 쪽에서 벗어나게 시점을 min_deg~max_deg 사이로 돌린다. 한 틱에 끝난다.

    직전 회전에서 same_dir_ms 안에 다시 불리면 같은 방향으로 돈다(구석에서 좌우로 흔들리지 않게).
    그보다 오래됐으면 방향을 새로 뽑는다. 난수는 세션 시드(ctx.services['seed'])에서 나온다.
    """

    def __init__(self, min_deg: float = 50, max_deg: float = 130, same_dir_ms: float = 3000) -> None:
        self.min_deg, self.max_deg, self.same_dir_ms = float(min_deg), float(max_deg), float(same_dir_ms)
        self._rng: Optional[random.Random] = None
        self._dir = 1
        self._last_ns: Optional[int] = None

    def start(self, ctx) -> None:
        if self._rng is None:
            self._rng = random.Random(f"turn_away:{ctx.services.get('seed', 0)}")

    def tick(self, ctx) -> Status:
        if self._last_ns is None or (ctx.now_ns - self._last_ns) / 1e6 > self.same_dir_ms:
            self._dir = self._rng.choice((-1, 1))
        degrees = self._rng.uniform(self.min_deg, self.max_deg)
        self._last_ns = ctx.now_ns
        dx = self._dir * look_units(ctx.services.get('card'), degrees)
        return SUCCESS if _send_look(ctx, dx) else FAILURE

    def halt(self, ctx) -> None:
        pass


class ExploreUnvisited:
    """지도(services['map'])에서 안 가 본 쪽을 골라 그쪽으로 걷는다. 지도와 자세는 다른 곳이 틱마다 갱신한다.

    hop은 고른 목표 하나를 향해 가는 한 구간이다. 지도의 현재 노드가 바뀌면(here) 또는 목표 노드에 닿으면(path)
    끝나고 새로 고른다. 막힘 신호가 새로 서거나 hop_ms가 지나면 실패다(path면 그 간선을 막는다).
    연속 2회 실패하면 FAILURE, ms가 지나면 SUCCESS. 크게 돌 때는 키를 떼고 돈다(걸으며 돌면 위치 추정이 틀어진다).
    """

    MAX_FAILS = 2
    WALK_TURN_DEG = 45.0
    """전진 중에 이보다 크게 돌아야 하면 먼저 키를 뗀다."""

    WALK_MARK_MS = 300
    """이 hop에서 이만큼은 걸은 뒤에 노드를 벗어나야 고른 칸을 열림으로 적는다. 위치는 프레임이 올 때
    한두 틱 늦게 더해져서, 방향을 새로 고른 직후에 앞 구간의 이동으로 노드를 벗어난 것처럼 보일 수 있다."""

    def __init__(self, ms: float = 15000, hop_ms: float = 5000, turn_tol_deg: float = 25) -> None:
        self.ms = ms
        self.hop_ms = hop_ms
        self.turn_tol_deg = turn_tol_deg
        self._pressed: Optional[str] = None   # 전진 키를 눌러 둔 상태면 그 키
        self._reset(0)

    def _reset(self, now_ns: int) -> None:
        self._t0 = now_ns
        self._hop = None
        self._origin: Optional[int] = None
        self._hop_t0 = 0
        self._walk_t0: Optional[int] = None   # 이 hop에서 처음 전진 키를 누른 시각
        self._prev_blocked = False
        self._fails = 0

    def start(self, ctx) -> None:
        self._pressed = None
        self._reset(ctx.now_ns)

    def tick(self, ctx) -> Status:
        smap, pose, key = ctx.services.get('map'), ctx.snap.get('pose'), _key(ctx, 'forward')
        if smap is None or pose is None or key is None:
            self._release(ctx)
            return FAILURE
        if (ctx.now_ns - self._t0) / 1e6 >= self.ms:
            self._release(ctx)
            return SUCCESS
        blocked = bool(ctx.snap.get('blocked'))
        rising = blocked and not self._prev_blocked
        self._prev_blocked = blocked
        if self._hop is not None:
            cur = smap.current
            cur_id = cur.id if cur is not None else None
            if cur_id is not None and (cur_id == self._hop.node if self._hop.mode == 'path'
                                       else cur_id != self._origin):
                self._done(smap, ctx.now_ns)
            elif rising or (ctx.now_ns - self._hop_t0) / 1e6 >= self.hop_ms:
                return self._fail_hop(ctx, smap)
        if self._hop is None:
            target = smap.choose(pose, ctx.now_ns)
            if target is None:
                self._release(ctx)
                return FAILURE
            cur = smap.current
            self._hop, self._origin = target, (cur.id if cur is not None else None)
            self._hop_t0, self._prev_blocked, self._walk_t0 = ctx.now_ns, blocked, None
            ctx.emit('bt', 'explore_target', {'mode': target.mode, 'node': target.node,
                                              'dir': target.dir, 'goal': target.goal})
        if self._hop.mode == 'here':
            want = self._hop.heading
        else:
            nxt = smap.node(self._hop.node)
            if nxt is None:
                return self._fail_hop(ctx, smap)
            want = bearing(pose.x, pose.z, nxt.x, nxt.z)
        err = (want - pose.yaw + 180.0) % 360.0 - 180.0
        if abs(err) > self.turn_tol_deg:
            if self._pressed is not None and abs(err) > self.WALK_TURN_DEG:
                self._release(ctx)
                return RUNNING
            dx = max(-MAX_MOVE, min(MAX_MOVE, look_units(ctx.services.get('card'), err)))
            if not ctx.actuator.send(Intent('move', dx=dx, dy=0, tag='look')):
                self._release(ctx)
                return FAILURE
            return RUNNING
        if not ctx.actuator.send(Intent('hold', key=key, ms=HOLD_LEASE_MS, tag='forward')):
            self._release(ctx)
            return FAILURE
        self._pressed = key
        if self._walk_t0 is None:
            self._walk_t0 = ctx.now_ns
        return RUNNING

    def halt(self, ctx) -> None:
        self._release(ctx)
        self._hop = None

    def _done(self, smap, now_ns: int) -> None:
        if self._walk_t0 is not None and (now_ns - self._walk_t0) / 1e6 >= self.WALK_MARK_MS:
            self._mark(smap, OPEN)
        self._fails = 0
        self._hop = None

    def _mark(self, smap, state: str) -> None:
        """지금 노드에서 고른 칸(here)의 결과를 지도에 적는다. 같은 칸을 다시 고르지 않게 한다."""
        if self._hop.mode == 'here' and self._origin is not None:
            smap.set_dir(self._origin, self._hop.dir, state)

    def _fail_hop(self, ctx, smap) -> Status:
        if self._hop.mode == 'path':
            smap.fail_edge(self._origin, self._hop.node, ctx.now_ns)
        self._mark(smap, BLOCKED)
        self._release(ctx)
        self._hop = None
        self._fails += 1
        return FAILURE if self._fails >= self.MAX_FAILS else RUNNING

    def _release(self, ctx) -> None:
        if self._pressed is not None:
            ctx.actuator.send(Intent('release', key=self._pressed, tag='forward'))
            self._pressed = None


class FollowPath:
    """월드모델의 전이 경로를 따라 cls 부류의 상태로 간다.

    한 전이의 매크로를 실행하고, 기대한 상태가 될 때까지 기다린다. 기한(expect_ms)이 지나면 FAILURE.
    매크로는 전이를 잡은 상태에서만 이어 간다. 믿음이 출발도 도착도 아닌 상태로 바뀌면 남은 단계를 버리고
    그 상태에서 경로를 다시 잡는다.
    기대 추적기에 알려서, 전이가 일어나지 않으면 expectation_violation이 남는다.
    """

    def __init__(self, cls: str) -> None:
        self.cls = cls
        self._tr: Optional[dict] = None
        self._from: Optional[str] = None         # 전이를 잡을 때의 상태
        self._steps: list[dict] = []
        self._i = 0
        self._next_ns = 0
        self._armed_ns = 0
        self._held: set[str] = set()

    def start(self, ctx) -> None:
        self._tr = None
        self._held.clear()

    def tick(self, ctx) -> Status:
        card, world = ctx.services.get('card'), ctx.services.get('world')
        belief = ctx.snap.get('belief')
        if card is None or world is None or belief is None:
            return FAILURE
        if card.state_class(belief.state) == self.cls:
            self._release(ctx)
            return SUCCESS
        if self._tr is None:
            path = world.path_to_class(belief.state, self.cls)
            if not path:
                return FAILURE
            self._tr = path[0]
            self._from = belief.state
            self._steps = list(self._tr.get('macro') or [])
            self._i = 0
            self._next_ns = ctx.now_ns
            self._armed_ns = ctx.now_ns
            tracker = ctx.services.get('expect')
            if tracker is not None:
                tracker.arm(belief.state, self._tr['action'], ctx.now_ns)
        if belief.state == self._tr['to']:
            self._tr = None                      # 한 칸 왔다. 다음 틱에 다음 전이를 잡는다
            return RUNNING
        if belief.state != self._from:
            self._release(ctx)                   # 출발 상태도 도착 상태도 아니다. 남은 단계를 보내지 않는다
            self._tr = None                      # (다른 화면에 클릭·키가 들어간다) 다음 틱에 지금 상태에서 다시 잡는다
            return RUNNING
        if (ctx.now_ns - self._armed_ns) / 1e6 > self._tr['expect_ms']:
            self._release(ctx)
            self._tr = None
            return FAILURE
        while self._i < len(self._steps) and ctx.now_ns >= self._next_ns:
            if not self._run_step(ctx, self._steps[self._i]):
                self._release(ctx)
                self._tr = None
                return FAILURE
            self._i += 1
        return RUNNING

    def _run_step(self, ctx, step: dict) -> bool:
        wait_ms = 0.0
        ok = True
        if 'tap' in step:
            ms = int(step.get('ms', DEFAULT_TAP_MS))
            ok = ctx.actuator.send(Intent('tap', key=step['tap'], ms=ms, tag='macro'))
            wait_ms = ms + 50
        elif 'hold' in step:
            ms = int(step.get('ms', 0))
            ok = ctx.actuator.send(Intent('hold', key=step['hold'], ms=ms, tag='macro'))
            self._held.add(step['hold'])
            wait_ms = ms
        elif 'wait' in step:
            wait_ms = float(step['wait'])
        elif 'point' in step:
            x, y = step['point']
            ok = ctx.actuator.send(Intent('point', x=float(x), y=float(y), tag='macro'))
            wait_ms = 50
        elif 'move' in step:
            dx, dy = step['move']
            ok = ctx.actuator.send(Intent('move', dx=int(dx), dy=int(dy), tag='macro'))
            wait_ms = 50
        self._next_ns = ctx.now_ns + int(wait_ms * 1e6)
        return ok

    def halt(self, ctx) -> None:
        self._release(ctx)
        self._tr = None

    def _release(self, ctx) -> None:
        for key in sorted(self._held):
            ctx.actuator.send(Intent('release', key=key, tag='macro'))
        self._held.clear()


class RunPlan:
    """검증을 통과해 채택된 SLM 계획(bb.plan)의 서브트리를 차례로 실행한다. 끝나면 계획을 비운다."""

    def __init__(self) -> None:
        self._nodes: list[Any] = []
        self._i = 0
        self._version: Any = None

    def start(self, ctx) -> None:
        plan = ctx.snap.get('plan') or {}
        cache = ctx.services.get('subtrees')
        names = list(plan.get('subtrees') or [])
        self._version = plan.get('version')
        self._nodes = [cache.get(n) for n in names] if cache is not None else []
        self._i = 0

    def tick(self, ctx) -> Status:
        plan = ctx.snap.get('plan') or {}
        if not self._nodes or any(n is None for n in self._nodes) or plan.get('version') != self._version:
            self._halt_current(ctx)
            self._finish(ctx)
            return FAILURE
        while self._i < len(self._nodes):
            status = self._nodes[self._i].tick(ctx)
            if status is RUNNING:
                return RUNNING
            if status is FAILURE:
                self._finish(ctx)
                return FAILURE
            self._i += 1
        self._finish(ctx)
        return SUCCESS

    def halt(self, ctx) -> None:
        """선점되거나 시간 제한에 걸렸다. 잡고 있던 것을 놓고 계획을 버린다(같은 계획을 되풀이하지 않게)."""
        self._halt_current(ctx)
        self._finish(ctx)

    def _halt_current(self, ctx) -> None:
        if self._i < len(self._nodes) and self._nodes[self._i] is not None:
            self._nodes[self._i].halt(ctx)

    def _finish(self, ctx) -> None:
        for node in self._nodes:
            if node is not None:
                node.reset()
        ctx.bb.set('plan', None)


def register_runtime_leaves(registry: Registry) -> None:
    from agent.runtime.explore import ExploreVisual     # explore가 이 모듈을 가져오므로 늦게 가져온다
    registry.register_condition('has_control', has_control)
    registry.register_action('noop', noop, instant=True)
    registry.register_action('control', control, instant=True)
    registry.register_action('look', look, instant=True)
    registry.register_action('ask_slm', ask_slm, instant=True)
    registry.register_action('hold_control', HoldControl)
    registry.register_action('turn_away', TurnAway)
    registry.register_action('explore_unvisited', ExploreUnvisited)
    registry.register_action('explore_visual', ExploreVisual)
    registry.register_action('follow_path', FollowPath)
    registry.register_action('run_plan', RunPlan)
