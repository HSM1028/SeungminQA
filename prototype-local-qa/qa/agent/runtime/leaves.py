"""런타임이 더하는 BT 잎. 게임 카드의 조작 이름으로 움직이고, 월드모델의 경로를 따라간다.

서비스(ctx.services): card, world, expect, slm, subtrees.
"""
from __future__ import annotations

from typing import Any, Optional

from agent.bt.registry import HOLD_LEASE_MS, Registry
from agent.contracts import Intent, Status

SUCCESS, FAILURE, RUNNING = Status.SUCCESS, Status.FAILURE, Status.RUNNING

DEFAULT_TAP_MS = 80


def _key(ctx, name: str) -> Optional[str]:
    card = ctx.services.get('card')
    control = card.control(name) if card is not None else None
    return control.get('key') if control else None


def noop(ctx) -> Status:
    """아무것도 하지 않는다. 기다리는 것이 맞는 상태(로딩 등)의 기본 행동."""
    return SUCCESS


def control(ctx, name: str, ms: Optional[float] = None) -> Status:
    """게임 카드의 조작을 한 번 누른다. 그 게임에 없는 조작이면 FAILURE."""
    card = ctx.services.get('card')
    spec = card.control(name) if card is not None else None
    if not spec or not spec.get('key'):
        return FAILURE
    hold_ms = int(ms if ms is not None else spec.get('ms', DEFAULT_TAP_MS))
    return SUCCESS if ctx.actuator.send(Intent('tap', key=spec['key'], ms=hold_ms, tag=name)) else FAILURE


def has_control(ctx, name: str) -> bool:
    return _key(ctx, name) is not None


def look(ctx, dx: int, dy: int = 0) -> Status:
    """시점을 돌린다(마우스 상대 이동)."""
    return SUCCESS if ctx.actuator.send(Intent('move', dx=int(dx), dy=int(dy), tag='look')) else FAILURE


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


class FollowPath:
    """월드모델의 전이 경로를 따라 cls 부류의 상태로 간다.

    한 전이의 매크로를 실행하고, 기대한 상태가 될 때까지 기다린다. 기한(expect_ms)이 지나면 FAILURE.
    기대 추적기에 알려서, 전이가 일어나지 않으면 expectation_violation이 남는다.
    """

    def __init__(self, cls: str) -> None:
        self.cls = cls
        self._tr: Optional[dict] = None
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
    registry.register_condition('has_control', has_control)
    registry.register_action('noop', noop, instant=True)
    registry.register_action('control', control, instant=True)
    registry.register_action('look', look, instant=True)
    registry.register_action('ask_slm', ask_slm, instant=True)
    registry.register_action('hold_control', HoldControl)
    registry.register_action('follow_path', FollowPath)
    registry.register_action('run_plan', RunPlan)
