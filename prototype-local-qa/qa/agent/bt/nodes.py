"""행동 트리 노드. 틱은 sleep·I/O·time.* 없이 ctx.now_ns만 쓴다.

상태 표시: 노드의 status는 마지막 틱 결과이고 None은 쉬는 중이다.
halt는 RUNNING이던 노드에만 효력이 있다.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from agent.contracts import Actuator, Blackboard, Emit, Status, null_emit

RUNNING = Status.RUNNING
SUCCESS = Status.SUCCESS
FAILURE = Status.FAILURE

_NS_PER_MS = 1_000_000


@dataclass
class TickContext:
    """틱 한 번의 입력. snap은 틱 시작 때 한 번 찍은 bb.snapshot()이다."""
    bb: Blackboard
    snap: dict
    now_ns: int
    actuator: Actuator
    emit: Emit = null_emit
    services: dict = field(default_factory=dict)


class Node:
    """모든 노드의 바탕. 서브클래스는 _tick(필요하면 _halt, _reset)을 구현한다."""

    children: tuple = ()

    def __init__(self, name: Optional[str] = None) -> None:
        self.name = name or type(self).__name__
        self.status: Optional[Status] = None

    def tick(self, ctx: TickContext) -> Status:
        status = self._tick(ctx)
        self.status = status
        return status

    def halt(self, ctx: TickContext) -> None:
        """RUNNING 중에 선점되면 불린다. 잡은 것을 놓고 상태를 비운다."""
        if self.status is RUNNING:
            try:
                self._halt(ctx)
            finally:
                self.status = None

    def reset(self) -> None:
        """내부 상태를 전부 비운다(입력은 건드리지 않는다)."""
        self.status = None
        self._reset()
        for child in self.children:
            child.reset()

    def running_path(self) -> list[str]:
        """RUNNING인 노드 이름을 위에서 아래로(Parallel이면 선위 순회로) 모은다."""
        out: list[str] = []
        self._collect_running(out)
        return out

    def _collect_running(self, out: list[str]) -> None:
        if self.status is RUNNING:
            out.append(self.name)
            for child in self.children:
                child._collect_running(out)

    def _tick(self, ctx: TickContext) -> Status:
        raise NotImplementedError

    def _halt(self, ctx: TickContext) -> None:
        for child in self.children:
            child.halt(ctx)

    def _reset(self) -> None:
        pass


# ---------------------------------------------------------------- 합성 노드

class _Composite(Node):
    # 다음 자식으로 넘어가는 결과. Sequence는 SUCCESS, Fallback은 FAILURE.
    _PASS = SUCCESS

    def __init__(self, children, name: Optional[str] = None) -> None:
        super().__init__(name)
        self.children = tuple(children)


class _Memory(_Composite):
    """기억형. RUNNING이던 자식에서 이어 간다."""

    def __init__(self, children, name: Optional[str] = None) -> None:
        super().__init__(children, name)
        self._idx = 0

    def _tick(self, ctx: TickContext) -> Status:
        i = self._idx
        while i < len(self.children):
            s = self.children[i].tick(ctx)
            if s is RUNNING:
                self._idx = i
                return RUNNING
            if s is not self._PASS:
                self._idx = 0
                return s
            i += 1
        self._idx = 0
        return self._PASS

    def _halt(self, ctx: TickContext) -> None:
        self._idx = 0
        super()._halt(ctx)

    def _reset(self) -> None:
        self._idx = 0


class _Reactive(_Composite):
    """반응형. 매 틱 첫 자식부터 다시 평가하고, 건너뛴 뒤 자식 중 RUNNING이던 것은 halt한다."""

    def _tick(self, ctx: TickContext) -> Status:
        for i, child in enumerate(self.children):
            s = child.tick(ctx)
            if s is not self._PASS:
                for later in self.children[i + 1:]:
                    later.halt(ctx)
                return s
        return self._PASS


class Sequence(_Memory):
    _PASS = SUCCESS


class Fallback(_Memory):
    _PASS = FAILURE


class ReactiveSequence(_Reactive):
    _PASS = SUCCESS


class ReactiveFallback(_Reactive):
    _PASS = FAILURE


class Parallel(_Composite):
    """끝나지 않은 자식을 매 틱 모두 틱한다. 끝난 자식의 결과는 Parallel이 끝날 때까지 기억한다.

    성공 수가 success_threshold 이상이면 SUCCESS, 더는 도달할 수 없으면 FAILURE.
    끝나는 틱에 아직 RUNNING인 자식은 halt한다.
    """

    def __init__(self, children, success_threshold: int, name: Optional[str] = None) -> None:
        super().__init__(children, name)
        self.success_threshold = success_threshold
        self._done: list[Optional[Status]] = [None] * len(self.children)

    def _tick(self, ctx: TickContext) -> Status:
        n = len(self.children)
        if n == 0:
            return SUCCESS
        need = max(1, min(n, self.success_threshold))
        for i, child in enumerate(self.children):
            if self._done[i] is None:
                s = child.tick(ctx)
                if s is not RUNNING:
                    self._done[i] = s
        ok = sum(1 for d in self._done if d is SUCCESS)
        bad = sum(1 for d in self._done if d is FAILURE)
        if ok >= need:
            result = SUCCESS
        elif bad > n - need:
            result = FAILURE
        else:
            return RUNNING
        for child in self.children:
            child.halt(ctx)
        self._done = [None] * n
        return result

    def _halt(self, ctx: TickContext) -> None:
        self._done = [None] * len(self.children)
        super()._halt(ctx)

    def _reset(self) -> None:
        self._done = [None] * len(self.children)


# ---------------------------------------------------------------- 장식 노드

class _Decorator(Node):
    def __init__(self, child: Node, name: Optional[str] = None) -> None:
        super().__init__(name)
        self.child = child
        self.children = (child,)


class Timeout(_Decorator):
    """자식이 ms를 넘게(>) RUNNING이면 자식을 halt하고 FAILURE."""

    def __init__(self, child: Node, ms: float, name: Optional[str] = None) -> None:
        super().__init__(child, name)
        self.ms = ms
        self._t0: Optional[int] = None

    def _tick(self, ctx: TickContext) -> Status:
        if self._t0 is None:
            self._t0 = ctx.now_ns
        if ctx.now_ns - self._t0 > self.ms * _NS_PER_MS:
            self._t0 = None
            self.child.halt(ctx)
            return FAILURE
        s = self.child.tick(ctx)
        if s is not RUNNING:
            self._t0 = None
        return s

    def _halt(self, ctx: TickContext) -> None:
        self._t0 = None
        self.child.halt(ctx)

    def _reset(self) -> None:
        self._t0 = None


class Retry(_Decorator):
    """자식이 FAILURE면 최대 times번(처음 시도 포함)까지 다시 한다.

    시도 사이에는 틱 한 번을 RUNNING으로 보내고 다음 틱에 다시 시도한다.
    """

    def __init__(self, child: Node, times: int, name: Optional[str] = None) -> None:
        super().__init__(child, name)
        self.times = times
        self._attempts = 0

    def _tick(self, ctx: TickContext) -> Status:
        s = self.child.tick(ctx)
        if s is FAILURE:
            self._attempts += 1
            if self._attempts < self.times:
                self.child.reset()
                return RUNNING
            self._attempts = 0
            return FAILURE
        if s is SUCCESS:
            self._attempts = 0
        return s

    def _halt(self, ctx: TickContext) -> None:
        self._attempts = 0
        self.child.halt(ctx)

    def _reset(self) -> None:
        self._attempts = 0


class Cooldown(_Decorator):
    """자식이 끝난(SUCCESS·FAILURE) 뒤 ms 동안은 자식을 틱하지 않고 FAILURE. halt는 쿨다운을 걸지 않는다."""

    def __init__(self, child: Node, ms: float, name: Optional[str] = None) -> None:
        super().__init__(child, name)
        self.ms = ms
        self._until: Optional[int] = None

    def _tick(self, ctx: TickContext) -> Status:
        if self._until is not None and ctx.now_ns < self._until:
            return FAILURE
        s = self.child.tick(ctx)
        if s is not RUNNING:
            self._until = ctx.now_ns + int(self.ms * _NS_PER_MS)
        return s

    def _reset(self) -> None:
        self._until = None


class Inverter(_Decorator):
    def _tick(self, ctx: TickContext) -> Status:
        s = self.child.tick(ctx)
        if s is SUCCESS:
            return FAILURE
        if s is FAILURE:
            return SUCCESS
        return s


class Succeeder(_Decorator):
    def _tick(self, ctx: TickContext) -> Status:
        s = self.child.tick(ctx)
        return RUNNING if s is RUNNING else SUCCESS


class Repeat(_Decorator):
    """자식을 되풀이한다. 자식이 끝나도(SUCCESS·FAILURE) RUNNING을 돌려주고 다음 틱에 다시 시작한다.

    스스로는 끝나지 않는다. Timeout 아래에 두고, 끝내는 조건은 바깥의 Reactive 노드가 맡는다.
    Retry와 달리 자식을 reset하지 않아서 안쪽 Cooldown이 시도 사이에도 유지된다.
    """

    def _tick(self, ctx: TickContext) -> Status:
        self.child.tick(ctx)
        return RUNNING

    def _halt(self, ctx: TickContext) -> None:
        self.child.halt(ctx)


# ---------------------------------------------------------------- 잎 노드

class Condition(Node):
    """fn(ctx, **args) -> bool. RUNNING을 내지 않는다."""

    def __init__(self, condition: str, fn: Callable[..., bool],
                 args: Optional[dict] = None, name: Optional[str] = None) -> None:
        super().__init__(name or condition)
        self.condition = condition
        self.fn = fn
        self.args = dict(args or {})

    def _tick(self, ctx: TickContext) -> Status:
        return SUCCESS if self.fn(ctx, **self.args) else FAILURE


def _instant_status(result: Any) -> Status:
    if isinstance(result, Status):
        if result is RUNNING:
            raise ValueError('instant action must not return RUNNING')
        return result
    if isinstance(result, bool):
        return SUCCESS if result else FAILURE
    raise TypeError(f'instant action must return Status or bool, got {type(result).__name__}')


class Action(Node):
    """즉시형(impl은 함수 fn(ctx, **args))이나 지속형(impl은 클래스, 노드마다 impl(**args) 인스턴스).

    지속형 인스턴스는 start(ctx), tick(ctx) -> Status, halt(ctx)를 가진다.
    첫 틱에는 start 직후 같은 틱에 tick까지 부른다.
    """

    def __init__(self, action: str, impl: Callable[..., Any], instant: bool = False,
                 args: Optional[dict] = None, name: Optional[str] = None) -> None:
        super().__init__(name or action)
        self.action = action
        self.instant = instant
        self.args = dict(args or {})
        self._fn = impl if instant else None
        self._inst = None if instant else impl(**self.args)
        self._started = False

    def _tick(self, ctx: TickContext) -> Status:
        if self.instant:
            return _instant_status(self._fn(ctx, **self.args))
        if not self._started:
            self._inst.start(ctx)
            self._started = True
        s = self._inst.tick(ctx)
        if s is not RUNNING:
            self._started = False
        return s

    def _halt(self, ctx: TickContext) -> None:
        if not self.instant and self._started:
            self._started = False
            self._inst.halt(ctx)

    def _reset(self) -> None:
        self._started = False


class Subtree(Node):
    """이름 붙은 서브트리. 들어갈 때 subtree_enter, 끝나거나 선점될 때 subtree_exit을 낸다.

    즉시 끝나는 서브트리도 한 틱에 enter와 exit를 낸다. 선점되면 exit의 status는 'halted'.
    같은 결과로 즉시 끝나기를 되풀이하면 첫 번만 낸다(매 틱 도는 대기 서브트리가 사건을 쏟지 않게).
    """

    def __init__(self, ref: str, child: Node, name: Optional[str] = None) -> None:
        super().__init__(name or ref)
        self.ref = ref
        self.child = child
        self.children = (child,)
        self._active = False
        self._quiet: Optional[Status] = None      # 직전에 즉시 끝난 결과

    def _tick(self, ctx: TickContext) -> Status:
        was_active = self._active
        s = self.child.tick(ctx)
        if not was_active:
            if s is not RUNNING and s is self._quiet:
                return s                          # 같은 즉시 결과의 반복은 적지 않는다
            ctx.emit('bt', 'subtree_enter', {'name': self.ref})
        if s is RUNNING:
            self._active = True
            self._quiet = None
        else:
            self._active = False
            self._quiet = None if was_active else s
            ctx.emit('bt', 'subtree_exit', {'name': self.ref, 'status': s.value})
        return s

    def _halt(self, ctx: TickContext) -> None:
        self.child.halt(ctx)
        if self._active:
            self._active = False
            ctx.emit('bt', 'subtree_exit', {'name': self.ref, 'status': 'halted'})

    def _reset(self) -> None:
        self._active = False
