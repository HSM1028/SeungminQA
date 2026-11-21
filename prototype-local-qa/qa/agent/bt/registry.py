"""조건·행동 레지스트리와 기본 잎.

로더가 인자 누락·모르는 인자를 검사할 수 있도록 인자 이름을 함께 등록한다.
"""
from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

from agent.contracts import Intent, Status, resolve

SUCCESS = Status.SUCCESS
FAILURE = Status.FAILURE
RUNNING = Status.RUNNING

HOLD_LEASE_MS = 500
"""hold가 매 틱 보내는 기한. 틱이 멎으면 이 시간 안에 입력 쪽이 스스로 뗀다."""


@dataclass(frozen=True)
class LeafSpec:
    """등록된 잎 하나. impl은 조건·즉시형 행동이면 함수, 지속형 행동이면 클래스."""
    name: str
    impl: Callable[..., Any]
    params: tuple[str, ...]
    optional: frozenset[str]
    instant: bool = True

    @property
    def required(self) -> frozenset[str]:
        return frozenset(self.params) - self.optional


def _infer_params(impl: Callable[..., Any], is_class: bool) -> tuple[tuple[str, ...], frozenset[str]]:
    """시그니처에서 인자 이름을 읽는다. 함수는 첫 인자(ctx), 클래스는 self를 뺀다."""
    target = impl.__init__ if is_class else impl
    params = list(inspect.signature(target).parameters.values())[1:]
    named = [p for p in params if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)]
    return (tuple(p.name for p in named),
            frozenset(p.name for p in named if p.default is not p.empty))


class Registry:
    def __init__(self) -> None:
        self._conditions: dict[str, LeafSpec] = {}
        self._actions: dict[str, LeafSpec] = {}

    def register_condition(self, name: str, fn: Callable[..., bool],
                           params: Optional[Sequence[str]] = None,
                           optional: Sequence[str] = ()) -> None:
        self._add(self._conditions, name, fn, True, params, optional, False)

    def register_action(self, name: str, impl: Callable[..., Any], instant: bool = False,
                        params: Optional[Sequence[str]] = None,
                        optional: Sequence[str] = ()) -> None:
        self._add(self._actions, name, impl, instant, params, optional, not instant)

    def condition(self, name: str, params: Optional[Sequence[str]] = None,
                  optional: Sequence[str] = ()):
        """조건 등록 장식자. fn(ctx, **args) -> bool. params가 None이면 시그니처에서 읽는다."""
        def deco(fn):
            self.register_condition(name, fn, params, optional)
            return fn
        return deco

    def action(self, name: str, instant: bool = False, params: Optional[Sequence[str]] = None,
               optional: Sequence[str] = ()):
        """행동 등록 장식자. instant면 fn(ctx, **args) -> Status, 아니면 start/tick/halt를 가진 클래스."""
        def deco(impl):
            self.register_action(name, impl, instant, params, optional)
            return impl
        return deco

    def get_condition(self, name: Any) -> Optional[LeafSpec]:
        return self._conditions.get(name) if isinstance(name, str) else None

    def get_action(self, name: Any) -> Optional[LeafSpec]:
        return self._actions.get(name) if isinstance(name, str) else None

    def condition_names(self) -> list[str]:
        return sorted(self._conditions)

    def action_names(self) -> list[str]:
        return sorted(self._actions)

    @staticmethod
    def _add(table, name, impl, instant, params, optional, is_class) -> None:
        if name in table:
            raise ValueError(f'already registered: {name}')
        inferred, inferred_opt = (None, frozenset())
        if params is None:
            inferred, inferred_opt = _infer_params(impl, is_class)
        names = tuple(params) if params is not None else inferred
        opt = frozenset(optional) | inferred_opt
        unknown = opt - set(names)
        if unknown:
            raise ValueError(f'optional not in params: {sorted(unknown)}')
        table[name] = LeafSpec(name, impl, names, opt, instant)


# ---------------------------------------------------------------- 지속형 행동

def _send(ctx, intent: Intent) -> Status:
    return SUCCESS if ctx.actuator.send(intent) else FAILURE


class Hold:
    """key를 ms 동안 누른다. 매 틱 짧은 기한의 hold를 다시 보내고, 끝나거나 halt되면 뗀다."""

    def __init__(self, key: str, ms: float) -> None:
        self.key = key
        self.ms = ms
        self._t0 = 0

    def start(self, ctx) -> None:
        self._t0 = ctx.now_ns

    def tick(self, ctx) -> Status:
        elapsed_ns = ctx.now_ns - self._t0
        if elapsed_ns >= self.ms * 1_000_000:
            self._release(ctx)
            return SUCCESS
        return self._press(ctx, elapsed_ns)

    def halt(self, ctx) -> None:
        self._release(ctx)

    def _press(self, ctx, elapsed_ns: int) -> Status:
        """남은 시간 이하의 짧은 기한으로 hold를 다시 보낸다. 거절되면 떼고 FAILURE."""
        remaining_ms = self.ms - elapsed_ns / 1e6
        lease = max(1, min(HOLD_LEASE_MS, int(remaining_ms)))
        if not ctx.actuator.send(Intent('hold', key=self.key, ms=lease)):
            self._release(ctx)
            return FAILURE
        return RUNNING

    def _release(self, ctx) -> None:
        ctx.actuator.send(Intent('release', key=self.key))


class Wait:
    """ms 동안 RUNNING 후 SUCCESS."""

    def __init__(self, ms: float) -> None:
        self.ms = ms
        self._t0 = 0

    def start(self, ctx) -> None:
        self._t0 = ctx.now_ns

    def tick(self, ctx) -> Status:
        return SUCCESS if ctx.now_ns - self._t0 >= self.ms * 1_000_000 else RUNNING

    def halt(self, ctx) -> None:
        pass


class HoldUntil(Hold):
    """key를 누른 채 snap[path] == value가 되면 떼고 SUCCESS, ms가 지나면 떼고 FAILURE."""

    def __init__(self, key: str, path: str, value: Any, ms: float) -> None:
        super().__init__(key, ms)
        self.path = path
        self.value = value

    def tick(self, ctx) -> Status:
        if resolve(ctx.snap, self.path) == self.value:
            self._release(ctx)
            return SUCCESS
        elapsed_ns = ctx.now_ns - self._t0
        if elapsed_ns >= self.ms * 1_000_000:
            self._release(ctx)
            return FAILURE
        return self._press(ctx, elapsed_ns)


# ---------------------------------------------------------------- 기본 레지스트리

def _num_compare(value: Any, limit: Any, op: Callable[[Any, Any], bool]) -> bool:
    try:
        return bool(op(value, limit))
    except TypeError:
        return False


def default_registry() -> Registry:
    """기본 잎이 든 새 레지스트리. 호출할 때마다 새로 만든다."""
    reg = Registry()

    # 조건
    @reg.condition('bb_equals', params=('path', 'value'))
    def bb_equals(ctx, path, value):
        return resolve(ctx.snap, path) == value

    @reg.condition('bb_in', params=('path', 'values'))
    def bb_in(ctx, path, values):
        return resolve(ctx.snap, path) in values

    @reg.condition('bb_gt', params=('path', 'value'))
    def bb_gt(ctx, path, value):
        return _num_compare(resolve(ctx.snap, path), value, lambda a, b: a > b)

    @reg.condition('bb_lt', params=('path', 'value'))
    def bb_lt(ctx, path, value):
        return _num_compare(resolve(ctx.snap, path), value, lambda a, b: a < b)

    @reg.condition('bb_true', params=('path',))
    def bb_true(ctx, path):
        return bool(resolve(ctx.snap, path))

    @reg.condition('state_class_is', params=('cls',))
    def state_class_is(ctx, cls):
        return resolve(ctx.snap, 'belief.state_class') == cls

    @reg.condition('belief_held_longer_than', params=('ms',))
    def belief_held_longer_than(ctx, ms):
        belief = ctx.snap.get('belief')
        return belief is not None and belief.held_ms(ctx.now_ns) > ms

    @reg.condition('frame_stale', params=('ms',))
    def frame_stale(ctx, ms):
        # 프레임 나이를 모르면(런타임이 아직 안 씀) 눈먼 상태로 본다.
        age = ctx.snap.get('frame_age_ms')
        return age is None or age > ms

    @reg.condition('actuator_stopped', params=())
    def actuator_stopped(ctx):
        return bool(ctx.actuator.stopped())

    # 즉시형 행동
    @reg.action('tap', instant=True, params=('key', 'ms'))
    def tap(ctx, key, ms):
        return _send(ctx, Intent('tap', key=key, ms=ms))

    @reg.action('release', instant=True, params=('key',))
    def release(ctx, key):
        return _send(ctx, Intent('release', key=key))

    @reg.action('release_all', instant=True, params=())
    def release_all(ctx):
        return _send(ctx, Intent('release_all'))

    @reg.action('move', instant=True, params=('dx', 'dy'))
    def move(ctx, dx, dy):
        return _send(ctx, Intent('move', dx=dx, dy=dy))

    @reg.action('point', instant=True, params=('x', 'y'))
    def point(ctx, x, y):
        return _send(ctx, Intent('point', x=x, y=y))

    @reg.action('set_bb', instant=True, params=('key', 'value'))
    def set_bb(ctx, key, value):
        ctx.bb.set(key, value)
        return SUCCESS

    @reg.action('emit', instant=True, params=('kind', 'data'))
    def emit(ctx, kind, data):
        ctx.emit('bt', kind, dict(data))
        return SUCCESS

    # 지속형 행동
    reg.register_action('hold', Hold, instant=False, params=('key', 'ms'))
    reg.register_action('wait', Wait, instant=False, params=('ms',))
    reg.register_action('hold_until', HoldUntil, instant=False,
                        params=('key', 'path', 'value', 'ms'))
    return reg
