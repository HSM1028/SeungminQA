"""JSON 스펙 검증과 적재. validate_tree는 어떤 입력에도 예외 없이 문제 목록을 돌려준다."""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Optional

from agent.bt import nodes
from agent.bt.registry import LeafSpec, Registry

DEFAULT_MAX_DEPTH = 32
DEFAULT_MAX_NODES = 2000
_MAX_PROBLEMS = 100

_COMPOSITES = {
    'Sequence': nodes.Sequence,
    'Fallback': nodes.Fallback,
    'ReactiveSequence': nodes.ReactiveSequence,
    'ReactiveFallback': nodes.ReactiveFallback,
    'Parallel': nodes.Parallel,
}
_DECORATORS = {
    'Timeout': nodes.Timeout,
    'Retry': nodes.Retry,
    'Cooldown': nodes.Cooldown,
    'Inverter': nodes.Inverter,
    'Succeeder': nodes.Succeeder,
    'Repeat': nodes.Repeat,
}
_LEAVES = ('Condition', 'Action', 'Subtree')


class TreeError(Exception):
    """검증 실패. problems에 문제 목록이 있다."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = list(problems)
        super().__init__('; '.join(self.problems[:5]) + (' ...' if len(self.problems) > 5 else ''))


class _Stop(Exception):
    pass


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _decorator_child(spec: dict) -> tuple[Optional[dict], Optional[str]]:
    """장식 노드의 자식 스펙과 문제를 준다. 'child' 하나 또는 원소 1개짜리 'children'을 받는다."""
    has_child, has_children = 'child' in spec, 'children' in spec
    if has_child and has_children:
        return None, "use either 'child' or 'children', not both"
    if has_child:
        return spec['child'], None
    if has_children:
        kids = spec['children']
        if isinstance(kids, list) and len(kids) == 1:
            return kids[0], None
        return None, 'decorator needs exactly 1 child'
    return None, "decorator needs a 'child'"


class _Validator:
    def __init__(self, registry: Registry, library: Any, max_depth: int, max_nodes: int) -> None:
        self.registry = registry
        self.library = library if isinstance(library, Mapping) else {}
        self.max_depth = max_depth
        self.max_nodes = max_nodes
        self.count = 0
        self.problems: list[str] = []

    def add(self, msg: str) -> None:
        self.problems.append(msg)
        if len(self.problems) >= _MAX_PROBLEMS:
            self.problems.append('too many problems, stopped')
            raise _Stop

    def walk(self, spec: Any, path: str, depth: int, timed: bool, stack: tuple) -> None:
        self.count += 1
        if self.count > self.max_nodes:
            self.add(f'node count exceeds {self.max_nodes}')
            raise _Stop
        if depth > self.max_depth:
            self.add(f'{path}: depth exceeds {self.max_depth}')
            return
        if not isinstance(spec, dict):
            self.add(f'{path}: node spec must be an object, got {type(spec).__name__}')
            return
        if 'name' in spec and not isinstance(spec['name'], str):
            self.add(f'{path}: name must be a string')
        typ = spec.get('type')
        if not isinstance(typ, str):
            self.add(f"{path}: missing or non-string 'type'")
            return
        where = f'{path} ({typ})'
        if typ in _COMPOSITES:
            self._composite(spec, typ, where, path, depth, timed, stack)
        elif typ in _DECORATORS:
            self._decorator(spec, typ, where, path, depth, timed, stack)
        elif typ == 'Condition':
            self._condition(spec, where)
        elif typ == 'Action':
            self._action(spec, where, timed)
        elif typ == 'Subtree':
            self._subtree(spec, where, path, depth, timed, stack)
        else:
            self.add(f'{where}: unknown type')

    def _composite(self, spec, typ, where, path, depth, timed, stack) -> None:
        kids = spec.get('children')
        if not isinstance(kids, list) or not kids:
            self.add(f"{where}: 'children' must be a non-empty list")
            return
        if typ == 'Parallel' and 'success_threshold' in spec:
            th = spec['success_threshold']
            if not _is_int(th) or not 1 <= th <= len(kids):
                self.add(f'{where}: success_threshold must be an integer in 1..{len(kids)}')
        for i, kid in enumerate(kids):
            self.walk(kid, f'{path}.children[{i}]', depth + 1, timed, stack)

    def _decorator(self, spec, typ, where, path, depth, timed, stack) -> None:
        if typ == 'Timeout':
            if not _is_num(spec.get('ms')) or spec['ms'] <= 0:
                self.add(f"{where}: 'ms' must be a number > 0")
        elif typ == 'Cooldown':
            if not _is_num(spec.get('ms')) or spec['ms'] < 0:
                self.add(f"{where}: 'ms' must be a number >= 0")
        elif typ == 'Retry':
            if not _is_int(spec.get('times')) or spec['times'] < 1:
                self.add(f"{where}: 'times' must be an integer >= 1")
        elif typ == 'Repeat' and not timed:
            self.add(f'{where}: Repeat never ends and needs a Timeout ancestor (I3)')
        child, problem = _decorator_child(spec)
        if problem:
            self.add(f'{where}: {problem}')
            return
        self.walk(child, f'{path}.child', depth + 1, timed or typ == 'Timeout', stack)

    def _args(self, spec: dict, leaf: LeafSpec, where: str) -> None:
        args = spec.get('args', {})
        if args is None:
            args = {}
        if not isinstance(args, dict):
            self.add(f"{where}: 'args' must be an object")
            return
        bad_keys = [k for k in args if not isinstance(k, str)]
        if bad_keys:
            self.add(f'{where}: arg names must be strings')
            return
        missing = sorted(leaf.required - set(args))
        unknown = sorted(set(args) - set(leaf.params))
        if missing:
            self.add(f'{where}: missing args {missing}')
        if unknown:
            self.add(f'{where}: unknown args {unknown}')

    def _condition(self, spec, where) -> None:
        name = spec.get('condition')
        leaf = self.registry.get_condition(name)
        if leaf is None:
            self.add(f'{where}: unknown condition {name!r}')
            return
        self._args(spec, leaf, where)

    def _action(self, spec, where, timed) -> None:
        name = spec.get('action')
        leaf = self.registry.get_action(name)
        if leaf is None:
            self.add(f'{where}: unknown action {name!r}')
            return
        if not leaf.instant and not timed:
            self.add(f'{where}: persistent action {name!r} needs a Timeout ancestor (I3)')
        self._args(spec, leaf, where)

    def _subtree(self, spec, where, path, depth, timed, stack) -> None:
        ref = spec.get('ref')
        if not isinstance(ref, str):
            self.add(f"{where}: 'ref' must be a string")
            return
        if ref in stack:
            self.add(f"{where}: subtree cycle {' -> '.join(stack + (ref,))}")
            return
        if ref not in self.library:
            self.add(f'{where}: subtree {ref!r} not in library')
            return
        self.walk(self.library[ref], f'{path}=>{ref}', depth + 1, timed, stack + (ref,))


def validate_tree(spec: Any, registry: Registry, library: Optional[Mapping] = None,
                  max_depth: int = DEFAULT_MAX_DEPTH, max_nodes: int = DEFAULT_MAX_NODES) -> list[str]:
    """문제 목록을 준다(빈 목록이면 통과). 서브트리는 호출 위치에서 펼쳐 검사한다."""
    v = _Validator(registry, library, max_depth, max_nodes)
    try:
        v.walk(spec, '$', 1, False, ())
    except _Stop:
        pass
    except Exception as e:  # 검증기는 절대 예외를 내보내지 않는다
        v.problems.append(f'internal validation error: {type(e).__name__}: {e}')
    return v.problems


def _build(spec: dict, registry: Registry, library: Mapping) -> nodes.Node:
    typ = spec['type']
    name = spec.get('name')
    if typ in _COMPOSITES:
        kids = [_build(k, registry, library) for k in spec['children']]
        if typ == 'Parallel':
            return nodes.Parallel(kids, spec.get('success_threshold', len(kids)), name)
        return _COMPOSITES[typ](kids, name)
    if typ in _DECORATORS:
        child_spec, _ = _decorator_child(spec)
        child = _build(child_spec, registry, library)
        if typ == 'Timeout':
            return nodes.Timeout(child, spec['ms'], name)
        if typ == 'Cooldown':
            return nodes.Cooldown(child, spec['ms'], name)
        if typ == 'Retry':
            return nodes.Retry(child, spec['times'], name)
        return _DECORATORS[typ](child, name)
    if typ == 'Condition':
        leaf = registry.get_condition(spec['condition'])
        return nodes.Condition(leaf.name, leaf.impl, spec.get('args'), name)
    if typ == 'Action':
        leaf = registry.get_action(spec['action'])
        return nodes.Action(leaf.name, leaf.impl, leaf.instant, spec.get('args'), name)
    return nodes.Subtree(spec['ref'], _build(library[spec['ref']], registry, library), name)


def load_tree(spec: Any, registry: Registry, library: Optional[Mapping] = None,
              max_depth: int = DEFAULT_MAX_DEPTH, max_nodes: int = DEFAULT_MAX_NODES) -> nodes.Node:
    """검증한 뒤 노드 트리를 만든다. 실패하면 TreeError. 서브트리는 사용할 때마다 새 인스턴스다."""
    problems = validate_tree(spec, registry, library, max_depth, max_nodes)
    if problems:
        raise TreeError(problems)
    try:
        return _build(spec, registry, library if isinstance(library, Mapping) else {})
    except Exception as e:  # 잎 생성자 오류(인자 값 형식 등)
        raise TreeError([f'build failed: {type(e).__name__}: {e}']) from e
