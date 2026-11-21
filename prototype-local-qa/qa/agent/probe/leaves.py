"""탐침 감독을 BT 잎으로 등록한다. 감독은 ctx.services['probe']에서 찾는다."""
from __future__ import annotations

from typing import Optional

from agent.contracts import Status

SERVICE = 'probe'


def _director(ctx):
    return ctx.services.get(SERVICE)


def probe_due(ctx) -> bool:
    d = _director(ctx)
    return bool(d.due(ctx.snap, ctx.now_ns)) if d is not None else False


def probe_selected(ctx, kind) -> bool:
    d = _director(ctx)
    sel = d.selected() if d is not None else None
    return sel is not None and sel.get('kind') == kind


def probe_begin(ctx) -> Status:
    d = _director(ctx)
    if d is None:
        return Status.FAILURE
    return Status.SUCCESS if d.begin(ctx.bb, ctx.now_ns) else Status.FAILURE


def probe_mark(ctx, step, kind, key: Optional[str] = None) -> Status:
    d = _director(ctx)
    if d is None:
        return Status.FAILURE
    d.mark(step, kind, key, ctx.now_ns)
    return Status.SUCCESS


def probe_finish(ctx) -> Status:
    d = _director(ctx)
    if d is None:
        return Status.FAILURE
    d.finish(ctx.bb, ctx.now_ns)
    return Status.SUCCESS


def register_probe_leaves(registry) -> None:
    """탐침 조건·행동을 레지스트리에 등록한다."""
    registry.register_condition('probe_due', probe_due)
    registry.register_condition('probe_selected', probe_selected)
    registry.register_action('probe_begin', probe_begin, instant=True)
    registry.register_action('probe_mark', probe_mark, instant=True)
    registry.register_action('probe_finish', probe_finish, instant=True)
