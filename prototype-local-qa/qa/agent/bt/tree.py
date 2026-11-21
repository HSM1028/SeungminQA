"""행동 트리 실행기. 잎에서 예외가 나도 틱이 죽지 않는다."""
from __future__ import annotations

import traceback
from typing import Any, Optional

from agent.bt.nodes import Node, TickContext
from agent.contracts import Status


class BehaviorTree:
    """root를 감싸고 예외를 가둔다. 예외가 나면 트리를 halt하고 release_all 한 뒤 FAILURE."""

    def __init__(self, root: Node) -> None:
        self.root = root
        self.last_error: Optional[dict[str, Any]] = None
        self.error_count = 0

    def tick(self, ctx: TickContext) -> Status:
        try:
            return self.root.tick(ctx)
        except Exception as e:
            self._record(e, 'tick', ctx)
            self.halt(ctx)
            return Status.FAILURE

    def halt(self, ctx: TickContext) -> None:
        """RUNNING 노드를 halt하고 눌린 입력을 전부 뗀 뒤 내부 상태를 비운다."""
        try:
            self.root.halt(ctx)
        except Exception as e:
            self._record(e, 'halt', ctx)
        try:
            ctx.actuator.release_all()
        except Exception as e:
            self._record(e, 'release_all', ctx)
        self.root.reset()

    def running_path(self) -> list[str]:
        return self.root.running_path()

    def _record(self, e: Exception, phase: str, ctx: TickContext) -> None:
        self.error_count += 1
        self.last_error = {
            'phase': phase,
            'type': type(e).__name__,
            'message': str(e),
            'now_ns': ctx.now_ns,
            'path': self.root.running_path(),
            'traceback': traceback.format_exc(),
        }
