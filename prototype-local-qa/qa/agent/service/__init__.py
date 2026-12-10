"""Local service endpoints for SeungminQA (Standalone Web UI + Streamable HTTP MCP)."""
from __future__ import annotations

from typing import Any

__all__ = ['LiveHubController', 'LiveHubServer', 'create_server']


def __getattr__(name: str) -> Any:
    if name in __all__:
        from agent.service import live_hub
        return getattr(live_hub, name)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
