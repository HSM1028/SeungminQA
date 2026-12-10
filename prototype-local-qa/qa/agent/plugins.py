"""Game-agnostic plugin boundary between the agent core and game-specific adapters.

A plugin bundles optional extension hooks for a game or genre without coupling
core runtime modules to game-specific code:
- ``register_leaves``: register BT conditions/actions onto a ``Registry``.
- ``build_library``: contribute named BT subtree specs for a card.
- ``build_signals``: contribute fast-perception signal callables for a card.
- ``build_monitors``: contribute tick monitors (each with ``update(snap, now_ns, bb)``
  and optional ``stats() -> dict``).
- ``validate_card``: validate plugin-owned sections of a game card dict.
- ``match``: optional predicate to auto-activate a plugin for matching cards.

Only standard library modules plus ``agent.contracts`` and ``agent.bt.registry``
are imported here.
"""
from __future__ import annotations

import threading
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Callable, Optional, Protocol, runtime_checkable

from agent.bt.registry import Registry
from agent.contracts import Blackboard, Emit


@runtime_checkable
class PluginMonitor(Protocol):
    """Protocol for monitors contributed by a ``GamePlugin``.

    Monitors must expose ``update(snap, now_ns, bb)`` and may optionally
    expose ``stats() -> dict``.
    """

    def update(self, snap: Mapping[str, Any], now_ns: int, bb: Blackboard) -> Any:
        ...


@dataclass(frozen=True)
class GamePlugin:
    """Immutable descriptor for a game or genre extension plugin."""

    name: str
    register_leaves: Optional[Callable[[Registry], None]] = None
    build_library: Optional[Callable[[Any], dict[str, dict]]] = None
    build_signals: Optional[Callable[[Any], list[Callable]]] = None
    build_monitors: Optional[Callable[[Any, Emit, Blackboard], list[Any]]] = None
    validate_card: Optional[Callable[[dict], list[str]]] = None
    match: Optional[Callable[[Any], bool]] = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError('plugin name must be a non-empty string')
        for attr in (
            'register_leaves',
            'build_library',
            'build_signals',
            'build_monitors',
            'validate_card',
            'match',
        ):
            hook = getattr(self, attr)
            if hook is not None and not callable(hook):
                raise TypeError(f'plugin hook {attr!r} must be callable or None')


class _CardView(Mapping[str, Any]):
    """Lightweight read-only card wrapper used when matching raw card dicts."""

    def __init__(self, data: Mapping[str, Any]) -> None:
        self.data = data
        self.game = data.get('game')

    def __getitem__(self, key: str) -> Any:
        return self.data[key]

    def __iter__(self):
        return iter(self.data)

    def __len__(self) -> int:
        return len(self.data)


def _card_data(card: Any) -> Mapping[str, Any]:
    if isinstance(card, Mapping):
        return card
    data = getattr(card, 'data', None)
    if isinstance(data, Mapping):
        return data
    return {}


class PluginRegistry:
    """Thread-safe registry managing ``GamePlugin`` instances.

    Can be instantiated independently for isolated unit tests, or accessed via
    ``default_plugin_registry()`` for process-wide registration.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._plugins: dict[str, GamePlugin] = {}

    def register(self, plugin: GamePlugin) -> GamePlugin:
        """Register a plugin by name. Raises ``ValueError`` on duplicate names."""
        if not isinstance(plugin, GamePlugin):
            raise TypeError(f'expected GamePlugin, got {type(plugin).__name__}')
        with self._lock:
            if plugin.name in self._plugins:
                raise ValueError(f'plugin already registered: {plugin.name}')
            self._plugins[plugin.name] = plugin
            return plugin

    def unregister(self, name: str) -> Optional[GamePlugin]:
        """Remove and return a registered plugin by name, or ``None`` if absent."""
        if not isinstance(name, str):
            return None
        with self._lock:
            return self._plugins.pop(name, None)

    def get(self, name: Any) -> Optional[GamePlugin]:
        """Look up a registered plugin by name."""
        if not isinstance(name, str):
            return None
        with self._lock:
            return self._plugins.get(name)

    def names(self) -> list[str]:
        """Return registered plugin names in registration order."""
        with self._lock:
            return list(self._plugins.keys())

    def clear(self) -> None:
        """Remove all registered plugins from this registry."""
        with self._lock:
            self._plugins.clear()

    def for_card(self, card: Any) -> list[GamePlugin]:
        """Resolve active plugins for ``card`` in deterministic order.

        Explicitly listed plugins in ``card.data.get('plugins', [])`` come first
        (raising ``KeyError`` if an explicitly named plugin is not registered),
        followed by any remaining registered plugins whose ``match(card)`` returns
        truthy. Duplicate entries are deduplicated while preserving first-seen order.
        """
        data = _card_data(card)
        raw_listed = data.get('plugins')
        if raw_listed is None:
            listed: list[str] = []
        elif isinstance(raw_listed, (list, tuple)):
            listed = list(raw_listed)
        else:
            raise TypeError('card plugins field must be a list of plugin names')

        with self._lock:
            snapshot = dict(self._plugins)

        resolved: list[GamePlugin] = []
        seen: set[str] = set()

        for name in listed:
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f'invalid plugin name in card: {name!r}')
            if name in seen:
                continue
            plugin = snapshot.get(name)
            if plugin is None:
                raise KeyError(f'unknown plugin: {name}')
            seen.add(name)
            resolved.append(plugin)

        match_target = _CardView(card) if isinstance(card, Mapping) else card
        for name, plugin in snapshot.items():
            if name in seen or plugin.match is None:
                continue
            if plugin.match(match_target):
                seen.add(name)
                resolved.append(plugin)

        return resolved

    def validate_card(self, data: Any) -> list[str]:
        """Validate the ``plugins`` field and run plugin-specific card validators."""
        if not isinstance(data, Mapping):
            return ['card must be a mapping']

        problems: list[str] = []
        with self._lock:
            snapshot = dict(self._plugins)

        selected: list[GamePlugin] = []
        seen: set[str] = set()

        raw_listed = data.get('plugins')
        if raw_listed is not None:
            if not isinstance(raw_listed, list):
                problems.append('plugins: must be a list of strings')
            else:
                for idx, item in enumerate(raw_listed):
                    if not isinstance(item, str) or not item.strip():
                        problems.append(f'plugins[{idx}]: must be a non-empty string')
                        continue
                    if item in seen:
                        problems.append(f'plugins[{idx}]: duplicate plugin {item!r}')
                        continue
                    plugin = snapshot.get(item)
                    if plugin is None:
                        problems.append(f'plugins[{idx}]: unknown plugin {item!r}')
                        continue
                    seen.add(item)
                    selected.append(plugin)

        view = _CardView(data)
        for name, plugin in snapshot.items():
            if name in seen or plugin.match is None:
                continue
            if plugin.match(view):
                seen.add(name)
                selected.append(plugin)

        card_dict = data if isinstance(data, dict) else dict(data)
        for plugin in selected:
            if plugin.validate_card is None:
                continue
            errs = plugin.validate_card(card_dict)
            if errs:
                problems.extend(str(e) for e in errs)

        return problems

    def apply_leaves(self, card: Any, registry: Registry) -> list[str]:
        """Apply ``register_leaves`` from all plugins active for ``card``."""
        applied: list[str] = []
        for plugin in self.for_card(card):
            if plugin.register_leaves is not None:
                plugin.register_leaves(registry)
                applied.append(plugin.name)
        return applied

    def collect_library(self, card: Any) -> dict[str, dict]:
        """Collect and merge BT subtree definitions from active plugins.

        Raises ``ValueError`` if two active plugins define the same subtree name.
        """
        merged: dict[str, dict] = {}
        owners: dict[str, str] = {}
        for plugin in self.for_card(card):
            if plugin.build_library is None:
                continue
            subtrees = plugin.build_library(card) or {}
            if not isinstance(subtrees, Mapping):
                raise TypeError(
                    f'plugin {plugin.name!r} build_library must return a mapping'
                )
            for key, spec in subtrees.items():
                if key in merged:
                    raise ValueError(
                        f'duplicate library subtree {key!r}: '
                        f'defined by both {owners[key]!r} and {plugin.name!r}'
                    )
                merged[key] = spec
                owners[key] = plugin.name
        return merged

    def collect_signals(self, card: Any) -> list[Callable]:
        """Collect fast-perception signal callables from active plugins."""
        signals: list[Callable] = []
        for plugin in self.for_card(card):
            if plugin.build_signals is None:
                continue
            items = plugin.build_signals(card) or []
            for fn in items:
                if not callable(fn):
                    raise TypeError(
                        f'plugin {plugin.name!r} returned non-callable signal: {fn!r}'
                    )
                signals.append(fn)
        return signals

    def collect_monitors(self, card: Any, emit: Emit, bb: Blackboard) -> list[Any]:
        """Collect tick monitors from active plugins.

        Each returned monitor must provide a callable ``update(snap, now_ns, bb)``.
        """
        monitors: list[Any] = []
        for plugin in self.for_card(card):
            if plugin.build_monitors is None:
                continue
            items = plugin.build_monitors(card, emit, bb) or []
            for mon in items:
                if not callable(getattr(mon, 'update', None)):
                    raise TypeError(
                        f'plugin {plugin.name!r} returned monitor without callable update(): {mon!r}'
                    )
                monitors.append(mon)
        return monitors


_DEFAULT_REGISTRY = PluginRegistry()
DEFAULT_REGISTRY = _DEFAULT_REGISTRY


def default_plugin_registry() -> PluginRegistry:
    """Return the process-wide singleton ``PluginRegistry``."""
    return _DEFAULT_REGISTRY
