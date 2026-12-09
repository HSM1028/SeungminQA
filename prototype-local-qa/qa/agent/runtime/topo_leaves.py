"""Game-agnostic BT monitor, conditions, action, and subtree for VisualTopoGraph.

Reads generic blackboard signals (view depth grid, place_vec or frame image,
body yaw from look_total, optional target_vertical_hint) without any
game-specific constants or imports.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Optional

import numpy as np

from agent.bt.registry import HOLD_LEASE_MS, Registry
from agent.contracts import Blackboard, Emit, Intent, Status, null_emit, resolve
from agent.runtime.leaves import DEFAULT_LOOK, _key, _send_look, look_units
from agent.world.topo_nav import (
    NavDecision,
    TopoConfig,
    VisualTopoGraph,
    analyze_depth_grid,
    fast_place_descriptor,
)

SUCCESS, FAILURE, RUNNING = Status.SUCCESS, Status.FAILURE, Status.RUNNING
SRC = 'topo'

DEFAULT_EXPLORE_MS = 15_000.0
DEFAULT_TIMEOUT_MARGIN_MS = 5_000.0


def _is_finite_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def _units_per_degree(card: Any) -> float:
    look = (card.control('look') if card is not None else None) or {}
    upd = look.get('units_per_degree')
    if _is_finite_num(upd) and float(upd) > 0.0:
        return float(upd)
    return float(DEFAULT_LOOK) / 45.0


def _yaw_from_look_total(card: Any, look_total: int) -> float:
    return (float(look_total) / _units_per_degree(card)) % 360.0


DEPTH_MAX_AGE_MS = 1500.0


def _extract_depth_grid(
    snap: Mapping[str, Any],
    now_ns: Optional[int] = None,
) -> tuple[Optional[Any], Optional[float]]:
    view = snap.get('view')
    if not isinstance(view, Mapping):
        return None, None
    grid = view.get('grid')
    if grid is None:
        return None, None
    t_ns = view.get('t_ns')
    if now_ns is not None and _is_finite_num(t_ns):
        if (now_ns - float(t_ns)) / 1e6 > DEPTH_MAX_AGE_MS:
            return None, None
    hfov = view.get('hfov_deg')
    return grid, (float(hfov) if _is_finite_num(hfov) and float(hfov) > 0.0 else None)


def _extract_embedding(
    snap: Mapping[str, Any],
    frame: Any = None,
    frame_source: Any = None,
) -> Optional[np.ndarray]:
    """Extract L2-normalizable place vector from bb['place_vec'], obs, or frame."""
    pv = snap.get('place_vec')
    if isinstance(pv, Mapping) and pv.get('vec') is not None:
        arr = np.asarray(pv['vec'], dtype=np.float32).reshape(-1)
        if arr.size > 0 and np.isfinite(arr).all():
            return arr
    elif isinstance(pv, np.ndarray) and pv.size > 0 and np.isfinite(pv).all():
        return pv.astype(np.float32, copy=False).reshape(-1)

    vis = snap.get('vision')
    vis_cls = getattr(vis, 'cls_vec', None) if vis is not None else None
    if vis_cls is not None:
        arr = np.asarray(vis_cls, dtype=np.float32).reshape(-1)
        if arr.size > 0 and np.isfinite(arr).all():
            return arr

    obs = snap.get('obs')
    signals = getattr(obs, 'signals', None)
    if isinstance(signals, Mapping):
        sig_vec = signals.get('place_vec')
        if sig_vec is not None:
            arr = np.asarray(sig_vec, dtype=np.float32).reshape(-1)
            if arr.size > 0 and np.isfinite(arr).all():
                return arr

    # Fallback: lightweight CPU descriptor from frame / obs.frame / frame_source.
    img = None
    if frame is not None:
        img = getattr(frame, 'image', frame)
    if img is None and obs is not None:
        obs_frame = getattr(obs, 'frame', None)
        if obs_frame is not None:
            img = getattr(obs_frame, 'image', obs_frame)
    if img is None and frame_source is not None:
        latest = frame_source.latest()
        if latest is not None:
            img = getattr(latest, 'image', latest)
    if img is not None:
        arr = np.asarray(img)
        if arr.ndim in (2, 3) and arr.size > 0:
            return fast_place_descriptor(arr)
    return None


def _extract_vertical_hint(snap: Mapping[str, Any]) -> float:
    obs = snap.get('obs')
    signals = getattr(obs, 'signals', None)
    if isinstance(signals, Mapping):
        hint = signals.get('target_vertical_hint')
        if _is_finite_num(hint):
            return max(-1.0, min(1.0, float(hint)))
    bb_hint = snap.get('target_vertical_hint')
    if _is_finite_num(bb_hint):
        return max(-1.0, min(1.0, float(bb_hint)))
    return 0.0


class TopoMonitor:
    """Tick-thread monitor updating VisualTopoGraph and publishing bb['topo_nav']."""

    def __init__(
        self,
        card: Any = None,
        emit: Emit = null_emit,
        *,
        config: Optional[TopoConfig] = None,
        graph: Optional[VisualTopoGraph] = None,
        frame_source: Any = None,
        min_step_ms: float = 0.0,
    ) -> None:
        self._card = card
        self._emit = emit
        self.graph = graph if graph is not None else VisualTopoGraph(config)
        self._frame_source = frame_source
        self._min_step_ns = int(max(0.0, float(min_step_ms)) * 1e6)
        self._last_step_ns: Optional[int] = None
        self._last_frame_id: Optional[int] = None
        self._last_yaw: Optional[float] = None
        self._was_looping = False
        self._last_decision: Optional[NavDecision] = None

    def reset(self) -> None:
        """Reset graph and loop tracking state."""
        self.graph = VisualTopoGraph(self.graph.config)
        self._last_step_ns = None
        self._last_frame_id = None
        self._last_yaw = None
        self._was_looping = False
        self._last_decision = None

    def update(
        self,
        snap: Mapping[str, Any],
        now_ns: int,
        bb: Blackboard,
        look_total: Optional[int] = None,
        *,
        frame: Any = None,
        yaw_deg: Optional[float] = None,
    ) -> Optional[dict[str, Any]]:
        """Process one tick snapshot, update VisualTopoGraph, publish bb['topo_nav']."""
        # Do not pollute topological graph with non-gameplay screens (menus, loading, dead, cutscenes).
        belief = snap.get('belief')
        if belief is not None:
            b_ver = getattr(belief, 'version', None)
            b_cls = resolve(snap, 'belief.state_class')
            if b_ver is None or b_ver > 0:
                if b_cls != 'gameplay':
                    return snap.get('topo_nav')

        if (
            self._min_step_ns > 0
            and self._last_step_ns is not None
            and (now_ns - self._last_step_ns) < self._min_step_ns
        ):
            return snap.get('topo_nav')

        obs = snap.get('obs')
        pv = snap.get('place_vec')
        pv_fid = pv.get('frame_id') if isinstance(pv, Mapping) else None
        obs_fid = getattr(obs, 'frame_id', None) if obs is not None else None
        fid_key = (pv_fid, obs_fid) if (isinstance(pv_fid, int) or isinstance(obs_fid, int)) else None
        if fid_key is not None and fid_key == self._last_frame_id and frame is None:
            return snap.get('topo_nav')

        embedding = _extract_embedding(snap, frame=frame, frame_source=self._frame_source)
        if embedding is None:
            return None

        if _is_finite_num(yaw_deg):
            yaw = float(yaw_deg) % 360.0
        elif isinstance(look_total, int) and not isinstance(look_total, bool):
            yaw = _yaw_from_look_total(self._card, look_total)
        else:
            pose = snap.get('pose')
            pose_yaw = getattr(pose, 'yaw', None)
            yaw = float(pose_yaw) % 360.0 if _is_finite_num(pose_yaw) else 0.0

        # Avoid counting swept intermediate sectors while rapidly turning in place.
        turning_fast = False
        if self._last_yaw is not None:
            dyaw = abs((yaw - self._last_yaw + 180.0) % 360.0 - 180.0)
            if dyaw >= self.graph.config.sector_deg * 0.5:
                turning_fast = True
        self._last_yaw = yaw

        grid, hfov = _extract_depth_grid(snap, now_ns=now_ns)
        hint = _extract_vertical_hint(snap)

        decision = self.graph.step(
            embedding,
            yaw,
            depth_grid=grid,
            target_vertical_hint=hint,
            hfov_deg=hfov,
            count_sector_visit=not turning_fast,
        )
        self._last_step_ns = now_ns
        if fid_key is not None:
            self._last_frame_id = fid_key
        self._last_decision = decision

        if decision.is_new_node:
            self._emit(SRC, 'topo_node_new', {
                'node_id': decision.node_id,
                'nodes': len(self.graph.nodes),
                'yaw_deg': round(float(yaw), 2),
            })

        if decision.looping and not self._was_looping:
            self._emit(SRC, 'topo_loop_enter', {
                'node_id': decision.node_id,
                'novelty': decision.novelty_rate,
                'nodes': len(self.graph.nodes),
                'target_yaw': round(float(decision.target_yaw_deg), 2),
            })
        elif not decision.looping and self._was_looping:
            self._emit(SRC, 'topo_loop_exit', {
                'node_id': decision.node_id,
                'novelty': decision.novelty_rate,
                'nodes': len(self.graph.nodes),
            })
        self._was_looping = decision.looping

        state = {
            'active_loop': bool(decision.looping),
            'novelty': float(decision.novelty_rate),
            'nodes': len(self.graph.nodes),
            'target_yaw': round(float(decision.target_yaw_deg), 2),
            'turn_deg': round(float(decision.turn_deg), 2),
            'reason': decision.reason,
            'node_id': int(decision.node_id),
        }
        bb.set('topo_nav', state)
        return state

    def stats(self) -> dict[str, Any]:
        return self.graph.stats()


# ---------------------------------------------------------------- BT Conditions

def topo_looping(ctx) -> bool:
    """True when TopoMonitor has detected a visual/topological revisit loop."""
    state = ctx.snap.get('topo_nav')
    return isinstance(state, Mapping) and state.get('active_loop') is True


def topo_frontier_ready(ctx) -> bool:
    """True when bb['topo_nav'] contains a valid frontier heading target."""
    state = ctx.snap.get('topo_nav')
    if not isinstance(state, Mapping):
        return False
    return (
        _is_finite_num(state.get('target_yaw'))
        and _is_finite_num(state.get('turn_deg'))
        and isinstance(state.get('node_id'), int)
        and not isinstance(state.get('node_id'), bool)
    )


# ---------------------------------------------------------------- BT Persistent Action

class ExploreFrontier:
    """Smoothly turn toward bb['topo_nav']['turn_deg'] and walk forward while monitoring blockage.

    Releases held movement keys cleanly on timeout, failure, blockage avoidance, or halt.
    """

    def __init__(
        self,
        ms: float = DEFAULT_EXPLORE_MS,
        turn_step_deg: float = 30.0,
        turn_tol_deg: float = 15.0,
        min_open_depth: float = 0.35,
        avoid_turn_deg: float = 75.0,
    ) -> None:
        self.ms = float(ms)
        self.turn_step_deg = max(1.0, float(turn_step_deg))
        self.turn_tol_deg = max(1.0, float(turn_tol_deg))
        self.min_open_depth = float(min_open_depth)
        self.avoid_turn_deg = float(avoid_turn_deg)
        self._t0 = 0
        self._pressed: Optional[str] = None
        self._remaining_turn: Optional[float] = None
        self._avoiding: bool = False
        self._last_nav_sig: Optional[tuple[Any, ...]] = None
        self._avoid_dir = 1.0

    def start(self, ctx) -> None:
        self._t0 = ctx.now_ns
        self._pressed = None
        self._remaining_turn = None
        self._avoiding = False
        self._last_nav_sig = None

    def tick(self, ctx) -> Status:
        if (ctx.now_ns - self._t0) / 1e6 >= self.ms:
            self._release(ctx)
            return SUCCESS

        nav = ctx.snap.get('topo_nav')
        fwd_key = _key(ctx, 'forward')
        if (
            not isinstance(nav, Mapping)
            or fwd_key is None
            or not _is_finite_num(nav.get('turn_deg'))
        ):
            self._release(ctx)
            return FAILURE

        node_id = nav.get('node_id')
        target_yaw = float(nav.get('target_yaw', 0.0)) if _is_finite_num(nav.get('target_yaw')) else 0.0
        raw_turn = float(nav['turn_deg'])
        nav_sig = (node_id, round(target_yaw, 2), round(raw_turn, 2))
        if self._avoiding and self._remaining_turn is not None and abs(self._remaining_turn) <= self.turn_tol_deg:
            self._avoiding = False
        if not self._avoiding and (self._remaining_turn is None or nav_sig != self._last_nav_sig):
            self._remaining_turn = raw_turn
            self._last_nav_sig = nav_sig

        # Inspect depth openness and bump blockage.
        grid, hfov = _extract_depth_grid(ctx.snap, now_ns=ctx.now_ns)
        depth_info = analyze_depth_grid(grid, hfov_deg=hfov or 90.0, sectors=3) if grid is not None else None
        depth_blocked = depth_info is not None and depth_info['front_open'] < self.min_open_depth
        blocked = bool(ctx.snap.get('blocked')) or depth_blocked

        # If blocked while aligned forward, mark sector blocked in graph (if wired) and turn away.
        if blocked and abs(self._remaining_turn) <= self.turn_tol_deg:
            self._release(ctx)
            self._mark_graph_blocked(ctx, node_id)
            turn_dir = self._pick_avoid_dir(depth_info)
            self._remaining_turn = turn_dir * self.avoid_turn_deg
            self._avoiding = True

        # Smooth turn phase.
        if abs(self._remaining_turn) > self.turn_tol_deg:
            if self._pressed is not None and abs(self._remaining_turn) > 45.0:
                self._release(ctx)
            step = max(-self.turn_step_deg, min(self.turn_step_deg, self._remaining_turn))
            dx = look_units(ctx.services.get('card'), step)
            if dx == 0:
                dx = 1 if step > 0 else -1
            if not _send_look(ctx, dx):
                self._release(ctx)
                return FAILURE
            self._remaining_turn -= step
            return RUNNING

        # Walk forward phase.
        remaining_ms = self.ms - (ctx.now_ns - self._t0) / 1e6
        lease = max(1, min(HOLD_LEASE_MS, int(remaining_ms)))
        if not ctx.actuator.send(Intent('hold', key=fwd_key, ms=lease, tag='topo_explore')):
            self._release(ctx)
            return FAILURE
        self._pressed = fwd_key
        return RUNNING

    def halt(self, ctx) -> None:
        self._release(ctx)
        self._remaining_turn = None
        self._avoiding = False
        self._last_nav_sig = None

    def _release(self, ctx) -> None:
        if self._pressed is not None:
            ctx.actuator.send(Intent('release', key=self._pressed, tag='topo_explore'))
            self._pressed = None

    def _pick_avoid_dir(self, depth_info: Optional[dict[str, Any]]) -> float:
        if depth_info is not None:
            sec_open = depth_info.get('sector_open') or ()
            if len(sec_open) >= 3:
                left_open, right_open = float(sec_open[0]), float(sec_open[-1])
                if abs(right_open - left_open) > 0.05:
                    self._avoid_dir = 1.0 if right_open > left_open else -1.0
                    return self._avoid_dir
        return self._avoid_dir

    def _mark_graph_blocked(self, ctx, node_id: Any) -> None:
        graph = ctx.services.get('topo_graph')
        if graph is None:
            mon = ctx.services.get('topo_monitor')
            graph = getattr(mon, 'graph', None) if mon is not None else None
        if graph is None or not isinstance(node_id, int) or isinstance(node_id, bool):
            return
        total = getattr(ctx.actuator, 'look_dx_total', None)
        if isinstance(total, int) and not isinstance(total, bool):
            yaw = _yaw_from_look_total(ctx.services.get('card'), total)
            graph.mark_sector_blocked(node_id, yaw)


# ---------------------------------------------------------------- Registration & Subtree

def register_topo_leaves(registry: Registry) -> None:
    """Register topological frontier navigation conditions and action."""
    registry.register_condition('topo_looping', topo_looping)
    registry.register_condition('topo_frontier_ready', topo_frontier_ready)
    registry.register_action('explore_frontier', ExploreFrontier)


def topo_subtree(card: Any = None) -> dict[str, Any]:
    """Return a valid BT JSON subtree spec with Timeout (obeying invariant I3)."""
    budget_fn = getattr(card, 'budget_ms', None)
    budget = budget_fn('explore') if callable(budget_fn) else None
    action_ms = float(budget) if _is_finite_num(budget) and float(budget) > 0.0 else DEFAULT_EXPLORE_MS
    timeout_ms = action_ms + DEFAULT_TIMEOUT_MARGIN_MS
    return {
        'type': 'Timeout',
        'name': 'topo_explore_timeout',
        'ms': timeout_ms,
        'child': {
            'type': 'ReactiveSequence',
            'name': 'topo_frontier_explore',
            'children': [
                {'type': 'Condition', 'condition': 'topo_frontier_ready', 'args': {}},
                {
                    'type': 'Action',
                    'action': 'explore_frontier',
                    'args': {'ms': action_ms},
                },
            ],
        },
    }
