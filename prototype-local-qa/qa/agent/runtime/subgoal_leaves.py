"""Hierarchical Visual Subgoal Commitment runtime monitor and BT leaves (v4.1).

Game-agnostic (C5-clean) single-owner navigation override when 2D minimap routing
is trapped (e.g., multi-floor overhead objective, 2D GPS oscillation, motion stall,
or missing route). Combines:
- Non-blocking async VLM visual subgoal planning (agent.slm.subgoal_v4)
- Instant deterministic depth-based fallback (I1: tick never blocks on VLM)
- World-yaw FailedHeadingMemory (updated on blocked, expired, and no-progress supersede)
- Operator-pause / not-foreground freeze via bb.input_rest
- Persistent ExecuteSubgoal BT action with aligned yaw hysteresis, gentle doorway
  centering, parkour jump taps, safe crouch cleanup, and dual physical + visual
  stagnation abort with atomic subgoal transition.
"""
from __future__ import annotations

import math
import os
from collections import deque
from collections.abc import Mapping
from typing import Any, Optional

from agent.bt.registry import HOLD_LEASE_MS, Registry
from agent.contracts import Blackboard, Emit, Intent, Status, null_emit, resolve
from agent.runtime.leaves import DEFAULT_LOOK, DEFAULT_TAP_MS, _key, _send_look, look_units
from agent.slm.subgoal_v4 import COMMIT_MAX_S, COMMIT_MIN_S, plan_visual_subgoal
from agent.world.subgoal_memory import (
    DEFAULT_HFOV_DEG,
    RESET_CLASSES,
    DepthSectors,
    FailedHeadingMemory,
    SubgoalConfig,
    SubgoalPlan,
    TrapDetector,
    angle_diff_deg,
    depth_open_sectors,
    descriptor_distance,
    fast_scene_descriptor,
    wrap_deg,
)

SUCCESS, FAILURE, RUNNING = Status.SUCCESS, Status.FAILURE, Status.RUNNING
SRC = 'subgoal'
ENV_SUBGOAL = 'QA_SUBGOAL'

SUBGOAL_SUBTREE_TIMEOUT_MS = 30_000
MAX_TURN_STEP_DEG = 35.0
ALIGN_START_DEG = 18.0
ALIGN_STOP_DEG = 34.0
ALIGN_SPRINT_DEG = 12.0
TURN_SEARCH_DONE_DEG = 12.0
TURN_SEARCH_SETTLE_MS = 400.0
PARKOUR_JUMP_GAP_MS = 1_200.0
VAULT_JUMP_GAP_MS = 2_500.0
DESC_SAMPLE_MS = 500.0
STAG_SAMPLE_MS = 250.0
STAG_LAG_MS = 2_000.0
FLOOR_DROP_Y = 0.36
FLOOR_DROP_STREAK = 3


def subgoal_enabled() -> bool:
    return os.environ.get(ENV_SUBGOAL) == '1'


def _is_finite(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def _is_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _units_per_degree(card: Any) -> float:
    look = (card.control('look') if card is not None else None) or {}
    upd = look.get('units_per_degree')
    if _is_finite(upd) and float(upd) > 0.0:
        return float(upd)
    return float(DEFAULT_LOOK) / 45.0


def _yaw_from_look_total(card: Any, look_total: Optional[int]) -> float:
    if not _is_int(look_total):
        return 0.0
    return (float(look_total) / _units_per_degree(card)) % 360.0


def _card_hfov(card: Any) -> float:
    if card is not None and callable(getattr(card, 'camera', None)):
        cam = card.camera()
        if isinstance(cam, Mapping) and _is_finite(cam.get('hfov_deg')):
            val = float(cam['hfov_deg'])
            if 20.0 <= val <= 150.0:
                return val
    return DEFAULT_HFOV_DEG


def _latest_image(snap: Mapping[str, Any], frame_source: Any) -> Any:
    if frame_source is not None:
        frame = frame_source.latest()
        if frame is not None:
            return getattr(frame, 'image', frame)
    obs = snap.get('obs')
    obs_frame = getattr(obs, 'frame', None) if obs is not None else None
    if obs_frame is not None:
        return getattr(obs_frame, 'image', obs_frame)
    return None


def _thumb_diff(a: Any, b: Any) -> Optional[float]:
    if not isinstance(a, str) or not isinstance(b, str) or not a or len(a) != len(b):
        return None
    total = 0
    for ca, cb in zip(a, b):
        if not ('0' <= ca <= '9' and '0' <= cb <= '9'):
            return None
        total += abs(ord(ca) - ord(cb))
    return total / float(len(a))


class SubgoalMonitor:
    """Tick-thread coordinator for trap detection, VLM subgoal requests, and commitment."""

    def __init__(
        self,
        card: Any,
        emit: Emit = null_emit,
        *,
        advisor: Any = None,
        frame_source: Any = None,
        config: Optional[SubgoalConfig] = None,
    ) -> None:
        self._card = card
        self._emit = emit
        self._advisor = advisor
        self._frame_source = frame_source
        self.cfg = config or SubgoalConfig()
        self.trap = TrapDetector(self.cfg)
        self.memory = FailedHeadingMemory(
            sector_deg=self.cfg.sector_deg,
            ttl_ms=self.cfg.blacklist_ttl_ms,
        )
        self.plan: Optional[SubgoalPlan] = None
        self._next_id = 1
        self._plan_start_desc = None
        self._plan_aligned_ns: Optional[int] = None
        self._plan_max_desc_shift = 0.0
        self._plan_room_shifted = False
        self._last_desc_ns: Optional[int] = None
        self._floor_drop_streak = 0
        self._last_obj_id: Any = None
        self._last_trapped = False
        self._last_trap_reason = ''
        self._last_overhead_mode = False
        self._last_stable_m: Optional[int] = None
        self._last_marker_y: Optional[float] = None

        # Pending async VLM request metadata
        self._pending_ticket: Optional[int] = None
        self._pending_req_yaw: float = 0.0
        self._pending_req_hfov: float = _card_hfov(card)
        self._pending_req_overhead: bool = False
        self._pending_req_dist_m: Optional[int] = None
        self._pending_req_marker_y: Optional[float] = None
        self._last_vlm_req_ns: Optional[int] = None

        # Counters
        self.plans_started = 0
        self.plans_vlm = 0
        self.plans_fallback = 0
        self.plans_blocked = 0
        self.plans_progressed = 0
        self.plans_expired = 0
        self.plans_diverged = 0
        self.room_shifts = 0
        self.vlm_requests = 0
        self.vlm_applied = 0
        self.vlm_rejected = 0

    def reset(self) -> None:
        self.plan = None
        self._plan_start_desc = None
        self._plan_aligned_ns = None
        self._plan_max_desc_shift = 0.0
        self._plan_room_shifted = False
        self._last_desc_ns = None
        self._floor_drop_streak = 0
        self._pending_ticket = None
        self._last_trapped = False
        self._last_trap_reason = ''
        self._last_overhead_mode = False
        self.trap.reset()
        self.memory.clear()

    def update(
        self,
        snap: Mapping[str, Any],
        now_ns: int,
        bb: Blackboard,
        look_total: Optional[int] = None,
        *,
        bumps: int = 0,
    ) -> dict[str, Any]:
        belief = snap.get('belief')
        state_cls = getattr(belief, 'state_class', None) if belief is not None else None
        obs = snap.get('obs')
        signals = getattr(obs, 'signals', None) if obs is not None else None
        in_combat = isinstance(signals, Mapping) and signals.get('combat') is True
        talk_hold = snap.get('talk_hold')
        talk_active = isinstance(talk_hold, Mapping) and talk_hold.get('active') is True
        input_rest = bool(bb.get('input_rest') is True or snap.get('input_rest') is True)

        # Reset completely on death/loading
        if state_cls in RESET_CLASSES:
            if self.plan is not None:
                self._finish_plan('reset', now_ns)
            self._drain_advisor()
            self.reset()
            return self._publish(bb, now_ns, False, '')

        # Freeze cleanly when operator is intervening or window is not foreground
        if input_rest:
            if self.plan is not None:
                self._finish_plan('operator_pause', now_ns)
            self._drain_advisor()
            self._last_trapped = False
            return self._publish(bb, now_ns, False, 'input_rest')

        current_yaw = _yaw_from_look_total(self._card, look_total)
        depth = depth_open_sectors(snap.get('view'), now_ns=now_ns, default_hfov=_card_hfov(self._card))

        # Pause cleanly during non-gameplay, combat, or talk_hold
        if state_cls != 'gameplay' or not isinstance(signals, Mapping) or in_combat or talk_active:
            self._drain_advisor()
            self.trap.update(snap, now_ns, bumps=bumps, subgoal_running=(self.plan is not None))
            return self._publish(bb, now_ns, False, '')

        # Track objective ID changes
        obj = snap.get('objective')
        obj_id = obj.get('id') if isinstance(obj, Mapping) else None
        obj_changed = (obj_id is not None and self._last_obj_id is not None and obj_id != self._last_obj_id)
        if obj_id is not None:
            self._last_obj_id = obj_id
        if obj_changed:
            if self.plan is not None:
                self._finish_plan('objective_changed', now_ns, progressed=True)
            self.memory.clear()
            self.trap.clear_trap()

        # 1. Poll async VLM advisor (non-blocking)
        self._poll_vlm(snap, now_ns, current_yaw, depth)

        # 2. Update deterministic trap detector
        trap_state = self.trap.update(snap, now_ns, bumps=bumps, subgoal_running=(self.plan is not None))
        self._last_trapped = trap_state.trapped
        self._last_trap_reason = trap_state.reason
        self._last_overhead_mode = trap_state.overhead_mode
        self._last_stable_m = trap_state.stable_m
        self._last_marker_y = trap_state.marker_y

        # 3. Monitor active subgoal lifecycle (early success, room shift, divergence, timeout)
        if self.plan is not None:
            self._check_active_plan(snap, now_ns, current_yaw, signals, trap_state.stable_m, trap_state.marker_y)

        # 4. If trapped and no active subgoal, commit immediately via depth fallback + request VLM
        if self.plan is None and trap_state.trapped:
            self._start_fallback_plan(
                snap=snap,
                now_ns=now_ns,
                current_yaw=current_yaw,
                depth=depth,
                stable_m=trap_state.stable_m,
                marker_y=trap_state.marker_y,
                overhead_mode=trap_state.overhead_mode,
                trap_reason=trap_state.reason,
            )
            self._maybe_request_vlm(
                snap=snap,
                now_ns=now_ns,
                current_yaw=current_yaw,
                depth=depth,
                stable_m=trap_state.stable_m,
                marker_y=trap_state.marker_y,
                overhead_mode=trap_state.overhead_mode,
                trap_reason=trap_state.reason,
            )
        elif self.plan is not None:
            remaining_ms = (self.plan.commit_until_ns - now_ns) / 1e6
            if self.plan.source == 'depth_fallback' or remaining_ms <= 3_000.0:
                self._maybe_request_vlm(
                    snap=snap,
                    now_ns=now_ns,
                    current_yaw=current_yaw,
                    depth=depth,
                    stable_m=trap_state.stable_m,
                    marker_y=trap_state.marker_y,
                    overhead_mode=self.plan.overhead_mode or trap_state.overhead_mode,
                    trap_reason=trap_state.reason or 'active_subgoal',
                )

        return self._publish(bb, now_ns, trap_state.trapped, trap_state.reason)

    def report_blocked(
        self,
        subgoal_id: int,
        now_ns: int,
        *,
        snap: Optional[Mapping[str, Any]] = None,
        current_yaw: Optional[float] = None,
        depth: Optional[DepthSectors] = None,
    ) -> None:
        """Abort the active subgoal early after sustained blockage, blacklist its heading,
        and atomically pick the next non-blacklisted subgoal if still trapped.
        """
        if self.plan is None or self.plan.subgoal_id != subgoal_id:
            return
        overhead_mode = self.plan.overhead_mode or self._last_overhead_mode
        self.memory.mark_failed(self.plan.target_world_yaw, now_ns)
        self.plans_blocked += 1
        self._finish_plan('blocked', now_ns)
        self._last_vlm_req_ns = None
        if current_yaw is not None and self._last_trapped:
            self._start_fallback_plan(
                snap=snap or {},
                now_ns=now_ns,
                current_yaw=current_yaw,
                depth=depth,
                stable_m=self._last_stable_m,
                marker_y=self._last_marker_y,
                overhead_mode=overhead_mode,
                trap_reason=self._last_trap_reason or 'blocked_retry',
            )

    def report_scanned(
        self,
        subgoal_id: int,
        now_ns: int,
        *,
        snap: Optional[Mapping[str, Any]] = None,
        current_yaw: Optional[float] = None,
        depth: Optional[DepthSectors] = None,
    ) -> None:
        """Complete a turn_search subgoal after aligning and settling on the new view."""
        if self.plan is None or self.plan.subgoal_id != subgoal_id:
            return
        overhead_mode = self.plan.overhead_mode or self._last_overhead_mode
        self._finish_plan('scanned', now_ns)
        self._last_vlm_req_ns = None
        if current_yaw is not None and self._last_trapped:
            self._start_fallback_plan(
                snap=snap or {},
                now_ns=now_ns,
                current_yaw=current_yaw,
                depth=depth,
                stable_m=self._last_stable_m,
                marker_y=self._last_marker_y,
                overhead_mode=overhead_mode,
                trap_reason=self._last_trap_reason or 'post_scan',
            )
            if snap is not None:
                self._maybe_request_vlm(
                    snap=snap,
                    now_ns=now_ns,
                    current_yaw=current_yaw,
                    depth=depth,
                    stable_m=self._last_stable_m,
                    marker_y=self._last_marker_y,
                    overhead_mode=overhead_mode,
                    trap_reason=self._last_trap_reason or 'post_scan',
                )

    def _check_active_plan(
        self,
        snap: Mapping[str, Any],
        now_ns: int,
        current_yaw: float,
        signals: Mapping[str, Any],
        stable_m: Optional[int],
        marker_y: Optional[float],
    ) -> None:
        plan = self.plan
        if plan is None:
            return

        # Early success 1: distance dropped significantly
        if stable_m is not None and plan.start_dist_m is not None:
            if stable_m <= plan.start_dist_m - self.cfg.progress_drop_m:
                self.memory.clear()
                self.trap.clear_trap()
                self._finish_plan('dist_progressed', now_ns, progressed=True)
                return

        # Early success 2: overhead marker dropped toward eye level (changed floor!)
        if (
            plan.start_marker_y is not None
            and plan.start_marker_y < self.cfg.overhead_top_y
            and signals.get('marker_seen') is True
            and signals.get('marker_edge') == 'none'
            and marker_y is not None
            and marker_y >= FLOOR_DROP_Y
        ):
            self._floor_drop_streak += 1
            if self._floor_drop_streak >= FLOOR_DROP_STREAK:
                self.memory.clear()
                self.trap.clear_trap()
                self._finish_plan('floor_changed', now_ns, progressed=True)
                return
        else:
            self._floor_drop_streak = 0

        # Anti-divergence leash
        if stable_m is not None and plan.start_dist_m is not None:
            max_div = self.cfg.overhead_divergence_m if plan.overhead_mode else self.cfg.max_divergence_m
            if stable_m >= plan.start_dist_m + max_div:
                self.memory.mark_failed(plan.target_world_yaw, now_ns)
                self.plans_diverged += 1
                self._finish_plan('diverged', now_ns)
                return

        # Periodic visual descriptor shift check ONLY AFTER aligned (never count in-place turning!)
        aligned = angle_diff_deg(current_yaw, plan.target_world_yaw) <= 22.0
        if plan.goal_kind != 'turn_search' and aligned:
            if self._plan_aligned_ns is None:
                self._plan_aligned_ns = now_ns
                self._plan_start_desc = fast_scene_descriptor(_latest_image(snap, self._frame_source))
                self._last_desc_ns = now_ns
            elif self._last_desc_ns is None or (now_ns - self._last_desc_ns) / 1e6 >= DESC_SAMPLE_MS:
                self._last_desc_ns = now_ns
                desc = fast_scene_descriptor(_latest_image(snap, self._frame_source))
                if desc is not None:
                    if self._plan_start_desc is None:
                        self._plan_start_desc = desc
                    else:
                        dist = descriptor_distance(self._plan_start_desc, desc)
                        if dist > self._plan_max_desc_shift:
                            self._plan_max_desc_shift = dist
                        walked_ms = (now_ns - self._plan_aligned_ns) / 1e6
                        if (
                            not self._plan_room_shifted
                            and walked_ms >= 3_000.0
                            and dist >= self.cfg.room_shift_dist
                        ):
                            self._plan_room_shifted = True
                            self.room_shifts += 1
                            self.memory.clear()

        # Timeout
        if now_ns >= plan.commit_until_ns:
            if (
                plan.goal_kind != 'turn_search'
                and not self._plan_room_shifted
                and self._plan_max_desc_shift < 0.16
            ):
                self.memory.mark_failed(plan.target_world_yaw, now_ns)
            self.plans_expired += 1
            self._finish_plan('expired', now_ns)

    def _activate_plan(
        self,
        *,
        goal_kind: str,
        target_world_yaw: float,
        commit_s: int,
        climb_taps: int,
        crouch: bool,
        source: str,
        reason: str,
        now_ns: int,
        snap: Mapping[str, Any],
        stable_m: Optional[int],
        marker_y: Optional[float],
        overhead_mode: bool,
    ) -> SubgoalPlan:
        if self.plan is not None:
            self._finish_plan('superseded', now_ns)
        sub_id = self._next_id
        self._next_id += 1
        plan = SubgoalPlan(
            subgoal_id=sub_id,
            goal_kind=goal_kind,
            target_world_yaw=float(target_world_yaw) % 360.0,
            created_ns=now_ns,
            commit_until_ns=now_ns + int(commit_s * 1e9),
            climb_taps=int(climb_taps),
            crouch=bool(crouch),
            source=source,
            reason=str(reason)[:140],
            start_dist_m=stable_m,
            start_marker_y=marker_y,
            overhead_mode=bool(overhead_mode),
        )
        self.plan = plan
        self._plan_start_desc = None
        self._plan_aligned_ns = None
        self._plan_max_desc_shift = 0.0
        self._plan_room_shifted = False
        self._last_desc_ns = None
        self._floor_drop_streak = 0
        self.plans_started += 1
        if source.startswith('vlm'):
            self.plans_vlm += 1
        else:
            self.plans_fallback += 1
        self._emit(SRC, 'subgoal_start', {
            'id': plan.subgoal_id,
            'kind': plan.goal_kind,
            'yaw': round(plan.target_world_yaw, 1),
            'commit_s': int(commit_s),
            'source': plan.source,
            'reason': plan.reason,
            'climb_taps': plan.climb_taps,
            'crouch': plan.crouch,
            'overhead': plan.overhead_mode,
        })
        return plan

    def _finish_plan(self, result: str, now_ns: int, *, progressed: bool = False) -> None:
        plan = self.plan
        if plan is None:
            return
        if progressed:
            self.plans_progressed += 1
        ms = max(0.0, (now_ns - plan.created_ns) / 1e6)
        self._emit(SRC, 'subgoal_end', {
            'id': plan.subgoal_id,
            'kind': plan.goal_kind,
            'result': result,
            'ms': round(ms, 1),
            'room_shifted': self._plan_room_shifted,
            'desc_shift': round(self._plan_max_desc_shift, 3),
        })
        self.plan = None
        self._plan_start_desc = None
        self._plan_aligned_ns = None
        self._floor_drop_streak = 0

    def _start_fallback_plan(
        self,
        *,
        snap: Mapping[str, Any],
        now_ns: int,
        current_yaw: float,
        depth: Optional[DepthSectors],
        stable_m: Optional[int],
        marker_y: Optional[float],
        overhead_mode: bool,
        trap_reason: str,
    ) -> SubgoalPlan:
        target_yaw, goal_kind, reason = self.memory.pick_next_heading(current_yaw, depth, now_ns)
        commit_s = self.cfg.turn_search_commit_s if goal_kind == 'turn_search' else self.cfg.default_commit_s
        climb_taps = 2 if goal_kind == 'parkour_climb' else 0
        return self._activate_plan(
            goal_kind=goal_kind,
            target_world_yaw=target_yaw,
            commit_s=commit_s,
            climb_taps=climb_taps,
            crouch=False,
            source='depth_fallback',
            reason=f'{trap_reason}:{reason}',
            now_ns=now_ns,
            snap=snap,
            stable_m=stable_m,
            marker_y=marker_y,
            overhead_mode=overhead_mode,
        )

    def _maybe_request_vlm(
        self,
        *,
        snap: Mapping[str, Any],
        now_ns: int,
        current_yaw: float,
        depth: Optional[DepthSectors],
        stable_m: Optional[int],
        marker_y: Optional[float],
        overhead_mode: bool,
        trap_reason: str,
    ) -> None:
        if self._advisor is None:
            return
        if callable(getattr(self._advisor, 'busy', None)) and self._advisor.busy():
            return
        if self._last_vlm_req_ns is not None and (now_ns - self._last_vlm_req_ns) / 1e6 < self.cfg.vlm_min_gap_ms:
            return
        img = _latest_image(snap, self._frame_source)
        if img is None:
            return
        obj = snap.get('objective')
        obj_text = str(obj.get('text') or '') if isinstance(obj, Mapping) else ''
        if not obj_text:
            text_map = snap.get('text')
            if isinstance(text_map, Mapping):
                obj_text = str(text_map.get('quest') or '')
        avoid_rel = self.memory.avoid_relative_degrees(current_yaw, now_ns)
        depth_dict = None
        if depth is not None:
            depth_dict = {
                'left_open': depth.left_open,
                'center_open': depth.center_open,
                'right_open': depth.right_open,
                'front_blocked': depth.front_blocked,
                'upper_climbable': depth.upper_climbable,
            }
        system, user_text, schema, validate = plan_visual_subgoal(
            objective=obj_text,
            dist_m=stable_m,
            overhead_goal=overhead_mode,
            trap_reason=trap_reason,
            avoid_relative_deg=avoid_rel,
            depth_sectors=depth_dict,
        )
        belief = snap.get('belief')
        b_ver = int(getattr(belief, 'version', 0) or 0)
        ticket = self._advisor.request(
            'subgoal_v4', system, user_text, schema, b_ver, image=img, validate=validate,
        )
        self._pending_ticket = ticket
        self._pending_req_yaw = current_yaw
        self._pending_req_hfov = depth.hfov_deg if depth is not None else _card_hfov(self._card)
        self._pending_req_overhead = bool(overhead_mode)
        self._pending_req_dist_m = stable_m
        self._pending_req_marker_y = marker_y
        self._last_vlm_req_ns = now_ns
        self.vlm_requests += 1

    def _drain_advisor(self) -> None:
        if self._advisor is None:
            return
        while True:
            res = self._advisor.poll()
            if res is None:
                break
            if not res.ok:
                self.vlm_rejected += 1

    def _poll_vlm(
        self,
        snap: Mapping[str, Any],
        now_ns: int,
        current_yaw: float,
        depth: Optional[DepthSectors],
    ) -> None:
        if self._advisor is None:
            return
        while True:
            res = self._advisor.poll()
            if res is None:
                break
            if res.kind != 'subgoal_v4':
                continue
            if self._pending_ticket is not None and res.ticket != self._pending_ticket:
                continue
            if not res.ok or not isinstance(res.data, Mapping):
                self.vlm_rejected += 1
                continue
            data = res.data
            goal_kind = str(data['goal_kind'])
            target_x = float(data['target_x'])
            commit_s = max(COMMIT_MIN_S, min(COMMIT_MAX_S, int(data['commit_s'])))
            climb_taps = int(data['climb_taps'])
            crouch = bool(data['crouch'])
            reason = str(data['reason'])

            # Before superseding a long-running plan that made no visual progress, blacklist its heading!
            should_apply = (
                self.plan is None
                or self.plan.source == 'depth_fallback'
                or (self.plan.commit_until_ns - now_ns) / 1e6 <= 3_500.0
            )
            just_failed_yaw: Optional[float] = None
            if should_apply and self.plan is not None and self.plan.goal_kind != 'turn_search':
                elapsed_ms = (now_ns - self.plan.created_ns) / 1e6
                if elapsed_ms >= 4_000.0 and not self._plan_room_shifted and self._plan_max_desc_shift < 0.16:
                    self.memory.mark_failed(self.plan.target_world_yaw, now_ns)
                    just_failed_yaw = self.plan.target_world_yaw

            if goal_kind == 'turn_search':
                if angle_diff_deg(current_yaw, self._pending_req_yaw) > 55.0:
                    continue
                turn_sign = -1.0 if target_x < 0.5 else 1.0
                cand_yaw = (self._pending_req_yaw + turn_sign * 105.0) % 360.0
                if self.memory.is_blocked(cand_yaw, now_ns):
                    cand_yaw, _, _ = self.memory.pick_next_heading(current_yaw, depth, now_ns)
                target_yaw = cand_yaw
                commit_s = min(commit_s, self.cfg.turn_search_commit_s)
                source = 'vlm'
            else:
                rel_deg = (target_x - 0.5) * self._pending_req_hfov
                target_yaw = (self._pending_req_yaw + rel_deg) % 360.0
                source = 'vlm'
                same_as_failed = (
                    just_failed_yaw is not None and angle_diff_deg(target_yaw, just_failed_yaw) < 30.0
                )
                if (
                    goal_kind not in ('parkour_climb', 'crouch_through')
                    and (self.memory.is_blocked(target_yaw, now_ns) or same_as_failed)
                ):
                    target_yaw, goal_kind, shift_why = self.memory.pick_next_heading(current_yaw, depth, now_ns)
                    reason = f'avoided_failed:{shift_why}'
                    source = 'vlm_shifted'

            self.vlm_applied += 1
            self._emit(SRC, 'subgoal_vlm_plan', {
                'kind': goal_kind,
                'target_x': round(target_x, 3),
                'yaw': round(target_yaw, 1),
                'commit_s': commit_s,
                'climb_taps': climb_taps,
                'crouch': crouch,
                'ms': round(float(res.ms), 1),
                'reason': reason,
            })

            if should_apply:
                self._activate_plan(
                    goal_kind=goal_kind,
                    target_world_yaw=target_yaw,
                    commit_s=commit_s,
                    climb_taps=climb_taps,
                    crouch=crouch,
                    source=source,
                    reason=reason,
                    now_ns=now_ns,
                    snap=snap,
                    stable_m=self._pending_req_dist_m,
                    marker_y=self._pending_req_marker_y,
                    overhead_mode=self._pending_req_overhead,
                )

    def _publish(self, bb: Blackboard, now_ns: int, trapped: bool, trap_reason: str) -> dict[str, Any]:
        plan = self.plan
        payload = {
            'active': plan is not None,
            'trapped': bool(trapped),
            'trap_reason': trap_reason,
            'id': plan.subgoal_id if plan is not None else 0,
            'kind': plan.goal_kind if plan is not None else '',
            'target_yaw': round(plan.target_world_yaw, 1) if plan is not None else None,
            'source': plan.source if plan is not None else '',
            'failed_sectors': self.memory.active_sectors(now_ns),
        }
        bb.set('subgoal', payload)
        return payload

    def stats(self) -> dict[str, Any]:
        return {
            'active': self.plan is not None,
            'plans_started': self.plans_started,
            'plans_vlm': self.plans_vlm,
            'plans_fallback': self.plans_fallback,
            'plans_blocked': self.plans_blocked,
            'plans_progressed': self.plans_progressed,
            'plans_expired': self.plans_expired,
            'plans_diverged': self.plans_diverged,
            'room_shifts': self.room_shifts,
            'vlm_requests': self.vlm_requests,
            'vlm_applied': self.vlm_applied,
            'vlm_rejected': self.vlm_rejected,
        }


# ---------------------------------------------------------------- BT Condition & Action


def subgoal_active(ctx) -> bool:
    """True when a committed v4 subgoal owns navigation (never during combat/talk/pause/non-gameplay)."""
    monitor = ctx.services.get('subgoal_monitor')
    if monitor is None or monitor.plan is None:
        return False
    if ctx.snap.get('input_rest') is True:
        return False
    if resolve(ctx.snap, 'belief.state_class') != 'gameplay':
        return False
    obs = ctx.snap.get('obs')
    signals = getattr(obs, 'signals', None) if obs is not None else None
    if isinstance(signals, Mapping) and signals.get('combat') is True:
        return False
    if resolve(ctx.snap, 'talk_hold.active') is True:
        return False
    return True


class ExecuteSubgoal:
    """Persistent BT action executing the currently committed SubgoalPlan."""

    def __init__(self) -> None:
        self._active_id: int = 0
        self._last_ns: Optional[int] = None
        self._blocked_ms: float = 0.0
        self._stagnant_ms: float = 0.0
        self._settle_ms: float = 0.0
        self._crouched: bool = False
        self._holding_fwd: bool = False
        self._holding_sprint: bool = False
        self._walking_aligned: bool = False
        self._climb_taps_done: int = 0
        self._last_jump_ns: Optional[int] = None
        self._last_stag_sample_ns: Optional[int] = None
        self._stag_hist: deque[tuple[int, float, Optional[str], Any]] = deque(maxlen=24)

    def start(self, ctx) -> None:
        self._last_ns = ctx.now_ns
        self._blocked_ms = 0.0
        self._stagnant_ms = 0.0
        self._settle_ms = 0.0
        self._walking_aligned = False
        self._last_stag_sample_ns = None
        self._stag_hist.clear()

    def _release_move(self, ctx) -> None:
        if self._holding_sprint:
            sk = _key(ctx, 'sprint')
            if sk:
                ctx.actuator.send(Intent('release', key=sk, tag='subgoal'))
            self._holding_sprint = False
        if self._holding_fwd:
            fk = _key(ctx, 'forward')
            if fk:
                ctx.actuator.send(Intent('release', key=fk, tag='subgoal'))
            self._holding_fwd = False
        self._walking_aligned = False

    def _ensure_crouch(self, ctx, want: bool) -> None:
        if want == self._crouched:
            return
        if want:
            obs = ctx.snap.get('obs')
            signals = getattr(obs, 'signals', None) if obs is not None else None
            stance = signals.get('stance') if isinstance(signals, Mapping) else None
            if stance == 'crouch' or resolve(ctx.snap, 'stealth.stance') == 'crouch':
                return
        ck = _key(ctx, 'crouch')
        if not ck:
            self._crouched = False
            return
        if ctx.actuator.send(Intent('tap', key=ck, ms=max(DEFAULT_TAP_MS, 100), tag='subgoal_crouch')):
            self._crouched = want

    def _update_stagnation(
        self,
        ctx,
        monitor: SubgoalMonitor,
        now_ns: int,
        dt_ms: float,
        cur_yaw: float,
    ) -> bool:
        """Detect zero real movement while holding forward (works even crouched/facing glass doors)."""
        if self._last_stag_sample_ns is None or (now_ns - self._last_stag_sample_ns) / 1e6 >= STAG_SAMPLE_MS:
            self._last_stag_sample_ns = now_ns
            obs = ctx.snap.get('obs')
            signals = getattr(obs, 'signals', None) if obs is not None else None
            thumb = signals.get('route_thumb') if isinstance(signals, Mapping) else None
            desc = None
            if not isinstance(thumb, str) or not thumb:
                img = _latest_image(ctx.snap, ctx.services.get('frame_source'))
                desc = fast_scene_descriptor(img)
            self._stag_hist.append((now_ns, cur_yaw, thumb if isinstance(thumb, str) else None, desc))

        # Find oldest sample at least STAG_LAG_MS ago
        ref = None
        for item in self._stag_hist:
            if (now_ns - item[0]) / 1e6 >= STAG_LAG_MS:
                ref = item
            else:
                break
        if ref is None or not self._stag_hist:
            return False

        cur = self._stag_hist[-1]
        if angle_diff_deg(cur[1], ref[1]) > 22.0:
            self._stagnant_ms = max(0.0, self._stagnant_ms - dt_ms)
            return False

        stagnant_now = False
        td = _thumb_diff(cur[2], ref[2])
        if td is not None:
            stagnant_now = td < monitor.cfg.stagnation_thumb_min
        elif cur[3] is not None and ref[3] is not None:
            stagnant_now = descriptor_distance(cur[3], ref[3]) < monitor.cfg.stagnation_desc_min

        if stagnant_now:
            self._stagnant_ms += dt_ms
        else:
            self._stagnant_ms = max(0.0, self._stagnant_ms - dt_ms * 1.5)
        return self._stagnant_ms >= monitor.cfg.stagnation_abort_ms

    def tick(self, ctx) -> Status:
        monitor: Optional[SubgoalMonitor] = ctx.services.get('subgoal_monitor')
        if monitor is None or monitor.plan is None or ctx.snap.get('input_rest') is True:
            self._release_move(ctx)
            self._ensure_crouch(ctx, False)
            self._active_id = 0
            return FAILURE

        plan = monitor.plan
        card = ctx.services.get('card')
        now_ns = ctx.now_ns
        dt_ms = 0.0 if self._last_ns is None else min(max((now_ns - self._last_ns) / 1e6, 0.0), 500.0)
        self._last_ns = now_ns

        # Plan switched cleanly
        if plan.subgoal_id != self._active_id:
            self._active_id = plan.subgoal_id
            self._blocked_ms = 0.0
            self._stagnant_ms = 0.0
            self._settle_ms = 0.0
            self._walking_aligned = False
            self._climb_taps_done = 0
            self._last_jump_ns = None
            self._last_stag_sample_ns = None
            self._stag_hist.clear()
            if not plan.crouch and self._crouched:
                self._ensure_crouch(ctx, False)

        # Manage crouch posture
        if plan.crouch:
            self._ensure_crouch(ctx, True)
        elif self._crouched:
            self._ensure_crouch(ctx, False)

        look_total = getattr(ctx.actuator, 'look_dx_total', 0)
        cur_yaw = _yaw_from_look_total(card, look_total)
        err_deg = wrap_deg(plan.target_world_yaw - cur_yaw)
        depth = depth_open_sectors(ctx.snap.get('view'), now_ns=now_ns, default_hfov=_card_hfov(card))

        # Mode A: turn_search — rotate cleanly to scan a new direction, settle, then atomically advance
        if plan.goal_kind == 'turn_search':
            self._release_move(ctx)
            if abs(err_deg) > TURN_SEARCH_DONE_DEG:
                step = max(-MAX_TURN_STEP_DEG, min(MAX_TURN_STEP_DEG, err_deg * 0.7))
                units = look_units(card, step)
                if units != 0:
                    _send_look(ctx, units)
                self._settle_ms = 0.0
                return RUNNING
            self._settle_ms += dt_ms
            if self._settle_ms >= TURN_SEARCH_SETTLE_MS:
                monitor.report_scanned(
                    plan.subgoal_id, now_ns, snap=ctx.snap, current_yaw=cur_yaw, depth=depth,
                )
                return RUNNING if monitor.plan is not None else SUCCESS
            return RUNNING

        # Mode B: committed locomotion with yaw alignment hysteresis (prevents w down/up chattering)
        stop_thresh = ALIGN_STOP_DEG if self._walking_aligned else ALIGN_START_DEG
        if abs(err_deg) > stop_thresh:
            self._release_move(ctx)
            step = max(-MAX_TURN_STEP_DEG, min(MAX_TURN_STEP_DEG, err_deg * 0.65))
            units = look_units(card, step)
            if units != 0:
                _send_look(ctx, units)
            return RUNNING

        self._walking_aligned = True

        # Aligned: gentle heading-hold + bounded doorway centering
        steer_deg = err_deg * 0.4
        if depth is not None and plan.goal_kind in ('walk_through_exit', 'climb_stairs'):
            asym = depth.right_open - depth.left_open
            if abs(asym) >= 0.12:
                steer_deg += max(-8.0, min(8.0, asym * 10.0))
        if abs(steer_deg) >= 3.0:
            step = max(-18.0, min(18.0, steer_deg))
            units = look_units(card, step)
            if units != 0:
                _send_look(ctx, units)

        # Hold forward
        fk = _key(ctx, 'forward')
        if fk:
            if ctx.actuator.send(Intent('hold', key=fk, ms=HOLD_LEASE_MS, tag='subgoal')):
                self._holding_fwd = True

        # Optional sprint when clear, aligned, standing, and not climbing
        want_sprint = (
            not self._crouched
            and plan.goal_kind in ('walk_through_exit', 'climb_stairs')
            and abs(err_deg) <= ALIGN_SPRINT_DEG
            and (depth is None or not depth.front_blocked)
        )
        sk = _key(ctx, 'sprint')
        if sk:
            if want_sprint:
                if ctx.actuator.send(Intent('hold', key=sk, ms=HOLD_LEASE_MS, tag='subgoal')):
                    self._holding_sprint = True
            elif self._holding_sprint:
                ctx.actuator.send(Intent('release', key=sk, tag='subgoal'))
                self._holding_sprint = False

        # Parkour climb or opportunistic low-ledge vault
        jk = _key(ctx, 'jump')
        if jk:
            since_jump = 1e9 if self._last_jump_ns is None else (now_ns - self._last_jump_ns) / 1e6
            if plan.climb_taps > 0 and self._climb_taps_done < plan.climb_taps and since_jump >= PARKOUR_JUMP_GAP_MS:
                if ctx.actuator.send(Intent('tap', key=jk, ms=DEFAULT_TAP_MS, tag='subgoal_jump')):
                    self._climb_taps_done += 1
                    self._last_jump_ns = now_ns
            elif (
                depth is not None
                and depth.upper_climbable
                and not self._crouched
                and since_jump >= VAULT_JUMP_GAP_MS
            ):
                if ctx.actuator.send(Intent('tap', key=jk, ms=DEFAULT_TAP_MS, tag='subgoal_vault')):
                    self._last_jump_ns = now_ns

        # Dual early blocked detection: (1) physical/depth blocked OR (2) visual/minimap stagnation
        view = ctx.snap.get('view')
        motion_stalled = isinstance(view, Mapping) and view.get('motion_stalled') is True
        physically_blocked = (
            ctx.snap.get('blocked') is True
            or motion_stalled
            or (depth is not None and depth.front_blocked and not depth.upper_climbable)
        )
        if physically_blocked:
            self._blocked_ms += dt_ms
        else:
            self._blocked_ms = max(0.0, self._blocked_ms - dt_ms * 1.5)

        stagnant_abort = self._update_stagnation(ctx, monitor, now_ns, dt_ms, cur_yaw)
        if self._blocked_ms >= monitor.cfg.blocked_abort_ms or stagnant_abort:
            self._release_move(ctx)
            self._ensure_crouch(ctx, False)
            monitor.report_blocked(
                plan.subgoal_id, now_ns, snap=ctx.snap, current_yaw=cur_yaw, depth=depth,
            )
            self._blocked_ms = 0.0
            self._stagnant_ms = 0.0
            self._stag_hist.clear()
            return RUNNING if monitor.plan is not None else FAILURE

        return RUNNING

    def halt(self, ctx) -> None:
        self._release_move(ctx)
        self._ensure_crouch(ctx, False)
        self._active_id = 0
        self._blocked_ms = 0.0
        self._stagnant_ms = 0.0
        self._settle_ms = 0.0
        self._stag_hist.clear()


def subgoal_subtree(card: Any = None) -> dict:
    """Reusable BT subtree executing the committed v4 visual subgoal."""
    return {
        'type': 'Timeout',
        'ms': SUBGOAL_SUBTREE_TIMEOUT_MS,
        'child': {'type': 'Action', 'action': 'execute_subgoal', 'args': {}},
    }


def register_subgoal_leaves(registry: Registry) -> None:
    registry.register_condition('subgoal_active', subgoal_active)
    registry.register_action('execute_subgoal', ExecuteSubgoal)
