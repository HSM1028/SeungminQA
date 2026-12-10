"""Hierarchical Visual Subgoal Commitment runtime monitor and BT leaves (v4.3).

Game-agnostic (C5-clean) single-owner navigation override when 2D minimap routing
is trapped (overhead floor chevron, 2D GPS spin/oscillation, motion/stationary
stall, or missing route). Combines:
- Parameterized UI up-chevron elevation detector (3D world marker + minimap marker,
  using card HSV/ROI specs only; zero false positives from route lines)
- Low-light gamma lift applied strictly to VLM request copies in dark interiors
- Non-blocking async VLM visual subgoal planning (agent.slm.subgoal_v4)
- Instant deterministic depth-based fallback (I1: tick never blocks on VLM)
- Protected multi-step parkour_climb with tight 320ms double-tap mantle bursts
  and altitude-gain extension
- World-yaw FailedHeadingMemory (updated on blocked, expired, and no-progress supersede)
- Operator-pause / not-foreground freeze via bb.input_rest
"""
from __future__ import annotations

import math
import os
import re
from collections import deque
from collections.abc import Mapping
from dataclasses import replace as _dc_replace
from typing import Any, Optional

import cv2
import numpy as np

from agent.bt.registry import HOLD_LEASE_MS, Registry
from agent.contracts import Blackboard, Emit, Intent, Status, null_emit, resolve
from agent.control.smooth_motor import (
    SmoothLookState,
    corner_slide_direction,
    send_smooth_look,
    smooth_turn_step_deg,
)
from agent.runtime.leaves import DEFAULT_LOOK, DEFAULT_TAP_MS, MAX_MOVE, _key, _send_look, look_units
from agent.slm.subgoal_v4 import COMMIT_MAX_S, COMMIT_MIN_S, plan_visual_subgoal
from agent.world.subgoal_memory import (
    DEFAULT_HFOV_DEG,
    RESET_CLASSES,
    DepthSectors,
    EgoCeilingRing,
    FailedHeadingMemory,
    PanoramicPlaceMemory,
    PanoramaViewBuffer,
    SubgoalConfig,
    SubgoalPlan,
    TrapDetector,
    angle_diff_deg,
    depth_open_sectors,
    descriptor_distance,
    fast_scene_descriptor,
    map_three_view_target_yaw,
    stitch_three_view,
    thumb_diff,
    wrap_deg,
)

SUCCESS, FAILURE, RUNNING = Status.SUCCESS, Status.FAILURE, Status.RUNNING
SRC = 'subgoal'
ENV_SUBGOAL = 'QA_SUBGOAL'
ENV_VLM_MODE = 'QA_VLM_MODE'  # 'hybrid' (default) | 'emergency' | 'always'

SUBGOAL_SUBTREE_TIMEOUT_MS = 30_000
MAX_TURN_STEP_DEG = 35.0
ALIGN_START_DEG = 18.0
ALIGN_STOP_DEG = 34.0
MOVE_WHILE_TURN_DEG = 46.0
ALIGN_SPRINT_DEG = 14.0
TURN_SEARCH_DONE_DEG = 12.0
TURN_SEARCH_SETTLE_MS = 400.0
TURN_SEARCH_VLM_WAIT_MS = 3_400.0
TURN_SEARCH_MIN_STEP_DEG = 55.0
TURN_SEARCH_MAX_STREAK = 2
TURN_SEARCH_REPOS_MIN_S = 4
TURN_SEARCH_REPOS_MAX_S = 6
DIVERGE_BLOCK_SPREAD_DEG = 22.0
SIDESTEP_TRIGGER_MS = 1_100.0
CORNER_SLIDE_TRIGGER_MS = 350.0
SIDESTEP_HOLD_MS = 450.0
BACKSTEP_HOLD_MS = 280.0
SEVERE_BACKSTEP_HOLD_MS = 520.0
TURN_SEARCH_BACKSTEP_MS = 360.0
CLOSE_NAV_DIST_M = 18
CLOSE_MAX_DIVERGENCE_M = 12
PERIMETER_ARC_DIST_M = 12
PERIMETER_ARC_DEG = 55.0
PERIMETER_ARC_WIDE_DEG = 95.0
PERIMETER_ARC_COMMIT_S = 5
PERIMETER_ARC_PROTECT_MS = 4_000.0
EYE_LEVEL_CHEVRON_Y = 0.41
CLOSE_FALLBACK_COMMIT_S = 7
LOW_HEADROOM_CLIMB_VETO_THRESH = 0.88
LOW_HEADROOM_CEIL_THRESH = 0.92
LOW_HEADROOM_SEVERE_THRESH = 1.25
CLIMB_FLAT_BYPASS_OPEN = 0.68
ROUTE_DETOUR_LOOP_COUNT = 4
ROUTE_DETOUR_LOOP_WINDOW_MS = 25_000.0
ROUTE_HIDDEN_DEBOUNCE_MS = 2_500.0
ROUTE_COLD_START_GRACE_MS = 5_000.0
ROUTE_RETURN_STREAK = 4
FOLDED_OVERHEAD_REACH_PX = 32.0
FOLDED_OVERHEAD_HOLD_MS = 1_500.0
OVERHEAD_HANDBACK_MIN_M = 35
OVERHEAD_HANDBACK_REACH_PX = 55.0
LOCKED_DOOR_BYPASS_MS = 28_000.0
LOCKED_DOOR_EVENT_FRESH_MS = 1_500.0
LOCKED_DOOR_CLEAR_DROP_M = 12
LOCKED_DOOR_AVOID_DEG = 55.0
AFFORDANCE_BLOCKED_YAW_DEG = 25.0
AFFORDANCE_BLOCKED_HOLD_MS = 12_000.0
OPERATOR_RESUME_COOLDOWN_MS = 1_200.0
RETREAT_ESCAPE_OPEN_MIN = 0.45
FLAT_WALK_CLEAR_STREAK = 2
CLIMB_PROACTIVE_LH_MIN_AGE_MS = 1_400.0
CLIMB_PROACTIVE_LH_SUSTAIN_MS = 700.0
CLIMB_PROACTIVE_LH_EXTREME_CEIL = 2.20
AFFORDANCE_MAX_AGE_MS = 600.0
AFFORDANCE_WALK_MIN = 0.62
AFFORDANCE_CLIMB_MIN = 0.72
AFFORDANCE_CLIMB_SOLO_MIN = 0.84
STUCK_V5_MAX_AGE_MS = 1_000.0
STUCK_V5_MIN_PROB = 0.65
STUCK_V5_MIN_STREAK_MS = 1_500.0
EMERGENCY_VLM_CONF_THRESH = 0.55
EMERGENCY_VLM_STALL_MS = 10_000.0
MANTLE_SECOND_TAP_MS = 320.0
MANTLE_BURST_COOLDOWN_MS = 1_400.0
MANTLE_TAP_HOLD_MS = 120
CLIMB_PROTECT_MS = 5_500.0
CLIMB_COMMIT_MAX_S = 8
CLIMB_BLOCKED_MULT = 1.4
CLIMB_STAG_GRACE_MS = 3_500.0
CLIMB_OVERSHOOT_MIN_MS = 3_500.0
CLIMB_OVERSHOOT_OPEN = 0.72
CLIMB_ELEVATED_HOLD_MS = 12_000.0
CLIMB_SLOW_HOLD_MS = 4_000.0
CLIMB_PROBE_FIRST_DEG = 68.0
CLIMB_PROBE_SECOND_DEG = 78.0
CLIMB_PROBE_MAX = 2
CLIMB_PROBE_VLM_WAIT_MS = 2_800.0
SIDE_CACHE_TTL_MS = 2_500.0
SIDE_CACHE_MAX_YAW_DEG = 35.0
OPPOSITE_EXIT_TURN_DEG = 60.0
VAULT_JUMP_GAP_MS = 2_200.0
DESC_SAMPLE_MS = 500.0
CHEVRON_SAMPLE_MS = 400.0
CHEVRON_WINDOW_MS = 4_000.0
CHEVRON_HOLD_MS = 12_000.0
CHEVRON_CONFIRM_HITS = 2
CHEVRON_CLEAR_MISS_STREAK = 3
CHEVRON_CLEAR_MIN_AGE_MS = 3_500.0
CHEVRON_RECENT_CLIMB_MS = 4_000.0
MIN_DIST_CHECK_MS = 1_500.0
STAG_SAMPLE_MS = 250.0
STAG_LAG_MS = 2_000.0
FLOOR_DROP_Y = 0.36
FLOOR_DROP_STREAK = 2
FLOOR_DROP_MIN_AGE_MS = 1_200.0
FLOOR_DROP_MIN_MS = 350.0
COLD_START_CHEVRON_GRACE_MS = 2_500.0
EDGE_LOWER_CHEVRON_Y = 0.50
DIRECT_PUSH_PROBE_COMMIT_S = 8
DIRECT_PUSH_PROBE_PROTECT_MS = 5_000.0
DIRECT_PROBE_SETTLE_MS = 120.0
DIRECT_PROBE_DWELL_MS = 2_400.0
DIRECT_PROBE_LOCK_HOLD_MS = 900.0
DIRECT_PROBE_LOCK_MAX_MS = 3_000.0
DIRECT_PROBE_PITCH_MAX_DEG = 20.0
DIRECT_PROBE_REFACE_MAX_MS = 2_400.0
DIRECT_PROBE_EDGE_DEG = 48.0
DIRECT_PROBE_PITCH_DOWN_DEG = 14.0
DIRECT_PROBE_PITCH_STEP_DEG = 4.0
DIRECT_PROBE_GLANCE_DEG = 20.0
DIRECT_PROBE_BLIND_COOLDOWN_MS = 8_000.0
BEHIND_GUARD_DIST_M = 35
ALT_GAIN_MARKER_DY = 0.06
LOW_LIGHT_LUMA_THRESH = 65.0
VERY_DARK_LUMA_THRESH = 35.0
_GAMMA_LUT = np.clip(((np.arange(256, dtype=np.float32) / 255.0) ** 0.48) * 255.0, 0, 255).astype(np.uint8)
_GAMMA_LUT_DARK = np.clip(((np.arange(256, dtype=np.float32) / 255.0) ** 0.38) * 255.0, 0, 255).astype(np.uint8)


def subgoal_enabled() -> bool:
    return os.environ.get(ENV_SUBGOAL) == '1'


def _is_finite(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def _is_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _backstep_gameplay_ok(ctx: Any) -> bool:
    """Require live gameplay on snap.belief and any initialized bb.belief for watchdog-restricted 's' intents."""
    snap_bel = ctx.snap.get('belief') if isinstance(ctx.snap, Mapping) else None
    if getattr(snap_bel, 'state_class', None) != 'gameplay':
        return False
    bb = getattr(ctx, 'bb', None)
    bel = bb.get('belief') if bb is not None else None
    if bel is not None and getattr(bel, 'state_class', None) != 'gameplay':
        snap_v = getattr(snap_bel, 'version', None)
        bb_v = getattr(bel, 'version', None)
        is_uninit_initial = (
            getattr(bel, 'state_class', None) == 'unknown'
            and type(bb_v) is int and bb_v == 0
            and type(snap_v) is int and snap_v > 0
        )
        if not is_uninit_initial:
            return False
    return True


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


def _stuck_v5_active(snap: Mapping[str, Any], now_ns: int) -> bool:
    """True when TemporalStuckHead reports a fresh, sustained physical wedge (never during false-freeze)."""
    sv = snap.get('stuck_v5') if isinstance(snap, Mapping) else None
    if not isinstance(sv, Mapping):
        return False
    t_ns = sv.get('t_ns')
    ps = sv.get('p_stuck')
    pf = sv.get('p_false_freeze', 0.0)
    st_ms = sv.get('streak_ms', 0.0)
    if not (_is_finite(t_ns) and _is_finite(ps) and _is_finite(pf) and _is_finite(st_ms)):
        return False
    age_ms = (now_ns - float(t_ns)) / 1e6
    if age_ms < -50.0 or age_ms > STUCK_V5_MAX_AGE_MS:
        return False
    return float(ps) >= STUCK_V5_MIN_PROB and float(st_ms) >= STUCK_V5_MIN_STREAK_MS and float(pf) < 0.50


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


def enhance_low_light(image: Any) -> Any:
    """Return a gamma-lifted copy ONLY when the frame is very dark (mean luma < 65).

    Never mutates the original captured buffer. Improves VLM visibility of dark
    crates, shelving racks, ladders, and overhead ledges without affecting classifiers.
    """
    if image is None:
        return None
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8 or arr.size == 0:
        return image
    sample = arr[::8, ::8]
    luma = float(np.mean(0.299 * sample[:, :, 0] + 0.587 * sample[:, :, 1] + 0.114 * sample[:, :, 2]))
    if luma >= LOW_LIGHT_LUMA_THRESH:
        return image
    if luma < VERY_DARK_LUMA_THRESH:
        return cv2.LUT(arr, _GAMMA_LUT_DARK)
    return cv2.LUT(arr, _GAMMA_LUT)


def detect_marker_up_chevron(
    image: Any,
    card: Any,
    signals: Optional[Mapping[str, Any]] = None,
) -> bool:
    """Detect an isolated upward elevation chevron (^) above the objective marker.

    Uses only card-configured quest_marker HSV bounds and minimap ROI (C5-clean).
    Checks:
      1. 3D HUD objective marker (when marker_seen and edge=='none'): small isolated
         chevron pixels strictly above the circular icon (never below where distance text sits).
      2. Minimap objective marker: tiny isolated chevron with dark flanking pixels
         directly above a dense circular marker icon (rejects GPS route lines).
    """
    if image is None or card is None:
        return False
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] < 3 or arr.dtype != np.uint8:
        return False
    h, w = arr.shape[:2]
    if h < 64 or w < 128:
        return False

    qm_fn = getattr(card, 'quest_marker', None)
    qm = qm_fn() if callable(qm_fn) else None
    if not isinstance(qm, Mapping):
        return False
    raw_lo = qm.get('hsv_lo')
    raw_hi = qm.get('hsv_hi')
    if not (isinstance(raw_lo, (list, tuple)) and len(raw_lo) == 3 and isinstance(raw_hi, (list, tuple)) and len(raw_hi) == 3):
        return False
    lo_3d = np.array([int(raw_lo[0]), max(60, int(raw_lo[1]) - 20), max(100, int(raw_lo[2]) - 30)], dtype=np.uint8)
    hi = np.array([int(raw_hi[0]), int(raw_hi[1]), int(raw_hi[2])], dtype=np.uint8)
    scale = w / float(qm.get('ref_width', 1280) or 1280)

    # Same-floor eye-level/lower in-frame 3D marker (or clearly lower side-edge marker) cannot be an
    # overhead upper-floor target; skip BOTH 3D local crop and minimap cluster checks.
    if isinstance(signals, Mapping) and signals.get('marker_seen') is True:
        me_chk = signals.get('marker_edge')
        my_chk = signals.get('marker_y')
        if _is_finite(my_chk) and 0.0 <= float(my_chk) <= 1.0:
            if me_chk == 'none' and float(my_chk) >= EYE_LEVEL_CHEVRON_Y:
                return False
            if me_chk in ('left', 'right') and float(my_chk) >= EDGE_LOWER_CHEVRON_Y:
                return False

    # 1. 3D in-frame marker up-chevron (fast local crop only)
    if isinstance(signals, Mapping) and signals.get('marker_seen') is True and signals.get('marker_edge') == 'none':
        mx, my = signals.get('marker_x'), signals.get('marker_y')
        if _is_finite(mx) and _is_finite(my):
            cx = int(round(float(mx) * w))
            cy = int(round(float(my) * h))
            pad_x = max(4, int(round(17 * scale)))
            y0 = max(0, cy - max(6, int(round(18 * scale))))
            y1 = max(0, cy - max(3, int(round(9 * scale))))
            x0_wide = max(0, cx - pad_x)
            x1_wide = min(w, cx + pad_x + 1)
            if y1 > y0 and x1_wide > x0_wide:
                crop_hsv = cv2.cvtColor(arr[y0:y1, x0_wide:x1_wide, :3], cv2.COLOR_RGB2HSV)
                mask = cv2.inRange(crop_hsv, lo_3d, hi)
                inner_half = max(3, int(round(7 * scale)))
                ix0 = max(0, (cx - inner_half) - x0_wide)
                ix1 = min(mask.shape[1], (cx + inner_half + 1) - x0_wide)
                cnt = int(np.count_nonzero(mask[:, ix0:ix1]))
                side_extra = int(np.count_nonzero(mask)) - cnt
                min_px = max(3, int(round(4 * scale * scale)))
                max_px = max(12, int(round(28 * scale * scale)))
                if min_px <= cnt <= max_px and side_extra <= max(4, int(round(6 * scale * scale))):
                    return True

    # 2. Minimap isolated up-chevron above circular objective marker
    mr_fn = getattr(card, 'minimap_route', None)
    mr = mr_fn() if callable(mr_fn) else None
    roi = mr.get('roi') if isinstance(mr, Mapping) else None
    if isinstance(roi, (list, tuple)) and len(roi) == 4 and all(_is_finite(v) for v in roi):
        rx0, ry0, rx1, ry1 = [float(v) for v in roi]
        mx0, my0 = max(0, int(w * rx0)), max(0, int(h * ry0))
        mx1, my1 = min(w, int(w * rx1)), min(h, int(h * ry1))
        if mx1 - mx0 >= 24 and my1 - my0 >= 24:
            mm_hsv = cv2.cvtColor(arr[my0:my1, mx0:mx1, :3], cv2.COLOR_RGB2HSV)
            lo_mm = np.array([int(raw_lo[0]), max(100, int(raw_lo[1])), max(150, int(raw_lo[2]))], dtype=np.uint8)
            y_mask = cv2.inRange(mm_hsv, lo_mm, hi)
            mh, mw = y_mask.shape
            n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(y_mask, connectivity=8)
            for i in range(1, n_lbl):
                sx = int(stats[i, cv2.CC_STAT_LEFT])
                sy = int(stats[i, cv2.CC_STAT_TOP])
                sw = int(stats[i, cv2.CC_STAT_WIDTH])
                sh = int(stats[i, cv2.CC_STAT_HEIGHT])
                area = int(stats[i, cv2.CC_STAT_AREA])
                if not (4 <= sw <= 10 and 2 <= sh <= 6 and 5 <= area <= 24):
                    continue
                if sy < 2 or sy + sh + 10 >= mh:
                    continue
                flank_l = int(np.count_nonzero(y_mask[max(0, sy - 2):sy + sh + 2, max(0, sx - 4):sx]))
                flank_r = int(np.count_nonzero(y_mask[max(0, sy - 2):sy + sh + 2, sx + sw:min(mw, sx + sw + 4)]))
                above_c = int(np.count_nonzero(y_mask[max(0, sy - 4):sy, sx:sx + sw]))
                if flank_l > 0 or flank_r > 0 or above_c > 0:
                    continue
                cx = sx + sw // 2
                below = y_mask[sy + sh + 1:min(mh, sy + sh + 12), max(0, cx - 5):min(mw, cx + 6)]
                b_cnt = int(np.count_nonzero(below))
                if 35 <= b_cnt <= 95:
                    return True
    return False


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
        # Track 2 (v5.40): 0-VRAM yaw-pooled episodic place memory, 3-view panorama buffer, and ceiling ring
        self._topo_mem_on = os.environ.get('QA_SUBGOAL_TOPO_MEM', '1').strip() != '0'
        self._pano3_on = os.environ.get('QA_SUBGOAL_PANO3', '1').strip() != '0'
        self._ceil_ring_on = os.environ.get('QA_SUBGOAL_CEIL_RING', '1').strip() != '0'
        self.place_mem = PanoramicPlaceMemory(sector_deg=self.cfg.sector_deg)
        self.pano_buf = PanoramaViewBuffer()
        self.ceil_ring = EgoCeilingRing(sector_deg=self.cfg.sector_deg)
        self._pending_req_pano_yaws: Optional[tuple[float, float, float]] = None
        self._last_place_fid: Any = None
        self.vlm_three_view_requests = 0
        self.plan: Optional[SubgoalPlan] = None
        self._next_id = 1
        self._plan_start_desc = None
        self._plan_start_thumb: Optional[str] = None
        self._plan_aligned_ns: Optional[int] = None
        self._plan_max_desc_shift = 0.0
        self._plan_room_shifted = False
        self._last_desc_ns: Optional[int] = None
        self._floor_drop_streak = 0
        self._floor_drop_since_ns: Optional[int] = None
        self._floor_drop_last_fid: Any = None
        self._gameplay_since_ns: Optional[int] = None
        self._last_plan_progressed: bool = False
        self._plan_best_marker_y: Optional[float] = None
        self._plan_climb_extended = False
        self._last_climb_ns: Optional[int] = None
        self._last_vault_ns: Optional[int] = None
        self._climb_probe_idx: int = 0
        self._climb_probe_first_sign: float = -1.0
        self._climb_anchor_yaw: Optional[float] = None
        self._last_marker_side: Optional[str] = None
        self._last_marker_side_ns: Optional[int] = None
        self._last_marker_side_yaw: Optional[float] = None
        self._last_obj_id: Any = None
        self._last_trapped = False
        self._last_trap_reason = ''
        self._last_overhead_mode = False
        self._last_stable_m: Optional[int] = None
        self._last_marker_y: Optional[float] = None

        # Multi-frame confirmed elevation chevron (^) state
        self._last_chev_ns: Optional[int] = None
        self._last_chev_hit_ns: Optional[int] = None
        self._chev_eye_miss_streak: int = 0
        self._chev_hits: deque[int] = deque(maxlen=16)
        self._elev_up_until_ns: int = 0
        self.elevation_up: bool = False

        # Pending async VLM request metadata
        self._pending_ticket: Optional[int] = None
        self._pending_req_yaw: float = 0.0
        self._pending_req_hfov: float = _card_hfov(card)
        self._pending_req_overhead: bool = False
        self._pending_req_dist_m: Optional[int] = None
        self._pending_req_marker_y: Optional[float] = None
        self._pending_req_side: Optional[str] = None
        self._pending_req_depth: Optional[DepthSectors] = None
        self._pending_req_hazard_front: bool = False
        self._pending_req_had_plan: bool = False
        self._pending_req_was_trapped: bool = False
        self._last_vlm_req_ns: Optional[int] = None
        self._turn_search_streak: int = 0
        self._recent_blocked_streak: int = 0
        self._flat_walk_progress_streak: int = 0
        self._detour_events: deque[tuple[int, float]] = deque(maxlen=16)
        self._last_detour_key: Optional[tuple[int, int, int]] = None
        self._route_hidden_since_ns: Optional[int] = None
        self._route_visible_streak: int = 0
        self._unfolded_route_streak: int = 0
        self._route_streak_fid: Optional[int] = None
        self._folded_overhead_since_ns: Optional[int] = None
        self._plan_root_trap: str = ''
        self._last_locked_door_ns: Optional[int] = None
        self._locked_bypass_until_ns: int = 0
        self._locked_bypass_start_m: Optional[int] = None
        self._locked_bypass_yaw: Optional[float] = None
        self._last_blocked_yaw: Optional[float] = None
        self._last_blocked_ns: Optional[int] = None
        self._chain_min_dist_m: Optional[int] = None
        self._last_input_rest_ns: Optional[int] = None
        self._last_progress_ns: Optional[int] = None
        self._last_aff_emit_ns: Optional[int] = None
        self.plans_affordance = 0

        # Counters
        self.plans_started = 0
        self.plans_vlm = 0
        self.plans_fallback = 0
        self.plans_blocked = 0
        self.plans_progressed = 0
        self.plans_expired = 0
        self.plans_diverged = 0
        self.room_shifts = 0
        self.chevron_up_hits = 0
        self.vlm_requests = 0
        self.vlm_applied = 0
        self.vlm_rejected = 0

    def reset(self) -> None:
        self.plan = None
        self._plan_start_desc = None
        self._plan_start_thumb = None
        self._plan_aligned_ns = None
        self._plan_max_desc_shift = 0.0
        self._plan_room_shifted = False
        self._last_desc_ns = None
        self._floor_drop_streak = 0
        self._floor_drop_since_ns = None
        self._floor_drop_last_fid = None
        self._gameplay_since_ns = None
        self._last_plan_progressed = False
        self._plan_best_marker_y = None
        self._plan_climb_extended = False
        self._last_climb_ns = None
        self._last_vault_ns = None
        self._climb_probe_idx = 0
        self._climb_probe_first_sign = -1.0
        self._climb_anchor_yaw = None
        self._last_marker_side = None
        self._last_marker_side_ns = None
        self._last_marker_side_yaw = None
        self._pending_ticket = -1  # v5.32 P1: invalidate any in-flight VLM request from before death/loading reset
        self._pending_req_side = None
        self._pending_req_depth = None
        self._pending_req_hazard_front = False
        self._pending_req_pano_yaws = None
        self._pending_req_had_plan = False
        self._pending_req_was_trapped = False
        self._turn_search_streak = 0
        self._recent_blocked_streak = 0
        self._flat_walk_progress_streak = 0
        self._detour_events.clear()
        self._last_detour_key = None
        self._route_hidden_since_ns = None
        self._route_visible_streak = 0
        self._unfolded_route_streak = 0
        self._route_streak_fid = None
        self._folded_overhead_since_ns = None
        self._plan_root_trap = ''
        self._last_locked_door_ns = None
        self._locked_bypass_until_ns = 0
        self._locked_bypass_start_m = None
        self._locked_bypass_yaw = None
        self._last_blocked_yaw = None
        self._last_blocked_ns = None
        self._chain_min_dist_m = None
        self._last_input_rest_ns = None
        self._last_progress_ns = None
        self._last_aff_emit_ns = None
        self._last_trapped = False
        self._last_trap_reason = ''
        self._last_overhead_mode = False
        self._chev_hits.clear()
        self._last_chev_hit_ns = None
        self._chev_eye_miss_streak = 0
        self._elev_up_until_ns = 0
        self.elevation_up = False
        self.trap.reset()
        self.memory.clear()
        self.place_mem.clear()
        self._last_place_fid = None
        self.pano_buf.clear()
        self.ceil_ring.clear()

    def note_vault(self, now_ns: int) -> None:
        """Record a vault/mantle jump so elevated climb pacing and lateral probing stay active."""
        self._last_vault_ns = now_ns
        self._last_climb_ns = now_ns

    def note_headroom_backstep(self, yaw_deg: float, now_ns: int, ceil_val: Optional[float] = None) -> None:
        """Blacklist headings that triggered a low-headroom backstep so climbs do not re-enter tight overhangs."""
        recorded = max(float(ceil_val) if _is_finite(ceil_val) else 0.0, LOW_HEADROOM_SEVERE_THRESH)
        self.ceil_ring.record(float(yaw_deg) % 360.0, recorded, now_ns)
        self.memory.mark_failed(float(yaw_deg) % 360.0, now_ns)
        if self._topo_mem_on:
            self.place_mem.record_failed_exit(float(yaw_deg) % 360.0, 'low_headroom', now_ns)

    def _clear_overhead_latch(self) -> None:
        self._elev_up_until_ns = 0
        self.elevation_up = False
        self._last_overhead_mode = False
        self._pending_req_overhead = False
        self._flat_walk_progress_streak = 0

    def _climb_low_headroom(
        self,
        target_yaw: float,
        current_yaw: float,
        depth: Optional[DepthSectors],
        now_ns: int,
        *,
        aff: Any = None,
        req_depth: Optional[DepthSectors] = None,
        req_yaw: Optional[float] = None,
        req_hazard: bool = False,
    ) -> bool:
        live_lh = (
            angle_diff_deg(target_yaw, current_yaw) <= 35.0
            and (
                (depth is not None and depth.ceiling_close >= LOW_HEADROOM_CLIMB_VETO_THRESH)
                or (aff is not None and (getattr(aff, 'hazard_front', False) is True or getattr(aff, 'trap_front', False) is True))
            )
        )
        req_lh = (
            req_yaw is not None
            and angle_diff_deg(target_yaw, req_yaw) <= 35.0
            and (
                (req_depth is not None and req_depth.ceiling_close >= LOW_HEADROOM_CLIMB_VETO_THRESH)
                or req_hazard
            )
        )
        mem_lh = bool(self.ceil_ring.remembered(target_yaw, now_ns) >= LOW_HEADROOM_CLIMB_VETO_THRESH)
        return live_lh or req_lh or mem_lh

    def _retreat_escape_yaw(
        self,
        current_yaw: float,
        snap: Optional[Mapping[str, Any]],
        now_ns: int,
    ) -> Optional[float]:
        if not isinstance(snap, Mapping):
            return None
        from agent.perception.depth import cover_cues
        cues = cover_cues(snap, now_ns, current_yaw)
        r_open = cues.get('retreat_open')
        r_deg = cues.get('retreat_open_deg')
        if not (_is_finite(r_open) and _is_finite(r_deg) and float(r_open) >= RETREAT_ESCAPE_OPEN_MIN and abs(float(r_deg)) >= 90.0):
            return None
        ryaw = (float(current_yaw) + float(r_deg)) % 360.0
        if self.memory.is_blocked(ryaw, now_ns):
            return None
        if self.ceil_ring.remembered(ryaw, now_ns) >= LOW_HEADROOM_CEIL_THRESH:
            return None
        return ryaw

    def _open_reposition_yaw(
        self,
        current_yaw: float,
        depth: Optional[DepthSectors],
        now_ns: int,
        *,
        use_depth: bool = True,
        snap: Optional[Mapping[str, Any]] = None,
    ) -> float:
        cramped = bool(depth is not None and (depth.front_blocked or depth.ceiling_close >= LOW_HEADROOM_CEIL_THRESH))
        if use_depth and depth is not None and depth.best_open >= 0.45:
            dyaw = (float(current_yaw) + depth.best_rel_deg) % 360.0
            narrow_front_wall = bool(depth.front_blocked and abs(depth.best_rel_deg) < 28.0)
            low_ceil_dir = bool(self.ceil_ring.remembered(dyaw, now_ns) >= LOW_HEADROOM_CEIL_THRESH)
            if not narrow_front_wall and not low_ceil_dir and not self.memory.is_blocked(dyaw, now_ns):
                return dyaw
        if cramped:
            esc_yaw = self._retreat_escape_yaw(current_yaw, snap, now_ns)
            if esc_yaw is not None:
                return esc_yaw
            for off in (135.0, -135.0, 180.0, 90.0, -90.0):
                cy = (float(current_yaw) + off) % 360.0
                if not self.memory.is_blocked(cy, now_ns) and self.ceil_ring.remembered(cy, now_ns) < LOW_HEADROOM_CEIL_THRESH:
                    return cy
        re_yaw, _, _ = self.memory.pick_next_heading(current_yaw, depth if use_depth else None, now_ns)
        return re_yaw

    def _track_route_detour(self, bb: Any, current_yaw: float, now_ns: int) -> bool:
        """Escalate repeated route_detour bounces (e.g. blocked shutter on GPS line) into subgoal recovery."""
        rec = bb.get('route_detour_state') if bb is not None else None
        if isinstance(rec, Mapping):
            bout = rec.get('bout')
            step = rec.get('step')
            t_ns = rec.get('t_ns')
            if isinstance(bout, int) and isinstance(step, int) and _is_finite(t_ns):
                key = (bout, step, int(t_ns))
                if key != self._last_detour_key:
                    self._last_detour_key = key
                    self._detour_events.append((int(t_ns), float(current_yaw) % 360.0))
        cutoff = now_ns - int(ROUTE_DETOUR_LOOP_WINDOW_MS * 1e6)
        while self._detour_events and self._detour_events[0][0] < cutoff:
            self._detour_events.popleft()
        return len(self._detour_events) >= ROUTE_DETOUR_LOOP_COUNT

    def recently_vaulted(self, now_ns: int) -> bool:
        return self._last_vault_ns is not None and (now_ns - self._last_vault_ns) / 1e6 <= CLIMB_SLOW_HOLD_MS

    def is_elevated_climb(self, now_ns: int) -> bool:
        if self.plan is not None and self.plan.goal_kind == 'parkour_climb':
            return True
        if self.plan is not None and self.plan.reason.startswith('climb_probe:'):
            return True
        return self._last_climb_ns is not None and (now_ns - self._last_climb_ns) / 1e6 <= CLIMB_ELEVATED_HOLD_MS

    def vlm_busy(self) -> bool:
        return self._advisor is not None and callable(getattr(self._advisor, 'busy', None)) and bool(self._advisor.busy())

    def request_probe_vlm(
        self,
        *,
        snap: Mapping[str, Any],
        now_ns: int,
        current_yaw: float,
        depth: Optional[DepthSectors],
    ) -> bool:
        """Issue an immediate fresh-view VLM request after a turn_search/climb_probe finishes aligning."""
        if self._advisor is None or self.vlm_busy():
            return False
        self._last_vlm_req_ns = None
        before = self.vlm_requests
        overhead = (self.plan.overhead_mode if self.plan is not None else False) or self._last_overhead_mode or self.elevation_up
        reason = self.plan.reason if self.plan is not None else (self._last_trap_reason or 'climb_probe')
        self._maybe_request_vlm(
            snap=snap,
            now_ns=now_ns,
            current_yaw=current_yaw,
            depth=depth,
            stable_m=self._last_stable_m,
            marker_y=self._last_marker_y,
            overhead_mode=overhead,
            trap_reason=reason,
        )
        return self.vlm_requests > before

    @staticmethod
    def _marker_side(signals: Mapping[str, Any]) -> Optional[str]:
        if signals.get('marker_seen') is not True:
            return None
        edge = signals.get('marker_edge')
        if edge in ('left', 'right', 'behind'):
            return str(edge)
        mx = signals.get('marker_x')
        if _is_finite(mx):
            val = float(mx)
            if val < 0.35:
                return 'left'
            if val > 0.65:
                return 'right'
            return 'center'
        return None

    @staticmethod
    def _route_side(signals: Mapping[str, Any]) -> Optional[str]:
        if signals.get('route_visible') is not True:
            return None
        rb = signals.get('route_bearing')
        if not _is_finite(rb):
            return None
        val = wrap_deg(float(rb))
        if abs(val) >= 135.0:
            return 'behind'
        if val <= -28.0:
            return 'left'
        if val >= 28.0:
            return 'right'
        return 'center'

    def _live_objective_side(
        self,
        signals: Optional[Mapping[str, Any]],
        current_yaw: float,
        now_ns: int,
    ) -> Optional[str]:
        """Return live objective side relative to current heading, never stale across large turns."""
        if isinstance(signals, Mapping):
            ms = self._marker_side(signals)
            if ms is not None:
                return ms
            rs = self._route_side(signals)
            if rs is not None:
                return rs
        if (
            self._last_marker_side is not None
            and self._last_marker_side_ns is not None
            and self._last_marker_side_yaw is not None
            and (now_ns - self._last_marker_side_ns) / 1e6 <= SIDE_CACHE_TTL_MS
            and angle_diff_deg(current_yaw, self._last_marker_side_yaw) < SIDE_CACHE_MAX_YAW_DEG
        ):
            return self._last_marker_side
        return None

    def _update_chevron(self, snap: Mapping[str, Any], now_ns: int, signals: Mapping[str, Any]) -> bool:
        if self._last_chev_ns is None or (now_ns - self._last_chev_ns) / 1e6 >= CHEVRON_SAMPLE_MS:
            self._last_chev_ns = now_ns
            img = _latest_image(snap, self._frame_source)
            hit = detect_marker_up_chevron(img, self._card, signals)
            if hit:
                self._chev_hits.append(now_ns)
                self._last_chev_hit_ns = now_ns
                self._chev_eye_miss_streak = 0
                self.chevron_up_hits += 1
            else:
                raw_my = signals.get('marker_y')
                in_frame_eye = (
                    signals.get('marker_seen') is True
                    and signals.get('marker_edge') == 'none'
                    and _is_finite(raw_my)
                    and float(raw_my) >= FLOOR_DROP_Y
                )
                old_hit = (
                    self._last_chev_hit_ns is None
                    or (now_ns - self._last_chev_hit_ns) / 1e6 >= CHEVRON_CLEAR_MIN_AGE_MS
                )
                if now_ns < self._elev_up_until_ns and in_frame_eye and old_hit:
                    self._chev_eye_miss_streak += 1
                    if self._chev_eye_miss_streak >= CHEVRON_CLEAR_MISS_STREAK:
                        self._elev_up_until_ns = 0
                        self._chev_hits.clear()
                        self._chev_eye_miss_streak = 0
                else:
                    self._chev_eye_miss_streak = 0
            while self._chev_hits and (now_ns - self._chev_hits[0]) / 1e6 > CHEVRON_WINDOW_MS:
                self._chev_hits.popleft()
            if len(self._chev_hits) >= CHEVRON_CONFIRM_HITS:
                self._elev_up_until_ns = now_ns + int(CHEVRON_HOLD_MS * 1e6)
        self.elevation_up = now_ns < self._elev_up_until_ns
        return self.elevation_up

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

        # Freeze cleanly when operator is intervening or window is not foreground (with short resume debounce)
        if input_rest:
            self._last_input_rest_ns = now_ns
            self._folded_overhead_since_ns = None
            if self.plan is not None:
                self._finish_plan('operator_pause', now_ns)
                self._plan_root_trap = ''
            self._drain_advisor()
            self._last_trapped = False
            return self._publish(bb, now_ns, False, 'input_rest')
        if self._last_input_rest_ns is not None:
            rest_gap_ms = (now_ns - self._last_input_rest_ns) / 1e6
            if 0.0 <= rest_gap_ms < OPERATOR_RESUME_COOLDOWN_MS:
                self._folded_overhead_since_ns = None
                self._last_trapped = False
                return self._publish(bb, now_ns, False, 'input_rest')
            self._last_input_rest_ns = None

        current_yaw = _yaw_from_look_total(self._card, look_total)
        depth = depth_open_sectors(snap.get('view'), now_ns=now_ns, default_hfov=_card_hfov(self._card))

        # Pause cleanly during non-gameplay, combat, talk_hold, or root unstuck ladder execution
        stuck_active = bool(bb.get('stuck') is True or snap.get('stuck') is True)
        if state_cls != 'gameplay':
            self._gameplay_since_ns = None
        if state_cls != 'gameplay' or not isinstance(signals, Mapping) or in_combat or talk_active or stuck_active:
            self._folded_overhead_since_ns = None
            if not stuck_active:
                self._drain_advisor()
            self.trap.update(snap, now_ns, bumps=bumps, subgoal_running=(self.plan is not None))
            return self._publish(bb, now_ns, False, 'unstuck' if stuck_active else '')
        if self._gameplay_since_ns is None:
            self._gameplay_since_ns = now_ns

        # Track objective ID changes
        obj = snap.get('objective')
        obj_id = obj.get('id') if isinstance(obj, Mapping) else None
        obj_changed = (obj_id is not None and self._last_obj_id is not None and obj_id != self._last_obj_id)
        if obj_id is not None:
            self._last_obj_id = obj_id
        if obj_changed:
            self._folded_overhead_since_ns = None
            self._unfolded_route_streak = 0
            self._plan_root_trap = ''
            self._locked_bypass_until_ns = 0
            self._locked_bypass_start_m = None
            self._locked_bypass_yaw = None
            self._last_blocked_yaw = None
            self._last_blocked_ns = None
            self._chain_min_dist_m = None
            if self.plan is not None:
                self._finish_plan('objective_changed', now_ns, progressed=True)
            self._chev_hits.clear()
            self._last_chev_hit_ns = None
            self._chev_eye_miss_streak = 0
            self._elev_up_until_ns = 0
            self.elevation_up = False
            self.memory.clear()
            self.place_mem.clear()
            self.pano_buf.clear()
            self.ceil_ring.clear()
            self.trap.clear_trap()
            self._turn_search_streak = 0
            self._recent_blocked_streak = 0
            self._last_progress_ns = now_ns
            self._emit(SRC, 'mission_phase', {'objective_id': obj_id, 'reason': 'objective_changed'})

        # 0. Update 0-VRAM spatial memory sidecars (yaw-pooled place graph, 3-view buffer, ceiling ring)
        if self._topo_mem_on:
            vis_snap = snap.get('vision')
            vis_cls = getattr(vis_snap, 'cls_vec', None) if vis_snap is not None else None
            vis_fid = getattr(vis_snap, 'frame_id', None) if vis_snap is not None else None
            vis_tns = getattr(vis_snap, 't_ns', None) if vis_snap is not None else None
            vis_fresh = (
                vis_cls is not None
                and (vis_fid is None or vis_fid != self._last_place_fid)
                and (not _is_finite(vis_tns) or 0.0 <= (now_ns - float(vis_tns)) / 1e6 <= 1_000.0)
            )
            if vis_fresh:
                self._last_place_fid = vis_fid
                sm_val = signals.get('self_motion')
                in_place = bool(
                    (self.plan is not None and self.plan.goal_kind == 'turn_search')
                    or (_is_finite(sm_val) and float(sm_val) < 0.015)
                )
                prev_nid = self.place_mem.current_id
                cur_nid, reentered = self.place_mem.observe(vis_cls, current_yaw, now_ns, in_place=in_place)
                if prev_nid is not None and cur_nid != prev_nid:
                    self.ceil_ring.clear()
                    if reentered:
                        for fyaw in self.place_mem.failed_sector_yaws_here(now_ns):
                            self.memory.mark_failed(fyaw, now_ns)
        if self._pano3_on:
            pano_img = _latest_image(snap, self._frame_source)
            if pano_img is not None:
                self.pano_buf.record(pano_img, current_yaw, now_ns, self.place_mem.current_id)
        if self._ceil_ring_on and depth is not None:
            self.ceil_ring.record(current_yaw, depth.ceiling_close, now_ns)

        # 0b. Update multi-frame UI elevation up-chevron (^) detector
        elev_up = self._update_chevron(snap, now_ns, signals)

        # 1. Update deterministic trap detector BEFORE polling VLM so orphaned replies drop when untrapped (v5.31 N5)
        route_vis_now = signals.get('route_visible') is True
        raw_reach_px = signals.get('route_reach_px')
        has_reach_px = _is_finite(raw_reach_px) and float(raw_reach_px) > 0.0
        folded_route_now = bool(route_vis_now and has_reach_px and float(raw_reach_px) <= FOLDED_OVERHEAD_REACH_PX)
        unfolded_route_now = bool(route_vis_now and has_reach_px and float(raw_reach_px) > FOLDED_OVERHEAD_REACH_PX)
        obs_obj_rv = snap.get('obs')
        obs_fid_rv = getattr(obs_obj_rv, 'frame_id', None)
        if route_vis_now:
            self._route_hidden_since_ns = None
            if obs_fid_rv is None or obs_fid_rv != self._route_streak_fid:
                self._route_streak_fid = obs_fid_rv
                self._route_visible_streak += 1
                self._unfolded_route_streak = (self._unfolded_route_streak + 1) if unfolded_route_now else 0
        else:
            self._route_visible_streak = 0
            self._unfolded_route_streak = 0
            self._route_streak_fid = obs_fid_rv
            if self._route_hidden_since_ns is None:
                self._route_hidden_since_ns = now_ns
        route_hidden_ms = (
            0.0 if (route_vis_now or self._route_hidden_since_ns is None)
            else max(0.0, (now_ns - self._route_hidden_since_ns) / 1e6)
        )
        gp_age_ms = 0.0 if self._gameplay_since_ns is None else max(0.0, (now_ns - self._gameplay_since_ns) / 1e6)

        trap_state = self.trap.update(snap, now_ns, bumps=bumps, subgoal_running=(self.plan is not None))
        is_trapped = trap_state.trapped
        trap_reason = trap_state.reason
        obs_conf_rv = getattr(obs_obj_rv, 'confidence', 1.0)
        if is_trapped and trap_reason == 'route_missing' and gp_age_ms < ROUTE_COLD_START_GRACE_MS and _is_finite(obs_conf_rv) and float(obs_conf_rv) < 0.70:
            is_trapped = False
            trap_reason = ''
        detour_loop = self._track_route_detour(bb, current_yaw, now_ns)
        if detour_loop and not is_trapped and self.plan is None:
            self.memory.mark_failed(current_yaw, now_ns)
            if self._topo_mem_on:
                self.place_mem.record_failed_exit(current_yaw, 'detour_loop', now_ns)
            self._detour_events.clear()
            is_trapped = True
            trap_reason = 'route_detour_loop'
        ld = bb.get('locked_door_event')
        if isinstance(ld, Mapping):
            ld_ns = ld.get('t_ns')
            ld_yaw = ld.get('yaw')
            if (isinstance(ld_ns, int) and not isinstance(ld_ns, bool)
                    and ld_ns != self._last_locked_door_ns
                    and 0.0 <= (now_ns - ld_ns) / 1e6 <= LOCKED_DOOR_EVENT_FRESH_MS
                    and _is_finite(ld_yaw)):
                self._last_locked_door_ns = ld_ns
                ly = float(ld_yaw) % 360.0
                self._locked_bypass_yaw = ly
                self._locked_bypass_until_ns = now_ns + int(LOCKED_DOOR_BYPASS_MS * 1e6)
                self._locked_bypass_start_m = trap_state.stable_m
                for off in (0.0, -40.0, 40.0):
                    self.memory.mark_failed((ly + off) % 360.0, now_ns)
                if self._topo_mem_on:
                    self.place_mem.record_failed_exit(ly, 'locked_door', now_ns)
                if self.plan is not None and angle_diff_deg(self.plan.target_world_yaw, ly) <= 50.0:
                    self._finish_plan('blocked', now_ns, progressed=False)
        if (self._locked_bypass_until_ns > now_ns
                and self._locked_bypass_start_m is not None
                and trap_state.stable_m is not None
                and trap_state.stable_m <= self._locked_bypass_start_m - LOCKED_DOOR_CLEAR_DROP_M):
            self._locked_bypass_until_ns = 0
            self._locked_bypass_start_m = None
            self._locked_bypass_yaw = None
        if now_ns < self._locked_bypass_until_ns:
            if self._locked_bypass_start_m is None and trap_state.stable_m is not None:
                self._locked_bypass_start_m = trap_state.stable_m
            is_trapped = True
            trap_reason = 'locked_door_bypass'
        overhead_mode = (trap_state.overhead_mode or elev_up) if trap_reason not in ('route_detour_loop', 'locked_door_bypass') else False
        eye_level_direct = False
        if elev_up and not is_trapped:
            # v5.49/v5.50 Navigation-First: defer to follow_route while route_visible is present or only briefly
            # flickering (< ROUTE_HIDDEN_DEBOUNCE_MS), preventing transient post-load or 2-frame drops from locking climb/scan.
            raw_my = signals.get('marker_y')
            valid_my = _is_finite(raw_my) and 0.0 <= float(raw_my) <= 1.0
            in_frame_my = (
                signals.get('marker_seen') is True
                and signals.get('marker_edge') == 'none'
                and valid_my
                and route_vis_now
            )
            eye_level_direct = in_frame_my and (
                float(raw_my) >= 0.40
                or (trap_state.stable_m is not None and trap_state.stable_m >= 25 and float(raw_my) >= 0.34)
            )
            if not self.is_elevated_climb(now_ns) and (route_vis_now or route_hidden_ms < ROUTE_HIDDEN_DEBOUNCE_MS):
                close_m = False
            elif trap_state.stable_m is not None:
                close_m = trap_state.stable_m <= self.cfg.overhead_max_m
            else:
                close_m = self.plan is not None or self.plans_started > 0 or gp_age_ms >= COLD_START_CHEVRON_GRACE_MS
            if close_m and not eye_level_direct:
                is_trapped = True
                trap_reason = 'elevation_chevron_up'
                overhead_mode = True
            elif eye_level_direct or not close_m:
                overhead_mode = trap_state.overhead_mode

        # v5.53/v5.57: Break out of short folded minimap stubs directly underneath an overhead target when cramped or stalled
        # so the game's GPS can reroute onto an alternate flat/staircase path instead of circling beneath the ceiling.
        overhead_close = bool(
            (overhead_mode or trap_state.overhead_mode or (elev_up and not eye_level_direct))
            and not self.is_elevated_climb(now_ns)
            and (trap_state.stable_m is None or trap_state.stable_m <= self.cfg.overhead_max_m)
        )
        cramped_or_stalled = bool(
            (depth is not None and (depth.ceiling_close >= LOW_HEADROOM_CLIMB_VETO_THRESH or depth.front_blocked))
            or self._recent_blocked_streak >= 1
        )
        conf_ok_rv = not (_is_finite(obs_conf_rv) and float(obs_conf_rv) < 0.70)
        if self.plan is None and folded_route_now and overhead_close and cramped_or_stalled and conf_ok_rv:
            if self._folded_overhead_since_ns is None:
                self._folded_overhead_since_ns = now_ns
            folded_hold_ms = max(0.0, (now_ns - self._folded_overhead_since_ns) / 1e6)
        else:
            self._folded_overhead_since_ns = None
            folded_hold_ms = 0.0
        if not is_trapped and self.plan is None and folded_hold_ms >= FOLDED_OVERHEAD_HOLD_MS:
            self.memory.mark_failed(current_yaw, now_ns)
            self._folded_overhead_since_ns = None
            is_trapped = True
            trap_reason = 'folded_overhead_route'
            overhead_mode = True

        self._last_trapped = is_trapped
        self._last_trap_reason = trap_reason
        self._last_overhead_mode = overhead_mode
        self._last_stable_m = trap_state.stable_m
        self._last_marker_y = trap_state.marker_y
        mside = self._marker_side(signals) or self._route_side(signals)
        if mside is not None:
            self._last_marker_side = mside
            self._last_marker_side_ns = now_ns
            self._last_marker_side_yaw = current_yaw

        # 2. Poll async VLM advisor (non-blocking; ignores orphaned replies when untrapped with no active plan)
        self._poll_vlm(snap, now_ns, current_yaw, depth, is_trapped=is_trapped)

        # 3. Monitor active subgoal lifecycle (early success, altitude extension, room shift, divergence, timeout)
        self._last_plan_progressed = False
        if self.plan is not None:
            if trap_state.stable_m is not None:
                self._chain_min_dist_m = (
                    trap_state.stable_m
                    if self._chain_min_dist_m is None
                    else min(self._chain_min_dist_m, trap_state.stable_m)
                )
            self._check_active_plan(snap, now_ns, current_yaw, signals, depth, trap_state.stable_m, trap_state.marker_y)
        elif not is_trapped:
            self._chain_min_dist_m = None
        if self._last_plan_progressed:
            # v5.31 N2: do not spawn a duplicate plan in the same tick after early progress cleared trap state
            is_trapped = False
            trap_reason = ''
            overhead_mode = False
            self._last_trapped = False
            self._last_trap_reason = ''
            self._last_overhead_mode = False

        # 4. If trapped and no active subgoal, commit immediately via depth fallback + request VLM
        if self.plan is None and is_trapped:
            self._plan_root_trap = trap_reason
            self._start_fallback_plan(
                snap=snap,
                now_ns=now_ns,
                current_yaw=current_yaw,
                depth=depth,
                stable_m=trap_state.stable_m,
                marker_y=trap_state.marker_y,
                overhead_mode=overhead_mode,
                trap_reason=trap_reason,
            )
            # Only request VLM right away when facing forward; turn_search requests AFTER finishing rotation
            if self.plan is None or self.plan.goal_kind != 'turn_search':
                self._maybe_request_vlm(
                    snap=snap,
                    now_ns=now_ns,
                    current_yaw=current_yaw,
                    depth=depth,
                    stable_m=trap_state.stable_m,
                    marker_y=trap_state.marker_y,
                    overhead_mode=overhead_mode,
                    trap_reason=trap_reason,
                )
        elif self.plan is not None:
            remaining_ms = (self.plan.commit_until_ns - now_ns) / 1e6
            # Never waste a VLM call mid-rotation during turn_search (wait until aligned on the new view!)
            rotating_scan = (
                self.plan.goal_kind == 'turn_search'
                and angle_diff_deg(current_yaw, self.plan.target_world_yaw) > TURN_SEARCH_DONE_DEG
            )
            if not rotating_scan and (self.plan.source == 'depth_fallback' or remaining_ms <= 3_000.0):
                self._maybe_request_vlm(
                    snap=snap,
                    now_ns=now_ns,
                    current_yaw=current_yaw,
                    depth=depth,
                    stable_m=trap_state.stable_m,
                    marker_y=trap_state.marker_y,
                    overhead_mode=self.plan.overhead_mode or overhead_mode,
                    trap_reason=trap_reason or 'active_subgoal',
                )

        return self._publish(bb, now_ns, is_trapped, trap_reason)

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
        was_climb = self.plan.goal_kind == 'parkour_climb'
        was_yaw = self.plan.target_world_yaw
        self.memory.mark_failed(was_yaw, now_ns)
        if self._topo_mem_on:
            self.place_mem.record_failed_exit(was_yaw, 'blocked_climb' if was_climb else 'blocked', now_ns)
        self.plans_blocked += 1
        self._recent_blocked_streak += 1
        root_trap = self._plan_root_trap
        self._finish_plan('blocked', now_ns)
        self._pending_ticket = -1  # drop any in-flight VLM verdict captured on the old blocked heading
        self._last_vlm_req_ns = None
        if current_yaw is not None and (self._last_trapped or root_trap == 'folded_overhead_route'):
            # When an elevated parkour_climb hits a vertical wall, probe laterally in place
            # (-68/+78 deg) instead of immediately reversing 180 deg and jumping back down!
            if was_climb and (overhead_mode or self.elevation_up) and self._climb_probe_idx < CLIMB_PROBE_MAX:
                self._last_climb_ns = now_ns
                anchor = self._climb_anchor_yaw if self._climb_anchor_yaw is not None else was_yaw
                self._climb_anchor_yaw = anchor
                if self._climb_probe_idx == 0:
                    if depth is not None and depth.upper_climbable and abs(depth.climb_rel_deg) >= 18.0:
                        probe_yaw = (float(current_yaw) + depth.climb_rel_deg) % 360.0
                        sign = -1.0 if depth.climb_rel_deg < 0 else 1.0
                        side_tag = 'ledge_left' if sign < 0 else 'ledge_right'
                    else:
                        # Prefer side with adjacent closer structure to step up onto while elevation_up
                        if depth is not None and abs(depth.left_open - depth.right_open) >= 0.05:
                            sign = -1.0 if depth.left_open < depth.right_open else 1.0
                        elif self._last_marker_side == 'right':
                            sign = 1.0
                        else:
                            sign = -1.0
                        probe_yaw = (float(anchor) + sign * CLIMB_PROBE_FIRST_DEG) % 360.0
                        side_tag = 'lateral_left' if sign < 0 else 'lateral_right'
                    self._climb_probe_first_sign = sign
                else:
                    sign = -self._climb_probe_first_sign
                    probe_yaw = (float(anchor) + sign * CLIMB_PROBE_SECOND_DEG) % 360.0
                    side_tag = 'lateral_left' if sign < 0 else 'lateral_right'
                self._climb_probe_idx += 1
                if not self.memory.is_blocked(probe_yaw, now_ns):
                    self._activate_plan(
                        goal_kind='turn_search',
                        target_world_yaw=probe_yaw,
                        commit_s=self.cfg.turn_search_commit_s,
                        climb_taps=0,
                        crouch=False,
                        source='depth_fallback',
                        reason=f'climb_probe:{side_tag}',
                        now_ns=now_ns,
                        snap=snap or {},
                        stable_m=self._last_stable_m,
                        marker_y=self._last_marker_y,
                        overhead_mode=overhead_mode,
                    )
                    return
            if was_climb:
                self._climb_probe_idx = 0
                self._climb_anchor_yaw = None
            self._start_fallback_plan(
                snap=snap or {},
                now_ns=now_ns,
                current_yaw=current_yaw,
                depth=depth,
                stable_m=self._last_stable_m,
                marker_y=self._last_marker_y,
                overhead_mode=overhead_mode,
                trap_reason=self._last_trap_reason or root_trap or 'blocked_retry',
            )
            self._plan_root_trap = root_trap
        else:
            self._plan_root_trap = ''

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
        if current_yaw is not None:
            self.memory.mark_scanned(current_yaw, now_ns)
        root_trap = self._plan_root_trap
        self._finish_plan('scanned', now_ns)
        self._pending_ticket = -1  # drop any in-flight VLM verdict captured before advancing scan
        self._last_vlm_req_ns = None
        if current_yaw is not None and (self._last_trapped or root_trap == 'folded_overhead_route'):
            chain_reason = self._last_trap_reason or root_trap or 'post_scan'
            self._start_fallback_plan(
                snap=snap or {},
                now_ns=now_ns,
                current_yaw=current_yaw,
                depth=depth,
                stable_m=self._last_stable_m,
                marker_y=self._last_marker_y,
                overhead_mode=overhead_mode,
                trap_reason=chain_reason,
            )
            self._plan_root_trap = root_trap
            if snap is not None and (self.plan is None or self.plan.goal_kind != 'turn_search'):
                self._maybe_request_vlm(
                    snap=snap,
                    now_ns=now_ns,
                    current_yaw=current_yaw,
                    depth=depth,
                    stable_m=self._last_stable_m,
                    marker_y=self._last_marker_y,
                    overhead_mode=overhead_mode,
                    trap_reason=chain_reason,
                )
        else:
            self._plan_root_trap = ''

    def _check_active_plan(
        self,
        snap: Mapping[str, Any],
        now_ns: int,
        current_yaw: float,
        signals: Mapping[str, Any],
        depth: Optional[DepthSectors],
        stable_m: Optional[int],
        marker_y: Optional[float],
    ) -> None:
        plan = self.plan
        if plan is None:
            return

        # Backfill start_dist_m on the first valid distance reading so plans created before
        # OCR stabilized are still guarded by the anti-divergence leash.
        if plan.start_dist_m is None and stable_m is not None:
            plan = SubgoalPlan(
                subgoal_id=plan.subgoal_id,
                goal_kind=plan.goal_kind,
                target_world_yaw=plan.target_world_yaw,
                created_ns=plan.created_ns,
                commit_until_ns=plan.commit_until_ns,
                climb_taps=plan.climb_taps,
                crouch=plan.crouch,
                source=plan.source,
                reason=plan.reason,
                start_dist_m=stable_m,
                start_marker_y=plan.start_marker_y,
                overhead_mode=plan.overhead_mode,
            )
            self.plan = plan

        plan_age_ms = max(0.0, (now_ns - plan.created_ns) / 1e6)
        # v5.50 / v5.53: Hand promptly back to follow_route when a non-physical-trap subgoal regains a sustained
        # visible minimap route (and, for folded_overhead_route, after the route unfolds past FOLDED_OVERHEAD_REACH_PX).
        raw_reach_chk = signals.get('route_reach_px')
        folded_chk = bool(
            (plan.overhead_mode or self.elevation_up)
            and _is_finite(raw_reach_chk)
            and 0.0 < float(raw_reach_chk) <= FOLDED_OVERHEAD_REACH_PX
        )
        overhead_escaped = bool(
            plan.overhead_mode
            and plan_age_ms >= 500.0
            and (
                plan.start_dist_m is None
                or plan.start_dist_m < OVERHEAD_HANDBACK_MIN_M
                or (self._chain_min_dist_m is not None and stable_m is not None and stable_m >= self._chain_min_dist_m + 20)
            )
            and stable_m is not None
            and stable_m >= OVERHEAD_HANDBACK_MIN_M
            and _is_finite(raw_reach_chk)
            and float(raw_reach_chk) >= OVERHEAD_HANDBACK_REACH_PX
            and self._unfolded_route_streak >= ROUTE_RETURN_STREAK
        )
        route_handback_ok = (
            (self._plan_root_trap in ('route_missing', 'elevation_chevron_up')
             and self._route_visible_streak >= ROUTE_RETURN_STREAK
             and not folded_chk)
            or (self._plan_root_trap == 'folded_overhead_route'
                and self._unfolded_route_streak >= ROUTE_RETURN_STREAK)
            or overhead_escaped
        )
        direct_probe_homing = bool(
            ':direct_push_probe' in plan.reason
            and plan_age_ms < DIRECT_PUSH_PROBE_PROTECT_MS
            and signals.get('marker_seen') is True
            and signals.get('marker_edge') == 'none'
        )
        if (
            route_handback_ok
            and now_ns >= self._locked_bypass_until_ns
            and not direct_probe_homing
            and signals.get('route_visible') is True
            and not (depth is not None and depth.front_blocked)
            and not self.is_elevated_climb(now_ns)
        ):
            self.trap.clear_trap()
            self._clear_overhead_latch()
            self._plan_root_trap = ''
            self._finish_plan('route_restored', now_ns, progressed=True)
            self._pending_ticket = -1
            self._last_plan_progressed = True
            return
        recent_chev = (
            self.elevation_up
            and self._last_chev_hit_ns is not None
            and (now_ns - self._last_chev_hit_ns) / 1e6 <= CHEVRON_RECENT_CLIMB_MS
        )

        # Early success 1: distance dropped significantly (ignore stale 0ms transitions and
        # horizontal 20m -> 10m wobble during an active vertical parkour_climb under a live ^ chevron)
        if (
            plan_age_ms >= MIN_DIST_CHECK_MS
            and stable_m is not None
            and plan.start_dist_m is not None
            and not (plan.goal_kind == 'parkour_climb' and recent_chev)
        ):
            if stable_m <= plan.start_dist_m - self.cfg.progress_drop_m:
                self.memory.clear()
                self.trap.clear_trap()
                self._detour_events.clear()
                if plan.goal_kind != 'parkour_climb' or not recent_chev:
                    self._clear_overhead_latch()
                self._finish_plan('dist_progressed', now_ns, progressed=True)
                self._pending_ticket = -1
                self._last_plan_progressed = True
                return

        # Early success 2: overhead marker dropped toward eye level (changed floor!)
        marker_in_frame = (
            signals.get('marker_seen') is True
            and signals.get('marker_edge') == 'none'
            and marker_y is not None
            and 0.0 <= marker_y <= 1.0
        )
        if (
            marker_in_frame
            and plan.goal_kind == 'parkour_climb'
            and not self._plan_climb_extended
            and self._plan_best_marker_y is not None
            and 0.0 <= self._plan_best_marker_y <= 1.0
            and marker_y >= self._plan_best_marker_y + ALT_GAIN_MARKER_DY
        ):
            # Altitude gain mid-climb (marker dropped closer to eye level): extend +4s for multi-step climb!
            self._plan_climb_extended = True
            self._plan_best_marker_y = marker_y
            self.plan = SubgoalPlan(
                subgoal_id=plan.subgoal_id,
                goal_kind=plan.goal_kind,
                target_world_yaw=plan.target_world_yaw,
                created_ns=plan.created_ns,
                commit_until_ns=plan.commit_until_ns + int(4 * 1e9),
                climb_taps=max(plan.climb_taps, 2),
                crouch=plan.crouch,
                source=plan.source,
                reason=plan.reason,
                start_dist_m=plan.start_dist_m,
                start_marker_y=plan.start_marker_y,
                overhead_mode=plan.overhead_mode,
            )
            self._last_vlm_req_ns = None
            plan = self.plan

        genuinely_overhead_start = plan.overhead_mode or (
            plan.start_marker_y is not None and 0.0 <= plan.start_marker_y < self.cfg.overhead_top_y
        )
        if (
            marker_in_frame
            and plan_age_ms >= FLOOR_DROP_MIN_AGE_MS
            and genuinely_overhead_start
            and not self.elevation_up
            and not (plan.goal_kind == 'turn_search' and self.is_elevated_climb(now_ns))
            and marker_y >= FLOOR_DROP_Y
        ):
            cur_fid = getattr(snap.get('obs'), 'frame_id', None)
            if cur_fid is None or cur_fid != self._floor_drop_last_fid:
                self._floor_drop_last_fid = cur_fid
                self._floor_drop_streak += 1
                if self._floor_drop_since_ns is None:
                    self._floor_drop_since_ns = now_ns
                drop_elapsed_ms = max(0.0, (now_ns - self._floor_drop_since_ns) / 1e6)
                if self._floor_drop_streak >= FLOOR_DROP_STREAK and drop_elapsed_ms >= FLOOR_DROP_MIN_MS:
                    self.memory.clear()
                    self.trap.clear_trap()
                    self._finish_plan('floor_changed', now_ns, progressed=True)
                    self._pending_ticket = -1
                    self._last_plan_progressed = True
                    return
        else:
            self._floor_drop_streak = 0
            self._floor_drop_since_ns = None
            self._floor_drop_last_fid = None

        # Anti-overshoot check: during close overhead parkour_climb, if the player already
        # vaulted over the step into wide-open flat space with the objective behind, stop
        # promptly instead of jumping away through an exterior exit for the rest of commit_s.
        if (
            plan.goal_kind == 'parkour_climb'
            and plan.overhead_mode
            and plan_age_ms >= CLIMB_OVERSHOOT_MIN_MS
            and (stable_m is None or stable_m <= 25)
            and depth is not None
            and depth.center_open >= CLIMB_OVERSHOOT_OPEN
            and not depth.upper_climbable
            and not depth.front_blocked
        ):
            obj_behind = (
                (signals.get('marker_seen') is True and signals.get('marker_edge') == 'behind')
                or (
                    signals.get('route_visible') is True
                    and _is_finite(signals.get('route_bearing'))
                    and abs(wrap_deg(float(signals['route_bearing']))) >= 135.0
                )
            )
            if obj_behind:
                self.memory.mark_failed(plan.target_world_yaw, now_ns)
                if self._topo_mem_on:
                    self.place_mem.record_failed_exit(plan.target_world_yaw, 'overshot', now_ns)
                self.plans_diverged += 1
                self._finish_plan('overshot_away', now_ns)
                self._last_vlm_req_ns = None
                return

        # Anti-divergence leash (tighter when departing a close target)
        if plan_age_ms >= MIN_DIST_CHECK_MS and stable_m is not None and plan.start_dist_m is not None:
            if plan.overhead_mode:
                max_div = min(self.cfg.overhead_divergence_m, 25) if plan.start_dist_m <= 20 else self.cfg.overhead_divergence_m
            else:
                max_div = (
                    min(self.cfg.max_divergence_m, CLOSE_MAX_DIVERGENCE_M)
                    if plan.start_dist_m <= CLOSE_NAV_DIST_M
                    else self.cfg.max_divergence_m
                )
            if stable_m >= plan.start_dist_m + max_div:
                # v5.33: Blacklist diverging yaw cone (+-22 deg, <= half a 45-deg sector) so a jitter across
                # a sector boundary cannot immediately re-pick the receding heading without blocking +-55 deg arcs.
                self.memory.mark_failed(plan.target_world_yaw, now_ns)
                self.memory.mark_failed((plan.target_world_yaw - DIVERGE_BLOCK_SPREAD_DEG) % 360.0, now_ns)
                self.memory.mark_failed((plan.target_world_yaw + DIVERGE_BLOCK_SPREAD_DEG) % 360.0, now_ns)
                if self._topo_mem_on:
                    self.place_mem.record_failed_exit(plan.target_world_yaw, 'diverged', now_ns)
                self.plans_diverged += 1
                self._finish_plan('diverged', now_ns)
                return

        # Periodic visual descriptor shift check ONLY AFTER aligned (never count in-place turning
        # or pressing face-first against a wall/shelf during parkour_climb!)
        aligned = angle_diff_deg(current_yaw, plan.target_world_yaw) <= 22.0
        if plan.goal_kind != 'turn_search' and aligned:
            cur_thumb = signals.get('route_thumb') if isinstance(signals.get('route_thumb'), str) else None
            if self._plan_aligned_ns is None:
                self._plan_aligned_ns = now_ns
                self._plan_start_desc = fast_scene_descriptor(_latest_image(snap, self._frame_source))
                self._plan_start_thumb = cur_thumb or None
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
                        td = thumb_diff(cur_thumb, self._plan_start_thumb)
                        moved_ok = td is None or td >= self.cfg.stagnation_thumb_min
                        not_wall_hug = depth is None or not depth.front_blocked
                        if (
                            plan.goal_kind != 'parkour_climb'
                            and not self._plan_room_shifted
                            and walked_ms >= 3_000.0
                            and dist >= self.cfg.room_shift_dist
                            and moved_ok
                            and not_wall_hug
                        ):
                            self._plan_room_shifted = True
                            self.room_shifts += 1
                            self._turn_search_streak = 0
                            # v5.33: Never erase failed-heading memory while walking farther from the objective.
                            if (
                                now_ns >= self._locked_bypass_until_ns
                                and not (stable_m is not None and plan.start_dist_m is not None and stable_m > plan.start_dist_m)
                            ):
                                self.memory.clear()
                                self._detour_events.clear()
                                if (
                                    plan.goal_kind == 'walk_through_exit'
                                    and signals.get('route_visible') is True
                                    and not self.is_elevated_climb(now_ns)
                                ):
                                    self._clear_overhead_latch()

        # Timeout
        if now_ns >= plan.commit_until_ns:
            stalled_exit = (
                plan.goal_kind != 'turn_search'
                and (
                    ':direct_push_probe' in plan.reason
                    or (not self._plan_room_shifted and self._plan_max_desc_shift < 0.16)
                )
            )
            if stalled_exit:
                self.memory.mark_failed(plan.target_world_yaw, now_ns)
                self._flat_walk_progress_streak = 0
            elif (
                plan.goal_kind == 'walk_through_exit'
                and signals.get('route_visible') is True
                and not self.is_elevated_climb(now_ns)
            ):
                self._flat_walk_progress_streak += 1
                if self._flat_walk_progress_streak >= FLAT_WALK_CLEAR_STREAK:
                    self._clear_overhead_latch()
                    self.trap.clear_trap()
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
        clean_my = float(marker_y) if (_is_finite(marker_y) and 0.0 <= float(marker_y) <= 1.0) else None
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
            start_marker_y=clean_my,
            overhead_mode=bool(overhead_mode),
        )
        self.plan = plan
        if goal_kind == 'turn_search':
            self._turn_search_streak += 1
        elif source in ('vlm', 'vlm_shifted'):
            # v5.36: Do not wipe turn_search_streak on fleeting depth_fallback/affordance placeholders;
            # those clear the streak only once room_shifted or progressed actually occurs.
            self._turn_search_streak = 0
        if goal_kind == 'parkour_climb':
            self._last_climb_ns = now_ns
        elif not str(reason).startswith('climb_probe:'):
            self._climb_probe_idx = 0
            self._climb_anchor_yaw = None
        self._plan_start_desc = None
        self._plan_start_thumb = None
        self._plan_aligned_ns = None
        self._plan_max_desc_shift = 0.0
        self._plan_room_shifted = False
        self._last_desc_ns = None
        self._floor_drop_streak = 0
        self._floor_drop_since_ns = None
        self._floor_drop_last_fid = None
        self._plan_best_marker_y = clean_my
        self._plan_climb_extended = False
        self.plans_started += 1
        if self._last_progress_ns is None:
            self._last_progress_ns = now_ns
        if source.startswith('vlm'):
            self.plans_vlm += 1
        elif source == 'affordance':
            pass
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
            self._recent_blocked_streak = 0
            self._turn_search_streak = 0
            self._last_progress_ns = now_ns
            self._last_blocked_yaw = None
            self._last_blocked_ns = None
        elif result == 'blocked' and plan.goal_kind != 'turn_search':
            self._last_blocked_yaw = float(plan.target_world_yaw) % 360.0
            self._last_blocked_ns = now_ns
            if self._plan_room_shifted:
                self._recent_blocked_streak = 0
                self._turn_search_streak = 0
                self._last_progress_ns = now_ns
        elif self._plan_room_shifted:
            self._recent_blocked_streak = 0
            self._turn_search_streak = 0
            self._last_progress_ns = now_ns
        ms = max(0.0, (now_ns - plan.created_ns) / 1e6)
        self._emit(SRC, 'subgoal_end', {
            'id': plan.subgoal_id,
            'kind': plan.goal_kind,
            'result': result,
            'ms': round(ms, 1),
            'room_shifted': self._plan_room_shifted,
            'desc_shift': round(self._plan_max_desc_shift, 3),
        })
        if result not in ('superseded', 'expired'):
            self._pending_ticket = -1
        self.plan = None
        self._plan_start_desc = None
        self._plan_start_thumb = None
        self._plan_aligned_ns = None
        self._floor_drop_streak = 0
        self._floor_drop_since_ns = None
        self._floor_drop_last_fid = None
        self._plan_best_marker_y = None
        self._plan_climb_extended = False

    def _fresh_affordance(self, snap: Mapping[str, Any], now_ns: int) -> Any:
        aff = snap.get('affordance') if isinstance(snap, Mapping) else None
        if aff is None:
            return None
        t_ns = getattr(aff, 't_ns', None)
        if not isinstance(t_ns, (int, float)) or (now_ns - float(t_ns)) / 1e6 > AFFORDANCE_MAX_AGE_MS:
            return None
        if self._last_aff_emit_ns is None or (now_ns - self._last_aff_emit_ns) / 1e6 >= 1_000.0:
            self._last_aff_emit_ns = now_ns
            probs = getattr(aff, 'probs', None)
            if probs is not None and getattr(probs, 'shape', None) == (16, 4):
                self._emit(SRC, 'affordance_hint', {
                    'conf': round(float(aff.confidence), 3),
                    'walk': [round(float(v), 2) for v in probs[:, 0]],
                    'climb': [round(float(v), 2) for v in probs[:, 1]],
                    'trap': [round(float(v), 2) for v in probs[:, 2]],
                    'head': [round(float(v), 2) for v in probs[:, 3]],
                })
        return aff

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
        obs_fb = snap.get('obs') if isinstance(snap, Mapping) else None
        sigs_fb = getattr(obs_fb, 'signals', None) if obs_fb is not None else None
        in_frame_unlabeled_close = (
            stable_m is None
            and isinstance(sigs_fb, Mapping)
            and sigs_fb.get('marker_seen') is True
            and sigs_fb.get('marker_edge') == 'none'
            and sigs_fb.get('route_visible') is not True
            and sigs_fb.get('marker_dist_m') is None
            and _is_finite(sigs_fb.get('marker_y'))
            and EYE_LEVEL_CHEVRON_Y <= float(sigs_fb['marker_y']) <= 0.82
        )
        eff_close_m = stable_m if stable_m is not None else (0 if in_frame_unlabeled_close else None)
        close_non_overhead = (
            not overhead_mode
            and not self.elevation_up
            and eff_close_m is not None
            and eff_close_m <= CLOSE_NAV_DIST_M
        )
        obj_rel_deg: Optional[float] = None
        if close_non_overhead and isinstance(sigs_fb, Mapping):
            if sigs_fb.get('marker_seen') is True:
                m_edge = sigs_fb.get('marker_edge')
                if m_edge == 'none' and _is_finite(sigs_fb.get('marker_bearing')):
                    obj_rel_deg = wrap_deg(float(sigs_fb['marker_bearing']))
                elif m_edge == 'left':
                    obj_rel_deg = -DIRECT_PROBE_EDGE_DEG if trap_reason == 'route_missing' else -75.0
                elif m_edge == 'right':
                    obj_rel_deg = DIRECT_PROBE_EDGE_DEG if trap_reason == 'route_missing' else 75.0
                elif m_edge == 'behind':
                    obj_rel_deg = 180.0
            if obj_rel_deg is None and sigs_fb.get('route_visible') is True and _is_finite(sigs_fb.get('route_bearing')):
                obj_rel_deg = wrap_deg(float(sigs_fb['route_bearing']))

        # Generic close-range perimeter arc (<=12m, same floor): when bumped/stalled right next to
        # an interactive target or obstacle, orbit along a short ±55°/±95° tangent arc instead of
        # committing a 14s runaway exit into an opposite corridor.
        if (
            close_non_overhead
            and eff_close_m <= PERIMETER_ARC_DIST_M
            and trap_reason in ('bump_loop', 'dist_stall', 'route_missing')
            and obj_rel_deg is not None
        ):
            if abs(obj_rel_deg) >= 130.0:
                face_yaw = (float(current_yaw) + obj_rel_deg) % 360.0
                if not self.memory.is_blocked(face_yaw, now_ns):
                    return self._activate_plan(
                        goal_kind='turn_search',
                        target_world_yaw=face_yaw,
                        commit_s=self.cfg.turn_search_commit_s,
                        climb_taps=0,
                        crouch=False,
                        source='depth_fallback',
                        reason=f'{trap_reason}:close_face_target',
                        now_ns=now_ns,
                        snap=snap,
                        stable_m=stable_m,
                        marker_y=marker_y,
                        overhead_mode=overhead_mode,
                    )
            else:
                # v5.31 N4: On close route_missing, walk directly toward the marker first (no sprint, no trap_front
                # deflection) so proximity-triggered sliding doors can open; fall back to perimeter_arc only once
                # physical stagnation blacklists target_yaw in FailedHeadingMemory.
                if trap_reason == 'route_missing' and abs(obj_rel_deg) < 110.0:
                    direct_yaw = (float(current_yaw) + obj_rel_deg) % 360.0
                    if not self.memory.is_blocked(direct_yaw, now_ns):
                        return self._activate_plan(
                            goal_kind='walk_through_exit',
                            target_world_yaw=direct_yaw,
                            commit_s=min(self.cfg.default_commit_s, DIRECT_PUSH_PROBE_COMMIT_S),
                            climb_taps=0,
                            crouch=False,
                            source='depth_fallback',
                            reason='route_missing:direct_push_probe',
                            now_ns=now_ns,
                            snap=snap,
                            stable_m=stable_m,
                            marker_y=marker_y,
                            overhead_mode=overhead_mode,
                        )
                if depth is not None and depth.right_open > depth.left_open + 0.05:
                    sign_order = (1.0, -1.0)
                elif depth is not None and depth.left_open > depth.right_open + 0.05:
                    sign_order = (-1.0, 1.0)
                else:
                    sign_order = (1.0, -1.0) if (self._next_id % 2 == 0) else (-1.0, 1.0)
                for mag in (PERIMETER_ARC_DEG, PERIMETER_ARC_WIDE_DEG):
                    for sgn in sign_order:
                        offset = sgn * mag
                        arc_yaw = (float(current_yaw) + obj_rel_deg + offset) % 360.0
                        if not self.memory.is_blocked(arc_yaw, now_ns):
                            return self._activate_plan(
                                goal_kind='walk_through_exit',
                                target_world_yaw=arc_yaw,
                                commit_s=min(self.cfg.default_commit_s, PERIMETER_ARC_COMMIT_S),
                                climb_taps=0,
                                crouch=False,
                                source='depth_fallback',
                                reason=f'{trap_reason}:perimeter_arc_{int(round(offset)):+d}',
                                now_ns=now_ns,
                                snap=snap,
                                stable_m=stable_m,
                                marker_y=marker_y,
                                overhead_mode=overhead_mode,
                            )

        # v5.49: Prefer <1ms 16-column SpatialAffordanceHead walkable exit BEFORE parkour_climb (climb is last resort).
        aff = self._fresh_affordance(snap, now_ns)
        severe_lh_fb = bool(
            (depth is not None and depth.ceiling_close >= LOW_HEADROOM_SEVERE_THRESH)
            or (aff is not None and getattr(aff, 'hazard_front', False) is True)
        )
        climb_allowed_fb = bool(
            (overhead_mode or self.elevation_up)
            and trap_reason != 'folded_overhead_route'
            and not severe_lh_fb
            and (depth is None or depth.ceiling_close < LOW_HEADROOM_CLIMB_VETO_THRESH)
            and (
                self._recent_blocked_streak >= 1
                or trap_reason in ('bump_loop', 'dist_stall', 'stuck_v5', 'route_detour_loop')
                or self.is_elevated_climb(now_ns)
            )
        )
        if aff is not None:
            wdeg = getattr(aff, 'best_walk_deg', None)
            wscore = float(getattr(aff, 'best_walk_score', 0.0))
            opposite_close = (
                close_non_overhead
                and obj_rel_deg is not None
                and wdeg is not None
                and abs(wrap_deg(float(wdeg) - obj_rel_deg)) >= 115.0
            )
            if wdeg is not None and wscore >= AFFORDANCE_WALK_MIN and not opposite_close:
                wyaw = (float(current_yaw) + float(wdeg)) % 360.0
                folded_low_ceil = bool(
                    trap_reason == 'folded_overhead_route'
                    and self.ceil_ring.remembered(wyaw, now_ns) >= LOW_HEADROOM_CEIL_THRESH
                )
                near_last_blocked = bool(
                    self._last_blocked_yaw is not None
                    and self._last_blocked_ns is not None
                    and 0.0 <= (now_ns - self._last_blocked_ns) / 1e6 <= AFFORDANCE_BLOCKED_HOLD_MS
                    and angle_diff_deg(wyaw, self._last_blocked_yaw) <= AFFORDANCE_BLOCKED_YAW_DEG
                )
                near_locked = bool(
                    now_ns < self._locked_bypass_until_ns
                    and self._locked_bypass_yaw is not None
                    and angle_diff_deg(wyaw, self._locked_bypass_yaw) <= LOCKED_DOOR_AVOID_DEG
                )
                if not self.memory.is_blocked(wyaw, now_ns) and not folded_low_ceil and not near_last_blocked and not near_locked:
                    self.plans_affordance += 1
                    w_commit = (
                        min(self.cfg.default_commit_s, CLOSE_FALLBACK_COMMIT_S)
                        if close_non_overhead
                        else self.cfg.default_commit_s
                    )
                    return self._activate_plan(
                        goal_kind='walk_through_exit',
                        target_world_yaw=wyaw,
                        commit_s=w_commit,
                        climb_taps=0,
                        crouch=False,
                        source='affordance',
                        reason=f'{trap_reason}:affordance_open_{wscore:.2f}',
                        now_ns=now_ns,
                        snap=snap,
                        stable_m=stable_m,
                        marker_y=marker_y,
                        overhead_mode=overhead_mode,
                    )
            if climb_allowed_fb:
                cdeg = getattr(aff, 'best_climb_deg', None)
                cscore = float(getattr(aff, 'best_climb_score', 0.0))
                depth_agrees = (depth is None or depth.upper_climbable or cscore >= AFFORDANCE_CLIMB_SOLO_MIN)
                if cdeg is not None and cscore >= AFFORDANCE_CLIMB_MIN and depth_agrees:
                    cyaw = (float(current_yaw) + float(cdeg)) % 360.0
                    if not self.memory.is_blocked(cyaw, now_ns) and not self._climb_low_headroom(cyaw, current_yaw, depth, now_ns, aff=aff):
                        self.plans_affordance += 1
                        return self._activate_plan(
                            goal_kind='parkour_climb',
                            target_world_yaw=cyaw,
                            commit_s=min(self.cfg.default_commit_s, CLIMB_COMMIT_MAX_S),
                            climb_taps=2,
                            crouch=False,
                            source='affordance',
                            reason=f'{trap_reason}:affordance_climb_{cscore:.2f}',
                            now_ns=now_ns,
                            snap=snap,
                            stable_m=stable_m,
                            marker_y=marker_y,
                            overhead_mode=overhead_mode,
                        )

        prefer_yaw: Optional[float] = None
        under_overhang_trap = bool(
            not self.is_elevated_climb(now_ns)
            and (
                trap_reason == 'folded_overhead_route'
                or (
                    trap_reason in ('spin_loop', 'dist_stall', 'bump_loop')
                    and depth is not None
                    and depth.ceiling_close >= LOW_HEADROOM_CEIL_THRESH
                )
            )
        )
        if under_overhang_trap:
            esc = self._retreat_escape_yaw(current_yaw, snap, now_ns)
            prefer_yaw = esc if esc is not None else (float(current_yaw) + 180.0) % 360.0
        elif (overhead_mode or self.elevation_up) and (stable_m is None or stable_m <= 25):
            elevated = self.is_elevated_climb(now_ns)
            if isinstance(sigs_fb, Mapping):
                edge = sigs_fb.get('marker_edge') if sigs_fb.get('marker_seen') is True else None
                if edge == 'behind':
                    prefer_yaw = (float(current_yaw) + 180.0) % 360.0
                elif elevated and edge in ('left', 'right'):
                    prefer_yaw = (float(current_yaw) + (-75.0 if edge == 'left' else 75.0)) % 360.0
                elif sigs_fb.get('route_visible') is True and _is_finite(sigs_fb.get('route_bearing')):
                    rb = wrap_deg(float(sigs_fb['route_bearing']))
                    min_rb = 55.0 if elevated else 110.0
                    if abs(rb) >= min_rb:
                        prefer_yaw = (float(current_yaw) + rb) % 360.0
        elif close_non_overhead and obj_rel_deg is not None:
            prefer_yaw = (float(current_yaw) + obj_rel_deg) % 360.0
        aff_conf_fb = getattr(aff, 'confidence', None) if aff is not None else None
        aff_blind_fb = bool(aff_conf_fb is not None and (not _is_finite(aff_conf_fb) or float(aff_conf_fb) < 0.25))
        depth_climb_lh = bool(
            depth is not None
            and depth.upper_climbable
            and self._climb_low_headroom((float(current_yaw) + depth.climb_rel_deg) % 360.0, current_yaw, depth, now_ns, aff=aff)
        )
        pick_depth = (
            _dc_replace(depth, upper_climbable=False)
            if (depth is not None and depth.upper_climbable and (not climb_allowed_fb or aff_blind_fb or depth_climb_lh))
            else depth
        )
        target_yaw, goal_kind, reason = self.memory.pick_next_heading(
            current_yaw, pick_depth, now_ns, prefer_yaw_deg=prefer_yaw,
        )
        if goal_kind == 'turn_search' and self._turn_search_streak >= TURN_SEARCH_MAX_STREAK:
            target_yaw = self._open_reposition_yaw(current_yaw, pick_depth, now_ns, snap=snap)
            goal_kind = 'walk_through_exit'
            reason = 'turn_search_streak_reposition'
            commit_s = max(TURN_SEARCH_REPOS_MIN_S, min(TURN_SEARCH_REPOS_MAX_S, self.cfg.default_commit_s))
        elif goal_kind == 'turn_search':
            commit_s = self.cfg.turn_search_commit_s
        elif goal_kind == 'parkour_climb':
            commit_s = min(self.cfg.default_commit_s, CLIMB_COMMIT_MAX_S)
        elif close_non_overhead:
            commit_s = min(self.cfg.default_commit_s, CLOSE_FALLBACK_COMMIT_S)
        else:
            commit_s = self.cfg.default_commit_s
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
        # Protect close-range perimeter_arc / direct_push_probe from premature VLM replacement.
        if self.plan is not None:
            age_v = (now_ns - self.plan.created_ns) / 1e6
            if ':perimeter_arc_' in self.plan.reason and 0.0 <= age_v < PERIMETER_ARC_PROTECT_MS:
                return
            if ':direct_push_probe' in self.plan.reason and 0.0 <= age_v < DIRECT_PUSH_PROBE_PROTECT_MS:
                return
        # v5.6: In 'emergency' mode, skip slow VLM calls while the fast v5.1 AffordanceHead is confident and progressing.
        vlm_mode = os.environ.get(ENV_VLM_MODE, 'hybrid').strip().lower()
        if vlm_mode == 'emergency':
            if self._last_progress_ns is None:
                self._last_progress_ns = now_ns
            aff = self._fresh_affordance(snap, now_ns)
            stalled_long = (now_ns - self._last_progress_ns) / 1e6 >= EMERGENCY_VLM_STALL_MS
            if (
                aff is not None
                and float(getattr(aff, 'confidence', 0.0)) >= EMERGENCY_VLM_CONF_THRESH
                and self._recent_blocked_streak < 3
                and not stalled_long
                and not _stuck_v5_active(snap, now_ns)
                and (self.plan is None or self.plan.source == 'affordance')
            ):
                return
        elif vlm_mode == 'hybrid':
            # v5.12: Do not fire redundant 2s VLM requests immediately on top of a fresh high-confidence
            # affordance exit plan when the passage ahead is clear and not physically stuck.
            if (
                self.plan is not None
                and self.plan.source == 'affordance'
                and self.plan.goal_kind == 'walk_through_exit'
                and 0.0 <= (now_ns - self.plan.created_ns) / 1e6 < 5_000.0
                and not overhead_mode
                and self._recent_blocked_streak < 2
                and not _stuck_v5_active(snap, now_ns)
            ):
                aff_h = self._fresh_affordance(snap, now_ns)
                if (
                    aff_h is not None
                    and float(getattr(aff_h, 'best_walk_score', 0.0)) >= 0.78
                    and not getattr(aff_h, 'trap_front', False)
                    and not getattr(aff_h, 'hazard_front', False)
                ):
                    return
        img = _latest_image(snap, self._frame_source)
        if img is None:
            return
        # E1d + E2b: lazily build either 3-view stitched panorama (when side views exist while scanning/trapped/revisiting)
        # or single low-light-enhanced frame on the real Advisor worker thread (off the BT tick thread).
        want_pano3 = self._pano3_on and (
            (self.plan is not None and self.plan.goal_kind == 'turn_search')
            or bool(self._last_trapped)
            or self.place_mem.current_visits() >= 2
        )
        sides = self.pano_buf.select_side_views(current_yaw, now_ns, self.place_mem.current_id) if want_pano3 else None
        from agent.slm.advisor import Advisor as _RealAdvisor
        is_real_advisor = isinstance(self._advisor, _RealAdvisor)
        snap_img = img.copy() if (is_real_advisor and isinstance(img, np.ndarray) and img.flags.writeable) else img
        pano_labels: Optional[tuple[str, str, str]] = None
        pano_yaws: Optional[tuple[float, float, float]] = None
        if sides is not None:
            lt, lrel, lyaw, rt, rrel, ryaw = sides
            pano_labels = (f'LEFT ({int(round(lrel)):+d}deg)', 'CENTER (0deg)', f'RIGHT ({int(round(rrel)):+d}deg)')
            pano_yaws = (lyaw, current_yaw, ryaw)
            if is_real_advisor:
                vlm_img: Any = (
                    lambda l_im=lt, c_im=snap_img, r_im=rt, lbl=pano_labels: stitch_three_view(
                        l_im, c_im, r_im, lbl, enhance_fn=enhance_low_light,
                    )
                )
            else:
                vlm_img = stitch_three_view(lt, snap_img, rt, pano_labels, enhance_fn=enhance_low_light)
            self.vlm_three_view_requests += 1
        else:
            vlm_img = (lambda im=snap_img: enhance_low_light(im)) if is_real_advisor else enhance_low_light(snap_img)
        obj = snap.get('objective')
        obj_text = str(obj.get('text') or '') if isinstance(obj, Mapping) else ''
        if not obj_text:
            text_map = snap.get('text')
            if isinstance(text_map, Mapping):
                obj_text = str(text_map.get('quest') or '')
        avoid_rel = list(self.memory.avoid_relative_degrees(current_yaw, now_ns))
        place_summary: Optional[dict[str, Any]] = None
        if self._topo_mem_on:
            for pdeg in self.place_mem.failed_relative_degrees(current_yaw, now_ns):
                if all(abs(wrap_deg(float(pdeg) - float(a))) >= 22.0 for a in avoid_rel):
                    avoid_rel.append(pdeg)
            avoid_rel.sort()
            place_summary = self.place_mem.context_summary(current_yaw, now_ns)
        aff_v = self._fresh_affordance(snap, now_ns)
        aff_v_hz = bool(aff_v is not None and getattr(aff_v, 'hazard_front', False) is True)
        mem_ceil_v = self.ceil_ring.remembered(current_yaw, now_ns) if self._ceil_ring_on else 0.0
        depth_dict = None
        if depth is not None:
            eff_ceil_v = max(depth.ceiling_close, 0.85 * mem_ceil_v)
            depth_dict = {
                'left_open': depth.left_open,
                'center_open': depth.center_open,
                'right_open': depth.right_open,
                'front_blocked': depth.front_blocked,
                'upper_climbable': depth.upper_climbable,
                'ceiling_close': eff_ceil_v,
                'low_headroom': bool(eff_ceil_v >= LOW_HEADROOM_SEVERE_THRESH or aff_v_hz),
            }
        elif aff_v_hz or 0.85 * mem_ceil_v >= LOW_HEADROOM_SEVERE_THRESH:
            depth_dict = {'low_headroom': True}
        obs = snap.get('obs') if isinstance(snap, Mapping) else None
        sigs = getattr(obs, 'signals', None) if obs is not None else None
        obj_side = self._live_objective_side(sigs, current_yaw, now_ns)
        reason_tag = f'{trap_reason}+up_chevron' if self.elevation_up else trap_reason
        system, user_text, schema, validate = plan_visual_subgoal(
            objective=obj_text,
            dist_m=stable_m,
            overhead_goal=overhead_mode or self.elevation_up,
            elevated_climb=self.is_elevated_climb(now_ns),
            objective_side=obj_side,
            trap_reason=reason_tag,
            avoid_relative_deg=avoid_rel,
            depth_sectors=depth_dict,
            place_memory=place_summary,
            three_view_labels=pano_labels,
        )
        belief = snap.get('belief')
        b_ver = int(getattr(belief, 'version', 0) or 0)
        ticket = self._advisor.request(
            'subgoal_v4', system, user_text, schema, b_ver, image=vlm_img, validate=validate,
        )
        self._pending_ticket = ticket
        self._pending_req_yaw = current_yaw
        self._pending_req_hfov = depth.hfov_deg if depth is not None else _card_hfov(self._card)
        self._pending_req_overhead = bool(overhead_mode or self.elevation_up)
        self._pending_req_dist_m = stable_m
        self._pending_req_marker_y = marker_y
        self._pending_req_side = obj_side
        self._pending_req_depth = depth
        self._pending_req_hazard_front = aff_v_hz
        self._pending_req_pano_yaws = pano_yaws
        self._pending_req_had_plan = self.plan is not None
        self._pending_req_was_trapped = bool(self._last_trapped)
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
        *,
        is_trapped: bool = True,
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
            req_pano_yaws = self._pending_req_pano_yaws
            self._pending_req_pano_yaws = None
            if not res.ok or not isinstance(res.data, Mapping):
                self.vlm_rejected += 1
                continue
            # v5.31 N5: drop orphaned VLM replies when the originating plan/trap cleared before reply arrived
            if (
                self.plan is None
                and not is_trapped
                and (self._pending_req_had_plan or self._pending_req_was_trapped)
            ):
                continue
            data = res.data
            goal_kind = str(data['goal_kind'])
            target_x = float(data['target_x'])
            commit_s = max(COMMIT_MIN_S, min(COMMIT_MAX_S, int(data['commit_s'])))
            climb_taps = int(data['climb_taps'])
            if goal_kind == 'parkour_climb':
                if climb_taps < 1:
                    climb_taps = 2
                # Cap initial parkour_climb commit so VLM re-checks promptly after ascending one tier;
                # altitude-gain extension (+4s) still gives up to 12s while actively climbing.
                commit_s = min(commit_s, CLIMB_COMMIT_MAX_S)
            crouch = bool(data['crouch'])
            reason = str(data['reason'])
            reason_low = reason.lower()
            req_overhead = self._pending_req_overhead
            _same_floor_pos = (
                'same floor' in reason_low
                and not re.search(
                    r"\b(?:not|no longer|isn't|aren't|never|different)\b(?:\s+\w+){0,3}\s+same floor\b",
                    reason_low,
                )
            )
            if (
                (self.elevation_up or req_overhead)
                and goal_kind == 'walk_through_exit'
                and (self._last_marker_y is None or self._last_marker_y >= 0.36)
                and ('not above' in reason_low or 'no upward' in reason_low or _same_floor_pos)
            ):
                self._elev_up_until_ns = 0
                self.elevation_up = False
                self._chev_hits.clear()
                self._pending_req_overhead = False
                req_overhead = False

            # Protect close-range perimeter_arc / direct_push_probe during their initial window!
            if self.plan is not None:
                age_p = (now_ns - self.plan.created_ns) / 1e6
                if ':perimeter_arc_' in self.plan.reason and 0.0 <= age_p < PERIMETER_ARC_PROTECT_MS:
                    continue
                if ':direct_push_probe' in self.plan.reason and 0.0 <= age_p < DIRECT_PUSH_PROBE_PROTECT_MS:
                    continue

            # Protect an active parkour_climb during its first CLIMB_PROTECT_MS from horizontal overwrite!
            if (
                self.plan is not None
                and self.plan.goal_kind == 'parkour_climb'
                and goal_kind not in ('parkour_climb', 'climb_stairs')
                and (now_ns - self.plan.created_ns) / 1e6 < CLIMB_PROTECT_MS
            ):
                continue

            # Never interrupt a turn_search / climb_probe mid-rotation with a stale response!
            if (
                self.plan is not None
                and self.plan.goal_kind == 'turn_search'
                and angle_diff_deg(current_yaw, self.plan.target_world_yaw) > TURN_SEARCH_DONE_DEG + 10.0
            ):
                continue

            should_apply = (
                self.plan is None
                or self.plan.source in ('depth_fallback', 'affordance')
                or (
                    self.plan.goal_kind == 'turn_search'
                    and angle_diff_deg(current_yaw, self._pending_req_yaw) <= 35.0
                )
                or (self.plan.commit_until_ns - now_ns) / 1e6 <= 3_500.0
            )
            just_failed_yaw: Optional[float] = None
            if should_apply and self.plan is not None:
                if (
                    self.plan.goal_kind == 'turn_search'
                    and angle_diff_deg(current_yaw, self.plan.target_world_yaw) <= TURN_SEARCH_DONE_DEG + 10.0
                ):
                    self.memory.mark_scanned(current_yaw, now_ns)
                elif self.plan.goal_kind != 'turn_search':
                    elapsed_ms = (now_ns - self.plan.created_ns) / 1e6
                    if elapsed_ms >= 4_000.0 and not self._plan_room_shifted and self._plan_max_desc_shift < 0.16:
                        self.memory.mark_failed(self.plan.target_world_yaw, now_ns)
                        just_failed_yaw = self.plan.target_world_yaw

            if goal_kind == 'turn_search':
                if angle_diff_deg(current_yaw, self._pending_req_yaw) > 55.0:
                    continue
                self.memory.mark_scanned(self._pending_req_yaw, now_ns)
                if self._turn_search_streak >= TURN_SEARCH_MAX_STREAK:
                    # Break stationary scan loops by advancing 4-6s toward the openest heading (away from corners/overhangs).
                    goal_kind = 'walk_through_exit'
                    target_yaw = self._open_reposition_yaw(current_yaw, depth, now_ns, snap=snap)
                    commit_s = max(TURN_SEARCH_REPOS_MIN_S, min(TURN_SEARCH_REPOS_MAX_S, self.cfg.default_commit_s))
                    climb_taps = 0
                    crouch = False
                    source = 'vlm_shifted'
                    reason = 'turn_search_streak_reposition'
                else:
                    turn_sign = -1.0 if target_x < 0.5 else 1.0
                    # When VLM emits an ambiguous near-center target_x on turn_search (e.g. 0.40..0.60),
                    # bias toward live objective_side if that heading is unblocked and not freshly scanned.
                    if 0.38 <= target_x <= 0.62 and self._pending_req_side in ('left', 'right'):
                        side_sign = -1.0 if self._pending_req_side == 'left' else 1.0
                        side_yaw = (self._pending_req_yaw + side_sign * 105.0) % 360.0
                        if not self.memory.is_blocked(side_yaw, now_ns) and not self.memory.was_scanned_recently(side_yaw, now_ns):
                            turn_sign = side_sign
                    if 0.38 <= target_x <= 0.62 and self._pending_req_side == 'behind':
                        # v5.33: Flip straight 180 deg first when the objective is behind instead of three 105-deg VLM steps.
                        cands = (
                            (self._pending_req_yaw + 180.0) % 360.0,
                            (self._pending_req_yaw + turn_sign * 105.0) % 360.0,
                            (self._pending_req_yaw - turn_sign * 105.0) % 360.0,
                            (self._pending_req_yaw + turn_sign * 65.0) % 360.0,
                            (self._pending_req_yaw - turn_sign * 65.0) % 360.0,
                        )
                    else:
                        cands = (
                            (self._pending_req_yaw + turn_sign * 105.0) % 360.0,
                            (self._pending_req_yaw - turn_sign * 105.0) % 360.0,
                            (self._pending_req_yaw + 180.0) % 360.0,
                            (self._pending_req_yaw + turn_sign * 65.0) % 360.0,
                            (self._pending_req_yaw - turn_sign * 65.0) % 360.0,
                        )
                    picked: Optional[float] = None
                    for cy in cands:
                        if (
                            angle_diff_deg(cy, current_yaw) >= TURN_SEARCH_MIN_STEP_DEG
                            and not self.memory.is_blocked(cy, now_ns)
                            and not self.memory.was_scanned_recently(cy, now_ns)
                        ):
                            picked = cy
                            break
                    if picked is None:
                        ny, _, _ = self.memory.pick_next_heading(current_yaw, depth, now_ns)
                        if (
                            angle_diff_deg(ny, current_yaw) >= TURN_SEARCH_MIN_STEP_DEG
                            and not self.memory.was_scanned_recently(ny, now_ns)
                        ):
                            picked = ny
                    if picked is None:
                        for cy in cands:
                            if angle_diff_deg(cy, current_yaw) >= TURN_SEARCH_MIN_STEP_DEG and not self.memory.is_blocked(cy, now_ns):
                                picked = cy
                                break
                    target_yaw = picked if picked is not None else (current_yaw + turn_sign * 105.0) % 360.0
                    commit_s = min(commit_s, self.cfg.turn_search_commit_s)
                    source = 'vlm'
            else:
                if req_pano_yaws is not None:
                    target_yaw = map_three_view_target_yaw(target_x, req_pano_yaws, self._pending_req_hfov)
                    in_center_panel = (1.0 / 3.0) <= float(target_x) <= (2.0 / 3.0)
                    center_tx = (float(target_x) - 1.0 / 3.0) * 3.0
                else:
                    rel_deg = (target_x - 0.5) * self._pending_req_hfov
                    target_yaw = (self._pending_req_yaw + rel_deg) % 360.0
                    in_center_panel = True
                    center_tx = float(target_x)
                source = 'vlm'
                same_as_failed = (
                    just_failed_yaw is not None and angle_diff_deg(target_yaw, just_failed_yaw) < 30.0
                )
                # v5.31 N5: Universal objective_side=='behind' guard for close/mid exits (regardless of req_overhead)
                live_obs_chk = snap.get('obs')
                live_sig_chk = getattr(live_obs_chk, 'signals', None) if live_obs_chk is not None else None
                live_side_chk = (
                    (self._marker_side(live_sig_chk) or self._route_side(live_sig_chk))
                    if isinstance(live_sig_chk, Mapping) else None
                )
                is_behind_exit = (
                    in_center_panel
                    and goal_kind == 'walk_through_exit'
                    and (self._pending_req_dist_m is None or self._pending_req_dist_m <= BEHIND_GUARD_DIST_M)
                    and (self._pending_req_side == 'behind' or live_side_chk == 'behind')
                )
                if is_behind_exit:
                    # v5.32 P1: anchor 180-deg flip to current_yaw when triggered by live_side_chk after rotation
                    base_yaw = current_yaw if (live_side_chk == 'behind' and self._pending_req_side != 'behind') else self._pending_req_yaw
                    for b_off in (180.0, 95.0, -95.0):
                        byaw = (base_yaw + b_off) % 360.0
                        if (
                            not self.memory.is_blocked(byaw, now_ns)
                            and not self.memory.was_scanned_recently(byaw, now_ns)
                        ):
                            self.memory.mark_scanned(base_yaw, now_ns)
                            target_yaw = byaw
                            goal_kind = 'turn_search'
                            commit_s = min(commit_s, self.cfg.turn_search_commit_s)
                            climb_taps = 0
                            reason = 'scan_toward_overhead_behind' if req_overhead else 'scan_toward_behind'
                            source = 'vlm_shifted'
                            break
                if (
                    in_center_panel
                    and goal_kind == 'walk_through_exit'
                    and req_overhead
                    and (self._pending_req_dist_m is None or self._pending_req_dist_m <= 25)
                ):
                    req_side = self._pending_req_side
                    req_d = self._pending_req_depth
                    opp_delta: Optional[float] = None
                    if req_side == 'right' and center_tx < 0.35:
                        # If the left structure is actually a close climbable ledge (not an open opposite doorway),
                        # upgrade to parkour_climb instead of turning away from the step-up.
                        if (
                            req_d is not None
                            and req_d.left_open < 0.50
                            and req_d.upper_climbable
                            and req_d.climb_rel_deg <= 5.0
                            and req_d.ceiling_close < LOW_HEADROOM_CLIMB_VETO_THRESH
                            and not self._climb_low_headroom((self._pending_req_yaw + req_d.climb_rel_deg) % 360.0, current_yaw, depth, now_ns, req_depth=req_d, req_yaw=self._pending_req_yaw, req_hazard=self._pending_req_hazard_front)
                            and not self._pending_req_hazard_front
                        ):
                            goal_kind = 'parkour_climb'
                            climb_taps = 2
                            commit_s = min(commit_s, CLIMB_COMMIT_MAX_S)
                            target_yaw = (self._pending_req_yaw + req_d.climb_rel_deg) % 360.0
                            reason = 'upgraded_close_left_ledge'
                            source = 'vlm_shifted'
                        else:
                            opp_delta = OPPOSITE_EXIT_TURN_DEG
                    elif req_side == 'left' and center_tx > 0.65:
                        if (
                            req_d is not None
                            and req_d.right_open < 0.50
                            and req_d.upper_climbable
                            and req_d.climb_rel_deg >= -5.0
                            and req_d.ceiling_close < LOW_HEADROOM_CLIMB_VETO_THRESH
                            and not self._climb_low_headroom((self._pending_req_yaw + req_d.climb_rel_deg) % 360.0, current_yaw, depth, now_ns, req_depth=req_d, req_yaw=self._pending_req_yaw, req_hazard=self._pending_req_hazard_front)
                            and not self._pending_req_hazard_front
                        ):
                            goal_kind = 'parkour_climb'
                            climb_taps = 2
                            commit_s = min(commit_s, CLIMB_COMMIT_MAX_S)
                            target_yaw = (self._pending_req_yaw + req_d.climb_rel_deg) % 360.0
                            reason = 'upgraded_close_right_ledge'
                            source = 'vlm_shifted'
                        else:
                            opp_delta = -OPPOSITE_EXIT_TURN_DEG
                    if opp_delta is not None:
                        pref_yaw = (self._pending_req_yaw + opp_delta) % 360.0
                        if (
                            not self.memory.is_blocked(pref_yaw, now_ns)
                            and not self.memory.was_scanned_recently(pref_yaw, now_ns)
                        ):
                            self.memory.mark_scanned(self._pending_req_yaw, now_ns)
                            target_yaw = pref_yaw
                            goal_kind = 'turn_search'
                            commit_s = min(commit_s, self.cfg.turn_search_commit_s)
                            climb_taps = 0
                            reason = f'scan_toward_overhead_{req_side}'
                            source = 'vlm_shifted'
                lh_repositioned = False
                if (
                    goal_kind == 'parkour_climb'
                    and any(w in str(reason).lower() for w in ('stair', 'ramp', 'steps', 'escalator'))
                    and not self.memory.is_blocked(target_yaw, now_ns)
                ):
                    # Covered stairs/ramps sit under low overhead beams and should be walked smoothly without jumping.
                    goal_kind = 'climb_stairs'
                    climb_taps = 0
                    crouch = False
                    source = 'vlm_shifted'
                if goal_kind == 'parkour_climb':
                    req_d_lh = self._pending_req_depth
                    aff_lh = self._fresh_affordance(snap, now_ns)
                    if self._climb_low_headroom(
                        target_yaw,
                        current_yaw,
                        depth,
                        now_ns,
                        aff=aff_lh,
                        req_depth=req_d_lh,
                        req_yaw=self._pending_req_yaw,
                        req_hazard=self._pending_req_hazard_front,
                    ):
                        climb_taps = 0
                        crouch = False
                        commit_s = min(commit_s, self.cfg.turn_search_commit_s)
                        source = 'vlm_shifted'
                        if not should_apply:
                            goal_kind = 'turn_search'
                            target_yaw = (current_yaw + 105.0) % 360.0
                            reason = 'low_headroom_no_climb'
                        else:
                            self.memory.mark_failed(target_yaw, now_ns)
                            if self._topo_mem_on:
                                self.place_mem.record_failed_exit(target_yaw, 'low_headroom', now_ns)
                            if self._turn_search_streak >= TURN_SEARCH_MAX_STREAK:
                                re_yaw: Optional[float] = None
                                if depth is not None and depth.best_open >= 0.45:
                                    dyaw = (current_yaw + depth.best_rel_deg) % 360.0
                                    if not self.memory.is_blocked(dyaw, now_ns):
                                        re_yaw = dyaw
                                if re_yaw is None:
                                    re_yaw, _, _ = self.memory.pick_next_heading(current_yaw, None, now_ns)
                                target_yaw = re_yaw
                                goal_kind = 'walk_through_exit'
                                reason = 'turn_search_streak_reposition'
                                lh_repositioned = True
                            else:
                                ny, _, _ = self.memory.pick_next_heading(current_yaw, None, now_ns)
                                if (
                                    angle_diff_deg(ny, current_yaw) < TURN_SEARCH_MIN_STEP_DEG
                                    or self.memory.is_blocked(ny, now_ns)
                                ):
                                    cands_lh = tuple(
                                        (current_yaw + off) % 360.0 for off in (105.0, -105.0, 180.0, 65.0, -65.0)
                                    )
                                    picked_lh: Optional[float] = None
                                    for cy in cands_lh:
                                        if not self.memory.is_blocked(cy, now_ns) and not self.memory.was_scanned_recently(cy, now_ns):
                                            picked_lh = cy
                                            break
                                    if picked_lh is None:
                                        for cy in cands_lh:
                                            if not self.memory.is_blocked(cy, now_ns):
                                                picked_lh = cy
                                                break
                                    ny = picked_lh if picked_lh is not None else (current_yaw + 105.0) % 360.0
                                target_yaw = ny
                                goal_kind = 'turn_search'
                                reason = 'low_headroom_no_climb'
                    elif (
                        not self.is_elevated_climb(now_ns)
                        and self._recent_blocked_streak < 2
                        and depth is not None
                        and depth.best_open >= CLIMB_FLAT_BYPASS_OPEN
                    ):
                        flat_yaw = (float(current_yaw) + depth.best_rel_deg) % 360.0
                        flat_trap = bool(
                            aff_lh is not None
                            and getattr(aff_lh, 'trap_front', False) is True
                            and abs(depth.best_rel_deg) <= 22.0
                        )
                        if not flat_trap and not self.memory.is_blocked(flat_yaw, now_ns):
                            target_yaw = flat_yaw
                            goal_kind = 'walk_through_exit'
                            climb_taps = 0
                            crouch = False
                            commit_s = max(TURN_SEARCH_REPOS_MIN_S, min(CLIMB_COMMIT_MAX_S, commit_s))
                            source = 'vlm_shifted'
                            reason = 'prefer_flat_exit_over_climb'
                if (
                    not lh_repositioned
                    and goal_kind not in ('parkour_climb', 'crouch_through', 'turn_search')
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
                live_m = self.trap._read_stable_m(snap, now_ns)
                live_obs = snap.get('obs')
                live_sig = getattr(live_obs, 'signals', None) if live_obs is not None else None
                raw_live_my = live_sig.get('marker_y') if isinstance(live_sig, Mapping) else None
                live_my = (
                    float(raw_live_my)
                    if (_is_finite(raw_live_my) and live_sig.get('marker_seen') is True and 0.0 <= float(raw_live_my) <= 1.0)
                    else self._pending_req_marker_y
                )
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
                    stable_m=live_m,
                    marker_y=live_my,
                    overhead_mode=req_overhead,
                )

    def _publish(self, bb: Blackboard, now_ns: int, trapped: bool, trap_reason: str) -> dict[str, Any]:
        plan = self.plan
        payload = {
            'active': plan is not None,
            'trapped': bool(trapped),
            'trap_reason': trap_reason,
            'elevation_up': self.elevation_up,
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
            'elevation_up': self.elevation_up,
            'chevron_up_hits': self.chevron_up_hits,
            'plans_started': self.plans_started,
            'plans_vlm': self.plans_vlm,
            'plans_affordance': self.plans_affordance,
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
        self._probe_vlm_requested: bool = False
        self._probe_wait_ms: float = 0.0
        self._crouched: bool = False
        self._holding_fwd: bool = False
        self._holding_sprint: bool = False
        self._sidestep_key: Optional[str] = None
        self._sidestep_rem_ms: float = 0.0
        self._sidestep_used: bool = False
        self._backstep_rem_ms: float = 0.0
        self._backstep_used: bool = False
        self._backstep_abort_after: bool = False
        self._severe_lh_ms: float = 0.0
        self._look_state = SmoothLookState()
        self._walking_aligned: bool = False
        self._burst_step: int = 0
        self._last_jump_ns: Optional[int] = None
        self._last_stag_sample_ns: Optional[int] = None
        self._stag_hist: deque[tuple[int, float, Optional[str], Any]] = deque(maxlen=24)
        self._probe_saw_front: bool = False
        self._probe_init_edge: Optional[str] = None
        self._probe_last_sign: float = 0.0
        self._probe_reface_side: float = 0.0
        self._probe_reface_ms: float = 0.0
        self._probe_dwelling: bool = False
        self._probe_dwell_ms: float = 0.0
        self._probe_dwell_done: bool = False
        self._probe_dwell_stage: int = 0
        self._probe_pitch_units: int = 0
        self._probe_pitch_wait_ms: float = 0.0
        self._probe_lock_ms: float = 0.0
        self._probe_locked_hold_ms: float = 0.0
        self._last_blind_dwell_ns: Optional[int] = None

    def _reset_probe_homing(self) -> None:
        self._probe_saw_front = False
        self._probe_init_edge = None
        self._probe_last_sign = 0.0
        self._probe_reface_side = 0.0
        self._probe_reface_ms = 0.0
        self._probe_dwelling = False
        self._probe_dwell_ms = 0.0
        self._probe_dwell_done = False
        self._probe_dwell_stage = 0
        self._probe_pitch_wait_ms = 0.0
        self._probe_lock_ms = 0.0
        self._probe_locked_hold_ms = 0.0

    def _restore_probe_pitch(self, ctx, card: Any) -> None:
        left = self._probe_pitch_units
        if left == 0:
            return
        if (
            resolve(ctx.snap, 'belief.state_class') != 'gameplay'
            or ctx.snap.get('forbidden')
            or ctx.snap.get('input_rest') is True
        ):
            self._probe_pitch_units = 0
            return
        step_lim = max(1, min(MAX_MOVE, abs(look_units(card, DIRECT_PROBE_PITCH_STEP_DEG)) or MAX_MOVE))
        while left != 0:
            step = -min(step_lim, left) if left > 0 else min(step_lim, -left)
            if not _send_look(ctx, 0, step):
                self._probe_pitch_units = left
                return
            left += step
        self._probe_pitch_units = 0

    def start(self, ctx) -> None:
        self._last_ns = ctx.now_ns
        self._blocked_ms = 0.0
        self._stagnant_ms = 0.0
        self._settle_ms = 0.0
        self._probe_vlm_requested = False
        self._probe_wait_ms = 0.0
        self._sidestep_key = None
        self._sidestep_rem_ms = 0.0
        self._sidestep_used = False
        self._backstep_rem_ms = 0.0
        self._backstep_used = False
        self._backstep_abort_after = False
        self._severe_lh_ms = 0.0
        self._look_state.reset()
        self._walking_aligned = False
        self._burst_step = 0
        self._last_stag_sample_ns = None
        self._stag_hist.clear()
        self._restore_probe_pitch(ctx, ctx.services.get('card'))
        self._reset_probe_homing()

    def _release_move(self, ctx) -> None:
        if self._holding_sprint:
            sk = _key(ctx, 'sprint')
            if sk:
                ctx.actuator.send(Intent('release', key=sk, tag='subgoal'))
            self._holding_sprint = False
        if self._sidestep_key:
            ctx.actuator.send(Intent('release', key=self._sidestep_key, tag='subgoal'))
            self._sidestep_key = None
        self._sidestep_rem_ms = 0.0
        if self._backstep_rem_ms > 0.0:
            # Watchdog guard (P0-3): never emit an explicit 's' release intent outside gameplay;
            # the short <=280ms lease auto-releases on the OS actuator / release_all cleanly.
            if _backstep_gameplay_ok(ctx):
                bk = _key(ctx, 'back')
                if bk:
                    ctx.actuator.send(Intent('release', key=bk, tag='subgoal'))
            self._backstep_rem_ms = 0.0
        self._backstep_abort_after = False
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
        td = thumb_diff(cur[2], ref[2])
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
            self._restore_probe_pitch(ctx, ctx.services.get('card'))
            self._release_move(ctx)
            self._ensure_crouch(ctx, False)
            self._active_id = 0
            return FAILURE

        plan = monitor.plan
        card = ctx.services.get('card')
        now_ns = ctx.now_ns
        dt_ms = 0.0 if self._last_ns is None else min(max((now_ns - self._last_ns) / 1e6, 0.0), 500.0)
        self._last_ns = now_ns

        # Plan switched cleanly — release any residual sidestep/backstep keys first (P1-7a)
        if plan.subgoal_id != self._active_id:
            self._restore_probe_pitch(ctx, card)
            self._release_move(ctx)
            self._active_id = plan.subgoal_id
            self._blocked_ms = 0.0
            self._stagnant_ms = 0.0
            self._settle_ms = 0.0
            self._probe_vlm_requested = False
            self._probe_wait_ms = 0.0
            self._sidestep_used = False
            self._sidestep_rem_ms = 0.0
            self._backstep_used = False
            self._backstep_rem_ms = 0.0
            self._backstep_abort_after = False
            self._severe_lh_ms = 0.0
            self._look_state.reset()
            self._walking_aligned = False
            self._burst_step = 0
            self._last_jump_ns = None
            self._last_stag_sample_ns = None
            self._stag_hist.clear()
            self._reset_probe_homing()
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

        # Generic close-range arrival homing: continuously refine heading toward aligned in-frame
        # objective markers, stop and recover on edge overshoot or pass-by, and perform a brief
        # self-restoring pitch-down + lateral inspection glance so waist-height prompts are read.
        is_direct_probe = plan.goal_kind == 'walk_through_exit' and ':direct_push_probe' in plan.reason
        is_perimeter_arc_pre = ':perimeter_arc_' in plan.reason
        is_close_walk = bool(
            plan.goal_kind == 'walk_through_exit'
            and not plan.overhead_mode
            and not is_perimeter_arc_pre
            and (
                is_direct_probe
                or (plan.start_dist_m is not None and plan.start_dist_m <= PERIMETER_ARC_DIST_M)
            )
        )
        probe_homing = False
        probe_m_seen = False
        probe_r_vis = False
        probe_m_edge: Any = None
        probe_m_brg: Optional[float] = None
        probe_m_y: Optional[float] = None
        probe_settled = False
        if is_close_walk:
            obs_p = ctx.snap.get('obs')
            sigs_p = getattr(obs_p, 'signals', None) if obs_p is not None else None
            last_lk = getattr(ctx.actuator, 'last_look_ns', None)
            obs_t_p = getattr(obs_p, 't_ns', None) if obs_p is not None else None
            probe_settled = not (
                _is_finite(last_lk) and _is_finite(obs_t_p)
                and float(obs_t_p) <= float(last_lk) + DIRECT_PROBE_SETTLE_MS * 1e6
            )
            if isinstance(sigs_p, Mapping):
                probe_r_vis = sigs_p.get('route_visible') is True
                if sigs_p.get('marker_seen') is True:
                    probe_m_seen = True
                    probe_m_edge = sigs_p.get('marker_edge')
                    raw_mb = sigs_p.get('marker_bearing')
                    raw_my = sigs_p.get('marker_y')
                    if probe_m_edge == 'none' and _is_finite(raw_mb):
                        probe_m_brg = wrap_deg(float(raw_mb))
                    if _is_finite(raw_my) and 0.0 <= float(raw_my) <= 1.0:
                        probe_m_y = float(raw_my)
            if is_direct_probe and not self._probe_saw_front and self._probe_init_edge is None and probe_m_edge in ('left', 'right'):
                self._probe_init_edge = str(probe_m_edge)
            aligned_close_front = (
                probe_m_edge == 'none'
                and probe_m_brg is not None
                and (
                    (is_direct_probe and abs(probe_m_brg) <= 55.0)
                    or (
                        not is_direct_probe
                        and abs(probe_m_brg) <= 28.0
                        and abs(wrap_deg((cur_yaw + probe_m_brg) - plan.target_world_yaw)) <= 24.0
                    )
                )
            )
            if probe_settled and aligned_close_front and probe_m_brg is not None:
                self._probe_saw_front = True
                self._probe_init_edge = None
                if abs(probe_m_brg) >= 2.0 and not self._probe_dwelling:
                    self._probe_last_sign = -1.0 if probe_m_brg < 0.0 else 1.0
                    live_yaw = (cur_yaw + probe_m_brg) % 360.0
                    monitor.plan = SubgoalPlan(
                        subgoal_id=plan.subgoal_id,
                        goal_kind=plan.goal_kind,
                        target_world_yaw=live_yaw,
                        created_ns=plan.created_ns,
                        commit_until_ns=plan.commit_until_ns,
                        climb_taps=plan.climb_taps,
                        crouch=plan.crouch,
                        source=plan.source,
                        reason=plan.reason,
                        start_dist_m=plan.start_dist_m,
                        start_marker_y=plan.start_marker_y,
                        overhead_mode=plan.overhead_mode,
                    )
                    plan = monitor.plan
                err_deg = probe_m_brg
                probe_homing = True
                if self._probe_reface_side != 0.0 and abs(probe_m_brg) <= 10.0:
                    self._probe_reface_side = 0.0
                    self._probe_reface_ms = 0.0
                    self._probe_dwelling = True
            elif (
                probe_settled
                and is_direct_probe
                and not self._probe_saw_front
                and self._probe_init_edge in ('left', 'right')
                and probe_m_edge in ('left', 'right')
                and probe_m_edge != self._probe_init_edge
                and not self._probe_dwelling
                and not self._probe_dwell_done
                and self._probe_reface_side == 0.0
            ):
                # Edge-clamped launch turn overshot straight across the FOV; snap back toward the new edge.
                self._probe_reface_side = -1.0 if probe_m_edge == 'left' else 1.0
                self._probe_reface_ms = 0.0
            elif (
                probe_settled
                and self._probe_saw_front
                and not self._probe_dwelling
                and not self._probe_dwell_done
                and self._probe_reface_side == 0.0
                and probe_m_edge in ('left', 'right', 'behind')
                and (self._holding_fwd or (now_ns - plan.created_ns) / 1e6 >= 450.0)
            ):
                if probe_m_edge == 'left':
                    self._probe_reface_side = -1.0
                elif probe_m_edge == 'right':
                    self._probe_reface_side = 1.0
                else:
                    self._probe_reface_side = self._probe_last_sign or 1.0
                self._probe_reface_ms = 0.0

            if self._probe_reface_side != 0.0 and not self._probe_dwell_done:
                self._release_move(ctx)
                self._probe_reface_ms += dt_ms
                if self._probe_reface_ms >= DIRECT_PROBE_REFACE_MAX_MS:
                    self._restore_probe_pitch(ctx, card)
                    self._reset_probe_homing()
                    monitor.report_blocked(plan.subgoal_id, now_ns, snap=ctx.snap, current_yaw=cur_yaw, depth=depth)
                    return RUNNING if monitor.plan is not None else FAILURE
                if probe_settled:
                    if probe_m_edge == 'none' and probe_m_brg is not None:
                        rstep = max(-20.0, min(20.0, probe_m_brg * 0.65))
                    else:
                        rstep = self._probe_reface_side * 18.0
                    if abs(rstep) >= 1.5:
                        units = look_units(card, rstep)
                        if units != 0:
                            _send_look(ctx, units)
                return RUNNING

            if self._probe_dwelling and not self._probe_dwell_done:
                self._release_move(ctx)
                target_pu = look_units(card, DIRECT_PROBE_PITCH_DOWN_DEG)
                max_step_pu = max(1, min(MAX_MOVE, abs(look_units(card, DIRECT_PROBE_PITCH_STEP_DEG)) or 1))
                if target_pu > 0 and self._probe_pitch_units < target_pu and self._probe_pitch_wait_ms < 900.0:
                    self._probe_pitch_wait_ms += dt_ms
                    if probe_settled:
                        step_pu = min(max_step_pu, target_pu - self._probe_pitch_units)
                        if _send_look(ctx, 0, step_pu):
                            self._probe_pitch_units += step_pu
                    return RUNNING
                self._probe_lock_ms += dt_ms
                marker_trackable = probe_m_seen and (
                    probe_m_edge in ('left', 'right')
                    or (probe_m_edge == 'none' and probe_m_brg is not None)
                )
                dwell_finished = self._probe_lock_ms >= DIRECT_PROBE_LOCK_MAX_MS
                if not dwell_finished and marker_trackable:
                    # Override blind lateral glance whenever the objective marker enters view or sits on an edge.
                    dx_u = 0
                    dy_u = 0
                    centered = False
                    if probe_m_edge in ('left', 'right'):
                        side_s = -1.0 if probe_m_edge == 'left' else 1.0
                        if probe_settled:
                            dx_u = look_units(card, side_s * DIRECT_PROBE_GLANCE_DEG)
                    elif probe_m_brg is not None:
                        if abs(probe_m_brg) <= 6.0:
                            centered = True
                        if probe_settled and abs(probe_m_brg) > 4.0:
                            dx_u = look_units(card, max(-20.0, min(20.0, probe_m_brg * 0.72)))
                    if probe_settled and probe_m_edge == 'none' and probe_m_y is not None and abs(probe_m_y - 0.50) > 0.08:
                        vfov = _card_hfov(card) * 9.0 / 16.0
                        want_dy = max(-DIRECT_PROBE_PITCH_STEP_DEG, min(DIRECT_PROBE_PITCH_STEP_DEG, (probe_m_y - 0.50) * vfov * 0.55))
                        raw_dy_u = look_units(card, want_dy)
                        max_pu = max(target_pu, look_units(card, DIRECT_PROBE_PITCH_MAX_DEG))
                        clamped_next = max(0, min(max_pu, self._probe_pitch_units + raw_dy_u))
                        dy_u = clamped_next - self._probe_pitch_units
                    if dx_u != 0 or dy_u != 0:
                        if _send_look(ctx, dx_u, dy_u):
                            self._probe_pitch_units += dy_u
                    if centered:
                        self._probe_locked_hold_ms += dt_ms
                        if self._probe_locked_hold_ms >= DIRECT_PROBE_LOCK_HOLD_MS:
                            dwell_finished = True
                elif not dwell_finished:
                    self._probe_dwell_ms += dt_ms
                    if self._probe_dwell_stage == 0:
                        if self._probe_dwell_ms >= DIRECT_PROBE_DWELL_MS / 3.0:
                            self._probe_dwell_stage = 1
                            units = look_units(card, DIRECT_PROBE_GLANCE_DEG)
                            if units != 0:
                                _send_look(ctx, units)
                    elif self._probe_dwell_stage == 1:
                        if self._probe_dwell_ms >= (2.0 * DIRECT_PROBE_DWELL_MS) / 3.0:
                            self._probe_dwell_stage = 2
                            units = look_units(card, -DIRECT_PROBE_GLANCE_DEG)
                            if units != 0:
                                _send_look(ctx, units)
                    elif self._probe_dwell_stage == 2:
                        if self._probe_dwell_ms >= (2.0 * DIRECT_PROBE_DWELL_MS) / 3.0 + 140.0:
                            self._probe_dwell_stage = 3
                            units = look_units(card, -DIRECT_PROBE_GLANCE_DEG)
                            if units != 0:
                                _send_look(ctx, units)
                    if self._probe_dwell_ms >= DIRECT_PROBE_DWELL_MS:
                        dwell_finished = True
                if dwell_finished:
                    self._restore_probe_pitch(ctx, card)
                    self._probe_dwelling = False
                    self._probe_dwell_done = True
                    monitor.report_blocked(plan.subgoal_id, now_ns, snap=ctx.snap, current_yaw=cur_yaw, depth=depth)
                    return RUNNING if monitor.plan is not None else FAILURE
                return RUNNING

        # Mode A: turn_search — step back once if nose-to-wall, then rotate smoothly and settle
        if plan.goal_kind == 'turn_search':
            if self._backstep_rem_ms > 0.0:
                self._backstep_rem_ms = max(0.0, self._backstep_rem_ms - dt_ms)
                bk = _key(ctx, 'back')
                if bk and _backstep_gameplay_ok(ctx):
                    if self._backstep_rem_ms > 0.0:
                        lease_ms = max(1, min(int(BACKSTEP_HOLD_MS), int(self._backstep_rem_ms)))
                        ctx.actuator.send(Intent('hold', key=bk, ms=lease_ms, tag='subgoal'))
                        return RUNNING
                    ctx.actuator.send(Intent('release', key=bk, tag='subgoal'))
            self._release_move(ctx)
            if (
                depth is not None
                and depth.front_blocked is True
                and not self._backstep_used
                and abs(err_deg) > TURN_SEARCH_DONE_DEG
                and _backstep_gameplay_ok(ctx)
            ):
                bk = _key(ctx, 'back')
                if bk and ctx.actuator.send(Intent('hold', key=bk, ms=int(BACKSTEP_HOLD_MS), tag='subgoal')):
                    self._backstep_rem_ms = TURN_SEARCH_BACKSTEP_MS
                    self._backstep_used = True
                    ctx.emit(SRC, 'turn_search_backstep', {'center_open': round(depth.center_open, 2)})
                    return RUNNING
            if abs(err_deg) > TURN_SEARCH_DONE_DEG:
                step = smooth_turn_step_deg(
                    err_deg, self._look_state, now_ns=now_ns, dt_ms=max(25.0, dt_ms or 100.0),
                    max_vel_deg=min(MAX_TURN_STEP_DEG, 29.0), max_accel_deg=18.0, gain=0.68,
                )
                units = look_units(card, step)
                if units != 0:
                    send_smooth_look(ctx.actuator, units, tag='look', max_chunk=280, max_parts=3)
                self._settle_ms = 0.0
                return RUNNING
            self._settle_ms += dt_ms
            if self._settle_ms >= TURN_SEARCH_SETTLE_MS:
                # Hold calmly while the VLM analyzes the newly aligned view for ANY turn_search
                # (including VLM-issued turn_search and climb_probe) so we never march off blindly
                # or fire VLM requests mid-rotation. Tick remains strictly non-blocking.
                is_probe = plan.reason.startswith('climb_probe:')
                wait_cap = CLIMB_PROBE_VLM_WAIT_MS if is_probe else TURN_SEARCH_VLM_WAIT_MS
                if not self._probe_vlm_requested:
                    self._probe_vlm_requested = True
                    if monitor.request_probe_vlm(snap=ctx.snap, now_ns=now_ns, current_yaw=cur_yaw, depth=depth):
                        return RUNNING
                if monitor.vlm_busy() and self._probe_wait_ms < wait_cap:
                    self._probe_wait_ms += dt_ms
                    return RUNNING
                monitor.report_scanned(
                    plan.subgoal_id, now_ns, snap=ctx.snap, current_yaw=cur_yaw, depth=depth,
                )
                return RUNNING if monitor.plan is not None else SUCCESS
            return RUNNING

        # Mode B: committed locomotion with smooth curve steering (move-while-turning when open!)
        open_curve = (
            plan.goal_kind in ('walk_through_exit', 'climb_stairs')
            and depth is not None
            and depth.center_open >= 0.48
            and not depth.front_blocked
        )
        stop_thresh = (
            MOVE_WHILE_TURN_DEG if open_curve
            else (ALIGN_STOP_DEG if self._walking_aligned else ALIGN_START_DEG)
        )
        if abs(err_deg) > stop_thresh:
            self._severe_lh_ms = 0.0
            self._release_move(ctx)
            step = smooth_turn_step_deg(
                err_deg, self._look_state, now_ns=now_ns, dt_ms=max(25.0, dt_ms or 100.0),
                max_vel_deg=min(MAX_TURN_STEP_DEG, 28.0), max_accel_deg=16.0, gain=0.62,
            )
            units = look_units(card, step)
            if units != 0:
                send_smooth_look(ctx.actuator, units, tag='look', max_chunk=280, max_parts=3)
            return RUNNING

        self._walking_aligned = True

        # v5.0: Low-headroom overhead duct/beam guard (with freshness check on affordance)
        aff_snap = ctx.snap.get('affordance')
        aff_fresh = (
            aff_snap is not None
            and isinstance(getattr(aff_snap, 't_ns', None), (int, float))
            and (now_ns - float(aff_snap.t_ns)) / 1e6 <= AFFORDANCE_MAX_AGE_MS
        )
        low_headroom_now = (
            (depth is not None and depth.ceiling_close >= LOW_HEADROOM_CEIL_THRESH)
            or (aff_fresh and getattr(aff_snap, 'hazard_front', False) is True)
        )
        severe_headroom_now = (
            (depth is not None and depth.ceiling_close >= LOW_HEADROOM_SEVERE_THRESH)
            or (aff_fresh and getattr(aff_snap, 'hazard_front', False) is True)
        )
        if self._backstep_rem_ms > 0.0:
            self._backstep_rem_ms = max(0.0, self._backstep_rem_ms - dt_ms)
            bk = _key(ctx, 'back')
            if bk and _backstep_gameplay_ok(ctx):
                if self._backstep_rem_ms > 0.0:
                    lease_ms = max(1, min(int(BACKSTEP_HOLD_MS), int(self._backstep_rem_ms)))
                    ctx.actuator.send(Intent('hold', key=bk, ms=lease_ms, tag='subgoal'))
                    return RUNNING
                ctx.actuator.send(Intent('release', key=bk, tag='subgoal'))
                if self._backstep_abort_after:
                    self._backstep_abort_after = False
                    self._release_move(ctx)
                    self._ensure_crouch(ctx, False)
                    monitor.report_blocked(
                        plan.subgoal_id, now_ns, snap=ctx.snap, current_yaw=cur_yaw, depth=depth,
                    )
                    self._blocked_ms = 0.0
                    self._stagnant_ms = 0.0
                    self._severe_lh_ms = 0.0
                    self._burst_step = 0
                    self._stag_hist.clear()
                    return RUNNING if monitor.plan is not None else FAILURE
            else:
                was_abort = self._backstep_abort_after
                self._backstep_rem_ms = 0.0
                self._backstep_abort_after = False
                if was_abort:
                    self._backstep_used = False
                    # Retain confirmed _severe_lh_ms across a brief mid-backstep interruption (e.g. pause menu)
                    # so returning directly beneath an overhang resumes escaping immediately; turning off-angle,
                    # normal backstep completion, plan switch, and halt() all clear _severe_lh_ms to 0.0.
                else:
                    self._severe_lh_ms = 0.0
                return RUNNING

        # Trigger one-shot backstep escape BEFORE emitting forward/jump when blocked under a ceiling beam,
        # or proactively during parkour_climb when severe low headroom risks wedging under an overhang (v5.35).
        view_pre = ctx.snap.get('view')
        stuck_v5_now = _stuck_v5_active(ctx.snap, now_ns)
        pre_blocked = (
            ctx.snap.get('blocked') is True
            or ctx.snap.get('motion_stalled') is True
            or (isinstance(view_pre, Mapping) and view_pre.get('motion_stalled') is True)
            or stuck_v5_now
        )
        if severe_headroom_now:
            self._severe_lh_ms += dt_ms
        else:
            self._severe_lh_ms = 0.0
        plan_age_ms = max(0.0, (now_ns - plan.created_ns) / 1e6)
        extreme_ceil_blocked = bool(
            depth is not None
            and depth.ceiling_close >= CLIMB_PROACTIVE_LH_EXTREME_CEIL
            and pre_blocked
        )
        climb_proactive_lh = (
            plan.goal_kind == 'parkour_climb'
            and severe_headroom_now
            and (
                extreme_ceil_blocked
                or (
                    plan_age_ms >= CLIMB_PROACTIVE_LH_MIN_AGE_MS
                    and self._severe_lh_ms >= CLIMB_PROACTIVE_LH_SUSTAIN_MS
                )
            )
        )
        if (
            (
                climb_proactive_lh
                or (low_headroom_now and (pre_blocked or self._blocked_ms >= 300.0 or self._stagnant_ms >= 600.0))
            )
            and not self._backstep_used
            and self._backstep_rem_ms <= 0.0
            and _backstep_gameplay_ok(ctx)
        ):
            bk = _key(ctx, 'back')
            if bk:
                self._release_move(ctx)
                dur_ms = SEVERE_BACKSTEP_HOLD_MS if severe_headroom_now else BACKSTEP_HOLD_MS
                if ctx.actuator.send(Intent('hold', key=bk, ms=int(BACKSTEP_HOLD_MS), tag='subgoal')):
                    self._backstep_rem_ms = dur_ms
                    self._backstep_used = True
                    self._backstep_abort_after = climb_proactive_lh
                    monitor.note_headroom_backstep(cur_yaw, now_ns, depth.ceiling_close if depth is not None else None)
                    ctx.emit(SRC, 'headroom_backstep', {'ceil': round(depth.ceiling_close, 2) if depth else None})
                    return RUNNING

        # Aligned: gentle smooth heading-hold + bounded doorway centering + trap_front avoidance
        is_perimeter_arc = ':perimeter_arc_' in plan.reason
        steer_deg = err_deg * (0.55 if probe_homing else (0.45 if open_curve else 0.40))
        if not is_direct_probe and depth is not None and plan.goal_kind in ('walk_through_exit', 'climb_stairs'):
            asym = depth.right_open - depth.left_open
            if abs(asym) >= 0.12:
                steer_deg += max(-8.0, min(8.0, asym * 10.0))
        if (
            not is_direct_probe
            and aff_fresh
            and plan.goal_kind == 'walk_through_exit'
            and getattr(aff_snap, 'trap_front', False) is True
        ):
            wdeg = getattr(aff_snap, 'best_walk_deg', None)
            wscore = float(getattr(aff_snap, 'best_walk_score', 0.0) or 0.0)
            if _is_finite(wdeg) and wscore >= AFFORDANCE_WALK_MIN and 6.0 <= abs(float(wdeg)) <= 38.0:
                steer_deg += max(-8.0, min(8.0, float(wdeg) * 0.35))
        if abs(steer_deg) >= (1.5 if probe_homing else 2.5):
            step = max(-18.0, min(18.0, steer_deg))
            units = look_units(card, step)
            if units != 0:
                _send_look(ctx, units)

        # Hold forward
        fk = _key(ctx, 'forward')
        if fk:
            if ctx.actuator.send(Intent('hold', key=fk, ms=HOLD_LEASE_MS, tag='subgoal')):
                self._holding_fwd = True

        # Sprint when standing & aligned on normal locomotion — never sprint during parkour_climb,
        # close-range direct_push_probe / perimeter_arc (v5.31 N4), or immediately after vaulting
        want_sprint = (
            not self._crouched
            and not is_direct_probe
            and not is_perimeter_arc
            and plan.goal_kind in ('walk_through_exit', 'climb_stairs')
            and not (plan.overhead_mode and monitor.recently_vaulted(now_ns))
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

        # Tight mantle / double-jump burst for parkour_climb (ALWAYS suppressed under low overhead beam!)
        jk = _key(ctx, 'jump')
        suppress_jump = low_headroom_now
        if jk and not suppress_jump:
            since_jump = 1e9 if self._last_jump_ns is None else (now_ns - self._last_jump_ns) / 1e6
            if plan.goal_kind == 'parkour_climb' or plan.climb_taps > 0:
                taps_per_burst = max(1, min(2, plan.climb_taps or 2))
                if self._burst_step == 0 and since_jump >= MANTLE_BURST_COOLDOWN_MS:
                    if ctx.actuator.send(Intent('tap', key=jk, ms=MANTLE_TAP_HOLD_MS, tag='subgoal_jump')):
                        self._last_jump_ns = now_ns
                        self._burst_step = 1 if taps_per_burst >= 2 else 0
                elif self._burst_step == 1 and since_jump >= MANTLE_SECOND_TAP_MS:
                    if ctx.actuator.send(Intent('tap', key=jk, ms=MANTLE_TAP_HOLD_MS, tag='subgoal_jump')):
                        self._last_jump_ns = now_ns
                        self._burst_step = 0
            elif (
                depth is not None
                and depth.upper_climbable
                and depth.ceiling_close < 0.72
                and plan.source.startswith('vlm')
                and not (
                    aff_fresh
                    and (
                        getattr(aff_snap, 'trap_front', False) is True
                        or float(getattr(aff_snap, 'best_climb_score', 0.0) or 0.0) < 0.25
                    )
                )
                and not self._crouched
                and since_jump >= VAULT_JUMP_GAP_MS
            ):
                if ctx.actuator.send(Intent('tap', key=jk, ms=MANTLE_TAP_HOLD_MS, tag='subgoal_vault')):
                    self._last_jump_ns = now_ns
                    monitor.note_vault(now_ns)

        # Dual early blocked detection (allow slightly more grace during active parkour_climb bursts)
        view = ctx.snap.get('view')
        motion_stalled = (
            ctx.snap.get('motion_stalled') is True
            or (isinstance(view, Mapping) and view.get('motion_stalled') is True)
        )
        climb_in_grace = (
            plan.goal_kind == 'parkour_climb'
            and (now_ns - plan.created_ns) / 1e6 < CLIMB_STAG_GRACE_MS
        )
        physically_blocked = (
            ctx.snap.get('blocked') is True
            or motion_stalled
            or (stuck_v5_now and not climb_in_grace)
            or (
                depth is not None
                and depth.front_blocked
                and not depth.upper_climbable
                and plan.goal_kind != 'parkour_climb'
            )
        )
        if physically_blocked:
            self._blocked_ms += dt_ms
        else:
            self._blocked_ms = max(0.0, self._blocked_ms - dt_ms * 1.5)

        front_dwell_ok = (
            self._probe_saw_front
            and self._blocked_ms >= 250.0
            and (
                (probe_m_edge == 'none' and probe_m_brg is not None and abs(probe_m_brg) <= 16.0)
                or not probe_m_seen
            )
        )
        blind_dwell_ok = (
            not self._probe_saw_front
            and self._blocked_ms >= 350.0
            and not probe_m_seen
            and not probe_r_vis
            and monitor._last_stable_m is not None
            and monitor._last_stable_m <= PERIMETER_ARC_DIST_M
            and (self._last_blind_dwell_ns is None or not (0.0 <= (now_ns - self._last_blind_dwell_ns) / 1e6 < DIRECT_PROBE_BLIND_COOLDOWN_MS))
        )
        if is_close_walk and physically_blocked and not self._probe_dwell_done and (front_dwell_ok or blind_dwell_ok):
            if blind_dwell_ok:
                self._last_blind_dwell_ns = now_ns
            self._release_move(ctx)
            self._probe_dwelling = True
            self._probe_dwell_ms = 0.0
            self._probe_dwell_stage = 0
            self._probe_pitch_wait_ms = 0.0
            self._probe_lock_ms = 0.0
            self._probe_locked_hold_ms = 0.0
            return RUNNING

        # Brief one-shot sidestep / fast doorway corner slide before aborting the subgoal
        if self._sidestep_rem_ms > 0.0 and self._sidestep_key:
            self._sidestep_rem_ms = max(0.0, self._sidestep_rem_ms - dt_ms)
            if self._sidestep_rem_ms > 0.0:
                ctx.actuator.send(Intent('hold', key=self._sidestep_key, ms=HOLD_LEASE_MS, tag='subgoal'))
            else:
                ctx.actuator.send(Intent('release', key=self._sidestep_key, tag='subgoal'))
                self._sidestep_key = None
        elif (
            physically_blocked
            and not self._sidestep_used
            and self._blocked_ms >= (
                CORNER_SLIDE_TRIGGER_MS
                if (depth is not None and corner_slide_direction(depth.left_open, depth.right_open) is not None)
                else SIDESTEP_TRIGGER_MS
            )
            and plan.goal_kind in ('walk_through_exit', 'climb_stairs', 'parkour_climb')
        ):
            want_side = 'left' if (depth is not None and depth.left_open >= depth.right_open) else 'right'
            skey = _key(ctx, want_side) or _key(ctx, 'right' if want_side == 'left' else 'left')
            if skey and ctx.actuator.send(Intent('hold', key=skey, ms=HOLD_LEASE_MS, tag='subgoal')):
                self._sidestep_key = skey
                self._sidestep_rem_ms = SIDESTEP_HOLD_MS
                self._sidestep_used = True

        # Gentle one-shot ledge re-centering during blocked parkour_climb (if close to cabinet edge)
        if (
            physically_blocked
            and self._sidestep_used
            and self._sidestep_rem_ms <= 0.0
            and plan.goal_kind == 'parkour_climb'
            and depth is not None
            and depth.upper_climbable
            and 10.0 <= abs(depth.climb_rel_deg) <= 32.0
            and self._blocked_ms >= 1_800.0
        ):
            nudge_yaw = (cur_yaw + depth.climb_rel_deg * 0.6) % 360.0
            if angle_diff_deg(nudge_yaw, plan.target_world_yaw) >= 6.0 and not monitor.memory.is_blocked(nudge_yaw, now_ns):
                monitor.plan = SubgoalPlan(
                    subgoal_id=plan.subgoal_id,
                    goal_kind=plan.goal_kind,
                    target_world_yaw=nudge_yaw,
                    created_ns=plan.created_ns,
                    commit_until_ns=plan.commit_until_ns,
                    climb_taps=plan.climb_taps,
                    crouch=plan.crouch,
                    source=plan.source,
                    reason=plan.reason,
                    start_dist_m=plan.start_dist_m,
                    start_marker_y=plan.start_marker_y,
                    overhead_mode=plan.overhead_mode,
                )
                plan = monitor.plan

        abort_limit = monitor.cfg.blocked_abort_ms * (CLIMB_BLOCKED_MULT if plan.goal_kind == 'parkour_climb' else 1.0)
        stagnant_abort = self._update_stagnation(ctx, monitor, now_ns, dt_ms, cur_yaw)
        if plan.goal_kind == 'parkour_climb' and (now_ns - plan.created_ns) / 1e6 < CLIMB_STAG_GRACE_MS:
            stagnant_abort = False

        if self._blocked_ms >= abort_limit or stagnant_abort:
            self._release_move(ctx)
            self._ensure_crouch(ctx, False)
            monitor.report_blocked(
                plan.subgoal_id, now_ns, snap=ctx.snap, current_yaw=cur_yaw, depth=depth,
            )
            self._blocked_ms = 0.0
            self._stagnant_ms = 0.0
            self._burst_step = 0
            self._stag_hist.clear()
            return RUNNING if monitor.plan is not None else FAILURE

        return RUNNING

    @staticmethod
    def _prompt_press_recent(ctx, window_ms: float = 1_200.0) -> bool:
        bb = getattr(ctx, 'bb', None)
        if bb is None:
            return False
        ts_list = [bb.get('prompt_active_ns')]
        cp = bb.get('_combat_prompt')
        if isinstance(cp, Mapping):
            ts_list.append(cp.get('last_ns'))
        now_ns = getattr(ctx, 'now_ns', None)
        if not _is_finite(now_ns):
            return False
        return any(_is_finite(ts) and 0.0 <= (float(now_ns) - float(ts)) / 1e6 <= window_ms for ts in ts_list)

    def halt(self, ctx) -> None:
        if not self._prompt_press_recent(ctx):
            self._restore_probe_pitch(ctx, ctx.services.get('card'))
        self._release_move(ctx)
        self._ensure_crouch(ctx, False)
        self._active_id = 0
        self._blocked_ms = 0.0
        self._stagnant_ms = 0.0
        self._settle_ms = 0.0
        self._probe_vlm_requested = False
        self._probe_wait_ms = 0.0
        self._sidestep_used = False
        self._sidestep_rem_ms = 0.0
        self._burst_step = 0
        self._stag_hist.clear()
        self._reset_probe_homing()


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
