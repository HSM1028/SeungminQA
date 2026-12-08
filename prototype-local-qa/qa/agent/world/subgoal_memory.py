"""Deterministic trap detection, failed-heading memory, and depth sector analysis (v4).

Game-agnostic pure core module (no I/O, no threads, no game-specific constants).
Supports Hierarchical Visual Subgoal Commitment:
- TrapDetector: detects multi-floor overhead traps, 2D GPS oscillation, repeated
  bumping, distance stalls, or missing minimap routes.
- FailedHeadingMemory: tracks world-yaw sectors that recently failed so the agent
  systematically tries distinct room exits instead of oscillating.
- depth_open_sectors: extracts navigable openings and low-ledge climbability from
  the generic depth view grid/strips.
"""
from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

RESET_CLASSES = frozenset({'death', 'dead', 'loading'})
DEFAULT_HFOV_DEG = 80.0
MAX_DT_MS = 1000.0


def _is_finite(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def _is_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def wrap_deg(angle: float) -> float:
    """Wrap angle in degrees to [-180, 180)."""
    return (float(angle) + 180.0) % 360.0 - 180.0


def angle_diff_deg(a: float, b: float) -> float:
    """Unsigned shortest angular difference in degrees [0, 180]."""
    return abs(wrap_deg(a - b))


def fast_scene_descriptor(image: Any) -> Optional[np.ndarray]:
    """Compute a compact 12x9 luminance-normalized descriptor for room-shift detection."""
    if image is None:
        return None
    arr = np.asarray(image)
    if arr.ndim == 3 and arr.shape[2] >= 3:
        # Lightweight stride subsampling (center-biased to ignore HUD edges)
        h, w = arr.shape[:2]
        if h < 18 or w < 24:
            return None
        y0, y1 = int(h * 0.12), int(h * 0.85)
        x0, x1 = int(w * 0.10), int(w * 0.82)
        crop = arr[y0:y1, x0:x1, :3]
        ys = np.linspace(0, crop.shape[0] - 1, 9).astype(np.intp)
        xs = np.linspace(0, crop.shape[1] - 1, 12).astype(np.intp)
        sample = crop[np.ix_(ys, xs)].astype(np.float32)
        gray = 0.299 * sample[:, :, 0] + 0.587 * sample[:, :, 1] + 0.114 * sample[:, :, 2]
    elif arr.ndim == 2:
        h, w = arr.shape
        if h < 18 or w < 24:
            return None
        ys = np.linspace(int(h * 0.12), int(h * 0.85) - 1, 9).astype(np.intp)
        xs = np.linspace(int(w * 0.10), int(w * 0.82) - 1, 12).astype(np.intp)
        gray = arr[np.ix_(ys, xs)].astype(np.float32)
    else:
        return None
    vec = gray.reshape(-1)
    vec = vec - float(np.mean(vec))
    norm = float(np.linalg.norm(vec))
    if norm < 1e-5:
        return np.zeros_like(vec, dtype=np.float32)
    return (vec / norm).astype(np.float32, copy=False)


def descriptor_distance(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> float:
    """Cosine distance in [0, 2] between two normalized scene descriptors."""
    if a is None or b is None or a.shape != b.shape or a.size == 0:
        return 0.0
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    return 1.0 - dot


def thumb_diff(a: Any, b: Any) -> Optional[float]:
    """Mean per-cell absolute digit diff for string minimap thumbnails."""
    if not isinstance(a, str) or not isinstance(b, str) or not a or len(a) != len(b):
        return None
    total = 0
    for ca, cb in zip(a, b):
        if not ('0' <= ca <= '9' and '0' <= cb <= '9'):
            return None
        total += abs(ord(ca) - ord(cb))
    return total / float(len(a))


@dataclass(frozen=True)
class SubgoalConfig:
    overhead_top_y: float = 0.24
    overhead_max_m: int = 35
    overhead_trigger_ms: float = 5_000.0
    overhead_hold_ms: float = 20_000.0
    route_end_window_ms: float = 25_000.0
    route_end_count: int = 4
    bump_window_ms: float = 20_000.0
    bump_count: int = 4
    spin_bearing_deg: float = 55.0
    spin_trigger_ms: float = 8_000.0
    stationary_trigger_ms: float = 12_000.0
    no_route_trigger_ms: float = 2_500.0
    motion_stall_trigger_ms: float = 4_000.0
    dist_stall_ms: float = 15_000.0
    dist_stall_max_m: int = 60
    dist_fresh_ms: float = 10_000.0
    progress_drop_m: int = 8
    max_divergence_m: int = 35
    overhead_divergence_m: int = 60
    sector_deg: float = 45.0
    blacklist_ttl_ms: float = 90_000.0
    room_shift_dist: float = 0.28
    default_commit_s: int = 14
    turn_search_commit_s: int = 6
    blocked_abort_ms: float = 2_500.0
    stagnation_abort_ms: float = 2_500.0
    stagnation_thumb_min: float = 0.14
    stagnation_desc_min: float = 0.05
    vlm_min_gap_ms: float = 5_000.0


@dataclass(frozen=True)
class SubgoalPlan:
    subgoal_id: int
    goal_kind: str
    target_world_yaw: float
    created_ns: int
    commit_until_ns: int
    climb_taps: int = 0
    crouch: bool = False
    source: str = 'depth_fallback'
    reason: str = ''
    start_dist_m: Optional[int] = None
    start_marker_y: Optional[float] = None
    overhead_mode: bool = False


@dataclass(frozen=True)
class DepthSectors:
    left_open: float
    center_open: float
    right_open: float
    best_rel_deg: float
    best_open: float
    front_blocked: bool
    upper_climbable: bool
    hfov_deg: float
    climb_rel_deg: float = 0.0
    ceiling_close: float = 0.0


def depth_open_sectors(
    view: Optional[Mapping[str, Any]],
    *,
    now_ns: Optional[int] = None,
    max_age_ms: float = 1_500.0,
    default_hfov: float = DEFAULT_HFOV_DEG,
) -> Optional[DepthSectors]:
    """Analyze generic depth view (grid and/or strips) into directional openness cues.

    In the depth grid, values are relative inverse disparity (smaller = farther / more open,
    ~0.6+ = blocked). In strips, values are 0..1 where larger = farther / more open.
    """
    if not isinstance(view, Mapping):
        return None
    t_ns = view.get('t_ns')
    if now_ns is not None and _is_finite(t_ns):
        if (now_ns - float(t_ns)) / 1e6 > max_age_ms:
            return None

    hfov = view.get('hfov_deg')
    hfov_deg = float(hfov) if _is_finite(hfov) and 20.0 <= float(hfov) <= 150.0 else float(default_hfov)
    front_blocked = bool(view.get('front_blocked'))
    upper_climbable = False

    grid = view.get('grid')
    if isinstance(grid, (list, tuple)) and len(grid) >= 5 and isinstance(grid[0], (list, tuple)) and len(grid[0]) >= 6:
        arr = np.asarray(grid, dtype=np.float32)
        if arr.ndim == 2 and np.isfinite(arr).all():
            rows, cols = arr.shape
            mid_r0 = max(0, rows // 2 - 1)
            mid_r1 = min(rows, rows // 2 + 2)
            # Mid-height openness per column: inverse disparity <= 0.2 -> ~1.0, >= 1.2 -> 0.0
            mid_disp = np.median(arr[mid_r0:mid_r1, :], axis=0)
            col_open = np.clip(1.0 - (mid_disp - 0.15) / 0.95, 0.0, 1.0)

            c_left = max(1, cols // 3)
            c_right = max(c_left + 1, (2 * cols) // 3)
            left_open = float(np.mean(col_open[:c_left]))
            center_open = float(np.mean(col_open[c_left:c_right]))
            right_open = float(np.mean(col_open[c_right:]))

            # 3-column moving average to prefer real doorways over 1-column cracks
            if cols >= 3:
                smooth = np.convolve(col_open, np.array([0.25, 0.5, 0.25], dtype=np.float32), mode='same')
            else:
                smooth = col_open
            best_col = int(np.argmax(smooth))
            best_open = float(smooth[best_col])
            frac_x = (best_col + 0.5) / float(cols)
            best_rel_deg = (frac_x - 0.5) * hfov_deg

            # Climbable wall/crate/rack/ledge scan across horizontal windows:
            # lower-mid close (>= 0.52) while upper-mid open (<= 0.50) and drop >= 0.18
            low_r = min(rows - 1, rows // 2 + 1)
            up_r0 = max(0, rows // 2 - 2)
            up_r1 = max(up_r0 + 1, rows // 2)
            win = max(2, cols // 4)
            best_climb_gap = 0.0
            climb_rel_deg = 0.0
            for wc in range(0, max(1, cols - win + 1)):
                low_d = float(np.median(arr[low_r, wc:wc + win]))
                up_d = float(np.median(arr[up_r0:up_r1, wc:wc + win]))
                gap = low_d - up_d
                if low_d >= 0.52 and up_d <= 0.50 and gap >= 0.18 and gap > best_climb_gap:
                    best_climb_gap = gap
                    w_center = (wc + win * 0.5) / float(cols)
                    climb_rel_deg = (w_center - 0.5) * hfov_deg
            if best_climb_gap >= 0.18:
                upper_climbable = True
            if 'front_blocked' not in view:
                front_blocked = center_open < 0.38

            top_r = max(1, min(2, rows // 4))
            ceiling_close = float(np.median(arr[:top_r, c_left:c_right]))
            return DepthSectors(
                left_open=left_open,
                center_open=center_open,
                right_open=right_open,
                best_rel_deg=best_rel_deg,
                best_open=best_open,
                front_blocked=front_blocked,
                upper_climbable=upper_climbable,
                hfov_deg=hfov_deg,
                climb_rel_deg=climb_rel_deg,
                ceiling_close=ceiling_close,
            )

    strips = view.get('strips')
    if isinstance(strips, (list, tuple)) and len(strips) >= 3:
        s_arr = np.asarray(strips, dtype=np.float32)
        if s_arr.ndim == 1 and np.isfinite(s_arr).all():
            n = s_arr.size
            s_left = max(1, n // 3)
            s_right = max(s_left + 1, (2 * n) // 3)
            left_open = float(np.mean(s_arr[:s_left]))
            center_open = float(np.mean(s_arr[s_left:s_right]))
            right_open = float(np.mean(s_arr[s_right:]))
            best_idx = int(np.argmax(s_arr))
            best_open = float(s_arr[best_idx])
            best_rel_deg = ((best_idx + 0.5) / float(n) - 0.5) * hfov_deg
            return DepthSectors(
                left_open=left_open,
                center_open=center_open,
                right_open=right_open,
                best_rel_deg=best_rel_deg,
                best_open=best_open,
                front_blocked=front_blocked or center_open < 0.35,
                upper_climbable=False,
                hfov_deg=hfov_deg,
            )
    return None


class FailedHeadingMemory:
    """Tracks recently failed world-yaw sectors so exploration systematically tries new exits."""

    def __init__(self, sector_deg: float = 45.0, ttl_ms: float = 90_000.0, scan_ttl_ms: float = 25_000.0) -> None:
        self.sector_deg = max(15.0, min(90.0, float(sector_deg)))
        self.num_sectors = max(4, int(round(360.0 / self.sector_deg)))
        self.ttl_ns = int(max(1_000.0, float(ttl_ms)) * 1e6)
        self.scan_ttl_ns = int(max(1_000.0, float(scan_ttl_ms)) * 1e6)
        self._expiry: dict[int, int] = {}
        self._counts: dict[int, int] = {}
        self._scanned_ns: dict[int, int] = {}
        self._last_chosen_sector: Optional[int] = None

    def sector_of(self, world_yaw_deg: float) -> int:
        yaw = float(world_yaw_deg) % 360.0
        return int(((yaw + self.sector_deg * 0.5) % 360.0) // self.sector_deg) % self.num_sectors

    def sector_center(self, sector_idx: int) -> float:
        return (float(sector_idx % self.num_sectors) * self.sector_deg) % 360.0

    def _prune(self, now_ns: int) -> None:
        expired = [s for s, exp in self._expiry.items() if now_ns >= exp]
        for s in expired:
            self._expiry.pop(s, None)
            self._counts.pop(s, None)
        old_scans = [s for s, t in self._scanned_ns.items() if now_ns - t >= self.scan_ttl_ns]
        for s in old_scans:
            self._scanned_ns.pop(s, None)

    def mark_scanned(self, world_yaw_deg: float, now_ns: int) -> int:
        """Record that a yaw sector was recently visually scanned so turn_search sweeps full 360 deg."""
        self._prune(now_ns)
        sec = self.sector_of(world_yaw_deg)
        self._scanned_ns[sec] = now_ns
        return sec

    def was_scanned_recently(self, world_yaw_deg: float, now_ns: int) -> bool:
        self._prune(now_ns)
        return self.sector_of(world_yaw_deg) in self._scanned_ns

    def mark_failed(self, world_yaw_deg: float, now_ns: int) -> int:
        self._prune(now_ns)
        sec = self.sector_of(world_yaw_deg)
        self._expiry[sec] = now_ns + self.ttl_ns
        self._counts[sec] = self._counts.get(sec, 0) + 1
        return sec

    def is_blocked(self, world_yaw_deg: float, now_ns: int) -> bool:
        self._prune(now_ns)
        return self.sector_of(world_yaw_deg) in self._expiry

    def active_sectors(self, now_ns: int) -> list[int]:
        self._prune(now_ns)
        return sorted(self._expiry.keys())

    def avoid_relative_degrees(self, current_yaw_deg: float, now_ns: int) -> list[int]:
        self._prune(now_ns)
        out = [int(round(wrap_deg(self.sector_center(s) - current_yaw_deg))) for s in self._expiry]
        return sorted(out)

    def clear(self) -> None:
        self._expiry.clear()
        self._counts.clear()
        self._scanned_ns.clear()
        self._last_chosen_sector = None

    def pick_next_heading(
        self,
        current_yaw_deg: float,
        depth: Optional[DepthSectors],
        now_ns: int,
        *,
        prefer_yaw_deg: Optional[float] = None,
    ) -> tuple[float, str, str]:
        """Pick a non-blacklisted heading using depth openings first, then unexplored sectors.

        Returns ``(target_world_yaw, goal_kind, reason)``.
        """
        self._prune(now_ns)
        # If every single sector has been blacklisted, reset oldest half so we never deadlock.
        if len(self._expiry) >= self.num_sectors:
            ordered = sorted(self._expiry.items(), key=lambda kv: kv[1])
            for sec, _ in ordered[: max(1, self.num_sectors // 2)]:
                self._expiry.pop(sec, None)
                self._counts.pop(sec, None)

        # 0. When a close overhead objective lies in a preferred unscanned/unblocked sector
        # (e.g. behind the player on spawn), scan that direction first before walking outward.
        if prefer_yaw_deg is not None and _is_finite(prefer_yaw_deg):
            pref = float(prefer_yaw_deg) % 360.0
            pref_sec = self.sector_of(pref)
            if (
                pref_sec not in self._expiry
                and pref_sec not in self._scanned_ns
                and angle_diff_deg(pref, current_yaw_deg) >= 50.0
            ):
                self._last_chosen_sector = pref_sec
                return pref, 'turn_search', f'toward_overhead_sector_{pref_sec}'

        # 1. Check visible climbable ledge or open depth passage if not blacklisted.
        if depth is not None:
            if depth.upper_climbable:
                climb_yaw = (float(current_yaw_deg) + depth.climb_rel_deg) % 360.0
                if not self.is_blocked(climb_yaw, now_ns):
                    self._last_chosen_sector = self.sector_of(climb_yaw)
                    return climb_yaw, 'parkour_climb', 'depth_upper_ledge'
            cand_yaw = (float(current_yaw_deg) + depth.best_rel_deg) % 360.0
            if depth.best_open >= 0.48 and not self.is_blocked(cand_yaw, now_ns):
                self._last_chosen_sector = self.sector_of(cand_yaw)
                return cand_yaw, 'walk_through_exit', f'depth_open_{depth.best_open:.2f}'

        # 2. Otherwise rotate to the best unvisited sector away from failed ones.
        best_sec: Optional[int] = None
        best_score = -1e9
        for s in range(self.num_sectors):
            if s in self._expiry:
                continue
            center = self.sector_center(s)
            turn_abs = angle_diff_deg(center, current_yaw_deg)
            # Prefer a meaningful turn (60..145 deg) over staring at the same front wall
            if turn_abs < 35.0 and (depth is None or depth.front_blocked):
                turn_bonus = -40.0
            elif 60.0 <= turn_abs <= 150.0:
                turn_bonus = 25.0
            else:
                turn_bonus = 10.0
            # Distance from nearest failed sector
            if self._expiry:
                min_fail_dist = min(angle_diff_deg(center, self.sector_center(fs)) for fs in self._expiry)
            else:
                min_fail_dist = 180.0
            # Penalize recently scanned sectors so turn_search sweeps full 360 deg instead of oscillating 0 <-> 90
            repeat_pen = -35.0 if s == self._last_chosen_sector else 0.0
            scan_t = self._scanned_ns.get(s)
            if scan_t is not None:
                freshness = max(0.0, 1.0 - (now_ns - scan_t) / float(self.scan_ttl_ns))
                scan_pen = -85.0 * (0.4 + 0.6 * freshness)
            else:
                scan_pen = 0.0
            pref_bonus = 0.0
            if prefer_yaw_deg is not None and _is_finite(prefer_yaw_deg):
                pref_bonus = 30.0 * (1.0 - angle_diff_deg(center, float(prefer_yaw_deg)) / 180.0)
            score = min_fail_dist + turn_bonus + repeat_pen + scan_pen + pref_bonus
            if score > best_score:
                best_score = score
                best_sec = s

        if best_sec is None:
            best_sec = self.sector_of((current_yaw_deg + 120.0) % 360.0)
        self._last_chosen_sector = best_sec
        target = self.sector_center(best_sec)
        kind = 'turn_search' if angle_diff_deg(target, current_yaw_deg) >= 50.0 else 'walk_through_exit'
        return target, kind, f'unexplored_sector_{best_sec}'


@dataclass(frozen=True)
class TrapState:
    trapped: bool
    reason: str
    overhead_mode: bool
    stable_m: Optional[int]
    marker_y: Optional[float]


class TrapDetector:
    """Deterministically detects when 2D minimap route following is trapped."""

    def __init__(self, config: Optional[SubgoalConfig] = None) -> None:
        self.cfg = config or SubgoalConfig()
        self._last_ns: Optional[int] = None
        self._over_last_ns: Optional[int] = None
        self._overhead_ms: float = 0.0
        self._no_route_ms: float = 0.0
        self._motion_stall_ms: float = 0.0
        self._spin_ms: float = 0.0
        self._stationary_ms: float = 0.0
        self._thumb_hist: deque[tuple[int, str]] = deque(maxlen=40)
        self._last_thumb_ns: Optional[int] = None
        self._dist_stall_ms: float = 0.0
        self._best_m: Optional[int] = None
        self._last_obj_id: Any = None
        self._last_route_end_n: Optional[int] = None
        self._route_end_times: deque[int] = deque()
        self._last_bumps: Optional[int] = None
        self._bump_times: deque[int] = deque()
        self._trapped: bool = False
        self._trap_reason: str = ''
        self._overhead_mode: bool = False

    def reset(self, *, keep_obj_id: bool = False) -> None:
        self._last_ns = None
        self._over_last_ns = None
        self._overhead_ms = 0.0
        self._no_route_ms = 0.0
        self._motion_stall_ms = 0.0
        self._spin_ms = 0.0
        self._stationary_ms = 0.0
        self._thumb_hist.clear()
        self._last_thumb_ns = None
        self._dist_stall_ms = 0.0
        self._best_m = None
        if not keep_obj_id:
            self._last_obj_id = None
        self._last_route_end_n = None
        self._route_end_times.clear()
        self._last_bumps = None
        self._bump_times.clear()
        self._trapped = False
        self._trap_reason = ''
        self._overhead_mode = False

    def clear_trap(self) -> None:
        """Clear current trap latches after a successful escape/progress event."""
        self._overhead_ms = 0.0
        self._over_last_ns = None
        self._no_route_ms = 0.0
        self._motion_stall_ms = 0.0
        self._spin_ms = 0.0
        self._stationary_ms = 0.0
        self._thumb_hist.clear()
        self._last_thumb_ns = None
        self._dist_stall_ms = 0.0
        self._route_end_times.clear()
        self._bump_times.clear()
        self._trapped = False
        self._trap_reason = ''
        self._overhead_mode = False

    def _read_stable_m(self, snap: Mapping[str, Any], now_ns: int) -> Optional[int]:
        dist = snap.get('objective_dist')
        if not isinstance(dist, Mapping):
            return None
        m = dist.get('stable_m')
        t = dist.get('stable_t_ns')
        if not _is_int(m) or not _is_int(t):
            return None
        if (now_ns - t) / 1e6 > self.cfg.dist_fresh_ms:
            return None
        return int(m)

    def update(
        self,
        snap: Mapping[str, Any],
        now_ns: int,
        *,
        bumps: int = 0,
        subgoal_running: bool = False,
    ) -> TrapState:
        belief = snap.get('belief')
        state_cls = getattr(belief, 'state_class', None) if belief is not None else None
        if state_cls in RESET_CLASSES:
            self.reset()
            return TrapState(False, '', False, None, None)

        obs = snap.get('obs')
        signals = getattr(obs, 'signals', None) if obs is not None else None
        talk_hold = snap.get('talk_hold')
        talk_active = isinstance(talk_hold, Mapping) and talk_hold.get('active') is True
        in_combat = isinstance(signals, Mapping) and signals.get('combat') is True

        # Non-gameplay, combat, or dialog hold: pause trap timers cleanly without resetting memory.
        if state_cls != 'gameplay' or not isinstance(signals, Mapping) or in_combat or talk_active:
            self._last_ns = None
            self._sync_counters(snap, bumps)
            return TrapState(False, '', False, None, None)

        # Objective change resets all trap timers.
        obj = snap.get('objective')
        obj_id = obj.get('id') if isinstance(obj, Mapping) else None
        if obj_id is not None and self._last_obj_id is not None and obj_id != self._last_obj_id:
            self.reset(keep_obj_id=False)
        if obj_id is not None:
            self._last_obj_id = obj_id

        dt_ms = 0.0 if self._last_ns is None else min(max((now_ns - self._last_ns) / 1e6, 0.0), MAX_DT_MS)
        self._last_ns = now_ns

        stable_m = self._read_stable_m(snap, now_ns)
        marker_seen = signals.get('marker_seen') is True
        marker_edge = signals.get('marker_edge')
        raw_my = signals.get('marker_y')
        marker_y = (
            float(raw_my)
            if (marker_seen and _is_finite(raw_my) and 0.0 <= float(raw_my) <= 1.0)
            else None
        )

        # Check genuine distance progress -> reset trap latches!
        if stable_m is not None:
            if self._best_m is None:
                self._best_m = stable_m
            elif stable_m <= self._best_m - self.cfg.progress_drop_m:
                self._best_m = stable_m
                self.clear_trap()

        # 1. Overhead marker detection (keep overhead memory across brief edge flickers during turns)
        is_overhead = (
            marker_seen
            and marker_y is not None
            and 0.0 <= marker_y < self.cfg.overhead_top_y
            and marker_edge in ('none', 'left', 'right')
            and (stable_m is None or stable_m <= self.cfg.overhead_max_m)
        )
        if is_overhead:
            self._over_last_ns = now_ns
            if marker_edge == 'none':
                self._overhead_ms += dt_ms
            else:
                self._overhead_ms += dt_ms * 0.5
        elif self._over_last_ns is None or (now_ns - self._over_last_ns) / 1e6 > self.cfg.overhead_hold_ms:
            self._overhead_ms = 0.0
        recent_overhead = (
            self._over_last_ns is not None and (now_ns - self._over_last_ns) / 1e6 <= self.cfg.overhead_hold_ms
        )

        # 2. Missing minimap route
        route_vis = signals.get('route_visible')
        if route_vis is False:
            self._no_route_ms += dt_ms
        else:
            self._no_route_ms = 0.0

        # 3. Distance stall (close-to-mid range objective not getting closer)
        if stable_m is not None and stable_m <= self.cfg.dist_stall_max_m:
            self._dist_stall_ms += dt_ms
        else:
            self._dist_stall_ms = 0.0

        # 4. Route-end oscillation, bumps, spin-in-place, stationary minimap, & view.motion_stalled
        view = snap.get('view')
        if subgoal_running:
            self._sync_counters(snap, bumps)
            self._motion_stall_ms = 0.0
            self._spin_ms = 0.0
            self._stationary_ms = 0.0
        else:
            self._record_counters(snap, bumps, now_ns)
            view_stalled = isinstance(view, Mapping) and view.get('motion_stalled') is True
            if view_stalled:
                self._motion_stall_ms += dt_ms
            else:
                self._motion_stall_ms = 0.0
            # Spin-in-place detection: route_visible with large |route_bearing| prevents forward walking
            raw_brg = signals.get('route_bearing')
            if route_vis is True and _is_finite(raw_brg) and abs(float(raw_brg)) >= self.cfg.spin_bearing_deg:
                self._spin_ms += dt_ms
            elif route_vis is True and _is_finite(raw_brg) and abs(float(raw_brg)) < 45.0:
                self._spin_ms = max(0.0, self._spin_ms - dt_ms * 0.5)
            # Stationary minimap thumbnail detection (catches traps even when forward key isn't held)
            thumb = signals.get('route_thumb')
            if isinstance(thumb, str) and thumb:
                if self._last_thumb_ns is None or (now_ns - self._last_thumb_ns) / 1e6 >= 500.0:
                    self._last_thumb_ns = now_ns
                    self._thumb_hist.append((now_ns, thumb))
                ref_t = None
                for t_sample, th_sample in self._thumb_hist:
                    if (now_ns - t_sample) / 1e6 >= 4_000.0:
                        ref_t = th_sample
                    else:
                        break
                if ref_t is not None:
                    td_val = thumb_diff(thumb, ref_t)
                    if td_val is not None and td_val < self.cfg.stagnation_thumb_min:
                        self._stationary_ms += dt_ms
                    else:
                        self._stationary_ms = max(0.0, self._stationary_ms - dt_ms * 1.5)

        # 5. UpperEscape bridge
        ue = snap.get('upper_escape')
        ue_active = isinstance(ue, Mapping) and ue.get('active') is True

        # Evaluate triggers in priority order
        reason = ''
        overhead_mode = False
        # v5.31 N2: never tag same-floor close traps (e.g. eye-level marker at <=35m) as overhead_mode
        near_or_over = bool(recent_overhead)
        if self._overhead_ms >= self.cfg.overhead_trigger_ms:
            reason = 'overhead_marker'
            overhead_mode = True
        elif ue_active:
            reason = 'upper_escape'
            overhead_mode = True
        elif self._spin_ms >= self.cfg.spin_trigger_ms:
            reason = 'spin_loop'
            overhead_mode = near_or_over
        elif len(self._route_end_times) >= self.cfg.route_end_count:
            reason = 'route_loop'
            overhead_mode = near_or_over
        elif len(self._bump_times) >= self.cfg.bump_count:
            reason = 'bump_loop'
            overhead_mode = recent_overhead
        elif self._motion_stall_ms >= self.cfg.motion_stall_trigger_ms:
            reason = 'motion_stall'
            overhead_mode = near_or_over
        elif self._stationary_ms >= self.cfg.stationary_trigger_ms:
            reason = 'stationary_trap'
            overhead_mode = near_or_over
        elif self._dist_stall_ms >= self.cfg.dist_stall_ms:
            reason = 'dist_stall'
            overhead_mode = near_or_over
        elif self._no_route_ms >= self.cfg.no_route_trigger_ms:
            reason = 'route_missing'
            overhead_mode = recent_overhead

        self._trapped = bool(reason)
        self._trap_reason = reason
        self._overhead_mode = overhead_mode
        return TrapState(
            trapped=self._trapped,
            reason=self._trap_reason,
            overhead_mode=self._overhead_mode,
            stable_m=stable_m,
            marker_y=marker_y,
        )

    def _sync_counters(self, snap: Mapping[str, Any], bumps: int) -> None:
        re = snap.get('route_end')
        n = re.get('n') if isinstance(re, Mapping) else None
        if _is_int(n):
            self._last_route_end_n = int(n)
        if _is_int(bumps):
            self._last_bumps = int(bumps)

    def _record_counters(self, snap: Mapping[str, Any], bumps: int, now_ns: int) -> None:
        re = snap.get('route_end')
        n = re.get('n') if isinstance(re, Mapping) else None
        if _is_int(n):
            n_val = int(n)
            if self._last_route_end_n is None or n_val < self._last_route_end_n:
                self._last_route_end_n = n_val
                self._route_end_times.clear()
            elif n_val > self._last_route_end_n:
                for _ in range(min(n_val - self._last_route_end_n, self.cfg.route_end_count)):
                    self._route_end_times.append(now_ns)
                self._last_route_end_n = n_val
        while self._route_end_times and (now_ns - self._route_end_times[0]) / 1e6 > self.cfg.route_end_window_ms:
            self._route_end_times.popleft()

        if _is_int(bumps):
            b_val = int(bumps)
            if self._last_bumps is None or b_val < self._last_bumps:
                self._last_bumps = b_val
                self._bump_times.clear()
            elif b_val > self._last_bumps:
                for _ in range(min(b_val - self._last_bumps, self.cfg.bump_count)):
                    self._bump_times.append(now_ns)
                self._last_bumps = b_val
        while self._bump_times and (now_ns - self._bump_times[0]) / 1e6 > self.cfg.bump_window_ms:
            self._bump_times.popleft()
