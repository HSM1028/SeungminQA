"""Game-agnostic high-frequency (30-60 Hz) asynchronous PD threat servo controller.

Pure stdlib + agent.contracts core. Contains ZERO game-specific imports or logic.
Provides:
  - TargetBox, ServoConfig, ServoObservation, ServoState, ServoCommand
  - ThreatServoCore: deterministic PD aim + strafe + fire / evade controller
  - AsyncServoLoop: background thread runner (or synchronous run_once() for tests)
    with single input ownership and guaranteed key release on stop/estop.

Safety invariants (enforced unconditionally in ThreatServoCore.step):
  1. Policy invariant: policy != 'fight' NEVER fires.
  2. Hostile safety gate: firing is STRICTLY FORBIDDEN unless obs.hostile_gate
     AND obs.safe_to_fire are both True.
  3. Ally exclusion: if any TargetBox with ally=True overlaps crosshair (0.5, 0.5)
     within config.ally_margin, firing is STRICTLY FORBIDDEN (suppressed_by='ally_in_line').
"""
from __future__ import annotations

import math
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from agent.contracts import Actuator, Clock, Intent, MAX_HOLD_MS, MAX_MOVE, default_clock

POLICIES = ('fight', 'evade')
FIRE_ACTIONS = ('none', 'hold', 'release')
MODES = ('idle', 'track_fire', 'acquire', 'evade')

_NS_PER_MS = 1_000_000.0
_NS_PER_S = 1_000_000_000.0
_SIDE_DIFF_MARGIN = 0.15
_EVADE_SIDE_MARGIN = 0.10
_BLOCKED_FLIP_MIN_MS = 250.0
_TRACK_MATCH_DEG = 12.0
_TRACK_MATCH_IOU = 0.20
_EVADE_DIR_HOLD_MS = 600.0


def _is_finite_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _box_iou(a: 'TargetBox', b: 'TargetBox') -> float:
    ix0 = max(a.x0, b.x0)
    iy0 = max(a.y0, b.y0)
    ix1 = min(a.x1, b.x1)
    iy1 = min(a.y1, b.y1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a = max(0.0, (a.x1 - a.x0) * (a.y1 - a.y0))
    area_b = max(0.0, (b.x1 - b.x0) * (b.y1 - b.y0))
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


# ---------------------------------------------------------------- Data Models

@dataclass(frozen=True)
class TargetBox:
    """Normalized screen-space bounding box and angular error relative to crosshair."""
    x0: float
    y0: float
    x1: float
    y1: float
    yaw_deg: float
    pitch_deg: float
    score: float
    hostile: bool
    ally: bool = False
    label: str = 'target'

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x0 + self.x1) * 0.5, (self.y0 + self.y1) * 0.5)

    def overlaps_point(self, cx: float, cy: float, margin: float = 0.0) -> bool:
        """True if (cx, cy) falls inside this box expanded by margin on all sides."""
        return (self.x0 - margin <= cx <= self.x1 + margin
                and self.y0 - margin <= cy <= self.y1 + margin)


_NUMERIC_BOUNDS: dict[str, tuple[float, float]] = {
    'hz': (10.0, 60.0),
    'kp_yaw': (0.01, 2.0),
    'kd_yaw': (0.0, 2.0),
    'kp_pitch': (0.01, 2.0),
    'kd_pitch': (0.0, 2.0),
    'deadzone_deg': (0.0, 15.0),
    'max_step_deg': (1.0, 90.0),
    'max_pitch_deg': (1.0, 85.0),
    'fire_align_deg': (0.5, 30.0),
    'hold_ms': (20.0, 3000.0),
    'fire_gap_ms': (0.0, 5000.0),
    'strafe_min_ms': (100.0, 10000.0),
    'strafe_max_ms': (100.0, 15000.0),
    'track_memory_ms': (0.0, 15000.0),
    'ally_margin': (0.0, 0.5),
    'evade_min_clear_deg': (15.0, 180.0),
    'target_switch_deg': (0.0, 45.0),
    'hold_lease_ms': (50.0, float(MAX_HOLD_MS)),
}

_BOOL_FIELDS = ('strafe_enabled', 'evade_sprint', 'enabled', 'inline')
_ALLOWED_SPEC_KEYS = frozenset(_NUMERIC_BOUNDS) | frozenset(_BOOL_FIELDS) | {'policy', 'fire_key'}


@dataclass(frozen=True)
class ServoConfig:
    """Configuration for ThreatServoCore and AsyncServoLoop."""
    policy: str = 'fight'
    hz: float = 30.0
    kp_yaw: float = 0.65
    kd_yaw: float = 0.12
    kp_pitch: float = 0.50
    kd_pitch: float = 0.10
    deadzone_deg: float = 1.0
    max_step_deg: float = 18.0
    max_pitch_deg: float = 25.0
    fire_align_deg: float = 3.5
    hold_ms: float = 220.0
    fire_gap_ms: float = 120.0
    strafe_enabled: bool = True
    strafe_min_ms: float = 700.0
    strafe_max_ms: float = 1400.0
    track_memory_ms: float = 1500.0
    ally_margin: float = 0.04
    evade_min_clear_deg: float = 90.0
    evade_sprint: bool = True
    target_switch_deg: float = 6.0
    hold_lease_ms: int = 300

    @classmethod
    def check(cls, spec: Any) -> list[str]:
        """Validate a raw card/config dict. Returns a list of error strings (empty if valid)."""
        if not isinstance(spec, Mapping):
            return ['servo config must be a dict']
        problems: list[str] = []
        unknown = sorted(k for k in spec if k not in _ALLOWED_SPEC_KEYS)
        if unknown:
            problems.append(f'unknown servo keys: {unknown}')
        if 'policy' in spec and spec['policy'] not in POLICIES:
            problems.append(f"policy must be one of {POLICIES}: {spec['policy']!r}")
        if 'fire_key' in spec and (not isinstance(spec['fire_key'], str) or not spec['fire_key']):
            problems.append(f"fire_key must be a non-empty string: {spec['fire_key']!r}")
        for key in _BOOL_FIELDS:
            if key in spec and not isinstance(spec[key], bool):
                problems.append(f'{key} must be bool: {spec[key]!r}')
        for key, (lo, hi) in _NUMERIC_BOUNDS.items():
            if key in spec:
                v = spec[key]
                if not _is_finite_num(v) or not (lo <= float(v) <= hi):
                    problems.append(f'{key} must be in [{lo}, {hi}]: {v!r}')
        s_min = spec.get('strafe_min_ms', cls.strafe_min_ms)
        s_max = spec.get('strafe_max_ms', cls.strafe_max_ms)
        if _is_finite_num(s_min) and _is_finite_num(s_max) and float(s_max) < float(s_min):
            problems.append(f'strafe_max_ms ({s_max}) must be >= strafe_min_ms ({s_min})')
        return problems

    @classmethod
    def from_spec(cls, spec: Mapping[str, Any]) -> 'ServoConfig':
        """Validate and build a ServoConfig from a dict. Raises ValueError on invalid spec."""
        problems = cls.check(spec)
        if problems:
            raise ValueError('invalid servo config: ' + '; '.join(problems))
        kwargs: dict[str, Any] = {}
        if 'policy' in spec:
            kwargs['policy'] = spec['policy']
        for key in ('strafe_enabled', 'evade_sprint'):
            if key in spec:
                kwargs[key] = bool(spec[key])
        for key in _NUMERIC_BOUNDS:
            if key in spec:
                kwargs[key] = int(round(spec[key])) if key == 'hold_lease_ms' else float(spec[key])
        return cls(**kwargs)


def check(spec: Any) -> list[str]:
    """Module-level alias for ServoConfig.check(spec)."""
    return ServoConfig.check(spec)


@dataclass(frozen=True)
class ServoObservation:
    """Single-tick game-agnostic sensor snapshot fed into ThreatServoCore."""
    now_ns: int
    targets: tuple[TargetBox, ...] = ()
    hostile_gate: bool = False
    side_open: tuple[Optional[float], Optional[float]] = (None, None)
    front_blocked: bool = False
    blocked: bool = False
    damage_bearing_deg: Optional[float] = None
    safe_to_fire: bool = True


@dataclass
class ServoState:
    """Mutable internal state of ThreatServoCore."""
    last_now_ns: Optional[int] = None
    cum_pitch_deg: float = 0.0
    prev_yaw_err: Optional[float] = None
    prev_pitch_err: Optional[float] = None
    prev_target_seen: bool = False
    tracked_box: Optional[TargetBox] = None
    tracked_seen_ns: Optional[int] = None
    tracked_hostile: bool = False
    firing: bool = False
    fire_start_ns: Optional[int] = None
    fire_end_ns: Optional[int] = None
    strafe_dir: Optional[str] = None
    strafe_start_ns: Optional[int] = None
    strafe_duration_ms: float = 0.0
    strafe_cycle: int = 0
    last_blocked: bool = False
    evade_dir: int = 0
    evade_dir_ns: Optional[int] = None
    steps: int = 0
    fire_holds: int = 0
    suppressed_counts: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class ServoCommand:
    """Controller output for one step."""
    dyaw_deg: float = 0.0
    dpitch_deg: float = 0.0
    fire: str = 'none'
    move_keys: tuple[str, ...] = ()
    mode: str = 'idle'
    suppressed_by: Optional[str] = None


# ---------------------------------------------------------------- Pure Core

class ThreatServoCore:
    """Deterministic PD threat servo controller supporting 'fight' and 'evade' policies."""

    def __init__(self, config: Optional[ServoConfig] = None) -> None:
        self.config = config or ServoConfig()
        self.state = ServoState()

    def reset(self) -> None:
        self.state = ServoState()

    def stats(self) -> dict[str, Any]:
        return {
            'policy': self.config.policy,
            'steps': self.state.steps,
            'fire_holds': self.state.fire_holds,
            'cum_pitch_deg': round(self.state.cum_pitch_deg, 3),
            'suppressed': dict(self.state.suppressed_counts),
        }

    def step(self, obs: ServoObservation) -> ServoCommand:
        """Compute one deterministic ServoCommand from obs."""
        st = self.state
        cfg = self.config
        now_ns = int(obs.now_ns)
        dt_nom = 1.0 / cfg.hz
        if st.last_now_ns is not None and now_ns > st.last_now_ns:
            dt_s = (now_ns - st.last_now_ns) / _NS_PER_S
        else:
            dt_s = dt_nom
        st.last_now_ns = now_ns
        st.steps += 1

        if cfg.policy == 'evade':
            cmd = self._step_evade(obs, now_ns)
        else:
            cmd = self._step_fight(obs, now_ns, dt_s, dt_nom)

        st.last_blocked = bool(obs.blocked)
        if cmd.suppressed_by is not None:
            st.suppressed_counts[cmd.suppressed_by] = st.suppressed_counts.get(cmd.suppressed_by, 0) + 1
        return cmd

    # ------------------------------------------------------------ Fight Policy

    def _step_fight(self, obs: ServoObservation, now_ns: int, dt_s: float, dt_nom: float) -> ServoCommand:
        st = self.state
        cfg = self.config

        ally_in_line = self._ally_in_line(obs.targets)
        target, switched = self._select_target(obs.targets, now_ns)

        if target is None:
            return self._step_fight_lost(obs, now_ns)

        # Reset derivative term on re-acquisition, target switch, or long gap to avoid derivative kick
        if switched or not st.prev_target_seen or dt_s > max(0.25, 4.0 * dt_nom):
            st.prev_yaw_err = None
            st.prev_pitch_err = None

        dyaw = self._pd_axis(
            err=target.yaw_deg,
            prev_err=st.prev_yaw_err,
            kp=cfg.kp_yaw,
            kd=cfg.kd_yaw,
            deadzone=cfg.deadzone_deg,
            max_step=cfg.max_step_deg,
            dt_s=dt_s,
            dt_nom=dt_nom,
        )
        raw_dpitch = self._pd_axis(
            err=target.pitch_deg,
            prev_err=st.prev_pitch_err,
            kp=cfg.kp_pitch,
            kd=cfg.kd_pitch,
            deadzone=cfg.deadzone_deg,
            max_step=cfg.max_step_deg,
            dt_s=dt_s,
            dt_nom=dt_nom,
        )
        new_pitch = _clamp(st.cum_pitch_deg + raw_dpitch, -cfg.max_pitch_deg, cfg.max_pitch_deg)
        dpitch = new_pitch - st.cum_pitch_deg
        st.cum_pitch_deg = new_pitch

        st.prev_yaw_err = target.yaw_deg
        st.prev_pitch_err = target.pitch_deg
        st.prev_target_seen = True
        st.tracked_box = target
        st.tracked_seen_ns = now_ns
        st.tracked_hostile = target.hostile

        fire_cmd, suppressed_by = self._decide_fire(obs, now_ns, target, ally_in_line)
        move_keys = self._decide_strafe(obs, now_ns)

        return ServoCommand(
            dyaw_deg=dyaw,
            dpitch_deg=dpitch,
            fire=fire_cmd,
            move_keys=move_keys,
            mode='track_fire',
            suppressed_by=suppressed_by,
        )

    def _step_fight_lost(self, obs: ServoObservation, now_ns: int) -> ServoCommand:
        st = self.state
        cfg = self.config

        # Never leave fire held when no target is visible
        fire_cmd = 'none'
        if st.firing:
            st.firing = False
            st.fire_end_ns = now_ns
            fire_cmd = 'release'

        st.prev_yaw_err = None
        st.prev_pitch_err = None
        st.prev_target_seen = False

        in_memory = (
            st.tracked_seen_ns is not None
            and (now_ns - st.tracked_seen_ns) / _NS_PER_MS <= cfg.track_memory_ms
        )
        has_damage = obs.damage_bearing_deg is not None and _is_finite_num(obs.damage_bearing_deg)

        # NEVER reset pitch back to 0 on brief target loss (dpitch_deg stays 0.0, cum_pitch_deg untouched)
        if in_memory:
            dyaw = 0.0
            if has_damage and abs(float(obs.damage_bearing_deg)) > cfg.deadzone_deg:
                dmg = float(obs.damage_bearing_deg)
                dyaw = _clamp(cfg.kp_yaw * dmg, -cfg.max_step_deg, cfg.max_step_deg)
            move_keys = self._decide_strafe(obs, now_ns)
            return ServoCommand(
                dyaw_deg=dyaw,
                dpitch_deg=0.0,
                fire=fire_cmd,
                move_keys=move_keys,
                mode='acquire',
                suppressed_by=None,
            )

        if has_damage:
            dmg = float(obs.damage_bearing_deg)
            dyaw = 0.0
            if abs(dmg) > cfg.deadzone_deg:
                dyaw = _clamp(cfg.kp_yaw * dmg, -cfg.max_step_deg, cfg.max_step_deg)
            return ServoCommand(
                dyaw_deg=dyaw,
                dpitch_deg=0.0,
                fire=fire_cmd,
                move_keys=(),
                mode='acquire',
                suppressed_by=None,
            )

        st.strafe_dir = None
        st.strafe_start_ns = None
        return ServoCommand(
            dyaw_deg=0.0,
            dpitch_deg=0.0,
            fire=fire_cmd,
            move_keys=(),
            mode='idle',
            suppressed_by=None,
        )

    def _pd_axis(
        self,
        err: float,
        prev_err: Optional[float],
        kp: float,
        kd: float,
        deadzone: float,
        max_step: float,
        dt_s: float,
        dt_nom: float,
    ) -> float:
        """Compute anti-oscillation PD step. Derivative damps approach without ever flipping sign."""
        if abs(err) <= deadzone:
            return 0.0
        d_term = 0.0
        if prev_err is not None and dt_s > 0.0:
            # Normalize derivative to nominal step rate so kd is invariant to tick jitter
            rate_scale = _clamp(dt_nom / dt_s, 0.25, 2.0)
            d_err = (err - prev_err) * rate_scale
            d_term = kd * d_err
        raw = kp * err + d_term
        # Anti-yaw-flip guard: damping may brake output to 0, never reverse past 0 against error sign
        if raw * err < 0.0:
            return 0.0
        return _clamp(raw, -max_step, max_step)

    def _ally_in_line(self, targets: tuple[TargetBox, ...]) -> bool:
        margin = self.config.ally_margin
        for box in targets:
            if box.ally and box.overlaps_point(0.5, 0.5, margin):
                return True
        return False

    def _select_target(self, targets: tuple[TargetBox, ...], now_ns: int) -> tuple[Optional[TargetBox], bool]:
        """Select best non-ally target, preferring hostile=True then closest to aim with hysteresis."""
        candidates = [t for t in targets if not t.ally]
        if not candidates:
            return None, False

        def rank_key(t: TargetBox) -> tuple[int, float, float]:
            dist = math.hypot(t.yaw_deg, t.pitch_deg)
            return (0 if t.hostile else 1, dist, -t.score)

        best = min(candidates, key=rank_key)

        st = self.state
        cfg = self.config
        if (st.tracked_box is not None
                and st.tracked_seen_ns is not None
                and (now_ns - st.tracked_seen_ns) / _NS_PER_MS <= cfg.track_memory_ms):
            matched = self._match_previous(candidates, st.tracked_box)
            if matched is not None:
                if matched is best:
                    return matched, False
                # Keep previous track unless best has strictly higher hostility priority
                # or is meaningfully closer to crosshair (hysteresis prevents rapid flip-flopping).
                if best.hostile and not matched.hostile:
                    return best, True
                if matched.hostile == best.hostile:
                    d_matched = math.hypot(matched.yaw_deg, matched.pitch_deg)
                    d_best = math.hypot(best.yaw_deg, best.pitch_deg)
                    if d_matched - d_best < cfg.target_switch_deg:
                        return matched, False
                return best, True

        return best, st.tracked_box is not None

    @staticmethod
    def _match_previous(candidates: list[TargetBox], prev: TargetBox) -> Optional[TargetBox]:
        best_match: Optional[TargetBox] = None
        best_cost = float('inf')
        for c in candidates:
            ang = math.hypot(c.yaw_deg - prev.yaw_deg, c.pitch_deg - prev.pitch_deg)
            iou = _box_iou(c, prev)
            if ang <= _TRACK_MATCH_DEG or iou >= _TRACK_MATCH_IOU:
                cost = ang - iou * 10.0
                if cost < best_cost:
                    best_cost = cost
                    best_match = c
        return best_match

    def _decide_fire(
        self,
        obs: ServoObservation,
        now_ns: int,
        target: TargetBox,
        ally_in_line: bool,
    ) -> tuple[str, Optional[str]]:
        st = self.state
        cfg = self.config

        # Safety invariant #1: policy must be 'fight'
        if cfg.policy != 'fight':
            return self._abort_fire(now_ns), 'policy_evade'

        # Safety invariant #2: strict hostile gate + safe_to_fire + target itself must be hostile
        if not obs.hostile_gate or not obs.safe_to_fire:
            return self._abort_fire(now_ns), 'hostile_gate'
        if not target.hostile:
            return self._abort_fire(now_ns), 'non_hostile_target'

        # Safety invariant #3: ally in line of fire
        if ally_in_line:
            return self._abort_fire(now_ns), 'ally_in_line'

        aligned = (
            abs(target.yaw_deg) <= cfg.fire_align_deg
            and abs(target.pitch_deg) <= cfg.fire_align_deg
        )

        if st.firing:
            hold_elapsed = (now_ns - (st.fire_start_ns or now_ns)) / _NS_PER_MS
            still_on_target = (
                abs(target.yaw_deg) <= cfg.fire_align_deg * 1.35
                and abs(target.pitch_deg) <= cfg.fire_align_deg * 1.35
            )
            if not still_on_target or hold_elapsed >= cfg.hold_ms:
                st.firing = False
                st.fire_end_ns = now_ns
                return 'release', None
            return 'hold', None

        if aligned:
            gap_ok = (
                st.fire_end_ns is None
                or (now_ns - st.fire_end_ns) / _NS_PER_MS >= cfg.fire_gap_ms
            )
            if gap_ok:
                st.firing = True
                st.fire_start_ns = now_ns
                st.fire_holds += 1
                return 'hold', None

        return 'none', None

    def _abort_fire(self, now_ns: int) -> str:
        st = self.state
        if st.firing:
            st.firing = False
            st.fire_end_ns = now_ns
            return 'release'
        return 'none'

    def _decide_strafe(self, obs: ServoObservation, now_ns: int) -> tuple[str, ...]:
        cfg = self.config
        st = self.state
        if not cfg.strafe_enabled:
            st.strafe_dir = None
            st.strafe_start_ns = None
            return ()

        elapsed_ms = (
            (now_ns - st.strafe_start_ns) / _NS_PER_MS
            if st.strafe_start_ns is not None
            else float('inf')
        )
        blocked_rising = bool(obs.blocked) and not st.last_blocked
        blocked_sustained = bool(obs.blocked) and elapsed_ms >= _BLOCKED_FLIP_MIN_MS

        need_new = st.strafe_dir is None or elapsed_ms >= st.strafe_duration_ms
        if st.strafe_dir is not None and (blocked_rising or blocked_sustained):
            st.strafe_dir = 'right' if st.strafe_dir == 'left' else 'left'
            st.strafe_start_ns = now_ns
            st.strafe_duration_ms = self._next_strafe_duration()
        elif need_new:
            st.strafe_dir = self._pick_strafe_dir(obs.side_open, st.strafe_dir)
            st.strafe_start_ns = now_ns
            st.strafe_duration_ms = self._next_strafe_duration()

        return (st.strafe_dir,) if st.strafe_dir else ()

    def _pick_strafe_dir(
        self,
        side_open: tuple[Optional[float], Optional[float]],
        prev_dir: Optional[str],
    ) -> str:
        left_open, right_open = side_open
        l_ok = left_open is not None and _is_finite_num(left_open)
        r_ok = right_open is not None and _is_finite_num(right_open)
        if l_ok and r_ok and abs(float(left_open) - float(right_open)) >= _SIDE_DIFF_MARGIN:
            return 'left' if float(left_open) > float(right_open) else 'right'
        if l_ok and not r_ok and float(left_open) < 0.3:
            return 'right'
        if r_ok and not l_ok and float(right_open) < 0.3:
            return 'left'
        if prev_dir == 'left':
            return 'right'
        return 'left'

    def _next_strafe_duration(self) -> float:
        cfg = self.config
        st = self.state
        # Deterministic variation within [strafe_min_ms, strafe_max_ms]
        fracs = (0.35, 0.75, 0.15, 0.90, 0.55)
        frac = fracs[st.strafe_cycle % len(fracs)]
        st.strafe_cycle += 1
        return cfg.strafe_min_ms + frac * (cfg.strafe_max_ms - cfg.strafe_min_ms)

    # ------------------------------------------------------------ Evade Policy

    def _step_evade(self, obs: ServoObservation, now_ns: int) -> ServoCommand:
        st = self.state
        cfg = self.config

        # Safety invariant #1: evade policy NEVER fires
        fire_cmd = self._abort_fire(now_ns)

        # Find nearest non-ally threat bearing (preferring hostile=True)
        non_ally = [t for t in obs.targets if not t.ally]
        threat_deg: Optional[float] = None
        if non_ally:
            nearest = min(non_ally, key=lambda t: (0 if t.hostile else 1, abs(t.yaw_deg)))
            threat_deg = nearest.yaw_deg
        elif obs.damage_bearing_deg is not None and _is_finite_num(obs.damage_bearing_deg):
            threat_deg = float(obs.damage_bearing_deg)

        escape_sign = self._pick_evade_sign(obs, now_ns, threat_deg)

        dyaw = 0.0
        need_deg = 0.0
        if threat_deg is not None and abs(threat_deg) < cfg.evade_min_clear_deg:
            # Turning by +dyaw shifts threat bearing to (threat_deg - dyaw).
            # Turning right (+1): need threat_deg - dyaw <= -clear -> dyaw >= clear + threat_deg
            # Turning left  (-1): need threat_deg - dyaw >= +clear -> -dyaw >= clear - threat_deg
            if escape_sign > 0:
                need_deg = max(0.0, cfg.evade_min_clear_deg + threat_deg)
            else:
                need_deg = max(0.0, cfg.evade_min_clear_deg - threat_deg)
        if obs.front_blocked or obs.blocked:
            need_deg = max(need_deg, 45.0)

        if need_deg > cfg.deadzone_deg:
            step_mag = min(cfg.max_step_deg, need_deg, cfg.kp_yaw * need_deg)
            dyaw = escape_sign * step_mag

        move_keys = ('forward', 'sprint') if cfg.evade_sprint else ('forward',)
        return ServoCommand(
            dyaw_deg=dyaw,
            dpitch_deg=0.0,
            fire=fire_cmd,
            move_keys=move_keys,
            mode='evade',
            suppressed_by='policy_evade',
        )

    def _pick_evade_sign(
        self,
        obs: ServoObservation,
        now_ns: int,
        threat_deg: Optional[float],
    ) -> int:
        st = self.state
        left_open, right_open = obs.side_open
        l_ok = left_open is not None and _is_finite_num(left_open)
        r_ok = right_open is not None and _is_finite_num(right_open)

        blocked_rising = bool(obs.blocked) and not st.last_blocked
        if blocked_rising and st.evade_dir != 0:
            st.evade_dir = -st.evade_dir
            st.evade_dir_ns = now_ns
            return st.evade_dir

        # Depth openness takes priority when one side is clearly more open
        if l_ok and r_ok and abs(float(left_open) - float(right_open)) >= _EVADE_SIDE_MARGIN:
            want = -1 if float(left_open) > float(right_open) else 1
            if (st.evade_dir == 0
                    or st.evade_dir_ns is None
                    or (now_ns - st.evade_dir_ns) / _NS_PER_MS >= _EVADE_DIR_HOLD_MS
                    or abs(float(left_open) - float(right_open)) >= 0.25):
                st.evade_dir = want
                st.evade_dir_ns = now_ns
            return st.evade_dir

        if st.evade_dir != 0 and st.evade_dir_ns is not None:
            if (now_ns - st.evade_dir_ns) / _NS_PER_MS < _EVADE_DIR_HOLD_MS:
                return st.evade_dir

        # Otherwise turn directly away from threat bearing
        if threat_deg is not None:
            want = -1 if threat_deg >= 0.0 else 1
        elif l_ok and not r_ok:
            want = -1 if float(left_open) >= 0.4 else 1
        elif r_ok and not l_ok:
            want = 1 if float(right_open) >= 0.4 else -1
        else:
            want = 1

        st.evade_dir = want
        st.evade_dir_ns = now_ns
        return want


# ---------------------------------------------------------------- Async Runner

class AsyncServoLoop:
    """High-frequency background runner for ThreatServoCore with single input ownership.

    Supports both:
      - Background thread mode: start() / stop() ticking at config.hz
      - Deterministic manual stepping: run_once() with injectable clock (no real sleeps)

    Guarantees all held fire & movement keys are released (plus actuator.release_all())
    on stop() or whenever actuator.stopped() becomes True.
    """

    def __init__(
        self,
        core: ThreatServoCore,
        obs_fn: Callable[[], Optional[ServoObservation]],
        actuator: Actuator,
        units_per_degree: float = 200.0 / 45.0,
        key_map: Optional[Mapping[str, str]] = None,
        clock: Clock = default_clock,
        pitch_scale: float = 1.0,
        on_command: Optional[Callable[[ServoCommand], None]] = None,
    ) -> None:
        self.core = core
        self._obs_fn = obs_fn
        self._actuator = actuator
        self._units_per_degree = float(units_per_degree)
        self._pitch_scale = float(pitch_scale)
        self._key_map: dict[str, str] = dict(key_map or {})
        self._clock = clock
        self._on_command = on_command

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._held_move_keys: set[str] = set()
        self._fire_held: bool = False
        self._last_cmd: Optional[ServoCommand] = None

    @property
    def running(self) -> bool:
        t = self._thread
        return t is not None and t.is_alive() and not self._stop_event.is_set()

    @property
    def held_keys(self) -> frozenset[str]:
        with self._lock:
            out = set(self._held_move_keys)
            if self._fire_held and self._key_map.get('fire'):
                out.add(self._key_map['fire'])
            return frozenset(out)

    @property
    def last_command(self) -> Optional[ServoCommand]:
        with self._lock:
            return self._last_cmd

    def stats(self) -> dict[str, Any]:
        """Thread-safe snapshot of ThreatServoCore stats."""
        with self._lock:
            return self.core.stats()

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._run_loop, name='threat-servo', daemon=True)
            self._thread.start()

    def stop(self, timeout_s: float = 1.0, *, release_global: bool = True) -> None:
        """Stop the background thread and unconditionally release held servo keys.

        When ``release_global`` is False (e.g. preempted by another BT branch),
        only keys owned by this servo are released so the preempting branch's
        newly pressed keys are not clobbered.
        """
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=timeout_s)
        with self._lock:
            self._thread = None
            self._release_all_locked(call_global=release_global)

    def run_once(self) -> Optional[ServoCommand]:
        """Execute a single synchronous step: read obs -> core.step -> send Intents."""
        with self._lock:
            if self._actuator.stopped():
                self._release_all_locked(call_global=True)
                self._stop_event.set()
                return None
            obs = self._obs_fn()
            if obs is None:
                # Unsafe/non-gameplay/blind/forbidden state: immediately drop servo-owned keys.
                if self._fire_held or self._held_move_keys:
                    self._release_all_locked(call_global=False)
                return None
            cmd = self.core.step(obs)
            self._last_cmd = cmd
            self._apply_locked(cmd)
        if self._on_command is not None:
            self._on_command(cmd)
        return cmd

    def _run_loop(self) -> None:
        period_s = 1.0 / max(1.0, self.core.config.hz)
        try:
            while not self._stop_event.is_set():
                t0_ns = self._clock()
                if self._actuator.stopped():
                    with self._lock:
                        self._release_all_locked(call_global=True)
                    self._stop_event.set()
                    break
                self.run_once()
                elapsed_s = max(0.0, (self._clock() - t0_ns) / _NS_PER_S)
                wait_s = period_s - elapsed_s
                if wait_s > 0.0:
                    self._stop_event.wait(wait_s)
        finally:
            with self._lock:
                self._release_all_locked(call_global=False)

    def _apply_locked(self, cmd: ServoCommand) -> None:
        if self._actuator.stopped():
            self._release_all_locked()
            return

        # 1. Look (mouse delta)
        dx = int(round(cmd.dyaw_deg * self._units_per_degree))
        dy = int(round(cmd.dpitch_deg * self._units_per_degree * self._pitch_scale))
        if dx != 0 or dy != 0:
            self._send_move(dx, dy)

        # 2. Movement keys (release stale, hold desired)
        desired_physical: set[str] = set()
        for logical in cmd.move_keys:
            phys = self._key_map.get(logical)
            if phys:
                desired_physical.add(phys)

        for old_key in sorted(self._held_move_keys - desired_physical):
            self._actuator.send(Intent('release', key=old_key, tag='servo_move'))
            self._held_move_keys.discard(old_key)

        lease = int(_clamp(self.core.config.hold_lease_ms, 50, MAX_HOLD_MS))
        for new_key in sorted(desired_physical):
            if self._actuator.send(Intent('hold', key=new_key, ms=lease, tag='servo_move')):
                self._held_move_keys.add(new_key)

        # 3. Fire key
        fire_key = self._key_map.get('fire')
        if not fire_key:
            return
        if cmd.fire == 'hold':
            fire_lease = int(_clamp(max(self.core.config.hold_ms + 80.0, lease), 50, MAX_HOLD_MS))
            if self._actuator.send(Intent('hold', key=fire_key, ms=fire_lease, tag='servo_fire')):
                self._fire_held = True
        elif cmd.fire == 'release' or (cmd.fire == 'none' and self._fire_held):
            if self._fire_held or cmd.fire == 'release':
                self._actuator.send(Intent('release', key=fire_key, tag='servo_fire'))
                self._fire_held = False

    def _send_move(self, dx: int, dy: int) -> None:
        rem_x, rem_y = int(dx), int(dy)
        while abs(rem_x) > MAX_MOVE or abs(rem_y) > MAX_MOVE:
            sx = MAX_MOVE if rem_x > MAX_MOVE else (-MAX_MOVE if rem_x < -MAX_MOVE else rem_x)
            sy = MAX_MOVE if rem_y > MAX_MOVE else (-MAX_MOVE if rem_y < -MAX_MOVE else rem_y)
            if not self._actuator.send(Intent('move', dx=sx, dy=sy, tag='servo_look')):
                return
            rem_x -= sx
            rem_y -= sy
        if rem_x != 0 or rem_y != 0:
            self._actuator.send(Intent('move', dx=rem_x, dy=rem_y, tag='servo_look'))

    def _release_all_locked(self, *, call_global: bool = True) -> None:
        fire_key = self._key_map.get('fire')
        if self._fire_held and fire_key:
            self._actuator.send(Intent('release', key=fire_key, tag='servo_fire'))
        self._fire_held = False

        for key in sorted(self._held_move_keys):
            self._actuator.send(Intent('release', key=key, tag='servo_move'))
        self._held_move_keys.clear()

        if call_global:
            self._actuator.release_all()
