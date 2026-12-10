"""Channel-decoupled continuous movement and camera-smoothing coordinator.

Separates horizontal body locomotion (``MoveChannel``, debounced 8-way WASD holds with
minimum dwell hysteresis) from horizontal camera panning (``LookChannel``, bounded-acceleration
velocity profiling reusing ``agent.control.smooth_motor.smooth_turn_step_deg``).

Safety & ownership invariants:
  - Aim/look channel NEVER emits pitch (``dy=0``) or firing inputs.
  - External mouse motion (e.g. combat fine aiming or ``hit_turn``) resets velocity memory
    so existing aim/peeking feel is never altered or fought.
  - Watchdog-restricted keys (``'s'``, ``'r'``) require verified live gameplay on both
    ``snap`` and ``bb.belief``.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from numbers import Real
from typing import Any, Optional

from agent.contracts import Intent
from agent.control.smooth_motor import SmoothLookState, smooth_turn_step_deg
from agent.runtime.leaves import _key, _send_look, look_units
from agent.runtime.mission_goal import turn_allowed

AXIS_ON = 0.35
AXIS_OFF = 0.18
MIN_DWELL_MS = 180.0
DEFAULT_LEASE_MS = 300
RESTRICTED_KEYS = frozenset(('s', 'r'))


def _finite(v: Any) -> bool:
    return isinstance(v, Real) and not isinstance(v, bool) and math.isfinite(v)


def _gameplay_ok(ctx) -> bool:
    snap = getattr(ctx, 'snap', None)
    if not isinstance(snap, Mapping):
        return False
    obs = snap.get('obs')
    if obs is None:
        return False
    bb = getattr(ctx, 'bb', None)
    if (bb is not None and bb.get('forbidden')) or snap.get('forbidden'):
        return False
    if getattr(snap.get('belief'), 'state_class', None) != 'gameplay':
        return False
    if bb is not None and getattr(bb.get('belief'), 'state_class', None) != 'gameplay':
        return False
    card = ctx.services.get('card') if hasattr(ctx, 'services') else None
    sc = getattr(card, 'state_class', None)
    observed = sc(obs.state) if callable(sc) else obs.state
    return observed == 'gameplay'


class MoveChannel:
    """Debounced continuous 2D body-frame movement helper owning auxiliary directional holds."""

    def __init__(self, *, tag: str = 'chan_move', min_dwell_ms: float = MIN_DWELL_MS) -> None:
        self._tag = tag
        self._min_dwell_ms = float(min_dwell_ms)
        self._held: dict[str, tuple[str, int]] = {}   # slot ('fwd'|'side') -> (key, since_ns)

    def _desired_key(self, ctx, val: float, pos_name: str, neg_name: str, cur_key: Optional[str]) -> Optional[str]:
        pos_k = _key(ctx, pos_name)
        neg_k = _key(ctx, neg_name)
        if not _finite(val):
            return None
        v = float(val)
        if cur_key is not None:
            if cur_key == pos_k and v >= AXIS_OFF:
                return pos_k
            if cur_key == neg_k and v <= -AXIS_OFF:
                return neg_k
        if v >= AXIS_ON:
            return pos_k
        if v <= -AXIS_ON:
            return neg_k
        return None

    def apply_fwd(
        self,
        ctx,
        fwd: float,
        *,
        lease_ms: int = DEFAULT_LEASE_MS,
        force_change: bool = False,
        allow_back: bool = True,
    ) -> bool:
        """Apply only the forward/back component alongside a caller-owned lateral strafe key."""
        f_val = float(fwd) if (_finite(fwd) and (allow_back or float(fwd) >= 0.0)) else 0.0
        return self._apply_slot(
            ctx, 'fwd', f_val, 'forward', 'back',
            lease_ms=lease_ms, force_change=force_change, forbid_neg=not allow_back,
        )

    def apply_side(self, ctx, side: float, *, lease_ms: int = DEFAULT_LEASE_MS, force_change: bool = False) -> bool:
        """Apply only the lateral strafe component (``-1`` left .. ``+1`` right) alongside a caller-owned forward key."""
        return self._apply_slot(ctx, 'side', side, 'right', 'left', lease_ms=lease_ms, force_change=force_change)

    def apply_vector(
        self,
        ctx,
        fwd: float,
        side: float,
        *,
        lease_ms: int = DEFAULT_LEASE_MS,
        force_change: bool = False,
        allow_back: bool = True,
    ) -> bool:
        """Apply both forward/back and left/right body axes concurrently with Schmitt dwell smoothing."""
        f_val = float(fwd) if (_finite(fwd) and (allow_back or float(fwd) >= 0.0)) else 0.0
        ok_f = self._apply_slot(
            ctx, 'fwd', f_val, 'forward', 'back',
            lease_ms=lease_ms, force_change=force_change, forbid_neg=not allow_back,
        )
        ok_s = self._apply_slot(ctx, 'side', side, 'right', 'left', lease_ms=lease_ms, force_change=force_change)
        return ok_f and ok_s

    def _apply_slot(
        self,
        ctx,
        slot: str,
        val: float,
        pos_name: str,
        neg_name: str,
        *,
        lease_ms: int,
        force_change: bool,
        forbid_neg: bool = False,
    ) -> bool:
        now = int(ctx.now_ns)
        cur = self._held.get(slot)
        cur_key, since_ns = cur if cur is not None else (None, now)
        neg_k = _key(ctx, neg_name)
        want = self._desired_key(ctx, val, pos_name, neg_name, cur_key)
        if forbid_neg and want == neg_k:
            want = None
        if want != cur_key and cur_key is not None and not force_change and not (forbid_neg and cur_key == neg_k):
            age_ms = (now - since_ns) / 1e6
            if 0.0 <= age_ms < self._min_dwell_ms:
                want = cur_key
        if want is not None and want.lower() in RESTRICTED_KEYS and not _gameplay_ok(ctx):
            want = None
        if cur_key is not None and cur_key != want:
            if cur_key.lower() not in RESTRICTED_KEYS or _gameplay_ok(ctx):
                ctx.actuator.send(Intent('release', key=cur_key, tag=self._tag))
            self._held.pop(slot, None)
        if want is None:
            return True
        if not ctx.actuator.send(Intent('hold', key=want, ms=max(1, int(lease_ms)), tag=self._tag)):
            if cur_key == want and (cur_key.lower() not in RESTRICTED_KEYS or _gameplay_ok(ctx)):
                if ctx.actuator.send(Intent('release', key=cur_key, tag=self._tag)):
                    self._held.pop(slot, None)
            return False
        if cur_key != want:
            self._held[slot] = (want, now)
        return True

    def release_all(self, ctx) -> None:
        if not self._held:
            return
        gp = _gameplay_ok(ctx)
        for key, _ in list(self._held.values()):
            if key.lower() not in RESTRICTED_KEYS or gp:
                ctx.actuator.send(Intent('release', key=key, tag=self._tag))
        self._held.clear()

    def held_keys(self) -> tuple[str, ...]:
        return tuple(k for k, _ in self._held.values())


class LookChannel:
    """Bounded-acceleration horizontal camera smoother that yields gracefully to external look writers."""

    def __init__(self) -> None:
        self._states: dict[str, SmoothLookState] = {}
        self._last_dx_total: Optional[int] = None

    def _sync_external(self, actuator: Any) -> None:
        total = getattr(actuator, 'look_dx_total', None)
        if isinstance(total, int) and not isinstance(total, bool):
            if self._last_dx_total is not None and total != self._last_dx_total:
                for st in self._states.values():
                    st.reset()
            self._last_dx_total = total

    def step_deg(
        self,
        channel: str,
        err_deg: float,
        now_ns: int,
        actuator: Any = None,
        *,
        max_vel_deg: float = 24.0,
        max_accel_deg: float = 14.0,
        gain: float = 0.56,
        deadband_deg: float = 4.0,
        stop_zone_deg: float = 24.0,
    ) -> float:
        """Compute one smooth horizontal turn step (deg) without issuing an intent."""
        if actuator is not None:
            self._sync_external(actuator)
        st = self._states.setdefault(channel, SmoothLookState())
        return smooth_turn_step_deg(
            err_deg,
            st,
            now_ns=now_ns,
            max_vel_deg=max_vel_deg,
            max_accel_deg=max_accel_deg,
            gain=gain,
            deadband_deg=deadband_deg,
            stop_zone_deg=stop_zone_deg,
        )

    def note_sent(self, actuator: Any) -> None:
        total = getattr(actuator, 'look_dx_total', None)
        if isinstance(total, int) and not isinstance(total, bool):
            self._last_dx_total = total

    def send_track(
        self,
        ctx,
        channel: str,
        err_deg: float,
        *,
        max_vel_deg: float = 26.0,
        max_accel_deg: float = 18.0,
        gain: float = 0.68,
        deadband_deg: float = 6.0,
        stop_zone_deg: float = 24.0,
    ) -> bool:
        """Profile and emit a horizontal aim-only move respecting ``turn_allowed``."""
        step = self.step_deg(
            channel,
            err_deg,
            int(ctx.now_ns),
            ctx.actuator,
            max_vel_deg=max_vel_deg,
            max_accel_deg=max_accel_deg,
            gain=gain,
            deadband_deg=deadband_deg,
            stop_zone_deg=stop_zone_deg,
        )
        if abs(step) < 0.25 or not turn_allowed(ctx, step):
            return False
        units = look_units(ctx.services.get('card'), step)
        if units == 0 or not _send_look(ctx, units):
            return False
        self.note_sent(ctx.actuator)
        return True

    def reset(self, channel: Optional[str] = None) -> None:
        if channel is None:
            self._states.clear()
            self._last_dx_total = None
        elif channel in self._states:
            self._states[channel].reset()


class ChannelController:
    """Bundled decoupled locomotion & camera smoothing service shared across subgoal leaves."""

    def __init__(self) -> None:
        self.nav_move = MoveChannel(tag='chan_nav')
        self.combat_move = MoveChannel(tag='chan_combat')
        self.look = LookChannel()

    def release_all(self, ctx) -> None:
        self.nav_move.release_all(ctx)
        self.combat_move.release_all(ctx)
        self.look.reset()
