"""Smooth human-like camera velocity profiling and exact-sum S-curve unit decomposition (v5.2).

Replaces choppy fixed-step snaps (e.g. 35 -> 35 -> 35 -> 0 deg) with bounded-acceleration
S-curve look transitions while preserving **exact integer sum invariance**:
``sum(plan_scurve_units(dx)) == dx`` so mouse odometry (``look_dx_total``) and combat pitch
restoration (``_pitch_units``) accumulate zero rounding drift.

100% deterministic, zero extra threads, 100% game-agnostic (C5 clean).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from agent.contracts import Intent


@dataclass
class SmoothLookState:
    """Per-action angular velocity memory for trapezoidal / S-curve turn profiling."""

    vel_deg: float = 0.0
    last_ns: int | None = None

    def reset(self) -> None:
        self.vel_deg = 0.0
        self.last_ns = None


def smooth_turn_step_deg(
    err_deg: float,
    state: SmoothLookState,
    *,
    now_ns: int | None = None,
    dt_ms: float = 100.0,
    max_vel_deg: float = 28.0,
    max_accel_deg: float = 15.0,
    gain: float = 0.62,
    deadband_deg: float = 1.2,
    stop_zone_deg: float = 26.0,
) -> float:
    """Compute one bounded-acceleration, smoothly damped camera turn step in degrees.

    - Ramps up gently from rest (``max_accel_deg`` per 100 ms tick) to avoid sudden neck snaps.
    - Applies cosine ease-out inside ``stop_zone_deg`` so the crosshair settles smoothly without overshoot.
    - Scales proportionally with ``dt_ms`` (clamped to ``[25, 250] ms``) for tick-rate stability.
    """
    err = float(err_deg)
    if not math.isfinite(err) or abs(err) < deadband_deg:
        state.vel_deg *= 0.35
        if abs(state.vel_deg) < 0.25:
            state.vel_deg = 0.0
        if now_ns is not None:
            state.last_ns = now_ns
        return 0.0

    if now_ns is not None and state.last_ns is not None:
        raw_dt = (now_ns - state.last_ns) / 1e6
        if raw_dt > 600.0:
            state.vel_deg = 0.0
        dt_ms = raw_dt
    if now_ns is not None:
        state.last_ns = now_ns

    # Keep velocity consistently in deg/100ms rate space, and hard-cap per-tick output at max_vel_deg
    # so jittery 400..600 ms gaps never emit >max_vel_deg single-tick jumps (P1-8a).
    scale = max(0.25, min(2.0, float(dt_ms) / 100.0))
    sign = 1.0 if err > 0.0 else -1.0
    mag = abs(err)

    if mag < stop_zone_deg:
        frac = mag / max(1e-3, stop_zone_deg)
        ease = 0.5 - 0.5 * math.cos(math.pi * frac)
        desired_rate_mag = min(mag / max(0.25, scale), max(mag * gain, max_vel_deg * ease))
    else:
        desired_rate_mag = min(max_vel_deg, mag * gain)

    desired_rate = sign * desired_rate_mag
    max_dv = max_accel_deg * scale
    prev_rate = state.vel_deg
    if prev_rate * desired_rate < 0.0:
        prev_rate = 0.0
    dv = max(-max_dv, min(max_dv, desired_rate - prev_rate))
    new_rate = max(-max_vel_deg, min(max_vel_deg, prev_rate + dv))
    step = new_rate * scale
    if abs(step) > mag:
        step = err
    step = max(-max_vel_deg, min(max_vel_deg, step))
    state.vel_deg = step / max(0.25, scale)
    return float(step)


def plan_scurve_units(total_units: int, *, max_chunk: int = 240, max_parts: int = 4) -> list[int]:
    """Split an integer mouse delta into smooth bell-weighted chunks whose sum equals ``total_units``.

    For small deltas (``|total_units| <= max_chunk``), returns ``[total_units]`` unchanged.
    """
    tot = int(total_units)
    if tot == 0:
        return []
    mc = max(16, int(max_chunk))
    if abs(tot) <= mc or max_parts <= 1:
        return [tot]
    parts = min(int(max_parts), max(2, int(math.ceil(abs(tot) / float(mc)))))
    # Sine-bell weights (gentle start/end, fuller mid-swing)
    weights = [math.sin(math.pi * (i + 0.5) / float(parts)) for i in range(parts)]
    wsum = sum(weights)
    sign = 1 if tot > 0 else -1
    abs_tot = abs(tot)
    raw = [int(math.floor(abs_tot * w / wsum)) for w in weights]
    rem = abs_tot - sum(raw)
    mid = parts // 2
    order = sorted(range(parts), key=lambda idx: (abs(idx - mid), idx))
    for k in range(rem):
        raw[order[k % parts]] += 1
    return [sign * v for v in raw if v > 0]


def send_smooth_look(
    actuator,
    dx: int,
    dy: int = 0,
    *,
    tag: str = 'look',
    max_chunk: int = 260,
    max_parts: int = 3,
) -> int:
    """Emit ``dx`` (and optional ``dy``) as exact-sum S-curve look intents.

    Returns total accepted horizontal ``dx`` units sent.
    """
    chunks = plan_scurve_units(dx, max_chunk=max_chunk, max_parts=max_parts)
    if not chunks:
        if dy != 0:
            actuator.send(Intent('move', dx=0, dy=int(dy), tag=tag))
        return 0
    dy_chunks = plan_scurve_units(dy, max_chunk=max(16, abs(int(dy)) // max(1, len(chunks)) + 1), max_parts=len(chunks)) if dy else []
    while len(dy_chunks) < len(chunks):
        dy_chunks.append(0)
    sent_dx = 0
    for cx, cy in zip(chunks, dy_chunks):
        if actuator.send(Intent('move', dx=int(cx), dy=int(cy), tag=tag)):
            sent_dx += int(cx)
    return sent_dx


def corner_slide_direction(
    left_open: float,
    right_open: float,
    *,
    min_asym: float = 0.24,
    min_open: float = 0.42,
) -> str | None:
    """Return ``'left'`` or ``'right'`` when one doorway edge is clearly more open than the other."""
    diff = float(right_open) - float(left_open)
    if diff >= min_asym and float(right_open) >= min_open:
        return 'right'
    if -diff >= min_asym and float(left_open) >= min_open:
        return 'left'
    return None
