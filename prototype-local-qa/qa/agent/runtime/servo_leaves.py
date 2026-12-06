"""Game-agnostic BT integration for ThreatServoCore / AsyncServoLoop.

Single ownership design:
  - Condition: servo_active(ctx) -> bool
  - Persistent Action: RunThreatServo (owns aim + movement + fire exclusively while active)
  - Registration: register_servo_leaves(registry)
  - Branch builder: servo_branch(card) -> Optional[dict] (single guarded Timeout node)

Reads ONLY generic blackboard/observation contracts:
  - card control.servo section + standard card.control(...) key bindings
  - bb['targets'] (DetectorPerception schema)
  - obs.signals ('combat', 'reticle_state', 'ally_boxes', 'hit_direction_deg',
    'hostile_gate', 'hp', 'alive', 'weapon_drawn', 'weapon_ready', 'ammo', 'ammo_empty',
    'ammo_reloading', 'in_vehicle')
  - bb['view'] via agent.perception.depth.depth_cues (side openness & front_blocked)

Contains ZERO game-specific or mission_* imports.
"""
from __future__ import annotations

import math
import os
import threading
from collections.abc import Mapping
from typing import Any, Optional

from agent.bt.registry import Registry
from agent.contracts import Clock, Status, default_clock, resolve
from agent.control.servo import (
    AsyncServoLoop,
    ServoCommand,
    ServoConfig,
    ServoObservation,
    TargetBox,
    ThreatServoCore,
)
from agent.perception.depth import depth_cues
from agent.runtime.leaves import DEFAULT_LOOK, _key
from agent.runtime.trees import act, cond, guard, timeout

SUCCESS, FAILURE, RUNNING = Status.SUCCESS, Status.FAILURE, Status.RUNNING

BB_KEY = 'servo'
ENV_ENABLE = 'QA_SERVO'
SERVO_TIMEOUT_MS = 60_000
TARGET_MAX_AGE_MS = 500.0
_NS_PER_MS = 1_000_000.0
_FRIENDLY_RETICLES = frozenset({'cyan', 'ally', 'friendly'})


def _is_finite_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


# ---------------------------------------------------------------- Card Config

def servo_clause(card) -> Optional[dict[str, Any]]:
    """Return a copy of the card's control.servo section, or None if absent."""
    if card is None:
        return None
    fn = getattr(card, 'servo', None)
    spec = fn() if callable(fn) else None
    if not isinstance(spec, Mapping) or not spec:
        data = getattr(card, 'data', None)
        ctrl = data.get('control') if isinstance(data, Mapping) else None
        spec = ctrl.get('servo') if isinstance(ctrl, Mapping) else None
    if not isinstance(spec, Mapping) or not spec:
        return None
    out = dict(spec)
    if os.environ.get(ENV_ENABLE) == '1' and not ServoConfig.check(out):
        out['enabled'] = True
    return out


def _enabled_servo(card) -> Optional[dict[str, Any]]:
    """Return validated control.servo dict if enabled is True and valid, else None."""
    spec = servo_clause(card)
    if spec is None or spec.get('enabled') is not True:
        return None
    if ServoConfig.check(spec):
        return None
    return spec


def _units_per_degree(card) -> float:
    look = (card.control('look') if card is not None else None) or {}
    v = look.get('units_per_degree')
    return float(v) if _is_finite_num(v) and float(v) > 0.0 else DEFAULT_LOOK / 45.0


def _build_key_map(ctx, spec: Mapping[str, Any]) -> dict[str, str]:
    key_map: dict[str, str] = {}
    for logical in ('forward', 'back', 'left', 'right', 'sprint', 'fire'):
        phys = _key(ctx, logical)
        if phys:
            key_map[logical] = phys
    if isinstance(spec.get('fire_key'), str) and spec['fire_key']:
        key_map['fire'] = spec['fire_key']
    elif 'fire' not in key_map:
        key_map['fire'] = 'mouse_left'
    return key_map


# ---------------------------------------------------------------- Sensor Parsing

def _obs_signals(snap: Mapping[str, Any]) -> Mapping[str, Any]:
    obs = snap.get('obs')
    sig = getattr(obs, 'signals', None)
    return sig if isinstance(sig, Mapping) else {}


def _parse_rect(v: Any) -> Optional[tuple[float, float, float, float]]:
    if not isinstance(v, (list, tuple)) or len(v) != 4:
        return None
    if not all(_is_finite_num(x) for x in v):
        return None
    x0, y0, x1, y1 = (float(x) for x in v)
    return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None


def _parse_targets(snap: Mapping[str, Any], signals: Mapping[str, Any], now_ns: int) -> tuple[TargetBox, ...]:
    """Read generic bb['targets'] (or obs.signals['targets']) and obs.signals['ally_boxes']."""
    boxes: list[TargetBox] = []

    raw_targets = snap.get('targets')
    if not isinstance(raw_targets, Mapping):
        raw_targets = signals.get('targets')

    if isinstance(raw_targets, Mapping):
        t_ns = raw_targets.get('t_ns')
        fresh = True
        if _is_finite_num(t_ns):
            age_ms = (now_ns - float(t_ns)) / _NS_PER_MS
            fresh = age_ms <= TARGET_MAX_AGE_MS
        items = raw_targets.get('items') if fresh else None
        if isinstance(items, (list, tuple)):
            for item in items:
                if not isinstance(item, Mapping):
                    continue
                rect = _parse_rect(item.get('box'))
                yaw = item.get('yaw_deg')
                pitch = item.get('pitch_deg')
                if rect is None or not _is_finite_num(yaw) or not _is_finite_num(pitch):
                    continue
                score = float(item['score']) if _is_finite_num(item.get('score')) else 0.0
                label = str(item.get('label', 'target'))
                is_ally = bool(item.get('ally', False)) or label.lower() in ('ally', 'friendly')
                links = item.get('link')
                link_set = set(links) if isinstance(links, (list, tuple, set, frozenset)) else set()
                is_hostile = (not is_ally) and (
                    bool(item.get('hostile', False))
                    or 'marker' in link_set
                    or 'reticle' in link_set
                )
                boxes.append(TargetBox(
                    x0=rect[0], y0=rect[1], x1=rect[2], y1=rect[3],
                    yaw_deg=float(yaw), pitch_deg=float(pitch),
                    score=score, hostile=is_hostile, ally=is_ally, label=label,
                ))

    ally_boxes = signals.get('ally_boxes')
    if isinstance(ally_boxes, (list, tuple)):
        for entry in ally_boxes:
            if isinstance(entry, Mapping):
                rect = _parse_rect(entry.get('box'))
                yaw = float(entry['yaw_deg']) if _is_finite_num(entry.get('yaw_deg')) else 0.0
                pitch = float(entry['pitch_deg']) if _is_finite_num(entry.get('pitch_deg')) else 0.0
            else:
                rect = _parse_rect(entry)
                yaw, pitch = 0.0, 0.0
            if rect is not None:
                boxes.append(TargetBox(
                    x0=rect[0], y0=rect[1], x1=rect[2], y1=rect[3],
                    yaw_deg=yaw, pitch_deg=pitch,
                    score=1.0, hostile=False, ally=True, label='ally',
                ))

    return tuple(boxes)


def _derive_hostile_gate(signals: Mapping[str, Any], targets: tuple[TargetBox, ...]) -> bool:
    """Game-agnostic hostile confirmation gate. Defaults to False (fail-safe)."""
    reticle = signals.get('reticle_state')
    if isinstance(reticle, str) and reticle.lower() in _FRIENDLY_RETICLES:
        return False
    explicit = signals.get('hostile_gate')
    if isinstance(explicit, bool):
        return explicit
    if reticle == 'red':
        return True
    if signals.get('combat') is True and any(t.hostile and not t.ally for t in targets):
        return True
    return False


def _derive_safe_to_fire(snap: Mapping[str, Any], signals: Mapping[str, Any]) -> bool:
    if resolve(snap, 'belief.state_class') != 'gameplay':
        return False
    if snap.get('forbidden'):
        return False
    age_ms = snap.get('frame_age_ms')
    if _is_finite_num(age_ms) and float(age_ms) > 200.0:
        return False
    if signals.get('alive') is False or signals.get('hp') == 0:
        return False
    if signals.get('weapon_drawn') is False or signals.get('weapon_ready') is False:
        return False
    if signals.get('ammo_empty') is True or signals.get('ammo_reloading') is True:
        return False
    ammo = signals.get('ammo')
    if _is_finite_num(ammo) and float(ammo) <= 0.0:
        return False
    if signals.get('in_vehicle') is True:
        return False
    return True


def build_observation(snap: Mapping[str, Any], now_ns: int) -> ServoObservation:
    """Build a game-agnostic ServoObservation from a blackboard snapshot."""
    signals = _obs_signals(snap)
    targets = _parse_targets(snap, signals, now_ns)
    hostile_gate = _derive_hostile_gate(signals, targets)
    safe_to_fire = _derive_safe_to_fire(snap, signals)

    cues = depth_cues(snap, now_ns)
    side_open = (cues.get('side_open_left'), cues.get('side_open_right'))
    front_blocked = bool(cues.get('front_blocked'))
    blocked = bool(snap.get('blocked'))

    hit = signals.get('hit_direction_deg')
    damage_bearing = float(hit) if _is_finite_num(hit) else None

    return ServoObservation(
        now_ns=now_ns,
        targets=targets,
        hostile_gate=hostile_gate,
        side_open=side_open,
        front_blocked=front_blocked,
        blocked=blocked,
        damage_bearing_deg=damage_bearing,
        safe_to_fire=safe_to_fire,
    )


# ---------------------------------------------------------------- BT Condition

def servo_active(ctx) -> bool:
    """True when card enables control.servo, state is gameplay, and threat/combat/evade trigger is active."""
    card = ctx.services.get('card')
    spec = _enabled_servo(card)
    if spec is None:
        return False
    if resolve(ctx.snap, 'belief.state_class') != 'gameplay':
        return False
    if ctx.bb.get('forbidden') or ctx.snap.get('forbidden'):
        return False

    signals = _obs_signals(ctx.snap)
    if signals.get('alive') is False or signals.get('hp') == 0:
        return False
    if signals.get('in_vehicle') is True:
        return False

    if (signals.get('combat') is True
            or signals.get('reticle_state') == 'red'
            or signals.get('hostile_gate') is True
            or signals.get('threat_active') is True
            or _is_finite_num(signals.get('hit_direction_deg'))):
        return True

    targets = _parse_targets(ctx.snap, signals, ctx.now_ns)
    if spec.get('policy') == 'evade':
        return any(not t.ally for t in targets)
    return any(t.hostile and not t.ally for t in targets)


# ---------------------------------------------------------------- BT Action

class RunThreatServo:
    """Persistent BT action owning AsyncServoLoop while threat servo is active.

    Supports:
      - Default async mode: runs AsyncServoLoop on a background thread at config.hz.
      - Inline mode (inline=True or card spec inline=True): steps synchronously via
        loop.run_once() on every BT tick for deterministic unit tests.

    On halt() or exit, unconditionally stops the loop, releases all held fire and
    movement keys, and emits 'servo_end' stats.
    """

    def __init__(self, inline: bool = False) -> None:
        self._inline_arg = bool(inline)
        self._inline = bool(inline)
        self._lock = threading.Lock()
        self._ctx: Any = None
        self._loop: Optional[AsyncServoLoop] = None
        self._core: Optional[ThreatServoCore] = None
        self._config: Optional[ServoConfig] = None
        self._t0_ns: int = 0
        self._active: bool = False

    @property
    def loop(self) -> Optional[AsyncServoLoop]:
        return self._loop

    def start(self, ctx) -> None:
        # Clean up any prior loop before re-initializing.
        if self._loop is not None:
            self._loop.stop(release_global=False)
            self._loop = None
            self._active = False

        card = ctx.services.get('card')
        spec = _enabled_servo(card)
        if spec is None:
            self._active = False
            return

        config = ServoConfig.from_spec(spec)
        core = ThreatServoCore(config)
        key_map = _build_key_map(ctx, spec)
        upd = _units_per_degree(card)
        clock: Clock = ctx.services.get('servo_clock', default_clock)

        self._inline = self._inline_arg or bool(spec.get('inline', False))
        self._config = config
        self._core = core
        self._t0_ns = ctx.now_ns
        self._started_thread = False
        # Track detector frame timestamp + look_dx_total to compensate yaw between 10 Hz frames (prevents 30-60 Hz double integration).
        frame_state: dict[str, Any] = {'t_ns': None, 'base_dx': 0, 'sent_pitch': 0.0}
        with self._lock:
            self._ctx = ctx

        def _on_cmd(cmd: ServoCommand) -> None:
            frame_state['sent_pitch'] += cmd.dpitch_deg

        def read_obs() -> Optional[ServoObservation]:
            with self._lock:
                cur_ctx = self._ctx
            if cur_ctx is None:
                return None
            if self._inline:
                snap = cur_ctx.snap
                now_ns = cur_ctx.now_ns
            else:
                snap = cur_ctx.bb.snapshot()
                now_ns = clock()
            # Safety guard: immediately idle/release if forbidden, non-gameplay, or blind (>200 ms stale).
            if resolve(snap, 'belief.state_class') != 'gameplay' or snap.get('forbidden'):
                return None
            age_ms = snap.get('frame_age_ms')
            if _is_finite_num(age_ms) and float(age_ms) > 200.0:
                return None
            obs = build_observation(snap, now_ns)
            raw_targets = snap.get('targets')
            t_ns = raw_targets.get('t_ns') if isinstance(raw_targets, Mapping) else None
            cur_dx = getattr(cur_ctx.actuator, 'look_dx_total', None)
            if isinstance(cur_dx, int) and not isinstance(cur_dx, bool) and t_ns is not None:
                if t_ns != frame_state['t_ns']:
                    frame_state['t_ns'] = t_ns
                    frame_state['base_dx'] = cur_dx
                    frame_state['sent_pitch'] = 0.0
                else:
                    # Compensate stale detector frame for yaw/pitch already turned since frame capture.
                    turned_yaw = (cur_dx - frame_state['base_dx']) / upd
                    turned_pitch = frame_state['sent_pitch']
                    if turned_yaw != 0.0 or turned_pitch != 0.0:
                        adj = tuple(
                            TargetBox(
                                x0=b.x0, y0=b.y0, x1=b.x1, y1=b.y1,
                                yaw_deg=b.yaw_deg - turned_yaw,
                                pitch_deg=b.pitch_deg - turned_pitch,
                                score=b.score, hostile=b.hostile, ally=b.ally, label=b.label,
                            )
                            for b in obs.targets
                        )
                        obs = ServoObservation(
                            now_ns=obs.now_ns, targets=adj, hostile_gate=obs.hostile_gate,
                            side_open=obs.side_open, front_blocked=obs.front_blocked,
                            blocked=obs.blocked, damage_bearing_deg=obs.damage_bearing_deg,
                            safe_to_fire=obs.safe_to_fire,
                        )
            return obs

        self._loop = AsyncServoLoop(
            core=core,
            obs_fn=read_obs,
            actuator=ctx.actuator,
            units_per_degree=upd,
            key_map=key_map,
            clock=clock,
            on_command=_on_cmd,
        )
        self._active = True

        ctx.bb.set(BB_KEY, {
            'running': True,
            'policy': config.policy,
            'hz': config.hz,
            'mode': 'idle',
            'steps': 0,
            'fire_holds': 0,
        })
        ctx.emit('bt', 'servo_start', {'policy': config.policy, 'hz': config.hz})

    def tick(self, ctx) -> Status:
        with self._lock:
            self._ctx = ctx

        if not self._active or self._loop is None or self._core is None or self._config is None:
            return FAILURE

        try:
            if ctx.actuator.stopped():
                self._finish(ctx, 'stopped')
                return FAILURE

            if not servo_active(ctx):
                self._finish(ctx, 'inactive')
                return SUCCESS

            if not self._inline and not self._started_thread:
                self._loop.start()
                self._started_thread = True

            cmd: Optional[ServoCommand] = None
            if self._inline:
                cmd = self._loop.run_once()
            else:
                cmd = self._loop.last_command

            stats = self._loop.stats()
            ctx.bb.set(BB_KEY, {
                'running': True,
                'policy': self._config.policy,
                'hz': self._config.hz,
                'mode': cmd.mode if cmd is not None else 'idle',
                'steps': stats['steps'],
                'fire_holds': stats['fire_holds'],
                'suppressed': stats['suppressed'],
            })
            return RUNNING
        except Exception:
            self._finish(ctx, 'error')
            raise

    def halt(self, ctx) -> None:
        self._finish(ctx, 'halted')

    def _finish(self, ctx, reason: str) -> None:
        if not self._active:
            return
        self._active = False
        self._started_thread = False

        loop = self._loop
        release_global = reason in ('stopped', 'error')
        if loop is not None:
            loop.stop(release_global=release_global)

        stats = loop.stats() if loop is not None else {'steps': 0, 'fire_holds': 0, 'suppressed': {}}
        policy = self._config.policy if self._config is not None else 'fight'
        elapsed_ms = round(max(0.0, (ctx.now_ns - self._t0_ns) / _NS_PER_MS), 1)

        ctx.bb.set(BB_KEY, {
            'running': False,
            'policy': policy,
            'reason': reason,
            'steps': stats['steps'],
            'fire_holds': stats['fire_holds'],
            'suppressed': stats['suppressed'],
        })
        ctx.emit('bt', 'servo_end', {
            'policy': policy,
            'reason': reason,
            'ms': elapsed_ms,
            'steps': stats['steps'],
            'fire_holds': stats['fire_holds'],
            'suppressed': stats['suppressed'],
        })

        with self._lock:
            self._ctx = None


# ---------------------------------------------------------------- Registration & Branch

def register_servo_leaves(registry: Registry) -> None:
    """Register servo_active condition and run_threat_servo persistent action."""
    registry.register_condition('servo_active', servo_active)
    registry.register_action('run_threat_servo', RunThreatServo)


def servo_branch(card) -> Optional[dict[str, Any]]:
    """Return a single guarded Timeout BT branch if control.servo is enabled on card, else None."""
    if _enabled_servo(card) is None:
        return None
    return guard('threat_servo', cond('servo_active'), timeout(SERVO_TIMEOUT_MS, act('run_threat_servo')))
