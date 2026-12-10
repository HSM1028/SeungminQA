"""Safe Aim-Down-Sights (ADS / ``mouse_right``) hold & watchdog guard for mid/far combat (v5.5).

Matches ``agent/spikes/input_watchdog.py`` strictly:
  - ``mouse_right`` may ONLY be pressed while ``combat=True`` inside ``gameplay`` / ``holocall``.
  - ``mouse_right`` MUST be released within 500 ms of leaving combat gameplay; ``ads_guard`` runs
    at the very front of ``task_mission`` (right after ``fire_hold_guard``) and releases on the
    **first tick** (~100 ms) that combat drops, belief changes, target disappears, or weapon switches.
  - Opt-in via ``mission.combat.ads`` dict so cards/tests without it remain 100% unchanged.

100% game-agnostic (C5 clean).
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Optional

from agent.contracts import Intent, Status

FAILURE = Status.FAILURE
BB_KEY = 'combat_ads'
ADS_KEY = 'mouse_right'
DEFAULT_LEASE_MS = 260
MIN_LEASE_MS = 100
MAX_LEASE_MS = 280
VIEW_MAX_AGE_MS = 1000.0
DEFAULT_MIN_DIST_M = 6.0
DEFAULT_RELEASE_DIST_M = 4.2
DEFAULT_ALIGN_DEG = 18.0
DEFAULT_LOST_RELEASE_MS = 550.0
REENGAGE_CLOSE_GAP_MS = 600.0
REENGAGE_CYAN_GAP_MS = 750.0
CYAN_RELEASE_DEBOUNCE_MS = 220.0
DEFAULT_TURN_SCALE = 0.65
DEFAULT_PITCH_SCALE = 0.70
NON_RANGED_CLASSES = frozenset({'melee', 'unarmed', 'blade', 'blunt', 'fists', 'knife', 'none'})


def _finite(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def _pos(d: Mapping[str, Any], key: str, default: float) -> float:
    v = d.get(key)
    return float(v) if _finite(v) and float(v) > 0.0 else default


def ads_clause(section: Any) -> Optional[dict[str, Any]]:
    """Parse opt-in ``mission.combat.ads`` clause. Returns ``None`` when absent or disabled."""
    if not isinstance(section, Mapping):
        return None
    raw = section.get('ads')
    if not isinstance(raw, Mapping) or raw.get('enabled') is False:
        return None
    key = raw.get('key', ADS_KEY)
    if key != ADS_KEY:
        return None
    min_d = _pos(raw, 'min_dist_m', DEFAULT_MIN_DIST_M)
    rel_d = min(min_d * 0.9, _pos(raw, 'release_dist_m', DEFAULT_RELEASE_DIST_M))
    return {
        'key': ADS_KEY,
        'lease_ms': int(min(MAX_LEASE_MS, max(MIN_LEASE_MS, _pos(raw, 'lease_ms', DEFAULT_LEASE_MS)))),
        'min_dist_m': min_d,
        'release_dist_m': rel_d,
        'align_deg': _pos(raw, 'align_deg', DEFAULT_ALIGN_DEG),
        'lost_release_ms': _pos(raw, 'lost_release_ms', DEFAULT_LOST_RELEASE_MS),
        'turn_scale': max(0.25, min(1.0, _pos(raw, 'turn_scale', DEFAULT_TURN_SCALE))),
        'pitch_scale': max(0.25, min(1.0, _pos(raw, 'pitch_scale', DEFAULT_PITCH_SCALE))),
    }


def _spec(ctx) -> Optional[dict[str, Any]]:
    card = ctx.services.get('card') if isinstance(getattr(ctx, 'services', None), Mapping) else None
    if card is None or not callable(getattr(card, 'mission', None)):
        return None
    mission = card.mission()
    if not isinstance(mission, Mapping):
        return None
    return ads_clause(mission.get('combat'))


def _state(ctx) -> dict[str, Any]:
    bb = getattr(ctx, 'bb', None)
    cur = bb.get(BB_KEY) if bb is not None else None
    return dict(cur) if isinstance(cur, Mapping) else {}


def _belief_class(ctx) -> str:
    b = ctx.snap.get('belief') if isinstance(ctx.snap, Mapping) else None
    cls = getattr(b, 'state_class', None)
    return str(cls) if isinstance(cls, str) else 'unknown'


def _signals(ctx) -> Mapping[str, Any]:
    obs = ctx.snap.get('obs') if isinstance(ctx.snap, Mapping) else None
    sigs = getattr(obs, 'signals', None)
    return sigs if isinstance(sigs, Mapping) else {}


def _fighting(ctx) -> bool:
    if _belief_class(ctx) != 'gameplay':
        return False
    sigs = _signals(ctx)
    if sigs.get('combat') is not True:
        return False
    if sigs.get('in_vehicle') is True:
        return False
    bb = getattr(ctx, 'bb', None)
    if bb is not None and bb.get('hp_dead') is True:
        return False
    hp = sigs.get('hp')
    if _finite(hp) and float(hp) <= 0.0:
        return False
    return True


def _is_ranged(sigs: Mapping[str, Any]) -> bool:
    wc = sigs.get('weapon_class')
    if isinstance(wc, str) and wc.strip().lower() in NON_RANGED_CLASSES:
        return False
    return True


def _threat_dist(ctx) -> tuple[Optional[float], Optional[str]]:
    """Read top-level ``threat_dist_m`` / ``threat_dist_band`` written by DepthPerception."""
    snap = ctx.snap if isinstance(ctx.snap, Mapping) else {}
    bb = getattr(ctx, 'bb', None)
    view = snap.get('view') if isinstance(snap.get('view'), Mapping) else (bb.get('view') if bb is not None else None)
    if isinstance(view, Mapping) and _finite(view.get('t_ns')):
        age_ms = (ctx.now_ns - float(view['t_ns'])) / 1e6
        if age_ms > VIEW_MAX_AGE_MS or age_ms < -50.0:
            return None, None
    dm = snap.get('threat_dist_m')
    band = snap.get('threat_dist_band')
    if dm is None and bb is not None:
        dm = bb.get('threat_dist_m')
    if band is None and bb is not None:
        band = bb.get('threat_dist_band')
    return (float(dm) if _finite(dm) else None), (str(band) if isinstance(band, str) else None)


def ads_enabled(ctx) -> bool:
    return _spec(ctx) is not None


def ads_active(ctx) -> bool:
    return _state(ctx).get('held') is True


def ads_look_scale(ctx) -> tuple[float, float]:
    """Return ``(turn_scale, pitch_scale)`` when ADS is currently held, else ``(1.0, 1.0)``."""
    spec = _spec(ctx)
    if spec is None or not ads_active(ctx):
        return 1.0, 1.0
    return float(spec['turn_scale']), float(spec['pitch_scale'])


def ads_release(ctx, reason: str = 'done') -> bool:
    """Release ``mouse_right`` immediately if held, recording release event."""
    st = _state(ctx)
    if st.get('held') is not True:
        return False
    ctx.actuator.send(Intent('release', key=ADS_KEY, tag='ads'))
    held_ms = 0.0
    since = st.get('since_ns')
    if _finite(since):
        held_ms = max(0.0, (ctx.now_ns - float(since)) / 1e6)
    st.update(held=False, since_ns=None, cyan_since_ns=None, last_release_ns=ctx.now_ns, last_reason=reason)
    if getattr(ctx, 'bb', None) is not None:
        ctx.bb.set(BB_KEY, st)
    ctx.emit('bt', 'ads_end', {'reason': reason, 'ms': round(held_ms, 1)})
    return True


def _subgoal_mode(ctx) -> bool:
    svcs = getattr(ctx, 'services', None)
    return isinstance(svcs, Mapping) and svcs.get('subgoal_monitor') is not None


def _cyan_should_release(ctx, st: dict[str, Any]) -> bool:
    """In subgoal mode, bridge brief (<220 ms) 1-frame recoil cyan flickers while already holding ADS."""
    if not _subgoal_mode(ctx):
        return True
    since = st.get('cyan_since_ns')
    if not _finite(since) or ctx.now_ns < float(since):
        st['cyan_since_ns'] = ctx.now_ns
        if getattr(ctx, 'bb', None) is not None:
            ctx.bb.set(BB_KEY, st)
        return False
    return (ctx.now_ns - float(since)) / 1e6 >= CYAN_RELEASE_DEBOUNCE_MS


def ads_engage(ctx, *, yaw_deg: float, aligned_ok: bool = True) -> bool:
    """Begin or renew ``mouse_right`` ADS hold during a valid mid/far ranged target lock."""
    spec = _spec(ctx)
    if spec is None or not _fighting(ctx):
        ads_release(ctx, 'not_fighting')
        return False
    sigs = _signals(ctx)
    if not _is_ranged(sigs):
        ads_release(ctx, 'melee')
        return False
    if ctx.bb.get('ammo_empty') is True:
        ads_release(ctx, 'ammo_empty')
        return False
    rel_until = ctx.bb.get('ammo_reload_until_ns')
    if _finite(rel_until) and ctx.now_ns < float(rel_until):
        ads_release(ctx, 'reloading')
        return False
    st = _state(ctx)
    currently = st.get('held') is True
    if sigs.get('reticle_state') == 'cyan':
        if not currently:
            return False
        if _cyan_should_release(ctx, st):
            ads_release(ctx, 'cyan_cover')
            return False
    elif sigs.get('reticle_state') == 'red' and st.get('cyan_since_ns') is not None:
        st['cyan_since_ns'] = None
        if getattr(ctx, 'bb', None) is not None:
            ctx.bb.set(BB_KEY, st)
    from agent.runtime.mission_gate import trigger_block
    if trigger_block(ctx) is not None:
        ads_release(ctx, 'gate')
        return False
    from agent.runtime.mission_weapon import weapon_switch_settling
    if weapon_switch_settling(ctx):
        ads_release(ctx, 'weapon_switch')
        return False

    dm, band = _threat_dist(ctx)

    # Require verified fresh mid/far depth distance to prevent point-blank ADS or blind ADS when depth is absent
    if currently:
        if band == 'near' or (dm is not None and dm < spec['release_dist_m']):
            ads_release(ctx, 'too_close')
            return False
    else:
        if not aligned_ok or abs(float(yaw_deg)) > spec['align_deg']:
            return False
        # v5.9/v5.23: Avoid <100ms micro-ADS flashes when target hovers near min_dist_m or cover edge
        last_rel = st.get('last_release_ns')
        if _finite(last_rel):
            rel_ago = (ctx.now_ns - float(last_rel)) / 1e6
            if st.get('last_reason') == 'too_close' and 0.0 <= rel_ago < REENGAGE_CLOSE_GAP_MS:
                return False
            if st.get('last_reason') == 'cyan_cover' and 0.0 <= rel_ago < REENGAGE_CYAN_GAP_MS:
                return False
        if band == 'near':
            return False
        if dm is not None:
            if dm < spec['min_dist_m']:
                return False
        elif band not in ('mid', 'far'):
            return False

    ok = ctx.actuator.send(Intent('hold', key=ADS_KEY, ms=spec['lease_ms'], tag='ads'))
    if not ok:
        if currently:
            ads_release(ctx, 'refused')
        return False
    if not currently:
        st['since_ns'] = ctx.now_ns
        ctx.emit('bt', 'ads_start', {'yaw': round(float(yaw_deg), 1), 'dist_m': dm, 'band': band})
    st['held'] = True
    st['seen_ns'] = ctx.now_ns
    ctx.bb.set(BB_KEY, st)
    return True


def ads_guard(ctx) -> Status:
    """Every-tick watchdog leaf (ALWAYS returns FAILURE, never steals BT execution).

    Immediately releases ``mouse_right`` whenever combat ends, belief leaves gameplay,
    retreat/relocate/breakaway starts, weapon switches, target goes stale, or enemy closes in.
    """
    spec = _spec(ctx)
    st = _state(ctx)
    if st.get('held') is not True:
        return FAILURE
    if spec is None or not _fighting(ctx):
        ads_release(ctx, 'combat_off')
        return FAILURE
    sigs = _signals(ctx)
    if not _is_ranged(sigs):
        ads_release(ctx, 'melee')
        return FAILURE
    if ctx.bb.get('ammo_empty') is True:
        ads_release(ctx, 'ammo_empty')
        return FAILURE
    rel_until = ctx.bb.get('ammo_reload_until_ns')
    if _finite(rel_until) and ctx.now_ns < float(rel_until):
        ads_release(ctx, 'reloading')
        return FAILURE
    if sigs.get('reticle_state') == 'cyan':
        if _cyan_should_release(ctx, st):
            ads_release(ctx, 'cyan_cover')
            return FAILURE
    elif sigs.get('reticle_state') == 'red' and st.get('cyan_since_ns') is not None:
        st['cyan_since_ns'] = None
        if getattr(ctx, 'bb', None) is not None:
            ctx.bb.set(BB_KEY, st)
    from agent.runtime.mission_gate import trigger_block
    if trigger_block(ctx) is not None:
        ads_release(ctx, 'gate')
        return FAILURE
    # Release if retreat / relocate / breakaway is running
    for k in ('combat_retreat', 'combat_relocate', 'combat_breakaway'):
        sub = ctx.bb.get(k)
        if isinstance(sub, Mapping) and sub.get('running'):
            ads_release(ctx, k)
            return FAILURE
    from agent.runtime.mission_weapon import weapon_switch_settling
    if weapon_switch_settling(ctx):
        ads_release(ctx, 'weapon_switch')
        return FAILURE
    dm, band = _threat_dist(ctx)
    if band == 'near' or (dm is not None and dm < spec['release_dist_m']):
        ads_release(ctx, 'too_close')
        return FAILURE
    seen = st.get('seen_ns')
    if not _finite(seen) or (ctx.now_ns - float(seen)) / 1e6 > spec['lost_release_ms']:
        ads_release(ctx, 'target_lost')
        return FAILURE
    # Keep lease fresh while engaged target is still live
    if not ctx.actuator.send(Intent('hold', key=ADS_KEY, ms=spec['lease_ms'], tag='ads')):
        ads_release(ctx, 'lease_refused')
    return FAILURE
