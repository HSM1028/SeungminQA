"""Quantitative Naturalness & Gameplay Flow Scorecard (v5.7).

Scores a recorded session ``timeline.jsonl`` (0..100) against human-like first-person play
characteristics (calibrated to real human gameplay kinematics without game-specific strings):
  1. ``camera_smoothness`` (0..25): penalizes choppy >=30 deg single-step snaps & extreme jerk.
  2. ``move_turn_overlap`` (0..20): fraction of camera-turning ticks that keep moving (w/a/d).
  3. ``active_decision_flow`` (0..25): fraction of gameplay NOT frozen inside stationary
     ``turn_search`` or waiting on slow async VLM queries.
  4. ``combat_quality`` (0..15): low sky-aim ratio (``pitch>5``), ADS/burst usage, weapon discipline
     (neutral 12.0 when no combat occurred so peaceful nav runs are not penalized unfairly).
  5. ``interaction_precision`` (0..15): non-redundant valid ``[F]`` prompt presses (neutral 12.0
     when no prompt opportunities appeared).

100% pure stdlib + NumPy, C5 clean.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping

MOVE_KEYS = frozenset({'w', 'a', 's', 'd'})


def score_events(events: Iterable[Mapping[str, Any]], *, units_per_degree: float = 18.95) -> dict[str, Any]:
    """Compute naturalness sub-scores and raw telemetry ratios from timeline events."""
    upd = max(1.0, float(units_per_degree))
    evs = list(events)
    if not evs:
        return {'total': 0.0, 'breakdown': {}, 'raw': {'events': 0}}

    has_input_sent = any(e.get('kind') == 'input_sent' for e in evs)
    has_move_sent = any(
        e.get('kind') == 'input_sent' and float((e.get('data') or {}).get('dx') or 0.0) != 0.0
        for e in evs
    )
    has_rejected_pause = any(
        e.get('kind') == 'input_rejected'
        and str((e.get('data') or {}).get('reason') or '') in ('operator_pause', 'not_foreground')
        for e in evs
    )
    use_sent_moves = has_move_sent or has_rejected_pause
    phys_held: set[str] = set()
    held_until_ns: dict[str, int] = {}
    belief = 'unknown'

    def _moving_at(ts: int | None) -> bool:
        if has_input_sent:
            return bool(phys_held & MOVE_KEYS)
        if ts is None:
            return bool(held_until_ns.keys() & MOVE_KEYS)
        for mk in MOVE_KEYS:
            exp = held_until_ns.get(mk)
            if exp is not None and exp > ts:
                return True
        return False
    t0: int | None = None
    t_last: int | None = None
    gameplay_s = 0.0
    last_t: int | None = None
    turn_search_s = 0.0
    in_turn_search = False
    vlm_wait_s = 0.0
    slm_in_flight = 0
    slm_calls = 0
    paused_until_ns: int = 0
    paused_s = 0.0

    # Aggregate zero-delay sub-chunks within each 50 ms tick window so splitting a snap never games the score (P1-8b)
    dx_buckets: dict[int, tuple[float, bool]] = {}

    combat_events = 0
    shots = 0
    ads_starts = 0
    reloads = 0
    hold_max = 0
    hold_total = 0
    pitch_tot = 0
    pitch_gt5 = 0
    deaths = 0

    prompt_presses = 0
    prompt_locked_skips = 0
    quest_changes = 0
    affordance_plans = 0
    vlm_plans = 0

    for e in evs:
        t = e.get('t_ns')
        if isinstance(t, int):
            if t0 is None:
                t0 = t
            t_last = t
            if last_t is not None and t >= last_t:
                dt = min((t - last_t) / 1e9, 1.0)
                if belief in ('gameplay', 'holocall'):
                    if (has_input_sent or has_rejected_pause) and t <= paused_until_ns:
                        paused_s += dt
                    else:
                        gameplay_s += dt
                        if in_turn_search:
                            turn_search_s += dt
                        if slm_in_flight > 0 and not _moving_at(t):
                            vlm_wait_s += dt
            last_t = t

        k = e.get('kind') or ''
        d = e.get('data') or {}
        if k == 'belief_change':
            prev_b = belief
            if prev_b == 'unknown' and isinstance(d.get('from'), str):
                prev_b = d['from']
            belief = str(d.get('to') or d.get('state_class') or belief)
            if belief in ('death', 'dead', 'loading', 'main_menu'):
                # Only count actual in-session deaths (ignore leftover startup unknown->death before reload)
                if belief in ('death', 'dead') and prev_b in ('gameplay', 'holocall', 'dying'):
                    deaths += 1
                phys_held.clear()
                held_until_ns.clear()
        elif k == 'input_sent':
            skey = str(d.get('key') or '').lower()
            if skey:
                if d.get('down') is True:
                    paused_until_ns = 0
                    phys_held.add(skey)
                elif d.get('down') is False:
                    # v5.32 P1: key release bypasses pause gate in input_proc; never clear paused_until_ns on release
                    phys_held.discard(skey)
            else:
                # v5.31 M1: score delivered mouse moves instead of rejected operator_pause/not_foreground intents
                sdx = float(d.get('dx') or 0.0)
                sdy = float(d.get('dy') or 0.0)
                if sdx != 0.0 or sdy != 0.0 or d.get('x') is not None:
                    paused_until_ns = 0
                if sdx != 0.0 and belief in ('gameplay', 'holocall') and isinstance(t, int):
                    b_id = t // 50_000_000
                    prev_dx, prev_mv = dx_buckets.get(b_id, (0.0, False))
                    dx_buckets[b_id] = (prev_dx + sdx, prev_mv or _moving_at(t))
        elif k == 'input_rejected':
            r_why = str(d.get('reason') or '')
            if r_why in ('operator_pause', 'not_foreground') and isinstance(t, int):
                paused_until_ns = max(paused_until_ns, t + 1_000_000_000)
                phys_held.clear()
        elif k == 'input_released':
            for rkey in (d.get('keys') or ()):
                phys_held.discard(str(rkey).lower())
        elif k == 'intent':
            ik = d.get('kind')
            key = str(d.get('key') or '').lower()
            tag = str(d.get('tag') or '')
            if ik == 'hold' and key:
                raw_ms = d.get('ms')
                dur_ms = (float(raw_ms)
                          if isinstance(raw_ms, (int, float)) and not isinstance(raw_ms, bool) and raw_ms > 0
                          else 6000.0)
                dur_ms = min(dur_ms, 6000.0)
                if isinstance(t, int) and not isinstance(t, bool):
                    until = t + int(dur_ms * 1_000_000)
                    held_until_ns[key] = max(held_until_ns.get(key, 0), until)
                else:
                    held_until_ns[key] = 10**30
            elif ik == 'release' and key:
                held_until_ns.pop(key, None)
            elif ik == 'release_all':
                held_until_ns.clear()
            elif ik == 'move' and not use_sent_moves:
                dx = float(d.get('dx') or 0.0)
                if dx != 0.0 and belief in ('gameplay', 'holocall') and isinstance(t, int):
                    b_id = t // 50_000_000
                    prev_dx, prev_mv = dx_buckets.get(b_id, (0.0, False))
                    dx_buckets[b_id] = (prev_dx + dx, prev_mv or _moving_at(t))
            elif ik == 'tap' and key == 'f':
                prompt_presses += 1
            elif ik == 'tap' and tag == 'reload':
                reloads += 1
        elif k == 'subgoal_start':
            in_turn_search = (d.get('kind') == 'turn_search')
            src = str(d.get('source') or '')
            if src == 'affordance':
                affordance_plans += 1
            elif src.startswith('vlm'):
                vlm_plans += 1
        elif k == 'subgoal_end':
            in_turn_search = False
        elif k == 'slm_request':
            slm_in_flight += 1
            slm_calls += 1
        elif k in ('slm_response', 'slm_rejected', 'slm_timeout'):
            slm_in_flight = max(0, slm_in_flight - 1)
        elif k in ('combat_start', 'engage_start'):
            combat_events += 1
        elif k in ('fire_chevron', 'fire_reticle_red', 'fire_tap'):
            shots += 1
        elif k == 'fire_hold':
            hold_total += 1
            if d.get('reason') == 'max':
                hold_max += 1
        elif k == 'ads_start':
            ads_starts += 1
        elif k == 'prompt_locked_skip':
            prompt_locked_skips += 1
        elif k in ('objective_start', 'objective_change', 'quest_change', 'mission_phase'):
            quest_changes += 1
        elif k == 'observation':
            s = d.get('signals') or d
            if s.get('combat') is True:
                for pk in ('enemy_pitch', 'enemy_chevron_pitch'):
                    pv = s.get(pk)
                    if isinstance(pv, (int, float)) and math.isfinite(pv):
                        pitch_tot += 1
                        if float(pv) > 5.0:
                            pitch_gt5 += 1
                        break

    dx_steps_deg = [abs(v[0]) / upd for v in dx_buckets.values() if v[0] != 0.0]
    snap_ge30 = sum(1 for deg in dx_steps_deg if deg >= 30.0)
    turn_ticks = len(dx_steps_deg)
    turn_while_move = sum(1 for v in dx_buckets.values() if v[0] != 0.0 and v[1])

    gp = max(0.1, gameplay_s)
    snap_ratio = snap_ge30 / max(1, len(dx_steps_deg))
    overlap_ratio = turn_while_move / max(1, turn_ticks)
    stationary_scan_ratio = min(1.0, (turn_search_s + vlm_wait_s * 0.5) / gp)
    mean_deg = sum(dx_steps_deg) / max(1, len(dx_steps_deg)) if dx_steps_deg else 0.0

    s_cam = 25.0 * max(0.0, min(1.0, 1.0 - snap_ratio * 1.8))
    s_overlap = 20.0 * max(0.0, min(1.0, overlap_ratio / 0.65)) if turn_ticks >= 5 else 15.0
    s_flow = 25.0 * max(0.0, min(1.0, 1.0 - stationary_scan_ratio / 0.50))

    if combat_events > 0 or pitch_tot > 0 or hold_total > 0:
        sky_ratio = pitch_gt5 / max(1, pitch_tot)
        hold_ratio = hold_max / max(1, hold_total) if hold_total > 0 else 0.3
        ads_bonus = 2.0 if ads_starts > 0 else 0.0
        death_pen = min(6.0, deaths * 3.0)
        s_combat = max(0.0, min(15.0, 10.0 * (1.0 - min(1.0, sky_ratio * 4.0)) + 3.0 * hold_ratio + ads_bonus - death_pen))
    else:
        s_combat = 12.0

    if prompt_presses > 0 or prompt_locked_skips > 0:
        spam_pen = max(0.0, (prompt_presses - max(3, quest_changes * 4)) * 0.8)
        s_interact = max(0.0, min(15.0, 13.0 + min(2.0, prompt_locked_skips * 0.5) - spam_pen))
    else:
        s_interact = 12.0

    total = round(s_cam + s_overlap + s_flow + s_combat + s_interact, 1)
    return {
        'total': total,
        'breakdown': {
            'camera_smoothness': round(s_cam, 1),
            'move_turn_overlap': round(s_overlap, 1),
            'active_decision_flow': round(s_flow, 1),
            'combat_quality': round(s_combat, 1),
            'interaction_precision': round(s_interact, 1),
        },
        'raw': {
            'span_s': round(((t_last - t0) / 1e9), 1) if (t0 is not None and t_last is not None) else 0.0,
            'gameplay_s': round(gameplay_s, 1),
            'paused_s': round(paused_s, 1),
            'turn_ticks': turn_ticks,
            'mean_look_deg': round(mean_deg, 1),
            'snap_ge30_ratio': round(snap_ratio, 3),
            'move_turn_overlap_ratio': round(overlap_ratio, 3),
            'turn_search_s': round(turn_search_s, 1),
            'stationary_vlm_wait_s': round(vlm_wait_s, 1),
            'slm_calls': slm_calls,
            'affordance_plans': affordance_plans,
            'vlm_plans': vlm_plans,
            'ads_starts': ads_starts,
            'reloads': reloads,
            'pitch_gt5_ratio': round(pitch_gt5 / max(1, pitch_tot), 3) if pitch_tot else None,
            'deaths': deaths,
            'prompt_presses': prompt_presses,
            'prompt_locked_skips': prompt_locked_skips,
            'quest_changes': quest_changes,
        },
    }


def score_session_dir(session_dir: Path, *, units_per_degree: float = 18.95) -> dict[str, Any]:
    tl = Path(session_dir) / 'timeline.jsonl'
    if not tl.is_file():
        return {'total': 0.0, 'breakdown': {}, 'raw': {'error': 'missing timeline.jsonl'}}
    evs = []
    for line in tl.read_text(encoding='utf-8').splitlines():
        if line.strip():
            try:
                evs.append(json.loads(line))
            except ValueError:
                continue
    return score_events(evs, units_per_degree=units_per_degree)
