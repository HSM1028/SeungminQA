"""Offline Advantage-Weighted Regression (AWR) Trainer for CombatPolicyHead (v5.15).

Bins recorded AI combat timelines at 10 Hz with:
  - Physical key-state tracking via ``input_sent``/``input_released`` when present
    (avoiding ``TrackingActuator`` hold-renewal deduplication; falls back to
    lease-expiring ``intent`` tracking for synthetic timelines).
  - Strict pre-bin state encoding (``states[b]`` encoded at ``bt_start`` BEFORE
    consuming bin ``b`` events) to prevent same-bin target leakage.
  - Trailing ``combat_death`` attribution across post-combat ``dying``/``death`` gaps
    within the 3 s horizon so terminal deaths are not dropped.
  - Train/inference feature alignment with ``agent.py`` (1.0 s TTL on ``view`` depth
    cues, 1.5 s TTL on ``hit_direction_deg`` and ``threat_alert``/``threat_icon``,
    confirmed ``hp``/``hp_frac`` only, full reset on death/load/combat end).
  - Strict session-level holdout split (``train ∩ holdout == ∅``) and session-grouped
    inner 85/15 early stopping (zero holdout peeking).
  - Honest 1-step ``Q^beta`` SNIS off-policy metric naming plus non-overlapping
    30-bin window ESS to avoid 29/30 overlap autocorrelation inflation.

CLI usage:
  python -m agent.eval.train_combat_rl_v5 --game cyberpunk2077
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

from agent.perception.affordance_head import compute_auroc
from agent.perception.combat_policy_v5 import (
    ACTION_TO_IDX,
    ACTIONS,
    N_ACTIONS,
    STATE_DIM,
    CombatPolicyHead,
    encode_combat_state,
    make_combat_awr_module,
)
from agent.perception.vision_bus import default_models_dir

HOLDOUT_SUFFIXES = ('20261208-033307', '20261208-034813', '20261208-050549', '20261208-053804')
BIN_NS = 100_000_000          # 10 Hz
HORIZON_BINS = 30             # 3.0 s
GAMMA = 0.95
DANGER_HP_DROP = 25.0
VIEW_TTL_NS = 1_000_000_000   # matches perception.depth.CUE_MAX_AGE_MS = 1000 ms
DIR_TTL_NS = 1_500_000_000    # matches agent.py runtime sticky TTL


def _artifacts_root() -> Path:
    base = Path(__file__).resolve().parents[2]
    for cand in (base.parent / 'artifacts', *(p / 'prototype-local-qa' / 'artifacts' for p in base.parents)):
        if (cand / 'sessions').is_dir():
            return cand
    return base.parent / 'artifacts'


def _finite(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _is_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _pearson_r(y_true: np.ndarray, y_pred: np.ndarray) -> Optional[float]:
    if y_true.size < 3:
        return None
    yt = y_true - y_true.mean()
    yp = y_pred - y_pred.mean()
    denom = float(np.sqrt(np.sum(yt * yt) * np.sum(yp * yp)))
    if denom <= 1e-12:
        return None
    return float(np.sum(yt * yp) / denom)


def _eval_binary(y: np.ndarray, p: np.ndarray, thresh: float = 0.5) -> dict[str, Any]:
    y_b = y > 0.5
    pos = int(y_b.sum())
    neg = int((~y_b).sum())
    auc = compute_auroc(y.astype(np.float32), p.astype(np.float32)) if (pos > 0 and neg > 0) else None
    pr = p >= thresh
    tp = int((pr & y_b).sum())
    fp = int((pr & ~y_b).sum())
    fn = int((~pr & y_b).sum())
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2.0 * prec * rec / max(1e-9, prec + rec)
    return {
        'n': int(y.size),
        'pos': pos,
        'neg': neg,
        'auroc': round(float(auc), 4) if auc is not None else None,
        'prec': round(prec, 4),
        'rec': round(rec, 4),
        'f1': round(f1, 4),
    }


def extract_combat_transitions(tl_path: Path, *, max_hp_default: float = 200.0) -> Optional[dict[str, np.ndarray]]:
    """Extract causal 10 Hz combat ``(states, actions, returns, danger)`` arrays from one timeline."""
    try:
        raw_lines = tl_path.read_text(encoding='utf-8').splitlines()
    except OSError:
        return None
    evs = []
    for line in raw_lines:
        if not line.strip():
            continue
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if _is_int(e.get('t_ns')):
            evs.append(e)
    if len(evs) < 10:
        return None
    t0 = evs[0]['t_ns']
    t1 = evs[-1]['t_ns']
    n_bins = int((t1 - t0) // BIN_NS) + 1
    if n_bins < 8 or n_bins > 25_000:
        return None

    has_input_sent = any(e.get('kind') == 'input_sent' for e in evs)
    phys_held: set[str] = set()
    held_until_ns: dict[str, int] = {}
    belief = 'unknown'
    in_combat = False
    episode_id = 0
    ev_i = 0
    n_ev = len(evs)

    last_hp: Optional[float] = None
    last_hp_frac: Optional[float] = None
    last_hit_ns: Optional[int] = None
    hit_times_ns: deque[int] = deque()
    last_hit_dir: Optional[float] = None
    last_hit_dir_ns: Optional[int] = None
    last_enemy_seen = False
    last_enemy_chev = False
    last_enemy_cov = False
    last_enemy_yaw: Optional[float] = None
    last_ret: Optional[str] = None
    last_ti_deg: Optional[float] = None
    last_ti_dist: Optional[float] = None
    last_ti_ns: Optional[int] = None
    last_fb: Optional[bool] = None
    last_sl: Optional[float] = None
    last_sr: Optional[float] = None
    last_td_m: Optional[float] = None
    last_view_ns: Optional[int] = None
    last_fb_ns: Optional[int] = None
    last_shot_reward_bin = -10
    retreat_running = False

    def _clear_view() -> None:
        nonlocal last_fb, last_sl, last_sr, last_td_m, last_view_ns, last_fb_ns
        last_fb = last_sl = last_sr = last_td_m = last_view_ns = last_fb_ns = None

    def _clear_life() -> None:
        nonlocal last_hp, last_hp_frac, last_hit_ns, last_hit_dir, last_hit_dir_ns
        nonlocal last_ti_deg, last_ti_dist, last_ti_ns, retreat_running
        phys_held.clear()
        held_until_ns.clear()
        retreat_running = False
        last_hp = last_hp_frac = last_hit_ns = None
        last_hit_dir = last_hit_dir_ns = None
        last_ti_deg = last_ti_dist = last_ti_ns = None
        hit_times_ns.clear()
        _clear_view()

    states = np.zeros((n_bins, STATE_DIM), dtype=np.float32)
    actions = np.full(n_bins, -1, dtype=np.int64)
    rewards = np.zeros(n_bins, dtype=np.float32)
    hp_drops = np.zeros(n_bins, dtype=np.float32)
    deaths = np.zeros(n_bins, dtype=bool)
    ep_ids = np.full(n_bins, -1, dtype=np.int32)
    valid = np.zeros(n_bins, dtype=bool)

    for b in range(n_bins):
        bt_start = t0 + b * BIN_NS
        bt_end = bt_start + BIN_NS

        # P1-7: Encode pre-bin causal state strictly at bt_start BEFORE consuming bin b outcomes!
        while hit_times_ns and (bt_start - hit_times_ns[0]) > 5_000_000_000:
            hit_times_ns.popleft()
        pre_in_combat = (in_combat and belief == 'gameplay')
        pre_ep = episode_id
        if pre_in_combat:
            hit_age_s = max(0.0, (bt_start - last_hit_ns) / 1e9) if last_hit_ns is not None else None
            hd_fresh = last_hit_dir if (last_hit_dir_ns is not None and (bt_start - last_hit_dir_ns) <= DIR_TTL_NS) else None
            ti_fresh = last_ti_deg if (last_ti_ns is not None and (bt_start - last_ti_ns) <= DIR_TTL_NS) else None
            tid_fresh = last_ti_dist if ti_fresh is not None else None
            view_ok = last_view_ns is not None and (bt_start - last_view_ns) <= VIEW_TTL_NS
            fb_ok = last_fb_ns is not None and (bt_start - last_fb_ns) <= VIEW_TTL_NS
            states[b] = encode_combat_state(
                hp_frac=last_hp_frac,
                hit_age_s=hit_age_s,
                hit_count_5s=float(len(hit_times_ns)),
                hit_dir_deg=hd_fresh,
                enemy_seen=last_enemy_seen,
                enemy_chevron=last_enemy_chev,
                enemy_cover=last_enemy_cov,
                enemy_yaw_deg=last_enemy_yaw,
                reticle_state=last_ret,
                threat_icon_bearing_deg=ti_fresh,
                threat_icon_dist_px=tid_fresh,
                front_blocked=last_fb if fb_ok else None,
                side_open_left=last_sl if view_ok else None,
                side_open_right=last_sr if view_ok else None,
                threat_dist_m=last_td_m if view_ok else None,
            )

        abs_dx = 0.0
        bin_hit_turn = False
        bin_shot_good = False
        bin_shot_any = False
        bin_ret_gain = False
        bin_unblock = False
        bin_hp_drop = 0.0
        bin_death = False

        while ev_i < n_ev and evs[ev_i]['t_ns'] < bt_end:
            e = evs[ev_i]
            ev_i += 1
            k = e.get('kind') or ''
            d = e.get('data') or {}
            tns = e['t_ns']

            if k == 'belief_change':
                to_s = str(d.get('state_class') or d.get('to') or belief)
                if to_s in ('death', 'dead', 'dying') and belief == 'gameplay' and in_combat:
                    bin_death = True
                belief = to_s
                if belief in ('death', 'dead', 'dying', 'loading', 'main_menu', 'pause_menu', 'menu'):
                    _clear_life()
                    episode_id += 1
            elif k == 'combat_start':
                in_combat = True
                episode_id += 1
            elif k == 'combat_end':
                in_combat = False
                retreat_running = False
                _clear_view()
                episode_id += 1
            elif k == 'combat_death':
                bin_death = True
            elif k in ('retreat_start', 'breakaway_start'):
                retreat_running = True
            elif k in ('retreat_end', 'breakaway_end'):
                retreat_running = False
            elif k in ('hit_turn', 'radar_turn'):
                bin_hit_turn = True
            elif k in ('fire_reticle_red', 'fire_chevron'):
                bin_shot_any = True
                if k == 'fire_reticle_red' or d.get('reticle') == 'red':
                    bin_shot_good = True
            elif k == 'fire_hold':
                bin_shot_any = True
                if _finite(d.get('ms')) and float(d['ms']) >= 120.0:
                    bin_shot_good = True
            elif k == 'input_sent':
                skey = str(d.get('key') or '').lower()
                if skey:
                    if d.get('down') is True:
                        phys_held.add(skey)
                    elif d.get('down') is False:
                        phys_held.discard(skey)
            elif k == 'input_released':
                for rkey in (d.get('keys') or ()):
                    phys_held.discard(str(rkey).lower())
            elif k == 'intent':
                ik = d.get('kind')
                key = str(d.get('key') or '').lower()
                if ik == 'hold' and key:
                    raw_ms = d.get('ms')
                    dur_ms = min(6000.0, float(raw_ms)) if (_finite(raw_ms) and float(raw_ms) > 0.0) else 6000.0
                    until = tns + int(dur_ms * 1_000_000)
                    held_until_ns[key] = max(held_until_ns.get(key, 0), until)
                elif ik == 'release' and key:
                    held_until_ns.pop(key, None)
                elif ik == 'release_all':
                    held_until_ns.clear()
                elif ik == 'move':
                    abs_dx += abs(float(d.get('dx') or 0.0))
            elif k == 'view':
                last_view_ns = tns
                fb = d.get('front_blocked')
                if isinstance(fb, bool):
                    if last_fb is True and fb is False and in_combat:
                        bin_unblock = True
                    last_fb = fb
                    last_fb_ns = tns
                else:
                    last_fb = None
                    last_fb_ns = None
                last_sl = float(d['side_open_left']) if _finite(d.get('side_open_left')) else None
                last_sr = float(d['side_open_right']) if _finite(d.get('side_open_right')) else None
                last_td_m = float(d['threat_dist_m']) if _finite(d.get('threat_dist_m')) else None
            elif k == 'observation':
                st = d.get('state')
                if isinstance(st, str) and belief == 'unknown':
                    belief = st
                s = d.get('signals') or {}
                if isinstance(s.get('combat'), bool):
                    if s['combat'] and not in_combat:
                        episode_id += 1
                    in_combat = s['combat']
                # P1-9: Use confirmed hp / hp_frac only (skip noisy unconfirmed raw hp_read digit-drops)
                hp_val = s.get('hp')
                if _finite(hp_val) and float(hp_val) >= 0.0:
                    hv = float(hp_val)
                    if last_hp is not None and 0.5 <= (last_hp - hv) <= max_hp_default and belief == 'gameplay':
                        drop = last_hp - hv
                        bin_hp_drop += drop
                        last_hit_ns = tns
                        hit_times_ns.append(tns)
                    last_hp = hv
                hf = s.get('hp_frac')
                if _finite(hf) and 0.0 <= float(hf) <= 1.2:
                    last_hp_frac = min(1.0, float(hf))
                elif last_hp is not None and max_hp_default > 0.0:
                    last_hp_frac = min(1.0, last_hp / max_hp_default)
                if s.get('hit_confirm') is True:
                    bin_shot_good = True
                hd = s.get('hit_direction_deg')
                if _finite(hd):
                    last_hit_dir = float(hd)
                    last_hit_dir_ns = tns
                es = s.get('enemy_seen') is True
                ec = s.get('enemy_chevron') is True
                ev_cov = s.get('enemy_cover') is True
                last_enemy_seen, last_enemy_chev, last_enemy_cov = es, ec, ev_cov
                if es and _finite(s.get('enemy_yaw')):
                    last_enemy_yaw = float(s['enemy_yaw'])
                elif ec and _finite(s.get('enemy_chevron_yaw')):
                    last_enemy_yaw = float(s['enemy_chevron_yaw'])
                elif ev_cov and _finite(s.get('enemy_cover_yaw')):
                    last_enemy_yaw = float(s['enemy_cover_yaw'])
                else:
                    last_enemy_yaw = None
                ret = s.get('reticle_state')
                if isinstance(ret, str):
                    if last_ret in ('cyan', 'unknown', 'none') and ret == 'red' and in_combat:
                        bin_ret_gain = True
                    last_ret = ret
                tab, tad = s.get('threat_alert_bearing_deg'), s.get('threat_alert_dist')
                tib, tid = s.get('threat_icon_bearing_deg'), s.get('threat_icon_dist')
                if _finite(tab):
                    last_ti_deg = float(tab)
                    last_ti_dist = float(tad) if _finite(tad) else None
                    last_ti_ns = tns
                elif _finite(tib):
                    last_ti_deg = float(tib)
                    last_ti_dist = float(tid) if _finite(tid) else None
                    last_ti_ns = tns
                fb = s.get('front_blocked')
                if isinstance(fb, bool):
                    if last_fb is True and fb is False and in_combat:
                        bin_unblock = True
                    last_fb = fb
                    last_fb_ns = tns

        # P1-8: Always record terminal death bins even outside (in_combat & gameplay) gaps!
        if bin_death:
            deaths[b] = True
            rewards[b] -= 8.0

        if not pre_in_combat:
            continue

        if has_input_sent:
            has_a = 'a' in phys_held
            has_d = 'd' in phys_held
            has_w = 'w' in phys_held
            has_s = 's' in phys_held
        else:
            bt_mid = bt_end - BIN_NS // 2
            has_a = held_until_ns.get('a', 0) > bt_mid
            has_d = held_until_ns.get('d', 0) > bt_mid
            has_w = held_until_ns.get('w', 0) > bt_mid
            has_s = held_until_ns.get('s', 0) > bt_mid

        if bin_hit_turn or (abs_dx >= 220.0 and not bin_shot_any and not (has_a or has_d or has_s)):
            act_name = 'turn_flank'
        elif has_s or (retreat_running and not (has_a or has_d)):
            act_name = 'retreat_back'
        elif has_a and not has_d:
            act_name = 'strafe_left'
        elif has_d and not has_a:
            act_name = 'strafe_right'
        elif has_w:
            act_name = 'advance_push'
        else:
            act_name = 'hold_engage'
        actions[b] = ACTION_TO_IDX[act_name]

        r = float(rewards[b])  # preserves -8.0 if bin_death occurred inside this bin
        if bin_shot_good and bin_hp_drop <= 0.0 and (b - last_shot_reward_bin) >= 3:
            r += 2.0
            last_shot_reward_bin = b
        if bin_ret_gain:
            r += 1.2
        if bin_unblock:
            r += 0.8
        if bin_hp_drop > 0.0:
            r -= 2.5 * (bin_hp_drop / 20.0)
        if not (has_w or has_a or has_s or has_d) and last_ret == 'cyan' and not bin_shot_any:
            r -= 0.07  # -0.35 per 0.5 s stationary cyan cover stall

        rewards[b] = r
        hp_drops[b] = bin_hp_drop
        ep_ids[b] = pre_ep
        valid[b] = True

    idx = np.flatnonzero(valid)
    if idx.size < 4:
        return None

    gammas = np.power(GAMMA, np.arange(HORIZON_BINS, dtype=np.float32))
    out_s = []
    out_a = []
    out_g = []
    out_d = []
    for b in idx:
        ep = ep_ids[b]
        max_end = min(n_bins, b + HORIZON_BINS)
        ep_slice = ep_ids[b:max_end]
        same = (ep_slice == ep)
        trailing_death_k: Optional[int] = None
        if not same.all():
            first_diff = int(np.argmax(~same))
            end = b + first_diff
            # P1-8: Scan across ep_ids == -1 (dying/combat_end gap) before any new episode starts
            for k in range(end, max_end):
                if ep_ids[k] != -1:
                    break
                if deaths[k]:
                    trailing_death_k = k
                    break
        else:
            end = max_end
        span = end - b
        if span < 5 and trailing_death_k is None and not (span > 0 and bool(deaths[b:end].any())):
            continue
        g_ret = float(np.dot(rewards[b:end], gammas[:span]))
        has_death = bool(deaths[b:end].any())
        if trailing_death_k is not None and not has_death:
            g_ret += float(gammas[trailing_death_k - b]) * (-8.0)
            has_death = True
        cum_drop = float(hp_drops[b:end].sum())
        d_flag = 1.0 if (cum_drop >= DANGER_HP_DROP or has_death) else 0.0
        out_s.append(states[b])
        out_a.append(actions[b])
        out_g.append(g_ret)
        out_d.append(d_flag)

    if len(out_s) < 4:
        return None
    return {
        'states': np.stack(out_s, axis=0).astype(np.float32),
        'actions': np.asarray(out_a, dtype=np.int64),
        'returns': np.asarray(out_g, dtype=np.float32),
        'danger': np.asarray(out_d, dtype=np.float32),
    }


def _fit_behavior_policy(Xin: np.ndarray, Ain: np.ndarray, seed: int) -> Any:
    """Fit a small calibrated MLP behavior policy pi_beta(a|s) once for off-policy 1-step SNIS eval."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(seed + 101)
    net = nn.Sequential(
        nn.Linear(STATE_DIM, 48),
        nn.GELU(),
        nn.Linear(48, N_ACTIONS),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-3)
    tX = torch.from_numpy(Xin)
    tA = torch.from_numpy(Ain)
    for _ in range(18):
        perm = torch.randperm(tX.shape[0])
        for s in range(0, tX.shape[0], 256):
            bi = perm[s:s + 256]
            loss = F.cross_entropy(net(tX[bi]), tA[bi])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    net.eval()

    def _predict(X: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            return torch.softmax(net(torch.from_numpy(X)), dim=-1).numpy()

    return _predict


def _one_step_snis_eval(
    pi_probs: np.ndarray,
    beta_probs: np.ndarray,
    actions: np.ndarray,
    returns: np.ndarray,
    *,
    ratio_clip: float = 10.0,
    beta_floor: float = 0.03,
) -> dict[str, float]:
    """One-step deviation Q^beta Self-Normalized Importance Sampling (P1-10 honest naming + non-overlap ESS)."""
    idx = np.arange(actions.shape[0])
    p_pi = np.clip(pi_probs[idx, actions], 1e-6, 1.0)
    p_be = np.clip(beta_probs[idx, actions], beta_floor, 1.0)
    w = np.clip(p_pi / p_be, 0.0, ratio_clip)
    w_sum = float(w.sum())
    snis_ret = float(np.sum(w * returns) / max(1e-9, w_sum))
    beh_ret = float(returns.mean())
    raw_ess = float((w_sum * w_sum) / max(1e-9, float(np.sum(w * w))))
    # Non-overlapping stride=HORIZON_BINS subsample eliminates 29/30 return-window overlap inflation
    wn = w[::HORIZON_BINS]
    wn_sum = float(wn.sum())
    no_ess = float((wn_sum * wn_sum) / max(1e-9, float(np.sum(wn * wn))))
    return {
        'estimator': 'one_step_q_beta_snis',
        'behavior_mean_return': round(beh_ret, 4),
        'snis_mean_return': round(snis_ret, 4),
        'snis_lift': round(snis_ret - beh_ret, 4),
        'raw_bin_ess': round(raw_ess, 1),
        'raw_bin_ess_frac': round(raw_ess / max(1, actions.shape[0]), 4),
        'non_overlap_windows': int(wn.size),
        'non_overlap_ess': round(no_ess, 1),
        'non_overlap_ess_frac': round(no_ess / max(1, int(wn.size)), 4),
        'ratio_clip': ratio_clip,
    }


def _load_fixed_holdout_names(mdir: Path) -> Optional[set[str]]:
    for fname in ('v5_combat_rl_report.json', 'v5_stuck_report.json'):
        rep = mdir / fname
        if not rep.is_file():
            continue
        try:
            data = json.loads(rep.read_text(encoding='utf-8'))
            names = data.get('holdout_sessions')
            if isinstance(names, list) and names:
                return {str(x) for x in names}
        except Exception:
            continue
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--game', default='cyberpunk2077')
    ap.add_argument('--epochs', type=int, default=45)
    ap.add_argument('--beta', type=float, default=1.0, help='AWR inverse-temperature scale')
    ap.add_argument('--w-max', type=float, default=20.0, help='Max AWR importance weight')
    ap.add_argument('--hidden', type=int, default=64)
    ap.add_argument('--tail-holdout-sessions', type=int, default=12)
    ap.add_argument('--pin-holdout', action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    import torch
    import torch.nn.functional as F

    t0 = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    sdir = _artifacts_root() / 'sessions' / args.game
    mdir = default_models_dir(args.game)
    mdir.mkdir(parents=True, exist_ok=True)

    pinned = _load_fixed_holdout_names(mdir) if args.pin_holdout else None
    bench_sess: list[tuple[str, dict[str, np.ndarray]]] = []
    other_sess: list[tuple[str, dict[str, np.ndarray]]] = []

    for d in sorted(sdir.iterdir()):
        tl = d / 'timeline.jsonl'
        if not (d.is_dir() and tl.is_file()):
            continue
        if 'dry_smoke' in d.name or 'human-demo' in d.name:
            continue
        pack = extract_combat_transitions(tl)
        if pack is None:
            continue
        is_bench = any(d.name.endswith(sfx) for sfx in HOLDOUT_SUFFIXES)
        if pinned is not None:
            if is_bench or d.name in pinned:
                bench_sess.append((d.name, pack))
            else:
                other_sess.append((d.name, pack))
        else:
            if is_bench:
                bench_sess.append((d.name, pack))
            else:
                other_sess.append((d.name, pack))

    if pinned is not None and len(bench_sess) >= 8:
        tr_sessions = other_sess
        ho_sessions = bench_sess
    else:
        n_tail = min(max(0, args.tail_holdout_sessions), max(0, len(other_sess) // 5))
        tr_sessions = other_sess[:-n_tail] if n_tail > 0 else other_sess
        ho_sessions = bench_sess + (other_sess[-n_tail:] if n_tail > 0 else [])

    if len(tr_sessions) < 2 or not ho_sessions:
        raise ValueError(f'Need >=2 train sessions and >=1 holdout session, got train={len(tr_sessions)} holdout={len(ho_sessions)}')

    tr_names = {n for n, _ in tr_sessions}
    ho_names = {n for n, _ in ho_sessions}
    assert len(tr_names & ho_names) == 0, f'Session leakage detected: {tr_names & ho_names}'

    n_es = min(len(tr_sessions) - 1, max(1, int(round(len(tr_sessions) * 0.15))))
    perm_idx = list(range(len(tr_sessions)))
    random.Random(args.seed).shuffle(perm_idx)
    es_set = set(perm_idx[:n_es])

    def _cat(items: list[tuple[str, dict[str, np.ndarray]]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return (
            np.concatenate([p['states'] for _, p in items], axis=0),
            np.concatenate([p['actions'] for _, p in items], axis=0),
            np.concatenate([p['returns'] for _, p in items], axis=0),
            np.concatenate([p['danger'] for _, p in items], axis=0),
        )

    in_list = [tr_sessions[i] for i in range(len(tr_sessions)) if i not in es_set]
    es_list = [tr_sessions[i] for i in range(len(tr_sessions)) if i in es_set]
    Xin, Ain, Gin, Din = _cat(in_list)
    Xes, Aes, Ges, Des = _cat(es_list)
    Xho, Aho, Gho, Dho = _cat(ho_sessions)

    print(
        f'[combat_rl_data] inner_train={Xin.shape[0]} ({len(in_list)} sess) '
        f'inner_es={Xes.shape[0]} ({len(es_list)} sess) '
        f'holdout={Xho.shape[0]} ({len(ho_sessions)} sess)',
        flush=True,
    )
    act_counts = {ACTIONS[i]: int((Ain == i).sum()) for i in range(N_ACTIONS)}
    print(f'[combat_rl_actions] train={act_counts}', flush=True)

    ret_mean = float(Gin.mean())
    ret_std = max(0.25, float(Gin.std()))
    Gin_z = ((Gin - ret_mean) / ret_std).astype(np.float32)

    d_pos = float((Din > 0.5).sum())
    d_neg = float((Din <= 0.5).sum())
    danger_pw = torch.tensor(float(np.clip(math.sqrt(d_neg / max(1.0, d_pos)), 1.0, 5.0)), dtype=torch.float32)

    cls_cnt = np.maximum(1.0, np.bincount(Ain, minlength=N_ACTIONS).astype(np.float32))
    cls_w_np = np.clip(np.power(cls_cnt.mean() / cls_cnt, 0.28), 0.65, 2.0).astype(np.float32)
    cls_w = torch.from_numpy(cls_w_np)

    # P2-5: Fit behavior policy once and evaluate on both ES and holdout
    predict_beta = _fit_behavior_policy(Xin, Ain, seed=args.seed)
    beta_es = predict_beta(Xes)
    beta_ho = predict_beta(Xho)

    epochs = max(2, int(args.epochs))
    critic_warmup = min(epochs - 1, max(1, epochs // 5))
    net = make_combat_awr_module(state_dim=STATE_DIM, hidden_dim=args.hidden, n_actions=N_ACTIONS)
    opt = torch.optim.AdamW(net.parameters(), lr=2.5e-3, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    tX = torch.from_numpy(Xin)
    tA = torch.from_numpy(Ain)
    tGz = torch.from_numpy(Gin_z)
    tD = torch.from_numpy(Din)

    best_score = -1e9
    best_sd = None
    best_ep = 0

    for ep in range(1, epochs + 1):
        net.train()
        perm = torch.randperm(tX.shape[0])
        for s in range(0, tX.shape[0], 256):
            bi = perm[s:s + 256]
            logits, val_z, d_logit = net(tX[bi])
            loss_v = F.huber_loss(val_z, tGz[bi], delta=1.5)
            loss_d = F.binary_cross_entropy_with_logits(d_logit, tD[bi], pos_weight=danger_pw)
            if ep <= critic_warmup:
                loss = loss_v + 0.8 * loss_d
            else:
                with torch.no_grad():
                    adv = tGz[bi] - val_z
                    adv = (adv - adv.mean()) / (adv.std().clamp(min=0.15))
                    w_awr = torch.exp(adv / max(0.15, float(args.beta))).clamp(max=float(args.w_max))
                    w_awr = w_awr * cls_w[tA[bi]]
                    w_awr = w_awr / w_awr.mean().clamp(min=1e-6)
                ce = F.cross_entropy(logits, tA[bi], reduction='none')
                probs_b = torch.softmax(logits, dim=-1)
                ent = -(probs_b * torch.log(probs_b.clamp(min=1e-7))).sum(dim=-1).mean()
                loss_pi = (w_awr * ce).mean() - 0.02 * ent
                loss = loss_pi + 0.9 * loss_v + 0.7 * loss_d
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        sched.step()

        if ep <= critic_warmup:
            continue
        tmp = CombatPolicyHead(net=net, state_dim=STATE_DIM, hidden_dim=args.hidden, ret_mean=ret_mean, ret_std=ret_std)
        p_es, v_es, d_es = tmp.predict_batch(Xes)
        r_es = _pearson_r(Ges, v_es) or 0.0
        d_auc_es = (_eval_binary(Des, d_es)['auroc'] or 0.5)
        adv_es = Ges - v_es
        w_pos = np.clip(np.exp(np.clip(adv_es / max(0.25, ret_std), -4.0, 4.0)), 0.1, 10.0)
        aw_acc_es = float(np.sum(w_pos * (np.argmax(p_es, axis=1) == Aes)) / np.sum(w_pos))
        snis_es = _one_step_snis_eval(p_es, beta_es, Aes, Ges)
        lift_norm = max(-1.0, min(1.0, snis_es['snis_lift'] / max(0.5, ret_std)))
        sc = 0.35 * r_es + 0.30 * d_auc_es + 0.25 * aw_acc_es + 0.10 * lift_norm
        if sc > best_score:
            best_score = sc
            best_ep = ep
            best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    if best_sd is None:
        best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        best_ep = epochs
    net.load_state_dict(best_sd)

    head_tmp = CombatPolicyHead(net=net, state_dim=STATE_DIM, hidden_dim=args.hidden, ret_mean=ret_mean, ret_std=ret_std)
    p_ho, v_ho, d_ho = head_tmp.predict_batch(Xho)
    r_ho = _pearson_r(Gho, v_ho)
    rmse_ho = float(np.sqrt(np.mean((Gho - v_ho) ** 2)))
    danger_eval = _eval_binary(Dho, d_ho, thresh=0.5)
    top1 = float((np.argmax(p_ho, axis=1) == Aho).mean())
    top2_idx = np.argsort(p_ho, axis=1)[:, -2:]
    top2 = float(np.any(top2_idx == Aho[:, None], axis=1).mean())
    adv_ho = Gho - v_ho
    w_ho = np.clip(np.exp(np.clip(adv_ho / max(0.25, ret_std), -4.0, 4.0)), 0.1, 10.0)
    aw_top1 = float(np.sum(w_ho * (np.argmax(p_ho, axis=1) == Aho)) / np.sum(w_ho))
    aw_top2 = float(np.sum(w_ho * np.any(top2_idx == Aho[:, None], axis=1)) / np.sum(w_ho))
    snis_ho = _one_step_snis_eval(p_ho, beta_ho, Aho, Gho)
    pred_dist = {ACTIONS[i]: round(float((np.argmax(p_ho, axis=1) == i).mean()), 4) for i in range(N_ACTIONS)}

    meta = {
        'trained_utc': datetime.now(timezone.utc).isoformat(),
        'version': 'v5.15_causal_phys_held',
        'game': args.game,
        'seed': args.seed,
        'best_epoch': best_ep,
        'beta': args.beta,
        'gamma': GAMMA,
        'horizon_bins': HORIZON_BINS,
        'n_train': int(Xin.shape[0] + Xes.shape[0]),
        'n_train_sessions': len(tr_sessions),
        'n_holdout': int(Xho.shape[0]),
        'n_holdout_sessions': len(ho_sessions),
        'holdout_critic_r': round(r_ho, 4) if r_ho is not None else None,
        'holdout_danger_auroc': danger_eval['auroc'],
        'holdout_one_step_snis_lift': snis_ho['snis_lift'],
    }
    head = CombatPolicyHead(
        net=net,
        state_dim=STATE_DIM,
        hidden_dim=args.hidden,
        ret_mean=ret_mean,
        ret_std=ret_std,
        metadata=meta,
    )
    ckpt_path = mdir / 'combat_policy_v5.pt'
    head.save(ckpt_path)

    report = {
        'checkpoint': str(ckpt_path),
        'elapsed_s': round(time.perf_counter() - t0, 2),
        'meta': meta,
        'train_action_counts': act_counts,
        'holdout_action_counts': {ACTIONS[i]: int((Aho == i).sum()) for i in range(N_ACTIONS)},
        'holdout_pred_dist': pred_dist,
        'holdout_critic': {
            'pearson_r': round(r_ho, 4) if r_ho is not None else None,
            'rmse': round(rmse_ho, 4),
            'return_mean': round(float(Gho.mean()), 4),
            'return_std': round(float(Gho.std()), 4),
        },
        'holdout_danger': danger_eval,
        'holdout_actor': {
            'top1_acc': round(top1, 4),
            'top2_acc': round(top2, 4),
            'adv_weighted_top1': round(aw_top1, 4),
            'adv_weighted_top2': round(aw_top2, 4),
        },
        'holdout_one_step_q_beta_snis': snis_ho,
        'train_holdout_overlap': len(tr_names & ho_names),
        'holdout_sessions': sorted(ho_names),
    }
    rep_path = mdir / 'v5_combat_rl_report.json'
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({
        'saved': str(ckpt_path),
        'best_ep': best_ep,
        'elapsed_s': report['elapsed_s'],
        'critic_r': report['holdout_critic']['pearson_r'],
        'danger_auroc': danger_eval['auroc'],
        'danger_pos_ho': danger_eval['pos'],
        'aw_top1': report['holdout_actor']['adv_weighted_top1'],
        'aw_top2': report['holdout_actor']['adv_weighted_top2'],
        'one_step_snis': snis_ho,
        'pred_dist': pred_dist,
    }, indent=2), flush=True)


if __name__ == '__main__':
    main()
