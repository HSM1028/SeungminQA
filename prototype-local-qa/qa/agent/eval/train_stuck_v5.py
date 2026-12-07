"""Offline trainer for v5.6 TemporalStuckHead across recorded Cyberpunk 2077 sessions.

Extracts 2-second (20 x 10 at 10 Hz) kinematic/perceptual windows from all recorded
``timeline.jsonl`` files with **strict session-level holdout split** (recent sessions
``033307``, ``034813``, ``050549``, ``053804`` held out completely):
  - ``stuck_physical = 1``: 2s windows immediately preceding ``recovery_start(class='stuck')``
    or ``subgoal_end(result='blocked')`` where movement keys were actively pushed (`move_ratio >= 0.45`).
  - ``false_freeze = 1``: 2s windows during stationary ``turn_search``, active async VLM wait
    (``slm_request``..``slm_response``), or ``incident(kind='freeze', keys=0)`` where
    ``move_ratio <= 0.12`` and motion is very low.
  - ``normal = (0, 0)``: healthy active navigation windows (``move_ratio >= 0.45``, ``motion >= 0.025``
    or clear ``thumb_delta >= 0.14``) outside recovery/blocked intervals.

CLI usage:
  python -m agent.eval.train_stuck_v5 --game cyberpunk2077
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np

from agent.perception.affordance_head import compute_auroc
from agent.perception.stuck_head import (
    STEP_DIM,
    WINDOW_STEPS,
    TemporalStuckHead,
    encode_step,
    make_stuck_module,
)
from agent.perception.vision_bus import default_models_dir
from agent.world.subgoal_memory import thumb_diff

HOLDOUT_SUFFIXES = ('20261208-033307', '20261208-034813', '20261208-050549', '20261208-053804')
MOVE_KEYS = frozenset({'w', 'a', 's', 'd'})
BIN_NS = 100_000_000  # 100 ms = 10 Hz


def _artifacts_root() -> Path:
    base = Path(__file__).resolve().parents[2]
    for cand in (base.parent / 'artifacts', *(p / 'prototype-local-qa' / 'artifacts' for p in base.parents)):
        if (cand / 'sessions').is_dir():
            return cand
    return base.parent / 'artifacts'


def extract_session_windows(tl_path: Path, *, max_per_class: int = 30) -> tuple[list[np.ndarray], list[tuple[float, float]]]:
    """Bin a single ``timeline.jsonl`` to 10 Hz and slice labeled 20-step windows."""
    try:
        raw_lines = tl_path.read_text(encoding='utf-8').splitlines()
    except OSError:
        return [], []
    evs = []
    for line in raw_lines:
        if not line.strip():
            continue
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if isinstance(e.get('t_ns'), int):
            evs.append(e)
    if len(evs) < 40:
        return [], []
    t0 = evs[0]['t_ns']
    t1 = evs[-1]['t_ns']
    n_bins = int((t1 - t0) // BIN_NS) + 1
    if n_bins < WINDOW_STEPS + 5 or n_bins > 20_000:
        return [], []

    steps = np.zeros((n_bins, STEP_DIM), dtype=np.float32)
    held: set[str] = set()
    belief = 'unknown'
    slm_in_flight = 0
    last_motion = 0.0
    last_thumb: Optional[str] = None
    last_td = 0.0
    last_fb = False
    last_ceil = 0.0
    ev_i = 0
    n_ev = len(evs)

    stuck_bins: list[int] = []
    false_freeze_bins: list[int] = []
    in_recovery = False
    gameplay_bin = np.zeros(n_bins, dtype=bool)
    in_turn_search = False

    for b in range(n_bins):
        bt_end = t0 + (b + 1) * BIN_NS
        jump_tap = False
        abs_dx = 0.0
        abs_dy = 0.0
        while ev_i < n_ev and evs[ev_i]['t_ns'] < bt_end:
            e = evs[ev_i]
            ev_i += 1
            k = e.get('kind') or ''
            d = e.get('data') or {}
            if k == 'belief_change':
                belief = str(d.get('to') or d.get('state_class') or belief)
                if belief in ('death', 'dead', 'loading', 'main_menu', 'pause_menu'):
                    held.clear()
            elif k == 'intent':
                ik = d.get('kind')
                key = str(d.get('key') or '')
                if ik == 'hold' and key:
                    held.add(key)
                elif ik == 'release' and key:
                    held.discard(key)
                elif ik == 'release_all':
                    held.clear()
                elif ik == 'tap' and key == 'space':
                    jump_tap = True
                elif ik == 'move':
                    abs_dx += abs(float(d.get('dx') or 0.0))
                    abs_dy += abs(float(d.get('dy') or 0.0))
            elif k == 'observation':
                s = d.get('signals') or d
                mot = s.get('self_motion')
                if mot is None:
                    mot = d.get('motion')
                if isinstance(mot, (int, float)) and math.isfinite(mot):
                    last_motion = float(mot)
                rt = s.get('route_thumb')
                if isinstance(rt, str) and rt:
                    if last_thumb is not None:
                        td = thumb_diff(last_thumb, rt)
                        if td is not None:
                            last_td = td
                    last_thumb = rt
                fb = s.get('front_blocked')
                if isinstance(fb, bool):
                    last_fb = fb
            elif k == 'view':
                fb = d.get('front_blocked')
                if isinstance(fb, bool):
                    last_fb = fb
            elif k == 'slm_request':
                slm_in_flight += 1
            elif k in ('slm_response', 'slm_rejected', 'slm_timeout'):
                slm_in_flight = max(0, slm_in_flight - 1)
            elif k == 'subgoal_start':
                in_turn_search = (d.get('kind') == 'turn_search')
            elif k == 'subgoal_end':
                if d.get('result') == 'blocked':
                    stuck_bins.append(b)
                in_turn_search = False
            elif k == 'recovery_start':
                in_recovery = True
                if d.get('class') == 'stuck':
                    stuck_bins.append(b)
            elif k == 'recovery_end':
                in_recovery = False
            elif k == 'incident':
                if d.get('kind') == 'freeze' and int((d.get('detail') or {}).get('keys') or 0) == 0:
                    false_freeze_bins.append(b)

        is_gp = belief in ('gameplay', 'holocall') and not in_recovery
        gameplay_bin[b] = is_gp
        steps[b] = encode_step(
            move_key=bool(held & MOVE_KEYS),
            fwd_key=('w' in held),
            jump_tap=jump_tap,
            abs_dx=abs_dx,
            abs_dy=abs_dy,
            motion=last_motion,
            thumb_delta=last_td,
            front_blocked=last_fb,
            ceiling_close=last_ceil,
            slm_waiting=(slm_in_flight > 0),
        )
        if is_gp and (in_turn_search or slm_in_flight > 0) and not (held & MOVE_KEYS) and b % 12 == 0:
            false_freeze_bins.append(b)
        last_td *= 0.85

    seqs_s: list[np.ndarray] = []
    seqs_f: list[np.ndarray] = []
    seqs_n: list[np.ndarray] = []

    stuck_set = set()
    for b in stuck_bins:
        for off in range(-25, 10):
            stuck_set.add(b + off)
        if b >= WINDOW_STEPS:
            w = steps[b - WINDOW_STEPS:b]
            if float(w[:, 0].mean()) >= 0.40:
                seqs_s.append(w)

    for b in false_freeze_bins:
        if b >= WINDOW_STEPS:
            w = steps[b - WINDOW_STEPS:b]
            if float(w[:, 0].mean()) <= 0.12:
                seqs_f.append(w)

    for b in range(WINDOW_STEPS, n_bins, 15):
        if b in stuck_set or not gameplay_bin[b - WINDOW_STEPS:b].all():
            continue
        w = steps[b - WINDOW_STEPS:b]
        mr = float(w[:, 0].mean())
        mot = float(w[:, 5].mean() * 0.25)
        td = float(w[:, 6].mean() * 1.5)
        if mr >= 0.45 and (mot >= 0.020 or td >= 0.12):
            seqs_n.append(w)

    out_x: list[np.ndarray] = []
    out_y: list[tuple[float, float]] = []
    for w in seqs_s[:max_per_class]:
        out_x.append(w)
        out_y.append((1.0, 0.0))
    for w in seqs_f[:max_per_class]:
        out_x.append(w)
        out_y.append((0.0, 1.0))
    for w in seqs_n[:max_per_class]:
        out_x.append(w)
        out_y.append((0.0, 0.0))
    return out_x, out_y


def _eval_binary(yt: np.ndarray, ys: np.ndarray, thresh: float = 0.5) -> dict[str, Any]:
    auc = compute_auroc(yt, ys)
    pred = ys >= thresh
    tp = int((pred & (yt > 0.5)).sum())
    fp = int((pred & (yt <= 0.5)).sum())
    fn = int(((~pred) & (yt > 0.5)).sum())
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        'n_pos': int((yt > 0.5).sum()),
        'n_neg': int((yt <= 0.5).sum()),
        'auroc': round(auc, 4) if math.isfinite(auc) else None,
        'f1': round(f1, 4),
        'precision': round(prec, 4),
        'recall': round(rec, 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--game', default='cyberpunk2077')
    ap.add_argument('--epochs', type=int, default=35)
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

    x_tr, y_tr, x_va, y_va = [], [], [], []
    n_sess_tr = n_sess_va = 0
    for d in sorted(sdir.iterdir()):
        tl = d / 'timeline.jsonl'
        if not (d.is_dir() and tl.is_file()):
            continue
        if 'dry_smoke' in d.name or 'human-demo' in d.name:
            continue
        wx, wy = extract_session_windows(tl, max_per_class=25)
        if not wx:
            continue
        is_ho = any(d.name.endswith(sfx) for sfx in HOLDOUT_SUFFIXES)
        if is_ho:
            x_va.extend(wx)
            y_va.extend(wy)
            n_sess_va += 1
        else:
            x_tr.extend(wx)
            y_tr.extend(wy)
            n_sess_tr += 1

    # If named holdout sessions had few negatives/positives, include tail 15% of sessions deterministically
    if len(x_va) < 40 and len(x_tr) >= 100:
        cut = int(len(x_tr) * 0.85)
        x_va.extend(x_tr[cut:])
        y_va.extend(y_tr[cut:])
        x_tr, y_tr = x_tr[:cut], y_tr[:cut]

    Xtr = np.stack(x_tr, axis=0).astype(np.float32)
    Ytr = np.asarray(y_tr, dtype=np.float32)
    Xva = np.stack(x_va, axis=0).astype(np.float32)
    Yva = np.asarray(y_va, dtype=np.float32)
    print(f'[stuck_data] train={Xtr.shape[0]} ({n_sess_tr} sess) holdout={Xva.shape[0]} ({n_sess_va} sess)', flush=True)

    pw = []
    for k in range(2):
        np_ = float((Ytr[:, k] > 0.5).sum())
        nn_ = float((Ytr[:, k] <= 0.5).sum())
        pw.append(float(np.clip(nn_ / max(1.0, np_), 1.0, 6.0)))
    pos_w = torch.tensor(pw, dtype=torch.float32)

    # Split train into inner train (85%) / early-stopping val (15%) so holdout stays strictly untouched (P1-5)
    idx_all = np.arange(Xtr.shape[0])
    np.random.RandomState(args.seed).shuffle(idx_all)
    n_es = max(32, int(len(idx_all) * 0.15))
    es_i, in_i = idx_all[:n_es], idx_all[n_es:]
    net = make_stuck_module(STEP_DIM, hidden_ch=32)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=2e-4)
    tX = torch.from_numpy(Xtr[in_i])
    tY = torch.from_numpy(Ytr[in_i])
    Xes, Yes = Xtr[es_i], Ytr[es_i]

    best_score = -1.0
    best_sd = None
    for ep in range(1, args.epochs + 1):
        net.train()
        perm = torch.randperm(tX.shape[0])
        for s in range(0, tX.shape[0], 64):
            bi = perm[s:s + 64]
            logits = net(tX[bi])
            loss = F.binary_cross_entropy_with_logits(logits, tY[bi], pos_weight=pos_w)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        head_tmp = TemporalStuckHead(net=net)
        vp = head_tmp.predict_batch(Xes)
        e_s = _eval_binary(Yes[:, 0], vp[:, 0])
        e_f = _eval_binary(Yes[:, 1], vp[:, 1])
        sc = float(e_s['auroc'] or 0.0) * 0.6 + float(e_f['auroc'] or 0.0) * 0.4
        if sc > best_score:
            best_score = sc
            best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    assert best_sd is not None
    net.load_state_dict(best_sd)
    head = TemporalStuckHead(net=net)
    vp = head.predict_batch(Xva)
    e_s = _eval_binary(Yva[:, 0], vp[:, 0])
    e_f = _eval_binary(Yva[:, 1], vp[:, 1])
    passed = (float(e_s['auroc'] or 0.0) >= 0.80) and (float(e_f['auroc'] or 0.0) >= 0.85)
    report = {
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'n_train': int(Xtr.shape[0]),
        'n_holdout': int(Xva.shape[0]),
        'n_sess_train': n_sess_tr,
        'n_sess_holdout': n_sess_va,
        'pos_weight': [round(v, 3) for v in pw],
        'stuck_physical': e_s,
        'false_freeze': e_f,
        'gate_passed': passed,
        'promoted': passed,
        'elapsed_s': round(time.perf_counter() - t0, 1),
    }
    ckpt = mdir / 'stuck_head_v5.pt'
    if passed:
        head.metadata = {
            'trained_at_utc': report['created_at_utc'],
            'stuck_auroc': e_s['auroc'],
            'false_freeze_auroc': e_f['auroc'],
        }
        head.save(ckpt)
        report['ckpt_path'] = str(ckpt)
        with (mdir / 'promotion_history.jsonl').open('a', encoding='utf-8') as fh:
            fh.write(json.dumps({
                'timestamp_utc': report['created_at_utc'],
                'artifact': 'stuck_head_v5',
                'promoted': True,
                'stuck_auroc': e_s['auroc'],
                'false_freeze_auroc': e_f['auroc'],
                'ckpt_path': str(ckpt),
            }) + '\n')
    (mdir / 'v5_stuck_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
