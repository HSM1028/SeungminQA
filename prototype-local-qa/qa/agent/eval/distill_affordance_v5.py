"""Outcome-verified post-session distillation pipeline for SpatialAffordanceHead (v5.6).

Collects ONLY **outcome-verified** frames from completed live sessions (preventing v58-style
self-mining degradation!):
  - Positives: emergency VLM subgoals (``source == 'vlm'``) that genuinely achieved
    ``room_shifted=True``, ``result='progressed'``, or significant distance drop (``>= 3m``).
  - Hard negatives: affordance-driven subgoals (``source == 'affordance'``) that ended
    ``blocked`` or hit sustained physical wedge.

Retrains ``SpatialAffordanceHead`` by appending verified samples into the cached dataset and
promotes the new checkpoint ONLY when ``check_promotion_gate(new_report, prev_report)`` passes
with **zero regression** on the fixed cross-scene holdout split.

CLI usage:
  python -m agent.eval.distill_affordance_v5 --game cyberpunk2077 --session <session_dir> [--retrain]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from agent.eval.train_affordance_v5 import (
    HOLDOUT_AI_SUFFIXES,
    build_feature_and_label_tensors,
    check_promotion_gate,
    train_affordance_model,
)
from agent.perception.vision_bus import default_models_dir


def mine_verified_session_samples(session_dir: Path, *, forward_key: str = 'w') -> list[dict[str, Any]]:
    """Extract strictly outcome-verified train samples from one completed session directory."""
    sd = Path(session_dir)
    if any(sd.name.endswith(sfx) for sfx in HOLDOUT_AI_SUFFIXES):
        return []  # NEVER leak fixed holdout sessions into distillation training!
    tl = sd / 'timeline.jsonl'
    fdir = sd / 'frames'
    if not (tl.is_file() and fdir.is_dir()):
        return []
    frames = sorted(fdir.glob('*.jpg'))
    if not frames:
        return []
    ftimes = []
    for fp in frames:
        try:
            ftimes.append(int(fp.name.split('_')[0]))
        except ValueError:
            ftimes.append(0)
    ft_arr = np.asarray(ftimes, dtype=np.int64)

    dist_hist: list[tuple[int, int]] = []
    fwd_holds_ns: list[int] = []
    look_ns: list[int] = []
    starts: dict[int, dict[str, Any]] = {}
    ends: list[tuple[int, dict[str, Any], dict[str, Any]]] = []
    for line in tl.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        k = ev.get('kind')
        d = ev.get('data') or {}
        t = ev.get('t_ns')
        if not isinstance(t, int):
            continue
        if k == 'objective_dist' and isinstance(d.get('m'), int):
            dist_hist.append((t, int(d['m'])))
        elif k == 'intent' and d.get('tag') == 'subgoal' and d.get('kind') == 'hold' and d.get('key') == forward_key:
            fwd_holds_ns.append(t)
        elif k == 'intent' and d.get('kind') == 'look' and abs(int(d.get('dx') or 0)) >= 40:
            look_ns.append(t)
        elif k == 'subgoal_start':
            sid = d.get('id')
            if isinstance(sid, int) and d.get('kind') in ('parkour_climb', 'walk_through_exit', 'climb_stairs'):
                starts[sid] = {'t_ns': t, 'kind': str(d['kind']), 'source': str(d.get('source') or '')}
        elif k == 'subgoal_end':
            sid = d.get('id')
            st = starts.pop(sid, None)
            if st is not None:
                ends.append((t, st, d))

    def _dist_near(ts: int) -> int | None:
        best_m, best_dt = None, 4_000_000_000
        for dt_t, m in dist_hist:
            diff = abs(dt_t - ts)
            if diff < best_dt:
                best_dt = diff
                best_m = m
        return best_m

    import bisect
    fwd_holds_ns.sort()
    look_ns.sort()
    out: list[dict[str, Any]] = []
    for t_end, st, d in ends:
        res = str(d.get('result') or '')
        rshift = bool(d.get('room_shifted'))
        d0 = _dist_near(st['t_ns'])
        d1 = _dist_near(t_end)
        dropped = (d0 is not None and d1 is not None and (d0 - d1) >= 3)
        outcome = None
        if st['source'].startswith('vlm') and (rshift or res in ('dist_progressed', 'floor_changed', 'objective_changed') or dropped):
            outcome = f"ok_{st['kind']}"
        elif st['source'] == 'affordance' and res == 'blocked':
            outcome = f"fail_{st['kind']}"
        if outcome is None:
            continue
        # E3a fix: pick first forward hold once initial steering turn (|dx| >= 40) settles, and restrict the
        # matched frame to a tight forward-biased window [aligned - 50 ms, min(t_end, aligned + 400 ms)].
        hi_ns = min(t_end, st['t_ns'] + 3_500_000_000)
        pos = bisect.bisect_left(fwd_holds_ns, st['t_ns'])
        aligned_ns = None
        while pos < len(fwd_holds_ns) and fwd_holds_ns[pos] <= hi_ns:
            cand_ns = fwd_holds_ns[pos]
            lpos = bisect.bisect_right(look_ns, cand_ns) - 1
            if lpos < 0 or (cand_ns - look_ns[lpos]) >= 200_000_000:
                aligned_ns = cand_ns
                break
            pos += 1
        if aligned_ns is None:
            continue
        win_lo = aligned_ns - 50_000_000
        win_hi = min(t_end, aligned_ns + 400_000_000)
        lo_i = int(np.searchsorted(ft_arr, win_lo, side='left'))
        hi_i = int(np.searchsorted(ft_arr, win_hi, side='right'))
        if lo_i >= hi_i:
            continue
        idx = lo_i + int(np.argmin(np.abs(ft_arr[lo_i:hi_i] - aligned_ns)))
        out.append({
            'path': str(frames[idx]),
            'source': f'distill_{sd.name[-15:]}',
            'split': 'train',
            'seg_label': st['kind'],
            'w_run': 0,
            'jump_soon': False,
            'turn_away': False,
            'steer_deg': 0.0,
            'target_cols': [6, 7, 8, 9],
            'aligned_delay_ms': round((aligned_ns - st['t_ns']) / 1e6, 1),
            'outcome': outcome,
        })
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--game', default='cyberpunk2077')
    ap.add_argument('--session', action='append', default=[])
    ap.add_argument('--retrain', action='store_true')
    ap.add_argument('--check-gate', action='store_true')
    args = ap.parse_args()

    mdir = default_models_dir(args.game)
    buf_path = mdir / 'affordance_distill_buffer.jsonl'
    report_path = mdir / 'v5_affordance_report.json'

    if args.check_gate:
        if not report_path.is_file():
            raise SystemExit('No v5_affordance_report.json found')
        rep = json.loads(report_path.read_text(encoding='utf-8'))
        ok, reasons = check_promotion_gate(rep)
        print(json.dumps({'gate_passed': ok, 'reasons': reasons, 'promoted': rep.get('promoted')}, indent=2))
        raise SystemExit(0 if ok else 1)

    existing_paths: set[str] = set()
    existing_items: list[dict[str, Any]] = []
    if buf_path.is_file():
        for line in buf_path.read_text(encoding='utf-8').splitlines():
            if line.strip():
                rec = json.loads(line)
                existing_paths.add(rec['path'])
                existing_items.append(rec)

    added = 0
    with buf_path.open('a', encoding='utf-8') as fh:
        for s in args.session:
            for item in mine_verified_session_samples(Path(s)):
                if item['path'] in existing_paths:
                    continue
                existing_paths.add(item['path'])
                existing_items.append(item)
                fh.write(json.dumps(item) + '\n')
                added += 1
    print(json.dumps({'added': added, 'buffer_total': len(existing_items)}))

    if args.retrain and existing_items:
        cache_npz = mdir / 'affordance_cache_v5.npz'
        if not cache_npz.is_file():
            raise SystemExit(f'Missing base cache {cache_npz}; run train_affordance_v5 first')
        base = dict(np.load(cache_npz, allow_pickle=False))
        base_paths = {str(p) for p in base.get('paths', ())}
        fresh_items = [it for it in existing_items if it['path'] not in base_paths]
        if not fresh_items:
            print(json.dumps({'retrained': False, 'reason': 'all buffer paths already in base cache'}))
            return
        extra = build_feature_and_label_tensors(fresh_items, models_dir=mdir, teacher_labels={})
        merged = {k: np.concatenate([base[k], extra[k]], axis=0) for k in base}
        head, new_rep = train_affordance_model(merged, epochs=30)
        prev = json.loads(report_path.read_text(encoding='utf-8')) if report_path.is_file() else None
        ok, reasons = check_promotion_gate(new_rep, prev)
        new_rep['gate_passed'] = ok
        new_rep['gate_reasons'] = reasons
        new_rep['promoted'] = ok
        new_rep['distill_samples'] = len(existing_items)
        if ok:
            ckpt = mdir / 'affordance_head_v5.pt'
            head.save(ckpt)
            new_rep['ckpt_path'] = str(ckpt)
            report_path.write_text(json.dumps(new_rep, indent=2), encoding='utf-8')
        print(json.dumps({'retrained': True, 'promoted': ok, 'reasons': reasons,
                          'mean_auroc': new_rep['holdout_fused']['mean_auroc']}, indent=2))


if __name__ == '__main__':
    main()
