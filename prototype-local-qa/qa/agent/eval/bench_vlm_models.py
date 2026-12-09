"""Offline A/B benchmark for local LM Studio VLMs and image resolutions (E1d).

Evaluates the exact live ``plan_visual_subgoal`` prompt, strict JSON schema, validator,
low-light enhancer, and persistent loopback ``LmStudioClient`` over stratified holdout
frames from ``affordance_teacher_v5_grid.jsonl`` plus real hard session frames.
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image

from agent.runtime.subgoal_leaves import enhance_low_light
from agent.slm.client import LmStudioClient, SlmError, resolve_loaded_model
from agent.slm.subgoal_v4 import plan_visual_subgoal

DIRECTIONAL_GOALS = frozenset({'walk_through_exit', 'parkour_climb', 'climb_stairs'})


def _parse_size(spec: str) -> tuple[int, int]:
    w_s, h_s = spec.lower().split('x', 1)
    return int(w_s), int(h_s)


def _sample_items(
    teacher_jsonl: Path,
    sessions_root: Optional[Path],
    *,
    n_holdout: int = 36,
    n_hard: int = 16,
    seed: int = 42,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    if teacher_jsonl.is_file():
        rows = [json.loads(l) for l in teacher_jsonl.read_text(encoding='utf-8').splitlines() if l.strip()]
        hold = [r for r in rows if r.get('split') == 'holdout' and Path(r['path']).is_file()]
        climb = [r for r in hold if r.get('labels', {}).get('climb_cols')]
        lh = [r for r in hold if r.get('labels', {}).get('low_headroom_cols') and r not in climb]
        other = [r for r in hold if r not in climb and r not in lh]
        rng.shuffle(climb)
        rng.shuffle(lh)
        rng.shuffle(other)
        picked = lh[:min(4, len(lh))] + climb[:min(12, len(climb))]
        rem = max(0, n_holdout - len(picked))
        picked.extend(other[:rem])
        rng.shuffle(picked)
        for r in picked:
            labs = r.get('labels') or {}
            items.append({
                'path': r['path'],
                'bucket': 'holdout_climb' if labs.get('climb_cols') else (
                    'holdout_lh' if labs.get('low_headroom_cols') else 'holdout_nav'
                ),
                'overhead_goal': bool(labs.get('climb_cols')),
                'trap_reason': 'elevation_chevron_up' if labs.get('climb_cols') else 'blocked',
                'labels': labs,
            })

    if sessions_root is not None and sessions_root.is_dir() and n_hard > 0:
        # Pick explicit hard navigation frames (mezzanine overhang, garage, closed shutter, lobby, exterior loop)
        # falling back to evenly spaced frames from the latest matching Round T/U/V/W sessions.
        preferred = [
            ('*123524', ['703.jpg', '1100.jpg', '1200.jpg', '1400.jpg']),
            ('*172835', ['600.jpg', '1800.jpg', '8500.jpg', '17952.jpg']),
            ('*180050', ['568.jpg', '598.jpg', '628.jpg', '900.jpg']),
            ('*180901', ['900.jpg', '2400.jpg', '7179.jpg', '12578.jpg', '15579.jpg', '17949.jpg']),
        ]
        hard_paths: list[tuple[str, bool, str]] = []
        for pat, names in preferred:
            dirs = sorted(sessions_root.glob(pat))
            if not dirs:
                continue
            fdir = dirs[-1] / 'frames'
            if not fdir.is_dir():
                continue
            found_any = 0
            for nm in names:
                fp = fdir / nm
                if fp.is_file():
                    oh = nm in ('568.jpg', '598.jpg', '628.jpg', '900.jpg', '1100.jpg', '2400.jpg')
                    hard_paths.append((str(fp), oh, dirs[-1].name[-6:]))
                    found_any += 1
            if found_any < 3:
                all_f = sorted(fdir.glob('*.jpg'))
                for idx in np.linspace(0, max(0, len(all_f) - 1), min(4, len(all_f)), dtype=int):
                    sp = str(all_f[int(idx)])
                    if not any(x[0] == sp for x in hard_paths):
                        hard_paths.append((sp, False, dirs[-1].name[-6:]))
        for sp, oh, tag in hard_paths[:n_hard]:
            items.append({
                'path': sp,
                'bucket': f'hard_{tag}',
                'overhead_goal': oh,
                'trap_reason': 'elevation_chevron_up' if oh else 'blocked',
                'labels': None,
            })
    return items


def _lms_switch(lms_exe: str, model_key: str, *, ctx_len: int = 4096) -> float:
    t0 = time.perf_counter()
    subprocess.run([lms_exe, 'unload', '--all'], capture_output=True, text=True, timeout=60, check=False)
    res = subprocess.run(
        [lms_exe, 'load', model_key, '-c', str(ctx_len), '--parallel', '1', '-y'],
        capture_output=True, text=True, timeout=180, check=True,
    )
    _ = res
    return (time.perf_counter() - t0) * 1000.0


def _tx_to_col(tx: float) -> int:
    return int(max(0, min(15, int(float(tx) * 16.0))))


def _near_cols(col: int, cols: list[int], tol: int = 1) -> bool:
    return any(abs(col - int(c)) <= tol for c in cols)


def run_combo(
    base_url: str,
    model_id: str,
    size: tuple[int, int],
    items: list[dict[str, Any]],
    *,
    warmup: int = 2,
    timeout_s: float = 25.0,
) -> dict[str, Any]:
    client = LmStudioClient(base_url=base_url, model=model_id, timeout_s=timeout_s, max_image_size=size)
    records: list[dict[str, Any]] = []
    try:
        for wi in range(min(warmup, len(items))):
            im = enhance_low_light(np.asarray(Image.open(items[wi]['path']).convert('RGB'), dtype=np.uint8))
            sys_p, txt, schema, _ = plan_visual_subgoal(
                objective='Reach the objective.', dist_m=30, overhead_goal=False,
                elevated_climb=False, objective_side='center', trap_reason='blocked',
                avoid_relative_deg=[], depth_sectors=None,
            )
            try:
                client.ask(sys_p, txt, schema, image=im)
            except SlmError:
                pass

        for it in items:
            im = enhance_low_light(np.asarray(Image.open(it['path']).convert('RGB'), dtype=np.uint8))
            sys_p, txt, schema, validate = plan_visual_subgoal(
                objective='Reach the objective.',
                dist_m=28,
                overhead_goal=bool(it['overhead_goal']),
                elevated_climb=False,
                objective_side='center',
                trap_reason=str(it['trap_reason']),
                avoid_relative_deg=[],
                depth_sectors=None,
            )
            t0 = time.perf_counter()
            ok = False
            data: Optional[dict[str, Any]] = None
            err: Optional[str] = None
            try:
                data = client.ask(sys_p, txt, schema, image=im)
                problem = validate(data)
                if problem:
                    err = f'validate:{problem}'
                else:
                    ok = True
            except SlmError as ex:
                err = str(ex)[:160]
            rtt_ms = (time.perf_counter() - t0) * 1000.0
            records.append({
                'path': it['path'],
                'bucket': it['bucket'],
                'ok': ok,
                'rtt_ms': round(rtt_ms, 1),
                'goal_kind': data.get('goal_kind') if ok and data else None,
                'target_x': float(data['target_x']) if ok and data and 'target_x' in data else None,
                'err': err,
            })
    finally:
        client.close()

    rtts = [r['rtt_ms'] for r in records if r['ok']]
    n = len(records)
    n_ok = len(rtts)
    open_hits = open_tot = 0
    climb_hits = climb_tot = 0
    lh_safe = lh_tot = 0
    goal_dist: dict[str, int] = {}
    for it, r in zip(items, records):
        if not r['ok']:
            continue
        gk = str(r['goal_kind'])
        goal_dist[gk] = goal_dist.get(gk, 0) + 1
        labs = it.get('labels')
        if not isinstance(labs, dict):
            continue
        col = _tx_to_col(r['target_x']) if r['target_x'] is not None else 8
        oc = labs.get('open_cols') or []
        cc = labs.get('climb_cols') or []
        lhc = labs.get('low_headroom_cols') or []
        if gk == 'walk_through_exit' and oc:
            open_tot += 1
            if _near_cols(col, oc, tol=1):
                open_hits += 1
        if cc and not any(c in lhc for c in (6, 7, 8, 9)):
            climb_tot += 1
            if gk == 'parkour_climb' or (gk in DIRECTIONAL_GOALS and _near_cols(col, cc, tol=2)):
                climb_hits += 1
        if sum(1 for c in (6, 7, 8, 9) if c in lhc) >= 2:
            lh_tot += 1
            if gk != 'parkour_climb':
                lh_safe += 1

    return {
        'model': model_id,
        'size': f'{size[0]}x{size[1]}',
        'n': n,
        'valid_n': n_ok,
        'valid_rate': round(n_ok / max(1, n), 4),
        'rtt_p50_ms': round(float(np.percentile(rtts, 50)), 1) if rtts else None,
        'rtt_p90_ms': round(float(np.percentile(rtts, 90)), 1) if rtts else None,
        'rtt_mean_ms': round(float(np.mean(rtts)), 1) if rtts else None,
        'open_align': f'{open_hits}/{open_tot}' if open_tot else 'n/a',
        'open_align_rate': round(open_hits / open_tot, 4) if open_tot else None,
        'climb_align': f'{climb_hits}/{climb_tot}' if climb_tot else 'n/a',
        'climb_align_rate': round(climb_hits / climb_tot, 4) if climb_tot else None,
        'lh_safe': f'{lh_safe}/{lh_tot}' if lh_tot else 'n/a',
        'goal_dist': goal_dist,
        'records': records,
    }


def _attach_ref_agreement(results: list[dict[str, Any]]) -> None:
    if not results:
        return
    ref = {r['path']: r for r in results[0]['records'] if r['ok']}
    for res in results:
        same_goal = both_ok = dir_both = 0
        tx_errs: list[float] = []
        for r in res['records']:
            rr = ref.get(r['path'])
            if not (r['ok'] and rr is not None):
                continue
            both_ok += 1
            if r['goal_kind'] == rr['goal_kind']:
                same_goal += 1
            if (
                r['goal_kind'] in DIRECTIONAL_GOALS
                and rr['goal_kind'] in DIRECTIONAL_GOALS
                and r['target_x'] is not None
                and rr['target_x'] is not None
            ):
                dir_both += 1
                tx_errs.append(abs(float(r['target_x']) - float(rr['target_x'])))
        res['ref_goal_agree'] = round(same_goal / max(1, both_ok), 4) if both_ok else None
        res['ref_tx_mae'] = round(float(np.mean(tx_errs)), 4) if tx_errs else None
        res['ref_dir_n'] = dir_both


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description='Offline VLM model/resolution A/B benchmark (E1d).')
    ap.add_argument('--teacher', type=Path, required=True, help='Path to affordance_teacher_v5_grid.jsonl')
    ap.add_argument('--sessions-root', type=Path, default=None, help='Path to cyberpunk2077 sessions directory')
    ap.add_argument('--base-url', default='http://127.0.0.1:1234')
    ap.add_argument('--lms-exe', default=str(Path.home() / '.lmstudio' / 'bin' / 'lms.exe'))
    ap.add_argument('--combos', nargs='+', required=True,
                    help='List of model_key@WxH specs (first is agreement reference).')
    ap.add_argument('--restore-model', default='qwen/qwen3.5-9b',
                    help='Model to reload on LM Studio after benchmark finishes (empty to leave last loaded).')
    ap.add_argument('--n-holdout', type=int, default=30)
    ap.add_argument('--n-hard', type=int, default=12)
    ap.add_argument('--warmup', type=int, default=2)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args(argv)

    items = _sample_items(args.teacher, args.sessions_root, n_holdout=args.n_holdout, n_hard=args.n_hard, seed=args.seed)
    if not items:
        print('No benchmark images found.', file=sys.stderr)
        return 2
    print(f'Sampled {len(items)} images (seed={args.seed})', flush=True)

    results: list[dict[str, Any]] = []
    loaded_key: Optional[str] = None
    try:
        for spec in args.combos:
            model_key, sz_s = spec.rsplit('@', 1)
            size = _parse_size(sz_s)
            load_ms = 0.0
            if model_key != loaded_key:
                cur = resolve_loaded_model(args.base_url, default='', timeout_s=1.5)
                if cur != model_key and cur != model_key.split('/')[-1]:
                    print(f'Loading {model_key} ...', flush=True)
                    load_ms = _lms_switch(args.lms_exe, model_key)
                loaded_key = model_key
            model_id = resolve_loaded_model(args.base_url, default=model_key, timeout_s=2.0)
            print(f'Running {model_id} @ {size[0]}x{size[1]} ({len(items)} imgs) ...', flush=True)
            res = run_combo(args.base_url, model_id, size, items, warmup=args.warmup)
            res['model_key'] = model_key
            res['load_ms'] = round(load_ms, 1)
            results.append(res)
            print(
                f"  -> valid={res['valid_n']}/{res['n']} p50={res['rtt_p50_ms']}ms p90={res['rtt_p90_ms']}ms "
                f"open={res['open_align']} climb={res['climb_align']} goals={res['goal_dist']}",
                flush=True,
            )
    finally:
        if args.restore_model and loaded_key != args.restore_model:
            print(f'Restoring {args.restore_model} ...', flush=True)
            try:
                _lms_switch(args.lms_exe, args.restore_model)
            except Exception as ex:
                print(f'Restore warning: {ex}', file=sys.stderr)

    _attach_ref_agreement(results)
    summary = [{k: v for k, v in r.items() if k != 'records'} for r in results]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({'items': items, 'summary': summary, 'results': results}, indent=2), encoding='utf-8')
    print('\n=== SUMMARY ===', flush=True)
    for s in summary:
        print(
            f"{s['model_key']}@{s['size']}: valid={s['valid_rate']:.3f} p50={s['rtt_p50_ms']}ms "
            f"p90={s['rtt_p90_ms']}ms agree={s.get('ref_goal_agree')} tx_mae={s.get('ref_tx_mae')} "
            f"open={s['open_align']} climb={s['climb_align']}",
            flush=True,
        )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
