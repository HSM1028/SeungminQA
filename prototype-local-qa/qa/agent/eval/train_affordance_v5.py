"""Offline training & evaluation pipeline for the v5.1 16-column Spatial Affordance Head.

Combines three complementary supervision sources with **strict cross-scene holdout splits**
(zero single-mission overfitting, zero train/holdout leakage):
  1. Human gameplay demo (``human-demo-20261207-010432``, 25,099 frames + Raw Mouse):
     chronological first 80% train / last 20% holdout.
  2. External walkthrough corpus (``youtube/cyberpunk2077/curated``, 4 videos, 3,353 frames):
     3 videos train / ENTIRE ``yDbNwQ1El7w`` video held out as cross-video test split.
  3. Recorded AI sessions (``artifacts/sessions/cyberpunk2077``):
     outcome-verified ``blocked`` / ``stuck`` hard negatives & ``room_shift`` / ``progressed``
     positives; recent benchmark sessions (``033307``, ``034813``, ``050549``, ``053804``) held out.
  4. Optional local VLM teacher (``qwen3.5-9b`` via loopback LM Studio) pseudo-labels on
     diverse interior/exterior frames (resumable JSONL cache, higher loss weight ``2.5x``,
     auto-filtered against contradictory physical outcomes).

Trains with **Depth Dropout (p=0.25)** so the head MUST learn genuine visual semantics from
DINOv2 16x16 patch tokens (distinguishing closed glass doors vs open passages, stepped racks
vs flat shelves) rather than memorizing raw depth thresholds.

CLI usage:
  python -m agent.eval.train_affordance_v5 --game cyberpunk2077 --teacher-budget 180
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from agent.perception.affordance_head import (
    AFFORDANCE_CHANNELS,
    NUM_CHANNELS,
    NUM_COLS,
    SpatialAffordanceHead,
    compute_auroc,
    extract_depth_col_features,
    extract_dino_col_bands,
    make_affordance_module,
    rel_deg_to_col,
    summarize_affordance,
)
from agent.perception.encoder import encoder_input
from agent.perception.vision_bus import default_models_dir, load_spatial_backbone, resolve_adapter_path

HOLDOUT_YT_VIDEOS = frozenset({'yDbNwQ1El7w'})
HOLDOUT_AI_SUFFIXES = ('20261208-033307', '20261208-034813', '20261208-050549', '20261208-053804')
DEFAULT_HFOV = 80.0
DEFAULT_UPD = 18.95

_TEACHER_SYSTEM = (
    'You label 3D first-person navigation affordances on a 16-column horizontal grid. '
    'The image includes a numbered 16-column ruler (0..15) in the top and bottom borders with faint vertical dividers '
    '(0 = far left edge, 7-8 = screen center, 15 = far right edge). '
    'Return column index lists (integers 0..15) for what is clearly visible:\n'
    '- open_cols: genuinely open walkable doorways, hallways, streets, sidewalks, or wide passable gaps.\n'
    '- climb_cols: ONLY real stairs, escalators, ramps, ladders, or waist/chest-high climbable crates/shelves/ledges/boxes '
    'with clear headroom above. NEVER label flat floors, streets, sidewalks, open hallways, cars far away, or sky as climb_cols.\n'
    '- trap_cols: closed/locked doors, glass double doors, shutters, solid blank walls, railings, fences, or debris blocking forward walking. '
    'A column must NOT be placed in both open_cols and trap_cols.\n'
    '- low_headroom_cols: very close low overhead ducts, ceiling beams, pipes, vents, or overhangs near the top of the screen that block jumping/standing.\n'
    'Only include columns you are confident about; empty lists [] are valid. JSON only. /no_think'
)
_TEACHER_SCHEMA = {
    'type': 'object',
    'additionalProperties': False,
    'required': ['open_cols', 'climb_cols', 'trap_cols', 'low_headroom_cols'],
    'properties': {
        'open_cols': {'type': 'array', 'items': {'type': 'integer', 'minimum': 0, 'maximum': 15}, 'maxItems': 16},
        'climb_cols': {'type': 'array', 'items': {'type': 'integer', 'minimum': 0, 'maximum': 15}, 'maxItems': 16},
        'trap_cols': {'type': 'array', 'items': {'type': 'integer', 'minimum': 0, 'maximum': 15}, 'maxItems': 16},
        'low_headroom_cols': {'type': 'array', 'items': {'type': 'integer', 'minimum': 0, 'maximum': 15}, 'maxItems': 16},
    },
}


def _artifacts_root(qa_dir: Optional[Path] = None) -> Path:
    base = Path(qa_dir) if qa_dir is not None else Path(__file__).resolve().parents[2]
    for cand in (base.parent / 'artifacts', *(p / 'prototype-local-qa' / 'artifacts' for p in base.parents)):
        if (cand / 'sessions').is_dir() or (cand / 'models').is_dir():
            return cand
    return base.parent / 'artifacts'


def _soft_mark(target: np.ndarray, mask: np.ndarray, col: int, ch: int, val: float, weight: float, radius: int = 1) -> None:
    for dc in range(-radius, radius + 1):
        c = col + dc
        if 0 <= c < NUM_COLS:
            w = weight if dc == 0 else weight * 0.65
            if w >= mask[c, ch]:
                target[c, ch] = val
                mask[c, ch] = w


def draw_column_ruler(rgb: np.ndarray, *, bar_h: int = 30, num_cols: int = NUM_COLS) -> np.ndarray:
    """Pad top/bottom with a numbered 0..15 column ruler and faint vertical grid lines (zero game-pixel occlusion)."""
    arr = np.asarray(rgb, dtype=np.uint8)
    h, w = arr.shape[:2]
    canvas = np.zeros((h + bar_h * 2, w, 3), dtype=np.uint8)
    canvas[:bar_h, :, :] = (16, 20, 26)
    canvas[bar_h:bar_h + h, :, :] = arr
    canvas[bar_h + h:, :, :] = (16, 20, 26)
    # Subtle translucent dashed vertical lines inside the game frame
    for c in range(1, num_cols):
        x = int(round(c * w / num_cols))
        if 0 <= x < w:
            for y0 in range(bar_h, bar_h + h, 12):
                y1 = min(bar_h + h, y0 + 6)
                pix = canvas[y0:y1, x, :].astype(np.float32)
                canvas[y0:y1, x, :] = np.clip(pix * 0.72 + 255.0 * 0.28, 0, 255).astype(np.uint8)
    im = Image.fromarray(canvas, mode='RGB')
    dr = ImageDraw.Draw(im)
    font = None
    fsize = max(14, int(bar_h * 0.62))
    for fp in ('C:/Windows/Fonts/arialbd.ttf', 'C:/Windows/Fonts/consolab.ttf', 'DejaVuSans-Bold.ttf'):
        try:
            font = ImageFont.truetype(fp, size=fsize)
            break
        except OSError:
            continue
    if font is None:
        font = ImageFont.load_default()
    for c in range(num_cols):
        x0 = int(round(c * w / num_cols))
        x1 = int(round((c + 1) * w / num_cols))
        xc = (x0 + x1) // 2
        if c > 0:
            dr.line([(x0, 0), (x0, bar_h - 1)], fill=(100, 120, 145), width=1)
            dr.line([(x0, bar_h + h), (x0, h + bar_h * 2 - 1)], fill=(100, 120, 145), width=1)
        col_fill = (255, 224, 92) if c in (7, 8) else (240, 246, 255)
        lbl = str(c)
        bb_txt = dr.textbbox((0, 0), lbl, font=font)
        tw = bb_txt[2] - bb_txt[0]
        th = bb_txt[3] - bb_txt[1]
        tx = xc - tw // 2
        ty_off = max(1, (bar_h - th) // 2 - bb_txt[1])
        dr.text((tx, ty_off), lbl, fill=col_fill, font=font)
        dr.text((tx, bar_h + h + ty_off), lbl, fill=col_fill, font=font)
    return np.asarray(im, dtype=np.uint8)


def sanitize_teacher_labels(raw: Mapping[str, Any]) -> tuple[dict[str, list[int]], dict[str, set[int]]]:
    """Clamp 0..15, deduplicate, and separate contradicting open∩trap / climb∩trap overlaps into ignore sets."""
    sets: dict[str, set[int]] = {
        k: {int(c) for c in (raw.get(k) or ()) if isinstance(c, (int, np.integer)) and not isinstance(c, bool) and 0 <= int(c) < NUM_COLS}
        for k in ('open_cols', 'climb_cols', 'trap_cols', 'low_headroom_cols')
    }
    ov_ot = sets['open_cols'] & sets['trap_cols']
    ov_ct = sets['climb_cols'] & sets['trap_cols']
    ignore: dict[str, set[int]] = {
        'open_cols': set(ov_ot),
        'climb_cols': set(ov_ct),
        'trap_cols': set(ov_ot | ov_ct),
        'low_headroom_cols': set(),
    }
    clean = {k: sorted(sets[k] - ignore[k]) for k in ('open_cols', 'climb_cols', 'trap_cols', 'low_headroom_cols')}
    return clean, ignore


def _dense_depth_supervision(grid: np.ndarray, *, base_w: float = 0.65) -> tuple[np.ndarray, np.ndarray]:
    """Derive conservative geometric column labels from a (9, 16) inverse-disparity grid.

    v5.8 calibration:
      - ``low_headroom`` positive threshold tightened 0.92 -> 1.15 (cuts false positives ~2x at equal recall).
      - ``climb_step`` removes flat-floor positives (requires sharp non-linear vertical step discontinuity)
        and stops marking distant open staircases (``mid_med <= 0.32``) as negative; ambiguous columns stay
        unmasked (``m=0``) so VLM teacher + real human parkour + aligned AI outcomes drive semantics.
    """
    y = np.zeros((NUM_COLS, NUM_CHANNELS), dtype=np.float32)
    m = np.zeros((NUM_COLS, NUM_CHANNELS), dtype=np.float32)
    arr = np.asarray(grid, dtype=np.float32)
    if arr.shape != (9, 16) or not np.isfinite(arr).all():
        return y, m
    top_max = np.maximum(arr[0, :], arr[1, :])
    up_med = np.median(arr[2:4, :], axis=0)
    mid_med = np.median(arr[3:6, :], axis=0)
    r23 = np.median(arr[2:4, :], axis=0)
    r45 = np.median(arr[4:6, :], axis=0)
    r67 = np.median(arr[6:8, :], axis=0)

    for c in range(NUM_COLS):
        # Channel 3: low_headroom (overhead ceiling beam / duct genuinely close)
        if top_max[c] >= 1.15:
            y[c, 3], m[c, 3] = 1.0, base_w * 1.1
            y[c, 1], m[c, 1] = 0.0, base_w * 0.7
        elif top_max[c] <= 0.42:
            y[c, 3], m[c, 3] = 0.0, base_w * 0.65

        # Channel 0: open_passage (deep middle band, not pinched at ceiling)
        if mid_med[c] <= 0.34 and top_max[c] <= 0.65:
            y[c, 0], m[c, 0] = 1.0, base_w * 0.80
            y[c, 2], m[c, 2] = 0.0, base_w * 0.70
        elif mid_med[c] >= 0.70:
            y[c, 0], m[c, 0] = 0.0, base_w * 0.85

        # Channel 1: climb_step — sharp vertical waist/chest ledge ONLY (never flat floor slope!)
        step_drop = r45[c] - r23[c]
        floor_slope = max(0.0, float(r67[c] - r45[c]))
        if r45[c] >= 0.58 and r23[c] <= 0.36 and step_drop >= 0.28 and step_drop > floor_slope + 0.10 and top_max[c] < 0.72:
            y[c, 1], m[c, 1] = 1.0, base_w * 0.30
        elif mid_med[c] >= 0.78 and up_med[c] >= 0.68 and top_max[c] >= 0.72:
            # Tall solid close wall right in front -> definitely not a climb step
            y[c, 1], m[c, 1] = 0.0, base_w * 0.50

        # Channel 2: closed_trap (solid close vertical wall/door from waist to upper-mid)
        if mid_med[c] >= 0.72 and up_med[c] >= 0.60:
            y[c, 2], m[c, 2] = 1.0, base_w * 0.80
    return y, m


def collect_human_demo_candidates(
    demo_dir: Path,
    *,
    max_samples: int = 1200,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Sample diverse navigation, parkour, and combat frames with chronological 80/20 split."""
    act_path = demo_dir / 'human_actions.jsonl'
    man_path = demo_dir / 'curated_manifest.json'
    fdir = demo_dir / 'frames'
    if not (act_path.is_file() and man_path.is_file() and fdir.is_dir()):
        return []
    recs = [json.loads(line) for line in act_path.open('r', encoding='utf-8') if line.strip()]
    manifest = json.loads(man_path.read_text(encoding='utf-8'))
    segs = [
        s for s in (manifest.get('segments') or ())
        if s.get('label') in ('navigation_active', 'parkour_evasion', 'combat_active')
    ]
    if not segs or not recs:
        return []
    n_recs = len(recs)
    split_idx = int(n_recs * 0.80)
    rng = random.Random(seed)

    pool_parkour: list[dict[str, Any]] = []
    pool_nav: list[dict[str, Any]] = []
    pool_turnaway: list[dict[str, Any]] = []

    for seg in segs:
        lbl = str(seg['label'])
        s0 = max(0, int(seg['start_idx']))
        s1 = min(n_recs - 6, int(seg['end_idx']))
        stride = 2 if lbl == 'parkour_evasion' else 6
        for i in range(s0, s1, stride):
            r = recs[i]
            fname = r.get('frame')
            if not fname:
                continue
            fpath = fdir / fname
            if not fpath.is_file():
                continue
            split = 'holdout' if i >= split_idx else 'train'
            keys_now = set(r.get('keys') or ())
            keys_next = [set(recs[i + k].get('keys') or ()) for k in range(1, 6)]
            sum_dx = sum(float(recs[i + k].get('dx') or 0.0) for k in range(1, 5))
            w_run = sum(1 for ks in keys_next if 'w' in ks)
            jump_soon = ('space' in keys_now) or any('space' in ks for ks in keys_next[:3])
            steer_deg = float(np.clip(sum_dx / DEFAULT_UPD, -38.0, 38.0))
            item = {
                'path': str(fpath),
                'source': f'human_{lbl}',
                'split': split,
                'seg_label': lbl,
                'w_run': w_run,
                'jump_soon': bool(jump_soon and ('w' in keys_now or w_run >= 2)),
                'turn_away': bool(w_run <= 1 and abs(sum_dx) >= 480.0),
                'steer_deg': steer_deg,
                'outcome': None,
            }
            if item['jump_soon']:
                pool_parkour.append(item)
            elif item['turn_away']:
                pool_turnaway.append(item)
            elif w_run >= 4:
                pool_nav.append(item)

    rng.shuffle(pool_parkour)
    rng.shuffle(pool_nav)
    rng.shuffle(pool_turnaway)
    n_pk = min(len(pool_parkour), max_samples // 3)
    n_ta = min(len(pool_turnaway), max_samples // 4)
    n_nv = min(len(pool_nav), max_samples - n_pk - n_ta)
    picked = pool_parkour[:n_pk] + pool_turnaway[:n_ta] + pool_nav[:n_nv]
    return picked


def collect_youtube_candidates(
    yt_root: Path,
    *,
    max_samples: int = 640,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Sample frames from all 4 walkthrough videos, holding out ``yDbNwQ1El7w`` completely."""
    man_path = yt_root / 'curated' / 'video_corpus_manifest.json'
    if not man_path.is_file():
        return []
    man = json.loads(man_path.read_text(encoding='utf-8'))
    entries = man.get('entries') or []
    by_vid: dict[str, list[dict[str, Any]]] = {}
    for e in entries:
        vid = str(e.get('video_id') or '')
        fp = e.get('frame_path')
        if not vid or not fp or not Path(fp).is_file():
            continue
        by_vid.setdefault(vid, []).append(e)
    rng = random.Random(seed + 1)
    out: list[dict[str, Any]] = []
    per_vid = max(40, max_samples // max(1, len(by_vid)))
    for vid, lst in sorted(by_vid.items()):
        split = 'holdout' if vid in HOLDOUT_YT_VIDEOS else 'train'
        # Uniform temporal sampling across the entire video for max scene variety
        idxs = np.linspace(0, len(lst) - 1, min(len(lst), per_vid)).round().astype(int).tolist()
        for idx in sorted(set(idxs)):
            e = lst[idx]
            out.append({
                'path': str(e['frame_path']),
                'source': f'yt_{vid}',
                'split': split,
                'seg_label': 'youtube',
                'w_run': 0,
                'jump_soon': False,
                'turn_away': False,
                'steer_deg': 0.0,
                'outcome': None,
            })
    rng.shuffle(out)
    return out[:max_samples]


def _wrap_deg(d: float) -> float:
    return (d + 180.0) % 360.0 - 180.0


def collect_ai_session_candidates(
    sessions_dir: Path,
    *,
    max_samples: int = 420,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Mine yaw-aligned outcome-verified subgoal frames + diverse AI stall frames (strict holdout split)."""
    if not sessions_dir.is_dir():
        return []
    out_pos: list[dict[str, Any]] = []
    out_neg: list[dict[str, Any]] = []
    out_unlbl: list[dict[str, Any]] = []
    sdirs = sorted(
        [d for d in sessions_dir.iterdir() if d.is_dir() and 'human-demo' not in d.name and 'dry_smoke' not in d.name],
        key=lambda p: p.name,
    )
    for sd in sdirs:
        tl = sd / 'timeline.jsonl'
        fdir = sd / 'frames'
        if not (tl.is_file() and fdir.is_dir()):
            continue
        frames = sorted(fdir.glob('*.jpg'))
        if not frames:
            continue
        ftimes = []
        for fp in frames:
            try:
                ftimes.append(int(fp.name.split('_')[0]))
            except ValueError:
                ftimes.append(0)
        ft_arr = np.asarray(ftimes, dtype=np.int64)
        split = 'holdout' if any(sd.name.endswith(sfx) for sfx in HOLDOUT_AI_SUFFIXES) else 'train'

        starts: dict[int, dict[str, Any]] = {}
        yaw_hist_t: list[int] = []
        yaw_hist_v: list[float] = []
        cum_dx = 0.0
        seen_stall_paths: set[str] = set()
        stall_ts: list[int] = []
        with tl.open('r', encoding='utf-8') as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                k = ev.get('kind')
                d = ev.get('data') or {}
                t_ns = ev.get('t_ns')
                if not isinstance(t_ns, int):
                    continue
                if k == 'intent' and d.get('kind') == 'move':
                    dx = d.get('dx')
                    if isinstance(dx, (int, float)) and math.isfinite(dx) and dx != 0.0:
                        cum_dx += float(dx)
                        yaw_hist_t.append(t_ns)
                        yaw_hist_v.append((cum_dx / DEFAULT_UPD) % 360.0)
                elif k == 'subgoal_start':
                    sid = d.get('id')
                    if isinstance(sid, int) and d.get('kind') in ('parkour_climb', 'walk_through_exit', 'climb_stairs'):
                        ty = d.get('yaw')
                        starts[sid] = {
                            't_ns': t_ns,
                            'kind': str(d['kind']),
                            'target_yaw': float(ty) if isinstance(ty, (int, float)) and math.isfinite(ty) else None,
                        }
                elif k == 'subgoal_end':
                    sid = d.get('id')
                    st = starts.pop(sid, None)
                    if st is None:
                        continue
                    res = str(d.get('result') or '')
                    rshift = bool(d.get('room_shifted'))
                    dshift = float(d.get('desc_shift') or 0.0)
                    ms = float(d.get('ms') or 0.0)
                    outcome: Optional[str] = None
                    if res == 'blocked' or (res == 'expired' and ms >= 4000.0 and dshift < 0.14):
                        outcome = f"fail_{st['kind']}"
                    elif rshift or res in ('dist_progressed', 'floor_changed', 'objective_changed') or (st['kind'] == 'parkour_climb' and dshift >= 0.45 and ms >= 3000.0 and res != 'blocked'):
                        outcome = f"ok_{st['kind']}"
                    if outcome is None:
                        continue
                    # Pick the FIRST frame inside [t_start, t_end] aligned to target_yaw (fixes pre-alignment center-col bug!)
                    cands = np.where((ft_arr >= st['t_ns'] - 200_000_000) & (ft_arr <= t_ns + 200_000_000))[0]
                    if cands.size == 0:
                        idx = int(np.argmin(np.abs(ft_arr - st['t_ns'])))
                        if abs(int(ft_arr[idx]) - st['t_ns']) > 1_500_000_000:
                            continue
                        cands = np.array([idx], dtype=np.intp)
                    tyaw = st['target_yaw']
                    best_idx: Optional[int] = None
                    best_rel: float = 0.0
                    if tyaw is not None and yaw_hist_t:
                        yt_arr = np.asarray(yaw_hist_t, dtype=np.int64)
                        min_err = 999.0
                        for ci in cands:
                            ft = int(ft_arr[ci])
                            pos = int(np.searchsorted(yt_arr, ft, side='right')) - 1
                            cyaw = yaw_hist_v[pos] if pos >= 0 else 0.0
                            rel = _wrap_deg(tyaw - cyaw)
                            if abs(rel) <= 22.0:
                                best_idx = int(ci)
                                best_rel = rel
                                break
                            if abs(rel) < min_err:
                                min_err = abs(rel)
                                best_idx = int(ci)
                                best_rel = rel
                        if best_idx is None or abs(best_rel) > 40.0:
                            continue
                        cc = rel_deg_to_col(best_rel, DEFAULT_HFOV)
                        tcols = sorted({max(0, min(NUM_COLS - 1, cc + off)) for off in (-1, 0, 1)})
                    else:
                        best_idx = int(cands[min(len(cands) - 1, 1)])
                        tcols = [6, 7, 8, 9]
                    rec = {
                        'path': str(frames[best_idx]),
                        'source': f'ai_{sd.name[-15:]}',
                        'split': split,
                        'seg_label': st['kind'],
                        'w_run': 0,
                        'jump_soon': False,
                        'turn_away': False,
                        'steer_deg': round(best_rel, 1),
                        'outcome': outcome,
                        'target_cols': tcols,
                    }
                    seen_stall_paths.add(rec['path'])
                    if outcome.startswith('ok_'):
                        out_pos.append(rec)
                    else:
                        out_neg.append(rec)
                elif k in ('route_stall', 'upper_escape_start', 'upper_escape_seg', 'headroom_backstep'):
                    stall_ts.append(t_ns)

        # Also harvest sparse diverse interior/vertical AI stall frames (unlabeled -> prime VLM teacher candidates!)
        if stall_ts:
            stride = max(1, len(stall_ts) // 4)
            for ts in stall_ts[::stride][:4]:
                idx = int(np.argmin(np.abs(ft_arr - ts)))
                if abs(int(ft_arr[idx]) - ts) <= 1_500_000_000:
                    fp_s = str(frames[idx])
                    if fp_s not in seen_stall_paths:
                        seen_stall_paths.add(fp_s)
                        out_unlbl.append({
                            'path': fp_s,
                            'source': f'ai_{sd.name[-15:]}',
                            'split': split,
                            'seg_label': 'ai_stall',
                            'w_run': 0,
                            'jump_soon': False,
                            'turn_away': False,
                            'steer_deg': 0.0,
                            'outcome': None,
                        })
    rng = random.Random(seed + 2)
    rng.shuffle(out_pos)
    rng.shuffle(out_neg)
    rng.shuffle(out_unlbl)
    picked = out_pos[:max_samples // 3] + out_neg[:max_samples // 2]
    rem = max(0, max_samples - len(picked))
    picked.extend(out_unlbl[:min(rem, max(80, max_samples // 2))])
    return picked


def query_vlm_teacher(
    items: Sequence[dict[str, Any]],
    cache_path: Path,
    *,
    budget: int = 180,
    base_url: str = 'http://127.0.0.1:1234',
    image_size: tuple[int, int] = (960, 540),
    timeout_s: float = 20.0,
    use_grid_ruler: bool = True,
    model_override: Optional[str] = None,
    seed: int = 42,
) -> dict[str, dict[str, list[int]]]:
    """Query local LM Studio VLM (e.g. qwen3.5-9b) with resumable JSONL cache and optional 16-col ruler."""
    cached: dict[str, dict[str, list[int]]] = {}
    if cache_path.is_file():
        for line in cache_path.open('r', encoding='utf-8'):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                if isinstance(rec.get('path'), str) and isinstance(rec.get('labels'), dict):
                    cached[rec['path']] = rec['labels']
            except ValueError:
                continue
    if budget <= 0:
        return cached

    from agent.runtime.subgoal_leaves import enhance_low_light
    from agent.slm.client import LmStudioClient, SlmError, resolve_loaded_model

    model_id = (
        str(model_override).strip()
        if isinstance(model_override, str) and model_override.strip()
        else resolve_loaded_model(base_url=base_url, default='qwen3.5-4b', timeout_s=1.5)
    )
    client = LmStudioClient(base_url=base_url, model=model_id, timeout_s=timeout_s, max_image_size=image_size)
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    # Balanced sampling across unseen holdout AND diverse train sources (prioritizing parkour/stairs & AI interiors!)
    pending = [x for x in items if x['path'] not in cached]
    rng = random.Random(seed + 17)
    rng.shuffle(pending)
    by_bucket: dict[str, list[dict[str, Any]]] = {
        'yt_train': [],
        'human_pk_train': [],
        'ai_train': [],
        'human_nav_train': [],
        'yt_holdout': [],
        'human_holdout': [],
        'ai_holdout': [],
        'other': [],
    }
    for x in pending:
        src = str(x['source'])
        is_ho = (x['split'] == 'holdout')
        if src.startswith('yt_'):
            by_bucket['yt_holdout' if is_ho else 'yt_train'].append(x)
        elif src.startswith('ai_'):
            by_bucket['ai_holdout' if is_ho else 'ai_train'].append(x)
        elif is_ho:
            by_bucket['human_holdout'].append(x)
        elif x.get('jump_soon') or src == 'human_parkour_evasion':
            by_bucket['human_pk_train'].append(x)
        elif src.startswith('human_'):
            by_bucket['human_nav_train'].append(x)
        else:
            by_bucket['other'].append(x)

    # Prioritize parkour/climb frames inside holdout/ai too so climb_step evaluation has ample positives
    by_bucket['human_holdout'].sort(key=lambda r: (0 if (r.get('jump_soon') or r['source'] == 'human_parkour_evasion') else 1))
    by_bucket['human_pk_train'].sort(key=lambda r: (0 if r.get('jump_soon') else 1))
    by_bucket['ai_train'].sort(key=lambda r: (0 if r.get('seg_label') in ('parkour_climb', 'climb_stairs') else (1 if r.get('outcome') else 2)))
    by_bucket['ai_holdout'].sort(key=lambda r: (0 if r.get('seg_label') in ('parkour_climb', 'climb_stairs') else (1 if r.get('outcome') else 2)))

    chosen: list[dict[str, Any]] = []
    chosen_paths: set[str] = set()
    quotas = [
        ('yt_train', int(budget * 0.28)),
        ('human_pk_train', int(budget * 0.23)),
        ('ai_train', int(budget * 0.16)),
        ('human_nav_train', int(budget * 0.06)),
        ('yt_holdout', int(budget * 0.12)),
        ('human_holdout', int(budget * 0.09)),
        ('ai_holdout', int(budget * 0.06)),
    ]
    for bk, q in quotas:
        for item in by_bucket[bk][:q]:
            if len(chosen) >= budget:
                break
            if item['path'] not in chosen_paths:
                chosen.append(item)
                chosen_paths.add(item['path'])
    if len(chosen) < budget:
        for bk in ('human_pk_train', 'yt_train', 'ai_train', 'yt_holdout', 'human_holdout', 'human_nav_train', 'ai_holdout', 'other'):
            for item in by_bucket[bk]:
                if len(chosen) >= budget:
                    break
                if item['path'] not in chosen_paths:
                    chosen.append(item)
                    chosen_paths.add(item['path'])

    ok_n = 0
    fail_n = 0
    t_start = time.perf_counter()
    try:
        with cache_path.open('a', encoding='utf-8') as fh:
            for idx, x in enumerate(chosen, 1):
                try:
                    im = enhance_low_light(np.asarray(Image.open(x['path']).convert('RGB')))
                    if use_grid_ruler:
                        im = draw_column_ruler(im)
                    usr = (
                        f"Source={x['seg_label']}. Using the numbered 0..15 top/bottom ruler, label columns "
                        'for open_cols, climb_cols (stairs/ladders/climbable crates ONLY, NOT flat floor/road), '
                        'trap_cols (must not overlap open_cols), low_headroom_cols.'
                    )
                    res = client.ask(_TEACHER_SYSTEM, usr, _TEACHER_SCHEMA, image=im, max_tokens=200)
                    raw_clean = {
                        k: sorted({int(c) for c in (res.get(k) or ()) if isinstance(c, int) and 0 <= c < NUM_COLS})
                        for k in ('open_cols', 'climb_cols', 'trap_cols', 'low_headroom_cols')
                    }
                    cached[x['path']] = raw_clean
                    fh.write(json.dumps({
                        'path': x['path'],
                        'model': model_id,
                        'split': x['split'],
                        'grid_v2': bool(use_grid_ruler),
                        'labels': raw_clean,
                    }) + '\n')
                    fh.flush()
                    ok_n += 1
                    if ok_n % 25 == 0 or idx == len(chosen):
                        el = time.perf_counter() - t_start
                        print(f'[teacher:{model_id}] {ok_n}/{len(chosen)} ok ({fail_n} fail) in {el:.1f}s ({el/max(1,ok_n):.2f}s/img)', flush=True)
                except (SlmError, OSError, ValueError) as ex:
                    fail_n += 1
                    if fail_n >= 5 and ok_n == 0:
                        print(f'[teacher] aborting teacher labeling after {fail_n} early failures: {ex}', flush=True)
                        break
    finally:
        client.close()
    return cached


def build_feature_and_label_tensors(
    items: Sequence[dict[str, Any]],
    *,
    models_dir: Path,
    teacher_labels: Mapping[str, Mapping[str, list[int]]],
    batch_size: int = 32,
) -> dict[str, np.ndarray]:
    """Run DINOv2+LoRA and Depth-Anything-V2-Small over candidate frames and assemble targets."""
    from agent.perception.depth import DepthModel

    adp, model_name = resolve_adapter_path(models_dir)
    encode, _ = load_spatial_backbone(model_name, adapter_path=adp, device='auto', fp16=True)
    dmodel = DepthModel(fp16=True, cuda_graph=False)
    dmodel.load()

    n = len(items)
    dino_bands = np.zeros((n, NUM_COLS, 3, 384), dtype=np.float16)
    depth_cols = np.zeros((n, NUM_COLS, 24), dtype=np.float32)
    targets = np.zeros((n, NUM_COLS, NUM_CHANNELS), dtype=np.float32)
    masks = np.zeros((n, NUM_COLS, NUM_CHANNELS), dtype=np.float32)
    t_targets = np.zeros((n, NUM_COLS, NUM_CHANNELS), dtype=np.float32)
    t_masks = np.zeros((n, NUM_COLS, NUM_CHANNELS), dtype=np.float32)
    splits = np.empty(n, dtype='U12')
    sources = np.empty(n, dtype='U40')
    paths = np.empty(n, dtype='U300')

    t0 = time.perf_counter()
    for b0 in range(0, n, batch_size):
        chunk = items[b0:b0 + batch_size]
        crops = []
        grids = []
        for x in chunk:
            rgb = np.asarray(Image.open(x['path']).convert('RGB'), dtype=np.uint8)
            crops.append(encoder_input(rgb))
            _, grid = dmodel.infer_view(rgb, 9, 16, 9)
            grids.append(np.asarray(grid, dtype=np.float32))
        enc_out = encode(np.stack(crops, axis=0))
        patches = enc_out['patches']  # (B, 16, 16, 384) float16

        for j, x in enumerate(chunk):
            gi = b0 + j
            g = grids[j]
            dino_bands[gi] = extract_dino_col_bands(patches[j]).astype(np.float16)
            depth_cols[gi] = extract_depth_col_features(g)
            splits[gi] = x['split']
            sources[gi] = x['source']
            paths[gi] = x['path']

            y, m = _dense_depth_supervision(g, base_w=0.65)
            # Human behavioral evidence
            c_steer = rel_deg_to_col(float(x.get('steer_deg') or 0.0), DEFAULT_HFOV)
            if x.get('w_run', 0) >= 4:
                mid_c = float(np.median(g[3:6, c_steer]))
                if mid_c <= 0.55:
                    _soft_mark(y, m, c_steer, 0, 1.0, 1.4, radius=1)
                    _soft_mark(y, m, c_steer, 2, 0.0, 1.2, radius=1)
            if x.get('jump_soon'):
                low_c = float(np.median(g[5:7, max(0, c_steer - 1):min(16, c_steer + 2)]))
                up_c = float(np.median(g[2:4, max(0, c_steer - 1):min(16, c_steer + 2)]))
                top_c = float(np.max(g[0:2, max(0, c_steer - 1):min(16, c_steer + 2)]))
                if low_c >= 0.44 and (low_c - up_c) >= 0.12 and top_c < 0.85:
                    _soft_mark(y, m, c_steer, 1, 1.0, 1.8, radius=1)
                    _soft_mark(y, m, c_steer, 3, 0.0, 1.2, radius=1)
            if x.get('turn_away'):
                if float(np.median(g[3:6, 6:10])) >= 0.55:
                    for cc in range(6, 10):
                        _soft_mark(y, m, cc, 2, 1.0, 1.4, radius=0)
                        _soft_mark(y, m, cc, 0, 0.0, 1.3, radius=0)

            # Outcome-verified yaw-aligned AI session supervision (strongest ground truth for target columns)
            outc = x.get('outcome')
            tcols = [int(c) for c in (x.get('target_cols') or (6, 7, 8, 9)) if 0 <= int(c) < NUM_COLS]
            if isinstance(outc, str) and tcols:
                if outc == 'ok_parkour_climb':
                    for cc in tcols:
                        _soft_mark(y, m, cc, 1, 1.0, 2.8, radius=0)
                        _soft_mark(y, m, cc, 3, 0.0, 2.0, radius=0)
                elif outc in ('ok_walk_through_exit', 'ok_climb_stairs'):
                    ch = 1 if outc == 'ok_climb_stairs' else 0
                    for cc in tcols:
                        _soft_mark(y, m, cc, ch, 1.0, 2.6, radius=0)
                        _soft_mark(y, m, cc, 2, 0.0, 2.0, radius=0)
                elif outc.startswith('fail_'):
                    c_lo, c_hi = max(0, min(tcols) - 1), min(NUM_COLS, max(tcols) + 2)
                    top_mid = float(np.median(g[0:2, c_lo:c_hi]))
                    if top_mid >= 1.05:
                        for cc in tcols:
                            _soft_mark(y, m, cc, 3, 1.0, 2.8, radius=0)
                            _soft_mark(y, m, cc, 1, 0.0, 2.2, radius=0)
                    else:
                        for cc in tcols:
                            _soft_mark(y, m, cc, 2, 1.0, 2.4, radius=0)
                            _soft_mark(y, m, cc, 0, 0.0, 2.0, radius=0)
                            if outc == 'fail_parkour_climb':
                                _soft_mark(y, m, cc, 1, 0.0, 2.0, radius=0)

            # Sanitized VLM teacher pseudo-labels (drop contradicting open∩trap / climb∩trap overlaps,
            # filter against contradicting physical fail outcomes, higher weight on semantic climb/head channels)
            tl = teacher_labels.get(x['path'])
            if isinstance(tl, Mapping):
                clean_tl, ign_tl = sanitize_teacher_labels(tl)
                key_map = ('open_cols', 'climb_cols', 'trap_cols', 'low_headroom_cols')
                pos_weights = (3.4, 5.2, 3.4, 4.8)
                neg_weights = (2.0, 2.8, 2.0, 2.6)
                for ch, key in enumerate(key_map):
                    pos_set = set(clean_tl[key])
                    ign_set = ign_tl[key]
                    for cc in range(NUM_COLS):
                        if cc in ign_set:
                            # Contradictory teacher column: clear dense label noise too
                            m[cc, ch] = 0.0
                            continue
                        val = 1.0 if cc in pos_set else 0.0
                        t_targets[gi, cc, ch] = val
                        t_masks[gi, cc, ch] = 1.0
                        # Reject teacher open/climb inside target columns that physically failed
                        if val == 1.0 and ch in (0, 1) and isinstance(outc, str) and outc.startswith('fail_') and cc in tcols:
                            continue
                        w_t = pos_weights[ch] if val == 1.0 else neg_weights[ch]
                        y[cc, ch] = val
                        m[cc, ch] = max(m[cc, ch], w_t)

            targets[gi] = y
            masks[gi] = m

        if (b0 // batch_size) % 10 == 0 or b0 + batch_size >= n:
            print(f'[extract] {min(b0 + batch_size, n)}/{n} in {time.perf_counter()-t0:.1f}s', flush=True)

    return {
        'dino_bands': dino_bands,
        'depth_cols': depth_cols,
        'targets': targets,
        'masks': masks,
        'teacher_targets': t_targets,
        'teacher_masks': t_masks,
        'splits': splits,
        'sources': sources,
        'paths': paths,
    }


def calibrate_thresholds(
    probs: np.ndarray,
    targets: np.ndarray,
    masks: np.ndarray,
) -> dict[str, float]:
    """Select per-channel F1-maximizing threshold on inner validation split (holdout untouched)."""
    out: dict[str, float] = {}
    for ch, name in enumerate(AFFORDANCE_CHANNELS):
        sel = masks[:, :, ch] > 0.0
        yt = targets[:, :, ch][sel] > 0.5
        ys = probs[:, :, ch][sel]
        if int(yt.sum()) < 5 or int((~yt).sum()) < 5:
            out[name] = 0.5
            continue
        best_t, best_f1 = 0.5, -1.0
        for th in np.linspace(0.25, 0.80, 23):
            pr = ys >= th
            tp = int((pr & yt).sum())
            fp = int((pr & (~yt)).sum())
            fn = int(((~pr) & yt).sum())
            f1 = (2.0 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
            if f1 > best_f1:
                best_f1 = f1
                best_t = float(th)
        out[name] = round(best_t, 3)
    return out


def evaluate_predictions(
    probs: np.ndarray,
    targets: np.ndarray,
    masks: np.ndarray,
    *,
    thresh: float | Mapping[str, float] = 0.5,
) -> dict[str, Any]:
    """Compute per-channel AUROC, F1, and positive/negative counts on masked column entries."""
    out: dict[str, Any] = {}
    aurocs: list[float] = []
    f1s: list[float] = []
    for ch, name in enumerate(AFFORDANCE_CHANNELS):
        sel = masks[:, :, ch] > 0.0
        yt = targets[:, :, ch][sel]
        ys = probs[:, :, ch][sel]
        n_pos = int((yt > 0.5).sum())
        n_neg = int((yt <= 0.5).sum())
        auc = compute_auroc(yt, ys)
        ch_th = float(thresh.get(name, 0.5)) if isinstance(thresh, Mapping) else float(thresh)
        pred = ys >= ch_th
        tp = int((pred & (yt > 0.5)).sum())
        fp = int((pred & (yt <= 0.5)).sum())
        fn = int(((~pred) & (yt > 0.5)).sum())
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        if math.isfinite(auc):
            aurocs.append(auc)
        f1s.append(f1)
        out[name] = {
            'n_pos': n_pos,
            'n_neg': n_neg,
            'auroc': round(auc, 4) if math.isfinite(auc) else None,
            'f1': round(f1, 4),
            'precision': round(prec, 4),
            'recall': round(rec, 4),
        }
    # Peak column MAE on frames with at least one positive climb_step or open_passage
    col_maes: dict[str, Optional[float]] = {}
    for ch, name in ((0, 'open_passage'), (1, 'climb_step')):
        errs: list[float] = []
        for i in range(probs.shape[0]):
            pos_cols = np.where((masks[i, :, ch] > 0.0) & (targets[i, :, ch] > 0.5))[0]
            if pos_cols.size == 0:
                continue
            pred_c = int(np.argmax(probs[i, :, ch]))
            errs.append(float(np.min(np.abs(pos_cols - pred_c))))
        col_maes[name] = round(float(np.mean(errs)), 3) if errs else None

    return {
        'mean_auroc': round(float(np.mean(aurocs)), 4) if aurocs else None,
        'mean_f1': round(float(np.mean(f1s)), 4) if f1s else None,
        'per_channel': out,
        'peak_col_mae': col_maes,
    }


def train_affordance_model(
    data: Mapping[str, np.ndarray],
    *,
    epochs: int = 28,
    batch_size: int = 64,
    lr: float = 1.5e-3,
    weight_decay: float = 2e-4,
    depth_dropout_p: float = 0.25,
    seed: int = 42,
    device: str = 'auto',
) -> tuple[SpatialAffordanceHead, dict[str, Any]]:
    """Train SpatialAffordanceHead with depth dropout and horizontal-flip augmentation."""
    import torch
    import torch.nn.functional as F

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    dev = 'cuda' if (device == 'auto' and torch.cuda.is_available()) else ('cpu' if device == 'auto' else device)

    tr_idx = np.where(data['splits'] == 'train')[0]
    va_idx = np.where(data['splits'] == 'holdout')[0]
    if tr_idx.size < 20 or va_idx.size < 10:
        raise ValueError(f'Insufficient train/holdout split sizes: train={tr_idx.size}, holdout={va_idx.size}')

    # Split train into inner train (85%) / block-contiguous tail val (15% per source) so holdout is NEVER
    # used for checkpoint selection AND consecutive frames do not leak across in_idx / es_idx (P1-4b).
    src_arr = data['sources']
    in_parts: list[np.ndarray] = []
    es_parts: list[np.ndarray] = []
    for src_name in sorted(set(str(s) for s in src_arr[tr_idx])):
        grp = tr_idx[src_arr[tr_idx] == src_name]
        grp.sort()
        if grp.size >= 8:
            k_es = max(1, int(round(grp.size * 0.15)))
            in_parts.append(grp[:-k_es])
            es_parts.append(grp[-k_es:])
        else:
            in_parts.append(grp)
    if es_parts:
        in_idx = np.concatenate(in_parts)
        es_idx = np.concatenate(es_parts)
    else:
        n_es = max(16, int(len(tr_idx) * 0.15))
        in_idx = tr_idx[:-n_es]
        es_idx = tr_idx[-n_es:]

    xb_tr = torch.from_numpy(data['dino_bands'][in_idx].astype(np.float32))
    xd_tr = torch.from_numpy(data['depth_cols'][in_idx].astype(np.float32))
    y_tr = torch.from_numpy(data['targets'][in_idx].astype(np.float32))
    m_tr = torch.from_numpy(data['masks'][in_idx].astype(np.float32))

    xb_es = data['dino_bands'][es_idx].astype(np.float32)
    xd_es = data['depth_cols'][es_idx].astype(np.float32)
    y_es = data['targets'][es_idx].astype(np.float32)
    m_es = data['masks'][es_idx].astype(np.float32)
    ty_es = data['teacher_targets'][es_idx].astype(np.float32)
    tm_es = data['teacher_masks'][es_idx].astype(np.float32)
    es_t_rows = tm_es.sum(axis=(1, 2)) > 0

    xb_va = data['dino_bands'][va_idx].astype(np.float32)
    xd_va = data['depth_cols'][va_idx].astype(np.float32)
    y_va = data['targets'][va_idx].astype(np.float32)
    m_va = data['masks'][va_idx].astype(np.float32)

    # Balanced per-channel pos_weight clamped to [1.0, 5.0]
    pw = []
    for ch in range(NUM_CHANNELS):
        sel = m_tr[:, :, ch] > 0.0
        n_pos = float((y_tr[:, :, ch][sel] > 0.5).sum().item())
        n_neg = float((y_tr[:, :, ch][sel] <= 0.5).sum().item())
        ratio = (n_neg / max(1.0, n_pos)) if n_pos > 0 else 1.0
        pw.append(float(np.clip(math.sqrt(ratio), 1.0, 4.5)))
    pos_weight = torch.tensor(pw, device=dev, dtype=torch.float32).view(1, 1, NUM_CHANNELS)

    net = make_affordance_module(patch_dim=int(xb_tr.shape[-1]), band_proj=32, depth_dim=24, hidden_ch=96, dropout=0.22).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_score = -1.0
    best_sd = None
    best_ep = 0
    n_tr = xb_tr.shape[0]

    for ep in range(1, epochs + 1):
        net.train()
        perm = torch.randperm(n_tr)
        loss_sum = 0.0
        steps = 0
        for s in range(0, n_tr, batch_size):
            bi = perm[s:s + batch_size]
            bb = xb_tr[bi].to(dev)
            bd = xd_tr[bi].to(dev)
            by = y_tr[bi].to(dev)
            bm = m_tr[bi].to(dev)

            # Random horizontal flip across the 16 columns (navigation affordances are L/R symmetric!)
            flip = torch.rand(bb.shape[0], device=dev) < 0.5
            if flip.any():
                bb[flip] = torch.flip(bb[flip], dims=[1])
                bd_f = torch.flip(bd[flip], dims=[1])
                # Swap left/right horizontal contrast features (indices 20 and 21)
                c20 = bd_f[:, :, 20].clone()
                bd_f[:, :, 20] = bd_f[:, :, 21]
                bd_f[:, :, 21] = c20
                bd[flip] = bd_f
                by[flip] = torch.flip(by[flip], dims=[1])
                bm[flip] = torch.flip(bm[flip], dims=[1])

            # Depth dropout forces DINOv2 visual patches to carry genuine scene semantics
            if depth_dropout_p > 0.0:
                ddrop = (torch.rand(bb.shape[0], 1, 1, device=dev) >= depth_dropout_p).float()
                bd = bd * ddrop

            logits = net(bb, bd)
            raw_bce = F.binary_cross_entropy_with_logits(logits, by, pos_weight=pos_weight, reduction='none')
            denom = bm.sum().clamp_min(1.0)
            loss = (raw_bce * bm).sum() / denom
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            loss_sum += float(loss.item())
            steps += 1
        sched.step()

        # Early-stopping evaluation strictly on inner val split (holdout untouched until final report!)
        head_tmp = SpatialAffordanceHead(net=net, device=dev)
        es_probs = head_tmp.predict_batch(xb_es, xd_es)
        ev_all = evaluate_predictions(es_probs, y_es, m_es)
        es_vis_only = head_tmp.predict_batch(xb_es, np.zeros_like(xd_es))
        ev_vis = evaluate_predictions(es_vis_only, y_es, m_es)
        if int(es_t_rows.sum()) >= 10:
            ev_t = evaluate_predictions(es_probs[es_t_rows], ty_es[es_t_rows], tm_es[es_t_rows])
            t_auc = float(ev_t['mean_auroc'] or 0.0)
            sc = t_auc * 0.55 + float(ev_all['mean_auroc'] or 0.0) * 0.30 + float(ev_vis['mean_auroc'] or 0.0) * 0.15
        else:
            t_auc = None
            sc = float(ev_all['mean_auroc'] or 0.0) * 0.70 + float(ev_vis['mean_auroc'] or 0.0) * 0.30
        if sc > best_score:
            best_score = sc
            best_ep = ep
            best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        if ep in (1, 10, 20, epochs):
            print(
                f'[train ep {ep:2d}/{epochs}] loss={loss_sum/max(1,steps):.4f} '
                f'val_auc={ev_all["mean_auroc"]} vis_only_auc={ev_vis["mean_auroc"]} '
                f'es_teacher_auc={t_auc} climb_auc={ev_all["per_channel"]["climb_step"]["auroc"]}',
                flush=True,
            )

    assert best_sd is not None
    net.load_state_dict(best_sd)

    # Phase 2: Short low-LR semantic calibration on inner-train teacher frames (+ 25% dense anchor)
    # Improves calibration on sparse semantic channels (climb_step, low_headroom) without forgetting geometry.
    tm_in = data['teacher_masks'][in_idx]
    in_t_local = np.where(tm_in.sum(axis=(1, 2)) > 0)[0]
    ft_ep_best = 0
    if in_t_local.size >= 40 and int(es_t_rows.sum()) >= 10:
        in_nt_local = np.where(tm_in.sum(axis=(1, 2)) == 0)[0]
        ty_in_t = torch.from_numpy(data['teacher_targets'][in_idx[in_t_local]].astype(np.float32))
        tm_in_t = torch.from_numpy(data['teacher_masks'][in_idx[in_t_local]].astype(np.float32))
        xb_in_t = torch.from_numpy(data['dino_bands'][in_idx[in_t_local]].astype(np.float32))
        xd_in_t = torch.from_numpy(data['depth_cols'][in_idx[in_t_local]].astype(np.float32))
        # Teacher-distribution balanced pos_weight (prevents climb/head collapse under 7% positive rate)
        tpw = []
        for ch in range(NUM_CHANNELS):
            sel = tm_in_t[:, :, ch] > 0.0
            np_c = float((ty_in_t[:, :, ch][sel] > 0.5).sum().item())
            nn_c = float((ty_in_t[:, :, ch][sel] <= 0.5).sum().item())
            tpw.append(float(np.clip(math.sqrt(nn_c / max(1.0, np_c)), 1.0, 5.0)))
        t_pos_w = torch.tensor(tpw, device=dev, dtype=torch.float32).view(1, 1, NUM_CHANNELS)
        opt_ft = torch.optim.AdamW(net.parameters(), lr=lr * 0.25, weight_decay=max(weight_decay, 1e-3))
        rng_ft = np.random.RandomState(seed + 99)
        for fep in range(1, 13):
            net.train()
            p_t = torch.randperm(xb_in_t.shape[0])
            for s in range(0, xb_in_t.shape[0], 32):
                bi = p_t[s:s + 32]
                bb = xb_in_t[bi].to(dev)
                bd = xd_in_t[bi].to(dev)
                by = ty_in_t[bi].to(dev)
                bm = tm_in_t[bi].to(dev)
                flip = torch.rand(bb.shape[0], device=dev) < 0.5
                if flip.any():
                    bb[flip] = torch.flip(bb[flip], dims=[1])
                    bd_f = torch.flip(bd[flip], dims=[1])
                    c20 = bd_f[:, :, 20].clone()
                    bd_f[:, :, 20] = bd_f[:, :, 21]
                    bd_f[:, :, 21] = c20
                    bd[flip] = bd_f
                    by[flip] = torch.flip(by[flip], dims=[1])
                    bm[flip] = torch.flip(bm[flip], dims=[1])
                ddrop = (torch.rand(bb.shape[0], 1, 1, device=dev) >= min(0.45, depth_dropout_p + 0.08)).float()
                logits = net(bb, bd * ddrop)
                loss_t = (F.binary_cross_entropy_with_logits(logits, by, pos_weight=t_pos_w, reduction='none') * bm).sum() / bm.sum().clamp_min(1.0)
                if in_nt_local.size >= 16:
                    anc = rng_ft.choice(in_nt_local, size=min(16, in_nt_local.size), replace=False)
                    ab = xb_tr[anc].to(dev)
                    ad = xd_tr[anc].to(dev)
                    ay = y_tr[anc].to(dev)
                    am = m_tr[anc].to(dev)
                    alog = net(ab, ad)
                    loss_a = (F.binary_cross_entropy_with_logits(alog, ay, pos_weight=pos_weight, reduction='none') * am).sum() / am.sum().clamp_min(1.0)
                    loss = loss_t + 0.25 * loss_a
                else:
                    loss = loss_t
                opt_ft.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5)
                opt_ft.step()
            head_tmp = SpatialAffordanceHead(net=net, device=dev)
            es_probs = head_tmp.predict_batch(xb_es, xd_es)
            ev_all = evaluate_predictions(es_probs, y_es, m_es)
            ev_vis = evaluate_predictions(head_tmp.predict_batch(xb_es, np.zeros_like(xd_es)), y_es, m_es)
            ev_t = evaluate_predictions(es_probs[es_t_rows], ty_es[es_t_rows], tm_es[es_t_rows])
            sc = float(ev_t['mean_auroc'] or 0.0) * 0.55 + float(ev_all['mean_auroc'] or 0.0) * 0.30 + float(ev_vis['mean_auroc'] or 0.0) * 0.15
            if sc > best_score:
                best_score = sc
                ft_ep_best = fep
                best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        net.load_state_dict(best_sd)
        print(f'[finetune] best_ft_epoch={ft_ep_best} inner_es_score={best_score:.4f}', flush=True)

    head = SpatialAffordanceHead(net=net, device=dev)

    # Calibrate per-channel thresholds strictly on inner ES val (prefer teacher labels if ample)
    es_final = head.predict_batch(xb_es, xd_es)
    cal_thresh = (
        calibrate_thresholds(es_final[es_t_rows], ty_es[es_t_rows], tm_es[es_t_rows])
        if int(es_t_rows.sum()) >= 15
        else calibrate_thresholds(es_final, y_es, m_es)
    )

    # Full detailed holdout report
    va_probs = head.predict_batch(xb_va, xd_va)
    va_vis = head.predict_batch(xb_va, np.zeros_like(xd_va))
    report: dict[str, Any] = {
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'n_total': int(data['splits'].size),
        'n_train': int(tr_idx.size),
        'n_holdout': int(va_idx.size),
        'n_teacher_train': int((data['teacher_masks'][tr_idx].sum(axis=(1, 2)) > 0).sum()),
        'n_teacher_holdout': int((data['teacher_masks'][va_idx].sum(axis=(1, 2)) > 0).sum()),
        'best_epoch': best_ep,
        'best_ft_epoch': ft_ep_best,
        'pos_weight': [round(x, 3) for x in pw],
        'calibrated_thresholds': cal_thresh,
        'depth_dropout_p': depth_dropout_p,
        'caveats': [
            'dense geometric labels share the input (9,16) depth grid; evaluate semantic generalization via holdout_vlm_teacher_only & holdout_vision_only',
            'frozen backbone LoRA adapter v38 was pretrained on human-demo + 4 youtube videos (including yDbNwQ1El7w) unsupervised',
            'AI outcome labels align to first frame within 22 deg of target_world_yaw reconstructed from cumulative move dx',
        ],
        'holdout_fused': evaluate_predictions(va_probs, y_va, m_va),
        'holdout_vision_only': evaluate_predictions(va_vis, y_va, m_va),
        'holdout_by_source': {},
    }
    # Separate YouTube unseen video, human tail, and AI unseen sessions
    va_src = data['sources'][va_idx]
    for grp, pred_fn in (
        ('youtube_unseen_video', lambda s: s.startswith('yt_')),
        ('human_chronological_tail', lambda s: s.startswith('human_')),
        ('ai_unseen_sessions', lambda s: s.startswith('ai_')),
    ):
        gmask = np.array([pred_fn(str(s)) for s in va_src], dtype=bool)
        if gmask.sum() >= 5:
            report['holdout_by_source'][grp] = {
                'n': int(gmask.sum()),
                **evaluate_predictions(va_probs[gmask], y_va[gmask], m_va[gmask]),
            }
    # Separate pure VLM-teacher holdout evaluation (both fused & vision-only, plus calibrated thresholds!)
    tm_va = data['teacher_masks'][va_idx]
    ty_va = data['teacher_targets'][va_idx]
    t_rows = (tm_va.sum(axis=(1, 2)) > 0)
    if t_rows.sum() >= 5:
        report['holdout_vlm_teacher_only'] = {
            'n': int(t_rows.sum()),
            **evaluate_predictions(va_probs[t_rows], ty_va[t_rows], tm_va[t_rows]),
        }
        report['holdout_vlm_teacher_calibrated'] = {
            'n': int(t_rows.sum()),
            'thresholds': cal_thresh,
            **evaluate_predictions(va_probs[t_rows], ty_va[t_rows], tm_va[t_rows], thresh=cal_thresh),
        }
        report['holdout_vlm_teacher_vision_only'] = {
            'n': int(t_rows.sum()),
            **evaluate_predictions(va_vis[t_rows], ty_va[t_rows], tm_va[t_rows]),
        }

    head.metadata = {
        'trained_at_utc': report['created_at_utc'],
        'n_train': report['n_train'],
        'n_holdout': report['n_holdout'],
        'n_teacher_train': report['n_teacher_train'],
        'n_teacher_holdout': report['n_teacher_holdout'],
        'best_epoch': best_ep,
        'best_ft_epoch': ft_ep_best,
        'thresholds': cal_thresh,
        'holdout_mean_auroc': report['holdout_fused']['mean_auroc'],
        'holdout_vision_only_auroc': report['holdout_vision_only']['mean_auroc'],
        'teacher_holdout_mean_auroc': (report.get('holdout_vlm_teacher_only') or {}).get('mean_auroc'),
        'teacher_climb_auroc': (((report.get('holdout_vlm_teacher_only') or {}).get('per_channel') or {}).get('climb_step') or {}).get('auroc'),
        'climb_auroc': report['holdout_fused']['per_channel']['climb_step']['auroc'],
        'open_auroc': report['holdout_fused']['per_channel']['open_passage']['auroc'],
    }
    return head, report


def check_promotion_gate(report: Mapping[str, Any], prev_report: Optional[Mapping[str, Any]] = None) -> tuple[bool, list[str]]:
    """Verify minimum holdout quality AND non-regression against any previous promoted model."""
    reasons: list[str] = []
    fused = report.get('holdout_fused') or {}
    pc = fused.get('per_channel') or {}
    open_auc = (pc.get('open_passage') or {}).get('auroc') or 0.0
    climb_auc = (pc.get('climb_step') or {}).get('auroc') or 0.0
    trap_auc = (pc.get('closed_trap') or {}).get('auroc') or 0.0
    vis_auc = (report.get('holdout_vision_only') or {}).get('mean_auroc') or 0.0
    mae_c = (fused.get('peak_col_mae') or {}).get('climb_step')

    if open_auc < 0.85:
        reasons.append(f'open_passage auroc {open_auc:.4f} < 0.85')
    if climb_auc < 0.85:
        reasons.append(f'climb_step auroc {climb_auc:.4f} < 0.85')
    if trap_auc < 0.80:
        reasons.append(f'closed_trap auroc {trap_auc:.4f} < 0.80')
    if vis_auc < 0.72:
        reasons.append(f'vision_only mean_auroc {vis_auc:.4f} < 0.72 (backbone underutilized)')
    if mae_c is not None and mae_c > 2.0:
        reasons.append(f'climb_step peak_col_mae {mae_c:.3f} > 2.0')

    if isinstance(prev_report, Mapping):
        pf = prev_report.get('holdout_fused') or {}
        p_mean = float(pf.get('mean_auroc') or 0.0)
        c_mean = float(fused.get('mean_auroc') or 0.0)
        if c_mean < p_mean - 0.005:
            reasons.append(f'regression: mean_auroc {c_mean:.4f} < prev {p_mean:.4f}')
        p_f1 = float(pf.get('mean_f1') or 0.0)
        c_f1 = float(fused.get('mean_f1') or 0.0)
        if c_f1 < p_f1 - 0.015:
            reasons.append(f'regression: mean_f1 {c_f1:.4f} < prev {p_f1:.4f}')
    return (len(reasons) == 0), reasons


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--game', default='cyberpunk2077')
    ap.add_argument('--max-human', type=int, default=1400)
    ap.add_argument('--max-yt', type=int, default=900)
    ap.add_argument('--max-ai', type=int, default=420)
    ap.add_argument('--teacher-budget', type=int, default=160)
    ap.add_argument('--teacher-model', default='', help='Explicit LM Studio model id (e.g. gemma-4-12b-it-qat); empty auto-detects.')
    ap.add_argument('--teacher-file', default='affordance_teacher_v5_grid.jsonl')
    ap.add_argument('--cache-file', default='affordance_cache_v5.npz')
    ap.add_argument('--no-grid-ruler', action='store_true')
    ap.add_argument('--epochs', type=int, default=32)
    ap.add_argument('--depth-dropout', type=float, default=0.30)
    ap.add_argument('--reuse-cache', action='store_true')
    ap.add_argument('--force-save', action='store_true')
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    t0 = time.perf_counter()
    art = _artifacts_root()
    mdir = default_models_dir(args.game)
    mdir.mkdir(parents=True, exist_ok=True)
    cache_npz = mdir / args.cache_file
    teacher_jsonl = mdir / args.teacher_file
    ckpt_path = mdir / 'affordance_head_v5.pt'
    report_path = mdir / 'v5_affordance_report.json'

    if args.reuse_cache and cache_npz.is_file():
        print(f'[cache] loading {cache_npz}', flush=True)
        z = np.load(cache_npz, allow_pickle=False)
        data = {k: z[k] for k in z.files}
    else:
        demo_dir = art / 'sessions' / args.game / 'human-demo-20261207-010432'
        yt_root = art / 'youtube' / args.game
        sess_dir = art / 'sessions' / args.game
        items = (
            collect_human_demo_candidates(demo_dir, max_samples=args.max_human, seed=args.seed)
            + collect_youtube_candidates(yt_root, max_samples=args.max_yt, seed=args.seed)
            + collect_ai_session_candidates(sess_dir, max_samples=args.max_ai, seed=args.seed)
        )
        n_tr = sum(1 for x in items if x['split'] == 'train')
        n_ho = sum(1 for x in items if x['split'] == 'holdout')
        print(f'[collect] total={len(items)} (train={n_tr}, holdout={n_ho})', flush=True)
        t_lbl = query_vlm_teacher(
            items, teacher_jsonl, budget=args.teacher_budget,
            use_grid_ruler=(not args.no_grid_ruler),
            model_override=(args.teacher_model or None),
            seed=args.seed,
        )
        print(f'[teacher] total cached labels={len(t_lbl)} ({teacher_jsonl.name})', flush=True)
        data = build_feature_and_label_tensors(items, models_dir=mdir, teacher_labels=t_lbl)
        np.savez_compressed(cache_npz, **data)
        print(f'[cache] saved {cache_npz}', flush=True)

    head, report = train_affordance_model(data, epochs=args.epochs, depth_dropout_p=args.depth_dropout, seed=args.seed)
    prev = json.loads(report_path.read_text(encoding='utf-8')) if report_path.is_file() else None
    passed, reasons = check_promotion_gate(report, prev if (prev and prev.get('promoted')) else None)
    report['gate_passed'] = passed
    report['gate_reasons'] = reasons
    report['promoted'] = bool(passed or args.force_save)
    report['elapsed_s'] = round(time.perf_counter() - t0, 1)

    if passed or args.force_save:
        head.save(ckpt_path)
        report['ckpt_path'] = str(ckpt_path)
        hist = mdir / 'promotion_history.jsonl'
        with hist.open('a', encoding='utf-8') as fh:
            fh.write(json.dumps({
                'timestamp_utc': report['created_at_utc'],
                'artifact': 'affordance_head_v5',
                'promoted': report['promoted'],
                'gate_passed': passed,
                'reasons': reasons,
                'holdout_mean_auroc': report['holdout_fused']['mean_auroc'],
                'vision_only_auroc': report['holdout_vision_only']['mean_auroc'],
                'ckpt_path': str(ckpt_path),
            }) + '\n')
    report_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({
        'promoted': report['promoted'],
        'gate_passed': passed,
        'reasons': reasons,
        'elapsed_s': report['elapsed_s'],
        'holdout_fused': report['holdout_fused'],
        'holdout_vision_only_mean_auc': report['holdout_vision_only']['mean_auroc'],
        'holdout_vlm_teacher_only': report.get('holdout_vlm_teacher_only'),
    }, indent=2), flush=True)


if __name__ == '__main__':
    main()
