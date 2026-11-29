"""화면 단서 채점(A2). 값싼 단서와 깊이 모델을 기존 녹화와 정답 로그로 채점하고 47 문서 §5 통과선과 대조한다.

정답 로그는 이 모듈과 arena_geom 안에서만 읽는다. 에이전트(runtime)는 import하지 않는다.
채점하는 것(회전 중 프레임은 뺀다):
1. 벽 근접(freespace.near_wall): 프레임 AUROC, 접근 구간별 접촉 전 멈춤률, 잘못 멈춤, stop 훑기와 제안.
2. 띠 열림: 깊이 모델(DepthModel + strips_from_disparity)과 값싼 단서(띠별 기울기)를 같은 정답으로 채점한다.
   띠의 정답은 arena_geom.strip_distances(띠마다 광선 5개 중 최댓값)다. open_min 훑기와 제안.
3. 문 규칙(freespace.door_blob): 정답은 "닫힌 문이 화면에 보인다"(화면 가로 광선 32개).
   10 m 너머에 보이는 문은 양성도 음성도 아닌 먼 문으로 따로 세어, 오탐에서 뺀 값(false_per_min_excl_far_door)도 낸다.
4. 안내 상자(freespace.prompt_present): 기준은 타임라인의 text_read(roi=prompt)다.

프레임 시간 간격이 10 Hz라 멈춤(연속 frames번)은 모든 프레임에 단서를 계산해 잰다(--cheap-step 기본 1).
깊이 모델과 띠 채점은 --step개마다 한 프레임에만 한다. 값싼 단서의 띠 채점도 같은 프레임에서 한다.

실행: qa 폴더에서
  python -m agent.eval.cue_eval --run <세션 폴더>:<truth.jsonl> [--run ...] --card <gamecard.json> --out <결과.json>
        [--step 6] [--cheap-step 1] [--no-depth]
시험: python -m unittest agent.tests.test_cue_eval
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from agent.eval import arena_geom
from agent.eval.arena_geom import ArenaGeometry, auroc, door_open_times, list_session_frames, load_truth, match_poses
from agent.perception import freespace
from agent.world.gamecard import GameCard

# ------------------------------------------------------------------ 상수

STRIPS = 16                       # 띠 수(카드의 depth.strips가 있으면 그 값)
NEAR_THRESHOLDS = (1.0, 1.5, 2.5)  # 벽 근접 AUROC의 정면 거리 문턱(m)
APPROACH_FAR_M = 4.0              # 접근 구간의 시작: 정면 자유 거리가 이보다 큼
APPROACH_NEAR_M = 0.8             # 접근 구간의 끝: 정면 자유 거리가 이보다 작음
FREE_WALK_M = 3.0                 # 잘못 멈춤을 세는 구간: 정면 자유 거리가 이보다 큼
STOP_GRID = tuple(round(0.50 + 0.05 * i, 2) for i in range(9))   # 0.50 .. 0.90
STOP_MIN_RATE = 0.90              # stop 제안의 멈춤률 하한
OPEN_MIN_GRID = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
OPEN_MIN_CURRENT = 0.5            # world/spatial.py Node의 open_min 기본값(47 §9)
OPEN_FAR_M = 4.0                  # "띠가 열려 있다"의 정답 문턱
DOOR_RAYS = 32                    # 문 정답에 화면 가로로 쏘는 광선 수
DOOR_MAX_M = 10.0                 # 문이 "보인다"로 치는 최대 거리
DOOR_HIT_TOL_M = 0.05             # 문 상자까지의 거리 <= 전체 자유 거리 + 이 값이면 문에 맞은 것
PROMPT_LEAD_S = 0.3               # 안내가 읽힌 시각 앞 이 안의 프레임이 양성
PROMPT_AWAY_S = 3.0               # 안내가 읽힌 시각에서 이보다 멀리 떨어진 프레임이 음성
GAP_FACTOR = 3.5                  # 프레임 간격 중앙값의 이 배수보다 벌어지면 시퀀스가 끊긴 것
PASS_PROMPT_FP = 0.01

# 47 문서 §5 통과선: 항목 -> (비교, 값, 설명)
PASS_LINES = {
    'near_wall_auroc_lt_1p5': ('ge', 0.90, '벽 근접 단서의 프레임 AUROC(d<1.5 m)'),
    'approach_stop_rate': ('ge', 0.90, '접근 구간별 접촉 전 멈춤률(카드의 stop·frames)'),
    'false_stop_per_30s': ('le', 1.0, '잘못 멈춤, 정면 3 m 넘는 시간 30초당 횟수'),
    'strip_open_auroc_depth': ('ge', 0.85, '띠 열림 AUROC(4 m 초과), 깊이 모델'),
    'strip_open_auroc_cheap': ('ge', 0.85, '띠 열림 AUROC(4 m 초과), 값싼 단서(비교용 같은 통과선)'),
    'door_recall_door1': ('ge', 0.90, '문 규칙 재현율(문 1이 10 m 안에 보일 때)'),
    'door_false_per_min': ('le', 1.0, '문 규칙 오탐 분당 횟수(상자 포함)'),
    'prompt_recall': ('ge', 0.95, '안내 상자 감지 재현율(OCR 기준)'),
    'prompt_false_rate': ('le', PASS_PROMPT_FP, '안내 상자 오탐(OCR 기준 음성 중 참의 비율)'),
}


# ------------------------------------------------------------------ 판정

def judge(value, op: str, line: float) -> str:
    """통과선 판정. value가 None이나 NaN이면 'NOT_RUN', 아니면 'pass'/'fail'. op는 'ge'(이상)나 'le'(이하)."""
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return 'NOT_RUN'
    if op == 'ge':
        return 'pass' if value >= line else 'fail'
    if op == 'le':
        return 'pass' if value <= line else 'fail'
    raise ValueError(f'알 수 없는 비교: {op}')


def verdicts(values: dict, ranges: Optional[dict] = None) -> dict:
    """{항목: 값} -> {항목: {value, line, op, verdict, desc[, run_range]}}. values에 없는 항목은 NOT_RUN."""
    out = {}
    for name, (op, line, desc) in PASS_LINES.items():
        v = values.get(name)
        row = {'value': v, 'line': line, 'op': op, 'verdict': judge(v, op, line), 'desc': desc}
        if ranges and name in ranges:
            row['run_range'] = ranges[name]
        out[name] = row
    return out


# ------------------------------------------------------------------ 시퀀스: 멈춤과 접근 구간

def seq_gap(t) -> float:
    """시퀀스가 끊겼다고 보는 시간 간격(s). 프레임 간격 중앙값의 GAP_FACTOR배. 프레임이 둘 미만이면 0.35."""
    t = np.asarray(t, dtype=np.float64)
    if len(t) < 2:
        return 0.35
    return float(np.median(np.diff(t))) * GAP_FACTOR


def frame_dt(t, gap_s: float) -> np.ndarray:
    """프레임마다 대표하는 시간(s). 다음 프레임까지의 간격이되 gap_s를 넘지 않는다. 마지막은 간격 중앙값."""
    t = np.asarray(t, dtype=np.float64)
    if len(t) == 0:
        return np.zeros(0)
    if len(t) == 1:
        return np.array([gap_s / GAP_FACTOR])
    dt = np.minimum(np.diff(t), gap_s)
    return np.append(dt, float(np.median(np.diff(t))))


def streak_lengths(score, t, stop: float, gap_s: float) -> np.ndarray:
    """프레임마다 'score >= stop'이 연속된 프레임 수. 시간이 gap_s보다 벌어지면 처음부터 센다."""
    out = np.zeros(len(score), dtype=np.int64)
    run = 0
    for i in range(len(score)):
        if i > 0 and t[i] - t[i - 1] > gap_s:
            run = 0
        run = run + 1 if score[i] >= stop else 0
        out[i] = run
    return out


def approach_segments(d, fwd, t, gap_s: float, far: float = APPROACH_FAR_M, near: float = APPROACH_NEAR_M):
    """접근 구간 [(시작 인덱스, 끝 인덱스)]. d는 정면 자유 거리(회전 중 등 정답이 없으면 NaN), fwd는 전진 키가 눌린 프레임.

    시작은 d가 far보다 큰 마지막 프레임이고, 끝은 그 뒤 처음 d가 near보다 작아진 프레임이다. 그 사이 모든 프레임이
    전진 중이고 정답이 있고 시간이 이어져야 한다(아니면 그 구간은 버린다)."""
    segs = []
    start = None
    for i in range(len(d)):
        if i > 0 and t[i] - t[i - 1] > gap_s:
            start = None
        if math.isnan(d[i]) or not fwd[i]:
            start = None
            continue
        if d[i] > far:
            start = i
        elif d[i] < near:
            if start is not None:
                segs.append((start, i))
            start = None
    return segs


def stop_tally(score, d, fwd, t, stop: float, frames: int, gap_s: Optional[float] = None) -> dict:
    """한 실행에서 stop·frames 조건의 멈춤을 센다.

    segments: 접근 구간마다 (끝 프레임에 닿기 전에 멈춤이 섰는가, 선 순간의 정면 거리 또는 None).
    멈춤이 선다 = score >= stop이 frames번 연속인 프레임. 구간 안에서 처음 선 프레임의 거리를 적는다(끝 프레임은 뺀다).
    false_stops: 정면 자유 거리가 FREE_WALK_M 넘는 프레임에서 멈춤 조건이 새로 선 횟수(연속 스트릭의 처음).
    free_s: 그런 프레임이 대표하는 시간(s)."""
    score, d, fwd, t = (np.asarray(a) for a in (score, d, fwd, t))
    if gap_s is None:
        gap_s = seq_gap(t)
    return fire_tally(fire_from_scores(score, t, stop, frames, gap_s), d, fwd, t, gap_s)


def fire_from_scores(score, t, thr: float, frames: int, gap_s: float) -> np.ndarray:
    """프레임마다 멈춤 조건이 서 있는가: score >= thr가 frames번 연속."""
    return streak_lengths(score, t, thr, gap_s) >= frames


def approach_outcomes(fire, d, fwd, t, gap_s: float):
    """접근 구간마다 (시작, 끝, 멈춤이 처음 선 프레임 인덱스 또는 None). 끝 프레임에서 선 멈춤은 세지 않는다."""
    out = []
    fire = np.asarray(fire)
    for a, b in approach_segments(d, fwd, t, gap_s):
        hit = np.nonzero(fire[a:b])[0]
        out.append((a, b, a + int(hit[0]) if len(hit) else None))
    return out


def fire_tally(fire, d, fwd, t, gap_s: float) -> dict:
    """멈춤 조건 배열(fire)로 stop_tally와 같은 집계를 낸다. false_stops는 fire가 새로 선 횟수(d>FREE_WALK_M인 프레임)."""
    fire, d, t = np.asarray(fire, dtype=bool), np.asarray(d, dtype=np.float64), np.asarray(t, dtype=np.float64)
    segments = [(True, float(d[i])) if i is not None else (False, None)
                for _, _, i in approach_outcomes(fire, d, fwd, t, gap_s)]
    free = free_walk_mask(d)
    dt = frame_dt(t, gap_s)
    return {'segments': segments, 'false_stops': int(np.count_nonzero(fire_edges(fire, t, gap_s) & free)),
            'free_s': float(dt[free].sum())}


def free_walk_mask(d) -> np.ndarray:
    """정면 자유 거리가 FREE_WALK_M보다 큰 프레임(정답이 없으면 아님)."""
    d = np.asarray(d, dtype=np.float64)
    valid = ~np.isnan(d)
    return valid & (np.where(valid, d, 0.0) > FREE_WALK_M)


def fire_edges(fire, t, gap_s: float) -> np.ndarray:
    """멈춤 조건이 새로 선 프레임(앞 프레임이 아니었거나 시간이 끊긴 뒤)."""
    fire, t = np.asarray(fire, dtype=bool), np.asarray(t, dtype=np.float64)
    if not len(fire):
        return fire
    prev = np.concatenate([[False], fire[:-1]])
    broken = np.concatenate([[True], np.diff(t) > gap_s])
    return fire & (~prev | broken)


def merge_tallies(tallies) -> dict:
    out = {'segments': [], 'false_stops': 0, 'free_s': 0.0}
    for ty in tallies:
        out['segments'] += ty['segments']
        out['false_stops'] += ty['false_stops']
        out['free_s'] += ty['free_s']
    return out


def tally_stats(tally: dict) -> dict:
    segs = tally['segments']
    stopped = [d for ok, d in segs if ok]
    free = tally['free_s']
    return {'segments': len(segs), 'stopped': len(stopped),
            'stop_rate': len(stopped) / len(segs) if segs else None,
            'stop_dist_median_m': float(np.median(stopped)) if stopped else None,
            'stop_dist_p10_m': float(np.percentile(stopped, 10)) if stopped else None,
            'stopped_beyond_3m': int(sum(1 for v in stopped if v > FREE_WALK_M)),
            'false_stops': tally['false_stops'], 'free_s': free,
            'false_per_30s': tally['false_stops'] / free * 30.0 if free > 0 else None}


def suggest_stop(rows, min_rate: float = STOP_MIN_RATE):
    """멈춤률이 min_rate 이상인 stop 가운데 잘못 멈춤이 가장 적은 것(같으면 낮은 stop). 없으면 None."""
    ok = [r for r in rows if r['stop_rate'] is not None and r['stop_rate'] >= min_rate
          and r['false_per_30s'] is not None]
    if not ok:
        return None
    return min(ok, key=lambda r: (r['false_per_30s'], r['stop']))['stop']


# ------------------------------------------------------------------ 깊이 근접으로 멈춤(A2 후속)

DEPTH_GRID = tuple(round(0.30 + 0.05 * i, 2) for i in range(14))   # 깊이 근접 문턱 0.30 .. 0.95
COMBO_A = (0.7, 0.8, 0.9)                 # 결합 규칙의 값싼 near_wall 문턱
COMBO_B = (0.5, 0.6, 0.7, 0.8, 0.9)       # 결합 규칙의 깊이 근접 문턱
CENTERS = (2, 4)                          # 정면 띠 수(가운데 2개, 가운데 4개)
STOP_MAX_FALSE = 1.0                      # 제안의 잘못 멈춤 상한(30초당)
STOP_MIN_P10_M = 0.8                      # 제안의 멈춘 거리 10분위 하한(접근 구간의 끝 거리)


def depth_near(strips, center: int) -> np.ndarray:
    """깊이 근접 점수 (n,). strips는 (n, S) 먼 정도 점수. 가운데 center개 띠의 최댓값을 뒤집는다: 1 - max. 정면이 가까우면 1에 가깝다."""
    strips = np.asarray(strips, dtype=np.float64)
    lo = (strips.shape[1] - center) // 2
    return 1.0 - strips[:, lo:lo + center].max(axis=1)


def depth_fire(score, t, thr: float, n: int, div: int = 1, phase: int = 0) -> np.ndarray:
    """깊이 근접의 멈춤 조건을 프레임마다 낸다(길이 len(score)). div=1이면 모든 프레임(10 Hz)을 관측으로 본다.

    div=2는 phase에서 시작해 한 장 건너 관측(5 Hz)한 것이다. 멈춤 조건은 관측 프레임 사이의 연속(n번)으로 보고,
    다음 관측이 오기 전까지는 직전 관측의 값을 그대로 둔다."""
    score, t = np.asarray(score, dtype=np.float64), np.asarray(t, dtype=np.float64)
    if div == 1:
        return fire_from_scores(score, t, thr, n, seq_gap(t))
    idx = np.arange(phase, len(score), div)
    sub = fire_from_scores(score[idx], t[idx], thr, n, seq_gap(t[idx]))
    full = np.zeros(len(score), dtype=bool)
    for k in range(div):
        j = idx + k
        ok = j < len(score)
        full[j[ok]] = sub[ok]
    return full


def rule_fire(run, spec: dict, phase: int = 0) -> np.ndarray:
    """멈춤 규칙 spec의 프레임별 멈춤 조건. spec: a·cheap_frames(값싼 near_wall), b·center·n·div(깊이 근접). 둘이 다 있으면 또는."""
    fire = np.zeros(len(run.t), dtype=bool)
    if spec.get('a') is not None:
        fire |= fire_from_scores(run.near, run.t, spec['a'], spec['cheap_frames'], seq_gap(run.t))
    if spec.get('b') is not None:
        fire |= depth_fire(depth_near(run.depth_seq, spec['center']), run.t, spec['b'], spec['n'],
                           spec.get('div', 1), phase)
    return fire


def rule_stats(runs, spec: dict) -> dict:
    """규칙 하나를 실행 목록 전체에 적용해 tally_stats를 낸다. 5 Hz(div=2)는 관측 위상 0과 1을 모두 재서 합친다(구간 수가 2배)."""
    phases = range(spec.get('div', 1)) if spec.get('b') is not None else (0,)
    tallies = [fire_tally(rule_fire(r, spec, ph), r.d_front, r.fwd, r.t, seq_gap(r.t)) for r in runs for ph in phases]
    return tally_stats(merge_tallies(tallies))


def shortfall(row: dict) -> float:
    """통과선에 못 미친 정도의 합(0이면 세 조건 모두 충족): 멈춤률 0.90까지 / 잘못 멈춤 1까지 / 10분위 0.8 m까지(각각 비율)."""
    if row['stop_rate'] is None or row['false_per_30s'] is None or row['stop_dist_p10_m'] is None:
        return math.inf
    return (max(0.0, STOP_MIN_RATE - row['stop_rate']) / STOP_MIN_RATE
            + max(0.0, row['false_per_30s'] - STOP_MAX_FALSE) / STOP_MAX_FALSE
            + max(0.0, STOP_MIN_P10_M - row['stop_dist_p10_m']) / STOP_MIN_P10_M)


def propose_rule(rows) -> dict:
    """규칙 행들에서 제안을 고른다. 멈춤률 >= 0.90, 잘못 멈춤 <= 1/30초, 멈춘 거리 10분위 > 0.8 m를 모두 만족하는 것이
    있으면 잘못 멈춤이 가장 적은 것(같으면 멈춤률이 높은 것). 없으면 shortfall이 가장 작은 행과 모자란 정도를 적는다."""
    ok = [r for r in rows if shortfall(r) == 0.0 and r['stop_dist_p10_m'] > STOP_MIN_P10_M]
    two = [r for r in rows if r['stop_rate'] is not None and r['false_per_30s'] is not None
           and r['stop_rate'] >= STOP_MIN_RATE and r['false_per_30s'] <= STOP_MAX_FALSE]
    if ok:
        best = min(ok, key=lambda r: (r['false_per_30s'], -r['stop_rate']))
        return {'status': 'found', 'rule': best, 'meet_rate_and_false': len(two), 'meet_all': len(ok)}
    near = [r for r in rows if shortfall(r) != math.inf]
    if not near:
        return {'status': 'none', 'rule': None, 'meet_rate_and_false': 0, 'meet_all': 0}
    best = min(near, key=lambda r: (shortfall(r), r['false_per_30s']))
    return {'status': 'closest', 'rule': best, 'meet_rate_and_false': len(two), 'meet_all': 0,
            'gap': {'stop_rate': max(0.0, STOP_MIN_RATE - best['stop_rate']),
                    'false_per_30s': max(0.0, best['false_per_30s'] - STOP_MAX_FALSE),
                    'stop_dist_p10_m': max(0.0, STOP_MIN_P10_M - best['stop_dist_p10_m'])}}


def missed_segments(runs, spec: dict, limit: int = 8) -> list:
    """규칙이 접촉 전에 멈추지 못한 접근 구간 가운데 고르게 limit개까지. 프레임 파일 경로를 적는다(눈으로 보려는 것).
    5 Hz 규칙은 위상 0 기준이다."""
    found = []
    for r in runs:
        fire = rule_fire(r, spec, 0)
        for a, b, i in approach_outcomes(fire, r.d_front, r.fwd, r.t, seq_gap(r.t)):
            if i is None:
                nd = {c: depth_near(r.depth_seq[a:b], c) for c in CENTERS} if r.depth_seq is not None else {}
                found.append({'run': r.name, 'start_path': r.paths[a], 'last_path': r.paths[b - 1],
                              'end_path': r.paths[b], 'd_start_m': float(r.d_front[a]),
                              'd_last_m': float(r.d_front[b - 1]), 'd_end_m': float(r.d_front[b]),
                              'peak_cheap_near': float(r.near[a:b].max()),
                              **{f'peak_depth_near_c{c}': float(v.max()) for c, v in nd.items()}})
    if len(found) <= limit:
        return found
    pick = np.linspace(0, len(found) - 1, limit).round().astype(int)
    return [found[k] for k in pick]


def false_stop_diag(runs, spec: dict, center: int = 2) -> dict:
    """규칙의 잘못 멈춤(정면 3 m 넘는데 선 멈춤)이 어떤 프레임에서 나는지. 정면 광선의 거리와, 가운데 center개 띠의
    정답(띠마다 광선 5개 중 최댓값 중 큰 쪽)을 본다. 띠 정답은 회전 중이 아닌 모든 프레임에 있을 때만 쓴다(--depth-stop).
    5 Hz 규칙은 위상 0 기준이다."""
    d_all, strip_all = [], []
    for r in runs:
        edge = fire_edges(rule_fire(r, spec, 0), r.t, seq_gap(r.t)) & free_walk_mask(r.d_front)
        rows = np.cumsum(~r.turning) - 1
        have = len(r.strip_truth) == int((~r.turning).sum())
        for i in np.nonzero(edge)[0]:
            d_all.append(float(r.d_front[i]))
            if have:
                lo = (r.strip_truth.shape[1] - center) // 2
                strip_all.append(float(r.strip_truth[rows[i], lo:lo + center].max()))
    if not d_all:
        return {'count': 0}
    return {'count': len(d_all), 'd_front_median_m': float(np.median(d_all)),
            'd_front_p10_m': float(np.percentile(d_all, 10)),
            'center_strips_truth_median_m': float(np.median(strip_all)) if strip_all else None,
            'center_strips_truth_le_3m_ratio': float(np.mean(np.array(strip_all) <= FREE_WALK_M)) if strip_all else None}


def depth_stop_eval(runs) -> dict:
    """깊이 근접·값싼 near_wall·결합 규칙의 멈춤을 채점한다. runs는 모든 프레임에 깊이를 낸 RunCues(depth_seq가 있다)."""
    valid = lambda r: ~r.turning
    d = _cat(runs, 'd_front', valid)
    depth_all = np.concatenate([r.depth_seq for r in runs])
    keep = np.concatenate([~r.turning for r in runs])
    aur = {'cheap_near_wall': {f'lt_{thr:g}'.replace('.', 'p'): auroc(_cat(runs, 'near', valid), d < thr)
                               for thr in NEAR_THRESHOLDS}}
    for c in CENTERS:
        aur[f'depth_near_c{c}'] = {f'lt_{thr:g}'.replace('.', 'p'): auroc(depth_near(depth_all[keep], c), d < thr)
                                   for thr in NEAR_THRESHOLDS}
    cheap = [{'rule': 'cheap', 'a': a, 'cheap_frames': k, **rule_stats(runs, {'a': a, 'cheap_frames': k})}
             for k in (1, 2, 3) for a in STOP_GRID]
    depth = []
    for c in CENTERS:
        for div, ns in ((1, (1, 2, 3)), (2, (1, 2))):
            for n in ns:
                for b in DEPTH_GRID:
                    spec = {'b': b, 'center': c, 'n': n, 'div': div}
                    depth.append({'rule': 'depth', **spec, 'hz': 10 // div, **rule_stats(runs, spec)})
    combo = []
    for c in CENTERS:
        for div, ns in ((1, (1, 2)), (2, (1, 2))):
            for n in ns:
                for a in COMBO_A:
                    for b in COMBO_B:
                        spec = {'a': a, 'cheap_frames': 2, 'b': b, 'center': c, 'n': n, 'div': div}
                        combo.append({'rule': 'combo', **spec, 'hz': 10 // div, **rule_stats(runs, spec)})
    proposal = propose_rule(depth + combo)
    spec_keys = ('a', 'cheap_frames', 'b', 'center', 'n', 'div')
    chosen = {k: proposal['rule'][k] for k in spec_keys if proposal['rule'] and k in proposal['rule']}
    cheap_card = {'a': 0.7, 'cheap_frames': 2}
    return {'frames_used': int(len(d)), 'auroc_d_lt': aur, 'cheap_baseline': cheap, 'depth_only': depth,
            'combo': combo, 'proposal': proposal,
            'missed_segments': {'chosen_rule': missed_segments(runs, chosen) if chosen else [],
                                'cheap_stop0.7_frames2': missed_segments(runs, cheap_card)},
            'false_stop_diag': {'chosen_rule': false_stop_diag(runs, chosen) if chosen else None,
                                'cheap_stop0.7_frames2': false_stop_diag(runs, cheap_card)}}


# ------------------------------------------------------------------ 안내 상자 기준

def _norm_text(s: str) -> str:
    return ''.join(str(s).lower().split())


def split_prompt_reads(reads):
    """[(t_s, text)] -> (안내 읽기 시각들, 터미널 켜짐 읽기 시각들). 'press e'·'hold e'(공백 무시)와 'terminal on'."""
    press, term = [], []
    for t, text in reads:
        n = _norm_text(text)
        if 'presse' in n or 'holde' in n:
            press.append(float(t))
        elif 'terminalon' in n:
            term.append(float(t))
    return press, term


def split_prompt_kinds(reads):
    """[(t_s, text)] -> ('press e' 읽기 시각들, 'hold e' 읽기 시각들). 공백을 무시하고 'presse'·'holde'로 맞춘다."""
    press, hold = [], []
    for t, text in reads:
        n = _norm_text(text)
        if 'presse' in n:
            press.append(float(t))
        elif 'holde' in n:
            hold.append(float(t))
    return press, hold


def label_prompt_frames(t, press_ts, term_ts, lead_s: float = PROMPT_LEAD_S, away_s: float = PROMPT_AWAY_S):
    """프레임 시각(s)마다 (라벨, 터미널 근처). 라벨: 1 양성(읽힌 시각 앞 lead_s 안), 0 음성(어느 안내 읽기에서도
    away_s 넘게 떨어짐), -1 그 사이(쓰지 않음). 터미널 근처는 'terminal on' 읽기에서 away_s 안인 프레임이다."""
    t = np.asarray(t, dtype=np.float64)
    label = np.zeros(len(t), dtype=np.int8)
    if len(press_ts):
        p = np.asarray(press_ts, dtype=np.float64)[None, :]
        pos = ((p - lead_s <= t[:, None]) & (t[:, None] <= p)).any(axis=1)
        far = (np.abs(t[:, None] - p) > away_s).all(axis=1)
        label = np.where(pos, 1, np.where(far, 0, -1)).astype(np.int8)
    if len(term_ts):
        near_term = (np.abs(t[:, None] - np.asarray(term_ts, dtype=np.float64)[None, :]) <= away_s).any(axis=1)
    else:
        near_term = np.zeros(len(t), dtype=bool)
    return label, near_term


# ------------------------------------------------------------------ 문 정답

def _ray_box(box, x: float, z: float, yaws_deg) -> np.ndarray:
    """한 점에서 상자 하나(x0, x1, z0, z1)까지 광선들의 거리. 못 맞히면 inf. 상자 안에서 시작하면 inf."""
    a = np.radians(np.asarray(yaws_deg, dtype=np.float64))
    dx, dz = np.sin(a), np.cos(a)
    dx = np.where(np.abs(dx) < 1e-12, 1e-12, dx)
    dz = np.where(np.abs(dz) < 1e-12, 1e-12, dz)
    t1x, t2x = (box[0] - x) / dx, (box[1] - x) / dx
    t1z, t2z = (box[2] - z) / dz, (box[3] - z) / dz
    tmin = np.maximum(np.minimum(t1x, t2x), np.minimum(t1z, t2z))
    tmax = np.minimum(np.maximum(t1x, t2x), np.maximum(t1z, t2z))
    return np.where((tmax >= tmin) & (tmin > 0), tmin, np.inf)


def door_boxes(header) -> dict:
    """{문 id: 닫혀 있을 때의 상자(x0, x1, z0, z1)}. header의 door가 참인 연결만. 상자 치수는 arena_geom과 같다."""
    rooms = {r['id']: r for r in header['rooms']}
    out = {}
    for d in header.get('doors', []):
        if not d.get('door'):
            continue
        ca, cb = tuple(rooms[d['a']]['cell']), tuple(rooms[d['b']]['cell'])
        for side in range(4):
            if (ca[0] + arena_geom.DX[side], ca[1] + arena_geom.DZ[side]) == cb:
                x0, x1, z0, z1 = arena_geom._rect(ca[0] * arena_geom.CELL, ca[1] * arena_geom.CELL, side,
                                                  -arena_geom.DOOR_HALF_WIDTH, arena_geom.DOOR_HALF_WIDTH,
                                                  arena_geom.OUTER_HALF - arena_geom.DOOR_HALF_THICK,
                                                  arena_geom.OUTER_HALF + arena_geom.DOOR_HALF_THICK)
                out[d['id']] = (min(x0, x1), max(x0, x1), min(z0, z1), max(z0, z1))
                break
    return out


def door_truth(geo: ArenaGeometry, boxes: dict, open_ns: dict, x: float, z: float, yaw_deg: float, t_ns: int,
               hfov_deg: float, min_width: float, rays: int = DOOR_RAYS, max_m: float = DOOR_MAX_M,
               far: float = 30.0) -> dict:
    """시각 t_ns에 화면에 보이는 닫힌 문. {문 id: (폭 비율, 방위 도, 가장 가까운 거리 m)}.

    화면 가로로 광선 rays개를 균등한(화면 좌표 u) 간격으로 쏜다. 문 상자까지의 거리가 전체 자유 거리 + 0.05 이하인
    광선이 문에 맞은 것이다. 맞은 광선이 화면 폭의 min_width 이상이고 가장 가까운 거리가 max_m 이하면 보인다.
    방위는 맞은 광선들의 u 평균을 atan(u·tan(hfov/2))로 바꾼 값(정면 0, 왼쪽 음수)이다."""
    half = math.tan(math.radians(hfov_deg / 2))
    u = (np.arange(rays) + 0.5) / rays * 2.0 - 1.0
    ang = np.degrees(np.arctan(u * half))
    free = None
    seen = {}
    for did, box in boxes.items():
        if open_ns.get(did, math.inf) <= t_ns:
            continue                                          # 이미 열려 사라진 문
        dd = _ray_box(box, x, z, yaw_deg + ang)
        if not np.isfinite(dd).any():
            continue
        if free is None:
            free = geo.cast(x, z, yaw_deg + ang, t_ns, far)
        hit = dd <= free + DOOR_HIT_TOL_M
        n = int(hit.sum())
        if n and n / rays >= min_width and float(dd[hit].min()) <= max_m:
            bearing = math.degrees(math.atan(float(u[hit].mean()) * half))
            seen[did] = (n / rays, bearing, float(dd[hit].min()))
    return seen


# ------------------------------------------------------------------ 값싼 띠 단서

def cheap_strip_edges(image: np.ndarray, rois=None, strips: int = STRIPS) -> np.ndarray:
    """띠마다 평균 기울기(near_wall과 같은 64x36 썸네일·같은 가림). 클수록 무늬가 많아 멀다고 본다."""
    gw, gh = freespace.GRID
    gray = cv2.cvtColor(freespace._sub(image, gw * 4), cv2.COLOR_RGB2GRAY)
    t = cv2.resize(gray, freespace.GRID, interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    hud = np.zeros((gh, gw), dtype=bool)
    hud[gh // 2 - 1:gh // 2 + 1, gw // 2 - 1:gw // 2 + 1] = True
    for r in rois or ():
        x0, y0, x1, y1 = freespace._cells(r, gw, gh)
        hud[y0:y1, x0:x1] = True
    gy, ok_y = np.abs(t[1:] - t[:-1]), ~(hud[1:] | hud[:-1])
    gx, ok_x = np.abs(t[:, 1:] - t[:, :-1]), ~(hud[:, 1:] | hud[:, :-1])
    out = np.empty(strips)
    for k in range(strips):
        lo, hi = gw * k // strips, gw * (k + 1) // strips
        a = gy[:, lo:hi][ok_y[:, lo:hi]]
        b = gx[:, lo:max(lo, hi - 1)][ok_x[:, lo:max(lo, hi - 1)]]
        n = a.size + b.size
        out[k] = (float(a.sum()) + float(b.sum())) / n if n else freespace.EDGE_FAR
    return out


# ------------------------------------------------------------------ 한 실행의 단서와 정답

@dataclass
class RunCues:
    """한 실행의 프레임별 단서와 정답(시각순). 길이 n 배열은 맞춘 모든 프레임(회전 중 포함)이다."""
    name: str
    t: np.ndarray                       # 프레임 시각(s)
    turning: np.ndarray                 # 회전 중(정답 없음)
    near: np.ndarray                    # near_wall 점수
    d_front: np.ndarray                 # 정면 자유 거리(m), 회전 중이면 NaN
    fwd: np.ndarray                     # 전진 키가 눌려 있다
    door_pred: np.ndarray               # door_seen
    door_bearing: np.ndarray            # door_bearing(도)
    door_ids: list                      # 프레임마다 정답에서 보이는 문 id 튜플(회전 중이면 빈 튜플)
    door_primary_bearing: np.ndarray    # 가장 넓게 보이는 문의 정답 방위(없으면 NaN)
    prompt_pred: np.ndarray             # prompt_on
    prompt_label: np.ndarray            # 1 양성, 0 음성, -1 쓰지 않음(회전 중도 -1)
    prompt_near_term: np.ndarray        # 'terminal on' 읽기 근처
    strip_truth: np.ndarray             # (m, S) 띠 정답 거리. m은 띠 채점 프레임 수
    strip_cheap: np.ndarray             # (m, S) 값싼 띠 점수
    strip_depth: Optional[np.ndarray]   # (m, S) 깊이 모델 점수. --no-depth면 None
    depth_ms: list = field(default_factory=list)
    counts: dict = field(default_factory=dict)
    door_far: Optional[np.ndarray] = None   # 닫힌 문이 보이지만 DOOR_MAX_M보다 멀다(문이 '안 보이는' 프레임의 일부)
    paths: Optional[list] = None            # 프레임 파일 경로(프레임마다)
    depth_seq: Optional[np.ndarray] = None  # (n, S) 모든 프레임의 깊이 점수(depth_all일 때만)
    prompt_hold: Optional[np.ndarray] = None  # 안내 읽기 양성 프레임이 'hold e'에만 속한다


def read_timeline(session_dir):
    """타임라인에서 (전진 키 구간 [(t0_ns, t1_ns)], 안내 읽기 [(t_s, text)]). 깨진 줄은 건너뛴다."""
    held = None
    spans = []
    reads = []
    last = 0
    for line in (Path(session_dir) / 'timeline.jsonl').read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if not line.startswith('{'):
            continue
        try:
            e = json.loads(line)
        except ValueError:
            continue
        t, kind, data = e.get('t_ns'), e.get('kind'), e.get('data') or {}
        if t is None:
            continue
        last = max(last, t)
        if kind == 'input_sent' and data.get('key') == 'w':
            if data.get('down') and held is None:
                held = t
            elif data.get('down') is False and held is not None:
                spans.append((held, t))
                held = None
        elif kind == 'intent' and data.get('kind') == 'release_all' and held is not None:
            spans.append((held, t))
            held = None
        elif kind == 'text_read' and data.get('roi') == 'prompt':
            reads.append((t / 1e9, str(data.get('text', ''))))
    if held is not None:
        spans.append((held, last))
    return spans, reads


def forward_flags(t_ns, spans) -> np.ndarray:
    """프레임 시각(ns)마다 전진 키가 눌려 있는가."""
    t_ns = np.asarray(t_ns, dtype=np.int64)
    out = np.zeros(len(t_ns), dtype=bool)
    for a, b in spans:
        out |= (t_ns >= a) & (t_ns <= b)
    return out


def _read_rgb(path) -> Optional[np.ndarray]:
    buf = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size else None
    return None if img is None else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def collect_run(session_dir, truth_path, card: GameCard, depth_model=None, step: int = 6, cheap_step: int = 1,
                lag_ns: int = arena_geom.FRAME_LAG_NS, workers: int = 6, chunk: int = 48, log=None,
                depth_all: bool = False) -> RunCues:
    """한 실행의 프레임에 단서를 계산하고 정답을 맞춘다. depth_model이 None이면 깊이는 건너뛴다.

    depth_all이면 회전 중 프레임을 포함한 모든 프레임에 깊이를 내 depth_seq에 둔다(멈춤 시퀀스 채점용).
    아니면 띠 채점 프레임(step개마다, 회전 중 제외)에만 낸다."""
    from agent.perception import depth as depth_mod
    header, track, events = load_truth(truth_path)
    open_ns = door_open_times(header, events)
    geo = ArenaGeometry(header, open_ns)
    boxes = door_boxes(header)
    cam = card.camera()
    hfov = float(cam['hfov_deg'])
    strips = int(card.depth()['strips'])
    text_rois = ((card.data.get('screen') or {}).get('text_rois')) or {}
    rois = [tuple(float(v) for v in r) for r in text_rois.values()]
    door_cfg = card.door() or {}
    min_width = float(door_cfg.get('min_width', 0.04))
    signals = freespace.make_signals(card.data)

    full = list_session_frames(session_dir)
    strip_paths = {p for p, _ in full[::max(1, step)]}
    wanted = [(p, t) for i, (p, t) in enumerate(full) if i % max(1, cheap_step) == 0 or p in strip_paths]
    poses = match_poses(wanted, track, lag_ns)
    aligned = len(poses)

    def work(fp):
        img = _read_rgb(fp.path)
        if img is None:
            return None
        is_strip = fp.path in strip_paths and not fp.turning
        return (signals(img), cheap_strip_edges(img, rois, strips) if is_strip else None,
                img if ((is_strip or depth_all) and depth_model is not None) else None)

    sig, cheap, depth_s, ms, kept, depth_rows = [], [], [], [], [], {}
    t0 = time.perf_counter()
    with ThreadPoolExecutor(workers) as ex:
        for i in range(0, len(poses), chunk):
            part = poses[i:i + chunk]
            for fp, res in zip(part, ex.map(work, part)):
                if res is None:
                    continue
                s, c, img = res
                kept.append(fp)
                sig.append(s)
                if c is not None:
                    cheap.append(c)
                if img is not None:
                    began = time.perf_counter()
                    disp = depth_model.infer(img)
                    ms.append((time.perf_counter() - began) * 1000.0)
                    vec = depth_mod.strips_from_disparity(disp, strips)
                    depth_rows[len(kept) - 1] = vec
                    if fp.path in strip_paths and not fp.turning:
                        depth_s.append(vec)
            if log and (i // chunk) % 20 == 19:
                log(f'  {Path(session_dir).name}: {min(i + chunk, len(poses))}/{len(poses)} 프레임, {time.perf_counter() - t0:.0f}초')
    poses = kept
    n = len(poses)

    spans, reads = read_timeline(session_dir)
    t_s = np.array([fp.t_ns / 1e9 for fp in poses])
    turning = np.array([fp.turning for fp in poses], dtype=bool)
    press_ts, term_ts = split_prompt_reads(reads)
    label, near_term = label_prompt_frames(t_s, press_ts, term_ts)
    label = np.where(turning, -1, label).astype(np.int8)
    press_only, hold_only = split_prompt_kinds(reads)
    in_press = label_prompt_frames(t_s, press_only, [])[0] == 1
    in_hold = label_prompt_frames(t_s, hold_only, [])[0] == 1
    prompt_hold = in_hold & ~in_press

    d_front = np.full(n, np.nan)
    door_ids = [()] * n
    door_bearing_truth = np.full(n, np.nan)
    door_far = np.zeros(n, dtype=bool)
    strip_truth = []
    for i, fp in enumerate(poses):
        if fp.turning:
            continue
        d_front[i] = geo.free_distance(fp.x, fp.z, fp.yaw, fp.pose_ns)
        seen_all = door_truth(geo, boxes, open_ns, fp.x, fp.z, fp.yaw, fp.pose_ns, hfov, min_width, max_m=math.inf)
        seen = {k: v for k, v in seen_all.items() if v[2] <= DOOR_MAX_M}
        door_far[i] = bool(seen_all) and not seen
        if seen:
            door_ids[i] = tuple(sorted(seen))
            door_bearing_truth[i] = seen[max(seen, key=lambda k: seen[k][0])][1]
        if fp.path in strip_paths:
            strip_truth.append(geo.strip_distances(fp.x, fp.z, fp.yaw, fp.pose_ns, hfov, strips))

    return RunCues(
        name=f'{Path(session_dir).parent.name}/{Path(session_dir).name}', t=t_s, turning=turning,
        near=np.array([s['near_wall'] for s in sig]), d_front=d_front,
        fwd=forward_flags([fp.pose_ns for fp in poses], spans),
        door_pred=np.array([s['door_seen'] for s in sig], dtype=bool),
        door_bearing=np.array([s['door_bearing'] for s in sig]),
        door_ids=door_ids, door_primary_bearing=door_bearing_truth,
        prompt_pred=np.array([s['prompt_on'] for s in sig], dtype=bool), prompt_label=label,
        prompt_near_term=near_term,
        strip_truth=np.array(strip_truth).reshape(-1, strips), strip_cheap=np.array(cheap).reshape(-1, strips),
        strip_depth=np.array(depth_s).reshape(-1, strips) if depth_model is not None else None,
        depth_ms=ms, door_far=door_far, paths=[str(Path(fp.path).resolve()) for fp in poses], prompt_hold=prompt_hold,
        depth_seq=(np.array([depth_rows[i] for i in range(n)]) if depth_all and len(depth_rows) == n else None),
        counts={'listed': len(full), 'considered': len(wanted), 'out_of_track': len(wanted) - aligned,
                'unreadable': aligned - n, 'turning_excluded': int(turning.sum()), 'used': int((~turning).sum()),
                'strip_frames': len(strip_truth), 'press_reads': len(press_only), 'hold_reads': len(hold_only)})


# ------------------------------------------------------------------ 채점

def _cat(runs, attr, mask=None):
    parts = [getattr(r, attr) if mask is None else getattr(r, attr)[mask(r)] for r in runs]
    return np.concatenate(parts) if parts else np.zeros(0)


def near_wall_metrics(runs, stop: float, frames: int) -> dict:
    valid = lambda r: ~r.turning
    score, d = _cat(runs, 'near', valid), _cat(runs, 'd_front', valid)
    aur = {f'lt_{thr:g}'.replace('.', 'p'): auroc(score, d < thr) for thr in NEAR_THRESHOLDS}
    gaps = [seq_gap(r.t) for r in runs]

    def tally_for(s):
        return merge_tallies(stop_tally(r.near, r.d_front, r.fwd, r.t, s, frames, g) for r, g in zip(runs, gaps))

    card = tally_stats(tally_for(stop))
    sweep = [{'stop': s, **tally_stats(tally_for(s))} for s in STOP_GRID]
    return {'frames_used': int(len(d)), 'auroc': aur, 'card_stop': stop, 'card_frames': frames,
            'at_card': card, 'sweep': sweep, 'suggested_stop': suggest_stop(sweep)}


def strip_metrics(score: np.ndarray, truth: np.ndarray) -> dict:
    """띠 점수(클수록 멈)와 띠 정답 거리 (m, S)로 AUROC·가장 높은 띠 선택을 낸다."""
    if len(truth) == 0:
        return {'frames': 0}
    fs, fd = score.ravel(), truth.ravel()
    band = fd > OPEN_FAR_M
    best = score.argmax(axis=1)
    rows = np.arange(len(truth))
    chosen = truth[rows, best]
    return {'frames': int(len(truth)), 'strips': int(fd.size),
            'auroc_open_4m': auroc(fs, fd > OPEN_FAR_M),
            'auroc_beyond_8m_vs_4to8': auroc(fs[band], fd[band] > 8) if band.any() else None,
            'best_is_farthest_within_1m': float(np.mean(chosen >= truth.max(axis=1) - 1.0)),
            'best_true_median_m': float(np.median(chosen)),
            'all_strips_true_median_m': float(np.median(fd))}


def open_min_sweep(score: np.ndarray, truth: np.ndarray, grid=OPEN_MIN_GRID) -> dict:
    """점수 >= open_min을 '열려 보인다'로 쳤을 때 d>4에 대한 정밀도·재현율·F1 표와 F1이 가장 큰 제안값."""
    if len(truth) == 0:
        return {'rows': [], 'suggested': None}
    fs, pos = score.ravel(), truth.ravel() > OPEN_FAR_M
    rows = []
    for m in grid:
        pred = fs >= m
        tp = int((pred & pos).sum())
        prec = tp / int(pred.sum()) if pred.any() else None
        rec = tp / int(pos.sum()) if pos.any() else None
        f1 = 2 * prec * rec / (prec + rec) if prec and rec else (0.0 if prec is not None and rec is not None else None)
        rows.append({'open_min': m, 'precision': prec, 'recall': rec, 'f1': f1,
                     'open_ratio': float(pred.mean())})
    scored = [r for r in rows if r['f1'] is not None]
    return {'positive_ratio': float(pos.mean()), 'rows': rows,
            'suggested': max(scored, key=lambda r: (r['f1'], -r['open_min']))['open_min'] if scored else None}


def door_metrics(runs, min_width: float) -> dict:
    gaps = [seq_gap(r.t) for r in runs]
    pos_n = pos_hit = 0
    per_door = {}
    bearing_err = []
    fp_events, neg_s = 0, 0.0
    neg_n = neg_hit = 0
    far_n = far_hit = 0                  # 문이 10 m 너머에 보이는 프레임
    nf_events, nf_s = 0, 0.0             # 그 프레임을 뺀 음성의 오탐 사건과 시간
    for r, g in zip(runs, gaps):
        dt = frame_dt(r.t, g)
        prev_fp = prev_nf = False
        for i in range(len(r.t)):
            if r.turning[i]:
                prev_fp = prev_nf = False
                continue
            ids, pred = r.door_ids[i], bool(r.door_pred[i])
            far = r.door_far is not None and bool(r.door_far[i])
            if i > 0 and r.t[i] - r.t[i - 1] > g:
                prev_fp = prev_nf = False
            if ids:
                pos_n += 1
                pos_hit += pred
                for k in ids:
                    row = per_door.setdefault(int(k), [0, 0])
                    row[0] += 1
                    row[1] += pred
                if pred:
                    bearing_err.append(abs(float(r.door_bearing[i]) - float(r.door_primary_bearing[i])))
                prev_fp = prev_nf = False
            else:
                neg_n += 1
                neg_hit += pred
                neg_s += dt[i]
                if pred and not prev_fp:
                    fp_events += 1
                prev_fp = pred
                if far:
                    far_n += 1
                    far_hit += pred
                    prev_nf = False
                else:
                    nf_s += dt[i]
                    if pred and not prev_nf:
                        nf_events += 1
                    prev_nf = pred
    err = np.array(bearing_err)
    return {'min_width': min_width, 'positive_frames': pos_n, 'recall': pos_hit / pos_n if pos_n else None,
            'per_door': {str(k): {'frames': v[0], 'recall': v[1] / v[0]} for k, v in sorted(per_door.items())},
            'negative_frames': neg_n, 'false_ratio': neg_hit / neg_n if neg_n else None,
            'false_events': fp_events, 'negative_min': neg_s / 60.0,
            'false_per_min': fp_events / (neg_s / 60.0) if neg_s > 0 else None,
            'far_door_frames': far_n, 'far_door_seen_ratio': far_hit / far_n if far_n else None,
            'false_events_excl_far_door': nf_events,
            'false_per_min_excl_far_door': nf_events / (nf_s / 60.0) if nf_s > 0 else None,
            'bearing_error_deg_median': float(np.median(err)) if len(err) else None,
            'bearing_error_deg_p90': float(np.percentile(err, 90)) if len(err) else None}


def prompt_metrics(runs) -> dict:
    label, pred = _cat(runs, 'prompt_label'), _cat(runs, 'prompt_pred').astype(bool)
    near_term = _cat(runs, 'prompt_near_term').astype(bool)
    pos, neg = label == 1, label == 0
    neg_no_term = neg & ~near_term
    split = all(r.prompt_hold is not None for r in runs)
    hold = np.concatenate([np.asarray(r.prompt_hold, dtype=bool) for r in runs]) if split else np.zeros(len(pred), bool)
    pos_hold, pos_press = pos & hold, pos & ~hold
    return {'positive_frames': int(pos.sum()), 'recall': float(pred[pos].mean()) if pos.any() else None,
            'press_reads': int(sum(r.counts.get('press_reads', 0) for r in runs)),
            'hold_reads': int(sum(r.counts.get('hold_reads', 0) for r in runs)),
            'positive_frames_press': int(pos_press.sum()),
            'recall_press': float(pred[pos_press].mean()) if split and pos_press.any() else None,
            'positive_frames_hold': int(pos_hold.sum()),
            'recall_hold': float(pred[pos_hold].mean()) if split and pos_hold.any() else None,
            'negative_frames': int(neg.sum()), 'false_rate': float(pred[neg].mean()) if neg.any() else None,
            'false_count': int(pred[neg].sum()),
            'negative_frames_excl_terminal_on': int(neg_no_term.sum()),
            'false_rate_excl_terminal_on': float(pred[neg_no_term].mean()) if neg_no_term.any() else None,
            'false_count_excl_terminal_on': int(pred[neg_no_term].sum())}


def evaluate(runs, card: GameCard) -> dict:
    """실행 목록 하나를 합쳐 채점한다(한 실행이면 그 실행만)."""
    nw = card.near_wall()
    has_depth = bool(runs) and all(r.strip_depth is not None for r in runs)
    truth = np.concatenate([r.strip_truth for r in runs]) if runs else np.zeros((0, STRIPS))
    cheap = np.concatenate([r.strip_cheap for r in runs]) if runs else truth
    out = {'near_wall': near_wall_metrics(runs, float(nw['stop']), int(nw['frames'])),
           'strips': {'cheap': strip_metrics(cheap, truth)},
           'door': door_metrics(runs, float((card.door() or {}).get('min_width', 0.04))),
           'prompt': prompt_metrics(runs)}
    if has_depth:
        depth = np.concatenate([r.strip_depth for r in runs])
        ms = [m for r in runs for m in (r.depth_ms[5:] if len(r.depth_ms) > 10 else r.depth_ms)]
        out['strips']['depth'] = {**strip_metrics(depth, truth),
                                  'infer_ms_p50': float(np.percentile(ms, 50)) if ms else None,
                                  'infer_ms_p95': float(np.percentile(ms, 95)) if ms else None,
                                  'open_min': open_min_sweep(depth, truth), 'open_min_current': OPEN_MIN_CURRENT}
    out['frames'] = {k: int(sum(r.counts.get(k, 0) for r in runs))
                     for k in ('listed', 'considered', 'out_of_track', 'unreadable', 'turning_excluded', 'used',
                               'strip_frames')}
    return out


def verdict_values(m: dict) -> dict:
    """evaluate의 결과에서 통과선 항목별 값을 뽑는다. 없으면 None."""
    depth = m['strips'].get('depth') or {}
    cheap = m['strips'].get('cheap') or {}
    return {'near_wall_auroc_lt_1p5': m['near_wall']['auroc'].get('lt_1p5'),
            'approach_stop_rate': m['near_wall']['at_card']['stop_rate'],
            'false_stop_per_30s': m['near_wall']['at_card']['false_per_30s'],
            'strip_open_auroc_depth': depth.get('auroc_open_4m'),
            'strip_open_auroc_cheap': cheap.get('auroc_open_4m'),
            'door_recall_door1': (m['door']['per_door'].get('1') or {}).get('recall'),
            'door_false_per_min': m['door']['false_per_min'],
            'prompt_recall': m['prompt']['recall'],
            'prompt_false_rate': m['prompt']['false_rate']}


def run_ranges(per_run: dict) -> dict:
    """실행별 통과선 항목 값의 (최소, 최대). 값이 없는 실행은 건너뛴다."""
    out = {}
    for name in PASS_LINES:
        vals = [v for v in (verdict_values(m)[name] for m in per_run.values()) if v is not None]
        if vals:
            out[name] = [min(vals), max(vals)]
    return out


# ------------------------------------------------------------------ CLI

def split_run_arg(arg: str):
    """'<세션 폴더>:<truth.jsonl>'을 (폴더, truth)로 나눈다. 윈도 드라이브 글자의 ':'는 구분자로 보지 않는다.

    ':' 위치마다 왼쪽이 폴더(frames가 든)이고 오른쪽이 파일이면 그 위치를 쓴다. 없으면 ValueError."""
    for i, ch in enumerate(arg):
        if ch == ':' and (Path(arg[:i]).is_dir() and Path(arg[i + 1:]).is_file()):
            return arg[:i], arg[i + 1:]
    raise ValueError(f'--run은 <세션 폴더>:<truth.jsonl> 형식이어야 하고 둘 다 있어야 합니다: {arg}')


def _round(obj, nd=4):
    if isinstance(obj, (np.floating, np.integer, np.bool_)):
        obj = obj.item()
    if isinstance(obj, float):
        return round(obj, nd) + 0.0 if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _round(v, nd) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_round(v, nd) for v in obj]
    return obj


def _summary_lines(result: dict) -> list:
    lines = []
    for name, row in result['verdict'].items():
        rng = row.get('run_range')
        v = row['value']
        lines.append(f"{name:26s} {row['verdict']:7s} 값 {'-' if v is None else format(v, '.3f'):>7s} "
                     f"통과선 {row['op']} {row['line']:g}" + (f"  실행 범위 {rng[0]:.3f}~{rng[1]:.3f}" if rng else ''))
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog='cue_eval', description='화면 단서(값싼 단서·깊이 모델)를 녹화와 정답 로그로 채점한다')
    ap.add_argument('--run', action='append', required=True, help='<세션 폴더>:<truth.jsonl> (여러 번)')
    ap.add_argument('--card', required=True, help='게임 카드 JSON')
    ap.add_argument('--out', required=True, help='결과 JSON 경로')
    ap.add_argument('--step', type=int, default=6, help='깊이·띠 채점은 프레임 N개마다 하나(기본 6)')
    ap.add_argument('--cheap-step', type=int, default=1, help='값싼 단서(벽·문·안내)는 프레임 N개마다 하나(기본 1)')
    ap.add_argument('--lag-ms', type=float, default=arena_geom.FRAME_LAG_NS / 1e6)
    ap.add_argument('--no-depth', action='store_true', help='깊이 모델을 건너뛴다(torch 없이 돈다)')
    ap.add_argument('--depth-stop', action='store_true',
                    help='깊이 모델을 모든 프레임에 돌려 벽 앞 멈춤 규칙(깊이 근접·결합)만 채점한다(--step·--cheap-step은 무시)')
    args = ap.parse_args(argv)
    if args.depth_stop and args.no_depth:
        print('오류: --depth-stop은 --no-depth와 함께 쓸 수 없습니다', file=sys.stderr)
        return 2
    try:
        runs_args = [split_run_arg(a) for a in args.run]
        card = GameCard.load(args.card)
    except ValueError as ex:
        print(f'오류: {ex}', file=sys.stderr)
        return 2

    model, model_info = None, None
    if not args.no_depth:
        from agent.perception.depth import DepthModel
        dcfg = card.depth()
        model = DepthModel(dcfg['model'], dcfg['short_side'])
        model.load()
        import torch
        model_info = {'model': dcfg['model'], 'short_side': dcfg['short_side'], 'torch': torch.__version__,
                      'gpu': torch.cuda.get_device_name(0), 'load_ms': model.load_ms}

    began = time.perf_counter()
    cues = []
    if args.depth_stop:
        for sd, tp in runs_args:
            print(f'채점 중(모든 프레임 깊이): {sd}', flush=True)
            cues.append(collect_run(sd, tp, card, model, 1, 1, int(args.lag_ms * 1e6),
                                    log=lambda s: print(s, flush=True), depth_all=True))
        ms = [m for c in cues for m in (c.depth_ms[5:] if len(c.depth_ms) > 10 else c.depth_ms)]
        result = {
            'tool': 'agent.eval.cue_eval --depth-stop', 'date': time.strftime('%Y-%m-%d %H:%M:%S'),
            'args': {'lag_ms': args.lag_ms, 'runs': args.run, 'card': args.card},
            'elapsed_s': time.perf_counter() - began,
            'card_values': {'near_wall': card.near_wall(), 'depth': card.depth()},
            'depth_model': model_info,
            'depth_infer_ms': {'p50': float(np.percentile(ms, 50)), 'p95': float(np.percentile(ms, 95))},
            'definitions': {'depth_near': '1 - max(가운데 center개 띠의 먼 정도), center는 2와 4',
                            'approach_far_m': APPROACH_FAR_M, 'approach_near_m': APPROACH_NEAR_M,
                            'free_walk_m': FREE_WALK_M, 'hz5': '한 장 건너 관측, 위상 0·1을 합침(구간 수 2배)',
                            'proposal': {'stop_min_rate': STOP_MIN_RATE, 'max_false_per_30s': STOP_MAX_FALSE,
                                         'min_p10_m': STOP_MIN_P10_M}},
            'runs': {c.name: {'frames': c.counts} for c in cues},
            'stop': depth_stop_eval(cues)}
        result = _round(result)
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        pr = result['stop']['proposal']
        print(f"제안: {pr['status']} {pr['rule']}")
        print(f'결과 저장: {out} ({result["elapsed_s"]:.0f}초)')
        return 0
    for sd, tp in runs_args:
        print(f'채점 중: {sd}', flush=True)
        cues.append(collect_run(sd, tp, card, model, args.step, args.cheap_step, int(args.lag_ms * 1e6),
                                log=lambda s: print(s, flush=True)))
    per_run = {c.name: evaluate([c], card) for c in cues}
    overall = evaluate(cues, card)
    ranges = run_ranges(per_run)
    result = {
        'tool': 'agent.eval.cue_eval', 'date': time.strftime('%Y-%m-%d %H:%M:%S'),
        'args': {'step': args.step, 'cheap_step': args.cheap_step, 'lag_ms': args.lag_ms,
                 'no_depth': args.no_depth, 'runs': args.run, 'card': args.card},
        'elapsed_s': time.perf_counter() - began,
        'card_values': {'near_wall': card.near_wall(), 'depth': card.depth(), 'door': card.door(),
                        'camera': card.camera(),
                        'text_rois': (card.data.get('screen') or {}).get('text_rois')},
        'depth_model': model_info,
        'definitions': {'approach_far_m': APPROACH_FAR_M, 'approach_near_m': APPROACH_NEAR_M,
                        'free_walk_m': FREE_WALK_M, 'open_far_m': OPEN_FAR_M, 'door_rays': DOOR_RAYS,
                        'door_max_m': DOOR_MAX_M, 'prompt_lead_s': PROMPT_LEAD_S, 'prompt_away_s': PROMPT_AWAY_S,
                        'stop_min_rate': STOP_MIN_RATE},
        'verdict': verdicts(verdict_values(overall), ranges),
        'overall': overall, 'runs': per_run}
    result = _round(result)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('\n'.join(_summary_lines(result)))
    print(f'결과 저장: {out} ({result["elapsed_s"]:.0f}초)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
