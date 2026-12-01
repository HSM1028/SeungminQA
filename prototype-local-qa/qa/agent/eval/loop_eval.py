"""돌아온 곳 확인(LoopCloser) 채점 도구. 녹화를 다시 흘려 보정된 궤적이 정답과 얼마나 다른지 잰다.

녹화의 프레임(인코더 서술자)과 실행 중 추정 자세(pose_est 사건에서 보정량 ox, oz를 뺀 보정 전 오도메트리 좌표계)를
시간순으로 agent.world.loopclose.LoopCloser에 넣고, 프레임마다 보정된 위치를 모은다. 정답 로그는 채점과 true_m에만 쓰고
LoopCloser에는 주지 않는다. 인코딩이 오래 걸려서 녹화마다 한 번만 읽어 npz로 저장해 두고(cache),
설정을 바꿔 가며 되풀이해 재생한다(replay, grid). 설계는 46_맵_학습_설계.md §4.2.

재는 것(녹화마다, evaluate는 녹화를 합친 pooled도 낸다)
- end_m: 마지막 60초 구간의 위치 오차 중앙값. p50_m, p90_m: 전체 구간 위치 오차. within_4m: 4 m 이하 프레임 비율.
  정렬은 첫 프레임에서 정답에 맞춘다(map_eval.align과 같은 규약).
- drift: 창 60, 120초마다 구간 처음에서 정답에 다시 맞춘 뒤의 끝 위치 오차(map_eval.drift_windows).
- revisit: 같은 곳(정답 1.5 m 이내)에 120초 넘게 지나 다시 왔을 때 보정된 위치 사이 거리.
- closures: 받은 보정의 수와 분당 수, 맞은 기억이 실제로 3 m, 5 m 이내인 비율, 5 m 넘게 틀린 수.
- map: 재생이 끝난 뒤 기억에 적힌 위치(LoopCloser.positions())의 채점. 위의 end_m 등은 그때그때의 추정(track)이고,
  --refit on이면 보정을 받을 때 지나간 기억의 위치도 고쳐져 둘이 달라진다. 기억 위치를 track과 같은 정렬(track의 첫 점 기준)로
  정답 좌표계에 옮겨 p50_m, p90_m, within_4m(기억에 적힌 위치와 그 프레임의 정답 위치 사이)과 revisit(revisit과 같은 쌍의
  기억 위치 사이 거리)을 낸다. refit이 꺼져 있으면 map은 track 기준 값과 같다.
baseline은 accept_dist를 음수로 해 아무것도 받지 않는 재생이다(오도메트리 그대로).

live: 재생이 아니라 실제 실행이 남긴 세션 폴더를 같은 지표(score)로 채점한다. 보정된 궤적은 pose_est의 x, z(보정 반영),
기준선은 보정 전 궤적(x - ox, z - oz)이고 둘 다 보정 전 궤적의 첫 장면 기준으로 정답에 맞춘다. closures는 loop_closed 사건에서
읽고 true_m은 frame_ns와 key_ns의 정답 위치 사이 거리다(시각이 정답 범위 밖이면 true_m 없이 세어 loop_closed.unscored에 남긴다).
유효한 실행은 capture_fresh가 0.9 이상, summary.json의 agent.place_perception.available가 true, agent.map.loop.observed가 0 초과다.

실행: qa 폴더에서
  python -m agent.eval.loop_eval cache <session_dir>:<truth.jsonl> ... --encoders dinov2_vits14 --out-dir runs [--step 3]
  python -m agent.eval.loop_eval replay runs/a.npz runs/b.npz --key dinov2_vits14:cls --accept 0.3 [--out path]
  python -m agent.eval.loop_eval grid runs/a.npz runs/b.npz --key dinov2_vits14:cls --accept 0.2,0.3,0.4 --gain 0.5,1 [--out path]
  python -m agent.eval.loop_eval live <session_dir>:<truth.jsonl> ... [--step 3] [--out path]
replay의 옵션: --yaw-deg 22.5 --min-age-s 20 --gate-base 4 --gate-rate 0.15 --gate-max 24 --gain 1 --confirm 1
  --confirm-m 3 --fix-noise none(또는 0 이상의 숫자) --refit off(또는 on).
grid는 --accept, --gate-rate, --gate-max, --gain, --confirm, --fix-noise, --refit에 쉼표로 여러 값을 받아 모든 조합을
돌린다(바깥부터 이 순서). --select end|within4|map으로 best를 고르는 기준을 바꾼다(기본 end: pooled end_m 중앙값 최소,
within4: pooled within_4m 최대, map: pooled map.revisit.within_5m 최대. 어느 것이든 같으면 wrong_5m 최소, 그다음 앞선 것).
--out이 있으면 표준 출력에는 JSON을 찍지 않는다(live는 유효 수와 end_m 중앙값 한 줄만 찍는다).
주의: confirm은 연속 프레임 수라 --step(프레임 간격)에 따라 뜻이 달라진다. 실행 중에 부르는 빈도와 맞춰야 한다.
"""
import argparse
import bisect
import dataclasses
import itertools
import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np

from agent.eval import map_eval, place_eval
from agent.timeline.store import read_events
from agent.world.loopclose import LoopCloser, LoopConfig

_NS = 1_000_000_000
_END_WINDOW_NS = 60 * _NS               # end_m을 재는 마지막 구간
_REVISIT_GAP_NS = 120 * _NS             # 같은 곳으로 다시 온 것으로 치는 최소 시간 차
_REVISIT_TRUTH_M = 1.5                  # 같은 곳으로 치는 정답 거리
_DRIFT_WINDOWS_S = (60, 120)


# ------------------------------------------------------------------ 녹화 읽기와 캐시

def _lerp_pose(lt, track, t):
    """오도메트리 궤적의 시각 t에서의 (x, z, yaw). 위치는 직선, yaw는 짧은 쪽으로 도는 직선 보간. t는 궤적 범위 안이다."""
    k = bisect.bisect_right(lt, t)
    a = track[k - 1]
    if k >= len(track):
        return a[1], a[2], a[3]
    b = track[k]
    f = (t - a[0]) / (b[0] - a[0])
    return (a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f,
            a[3] + map_eval._wrap(b[3] - a[3]) * f)


def load_run(session_dir, truth_path, step=3, encoders=(), encoder_factory=None):
    """녹화 하나를 재생용 dict로 읽는다.

    {'name', 't'(int64 (N,)), 'truth'(float64 (N,3): x, z, yaw), 'odo'(float64 (N,3): 보정 전 오도메트리 좌표계 x, z, yaw),
     'vecs'({'<인코더>:cls'|'<인코더>:mean': float32 (N,D)})}.
    프레임 시각의 오도메트리 자세는 pose_est를 보간해 얻고, pose_est 범위 밖 프레임은 버린다.
    재생의 한계: 보간은 앞뒤 pose_est를 쓰므로 뒤쪽 점은 실행 중 그 시점에는 아직 없던 값이고, 정답 로그가 덮지 않는 시각의 프레임은 _rows가 버린다.
    pose_est가 없거나 쓸 프레임이 없으면 ValueError."""
    timeline = Path(session_dir) / 'timeline.jsonl'
    if not timeline.is_file():
        raise ValueError(f'timeline.jsonl이 없습니다: {timeline}')
    live = map_eval.live_track(read_events(str(timeline)), raw=True)       # 재생에는 보정 전 오도메트리를 넣는다
    if not live:
        raise ValueError(f'timeline.jsonl에 pose_est가 없습니다: {timeline}')
    rows = place_eval._rows(session_dir, truth_path, step, place_eval._load_encoders(encoders, encoder_factory),
                            keep_unroomed=True)           # 실행 중에는 문간 프레임도 들어오므로 정답으로 거르지 않는다
    lt = [p[0] for p in live]
    rows = [r for r in rows if lt[0] <= r['t'] <= lt[-1]]
    if not rows:
        raise ValueError(f'pose_est 범위 안에 쓸 프레임이 없습니다: {session_dir}')
    names = [f'{n}:{kind}' for n in encoders for kind in ('cls', 'mean')]
    return {'name': Path(session_dir).name,
            't': np.array([r['t'] for r in rows], dtype=np.int64),
            'truth': np.array([[r['x'], r['z'], r['yaw']] for r in rows], dtype=np.float64),
            'odo': np.array([_lerp_pose(lt, live, r['t']) for r in rows], dtype=np.float64),
            'vecs': {k: np.stack([r[k] for r in rows]).astype(np.float32) for k in names}}


def save_run(run, path):
    """run을 npz로 저장한다. 서술자 키는 vec_keys에 적고 vec_0, vec_1, ...에 담는다."""
    keys = list(run['vecs'])
    arrays = {f'vec_{i}': run['vecs'][k] for i, k in enumerate(keys)}
    with open(path, 'wb') as f:
        np.savez_compressed(f, name=np.array(run['name']), t=run['t'], truth=run['truth'], odo=run['odo'],
                            vec_keys=np.array(keys, dtype=str), **arrays)


def read_run(path):
    """save_run이 쓴 npz를 같은 dict로 읽는다."""
    with np.load(path) as z:
        keys = [str(k) for k in z['vec_keys']]
        return {'name': str(z['name']), 't': z['t'].astype(np.int64), 'truth': z['truth'].astype(np.float64),
                'odo': z['odo'].astype(np.float64),
                'vecs': {k: z[f'vec_{i}'].astype(np.float32) for i, k in enumerate(keys)}}


# ------------------------------------------------------------------ 재생

def replay(run, key, config):
    """프레임 순서대로 LoopCloser에 흘려 (track, closures, kf)를 낸다.

    track은 float64 (N,2): 프레임마다 observe 뒤의 correct(오도메트리 x, z). closures는 Closure마다 dict
    {'i', 'keyframe', 't_ns', 'dist', 'dx', 'dz', 'radius_m', 'true_m'}. 모든 프레임을 observe하므로
    keyframe 번호가 곧 프레임 번호이고, true_m은 두 프레임의 정답 위치 사이 거리다.
    kf는 재생이 끝난 뒤 기억에 적힌 위치(LoopCloser.positions(), (N,2)). refit이 꺼져 있으면 track과 같다."""
    if key not in run['vecs']:
        raise ValueError(f'서술자 키가 없습니다: {key!r} (있는 것: {", ".join(run["vecs"]) or "없음"})')
    vecs, odo, truth = run['vecs'][key], run['odo'], run['truth']
    closer = LoopCloser(config)
    track = np.zeros((len(run['t']), 2), dtype=np.float64)
    closures = []
    for i, t in enumerate(run['t']):
        c = closer.observe(int(t), odo[i, 0], odo[i, 1], odo[i, 2], vecs[i])
        if c is not None:
            closures.append({'i': i, 'keyframe': c.keyframe, 't_ns': c.t_ns, 'dist': c.dist, 'dx': c.dx, 'dz': c.dz,
                             'radius_m': c.radius_m,
                             'true_m': float(math.hypot(*(truth[i, :2] - truth[c.keyframe, :2])))})
        track[i] = closer.correct(odo[i, 0], odo[i, 1])
    return track, closures, closer.positions()


# ------------------------------------------------------------------ 채점

def _fraction(values, limit):
    return float(np.mean(np.asarray(values) <= limit))


def _revisit_dists(t, truth, track):
    """프레임 쌍 (i < j) 가운데 시각 차가 120초 넘고 정답 위치가 1.5 m 이하인 쌍의 보정된 위치 사이 거리."""
    out = []
    for i in range(len(t) - 1):
        near = ((t[i + 1:] - t[i] > _REVISIT_GAP_NS)
                & (np.hypot(*(truth[i + 1:, :2] - truth[i, :2]).T) <= _REVISIT_TRUTH_M))
        out.append(np.hypot(*(track[i + 1:][near] - track[i]).T))
    return np.concatenate(out) if out else np.zeros(0)


def _dist_summary(d):
    """거리 목록의 {'n', 'p50_m', 'p90_m', 'within_5m'}. 비었으면 n 0과 None."""
    return ({'n': len(d), 'p50_m': float(np.percentile(d, 50)), 'p90_m': float(np.percentile(d, 90)),
             'within_5m': _fraction(d, 5.0)} if len(d) else
            {'n': 0, 'p50_m': None, 'p90_m': None, 'within_5m': None})


def score(run, track, closures, kf=None, anchor=None):
    """보정된 궤적을 정답과 대조한 dict. 정렬은 첫 프레임에서 한다(map_eval.align과 같은 규약).

    map은 기억에 적힌 위치(kf. None이면 track)의 채점이다. kf도 track의 첫 점을 기준으로 같은 각, 같은 이동으로
    정답 좌표계에 옮긴다(kf[0]이 기준이 아니다). anchor((x, z))를 주면 track의 첫 점 대신 그 점을 기준으로 맞춘다
    (실행 채점에서 보정된 궤적도 보정 전 궤적의 첫 점으로 맞추려고 쓴다)."""
    t, truth, odo = run['t'], run['truth'], run['odo']
    track = np.asarray(track, dtype=np.float64)
    kf = track if kf is None else np.asarray(kf, dtype=np.float64)
    a0 = track[0] if anchor is None else np.asarray(anchor, dtype=np.float64)

    def align(p):
        dx, dz = map_eval._rot(p[:, 0] - a0[0], p[:, 1] - a0[1], truth[0, 2] - odo[0, 2])
        return np.stack([truth[0, 0] + dx, truth[0, 1] + dz], axis=1)

    aligned = align(track)
    err = np.hypot(aligned[:, 0] - truth[:, 0], aligned[:, 1] - truth[:, 1])
    out = {'end_m': float(np.median(err[t >= t[-1] - _END_WINDOW_NS])),
           'p50_m': float(np.percentile(err, 50)), 'p90_m': float(np.percentile(err, 90)),
           'within_4m': _fraction(err, 4.0)}

    # drift_windows는 yaw를 직선 보간하므로 360도 경계에서 끊기지 않게 펼친다(회전량만 쓰여 값은 같다)
    yaw = np.degrees(np.unwrap(np.radians(odo[:, 2])))
    est = [(int(a), float(x), float(z), float(y)) for a, (x, z), y in zip(t, track, yaw)]
    ref = [(int(a), float(x), float(z), float(y), None) for a, (x, z, y) in zip(t, truth)]
    dw = map_eval.drift_windows(est, ref, _DRIFT_WINDOWS_S)
    out['drift'] = {str(w): {k: dw[w][k] for k in ('p50', 'p90', 'n')} for w in _DRIFT_WINDOWS_S}

    out['revisit'] = _dist_summary(_revisit_dists(t, truth, track))

    n = len(closures)
    true_m = [c['true_m'] for c in closures]
    minutes = (t[-1] - t[0]) / _NS / 60.0
    out['closures'] = ({'n': n, 'per_min': n / minutes if minutes > 0 else None,
                        'within_3m': _fraction(true_m, 3.0), 'within_5m': _fraction(true_m, 5.0),
                        'wrong_5m': sum(1 for v in true_m if v > 5.0), 'true_m_p50': float(np.median(true_m))}
                       if n else
                       {'n': 0, 'per_min': 0.0, 'within_3m': None, 'within_5m': None, 'wrong_5m': 0,
                        'true_m_p50': None})

    placed = align(kf)
    merr = np.hypot(placed[:, 0] - truth[:, 0], placed[:, 1] - truth[:, 1])
    out['map'] = {'p50_m': float(np.percentile(merr, 50)), 'p90_m': float(np.percentile(merr, 90)),
                  'within_4m': _fraction(merr, 4.0), 'revisit': _dist_summary(_revisit_dists(t, truth, kf))}      # 쌍 사이 거리는 회전·이동에 변하지 않아 정렬 전 값을 쓴다
    return out


def _count(fraction, n):
    """비율과 분모에서 개수를 되살린다(fraction은 개수 ÷ n으로 만든 값이다)."""
    return int(round(fraction * n)) if n and fraction is not None else 0


def _pooled(results, frames):
    """녹화별 score 결과들(results)과 프레임 수들(frames)을 합친 pooled dict. evaluate와 live_evaluate가 같이 쓴다."""
    ends = [r['end_m'] for r in results]
    cn = sum(r['closures']['n'] for r in results)
    c3 = sum(_count(r['closures']['within_3m'], r['closures']['n']) for r in results)
    c5 = sum(_count(r['closures']['within_5m'], r['closures']['n']) for r in results)
    rn = sum(r['revisit']['n'] for r in results)
    r5 = sum(_count(r['revisit']['within_5m'], r['revisit']['n']) for r in results)
    f4 = sum(_count(r['within_4m'], n) for r, n in zip(results, frames))
    m4 = sum(_count(r['map']['within_4m'], n) for r, n in zip(results, frames))
    mn = sum(r['map']['revisit']['n'] for r in results)
    m5 = sum(_count(r['map']['revisit']['within_5m'], r['map']['revisit']['n']) for r in results)
    pooled = {'end_m_median': statistics.median(ends) if ends else None, 'end_m_runs': ends,
              'runs_within_4m': sum(1 for v in ends if v <= 4.0), 'runs': len(results),
              'closures': {'n': cn, 'within_3m': c3 / cn if cn else None, 'within_5m': c5 / cn if cn else None,
                           'wrong_5m': sum(r['closures']['wrong_5m'] for r in results)},
              'revisit': {'n': rn, 'within_5m': r5 / rn if rn else None},
              'within_4m': f4 / sum(frames) if frames else None,
              'map': {'within_4m': m4 / sum(frames) if frames else None,
                      'revisit': {'n': mn, 'within_5m': m5 / mn if mn else None}}}
    return pooled


def evaluate(runs, key, config):
    """녹화들을 같은 설정으로 재생해 채점한다. {'config', 'key', 'runs': [{'name', **score}], 'pooled'}."""
    results = []
    for run in runs:
        track, closures, kf = replay(run, key, config)
        results.append({'name': run['name'], **score(run, track, closures, kf)})
    pooled = _pooled(results, [len(run['t']) for run in runs])
    return {'config': dataclasses.asdict(config), 'key': key, 'runs': results, 'pooled': pooled}


def _higher_is_better(v):
    """None은 가장 나쁜 값으로 치고, 클수록 앞서도록 부호를 바꾼 정렬 값."""
    return math.inf if v is None else -v


_SELECT = {
    'end': lambda p: p['end_m_median'],
    'within4': lambda p: _higher_is_better(p['within_4m']),
    'map': lambda p: _higher_is_better(p['map']['revisit']['within_5m']),
}


def grid(runs, key, configs, select='end'):
    """설정마다 evaluate를 돌려 {'results': [{'config', 'pooled'}], 'best': 번호, 'select': select}.

    고르는 규칙(어느 것이든 같으면 closures.wrong_5m이 작은 것, 그래도 같으면 앞선 것):
    end는 pooled의 end_m_median이 가장 작은 것, within4는 pooled within_4m이 가장 큰 것,
    map은 pooled map.revisit.within_5m이 가장 큰 것(None은 가장 나쁜 것). 모르는 select는 ValueError."""
    if select not in _SELECT:
        raise ValueError(f'--select는 {", ".join(_SELECT)} 중 하나여야 합니다: {select!r}')
    results = []
    for config in configs:
        r = evaluate(runs, key, config)
        results.append({'config': r['config'], 'pooled': r['pooled']})
    best = min(range(len(results)),
               key=lambda i: (_SELECT[select](results[i]['pooled']), results[i]['pooled']['closures']['wrong_5m'], i),
               default=None)
    return {'results': results, 'best': best, 'select': select}


# ------------------------------------------------------------------ 실행(live) 채점

def _read_summary(session_dir):
    """세션 폴더의 summary.json을 dict로. 없거나 읽을 수 없거나 dict가 아니면 None."""
    try:
        d = json.loads((Path(session_dir) / 'summary.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    return d if isinstance(d, dict) else None


def _dig(d, *keys):
    """중첩 dict에서 keys를 따라 간 값. 중간에 막히면 None."""
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def _live_closures(events, truth_path):
    """loop_closed 사건들을 score가 읽는 closures 형식으로. 반환: (true_m이 든 closures, 사건 수).

    true_m은 frame_ns와 key_ns의 정답 위치 사이 거리다. 정답 위치는 _rows와 같은 규칙(그 시각 바로 뒤 pose)으로 찾고,
    시각이 정답 범위 밖이거나 숫자가 아니면 그 보정은 closures에 넣지 않는다(사건 수에는 들어간다)."""
    _, poses = map_eval.truth_track(truth_path)
    pt = [p[0] for p in poses]

    def at(ns):
        i = bisect.bisect_left(pt, ns)
        return None if i <= 0 or i >= len(pt) else poses[i]

    seen, closures = 0, []
    for e in events:
        d = e.get('data')
        if e.get('kind') != 'loop_closed' or not isinstance(d, dict):
            continue
        seen += 1
        fn, kn = d.get('frame_ns'), d.get('key_ns')
        if not (map_eval._num(fn) and map_eval._num(kn)):
            continue
        a, b = at(int(fn)), at(int(kn))
        if a is None or b is None:
            continue
        closures.append({'keyframe': d.get('keyframe'), 't_ns': int(fn), 'dist': d.get('dist'), 'dx': d.get('dx'),
                         'dz': d.get('dz'), 'radius_m': d.get('radius_m'),
                         'true_m': float(math.hypot(a[1] - b[1], a[2] - b[2]))})
    return closures, seen


def live_run(session_dir, truth_path, step=3):
    """실행이 끝난 세션 폴더를 재생과 같은 지표(score)로 채점한다.

    {'name', 'valid', 'reasons', 'meta', 'loop_closed', 'result', 'baseline'}.
    result는 보정된 궤적(pose_est의 x, z), baseline은 보정 전 궤적(x - ox, z - oz)의 채점이다. 장면 시각 t, 정답, 오도메트리는
    load_run이 재생과 같게 만든다. 두 궤적 모두 보정 전 궤적의 첫 장면을 정답에 맞춰(score의 anchor) 같은 정렬을 쓴다.
    loop_closed는 {'events', 'scored', 'unscored'}: 사건 수와 true_m을 낼 수 있어 closures에 든 수, 시각이 정답 범위 밖이어서
    빠진 수. valid는 capture_fresh가 0.9 이상이고 summary.json의 agent.place_perception.available가 true이고
    agent.map.loop.observed가 0 초과일 때만 참이고, 아니면 reasons에 이유가 든다.
    meta에는 observed를 pose_est가 덮는 실행 초(run_s)로 나눈 observed_hz(장면 빈도, 목표 2.6~2.9 Hz)를 남긴다.
    timeline.jsonl이나 pose_est가 없거나 쓸 프레임이 없으면 ValueError(load_run과 같다)."""
    session_dir = Path(session_dir)
    run = load_run(session_dir, truth_path, step=step, encoders=())
    events = read_events(str(session_dir / 'timeline.jsonl'))
    corrected = map_eval.live_track(events)
    raw = map_eval.live_track(events, raw=True)
    ct = [p[0] for p in corrected]
    track = np.array([_lerp_pose(ct, corrected, int(t))[:2] for t in run['t']], dtype=np.float64)
    odo = run['odo'][:, :2]
    closures, seen = _live_closures(events, truth_path)
    result = score(run, track, closures, anchor=odo[0])
    baseline = score(run, odo, [], anchor=odo[0])

    reasons = []
    summary = _read_summary(session_dir)
    fresh = map_eval.capture_fresh(session_dir)
    avail = _dig(summary, 'agent', 'place_perception', 'available')
    observed = _dig(summary, 'agent', 'map', 'loop', 'observed')
    observed = observed if isinstance(observed, int) and not isinstance(observed, bool) else None
    if summary is None:
        reasons.append('summary.json이 없거나 읽을 수 없습니다')
    else:
        if fresh is None:
            reasons.append('summary.json에 capture 통계(frames, grabbed)가 없습니다')
        elif fresh < map_eval.CAPTURE_FRESH_MIN:
            reasons.append(f'capture_fresh {fresh:.3f}이 {map_eval.CAPTURE_FRESH_MIN} 미만입니다')
        if avail is not True:
            reasons.append(f'agent.place_perception.available가 true가 아닙니다: {avail!r}')
        if observed is None:
            reasons.append('agent.map.loop.observed가 없거나 정수가 아닙니다')
        elif observed <= 0:
            reasons.append('agent.map.loop.observed가 0입니다(장면을 한 번도 보지 못했습니다)')
    run_s = (raw[-1][0] - raw[0][0]) / _NS
    meta = {'frames': len(run['t']), 'capture_fresh': fresh, 'place_perception_available': avail, 'observed': observed,
            'run_s': run_s, 'observed_hz': observed / run_s if observed is not None and run_s > 0 else None}
    return {'name': run['name'], 'valid': not reasons, 'reasons': reasons, 'meta': meta,
            'loop_closed': {'events': seen, 'scored': len(closures), 'unscored': seen - len(closures)},
            'result': result, 'baseline': baseline}


def live_evaluate(pairs, step=3):
    """[(세션 폴더, 정답 로그)]마다 live_run(step)을 돌려 합친다.

    {'runs': [live_run 결과], 'valid_runs', 'total_runs', 'invalid': [{'name', 'reasons'}], 'pooled', 'baseline'}.
    pooled와 baseline은 유효한 실행만 _pooled한 값(보정된 궤적, 보정 전 궤적)이다. live_run이 ValueError를 내는 세션
    (pose_est 없음 등)은 무효로 치고 result·baseline이 None인 항목으로 남긴다."""
    runs = []
    for sess, truth in pairs:
        try:
            runs.append(live_run(sess, truth, step))
        except ValueError as ex:
            runs.append({'name': Path(sess).name, 'valid': False, 'reasons': [str(ex)], 'meta': {},
                         'loop_closed': None, 'result': None, 'baseline': None})
    ok = [r for r in runs if r['valid']]
    frames = [r['meta']['frames'] for r in ok]
    return {'runs': runs, 'valid_runs': len(ok), 'total_runs': len(runs),
            'invalid': [{'name': r['name'], 'reasons': r['reasons']} for r in runs if not r['valid']],
            'pooled': _pooled([r['result'] for r in ok], frames),
            'baseline': _pooled([r['baseline'] for r in ok], frames)}


# ------------------------------------------------------------------ CLI

def _values(text, cast, name, many):
    """옵션 값 문자열을 cast한 목록으로. many가 아니면 값이 하나여야 한다."""
    try:
        vals = [cast(v) for v in text.split(',')]
    except ValueError:
        raise ValueError(f'{name} 값이 올바르지 않습니다: {text!r}')
    if len(vals) != 1 and not many:
        raise ValueError(f'{name}은 값이 하나여야 합니다: {text!r}')
    return vals


def _fix_noise(text):
    """'none'이면 None, 아니면 0 이상의 숫자."""
    if text.strip().lower() == 'none':
        return None
    v = float(text)
    if not v >= 0:
        raise ValueError(text)
    return v


def _refit(text):
    """'off'면 False, 'on'이면 True."""
    v = {'off': False, 'on': True}.get(text.strip().lower())
    if v is None:
        raise ValueError(text)
    return v


def _configs(args, many):
    """CLI 옵션에서 LoopConfig 목록. many면 accept, gate-rate, gate-max, gain, confirm, fix-noise, refit의 모든 조합을
    (앞의 것이 바깥으로) 만든다."""
    one = lambda text, cast, name: _values(text, cast, name, False)[0]
    accepts = _values(args.accept, float, '--accept', many)
    rates = _values(args.gate_rate, float, '--gate-rate', many)
    maxes = _values(args.gate_max, float, '--gate-max', many)
    gains = _values(args.gain, float, '--gain', many)
    confirms = _values(args.confirm, int, '--confirm', many)
    noises = _values(args.fix_noise, _fix_noise, '--fix-noise', many)
    refits = _values(args.refit, _refit, '--refit', many)
    fixed = {'yaw_deg': one(args.yaw_deg, float, '--yaw-deg'),
             'min_age_ns': int(round(one(args.min_age_s, float, '--min-age-s') * _NS)),
             'gate_base_m': one(args.gate_base, float, '--gate-base'),
             'confirm_m': one(args.confirm_m, float, '--confirm-m')}
    return [LoopConfig(accept_dist=a, gate_rate_mps=r, gate_max_m=m, gain=g, confirm=c, fix_noise_m=n, refit=f, **fixed)
            for a, r, m, g, c, n, f in itertools.product(accepts, rates, maxes, gains, confirms, noises, refits)]


def _emit(result, out):
    """소수 3자리로 반올림한 JSON을 --out이 있으면 그 파일에만, 없으면 표준 출력에 쓴다."""
    text = json.dumps(map_eval._round(result), ensure_ascii=False, indent=2)
    if out:
        Path(out).write_text(text + '\n', encoding='utf-8')
    else:
        print(text)


def _cache_cmd(args):
    pairs = []
    for arg in args.runs:
        pair = map_eval._split_run(arg)
        if pair is None:
            return map_eval._fail(f'<session_dir>:<truth.jsonl> 형식이 아니거나 경로가 없습니다: {arg}')
        pairs.append(pair)
    names = [n.strip() for n in args.encoders.split(',') if n.strip()]
    if not names:
        return map_eval._fail('--encoders에 인코더 이름이 하나는 있어야 합니다')
    out_dir = Path(args.out_dir)
    try:
        loaded = {n: enc for n, enc in place_eval._load_encoders(names, None)}      # 인코더는 한 번만 올린다
        out_dir.mkdir(parents=True, exist_ok=True)
        for sess, truth in pairs:
            run = load_run(sess, truth, args.step, names, loaded.__getitem__)
            save_run(run, out_dir / f'{run["name"]}.npz')
    except ValueError as ex:
        return map_eval._fail(ex)
    return 0


def _live_cmd(args):
    pairs = []
    for arg in args.runs:
        pair = map_eval._split_run(arg)
        if pair is None:
            return map_eval._fail(f'<session_dir>:<truth.jsonl> 형식이 아니거나 경로가 없습니다: {arg}')
        pairs.append(pair)
    try:
        result = live_evaluate(pairs, args.step)
    except ValueError as ex:
        return map_eval._fail(ex)
    _emit(result, args.out)
    if args.out:
        print(f'live: 유효 {result["valid_runs"]}/{result["total_runs"]}, '
              f'end_m 중앙값 {map_eval._round(result["pooled"]["end_m_median"])}')
    return 0


def _load_runs(paths):
    for p in paths:
        if not Path(p).is_file():
            raise ValueError(f'파일이 없습니다: {p}')
    return [read_run(p) for p in paths]


def _replay_cmd(args):
    try:
        runs = _load_runs(args.runs)
        config = _configs(args, False)[0]
        result = {'baseline': evaluate(runs, args.key, dataclasses.replace(config, accept_dist=-1.0)),
                  'result': evaluate(runs, args.key, config)}
    except ValueError as ex:
        return map_eval._fail(ex)
    _emit(result, args.out)
    return 0


def _grid_cmd(args):
    try:
        runs = _load_runs(args.runs)
        configs = _configs(args, True)
        g = grid(runs, args.key, configs, args.select)
        result = {'baseline': evaluate(runs, args.key, dataclasses.replace(configs[0], accept_dist=-1.0)), 'grid': g}
    except ValueError as ex:
        return map_eval._fail(ex)
    _emit(result, args.out)
    return 0


def _add_config_args(p, accept_help, many):
    p.add_argument('runs', nargs='+', help='cache가 쓴 run.npz')
    p.add_argument('--key', required=True, help="서술자 키('<인코더>:cls' 또는 '<인코더>:mean')")
    p.add_argument('--accept', required=True, help=accept_help)
    p.add_argument('--yaw-deg', default='22.5', help='기억과 방향 차 한계(도, 기본 22.5)')
    p.add_argument('--min-age-s', default='20', help='이보다 최근 기억은 뺀다(초, 기본 20)')
    p.add_argument('--gate-base', default='4', help='위치 좁히기 반경 바탕(m, 기본 4)')
    p.add_argument('--gate-rate', default='0.15', help='반경이 늘어나는 빠르기(m/s, 기본 0.15)' + (' 쉼표 가능' if many else ''))
    p.add_argument('--gate-max', default='24', help='반경 상한(m, 기본 24)' + (' 쉼표 가능' if many else ''))
    p.add_argument('--gain', default='1', help='보정량에 곱하는 값(기본 1)' + (' 쉼표 가능' if many else ''))
    p.add_argument('--confirm', default='1', help='연속 확인 횟수(기본 1)' + (' 쉼표 가능' if many else ''))
    p.add_argument('--confirm-m', default='3', help='연속 제안의 보정량 차이 한계(m, 기본 3)')
    p.add_argument('--fix-noise', default='none',
                   help='none 또는 0 이상의 숫자(더 확실한 기억으로만 고친다. 기본 none)' + (' 쉼표 가능' if many else ''))
    p.add_argument('--refit', default='off',
                   help='off | on(보정을 받을 때 지나간 기억의 위치도 고친다. 기본 off)' + (' 쉼표 가능' if many else ''))
    p.add_argument('--out', help='결과 JSON을 저장할 경로(있으면 표준 출력에는 찍지 않는다)')


def main(argv=None):
    ap = argparse.ArgumentParser(prog='loop_eval', description='돌아온 곳 확인 채점')
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('cache', help='녹화를 읽어 인코더 서술자와 함께 npz로 저장')
    c.add_argument('runs', nargs='+', help='<session_dir>:<truth.jsonl>')
    c.add_argument('--encoders', required=True, help='인코더 이름을 쉼표로(dinov2_vits14,dinov2_vitb14)')
    c.add_argument('--step', type=int, default=3, help='프레임을 몇 장에 1장씩 쓸지(기본 3)')
    c.add_argument('--out-dir', required=True, help='<세션 폴더 이름>.npz를 쓸 폴더')
    lv = sub.add_parser('live', help='실행이 끝난 세션 폴더를 재생과 같은 지표로 채점(보정된 궤적과 보정 전 기준선)')
    lv.add_argument('runs', nargs='+', help='<session_dir>:<truth.jsonl>')
    lv.add_argument('--step', type=int, default=3, help='프레임을 몇 장에 1장씩 쓸지(기본 3)')
    lv.add_argument('--out', help='결과 JSON을 저장할 경로(있으면 표준 출력에는 한 줄 요약만 찍는다)')
    _add_config_args(sub.add_parser('replay', help='설정 하나로 재생해 baseline과 함께 채점'),
                     '서술자 거리 문턱(제곱 L2)', False)
    g = sub.add_parser('grid', help='쉼표 값들의 모든 조합을 재생해 채점')
    _add_config_args(g, '서술자 거리 문턱들(쉼표)', True)
    g.add_argument('--select', default='end',
                   help='best를 고르는 기준: end(end_m 중앙값 최소) | within4(within_4m 최대) | map(map.revisit.within_5m 최대). 기본 end')
    args = ap.parse_args(argv)
    if args.cmd == 'cache':
        return _cache_cmd(args)
    if args.cmd == 'live':
        return _live_cmd(args)
    return _replay_cmd(args) if args.cmd == 'replay' else _grid_cmd(args)


if __name__ == '__main__':
    sys.exit(main())
