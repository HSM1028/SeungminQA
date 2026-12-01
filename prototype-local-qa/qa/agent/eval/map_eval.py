"""자세·방문 범위 채점 도구. 녹화한 실행(타임라인 + 프레임 + 아레나 정답 로그)으로 잰다.

(1) 에이전트가 자기 입력으로 추정한 자세가 정답과 얼마나 다른가(pose_error, drift_windows),
(2) 방을 얼마나 빨리 다 돌았는가(coverage, gate).
추정은 실행 중과 같은 agent.world.odometry.Odometry로 타임라인의 intent를 다시 흘려 얻는다.
11-21 임시 스크립트(spikes/odometry_check_1121.py, 46_맵_학습_설계.md §3·§5)를 정식으로 옮긴 것이다.

실행: qa 폴더에서
  python -m agent.eval.map_eval pose <session_dir> <truth.jsonl> [--card path] [--parity-1121] [--out path]
  python -m agent.eval.map_eval gate <session_dir>:<truth.jsonl> ... [--limit-s 300] [--out path]
"""
import argparse
import bisect
import copy
import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from agent.eval import oracle_arena
from agent.harness.recorder import list_frames
from agent.metrics.continuity import percentile, wilson
from agent.perception.signals import motion, thumbnail
from agent.timeline.store import read_events
from agent.world.gamecard import GameCard
from agent.world.odometry import STILL_MOTION, Odometry

_NS = 1_000_000_000
_GRID_MS = 50                                   # 정지 판정 없이 재생할 때(raw)의 프레임 간격
_HORIZONS = (30, 60, 120, 300, 600, 900)
_HORIZONS_1121 = (30, 60, 120, 300, 600, 890)
_GAMES_DIR = Path(__file__).resolve().parents[2] / 'games'


# ------------------------------------------------------------------ 입력 읽기

def truth_track(path):
    """(header, [(t_ns, x, z, yaw, room), ...]). clock이 qpc_raw가 아니면 ValueError."""
    header, poses, _ = oracle_arena.load(path)
    clock = oracle_arena.header_clock(header)
    if clock != 'qpc_raw':
        raise ValueError(f'정답 로그의 시계가 qpc_raw가 아니라 타임라인과 맞출 수 없습니다: {clock}')
    track = [(oracle_arena.qpc_to_ns(p['qpc'], header), p['pos'][0], p['pos'][2],
              p.get('yaw', 0.0), p.get('room')) for p in poses]
    return header, track


def frame_motion(frames_dir):
    """녹화 프레임을 시각순으로 읽어 [(t_ns, 직전 프레임 대비 화면 변화)]. 첫 프레임은 0.0."""
    out = []
    prev = None
    for f in list_frames(frames_dir, 0, 2 ** 63 - 1):
        with Image.open(f) as im:
            thumb = thumbnail(np.asarray(im.convert('RGB')))
        out.append((int(f.name.split('_')[0]), motion(prev, thumb)))
        prev = thumb
    return out


def live_track(events, raw=False):
    """pose_est 사건에서 [(t_ns - lag_ms, x, z, yaw)]. 값이 숫자가 아닌 사건은 건너뛴다.

    pose_est의 x, z는 위치 보정(돌아온 곳 확인)이 반영된 값이고 ox, oz는 그때의 보정량이다.
    raw가 참이면 보정 전 오도메트리 위치(x - ox, z - oz)를 돌려준다. ox, oz가 없거나 숫자가 아니면 0으로 본다
    (옛 녹화는 보정이 없어 두 값이 같다). 거짓이면 사건의 x, z 그대로(보정된 값)다."""
    out = []
    for e in events:
        d = e.get('data')
        if e.get('kind') != 'pose_est' or not isinstance(d, dict):
            continue
        vals = [d.get(k) for k in ('x', 'z', 'yaw')]
        lag = d.get('lag_ms', 0) or 0
        if not all(_num(v) for v in vals) or not _num(lag):
            continue
        x, z = float(vals[0]), float(vals[1])
        if raw:
            ox, oz = d.get('ox'), d.get('oz')
            x -= float(ox) if _num(ox) else 0.0
            z -= float(oz) if _num(oz) else 0.0
        out.append((e['t_ns'] - int(round(lag * 1e6)), x, z, float(vals[2])))
    out.sort(key=lambda r: r[0])
    return out


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


# ------------------------------------------------------------------ 재생

def _odometry(card, start_ns, speed):
    """speed가 있으면 카드의 map.walk_mps 대신 그 값으로 Odometry.from_card를 부른다."""
    if speed is not None:
        data = copy.deepcopy(card.data)
        m = data.get('map') if isinstance(data.get('map'), dict) else {}
        data['map'] = {**m, 'pose_source': 'odometry', 'walk_mps': speed}
        card = GameCard.from_dict(data)
    return Odometry.from_card(card, start_ns)


def _observation_samples(events):
    out = []
    for e in events:
        d = e.get('data')
        if e.get('kind') == 'observation' and isinstance(d, dict):
            sig = d.get('signals')
            m = sig.get('motion', 1.0) if isinstance(sig, dict) else 1.0
            if _num(m):
                out.append((e['t_ns'], float(m)))
    return out


def replay(events, card, *, samples=None, gate='back', speed=None,
           start_ns=None, end_ns=None, step_ms=None, beliefs=True):
    """타임라인의 intent를 Odometry로 재생한다. [(t_ns, x, z, yaw), ...].

    samples: [(t_ns, motion)]. None이면 observation 사건에서 뽑는다. []이면 정지 판정을 하지 않는다(raw).
    gate='back': 표본으로 끝나는 구간이 still이면 그 구간이 정지(실행 중과 같은 뜻).
    gate='hold': 표본의 값이 다음 표본까지의 구간에 적용된다(11-21 스크립트와 같은 뜻).
    첫 점은 항상 (start_ns, 0, 0, 0)이다. 그 뒤로 표본 시각마다(raw는 50 ms 눈금마다) 한 점씩 낸다.
    start_ns·end_ns·step_ms는 11-21 스크립트와 같은 조건을 만들려는 덧붙임이다:
    start_ns 앞의 intent는 버린다, end_ns에 마지막 프레임을 넣는다, step_ms 눈금에도 프레임을 넣는다.
    beliefs: 타임라인에 belief_change가 있으면 게임플레이가 아닌 동안 적분을 끈다(실행 중과 같다). 11-21 재현에서는 끈다.

    실행 중과 같아지는 범위: 같은 intent, 같은 게임플레이 구간, 같은 화면 변화 표본을 주면 같은 자세가 나온다.
    타임라인의 observation은 2 Hz이고 시각이 기록 시각이라, samples를 주지 않으면 실행 중(10 Hz, 캡처 시각)과
    정지 판정이 다르다. 실행 중의 추정 자체는 pose_est(live_track)로 본다.
    """
    if gate not in ('back', 'hold'):
        raise ValueError(f'gate는 back 또는 hold: {gate!r}')
    raw = samples is not None and len(samples) == 0
    if samples is None:
        samples = _observation_samples(events)
    sam = sorted(((int(t), float(m)) for t, m in samples), key=lambda s: s[0])
    st = [s[0] for s in sam]
    intents = sorted(((e['t_ns'], e['data']) for e in events
                      if e.get('kind') == 'intent' and isinstance(e.get('data'), dict)),
                     key=lambda r: r[0])
    if start_ns is None:
        firsts = ([intents[0][0]] if intents else []) + ([st[0]] if st else [])
        if not firsts:
            return []
        start_ns = min(firsts)
    else:
        intents = [r for r in intents if r[0] >= start_ns]

    grid_ns = int((step_ms or _GRID_MS) * 1e6) if (raw or step_ms) else None
    if end_ns is None and grid_ns is not None:
        end_ns = max([start_ns] + st + [e['t_ns'] for e in events if isinstance(e.get('t_ns'), int)])
    times = {t for t in st if t > start_ns and (end_ns is None or t <= end_ns)}
    if grid_ns is not None:
        t = start_ns + grid_ns
        while t <= end_ns:
            times.add(t)
            t += grid_ns
    if end_ns is not None and end_ns > start_ns:
        times.add(end_ns)

    odo = _odometry(card, start_ns, speed)
    # 게임플레이 여부. 믿음이 바뀐 시각이 같은 시각의 intent보다 먼저다(틱 안에서 믿음 → 감시자 → BT 순서)
    stream = [(t, 1, d) for t, d in intents]
    if beliefs:
        changes = [(e['t_ns'], 0, (e.get('data') or {}).get('state_class') == 'gameplay') for e in events
                   if e.get('kind') == 'belief_change' and isinstance(e.get('t_ns'), int)]
        if changes:
            odo.set_active(False, start_ns)       # 실행 중에도 첫 믿음이 서기 전에는 적분하지 않는다
            stream += changes
    stream.sort(key=lambda r: (r[0], r[1]))
    out = [(start_ns, 0.0, 0.0, 0.0)]
    i = 0
    prev = start_ns
    for t in sorted(times):
        while i < len(stream) and stream[i][0] <= t:
            if stream[i][1] == 0:
                odo.set_active(stream[i][2], max(stream[i][0], start_ns))
            else:
                odo.on_intent(stream[i][0], stream[i][2])
            i += 1
        if raw or not sam:
            still = False
        elif gate == 'hold':
            j = bisect.bisect_right(st, prev) - 1
            still = j >= 0 and sam[j][1] < STILL_MOTION
        else:
            j = bisect.bisect_left(st, t)
            still = j < len(sam) and sam[j][1] < STILL_MOTION
        odo.on_frame(t, still)
        p = odo.pose()
        out.append((t, p.x, p.z, p.yaw))
        prev = t
    return out


# ------------------------------------------------------------------ 정렬과 오차

def _wrap(deg):
    return (deg + 180.0) % 360.0 - 180.0


def _rot(dx, dz, deg):
    """추정의 +z가 (sin deg, cos deg) 방향이 되게 (dx, dz)를 돌린다."""
    r = math.radians(deg)
    s, c = math.sin(r), math.cos(r)
    return dx * c + dz * s, -dx * s + dz * c


def align(est, truth):
    """추정 궤적을 정답 좌표계로 옮긴다. 추정의 첫 점 시각 바로 뒤 정답 pose를 기준으로 돌리고 옮긴다."""
    if not est or not truth:
        return []
    tt = [p[0] for p in truth]
    base = truth[min(bisect.bisect_left(tt, est[0][0]), len(truth) - 1)]
    x0, z0, yaw0 = base[1], base[2], base[3]
    out = []
    for t, x, z, yaw in est:
        dx, dz = _rot(x, z, yaw0)
        out.append((t, x0 + dx, z0 + dz, yaw + yaw0))
    return out


def pose_error(est_aligned, truth, horizons_s=_HORIZONS):
    """시점(추정 시작부터 초)마다 가장 가까운 추정 점과 그 시각 바로 뒤 정답 pose의 위치·yaw 차이."""
    est = est_aligned
    result = {'horizons': [], 'yaw_max_deg': None, 'yaw_p50_deg': None, 'yaw_p95_deg': None}
    if not est or not truth:
        return result
    et = [p[0] for p in est]
    tt = [p[0] for p in truth]
    t_end = min(et[-1], tt[-1])
    for h in horizons_s:
        t = et[0] + int(h * _NS)
        if t > t_end:
            continue
        k = bisect.bisect_left(et, t)
        if k > 0 and (k == len(et) or t - et[k - 1] <= et[k] - t):
            k -= 1
        e = est[k]
        p = truth[bisect.bisect_left(tt, t)]
        result['horizons'].append({'s': h, 'pos_m': math.hypot(e[1] - p[1], e[2] - p[2]),
                                   'yaw_deg': _wrap(e[3] - p[3])})
    # 회전하는 순간에는 추정(의도 시각)과 정답(다음 pose, 최대 0.2초 뒤)의 시각이 어긋나 큰 값이 한 번씩 나온다.
    # 그래서 최댓값과 함께 중앙값과 95 백분위를 낸다. 방향 추정이 맞는지는 p95로 본다
    errs = []
    for t, _, _, yaw in est:
        i = bisect.bisect_left(tt, t)
        if i < len(tt):
            errs.append(abs(_wrap(yaw - truth[i][3])))
    errs.sort()
    result['yaw_max_deg'] = errs[-1] if errs else None
    result['yaw_p50_deg'] = errs[len(errs) // 2] if errs else None
    result['yaw_p95_deg'] = errs[min(len(errs) - 1, int(len(errs) * 0.95))] if errs else None
    return result


def _interp(est, et, t):
    """추정의 시각 t에서의 (x, z, yaw). 점 사이는 직선으로 잇는다."""
    k = bisect.bisect_right(et, t)
    if k <= 0:
        return est[0][1:]
    if k >= len(est):
        return est[-1][1:]
    a, b = est[k - 1], est[k]
    f = (t - a[0]) / (b[0] - a[0]) if b[0] > a[0] else 0.0
    return tuple(a[i] + (b[i] - a[i]) * f for i in (1, 2, 3))


def drift_windows(est, truth, windows_s=(10, 30, 60, 120), step_s=5):
    """구간 처음에서 정답에 다시 맞춘 뒤(추정 이동을 정답 시작 위치·방향에 얹는다) 끝 위치 오차의 분포."""
    out = {}
    if est and truth:
        et = [p[0] for p in est]
        tt = [p[0] for p in truth]
        t_end = min(et[-1], tt[-1])
    for w in windows_s:
        errs = []
        if est and truth:
            k = 0
            while True:
                ta = et[0] + int(k * step_s * _NS)
                tb = ta + int(w * _NS)
                if tb > t_end:
                    break
                k += 1
                xa, za, ya = _interp(est, et, ta)
                xb, zb, _ = _interp(est, et, tb)
                pa = truth[bisect.bisect_left(tt, ta)]
                pb = truth[bisect.bisect_left(tt, tb)]
                dx, dz = _rot(xb - xa, zb - za, pa[3] - ya)
                errs.append(math.hypot(pa[1] + dx - pb[1], pa[2] + dz - pb[2]))
        out[w] = ({'p50': percentile(errs, 50), 'p90': percentile(errs, 90), 'max': max(errs), 'n': len(errs)}
                  if errs else {'p50': None, 'p90': None, 'max': None, 'n': 0})
    return out


# ------------------------------------------------------------------ 방문 범위

def coverage(header, truth, t0_ns=None):
    """방마다 처음 들어간 시각(초)과 모든 방을 다 돈 시각. header의 방만 센다. room이 null인 pose는 건너뛴다."""
    ids = [r.get('id') if isinstance(r, dict) else r for r in header.get('rooms') or []]
    if t0_ns is None and truth:
        t0_ns = truth[0][0]
    first = {}
    for p in truth:
        room = p[4]
        if room is not None and room in ids and room not in first:
            first[room] = (p[0] - t0_ns) / _NS
    first = dict(sorted(first.items()))
    done = bool(ids) and len(first) == len(set(ids))
    return {'rooms_total': len(ids), 'rooms_visited': len(first), 'first_visit_s': first,
            't_all_rooms_s': max(first.values()) if done else None}


def gate(results, limit_s=300.0, min_runs=1):
    """실행 여러 번의 coverage로 '모든 방을 limit_s 안에 도는가'를 판정한다. 못 끝낸 실행은 무한대로 친다.
    실행 수가 min_runs보다 적으면 통과로 치지 않는다."""
    ts = [r.get('t_all_rooms_s') for r in results]
    med = statistics.median([math.inf if t is None else t for t in ts]) if ts else math.inf
    med = None if math.isinf(med) else med
    within = sum(1 for t in ts if t is not None and t <= limit_s)
    return {'runs': len(ts), 't_all_rooms_s': ts, 'median_s': med, 'within_limit': within,
            'wilson': list(wilson(within, len(ts))), 'limit_s': limit_s, 'min_runs': min_runs,
            'pass': len(ts) >= min_runs and med is not None and med <= limit_s}


# ------------------------------------------------------------------ 모듈 CLI

def _round(obj):
    """소수 3자리로 반올림(재현 가능한 출력). -0.0은 0.0으로."""
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, float):
        return round(obj, 3) + 0.0 if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _round(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_round(v) for v in obj]
    return obj


def _emit(result, out):
    text = json.dumps(_round(result), ensure_ascii=False, indent=2)
    print(text)
    if out:
        Path(out).write_text(text + '\n', encoding='utf-8')


def _fail(msg):
    print(f'오류: {msg}', file=sys.stderr)
    return 2


def _evaluate(est, truth, horizons):
    aligned = align(est, truth)
    return {'points': len(est), 'pose_error': pose_error(aligned, truth, horizons),
            'drift_windows': drift_windows(aligned, truth)}


def _session_start_ns(events):
    for e in events:
        if e.get('kind') == 'session_start':
            return e['t_ns']
    return None


def _p90_speed(truth):
    """11-21 스크립트의 걷는 속도: 연속한 정답 pose 사이 속도를 정렬해 int(len*0.9)번째."""
    speeds = sorted(math.hypot(b[1] - a[1], b[2] - a[2]) / ((b[0] - a[0]) / _NS)
                    for a, b in zip(truth, truth[1:]) if b[0] > a[0])
    return speeds[int(len(speeds) * 0.9)] if speeds else None


def _find_card(args, events):
    if args.card:
        return Path(args.card)
    game = next((e['data'].get('game') for e in events
                 if e.get('kind') == 'session_start' and isinstance(e.get('data'), dict)), None)
    if not game:
        raise ValueError('--card가 없고 타임라인에 session_start.game도 없습니다')
    return _GAMES_DIR / game / 'gamecard.json'


def _pose_cmd(args):
    sess = Path(args.session_dir)
    tl = sess / 'timeline.jsonl'
    if not sess.is_dir() or not tl.is_file():
        return _fail(f'녹화 폴더나 timeline.jsonl이 없습니다: {sess}')
    if not Path(args.truth).is_file():
        return _fail(f'파일이 없습니다: {args.truth}')
    try:
        header, truth = truth_track(args.truth)
        if not truth:
            raise ValueError('정답 로그에 pose가 없습니다')
        events = read_events(str(tl))
        card_path = _find_card(args, events)
        card = GameCard.load(card_path)
    except ValueError as ex:
        return _fail(ex)
    m = card.data.get('map')
    walk = m.get('walk_mps') if isinstance(m, dict) else None
    if not args.parity_1121 and walk is None:
        return _fail(f'카드에 map.walk_mps가 없습니다: {card_path}')

    result = {'session': sess.name, 'card': card.game}
    methods = {}
    try:
        if args.parity_1121:
            speed = _p90_speed(truth)
            if speed is None:
                return _fail('정답 pose가 모자라 걷는 속도를 구할 수 없습니다')
            t0, t1 = truth[0][0], truth[-1][0]
            kw = dict(speed=speed, gate='hold', start_ns=t0, end_ns=t1, step_ms=_GRID_MS)
            kw['beliefs'] = False                  # 11-21 스크립트는 게임플레이 구간을 보지 않았다
            result['parity'] = {'enabled': True, 'speed_mps': speed}
            methods['raw'] = _evaluate(replay(events, card, samples=[], **kw), truth, _HORIZONS_1121)
            if _observation_samples(events):
                methods['still_2hz'] = _evaluate(replay(events, card, **kw), truth, _HORIZONS_1121)
            else:
                methods['still_2hz'] = None
        else:
            methods['raw'] = _evaluate(replay(events, card, samples=[]), truth, _HORIZONS)
            obs = _observation_samples(events)
            methods['still_2hz'] = _evaluate(replay(events, card, samples=obs), truth, _HORIZONS) if obs else None
            fm = frame_motion(sess / 'frames')
            methods['still_10hz'] = _evaluate(replay(events, card, samples=fm), truth, _HORIZONS) if fm else None
            live = live_track(events)
            methods['live'] = _evaluate(live, truth, _HORIZONS) if live else None
            if any(e.get('kind') == 'pose_est' and isinstance(e.get('data'), dict) and 'ox' in e['data'] for e in events):
                methods['live_raw'] = _evaluate(live_track(events, raw=True), truth, _HORIZONS)     # 보정 전 궤적(live가 보정된 것)
    except ValueError as ex:
        return _fail(ex)
    result['methods'] = methods
    result['coverage'] = {'first_pose': coverage(header, truth),
                          'session_start': coverage(header, truth, _session_start_ns(events))}
    _emit(result, args.out)
    return 0


def _split_run(arg):
    """'<session_dir>:<truth.jsonl>'을 나눈다. 윈도우 경로의 'C:'가 있어 실제로 있는 짝을 찾는다."""
    for i, ch in enumerate(arg):
        if ch == ':' and Path(arg[:i]).is_dir() and Path(arg[i + 1:]).is_file():
            return Path(arg[:i]), Path(arg[i + 1:])
    return None


CAPTURE_FRESH_MIN = 0.9
"""캡처한 프레임 가운데 새 프레임의 비율이 이보다 낮으면 그 실행은 무효다. 실측(아레나 10분 실행):
정상 실행은 0.998 이상, 캡처가 멎은 실행은 0.01~0.30이었다. 그런 실행의 에이전트는 멈춘 화면을 보고 돌았다."""


def capture_fresh(session_dir):
    """세션 요약(summary.json)의 캡처 통계에서 새 프레임의 비율. 요약이나 통계가 없으면 None."""
    try:
        cap = json.loads((Path(session_dir) / 'summary.json').read_text(encoding='utf-8')).get('capture') or {}
        frames, grabbed = cap.get('frames'), cap.get('grabbed')
    except (OSError, ValueError, AttributeError):
        return None
    if not isinstance(frames, int) or not isinstance(grabbed, int) or frames <= 0:
        return None
    return grabbed / frames


def _gate_cmd(args):
    covs, sessions = [], []
    for arg in args.runs:
        pair = _split_run(arg)
        if pair is None:
            return _fail(f'<session_dir>:<truth.jsonl> 형식이 아니거나 경로가 없습니다: {arg}')
        sess, truth_path = pair
        if not (sess / 'timeline.jsonl').is_file():
            return _fail(f'timeline.jsonl이 없습니다: {sess}')
        try:
            header, truth = truth_track(truth_path)
        except ValueError as ex:
            return _fail(ex)
        cov = coverage(header, truth, _session_start_ns(read_events(str(sess / 'timeline.jsonl'))))
        fresh = capture_fresh(sess)
        valid = fresh is None or fresh >= CAPTURE_FRESH_MIN       # 통계가 없는 옛 녹화는 유효로 본다
        if valid:
            covs.append(cov)
        sessions.append({'session': sess.name, 'valid': valid, 'capture_fresh': fresh,
                         'rooms_visited': cov['rooms_visited'],
                         'rooms_total': cov['rooms_total'], 't_all_rooms_s': cov['t_all_rooms_s']})
    result = gate(covs, args.limit_s, args.min_runs)             # 무효 실행은 세지 않는다
    result['invalid_runs'] = sum(1 for s in sessions if not s['valid'])
    result['sessions'] = sessions
    _emit(result, args.out)
    return 0 if result['pass'] else 1


def main(argv=None):
    ap = argparse.ArgumentParser(prog='map_eval', description='자세·방문 범위 채점')
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('pose', help='추정 자세 오차와 방문 범위')
    p.add_argument('session_dir', help='timeline.jsonl과 frames 폴더가 든 녹화 폴더')
    p.add_argument('truth', help='truth.jsonl 경로')
    p.add_argument('--card', help='게임 카드 경로(없으면 session_start.game으로 찾는다)')
    p.add_argument('--parity-1121', action='store_true', help='11-21 스크립트와 같은 선택으로 raw·still_2hz만 계산')
    p.add_argument('--out', help='결과 JSON을 저장할 경로')
    g = sub.add_parser('gate', help='실행 여러 번의 모든 방 방문 시간 판정')
    g.add_argument('runs', nargs='+', help='<session_dir>:<truth.jsonl>')
    g.add_argument('--limit-s', type=float, default=300.0, help='기준 시간(초, 기본 300)')
    g.add_argument('--min-runs', type=int, default=5, help='통과에 필요한 실행 수(기본 5)')
    g.add_argument('--out', help='결과 JSON을 저장할 경로')
    args = ap.parse_args(argv)
    return _pose_cmd(args) if args.cmd == 'pose' else _gate_cmd(args)


if __name__ == '__main__':
    sys.exit(main())
