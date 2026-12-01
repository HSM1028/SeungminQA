"""eval.map_eval 시험. 임시 폴더에 합성 타임라인과 정답 로그를 만들어 쓴다(실제 녹화에 의존하지 않는다)."""
import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from agent.eval import map_eval
from agent.harness.recorder import frame_name
from agent.metrics.continuity import wilson
from agent.tests.simgame import sim_card
from agent.world.gamecard import GameCard
from agent.world.odometry import Odometry

T0 = 5_000_000_000_000
S = 1_000_000_000
FREQ = 10_000_000


def make_card(walk=True):
    d = sim_card()
    if walk:
        d['map'] = {'pose_source': 'odometry', 'walk_mps': 4.0}
    d['controls']['look'] = {'units_per_degree': 10}
    return d


def intent(t, kind, key=None, **extra):
    data = {'kind': kind, 'key': key}
    data.update(extra)
    return {'t_ns': t, 'src': 'agent', 'kind': 'intent', 'session': 's', 'data': data}


def observation(t, motion):
    return {'t_ns': t, 'src': 'agent', 'kind': 'observation', 'session': 's',
            'data': {'frame_id': 1, 'state': 'gameplay', 'confidence': 1.0, 'signals': {'motion': motion}}}


def header(rooms=(0, 1, 2), clock='qpc_raw'):
    h = {'type': 'header', 'seed': 1, 'bugs': [], 'map_hash': 'x', 'rooms': [{'id': r} for r in rooms],
         'optimal_length': 0, 'qpc_freq': FREQ}
    if clock is not None:
        h['clock'] = clock
    return h


def pose_row(sec, x=0.0, z=0.0, yaw=0.0, room=None):
    return {'type': 'pose', 'qpc': T0 // 100 + int(sec * FREQ), 't': float(sec), 'pos': [x, 0, z],
            'yaw': yaw, 'room': room}


def write_jsonl(path, rows):
    Path(path).write_text('\n'.join(json.dumps(r) for r in rows) + '\n', encoding='utf-8')


def straight(last_sec, speed=4.0, dx=0.0):
    """정답 형식 (t_ns, x, z, yaw, room): 1초마다 +z로 speed m/s."""
    return [(T0 + s * S, dx, speed * s, 0.0, 0) for s in range(last_sec + 1)]


def straight_est(last_sec, speed=4.0, dx=0.0, yaw=0.0):
    return [(T0 + s * S, dx, speed * s, yaw) for s in range(last_sec + 1)]


def make_run(root, name, last_sec=40, room_of=lambda s: 0, rooms=(0, 1), clock='qpc_raw', obs_motion=0.5):
    """세션 폴더(timeline.jsonl)와 정답을 만든다. w를 계속 눌러 4 m/s로 걷는다. 반환: (session_dir, truth_path)."""
    sess = Path(root) / name
    sess.mkdir(parents=True)
    events = [{'t_ns': T0, 'src': 'agent', 'kind': 'session_start', 'session': 's', 'data': {'game': 'sim'}},
              intent(T0, 'hold', 'w'), intent(T0 + last_sec * S, 'release', 'w')]
    events += [observation(T0 + k * S // 2, obs_motion) for k in range(2 * last_sec + 1)]
    events.sort(key=lambda e: e['t_ns'])
    write_jsonl(sess / 'timeline.jsonl', events)
    rows = [header(rooms, clock)] + [pose_row(s, 0.0, 4.0 * s, 0.0, room_of(s)) for s in range(last_sec + 1)]
    truth = Path(root) / f'{name}-truth.jsonl'
    write_jsonl(truth, rows)
    return sess, truth


def run_main(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = map_eval.main(argv)
    return code, out.getvalue(), err.getvalue()


class TruthTrackTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def test_qpc_to_ns_and_room(self):
        p = self.root / 't.jsonl'
        write_jsonl(p, [header(), pose_row(0, 1.0, 2.0, 30.0, 1), pose_row(2, 3.0, 4.0, 40.0, None)])
        h, track = map_eval.truth_track(p)
        self.assertEqual(h['qpc_freq'], FREQ)
        self.assertEqual(track, [(T0, 1.0, 2.0, 30.0, 1), (T0 + 2 * S, 3.0, 4.0, 40.0, None)])

    def test_other_clock_is_value_error(self):
        for clock in ('stopwatch', None):
            p = self.root / f'{clock}.jsonl'
            write_jsonl(p, [header(clock=clock), pose_row(0)])
            with self.assertRaises(ValueError):
                map_eval.truth_track(p)


class ReplayTest(unittest.TestCase):
    def setUp(self):
        self.card = GameCard.from_dict(make_card())

    def test_hold_one_second_uses_real_odometry(self):
        events = [intent(T0, 'hold', 'w'), intent(T0 + S, 'release', 'w')]
        orig = Odometry.on_intent
        with mock.patch.object(Odometry, 'on_intent', autospec=True, side_effect=orig) as spy:
            track = map_eval.replay(events, self.card, samples=[])
        self.assertEqual(spy.call_count, 2)
        self.assertEqual(track[0], (T0, 0.0, 0.0, 0.0))
        self.assertEqual(track[-1][0], T0 + S)
        self.assertAlmostEqual(track[-1][2], 4.0, places=6)
        self.assertAlmostEqual(track[-1][1], 0.0, places=6)
        # 직접 Odometry를 돌린 것과 같다
        odo = Odometry.from_card(self.card, T0)
        odo.on_intent(T0, events[0]['data'])
        for k in range(1, 21):
            if k == 20:
                odo.on_intent(T0 + S, events[1]['data'])
            odo.on_frame(T0 + k * 50_000_000, False)
        self.assertAlmostEqual(odo.pose().z, track[-1][2], places=9)

    def test_back_and_hold_differ_on_still_interval(self):
        events = [intent(T0, 'hold', 'w')]
        samples = [(T0, 0.5), (T0 + S, 0.0), (T0 + 2 * S, 0.5)]
        back = map_eval.replay(events, self.card, samples=samples, gate='back')
        hold = map_eval.replay(events, self.card, samples=samples, gate='hold')
        self.assertEqual([p[0] for p in back], [T0, T0 + S, T0 + 2 * S])
        # back: 표본(1초)으로 끝나는 구간이 정지. hold: 표본(1초)에서 시작하는 구간이 정지
        self.assertEqual([round(p[2], 6) for p in back], [0.0, 0.0, 4.0])
        self.assertEqual([round(p[2], 6) for p in hold], [0.0, 4.0, 4.0])

    def test_empty_samples_ignores_stillness(self):
        events = [intent(T0, 'hold', 'w'), intent(T0 + S, 'release', 'w')] + \
                 [observation(T0 + k * S // 2, 0.0) for k in range(3)]
        raw = map_eval.replay(events, self.card, samples=[])
        self.assertAlmostEqual(raw[-1][2], 4.0, places=6)
        derived = map_eval.replay(events, self.card)          # observation이 전부 정지라 이동량을 버린다
        self.assertAlmostEqual(derived[-1][2], 0.0, places=6)

    def test_turn_changes_yaw(self):
        events = [intent(T0, 'move', None, dx=900.0)]       # 10 units/deg
        track = map_eval.replay(events, self.card, samples=[(T0 + S, 0.5)])
        self.assertAlmostEqual(track[-1][3], 90.0, places=6)

    def test_speed_overrides_card(self):
        events = [intent(T0, 'hold', 'w'), intent(T0 + S, 'release', 'w')]
        track = map_eval.replay(events, self.card, samples=[], speed=2.0)
        self.assertAlmostEqual(track[-1][2], 2.0, places=6)

    def test_start_end_step_options(self):
        events = [intent(T0 - S, 'hold', 'w'), intent(T0 + S, 'release', 'w')]
        track = map_eval.replay(events, self.card, samples=[(T0, 0.5)], gate='hold',
                                start_ns=T0, end_ns=T0 + S, step_ms=100)
        # T0 앞의 hold는 버려서 아무 키도 안 눌렸다
        self.assertEqual(len(track), 11)
        self.assertAlmostEqual(track[-1][2], 0.0, places=6)
        track = map_eval.replay([intent(T0, 'hold', 'w')], self.card, samples=[(T0, 0.5)], gate='hold',
                                start_ns=T0, end_ns=T0 + S, step_ms=100)
        self.assertAlmostEqual(track[-1][2], 4.0, places=6)

    def test_nothing_to_replay(self):
        self.assertEqual(map_eval.replay([], self.card), [])
        self.assertEqual(map_eval.replay([], self.card, samples=[]), [])

    def test_bad_gate(self):
        with self.assertRaises(ValueError):
            map_eval.replay([], self.card, gate='x')


class AlignTest(unittest.TestCase):
    def test_yaw_90_start_turns_forward_into_x(self):
        truth = [(T0, 0.0, 0.0, 90.0, 0), (T0 + S, 4.0, 0.0, 90.0, 0)]
        est = [(T0, 0.0, 0.0, 0.0), (T0 + S, 0.0, 4.0, 5.0)]
        out = map_eval.align(est, truth)
        self.assertAlmostEqual(out[1][1], 4.0, places=6)
        self.assertAlmostEqual(out[1][2], 0.0, places=6)
        self.assertAlmostEqual(out[1][3], 95.0, places=6)
        right = map_eval.align([(T0, 0.0, 0.0, 0.0), (T0 + S, 1.0, 0.0, 0.0)], truth)   # 추정의 오른쪽
        self.assertAlmostEqual(right[1][1], 0.0, places=6)
        self.assertAlmostEqual(right[1][2], -1.0, places=6)

    def test_start_position_shifts(self):
        truth = [(T0, 10.0, 5.0, 0.0, 0), (T0 + S, 10.0, 9.0, 0.0, 0)]
        out = map_eval.align([(T0, 0.0, 0.0, 0.0), (T0 + S, 0.0, 4.0, 0.0)], truth)
        self.assertAlmostEqual(out[0][1], 10.0)
        self.assertAlmostEqual(out[0][2], 5.0)
        self.assertAlmostEqual(out[1][1], 10.0)
        self.assertAlmostEqual(out[1][2], 9.0)

    def test_pose_just_after_first_point(self):
        truth = [(T0, 0.0, 0.0, 0.0, 0), (T0 + 2 * S, 7.0, 0.0, 0.0, 0)]
        out = map_eval.align([(T0 + S, 0.0, 0.0, 0.0)], truth)     # T0+1초 바로 뒤 pose는 T0+2초
        self.assertAlmostEqual(out[0][1], 7.0)

    def test_empty(self):
        self.assertEqual(map_eval.align([], straight(3)), [])
        self.assertEqual(map_eval.align(straight_est(3), []), [])


class PoseErrorTest(unittest.TestCase):
    def test_same_motion_zero_error(self):
        r = map_eval.pose_error(straight_est(40), straight(40), horizons_s=(10, 30))
        self.assertEqual([h['s'] for h in r['horizons']], [10, 30])
        for h in r['horizons']:
            self.assertAlmostEqual(h['pos_m'], 0.0)
            self.assertAlmostEqual(h['yaw_deg'], 0.0)
        self.assertAlmostEqual(r['yaw_max_deg'], 0.0)

    def test_two_meter_offset(self):
        r = map_eval.pose_error(straight_est(40, dx=2.0), straight(40), horizons_s=(30,))
        self.assertAlmostEqual(r['horizons'][0]['pos_m'], 2.0)

    def test_yaw_wraps(self):
        r = map_eval.pose_error(straight_est(40, yaw=359.0), straight(40), horizons_s=(30,))
        self.assertAlmostEqual(abs(r['horizons'][0]['yaw_deg']), 1.0)
        self.assertAlmostEqual(r['yaw_max_deg'], 1.0)

    def test_horizon_longer_than_record_is_dropped(self):
        r = map_eval.pose_error(straight_est(40), straight(40), horizons_s=(30, 60, 900))
        self.assertEqual([h['s'] for h in r['horizons']], [30])

    def test_nearest_est_point_and_truth_just_after(self):
        truth = [(T0, 0.0, 0.0, 0.0, 0), (T0 + 10 * S, 0.0, 10.0, 0.0, 0), (T0 + 11 * S, 0.0, 20.0, 0.0, 0)]
        est = [(T0, 0.0, 0.0, 0.0), (T0 + 9 * S, 0.0, 10.0, 0.0), (T0 + 11 * S, 0.0, 20.0, 0.0)]
        r = map_eval.pose_error(est, truth, horizons_s=(10,))
        # 10초에 가장 가까운 추정은 9초(z=10) 점이다(11초와 같은 거리면 앞 점). 정답은 10초 pose(z=10)
        self.assertAlmostEqual(r['horizons'][0]['pos_m'], 0.0)

    def test_empty(self):
        self.assertEqual(map_eval.pose_error([], straight(3)),
                         {'horizons': [], 'yaw_max_deg': None, 'yaw_p50_deg': None, 'yaw_p95_deg': None})


class DriftWindowsTest(unittest.TestCase):
    def test_speed_ratio_gives_error_proportional_to_window(self):
        r = map_eval.drift_windows(straight_est(200, speed=4.4), straight(200), windows_s=(10, 30, 300))
        self.assertAlmostEqual(r[10]['p50'], 4.0, places=6)
        self.assertAlmostEqual(r[30]['p50'], 12.0, places=6)
        self.assertAlmostEqual(r[30]['max'], 12.0, places=6)
        self.assertEqual(r[10]['n'], 39)               # 시작점 0, 5, ... 190초
        self.assertEqual(r[30]['n'], 35)
        self.assertEqual(r[300], {'p50': None, 'p90': None, 'max': None, 'n': 0})

    def test_exact_motion_zero(self):
        r = map_eval.drift_windows(straight_est(100), straight(100), windows_s=(10,))
        self.assertAlmostEqual(r[10]['p90'], 0.0, places=6)

    def test_heading_offset_is_removed_at_window_start(self):
        # 추정이 처음부터 90도 틀어져 있어도 구간마다 방향을 정답에 맞추므로 오차가 없다
        est = [(T0 + s * S, 4.0 * s, 0.0, 90.0) for s in range(61)]
        r = map_eval.drift_windows(est, straight(60), windows_s=(10,))
        self.assertAlmostEqual(r[10]['max'], 0.0, places=6)

    def test_empty(self):
        self.assertEqual(map_eval.drift_windows([], [], windows_s=(10,))[10]['n'], 0)


class CoverageTest(unittest.TestCase):
    def truth(self, plan):
        """plan: [(sec, room)]"""
        return [(T0 + s * S, 0.0, 0.0, 0.0, room) for s, room in plan]

    def test_three_rooms_in_order(self):
        tr = self.truth([(0, 0), (10, None), (12, 1), (20, 1), (30, 2), (40, 0)])
        c = map_eval.coverage(header(), tr)
        self.assertEqual(c['rooms_total'], 3)
        self.assertEqual(c['rooms_visited'], 3)
        self.assertEqual(c['first_visit_s'], {0: 0.0, 1: 12.0, 2: 30.0})
        self.assertEqual(c['t_all_rooms_s'], 30.0)

    def test_one_room_missed(self):
        c = map_eval.coverage(header(), self.truth([(0, 0), (5, 1), (9, None)]))
        self.assertEqual(c['rooms_visited'], 2)
        self.assertIsNone(c['t_all_rooms_s'])

    def test_t0_shifts_times(self):
        tr = self.truth([(0, 0), (12, 1), (30, 2)])
        c = map_eval.coverage(header(), tr, t0_ns=T0 - 5 * S)
        self.assertEqual(c['first_visit_s'], {0: 5.0, 1: 17.0, 2: 35.0})
        self.assertEqual(c['t_all_rooms_s'], 35.0)

    def test_null_room_ignored(self):
        c = map_eval.coverage(header(rooms=(0,)), self.truth([(0, None), (4, None), (8, 0)]))
        self.assertEqual(c['first_visit_s'], {0: 8.0})      # 첫 pose는 null이어도 시각 기준은 첫 pose
        self.assertEqual(c['t_all_rooms_s'], 8.0)

    def test_empty_truth(self):
        c = map_eval.coverage(header(), [])
        self.assertEqual((c['rooms_visited'], c['t_all_rooms_s']), (0, None))


class GateTest(unittest.TestCase):
    def test_median_200_passes(self):
        g = map_eval.gate([{'t_all_rooms_s': t} for t in (100, 200, None)])
        self.assertEqual(g['runs'], 3)
        self.assertEqual(g['t_all_rooms_s'], [100, 200, None])
        self.assertEqual(g['median_s'], 200)
        self.assertEqual(g['within_limit'], 2)
        self.assertEqual(g['wilson'], list(wilson(2, 3)))
        self.assertEqual(g['limit_s'], 300.0)
        self.assertTrue(g['pass'])

    def test_median_unfinished_fails(self):
        g = map_eval.gate([{'t_all_rooms_s': t} for t in (100, None, None)])
        self.assertIsNone(g['median_s'])
        self.assertFalse(g['pass'])
        self.assertEqual(g['within_limit'], 1)

    def test_limit(self):
        g = map_eval.gate([{'t_all_rooms_s': 400}, {'t_all_rooms_s': 500}], limit_s=450)
        self.assertEqual(g['median_s'], 450)
        self.assertEqual(g['within_limit'], 1)
        self.assertTrue(g['pass'])
        self.assertFalse(map_eval.gate([{'t_all_rooms_s': 400}], limit_s=300)['pass'])

    def test_no_runs(self):
        g = map_eval.gate([])
        self.assertEqual((g['runs'], g['median_s'], g['pass']), (0, None, False))


class LiveTrackTest(unittest.TestCase):
    def test_lag_moves_time_earlier(self):
        ev = [{'t_ns': T0 + S, 'kind': 'pose_est', 'data': {'x': 1.0, 'z': 2.0, 'yaw': 3.0, 'node': 1, 'lag_ms': 500}},
              {'t_ns': T0 + 2 * S, 'kind': 'observation', 'data': {}},
              {'t_ns': T0 + 3 * S, 'kind': 'pose_est', 'data': {'x': 4.0, 'z': 5.0, 'yaw': 6.0, 'node': 1, 'lag_ms': 0}},
              {'t_ns': T0 + 4 * S, 'kind': 'pose_est', 'data': {'x': 'bad', 'z': 5.0, 'yaw': 6.0, 'lag_ms': 0}}]
        self.assertEqual(map_eval.live_track(ev),
                         [(T0 + S - 500_000_000, 1.0, 2.0, 3.0), (T0 + 3 * S, 4.0, 5.0, 6.0)])

    EV = [{'t_ns': T0 + S, 'kind': 'pose_est', 'data': {'x': 10.0, 'z': 20.0, 'yaw': 3.0, 'lag_ms': 0, 'ox': 1.5, 'oz': -2.0}},
          {'t_ns': T0 + 2 * S, 'kind': 'pose_est', 'data': {'x': 11.0, 'z': 21.0, 'yaw': 4.0, 'lag_ms': 0}},
          {'t_ns': T0 + 3 * S, 'kind': 'pose_est',
           'data': {'x': 12.0, 'z': 22.0, 'yaw': 5.0, 'lag_ms': 0, 'ox': 'bad', 'oz': None}}]

    def test_corrected_is_default_and_raw_subtracts_offset(self):
        self.assertEqual(map_eval.live_track(self.EV),
                         [(T0 + S, 10.0, 20.0, 3.0), (T0 + 2 * S, 11.0, 21.0, 4.0), (T0 + 3 * S, 12.0, 22.0, 5.0)])
        self.assertEqual(map_eval.live_track(self.EV, raw=False), map_eval.live_track(self.EV))
        self.assertEqual(map_eval.live_track(self.EV, raw=True),
                         [(T0 + S, 8.5, 22.0, 3.0),                     # x - ox, z - oz
                          (T0 + 2 * S, 11.0, 21.0, 4.0),                # ox, oz가 없으면 0
                          (T0 + 3 * S, 12.0, 22.0, 5.0)])               # 숫자가 아니어도 0

    def test_raw_without_offsets_equals_corrected(self):
        ev = [{'t_ns': T0 + S, 'kind': 'pose_est', 'data': {'x': 1.0, 'z': 2.0, 'yaw': 3.0, 'lag_ms': 500}}]
        self.assertEqual(map_eval.live_track(ev, raw=True), map_eval.live_track(ev))


class FrameMotionTest(unittest.TestCase):
    def test_three_solid_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            for k, c in enumerate(((100, 100, 100), (100, 100, 100), (220, 220, 220))):
                arr = np.zeros((72, 128, 3), dtype=np.uint8)
                arr[:] = c
                Image.fromarray(arr).save(Path(tmp) / frame_name(T0 + k * 100_000_000, k), quality=95, subsampling=0)
            r = map_eval.frame_motion(tmp)
        self.assertEqual([t for t, _ in r], [T0, T0 + 100_000_000, T0 + 200_000_000])
        self.assertEqual(r[0][1], 0.0)
        self.assertLess(r[1][1], 0.01)
        self.assertGreater(r[2][1], 0.05)

    def test_missing_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(map_eval.frame_motion(Path(tmp) / 'none'), [])


class MainTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.card = self.root / 'card.json'
        self.card.write_text(json.dumps(make_card()), encoding='utf-8')

    def test_pose_ok_deterministic_and_keys(self):
        sess, truth = make_run(self.root, 'run1', room_of=lambda s: 0 if s < 20 else 1)
        out = self.root / 'out.json'
        argv = ['pose', str(sess), str(truth), '--card', str(self.card), '--out', str(out)]
        code, text, _ = run_main(argv)
        self.assertEqual(code, 0)
        res = json.loads(text)
        self.assertEqual(list(res['methods']), ['raw', 'still_2hz', 'still_10hz', 'live'])
        self.assertIsNone(res['methods']['still_10hz'])           # 프레임 폴더가 없다
        self.assertIsNone(res['methods']['live'])                 # pose_est가 없다
        self.assertLess(res['methods']['raw']['pose_error']['horizons'][0]['pos_m'], 0.01)
        self.assertEqual(res['methods']['raw']['pose_error']['horizons'][0]['s'], 30)
        self.assertEqual(res['coverage']['session_start']['t_all_rooms_s'], 20.0)
        self.assertEqual(res['coverage']['first_pose']['t_all_rooms_s'], 20.0)
        self.assertEqual(json.loads(out.read_text(encoding='utf-8')), res)
        self.assertEqual(run_main(argv)[1], text)

    def test_pose_with_live_and_frames(self):
        sess, truth = make_run(self.root, 'run1', last_sec=40)
        with open(sess / 'timeline.jsonl', 'a', encoding='utf-8') as f:
            for s in range(0, 41):
                z = 4.0 * s
                f.write(json.dumps({'t_ns': T0 + s * S, 'src': 'agent', 'kind': 'pose_est', 'session': 's',
                                    'data': {'x': 0.0, 'z': z, 'yaw': 0.0, 'node': 1, 'lag_ms': 0}}) + '\n')
        frames = sess / 'frames'
        frames.mkdir()
        for k in range(41):
            arr = np.full((36, 64, 3), 50 + 4 * (k % 2), dtype=np.uint8)
            Image.fromarray(arr).save(frames / frame_name(T0 + k * S, k), quality=95, subsampling=0)
        code, text, _ = run_main(['pose', str(sess), str(truth), '--card', str(self.card)])
        self.assertEqual(code, 0)
        res = json.loads(text)
        self.assertIsNotNone(res['methods']['still_10hz'])
        self.assertLess(res['methods']['live']['pose_error']['horizons'][0]['pos_m'], 0.01)

    def test_pose_adds_live_raw_only_when_offsets_exist(self):
        def add_pose_est(sess, offset):
            with open(sess / 'timeline.jsonl', 'a', encoding='utf-8') as f:
                for s in range(0, 41):
                    data = {'x': 0.0, 'z': 4.0 * s, 'yaw': 0.0, 'node': 1, 'lag_ms': 0}
                    if offset:
                        data.update(ox=0.0, oz=0.1 * s)             # 보정 전 z는 3.9 s라 30초에 정답보다 3 m 모자란다
                    f.write(json.dumps({'t_ns': T0 + s * S, 'src': 'agent', 'kind': 'pose_est', 'session': 's',
                                        'data': data}) + '\n')
        old, truth_old = make_run(self.root, 'old', last_sec=40)
        add_pose_est(old, False)
        new, truth_new = make_run(self.root, 'new', last_sec=40)
        add_pose_est(new, True)
        res_old = json.loads(run_main(['pose', str(old), str(truth_old), '--card', str(self.card)])[1])
        self.assertEqual(list(res_old['methods']), ['raw', 'still_2hz', 'still_10hz', 'live'])
        res = json.loads(run_main(['pose', str(new), str(truth_new), '--card', str(self.card)])[1])
        self.assertEqual(list(res['methods']), ['raw', 'still_2hz', 'still_10hz', 'live', 'live_raw'])
        self.assertLess(res['methods']['live']['pose_error']['horizons'][0]['pos_m'], 0.01)
        self.assertAlmostEqual(res['methods']['live_raw']['pose_error']['horizons'][0]['pos_m'], 3.0, places=2)

    def test_card_looked_up_by_game_and_missing_card_is_2(self):
        sess, truth = make_run(self.root, 'run1')
        events = [json.loads(line) for line in (sess / 'timeline.jsonl').read_text(encoding='utf-8').splitlines()]
        events[0]['data']['game'] = 'no_such_game'
        write_jsonl(sess / 'timeline.jsonl', events)
        code, _, err = run_main(['pose', str(sess), str(truth)])
        self.assertEqual(code, 2)
        self.assertIn('오류', err)

    def test_missing_paths_are_2(self):
        sess, truth = make_run(self.root, 'run1')
        self.assertEqual(run_main(['pose', str(self.root / 'none'), str(truth)])[0], 2)
        self.assertEqual(run_main(['pose', str(sess), str(self.root / 'none.jsonl')])[0], 2)
        self.assertEqual(run_main(['gate', f'{self.root / "none"}:{truth}'])[0], 2)

    def test_other_clock_is_2(self):
        sess, truth = make_run(self.root, 'run1', clock='stopwatch')
        code, _, err = run_main(['pose', str(sess), str(truth), '--card', str(self.card)])
        self.assertEqual(code, 2)
        self.assertIn('qpc_raw', err)

    def test_card_without_walk_mps_is_2_unless_parity(self):
        sess, truth = make_run(self.root, 'run1')
        card = self.root / 'nomap.json'
        card.write_text(json.dumps(make_card(walk=False)), encoding='utf-8')
        code, _, err = run_main(['pose', str(sess), str(truth), '--card', str(card)])
        self.assertEqual(code, 2)
        self.assertIn('map.walk_mps', err)
        code, text, _ = run_main(['pose', str(sess), str(truth), '--card', str(card), '--parity-1121'])
        self.assertEqual(code, 0)
        res = json.loads(text)
        self.assertTrue(res['parity']['enabled'])
        self.assertAlmostEqual(res['parity']['speed_mps'], 4.0, places=3)      # 정답 속도의 p90
        self.assertEqual(list(res['methods']), ['raw', 'still_2hz'])
        self.assertEqual(res['methods']['raw']['pose_error']['horizons'][0]['s'], 30)
        self.assertLess(res['methods']['raw']['pose_error']['horizons'][0]['pos_m'], 0.01)
        self.assertLess(res['methods']['still_2hz']['pose_error']['horizons'][0]['pos_m'], 0.01)

    def test_gate_pass_and_fail(self):
        ok, ok_truth = make_run(self.root, 'ok', room_of=lambda s: 0 if s < 20 else 1)
        bad, bad_truth = make_run(self.root, 'bad')                 # 방 1에 못 간다
        code, text, _ = run_main(['gate', f'{ok}:{ok_truth}'])
        self.assertEqual(code, 1)                                   # 한 번으로는 통과가 아니다(기본 5회)
        self.assertEqual(json.loads(text)['min_runs'], 5)
        code, text, _ = run_main(['gate', f'{ok}:{ok_truth}', '--min-runs', '1'])
        self.assertEqual(code, 0)
        res = json.loads(text)
        self.assertTrue(res['pass'])
        self.assertEqual(res['median_s'], 20.0)
        self.assertEqual(res['sessions'][0]['rooms_visited'], 2)
        code, text, _ = run_main(['gate', f'{bad}:{bad_truth}', '--min-runs', '1'])
        self.assertEqual(code, 1)
        self.assertIsNone(json.loads(text)['median_s'])
        code, _, _ = run_main(['gate', f'{ok}:{ok_truth}', f'{bad}:{bad_truth}', '--limit-s', '10', '--min-runs', '1'])
        self.assertEqual(code, 1)


if __name__ == '__main__':
    unittest.main()
