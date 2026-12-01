"""eval.loop_eval 시험. 합성 run dict와 임시 폴더의 합성 녹화만 쓴다(실제 녹화에 의존하지 않는다). LoopCloser는 실제 것이다."""
import contextlib
import io
import itertools
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from agent.eval import loop_eval, map_eval, place_eval
from agent.tests.test_place_eval import BASE_NS, RED as ROOM_RED, make_fake_factory, make_session, three_rooms
from agent.timeline.store import read_events
from agent.world.loopclose import LoopConfig

KEY = 'fake:cls'
LAP = 126                                                           # 한 바퀴의 프레임 수(1초마다 한 장)
BASELINE = LoopConfig(accept_dist=-1.0)
CORRECT = LoopConfig(accept_dist=0.5)


def make_loop_run(bias, name='loop', laps=2):
    """반지름 20 m 원을 laps바퀴 도는 합성 run. 프레임은 1초마다, 자리마다 다른 단위 벡터(one-hot).
    오도메트리는 둘째 바퀴부터 x로 bias m 치우친다."""
    k = np.arange(laps * LAP)
    th = 2 * np.pi * (k % LAP) / LAP
    truth = np.stack([20 * np.sin(th), 20 * np.cos(th), np.degrees(np.arctan2(np.cos(th), -np.sin(th))) % 360], axis=1)
    odo = truth.copy()
    odo[LAP:, 0] += bias
    return {'name': name, 't': BASE_NS + k.astype(np.int64) * 1_000_000_000, 'truth': truth, 'odo': odo,
            'vecs': {KEY: np.eye(LAP, dtype=np.float32)[k % LAP]}}


def make_line_run(n=200):
    """정답은 (10, 20)에서 +x로 1 m/s 걷고 yaw 90도. 오도메트리는 첫 자세를 원점·yaw 0으로 둔 좌표계다(90도 돌아 있다)."""
    k = np.arange(n)
    truth = np.stack([10.0 + k, np.full(n, 20.0), np.full(n, 90.0)], axis=1)
    dx, dz = map_eval._rot(truth[:, 0] - 10.0, truth[:, 1] - 20.0, -90.0)
    odo = np.stack([dx, dz, np.zeros(n)], axis=1)
    return {'name': 'line', 't': BASE_NS + k.astype(np.int64) * 1_000_000_000, 'truth': truth, 'odo': odo,
            'vecs': {KEY: np.eye(n, dtype=np.float32)}}


class ReplayScoreTest(unittest.TestCase):
    def test_baseline_track_is_odo_and_end_m_is_bias(self):
        run = make_loop_run(2.0)
        track, closures, kf = loop_eval.replay(run, KEY, BASELINE)
        self.assertEqual(track.shape, (2 * LAP, 2))
        self.assertTrue(np.array_equal(kf, track))                  # refit이 꺼져 있으면 기억 위치는 track과 같다
        self.assertTrue(np.array_equal(track, run['odo'][:, :2]))
        self.assertEqual(closures, [])
        s = loop_eval.score(run, track, closures)
        self.assertAlmostEqual(s['end_m'], 2.0, places=6)
        self.assertAlmostEqual(s['p90_m'], 2.0, places=6)
        self.assertAlmostEqual(s['within_4m'], 1.0)

    def test_correction_creates_closures_and_shrinks_error(self):
        run = make_loop_run(2.0)
        base_track, base_closures, _ = loop_eval.replay(run, KEY, BASELINE)
        track, closures, kf = loop_eval.replay(run, KEY, CORRECT)
        self.assertTrue(np.array_equal(kf, track))
        self.assertGreater(len(closures), 0)
        for c in closures:
            self.assertEqual(c['i'] - c['keyframe'], LAP)           # 둘째 바퀴는 첫째 바퀴의 같은 자리에 맞는다
            self.assertAlmostEqual(c['true_m'], 0.0, places=6)
            self.assertEqual(set(c), {'i', 'keyframe', 't_ns', 'dist', 'dx', 'dz', 'radius_m', 'true_m'})
        sb = loop_eval.score(run, base_track, base_closures)
        sc = loop_eval.score(run, track, closures)
        self.assertLess(sc['end_m'], 0.5)
        self.assertLess(sc['end_m'], sb['end_m'])
        self.assertGreater(sb['revisit']['n'], 0)
        self.assertEqual(sc['revisit']['n'], sb['revisit']['n'])
        self.assertGreater(sb['revisit']['p50_m'], 1.0)             # 치우침 2 m가 그대로 남는다
        self.assertLess(sc['revisit']['p50_m'], sb['revisit']['p50_m'])
        self.assertLess(sc['revisit']['p90_m'], sb['revisit']['p90_m'])
        cl = sc['closures']
        self.assertEqual(cl['n'], len(closures))
        self.assertEqual((cl['within_3m'], cl['within_5m'], cl['wrong_5m']), (1.0, 1.0, 0))
        self.assertAlmostEqual(cl['true_m_p50'], 0.0, places=6)
        self.assertAlmostEqual(cl['per_min'], len(closures) / (2 * LAP - 1) * 60)

    def test_unknown_key_raises(self):
        with self.assertRaises(ValueError):
            loop_eval.replay(make_loop_run(0.0), 'nope', BASELINE)

    def test_correct_is_taken_after_observe(self):
        # 첫 보정이 일어나는 프레임의 track은 이미 보정된 위치다
        run = make_loop_run(2.0)
        track, closures, _ = loop_eval.replay(run, KEY, CORRECT)
        i = closures[0]['i']
        self.assertAlmostEqual(float(np.hypot(*(track[i] - run['truth'][i, :2]))), 0.0, places=6)

    def test_alignment_handles_rotated_frames(self):
        run = make_line_run()
        s = loop_eval.score(run, run['odo'][:, :2], [])
        for k in ('end_m', 'p50_m', 'p90_m'):
            self.assertAlmostEqual(s[k], 0.0, places=6, msg=k)
        self.assertEqual(s['within_4m'], 1.0)
        self.assertGreater(s['drift']['60']['n'], 0)
        self.assertGreater(s['drift']['120']['n'], 0)
        self.assertAlmostEqual(s['drift']['60']['p90'], 0.0, places=6)
        self.assertAlmostEqual(s['drift']['120']['p90'], 0.0, places=6)

    def test_alignment_detects_real_error(self):
        run = make_line_run()
        track = run['odo'][:, :2].copy()
        track[1:, 1] += 3.0                                         # 오도메트리 z는 정답의 +x다. 첫 프레임 뒤로 3 m 앞선다
        s = loop_eval.score(run, track, [])
        self.assertAlmostEqual(s['end_m'], 3.0, places=6)

    def test_no_closures_and_no_revisit_pairs(self):
        run = make_line_run()
        s = loop_eval.score(run, run['odo'][:, :2], [])
        self.assertEqual(s['closures'], {'n': 0, 'per_min': 0.0, 'within_3m': None, 'within_5m': None,
                                         'wrong_5m': 0, 'true_m_p50': None})
        self.assertEqual(s['revisit'], {'n': 0, 'p50_m': None, 'p90_m': None, 'within_5m': None})

    def test_closure_ratios_with_wrong_closures(self):
        run = make_line_run(10)
        closures = [{'true_m': v} for v in (1.0, 3.0, 4.0, 5.0, 9.0)]
        s = loop_eval.score(run, run['odo'][:, :2], closures)['closures']
        self.assertEqual((s['n'], s['within_3m'], s['within_5m'], s['wrong_5m']), (5, 0.4, 0.8, 1))
        self.assertEqual(s['true_m_p50'], 4.0)

    def test_short_run_drift_has_no_windows(self):
        run = make_line_run(30)
        d = loop_eval.score(run, run['odo'][:, :2], [])['drift']
        self.assertEqual(d['60'], {'p50': None, 'p90': None, 'n': 0})
        self.assertEqual(d['120'], {'p50': None, 'p90': None, 'n': 0})

    def test_end_m_uses_only_last_60s(self):
        run = make_line_run(200)
        track = run['odo'][:, :2].copy()
        track[1:100] += 50.0                                        # 첫 프레임(정렬 기준)만 두고 앞쪽이 크게 어긋난다
        s = loop_eval.score(run, track, [])
        self.assertAlmostEqual(s['end_m'], 0.0, places=6)
        self.assertGreater(s['p90_m'], 10.0)
        self.assertLess(s['within_4m'], 0.6)

    def test_end_m_window_includes_frame_exactly_60s_before_last(self):
        # 프레임 0..100초. 마지막(100초)에서 정확히 60초 전은 40초 프레임이다. 40~70초는 오차 5 m, 71~100초는 0.
        # 40초 프레임이 창에 들면 61장 중 31장이 5 m라 중앙값 5, 빠지면 60장 중 30장이라 중앙값 2.5다.
        run = make_line_run(101)
        track = run['odo'][:, :2].copy()
        track[40:71, 1] += 5.0
        self.assertAlmostEqual(loop_eval.score(run, track, [])['end_m'], 5.0, places=6)

    def _revisit_run(self, secs, truth_xz):
        n = len(secs)
        return {'name': 'r', 't': BASE_NS + np.array(secs, dtype=np.int64) * 1_000_000_000,
                'truth': np.array([[x, z, 0.0] for x, z in truth_xz], dtype=np.float64),
                'odo': np.zeros((n, 3)), 'vecs': {}}

    def test_revisit_gap_must_exceed_120s(self):
        # 정답은 모두 같은 자리. 시각 차가 정확히 120초인 쌍 (0,2), (2,3)은 빠지고 (0,3)=240초, (1,3)=140초만 든다.
        run = self._revisit_run([0, 100, 120, 240], [(0.0, 0.0)] * 4)
        track = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])
        r = loop_eval.score(run, track, [])['revisit']
        self.assertEqual(r['n'], 2)
        self.assertAlmostEqual(r['p50_m'], 2.5)                     # 거리 3과 2

    def test_revisit_truth_distance_limit_is_inclusive_1_5m(self):
        track = np.array([[0.0, 0.0], [4.0, 0.0]])
        run = self._revisit_run([0, 121], [(0.0, 0.0), (1.5, 0.0)])
        r = loop_eval.score(run, track, [])['revisit']
        self.assertEqual((r['n'], r['p50_m']), (1, 4.0))
        run = self._revisit_run([0, 121], [(0.0, 0.0), (1.5000001, 0.0)])
        self.assertEqual(loop_eval.score(run, track, [])['revisit']['n'], 0)

    def test_drift_is_same_when_odo_yaw_wraps_through_360(self):
        # 프레임은 2초 간격(시각 2k초), drift_windows의 창 시작은 5초 눈금이라 5, 15, 25초...는 프레임 사이에 걸려 yaw가 보간된다.
        # yaw = 72k + 180도(프레임마다 72도씩 돈다)이면 넘어감이 (k=2,3), (7,8), ... 즉 4~6초, 14~16초, ... 사이마다 생기고,
        # 그 구간 안의 5, 15, 25초 창 시작이 걸린다. 펼치지 않으면 15초의 보간 yaw는 (324 + 36) / 2 = 180도이고 맞는 값은
        # (324 + 396) / 2 = 360도라 180도 틀린다. 그러면 창의 절반 가까이에서 est 이동이 뒤집혀(이동이 약 27 m) 오차가 수십 m 달라진다.
        n = 150
        k = np.arange(n)
        truth = np.stack([k * 1.0, k * 0.3, np.zeros(n)], axis=1)
        odo = np.stack([k * 0.9, k * 0.1, 72.0 * k + 180.0], axis=1)       # yaw는 펼쳐진 값
        wrapped = odo.copy()
        wrapped[:, 2] %= 360.0                                              # 같은 방향을 0~360으로 접은 것
        t = BASE_NS + k.astype(np.int64) * 2_000_000_000
        mk = lambda o: {'name': 'r', 't': t, 'truth': truth, 'odo': o, 'vecs': {}}
        a = loop_eval.score(mk(odo), odo[:, :2], [])['drift']
        b = loop_eval.score(mk(wrapped), wrapped[:, :2], [])['drift']
        self.assertGreater(a['60']['n'], 0)
        for w in ('60', '120'):
            for key in ('p50', 'p90', 'n'):
                self.assertAlmostEqual(a[w][key], b[w][key], places=6, msg=f'{w} {key}')
        # 이 시험이 펼치기를 보는지 확인: 접은 yaw를 그대로 drift_windows에 주면 p50이 크게 달라진다.
        # 손계산(60초 창): truth 이동 (30, 9), est 이동 (27, 3). 프레임 위의 창 시작(10초의 배수)은 yaw 180도라 오차 약 58 m이고,
        # 프레임 사이의 창 시작(5, 15, ...)은 맞는 yaw가 0도라 오차 약 6.7 m인데 펼치지 않으면 180도가 되어 58 m가 된다.
        # 그래서 p50이 펼쳤을 때 약 32.5, 안 펼치면 약 58이다(p90은 둘 다 약 58이라 p50을 본다).
        est = [(int(s), float(x), float(z), float(y)) for s, (x, z, y) in zip(t, wrapped)]
        ref = [(int(s), float(x), float(z), float(y), None) for s, (x, z, y) in zip(t, truth)]
        raw = map_eval.drift_windows(est, ref, (60,))[60]
        self.assertGreater(raw['p50'] - a['60']['p50'], 5.0)

    def test_truth_does_not_leak_into_replay(self):
        # 정답은 true_m 채점에만 쓴다. 정답을 무작위로 바꿔도 track과 보정(i, keyframe, dist, dx, dz)은 같아야 한다.
        run = make_loop_run(2.0)
        other = {**run, 'truth': np.random.default_rng(0).uniform(-50, 50, run['truth'].shape)}
        t1, c1, k1 = loop_eval.replay(run, KEY, CORRECT)
        t2, c2, k2 = loop_eval.replay(other, KEY, CORRECT)
        self.assertGreater(len(c1), 0)
        self.assertTrue(np.array_equal(t1, t2))
        self.assertTrue(np.array_equal(k1, k2))
        pick = lambda cs: [(c['i'], c['keyframe'], c['dist'], c['dx'], c['dz']) for c in cs]
        self.assertEqual(pick(c1), pick(c2))
        self.assertNotEqual([c['true_m'] for c in c1], [c['true_m'] for c in c2])


class LerpPoseTest(unittest.TestCase):
    TRACK = [(0, 1.0, 2.0, 3.0), (10, 5.0, 6.0, 7.0)]

    def test_exact_last_time_returns_last_pose(self):
        self.assertEqual(loop_eval._lerp_pose([0, 10], self.TRACK, 10), (5.0, 6.0, 7.0))

    def test_exact_first_time_and_midpoint(self):
        self.assertEqual(loop_eval._lerp_pose([0, 10], self.TRACK, 0), (1.0, 2.0, 3.0))
        self.assertEqual(loop_eval._lerp_pose([0, 10], self.TRACK, 5), (3.0, 4.0, 5.0))


def make_drift_run(b, name='drift', bz=0.0):
    """make_loop_run의 두 바퀴 원. 오도메트리 x 치우침이 둘째 바퀴 동안 0에서 b까지 직선으로 커진다(둘째 바퀴의 j번째 프레임은
    b·j/125). bz가 있으면 z 치우침도 0에서 bz까지 같은 모양으로 커진다. 서술자는 프레임마다 다른 단위 벡터이고
    마지막 프레임(251)만 첫째 바퀴의 같은 자리(125)와 같아서, 보정은 마지막 프레임에서 한 번만 받는다(기억 125에 맞추려고 -b, -bz만큼)."""
    run = make_loop_run(0.0, name)
    run['odo'][LAP:, 0] += b * np.arange(LAP) / (LAP - 1)
    run['odo'][LAP:, 1] += bz * np.arange(LAP) / (LAP - 1)
    vecs = np.eye(2 * LAP, dtype=np.float32)
    vecs[2 * LAP - 1] = vecs[LAP - 1]
    run['vecs'] = {KEY: vecs}
    return run


class MapScoreTest(unittest.TestCase):
    OFF = LoopConfig(accept_dist=0.5)

    def test_refit_off_map_equals_track_metrics(self):
        run = make_drift_run(6.0)
        track, closures, kf = loop_eval.replay(run, KEY, self.OFF)
        self.assertEqual([(c['i'], c['keyframe']) for c in closures], [(2 * LAP - 1, LAP - 1)])
        self.assertTrue(np.array_equal(kf, track))
        s = loop_eval.score(run, track, closures, kf)
        self.assertEqual((s['map']['p50_m'], s['map']['p90_m'], s['map']['within_4m']),
                         (s['p50_m'], s['p90_m'], s['within_4m']))
        self.assertEqual(s['map']['revisit'], s['revisit'])
        self.assertEqual(loop_eval.score(run, track, closures)['map'], s['map'])     # kf가 None이면 track

    def test_refit_on_fixes_past_map_but_not_track_metrics(self):
        # 보정은 프레임 251에서 한 번(기억 125에 맞춰 x로 -6 m). refit이 켜지면 기억 125 이후의 위치도 직선으로 고쳐진다고 본다
        # (기억 126+j는 -6(j+1)/126 m). 맞는 치우침은 6j/125라 남는 오차는 6|j-125|/15750 <= 0.048 m이다.
        # 꺼져 있으면 기억 위치가 보정 전 값 그대로라 오차가 6j/125이고 p90은 약 4.7 m다(루프 프레임 252장 중 125장이 0 초과).
        run = make_drift_run(6.0)
        off = loop_eval.replay(run, KEY, self.OFF)
        on = loop_eval.replay(run, KEY, LoopConfig(accept_dist=0.5, refit=True))
        self.assertEqual([c['i'] for c in on[1]], [2 * LAP - 1])
        self.assertTrue(np.allclose(on[0], off[0]))                 # track(그때그때의 추정)은 refit과 무관하다
        s_off, s_on = loop_eval.score(run, *off), loop_eval.score(run, *on)
        for k in ('end_m', 'p50_m', 'p90_m', 'within_4m'):
            self.assertAlmostEqual(s_on[k], s_off[k], places=9, msg=k)
        self.assertAlmostEqual(s_on['revisit']['p90_m'], s_off['revisit']['p90_m'], places=9)
        self.assertGreater(s_off['map']['p90_m'], 3.0)
        self.assertLess(s_on['map']['p90_m'], 0.1)
        self.assertGreater(s_off['map']['revisit']['p90_m'], 3.0)   # 쌍 거리는 치우침 6k/125 근처
        self.assertLess(s_on['map']['revisit']['p90_m'], 1.2)       # 쌍 거리는 정답의 칸 간격 약 1 m
        self.assertEqual(s_on['map']['within_4m'], 1.0)

    def test_refit_on_fixes_both_axes_with_different_drift(self):
        # 치우침이 x로 6 m, z로 3 m까지 직선으로 커진다. 보정은 프레임 251에서 (-6, -3) 한 번.
        # 꺼져 있으면 기억 126+j의 오차는 hypot(6, 3)·j/125 = 6.71j/125라 map p90은 약 5.3 m다(j ~ 99).
        # 켜지면 x, z 모두 직선으로 고쳐져 남는 오차는 0.054 m 이하다(x는 0.048, z는 그 절반).
        # z축 보정을 빠뜨린 구현이면 z 오차 3j/125가 남아 p90이 약 2.4 m, revisit p90이 약 2.5 m라 아래 단언이 실패한다.
        run = make_drift_run(6.0, bz=3.0)
        off = loop_eval.replay(run, KEY, self.OFF)
        on = loop_eval.replay(run, KEY, LoopConfig(accept_dist=0.5, refit=True))
        self.assertEqual([(c['i'], c['keyframe']) for c in on[1]], [(2 * LAP - 1, LAP - 1)])
        self.assertAlmostEqual(on[1][0]['dx'], -6.0, places=6)
        self.assertAlmostEqual(on[1][0]['dz'], -3.0, places=6)
        s_off, s_on = loop_eval.score(run, *off), loop_eval.score(run, *on)
        self.assertGreater(s_off['map']['p90_m'], 4.5)
        self.assertLess(s_on['map']['p90_m'], 0.1)
        self.assertGreater(s_off['map']['revisit']['p90_m'], 3.0)
        self.assertLess(s_on['map']['revisit']['p90_m'], 1.2)

    def test_map_alignment_is_anchored_at_track_first_point(self):
        run = make_line_run()                                       # 오도메트리 좌표계가 정답과 90도 돌아 있다
        track = run['odo'][:, :2]
        zero = loop_eval.score(run, track, [], track)['map']
        self.assertAlmostEqual(zero['p90_m'], 0.0, places=6)
        # 기억 위치가 모두 odo z로 4 m 어긋나면(정답 +x로 4 m) 오차는 어디서나 4 m다. 기준이 kf[0]이면 0이 되었을 것이다.
        shifted = loop_eval.score(run, track, [], track + np.array([0.0, 4.0]))
        self.assertAlmostEqual(shifted['map']['p50_m'], 4.0, places=6)
        self.assertAlmostEqual(shifted['map']['p90_m'], 4.0, places=6)
        self.assertAlmostEqual(shifted['p50_m'], 0.0, places=6)     # track 기준 지표는 그대로

    def test_pooled_map(self):
        run = make_drift_run(6.0)
        off = loop_eval.evaluate([run], KEY, self.OFF)
        on = loop_eval.evaluate([run], KEY, LoopConfig(accept_dist=0.5, refit=True))
        self.assertIs(off['config']['refit'], False)
        self.assertIs(on['config']['refit'], True)
        again = loop_eval.replay(run, KEY, LoopConfig(accept_dist=0.5, refit=True))
        self.assertEqual(on['runs'][0]['map'], loop_eval.score(run, *again)['map'])    # 녹화별 결과에 score의 map이 그대로 든다
        self.assertEqual(off['pooled']['map']['within_4m'], off['pooled']['within_4m'])
        self.assertEqual(off['pooled']['map']['revisit'], off['pooled']['revisit'])
        self.assertLess(off['pooled']['map']['within_4m'], 1.0)
        self.assertLess(off['pooled']['map']['revisit']['within_5m'], 1.0)
        self.assertEqual(on['pooled']['map']['within_4m'], 1.0)
        self.assertEqual(on['pooled']['map']['revisit']['within_5m'], 1.0)
        self.assertEqual(on['pooled']['map']['revisit']['n'], off['pooled']['revisit']['n'])
        json.dumps(on)

    def test_pooled_map_sums_runs(self):
        runs = [make_drift_run(6.0, 'a'), make_loop_run(0.0, 'b')]
        runs[1]['vecs'] = {KEY: np.eye(2 * LAP, dtype=np.float32)}
        p = loop_eval.evaluate(runs, KEY, self.OFF)['pooled']['map']
        a, b = (loop_eval.evaluate([r], KEY, self.OFF)['pooled']['map'] for r in runs)
        self.assertAlmostEqual(p['within_4m'], (a['within_4m'] + b['within_4m']) / 2)    # 두 녹화 모두 252프레임
        self.assertEqual(p['revisit']['n'], a['revisit']['n'] + b['revisit']['n'])


class EvaluateGridTest(unittest.TestCase):
    def setUp(self):
        self.runs = [make_loop_run(1.0, 'a'), make_loop_run(3.0, 'b'), make_loop_run(8.0, 'c')]

    def test_pooled_baseline(self):
        r = loop_eval.evaluate(self.runs, KEY, BASELINE)
        self.assertEqual(r['key'], KEY)
        self.assertEqual(r['config']['accept_dist'], -1.0)
        self.assertEqual(r['config']['min_age_ns'], 20_000_000_000)
        self.assertEqual([x['name'] for x in r['runs']], ['a', 'b', 'c'])
        p = r['pooled']
        for got, want in zip(p['end_m_runs'], (1.0, 3.0, 8.0)):
            self.assertAlmostEqual(got, want, places=6)
        self.assertAlmostEqual(p['end_m_median'], 3.0, places=6)
        self.assertEqual((p['runs_within_4m'], p['runs']), (2, 3))
        self.assertEqual(p['closures'], {'n': 0, 'within_3m': None, 'within_5m': None, 'wrong_5m': 0})
        self.assertAlmostEqual(p['within_4m'], (2 * LAP * 2 + LAP) / (3 * 2 * LAP))
        n = r['runs'][0]['revisit']['n']
        self.assertGreater(n, 0)
        self.assertEqual(p['revisit']['n'], 3 * n)
        # 쌍은 바퀴를 건너는 것 외에 같은 바퀴 안의 (0, 125)와 (126, 251)도 있다(시각 차 125초, 거리 약 1 m).
        # 그 둘은 치우침 8 m 녹화에서도 5 m 이내이고, 바퀴를 건너는 쌍만 8 m 근처로 벌어진다.
        self.assertAlmostEqual(p['revisit']['within_5m'], (2 * n + 2) / (3 * n))

    def test_pooled_with_correction(self):
        r = loop_eval.evaluate(self.runs, KEY, CORRECT)
        p = r['pooled']
        self.assertEqual(p['runs_within_4m'], 3)
        self.assertLess(p['end_m_median'], 0.5)
        self.assertEqual(p['closures']['n'], sum(x['closures']['n'] for x in r['runs']))
        self.assertGreater(p['closures']['n'], 0)
        self.assertEqual((p['closures']['within_3m'], p['closures']['within_5m'], p['closures']['wrong_5m']), (1.0, 1.0, 0))
        self.assertEqual(p['revisit']['within_5m'], 1.0)
        self.assertEqual(p['within_4m'], 1.0)
        json.dumps(r)

    def test_empty_runs(self):
        p = loop_eval.evaluate([], KEY, BASELINE)['pooled']
        self.assertEqual((p['runs'], p['end_m_median'], p['within_4m']), (0, None, None))

    def test_grid_with_real_replay(self):
        g = loop_eval.grid(self.runs, KEY, [BASELINE, CORRECT])
        self.assertEqual(g['best'], 1)
        self.assertEqual([set(x) for x in g['results']], [{'config', 'pooled'}] * 2)
        self.assertEqual(g['results'][1]['config']['accept_dist'], 0.5)

    def _pick(self, table):
        """accept_dist -> (end_m_median, wrong_5m) 표로 evaluate를 갈아 끼워 grid가 고른 번호."""
        def fake(runs, key, config):
            med, wrong = table[config.accept_dist]
            return {'config': {'accept_dist': config.accept_dist},
                    'pooled': {'end_m_median': med, 'closures': {'wrong_5m': wrong}}}
        with mock.patch.object(loop_eval, 'evaluate', fake):
            return loop_eval.grid([], KEY, [LoopConfig(accept_dist=a) for a in table])['best']

    def test_best_is_smallest_end_m_median(self):
        self.assertEqual(self._pick({1.0: (2.0, 0), 2.0: (1.0, 3), 3.0: (1.5, 0)}), 1)

    def test_tie_goes_to_fewer_wrong_5m(self):
        self.assertEqual(self._pick({1.0: (2.0, 0), 2.0: (1.0, 3), 3.0: (1.0, 1), 4.0: (1.0, 2)}), 2)

    def test_full_tie_goes_to_earlier(self):
        self.assertEqual(self._pick({1.0: (1.0, 1), 2.0: (1.0, 1), 3.0: (1.0, 1)}), 0)

    def test_empty_configs_has_no_best(self):
        self.assertEqual(loop_eval.grid([], KEY, []), {'results': [], 'best': None, 'select': 'end'})

    @staticmethod
    def _pooled(within4=None, map5=None, wrong=0, end=1.0):
        return {'end_m_median': end, 'within_4m': within4, 'map': {'revisit': {'within_5m': map5}},
                'closures': {'wrong_5m': wrong}}

    def _pick_select(self, pooled_by_accept, select):
        def fake(runs, key, config):
            return {'config': {'accept_dist': config.accept_dist}, 'pooled': pooled_by_accept[config.accept_dist]}
        with mock.patch.object(loop_eval, 'evaluate', fake):
            g = loop_eval.grid([], KEY, [LoopConfig(accept_dist=a) for a in pooled_by_accept], select)
        self.assertEqual(g['select'], select)
        return g['best']

    def test_select_within4_picks_largest_then_fewer_wrong_then_earlier(self):
        p = self._pooled
        self.assertEqual(self._pick_select({1.0: p(0.5), 2.0: p(0.8, end=9.0), 3.0: p(0.7)}, 'within4'), 1)
        self.assertEqual(self._pick_select({1.0: p(0.5), 2.0: p(0.9, wrong=3), 3.0: p(0.9, wrong=1), 4.0: p(0.9, wrong=2)},
                                           'within4'), 2)
        self.assertEqual(self._pick_select({1.0: p(0.9, wrong=1), 2.0: p(0.9, wrong=1)}, 'within4'), 0)
        self.assertEqual(self._pick_select({1.0: p(None), 2.0: p(0.1)}, 'within4'), 1)   # None은 가장 나쁘다

    def test_select_map_picks_largest_revisit_within_5m_then_fewer_wrong_then_earlier(self):
        p = self._pooled
        self.assertEqual(self._pick_select({1.0: p(map5=0.4), 2.0: p(map5=0.9, within4=0.1), 3.0: p(map5=0.5)}, 'map'), 1)
        self.assertEqual(self._pick_select({1.0: p(map5=None), 2.0: p(map5=0.5, wrong=2), 3.0: p(map5=0.5, wrong=1),
                                            4.0: p(map5=0.4)}, 'map'), 2)
        self.assertEqual(self._pick_select({1.0: p(map5=0.5), 2.0: p(map5=0.5)}, 'map'), 0)
        self.assertEqual(self._pick_select({1.0: p(wrong=2), 2.0: p(wrong=1)}, 'map'), 1)   # 모두 None이면 wrong_5m으로

    def test_select_end_is_default_and_ignores_other_metrics(self):
        p = self._pooled
        table = {1.0: p(within4=0.9, map5=0.9, end=3.0), 2.0: p(within4=0.1, map5=0.1, end=1.0)}
        self.assertEqual(self._pick_select(table, 'end'), 1)
        self.assertEqual(self._pick_select(table, 'within4'), 0)
        self.assertEqual(self._pick_select(table, 'map'), 0)

    def test_unknown_select_raises(self):
        with self.assertRaises(ValueError):
            loop_eval.grid(self.runs, KEY, [BASELINE], 'nope')

    def test_grid_with_real_replay_reports_select(self):
        self.assertEqual(loop_eval.grid(self.runs, KEY, [BASELINE, CORRECT])['select'], 'end')
        self.assertEqual(loop_eval.grid(self.runs, KEY, [BASELINE, CORRECT], 'within4')['best'], 1)


class SaveReadTest(unittest.TestCase):
    def test_round_trip(self):
        run = make_loop_run(2.0, 'roundtrip')
        run['vecs']['dino:mean'] = run['vecs'][KEY][:, :5].copy()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'r.npz'
            loop_eval.save_run(run, path)
            back = loop_eval.read_run(path)
        self.assertEqual(back['name'], 'roundtrip')
        self.assertEqual(set(back), {'name', 't', 'truth', 'odo', 'vecs'})
        self.assertEqual(back['t'].dtype, np.int64)
        for k in ('t', 'truth', 'odo'):
            self.assertTrue(np.array_equal(back[k], run[k]), k)
        self.assertEqual(list(back['vecs']), [KEY, 'dino:mean'])
        for k, v in run['vecs'].items():
            self.assertEqual(back['vecs'][k].dtype, np.float32)
            self.assertTrue(np.array_equal(back['vecs'][k], v), k)

    def test_round_trip_without_vecs(self):
        run = make_loop_run(0.0)
        run['vecs'] = {}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'r.npz'
            loop_eval.save_run(run, path)
            self.assertEqual(loop_eval.read_run(path)['vecs'], {})


def write_timeline(session_dir, poses, extra=()):
    """poses: [(초, x, z, yaw)]를 pose_est 사건으로 쓴다."""
    lines = [{'t_ns': BASE_NS, 'src': 'harness', 'kind': 'session_start', 'data': {}}, *extra]
    for s, x, z, yaw in poses:
        lines.append({'t_ns': BASE_NS + int(round(s * 1_000_000_000)), 'src': 'world', 'kind': 'pose_est',
                      'data': {'x': x, 'z': z, 'yaw': yaw, 'lag_ms': 0}})
    (Path(session_dir) / 'timeline.jsonl').write_text('\n'.join(json.dumps(r) for r in lines) + '\n', encoding='utf-8')


POSES = [(10, 10.0, 20.0, 350.0), (20, 20.0, 40.0, 10.0), (50, 50.0, 100.0, 10.0)]


class LoadRunTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = self._tmp.name

    def test_shapes_interpolation_and_range(self):
        sess, truth = make_session(self.root, three_rooms, 60)
        write_timeline(sess, POSES)
        run = loop_eval.load_run(sess, truth, step=1, encoders=('fake',), encoder_factory=make_fake_factory())
        self.assertEqual(run['name'], 'sess')
        n = 40                                                      # pose_est 10~50초 안의 프레임: 10.5 ~ 49.5초
        self.assertEqual(run['t'].shape, (n,))
        self.assertEqual(run['t'].dtype, np.int64)
        self.assertEqual(run['t'][0], BASE_NS + 10_500_000_000)
        self.assertEqual(run['t'][-1], BASE_NS + 49_500_000_000)
        self.assertEqual((run['truth'].shape, run['truth'].dtype), ((n, 3), np.float64))
        self.assertEqual((run['odo'].shape, run['odo'].dtype), ((n, 3), np.float64))
        self.assertEqual(list(run['vecs']), ['fake:cls', 'fake:mean'])
        for v in run['vecs'].values():
            self.assertEqual((v.shape, v.dtype), ((n, 3), np.float32))
            self.assertTrue(np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5))
        np.testing.assert_allclose(run['odo'][0], [10.5, 21.0, 351.0])
        # 15.5초: 10~20초 구간의 0.55. yaw는 350 -> 10을 짧은 쪽(+20도)으로 돈다
        np.testing.assert_allclose(run['odo'][5], [15.5, 31.0, 361.0])
        # 25.5초: 20~50초 구간. yaw는 10으로 그대로
        np.testing.assert_allclose(run['odo'][15], [20.0 + 30.0 * 5.5 / 30.0, 40.0 + 60.0 * 5.5 / 30.0, 10.0])
        self.assertEqual(run['truth'][0, 0], 0.0)                   # 프레임 10.5초의 정답은 바로 뒤 pose(11초): 방 0
        self.assertEqual(run['truth'][15, 0], 20.0)                 # 25.5초 -> pose(26초): 방 1

    def test_frames_outside_pose_est_range_are_dropped(self):
        sess, truth = make_session(self.root, three_rooms, 60)
        write_timeline(sess, [(30, 0.0, 0.0, 0.0), (35, 1.0, 1.0, 0.0)])
        run = loop_eval.load_run(sess, truth, step=1, encoders=('fake',), encoder_factory=make_fake_factory())
        self.assertEqual(len(run['t']), 5)                          # 프레임은 30.5, 31.5, ..., 59.5초. 범위 안은 30.5 ~ 34.5초
        self.assertTrue(all(BASE_NS + 30_000_000_000 <= t <= BASE_NS + 35_000_000_000 for t in run['t']))

    def test_frames_at_pose_est_boundaries_are_kept(self):
        # pose_est가 첫·마지막 프레임 시각(10.5초, 20.5초)과 정확히 같으면 그 프레임은 남고 값은 그 pose_est다
        sess, truth = make_session(self.root, three_rooms, 60)
        write_timeline(sess, [(10.5, 1.0, 2.0, 30.0), (20.5, 5.0, 6.0, 50.0)])
        run = loop_eval.load_run(sess, truth, step=1, encoders=('fake',), encoder_factory=make_fake_factory())
        self.assertEqual(len(run['t']), 11)
        np.testing.assert_allclose(run['odo'][0], [1.0, 2.0, 30.0])
        np.testing.assert_allclose(run['odo'][-1], [5.0, 6.0, 50.0])

    def test_keeps_frames_with_null_room(self):
        # 실행 중에는 문간(room이 null) 프레임도 LoopCloser에 들어오므로 정답으로 거르지 않는다
        def sched(sec):
            return (None if 10 <= sec <= 12 else 0), 0.0, 0.0, ROOM_RED
        sess, truth = make_session(self.root, sched, 40)
        write_timeline(sess, [(5, 0.0, 0.0, 0.0), (30, 1.0, 1.0, 0.0)])
        run = loop_eval.load_run(sess, truth, step=1, encoders=('fake',), encoder_factory=make_fake_factory())
        self.assertEqual(len(run['t']), 25)                         # 프레임 5.5 ~ 29.5초(sec 6~30) 전부
        secs = (run['t'] - BASE_NS) / 1e9
        for s in (9.5, 10.5, 11.5):                                 # sec 10~12의 프레임
            self.assertIn(s, secs)

    def test_no_pose_est_raises(self):
        sess, truth = make_session(self.root, three_rooms, 60)
        write_timeline(sess, [])
        with self.assertRaisesRegex(ValueError, 'pose_est'):
            loop_eval.load_run(sess, truth, step=1, encoders=('fake',), encoder_factory=make_fake_factory())

    def test_missing_timeline_raises(self):
        sess, truth = make_session(self.root, three_rooms, 60)
        with self.assertRaisesRegex(ValueError, 'timeline'):
            loop_eval.load_run(sess, truth, step=1, encoders=('fake',), encoder_factory=make_fake_factory())

    def test_no_frame_inside_range_raises(self):
        sess, truth = make_session(self.root, three_rooms, 60)
        write_timeline(sess, [(200, 0.0, 0.0, 0.0), (210, 1.0, 1.0, 0.0)])
        with self.assertRaises(ValueError):
            loop_eval.load_run(sess, truth, step=1, encoders=('fake',), encoder_factory=make_fake_factory())


def write_live_session(sess, pose_est, closed=(), summary=None):
    """실행이 남긴 세션처럼 timeline.jsonl(pose_est, loop_closed)과 summary.json을 쓴다.

    pose_est: [(초, x, z, yaw, ox, oz)]. x, z는 보정된 값이고 ox가 None이면 옛 녹화처럼 ox, oz 키를 넣지 않는다.
    closed: [(frame_ns, key_ns)]. summary가 None이면 summary.json을 쓰지 않는다."""
    lines = [{'t_ns': BASE_NS, 'src': 'harness', 'kind': 'session_start', 'data': {}}]
    for s, x, z, yaw, ox, oz in pose_est:
        data = {'x': x, 'z': z, 'yaw': yaw, 'node': 1, 'lag_ms': 0}
        if ox is not None:
            data.update(ox=ox, oz=oz)
        lines.append({'t_ns': BASE_NS + int(round(s * 1_000_000_000)), 'src': 'world', 'kind': 'pose_est', 'data': data})
    for k, (frame_ns, key_ns) in enumerate(closed):
        lines.append({'t_ns': BASE_NS + 61_000_000_000 + k, 'src': 'world', 'kind': 'loop_closed',
                      'data': {'frame_ns': frame_ns, 'key_ns': key_ns, 'keyframe': k, 'dist': 0.1, 'dx': -4.0, 'dz': 0.0,
                               'radius_m': 6.0}})
    (Path(sess) / 'timeline.jsonl').write_text('\n'.join(json.dumps(r) for r in lines) + '\n', encoding='utf-8')
    if summary is not None:
        (Path(sess) / 'summary.json').write_text(json.dumps(summary), encoding='utf-8')


def good_summary(observed=150, available=True, frames=100, grabbed=99):
    return {'capture': {'frames': frames, 'grabbed': grabbed},
            'agent': {'place_perception': {'available': available}, 'map': {'loop': {'observed': observed}}}}


def x_line():
    """정답은 x가 초와 같고(z 0, yaw 0) 프레임은 sec - 0.5초. make_session의 sched."""
    return lambda sec: (0, 0.0, float(sec), ROOM_RED)


# 보정된 x는 초와 같고(정답과 같다), 보정 전 x는 40초부터 4 m 앞선다. ox = 보정된 x - 보정 전 x
RAW_X = [(0, 0.0), (10, 10.0), (20, 20.0), (30, 30.0), (40, 44.0), (50, 54.0), (60, 64.0)]
CORRECTED_POSES = [(s, float(s), 0.0, 0.0, s - raw, 0.0) for s, raw in RAW_X]
_S = 1_000_000_000
CLOSED = [(BASE_NS + 49 * _S + _S // 2, BASE_NS + 9 * _S + _S // 2),        # 정답 x 50과 10: 40 m
          (BASE_NS + 59 * _S + _S // 2, BASE_NS + 29 * _S + _S // 2),       # 정답 x 60과 30: 30 m
          (BASE_NS + 500 * _S, BASE_NS + 9 * _S),                           # 장면 시각이 정답 범위 밖
          (BASE_NS + 20 * _S, BASE_NS - 5 * _S)]                            # 기억 시각이 정답 범위 밖


class LiveOffsetTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def session(self, sub, pose_est=CORRECTED_POSES, closed=CLOSED, summary=good_summary()):
        sess, truth = make_session(self.root / sub, x_line(), 60)
        write_live_session(sess, pose_est, closed, summary)
        return sess, truth


class LoadRunOffsetTest(LiveOffsetTest):
    def test_odo_is_pose_est_minus_offset(self):
        sess, truth = self.session('a')
        run = loop_eval.load_run(sess, truth, step=1)
        self.assertEqual(run['t'].shape, (60,))
        np.testing.assert_allclose(run['odo'][0], [0.5, 0.0, 0.0])                  # 0.5초: 보정 전 x 0.5
        np.testing.assert_allclose(run['odo'][34], [30.0 + 1.4 * 4.5, 0.0, 0.0])      # 34.5초: 30~40초 구간(30 -> 44)
        np.testing.assert_allclose(run['odo'][-1][0], 59.5 + 4.0)

    def test_old_session_without_offsets_keeps_pose_est(self):
        poses = [(s, raw, 0.0, 0.0, None, None) for s, raw in RAW_X]
        sess, truth = self.session('a', poses, closed=(), summary=None)
        run = loop_eval.load_run(sess, truth, step=1)
        np.testing.assert_allclose(run['odo'][34], [30.0 + 1.4 * 4.5, 0.0, 0.0])


class ScoreAnchorTest(unittest.TestCase):
    def test_anchor_replaces_first_point(self):
        run = make_line_run()
        shifted = run['odo'][:, :2] + np.array([0.0, 3.0])                          # 첫 점부터 odo z로 3 m(정답 +x로 3 m) 어긋난다
        self.assertAlmostEqual(loop_eval.score(run, shifted, [])['end_m'], 0.0, places=6)     # 기본은 track[0] 기준이라 가려진다
        s = loop_eval.score(run, shifted, [], anchor=run['odo'][0, :2])
        self.assertAlmostEqual(s['end_m'], 3.0, places=6)
        self.assertAlmostEqual(s['map']['p50_m'], 3.0, places=6)                    # map도 같은 기준


class LiveRunTest(LiveOffsetTest):
    def test_corrected_error_baseline_and_true_m(self):
        sess, truth = self.session('a')
        r = loop_eval.live_run(sess, truth, step=1)
        self.assertEqual((r['name'], r['valid'], r['reasons']), ('sess', True, []))
        # 보정된 궤적은 정답과 같다
        for k in ('end_m', 'p50_m', 'p90_m'):
            self.assertAlmostEqual(r['result'][k], 0.0, places=6, msg=k)
        self.assertEqual(r['result']['within_4m'], 1.0)
        # 기준선(보정 전): 프레임 0.5 ~ 29.5초는 0, 30.5 ~ 39.5초는 0.4(t - 30) = 0.2 ... 3.8, 40.5초부터 20장은 4.
        # 60장 중앙값은 30번째(0)와 31번째(0.2)의 평균 0.1, 90 백분위는 4
        self.assertAlmostEqual(r['baseline']['end_m'], 0.1, places=6)
        self.assertAlmostEqual(r['baseline']['p50_m'], 0.1, places=6)
        self.assertAlmostEqual(r['baseline']['p90_m'], 4.0, places=6)
        self.assertEqual(r['baseline']['closures']['n'], 0)
        # 보정: 4개 중 정답 범위 안의 둘만 true_m이 있다(40 m, 30 m)
        self.assertEqual(r['loop_closed'], {'events': 4, 'scored': 2, 'unscored': 2})
        cl = r['result']['closures']
        self.assertEqual((cl['n'], cl['wrong_5m'], cl['within_5m']), (2, 2, 0.0))
        self.assertAlmostEqual(cl['true_m_p50'], 35.0, places=6)
        self.assertAlmostEqual(r['meta']['observed_hz'], 150 / 60.0, places=6)
        self.assertEqual((r['meta']['frames'], r['meta']['run_s'], r['meta']['observed']), (60, 60.0, 150))
        json.dumps(r)

    def test_live_closures_true_m_is_truth_distance(self):
        sess, truth = self.session('a')
        closures, seen = loop_eval._live_closures(read_events(str(sess / 'timeline.jsonl')), truth)
        self.assertEqual(seen, 4)
        self.assertEqual([c['true_m'] for c in closures], [40.0, 30.0])
        self.assertEqual([c['keyframe'] for c in closures], [0, 1])

    def test_old_session_without_corrections_equals_baseline(self):
        poses = [(s, raw, 0.0, 0.0, None, None) for s, raw in RAW_X]
        sess, truth = self.session('a', poses, closed=())
        r = loop_eval.live_run(sess, truth, step=1)
        self.assertEqual(r['result'], r['baseline'])
        self.assertEqual(r['loop_closed'], {'events': 0, 'scored': 0, 'unscored': 0})
        self.assertAlmostEqual(r['baseline']['p90_m'], 4.0, places=6)

    def test_invalid_reasons(self):
        cases = {
            'available': good_summary(available=False),
            'observed': good_summary(observed=0),
            'no_loop_key': {'capture': {'frames': 100, 'grabbed': 99}, 'agent': {}},
            'stale': good_summary(grabbed=50),
            'no_capture': {'agent': good_summary()['agent']},
        }
        want = {'available': 'available', 'observed': 'observed가 0', 'no_loop_key': 'available', 'stale': 'capture_fresh',
                'no_capture': 'capture'}
        for name, summary in cases.items():
            sess, truth = self.session(name, summary=summary)
            r = loop_eval.live_run(sess, truth, step=1)
            self.assertFalse(r['valid'], name)
            self.assertTrue(any(want[name] in x for x in r['reasons']), (name, r['reasons']))
        sess, truth = self.session('none', summary=None)
        r = loop_eval.live_run(sess, truth, step=1)
        self.assertEqual((r['valid'], len(r['reasons'])), (False, 1))
        self.assertIn('summary.json', r['reasons'][0])
        self.assertIsNone(r['meta']['observed_hz'])

    def test_missing_timeline_raises(self):
        sess, truth = make_session(self.root, x_line(), 60)
        with self.assertRaisesRegex(ValueError, 'timeline'):
            loop_eval.live_run(sess, truth, step=1)


class LiveEvaluateTest(LiveOffsetTest):
    def test_invalid_runs_are_left_out_of_pooled(self):
        pairs = [self.session('good'),
                 self.session('unavailable', summary=good_summary(available=False)),
                 self.session('unobserved', summary=good_summary(observed=0)),
                 self.session('nosummary', summary=None),
                 (self.root / 'x', self.root / 'x-truth.jsonl')]
        # 없는 폴더의 짝은 timeline이 없어 ValueError -> 무효 항목으로 남는다
        r = loop_eval.live_evaluate(pairs, step=1)
        self.assertEqual((r['valid_runs'], r['total_runs']), (1, 5))
        self.assertEqual([x['valid'] for x in r['runs']], [True, False, False, False, False])
        self.assertEqual(len(r['invalid']), 4)
        self.assertTrue(all(x['reasons'] for x in r['invalid']))
        self.assertTrue(any('available' in s for s in r['invalid'][0]['reasons']))
        self.assertTrue(any('observed' in s for s in r['invalid'][1]['reasons']))
        self.assertIsNone(r['runs'][4]['result'])
        # pooled는 유효한 한 실행뿐이다
        self.assertEqual(r['pooled']['runs'], 1)
        self.assertAlmostEqual(r['pooled']['end_m_median'], 0.0, places=6)
        self.assertEqual(r['baseline']['runs'], 1)
        self.assertAlmostEqual(r['baseline']['end_m_median'], 0.1, places=6)
        self.assertEqual(r['pooled']['closures']['n'], 2)
        self.assertEqual(r['baseline']['closures']['n'], 0)
        json.dumps(r)

    def test_pooled_matches_evaluate_pooled_for_same_scores(self):
        sess, truth = self.session('good')
        r = loop_eval.live_evaluate([(sess, truth)], step=1)
        one = loop_eval.live_run(sess, truth, step=1)
        self.assertEqual(r['pooled'], loop_eval._pooled([one['result']], [60]))

    def test_all_invalid_gives_empty_pooled(self):
        r = loop_eval.live_evaluate([self.session('a', summary=None)], step=1)
        self.assertEqual((r['valid_runs'], r['total_runs']), (0, 1))
        self.assertEqual((r['pooled']['runs'], r['pooled']['end_m_median']), (0, None))


class LiveCliTest(LiveOffsetTest):
    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = loop_eval.main([str(a) for a in argv])
        return code, out.getvalue(), err.getvalue()

    def test_out_writes_file_and_prints_one_line(self):
        sess, truth = self.session('a')
        out_path = self.root / 'live.json'
        code, out, err = self.run_cli('live', f'{sess}:{truth}', '--step', '1', '--out', out_path)
        self.assertEqual(code, 0, err)
        self.assertEqual(len(out.strip().splitlines()), 1)
        self.assertNotIn('{', out)
        self.assertIn('1/1', out)
        res = json.loads(out_path.read_text(encoding='utf-8'))
        self.assertEqual(set(res), {'runs', 'valid_runs', 'total_runs', 'invalid', 'pooled', 'baseline'})
        self.assertEqual(res['valid_runs'], 1)

    def test_without_out_prints_json(self):
        sess, truth = self.session('a')
        code, out, err = self.run_cli('live', f'{sess}:{truth}', '--step', '1')
        self.assertEqual(code, 0, err)
        self.assertEqual(json.loads(out)['total_runs'], 1)

    def test_bad_pair_exits_2(self):
        code, out, err = self.run_cli('live', 'nonsense')
        self.assertEqual((code, out), (2, ''))
        self.assertIn('오류', err)


class CliTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.pairs = []
        for d, name in (('a', 'sess'), ('b', 'sess2')):
            sess, truth = make_session(self.root / d, three_rooms, 120)
            if name != 'sess':
                sess = sess.rename(sess.with_name(name))
            write_timeline(sess, [(5, 0.0, 0.0, 0.0), (115, 50.0, 50.0, 0.0)])
            self.pairs.append(f'{sess}:{truth}')
        self.out_dir = self.root / 'runs'

    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = loop_eval.main([str(a) for a in argv])
        return code, out.getvalue(), err.getvalue()

    def cache(self):
        calls = []
        with mock.patch.object(place_eval, '_load_encoder', make_fake_factory(calls)):
            code, _, err = self.run_cli('cache', *self.pairs, '--encoders', 'fake', '--step', '2', '--out-dir', self.out_dir)
        self.assertEqual(code, 0, err)
        return calls

    def npz(self):
        return [self.out_dir / 'sess.npz', self.out_dir / 'sess2.npz']

    def test_cache_replay_grid(self):
        self.assertEqual(self.cache(), ['fake'])                    # 인코더는 한 번만 올린다
        paths = self.npz()
        for p in paths:
            self.assertTrue(p.is_file())
        run = loop_eval.read_run(paths[0])
        self.assertEqual(list(run['vecs']), ['fake:cls', 'fake:mean'])

        code, out, err = self.run_cli('replay', *paths, '--key', KEY, '--accept', '0.5', '--gain', '0.5',
                                      '--min-age-s', '10')
        self.assertEqual(code, 0, err)
        r = json.loads(out)
        self.assertEqual(set(r), {'baseline', 'result'})
        self.assertEqual(set(r['result']), {'config', 'key', 'runs', 'pooled'})
        self.assertEqual(r['baseline']['config']['accept_dist'], -1.0)
        self.assertEqual(r['baseline']['config']['gain'], 0.5)
        self.assertEqual(r['result']['config']['accept_dist'], 0.5)
        self.assertEqual(r['result']['config']['min_age_ns'], 10_000_000_000)
        self.assertIsNone(r['result']['config']['fix_noise_m'])
        self.assertIs(r['result']['config']['refit'], False)
        self.assertEqual(set(r['result']['pooled']['map']), {'within_4m', 'revisit'})
        self.assertEqual(set(r['result']['runs'][0]['map']), {'p50_m', 'p90_m', 'within_4m', 'revisit'})
        self.assertEqual([x['name'] for x in r['result']['runs']], ['sess', 'sess2'])
        self.assertEqual(set(r['result']['runs'][0]), {'name', 'end_m', 'p50_m', 'p90_m', 'within_4m', 'drift',
                                                       'revisit', 'closures', 'map'})

        code, out, err = self.run_cli('replay', *paths, '--key', KEY, '--accept', '0.5', '--fix-noise', '2')
        self.assertEqual(code, 0, err)
        self.assertEqual(json.loads(out)['result']['config']['fix_noise_m'], 2.0)

        out_path = self.root / 'grid.json'
        code, out, err = self.run_cli('grid', *paths, '--key', KEY, '--accept', '0.1,0.5,1', '--gain', '0.5,1',
                                      '--confirm', '1,2', '--gate-rate', '0.1,0.2', '--out', out_path)
        self.assertEqual(code, 0, err)
        self.assertEqual(out, '')                                   # --out이 있으면 표준 출력에는 찍지 않는다
        g = json.loads(out_path.read_text(encoding='utf-8'))
        self.assertEqual(set(g), {'baseline', 'grid'})
        self.assertEqual(set(g['grid']), {'results', 'best', 'select'})
        self.assertEqual(len(g['grid']['results']), 3 * 2 * 2 * 2)
        self.assertIn(g['grid']['best'], range(24))
        self.assertEqual(g['baseline']['config']['accept_dist'], -1.0)
        first = g['grid']['results'][0]['config']
        self.assertEqual((first['accept_dist'], first['gate_rate_mps'], first['gain'], first['confirm']), (0.1, 0.1, 0.5, 1))

    def test_grid_order_with_fix_noise_and_gate_max(self):
        self.cache()
        out_path = self.root / 'grid.json'
        code, out, err = self.run_cli('grid', *self.npz(), '--key', KEY, '--accept', '0.1,0.5', '--gate-rate', '0.1,0.2',
                                      '--gate-max', '24,48', '--gain', '0.5,1', '--confirm', '1,2',
                                      '--fix-noise', 'none,2', '--out', out_path)
        self.assertEqual(code, 0, err)
        g = json.loads(out_path.read_text(encoding='utf-8'))
        got = [(c['config']['accept_dist'], c['config']['gate_rate_mps'], c['config']['gate_max_m'], c['config']['gain'],
                c['config']['confirm'], c['config']['fix_noise_m']) for c in g['grid']['results']]
        want = list(itertools.product((0.1, 0.5), (0.1, 0.2), (24.0, 48.0), (0.5, 1.0), (1, 2), (None, 2.0)))
        self.assertEqual(len(got), 64)
        self.assertEqual(got, want)                                 # 바깥부터 accept, gate-rate, gate-max, gain, confirm, fix-noise

    def test_out_replay_writes_file_only(self):
        self.cache()
        out_path = self.root / 'replay.json'
        code, out, err = self.run_cli('replay', *self.npz(), '--key', KEY, '--accept', '0.5', '--out', out_path)
        self.assertEqual((code, out), (0, ''))
        self.assertEqual(set(json.loads(out_path.read_text(encoding='utf-8'))), {'baseline', 'result'})

    def test_replay_refit_on_goes_into_config(self):
        self.cache()
        code, out, err = self.run_cli('replay', *self.npz(), '--key', KEY, '--accept', '0.5', '--refit', 'on')
        self.assertEqual(code, 0, err)
        r = json.loads(out)
        self.assertIs(r['result']['config']['refit'], True)
        self.assertIs(r['baseline']['config']['refit'], True)       # baseline은 accept_dist만 바꾼다

    def test_grid_refit_is_innermost_and_select_is_reported(self):
        self.cache()
        out_path = self.root / 'grid.json'
        code, out, err = self.run_cli('grid', *self.npz(), '--key', KEY, '--accept', '0.1,0.5', '--confirm', '1,2',
                                      '--fix-noise', 'none,2', '--refit', 'off,on', '--select', 'within4', '--out', out_path)
        self.assertEqual(code, 0, err)
        g = json.loads(out_path.read_text(encoding='utf-8'))
        got = [(c['config']['accept_dist'], c['config']['confirm'], c['config']['fix_noise_m'], c['config']['refit'])
               for c in g['grid']['results']]
        want = list(itertools.product((0.1, 0.5), (1, 2), (None, 2.0), (False, True)))
        self.assertEqual(len(got), 16)
        self.assertEqual(got, want)                                 # fix-noise 다음, 가장 안쪽이 refit
        self.assertEqual(g['grid']['select'], 'within4')
        self.assertIn(g['grid']['best'], range(16))
        code, out, err = self.run_cli('grid', *self.npz(), '--key', KEY, '--accept', '0.5', '--out', out_path)
        self.assertEqual(json.loads(out_path.read_text(encoding='utf-8'))['grid']['select'], 'end')

    def test_bad_arguments_exit_2(self):
        self.cache()
        paths = self.npz()
        base = ['--key', KEY, '--accept', '0.5']
        cases = [
            ('replay', self.root / 'none.npz', *base),                        # 없는 파일
            ('replay', paths[0], '--key', 'nope:cls', '--accept', '0.5'),     # 없는 서술자 키
            ('replay', paths[0], '--key', KEY, '--accept', 'abc'),            # 숫자가 아님
            ('replay', paths[0], '--key', KEY, '--accept', '0.1,0.2'),        # replay는 값이 하나
            ('replay', paths[0], *base, '--gain', '2'),                       # LoopConfig가 거부
            ('grid', paths[0], *base, '--confirm', '1,x'),
            ('grid', paths[0], *base, '--yaw-deg', '10,20'),                  # 그 밖의 값은 단일
            ('replay', paths[0], *base, '--fix-noise', 'abc'),
            ('replay', paths[0], *base, '--fix-noise', '-1'),                 # 0 이상이어야 한다
            ('replay', paths[0], *base, '--fix-noise', 'none,2'),             # replay는 값이 하나
            ('grid', paths[0], *base, '--fix-noise', 'none,x'),
            ('grid', paths[0], *base, '--gate-max', '24,x'),
            ('replay', paths[0], *base, '--refit', 'maybe'),
            ('replay', paths[0], *base, '--refit', 'off,on'),                 # replay는 값이 하나
            ('grid', paths[0], *base, '--refit', 'off,x'),
            ('grid', paths[0], *base, '--select', 'nope'),
            ('cache', 'nonsense', '--encoders', 'fake', '--out-dir', self.out_dir),
            ('cache', *self.pairs, '--encoders', ' ', '--out-dir', self.out_dir),
        ]
        for argv in cases:
            code, out, err = self.run_cli(*argv)
            self.assertEqual(code, 2, argv)
            self.assertEqual(out, '', argv)
            self.assertIn('오류', err, argv)

    def test_missing_required_option_exits_2(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as cm:
            loop_eval.main(['replay', str(self.root / 'x.npz'), '--accept', '0.5'])
        self.assertEqual(cm.exception.code, 2)


if __name__ == '__main__':
    unittest.main()
