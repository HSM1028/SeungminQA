"""위협 대응 제어기 순수 코어(agent.control.threat): 가상 yaw 플랜트 폐루프, 표적 유지, 찾기, 발사 규칙, 옆걸음, 카드 절 검사."""
import ast
import math
import unittest
from pathlib import Path

from agent.control import threat
from agent.control.threat import MS, Inputs, Params, Seen, ThreatCore, check

TICK_MS = 100
DELAY_MS = 100                       # 보낸 이동이 프레임에 반영되기까지
UNITS_PER_DEG = 18.95
NOISE = (1.0, -1.0, 0.6, -0.8, 0.2, -0.3, 0.9, -1.0, 0.0, 0.5)    # 검출 잡음 ±1도(고정 순서)
SEEN = (1, 0, 1, 1, 0, 1, 0, 1, 1, 0)                             # 결측 40%(고정 순서)

SPEC = {
    'enabled': False,
    'policy': 'fight',
    'aim': {'deadzone_deg': 1.5, 'gain': 0.7, 'max_step_deg': 25, 'lag_ms': 60},
    'reverse': {'window_ms': 1000, 'min_deg': 5, 'confirm_deg': 8, 'confirm_obs': 2},
    'track': {'memory_ms': 2500, 'gate_deg': 8, 'iou': 0.3, 'dwell_ms': 700, 'switch_deg': 10,
              'unconfirmed_ms': 3000, 'ignore_ms': 10000, 'max_age_ms': 250},
    'strafe': {'min_ms': 1100, 'max_ms': 1600, 'lease_ms': 300},
    'note': '시험',
}


def marker(yaw, pitch=0.0, box=None):
    return Seen(yaw, pitch, 'marker', True, box=box)


def det(yaw, pitch=0.0, box=None):
    return Seen(yaw, pitch, 'det', False, 0.6, box)


def weak(yaw, pitch=0.0):
    return Seen(yaw, pitch, 'weak', False)


def occluded(yaw):
    return Seen(yaw, None, 'occluded', False)


def make(t_ms, seen=(), frame=None, new=True, yaw=0.0, yaw_f=None, pitch=0.0, pitch_f=None, **kw):
    data = dict(reticle=None, red_streak=0, hit_deg=None, hit_behind=False, target_recent=False, hold_ok=False,
                tap_ok=False, side_open=(None, None), blocked=False, rest=False)
    data.update(kw)
    return Inputs(now_ns=t_ms * MS, frame_t_ns=t_ms * MS, frame_id=t_ms if frame is None else frame, new_frame=new,
                  yaw_now=yaw, yaw_at_frame=yaw if yaw_f is None else yaw_f,
                  pitch_now=pitch, pitch_at_frame=pitch if pitch_f is None else pitch_f, seen=tuple(seen), **data)


def kinds(cmd):
    return [data['kind'] for name, data in cmd.events if name == 'ctrl_track']


def seeks(cmd):
    return [data for name, data in cmd.events if name == 'ctrl_seek']


def box_at(deg, half=4.0, hfov=80.0):
    """조준선에서 deg도에 있고 가로 ±half도인 화면 박스."""
    scale = 2.0 * math.tan(math.radians(hfov) / 2.0)

    def x(a):
        return 0.5 + math.tan(math.radians(a)) / scale
    return (x(deg - half), 0.4, x(deg + half), 0.6)


def run_plant(bearing, ticks, pitch=0.0, lag=DELAY_MS, age=50, noise=NOISE, seen=SEEN):
    """가상 yaw 플랜트. 보낸 이동은 DELAY_MS 뒤에 찍은 프레임부터 반영된다. 틱의 프레임은 age ms 앞에 찍혔고,
    yaw_at_frame은 (프레임 시각 - lag)까지 보낸 이동이다. 돌려주는 log는 (t_ms, Command, 남은 yaw 오차, 남은 pitch 오차)."""
    core = ThreatCore(Params())
    sent, log = [], []

    def body(t):
        done = [c for s, c in sent if s <= t]
        return sum(c.dyaw_deg for c in done), sum(c.dpitch_deg for c in done)

    for n in range(ticks):
        now = n * TICK_MS
        frame_t = now - age
        view_yaw, view_pitch = body(frame_t - DELAY_MS)
        eta = noise[n % len(noise)]
        items = ()
        if seen[n % len(seen)]:
            items = (marker(bearing(frame_t / 1000.0) - view_yaw + eta, pitch - view_pitch - eta),)
        yaw, up = body(now)
        yaw_f, up_f = body(frame_t - lag)
        cmd = core.step(make(now, items, yaw=yaw, yaw_f=yaw_f, pitch=up, pitch_f=up_f))
        sent.append((now, cmd))
        yaw, up = body(now)
        log.append((now, cmd, bearing(now / 1000.0) - yaw, pitch - up))
    return core, log


def reversals(log):
    """input_conflicts의 좌우 되돌림: |dx| >= 95단위인 이동만 놓고 이웃 둘이 1초 안에 부호가 반대인 쌍."""
    big = [(row[0], row[1].dyaw_deg) for row in log if abs(round(row[1].dyaw_deg * UNITS_PER_DEG)) >= 95]
    return sum(1 for (t1, a), (t2, b) in zip(big, big[1:]) if t2 - t1 <= 1000 and a * b < 0)


class ClosedLoopTest(unittest.TestCase):
    def test_fixed_target_converges_without_reversal(self):
        core, log = run_plant(lambda s: 20.0, 20, pitch=6.0)
        for _, _, yaw_err, pitch_err in log[3:]:                  # 4틱 안에 데드존(1.5) + 잡음(1)
            self.assertLessEqual(abs(yaw_err), 2.5)
            self.assertLessEqual(abs(pitch_err), 2.5)
        self.assertGreaterEqual(min(row[2] for row in log), -3.0)  # 오버슈트
        self.assertGreaterEqual(min(row[3] for row in log), -3.0)
        self.assertEqual(reversals(log), 0)
        self.assertEqual(core.stats()['tracks'], 1)

    def test_moving_target_keeps_one_track(self):
        core, log = run_plant(lambda s: 20.0 + 20.0 * s, 30)
        self.assertLessEqual(reversals(log), 1)
        self.assertEqual(core.stats()['tracks'], 1)
        for row in log[10:]:
            self.assertLessEqual(abs(row[2]), 10.0)

    def test_wrong_lag_by_50ms_does_not_reverse(self):
        for lag in (DELAY_MS - 50, DELAY_MS + 50):
            for age in (50, 75):
                with self.subTest(lag=lag, age=age):
                    _, log = run_plant(lambda s: 10.0, 20, lag=lag, age=age, noise=(0.0,), seen=(1,))
                    self.assertEqual(reversals(log), 0)
                    for row in log[3:]:
                        self.assertLess(abs(row[2]), 6.0)

    def test_alternating_targets_do_not_ping_pong(self):
        core, yaw = ThreatCore(Params()), 0.0
        for n in range(30):
            bearing = -12.0 if n % 2 == 0 else 14.0
            yaw += core.step(make(n * 100, (marker(bearing - yaw),), yaw=yaw)).dyaw_deg
        self.assertLessEqual(core.stats()['switches'], 1)
        self.assertEqual(core.stats()['tracks'], 2)


class TrackTest(unittest.TestCase):
    def test_reacquires_the_same_id_after_a_gap(self):
        core = ThreatCore(Params())
        for n in range(10):
            cmd = core.step(make(n * 100, (marker(10.0),)))
        first = cmd.track_id
        for n in range(10, 25):                                   # 1.5초 사라짐: 기억한 자리를 겨눈다
            cmd = core.step(make(n * 100))
            self.assertEqual((cmd.mode, cmd.why, cmd.track_id), ('track', 'memory', first))
        cmd = core.step(make(2500, (marker(10.0),)))
        self.assertEqual(cmd.track_id, first)
        self.assertIn('reacquire', kinds(cmd))

    def test_memory_expires(self):
        core = ThreatCore(Params())
        core.step(make(0, (marker(10.0),)))
        self.assertEqual(core.step(make(2500)).track_id, 1)
        cmd = core.step(make(2600))
        self.assertEqual((cmd.mode, cmd.track_id), ('idle', None))
        self.assertEqual(kinds(cmd), ['drop'])
        self.assertEqual(core.step(make(2700, (marker(10.0),))).track_id, 2)

    def test_box_follows_the_camera_turn(self):
        core = ThreatCore(Params())
        core.step(make(0, (det(0.0, box=box_at(0.0)),)))
        core.step(make(100, (det(-20.0, box=box_at(-20.0)),), yaw=20.0))
        self.assertEqual(core.stats()['tracks'], 1)

    def test_disjoint_boxes_inside_the_gate_are_two_tracks(self):
        core = ThreatCore(Params())
        core.step(make(0, (det(0.0, box=box_at(0.0, 2.0)),)))
        core.step(make(100, (det(6.0, box=box_at(6.0, 2.0)),)))
        self.assertEqual(core.stats()['tracks'], 2)

    def test_switches_from_a_non_hostile_to_a_hostile_without_waiting_for_the_dwell(self):
        core = ThreatCore(Params())
        core.step(make(0, (det(2.0),)))
        cmd = core.step(make(100, (det(2.0), marker(-20.0))))
        self.assertEqual(cmd.track_id, 2)
        self.assertEqual(kinds(cmd), ['switch'])

    def test_two_hostiles_switch_only_after_the_dwell(self):
        core = ThreatCore(Params())
        core.step(make(0, (marker(2.0),)))
        for n in range(1, 7):
            self.assertEqual(core.step(make(n * 100, (marker(-20.0),))).track_id, 1)

    def test_red_reticle_does_not_turn_to_another_target(self):
        core = ThreatCore(Params())
        core.step(make(0, (marker(20.0),)))
        cmd = core.step(make(100, (marker(20.0),), reticle='red', red_streak=2, hold_ok=True))
        self.assertEqual((cmd.dyaw_deg, cmd.trigger), (0.0, 'hold'))

    def test_a_flickering_red_keeps_the_aim_for_a_moment(self):
        core = ThreatCore(Params())
        core.step(make(0, reticle='red', red_streak=1))
        for t in (100, 200):                                           # 빨강이 한두 관측 사라져도 20도 옆으로 돌지 않는다
            self.assertEqual(core.step(make(t, (marker(20.0),))).dyaw_deg, 0.0)
        self.assertGreater(core.step(make(300, (marker(20.0),))).dyaw_deg, 0.0)

    def test_red_drops_a_seek_and_starts_none(self):
        core = ThreatCore(Params())
        core.step(make(0, hit_deg=150.0, hit_behind=True))
        cmd = core.step(make(100, reticle='red', red_streak=2))
        self.assertEqual((cmd.mode, cmd.dyaw_deg), ('idle', 0.0))
        self.assertEqual(core.step(make(600)).dyaw_deg, 0.0)           # 낡은 방향으로 다시 돌지 않는다
        cmd = ThreatCore(Params()).step(make(0, reticle='red', hit_deg=150.0, hit_behind=True))
        self.assertEqual((cmd.mode, kinds(cmd)), ('idle', []))

    def test_one_red_observation_only_pauses_a_seek(self):
        core = ThreatCore(Params())
        core.step(make(0, hit_deg=150.0, hit_behind=True))
        self.assertEqual(core.step(make(100, reticle='red', red_streak=1)).dyaw_deg, 0.0)
        self.assertGreater(core.step(make(500)).dyaw_deg, 100.0)       # 빨강이 지나가면 맞은 쪽으로 마저 돈다

    def test_a_seek_against_the_last_turn_waits_for_the_window(self):
        core = ThreatCore(Params())
        self.assertGreater(core.step(make(0, (marker(20.0),))).dyaw_deg, 5.0)
        first = core.step(make(500, hit_deg=-150.0, hit_behind=True)).dyaw_deg
        self.assertLess(abs(first), 5.0)
        self.assertLess(abs(core.step(make(600)).dyaw_deg), 5.0)
        self.assertLess(core.step(make(1100)).dyaw_deg, -100.0)

    def test_unconfirmed_track_is_ignored_after_a_while(self):
        core = ThreatCore(Params())
        modes = {n * 100: core.step(make(n * 100, (det(0.0),))).mode for n in range(140)}
        self.assertTrue(all(modes[t] == 'track' for t in range(0, 3000, 100)))
        self.assertTrue(all(modes[t] == 'idle' for t in range(3000, 13000, 100)))
        self.assertEqual(modes[13000], 'track')

    def test_hostile_evidence_lifts_the_ignore(self):
        core = ThreatCore(Params())
        for n in range(50):
            core.step(make(n * 100, (det(0.0),)))
        cmd = core.step(make(5000, (marker(0.0),)))
        self.assertEqual((cmd.mode, cmd.track_id), ('track', 1))

    def test_red_reticle_on_the_aimed_track_confirms_it_without_allowing_a_tap(self):
        core = ThreatCore(Params(strafe=True))
        cmds = [core.step(make(n * 100, (det(0.0),), reticle='red', red_streak=2, tap_ok=True)) for n in range(50)]
        self.assertTrue(all((c.mode, c.track_id, c.trigger) == ('track', 1, 'none') for c in cmds))
        self.assertTrue(all(c.strafe is not None for c in cmds[1:]))       # 확인된 적대라 옆걸음 대상이다
        self.assertEqual(core.stats()['drops'], 0)

    def test_red_confirms_only_a_visible_aligned_track_with_a_streak(self):
        for yaw, reticle, streak in ((0.0, 'red', 1), (8.0, 'red', 2), (0.0, None, 2)):
            with self.subTest(yaw=yaw, reticle=reticle, streak=streak):
                core = ThreatCore(Params(strafe=True))
                cmds = [core.step(make(n * 100, (det(yaw),), reticle=reticle, red_streak=streak)) for n in range(31)]
                self.assertEqual(cmds[-1].mode, 'idle')                   # 3초 뒤 무시
                self.assertTrue(all(c.strafe is None for c in cmds))
        core = ThreatCore(Params(strafe=True))                            # 이번 관측에 안 보이는 표적
        core.step(make(0, (det(0.0),)))
        self.assertIsNone(core.step(make(100, reticle='red', red_streak=2)).strafe)


class SeekTest(unittest.TestCase):
    def test_hit_from_behind_turns_once_and_holds(self):
        core, yaw, cmds = ThreatCore(Params()), 0.0, []
        for n in range(35):
            seen = (occluded(-50.0),) if 3 <= n < 15 else ()      # 약속한 동안 다른 찾기는 받지 않는다
            cmd = core.step(make(n * 100, seen, yaw=yaw, hit_deg=150.0, hit_behind=True))
            yaw += cmd.dyaw_deg
            cmds.append(cmd)
        self.assertEqual(seeks(cmds[0]), [{'to': 'hit', 'deg': 150.0}])
        self.assertAlmostEqual(yaw, 150.0)
        self.assertTrue(all(c.mode == 'seek' for c in cmds[:15]))
        self.assertTrue(all(c.dyaw_deg == 0.0 for c in cmds[6:]))
        self.assertEqual(core.stats()['seeks'], 1)

    def test_hit_gates_and_gain(self):
        for kw in ({'hit_deg': 150.0, 'target_recent': True}, {'hit_deg': 60.0}, {}):
            cmd = ThreatCore(Params()).step(make(0, **kw))
            self.assertEqual((cmd.mode, cmd.dyaw_deg), ('idle', 0.0))
        cmd = ThreatCore(Params()).step(make(0, hit_deg=100.0))
        self.assertEqual(seeks(cmd), [{'to': 'hit', 'deg': 50.0}])
        self.assertEqual(cmd.dyaw_deg, 50.0)

    def test_only_a_hostile_target_cuts_a_seek(self):
        core = ThreatCore(Params())
        core.step(make(0, hit_deg=150.0, hit_behind=True))
        self.assertEqual(core.step(make(100, (det(40.0),), yaw=25.0)).mode, 'seek')
        cmd = core.step(make(200, (marker(5.0),), yaw=50.0))
        self.assertEqual((cmd.mode, cmd.track_id), ('track', 2))
        self.assertAlmostEqual(cmd.dyaw_deg, 3.5)

    def test_off_screen_memory_is_sought(self):
        core = ThreatCore(Params())
        core.step(make(0, (marker(10.0),)))
        cmd = core.step(make(100, yaw=-40.0))
        self.assertEqual((cmd.mode, cmd.why, cmd.track_id), ('seek', 'memory', 1))
        self.assertEqual(cmd.dyaw_deg, 50.0)
        self.assertEqual([s['to'] for s in seeks(cmd)], ['memory'])
        self.assertEqual(core.step(make(200, (marker(25.0),), yaw=-15.0)).mode, 'track')

    def test_occluded_marker_only_turns(self):
        core = ThreatCore(Params())
        cmd = core.step(make(0, (occluded(40.0),), tap_ok=True, hold_ok=True))
        self.assertEqual((cmd.mode, cmd.why, cmd.dyaw_deg, cmd.trigger), ('seek', 'occluded', 40.0, 'none'))
        self.assertEqual(seeks(cmd), [{'to': 'occluded', 'deg': 40.0}])
        self.assertEqual(core.stats()['tracks'], 0)


class ArbiterTest(unittest.TestCase):
    def test_one_turn_per_observation(self):
        core = ThreatCore(Params())
        self.assertAlmostEqual(core.step(make(0, (marker(20.0),))).dyaw_deg, 14.0)
        self.assertEqual(core.step(make(100, (marker(20.0),), frame=0, new=False)).dyaw_deg, 0.0)
        self.assertEqual(core.step(make(200, (marker(20.0),), frame=0)).dyaw_deg, 0.0)

    def _after_big_turn(self, *steps):
        core = ThreatCore(Params())
        core.step(make(0, (marker(20.0),)))
        return [core.step(make(t, seen, yaw=yaw)).dyaw_deg for t, seen, yaw in steps]

    def test_small_opposite_error_stays_fine(self):
        turns = self._after_big_turn((100, (marker(-7.0),), 27.0), (200, (marker(-7.0),), 27.0))
        for turn in turns:
            self.assertAlmostEqual(turn, -4.5)

    def test_large_opposite_error_seen_twice_reverses(self):
        first, second = self._after_big_turn((100, (marker(-10.0),), 30.0), (200, (marker(-10.0),), 30.0))
        self.assertAlmostEqual(first, -4.5)
        self.assertAlmostEqual(second, -7.0)

    def test_memory_alone_does_not_confirm_a_reversal(self):
        for turn in self._after_big_turn((100, (), 30.0), (200, (), 30.0)):
            self.assertAlmostEqual(turn, -4.5)

    def test_window_expires(self):
        inside, outside = self._after_big_turn((900, (marker(-7.0),), 27.0), (1100, (marker(-7.0),), 27.0))
        self.assertAlmostEqual(inside, -4.5)
        self.assertAlmostEqual(outside, -4.9)

    def test_pitch_stays_inside_the_limit(self):
        cmd = ThreatCore(Params()).step(make(0, (marker(0.0, 10.0),), pitch=15.0))
        self.assertAlmostEqual(cmd.dpitch_deg, 5.0)

    def test_rest_sends_nothing(self):
        cmd = ThreatCore(Params(strafe=True)).step(make(0, (marker(20.0),), rest=True, tap_ok=True, hit_deg=150.0))
        self.assertEqual((cmd.dyaw_deg, cmd.dpitch_deg, cmd.strafe, cmd.trigger, cmd.mode, cmd.why),
                         (0.0, 0.0, None, 'none', 'idle', 'rest'))
        self.assertEqual(seeks(cmd), [])


class FireTest(unittest.TestCase):
    def one(self, seen=(), **kw):
        return ThreatCore(Params()).step(make(0, seen, **kw))

    def test_detector_weak_and_occluded_never_fire(self):
        candidates = (det(0.0, box=box_at(0.0)), det(20.0), Seen(0.0, 0.0, 'det', True), weak(0.0), occluded(0.0))
        for item in candidates:
            for reticle in (None, 'unknown', 'cyan'):
                with self.subTest(src=item.src, yaw=item.yaw, reticle=reticle):
                    core = ThreatCore(Params())
                    for n in range(40):
                        cmd = core.step(make(n * 100, (item,), tap_ok=True, hold_ok=True, reticle=reticle, red_streak=5))
                        self.assertEqual(cmd.trigger, 'none')

    def test_tap_on_an_aligned_marker(self):
        cmd = self.one((marker(1.0, 0.5),), tap_ok=True)
        self.assertEqual((cmd.trigger, cmd.why, cmd.dyaw_deg, cmd.dpitch_deg), ('tap', 'marker', 0.0, 0.0))
        self.assertEqual(cmd.aim_err, (1.0, 0.5))
        self.assertEqual(self.one((marker(2.5),), tap_ok=True).trigger, 'tap')    # 작은 보정(1.75도)과 같은 틱

    def test_tap_on_a_qualified_chevron_within_two_degrees(self):
        mark = Seen(0.0, 0.0, 'weak', True)
        cmd = self.one((mark,), chevron_ok=True)
        self.assertEqual((cmd.trigger, cmd.why), ('tap', 'chevron'))
        self.assertEqual(self.one((mark,)).trigger, 'none')                                   # 어댑터의 문이 닫힘
        self.assertEqual(self.one((Seen(2.5, 0.0, 'weak', True),), chevron_ok=True).trigger, 'none')   # 2도 밖
        self.assertEqual(self.one((weak(0.0),), chevron_ok=True).trigger, 'none')             # 문을 못 채운 갈매기표
        self.assertEqual(self.one((det(0.0),), chevron_ok=True).trigger, 'none')

    def test_chevron_only_hostility_fades_and_opens_no_seek_or_strafe(self):
        core = ThreatCore(Params(strafe=True))
        cmd = core.step(make(0, (Seen(10.0, 0.0, 'weak', True),)))
        self.assertEqual((cmd.mode, cmd.strafe), ('track', None))
        cmd = core.step(make(100, yaw=90.0))                          # 화면 밖: 찾아 돌지 않는다
        self.assertEqual((cmd.mode, cmd.dyaw_deg, seeks(cmd)), ('idle', 0.0, []))
        core = ThreatCore(Params())
        core.step(make(0, (Seen(0.0, 0.0, 'weak', True),)))
        modes = [core.step(make(n * 100, (weak(0.0),))).mode for n in range(1, 60)]
        self.assertEqual(modes[-1], 'idle')                            # 문을 못 채우면 적대가 풀리고 unconfirmed 한도가 다시 선다

    def test_tap_gates(self):
        self.assertEqual(self.one((marker(4.0),), tap_ok=True).trigger, 'none')   # 정렬 안이어도 회전 2.8도
        self.assertEqual(self.one((marker(8.0),), tap_ok=True).trigger, 'none')
        self.assertEqual(self.one((marker(0.0),), tap_ok=True, reticle='cyan').trigger, 'none')
        self.assertEqual(self.one((marker(0.0),), tap_ok=False).trigger, 'none')
        cmd = self.one((marker(0.0, 6.0),), pitch=20.0, tap_ok=True)              # 세로 상한이라 안 돌지만 정렬 밖
        self.assertEqual((cmd.dpitch_deg, cmd.trigger), (0.0, 'none'))

    def test_tap_needs_the_marker_in_this_observation(self):
        core = ThreatCore(Params())
        core.step(make(0, (marker(0.0),)))
        self.assertEqual(core.step(make(100, (det(0.0),), tap_ok=True)).trigger, 'none')
        self.assertEqual(core.step(make(200, (marker(0.0),), tap_ok=True)).trigger, 'tap')
        self.assertEqual(core.step(make(300, (marker(0.0),), frame=200, new=False, tap_ok=True)).trigger, 'none')

    def test_hold_on_red(self):
        cmd = self.one(hold_ok=True, reticle='red', red_streak=2)
        self.assertEqual((cmd.trigger, cmd.why), ('hold', 'red'))
        self.assertEqual(self.one(hold_ok=True, reticle='red', red_streak=1).trigger, 'none')
        self.assertEqual(self.one(hold_ok=False, reticle='red', red_streak=2).trigger, 'none')
        self.assertEqual(self.one(hold_ok=True, reticle=None, red_streak=2).trigger, 'none')
        self.assertEqual(self.one((marker(0.0),), hold_ok=True, tap_ok=True, reticle='red', red_streak=2).trigger, 'hold')
        self.assertEqual(self.one((marker(20.0),), hold_ok=True, reticle='red', red_streak=2).trigger, 'hold')   # 조준선 빨강이면 다른 표적으로 돌지 않고 누른다

    def test_release_when_the_aim_turns_away_after_the_red_is_gone(self):
        core = ThreatCore(Params())
        core.step(make(0, hold_ok=True, reticle='red', red_streak=2))
        cmd = core.step(make(300, (marker(20.0),)))
        self.assertGreater(cmd.dyaw_deg, 2.0)
        self.assertEqual(cmd.trigger, 'release')

    def test_release_after_a_hold(self):
        for second in ({'reticle': 'cyan'}, {'rest': True}):
            with self.subTest(second=sorted(second)):
                core = ThreatCore(Params())
                core.step(make(0, hold_ok=True, reticle='red', red_streak=2))
                self.assertEqual(core.step(make(100, **second)).trigger, 'release')
                self.assertEqual(core.step(make(200, **second)).trigger, 'none')
        core = ThreatCore(Params())
        core.step(make(0, hold_ok=True, reticle='red', red_streak=2))
        self.assertEqual(core.step(make(600, reticle='cyan')).trigger, 'none')    # 이미 놓였을 시간


class StrafeTest(unittest.TestCase):
    def test_holds_one_side_then_changes(self):
        core = ThreatCore(Params(strafe=True))
        sides = [core.step(make(n * 100, (marker(0.0),))).strafe for n in range(33)]
        self.assertEqual(sides, ['left'] * 16 + ['right'] * 16 + ['left'])

    def test_needs_the_clause_and_a_recent_hostile(self):
        self.assertIsNone(ThreatCore(Params()).step(make(0, (marker(0.0),))).strafe)
        self.assertIsNone(ThreatCore(Params(strafe=True)).step(make(0, (det(0.0),))).strafe)
        core = ThreatCore(Params(strafe=True))
        core.step(make(0, (marker(0.0),)))
        for n in range(1, 11):
            self.assertEqual(core.step(make(n * 100)).strafe, 'left')
        self.assertIsNone(core.step(make(1100)).strafe)
        self.assertEqual(core.step(make(1500, (marker(0.0),))).strafe, 'left')    # 곧 다시 걸으면 같은 쪽

    def test_blocked_flips_once(self):
        core = ThreatCore(Params(strafe=True))
        core.step(make(0, (marker(0.0),)))
        sides = [core.step(make(n * 100, (marker(0.0),), blocked=True)).strafe for n in range(1, 10)]
        self.assertEqual(sides, ['left'] * 2 + ['right'] * 7)

    def test_depth_picks_the_open_side(self):
        core = ThreatCore(Params(strafe=True))
        self.assertEqual(core.step(make(0, (marker(0.0),), side_open=(0.2, 0.7))).strafe, 'right')
        core = ThreatCore(Params(strafe=True))
        self.assertEqual(core.step(make(0, (marker(0.0),), side_open=(0.5, 0.6))).strafe, 'left')
        sides = [core.step(make(n * 100, (marker(0.0),), side_open=(0.2, 0.7))).strafe for n in range(1, 12)]
        self.assertEqual(sides, ['left'] * 10 + ['right'])


class CardClauseTest(unittest.TestCase):
    def test_valid_clause(self):
        self.assertEqual(check(SPEC), [])
        self.assertEqual(check(dict(SPEC, enabled=True)), [])
        self.assertEqual(check({'policy': 'fight'}), [])

    def test_enabled_must_be_bool(self):
        for bad in ('true', 1, 0, None):
            with self.subTest(bad=bad):
                problems = check(dict(SPEC, enabled=bad))
                self.assertEqual(len(problems), 1)
                self.assertIn('enabled', problems[0])

    def test_policy(self):
        for spec in (dict(SPEC, policy='evade'), dict(SPEC, policy='flee'), {'enabled': False}):
            problems = check(spec)
            self.assertEqual(len(problems), 1)
            self.assertIn('policy', problems[0])
        self.assertIn('범위 밖', check(dict(SPEC, policy='evade'))[0])
        for bad in (None, [], 'fight'):
            self.assertEqual(len(check(bad)), 1)

    def test_ranges(self):
        bad = (('aim', 'deadzone_deg', 0.1), ('aim', 'deadzone_deg', True), ('aim', 'gain', 1.5),
               ('aim', 'max_step_deg', 61), ('aim', 'lag_ms', -1), ('reverse', 'window_ms', 100),
               ('reverse', 'min_deg', 21), ('reverse', 'confirm_deg', 1), ('reverse', 'confirm_obs', 5),
               ('reverse', 'confirm_obs', 1.5), ('track', 'memory_ms', 7000), ('track', 'gate_deg', 1),
               ('track', 'iou', 1.1), ('track', 'dwell_ms', -1), ('track', 'switch_deg', 46),
               ('track', 'unconfirmed_ms', 400), ('track', 'ignore_ms', 60001), ('track', 'max_age_ms', 40),
               ('strafe', 'min_ms', 200), ('strafe', 'max_ms', 9000), ('strafe', 'lease_ms', 600),
               ('strafe', 'lease_ms', float('nan')), ('aim', 'gain', '0.7'))
        for section, name, value in bad:
            with self.subTest(section=section, name=name, value=value):
                problems = check(dict(SPEC, **{section: dict(SPEC[section], **{name: value})}))
                self.assertEqual(len(problems), 1)
                self.assertIn(f'{section}.{name}', problems[0])

    def test_strafe_order_and_sections(self):
        self.assertEqual(len(check(dict(SPEC, strafe={'min_ms': 1500, 'max_ms': 1200}))), 1)
        self.assertEqual(len(check(dict(SPEC, strafe={'min_ms': 2000}))), 1)
        self.assertEqual(len(check(dict(SPEC, aim=3))), 1)

    def test_params_from_the_clause(self):
        params = Params.from_spec({'aim': {'gain': 0.5, 'deadzone_deg': 99}, 'reverse': {'confirm_obs': 3}}, hfov_deg=90.0)
        self.assertEqual((params.gain, params.deadzone_deg, params.confirm_obs, params.hfov_deg, params.strafe),
                         (0.5, 1.5, 3, 90.0, False))
        params = Params.from_spec({'strafe': {}})
        self.assertEqual((params.strafe, params.strafe_min_ms, params.strafe_max_ms), (True, 1100.0, 1600.0))
        self.assertEqual(Params.from_spec({'strafe': {'min_ms': 2000}}).strafe_max_ms, 2000.0)
        self.assertEqual(Params.from_spec(SPEC).lag_ms, 60.0)


class ImportTest(unittest.TestCase):
    def test_core_imports_only_the_standard_library(self):
        tree = ast.parse(Path(threat.__file__).read_text(encoding='utf-8'))
        names = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
        names |= {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
        self.assertLessEqual(names, {'__future__', 'dataclasses', 'math', 'numbers', 'typing'})


if __name__ == '__main__':
    unittest.main()
