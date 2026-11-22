"""자세 추정 시험. 입력만으로 위치·방향을 추정하는 Odometry(agent.world.odometry)."""
import math
import unittest

from agent.tests.simgame import sim_card
from agent.world.gamecard import GameCard
from agent.world.odometry import STILL_MOTION, Odometry

S = 1_000_000_000
MS = 1_000_000
WASD = {'w': (0, 1), 's': (0, -1), 'a': (-1, 0), 'd': (1, 0)}


def odo(**kw):
    args = dict(keys=WASD, walk_mps=4.0, units_per_degree=10.0)
    args.update(kw)
    return Odometry(**args)


def hold(key='w', **kw):
    return {'kind': 'hold', 'key': key, 'ms': 500, **kw}


def angle_diff(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


class WalkTest(unittest.TestCase):
    def test_hold_forward_one_second(self):
        o = odo()
        o.on_intent(0, hold())
        o.on_frame(S, False)
        p = o.pose()
        self.assertAlmostEqual(p.z, 4.0)
        self.assertAlmostEqual(p.x, 0.0)
        self.assertEqual(p.t_ns, S)
        self.assertEqual(p.fix_ns, 0)

    def test_nothing_moves_before_a_frame(self):
        o = odo()
        o.on_intent(0, hold())
        p = o.pose()
        self.assertEqual((p.x, p.z, p.t_ns), (0.0, 0.0, 0))

    def test_turn_then_walk(self):
        o = odo()
        o.on_intent(0, {'kind': 'move', 'dx': 900, 'dy': 0})
        self.assertAlmostEqual(o.pose().yaw, 90.0)          # 프레임 전에도 반영
        o.on_intent(0, hold())
        o.on_frame(S, False)
        p = o.pose()
        self.assertAlmostEqual(p.x, 4.0)
        self.assertAlmostEqual(p.z, 0.0)
        self.assertAlmostEqual(p.yaw, 90.0)

    def test_diagonal_is_normalized(self):
        o = odo()
        o.on_intent(0, hold('w'))
        o.on_intent(0, hold('d'))
        o.on_frame(S, False)
        p = o.pose()
        self.assertAlmostEqual(math.hypot(p.x, p.z), 4.0)
        self.assertAlmostEqual(p.x, p.z)
        self.assertAlmostEqual(p.move_yaw, 45.0)

    def test_opposite_keys_cancel(self):
        o = odo()
        o.on_intent(0, hold('w'))
        o.on_intent(0, hold('s'))
        o.on_frame(S, False)
        p = o.pose()
        self.assertEqual((p.x, p.z, p.move_yaw), (0.0, 0.0, None))

    def test_start_ns_is_the_first_interval_start(self):
        o = odo(start_ns=5 * S)
        self.assertEqual(o.pose().t_ns, 5 * S)
        o.on_intent(5 * S, hold())
        o.on_frame(6 * S, False)
        self.assertAlmostEqual(o.pose().z, 4.0)


class StillTest(unittest.TestCase):
    def test_still_interval_drops_movement_but_keeps_rotation(self):
        o = odo()
        o.on_intent(0, hold())
        o.on_intent(S // 2, {'kind': 'move', 'dx': 900})
        o.on_frame(S, True)
        p = o.pose()
        self.assertEqual((p.x, p.z), (0.0, 0.0))
        self.assertAlmostEqual(p.yaw, 90.0)
        self.assertIsNone(p.move_yaw)
        o.on_frame(2 * S, False)                            # 남은 회전이 이어진다
        p = o.pose()
        self.assertAlmostEqual(p.x, 4.0)
        self.assertAlmostEqual(p.z, 0.0)

    def test_still_threshold_constant(self):
        self.assertEqual(STILL_MOTION, 0.002)      # 실측으로 정한 값(odometry.py의 설명)


class SegmentTest(unittest.TestCase):
    def test_rotation_in_the_middle_cuts_the_interval(self):
        o = odo()
        o.on_intent(0, hold())
        o.on_intent(S // 2, {'kind': 'move', 'dx': 900})
        o.on_frame(S, False)
        p = o.pose()
        self.assertAlmostEqual(p.z, 2.0)
        self.assertAlmostEqual(p.x, 2.0)

    def test_tap_ends_inside_the_interval(self):
        o = odo()
        o.on_intent(0, {'kind': 'tap', 'key': 'w', 'ms': 200})
        o.on_frame(S, False)
        self.assertAlmostEqual(o.pose().z, 0.8)

    def test_tap_without_ms_is_80(self):
        o = odo()
        o.on_intent(0, {'kind': 'tap', 'key': 'w'})
        o.on_frame(S, False)
        self.assertAlmostEqual(o.pose().z, 0.32)

    def test_tap_over_a_hold_does_not_stop_the_hold(self):
        o = odo()
        o.on_intent(0, hold())
        o.on_intent(100 * MS, {'kind': 'tap', 'key': 'w', 'ms': 100})
        o.on_frame(S, False)
        self.assertAlmostEqual(o.pose().z, 4.0)

    def test_release_stops(self):
        o = odo()
        o.on_intent(0, hold())
        o.on_intent(S // 2, {'kind': 'release', 'key': 'w'})
        o.on_frame(S, False)
        self.assertAlmostEqual(o.pose().z, 2.0)
        o.on_frame(2 * S, False)
        self.assertAlmostEqual(o.pose().z, 2.0)

    def test_release_all_stops(self):
        o = odo()
        o.on_intent(0, hold('w'))
        o.on_intent(0, hold('d'))
        o.on_intent(S // 2, {'kind': 'release_all'})
        o.on_frame(S, False)
        p = o.pose()
        self.assertAlmostEqual(math.hypot(p.x, p.z), 2.0)
        o.on_frame(2 * S, False)
        p2 = o.pose()
        self.assertAlmostEqual(p2.x, p.x)
        self.assertAlmostEqual(p2.z, p.z)

    def test_release_cuts_a_running_tap(self):
        o = odo()
        o.on_intent(0, {'kind': 'tap', 'key': 'w', 'ms': 500})
        o.on_intent(100 * MS, {'kind': 'release', 'key': 'w'})
        o.on_frame(S, False)
        self.assertAlmostEqual(o.pose().z, 0.4)


class ReplayTest(unittest.TestCase):
    def assertPoseEqual(self, a, b):
        self.assertAlmostEqual(a.x, b.x)
        self.assertAlmostEqual(a.z, b.z)
        self.assertAlmostEqual(a.yaw, b.yaw)

    def test_repeated_holds_equal_a_single_hold(self):
        once = odo()
        once.on_intent(0, hold())
        once.on_intent(S, {'kind': 'release', 'key': 'w'})
        once.on_frame(S, False)

        again = odo()
        for i in range(10):
            again.on_intent(i * 100 * MS, hold())
            again.on_frame(i * 100 * MS + 50 * MS, False)
        again.on_intent(S, {'kind': 'release', 'key': 'w'})
        again.on_frame(S, False)

        self.assertPoseEqual(once.pose(), again.pose())
        self.assertAlmostEqual(once.pose().z, 4.0)

    def test_many_frames_equal_one_frame(self):
        one = odo()
        many = odo()
        for o in (one, many):
            o.on_intent(0, hold('w'))
            o.on_intent(0, hold('d'))
        one.on_frame(S, False)
        for i in range(1, 11):
            many.on_frame(i * 100 * MS, False)
        self.assertPoseEqual(one.pose(), many.pose())

    def test_turn_mid_interval_is_independent_of_frame_cuts(self):
        one = odo()
        many = odo()
        for o in (one, many):
            o.on_intent(0, hold())
            o.on_intent(450 * MS, {'kind': 'move', 'dx': 450})
        one.on_frame(S, False)
        for i in range(1, 11):
            many.on_frame(i * 100 * MS, False)
        self.assertPoseEqual(one.pose(), many.pose())


class ActiveTest(unittest.TestCase):
    def test_input_while_inactive_is_ignored(self):
        o = odo()
        o.set_active(False, 0)
        o.on_intent(1 * MS, hold())
        o.on_intent(2 * MS, {'kind': 'move', 'dx': 900})
        self.assertEqual(o.pose().yaw, 0.0)
        o.on_frame(S, False)
        self.assertEqual((o.pose().x, o.pose().z, o.pose().t_ns), (0.0, 0.0, S))
        o.set_active(True, 2 * S)
        o.on_frame(3 * S, False)                            # 눌린 키 없음
        self.assertEqual((o.pose().x, o.pose().z), (0.0, 0.0))
        o.on_intent(3 * S, hold())
        o.on_frame(4 * S, False)
        p = o.pose()
        self.assertAlmostEqual(p.z, 4.0)
        self.assertAlmostEqual(p.x, 0.0)
        self.assertEqual(p.yaw, 0.0)

    def test_closed_interval_follows_the_next_frames_still(self):
        for still, expect in ((False, 4.0), (True, 0.0)):
            o = odo()
            o.on_intent(0, hold())
            o.set_active(False, S)
            self.assertEqual(o.pose().z, 0.0)               # 프레임 전에는 더하지 않는다
            o.on_frame(S + 500 * MS, still)
            self.assertAlmostEqual(o.pose().z, expect)

    def test_keys_are_released_when_turned_off(self):
        o = odo()
        o.on_intent(0, hold())
        o.set_active(False, S // 2)
        o.on_frame(S, False)
        o.set_active(True, 2 * S)
        o.on_frame(3 * S, False)
        self.assertAlmostEqual(o.pose().z, 2.0)             # 꺼지기 전 0.5초만

    def test_same_value_is_a_no_op(self):
        o = odo()
        o.on_intent(0, hold())
        o.set_active(True, S // 2)                          # 이미 켜져 있다
        o.on_frame(S, False)
        self.assertAlmostEqual(o.pose().z, 4.0)
        o.set_active(False, S)
        o.set_active(False, 5 * S)                          # 두 번째는 구간을 늘리지 않는다
        o.on_frame(6 * S, False)
        self.assertAlmostEqual(o.pose().z, 4.0)


class RobustnessTest(unittest.TestCase):
    def test_past_times_do_not_raise_or_move_back(self):
        o = odo()
        o.on_intent(0, hold())
        o.on_frame(S, False)
        o.on_intent(S // 2, {'kind': 'release', 'key': 'w'})  # 과거 시각 -> S로 당긴다
        o.on_frame(S // 4, False)
        p = o.pose()
        self.assertAlmostEqual(p.z, 4.0)
        self.assertEqual(p.t_ns, S)
        o.on_frame(2 * S, False)
        self.assertAlmostEqual(o.pose().z, 4.0)

    def test_intent_before_start_is_pulled_to_start(self):
        o = odo(start_ns=2 * S)
        o.on_intent(0, hold())
        o.on_frame(3 * S, False)
        self.assertAlmostEqual(o.pose().z, 4.0)

    def test_dy_is_ignored(self):
        o = odo()
        o.on_intent(0, {'kind': 'move', 'dx': 0, 'dy': 500})
        self.assertEqual(o.pose().yaw, 0.0)
        o.on_intent(0, {'kind': 'move', 'dx': 100, 'dy': 500})
        self.assertAlmostEqual(o.pose().yaw, 10.0)

    def test_unknown_or_odd_data_is_ignored(self):
        o = odo()
        junk = [None, 5, 'hold', [], {}, {'kind': None},
                {'kind': 'point', 'x': 0.5, 'y': 0.5},
                {'kind': 'jump'},
                {'kind': 'hold', 'key': 'q'}, {'kind': 'hold', 'key': None},
                {'kind': 'hold', 'key': ['w']}, {'kind': 'hold'},
                {'kind': 'tap', 'key': 'q', 'ms': 100},
                {'kind': 'tap', 'key': 'w', 'ms': 'x'}, {'kind': 'tap', 'key': 'w', 'ms': -5},
                {'kind': 'release', 'key': 'q'}, {'kind': 'release'},
                {'kind': 'move'}, {'kind': 'move', 'dx': 'abc'}, {'kind': 'move', 'dx': None},
                {'kind': 'move', 'dx': float('nan')}, {'kind': 'move', 'dx': True},
                {'kind': ['hold'], 'key': 'w'}]
        for d in junk:
            o.on_intent(0, d)
        o.on_frame(S, False)
        p = o.pose()
        self.assertEqual((p.x, p.z, p.yaw, p.move_yaw), (0.0, 0.0, 0.0, None))

    def test_move_yaw(self):
        o = odo()
        self.assertIsNone(o.pose().move_yaw)
        o.on_frame(S, False)
        self.assertIsNone(o.pose().move_yaw)
        o.on_intent(S, hold('s'))
        o.on_frame(2 * S, False)
        self.assertAlmostEqual(o.pose().move_yaw, 180.0)
        self.assertAlmostEqual(o.pose().z, -4.0)
        o.on_intent(2 * S, {'kind': 'move', 'dx': 900})
        o.on_frame(3 * S, False)
        self.assertAlmostEqual(o.pose().move_yaw, 270.0)
        o.on_intent(3 * S, {'kind': 'release_all'})
        o.on_frame(4 * S, False)                            # 서 있어도 마지막 방향은 남는다
        self.assertAlmostEqual(o.pose().move_yaw, 270.0)

    def test_move_yaw_follows_the_walking_direction(self):
        o = odo()
        o.on_intent(0, {'kind': 'move', 'dx': 300})         # +30도
        o.on_intent(0, hold('s'))
        o.on_frame(S, False)
        self.assertLess(angle_diff(o.pose().move_yaw, 30.0 + 180.0), 1e-6)


class FromCardTest(unittest.TestCase):
    def card(self, walk=4.0, upd=10):
        d = sim_card()
        if walk is not None:
            d['map'] = {'pose_source': 'odometry', 'walk_mps': walk}
        d['controls']['look'] = {'units_per_degree': upd}
        return d

    def test_builds_from_a_card(self):
        o = Odometry.from_card(GameCard.from_dict(self.card()), start_ns=S)
        o.on_intent(S, {'kind': 'move', 'dx': 900})
        o.on_intent(S, hold('w'))
        o.on_intent(S, hold('a'))                           # 왼쪽(-1, 0)
        o.on_frame(2 * S, False)
        p = o.pose()
        self.assertAlmostEqual(math.hypot(p.x, p.z), 4.0)
        self.assertAlmostEqual(p.yaw, 90.0)
        self.assertAlmostEqual(p.move_yaw, 45.0)            # yaw 90에서 앞은 +x, 왼쪽은 +z

    def test_missing_walk_mps(self):
        with self.assertRaisesRegex(ValueError, 'walk_mps'):
            Odometry.from_card(GameCard.from_dict(self.card(walk=None)))
        for bad in (0, -1, 'fast'):
            with self.assertRaisesRegex(ValueError, 'walk_mps'):
                Odometry.from_card(GameCard.from_dict(self.card(walk=bad)))

    def test_missing_units_per_degree(self):
        d = self.card()
        d['controls']['look'] = {'units_per_degree': None}
        with self.assertRaisesRegex(ValueError, 'units_per_degree'):
            Odometry.from_card(GameCard.from_dict(d))
        d['controls']['look'] = None
        with self.assertRaisesRegex(ValueError, 'units_per_degree'):
            Odometry.from_card(GameCard.from_dict(d))

    def test_missing_forward(self):
        d = self.card()
        d['controls']['forward'] = None
        with self.assertRaisesRegex(ValueError, 'forward'):
            Odometry.from_card(GameCard.from_dict(d))

    def test_missing_other_moves_are_skipped(self):
        d = self.card()
        d['controls']['back'] = None
        o = Odometry.from_card(GameCard.from_dict(d))
        o.on_intent(0, hold('s'))                           # back 키가 없으니 무시
        o.on_frame(S, False)
        self.assertEqual(o.pose().z, 0.0)


class ConstructorTest(unittest.TestCase):
    def test_bad_arguments(self):
        for bad in (0, -1.0, float('nan'), None, 'a', True):
            with self.assertRaises(ValueError):
                odo(walk_mps=bad)
            with self.assertRaises(ValueError):
                odo(units_per_degree=bad)

    def test_unknown_key_names_are_ignored(self):
        o = Odometry({'w': (0, 1)}, 4.0, 10.0)
        o.on_intent(0, hold('d'))
        o.on_frame(S, False)
        self.assertEqual((o.pose().x, o.pose().z), (0.0, 0.0))


if __name__ == '__main__':
    unittest.main()
