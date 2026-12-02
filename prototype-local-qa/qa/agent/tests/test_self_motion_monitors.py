"""self_motion 우선 시험(12-11 K2): 막힘·부딪힘·진행 감시기는 self_motion이 있으면 motion보다 먼저 쓴다.
없으면 예전 그대로다. MapMonitor는 건드리지 않았다(지도는 아레나 전용이라 motion을 그대로 읽는다)."""
import unittest

from agent.contracts import Belief, Observation
from agent.runtime.monitors import BumpMonitor, ProgressMonitor, StuckMonitor, _motion, _motion_signal
from agent.tests.simgame import sim_card
from agent.world.gamecard import GameCard

MS = 1_000_000


class Tracker:
    """TrackingActuator 가운데 감시기가 쓰는 부분만."""

    def __init__(self) -> None:
        self.last_look_ns = -10**18
        self.moving = True

    def active_recently(self, keys, now_ns, grace_ms=600):
        return self.moving


def snap(signals, state_class='gameplay', mode='progress'):
    return {'belief': Belief(state='s', state_class=state_class, since_ns=0, version=1, confidence=1.0),
            'obs': Observation(0, 0, 's', 1.0, dict(signals)), 'mode': mode}


def card():
    return GameCard.from_dict(sim_card())


class MotionSignalTest(unittest.TestCase):
    def obs(self, **signals):
        return Observation(0, 0, 's', 1.0, signals)

    def test_self_motion_wins_when_present(self):
        self.assertEqual(_motion_signal(self.obs(motion=0.5, self_motion=0.0)), ('self_motion', 0.0))
        self.assertEqual(_motion(self.obs(motion=0.5, self_motion=0.02)), 0.02)

    def test_motion_when_self_motion_is_absent_or_not_a_number(self):
        self.assertEqual(_motion_signal(self.obs(motion=0.5)), ('motion', 0.5))
        self.assertEqual(_motion_signal(self.obs(motion=0.5, self_motion=None)), ('motion', 0.5))
        self.assertEqual(_motion_signal(self.obs(motion=0.5, self_motion='x')), ('motion', 0.5))

    def test_self_motion_alone_is_enough(self):
        self.assertEqual(_motion_signal(self.obs(self_motion=0.3)), ('self_motion', 0.3))

    def test_nothing_numeric_is_none(self):
        self.assertEqual(_motion_signal(self.obs()), (None, None))
        self.assertEqual(_motion_signal(self.obs(motion='fast')), (None, None))
        self.assertEqual(_motion_signal(None), (None, None))
        self.assertIsNone(_motion(None))

    def test_value_is_a_float(self):
        self.assertIs(type(_motion(self.obs(self_motion=1))), float)


class BumpSelfMotionTest(unittest.TestCase):
    def setUp(self):
        self.mon = BumpMonitor(card())
        self.tr = Tracker()

    def run_ms(self, signals, n=9):
        return [self.mon.update(snap(signals), self.tr, i * 100 * MS) for i in range(n)]

    def test_city_traffic_does_not_hide_a_wall(self):
        # 화면 전체는 차량으로 계속 변하지만(motion 큼) 자기 움직임은 없다
        self.assertEqual(self.run_ms({'motion': 0.2, 'self_motion': 0.0}), [False] * 7 + [True, True])

    def test_without_self_motion_big_motion_is_not_blocked(self):
        self.assertEqual(self.run_ms({'motion': 0.2}), [False] * 9)

    def test_hud_noise_free_motion_clears_it(self):
        self.run_ms({'motion': 0.0, 'self_motion': 0.0})
        self.assertFalse(self.mon.update(snap({'motion': 0.0, 'self_motion': 0.05}), self.tr, 900 * MS))

    def test_old_behaviour_without_self_motion(self):
        self.assertEqual(self.run_ms({'motion': 0.0}), [False] * 7 + [True, True])


class StuckSelfMotionTest(unittest.TestCase):
    def setUp(self):
        self.mon = StuckMonitor(card())
        self.tr = Tracker()

    def run_to(self, signals, until_ms, start_ms=0, step=100):
        out = False
        for t in range(start_ms, until_ms + 1, step):
            out = self.mon.update(snap(signals), self.tr, t * MS)
        return out

    def test_stuck_is_declared_on_self_motion_even_if_the_screen_keeps_changing(self):
        self.assertFalse(self.run_to({'motion': 0.2, 'self_motion': 0.0}, 2900))
        self.assertTrue(self.run_to({'motion': 0.2, 'self_motion': 0.0}, 3200, start_ms=3000))

    def test_big_screen_change_alone_still_means_moving_without_self_motion(self):
        self.assertFalse(self.run_to({'motion': 0.2}, 5000))

    def test_recovers_on_self_motion_above_ok(self):
        self.run_to({'self_motion': 0.0}, 3200)
        self.assertTrue(self.mon.stuck)
        self.assertTrue(self.run_to({'motion': 0.5, 'self_motion': 0.02}, 3500, start_ms=3300))   # motion_ok 0.03 미만
        self.assertFalse(self.run_to({'motion': 0.0, 'self_motion': 0.05}, 3700, start_ms=3600))

    def test_old_behaviour_without_self_motion(self):
        self.assertTrue(self.run_to({'motion': 0.0}, 3200))


class ProgressSelfMotionTest(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.mon = ProgressMonitor(card(), lambda *a: self.events.append(a))
        self.tr = Tracker()

    def update(self, signals, t_ms=2000):
        self.mon.update(snap(signals), self.tr, t_ms * MS)

    def test_progress_names_self_motion_when_used(self):
        self.update({'motion': 0.0, 'self_motion': 0.1})
        self.assertEqual(self.events, [('runtime', 'progress', {'signal': 'self_motion', 'value': 0.1})])

    def test_progress_names_motion_without_self_motion(self):
        self.update({'motion': 0.1})
        self.assertEqual(self.events, [('runtime', 'progress', {'signal': 'motion', 'value': 0.1})])

    def test_screen_change_without_self_motion_is_not_progress(self):
        self.update({'motion': 0.5, 'self_motion': 0.0})
        self.assertEqual(self.events, [])

    def test_route_remaining_still_takes_precedence(self):
        self.update({'route_remaining': 0.9, 'self_motion': 0.5})
        self.update({'route_remaining': 0.8, 'self_motion': 0.5}, t_ms=4000)
        self.assertEqual([e[2]['signal'] for e in self.events], ['route_remaining'])


def roi_card(**limits):
    data = sim_card()
    data['perception'] = {'motion_roi': {'exclude': [[0.0, 0.8, 0.2, 1.0]], **limits}}
    return GameCard.from_dict(data)


class CardLimitsTest(unittest.TestCase):
    """카드 perception.motion_roi.low·ok는 self_motion을 쓸 때만 문턱이 된다. motion을 쓸 때는 생성자 값 그대로."""

    def setUp(self):
        self.tr = Tracker()

    def test_bump_uses_card_low_for_self_motion_only(self):
        mon = BumpMonitor(roi_card(low=0.002, ok=0.004))
        # self_motion 0.005는 기본 low(0.01) 아래지만 카드 low(0.002) 위라 막힘이 아니다
        self.assertEqual([mon.update(snap({'motion': 0.0, 'self_motion': 0.005}), self.tr, i * 100 * MS)
                          for i in range(9)], [False] * 9)
        # self_motion이 없는 관측(motion)은 기본 low 0.01로 본다
        mon = BumpMonitor(roi_card(low=0.002, ok=0.004))
        self.assertTrue([mon.update(snap({'motion': 0.005}), self.tr, i * 100 * MS) for i in range(9)][-1])

    def test_stuck_uses_card_low_and_ok(self):
        mon = StuckMonitor(roi_card(low=0.002, ok=0.004))
        for t in range(0, 3201, 100):
            mon.update(snap({'self_motion': 0.001}), self.tr, t * MS)
        self.assertTrue(mon.stuck)
        mon.update(snap({'self_motion': 0.005}), self.tr, 3300 * MS)   # 카드 ok 0.004 초과(기본 0.03보다 작다)
        self.assertFalse(mon.stuck)

    def test_stuck_with_motion_keeps_constructor_limits(self):
        mon = StuckMonitor(roi_card(low=0.002, ok=0.004))
        for t in range(0, 3201, 100):
            mon.update(snap({'motion': 0.005}), self.tr, t * MS)       # 기본 low 0.01 아래 → 막힘
        self.assertTrue(mon.stuck)

    def test_progress_uses_card_ok_for_self_motion(self):
        events = []
        mon = ProgressMonitor(roi_card(low=0.002, ok=0.004), lambda *a: events.append(a))
        mon.update(snap({'motion': 0.0, 'self_motion': 0.01}), self.tr, 2000 * MS)
        self.assertEqual([e[2]['signal'] for e in events], ['self_motion'])

    def test_progress_with_motion_ignores_card_ok(self):
        events = []
        mon = ProgressMonitor(roi_card(low=0.002, ok=0.004), lambda *a: events.append(a))
        mon.update(snap({'motion': 0.01}), self.tr, 2000 * MS)     # 카드 ok는 넘지만 기본 0.03은 못 넘는다
        self.assertEqual(events, [])

    def test_card_without_roi_keeps_defaults(self):
        for mon in (StuckMonitor(card()), BumpMonitor(card()), ProgressMonitor(card(), lambda *a: None)):
            with self.subTest(mon=type(mon).__name__):
                self.assertIsNone(mon._self)
        defaults = StuckMonitor(roi_card())
        self.assertEqual(defaults._self, (0.01, 0.03))


if __name__ == '__main__':
    unittest.main()
