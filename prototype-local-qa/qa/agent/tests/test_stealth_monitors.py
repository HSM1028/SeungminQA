"""은신(bb.stealth.active) 중 막힘·부딪힘 감시. 웅크린 걸음은 느려 화면 변화(self_motion)가 low 아래로 떨어진다
(37차 20261205-160311 부두에서 앞으로 걷는 관측의 81%). 전투 밖 은신 중에는 화면 변화로 stuck을 세우지 않고(StuckMonitor의
place 뒷받침, 카드 perception.place_stuck만 남는다) blocked는 낮은 문턱 STEALTH_LOW로만 세운다(벽에 붙으면 0.0008~0.0015).
은신이 아니면 예전 그대로다."""
import unittest

from agent.contracts import Belief, Observation
from agent.runtime.monitors import STEALTH_LOW, BumpMonitor, StuckMonitor, _stealth
from agent.tests.simgame import sim_card
from agent.world.gamecard import GameCard

MS = 1_000_000
P0 = '0f0e0f0e0e0e0e0e'
P_FAR = 'f0f1f0f1f1f1f1f1'
ON = {'active': True, 'episode': 1, 'life': 1, 'ready': True, 'objective': 'Enter the mall.', 'life_since_ns': 0}
OFF = dict(ON, active=False)


class Tracker:
    def __init__(self) -> None:
        self.last_look_ns = -10**18
        self.moving = True

    def active_recently(self, keys, now_ns, grace_ms=600):
        return self.moving


def snap(stealth=None, motion=0.0, place=None, combat=None, combat_since_ns=None):
    signals = {'motion': 0.3, 'self_motion': motion}
    if combat is not None:
        signals['combat'] = combat
    if place is not None:
        signals['place'] = place
    out = {'belief': Belief(state='s', state_class='gameplay', since_ns=0, version=1, confidence=1.0),
           'obs': Observation(0, 0, 's', 1.0, signals), 'mode': 'progress'}
    if stealth is not None:
        out['stealth'] = stealth
    if combat_since_ns is not None:
        out['combat_since_ns'] = combat_since_ns
    return out


def card(place_stuck=None):
    data = sim_card()
    if place_stuck is not None:
        data['perception'] = dict(data.get('perception') or {}, place_stuck=place_stuck)
    return GameCard.from_dict(data)


class StealthFlagTest(unittest.TestCase):
    def test_only_an_active_true_dict_counts(self):
        self.assertTrue(_stealth({'stealth': ON}))
        for value in (None, OFF, {}, {'active': 1}, True, 'on'):
            with self.subTest(value=value):
                self.assertFalse(_stealth({'stealth': value}))
        self.assertFalse(_stealth({}))

    def test_combat_turns_it_off(self):
        # 은신은 목표가 바뀔 때만 풀린다. 전투 중에는 서서 달리니(물러나기·빠져나가기) 화면 변화 감시를 예전처럼 둔다
        self.assertFalse(_stealth(snap(ON, combat=True)))
        self.assertFalse(_stealth(snap(ON, combat_since_ns=5 * MS)))
        self.assertTrue(_stealth(snap(ON, combat=False)))
        self.assertTrue(_stealth(snap(ON, combat_since_ns=float('nan'))))
        self.assertTrue(_stealth(snap(ON, combat_since_ns=True)))


class BumpStealthTest(unittest.TestCase):
    def setUp(self):
        self.mon = BumpMonitor(card())
        self.tr = Tracker()

    def run_ms(self, stealth, n=9, start=0, motion=0.0):
        return [self.mon.update(snap(stealth, motion=motion), self.tr, (start + i) * 100 * MS) for i in range(n)]

    def test_slow_crouch_walk_is_not_blocked(self):
        self.assertEqual(self.run_ms(ON, motion=0.004), [False] * 9)          # 웅크린 걸음(대개 0.003 위)
        self.assertEqual(self.mon.count, 0)
        self.mon = BumpMonitor(card())
        self.assertEqual(self.run_ms(None, motion=0.004), [False] * 7 + [True, True])   # 은신이 아니면 막힘으로 본다

    def test_hard_contact_in_stealth_is_blocked_after_after_ms(self):
        # 38차 20261205-163408 80 m 방벽·수레에 붙었을 때 0.0008~0.0015. 예전(0c)에는 미니맵 막힘 약 3초까지 섰다
        for motion in (0.0, 0.001, STEALTH_LOW - 0.0001):
            with self.subTest(motion=motion):
                self.mon = BumpMonitor(card())
                self.assertEqual(self.run_ms(ON, motion=motion), [False] * 7 + [True, True])
        self.mon = BumpMonitor(card())
        self.assertEqual(self.run_ms(ON, motion=STEALTH_LOW), [False] * 9)

    def test_a_lower_card_low_wins_in_stealth(self):
        self.mon = BumpMonitor(card(), motion_low=0.001)
        self.assertEqual(self.run_ms(ON, motion=0.0015), [False] * 9)
        self.assertEqual(self.run_ms(ON, motion=0.0005, start=9), [False] * 7 + [True, True])

    def test_without_stealth_it_is_blocked_as_before(self):
        for stealth in (None, OFF):
            with self.subTest(stealth=stealth):
                self.mon = BumpMonitor(card())
                self.assertEqual(self.run_ms(stealth), [False] * 7 + [True, True])
                self.assertEqual(self.mon.count, 1)

    def test_in_combat_it_is_blocked_as_before(self):
        self.assertEqual([self.mon.update(snap(ON, combat=True), self.tr, i * 100 * MS) for i in range(9)], [False] * 7 + [True, True])

    def test_stealth_turning_on_clears_it_and_off_counts_again(self):
        self.run_ms(None, motion=0.004)
        self.assertTrue(self.mon.blocked)
        self.assertEqual(self.run_ms(ON, n=1, start=9, motion=0.004), [False])
        self.assertEqual(self.run_ms(None, n=9, start=10, motion=0.004), [False] * 7 + [True, True])
        self.assertEqual(self.mon.count, 2)


class StuckStealthTest(unittest.TestCase):
    def setUp(self):
        self.tr = Tracker()

    def feed(self, mon, until_ms, start_ms=0, step=500, **kw):
        out = False
        for t in range(start_ms, until_ms + 1, step):
            out = mon.update(snap(**kw), self.tr, t * MS)
        return out

    def test_slow_crouch_walk_is_not_stuck(self):
        mon = StuckMonitor(card())
        self.assertFalse(self.feed(mon, 10000, stealth=ON))

    def test_without_stealth_it_is_stuck_after_three_seconds_as_before(self):
        for stealth in (None, OFF):
            with self.subTest(stealth=stealth):
                mon = StuckMonitor(card())
                self.assertFalse(self.feed(mon, 2500, stealth=stealth))
                self.assertTrue(self.feed(mon, 3000, start_ms=3000, stealth=stealth))

    def test_in_combat_it_is_stuck_after_three_seconds_as_before(self):
        mon = StuckMonitor(card())
        self.assertFalse(self.feed(mon, 2500, stealth=ON, combat_since_ns=1))
        self.assertTrue(self.feed(mon, 3000, start_ms=3000, stealth=ON, combat_since_ns=1))

    def test_place_stuck_from_before_stealth_is_kept_until_place_changes(self):
        mon = StuckMonitor(card({'max_bits': 6, 'after_ms': 12000}))
        self.assertTrue(self.feed(mon, 12000, place=P0, motion=0.025))            # self_motion은 low 위, place로 섰다
        self.assertTrue(self.feed(mon, 13000, start_ms=12500, stealth=ON, place=P0))
        self.assertFalse(self.feed(mon, 13500, start_ms=13500, stealth=ON, place=P_FAR))

    def test_stealth_turning_on_ends_a_screen_change_stuck(self):
        mon = StuckMonitor(card())
        self.assertTrue(self.feed(mon, 3000))
        self.assertFalse(self.feed(mon, 3500, start_ms=3500, stealth=ON))
        self.assertFalse(self.feed(mon, 6000, start_ms=4000))                     # 은신이 풀리면 처음부터 다시 센다
        self.assertTrue(self.feed(mon, 7000, start_ms=6500))

    def test_place_backup_still_stands_and_releases_in_stealth(self):
        mon = StuckMonitor(card({'max_bits': 6, 'after_ms': 12000}))
        self.assertFalse(self.feed(mon, 11500, stealth=ON, place=P0))
        self.assertTrue(self.feed(mon, 12000, start_ms=12000, stealth=ON, place=P0))
        self.assertTrue(mon.by_place)
        self.assertTrue(self.feed(mon, 13000, start_ms=12500, stealth=ON, place=P0))   # 은신이어도 place로 선 막힘은 그대로다
        self.assertFalse(self.feed(mon, 13500, start_ms=13500, stealth=ON, place=P_FAR))
        self.assertFalse(mon.by_place)


if __name__ == '__main__':
    unittest.main()
