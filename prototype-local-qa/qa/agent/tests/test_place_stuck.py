"""StuckMonitor의 place 해시 뒷받침(카드 perception.place_stuck). 12-05 실행 072549에서 벽 앞 그림자·빛 때문에
self_motion이 문턱을 넘어 564초 동안 막힘이 안 났다. 이동 키를 누르는 동안 place 해시가 거의 그대로면 막힘이다."""
import unittest

from agent.contracts import Belief, Observation
from agent.runtime.monitors import RecoveryMonitor, StuckMonitor, _place_bits
from agent.tests.simgame import sim_card
from agent.world.gamecard import GameCard

MS = 1_000_000
P0 = '0f0e0f0e0e0e0e0e'
P_NEAR = '0f0e0f0e0e0e0e0f'      # 1비트
P_FAR = 'f0f1f0f1f1f1f1f1'       # 멀다


class Tracker:
    def __init__(self) -> None:
        self.last_look_ns = -10**18
        self.moving = True

    def active_recently(self, keys, now_ns, grace_ms=600):
        return self.moving


def snap(place, motion=0.025, state_class='gameplay', mode='progress'):
    signals = {'motion': 0.3, 'self_motion': motion}
    if place is not None:
        signals['place'] = place
    return {'belief': Belief(state='s', state_class=state_class, since_ns=0, version=1, confidence=1.0),
            'obs': Observation(0, 0, 's', 1.0, signals), 'mode': mode}


def card(place_stuck=None):
    data = sim_card()
    if place_stuck is not None:
        data['perception'] = dict(data.get('perception') or {}, place_stuck=place_stuck)
    return GameCard.from_dict(data)


SPEC = {'max_bits': 6, 'after_ms': 12000}


class PlaceBitsTest(unittest.TestCase):
    def test_hamming_and_bad_input(self):
        self.assertEqual(_place_bits(P0, P0), 0)
        self.assertEqual(_place_bits(P0, P_NEAR), 1)
        self.assertIsNone(_place_bits(None, P0))
        self.assertIsNone(_place_bits(P0, 'xyz'))


class PlaceStuckTest(unittest.TestCase):
    def setUp(self):
        self.mon = StuckMonitor(card(SPEC))
        self.tr = Tracker()

    def feed(self, place, until_ms, start_ms=0, step=500, **kw):
        out = False
        for t in range(start_ms, until_ms + 1, step):
            out = self.mon.update(snap(place, **kw), self.tr, t * MS)
        return out

    def test_still_place_with_moving_screen_is_stuck_after_after_ms(self):
        self.assertFalse(self.feed(P0, 11500))                         # self_motion 0.025는 low 위라 예전에는 막힘이 아니다
        self.assertTrue(self.feed(P_NEAR, 12000, start_ms=12000))
        self.assertTrue(self.mon.by_place)

    def test_a_far_place_restarts_the_window(self):
        self.feed(P0, 8000)
        self.feed(P_FAR, 8500, start_ms=8500)
        self.assertFalse(self.feed(P_FAR, 20000, start_ms=9000))
        self.assertTrue(self.feed(P_FAR, 21000, start_ms=20500))

    def test_not_moving_resets_the_window(self):
        self.feed(P0, 8000)
        self.tr.moving = False
        self.feed(P0, 9000, start_ms=8500)
        self.tr.moving = True
        self.assertFalse(self.feed(P0, 20500, start_ms=9500))
        self.assertTrue(self.feed(P0, 21500, start_ms=21000))

    def test_place_stuck_is_released_only_by_a_place_change(self):
        self.feed(P0, 12000)
        self.assertTrue(self.mon.stuck)
        self.assertTrue(self.feed(P0, 14000, start_ms=12500, motion=0.5))   # 화면 변화로는 풀지 않는다
        self.assertFalse(self.feed(P_FAR, 14500, start_ms=14500))
        self.assertFalse(self.mon.by_place)

    def test_a_skipped_tick_keeps_the_window_so_place_can_still_release_it(self):
        self.feed(P0, 12000)
        self.assertTrue(self.mon.by_place)
        self.assertTrue(self.mon.update(snap(P0, mode='probe'), self.tr, 12500 * MS))   # 판단하지 않는 틱
        self.assertFalse(self.feed(P_FAR, 13000, start_ms=13000))

    def test_non_gameplay_and_give_up_clear_it(self):
        self.feed(P0, 12000)
        self.assertFalse(self.feed(P0, 12500, start_ms=12500, state_class='menu'))
        self.assertFalse(self.mon.by_place)
        self.feed(P0, 25000, start_ms=13000)
        self.assertTrue(self.mon.stuck)
        self.mon.give_up(25000 * MS)
        self.assertFalse(self.mon.stuck or self.mon.by_place)

    def test_missing_place_never_stands(self):
        self.assertFalse(self.feed(None, 30000))

    def test_without_the_card_key_nothing_changes(self):
        mon = StuckMonitor(card())
        for t in range(0, 30001, 500):
            out = mon.update(snap(P0), self.tr, t * MS)
        self.assertFalse(out)
        self.assertFalse(mon.by_place)


class PlaceStuckReportTest(unittest.TestCase):
    def test_place_count_and_recovery_start_by_place(self):
        mon, tr = StuckMonitor(card(SPEC)), Tracker()
        for t in range(0, 12001, 500):
            mon.update(snap(P0), tr, t * MS)
        self.assertEqual(mon.place_count, 1)
        events = []
        rec = RecoveryMonitor(card(SPEC), lambda src, kind, data: events.append((kind, data)))
        belief = snap(P0)['belief']
        rec.update(belief, True, 0, by_place=mon.by_place)
        rec.update(belief, False, 1 * MS)
        rec.update(belief, True, 2 * MS)                                   # 화면 변화로 선 막힘(기본값)
        starts = [d for k, d in events if k == 'recovery_start']
        self.assertEqual(starts, [{'class': 'stuck', 'cause': 'no_motion', 'by_place': True},
                                  {'class': 'stuck', 'cause': 'no_motion', 'by_place': False}])
        from agent.contracts import EVENT_DATA
        self.assertIn('by_place', EVENT_DATA['recovery_start'])


class PlaceStuckCardTest(unittest.TestCase):
    def test_documented_and_set_for_cyberpunk_only(self):
        from pathlib import Path
        from agent.contracts import CARD_KEYS
        self.assertIn('perception.place_stuck', CARD_KEYS)
        games = Path(__file__).resolve().parents[2] / 'games'
        self.assertEqual(GameCard.load(games / 'cyberpunk2077' / 'gamecard.json').place_stuck(), SPEC)
        for game in ('arena', 'stardew'):
            self.assertIsNone(GameCard.load(games / game / 'gamecard.json').place_stuck())

    def test_accessor_and_validation(self):
        self.assertEqual(card(SPEC).place_stuck(), SPEC)
        self.assertIsNone(card().place_stuck())
        for bad in ({'max_bits': -1, 'after_ms': 12000}, {'max_bits': 65, 'after_ms': 12000},
                    {'max_bits': 6, 'after_ms': 500}, {'max_bits': 6}, {'max_bits': 6.5, 'after_ms': 12000}, 'x'):
            data = sim_card()
            data['perception'] = dict(data.get('perception') or {}, place_stuck=bad)
            with self.assertRaises(Exception, msg=repr(bad)):
                GameCard.from_dict(data)


if __name__ == '__main__':
    unittest.main()
