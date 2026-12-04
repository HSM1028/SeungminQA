"""TrackingActuator.look_dx_total 시험: 받아들인 move 의도의 dx 누적합(경로 잎이 남이 돌린 시점을 셈하는 데 쓴다)."""
import unittest

from agent.contracts import Intent
from agent.runtime.monitors import TrackingActuator

MS = 1_000_000


class Clock:
    def __init__(self) -> None:
        self.t = 0

    def __call__(self) -> int:
        return self.t

    def advance(self, ms: float) -> None:
        self.t += int(ms * MS)


class Inner:
    """보낸 것을 모으는 가짜 actuator. accept가 False면 거절한다."""

    def __init__(self) -> None:
        self.sent = []
        self.accept = True

    def send(self, intent) -> bool:
        if not self.accept:
            return False
        self.sent.append(intent)
        return True

    def release_all(self) -> None:
        pass

    def stopped(self) -> bool:
        return False


class LookDxTotalTest(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.inner = Inner()
        self.events = []
        self.act = TrackingActuator(self.inner, lambda *e: self.events.append(e), self.clock)

    def test_starts_at_zero_and_is_a_plain_int(self):
        self.assertEqual(self.act.look_dx_total, 0)
        self.assertIsInstance(self.act.look_dx_total, int)

    def test_is_read_only(self):
        with self.assertRaises(AttributeError):
            self.act.look_dx_total = 5

    def test_accepted_moves_accumulate_with_sign(self):
        self.assertTrue(self.act.send(Intent('move', dx=600)))
        self.assertTrue(self.act.send(Intent('move', dx=-250)))
        self.assertTrue(self.act.send(Intent('move', dx=-100)))
        self.assertEqual(self.act.look_dx_total, 250)

    def test_refused_move_is_not_counted(self):
        self.act.send(Intent('move', dx=300))
        self.inner.accept = False
        self.assertFalse(self.act.send(Intent('move', dx=999)))
        self.assertEqual(self.act.look_dx_total, 300)
        self.inner.accept = True
        self.act.send(Intent('move', dx=-50))
        self.assertEqual(self.act.look_dx_total, 250)

    def test_dy_and_other_intents_do_not_change_it(self):
        self.act.send(Intent('move', dx=0, dy=500))
        self.act.send(Intent('hold', key='w', ms=500, dx=77))
        self.act.send(Intent('tap', key='space', ms=80, dx=77))
        self.act.send(Intent('release', key='w', dx=77))
        self.act.send(Intent('point', x=0.5, y=0.5, dx=77))
        self.act.send(Intent('release_all', dx=77))
        self.act.release_all()
        self.assertEqual(self.act.look_dx_total, 0)

    def test_existing_records_are_unchanged(self):
        self.clock.advance(100)
        self.act.send(Intent('move', dx=40, dy=-3, tag='route'))
        self.assertEqual(self.act.last_look_ns, 100 * MS)
        self.assertEqual((self.act.sent, self.act.refused), (1, 0))
        self.assertEqual(self.events, [('bt', 'intent', {'kind': 'move', 'key': None, 'ms': 0, 'dx': 40, 'dy': -3,
                                                          'x': None, 'y': None, 'tag': 'route'})])
        self.inner.accept = False
        self.act.send(Intent('move', dx=5))
        self.assertEqual((self.act.sent, self.act.refused), (1, 1))
        self.assertEqual(self.act.last_look_ns, 100 * MS)


if __name__ == '__main__':
    unittest.main()
