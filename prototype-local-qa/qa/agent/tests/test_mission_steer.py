"""steer_to_marker 잎(mission_steer) 시험. ctx는 SimpleNamespace, 카드는 가짜, 입력은 가짜 Actuator로 받는다."""
import unittest
from types import SimpleNamespace

from agent.bt.registry import HOLD_LEASE_MS, Registry
from agent.contracts import Belief, Blackboard, Observation, Status
from agent.runtime.leaves import look_units
from agent.runtime.mission_steer import ROUTE_HIDDEN_MS, RouteHidden, SteerToMarker, register_marker_leaves, route_hidden

S, F, R = Status.SUCCESS, Status.FAILURE, Status.RUNNING
MS = 1_000_000


class FakeCard:
    def __init__(self, marker=None, quest_marker=True, mission=True, units_per_degree=10, forward=True) -> None:
        self._mission = {'marker': marker if marker is not None else {}} if mission else None
        self._quest_marker = {'hfov_deg': 80} if quest_marker else None
        self._controls = {'look': {'units_per_degree': units_per_degree}}
        if forward:
            self._controls['forward'] = {'key': 'w'}

    def mission(self):
        return self._mission

    def quest_marker(self):
        return self._quest_marker

    def control(self, name):
        return self._controls.get(name)


def sig(intents) -> list:
    return [(i.kind, i.key, i.dx) if i.kind == 'move' else (i.kind, i.key) for i in intents]


class Rig:
    """가짜 ctx 하나를 들고 있다. observe가 관측을 새로 올리고, tick이 잎을 한 번 돌려 그 틱에 보낸 의도를 준다."""

    def __init__(self, card=None) -> None:
        self.card = card or FakeCard()
        self.leaf = SteerToMarker()
        self.sent = []
        self.refuse = set()
        self.frame = 0
        self.t_ms = 0
        self.snap = {'obs': None}
        self.ctx = SimpleNamespace(now_ns=0, snap=self.snap, services={'card': self.card}, actuator=self,
                                   emit=lambda src, kind, data: None)
        self.leaf.start(self.ctx)

    def send(self, intent) -> bool:
        self.sent.append(intent)
        return intent.kind not in self.refuse

    def observe(self, bearing=None, seen=True, dt_ms=100) -> None:
        self.frame += 1
        self.advance(dt_ms)
        signals = {'marker_seen': seen}
        if bearing is not None:
            signals['marker_bearing'] = bearing
        self.snap['obs'] = Observation(int(self.t_ms * MS), self.frame, 'gameplay', 1.0, signals)

    def advance(self, dt_ms) -> None:
        self.t_ms += dt_ms
        self.ctx.now_ns = int(self.t_ms * MS)

    def tick(self):
        self.sent.clear()
        status = self.leaf.tick(self.ctx)
        return status, sig(self.sent)

    def step(self, bearing=None, **kw):
        self.observe(bearing, **kw)
        return self.tick()

    def halt(self) -> list:
        self.sent.clear()
        self.leaf.halt(self.ctx)
        return sig(self.sent)


def moves(sent) -> list:
    return [t[2] for t in sent if t[0] == 'move']


class SteerToMarkerTest(unittest.TestCase):
    def test_registers_the_leaf(self):
        registry = Registry()
        register_marker_leaves(registry)
        spec = registry.get_action('steer_to_marker')
        self.assertIsNotNone(spec)
        self.assertFalse(spec.instant)
        self.assertEqual(spec.required, frozenset())

    def test_misaligned_turns_once_and_does_not_walk(self):
        rig = Rig()
        status, sent = rig.step(60.0)
        self.assertEqual(status, R)
        expected = look_units(rig.card, 60.0 * 0.8)
        self.assertEqual(sent, [('move', None, expected)])
        self.assertGreater(expected, 0)
        self.assertNotIn('hold', [t[0] for t in sent])

    def test_negative_bearing_turns_left(self):
        rig = Rig()
        _, sent = rig.step(-50.0)
        self.assertEqual(sent, [('move', None, look_units(rig.card, -40.0))])
        self.assertLess(moves(sent)[0], 0)

    def test_at_most_one_look_per_observation(self):
        rig = Rig()
        _, first = rig.step(90.0)
        self.assertEqual(len(moves(first)), 1)
        for _ in range(3):                                  # 같은 관측으로 다시 틱해도 더 돌지 않는다
            status, sent = rig.tick()
            self.assertEqual((status, sent), (R, []))
        _, second = rig.step(90.0)                          # 새 관측이면 다시 한 번
        self.assertEqual(len(moves(second)), 1)

    def test_aligned_holds_forward_without_turning(self):
        rig = Rig()
        status, sent = rig.step(10.0)
        self.assertEqual((status, sent), (R, [('hold', 'w')]))
        self.assertEqual(moves(sent), [])

    def test_align_boundary_is_inclusive(self):
        self.assertEqual(Rig().step(30.0)[1], [('hold', 'w')])
        self.assertEqual(moves(Rig().step(30.5)[1]), [look_units(FakeCard(), 30.5 * 0.8)])

    def test_forward_lease_is_renewed_then_released_after_forward_ms(self):
        rig = Rig(FakeCard(marker={'forward_ms': 700}))
        rig.step(0.0)                                       # 100ms에 걷기 시작, 800ms까지
        for _ in range(3):                                  # 새 관측 없이 틱만 지나간다: 250, 400, 550ms
            rig.advance(150)
            self.assertEqual(rig.tick(), (R, [('hold', 'w')]))
        rig.advance(150)                                    # 700ms: 아직 안
        self.assertEqual(rig.tick(), (R, [('hold', 'w')]))
        rig.advance(150)                                    # 850ms: 지남
        self.assertEqual(rig.tick(), (R, [('release', 'w')]))
        rig.advance(100)
        self.assertEqual(rig.tick(), (R, []))               # 이미 뗐으면 더 보내지 않는다

    def test_hold_lease_is_bounded(self):
        rig = Rig(FakeCard(marker={'forward_ms': 5000}))
        rig.observe(0.0)
        rig.tick()
        hold = [i for i in rig.sent if i.kind == 'hold'][0]
        self.assertEqual(hold.ms, HOLD_LEASE_MS)
        rig.advance(4800)
        rig.tick()
        hold = [i for i in rig.sent if i.kind == 'hold'][0]
        self.assertLessEqual(hold.ms, 200)

    def test_new_aligned_observation_extends_the_walk(self):
        rig = Rig(FakeCard(marker={'forward_ms': 300}))
        rig.step(0.0)
        for _ in range(5):                                  # 매 100ms 새 정렬 관측이면 끊기지 않는다
            status, sent = rig.step(5.0)
            self.assertEqual((status, sent), (R, [('hold', 'w')]))

    def test_turn_releases_forward_when_walking(self):
        rig = Rig()
        rig.step(0.0)
        status, sent = rig.step(70.0)
        self.assertEqual(status, R)
        self.assertEqual(sent[0], ('release', 'w'))
        self.assertEqual(len(moves(sent)), 1)
        self.assertNotIn(('hold', 'w'), sent)

    def test_marker_not_seen_releases_forward_and_keeps_running(self):
        rig = Rig()
        rig.step(0.0)
        status, sent = rig.step(None, seen=False)
        self.assertEqual((status, sent), (R, [('release', 'w')]))
        for _ in range(3):
            status, sent = rig.tick()                        # 같은 관측으로는 걷지 않는다
            self.assertEqual((status, sent), (R, []))
        self.assertEqual(rig.step(None, seen=False), (R, []))

    def test_not_seen_with_nothing_pressed_sends_nothing(self):
        self.assertEqual(Rig().step(None, seen=False), (R, []))

    def test_missing_or_bad_bearing_is_treated_as_not_seen(self):
        for bad in (None, float('nan'), float('inf'), True):
            rig = Rig()
            rig.step(0.0)
            rig.observe(None)
            if bad is not None:
                rig.snap['obs'].signals['marker_bearing'] = bad
            status, sent = rig.tick()
            self.assertEqual((status, sent), (R, [('release', 'w')]), bad)

    def test_walks_again_after_the_marker_returns(self):
        rig = Rig()
        rig.step(0.0)
        rig.step(None, seen=False)
        self.assertEqual(rig.step(0.0), (R, [('hold', 'w')]))

    def test_halt_releases_pressed_key(self):
        rig = Rig()
        rig.step(0.0)
        self.assertEqual(rig.halt(), [('release', 'w')])
        self.assertEqual(rig.tick(), (R, []))               # 같은 관측으로 다시 걷지 않는다

    def test_halt_without_pressing_still_releases_safely(self):
        self.assertEqual(Rig().halt(), [('release', 'w')])

    def test_no_marker_section_fails(self):
        rig = Rig(FakeCard(mission=False))
        self.assertEqual(rig.step(0.0), (F, []))
        rig = Rig(NoMarkerCard(mission={'prompt': {}}))
        self.assertEqual(rig.step(0.0), (F, []))

    def test_no_quest_marker_perception_fails(self):
        self.assertEqual(Rig(FakeCard(quest_marker=False)).step(0.0), (F, []))

    def test_no_forward_control_fails(self):
        self.assertEqual(Rig(FakeCard(forward=False)).step(0.0), (F, []))

    def test_no_card_fails(self):
        rig = Rig()
        rig.ctx.services.clear()
        rig.leaf.start(rig.ctx)
        self.assertEqual(rig.step(0.0), (F, []))

    def test_config_defaults_and_overrides(self):
        # 기본 align 30, turn_gain 0.8
        self.assertEqual(moves(Rig().step(31.0)[1]), [look_units(FakeCard(), 31.0 * 0.8)])
        card = FakeCard(marker={'align_deg': 50, 'turn_gain': 0.5})
        rig = Rig(card)
        self.assertEqual(rig.step(45.0)[1], [('hold', 'w')])
        self.assertEqual(moves(rig.step(60.0)[1]), [look_units(card, 30.0)])

    def test_refused_look_fails(self):
        rig = Rig()
        rig.refuse.add('move')
        self.assertEqual(rig.step(60.0)[0], F)

    def test_refused_hold_releases_and_fails(self):
        rig = Rig()
        rig.refuse.add('hold')
        status, sent = rig.step(0.0)
        self.assertEqual(status, F)
        self.assertEqual(sent, [('hold', 'w'), ('release', 'w')])

    def test_no_observation_yet_keeps_running(self):
        rig = Rig()
        self.assertEqual(rig.tick(), (R, []))

    def test_big_turn_is_split_by_move_limit(self):
        rig = Rig(FakeCard(units_per_degree=100))
        status, sent = rig.step(120.0)                      # 96도 * 100 = 9600 단위 > MAX_MOVE
        self.assertEqual(status, R)
        self.assertGreater(len(moves(sent)), 1)
        self.assertEqual(sum(moves(sent)), look_units(rig.card, 96.0))


class NoMarkerCard(FakeCard):
    """mission이 있지만 marker 절이 없는 카드."""

    def __init__(self, mission) -> None:
        super().__init__()
        self._mission = mission


class StaleAfterLookTest(unittest.TestCase):
    """돌기 전에 찍힌 관측(t_ns <= last_look_ns + LOOK_SETTLE_MS)으로는 다시 돌지 않는다(리뷰 P2-1)."""

    def rig(self):
        r = Rig()
        r.last_look_ns = None
        real_send = r.send

        def send(intent):
            ok = real_send(intent)
            if intent.kind == 'move':
                r.last_look_ns = r.ctx.now_ns
            return ok
        r.send = send
        return r

    def test_frame_before_settle_does_not_turn_again(self):
        r = self.rig()
        _, first = r.step(50.0, dt_ms=100)
        self.assertTrue(any(k == 'move' for k, *_ in first))
        _, again = r.step(50.0, dt_ms=50)          # 돈 지 50 ms: 아직 돌기 전 화면일 수 있다
        self.assertFalse(any(k == 'move' for k, *_ in again))

    def test_frame_after_settle_turns(self):
        r = self.rig()
        r.step(50.0, dt_ms=100)
        _, later = r.step(50.0, dt_ms=150)         # 돈 지 150 ms: 새 화면이다
        self.assertTrue(any(k == 'move' for k, *_ in later))

    def test_unknown_last_look_does_not_skip(self):
        r = Rig()                                   # last_look_ns가 없는 actuator
        r.step(50.0, dt_ms=100)
        _, again = r.step(50.0, dt_ms=50)
        self.assertTrue(any(k == 'move' for k, *_ in again))


class RouteHiddenTest(unittest.TestCase):
    """12-05 Head(B): 경로가 한 관측만 안 보여도 마커 가지가 경로 잎을 끊었다(37차 은신 목숨 실행 기록의 task_mission 진입 16·시점 회전 9,
    main-route 셈). 1초 넘게 안 보일 때만. 프레임 재생 수치는 mission_steer 모듈 설명."""

    def setUp(self) -> None:
        self.bb = Blackboard()
        self.watch = RouteHidden()
        self.t = 0
        self.frame = 0

    def step(self, visible, cls='gameplay', dt_ms=100, signal=True) -> bool:
        self.t += dt_ms
        self.frame += 1
        signals = {'route_visible': visible, 'marker_seen': True} if signal else {'marker_seen': True}
        self.bb.set('obs', Observation(self.t * MS, self.frame, cls, 1.0, signals))
        self.bb.set('belief', Belief(cls, cls, 0, 1, 1.0))
        self.watch.update(self.bb.snapshot(), self.t * MS, self.bb)
        return route_hidden(SimpleNamespace(snap=self.bb.snapshot(), now_ns=self.t * MS))

    def test_registered(self):
        registry = Registry()
        register_marker_leaves(registry)
        self.assertIsNotNone(registry.get_condition('route_hidden'))
        self.assertEqual(ROUTE_HIDDEN_MS, 1000)

    def test_one_hidden_observation_does_not_count(self):
        self.step(True)
        self.assertFalse(self.step(False))
        self.assertFalse(self.step(True))
        self.assertIsNone(self.bb.get('route_hidden_since_ns'))
        for _ in range(30):                             # 깜빡임이 되풀이돼도 이어지지 않으면 거짓
            self.assertFalse(self.step(False, dt_ms=500))
            self.assertFalse(self.step(True, dt_ms=500))

    def test_hidden_for_a_second_counts_until_it_shows_again(self):
        self.step(True)
        results = [self.step(False) for _ in range(11)]
        self.assertEqual(results.index(True), 10)       # 첫 안 보임(0.2초)에서 1초 뒤
        self.assertFalse(self.step(True))
        self.assertFalse(self.step(False))

    def test_leaving_gameplay_resets_and_missing_signal_counts_as_hidden(self):
        for _ in range(15):
            self.step(False, cls='loading')
        self.assertFalse(self.step(False))              # 로딩 동안은 세지 않는다
        for _ in range(10):
            last = self.step(False, signal=False)       # 경로 신호가 없는 카드: 예전처럼 안 보임으로 본다
        self.assertTrue(last)


if __name__ == '__main__':
    unittest.main()
