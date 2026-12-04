"""벽을 알아채고 피하는 탐색 시험. 앞 막힘 신호(BumpMonitor), 회전 잎(turn_away), 탐색 서브트리(explore_roam)."""
import unittest

from agent.contracts import MAX_MOVE, Belief, Observation
from agent.runtime.agent import Agent
from agent.runtime.leaves import TurnAway, look, look_units
from agent.runtime.monitors import BumpMonitor
from agent.tests.simgame import WALL, FakeClock, SimGame, sim_card
from agent.timeline.bus import TimelineBus
from agent.world.gamecard import GameCard

MS = 1_000_000


class Tracker:
    """TrackingActuator 가운데 감시기가 쓰는 부분만."""

    def __init__(self) -> None:
        self.last_look_ns = -10**18
        self.moving = True

    def active_recently(self, keys, now_ns, grace_ms=600):
        return self.moving


def snap(motion, state_class='gameplay', mode='progress'):
    return {'belief': Belief(state='s', state_class=state_class, since_ns=0, version=1, confidence=1.0),
            'obs': Observation(0, 0, 's', 1.0, {'motion': motion}), 'mode': mode}


class BumpMonitorTest(unittest.TestCase):
    def setUp(self):
        self.mon = BumpMonitor(GameCard.from_dict(sim_card()))
        self.tr = Tracker()

    def feed(self, motions, start_ms=0, step_ms=100, **kw):
        out = []
        for i, m in enumerate(motions):
            out.append(self.mon.update(snap(m, **kw), self.tr, (start_ms + i * step_ms) * MS))
        return out

    def test_pushing_with_a_still_screen_becomes_blocked_after_700ms(self):
        out = self.feed([0.0] * 9)
        self.assertEqual(out, [False] * 7 + [True, True])       # 0 ms에 세기 시작, 700 ms에 참
        self.assertEqual(self.mon.count, 1)

    def test_motion_or_no_move_key_clears_it(self):
        self.feed([0.0] * 9)
        self.assertFalse(self.mon.update(snap(0.05), self.tr, 900 * MS))
        self.feed([0.0] * 9, start_ms=1000)
        self.tr.moving = False
        self.assertFalse(self.mon.update(snap(0.0), self.tr, 2000 * MS))

    def test_a_look_restarts_the_count(self):
        self.feed([0.0] * 9)
        self.tr.last_look_ns = 900 * MS                          # 방향을 바꿨다
        out = self.feed([0.0] * 12, start_ms=900)
        self.assertEqual(out[:4], [False] * 4)                   # 회전 직후 400 ms는 판단하지 않는다
        self.assertEqual(out.index(True), 11)                    # 1300 ms부터 세어 2000 ms에 참
        self.assertEqual(self.mon.count, 2)

    def test_not_judged_outside_gameplay_or_while_probing(self):
        self.assertEqual(self.feed([0.0] * 12, state_class='menu'), [False] * 12)
        self.assertEqual(self.feed([0.0] * 12, mode='probe'), [False] * 12)


class Ctx:
    def __init__(self, card, seed=0) -> None:
        self.now_ns = 0
        self.sent = []
        self.services = {'card': card, 'seed': seed}
        self.actuator = self

    def send(self, intent) -> bool:
        self.sent.append(intent)
        return True


class TurnAwayTest(unittest.TestCase):
    def setUp(self):
        card = sim_card()
        card['controls']['look'] = {'units_per_degree': 10}
        self.card = GameCard.from_dict(card)

    def turns(self, times_ms, seed=0):
        ctx, node = Ctx(self.card, seed), TurnAway(50, 130)
        node.start(ctx)
        for t in times_ms:
            ctx.now_ns = t * MS
            node.tick(ctx)
        return [i.dx for i in ctx.sent]

    def test_angle_is_within_bounds_in_card_units(self):
        for dx in self.turns(range(0, 400_000, 10_000)):
            self.assertTrue(500 <= abs(dx) <= 1300, dx)

    def test_quick_repeats_keep_the_direction(self):
        dxs = self.turns([0, 1100, 2200, 3300, 4400])            # 구석: 1.1초마다 다시 막힌다
        self.assertEqual(len({dx > 0 for dx in dxs}), 1)

    def test_direction_is_drawn_again_after_a_free_walk(self):
        dxs = self.turns(range(0, 400_000, 10_000))              # 10초마다: 매번 새로 뽑는다
        self.assertEqual({dx > 0 for dx in dxs}, {True, False})

    def test_same_seed_same_turns(self):
        self.assertEqual(self.turns([0, 5000, 10000], seed=7), self.turns([0, 5000, 10000], seed=7))
        self.assertNotEqual(self.turns(range(0, 100_000, 5000), seed=7), self.turns(range(0, 100_000, 5000), seed=8))

    def test_look_units_falls_back_without_calibration(self):
        self.assertEqual(look_units(self.card, 60), 600)
        self.assertEqual(look_units(GameCard.from_dict(sim_card()), 45), 200)
        card = sim_card()
        card['controls']['look'] = {'units_per_degree': None}
        self.assertEqual(look_units(GameCard.from_dict(card), 45), 200)


class BigTurnTest(unittest.TestCase):
    """1도당 단위가 큰 게임: 큰 회전이 한 번에 보낼 수 있는 크기(MAX_MOVE)를 넘는다. 나눠 보낸다."""

    def setUp(self):
        card = sim_card()
        card['controls']['look'] = {'units_per_degree': 18.95}
        self.card = GameCard.from_dict(card)

    def test_look_splits_a_turn_larger_than_max_move(self):
        from agent.contracts import Status
        ctx = Ctx(self.card)
        dx = look_units(self.card, 180)
        self.assertGreater(dx, MAX_MOVE)
        self.assertEqual(look(ctx, dx), Status.SUCCESS)
        self.assertEqual([i.dx for i in ctx.sent], [MAX_MOVE, dx - MAX_MOVE])
        self.assertTrue(all(i.problem() is None for i in ctx.sent))
        ctx = Ctx(self.card)
        look(ctx, -2 * MAX_MOVE - 5, dy=7)
        self.assertEqual([(i.dx, i.dy) for i in ctx.sent], [(-MAX_MOVE, 0), (-MAX_MOVE, 0), (-5, 7)])

    def test_look_within_max_move_is_one_intent(self):
        ctx = Ctx(self.card)
        look(ctx, MAX_MOVE, dy=3)
        self.assertEqual([(i.dx, i.dy, i.tag) for i in ctx.sent], [(MAX_MOVE, 3, 'look')])

    def test_turn_away_never_sends_an_invalid_move(self):
        ctx, node = Ctx(self.card), TurnAway(50, 130)
        node.start(ctx)
        totals = []
        for t in range(0, 400_000, 10_000):
            ctx.now_ns = t * MS
            before = len(ctx.sent)
            node.tick(ctx)
            totals.append(sum(i.dx for i in ctx.sent[before:]))
        self.assertTrue(all(i.problem() is None for i in ctx.sent))
        self.assertTrue(any(abs(v) > MAX_MOVE for v in totals), '130도 가까운 회전은 MAX_MOVE를 넘는다')
        self.assertTrue(all(look_units(self.card, 50) <= abs(v) <= look_units(self.card, 130) for v in totals))

    def test_split_stops_when_a_move_is_rejected(self):
        from agent.contracts import Status
        ctx = Ctx(self.card)
        ctx.send = lambda intent: False
        self.assertEqual(look(ctx, 3 * MAX_MOVE), Status.FAILURE)


class MacroPointerStepTest(unittest.TestCase):
    """macro의 point·move 단계. 마우스 이동 사건이 와야 커서 위치를 읽는 게임은 point 뒤에 move로 흔든다."""

    def test_point_then_move_steps_send_valid_intents_in_order(self):
        from agent.runtime.leaves import FollowPath
        ctx, node = Ctx(GameCard.from_dict(sim_card())), FollowPath('gameplay')
        for step in ({'point': [0.125, 0.401]}, {'move': [1, 0]}, {'move': [-1, 0]}):
            self.assertTrue(node._run_step(ctx, step))
        self.assertEqual([(i.kind, i.x, i.y, i.dx, i.dy, i.tag) for i in ctx.sent],
                         [('point', 0.125, 0.401, 0, 0, 'macro'), ('move', None, None, 1, 0, 'macro'),
                          ('move', None, None, -1, 0, 'macro')])
        self.assertTrue(all(i.problem() is None for i in ctx.sent))
        self.assertEqual(node._next_ns, 50 * MS)


class RoamRig:
    def __init__(self, x) -> None:
        card = sim_card()
        card['default_actions']['gameplay'] = 'explore_roam'
        self.clock = FakeClock()
        self.game = SimGame(self.clock, x=x)
        self.bus = TimelineBus('test', self.clock)
        self.sub = self.bus.subscribe('test', maxsize=200_000)
        self.agent = Agent(GameCard.from_dict(card), self.game, self.game, clock=self.clock, emit=self.bus.emit,
                           inline_perception=True, probe=False)
        self.xs = []

    def run(self, ticks):
        for _ in range(ticks):
            self.clock.advance(100)
            self.game.step()
            self.agent.tick()
            self.xs.append(self.game.x)
        return [e for e in self.sub.drain()]


class ExploreRoamTest(unittest.TestCase):
    def test_turns_away_from_the_wall_before_it_counts_as_stuck(self):
        rig = RoamRig(x=WALL - 8)
        events = rig.run(200)
        self.assertEqual(max(rig.xs), WALL)                      # 벽까지 갔다
        self.assertLess(min(rig.xs[rig.xs.index(WALL):]), WALL - 20)     # 돌아서 벽에서 멀어졌다
        self.assertEqual([e for e in events if e['kind'] == 'recovery_start'], [])   # 막힘 사다리 없이
        self.assertGreaterEqual(rig.agent.bump.count, 1)
        at_wall = sum(1 for x in rig.xs if x == WALL)
        self.assertLess(at_wall, 40)                             # 벽 앞에서 보낸 시간이 4초 미만(전에는 계속 밀었다)

    def test_walks_freely_when_nothing_blocks(self):
        rig = RoamRig(x=10)
        rig.run(60)
        self.assertGreater(rig.game.x, 60)
        self.assertEqual(rig.agent.bump.count, 0)


if __name__ == '__main__':
    unittest.main()
