"""marker_near 조건(mission_dist) 시험. 카드·블랙보드는 가짜다."""
import unittest

from agent.bt import TickContext
from agent.bt.registry import Registry
from agent.contracts import Belief, Blackboard, Observation, null_emit
from agent.runtime.mission_dist import DIST_FRESH_MS, DistBias, dist_bias_enabled, marker_near, register_dist_leaves

MS = 1_000_000
NOW = 100_000 * MS


class FakeCard:
    def __init__(self, mission) -> None:
        self._mission = mission

    def mission(self):
        return self._mission


def dist(stable_m=50, age_ms=1000, **over) -> dict:
    d = {'m': stable_m, 'raw': '', 'valid': True, 't_ns': NOW, 'stable_m': stable_m,
         'stable_t_ns': None if age_ms is None else NOW - int(age_ms * MS), 'reads': 2}
    d.update(over)
    return d


def run(card, objective_dist=None, now_ns=NOW) -> bool:
    bb = Blackboard()
    if objective_dist is not None:
        bb.set('objective_dist', objective_dist)
    ctx = TickContext(bb, bb.snapshot(), now_ns, None, null_emit, {'card': card})
    return marker_near(ctx)


NEAR50 = FakeCard({'marker': {'near_m': 50}})


class CloseIconTest(unittest.TestCase):
    def run_obs(self, signals, objective_dist=None):
        bb = Blackboard()
        bb.set('obs', Observation(1, NOW, 'gameplay', 1.0, signals))
        if objective_dist is not None:
            bb.set('objective_dist', objective_dist)
        return marker_near(TickContext(bb, bb.snapshot(), NOW, None, null_emit, {'card': NEAR50}))

    def test_close_icon_is_near_without_a_distance(self):
        self.assertTrue(self.run_obs({'objective_close': True}))
        self.assertTrue(self.run_obs({'objective_close': True}, dist(stable_m=200)))

    def test_without_the_icon_the_distance_still_decides(self):
        self.assertFalse(self.run_obs({'objective_close': False}))
        self.assertFalse(self.run_obs({}, dist(stable_m=200)))
        self.assertTrue(self.run_obs({'objective_close': False}, dist(stable_m=40)))


class MarkerNearTest(unittest.TestCase):
    def test_no_near_m_means_no_gate(self):
        self.assertTrue(run(FakeCard({'marker': {}})))
        self.assertTrue(run(FakeCard({'marker': {'near_m': None}}), dist(500)))
        self.assertTrue(run(FakeCard({'marker': {}}), dist(500)))

    def test_no_marker_section_or_card_means_no_gate(self):
        self.assertTrue(run(FakeCard({'prompt': {}})))
        self.assertTrue(run(FakeCard(None)))
        self.assertTrue(run(object()))

    def test_no_objective_dist_is_far(self):
        self.assertFalse(run(NEAR50))

    def test_fresh_stable_within_near_is_true(self):
        self.assertTrue(run(NEAR50, dist(50)))
        self.assertTrue(run(NEAR50, dist(12)))

    def test_fresh_stable_beyond_near_is_false(self):
        self.assertFalse(run(NEAR50, dist(75)))
        self.assertFalse(run(NEAR50, dist(51)))

    def test_stale_stable_is_false(self):
        self.assertFalse(run(NEAR50, dist(50, age_ms=DIST_FRESH_MS + 1)))
        self.assertTrue(run(NEAR50, dist(50, age_ms=DIST_FRESH_MS)))

    def test_missing_stable_is_false(self):
        self.assertFalse(run(NEAR50, dist(None)))
        self.assertFalse(run(NEAR50, dist(50, age_ms=None)))
        self.assertFalse(run(NEAR50, {'m': 50, 'valid': True}))

    def test_non_int_stable_is_false(self):
        for bad in (30.0, '30', True, [30]):
            self.assertFalse(run(NEAR50, dist(bad)), repr(bad))

    def test_unreadable_objective_dist_is_false(self):
        self.assertFalse(run(NEAR50, 'garbage'))

    def test_unusable_near_m_is_false(self):
        self.assertFalse(run(FakeCard({'marker': {'near_m': 'far'}}), dist(10)))

    def test_register(self):
        registry = Registry()
        register_dist_leaves(registry)
        self.assertIn('marker_near', registry.condition_names())


class BiasCard(FakeCard):
    """mission()과 marker_dist()가 있는 카드 대역."""

    def __init__(self, mission, marker_dist=None) -> None:
        super().__init__(mission)
        self._dist = marker_dist

    def marker_dist(self):
        return self._dist


BIAS_CARD = BiasCard({'dist_bias': {}}, {'hz': 2.0})


class DistBiasTest(unittest.TestCase):
    """DistBias: 확정 거리 변화로 bb.route_bias를 낸다. 시계는 직접 올린다."""

    def setUp(self) -> None:
        self.events = []
        self.bb = Blackboard({'belief': Belief('gameplay', 'gameplay', 0, 1, 1.0)})
        self.bias = DistBias(BIAS_CARD, lambda src, kind, data: self.events.append((src, kind, data)))
        self.t = 0                                    # ms

    def tick(self, stable_m, dt_ms=100, state='gameplay', belief_class='gameplay', forbidden=False,
             combat=False, route=True, age_ms=0, objective=None, obs=True) -> None:
        """시계를 dt_ms 올리고 한 틱 돌린다. 확정 거리는 age_ms 전에 확인된 것이다."""
        self.t += dt_ms
        now = NOW + self.t * MS
        self.bb.set('belief', Belief(belief_class, belief_class, 0, 1, 1.0))
        self.bb.set('forbidden', forbidden)
        if objective is not None:
            self.bb.set('objective', {'id': objective})
        self.bb.set('objective_dist', None if stable_m is None else
                    dist(stable_m, stable_t_ns=now - int(age_ms * MS), t_ns=now))
        self.bb.set('obs', Observation(now, self.t, state, 1.0, {'combat': combat, 'route_visible': route})
                    if obs else None)
        self.bias.update(self.bb.snapshot(), now, self.bb)

    def hold(self, m, ms, **kw) -> None:
        for _ in range(ms // 100):
            self.tick(m, **kw)

    def bias_now(self):
        return self.bb.get('route_bias')

    # ---------------------------------------------------------- 켜짐

    def test_enabled_needs_section_and_marker_dist(self):
        self.assertTrue(dist_bias_enabled(BIAS_CARD))
        self.assertFalse(dist_bias_enabled(BiasCard({'dist_bias': {}}, None)))
        self.assertFalse(dist_bias_enabled(BiasCard({'marker': {}}, {'hz': 2.0})))
        self.assertFalse(dist_bias_enabled(BiasCard(None, {'hz': 2.0})))
        self.assertFalse(dist_bias_enabled(FakeCard({'dist_bias': {}})))          # marker_dist가 없는 카드
        self.assertFalse(dist_bias_enabled(object()))

    # ---------------------------------------------------------- 가까워짐: keep

    def test_closer_issues_keep_with_current_view_time(self):
        self.tick(500)
        self.assertIsNone(self.bias_now())
        self.tick(475)
        b = self.bias_now()
        now = NOW + self.t * MS
        self.assertEqual((b['deg'], b['t_ns'], b['src'], b['id']), (0.0, now, 'dist', 'dist:1'))
        self.assertEqual(b['until_ns'], now + 20000 * MS)
        self.assertEqual(self.events, [('mission', 'route_bias_set', {
            'id': 'dist:1', 'src': 'dist', 'deg': 0.0, 'reason': 'closer', 'm': 475, 'ref_m': 500})])

    def test_slow_decrease_accumulates_to_a_keep(self):
        # 가까운 거리(1 M 단위)에서 3 M씩 줄면 한 번에 25 M를 넘지 않는다. 마지막 편향 때 값과 비교해 누적으로 낸다
        for m in range(60, 32, -3):                       # 60, 57, ..., 36, 33
            self.tick(m)
        self.assertEqual([(e[2]['reason'], e[2]['m'], e[2]['ref_m']) for e in self.events], [('closer', 33, 60)])

    def test_closer_moves_the_reference(self):
        self.tick(500)
        self.tick(475)
        self.tick(475)
        self.assertEqual(len(self.events), 1)
        self.tick(450)
        self.assertEqual([e[2]['id'] for e in self.events], ['dist:1', 'dist:2'])
        self.assertEqual(self.events[1][2]['ref_m'], 475)

    def test_small_changes_accumulate_from_the_last_bias(self):
        self.tick(500)
        self.tick(490)                                # 25 미만: 아직 아니다
        self.assertEqual(self.events, [])
        self.tick(470)                                # 처음 값 500에서 30 줄었다(누적)
        self.assertEqual([(e[2]['m'], e[2]['ref_m']) for e in self.events], [(470, 500)])
        self.tick(460)
        self.assertEqual(len(self.events), 1)
        self.tick(445)                                # 이번 keep 때 값 470 - 25 이하
        self.assertEqual(len(self.events), 2)

    # ---------------------------------------------------------- 멀어짐: turn

    def test_farther_needs_worse_hold(self):
        self.tick(500)
        self.tick(550)                                # worse 시작
        self.hold(550, 2800)                          # 2.9초
        self.assertIsNone(self.bias_now())
        self.tick(550, dt_ms=200)                     # 3.1초
        b = self.bias_now()
        self.assertEqual((b['deg'], b['src'], b['id']), (180.0, 'dist', 'dist:1'))
        self.assertEqual(b['until_ns'], NOW + self.t * MS + 8000 * MS)
        self.assertEqual(self.events[0][2]['reason'], 'farther')
        self.assertEqual((self.events[0][2]['m'], self.events[0][2]['ref_m']), (550, 500))

    def test_turn_uses_current_observation_time(self):
        self.tick(500)
        self.tick(550)
        self.hold(550, 3000)
        self.assertEqual(self.bias_now()['t_ns'], NOW + self.t * MS)

    def test_cooldown_blocks_second_turn(self):
        self.tick(500)
        self.tick(550)
        self.hold(550, 3000)
        self.assertEqual(len(self.events), 1)
        self.tick(600)                                # 새 기준 550, 다시 25 늘었다
        self.hold(600, 5000)                          # 쿨다운 15초 안
        self.assertEqual(len(self.events), 1)
        self.hold(600, 10000)                         # 15초 지남
        self.assertEqual(len(self.events), 2)

    def test_waypoint_jump_moves_the_reference_without_a_turn(self):
        # 12-05 Head: 'Enter the mall.' 첫 경유 지점(10~15 M) 뒤 마커가 하역장 안 100~125 M로 옮겨 간다. 멀어짐이 아니다
        for m in (40, 30, 15, 10):
            self.tick(m)
        self.events.clear()
        self.hold(125, 10000)
        self.assertEqual([e[2]['reason'] for e in self.events], [])
        self.assertEqual((self.bias.stats()['ref_m'], self.bias.stats()['waypoint_jumps']), (125, 1))
        self.setUp()
        self.tick(25)                                   # 2 Hz 읽기가 10~15 M를 놓쳤다(37차 200.6초: 20 M 뒤 125 M)
        self.hold(125, 5000)
        self.assertEqual(self.events, [])
        self.tick(100)                                  # 새 기준 125에서 25 줄면 keep
        self.assertEqual([(e[2]['reason'], e[2]['m'], e[2]['ref_m']) for e in self.events], [('closer', 100, 125)])

    def test_jump_rule_needs_a_near_last_value_and_a_big_new_value(self):
        for name, before, after in (('from 60 M', 60, 125), ('to 75 M', 10, 75)):
            with self.subTest(name):
                self.setUp()
                self.tick(before)
                self.hold(after, 4000)
                self.assertEqual([e[2]['reason'] for e in self.events], ['farther'])
                self.assertEqual(self.bias.stats()['waypoint_jumps'], 0)

    def test_jump_seen_after_a_gap_without_route_still_counts(self):
        self.tick(10)
        self.hold(10, 1000, route=False)                # 경유 지점에서 경로가 안 보인 사이 마커가 옮겨 갔다
        self.hold(125, 5000)
        self.assertEqual(self.events, [])
        self.assertEqual(self.bias.stats()['waypoint_jumps'], 1)

    def test_jump_boundaries_objective_change_and_long_gap(self):
        cases = (('50 -> 80 jump', [(50, 100), (80, 4000)], [], 1),
                 ('51 -> 125 not', [(51, 100), (125, 4000)], ['farther'], 0),
                 ('50 -> 79 not', [(50, 100), (79, 4000)], ['farther'], 0))
        for name, steps, reasons, jumps in cases:
            with self.subTest(name):
                self.setUp()
                for m, ms in steps:
                    self.hold(m, ms)
                self.assertEqual([e[2]['reason'] for e in self.events], reasons)
                self.assertEqual(self.bias.stats()['waypoint_jumps'], jumps)
        self.setUp()
        self.tick(10, objective='A')
        self.hold(125, 4000, objective='B')             # 목표가 바뀌면 처음 값으로 다시 잡는다
        self.assertEqual((self.events, self.bias.stats()['waypoint_jumps']), ([], 0))
        self.setUp()
        self.tick(10)
        self.hold(10, 16000, combat=True)               # 전투로 16초 쉬었다: 그 사이 걸어서 멀어질 수 있다
        self.hold(125, 4000)
        self.assertEqual([e[2]['reason'] for e in self.events], ['farther'])
        self.assertEqual(self.bias.stats()['waypoint_jumps'], 0)

    def test_gradual_walk_away_still_turns(self):
        for m in (60, 70, 80, 90, 100):                 # 32차 20261205-103036 922~932초: 10 M씩 멀어졌다
            self.hold(m, 3000)
        self.assertEqual([(e[2]['reason'], e[2]['m'], e[2]['ref_m']) for e in self.events], [('farther', 100, 60)])   # 실행 기록과 같다
        self.assertEqual(self.bias.stats()['waypoint_jumps'], 0)

    def test_alternating_values_never_turn(self):
        self.tick(500)
        for i in range(100):                          # 10초 동안 매 틱 500/525
            self.tick(525 if i % 2 == 0 else 500)
        self.assertEqual(self.events, [])
        self.assertIsNone(self.bias_now())

    def test_recovering_before_hold_resets_worse_timer(self):
        self.tick(500)
        self.tick(525)
        self.hold(525, 2000)
        self.tick(510)                                # 25 미만으로 돌아왔다
        self.tick(535)                                # 다시 늘어남: 타이머를 새로 시작
        self.hold(535, 2000)
        self.assertEqual(self.events, [])

    # ---------------------------------------------------------- 문

    def test_each_gate_blocks_and_resets_the_timer(self):
        gates = [
            ('no obs', dict(obs=False)),
            ('menu state', dict(state='menu', belief_class='gameplay')),
            ('belief not gameplay', dict(belief_class='dialog')),
            ('forbidden', dict(forbidden=True)),
            ('combat', dict(combat=True)),
            ('route not visible', dict(route=False)),
            ('stale', dict(age_ms=5001)),
            ('no stable', dict(stable_m=None)),
        ]
        for label, over in gates:
            with self.subTest(label=label):
                self.setUp()
                self.tick(500)
                self.tick(550)                        # worse 시작
                self.hold(550, 2000)
                kw = dict(over)
                kw.setdefault('stable_m', 550)
                self.tick(**kw)                       # 문이 닫힌 틱: 타이머를 접는다
                self.hold(550, 2000)                  # 다시 열렸지만 2초뿐
                self.assertEqual(self.events, [])
                self.hold(550, 1500)                  # 처음 연 때부터 3초 넘음
                self.assertEqual(len(self.events), 1)

    def test_gate_blocks_keep_too(self):
        self.tick(500)
        self.tick(475, combat=True)
        self.tick(475, route=False)
        self.tick(475, age_ms=6000)
        self.tick(475, forbidden=True)
        self.assertEqual(self.events, [])

    def test_non_int_stable_blocks(self):
        for bad in (475.0, '475', True):
            with self.subTest(value=bad):
                self.setUp()
                self.tick(500)
                self.tick(bad)
                self.assertEqual(self.events, [])
        self.setUp()
        self.tick(500)
        self.bb.set('objective_dist', {'m': 475, 'stable_m': 475, 'stable_t_ns': None})
        self.bias.update(self.bb.snapshot(), NOW + self.t * MS, self.bb)
        self.assertEqual(self.events, [])

    # ---------------------------------------------------------- 다른 생산자

    def other(self, until_ms, src='slm') -> dict:
        return {'deg': 90.0, 't_ns': NOW, 'until_ns': NOW + until_ms * MS, 'src': src, 'id': 'slm:1'}

    def test_live_slm_bias_is_not_overwritten(self):
        self.tick(500)
        slm = self.other(60000)
        self.bb.set('route_bias', slm)
        self.tick(475)
        self.assertIs(self.bias_now(), slm)
        self.assertEqual(self.events, [])
        self.assertEqual(self.bias.stats()['yielded'], 1)
        self.tick(475)                                # 기준을 갱신했으니 매 틱 다시 시도하지 않는다
        self.assertEqual(self.bias.stats()['yielded'], 1)

    def test_yielded_turn_still_starts_the_cooldown(self):
        self.tick(500)
        self.tick(550)
        self.bb.set('route_bias', self.other(60000))
        self.hold(550, 3000)
        self.assertEqual(self.events, [])
        self.assertEqual(self.bias.stats()['yielded'], 1)
        self.tick(600)
        self.bb.set('route_bias', None)
        self.hold(600, 5000)                          # 쿨다운 15초가 아직 안 지났다
        self.assertEqual(self.events, [])

    def test_expired_slm_bias_is_replaced(self):
        self.tick(500)
        self.bb.set('route_bias', self.other(10))      # 이미 지난 until
        self.tick(475, dt_ms=500)
        self.assertEqual(self.bias_now()['src'], 'dist')
        self.assertEqual(len(self.events), 1)

    def test_own_live_bias_is_replaced_with_new_id(self):
        self.tick(500)
        self.tick(475)
        self.tick(450)
        self.assertEqual(self.bias_now()['id'], 'dist:2')
        self.assertEqual(self.bias.stats()['yielded'], 0)

    # ---------------------------------------------------------- 목표 바뀜, id

    def test_objective_change_resets_reference(self):
        self.tick(500, objective='quest:1')
        self.tick(550, objective='quest:1')
        self.hold(550, 1000, objective='quest:1')
        self.tick(300, objective='quest:2')            # 새 목표: 기준이 300이 된다(줄었다고 보지 않는다)
        self.assertEqual(self.events, [])
        self.assertEqual(self.bias.stats()['ref_m'], 300)
        self.hold(300, 5000, objective='quest:2')
        self.assertEqual(self.events, [])
        self.tick(275, objective='quest:2')
        self.assertEqual(len(self.events), 1)

    def test_ids_are_unique_and_one_emit_per_issue(self):
        self.tick(500)
        m = 500
        for _ in range(6):
            m -= 25
            self.tick(m)
        ids = [e[2]['id'] for e in self.events]
        self.assertEqual(ids, [f'dist:{i}' for i in range(1, 7)])
        self.assertEqual(len(set(ids)), 6)
        self.assertEqual({e[1] for e in self.events}, {'route_bias_set'})
        self.assertEqual(self.bias.stats()['issued'], 6)
        self.assertEqual(self.bias.stats()['keeps'], 6)

    def test_custom_params(self):
        card = BiasCard({'dist_bias': {'step_m': 10, 'worse_hold_ms': 500, 'keep_until_ms': 1000}}, {})
        self.bias = DistBias(card, lambda *a: self.events.append(a))
        self.tick(500)
        self.tick(490)
        self.assertEqual(self.bias_now()['until_ns'], NOW + self.t * MS + 1000 * MS)
        self.tick(500)
        self.hold(500, 600)
        self.assertEqual(self.bias_now()['deg'], 180.0)

    def test_bad_params_fall_back_to_defaults(self):
        card = BiasCard({'dist_bias': {'step_m': -1, 'worse_hold_ms': 'x', 'keep_until_ms': True}}, {})
        self.bias = DistBias(card, lambda *a: self.events.append(a))
        self.tick(500)
        self.tick(490)
        self.assertEqual(self.events, [])              # step 25 그대로
        self.tick(465)
        self.assertEqual(self.bias_now()['until_ns'], NOW + self.t * MS + 20000 * MS)

    def test_garbage_snap_does_not_raise(self):
        self.bias.update(None, NOW, self.bb)
        self.bias.update({}, NOW, self.bb)
        self.bias.update({'obs': object()}, NOW, self.bb)
        self.assertEqual(self.events, [])


if __name__ == '__main__':
    unittest.main()
