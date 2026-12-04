"""LoopHeading(mission_heading) 시험: 경로 끝 고리 판정, heading 편향 내기·ack·재전송, 성공·실패 판정, 후보 순서·기억.
카드·블랙보드는 가짜이고 시계는 직접 올린다. 시험: python -m unittest agent.tests.test_mission_heading"""
import unittest

from agent.contracts import Belief, Blackboard, Observation
from agent.runtime.mission_heading import LoopHeading, _normalize, loop_heading_enabled

MS = 1_000_000
NOW = 100_000 * MS


class HCard:
    """mission()·marker_dist()·quest_marker()가 있는 카드 대역."""

    def __init__(self, mission, marker_dist=None, quest_marker=None) -> None:
        self._mission, self._dist, self._marker = mission, marker_dist, quest_marker

    def mission(self):
        return self._mission

    def marker_dist(self):
        return self._dist

    def quest_marker(self):
        return self._marker


def card(section=None) -> HCard:
    return HCard({'loop_heading': {} if section is None else section}, {'hz': 2.0}, {'hfov_deg': 80})


class HeadingTest(unittest.TestCase):
    def setUp(self) -> None:
        self.make(None)

    def make(self, section) -> None:
        self.events = []
        self.bb = Blackboard({'belief': Belief('gameplay', 'gameplay', 0, 1, 1.0)})
        self.h = LoopHeading(card(section), lambda src, kind, data: self.events.append((src, kind, data)))
        self.t = 0                                    # ms
        self.n = 0                                    # route_end.n

    def now(self) -> int:
        return NOW + self.t * MS

    def tick(self, stable_m=500, dt_ms=100, end=False, seen=True, bearing=10.0, look=None, age_ms=0,
             state='gameplay', belief_class='gameplay', forbidden=False, combat=False, objective=None,
             obs=True) -> None:
        """시계를 dt_ms 올리고 한 틱 돌린다. end가 True면 route_end.n을 하나 올린다."""
        self.t += dt_ms
        now = self.now()
        self.bb.set('belief', Belief(belief_class, belief_class, 0, 1, 1.0))
        self.bb.set('forbidden', forbidden)
        if objective is not None:
            self.bb.set('objective', {'id': objective})
        if end:
            self.n += 1
            self.bb.set('route_end', {'t_ns': now, 'n': self.n})
        self.bb.set('objective_dist', None if stable_m is None else
                    {'m': stable_m, 'raw': '', 'valid': True, 't_ns': now, 'stable_m': stable_m,
                     'stable_t_ns': now - int(age_ms * MS), 'reads': 2})
        self.bb.set('obs', Observation(now, self.t, state, 1.0, {
            'combat': combat, 'marker_seen': seen, 'marker_bearing': bearing, 'marker_edge': 'none'}) if obs else None)
        self.h.update(self.bb.snapshot(), now, self.bb, last_look_ns=look)

    def hold(self, m, ms, **kw) -> None:
        for _ in range(ms // 100):
            self.tick(m, **kw)

    def ends(self, count, m=500, **kw) -> None:
        for _ in range(count):
            self.tick(m, end=True, **kw)

    def ack(self, applied=True, reason='ok', bias_id=None) -> None:
        bias_id = bias_id if bias_id is not None else self.bias()['id']
        self.bb.set('route_bias_ack', {'id': bias_id, 'applied': applied, 'reason': reason, 't_ns': self.now()})

    def bias(self):
        return self.bb.get('route_bias')

    def state(self) -> str:
        return self.h.stats()['state']

    def kinds(self):
        return [e[1] for e in self.events]

    def trying(self, m=500) -> None:
        """고리를 만들어 heading을 내고 ack를 받아 trying까지 간다."""
        self.ends(2, m)
        self.ack(True)
        self.tick(m)
        self.assertEqual(self.state(), 'trying')

    # ---------------------------------------------------------- 켜짐

    def test_enabled_needs_section_marker_dist_and_quest_marker(self):
        self.assertTrue(loop_heading_enabled(card()))
        self.assertFalse(loop_heading_enabled(HCard({'loop_heading': {}}, None, {'x': 1})))
        self.assertFalse(loop_heading_enabled(HCard({'loop_heading': {}}, {'hz': 2.0}, None)))
        self.assertFalse(loop_heading_enabled(HCard({'dist_bias': {}}, {'hz': 2.0}, {'x': 1})))
        self.assertFalse(loop_heading_enabled(HCard(None, {'hz': 2.0}, {'x': 1})))
        self.assertFalse(loop_heading_enabled(object()))

    # ---------------------------------------------------------- 고리 판정

    def test_two_ends_without_progress_make_a_loop(self):
        self.tick(500, seen=False)
        self.tick(500, end=True, seen=False)
        self.assertEqual(self.state(), 'idle')
        self.tick(490, end=True, seen=False)          # 25 M 아래 차이는 진전이 아니다
        self.assertEqual(self.state(), 'want')
        self.assertEqual(self.h.stats()['loops_seen'], 1)
        self.assertIsNone(self.bias())

    def test_one_end_is_not_a_loop(self):
        self.ends(1, seen=False)
        self.hold(500, 1000, seen=False)
        self.assertEqual(self.state(), 'idle')

    def test_ends_with_progress_do_not_count(self):
        self.ends(1, 500, seen=False)
        self.ends(1, 450, seen=False)                 # 50 M 가까워짐: 새 기준 450에서 다시 센다
        self.assertEqual(self.state(), 'idle')
        self.ends(1, 400, seen=False)
        self.assertEqual(self.state(), 'idle')
        self.ends(1, 400, seen=False)                 # 400에서 두 번째
        self.assertEqual(self.state(), 'want')

    def test_ends_outside_the_window_are_dropped(self):
        self.tick(500, end=True, seen=False)
        self.tick(500, dt_ms=181_000, end=True, seen=False)
        self.assertEqual(self.state(), 'idle')
        self.tick(500, dt_ms=170_000, end=True, seen=False)
        self.assertEqual(self.state(), 'want')

    def test_unknown_distance_ends_count(self):
        self.ends(2, 500, age_ms=6000, seen=False)    # 확정 거리가 낡았다
        self.assertEqual(self.state(), 'want')

    def test_stale_n_does_not_recount(self):
        self.ends(1, seen=False)
        self.hold(500, 2000, seen=False)              # n이 그대로면 끝이 아니다
        self.ends(1, seen=False)
        self.assertEqual(self.state(), 'want')
        self.assertEqual(self.h.stats()['loops_seen'], 1)

    # ---------------------------------------------------------- 내기

    def test_needs_marker_seen(self):
        self.ends(2, seen=False)
        self.assertEqual((self.state(), self.bias()), ('want', None))
        self.tick(500, seen=False)
        self.assertIsNone(self.bias())
        self.tick(500)
        self.assertEqual(self.bias()['id'], 'heading:1')
        self.assertEqual(self.state(), 'sent')

    def test_settles_after_the_last_look(self):
        self.ends(2, seen=False)
        nxt = lambda: self.now() + 100 * MS             # 다음 틱의 obs.t_ns
        self.tick(500, look=nxt() - 0)                   # 이 틱과 같은 시각에 돌렸다
        self.assertIsNone(self.bias())
        self.tick(500, look=nxt() - 50 * MS)
        self.assertIsNone(self.bias())
        self.tick(500, look=nxt() - 100 * MS)            # 딱 settle_ms 전: t_ns > look + 100 ms가 아니다
        self.assertIsNone(self.bias())
        self.tick(500, look=nxt() - 100 * MS - 1)
        self.assertIsNotNone(self.bias())

    def test_unknown_last_look_does_not_block(self):
        self.ends(2)
        self.assertIsNotNone(self.bias())

    def test_needs_fresh_distance(self):
        self.ends(2, age_ms=6000, seen=True)
        self.assertEqual((self.state(), self.bias()), ('want', None))
        self.tick(None)
        self.assertIsNone(self.bias())
        self.tick(500)
        self.assertIsNotNone(self.bias())

    def test_bias_shape_and_event(self):
        self.ends(2, 500, bearing=10.0)
        b, now = self.bias(), self.now()
        self.assertEqual(b, {'mode': 'heading', 'deg': -10.0, 't_ns': now, 'until_ns': now + 25000 * MS,
                             'src': 'loop_heading', 'id': 'heading:1'})
        self.assertEqual(self.events, [('mission', 'loop_heading_set', {
            'id': 'heading:1', 'deg': -10.0, 'offset': -20.0, 'marker_bearing': 10.0, 'm': 500, 'start_m': 500})])

    def test_deg_is_normalized(self):
        self.assertEqual([_normalize(x) for x in (-190, 190, 180, -180, 0, 540, -20.5)],
                         [170, -170, 180, 180, 0, 180, -20.5])
        self.ends(2, bearing=-170.0)
        self.assertEqual(self.bias()['deg'], 170.0)       # -170 + -20 = -190

    def test_overwrites_a_live_dist_bias(self):
        self.bb.set('route_bias', {'deg': 0.0, 't_ns': NOW, 'until_ns': NOW + 10**15, 'src': 'dist', 'id': 'dist:1'})
        self.ends(2)
        self.assertEqual(self.bias()['src'], 'loop_heading')

    # ---------------------------------------------------------- ack

    def test_applied_ack_marks_offset_tried_and_starts_judging(self):
        self.ends(2, 500)
        self.assertEqual(self.h.stats()['tried'], [])     # ack 전에는 기억하지 않는다
        self.ack(True)
        self.tick(490)
        self.assertEqual((self.state(), self.h.stats()['tried']), ('trying', [-20.0]))
        self.assertEqual(self.h._base_m, 490)             # ack 때의 신선한 거리가 기준

    def test_applied_ack_without_fresh_distance_uses_issue_distance(self):
        self.ends(2, 500)
        self.ack(True)
        self.tick(None)
        self.assertEqual((self.state(), self.h._base_m), ('trying', 500))

    def test_no_ack_keeps_offset_untried_and_resends_the_same_offset_after_until(self):
        self.ends(2)
        self.tick(500, dt_ms=24_000)
        self.assertEqual(self.state(), 'sent')
        self.tick(500, dt_ms=1000)                         # until 지남
        self.assertEqual((self.state(), self.h.stats()['tried']), ('want', []))
        self.tick(500, dt_ms=1000)
        self.assertEqual(self.bias()['id'], 'heading:2')
        self.assertEqual([e[2]['offset'] for e in self.events if e[1] == 'loop_heading_set'], [-20.0, -20.0])

    def test_rejected_ack_resends_the_same_offset_with_a_new_id(self):
        self.ends(2)
        self.ack(False, 'no_frame')
        self.tick(500)
        self.assertEqual(self.state(), 'want')
        self.assertEqual(self.h.stats()['tried'], [])
        self.tick(500, dt_ms=1000)
        self.assertEqual(self.bias()['id'], 'heading:2')
        self.assertEqual(self.events[-1][2]['offset'], -20.0)
        self.assertNotIn('loop_heading_result', self.kinds())

    def test_rejected_resend_waits_resend_ms(self):
        # 잎이 잠깐 못 받는 동안 몇 틱 만에 후보를 다 써 버리지 않는다
        self.ends(2)
        self.ack(False, 'no_frame')
        for _ in range(8):
            self.tick(500)                                  # 0.8초: 아직 다시 내지 않는다
        self.assertEqual(self.bias()['id'], 'heading:1')
        self.tick(500, dt_ms=300)
        self.assertEqual(self.bias()['id'], 'heading:2')

    def test_late_applied_ack_counts_as_not_applied(self):
        self.ends(2)
        self.tick(500, dt_ms=13_000)                        # 남은 시간 12초 < 25초의 절반
        self.ack(True)
        self.tick(500)
        self.assertEqual((self.state(), self.h.stats()['tried']), ('want', []))
        self.tick(500, dt_ms=1000)
        self.assertEqual((self.bias()['id'], self.events[-1][2]['offset']), ('heading:2', -20.0))

    def test_ack_for_another_id_is_ignored(self):
        self.ends(2)
        self.ack(True, bias_id='heading:99')
        self.tick(500)
        self.assertEqual(self.state(), 'sent')

    def test_no_judging_while_sent(self):
        self.ends(2, 500)
        self.tick(400)                                     # ack 없이 25 M 넘게 가까워졌다
        self.tick(400, end=True)
        self.assertEqual(self.state(), 'sent')
        self.assertNotIn('loop_heading_result', self.kinds())

    def test_resend_cap_marks_offset_tried_and_moves_on(self):
        self.make({'max_resend': 2})
        self.ends(2)                                       # 첫 번째 전송(-20)
        self.ack(False)
        self.tick(500)
        self.tick(500, dt_ms=1000)                                     # 두 번째 전송(-20)
        self.assertEqual(self.bias()['id'], 'heading:2')
        self.ack(False)
        self.tick(500)
        self.tick(500, dt_ms=1000)                                     # 상한: -20을 포기하고 20을 보낸다
        res = [e[2] for e in self.events if e[1] == 'loop_heading_result']
        self.assertEqual(res, [{'id': 'heading:2', 'ok': False, 'reason': 'unacked', 'm': None}])
        self.assertEqual(self.h.stats()['tried'], [-20.0])
        self.assertEqual((self.bias()['id'], self.events[-1][2]['offset']), ('heading:3', 20.0))
        self.assertEqual(self.h.stats()['failed'], 1)

    # ---------------------------------------------------------- 판정

    def test_closer_is_success_and_clears_memory(self):
        self.trying(500)
        self.tick(480)
        self.assertEqual(self.state(), 'trying')
        self.tick(475)
        self.assertEqual(self.events[-1], ('mission', 'loop_heading_result',
                                           {'id': 'heading:1', 'ok': True, 'reason': 'closer', 'm': 475}))
        self.assertEqual((self.state(), self.h.stats()['tried'], self.h.stats()['ok']), ('done', [], 1))
        self.hold(475, 1000)
        self.assertEqual(len(self.events), 2)              # 더 내지 않는다

    def test_a_new_loop_after_success_starts_from_scratch(self):
        self.trying(500)
        self.tick(475)
        self.ends(1, 475, seen=False)
        self.assertEqual(self.state(), 'done')
        self.ends(1, 475, seen=False)
        self.assertEqual(self.state(), 'want')
        self.assertEqual(self.h.stats()['loops_seen'], 2)
        self.tick(475)
        self.assertEqual((self.bias()['id'], self.events[-1][2]['offset']), ('heading:2', -20.0))   # 기억을 비웠다

    def test_farther_needs_the_hold(self):
        self.trying(500)
        self.tick(525)
        self.hold(525, 2800)
        self.assertEqual(self.state(), 'trying')
        self.tick(525, dt_ms=200)
        res = [e[2] for e in self.events if e[1] == 'loop_heading_result']
        self.assertEqual(res, [{'id': 'heading:1', 'ok': False, 'reason': 'farther', 'm': 525}])
        self.assertEqual(self.bias()['id'], 'heading:2')   # 다음 후보를 바로 낸다
        self.assertEqual(self.events[-1][2]['offset'], 20.0)

    def test_recovering_resets_the_farther_timer(self):
        self.trying(500)
        self.tick(525)
        self.hold(525, 2000)
        self.tick(510)
        self.tick(525)
        self.hold(525, 2000)
        self.assertEqual(self.state(), 'trying')

    def test_stale_distance_folds_the_farther_timer_and_never_succeeds(self):
        self.trying(500)
        self.tick(525)
        self.hold(525, 2000)
        self.tick(525, age_ms=6000)
        self.hold(525, 2000)
        self.assertEqual(self.state(), 'trying')
        self.tick(400, age_ms=6000)
        self.assertEqual(self.state(), 'trying')

    def test_a_new_end_while_trying_fails(self):
        self.trying(500)
        self.tick(500, end=True)
        res = [e[2] for e in self.events if e[1] == 'loop_heading_result']
        self.assertEqual([r['reason'] for r in res], ['end'])
        self.assertEqual((self.state(), self.h.stats()['failed']), ('sent', 1))   # 다음 후보를 이미 냈다
        self.assertEqual(self.events[-1][2]['offset'], 20.0)

    def test_success_wins_over_a_simultaneous_end(self):
        self.trying(500)
        self.tick(470, end=True)
        self.assertEqual([e[2]['reason'] for e in self.events if e[1] == 'loop_heading_result'], ['closer'])

    def test_timeout_fails(self):
        self.trying(500)
        self.tick(500, dt_ms=26_000)
        res = [e[2] for e in self.events if e[1] == 'loop_heading_result']
        self.assertEqual([r['reason'] for r in res], ['timeout'])
        self.assertEqual(self.bias()['id'], 'heading:2')

    def test_candidates_go_in_order_and_failed_offsets_are_remembered(self):
        self.make({'offsets_deg': [-20, 20, -60]})
        self.ends(2, bearing=0.0)
        order = [self.events[-1][2]['offset']]
        for _ in range(2):
            self.ack(True)
            self.tick(500, bearing=0.0)
            self.tick(500, end=True, bearing=0.0)          # 실패 -> 다음 후보
            order.append(self.events[-1][2]['offset'])
        self.assertEqual(order, [-20.0, 20.0, -60.0])
        self.assertEqual(self.h.stats()['tried'], [-20.0, 20.0])

    def test_exhausted_emits_once_and_stops(self):
        self.make({'offsets_deg': [-20]})
        self.trying(500)
        self.tick(500, end=True)                           # 실패, 후보 없음
        self.assertEqual(self.state(), 'exhausted')
        ex = [e for e in self.events if e[1] == 'loop_heading_exhausted']
        self.assertEqual(ex, [('mission', 'loop_heading_exhausted', {'tried': [-20.0], 'loops': 1, 'start_m': 500})])
        self.hold(500, 2000)
        self.ends(3)
        self.assertEqual(len([e for e in self.events if e[1] == 'loop_heading_exhausted']), 1)
        self.assertEqual(self.h.stats()['issued'], 1)

    # ---------------------------------------------------------- 목표 바뀜

    def test_objective_change_resets_everything(self):
        self.make({'offsets_deg': [-20]})
        self.tick(500, objective='q1')
        self.ends(2, objective='q1')
        self.ack(True)
        self.tick(500, objective='q1')
        self.tick(500, end=True, objective='q1')           # 실패 -> exhausted
        self.assertEqual(self.state(), 'exhausted')
        self.tick(500, objective='q2')
        self.assertEqual((self.state(), self.h.stats()['tried']), ('idle', []))
        self.ends(1, objective='q2', seen=False)           # 이전 목표의 끝은 세지 않았다
        self.assertEqual(self.state(), 'idle')
        self.ends(1, objective='q2')
        self.assertEqual(self.bias()['id'], 'heading:2')
        self.assertEqual(self.events[-1][2]['offset'], -20.0)

    # ---------------------------------------------------------- 문

    def test_each_gate_blocks(self):
        gates = [
            ('no obs', dict(obs=False)),
            ('menu state', dict(state='menu')),
            ('belief not gameplay', dict(belief_class='dialog')),
            ('forbidden', dict(forbidden=True)),
            ('combat', dict(combat=True)),
        ]
        for label, over in gates:
            with self.subTest(label=label):
                self.make(None)
                self.tick(500)
                self.ends(2, **over)
                self.assertEqual((self.state(), self.bias(), self.events), ('idle', None, []))

    def test_gate_closed_while_trying_freezes_judging(self):
        self.trying(500)
        self.tick(525)
        self.hold(525, 2000)
        self.tick(525, combat=True)                        # 문이 닫힌 틱: 타이머를 접는다
        self.hold(525, 2000)
        self.assertEqual(self.state(), 'trying')
        self.tick(400, combat=True)
        self.assertEqual(self.state(), 'trying')

    def test_route_not_visible_is_not_required(self):
        self.ends(2)
        self.assertIsNotNone(self.bias())

    # ---------------------------------------------------------- 매개변수·안전

    def test_custom_params(self):
        self.make({'offsets_deg': [30, -30], 'loops': 3, 'heading_ms': 1000, 'step_m': 10})
        self.ends(2, seen=False)
        self.assertEqual(self.state(), 'idle')
        self.ends(1)
        b = self.bias()
        self.assertEqual((b['deg'], b['until_ns']), (40.0, self.now() + 1000 * MS))
        self.ack(True)
        self.tick(500)
        self.tick(490)                                     # step 10
        self.assertEqual(self.state(), 'done')

    def test_bad_params_fall_back_to_defaults(self):
        for bad in ({'offsets_deg': []}, {'offsets_deg': [200]}, {'offsets_deg': 'x'}, {'offsets_deg': [float('nan')]},
                    {'loops': 0, 'step_m': -1, 'heading_ms': True, 'max_resend': 'x'}):
            with self.subTest(bad=bad):
                self.make(bad)
                self.ends(2, bearing=0.0)
                self.assertEqual(self.bias()['deg'], -20.0)
                self.assertEqual(self.bias()['until_ns'], self.now() + 25000 * MS)

    def test_bad_route_end_is_ignored(self):
        for bad in ('x', {'n': 'a'}, {'n': True}, {'t_ns': 1}, None):
            self.bb.set('route_end', bad)
            self.tick(500)
        self.assertEqual((self.state(), self.events), ('idle', []))

    def test_garbage_snap_does_not_raise(self):
        self.h.update(None, NOW, self.bb)
        self.h.update({}, NOW, self.bb)
        self.h.update({'obs': object()}, NOW, self.bb)
        self.assertEqual(self.events, [])

    def test_ids_are_unique_across_resends_and_objectives(self):
        self.ends(2)
        self.ack(False)
        self.tick(500)
        self.tick(500, dt_ms=1000)
        self.tick(500, objective='q9')
        self.ends(2, objective='q9')
        ids = [e[2]['id'] for e in self.events if e[1] == 'loop_heading_set']
        self.assertEqual(ids, ['heading:1', 'heading:2', 'heading:3'])


if __name__ == '__main__':
    unittest.main()
