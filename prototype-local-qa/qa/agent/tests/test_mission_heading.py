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
             obs=True, edge='none') -> None:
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
            'combat': combat, 'marker_seen': seen, 'marker_bearing': bearing, 'marker_edge': edge}) if obs else None)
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

    def walk(self, m=500, ms=10_000, **kw) -> None:
        """trying에서 min_walk_ms(10초)만큼 게임 화면으로 걷는다(heading이 살아 있다)."""
        self.hold(m, ms, **kw)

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
        self.make({'stall_ms': 10 ** 9})              # 고리 조건만 본다(거리 정체로는 시작하지 않게)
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
        self.assertEqual(self.h._ref_m, 490)              # ack 때까지의 에피소드 최저가 기준

    def test_applied_ack_without_fresh_distance_uses_issue_distance(self):
        self.ends(2, 500)
        self.ack(True)
        self.tick(None)
        self.assertEqual((self.state(), self.h._ref_m), ('trying', 500))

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
        self.tick(575)
        self.hold(575, 2800)
        self.assertEqual(self.state(), 'trying')
        self.tick(575, dt_ms=200)
        res = [e[2] for e in self.events if e[1] == 'loop_heading_result']
        self.assertEqual(res, [{'id': 'heading:1', 'ok': False, 'reason': 'farther', 'm': 575}])
        self.assertEqual(self.bias()['id'], 'heading:2')   # 다음 후보를 바로 낸다
        self.assertEqual(self.events[-1][2]['offset'], 20.0)

    def test_recovering_resets_the_farther_timer(self):
        self.trying(500)
        self.tick(575)
        self.hold(575, 2000)
        self.tick(550)
        self.tick(575)
        self.hold(575, 2000)
        self.assertEqual(self.state(), 'trying')

    def test_stale_distance_folds_the_farther_timer_and_never_succeeds(self):
        self.trying(500)
        self.tick(575)
        self.hold(575, 2000)
        self.tick(575, age_ms=6000)
        self.hold(575, 2000)
        self.assertEqual(self.state(), 'trying')
        self.tick(400, age_ms=6000)
        self.assertEqual(self.state(), 'trying')

    def test_a_new_end_while_trying_fails(self):
        self.trying(500)
        self.walk()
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
        self.hold(500, 25_100)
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
            self.walk(bearing=0.0)
            self.tick(500, end=True, bearing=0.0)          # 실패 -> 다음 후보
            order.append(self.events[-1][2]['offset'])
        self.assertEqual(order, [-20.0, 20.0, -60.0])
        self.assertEqual(self.h.stats()['tried'], [-20.0, 20.0])

    def test_exhausted_emits_once_and_stops(self):
        self.make({'offsets_deg': [-20]})
        self.trying(500)
        self.walk()
        self.tick(500, end=True)                           # 실패, 후보 없음
        self.assertEqual(self.state(), 'exhausted')
        ex = [e for e in self.events if e[1] == 'loop_heading_exhausted']
        self.assertEqual(ex, [('mission', 'loop_heading_exhausted', {'tried': [-20.0], 'loops': 1, 'start_m': 500})])
        self.hold(500, 2000)
        self.ends(3)
        self.assertEqual(len([e for e in self.events if e[1] == 'loop_heading_exhausted']), 1)
        self.assertEqual(self.h.stats()['issued'], 1)

    # ---------------------------------------------------------- 다시 무장 (20차 20261205-065130)

    def exhaust(self, section=None):
        """후보 하나(-20)를 timeout 실패로 써서 exhausted로 간다."""
        self.make(dict({'offsets_deg': [-20]}, **(section or {})))
        self.trying(500)
        while self.state() != 'exhausted' and self.t < 60_000:
            self.tick(500)                                 # timeout 실패 틱에 다음 후보가 없어 소진된다
        self.assertEqual((self.state(), self.h.stats()['exhausted']), ('exhausted', 1))

    def rearms(self):
        return [e[2] for e in self.events if e[1] == 'loop_heading_rearm']

    def test_exhausted_rearms_after_the_reset_time(self):
        self.exhaust()
        self.hold(500, 119_900)
        self.assertEqual((self.state(), self.rearms()), ('exhausted', []))
        self.tick(500)
        self.assertEqual(self.rearms(), [{'cause': 'time', 'after_ms': 120000, 'ends': 0, 'tried': [-20.0], 'exhausted': 1}])
        self.assertEqual((self.state(), self.h.stats()['tried'], self.h.stats()['exhausted']), ('idle', [], 1))
        self.ends(2)                                       # 새 에피소드: 고리를 다시 세어 같은 오프셋을 다시 낸다
        sets = [e[2] for e in self.events if e[1] == 'loop_heading_set']
        self.assertEqual([s['offset'] for s in sets], [-20.0, -20.0])

    def test_exhausted_rearms_after_enough_route_ends_and_counts_the_last_one(self):
        self.exhaust()
        self.ends(3)
        self.assertEqual(self.state(), 'exhausted')
        self.ends(1)                                       # 넷째 끝: 다시 무장하고 새 에피소드의 첫 끝으로 센다
        self.assertEqual([(r['cause'], r['ends']) for r in self.rearms()], [('ends', 4)])
        self.assertEqual((self.state(), len(self.h._ends)), ('idle', 1))
        self.ends(1)
        self.assertEqual(self.state(), 'sent')

    def test_rearm_values_from_card_and_the_count_survives(self):
        self.exhaust({'exhausted_reset_ms': 5000, 'exhausted_reset_ends': 2})
        self.hold(500, 5_000)
        self.assertEqual([r['cause'] for r in self.rearms()], ['time'])
        self.ends(2)
        self.ack(True)
        self.tick(500)
        self.hold(500, 25_000)                             # 다시 소진
        self.assertEqual((self.state(), self.h.stats()['exhausted']), ('exhausted', 2))
        self.ends(2)
        self.assertEqual([(r['cause'], r['exhausted']) for r in self.rearms()], [('time', 1), ('ends', 2)])

    def test_rearm_time_runs_while_not_in_gameplay(self):
        self.exhaust()
        self.hold(500, 120_000, state='menu', belief_class='menu')   # 게이트가 닫혀 있는 동안은 보지 않는다
        self.assertEqual(self.rearms(), [])
        self.tick(500)                                     # 게임 화면으로 돌아온 첫 틱
        self.assertEqual([r['cause'] for r in self.rearms()], ['time'])

    # ---------------------------------------------------------- 거리 정체 (23차 20261205-074714)

    def stalls(self):
        return [e[2] for e in self.events if e[1] == 'loop_heading_stall']

    def until_sent(self, m=500, limit_ms=200_000, **kw) -> int:
        """state가 sent가 될 때까지 100 ms씩 돌리고 걸린 시간(ms)을 돌려준다."""
        t0 = self.t
        while self.state() != 'sent' and self.t - t0 < limit_ms:
            self.tick(m, **kw)
        self.assertEqual(self.state(), 'sent')
        return self.t - t0

    def test_distance_stall_starts_an_episode_without_route_ends(self):
        self.hold(500, 75_000)
        self.assertEqual((self.state(), self.stalls()), ('idle', []))
        self.tick(500)                                     # 75초: 같은 틱에 마커 방위 + 첫 오프셋을 낸다
        self.assertEqual(self.stalls(), [{'stall_ms': 75000, 'min_m': 500, 'm': 500}])
        self.assertEqual(self.state(), 'sent')
        sets = [e[2] for e in self.events if e[1] == 'loop_heading_set']
        self.assertEqual([(s['offset'], s['start_m']) for s in sets], [(-20.0, 500)])
        self.assertEqual((self.h.stats()['stalls'], self.h.stats()['loops_seen']), (1, 0))

    def test_lower_minimum_restarts_the_stall_clock(self):
        self.hold(500, 60_000)
        self.hold(475, 60_000)                             # 새 최저: 여기서 다시 잰다
        self.hold(500, 15_000)                             # 띠 경계 깜빡임은 최저를 올리지 않는다
        self.assertEqual(self.state(), 'idle')
        self.tick(500)
        self.assertEqual(self.stalls(), [{'stall_ms': 75000, 'min_m': 475, 'm': 500}])
        self.assertEqual(self.h.stats()['ep_min_m'], 475)

    def test_stall_needs_a_confirmed_distance(self):
        self.hold(None, 200_000)
        self.assertEqual((self.state(), self.stalls()), ('idle', []))

    def test_stale_distance_keeps_the_clock_running(self):
        self.tick(500)
        self.hold(500, 75_000, age_ms=6000)                # 마커가 안 보여 확정값이 낡아도 최저는 안 내려갔다
        self.assertEqual(self.stalls(), [{'stall_ms': 75000, 'min_m': 500, 'm': None}])
        self.assertEqual(self.state(), 'want')             # 오프셋은 신선한 거리가 있어야 낸다
        self.tick(500)
        self.assertEqual(self.state(), 'sent')

    def test_stall_time_counts_only_in_gameplay_out_of_combat(self):
        self.hold(500, 50_000)
        self.hold(500, 60_000, state='menu', belief_class='menu')
        self.hold(500, 30_000, combat=True)
        self.assertEqual(self.h.stats()['stall_ms'], 49_900)
        self.hold(500, 25_100)                             # 돌아온 첫 틱은 시간을 더하지 않는다
        self.assertEqual(self.state(), 'idle')
        self.tick(500)
        self.assertEqual(self.state(), 'sent')

    def test_success_restarts_the_stall_clock(self):
        self.hold(500, 75_100)
        self.ack(True)
        self.tick(500)
        self.tick(475)                                     # ep_min 500 - 25: 성공
        self.assertEqual((self.state(), self.h.stats()['stall_ms']), ('done', 0))
        self.assertEqual(self.until_sent(475), 75_000)
        self.assertEqual([s['min_m'] for s in self.stalls()], [500, 475])

    def test_route_end_loop_still_starts_first_and_no_stall_during_the_episode(self):
        self.hold(500, 30_000)
        self.ends(2)
        self.assertEqual(self.state(), 'sent')
        self.ack(True)
        self.hold(500, 60_000)                             # 시도 중(timeout 실패 뒤 다음 오프셋)에는 정체로 시작하지 않는다
        self.assertEqual((self.stalls(), self.h.stats()['loops_seen']), ([], 1))

    def test_after_exhaust_and_rearm_a_full_stall_is_needed_again(self):
        self.make({'offsets_deg': [-20]})
        self.hold(500, 75_100)
        self.ack(True)
        self.hold(500, 25_000)                             # timeout 실패, 후보가 없어 소진
        self.assertEqual(self.state(), 'exhausted')
        self.hold(500, 120_000)
        self.assertEqual([r['cause'] for r in self.rearms()], ['time'])
        self.assertEqual(self.state(), 'idle')
        self.assertGreaterEqual(self.until_sent(), 74_800)
        sets = [e[2] for e in self.events if e[1] == 'loop_heading_set']
        self.assertEqual([s['offset'] for s in sets], [-20.0, -20.0])
        self.assertEqual(self.h.stats()['stalls'], 2)

    def test_stall_ms_from_card(self):
        self.make({'stall_ms': 5000})
        self.hold(500, 5_000)
        self.assertEqual(self.state(), 'idle')
        self.tick(500)
        self.assertEqual([s['stall_ms'] for s in self.stalls()], [5000])

    def test_no_stall_near_the_target(self):
        # 24차(20261205-080558) 315초 뒤: NPC 앞 70·60·50 M에서 서서 대화를 기다린다. heading이 NPC에게서 떼어 놓으면 안 된다
        self.hold(70, 1_000)
        self.hold(50, 200_000)
        self.hold(50, 100_000, age_ms=6000)                # 대화 겹침 화면에서 마커가 가려져 거리가 낡아도 마지막 값이 가깝다
        self.hold(None, 100_000)
        self.assertEqual((self.state(), self.stalls(), self.h.stats()['stall_ms']), ('idle', [], 0))

    def test_moving_away_from_near_starts_a_fresh_stall(self):
        self.hold(60, 100_000)
        self.hold(300, 74_900)                             # 100 M 넘게 멀어졌다: 여기서부터 75초
        self.assertEqual((self.state(), self.stalls()), ('idle', []))
        self.tick(300)
        self.assertEqual(self.stalls(), [{'stall_ms': 75000, 'min_m': 60, 'm': 300}])

    def test_route_end_loops_near_the_target_start_nothing(self):
        # 목표 근처에서는 경로가 끝나는 게 정상이다(24차 20261205-080558 10~45 M): 같은 거리로 두 번 끝나도 heading을 내지 않는다
        self.ends(4, 80)
        self.ends(2, 80, age_ms=6000)                      # 거리가 낡아도 마지막 값이 가깝다
        self.assertEqual((self.state(), self.h.stats()['loops_seen'], self.bias()), ('idle', 0, None))
        self.ends(2, 150)                                  # 멀어지면 다시 센다
        self.assertEqual((self.state(), self.h.stats()['loops_seen']), ('sent', 1))

    def test_stall_near_m_from_card(self):
        self.make({'stall_near_m': 40})
        self.hold(50, 75_000)
        self.tick(50)
        self.assertEqual([s['min_m'] for s in self.stalls()], [50])

    def test_objective_change_restarts_the_stall_clock(self):
        self.hold(500, 60_000, objective='a')
        self.tick(900, objective='b')                      # 문구가 바뀌고 거리가 크게 뛰었다: 새 목표
        self.hold(900, 60_000, objective='b')
        self.assertEqual((self.state(), self.stalls()), ('idle', []))
        self.until_sent(900, objective='b')
        self.assertEqual([s['min_m'] for s in self.stalls()], [900])

    # ---------------------------------------------------------- 중단·걸은 시간 (18차 20261205-061625)

    def end_heading(self, reason, t_ms=None, bias_id=None) -> None:
        """route 잎이 heading을 끝냈다고 bb.route_heading_end에 쓴다."""
        bias_id = bias_id if bias_id is not None else self.bias()['id']
        t = self.now() if t_ms is None else NOW + t_ms * MS
        self.bb.set('route_heading_end', {'id': bias_id, 'reason': reason, 'ms': 0, 't_ns': t})

    def results(self):
        return [e[2] for e in self.events if e[1] == 'loop_heading_result']

    def retries(self):
        return [e[2] for e in self.events if e[1] == 'loop_heading_retry']

    def test_halted_heading_is_not_a_try_and_the_same_offset_is_reissued(self):
        self.trying(500)
        self.walk(ms=16_000)                               # 18차 heading:1: 16.5초 걷고 cutscene 오분류로 halted
        self.end_heading('halted')
        self.tick(500)
        self.assertEqual(self.results(), [])
        r = self.retries()
        self.assertEqual([(x['id'], x['offset'], x['cause'], x['n']) for x in r], [('heading:1', -20.0, 'halted', 1)])
        self.assertGreaterEqual(r[0]['walk_ms'], 15_000)
        self.assertEqual((self.state(), self.h.stats()['tried'], self.h.stats()['failed']), ('want', [], 0))
        self.tick(500, dt_ms=500)
        self.assertEqual(self.state(), 'want')             # resend_ms(1초)를 기다린다
        self.tick(500, dt_ms=600)
        self.assertEqual((self.bias()['id'], self.events[-1][2]['offset']), ('heading:2', -20.0))
        self.assertEqual(self.h.stats()['retries'], 1)

    def test_lost_and_new_bias_are_interruptions_too(self):
        for reason in ('lost', 'new_bias'):
            self.make(None)
            self.trying(500)
            self.end_heading(reason)
            self.tick(500)
            self.assertEqual(self.retries()[0]['cause'], reason)
            self.assertEqual(self.results(), [])

    def test_halt_seen_after_until_still_counts_by_its_own_time(self):
        # 오분류 동안(게임 화면 아님)에는 생산자가 멈춘다. 돌아왔을 때 until이 지났어도 끝난 시각이 until 전이면 중단이다
        self.trying(500)
        self.walk(ms=12_000)
        self.end_heading('halted')
        halted_at = self.t
        self.hold(500, 30_000, belief_class='cutscene')
        self.end_heading('halted', t_ms=halted_at)
        self.tick(500)
        self.assertEqual([x['cause'] for x in self.retries()], ['halted'])
        self.assertEqual(self.results(), [])

    def test_until_end_is_normal_and_a_full_walk_times_out(self):
        self.trying(500)
        self.hold(500, 24_900)
        self.end_heading('until')
        self.hold(500, 300)
        self.assertEqual([r['reason'] for r in self.results()], ['timeout'])
        self.assertEqual(self.retries(), [])

    def test_end_for_another_id_is_ignored(self):
        self.trying(500)
        self.end_heading('halted', bias_id='heading:99')
        self.tick(500)
        self.assertEqual((self.retries(), self.state()), ([], 'trying'))

    def test_short_walk_timeout_is_an_interruption(self):
        self.trying(500)
        self.walk(ms=5_000)
        self.hold(500, 21_000, belief_class='cutscene')    # 오분류 구간: 걸은 시간에 넣지 않는다
        self.tick(500)
        self.assertEqual([(x['cause'], x['n']) for x in self.retries()], [('timeout', 1)])
        self.assertLess(self.retries()[0]['walk_ms'], 6_000)
        self.assertEqual(self.results(), [])

    def test_short_walk_end_is_an_interruption(self):
        self.trying(500)
        self.walk(ms=3_000)
        self.tick(500, end=True)
        self.assertEqual([x['cause'] for x in self.retries()], ['end'])
        self.assertEqual(self.h.stats()['failed'], 0)

    def test_walk_stops_counting_after_the_heading_ended(self):
        self.trying(500)
        self.walk(ms=4_000)
        self.end_heading('released')                       # 정상 종료: 그 뒤는 heading으로 걸은 것이 아니다
        self.hold(500, 22_000)
        self.assertEqual([x['cause'] for x in self.retries()], ['timeout'])
        self.assertLess(self.retries()[0]['walk_ms'], 5_000)

    def test_too_many_interruptions_count_as_a_failed_try(self):
        self.make({'offsets_deg': [-20, 20], 'max_interrupts': 2})
        self.trying(500)
        for _ in range(3):
            self.end_heading('halted')
            self.tick(500)
            self.tick(500, dt_ms=1100)                     # 같은 오프셋을 다시 낸다(마지막은 다음 후보)
            self.ack(True)
            self.tick(500)
        self.assertEqual([x['n'] for x in self.retries()], [1, 2])     # 마지막 중단은 retry 없이 실패
        self.assertEqual([r['reason'] for r in self.results()], ['interrupted'])
        offsets = [e[2]['offset'] for e in self.events if e[1] == 'loop_heading_set']
        self.assertEqual(offsets, [-20.0, -20.0, -20.0, 20.0])
        self.assertEqual(self.h.stats()['tried'], [-20.0, 20.0])

    def test_halt_after_until_is_a_normal_timeout(self):
        self.trying(500)
        self.hold(500, 25_100)
        self.end_heading('halted')                         # until 뒤에 끝났다(18차 heading:9, 25.3초)
        self.tick(500)
        self.assertEqual([r['reason'] for r in self.results()], ['timeout'])
        self.assertEqual(self.retries(), [])

    def test_success_wins_over_a_simultaneous_halt(self):
        self.trying(500)
        self.walk(ms=3_000)
        self.end_heading('halted')
        self.tick(475)
        self.assertEqual([r['reason'] for r in self.results()], ['closer'])
        self.assertEqual(self.retries(), [])

    def test_end_without_t_ns_uses_now(self):
        self.trying(500)
        self.bb.set('route_heading_end', {'id': self.bias()['id'], 'reason': 'lost', 'ms': 0})
        self.tick(500)
        self.assertEqual([x['cause'] for x in self.retries()], ['lost'])

    def test_success_clears_interruption_counts(self):
        self.trying(500)
        self.end_heading('halted')
        self.tick(500)
        self.tick(500, dt_ms=1100)
        self.ack(True)
        self.tick(500)
        self.tick(475)
        self.assertEqual((self.state(), self.h._interrupts), ('done', {}))

    def test_min_walk_is_capped_at_half_the_heading(self):
        self.make({'heading_ms': 8000, 'min_walk_ms': 10000})
        self.assertEqual(self.h._min_walk_ms, 4000)
        self.trying(500)
        self.hold(500, 8_100)
        self.assertEqual([r['reason'] for r in self.results()], ['timeout'])

    # ---------------------------------------------------------- 찾기 (마커가 가장자리)

    def seeks(self):
        return [e[2] for e in self.events if e[1] == 'loop_heading_seek']

    def test_edge_marker_issues_a_seek_turn_not_an_offset(self):
        # 18차 heading:1·8: behind -180에 -20을 더해 160도로 돌았다
        for edge, bearing, deg in (('right', 90.0, 60.0), ('left', -90.0, -60.0),
                                   ('behind', -180.0, -150.0), ('behind', 180.0, 150.0)):
            with self.subTest(edge=edge, bearing=bearing):
                self.make(None)
                self.ends(2, edge=edge, bearing=bearing)
                b = self.bias()
                self.assertEqual((b['mode'], b['deg'], b['src']), ('heading', deg, 'loop_heading'))
                self.assertEqual(b['until_ns'] - self.now(), 2000 * MS)
                self.assertEqual([(s['edge'], s['deg'], s['turned_deg']) for s in self.seeks()], [(edge, deg, 0.0)])
                self.assertEqual([e for e in self.events if e[1] == 'loop_heading_set'], [])
                self.assertEqual(self.state(), 'seek_sent')

    def test_seek_is_not_an_offset_try_and_the_offset_follows_once_on_screen(self):
        self.ends(2, edge='right', bearing=90.0)
        self.ack(True)
        self.tick(500, edge='right', bearing=90.0)
        self.assertEqual(self.state(), 'seeking')
        self.tick(500, bearing=25.0)                                  # 받아들여진 지 100 ms: 아직 가라앉지 않았다
        self.assertEqual(self.state(), 'seeking')
        self.tick(500, bearing=25.0)                                  # 가라앉은 프레임에서 화면 안: 같은 틱에 오프셋
        self.assertEqual(self.state(), 'sent')
        sets = [e[2] for e in self.events if e[1] == 'loop_heading_set']
        self.assertEqual([(s['offset'], s['deg'], s['marker_bearing']) for s in sets], [(-20.0, 5.0, 25.0)])
        self.assertEqual((self.h.stats()['tried'], self.h.stats()['failed']), ([], 0))
        self.assertEqual(self.h._seek_turned, 0.0)                    # 찾았으니 비운다

    def test_seek_ends_early_when_the_leaf_ends_it(self):
        self.ends(2, edge='left', bearing=-90.0)
        self.ack(True)
        self.tick(500, edge='left', bearing=-90.0)
        self.bb.set('route_heading_end', {'id': self.bias()['id'], 'reason': 'halted', 'ms': 300, 't_ns': self.now()})
        self.tick(500, edge='left', bearing=-90.0)                    # 잎이 끝냈다: 다시 보고 아직 가장자리라 다음 찾기
        self.assertEqual((self.state(), len(self.seeks())), ('seek_sent', 2))
        self.assertEqual(self.h.stats()['retries'], 0)

    def test_seek_until_falls_back_to_looking_again(self):
        self.ends(2, edge='right', bearing=90.0)
        self.ack(True)
        self.tick(500, edge='right', bearing=90.0)
        self.tick(500, dt_ms=2000, seen=False)                        # 도는 동안 마커를 못 봤고 until이 지났다
        self.assertEqual((self.state(), len(self.seeks())), ('want', 1))
        self.tick(500, edge='right', bearing=90.0)
        self.assertEqual(len(self.seeks()), 2)

    def test_seek_turns_accumulate_before_the_leaf_turns_back(self):
        # 리뷰 P1: until 뒤에는 route 잎이 선 쪽으로 시점을 되돌린다. 다음 찾기는 그 전에 나가야 각도가 쌓인다.
        self.ends(2, edge='right', bearing=90.0)
        for _ in range(3):
            until = self.bias()['until_ns']
            self.seek_round()
            self.assertLess(self.now(), until)                        # 앞 찾기의 until 전에 다음 찾기를 냈다
        self.assertEqual([s['turned_deg'] for s in self.seeks()], [0.0, 60.0, 120.0, 180.0])

    def test_seek_needs_no_distance_and_ignores_unknown_edges(self):
        self.ends(2, None, edge='right', bearing=90.0)                # 거리 없음(리뷰 P2)
        self.assertEqual(len(self.seeks()), 1)
        self.make(None)
        self.ends(2, edge='top', bearing=90.0)                        # 모르는 edge 값(리뷰 P3)
        self.assertEqual((self.seeks(), self.state(), self.bias()), ([], 'want', None))

    def test_seek_angles_are_clamped_to_180(self):
        self.make({'seek_deg': 200, 'seek_behind_deg': 270})
        self.ends(2, edge='behind', bearing=180.0)
        self.assertEqual(self.bias()['deg'], 180.0)

    def test_rejected_seek_waits_and_does_not_count_the_turn(self):
        self.ends(2, edge='right', bearing=90.0)
        self.ack(False, reason='no_frame')
        self.tick(500, edge='right', bearing=90.0)
        self.assertEqual((self.state(), self.h._seek_turned), ('want', 0.0))
        self.tick(500, edge='right', bearing=90.0)
        self.assertEqual(len(self.seeks()), 1)                        # resend_ms 전
        self.tick(500, dt_ms=1000, edge='right', bearing=90.0)
        self.assertEqual(len(self.seeks()), 2)

    def seek_round(self, edge='right', bearing=90.0):
        """찾기를 받아들이고, 가라앉은 프레임(200 ms 뒤)에서 아직 가장자리면 until 전에 다음 찾기를 낸다."""
        self.ack(True)
        self.tick(500, edge=edge, bearing=bearing)
        self.tick(500, dt_ms=200, edge=edge, bearing=bearing)

    def test_a_full_turn_without_finding_gives_up_the_episode(self):
        self.ends(2, edge='right', bearing=90.0)
        for _ in range(6):                                            # 60도 x 6 = 360도
            self.seek_round()
        un = [e[2] for e in self.events if e[1] == 'loop_heading_unseen']
        self.assertEqual(un, [{'edge': 'right', 'turned_deg': 360.0, 'sends': 6, 'start_m': 500}])
        self.assertEqual((self.state(), self.h.stats()['unseen'], self.h.stats()['tried']), ('idle', 1, []))
        self.assertEqual(len(self.seeks()), 6)
        self.hold(500, 2000, edge='right', bearing=90.0)
        self.assertEqual(len(self.seeks()), 6)                        # 포기한 뒤에는 새 고리 전까지 내지 않는다
        self.ends(2, edge='right', bearing=90.0)                      # 새 고리는 처음부터
        self.assertEqual(len(self.seeks()), 7)

    def test_behind_turns_count_toward_the_full_turn_faster(self):
        self.ends(2, edge='behind', bearing=180.0)
        for _ in range(3):                                            # 150 x 3 = 450 >= 360
            self.seek_round(edge='behind', bearing=180.0)
        self.assertEqual(self.h.stats()['unseen'], 1)
        self.assertEqual(len(self.seeks()), 3)

    def test_unacked_seeks_are_capped(self):
        self.make({'seek_max_sends': 3})
        self.ends(2, edge='right', bearing=90.0)
        for _ in range(3):
            self.tick(500, dt_ms=2000, edge='right', bearing=90.0)    # ack 없이 until
            self.tick(500, dt_ms=1000, edge='right', bearing=90.0)
        self.assertEqual(self.h.stats()['unseen'], 1)
        self.assertEqual(self.h._seek_turned, 0.0)

    def test_seek_needs_settle_after_the_last_look(self):
        self.ends(1, edge='right', bearing=90.0)
        self.tick(500, end=True, edge='right', bearing=90.0, look=self.now() + 50 * MS)   # 이 틱 관측 50 ms 전에 돌렸다
        self.assertEqual((self.state(), self.seeks()), ('want', []))
        self.tick(500, edge='right', bearing=90.0, look=self.now() - 100 * MS)
        self.assertEqual(len(self.seeks()), 1)

    def test_seek_params_from_card(self):
        self.make({'seek_deg': 45, 'seek_ms': 1500})
        self.ends(2, edge='left', bearing=-90.0)
        self.assertEqual((self.bias()['deg'], self.bias()['until_ns'] - self.now()), (-45.0, 1500 * MS))

    # ---------------------------------------------------------- 에피소드 최저

    def test_band_flicker_is_neither_success_nor_farther(self):
        # 18차 441~452초: 500 -> 550이 farther 실패로, 550 -> 500이 성공으로 잡혔다
        self.trying(500)
        self.hold(550, 5_000)
        self.hold(500, 2_000)
        self.hold(550, 4_000)
        self.hold(500, 1_000)
        self.assertEqual((self.results(), self.state()), ([], 'trying'))
        self.tick(475)                                     # 새 최저
        self.assertEqual([(r['ok'], r['reason'], r['m']) for r in self.results()], [(True, 'closer', 475)])

    def test_return_from_a_farther_value_is_not_success(self):
        self.ends(1, 500, seen=False)
        self.hold(550, 2_000, seen=False)
        self.ends(1, 550)                                  # 고리. 에피소드 최저는 500
        self.ack(True)
        self.tick(550)
        self.assertEqual(self.h._ref_m, 500)
        self.tick(500)
        self.assertEqual((self.results(), self.state()), ([], 'trying'))

    def test_gradual_decrease_within_a_try_succeeds_against_the_frozen_reference(self):
        self.trying(500)
        for m in (490, 485, 480):
            self.tick(m)
        self.assertEqual(self.state(), 'trying')
        self.assertEqual(self.h.stats()['ep_min_m'], 480)
        self.tick(475)
        self.assertEqual(self.results()[0]['reason'], 'closer')

    def test_episode_minimum_carries_into_the_next_try(self):
        self.make({'offsets_deg': [-20, 20]})
        self.trying(500)
        self.tick(480)
        self.walk(m=480)
        self.tick(480, end=True)                           # 실패. 다음 시도의 기준은 480
        self.ack(True)
        self.tick(480)
        self.assertEqual(self.h._ref_m, 480)
        self.tick(475)
        self.assertEqual(self.state(), 'trying')           # 480 - 25 = 455가 새 최저 문턱
        self.tick(455)
        self.assertEqual(self.results()[-1]['reason'], 'closer')

    def test_progress_clears_the_episode_minimum(self):
        self.ends(1, 500, seen=False)
        self.ends(1, 450, seen=False)                      # 50 M 진전: 새 에피소드
        self.assertEqual(self.h.stats()['ep_min_m'], 450)

    def test_idle_ticks_between_ends_lower_the_minimum(self):
        self.ends(1, 500, seen=False)
        self.hold(480, 1000, seen=False)
        self.ends(1, 500)
        self.ack(True)
        self.tick(500)
        self.assertEqual(self.h._ref_m, 480)

    def test_second_episode_after_success_tracks_its_minimum(self):
        self.trying(500)
        self.tick(475)                                     # 성공 -> done
        self.ends(1, 475, seen=False)
        self.hold(460, 1000, seen=False)                   # done이어도 열린 에피소드의 최저를 본다
        self.ends(1, 475)
        self.ack(True)
        self.tick(475)
        self.assertEqual(self.h._ref_m, 460)

    def test_far_m_from_card(self):
        self.make({'far_m': 50})
        self.trying(500)
        self.hold(550, 3_200)
        self.assertEqual([r['reason'] for r in self.results()], ['farther'])

    # ---------------------------------------------------------- 목표 바뀜

    def test_objective_change_resets_everything(self):
        self.make({'offsets_deg': [-20]})
        self.tick(500, objective='q1')
        self.ends(2, objective='q1')
        self.ack(True)
        self.tick(500, objective='q1')
        self.walk(objective='q1')
        self.tick(500, end=True, objective='q1')           # 실패 -> exhausted
        self.assertEqual(self.state(), 'exhausted')
        self.tick(1200, objective='q2')                     # 문구 바뀜 + 확정 거리 큰 변화
        self.assertEqual((self.state(), self.h.stats()['tried']), ('idle', []))
        self.ends(1, 1200, objective='q2', seen=False)     # 이전 목표의 끝은 세지 않았다
        self.assertEqual(self.state(), 'idle')
        self.ends(1, 1200, objective='q2')
        self.assertEqual(self.bias()['id'], 'heading:2')
        self.assertEqual(self.events[-1][2]['offset'], -20.0)
        self.assertEqual((self.h.stats()['objective_changes'], self.h.stats()['objective_resets']), (2, 2))

    def test_text_only_objective_change_keeps_loop_counting(self):
        # 21차(20261205-070830): 239초 route_end 바로 뒤 240.8초 깨진 읽기의 가짜 바뀜, 244초 원문으로 또 바뀜 -> 고리 세기가 지워졌다
        self.tick(500, objective='quest:1')
        self.ends(1, objective='quest:1')
        self.hold(500, 1_000, objective='quest:2')         # 'MeeEWitiiPiGcde's People)'
        self.hold(500, 1_000, objective='quest:3')         # 원문으로 돌아왔다(새 id)
        self.ends(1, objective='quest:3')
        self.assertEqual(self.state(), 'sent')             # 고리로 셌다
        self.assertEqual((self.h.stats()['objective_changes'], self.h.stats()['objective_resets']), (3, 1))

    def test_text_only_change_keeps_failure_memory_and_episode_min(self):
        self.make({'offsets_deg': [-20, 20]})
        self.tick(500, objective='q1')
        self.trying(500)
        self.walk()
        self.tick(500, end=True)                           # -20 실패
        self.tick(500, objective='q2')
        self.assertEqual((self.h.stats()['tried'], self.h._ep_min), ([-20.0], 500))

    def test_distance_jump_after_the_text_change_resets_within_the_window(self):
        self.tick(500, objective='q1')
        self.ends(1, objective='q1')
        self.hold(500, 25_000, objective='q2')             # 문구가 먼저, 새 거리는 20초 넘게 뒤 확정(사람 녹화 801 -> 824초)
        self.assertEqual(len(self.h._ends), 1)
        self.tick(1200, objective='q2')
        self.assertEqual((len(self.h._ends), self.h.stats()['objective_resets']), (0, 2))

    def test_distance_jump_before_the_text_change_counts_within_the_window(self):
        self.tick(500, objective='q1')
        self.hold(1200, 10_000, objective='q1')            # 거리가 먼저 뛰었다
        self.ends(1, 1200, objective='q1')
        self.tick(1200, objective='q2')
        self.assertEqual((len(self.h._ends), self.h.stats()['objective_resets']), (0, 2))

    def test_old_distance_jump_does_not_make_a_text_change_real(self):
        self.tick(500, objective='q1')
        self.hold(1200, 61_000, objective='q1')            # 60초 넘게 전에 뛰었다
        self.ends(1, 1200, objective='q1')
        self.tick(1200, objective='q2')
        self.assertEqual((len(self.h._ends), self.h.stats()['objective_resets']), (1, 1))

    def test_without_any_distance_a_text_change_resets(self):
        self.tick(None, objective='q1')
        self.ends(1, None, objective='q1')
        self.tick(None, objective='q2')
        self.assertEqual((len(self.h._ends), self.h.stats()['objective_resets']), (0, 2))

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
        self.tick(1200, objective='q9')
        self.ends(2, 1200, objective='q9')
        ids = [e[2]['id'] for e in self.events if e[1] == 'loop_heading_set']
        self.assertEqual(ids, ['heading:1', 'heading:2', 'heading:3'])


if __name__ == '__main__':
    unittest.main()
