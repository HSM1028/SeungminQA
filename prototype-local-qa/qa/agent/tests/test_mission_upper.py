"""UpperEscape(mission_upper) 시험: 위층 아이콘 아래 정체 판정, 벗어나기 구간·방향 기억, upper_turn, BT 가지, 카드 검사.
카드·블랙보드는 가짜이고 시계는 직접 올린다. 시험: python -m unittest agent.tests.test_mission_upper"""
import json
import os
import unittest
from pathlib import Path
from unittest import mock

from agent.bt import TickContext
from agent.contracts import Belief, Blackboard, Observation, Status, null_emit
from agent.runtime.mission_trees import mission_library
from agent.runtime.mission_upper import (UpperEscape, UpperTurn, upper_escape_active, upper_escape_enabled, upper_unstick_done,
                                         upper_unstick_pending)
from agent.world.gamecard import GameCard

MS = 1_000_000
NOW = 100_000 * MS
CARD_DIR = Path(__file__).resolve().parents[2] / 'games' / 'cyberpunk2077'


class UCard:
    def __init__(self, section={}) -> None:                       # noqa: B006 (읽기만 한다)
        self._mission = {'upper_escape': section}

    def mission(self):
        return self._mission

    def quest_marker(self):
        return {'hfov_deg': 80}

    def control(self, name):
        return {'units_per_degree': 10} if name == 'look' else None


class Actuator:
    def __init__(self, total=0) -> None:
        self.look_dx_total = total
        self.sent = []

    def send(self, intent) -> bool:
        self.sent.append(intent)
        self.look_dx_total += intent.dx
        return True


class Harness:
    def make(self, section) -> None:
        self.events = []
        self.bb = Blackboard({'belief': Belief('gameplay', 'gameplay', 0, 1, 1.0)})
        self.card = UCard(section)
        self.u = UpperEscape(self.card, lambda src, kind, data: self.events.append((kind, data)))
        self.t = 0
        self.total = 0

    def tick(self, over=True, m=None, y=0.05, edge='none', combat=False, state='gameplay', dt_ms=500, seen=True,
             talk=False, floor=None, oid=None) -> None:
        self.t += dt_ms
        now = NOW + self.t * MS
        self.bb.set('belief', Belief(state, state, 0, 1, 1.0))
        self.bb.set('talk_hold', {'active': talk})
        self.bb.set('objective_dist', None if m is None else
                    {'m': m, 'stable_m': m, 'stable_t_ns': now, 't_ns': now, 'valid': True})
        self.bb.set('objective', {'id': oid} if oid is not None else None)
        sig = {'combat': combat, 'objective_close': True if over else None, 'marker_seen': seen, 'marker_edge': edge,
               'marker_y': y}
        if floor is not None:
            sig['objective_floor'] = floor
        self.bb.set('obs', Observation(now, self.t, state, 1.0, sig))
        self.u.update(self.bb.snapshot(), now, self.bb, look_total=self.total)

    def hold(self, ms, **kw) -> None:
        for _ in range(ms // 500):
            self.tick(**kw)

    def state(self):
        return self.bb.get('upper_escape')

    def kinds(self):
        return [k for k, _ in self.events]


class UpperEscapeTest(Harness, unittest.TestCase):
    def setUp(self) -> None:
        self.make({})

    def test_stalled_under_overhead_icon_starts_escape(self):
        self.hold(59_000)
        self.assertIsNone(self.state())
        self.hold(2000)
        self.assertTrue(self.state()['active'])
        self.assertEqual(self.kinds(), ['upper_escape_start', 'upper_escape_seg'])
        self.assertEqual(self.events[1][1]['offset'], 180.0)
        self.assertEqual(self.state()['target'], 1800)

    def test_icon_flicker_within_hold_still_counts(self):
        for _ in range(20):
            self.tick()
            self.hold(4000, over=False, edge='left')
        self.assertTrue(self.state()['active'])

    def test_no_overhead_or_low_icon_never_starts(self):
        for kw in ({'over': False}, {'y': 0.5}, {'edge': 'top'}, {'y': -1.0}):
            with self.subTest(kw=kw):
                self.make({})
                self.hold(120_000, **kw)
                self.assertIsNone(self.state())

    def test_without_require_close_the_plain_marker_at_the_top_counts(self):
        self.make({'require_close': False})
        self.hold(61_000, over=False)                # objective_close 없음, 마커는 위 끝
        self.assertTrue(self.state()['active'])
        self.assertFalse(self.events[0][1]['close'])
        for kw in ({'y': 0.5}, {'edge': 'behind'}, {'seen': False}, {'y': -1.0}, {'m': 80}, {'talk': True}):
            with self.subTest(kw=kw):
                self.make({'require_close': False})
                self.hold(120_000, over=False, **kw)
                self.assertIsNone(self.state())
        self.make({'require_close': False})
        self.hold(61_000, over=False, m=20)          # 가까운 거리가 읽혀도 센다
        self.assertTrue(self.state()['active'])
        self.make({})
        self.hold(61_000, m=80)                      # 고리 아이콘은 거리를 따지지 않는다
        self.assertTrue(self.state()['active'])
        self.assertTrue(self.events[0][1]['close'])

    def test_gap_longer_than_hold_resets(self):
        self.hold(50_000)
        self.hold(12_000, over=False)
        self.hold(50_000)
        self.assertIsNone(self.state())

    def test_distance_progress_resets(self):
        self.hold(40_000, m=40)
        self.hold(40_000, m=25)
        self.assertIsNone(self.state())
        self.hold(22_000, m=20)                      # 5 M는 진척이 아니다
        self.assertTrue(self.state()['active'])

    def test_combat_and_menus_are_not_counted(self):
        self.hold(40_000)
        self.hold(60_000, combat=True)
        self.hold(60_000, state='pause_menu')
        self.assertIsNone(self.state())
        self.hold(22_000)
        self.assertTrue(self.state()['active'])

    def test_segments_avoid_tried_directions_then_end(self):
        self.hold(61_000)
        targets = [self.state()['target']]
        self.total = targets[-1]                     # 돌았다
        self.hold(30_000, over=False)
        targets.append(self.state()['target'])
        self.total = targets[-1]
        self.hold(30_000, over=False)
        targets.append(self.state()['target'])
        for i, a in enumerate(targets):
            for b in targets[i + 1:]:
                d = abs(a - b) % 3600
                self.assertGreaterEqual(min(d, 3600 - d), 600, targets)
        self.hold(31_000, over=False)
        self.assertFalse(self.state()['active'])
        self.assertEqual(self.kinds()[-1], 'upper_escape_end')
        self.hold(55_000)                            # 끝난 뒤에는 다시 stall_ms를 잰다
        self.assertFalse(self.state()['active'])
        self.hold(8000)
        self.assertTrue(self.state()['active'])

    def test_death_or_loading_ends_escape(self):
        for state in ('death', 'loading'):
            with self.subTest(state=state):
                self.make({})
                self.hold(61_000)
                self.tick(state=state)
                self.assertFalse(self.state()['active'])
                self.assertEqual(self.events[-1], ('upper_escape_end', {'n': 1, 'reason': 'reset'}))
                self.hold(55_000)
                self.assertFalse(self.state()['active'])

    def test_missing_look_counter_does_nothing(self):
        self.total = None
        self.hold(120_000)
        self.assertIsNone(self.state())


class UpperTurnTest(unittest.TestCase):
    def ctx(self, bb, actuator):
        return TickContext(bb, bb.snapshot(), NOW, actuator, null_emit, {'card': UCard()})

    def test_turns_once_per_segment_by_the_short_way(self):
        bb, act, leaf = Blackboard(), Actuator(3500), UpperTurn()
        bb.set('upper_escape', {'active': True, 'seg': 1, 'target': 100})
        ctx = self.ctx(bb, act)
        self.assertTrue(upper_escape_active(ctx))
        self.assertEqual(leaf.tick(ctx), Status.SUCCESS)
        self.assertEqual(sum(i.dx for i in act.sent), 200)
        sent = len(act.sent)
        self.assertEqual(leaf.tick(ctx), Status.SUCCESS)
        self.assertEqual(len(act.sent), sent)
        bb.set('upper_escape', {'active': True, 'seg': 2, 'target': 3500})
        self.assertEqual(leaf.tick(self.ctx(bb, act)), Status.SUCCESS)
        self.assertEqual(sum(i.dx for i in act.sent), 0)

    def test_combat_signal_closes_the_branch(self):
        bb = Blackboard()
        bb.set('upper_escape', {'active': True, 'seg': 1, 'target': 0})
        bb.set('obs', Observation(NOW, 1, 'gameplay', 1.0, {'combat': True}))
        self.assertFalse(upper_escape_active(self.ctx(bb, Actuator())))

    def test_inactive_fails(self):
        bb = Blackboard()
        bb.set('upper_escape', {'active': False, 'seg': 1, 'target': None})
        ctx = self.ctx(bb, Actuator())
        self.assertFalse(upper_escape_active(ctx))
        self.assertEqual(UpperTurn().tick(ctx), Status.FAILURE)


class UnstickTest(unittest.TestCase):
    def ctx(self, bb, events):
        return TickContext(bb, bb.snapshot(), NOW, Actuator(), lambda src, kind, data: events.append((kind, data)),
                           {'card': UCard()})

    def test_pending_once_per_segment(self):
        bb, events = Blackboard(), []
        bb.set('upper_escape', {'active': True, 'seg': 3, 'target': 0})
        self.assertTrue(upper_unstick_pending(self.ctx(bb, events)))
        self.assertEqual(upper_unstick_done(self.ctx(bb, events)), Status.SUCCESS)
        self.assertFalse(upper_unstick_pending(self.ctx(bb, events)))
        self.assertEqual(events, [('upper_unstick', {'seg': 3})])
        bb.set('upper_escape', {'active': True, 'seg': 4, 'target': 0})
        self.assertTrue(upper_unstick_pending(self.ctx(bb, events)))
        bb.set('obs', Observation(NOW, 1, 'gameplay', 1.0, {'combat': True}))
        self.assertFalse(upper_unstick_pending(self.ctx(bb, events)))

    def test_card_branch_before_turning_and_off_without_flag(self):
        data = json.loads((CARD_DIR / 'gamecard.json').read_text(encoding='utf-8'))
        names = [c['name'] for c in mission_library(GameCard.from_dict(data, CARD_DIR))['task_mission']['children']]
        self.assertLess(names.index('mission_upper_unstick'), names.index('mission_upper'))
        data['mission']['upper_escape']['unstick'] = False
        names = [c['name'] for c in mission_library(GameCard.from_dict(data, CARD_DIR))['task_mission']['children']]
        self.assertNotIn('mission_upper_unstick', names)
        data['mission']['upper_escape'] = {'unstick': True}
        del data['controls']['left']
        with self.assertRaises(ValueError):
            GameCard.from_dict(data, CARD_DIR)
        data = json.loads((CARD_DIR / 'gamecard.json').read_text(encoding='utf-8'))
        data['mission']['upper_escape']['unstick'] = 1
        with self.assertRaises(ValueError):
            GameCard.from_dict(data, CARD_DIR)
        data = json.loads((CARD_DIR / 'gamecard.json').read_text(encoding='utf-8'))
        data['mission']['upper_escape']['require_close'] = 0
        with self.assertRaises(ValueError):
            GameCard.from_dict(data, CARD_DIR)


class CardTest(unittest.TestCase):
    def test_cyberpunk_card_has_branch_before_marker_and_can_be_turned_off(self):
        data = json.loads((CARD_DIR / 'gamecard.json').read_text(encoding='utf-8'))
        card = GameCard.from_dict(data, CARD_DIR)
        self.assertTrue(upper_escape_enabled(card))
        names = [c['name'] for c in mission_library(card)['task_mission']['children']]
        self.assertLess(names.index('mission_upper'), names.index('mission_marker'))
        branch = mission_library(card)['task_mission']['children'][names.index('mission_upper')]
        self.assertGreater(branch['children'][1]['ms'], 4 * card.mission()['upper_escape']['escape_ms'])
        data['mission']['upper_escape'] = None
        off = GameCard.from_dict(data, CARD_DIR)
        self.assertFalse(upper_escape_enabled(off))
        self.assertNotIn('mission_upper', [c['name'] for c in mission_library(off)['task_mission']['children']])

    def test_bad_values_are_rejected(self):
        for bad in ({'top_y': 1.5}, {'stall_ms': -1}, {'offsets_deg': []}):
            with self.subTest(bad=bad):
                data = json.loads((CARD_DIR / 'gamecard.json').read_text(encoding='utf-8'))
                data['mission']['upper_escape'] = bad
                with self.assertRaises(ValueError):
                    GameCard.from_dict(data, CARD_DIR)


class FloorUpTest(Harness, unittest.TestCase):
    """QA_FLOOR_EXPLORE=1: objective_floor가 오래 'up'이면 켜고, ^가 떠 있는 동안은 상한에서도 route로 돌아가지 않고(손 바꿈) 층 변화·목표 변화로만 끝낸다."""

    def setUp(self) -> None:
        patcher = mock.patch.dict(os.environ, {'QA_FLOOR_EXPLORE': '1'})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.make({})

    def start(self, **kw):
        self.hold(31_000, over=False, floor='up', oid='q1', **kw)

    def test_sustained_up_starts_floor_explore(self):
        self.hold(25_000, over=False, floor='up', oid='q1')
        self.assertIsNone(self.state())
        self.hold(7000, over=False, floor='up', oid='q1')
        self.assertTrue(self.state()['active'])
        self.assertEqual(self.events[0], ('floor_explore_start', {'why': 'floor_up', 'm': None}))

    def test_same_or_missing_signal_never_starts(self):
        for floor in ('same', 'down', None):
            self.make({})
            self.hold(120_000, over=False, floor=floor)
            self.assertIsNone(self.state())

    def test_cap_while_up_switches_hand_instead_of_ending(self):
        self.start()
        self.assertEqual(self.state()['hand'], 1)
        self.hold(241_000, over=False, floor='up', oid='q1')
        self.assertTrue(self.state()['active'])
        self.assertNotIn('upper_escape_end', self.kinds())
        sw = [d for k, d in self.events if k == 'floor_explore_switch']
        self.assertEqual(sw[0], {'reason': 'cap_up', 'from': 1, 'to': -1})
        self.assertEqual(self.state()['hand'], -1)
        self.hold(241_000, over=False, floor='up', oid='q1')
        self.assertEqual(self.state()['hand'], 1)          # 다시 바뀐다

    def test_release_only_when_up_is_gone_for_a_while(self):
        self.start()
        self.hold(5000, over=False, floor='same', oid='q1')
        self.assertTrue(self.state()['active'])             # 잠깐 사라진 것은 해제 아님
        self.hold(3000, over=False, floor='up', oid='q1')
        self.hold(11_000, over=False, floor='same', oid='q1')
        self.assertFalse(self.state()['active'])
        self.assertEqual([d for k, d in self.events if k == 'upper_escape_end'][0]['reason'], 'floor_changed')

    def test_objective_change_releases(self):
        self.start()
        self.hold(1000, over=False, floor='up', oid='q2')
        self.assertFalse(self.state()['active'])
        self.assertEqual([d for k, d in self.events if k == 'upper_escape_end'][0]['reason'], 'objective_changed')

    def test_unknown_or_missing_signal_releases_only_after_a_long_time(self):
        for floor in ('unknown', None):
            self.make({})
            self.start()
            self.hold(115_000, over=False, floor=floor, oid='q1')
            self.assertTrue(self.state()['active'])
            self.hold(6000, over=False, floor=floor, oid='q1')
            self.assertFalse(self.state()['active'])

    def test_up_between_unknowns_keeps_holding(self):
        self.start()
        for _ in range(10):
            self.hold(100_000, over=False, floor='unknown', oid='q1')
            self.hold(1000, over=False, floor='up', oid='q1')
        self.assertTrue(self.state()['active'])

    def test_release_does_not_restart_next_tick(self):
        self.start()
        self.hold(1000, over=False, floor='up', oid='q2')
        self.assertFalse(self.state()['active'])
        self.hold(2000, over=False, floor='up', oid='q2')
        self.assertFalse(self.state()['active'])
        self.assertEqual(self.kinds().count('floor_explore_start'), 1)

    def test_objective_id_read_late_becomes_the_baseline(self):
        self.hold(31_000, over=False, floor='up')              # id를 못 읽은 채 시작
        self.hold(2000, over=False, floor='up', oid='q1')
        self.assertTrue(self.state()['active'])
        self.hold(1000, over=False, floor='up', oid='q2')
        self.assertFalse(self.state()['active'])

    def test_nothing_new_areas_does_not_release(self):
        self.start()
        self.hold(200_000, over=False, floor='up', oid='q1', m=60)
        self.assertTrue(self.state()['active'])

    def test_off_without_flag(self):
        with mock.patch.dict(os.environ, {'QA_FLOOR_EXPLORE': '0'}):
            self.make({})
            self.hold(60_000, over=False, floor='up', oid='q1')
            self.assertIsNone(self.state())


class RouteLoopTest(Harness, unittest.TestCase):
    """QA_FLOOR_EXPLORE=1: 경로 끝(bb route_end n)이 30초 안에 6번 늘면 벗어나기를 켠다(경로가 보여도 걷는다). 기본은 꺼짐."""

    def setUp(self) -> None:
        patcher = mock.patch.dict(os.environ, {'QA_FLOOR_EXPLORE': '1'})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.make({})
        self.n = 0

    def end(self, count=1) -> None:
        self.n += count
        self.bb.set('route_end', {'t_ns': NOW, 'n': self.n})

    def loop(self, ends, every_ms, **kw) -> None:
        for _ in range(ends):
            self.end()
            for _ in range(every_ms // 500):
                self.tick(over=False, **kw)

    def test_repeated_route_ends_start_a_loop_escape(self):
        self.end(0)
        self.tick(over=False)                          # 처음 본 n은 기준
        self.loop(5, 3000)
        self.assertIsNone(self.state())
        self.loop(1, 3000)
        self.assertTrue(self.state()['active'])
        self.assertEqual(self.kinds(), ['route_loop_start', 'upper_escape_seg'])
        self.assertEqual(self.events[0][1], {'ends': 6, 'window_ms': 30000, 'm': None})

    def test_slow_ends_and_far_distance_do_not_start(self):
        self.end(0)
        self.tick(over=False)
        self.loop(12, 8000)                            # 30초에 4번
        self.assertIsNone(self.state())
        self.make({})
        self.n = 0
        self.end(0)
        self.tick(over=False)
        self.loop(8, 3000, m=250)                      # 멀다: LoopHeading 몫
        self.assertIsNone(self.state())

    def test_loop_flag_clears_when_the_escape_ends(self):
        self.end(0)
        self.tick(over=False)
        self.loop(6, 3000)
        self.hold(241_000, over=False)                 # 플래그를 켜면 벗어나기는 240초
        self.assertFalse(self.state()['active'])

    def test_ends_during_combat_or_death_do_not_count(self):
        self.end(0)
        self.tick(over=False)
        self.end(3)
        self.hold(10_000, over=False, combat=True)     # 전투 중 늘어난 끝은 세지 않는다
        self.end(5)
        self.tick(over=False)
        self.assertIsNone(self.state())
        self.end(4)
        self.hold(2000, over=False, state='dead')      # 죽음 앞의 끝은 버린다
        self.end(2)
        self.hold(2000, over=False)
        self.assertIsNone(self.state())

    def test_off_by_default(self):
        with mock.patch.dict(os.environ, {'QA_FLOOR_EXPLORE': '0'}):
            self.make({})
            self.tick(over=False)
            self.loop(10, 3000)
            self.assertIsNone(self.state())

    def test_tree_gate_only_with_the_flag(self):
        data = json.loads((CARD_DIR / 'gamecard.json').read_text(encoding='utf-8'))
        card = GameCard.from_dict(data, CARD_DIR)
        pick = lambda: next(c for c in mission_library(card)['task_mission']['children'] if c['name'] == 'mission_upper')
        self.assertEqual(len(pick()['children'][0]['children']), 1)          # route_hidden 조건이 없다
        with mock.patch.dict(os.environ, {'QA_FLOOR_EXPLORE': '0'}):
            self.assertEqual(len(pick()['children'][0]['children']), 2)


if __name__ == '__main__':
    unittest.main()
