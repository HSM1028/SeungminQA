"""mission_floor(FloorAim) 시험: 트인 방향 고르기, 가 본 방위 벌점, 트인 곳 없음·view 없음, QA_FLOOR_EXPLORE 트리.
시험: python -m unittest agent.tests.test_mission_floor"""
import json
import os
import unittest
from pathlib import Path
from unittest import mock

from agent.bt import TickContext
from agent.contracts import Blackboard, Status, null_emit
from agent.runtime.mission_floor import BLOCKED_TURN_DEG, NO_VIEW_TURN_DEG, FloorAim, choose_heading, columns_from_view
from agent.runtime.mission_trees import mission_library
from agent.world.gamecard import GameCard

MS = 1_000_000
NOW = 100_000 * MS
CARD_DIR = Path(__file__).resolve().parents[2] / 'games' / 'cyberpunk2077'
HFOV = 80.0


def cols(values, hfov=HFOV):
    return columns_from_view({'strips': values, 'hfov_deg': hfov})


def strips(open_cols, base=0.1, n=16, width=2):
    out = [base] * n
    for c in open_cols:
        for k in range(c, min(n, c + width)):
            out[k] = 0.95
    return out


class Card:
    def control(self, name):
        return {'units_per_degree': 10} if name == 'look' else None


class Actuator:
    def __init__(self) -> None:
        self.look_dx_total = 0
        self.sent = []

    def send(self, intent) -> bool:
        self.sent.append(intent)
        self.look_dx_total += intent.dx
        return True


class ChooseTest(unittest.TestCase):
    def test_picks_the_open_side(self):
        self.assertGreater(choose_heading(cols(strips([12])), 0.0, []), 10)
        self.assertLess(choose_heading(cols(strips([1])), 0.0, []), -10)

    def test_going_back_is_penalized_not_going_on(self):
        s = [0.1] * 16
        s[7] = s[8] = 0.95                             # 정면
        s[1] = s[2] = 0.7                              # 왼쪽 개구부
        self.assertLess(abs(choose_heading(cols(s), 180.0, []) ), 10)
        # 방위 0으로 걸어온 뒤 몸이 180을 보고 있다: 정면(방위 180)은 되돌아가는 쪽이라 벌점으로 왼쪽
        self.assertLess(choose_heading(cols(s), 180.0, [0.0]), -10)
        # 방위 0으로 걸어와 계속 0을 본다: 정면은 계속 가는 쪽이라 깎지 않는다
        self.assertLess(abs(choose_heading(cols(s), 0.0, [0.0])), 10)
        # 방위 180으로 걸어온 뒤 0을 본다: 정면(방위 0)은 되돌아가는 쪽이라 왼쪽
        self.assertLess(choose_heading(cols(s), 0.0, [180.0]), -10)

    def test_hand_breaks_ties_and_switch_clears_memory(self):
        s = strips([2, 12])
        self.assertGreater(choose_heading(cols(s), 0.0, [], 1), 0)
        self.assertLess(choose_heading(cols(s), 0.0, [], -1), 0)

    def test_nothing_open_returns_none(self):
        self.assertIsNone(choose_heading(cols([0.1] * 16), 0.0, []))
        self.assertIsNone(choose_heading([], 0.0, []))

    def test_old_memory_penalizes_less_than_recent(self):
        s = [0.1] * 16
        s[7] = s[8] = 0.95
        s[1] = s[2] = 0.7
        self.assertLess(choose_heading(cols(s), 0.0, [180.0]), -10)                  # 방금 걸어온 쪽으로 되돌아가는 정면은 피한다
        self.assertLess(abs(choose_heading(cols(s), 0.0, [180.0] + [90.0] * 7)), 10)  # 아주 오래전이면 거의 안 깎는다


class GridTest(unittest.TestCase):
    def test_grid_columns_use_near_values(self):
        row = [0.9] * 16          # 가까운 정도: 모두 막힘
        row[12] = 0.1             # 오른쪽 한 열이 트임
        columns = columns_from_view({'grid': [row] * 9, 'hfov_deg': HFOV})
        self.assertEqual(len(columns), 16)
        self.assertGreater(max(columns, key=lambda c: c[1])[0], 0)

    def test_bad_view_gives_no_columns(self):
        self.assertEqual(columns_from_view({'strips': 3, 'hfov_deg': 80}), [])
        self.assertEqual(columns_from_view({}), [])


class AimTest(unittest.TestCase):
    def setUp(self) -> None:
        self.now = NOW

    def ctx(self, bb, act):
        self.now += 1000 * MS                           # 틱마다 1초
        return TickContext(bb, bb.snapshot(), self.now, act, null_emit, {'card': Card()})

    def view(self, bb, s, age_ms=100):
        bb.set('view', {'t_ns': self.now + 1000 * MS - age_ms * MS, 'strips': s, 'hfov_deg': HFOV, 'grid': []})

    def test_turns_toward_the_opening_and_goes_on_forward(self):
        bb, act, leaf = Blackboard(), Actuator(), FloorAim()
        self.view(bb, strips([12]))
        self.assertEqual(leaf.tick(self.ctx(bb, act)), Status.SUCCESS)
        self.assertGreater(act.sent[-1].dx, 0)
        self.view(bb, strips([7]))                     # 돈 뒤: 개구부가 정면이다
        leaf.tick(self.ctx(bb, act))
        self.assertLess(abs(act.sent[-1].dx), 100)     # 문을 지나가도록 거의 돌지 않는다

    def test_frame_older_than_our_last_turn_is_not_used(self):
        bb, act, leaf = Blackboard(), Actuator(), FloorAim()
        self.view(bb, strips([12]))
        leaf.tick(self.ctx(bb, act))
        n = len(act.sent)
        bb.set('view', dict(bb.get('view'), t_ns=self.now - 500 * MS))   # 돌리기 전에 찍힌 프레임
        self.assertEqual(leaf.tick(self.ctx(bb, act)), Status.SUCCESS)
        self.assertEqual(len(act.sent), n)

    def test_blocked_turns_big_and_alternates(self):
        bb, act, leaf = Blackboard(), Actuator(), FloorAim()
        for _ in range(2):
            self.view(bb, [0.1] * 16)
            leaf.tick(self.ctx(bb, act))
        self.assertEqual([abs(i.dx) for i in act.sent], [BLOCKED_TURN_DEG * 10] * 2)
        self.assertLess(act.sent[0].dx * act.sent[1].dx, 0)

    def test_hand_change_forgets_visited_bearings(self):
        bb, act, leaf = Blackboard(), Actuator(), FloorAim()
        s = [0.1] * 16
        s[7] = s[8] = 0.95
        s[1] = s[2] = 0.7
        leaf._memory.extend([180.0])
        self.view(bb, s)
        leaf.tick(self.ctx(bb, act))
        self.assertLess(act.sent[-1].dx, -100)         # 기억 때문에 정면을 피한다
        act.look_dx_total = 0
        bb.set('upper_escape', {'active': True, 'hand': -1, 'seg': 3})
        self.view(bb, s)
        leaf.tick(self.ctx(bb, act))
        self.assertLess(abs(act.sent[-1].dx), 100)     # 손을 바꾸니 기억이 비워져 정면

    def test_missing_or_stale_view_alternates(self):
        bb, act, leaf = Blackboard(), Actuator(), FloorAim()
        leaf.tick(self.ctx(bb, act))
        self.view(bb, strips([12]), age_ms=5000)
        leaf.tick(self.ctx(bb, act))
        self.assertEqual([i.dx for i in act.sent], [-NO_VIEW_TURN_DEG * 10, NO_VIEW_TURN_DEG * 10])

    def test_fractional_units_are_not_truncated(self):
        class Card1895:
            def control(self, name):
                return {'units_per_degree': 18.95} if name == 'look' else None
        bb, act, leaf = Blackboard(), Actuator(), FloorAim()
        leaf.tick(TickContext(bb, bb.snapshot(), NOW, act, null_emit, {'card': Card1895()}))
        self.assertEqual(act.sent[-1].dx, round(-NO_VIEW_TURN_DEG * 18.95))

    def test_refused_look_still_walks_and_remembers_nothing(self):
        class Refuse(Actuator):
            def send(self, intent):
                return False
        bb, act, leaf = Blackboard(), Refuse(), FloorAim()
        self.assertEqual(leaf.tick(self.ctx(bb, act)), Status.SUCCESS)
        self.assertEqual(len(leaf._memory), 0)

    def test_no_look_total_fails(self):
        bb, leaf = Blackboard(), FloorAim()
        act = Actuator()
        act.look_dx_total = None
        self.assertEqual(leaf.tick(self.ctx(bb, act)), Status.FAILURE)


class TreeTest(unittest.TestCase):
    def walk(self):
        card = GameCard.from_dict(json.loads((CARD_DIR / 'gamecard.json').read_text(encoding='utf-8')), CARD_DIR)
        branch = next(c for c in mission_library(card)['task_mission']['children'] if c['name'] == 'mission_upper')
        return json.dumps(branch)

    def test_only_with_the_flag(self):
        with mock.patch.dict(os.environ, {'QA_FLOOR_EXPLORE': '1'}):
            self.assertIn('floor_aim', self.walk())
        with mock.patch.dict(os.environ, {'QA_FLOOR_EXPLORE': '0'}):
            self.assertNotIn('floor_aim', self.walk())
            self.assertIn('explore_roam', self.walk())


if __name__ == '__main__':
    unittest.main()
