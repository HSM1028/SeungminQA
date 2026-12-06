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

    def test_visited_bearing_is_avoided(self):
        s = strips([2, 12])
        first = choose_heading(cols(s), 0.0, [])
        second = choose_heading(cols(s), 0.0, [first])
        self.assertLess(first * second, 0)             # 반대쪽 개구부로 간다

    def test_hand_breaks_ties_and_switch_clears_memory(self):
        s = strips([2, 12])
        self.assertGreater(choose_heading(cols(s), 0.0, [], 1), 0)
        self.assertLess(choose_heading(cols(s), 0.0, [], -1), 0)

    def test_nothing_open_returns_none(self):
        self.assertIsNone(choose_heading(cols([0.1] * 16), 0.0, []))
        self.assertIsNone(choose_heading([], 0.0, []))

    def test_old_memory_penalizes_less_than_recent(self):
        s = strips([2, 12])
        left = choose_heading(cols(s), 0.0, [])
        # 오른쪽을 아주 오래전에, 왼쪽을 방금 갔다면 오른쪽
        self.assertGreater(choose_heading(cols(s), 0.0, [30.0, 30.0, 30.0, 30.0, left, left]) * (1 if left < 0 else -1), -1e9)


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
    def ctx(self, bb, act):
        return TickContext(bb, bb.snapshot(), NOW, act, null_emit, {'card': Card()})

    def view(self, bb, s, age_ms=100):
        bb.set('view', {'t_ns': NOW - age_ms * MS, 'strips': s, 'hfov_deg': HFOV, 'grid': []})

    def test_turns_toward_the_opening_then_not_back_into_it(self):
        bb, act, leaf = Blackboard(), Actuator(), FloorAim()
        self.view(bb, strips([12]))
        self.assertEqual(leaf.tick(self.ctx(bb, act)), Status.SUCCESS)
        self.assertGreater(act.sent[-1].dx, 0)
        self.view(bb, strips([7, 1]))                  # 돈 뒤: 방금 간 방향이 정면, 다른 개구부는 왼쪽
        leaf.tick(self.ctx(bb, act))
        self.assertLess(act.sent[-1].dx, 0)

    def test_hand_change_forgets_visited_bearings(self):
        bb, act, leaf = Blackboard(), Actuator(), FloorAim()
        self.view(bb, strips([2, 12]))
        leaf.tick(self.ctx(bb, act))
        self.assertGreater(act.sent[-1].dx, 0)
        act.look_dx_total = 0
        self.view(bb, strips([2, 12]))
        bb.set('upper_escape', {'active': True, 'hand': -1})
        leaf.tick(self.ctx(bb, act))
        self.assertLess(act.sent[-1].dx, 0)

    def test_blocked_turns_away_from_the_last_heading(self):
        bb, act, leaf = Blackboard(), Actuator(), FloorAim()
        self.view(bb, strips([12]))
        leaf.tick(self.ctx(bb, act))
        last = act.sent[-1].dx
        self.view(bb, [0.1] * 16)
        leaf.tick(self.ctx(bb, act))
        self.assertAlmostEqual(abs(act.sent[-1].dx), BLOCKED_TURN_DEG * 10)
        self.assertLess(last * act.sent[-1].dx, 0)

    def test_missing_or_stale_view_alternates(self):
        bb, act, leaf = Blackboard(), Actuator(), FloorAim()
        leaf.tick(self.ctx(bb, act))
        self.view(bb, strips([12]), age_ms=5000)
        leaf.tick(self.ctx(bb, act))
        self.assertEqual([i.dx for i in act.sent], [-NO_VIEW_TURN_DEG * 10, NO_VIEW_TURN_DEG * 10])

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
