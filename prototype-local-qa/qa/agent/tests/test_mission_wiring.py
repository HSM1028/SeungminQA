"""미션 행동의 조립 시험. 카드에 mission 절이 있을 때만 Agent의 루트 트리·신호·감시가 바뀌는지 본다.
실제 게임·입력은 쓰지 않는다(가상 게임이 프레임원·구동기). 시험: python -m unittest agent.tests.test_mission_wiring"""
import json
import unittest
from pathlib import Path

import cv2
import numpy as np

from agent.bt import TickContext, default_registry, load_tree, validate_tree
from agent.contracts import Blackboard, Status, null_emit
from agent.runtime import trees
from agent.runtime.agent import Agent
from agent.runtime.leaves import register_runtime_leaves
from agent.runtime.mission_leaves import register_mission_leaves
from agent.runtime.mission_steer import register_marker_leaves
from agent.runtime.mission_trees import mission_library
from agent.runtime.route_leaves import register_route_leaves
from agent.runtime.skills import register_skill_leaves
from agent.tests.simgame import FakeClock, SimGame
from agent.world.gamecard import GameCard

GAMES = Path(__file__).resolve().parents[2] / 'games'


class NoText:
    """OCR 대역. 글자를 읽지 않는다."""

    def read(self, image) -> str:
        return ''


def game_files(name: str) -> tuple:
    card = GameCard.load(GAMES / name / 'gamecard.json')
    path = GAMES / name / 'trees.json'
    return card, (json.loads(path.read_text(encoding='utf-8')) if path.exists() else {})


def build_agent(name: str, **kw) -> Agent:
    """session.py가 하는 대로 카드와 trees.json으로 Agent를 만든다(가상 프레임원·구동기, 탐침·깊이·장소 지각 없음)."""
    card, game_trees = game_files(name)
    clock = FakeClock()
    game = SimGame(clock)
    return Agent(card, game, game, clock=clock, inline_perception=True, probe=False, ocr=NoText(),
                 depth=False, place=False, extra_library=game_trees.get('library'),
                 task_subtrees=game_trees.get('tasks'), goal=game_trees.get('default_goal'), **kw)


def names(children: list) -> list:
    return [c.get('name') for c in children]


def mission_names(spec) -> set:
    """스펙 어디에든 task_mission·mission_* 이름이 있는지 모은다."""
    found = set()
    if isinstance(spec, dict):
        for key in ('name', 'ref'):
            v = spec.get(key)
            if isinstance(v, str) and (v == 'task_mission' or v.startswith('mission_')):
                found.add(v)
        for v in spec.values():
            found |= mission_names(v)
    elif isinstance(spec, list):
        for v in spec:
            found |= mission_names(v)
    return found


class FakeCard:
    """mission()만 있는 카드 대역. mission_library가 보는 것은 이것뿐이다."""

    def __init__(self, spec) -> None:
        self._spec = spec

    def mission(self):
        return self._spec


class CyberpunkWiringTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.card, cls.trees = game_files('cyberpunk2077')
        cls.agent = build_agent('cyberpunk2077')

    def test_root_order_is_plan_then_task_mission_then_route_then_gameplay_default(self):
        root = trees.build_root(self.card, self.agent.library, None, self.trees['tasks'])
        order = names(root['children'])
        i = order.index('plan')
        self.assertEqual(order[i + 1:i + 3], ['task_mission', 'route'])
        self.assertEqual(len(order), i + 4)                       # 탐침을 끈 구성이라 plan 뒤는 이 셋뿐이다
        self.assertEqual(root['children'][-1], trees.subtree('explore_roam'))
        self.assertEqual(root['children'][i + 1]['children'][1], trees.subtree('task_mission'))

    def test_library_has_task_mission_but_not_mission_dialog(self):
        self.assertIn('task_mission', self.agent.library)
        self.assertNotIn('mission_dialog', self.agent.library)    # 카드에 mission.choice가 없다
        self.assertEqual(self.agent.missing_defaults, [])
        self.assertEqual(validate_tree(trees.build_root(self.card, self.agent.library, None, self.trees['tasks']),
                                       self.agent.registry, self.agent.library), [])

    def test_default_goal_selects_the_mission_task(self):
        self.assertEqual(self.trees['default_goal'], {'type': 'mission'})
        self.assertEqual(self.trees['tasks'], {'mission': 'task_mission'})
        self.assertEqual(self.agent.bb.get('goal'), {'type': 'mission'})

    def test_monitor_and_report(self):
        self.assertIsNotNone(self.agent.mission)
        self.assertIsInstance(self.agent.report()['mission'], dict)


class OtherCardsTest(unittest.TestCase):
    def check(self, name: str) -> None:
        card, game_trees = game_files(name)
        agent = build_agent(name)
        expected = dict(trees.core_library(card))
        expected.update(game_trees.get('library') or {})
        self.assertEqual(set(agent.library), set(expected))                 # 미션 서브트리가 라이브러리에 끼지 않았다
        spec = trees.build_root(card, agent.library, None, game_trees.get('tasks'))
        self.assertEqual(spec, trees.build_root(card, expected, None, game_trees.get('tasks')))
        self.assertEqual(mission_names(spec), set())
        self.assertIsNone(agent.mission)
        self.assertIsNone(agent.report()['mission'])
        self.assertEqual(mission_library(card), {})

    def test_arena(self):
        self.check('arena')

    def test_unload(self):
        self.check('unload')


class MissionLibraryTest(unittest.TestCase):
    PROMPT = {'min_chars': 3}
    MARKER = {'align_deg': 30, 'turn_gain': 0.8, 'forward_ms': 700}
    CHOICE = {'cooldown_ms': 1500}

    @classmethod
    def setUpClass(cls) -> None:
        cls.cyber = GameCard.load(GAMES / 'cyberpunk2077' / 'gamecard.json')
        cls.registry = default_registry()
        for register in (register_runtime_leaves, register_skill_leaves, register_route_leaves,
                         register_mission_leaves, register_marker_leaves):
            register(cls.registry)

    def library(self, **spec) -> dict:
        lib = dict(trees.core_library(self.cyber))
        lib.update(mission_library(FakeCard(spec)))
        return lib

    def assert_valid(self, lib: dict) -> None:
        for name in ('task_mission', 'mission_dialog'):
            if name in lib:
                self.assertEqual(validate_tree(lib[name], self.registry, lib), [], name)

    def test_no_mission_section_gives_empty_library(self):
        self.assertEqual(mission_library(FakeCard(None)), {})
        self.assertEqual(mission_library(object()), {})

    def test_prompt_and_marker_make_two_branches(self):
        lib = self.library(prompt=self.PROMPT, marker=self.MARKER)
        self.assertEqual(names(lib['task_mission']['children']), ['mission_prompt', 'mission_marker'])
        self.assertNotIn('mission_dialog', lib)
        self.assert_valid(lib)

    def test_prompt_only_and_marker_only(self):
        only_prompt = self.library(prompt=self.PROMPT)
        self.assertEqual(names(only_prompt['task_mission']['children']), ['mission_prompt'])
        only_marker = self.library(marker=self.MARKER)
        self.assertEqual(names(only_marker['task_mission']['children']), ['mission_marker'])
        self.assert_valid(only_prompt)
        self.assert_valid(only_marker)

    def test_choice_adds_mission_dialog_and_denied_branch_needs_prompt(self):
        with_prompt = self.library(prompt=self.PROMPT, choice=self.CHOICE)
        self.assertEqual(names(with_prompt['mission_dialog']['children'])[:2], ['dialog_denied', 'choice_repeated'])
        without_prompt = self.library(choice=self.CHOICE)
        self.assertNotIn('dialog_denied', names(without_prompt['mission_dialog']['children']))
        self.assertEqual(names(without_prompt['mission_dialog']['children'])[0], 'choice_repeated')
        self.assert_valid(with_prompt)
        self.assert_valid(without_prompt)

    def test_quest_only_has_no_branch_and_task_mission_fails_so_route_takes_over(self):
        lib = self.library(quest={'roi': 'quest'})
        children = lib['task_mission']['children']
        self.assertEqual(children, [trees.cond('bb_true', path='mission_never')])
        self.assert_valid(lib)
        node = load_tree(lib['task_mission'], self.registry, lib)
        bb = Blackboard({'blocked': False})
        ctx = TickContext(bb, bb.snapshot(), 1_000_000_000, None, null_emit, {})
        self.assertIs(node.tick(ctx), Status.FAILURE)


class SignalWiringTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.agent = build_agent('cyberpunk2077')

    @staticmethod
    def run_signals(agent: Agent, image: np.ndarray) -> dict:
        """FastPerception이 프레임 하나에 하는 것처럼 extra_signals를 앞에서부터 불러 합친다."""
        out: dict = {}
        for fn in agent.perception._extra:
            out.update(fn(image))
        return out

    @staticmethod
    def blank() -> np.ndarray:
        return np.zeros((720, 1280, 3), np.uint8)

    def test_marker_signal_sees_a_yellow_disc_with_a_dark_bar(self):
        agent = build_agent('cyberpunk2077')
        self.assertFalse(self.run_signals(agent, self.blank())['marker_seen'])
        img = self.blank()
        cv2.circle(img, (640, 500), 8, (255, 220, 0), -1)
        img[497:504, 639:642] = 0        # 카드의 min_hole 0.12 때문에 막대 너비 3픽셀(1픽셀은 구멍 점수 0.06이라 거른다)
        signals = self.run_signals(agent, img)
        self.assertIs(signals['marker_seen'], True)
        self.assertAlmostEqual(signals['marker_x'], 0.5, delta=0.01)
        self.assertAlmostEqual(signals['marker_y'], 500 / 720, delta=0.01)

    def test_combat_signal_needs_three_red_frames(self):
        agent = build_agent('cyberpunk2077')
        img = self.blank()
        x0, y0, x1, y1 = int(0.855 * 1280), int(0.235 * 720), int(0.965 * 1280), int(0.27 * 720)
        img[y0:y1, x0:x1] = (255, 30, 30)
        seen = [self.run_signals(agent, img)['combat'] for _ in range(3)]
        self.assertEqual(seen, [False, False, True])
        self.assertIs(self.run_signals(agent, self.blank())['combat'], True)      # 꺼지는 데는 10프레임이 든다

    def test_black_frame_has_neither(self):
        agent = build_agent('cyberpunk2077')
        signals = self.run_signals(agent, self.blank())
        self.assertIs(signals['marker_seen'], False)
        self.assertIs(signals['combat'], False)


if __name__ == '__main__':
    unittest.main()
