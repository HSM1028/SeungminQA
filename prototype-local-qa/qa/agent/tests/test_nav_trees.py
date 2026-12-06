"""Navigator 배선의 트리 단위 시험. 꺼짐(기본)이면 지금 트리와 한 글자도 다르지 않고, 켜지면(nav=True) 이동 가지 자리에 nav 가지 하나가 선다.

꺼짐 골든: agent/tests/fixtures/nav_off_trees/<게임>_fe{0,1}.json ({'library':..., 'root':...}). 게임 카드·trees.json으로 session.py가 하는 대로
라이브러리를 합쳐 build_root를 다시 만들고 QA_FLOOR_EXPLORE='0'/'1' 각각에서 json 동치(sort_keys)를 본다.
시험: python -m unittest agent.tests.test_nav_trees
"""
import json
import os
import unittest
from pathlib import Path
from unittest import mock

from agent.bt import load_tree, validate_tree
from agent.runtime import trees
from agent.runtime.agent import Agent
from agent.runtime.mission_trees import (NAV_BODY_MS, NAV_BRANCH, NAV_FAILED_KEY, MARKER_MS, floor_step, marker_steer,
                                         mission_library, nav_branch, unstick_branch, unstick_steps)
from agent.runtime.navigator import CHOICES
from agent.tests.simgame import FakeClock, SimGame
from agent.world.gamecard import GameCard

QA_DIR = Path(__file__).resolve().parents[2]
GOLDEN = Path(__file__).resolve().parent / 'fixtures' / 'nav_off_trees'
GAMES = ('arena', 'cyberpunk2077', 'gta5', 'stardew', 'unload')
MOVE_BRANCHES = ('mission_upper_unstick', 'mission_upper', 'mission_marker')
ENV = 'QA_FLOOR_EXPLORE'


class NoText:
    """OCR 대역. 글자를 읽지 않는다."""

    def read(self, image) -> str:
        return ''


def game_files(name: str) -> tuple:
    card = GameCard.load(QA_DIR / 'games' / name / 'gamecard.json')   # base_dir로 템플릿 그림 경로가 풀린다
    path = QA_DIR / 'games' / name / 'trees.json'
    return card, (json.loads(path.read_text(encoding='utf-8')) if path.exists() else {})


def build(name: str, nav: bool = False) -> tuple:
    """(library, root). nav=False면 골든을 만든 방식 그대로다."""
    card, gt = game_files(name)
    lib = dict(gt.get('library') or {})
    lib.update(mission_library(card, nav=True) if nav else mission_library(card))
    if nav:
        return lib, trees.build_root(card, lib, None, gt.get('tasks'), nav_branch(card))
    return lib, trees.build_root(card, lib, None, gt.get('tasks'))


def names(children: list) -> list:
    return [c.get('name') or c.get('ref') for c in children]


def branch(children: list, name: str) -> dict:
    return next(c for c in children if c.get('name') == name)


def choice_parts(nav: dict, choice: str) -> tuple:
    """(선택 가드, Timeout, Fallback, 몸통, 실패 플래그 잎)."""
    guard = branch(nav['children'][1]['children'], f'nav_{choice}')
    timed = guard['children'][1]
    fb = timed['child']
    return guard, timed, fb, fb['children'][0], fb['children'][1]


def walk(spec, found: dict) -> dict:
    """스펙에 쓰인 잎 이름(action·condition)과 서브트리 참조를 모은다."""
    if isinstance(spec, dict):
        if spec.get('type') == 'Action':
            found['actions'].add(spec['action'])
        elif spec.get('type') == 'Condition':
            found['conditions'].add(spec['condition'])
        elif spec.get('type') == 'Subtree':
            found['refs'].add(spec['ref'])
        for v in spec.values():
            walk(v, found)
    elif isinstance(spec, list):
        for v in spec:
            walk(v, found)
    return found


class NavOffGoldenTest(unittest.TestCase):
    def test_off_trees_equal_golden(self):
        for name in GAMES:
            for fe in ('0', '1'):
                with self.subTest(game=name, floor_explore=fe), mock.patch.dict(os.environ, {ENV: fe}):
                    golden = json.loads((GOLDEN / f'{name}_fe{fe}.json').read_text(encoding='utf-8'))
                    lib, root = build(name)
                    now = {'library': lib, 'root': root}
                    self.assertEqual(json.loads(json.dumps(now, sort_keys=True)), golden)

    def test_nav_none_adds_nothing(self):
        card, gt = game_files('cyberpunk2077')
        lib = dict(gt.get('library') or {})
        lib.update(mission_library(card))
        self.assertEqual(trees.build_root(card, lib, None, gt.get('tasks'), None),
                         trees.build_root(card, lib, None, gt.get('tasks')))


class NavOnTreeTest(unittest.TestCase):
    def setUp(self):
        self.card, self.gt = game_files('cyberpunk2077')

    def test_task_mission_drops_only_the_three_move_branches(self):
        for fe in ('0', '1'):
            with self.subTest(floor_explore=fe), mock.patch.dict(os.environ, {ENV: fe}):
                off = names(mission_library(self.card)['task_mission']['children'])
                on = names(mission_library(self.card, nav=True)['task_mission']['children'])
                for b in MOVE_BRANCHES:
                    self.assertIn(b, off)
                    self.assertNotIn(b, on)
                self.assertEqual(on, [n for n in off if n not in MOVE_BRANCHES])

    def test_root_children_put_nav_between_task_mission_and_route(self):
        lib, root = build('cyberpunk2077', nav=True)
        got = names(root['children'])
        default = trees.default_subtree(self.card, 'gameplay', lib)
        self.assertEqual(got[-4:], ['task_mission', NAV_BRANCH, 'route', default])
        _, off_root = build('cyberpunk2077')
        off = names(off_root['children'])
        self.assertEqual([n for n in got if n != NAV_BRANCH], off)

    def test_choice_guards_cover_choices(self):
        nav = nav_branch(self.card)
        self.assertEqual(nav['name'], NAV_BRANCH)
        self.assertEqual(nav['children'][0], trees.cond('bb_true', path='nav.choice'))
        self.assertEqual(nav['children'][1]['type'], 'ReactiveFallback')
        self.assertEqual(nav['children'][1]['name'], 'nav_choices')
        guards = nav['children'][1]['children']
        values = [g['children'][0]['args']['value'] for g in guards]
        self.assertEqual(set(values), set(CHOICES))
        self.assertEqual(values, list(CHOICES))
        for c in CHOICES:
            guard, timed, fb, body, flag = choice_parts(nav, c)
            self.assertEqual(guard['children'][0], trees.cond('bb_equals', path='nav.choice', value=c))
            self.assertEqual(timed['ms'], NAV_BODY_MS)
            self.assertEqual(fb['type'], 'Fallback')
            self.assertEqual(fb['name'], f'nav_{c}_try')
            self.assertEqual(flag, trees.act('set_bb', key=NAV_FAILED_KEY, value=c))

    def test_bodies_follow_the_spec(self):
        nav = nav_branch(self.card)
        body = lambda c: choice_parts(nav, c)[3]
        self.assertEqual(body('follow_route'), {'type': 'Repeat', 'child': trees.subtree('follow_route')})
        self.assertEqual(body('wait'), trees.act('noop'))
        self.assertEqual(body('explore_unvisited'), {'type': 'Repeat', 'child': floor_step()})
        turn_back = body('turn_back')
        self.assertEqual(turn_back['children'][0], trees.act('turn_away', min_deg=150, max_deg=180))
        self.assertEqual(turn_back['children'][1],
                         {'type': 'Repeat', 'child': trees.act('hold_control', name='forward', ms=5000)})

    def test_bodies_are_noop_without_card_material(self):
        card, _ = game_files('arena')        # 미니맵 경로·mission 절이 없는 카드
        self.assertIsNone(card.minimap_route())
        nav = nav_branch(card)
        self.assertEqual(choice_parts(nav, 'follow_route')[3], trees.act('noop'))
        self.assertEqual(choice_parts(nav, 'go_to_marker')[3], trees.act('noop'))
        find = choice_parts(nav, 'find_way_up')[3]
        self.assertEqual(find['children'], [{'type': 'Repeat', 'child': floor_step()}])     # unstick 없으면 생략

    def test_floor_step_ignores_environment(self):
        for fe in ('0', '1'):
            with mock.patch.dict(os.environ, {ENV: fe}):
                self.assertEqual(floor_step()['children'][0], trees.act('floor_aim'))
                self.assertEqual(choice_parts(nav_branch(self.card), 'explore_unvisited')[3]['child'], floor_step())

    def test_bodies_reuse_the_off_specs(self):
        """find_way_up의 빠져나오기 걸음과 go_to_marker의 steer는 꺼짐 가지 몸통과 같은 헬퍼 결과다."""
        nav = nav_branch(self.card)
        off = mission_library(self.card)['task_mission']['children']
        unstick = branch(off, 'mission_upper_unstick')['children'][1]['children'][0]['child']   # Fallback → Timeout → seq
        self.assertEqual(unstick['children'], unstick_steps(True))
        self.assertEqual(unstick['children'][:-1], unstick_steps(False))
        self.assertEqual(unstick['children'][-1], trees.act('upper_unstick_done'))
        find = choice_parts(nav, 'find_way_up')[3]
        self.assertEqual(find['children'][0], trees.fallback('nav_unstick_if_pending', unstick_branch(), trees.act('noop')))
        self.assertEqual(find['children'][0]['children'][0], branch(off, 'mission_upper_unstick'))     # 꺼짐 가지 그대로(구간마다 한 번)
        self.assertEqual(find['children'][1], {'type': 'Repeat', 'child': floor_step()})
        marker = branch(off, 'mission_marker')['children'][1]
        self.assertEqual(marker, trees.timeout(MARKER_MS, marker_steer()))
        self.assertEqual(choice_parts(nav, 'go_to_marker')[3], marker['child'])

    def test_floor_walk_matches_mission_upper_when_floor_explore_on(self):
        with mock.patch.dict(os.environ, {ENV: '1'}):
            off = mission_library(self.card)['task_mission']['children']
            upper = branch(off, 'mission_upper')['children'][1]['child']        # Timeout → upper_walk
            self.assertEqual(upper['children'][1]['child'], floor_step())


class NavTreeRegistryTest(unittest.TestCase):
    def test_nav_root_loads_with_agent_registry(self):
        card, gt = game_files('cyberpunk2077')
        clock = FakeClock()
        game = SimGame(clock)
        agent = Agent(card, game, game, clock=clock, inline_perception=True, probe=False, ocr=NoText(), marker_ocr=NoText(),
                      depth=False, place=False, extra_library=gt.get('library'), task_subtrees=gt.get('tasks'),
                      goal=gt.get('default_goal'))
        lib = dict(agent.library)
        lib.update(mission_library(card, nav=True))
        nav = nav_branch(card)
        root = trees.build_root(card, lib, None, gt.get('tasks'), nav)
        self.assertEqual(validate_tree(root, agent.registry, lib), [])
        load_tree(root, agent.registry, lib)

        found = walk(nav, {'actions': set(), 'conditions': set(), 'refs': set()})
        self.assertIn('set_bb', found['actions'])
        for a in found['actions']:
            self.assertIsNotNone(agent.registry.get_action(a), a)
        for c in found['conditions']:
            self.assertIsNotNone(agent.registry.get_condition(c), c)
        for r in found['refs']:
            self.assertIn(r, lib, r)


if __name__ == '__main__':
    unittest.main()
