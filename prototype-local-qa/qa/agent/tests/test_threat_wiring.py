"""위협 대응 제어기의 배선 시험(D60): 사이버펑크 카드의 mission.threat는 기본 꺼짐이라 기존 가지 그대로이고,
켜면(enabled true 또는 QA_THREAT=1) 전투 가지 묶음이 mission_threat 하나로 바뀐다. 시험: python -m unittest agent.tests.test_threat_wiring"""
import inspect
import json
import os
import re
import unittest
from unittest import mock

from agent.bt import validate_tree
from agent.contracts import EVENT_DATA, EVENT_KINDS
from agent.control import threat
from agent.runtime import threat_leaves, trees
from agent.runtime.mission_trees import mission_library
from agent.tests.test_mission_wiring import GAMES, build_agent, game_files, names
from agent.timeline.schema import validate_event
from agent.world.gamecard import GameCard

REPLACED = {'mission_combat_posture', 'mission_skill', 'mission_combat', 'mission_chevron', 'mission_reticle_red',
            'mission_hit_turn', 'mission_hit_hold', 'mission_cover', 'mission_retreat', 'mission_relocate',
            'mission_combat_hold'}


def card_data() -> dict:
    return json.loads((GAMES / 'cyberpunk2077' / 'gamecard.json').read_text(encoding='utf-8'))


def branch_names(data: dict) -> list:
    return names(mission_library(GameCard.from_dict(data))['task_mission']['children'])


# 제어기가 내는 사건과 data 키. 등록이 빠지면 타임라인이 버려 실게임 지표를 낼 수 없다.
CTRL_EVENTS = {'ctrl_start': 'policy', 'ctrl_end': 'ms, reason, shots, tracks, drops',
               'ctrl_fire': 'mode, why, streak, yaw, pitch', 'ctrl_track': 'id, kind, src, hostile, world_yaw',
               'ctrl_seek': 'to, deg'}


class ThreatEventRegistryTest(unittest.TestCase):
    def test_every_event_name_in_the_controller_sources_is_listed(self):
        source = inspect.getsource(threat) + inspect.getsource(threat_leaves)
        self.assertEqual(set(re.findall(r"'(ctrl_[a-z_]+)'", source)), set(CTRL_EVENTS))

    def test_controller_events_are_accepted_by_the_timeline(self):
        for kind, keys in CTRL_EVENTS.items():
            with self.subTest(kind=kind):
                self.assertIn(kind, EVENT_KINDS)
                self.assertIsNone(validate_event({'t_ns': 1, 'src': 'bt', 'kind': kind, 'session': 's', 'data': {}}))
                self.assertTrue(EVENT_DATA[kind].startswith(keys), EVENT_DATA[kind])


class ThreatWiringTest(unittest.TestCase):
    def setUp(self) -> None:
        patcher = mock.patch.dict(os.environ)
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop('QA_THREAT', None)

    def test_card_clause_is_off_by_default_and_passes_check(self):
        clause = card_data()['mission']['threat']
        self.assertIs(clause['enabled'], False)
        self.assertEqual(threat.check(clause), [])

    def test_disabled_card_keeps_the_branches_of_a_card_without_the_clause(self):
        data = card_data()
        without = card_data()
        del without['mission']['threat']
        self.assertEqual(branch_names(data), branch_names(without))
        self.assertNotIn('mission_threat', branch_names(data))

    def test_enabled_card_replaces_the_combat_branches_after_breakaway(self):
        data = card_data()
        off = branch_names(data)
        data['mission']['threat']['enabled'] = True
        on = branch_names(data)
        self.assertEqual(on[:9], ['mission_fire_hold', 'mission_crouch', 'mission_pitch', 'mission_draw', 'mission_weapon_switch',
                                  'mission_reload', 'mission_heal', 'mission_breakaway', 'mission_threat'])
        self.assertEqual([n for n in on if n != 'mission_threat'], [n for n in off if n not in REPLACED])

    def test_env_override_turns_the_controller_on(self):
        os.environ['QA_THREAT'] = '1'
        self.assertIn('mission_threat', branch_names(card_data()))

    def test_enabled_agent_assembles_and_the_tree_validates(self):
        os.environ['QA_THREAT'] = '1'
        card, game_trees = game_files('cyberpunk2077')
        agent = build_agent('cyberpunk2077')
        self.assertIn('mission_threat', names(agent.library['task_mission']['children']))
        root = trees.build_root(card, agent.library, None, game_trees['tasks'])
        self.assertEqual(validate_tree(root, agent.registry, agent.library), [])


if __name__ == '__main__':
    unittest.main()
