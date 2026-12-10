"""멀티 게임 카드(L4D2, UNLOAD) 및 6종 비정상 플레이 탐침 라이브러리 통합 테스트."""
from __future__ import annotations

import copy
import unittest
from pathlib import Path

from agent.bt import default_registry, validate_tree
from agent.control.servo import ServoConfig
from agent.probe.leaves import register_probe_leaves
from agent.probe.library import PROBE_KINDS, build_probe, probe_branch, probe_library
from agent.world.gamecard import GameCard, validate_card

GAMES_DIR = Path(__file__).resolve().parents[2] / 'games'
L4D2_CARD = GAMES_DIR / 'l4d2' / 'gamecard.json'
UNLOAD_CARD = GAMES_DIR / 'unload' / 'gamecard.json'


def _probe_registry():
    reg = default_registry()
    register_probe_leaves(reg)
    return reg


def _collect_actions(spec, action_name: str, out: list) -> list:
    if isinstance(spec, dict):
        if spec.get('type') == 'Action' and spec.get('action') == action_name:
            out.append(spec['args'])
        for v in spec.values():
            _collect_actions(v, action_name, out)
    elif isinstance(spec, list):
        for v in spec:
            _collect_actions(v, action_name, out)
    return out


class TestL4D2Card(unittest.TestCase):
    def test_loads_with_zero_core_changes(self) -> None:
        card = GameCard.load(L4D2_CARD)
        self.assertEqual(validate_card(card.data), [])
        self.assertEqual(card.game, 'l4d2')
        self.assertFalse(card.data.get('verified'))
        self.assertIn('-insecure', card.data['build'].get('launch_args', []))

        # 안전 규칙: online_lobby와 quit_confirm 금지 상태, 나가는 전이 없음
        self.assertTrue(card.is_forbidden('online_lobby'))
        self.assertTrue(card.is_forbidden('quit_confirm'))
        for tr in card.transitions():
            self.assertFalse(card.is_forbidden(tr['from']), tr)

        # 선언적 control.servo / navigation.topo 섹션 확인
        servo = card.data['control']['servo']
        self.assertEqual(ServoConfig.check(servo), [])
        self.assertEqual(servo['policy'], 'fight')
        self.assertGreater(servo['ally_margin'], 0.0)
        self.assertTrue(card.data['control']['ally_exclusion']['enabled'])
        topo = card.data['navigation']['topo']
        self.assertFalse(topo['minimap'])
        self.assertTrue(topo['ally_follow']['enabled'])

    def test_l4d2_builds_4_valid_probes(self) -> None:
        card = GameCard.load(L4D2_CARD)
        lib = probe_library(card)
        expected = {
            'probe_wall_rub', 'probe_corner_wedge', 'probe_jump_spam', 'probe_interact_spam',
        }
        self.assertEqual(set(lib), expected)
        self.assertEqual(len(lib), 4)

        reg = _probe_registry()
        for name, spec in lib.items():
            self.assertEqual(validate_tree(spec, reg, lib), [], name)
        self.assertEqual(validate_tree(probe_branch(card), reg, lib), [])


class TestUnloadCard(unittest.TestCase):
    def test_loads_and_preserves_safety_rules(self) -> None:
        card = GameCard.load(UNLOAD_CARD)
        self.assertEqual(validate_card(card.data), [])
        self.assertEqual(card.game, 'unload')
        self.assertFalse(card.data.get('verified'))

        # 기존 금지 상태 유지 및 금지 상태에서 나가는 전이 없음
        for st in ('quit_confirm', 'leave_confirm', 'bug_report', 'join_flow', 'steam_invite'):
            self.assertTrue(card.is_forbidden(st), st)
        for tr in card.transitions():
            self.assertFalse(card.is_forbidden(tr['from']), tr)

        # drop 조작 및 선언적 control.servo(evade) / navigation.topo 확인
        self.assertEqual(card.control('drop')['key'], 'g')
        self.assertEqual(ServoConfig.check(card.data['control']['servo']), [])
        self.assertEqual(card.data['control']['servo']['policy'], 'evade')
        self.assertEqual(card.data['navigation']['topo']['mode'], 'frontier_3d')
        self.assertFalse(card.data['navigation']['topo']['minimap'])

    def test_unload_builds_all_6_valid_probes(self) -> None:
        card = GameCard.load(UNLOAD_CARD)
        lib = probe_library(card)
        self.assertEqual(len(PROBE_KINDS), 6)
        self.assertEqual(set(lib), {f'probe_{k}' for k in PROBE_KINDS})
        self.assertEqual(len(lib), 6)

        reg = _probe_registry()
        for name, spec in lib.items():
            self.assertEqual(validate_tree(spec, reg, lib), [], name)
        self.assertEqual(validate_tree(probe_branch(card), reg, lib), [])

        # drop_pickup_spam: UNLOAD에서는 g(drop), e(interact) tap + w/s hold 포함
        drop_spec = lib['probe_drop_pickup_spam']
        taps = [a['key'] for a in _collect_actions(drop_spec, 'tap', [])]
        holds = [a['key'] for a in _collect_actions(drop_spec, 'hold', [])]
        self.assertIn('g', taps)
        self.assertIn('e', taps)
        self.assertIn('w', holds)
        self.assertIn('s', holds)

        # door_wedge: w hold + e(interact), a/d strafe tap 포함
        door_spec = lib['probe_door_wedge']
        door_taps = [a['key'] for a in _collect_actions(door_spec, 'tap', [])]
        door_holds = [a['key'] for a in _collect_actions(door_spec, 'hold', [])]
        self.assertEqual(door_holds, ['w'])
        self.assertIn('e', door_taps)
        self.assertIn('a', door_taps)
        self.assertIn('d', door_taps)

    def test_drop_pickup_spam_graceful_without_drop_control(self) -> None:
        card = GameCard.load(UNLOAD_CARD)
        d = copy.deepcopy(card.data)
        d['controls'].pop('drop', None)
        no_drop = GameCard.from_dict(d)
        spec = build_probe('drop_pickup_spam', no_drop, 6000)
        self.assertIsNotNone(spec)
        taps = [a['key'] for a in _collect_actions(spec, 'tap', [])]
        self.assertNotIn('g', taps)
        self.assertIn('e', taps)
        self.assertEqual(validate_tree(spec, _probe_registry(), {}), [])


if __name__ == '__main__':
    unittest.main()
