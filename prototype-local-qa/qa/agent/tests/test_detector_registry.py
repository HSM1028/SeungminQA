"""카드 perception.concepts 절과 탐지기 등록표 시험(D60 단위 B).
시험: python -m unittest agent.tests.test_detector_registry"""
import json
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from agent.perception import registry, vocab
from agent.runtime.agent import Agent
from agent.world.gamecard import CardError, GameCard, validate_card

GAMES = Path(__file__).resolve().parents[2] / 'games'
CYBERPUNK = GAMES / 'cyberpunk2077' / 'gamecard.json'
MOVED = ('enemy_marker', 'combat', 'hit_direction', 'quest_marker', 'marker_dist', 'minimap_route', 'hp_number', 'hp_bar',
         'burn_cue', 'ammo', 'weapon', 'skill', 'stance', 'prompts', 'prompt_cue', 'talk_cue', 'talk_sub')
ORDER = ('weapon_name', 'gadget_ready', 'in_vehicle', 'ammo_mag', 'hit_direction_deg', 'stance', 'hp', 'burn_cue',
         'hp_bar', 'talk_cue', 'talk_sub', 'prompt_cue', 'enemy_seen', 'combat', 'marker_seen', 'route_visible',
         'minimap_openings')
"""사이버펑크 카드의 신호 함수가 도는 순서(함수마다 대표 키 하나). 단위 B 전 agent.py의 조립 순서와 같다."""


def raw_card():
    return json.loads(CYBERPUNK.read_text(encoding='utf-8'))


def small(concepts, **perception):
    """아레나 카드에 perception.concepts를 더한 dict."""
    d = json.loads((GAMES / 'arena' / 'gamecard.json').read_text(encoding='utf-8'))
    d['perception'] = {**d['perception'], **perception, 'concepts': concepts}
    return d


def one(concept, entry):
    return {concept: {'detectors': [entry]}}


STANCE = {'rect': [0.944, 0.915, 0.968, 0.995], 'stand_h': [36, 48], 'crouch_h': [18, 28]}


class CyberpunkCardTest(unittest.TestCase):
    def test_every_hud_detector_is_chosen_in_concepts(self):
        raw = raw_card()
        self.assertEqual(sorted(set(raw['perception']) & set(MOVED)), [])
        card = GameCard.load(CYBERPUNK)
        for key in MOVED:
            self.assertIsInstance(card.data['perception'][key], dict, key)
            self.assertNotIn('detector', card.data['perception'][key])
        self.assertEqual({c: [e['detector'] for e in s['detectors']] for c, s in card.data['perception']['concepts'].items()},
                         {'route': ['minimap_openings']})                # 등록한 탐지기만 concepts에 남는다
        self.assertEqual(validate_card(raw), [])
        self.assertIn('concepts', raw['perception'])                     # 검증은 받은 객체를 바꾸지 않는다

    def test_flat_card_data_loads_again_and_deletion_sticks(self):
        card = GameCard.load(CYBERPUNK)
        data = json.loads(json.dumps(card.data))
        del data['perception']['burn_cue']
        self.assertIsNone(GameCard.from_dict(data, card.base_dir).burn_cue())

    def test_signal_functions_keep_the_old_order(self):
        card = GameCard.load(CYBERPUNK)
        image = np.zeros((720, 1280, 3), np.uint8)
        keys = [set(fn(image)) for fn in registry.build_signals(card)]
        self.assertEqual(len(keys), len(ORDER))
        for got, want in zip(keys, ORDER):
            self.assertIn(want, got)
        for got in keys:
            self.assertEqual(sorted(got - set(vocab.SIGNALS) - set(vocab.LEGACY)), [])

    def test_card_without_hud_detectors_builds_nothing(self):
        self.assertEqual(registry.build_signals(GameCard.load(GAMES / 'unload' / 'gamecard.json')), [])


class FlattenTest(unittest.TestCase):
    def problems(self, data):
        found = validate_card(data)
        self.assertTrue(found)
        with self.assertRaises(CardError):
            GameCard.from_dict(data)
        return ' / '.join(found)

    def test_without_concepts_the_same_object_comes_back(self):
        data = {'perception': {'stance': STANCE}}
        self.assertIs(registry.flatten(data)[0], data)

    def test_entry_moves_to_flat_key_and_input_is_not_changed(self):
        data = small(one('body', {'detector': 'stance_icon', **STANCE}))
        before = json.dumps(data)
        card = GameCard.from_dict(data)
        self.assertEqual(card.data['perception']['stance'], STANCE)
        self.assertEqual(json.dumps(data), before)

    def test_signal_chooses_the_slot(self):
        flat, found = registry.flatten(small(one('talk', {'detector': 'template_match', 'signal': 'talk_cue', 'gt': 0.8})))
        self.assertEqual(found, [])
        self.assertEqual(flat['perception']['talk_cue'], {'gt': 0.8})

    def test_bad_entries(self):
        for concepts, word in (
                (one('monster', {'detector': 'stance_icon'}), '모르는 개념'),
                (one('body', {'detector': 'nope'}), '모르는 탐지기'),
                (one('ammo', {'detector': 'stance_icon', **STANCE}), '개념에만'),
                (one('talk', {'detector': 'template_match', 'signal': 'hp_bar'}), 'signal'),
                (one('talk', {'detector': 'hud_color', 'signal': 'combat'}), 'signal'),
                (one('body', {'detector': 'stance_icon', 'signal': 'stance', **STANCE}), '받지 않는다'),
                ({'body': {}}, '목록이 아님'),
                ([], '객체가 아님')):
            self.assertIn(word, self.problems(small(concepts)))

    def test_one_slot_cannot_be_written_twice(self):
        data = small(one('body', {'detector': 'stance_icon', **STANCE}), stance=dict(STANCE))
        self.assertIn('두 곳', self.problems(data))

    def test_detector_values_are_checked_by_the_card_validator(self):
        data = small(one('body', {'detector': 'stance_icon', 'rect': 'x'}))
        self.assertIn('perception.stance', self.problems(data))

    def test_concepts_cover_the_signal_table(self):
        self.assertEqual({s.concept for s in vocab.SIGNALS.values()} - {'frame'}, set(registry.CONCEPTS) - {'ally'})

    def test_every_type_names_known_concepts(self):
        for name, kind in registry.TYPES.items():
            self.assertTrue(set(kind.concepts) <= set(registry.CONCEPTS), name)
        flats = {k.flat for k in registry.TYPES.values() if k.flat} | {s for k in registry.TYPES.values() for s, _ in k.signals}
        self.assertEqual(flats, set(MOVED))
        self.assertEqual({k for k, _ in registry.FAST}, set(MOVED) - {'marker_dist'})


class ThreatClauseTest(unittest.TestCase):
    """mission.threat 검사는 제어기 모듈(agent.control.threat.check)에 맡긴다."""

    def card(self, clause):
        d = raw_card()
        d['mission']['threat'] = clause
        return d

    def test_check_is_delegated(self):
        fake = types.ModuleType('agent.control.threat')
        fake.check = lambda spec: [] if spec.get('policy') == 'fight' else ['policy: fight여야 함']
        with mock.patch.dict(sys.modules, {'agent.control': types.ModuleType('agent.control'), 'agent.control.threat': fake}):
            self.assertEqual(validate_card(self.card({'enabled': False, 'policy': 'fight'})), [])
            self.assertEqual(validate_card(self.card({'policy': 'x'})), ['mission.threat: policy: fight여야 함'])

    def test_check_that_raises_is_a_problem(self):
        fake = types.ModuleType('agent.control.threat')
        fake.check = lambda spec: spec['없는 키']
        with mock.patch.dict(sys.modules, {'agent.control': types.ModuleType('agent.control'), 'agent.control.threat': fake}):
            self.assertIn('검사할 수 없음', ' '.join(validate_card(self.card({'enabled': False}))))

    def test_without_the_module_only_a_disabled_clause_passes(self):
        with mock.patch.dict(sys.modules, {'agent.control': None, 'agent.control.threat': None}):
            self.assertEqual(validate_card(self.card({'enabled': False, 'policy': 'fight'})), [])
            self.assertIn('없음', ' '.join(validate_card(self.card({'enabled': True}))))
            self.assertIn('true 또는 false', ' '.join(validate_card(self.card({'enabled': 1}))))


class RtdetrLinkTest(unittest.TestCase):
    """link=true는 적 표시(enemy_marker)와 잇는다. 없으면 Agent 시작이 아니라 카드 검증에서 알린다."""

    ENTRY = {'detector': 'rtdetr', 'model_dir': 'C:/models/rtdetr', 'link': True}

    def test_link_without_enemy_marker_is_a_card_problem(self):
        data = small(one('enemy', dict(self.ENTRY)))
        self.assertNotIn('enemy_marker', data['perception'])
        self.assertEqual(validate_card(data), ['perception.concepts.enemy: rtdetr의 link는 enemy_marker가 필요함'])

    def test_link_with_enemy_marker_or_without_link_passes(self):
        data = raw_card()                                       # 사이버펑크 카드는 hsv_marker가 있다
        data['perception']['concepts']['enemy']['detectors'].append(dict(self.ENTRY))
        self.assertEqual(validate_card(data), [])
        self.assertEqual(validate_card(small(one('enemy', {**self.ENTRY, 'link': False}))), [])


class PluginTest(unittest.TestCase):
    def setUp(self):
        registry.register('fake_box', ('enemy', 'ally'),
                          build=lambda spec, card: lambda image: {'target_seen': spec['gt'] < 1},
                          check=lambda spec: [] if 'gt' in spec else ['gt: 필요함'])
        self.addCleanup(registry.TYPES.pop, 'fake_box')

    def test_registered_detector_stays_in_concepts_and_builds(self):
        concepts = {'enemy': {'detectors': [{'detector': 'fake_box', 'gt': 0.5}]},
                    'body': {'detectors': [{'detector': 'stance_icon', **STANCE}]}}
        card = GameCard.from_dict(small(concepts))
        self.assertEqual(list(card.data['perception']['concepts']), ['enemy'])
        GameCard.from_dict(card.data)                                     # 다시 읽어도 같다
        fns = registry.build_signals(card)
        self.assertEqual(fns[-1](None), {'target_seen': True})
        self.assertEqual(len(fns), 2)

    def test_agent_shutdown_closes_detectors(self):
        closed = []

        def build(spec, card):
            def signals(image):
                return {}

            def close():
                closed.append(spec['gt'])
                if spec['gt'] == 1:
                    raise RuntimeError('못 닫음')
            signals.close = close
            return signals

        registry.register('fake_thread', ('enemy',), build=build)
        self.addCleanup(registry.TYPES.pop, 'fake_thread')
        card = GameCard.from_dict(small({'enemy': {'detectors': [{'detector': 'fake_thread', 'gt': 1},
                                                                {'detector': 'fake_thread', 'gt': 2}]}}))
        agent = Agent(card, mock.MagicMock(), mock.MagicMock(), inline_perception=True, world_model=False, depth=False,
                      place=False)
        agent.shutdown()
        self.assertEqual(closed, [1, 2])
        self.assertEqual(agent.monitor_errors, 1)

    def test_check_that_raises_is_a_problem(self):
        def boom(spec):
            raise ImportError('없는 모듈')
        registry.register('fake_broken', ('enemy',), build=lambda s, c: None, check=boom)
        self.addCleanup(registry.TYPES.pop, 'fake_broken')
        self.assertIn('검사할 수 없음', ' '.join(validate_card(small(one('enemy', {'detector': 'fake_broken'})))))

    def test_registered_check_and_duplicate_name(self):
        self.assertIn('detectors[0].gt', ' '.join(validate_card(small(one('enemy', {'detector': 'fake_box'})))))
        with self.assertRaises(ValueError):
            registry.register('fake_box', ('enemy',), build=lambda s, c: None)
        with self.assertRaises(ValueError):
            registry.register('other', ('monster',), build=lambda s, c: None)


if __name__ == '__main__':
    unittest.main()
