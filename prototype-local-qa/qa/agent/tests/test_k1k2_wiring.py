"""K1·K2가 Agent 조립까지 이어졌는지: 기본 분류기(규칙 → kNN 체인), motion_roi → self_motion, 카드의 OCR 언어."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from agent.perception.classifier import ChainClassifier, RuleClassifier
from agent.runtime.agent import Agent
from agent.tests.simgame import FakeClock, SimGame, sim_card
from agent.world.gamecard import GameCard

NO_TEXT = type('NoText', (), {'read': lambda self, image: ''})()


def make_agent(data, base_dir=None, **kw):
    clock = FakeClock()
    game = SimGame(clock)
    card = GameCard.from_dict(data, base_dir)
    agent = Agent(card, game, game, clock=clock, inline_perception=True, probe=False, **kw)
    return agent, game, clock


class DefaultClassifierTest(unittest.TestCase):
    def test_card_without_knn_gets_plain_rules(self):
        agent, _, _ = make_agent(sim_card(), ocr=NO_TEXT)
        self.assertIsInstance(agent.perception._classifier, RuleClassifier)

    def test_card_with_knn_gets_a_chain(self):
        with tempfile.TemporaryDirectory() as tmp:
            rng = np.random.default_rng(0)
            for label in ('gameplay', 'paused'):
                folder = Path(tmp) / 'frames' / label
                folder.mkdir(parents=True)
                for i in range(3):
                    Image.fromarray(rng.integers(0, 255, (36, 64, 3), dtype=np.uint8)).save(folder / f'{i}.png')
            data = sim_card()
            data['perception'] = {'knn': {'path': 'frames', 'min_confidence': 0.7}}
            agent, _, _ = make_agent(data, base_dir=tmp, ocr=NO_TEXT)
        chain = agent.perception._classifier
        self.assertIsInstance(chain, ChainClassifier)
        self.assertEqual(chain.min_confidence, 0.7)
        self.assertIn('knn(6 frames', chain.describe())

    def test_card_rules_only_reaches_the_chain(self):
        with tempfile.TemporaryDirectory() as tmp:
            rng = np.random.default_rng(0)
            for label in ('gameplay', 'paused'):
                folder = Path(tmp) / 'frames' / label
                folder.mkdir(parents=True)
                for i in range(3):
                    Image.fromarray(rng.integers(0, 255, (36, 64, 3), dtype=np.uint8)).save(folder / f'{i}.png')
            data = sim_card()
            data['perception'] = {'knn': {'path': 'frames', 'rules_only': ['paused']}}
            agent, _, _ = make_agent(data, base_dir=tmp, ocr=NO_TEXT)
            plain = sim_card()
            plain['perception'] = {'knn': {'path': 'frames'}}
            other, _, _ = make_agent(plain, base_dir=tmp, ocr=NO_TEXT)
        self.assertEqual(agent.perception._classifier._rules_only, frozenset({'paused'}))
        self.assertEqual(other.perception._classifier._rules_only, frozenset())

    def test_explicit_classifier_still_wins(self):
        mine = RuleClassifier({'gameplay': {'detect': [{'default': True}]}})
        agent, _, _ = make_agent(sim_card(), ocr=NO_TEXT, classifier=mine)
        self.assertIs(agent.perception._classifier, mine)


class SelfMotionWiringTest(unittest.TestCase):
    def observe(self, data):
        agent, game, clock = make_agent(data, ocr=NO_TEXT)
        for _ in range(5):
            clock.advance(100)
            game.step()
            agent.tick()
        return agent.bb.get('obs')

    def test_motion_roi_card_observes_self_motion(self):
        data = sim_card()
        data['perception'] = {'motion_roi': {'exclude': [[0.0, 0.7, 0.25, 1.0]]}}
        obs = self.observe(data)
        self.assertIn('self_motion', obs.signals)
        self.assertIn('motion', obs.signals)

    def test_card_without_motion_roi_has_no_self_motion(self):
        self.assertNotIn('self_motion', self.observe(sim_card()).signals)


class OcrLanguageTest(unittest.TestCase):
    def test_default_ocr_uses_the_card_language(self):
        data = sim_card()
        data['screen'] = {'text_rois': {'task': [0.0, 0.0, 0.2, 0.1]}, 'ocr_lang': 'kor+eng'}
        with mock.patch('agent.runtime.agent.TesseractOcr') as ocr:
            make_agent(data)
        ocr.assert_called_once_with(lang='kor+eng', preprocess=True)

    def test_default_language_is_eng(self):
        data = sim_card()
        data['screen'] = {'text_rois': {'task': [0.0, 0.0, 0.2, 0.1]}}
        with mock.patch('agent.runtime.agent.TesseractOcr') as ocr:
            make_agent(data)
        ocr.assert_called_once_with(lang='eng', preprocess=True)


if __name__ == '__main__':
    unittest.main()
