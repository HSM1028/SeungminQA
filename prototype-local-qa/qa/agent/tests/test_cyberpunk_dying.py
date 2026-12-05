"""사이버펑크 카드의 dying 상태: HP 0 뒤 FLATLINED 메뉴 전 'CRITICAL SYSTEM FAILURE'·가운데 FLATLINED 화면.

python -m unittest agent.tests.test_cyberpunk_dying
"""
import json
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from agent.perception.classifier import RuleClassifier
from agent.world.gamecard import GameCard
from agent.world.model import WorldModel

CARD_DIR = Path(__file__).resolve().parents[2] / 'games' / 'cyberpunk2077'
NAVY = (14, 16, 30)                 # 그 화면의 어두운 남색 바탕(대략)


def _paste(name: str, x: int, y: int) -> np.ndarray:
    """어두운 1280x720 바탕의 (x, y)에 카드 템플릿 그림을 붙인다."""
    im = np.full((720, 1280, 3), NAVY, np.uint8)
    t = np.asarray(Image.open(CARD_DIR / 'templates' / name).convert('RGB'))
    im[y:y + t.shape[0], x:x + t.shape[1]] = t
    return im


class CyberpunkDyingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((CARD_DIR / 'gamecard.json').read_text(encoding='utf-8'))
        cls.clf = RuleClassifier(cls.data['states'], base_dir=CARD_DIR)

    def test_attention_screen_reads_dying(self):
        self.assertEqual(self.clf.predict(_paste('death_attention.png', 618, 238)), ('dying', 0.9))
        self.assertEqual(self.clf.predict(_paste('death_attention.png', 630, 250))[0], 'dying')   # 조금 밀려도

    def test_centered_flatlined_reads_dying_and_left_flatlined_reads_death(self):
        self.assertEqual(self.clf.predict(_paste('death_flatlined.png', 464, 255))[0], 'dying')   # 38차 27.42초 자리
        self.assertEqual(self.clf.predict(_paste('death_flatlined.png', 126, 255))[0], 'death')   # 메뉴의 FLATLINED

    def test_moving_skull_reads_dying_but_the_menu_skull_does_not(self):
        # 두 화면 사이(가운데 FLATLINED가 나오기 전·왼쪽으로 미끄러지는 동안)에는 해골만 맞는다. 이것이 없으면
        # 기본 gameplay(0.5)가 3장 이어져 믿음이 dying → gameplay → death로 사망을 두 번 셌다
        self.assertEqual(self.clf.predict(_paste('death_skull.png', 300, 239))[0], 'dying')    # 38차 275.72초 자리
        self.assertEqual(self.clf.predict(_paste('death_skull.png', 185, 239))[0], 'dying')    # 276.22초 자리
        self.assertNotEqual(self.clf.predict(_paste('death_skull.png', 86, 239))[0], 'dying')  # 메뉴의 해골 자리

    def test_plain_dark_screen_is_not_dying(self):
        self.assertNotEqual(self.clf.predict(np.full((720, 1280, 3), NAVY, np.uint8))[0], 'dying')

    def test_dying_is_dead_class_and_waits_for_the_menu_without_input(self):
        card = GameCard.from_dict(self.data, base_dir=CARD_DIR)
        self.assertEqual(card.state_class('dying'), 'dead')
        path = WorldModel(card, lambda *a: None).path_to_class('dying', 'gameplay')
        self.assertEqual([(t['from'], t['to']) for t in path],
                         [('dying', 'death'), ('death', 'loading'), ('loading', 'gameplay')])
        self.assertEqual(path[0]['macro'], [])                   # 메뉴가 뜨기 전에는 클릭하지 않는다


if __name__ == '__main__':
    unittest.main()
