"""사이버펑크 카드의 그림 있는 로딩 화면 규칙(오른쪽 위 돌아가는 하늘색 아이콘의 비율 띠).

python -m unittest agent.tests.test_cyberpunk_loading
"""
import json
import unittest
from pathlib import Path

import cv2
import numpy as np

from agent.perception.classifier import RuleClassifier

CARD_DIR = Path(__file__).resolve().parents[2] / 'games' / 'cyberpunk2077'
CYAN_RGB = (40, 220, 235)          # HSV 약 (93, 210, 235): 아이콘 색 범위 안


def _frame(radius: int = 0) -> np.ndarray:
    """회색 바탕 1280x720에 아이콘 자리(가운데 약 (1245, 60))에 하늘색 원을 그린다. radius 0이면 원 없음."""
    im = np.full((720, 1280, 3), 110, np.uint8)
    if radius:
        cv2.circle(im, (1245, 60), radius, CYAN_RGB, -1)
    return im


class CyberpunkLoadingSpinnerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        states = json.loads((CARD_DIR / 'gamecard.json').read_text(encoding='utf-8'))['states']
        cls.clf = RuleClassifier(states, base_dir=CARD_DIR)

    def test_spinner_sized_cyan_reads_loading(self):
        self.assertEqual(self.clf.predict(_frame(8)), ('loading', 0.9))      # 아이콘 자리의 약 0.24

    def test_no_cyan_is_not_loading(self):
        self.assertNotEqual(self.clf.predict(_frame())[0], 'loading')

    def test_small_cyan_is_not_loading(self):
        self.assertNotEqual(self.clf.predict(_frame(4))[0], 'loading')       # 약 0.06(검은 로딩·메뉴의 아이콘)

    def test_large_cyan_background_is_not_loading(self):
        self.assertNotEqual(self.clf.predict(_frame(20))[0], 'loading')      # 자리를 거의 채운다(밝은 하늘색 배경)


if __name__ == '__main__':
    unittest.main()
