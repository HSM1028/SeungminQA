"""skill_hud 시험: 왼쪽 아래 전투 장비 칸의 청록 화소 비율로 gadget_ready(True|None) 내기(A3). 그림은 검은 합성 프레임의 영역에 청록 줄을
칠한 가짜 HUD다. 실측값은 모듈 설명과 카드 노트에 있다.
시험: python -m unittest agent.tests.test_skill_hud"""
import copy
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from agent.contracts import CARD_KEYS
from agent.perception.skill_hud import cyan_fraction, make_signals
from agent.tests.test_gamecard import VIRTUAL_CARD
from agent.tests.test_mission_wiring import build_agent, game_files
from agent.world.gamecard import GameCard, validate_card

GAME = Path(__file__).resolve().parents[2] / 'games' / 'cyberpunk2077'
CARD = GameCard.load(GAME / 'gamecard.json')
SPEC = CARD.skill_hud()
CYAN, RED = (60, 220, 230), (230, 60, 55)
READY, OFF = {'gadget_ready': True}, {'gadget_ready': None}


def frame(rows: int, color=CYAN, x: int = 142, size=(1280, 720)) -> np.ndarray:
    """1280x720 검은 RGB 프레임의 (x, 680)부터 폭 28, 높이 rows를 color로 칠하고 size (폭, 높이)로 늘린다. 영역은 약 28x26 px라 한 줄이 약 4 %다."""
    img = np.zeros((720, 1280, 3), np.uint8)
    img[680:680 + rows, x:x + 28] = color
    if size != (1280, 720):
        img = cv2.resize(img, size, interpolation=cv2.INTER_NEAREST)
    return img


class ReadTest(unittest.TestCase):
    def test_ready_above_the_fraction_else_none_never_false(self):
        sig = make_signals(SPEC)
        self.assertEqual(sig(frame(0)), OFF)                       # 없음·검은 화면
        self.assertEqual(sig(frame(1)), OFF)                       # 약 4 %
        self.assertEqual(sig(frame(3)), READY)                     # 약 11 %(실측 0.09~0.19)
        self.assertEqual(sig(frame(20, color=RED)), OFF)           # 빨강
        self.assertEqual(sig(frame(20, color=(230, 230, 230))), OFF)    # 흰색은 G - R이 모자란다
        self.assertEqual(sig(frame(20, x=300)), OFF)               # 영역 밖

    def test_the_fraction_must_exceed_ready_gt(self):
        img = frame(3)
        got = cyan_fraction(img, SPEC['rect'], SPEC['cyan'])
        self.assertTrue(0.09 < got < 0.13, got)
        self.assertEqual(make_signals(dict(SPEC, ready_gt=got))(img), OFF)
        self.assertEqual(make_signals(dict(SPEC, ready_gt=got - 0.001))(img), READY)

    def test_cyan_limits_come_from_the_card(self):
        for color, want in (((60, 110, 110), READY), ((60, 109, 200), OFF), ((60, 200, 109), OFF),
                            ((161, 200, 200), OFF), ((160, 200, 200), READY)):
            with self.subTest(color=color):
                self.assertEqual(make_signals(SPEC)(frame(20, color=color)), want)

    def test_scales_with_frame_size(self):
        self.assertEqual(make_signals(SPEC)(frame(3, size=(1920, 1080))), READY)
        self.assertEqual(make_signals(SPEC)(frame(1, size=(1920, 1080))), OFF)


class CardTest(unittest.TestCase):
    def test_cyberpunk_card_section(self):
        spec = dict(SPEC)
        self.assertIn('실게임 미측정', spec.pop('note'))
        self.assertEqual(spec, {'rect': [0.1109375, 0.9416667, 0.1328125, 0.9777778], 'cyan': [110, 110, 40], 'ready_gt': 0.06})
        self.assertEqual(validate_card(CARD.data), [])

    def test_accessor_fills_defaults_returns_a_copy_and_is_off_without_the_section(self):
        data = dict(copy.deepcopy(VIRTUAL_CARD), perception={'skill': {'rect': [0.1, 0.9, 0.2, 0.98]}})
        card = GameCard.from_dict(data)
        self.assertEqual(card.skill_hud(), {'rect': [0.1, 0.9, 0.2, 0.98], 'cyan': [110, 110, 40], 'ready_gt': 0.06})
        card.skill_hud()['cyan'].clear()
        self.assertEqual(card.skill_hud()['cyan'], [110, 110, 40])
        self.assertIsNone(GameCard.from_dict(copy.deepcopy(VIRTUAL_CARD)).skill_hud())

    def test_section_validation(self):
        self.assertIn('perception.skill', CARD_KEYS)
        ok = {'rect': [0.1, 0.9, 0.2, 0.98]}
        card = lambda sec: dict(VIRTUAL_CARD, perception={'skill': sec})
        self.assertEqual(validate_card(card(ok)), [])
        cases = (('', 'x'), ('.rect', {'rect': None}), ('.rect', {'rect': [0.2, 0.9, 0.1, 0.98]}), ('.cyan', {'cyan': [110, 110]}),
                 ('.cyan', {'cyan': [110, 110, 300]}), ('.ready_gt', {'ready_gt': 1}), ('.ready_gt', {'ready_gt': -0.1}),
                 ('.ready_gt', {'ready_gt': True}))
        for key, change in cases:
            with self.subTest(key=key, change=change):
                sec = dict(ok, **change) if isinstance(change, dict) else change
                problems = validate_card(card(sec))
                self.assertTrue(any(f'perception.skill{key}' in p for p in problems), problems)


class AgentWiringTest(unittest.TestCase):
    @staticmethod
    def signals_of(agent, image) -> dict:
        out = {}
        for fn in agent.perception._extra:
            out.update(fn(image))
        return out

    def test_the_agent_emits_the_signal_from_the_card(self):
        self.assertIs(self.signals_of(build_agent('cyberpunk2077'), frame(3))['gadget_ready'], True)

    def test_the_agent_without_the_section_does_not_emit_it(self):
        card, trees = game_files('cyberpunk2077')
        mission = copy.deepcopy(card.data['mission'])
        del mission['skill']['gadget']
        data = dict(card.data, mission=mission,
                    perception={k: v for k, v in card.data['perception'].items() if k != 'skill'})
        bare = GameCard.from_dict(data, base_dir=card.base_dir)
        with mock.patch('agent.tests.test_mission_wiring.game_files', return_value=(bare, trees)):
            agent = build_agent('cyberpunk2077')
        self.assertNotIn('gadget_ready', self.signals_of(agent, frame(3)))


if __name__ == '__main__':
    unittest.main()
