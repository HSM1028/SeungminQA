"""prompt_hud 시험: 오른쪽 아래 키 안내 목록을 템플릿으로 읽어 in_vehicle·weapon_drawn 내기(A1b). 그림은 카드의 안내 템플릿을 어두운
합성 프레임의 영역 안에 빨강으로 붙인 가짜 HUD다. 실제 프레임 근거는 모듈 설명과 카드 노트에 있다.
시험: python -m unittest agent.tests.test_prompt_hud"""
import copy
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
from PIL import Image

from agent.contracts import CARD_KEYS
from agent.perception.prompt_hud import load_template, make_signals
from agent.tests.test_gamecard import VIRTUAL_CARD
from agent.tests.test_mission_wiring import build_agent, game_files
from agent.world.gamecard import GameCard, validate_card

GAME = Path(__file__).resolve().parents[2] / 'games' / 'cyberpunk2077'
CARD = GameCard.load(GAME / 'gamecard.json')
SPEC = CARD.prompt_hud()
RED, BG = (230, 60, 55), (20, 20, 24)
X, Y, LINE = 1020, 486, 34                      # 1280x720에서 첫 안내 줄 왼쪽 위와 줄 간격(영역은 x 1010~1245, y 480~660)
NONE = {'in_vehicle': None, 'weapon_drawn': None}
SINGLE = {'draw_weapon': (None, False), 'switch_camera': (True, None), 'get_off': (True, None), 'dodge_dash': (False, None),
          'reload': (None, True), 'holster_weapon': (True, True), 'fast_attack': (None, True), 'crouch': (False, None)}


def mask_of(name: str) -> np.ndarray:
    path = SPEC['templates'][name]
    with Image.open(GAME / (path if isinstance(path, str) else path[0])) as im:      # 목록이면 첫 그림(전체 글자)
        return np.asarray(im.convert('L')) > 127


def frame(*names: str, color=RED, bg=BG, x: int = X, size=(1280, 720)) -> np.ndarray:
    """RGB 프레임: 1280x720에 안내 템플릿들을 (x, Y)부터 한 줄씩 color로 붙이고 size (폭, 높이)로 늘린다."""
    img = np.zeros((720, 1280, 3), np.uint8)
    img[:] = bg
    for i, name in enumerate(names):
        m = mask_of(name)
        y = Y + i * LINE
        img[y:y + m.shape[0], x:x + m.shape[1]][m] = color
    if size != (1280, 720):
        img = cv2.resize(img, size, interpolation=cv2.INTER_LINEAR)
    return img


def expected(in_vehicle, weapon_drawn) -> dict:
    return {'in_vehicle': in_vehicle, 'weapon_drawn': weapon_drawn}


class ReadTest(unittest.TestCase):
    def check(self, cases):
        sig = make_signals(SPEC, GAME)
        for names, want in cases:
            with self.subTest(names=names):
                self.assertEqual(sig(frame(*names)), expected(*want))

    def test_each_prompt_alone(self):
        self.check(((name,), want) for name, want in SINGLE.items())

    def test_prompt_lists(self):
        self.check(((('switch_camera', 'get_off', 'holster_weapon'), (True, True)),
                    (('draw_weapon', 'dodge_dash', 'crouch'), (False, False)),
                    (('reload', 'fast_attack', 'dodge_dash', 'crouch'), (False, True))))

    def test_conflict_is_none(self):
        self.check(((('get_off', 'crouch'), (None, None)),
                    (('reload', 'draw_weapon'), (None, None)),
                    (('holster_weapon', 'dodge_dash'), (None, True)),
                    (('draw_weapon', 'fast_attack', 'switch_camera'), (True, None))))

    def test_every_part_of_a_listed_prompt_must_match(self):
        spec = dict(SPEC, templates=dict(SPEC['templates'], draw_weapon=[SPEC['templates']['draw_weapon'][0],
                                                                       SPEC['templates']['get_off']]))
        sig = make_signals(spec, GAME)
        self.assertEqual(sig(frame('draw_weapon')), NONE)
        self.assertEqual(sig(frame('draw_weapon', 'get_off')), expected(True, False))

    def test_real_cycle_weapon_frame_is_not_draw_weapon(self):
        # 12-06 000857 실프레임의 빨강 마스크(차 안 'Cycle Weapon', Holster Weapon은 흐려 안 맞음). 전체 그림만으로는 draw_weapon이 0.924였다.
        with Image.open(Path(__file__).parent / 'fixtures' / 'prompt_cycle_weapon_mask.png') as im:
            mask = np.asarray(im.convert('L')) > 127
        img = np.zeros((720, 1280, 3), np.uint8)
        img[:] = BG
        img[480:660, 1010:1245][mask] = RED
        self.assertIsNot(make_signals(SPEC, GAME)(img)['weapon_drawn'], False)
        full_only = dict(SPEC, templates=dict(SPEC['templates'], draw_weapon=SPEC['templates']['draw_weapon'][0]))
        self.assertIs(make_signals(full_only, GAME)(img)['weapon_drawn'], False)

    def test_nothing_matches(self):
        sig = make_signals(SPEC, GAME)
        self.assertEqual(sig(frame()), NONE)                                             # 안내 없음
        self.assertEqual(sig(np.zeros((720, 1280, 3), np.uint8)), NONE)                  # 검은 화면: 로딩
        self.assertEqual(sig(frame('get_off', color=(230, 230, 230))), NONE)             # 빨강이 아닌 글자
        self.assertEqual(sig(frame('get_off', x=500)), NONE)                             # 영역 밖
        self.assertEqual(sig(frame(bg=RED)), NONE)                                       # 화면이 통째로 빨갛다
        noise = frame()
        region = noise[480:660, 1010:1245]
        region[np.random.default_rng(0).random(region.shape[:2]) < 0.3] = RED
        self.assertEqual(sig(noise), NONE)

    def test_min_pixels_and_match_min_gate_the_match(self):
        img = frame('crouch')
        n = int(mask_of('crouch').sum())
        self.assertEqual(make_signals(dict(SPEC, min_pixels=n), GAME)(img), expected(False, None))
        self.assertEqual(make_signals(dict(SPEC, min_pixels=n + 1), GAME)(img), NONE)
        half = img.copy()
        half[Y:Y + LINE, X + mask_of('crouch').shape[1] // 2:] = BG                      # 글자 절반만 남았다
        self.assertEqual(make_signals(SPEC, GAME)(half), NONE)

    def test_scales_with_frame_width(self):
        sig = make_signals(SPEC, GAME)
        self.assertEqual(sig(frame('draw_weapon', 'dodge_dash', size=(1920, 1080))), expected(False, False))
        self.assertEqual(sig(frame('get_off', 'holster_weapon', size=(1920, 1080))), expected(True, True))

    def test_flat_frame_does_not_raise(self):
        self.assertEqual(make_signals(SPEC, GAME)(np.full((50, 1000, 3), RED, np.uint8)), NONE)      # 영역이 템플릿보다 낮다

    def test_bad_template(self):
        with self.assertRaises(ValueError):
            load_template('missing.png', GAME)
        with self.assertRaises(ValueError):
            make_signals(dict(SPEC, templates={'reload': 'templates/missing.png'}), GAME)


class CardTest(unittest.TestCase):
    def test_cyberpunk_card_section(self):
        spec = dict(SPEC)
        spec.pop('note')
        names = list(SINGLE)
        self.assertEqual(spec, {
            'rect': [0.7890625, 0.6666667, 0.97265625, 0.9166666], 'ref_width': 1280, 'red': [130, 60, 50], 'min_pixels': 80,
            'match_min': 0.9, 'templates': dict({n: f'templates/prompt_{n}.png' for n in names},
                                              draw_weapon=['templates/prompt_draw_weapon.png', 'templates/prompt_draw_word.png']),
            'signals': {'in_vehicle': {'true': ['get_off', 'switch_camera', 'holster_weapon'], 'false': ['dodge_dash', 'crouch']},
                        'weapon_drawn': {'true': ['reload', 'fast_attack', 'holster_weapon'], 'false': ['draw_weapon']}}})
        self.assertEqual(validate_card(CARD.data), [])

    def test_the_pairs_come_from_the_card(self):
        signals = copy.deepcopy(SPEC['signals'])
        signals['in_vehicle'] = {'true': ['crouch'], 'false': ['get_off']}
        sig = make_signals(dict(SPEC, signals=signals), GAME)
        self.assertEqual(sig(frame('crouch')), expected(True, None))
        self.assertEqual(sig(frame('get_off')), expected(False, None))

    def test_without_the_section_it_is_off(self):
        data = dict(CARD.data, perception={k: v for k, v in CARD.data['perception'].items() if k != 'prompts'})
        self.assertEqual(validate_card(data), [])
        self.assertIsNone(GameCard.from_dict(data, base_dir=CARD.base_dir).prompt_hud())
        self.assertIsNone(GameCard.from_dict(copy.deepcopy(VIRTUAL_CARD)).prompt_hud())

    def test_accessor_fills_defaults_and_returns_a_copy(self):
        mine = CARD.prompt_hud()
        mine['signals']['in_vehicle']['true'].clear()
        self.assertEqual(CARD.prompt_hud()['signals'], SPEC['signals'])
        own = {k: SPEC[k] for k in ('rect', 'templates', 'signals')}
        data = dict(CARD.data, perception=dict(CARD.data['perception'], prompts=own))
        got = GameCard.from_dict(data, base_dir=CARD.base_dir).prompt_hud()
        self.assertEqual((got['ref_width'], got['red'], got['min_pixels'], got['match_min']), (1280, [130, 60, 50], 80, 0.9))

    def test_section_validation(self):
        self.assertIn('perception.prompts', CARD_KEYS)
        pairs = {'in_vehicle': {'true': ['a'], 'false': ['b']}, 'weapon_drawn': {'true': ['a'], 'false': ['b']}}
        ok = {'rect': [0.7, 0.6, 1.0, 0.9], 'templates': {'a': 'a.png', 'b': 'b.png'}, 'signals': pairs}
        card = lambda sec: dict(VIRTUAL_CARD, perception={'prompts': sec})
        self.assertEqual(validate_card(card(ok)), [])

        def vehicle(sides):
            return dict(pairs, in_vehicle=sides)

        cases = (('', 'x'), ('.rect', {'rect': None}), ('.rect', {'rect': [0.9, 0.6, 0.5, 0.9]}),
                 ('.templates', {'templates': None}), ('.templates', {'templates': {}}), ('.templates', {'templates': ['a.png']}),
                 ('.templates.a', {'templates': {'a': '', 'b': 'b.png'}}),
                 ('.templates.a', {'templates': {'a': [], 'b': 'b.png'}}),
                 ('.templates.a', {'templates': {'a': ['a.png', ''], 'b': 'b.png'}}),
                 ('.signals', {'signals': None}), ('.signals', {'signals': {'in_vehicle': pairs['in_vehicle']}}),
                 ('.signals', {'signals': dict(pairs, other=pairs['in_vehicle'])}),
                 ('.signals.in_vehicle', {'signals': vehicle(['a'])}),
                 ('.signals.in_vehicle', {'signals': vehicle({'true': ['a']})}),
                 ('.signals.in_vehicle.true', {'signals': vehicle({'true': [], 'false': ['b']})}),
                 ('.signals.in_vehicle.true', {'signals': vehicle({'true': 'a', 'false': ['b']})}),
                 ('.signals.in_vehicle.false', {'signals': vehicle({'true': ['a'], 'false': ['nowhere']})}),
                 ('.signals.in_vehicle.false', {'signals': vehicle({'true': ['a'], 'false': [['b']]})}),
                 ('.signals.in_vehicle:', {'signals': vehicle({'true': ['a'], 'false': ['a', 'b']})}),
                 ('.ref_width', {'ref_width': 0}), ('.red', {'red': [130, 60]}), ('.red', {'red': [130, 60, 300]}),
                 ('.min_pixels', {'min_pixels': 0}), ('.min_pixels', {'min_pixels': 2.5}),
                 ('.match_min', {'match_min': 0}), ('.match_min', {'match_min': 1.0}))
        for key, change in cases:
            with self.subTest(key=key, change=change):
                sec = dict(ok, **change) if isinstance(change, dict) else change
                problems = validate_card(card(sec))
                self.assertTrue(any(f'perception.prompts{key}' in p for p in problems), problems)
                with self.assertRaises(ValueError):
                    GameCard.from_dict(card(sec))


class AgentWiringTest(unittest.TestCase):
    @staticmethod
    def signals_of(agent, image) -> dict:
        out = {}
        for fn in agent.perception._extra:
            out.update(fn(image))
        return out

    def test_the_agent_emits_the_signals_from_the_card(self):
        out = self.signals_of(build_agent('cyberpunk2077'), frame('get_off', 'holster_weapon'))
        self.assertEqual({k: out[k] for k in NONE}, expected(True, True))

    def test_the_agent_without_the_section_emits_neither(self):
        card, trees = game_files('cyberpunk2077')
        data = dict(card.data, perception={k: v for k, v in card.data['perception'].items() if k != 'prompts'})
        bare = GameCard.from_dict(data, base_dir=card.base_dir)
        with mock.patch('agent.tests.test_mission_wiring.game_files', return_value=(bare, trees)):
            agent = build_agent('cyberpunk2077')
        out = self.signals_of(agent, frame('get_off', 'holster_weapon'))
        self.assertFalse(set(NONE) & set(out))


if __name__ == '__main__':
    unittest.main()
