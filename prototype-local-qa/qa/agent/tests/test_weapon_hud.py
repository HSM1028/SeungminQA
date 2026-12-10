"""weapon_hud 시험: 무기 HUD(빨간 윤곽 아이콘+이름)를 템플릿으로 읽기(A1). 그림은 카드의 무기 템플릿을 빨강으로 붙인 가짜 HUD다.
실제 프레임 근거는 카드 노트에 있다.
시험: python -m unittest agent.tests.test_weapon_hud"""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from agent.contracts import CARD_KEYS
from agent.perception import ammo_hud
from agent.perception.weapon_hud import load_templates, make_signals, match_weapon
from agent.tests.test_ammo_hud import frame as ammo_frame
from agent.tests.test_gamecard import VIRTUAL_CARD
from agent.world.gamecard import GameCard, validate_card

GAME = Path(__file__).resolve().parents[2] / 'games' / 'cyberpunk2077'
CARD = GameCard.load(GAME / 'gamecard.json')
SPEC = CARD.weapon_hud()
RED, BG = (230, 60, 55), (25, 25, 30)
X0, Y0 = 1070, 642                              # 1280x720에서 영역 왼쪽 위
PLACE = {'kongou+dying_night': (20, 12), 'dying_night': (40, 10), 'nehan': (35, 22), 'satori': (10, 24)}      # 영역 안 붙일 자리
CLASSES = {'kongou+dying_night': 'pistol', 'dying_night': 'pistol', 'nehan': 'melee', 'satori': 'melee'}
NONE = {'weapon_name': None, 'weapon_class': None, 'weapon_slot': None}
UNKNOWN = {'weapon_name': None, 'weapon_class': 'unknown', 'weapon_slot': None}


def mask_of(name: str) -> np.ndarray:
    path = next(t['template'] for t in SPEC['templates'] if t['name'] == name)
    with Image.open(GAME / path) as im:
        return np.asarray(im.convert('L')) > 127


def blank() -> np.ndarray:
    img = np.zeros((720, 1280, 3), np.uint8)
    img[:] = BG
    return img


def frame(name: str, dx: int = 0, dy: int = 0) -> np.ndarray:
    """1280x720 RGB 프레임: 무기 템플릿을 영역 안 PLACE 자리에서 (dx, dy) 옮겨 빨강으로 붙인다."""
    img = blank()
    m = mask_of(name)
    x, y = X0 + PLACE[name][0] + dx, Y0 + PLACE[name][1] + dy
    img[y:y + m.shape[0], x:x + m.shape[1]][m] = RED
    return img


def expected(name: str) -> dict:
    return {'weapon_name': name, 'weapon_class': CLASSES[name], 'weapon_slot': None}


class ReadTest(unittest.TestCase):
    def test_reads_the_three_weapons(self):
        sig = make_signals(SPEC, GAME)
        for name in PLACE:
            with self.subTest(name):
                self.assertEqual(sig(frame(name)), expected(name))

    def test_reads_after_a_few_px_of_shake(self):
        sig = make_signals(SPEC, GAME)
        for name in PLACE:
            for dx, dy in ((-5, -4), (5, 4), (-3, 3), (4, -5)):
                with self.subTest(name=name, dx=dx, dy=dy):
                    self.assertEqual(sig(frame(name, dx, dy)), expected(name))

    def test_scales_with_frame_width(self):
        big = np.repeat(np.repeat(frame('nehan'), 2, axis=0), 2, axis=1)                 # 2560x1440
        self.assertEqual(make_signals(SPEC, GAME)(big), expected('nehan'))

    def test_blank_and_random_red_do_not_match(self):
        sig = make_signals(SPEC, GAME)
        self.assertEqual(sig(blank()), NONE)                                             # 메뉴·로딩: HUD 없음
        solid = blank()
        solid[Y0:718, X0:1218] = RED
        self.assertEqual(sig(solid), NONE)                                               # 영역이 통째로 빨갛다
        rng = np.random.default_rng(0)
        for density in (0.1, 0.3, 0.6):
            noise = blank()
            noise[Y0:718, X0:1218][rng.random((718 - Y0, 1218 - X0)) < density] = RED
            with self.subTest(density=density):
                self.assertEqual(sig(noise), NONE)

    def test_other_colors_do_not_match(self):
        img = frame('nehan')
        img[..., 1:] = img[..., :1]                                                      # 빨강이 아니다(회색)
        self.assertEqual(make_signals(SPEC, GAME)(img), NONE)

    def test_unknown_only_when_the_ammo_hud_reads(self):
        ammo = ammo_hud.make_signals(CARD.ammo(), GAME)
        sig = make_signals(SPEC, GAME, lambda image: ammo(image)['ammo_mag'] is not None)
        self.assertEqual(sig(ammo_frame('019', '160')), UNKNOWN)                         # 무기는 모르는데 탄약은 읽힌다
        self.assertEqual(sig(blank()), NONE)                                             # 탄약도 안 읽힌다
        self.assertEqual(sig(frame('dying_night')), expected('dying_night'))             # 일치하면 그 항목
        self.assertEqual(make_signals(SPEC, GAME)(ammo_frame('019', '160')), NONE)       # ammo_present가 없으면 unknown이 없다

    def test_min_pixels_match_min_and_margin_gate_the_match(self):
        templates = load_templates(SPEC, GAME)
        crop = frame('dying_night')[Y0:718, X0:1218]
        self.assertEqual(match_weapon(crop, templates, SPEC), ('dying_night', 'pistol'))
        self.assertIsNone(match_weapon(crop, templates, dict(SPEC, min_pixels=100000)))  # 빨간 화소가 모자란다
        self.assertIsNone(match_weapon(crop, templates, dict(SPEC, match_min=1.01)))     # 점수가 늘 모자란다
        self.assertIsNone(match_weapon(crop, templates, dict(SPEC, margin=2.0)))         # 둘째와의 차이가 늘 모자라다

    def test_bad_template(self):
        with tempfile.TemporaryDirectory() as d:
            Image.fromarray(np.zeros((20, 200), np.uint8)).save(Path(d) / 'wide.png')    # 영역보다 넓다
            Image.fromarray(np.zeros((90, 20), np.uint8)).save(Path(d) / 'tall.png')     # 영역보다 높다
            for path in ('wide.png', 'tall.png', 'missing.png'):
                with self.subTest(path), self.assertRaises(ValueError):
                    load_templates(dict(SPEC, templates=[{'name': 'x', 'class': 'pistol', 'template': path}]), Path(d))


class CardTest(unittest.TestCase):
    OK = {'rect': [0.83594, 0.89167, 0.95156, 0.99722],
          'templates': [{'name': 'nehan', 'class': 'melee', 'template': 'templates/weapon_nehan.png'}]}

    def test_cyberpunk_card_section(self):
        spec = dict(SPEC)
        spec.pop('note')
        self.assertEqual(spec, {
            'rect': [0.83594, 0.89167, 0.95156, 0.99722], 'ref_width': 1280, 'red': [130, 60, 50], 'min_pixels': 150,
            'match_min': 0.65, 'margin': 0.15,
            'templates': [
                {'name': 'kongou+dying_night', 'class': 'pistol', 'template': 'templates/weapon_akimbo_kongou_dying_night.png'},
                {'name': 'dying_night', 'class': 'pistol', 'template': 'templates/weapon_dying_night.png'},
                {'name': 'nehan', 'class': 'melee', 'template': 'templates/weapon_nehan.png'},
                {'name': 'satori', 'class': 'melee', 'template': 'templates/weapon_satori.png'}]})
        self.assertEqual(validate_card(CARD.data), [])

    def test_without_the_section_it_is_off(self):
        data = dict(CARD.data, perception={k: v for k, v in CARD.data['perception'].items() if k != 'weapon'})
        self.assertIsNone(GameCard.from_dict(data, base_dir=CARD.base_dir).weapon_hud())

    def test_accessor_returns_a_copy_and_fills_defaults(self):
        mine = CARD.weapon_hud()
        mine['templates'][0]['name'] = 'x'
        self.assertEqual(CARD.weapon_hud()['templates'][0]['name'], 'kongou+dying_night')
        data = dict(CARD.data, perception=dict(CARD.data['perception'], weapon=dict(self.OK, margin=0.2)))
        got = GameCard.from_dict(data, base_dir=CARD.base_dir).weapon_hud()
        self.assertEqual((got['ref_width'], got['red'], got['min_pixels'], got['match_min'], got['margin']),
                         (1280, [130, 60, 50], 150, 0.65, 0.2))

    def test_section_validation(self):
        self.assertIn('perception.weapon', CARD_KEYS)
        card = lambda sec: dict(VIRTUAL_CARD, perception={'weapon': sec})
        self.assertEqual(validate_card(card(self.OK)), [])
        for key, bad in (('rect', None), ('rect', [0.9, 0.9, 0.5, 0.99]), ('templates', None), ('templates', []),
                         ('templates', 'x'), ('ref_width', 0), ('red', [130, 60]), ('red', [130, 60, 300]),
                         ('min_pixels', 0), ('min_pixels', 1.5), ('match_min', 1.0), ('match_min', 0), ('margin', 1.0),
                         ('margin', -0.1)):
            with self.subTest(key=key, bad=bad):
                sec = dict(self.OK)
                if bad is None:
                    sec.pop(key)
                else:
                    sec[key] = bad
                problems = validate_card(card(sec))
                self.assertTrue(any(f'perception.weapon.{key}' in p for p in problems), problems)
        item = self.OK['templates'][0]
        for key, bad in (('name', None), ('name', ''), ('class', None), ('class', 'bow'), ('class', 'unknown'),
                         ('template', None), ('template', 3)):
            with self.subTest(key=key, bad=bad):
                entry = dict(item)
                if bad is None:
                    entry.pop(key)
                else:
                    entry[key] = bad
                problems = validate_card(card(dict(self.OK, templates=[entry])))
                self.assertTrue(any(f'perception.weapon.templates[0].{key}' in p for p in problems), problems)
        for sec, text in (('x', 'perception.weapon: 객체가 아님'),
                          (dict(self.OK, templates=['x']), 'perception.weapon.templates[0]: 객체가 아님')):
            with self.subTest(text):
                problems = validate_card(card(sec))
                self.assertTrue(any(text in p for p in problems), problems)


class AgentWiringTest(unittest.TestCase):
    def test_the_agent_emits_the_weapon_signals_from_the_card(self):
        from agent.tests.test_mission_wiring import build_agent
        agent = build_agent('cyberpunk2077')

        def run(image):
            out = {}
            for fn in agent.perception._extra:
                out.update(fn(image))
            return {k: out[k] for k in NONE}

        self.assertEqual(run(frame('kongou+dying_night')), expected('kongou+dying_night'))
        self.assertEqual(run(ammo_frame('019', '160')), UNKNOWN)
        self.assertEqual(run(blank()), NONE)


if __name__ == '__main__':
    unittest.main()
