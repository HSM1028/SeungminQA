"""ammo_hud 시험: 탄약 HUD '탄창 | 예비'를 숫자 템플릿으로 읽기(12-05 Head U5). 그림은 카드의 숫자 템플릿 띠로 만든 가짜 HUD다
(청록 세 자리 두 묶음, 사이 빨간 막대, 오른쪽 빨간 네 자리). 실제 프레임 정확도는 모듈 설명과 카드 노트에 있다.
시험: python -m unittest agent.tests.test_ammo_hud"""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from agent.contracts import CARD_KEYS
from agent.perception.ammo_hud import TH, TW, load_digits, make_signals, read_ammo
from agent.tests.test_gamecard import VIRTUAL_CARD
from agent.world.gamecard import GameCard, validate_card

GAME = Path(__file__).resolve().parents[2] / 'games' / 'cyberpunk2077'
CARD = GameCard.load(GAME / 'gamecard.json')
SPEC = CARD.ammo()
DIGITS = load_digits(SPEC['template'], GAME)
CYAN, RED = (70, 215, 225), (230, 60, 55)
NONE = {'ammo_mag': None, 'ammo_reserve': None, 'ammo_empty': None, 'ammo_low': None}


def frame(mag: str, reserve: str, w: int = 1280, h: int = 720, gap: int = 3, mid: int = 30, bg=(25, 25, 30),
          x0: float = 0.76, y0: float = 0.93, masks=None) -> np.ndarray:
    """w x h RGB 프레임: HUD 영역 안 (x0, y0)부터 탄창 세 자리, 빨간 막대, 예비 세 자리, 빨간 네 자리 수(1280 기준 크기에 w/1280 배).
    masks: 숫자가 아닌 글자 -> 12x19 bool 글자 모양(애매한 글자 시험용)."""
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = bg
    k = w / 1280
    x, y = int(x0 * w), int(y0 * h)

    def put(text, color):
        nonlocal x
        for ch in text:
            m = masks[ch] if masks and ch in masks else DIGITS[int(ch)] > 0.5
            if k != 1:
                m = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((round(TW * k), round(TH * k)))) > 127
            img[y:y + m.shape[0], x:x + m.shape[1]][m] = color
            x += m.shape[1] + round(gap * k)

    put(mag, CYAN)
    x += round((mid - gap) * k) // 2
    img[y:y + round(TH * k), x:x + round(3 * k)] = RED                        # 빨간 막대
    x += round((mid - gap) * k) // 2
    put(reserve, CYAN)
    x += round(20 * k)
    put('0042', RED)                                                           # 빨간 네 자리(읽지 않는다)
    return img


class ReadTest(unittest.TestCase):
    def test_template_strip(self):
        self.assertEqual(DIGITS.shape, (10, TH, TW))

    def test_reads_43rd_run_values(self):
        # 43차 20261205-185226: 약 100초 019|160, 150초 000|019, 200초 010|005, 214초 뒤 000|000
        for mag, reserve in (('019', '160'), ('000', '019'), ('010', '005'), ('000', '000'), ('123', '456'), ('789', '888')):
            with self.subTest(f'{mag}|{reserve}'):
                sig = make_signals(SPEC, GAME)(frame(mag, reserve))
                self.assertEqual((sig['ammo_mag'], sig['ammo_reserve']), (int(mag), int(reserve)))

    def test_every_digit_reads_back(self):
        sig = make_signals(SPEC, GAME)
        for text in ('012', '345', '678', '901'):
            with self.subTest(text):
                got = sig(frame(text, text))
                self.assertEqual((got['ammo_mag'], got['ammo_reserve']), (int(text), int(text)))

    def test_flags(self):
        sig = make_signals(SPEC, GAME)
        self.assertEqual(sig(frame('000', '000'))['ammo_empty'], True)
        self.assertEqual(sig(frame('000', '019'))['ammo_empty'], False)                 # 탄창만 빔: 재장전
        self.assertEqual(sig(frame('010', '005'))['ammo_empty'], False)
        low = SPEC['low_total']
        self.assertEqual(sig(frame('%03d' % low, '000'))['ammo_low'], True)
        self.assertEqual(sig(frame('%03d' % (low + 1), '000'))['ammo_low'], False)
        self.assertEqual(sig(frame('%03d' % (low - 4), '004'))['ammo_low'], True)       # 합으로 본다

    def test_scales_with_frame_width(self):
        sig = make_signals(SPEC, GAME)(frame('019', '160', w=1920, h=1080))
        self.assertEqual((sig['ammo_mag'], sig['ammo_reserve']), (19, 160))

    def test_none_when_the_pattern_is_not_there(self):
        sig = make_signals(SPEC, GAME)
        blank = np.zeros((720, 1280, 3), np.uint8)
        self.assertEqual(sig(blank), NONE)                                               # 메뉴·로딩: HUD 없음
        self.assertEqual(sig(frame('019', '16')), NONE)                                   # 다섯 자리: 글자 부족
        self.assertEqual(sig(frame('019', '160', mid=3)), NONE)                           # 묶음 사이 간격이 없다
        crop = frame('019', '160')
        crop[..., 1:] = crop[..., :1]                                                     # 청록이 아니다(회색)
        self.assertEqual(sig(crop), NONE)

    def test_ambiguous_glyph_is_refused(self):
        # 3과 8 사이 글자: 3 모양에 8이 더하는 화소(43개) 가운데 24개를 얹으면 3과 8의 점수 차가 0.01이라 읽지 않는다(40~43차 3·8 뒤바뀜을 거른다)
        three, eight = DIGITS[3] > 0.5, DIGITS[8] > 0.5
        extra = np.argwhere(eight & ~three)

        def between(n):
            m = three.copy()
            for y, x in extra[:n]:
                m[y, x] = True
            return m

        sig = make_signals(SPEC, GAME)
        self.assertEqual(sig(frame('x19', '160', masks={'x': between(24)})), NONE)
        self.assertEqual(sig(frame('x19', '160', masks={'x': between(0)}))['ammo_mag'], 319)     # 3 쪽으로 멀면 읽는다
        self.assertEqual(sig(frame('x19', '160', masks={'x': between(len(extra))}))['ammo_mag'], 819)   # 8 쪽으로 멀면 읽는다
        self.assertEqual(sig(frame('319', '160'))['ammo_mag'], 319)                       # 깨끗한 3은 읽는다
        self.assertEqual(sig(frame('819', '160'))['ammo_mag'], 819)

    def test_margin_and_match_min_gate_the_score(self):
        img = frame('019', '160')
        rect = img[648:713, 934:1267]
        self.assertIsNone(read_ammo(rect, DIGITS, dict(SPEC, margin=1.0)))                # 둘째와의 차이가 늘 모자라다
        self.assertIsNone(read_ammo(rect, DIGITS, dict(SPEC, match_min=0.999999)))        # 점수가 늘 모자란다
        self.assertEqual(read_ammo(rect, DIGITS, SPEC), (19, 160))

    def test_bad_template(self):
        with tempfile.TemporaryDirectory() as d:
            Image.fromarray(np.zeros((TH, 9 * TW), np.uint8)).save(Path(d) / 'bad.png')
            with self.assertRaises(ValueError):
                load_digits('bad.png', Path(d))
            with self.assertRaises(ValueError):
                load_digits('missing.png', Path(d))


class CardTest(unittest.TestCase):
    def test_cyberpunk_card_section(self):
        spec = dict(SPEC)
        spec.pop('note')
        self.assertEqual(spec, {'ref_width': 1280, 'cyan': [110, 110, 40], 'glyph_h': [14, 26], 'glyph_w': [3, 18],
                                'match_min': 0.7, 'margin': 0.02, 'low_total': 10, 'template': 'templates/ammo_digits.png',
                                'rect': CARD.data['screen']['hud_rois']['ammo']})
        self.assertEqual(spec['rect'], [0.73, 0.9, 0.99, 0.99])

    def test_without_the_section_it_is_off(self):
        data = dict(CARD.data, perception={k: v for k, v in CARD.data['perception'].items() if k != 'ammo'})
        data['mission'] = {k: v for k, v in data['mission'].items() if k != 'weapon'}   # mission.weapon은 perception.ammo를 요구
        self.assertIsNone(GameCard.from_dict(data, base_dir=CARD.base_dir).ammo())

    def test_accessor_returns_a_copy_and_keeps_own_values(self):
        mine = CARD.ammo()
        mine['cyan'][0] = 0
        self.assertEqual(CARD.ammo()['cyan'], [110, 110, 40])
        data = dict(CARD.data, perception=dict(CARD.data['perception'], ammo={'template': 't.png', 'rect': [0, 0, 1, 1], 'low_total': 3}))
        got = GameCard.from_dict(data, base_dir=CARD.base_dir).ammo()
        self.assertEqual((got['rect'], got['low_total'], got['margin']), ([0, 0, 1, 1], 3, 0.02))

    def test_section_validation(self):
        self.assertIn('perception.ammo', CARD_KEYS)
        ok = {'template': 'templates/ammo_digits.png', 'rect': [0.73, 0.9, 0.99, 0.99]}
        card = lambda sec, **screen: dict(VIRTUAL_CARD, perception={'ammo': sec}, **({'screen': screen} if screen else {}))
        self.assertEqual(validate_card(card(ok)), [])
        self.assertEqual(validate_card(card({'template': 't.png'}, hud_rois={'ammo': [0.7, 0.9, 1.0, 1.0]})), [])   # rect는 hud_rois에서
        problems = validate_card(card({'template': 't.png'}))                                                       # hud_rois도 없다
        self.assertTrue(any('perception.ammo.rect' in p for p in problems), problems)
        for key, bad in (('template', None), ('template', ''), ('rect', [0.9, 0.9, 0.5, 0.99]), ('ref_width', 0),
                         ('cyan', [110, 110]), ('cyan', [110, 110, 300]), ('glyph_h', [26, 14]), ('glyph_h', [0, 26]),
                         ('glyph_w', [3.5, 18]), ('match_min', 1.0), ('match_min', 0), ('margin', 1.0), ('margin', -0.1),
                         ('low_total', -1), ('low_total', 2.5)):
            with self.subTest(key=key, bad=bad):
                sec = dict(ok)
                if bad is None:
                    sec.pop(key)
                else:
                    sec[key] = bad
                problems = validate_card(card(sec))
                self.assertTrue(any(f'perception.ammo.{key}' in p for p in problems), problems)

    def test_cyberpunk_card_still_validates(self):
        self.assertEqual(validate_card(CARD.data), [])


class AgentWiringTest(unittest.TestCase):
    def test_the_agent_emits_the_ammo_signals_from_the_card(self):
        from agent.tests.test_mission_wiring import build_agent
        agent = build_agent('cyberpunk2077')
        out = {}
        for fn in agent.perception._extra:
            out.update(fn(frame('019', '160')))
        self.assertEqual((out['ammo_mag'], out['ammo_reserve'], out['ammo_empty'], out['ammo_low']), (19, 160, False, False))


if __name__ == '__main__':
    unittest.main()
