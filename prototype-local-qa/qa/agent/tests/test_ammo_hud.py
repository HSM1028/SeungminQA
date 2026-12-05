"""ammo_hud 시험: 탄약 HUD(청록 탄창, 빨간 예비)를 숫자 템플릿으로 읽기(12-05 Head U5, A1a). 그림은 카드의 숫자 템플릿 띠로 만든 가짜
HUD다(두 자루: 청록 세 자리 두 묶음, 사이 빨간 막대, 오른쪽 빨간 네 자리. 한 자루: 청록 세 자리와 빨간 네 자리). 실제 프레임 근거는 모듈
설명과 카드 노트에 있다.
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
RED_DIGITS = load_digits(SPEC['red_template'], GAME)
CYAN, RED = (70, 215, 225), (230, 60, 55)
NONE = {'ammo_mag': None, 'ammo_reserve': None, 'ammo_empty': None, 'ammo_low': None, 'ammo_mag_left': None,
        'ammo_mag_right': None}


def frame(left: str, right: str = None, reserve: str = '0148', w: int = 1280, h: int = 720, gap: int = 3, mid: int = 30,
          space: int = 10, inner: int = 3, bar: bool = True, bg=(25, 25, 30), x0: float = 0.76, y0: float = 0.93,
          masks=None) -> np.ndarray:
    """w x h RGB 프레임: HUD 영역 안 (x0, y0)부터 청록 left, right가 있으면(두 자루) 빨간 막대(bar)와 청록 right, 그 뒤 빨간 reserve
    (1280 기준 크기에 w/1280 배). 청록 끝과 첫 빨간 숫자의 간격은 gap + space, 빨간 숫자 사이는 inner.
    masks: 숫자가 아닌 글자 -> 12x19 bool 글자 모양(애매한 글자 시험용)."""
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = bg
    k = w / 1280
    x, y = int(x0 * w), int(y0 * h)

    def put(text, color, digits, between):
        nonlocal x
        for ch in text:
            m = masks[ch] if masks and ch in masks else digits[int(ch)] > 0.5
            if k != 1:
                m = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((round(TW * k), round(TH * k)))) > 127
            img[y:y + m.shape[0], x:x + m.shape[1]][m] = color
            x += m.shape[1] + round(between * k)

    put(left, CYAN, DIGITS, gap)
    if right is not None:
        x += round((mid - gap) * k) // 2
        if bar:
            img[y:y + round(TH * k), x:x + round(3 * k)] = RED                    # 빨간 막대
        x += round((mid - gap) * k) // 2
        put(right, CYAN, DIGITS, gap)
    x += round(space * k)
    put(reserve, RED, RED_DIGITS, inner)
    return img


def values(sig: dict) -> tuple:
    return sig['ammo_mag'], sig['ammo_reserve'], sig['ammo_mag_left'], sig['ammo_mag_right']


class ReadTest(unittest.TestCase):
    def test_template_strip(self):
        self.assertEqual(DIGITS.shape, (10, TH, TW))
        self.assertEqual(RED_DIGITS.shape, (10, TH, TW))

    def test_reads_two_guns(self):
        # 청록 두 묶음은 두 자루의 탄창(합), 빨간 네 자리가 예비. 빨간 수는 43차 20261205-185226의 값
        sig = make_signals(SPEC, GAME)
        for left, right, reserve in (('012', '020', '0148'), ('000', '019', '0060'), ('010', '005', '0040'),
                                     ('000', '000', '0028'), ('000', '000', '0008'), ('123', '456', '0000')):
            with self.subTest(f'{left}|{right} {reserve}'):
                self.assertEqual(values(sig(frame(left, right, reserve))),
                                 (int(left) + int(right), int(reserve), int(left), int(right)))

    def test_reads_one_gun(self):
        # 치료·운전 중: 청록 세 자리(탄창) + 빨간 네 자리(예비)
        sig = make_signals(SPEC, GAME)
        for mag, reserve in (('019', '0160'), ('000', '0040'), ('123', '4567')):
            with self.subTest(f'{mag} {reserve}'):
                self.assertEqual(values(sig(frame(mag, reserve=reserve))), (int(mag), int(reserve), None, None))

    def test_every_digit_reads_back(self):
        sig = make_signals(SPEC, GAME)
        for left, right, reserve in (('012', '345', '6789'), ('678', '901', '2345'), ('234', '567', '8901')):
            with self.subTest(f'{left}|{right} {reserve}'):
                self.assertEqual(values(sig(frame(left, right, reserve)))[1:], (int(reserve), int(left), int(right)))

    def test_flags(self):
        sig = make_signals(SPEC, GAME)
        self.assertEqual(sig(frame('000', '000', '0000'))['ammo_empty'], True)
        self.assertEqual(sig(frame('000', '000', '0040'))['ammo_empty'], False)        # 탄창만 빔: 재장전
        self.assertEqual(sig(frame('000', '019', '0000'))['ammo_empty'], False)        # 한 자루는 남았다
        self.assertEqual(sig(frame('010', '005', '0000'))['ammo_empty'], False)
        low = SPEC['low_total']
        self.assertEqual(sig(frame('000', '000', '%04d' % low))['ammo_low'], True)
        self.assertEqual(sig(frame('000', '000', '%04d' % (low + 1)))['ammo_low'], False)
        self.assertEqual(sig(frame('%03d' % (low - 6), '002', '0004'))['ammo_low'], True)     # 두 탄창과 예비의 합으로 본다
        self.assertEqual(sig(frame('%03d' % (low - 6), '003', '0004'))['ammo_low'], False)

    def test_one_gun_all_zero_is_not_an_empty_gun(self):
        # 한 자루만 보이면 숨은 다른 자루의 탄을 알 수 없다: 000 0000은 읽지 않는다
        sig = make_signals(SPEC, GAME)
        self.assertEqual(sig(frame('000', reserve='0000')), NONE)
        self.assertEqual(sig(frame('000', reserve='0040'))['ammo_empty'], False)
        self.assertEqual(sig(frame('001', reserve='0000'))['ammo_empty'], False)
        self.assertEqual(sig(frame('000', '000', '0000'))['ammo_empty'], True)

    def test_scales_with_frame_width(self):
        sig = make_signals(SPEC, GAME)
        self.assertEqual(values(sig(frame('019', '160', '0148', w=1920, h=1080))), (179, 148, 19, 160))
        self.assertEqual(values(sig(frame('019', reserve='0160', w=1920, h=1080))), (19, 160, None, None))

    def test_none_when_the_pattern_is_not_there(self):
        sig = make_signals(SPEC, GAME)
        blank = np.zeros((720, 1280, 3), np.uint8)
        self.assertEqual(sig(blank), NONE)                                               # 메뉴·로딩: HUD 없음
        self.assertEqual(sig(frame('012', '02')), NONE)                                  # 청록 다섯 자
        self.assertEqual(sig(frame('0123')), NONE)                                       # 청록 네 자
        self.assertEqual(sig(frame('01')), NONE)                                         # 청록 두 자
        self.assertEqual(sig(frame('012', '020', mid=3)), NONE)                          # 묶음 사이 간격이 없다
        crop = frame('012', '020')
        crop[..., 1:] = crop[..., :1]                                                    # 청록이 아니다(회색)
        self.assertEqual(sig(crop), NONE)

    def test_none_without_the_red_reserve(self):
        sig = make_signals(SPEC, GAME)
        for right in ('020', None):
            with self.subTest(right=right):
                self.assertEqual(sig(frame('012', right, '')), NONE)                     # 빨강 없음: 탄창만 내지 않는다
                self.assertEqual(sig(frame('012', right, '014')), NONE)                  # 빨강 세 자
        gap, inner = SPEC['red_gap'], SPEC['red_inner']
        self.assertEqual(sig(frame('012', '020', space=gap - 3))['ammo_reserve'], 148)   # 청록 끝에서 red_gap까지
        self.assertEqual(sig(frame('012', '020', space=gap - 2)), NONE)
        self.assertEqual(sig(frame('012', '020', inner=inner))['ammo_reserve'], 148)     # 빨간 숫자 사이 red_inner까지
        self.assertEqual(sig(frame('012', '020', inner=inner + 1)), NONE)

    def test_none_when_the_right_group_is_missing(self):
        # 두 자루인데 오른쪽 청록 묶음이 없다: 왼 묶음 + 빨간 막대 + 빨간 예비를 한 자루로 읽지 않는다
        sig = make_signals(SPEC, GAME)
        self.assertEqual(sig(frame('012', '', '0148')), NONE)
        self.assertEqual(sig(frame('012', '', '0148', space=55)), NONE)                   # 오른쪽 묶음 자리가 비어 있다

    def test_one_gun_is_refused_next_to_a_separator_bar(self):
        # 두 자루인데 왼쪽 묶음을 못 읽으면 막대가 남는다: 한 자루로 읽지 않는다
        sig = make_signals(SPEC, GAME)
        self.assertEqual(sig(frame('', '019', '0160')), NONE)
        self.assertEqual(values(sig(frame('', '019', '0160', bar=False))), (19, 160, None, None))
        self.assertEqual(sig(frame('', '019', '0160', mid=40)), NONE)                    # 막대와 첫 청록 글자 15 px
        self.assertEqual(values(sig(frame('', '019', '0160', mid=42))), (19, 160, None, None))    # 16 px: 멀다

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
        self.assertEqual(sig(frame('x19', '160', masks={'x': between(0)}))['ammo_mag_left'], 319)     # 3 쪽으로 멀면 읽는다
        self.assertEqual(sig(frame('x19', '160', masks={'x': between(len(extra))}))['ammo_mag_left'], 819)   # 8 쪽으로 멀면 읽는다
        self.assertEqual(sig(frame('319', '160'))['ammo_mag_left'], 319)                  # 깨끗한 3은 읽는다
        self.assertEqual(sig(frame('819', '160'))['ammo_mag_left'], 819)

    def test_ambiguous_red_glyph_is_refused(self):
        # 0과 8 사이 빨간 글자: 서로 다른 화소(37개) 가운데 앞 19개를 8 쪽으로 바꾸면 두 점수 차가 red_margin보다 작다
        zero, eight = RED_DIGITS[0] > 0.5, RED_DIGITS[8] > 0.5
        differ = np.argwhere(zero != eight)

        def between(n):
            m = zero.copy()
            for y, x in differ[:n]:
                m[y, x] = eight[y, x]
            return m

        def read(n, spec=SPEC):
            return make_signals(spec, GAME)(frame('012', '020', '014x', masks={'x': between(n)}))

        self.assertEqual(read(19), NONE)
        self.assertIsNotNone(read(19, dict(SPEC, red_margin=0.0))['ammo_reserve'])        # 거른 것은 red_margin이다
        self.assertEqual(read(0)['ammo_reserve'], 140)                                    # 0 쪽으로 멀면 읽는다
        self.assertEqual(read(len(differ))['ammo_reserve'], 148)                          # 8 쪽으로 멀면 읽는다

    def test_margin_and_match_min_gate_the_score(self):
        img = frame('012', '020', '0148')
        rect = img[648:713, 934:1267]
        self.assertIsNone(read_ammo(rect, DIGITS, RED_DIGITS, dict(SPEC, margin=1.0)))    # 둘째와의 차이가 늘 모자라다
        self.assertIsNone(read_ammo(rect, DIGITS, RED_DIGITS, dict(SPEC, red_margin=1.0)))
        self.assertIsNone(read_ammo(rect, DIGITS, RED_DIGITS, dict(SPEC, match_min=0.999999)))    # 점수가 늘 모자란다
        self.assertEqual(read_ammo(rect, DIGITS, RED_DIGITS, SPEC), ((12, 20), 148))

    def test_bad_template(self):
        with tempfile.TemporaryDirectory() as d:
            Image.fromarray(np.zeros((TH, 9 * TW), np.uint8)).save(Path(d) / 'bad.png')
            with self.assertRaises(ValueError):
                load_digits('bad.png', Path(d))
            with self.assertRaises(ValueError):
                load_digits('missing.png', Path(d))
        with self.assertRaises(ValueError):
            make_signals(dict(SPEC, red_template=None), GAME)


class CardTest(unittest.TestCase):
    def test_cyberpunk_card_section(self):
        spec = dict(SPEC)
        spec.pop('note')
        self.assertEqual(spec, {'ref_width': 1280, 'cyan': [110, 110, 40], 'glyph_h': [14, 26], 'glyph_w': [3, 18],
                                'match_min': 0.7, 'margin': 0.02, 'low_total': 10, 'template': 'templates/ammo_digits.png',
                                'red': [170, 100, 90], 'red_template': 'templates/ammo_digits_red.png',
                                'red_glyph_h': [11, 24], 'red_glyph_w': [3, 16], 'red_margin': 0.04, 'red_gap': 20,
                                'red_inner': 8, 'rect': CARD.data['screen']['hud_rois']['ammo']})
        self.assertEqual(spec['rect'], [0.73, 0.9, 0.99, 0.99])

    def test_without_the_section_it_is_off(self):
        data = dict(CARD.data, perception={k: v for k, v in CARD.data['perception'].items() if k != 'ammo'})
        data['mission'] = {k: v for k, v in data['mission'].items() if k != 'weapon'}   # mission.weapon은 perception.ammo를 요구
        self.assertIsNone(GameCard.from_dict(data, base_dir=CARD.base_dir).ammo())

    def test_accessor_returns_a_copy_and_keeps_own_values(self):
        mine = CARD.ammo()
        mine['cyan'][0] = 0
        mine['red'][0] = 0
        self.assertEqual((CARD.ammo()['cyan'], CARD.ammo()['red']), ([110, 110, 40], [170, 100, 90]))
        own = {'template': 't.png', 'red_template': 'r.png', 'rect': [0, 0, 1, 1], 'low_total': 3}
        data = dict(CARD.data, perception=dict(CARD.data['perception'], ammo=own))
        got = GameCard.from_dict(data, base_dir=CARD.base_dir).ammo()
        self.assertEqual((got['rect'], got['low_total'], got['margin']), ([0, 0, 1, 1], 3, 0.02))
        self.assertEqual((got['red_template'], got['red_margin'], got['red_gap'], got['red_inner']), ('r.png', 0.04, 20, 8))

    def test_section_validation(self):
        self.assertIn('perception.ammo', CARD_KEYS)
        ok = {'template': 'templates/ammo_digits.png', 'red_template': 'templates/ammo_digits_red.png', 'rect': [0.73, 0.9, 0.99, 0.99]}
        card = lambda sec, **screen: dict(VIRTUAL_CARD, perception={'ammo': sec}, **({'screen': screen} if screen else {}))
        self.assertEqual(validate_card(card(ok)), [])
        bare = {'template': 't.png', 'red_template': 'r.png'}
        self.assertEqual(validate_card(card(bare, hud_rois={'ammo': [0.7, 0.9, 1.0, 1.0]})), [])                   # rect는 hud_rois에서
        problems = validate_card(card(bare))                                                                       # hud_rois도 없다
        self.assertTrue(any('perception.ammo.rect' in p for p in problems), problems)
        for key, bad in (('template', None), ('template', ''), ('rect', [0.9, 0.9, 0.5, 0.99]), ('ref_width', 0),
                         ('cyan', [110, 110]), ('cyan', [110, 110, 300]), ('glyph_h', [26, 14]), ('glyph_h', [0, 26]),
                         ('glyph_w', [3.5, 18]), ('match_min', 1.0), ('match_min', 0), ('margin', 1.0), ('margin', -0.1),
                         ('low_total', -1), ('low_total', 2.5), ('red_template', None), ('red_template', ''), ('red_template', 3), ('red', [170, 100]),
                         ('red', [170, 100, 300]), ('red_glyph_h', [24, 11]), ('red_glyph_w', [3.5, 16]), ('red_margin', 1.0),
                         ('red_margin', -0.1), ('red_gap', -1), ('red_inner', 2.5)):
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
            out.update(fn(frame('012', '020', '0148')))
        self.assertEqual(values(out), (32, 148, 12, 20))
        self.assertEqual((out['ammo_empty'], out['ammo_low']), (False, False))


if __name__ == '__main__':
    unittest.main()
