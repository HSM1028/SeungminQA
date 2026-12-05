"""perception.combat 단위 시험. 1280x720 합성 프레임에 빨강/초록 띠를 칠해 비율과 히스테리시스를 검증한다.
banner 절은 사이버펑크 카드의 값과 실제 두 템플릿을 합성 프레임의 띠에 놓아 본다."""
import copy
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from agent.perception.combat_hud import banner_kind, banner_scores, combat_ratio, load_banner, make_signals
from agent.tests.test_gamecard import VIRTUAL_CARD
from agent.world.gamecard import GameCard, validate_card

CARD_DIR = Path(__file__).resolve().parents[2] / 'games' / 'cyberpunk2077'
TEMPLATES = {'hostile': 'minimap_area_hostile.png', 'combat': 'minimap_combat.png'}
TEXT_AT = (1115, 173)       # 띠 글자를 놓는 왼쪽 위(1280x720). 빨간 띠와 검색 영역 안이다

H, W = 720, 1280
RECT = (0.855, 0.235, 0.965, 0.27)
RED = [[[0, 120, 150], [8, 255, 255]], [[172, 120, 150], [180, 255, 255]]]
GREEN = [[[50, 100, 100], [80, 255, 255]]]


def _rgb(hsv):
    return tuple(int(v) for v in cv2.cvtColor(np.uint8([[hsv]]), cv2.COLOR_HSV2RGB)[0, 0])


def _frame(hsv=None, rect=RECT, frac=1.0):
    """검은 프레임. hsv가 있으면 rect 가로 앞쪽 frac 비율만 그 색으로 칠한다."""
    img = np.zeros((H, W, 3), np.uint8)
    if hsv is not None:
        x0, y0, x1, y1 = int(rect[0] * W), int(rect[1] * H), int(rect[2] * W), int(rect[3] * H)
        xe = x0 + int((x1 - x0) * frac)
        img[y0:y1, x0:xe] = _rgb(hsv)
    return img


def _spec(**kw):
    spec = {'checks': [{'rect': list(RECT), 'ranges': RED, 'gt': 0.3}]}
    spec.update(kw)
    return spec


class CombatRatioTest(unittest.TestCase):
    def test_full_red_band(self):
        self.assertAlmostEqual(combat_ratio(_frame((2, 200, 230)), RECT, RED), 1.0, places=3)

    def test_green_band_is_not_red(self):
        self.assertEqual(combat_ratio(_frame((60, 200, 200)), RECT, RED), 0.0)
        self.assertAlmostEqual(combat_ratio(_frame((60, 200, 200)), RECT, GREEN), 1.0, places=3)

    def test_partial_ratio(self):
        r = combat_ratio(_frame((2, 200, 230), frac=0.5), RECT, RED)
        self.assertAlmostEqual(r, 0.5, delta=0.03)

    def test_red_ranges_union(self):
        low, high = _frame((3, 200, 230)), _frame((176, 200, 230))
        self.assertAlmostEqual(combat_ratio(low, RECT, RED), 1.0, places=3)
        self.assertAlmostEqual(combat_ratio(high, RECT, RED), 1.0, places=3)
        self.assertEqual(combat_ratio(high, RECT, RED[:1]), 0.0)   # 한 범위만으로는 못 잡는다
        self.assertEqual(combat_ratio(low, RECT, RED[1:]), 0.0)

    def test_half_low_half_high_hue_sum(self):
        img = _frame((3, 200, 230), frac=0.5)
        x0, x1 = int(RECT[0] * W), int(RECT[2] * W)
        y0, y1 = int(RECT[1] * H), int(RECT[3] * H)
        img[y0:y1, x0 + (x1 - x0) // 2:x1] = _rgb((176, 200, 230))
        self.assertAlmostEqual(combat_ratio(img, RECT, RED), 1.0, delta=0.03)
        self.assertAlmostEqual(combat_ratio(img, RECT, RED[:1]), 0.5, delta=0.03)

    def test_range_bounds_inclusive(self):
        img = np.zeros((10, 10, 3), np.uint8)
        img[:] = _rgb((8, 120, 150))
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)[0, 0]
        edge = [[[int(hsv[0]), int(hsv[1]), int(hsv[2])], [int(hsv[0]), int(hsv[1]), int(hsv[2])]]]
        self.assertEqual(combat_ratio(img, (0, 0, 1, 1), edge), 1.0)

    def test_low_saturation_or_value_excluded(self):
        self.assertEqual(combat_ratio(_frame((2, 60, 230)), RECT, RED), 0.0)    # 옅은 색
        self.assertEqual(combat_ratio(_frame((2, 200, 90)), RECT, RED), 0.0)    # 어두운 색

    def test_empty_rect(self):
        img = _frame((2, 200, 230))
        self.assertEqual(combat_ratio(img, (0.5, 0.5, 0.5, 0.5), RED), 0.0)
        self.assertEqual(combat_ratio(img, (0.9, 0.9, 0.1, 0.1), RED), 0.0)


class MakeSignalsTest(unittest.TestCase):
    def test_return_shape(self):
        out = make_signals(_spec())(_frame())
        self.assertEqual(set(out), {'combat', 'combat_frac'})
        self.assertIs(type(out['combat']), bool)
        self.assertIs(type(out['combat_frac']), float)

    def test_signal_name_is_an_argument(self):
        # perception.talk_sub(대사 자막)가 같은 계산을 다른 이름으로 쓴다
        f = make_signals(_spec(on_frames=1), name='talk_sub')
        out = f(_frame((2, 200, 230)))
        self.assertEqual(set(out), {'talk_sub', 'talk_sub_frac'})
        self.assertIs(out['talk_sub'], True)

    def test_frac_is_first_check(self):
        spec = {'checks': [{'rect': list(RECT), 'ranges': RED, 'gt': 0.3},
                           {'rect': list(RECT), 'ranges': GREEN, 'gt': 0.3}]}
        out = make_signals(spec)(_frame((2, 200, 230)))
        self.assertAlmostEqual(out['combat_frac'], 1.0, places=3)

    def test_on_after_on_frames(self):
        sig = make_signals(_spec())
        red = _frame((2, 200, 230))
        self.assertFalse(sig(red)['combat'])
        self.assertFalse(sig(red)['combat'])
        self.assertTrue(sig(red)['combat'])           # 기본 on_frames 3
        self.assertTrue(sig(red)['combat'])

    def test_short_blip_ignored(self):
        sig = make_signals(_spec())
        red, safe = _frame((2, 200, 230)), _frame((60, 200, 200))
        for _ in range(5):
            self.assertFalse(sig(red)['combat'])      # 한 장 깜빡임
            self.assertFalse(sig(safe)['combat'])
        self.assertFalse(sig(red)['combat'])
        self.assertFalse(sig(red)['combat'])          # 연속 2장뿐이면 켜지지 않는다
        self.assertFalse(sig(safe)['combat'])

    def test_off_after_off_frames(self):
        sig = make_signals(_spec())
        red, safe = _frame((2, 200, 230)), _frame((60, 200, 200))
        for _ in range(3):
            sig(red)
        for _ in range(9):
            self.assertTrue(sig(safe)['combat'])      # 기본 off_frames 10 전에는 유지
        self.assertFalse(sig(safe)['combat'])

    def test_short_gap_does_not_end_combat(self):
        sig = make_signals(_spec())
        red, safe = _frame((2, 200, 230)), _frame((60, 200, 200))
        for _ in range(3):
            sig(red)
        for _ in range(9):
            sig(safe)
        self.assertTrue(sig(red)['combat'])           # 거짓 연속이 끊기면 꺼지지 않는다
        for _ in range(9):
            self.assertTrue(sig(safe)['combat'])
        self.assertFalse(sig(safe)['combat'])

    def test_custom_frames(self):
        sig = make_signals(_spec(on_frames=1, off_frames=2))
        red, safe = _frame((2, 200, 230)), _frame((60, 200, 200))
        self.assertTrue(sig(red)['combat'])
        self.assertTrue(sig(safe)['combat'])
        self.assertFalse(sig(safe)['combat'])

    def test_all_checks_must_pass(self):
        spec = _spec(on_frames=1, off_frames=1)
        spec['checks'].append({'rect': [0.0, 0.0, 0.1, 0.1], 'ranges': RED, 'gt': 0.3})   # 검은 자리: 거짓
        self.assertFalse(make_signals(spec)(_frame((2, 200, 230)))['combat'])
        img = _frame((2, 200, 230))
        img[0:int(0.1 * H), 0:int(0.1 * W)] = _rgb((2, 200, 230))
        self.assertTrue(make_signals(spec)(img)['combat'])

    def test_gt_is_strict(self):
        sig = make_signals(_spec(on_frames=1))
        spec = _spec(on_frames=1)
        spec['checks'][0]['gt'] = 1.0
        self.assertFalse(make_signals(spec)(_frame((2, 200, 230)))['combat'])   # 비율 1.0 > 1.0 은 거짓
        self.assertTrue(sig(_frame((2, 200, 230)))['combat'])

    def test_partial_band_threshold(self):
        sig = make_signals(_spec(on_frames=1))
        self.assertFalse(sig(_frame((2, 200, 230), frac=0.2))['combat'])
        self.assertTrue(make_signals(_spec(on_frames=1))(_frame((2, 200, 230), frac=0.5))['combat'])

    def test_empty_rect_never_combat(self):
        spec = {'checks': [{'rect': [0.5, 0.5, 0.5, 0.5], 'ranges': RED, 'gt': 0.0}], 'on_frames': 1}
        out = make_signals(spec)(_frame((2, 200, 230)))
        self.assertFalse(out['combat'])
        self.assertEqual(out['combat_frac'], 0.0)

    def test_instances_have_separate_state(self):
        a, b = make_signals(_spec(on_frames=1)), make_signals(_spec(on_frames=1))
        self.assertTrue(a(_frame((2, 200, 230)))['combat'])
        self.assertFalse(b(_frame((60, 200, 200)))['combat'])


def _card_spec():
    return GameCard.load(CARD_DIR / 'gamecard.json').combat_hud()


def _banner_frame(kind=None):
    """빨간 띠. kind가 있으면 그 실제 템플릿 글자를 띠 위에 놓는다."""
    img = _frame((2, 200, 230))
    if kind:
        t = cv2.imread(str(CARD_DIR / 'templates' / TEMPLATES[kind]), cv2.IMREAD_GRAYSCALE)
        x, y = TEXT_AT
        img[y:y + t.shape[0], x:x + t.shape[1]] = t[:, :, None]
    return img


class BannerSignalsTest(unittest.TestCase):
    def signals(self):
        return make_signals(_card_spec(), base_dir=CARD_DIR)

    def run_frames(self, sig, *images):
        outs = [sig(img) for img in images]
        return [o['combat'] for o in outs], [o['area_hostile'] for o in outs]

    def test_card_section(self):
        card = GameCard.load(CARD_DIR / 'gamecard.json')
        self.assertEqual(validate_card(card.data), [])
        self.assertEqual(card.combat_hud()['banner'], {
            'ref_size': [1280, 720], 'search_px': [1090, 164, 1234, 200],
            'hostile_template': 'templates/minimap_area_hostile.png', 'combat_template': 'templates/minimap_combat.png',
            'match_min': 0.55, 'margin': 0.1, 'hostile_max_frac': 0.62})

    def test_hostile_banner_on_a_red_band_is_never_combat(self):
        sig = self.signals()
        for _ in range(8):                                  # on_frames 3보다 오래
            out = sig(_banner_frame('hostile'))
            self.assertEqual(set(out), {'combat', 'combat_frac', 'area_hostile'})
            self.assertGreater(out['combat_frac'], 0.3)     # 색만 보면 전투였을 프레임
            self.assertIs(out['combat'], False)
            self.assertIs(out['area_hostile'], True)

    def test_combat_banner_keeps_the_colour_rule(self):
        combat, area = self.run_frames(self.signals(), *[_banner_frame('combat')] * 4)
        self.assertEqual(combat, [False, False, True, True])
        self.assertEqual(area, [False] * 4)

    def test_unread_banner_keeps_the_colour_rule(self):
        combat, area = self.run_frames(self.signals(), *[_banner_frame()] * 4)
        self.assertEqual(combat, [False, False, True, True])
        self.assertEqual(area, [None] * 4)

    def test_unread_banner_keeps_the_off_hysteresis(self):
        sig = self.signals()
        self.run_frames(sig, *[_banner_frame('combat')] * 3)
        combat, area = self.run_frames(sig, *[_frame()] * 10)
        self.assertEqual(combat, [True] * 9 + [False])
        self.assertEqual(area, [None] * 10)

    def test_one_hostile_frame_ends_combat_at_once(self):
        sig = self.signals()
        self.assertEqual(self.run_frames(sig, *[_banner_frame('combat')] * 3)[0], [False, False, True])
        self.assertEqual(self.run_frames(sig, _banner_frame('hostile')), ([False], [True]))
        self.assertEqual(self.run_frames(sig, *[_banner_frame()] * 3)[0], [False, False, True])

    def test_a_missed_read_on_the_same_dim_band_stays_off(self):
        sig = self.signals()
        dim = _frame((2, 200, 230), frac=0.55)              # 글자를 놓친 흐린 띠
        combat, area = self.run_frames(sig, _banner_frame('hostile'), *[dim] * 5)
        self.assertEqual(combat, [False] * 6)
        self.assertEqual(area, [True] * 6)                  # 붙잡는 동안 True
        self.assertEqual(self.run_frames(sig, *[_banner_frame()] * 3)[0], [False, False, True])      # 진한 띠는 푼다

    def test_no_band_or_a_combat_read_releases_the_hostile_hold(self):
        dim = _frame((2, 200, 230), frac=0.55)
        for label, between in (('no band', _frame()), ('combat read', _banner_frame('combat'))):
            with self.subTest(label):
                combat, _ = self.run_frames(self.signals(), _banner_frame('hostile'), between, dim, dim, dim)
                self.assertTrue(combat[-1])

    def test_hostile_text_on_a_dark_enough_band_only(self):
        spec = _card_spec()
        spec['banner']['hostile_max_frac'] = 0.5            # 합성 hostile 띠(약 0.59)보다 낮다
        combat, area = self.run_frames(make_signals(spec, base_dir=CARD_DIR), *[_banner_frame('hostile')] * 3)
        self.assertEqual(combat, [False, False, True])
        self.assertEqual(area, [None] * 3)

    def test_hostile_frame_resets_the_on_count(self):
        sig = self.signals()
        unread = _banner_frame()
        combat, _ = self.run_frames(sig, unread, unread, _banner_frame('hostile'), unread, unread, unread)
        self.assertEqual(combat, [False, False, False, False, False, True])

    def test_larger_frame_is_scaled_to_the_reference_size(self):
        for kind, want_combat, want_area in (('hostile', [False] * 3, True), ('combat', [False, False, True], False)):
            with self.subTest(kind=kind):
                big = cv2.resize(_banner_frame(kind), (1920, 1080), interpolation=cv2.INTER_LINEAR)
                combat, area = self.run_frames(self.signals(), *[big] * 3)
                self.assertEqual(combat, want_combat)
                self.assertEqual(area, [want_area] * 3)

    def test_without_the_banner_clause_nothing_changes(self):
        for banner in ('absent', None):
            spec = _card_spec()
            if banner is None:
                spec['banner'] = None
            else:
                del spec['banner']
            sig = make_signals(spec)                        # base_dir 없이도 된다
            outs = [sig(_banner_frame('hostile')) for _ in range(3)]
            with self.subTest(banner=banner):
                self.assertEqual([o['combat'] for o in outs], [False, False, True])
                self.assertEqual(set(outs[-1]), {'combat', 'combat_frac'})

    def test_kind_needs_the_minimum_and_the_margin(self):
        cases = (({'hostile': 0.9, 'combat': 0.2}, 'hostile'), ({'hostile': 0.2, 'combat': 0.9}, 'combat'),
                 ({'hostile': 0.75, 'combat': 0.65}, None), ({'hostile': 0.65, 'combat': 0.2}, None),
                 ({'hostile': 0.0, 'combat': 0.0}, None))
        for scores, want in cases:
            with self.subTest(scores=scores):
                self.assertEqual(banner_kind(scores, 0.7, 0.2), want)

    def test_non_finite_score_is_zero(self):
        banner = load_banner(_card_spec()['banner'], CARD_DIR)
        for bad in (np.nan, np.inf):
            with self.subTest(bad=bad), mock.patch.object(cv2, 'matchTemplate',
                                                          return_value=np.array([[bad]], np.float32)):
                self.assertEqual(banner_scores(_banner_frame('hostile'), banner), {'hostile': 0.0, 'combat': 0.0})

    def test_unusable_template_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            empty, flat = Path(tmp) / 'empty.png', Path(tmp) / 'flat.png'
            empty.write_bytes(b'')
            flat.write_bytes(cv2.imencode('.png', np.full((10, 20), 80, np.uint8))[1].tobytes())
            cases = (('missing', {'hostile_template': str(Path(tmp) / 'no_such.png')}),
                     ('empty', {'combat_template': str(empty)}),
                     ('flat', {'hostile_template': str(flat)}),
                     ('larger than search', {'search_px': [1090, 164, 1150, 200]}))
            for label, change in cases:
                spec = _card_spec()
                spec['banner'].update(change)
                with self.subTest(label), self.assertRaises(ValueError):
                    make_signals(spec, base_dir=CARD_DIR)
            with self.assertRaises(ValueError):             # 상대 경로가 base_dir에 없다
                make_signals(_card_spec(), base_dir=tmp)


class BannerCardTest(unittest.TestCase):
    def problems(self, banner, section='combat'):
        data = copy.deepcopy(VIRTUAL_CARD)
        data['perception'] = {section: dict(_card_spec(), banner=banner)}
        return validate_card(data)

    def test_good_and_null_banner_pass(self):
        good = _card_spec()['banner']
        self.assertEqual(self.problems(good), [])
        self.assertEqual(self.problems(None), [])

    def test_bad_banner_is_reported(self):
        good = _card_spec()['banner']
        w = 'perception.combat.banner'
        cases = [(f'{w}: 객체가 아님', 'x')]
        cases += [(f'{w}.{k}', {n: v for n, v in good.items() if n != k}) for k in good]
        for key, value in (('ref_size', [0, 720]), ('ref_size', [1280]), ('search_px', [1090, 164, 1281, 200]),
                           ('search_px', [1234, 164, 1090, 200]), ('search_px', [1090.5, 164, 1234, 200]),
                           ('search_px', [-1, 164, 1234, 200]), ('hostile_template', ''), ('combat_template', 3),
                           ('match_min', 0), ('match_min', 1.2), ('match_min', True), ('margin', -0.1), ('margin', 1.1), ('hostile_max_frac', 0), ('hostile_max_frac', 1.5)):
            cases.append((f'{w}.{key}', dict(good, **{key: value})))
        for text, banner in cases:
            with self.subTest(text=text, banner=banner):
                problems = self.problems(banner)
                self.assertTrue(any(text in p for p in problems), f'{text!r} not in {problems}')

    def test_banner_belongs_to_combat_only(self):
        good = _card_spec()['banner']
        for section in ('talk_sub', 'hp_bar'):
            with self.subTest(section=section):
                problems = self.problems(good, section)
                self.assertTrue(any(f'perception.{section}.banner' in p for p in problems), problems)


if __name__ == '__main__':
    unittest.main()
