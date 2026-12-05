"""perception.classifier 단위 시험. 합성 이미지와 가짜 분류기를 쓴다."""
import copy
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
from PIL import Image

from agent.contracts import UNKNOWN_STATE
from agent.perception.classifier import ChainClassifier, RuleClassifier, ThumbnailKnn, build_classifier
from agent.tests.test_gamecard import VIRTUAL_CARD
from agent.world.gamecard import GameCard

H, W = 180, 320
GAMES = Path(__file__).resolve().parents[2] / 'games'


def bars(vertical, seed=0, noise=4):
    """vertical면 왼쪽 절반이 밝고, 아니면 위쪽 절반이 밝은 이미지. 작은 잡음을 얹는다."""
    img = np.full((H, W, 3), 30, dtype=np.int16)
    if vertical:
        img[:, :W // 2] = 220
    else:
        img[:H // 2] = 220
    img += np.random.default_rng(seed).integers(-noise, noise + 1, size=img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


class ThumbnailKnnTest(unittest.TestCase):
    def make(self):
        knn = ThumbnailKnn(k=3)
        for i in range(4):
            knn.add('menu', bars(True, seed=i))
            knn.add('loading', bars(False, seed=10 + i))
        return knn

    def test_separates_two_classes(self):
        knn = self.make()
        label, conf = knn.predict(bars(True, seed=99))
        self.assertEqual(label, 'menu')
        self.assertGreater(conf, 0.8)
        self.assertLessEqual(conf, 1.0)
        label, conf = knn.predict(bars(False, seed=98), {'motion': 0.0})
        self.assertEqual(label, 'loading')
        self.assertGreater(conf, 0.8)

    def test_labels(self):
        self.assertEqual(self.make().labels(), ['loading', 'menu'])

    def test_empty_is_unknown(self):
        self.assertEqual(ThumbnailKnn().predict(bars(True)), (UNKNOWN_STATE, 0.0))

    def test_single_color_screen_gets_zero_confidence(self):
        label, conf = self.make().predict(np.full((H, W, 3), 128, dtype=np.uint8))
        self.assertEqual(conf, 0.0)

    def test_save_load_roundtrip(self):
        knn = self.make()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'knn.npz'
            knn.save(path)
            self.assertTrue(path.exists())
            loaded = ThumbnailKnn.load(path)
        self.assertEqual(loaded.labels(), knn.labels())
        self.assertEqual(loaded.k, 3)
        for v in (True, False):
            img = bars(v, seed=77)
            a, b = knn.predict(img), loaded.predict(img)
            self.assertEqual(a[0], b[0])
            self.assertAlmostEqual(a[1], b[1], places=5)

    def test_save_load_empty(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'empty.npz'
            ThumbnailKnn().save(path)
            self.assertEqual(ThumbnailKnn.load(path).predict(bars(True)), (UNKNOWN_STATE, 0.0))

    def test_fit_dir(self):
        with tempfile.TemporaryDirectory() as d:
            for name, vertical, ext in (('menu', True, 'png'), ('loading', False, 'jpg')):
                (Path(d) / name).mkdir()
                for i in range(3):
                    Image.fromarray(bars(vertical, seed=i)).save(Path(d) / name / f'{i}.{ext}')
            (Path(d) / 'menu' / 'notes.txt').write_text('무시', encoding='utf-8')
            knn = ThumbnailKnn()
            self.assertEqual(knn.fit_dir(d), 6)
        self.assertEqual(knn.labels(), ['loading', 'menu'])
        self.assertEqual(knn.predict(bars(True, seed=50))[0], 'menu')
        self.assertEqual(knn.predict(bars(False, seed=51))[0], 'loading')

    def test_k_larger_than_examples(self):
        knn = ThumbnailKnn(k=5)
        knn.add('menu', bars(True))
        self.assertEqual(knn.predict(bars(True, seed=3))[0], 'menu')


STATES = {
    'gameplay': {'class': 'gameplay', 'detect': [{'default': True}]},
    'black': {'class': 'loading', 'detect': [{'dark_gt': 0.9}]},
    'cutscene': {'class': 'cutscene', 'detect': [{'letterbox': True}]},
}


def img(v=128):
    return np.full((H, W, 3), v, dtype=np.uint8)


class RuleClassifierTest(unittest.TestCase):
    def one(self, rule, signals, image=None):
        rc = RuleClassifier({'x': {'class': 'menu', 'detect': [rule]}})
        return rc.predict(img() if image is None else image, signals)

    def test_dark_gt_and_lt(self):
        self.assertEqual(self.one({'dark_gt': 0.9}, {'dark': 0.95}), ('x', 0.9))
        self.assertEqual(self.one({'dark_gt': 0.9}, {'dark': 0.5}), (UNKNOWN_STATE, 0.0))
        self.assertEqual(self.one({'dark_lt': 0.2}, {'dark': 0.1}), ('x', 0.9))
        self.assertEqual(self.one({'dark_lt': 0.2}, {'dark': 0.5}), (UNKNOWN_STATE, 0.0))

    def test_motion_lt_and_gt(self):
        self.assertEqual(self.one({'motion_lt': 0.01}, {'motion': 0.0}), ('x', 0.9))
        self.assertEqual(self.one({'motion_lt': 0.01}, {'motion': 0.2}), (UNKNOWN_STATE, 0.0))
        self.assertEqual(self.one({'motion_gt': 0.05}, {'motion': 0.2}), ('x', 0.9))
        self.assertEqual(self.one({'motion_gt': 0.05}, {'motion': 0.0}), (UNKNOWN_STATE, 0.0))

    def test_letterbox(self):
        self.assertEqual(self.one({'letterbox': True}, {'letterbox': True}), ('x', 0.9))
        self.assertEqual(self.one({'letterbox': True}, {'letterbox': False}), (UNKNOWN_STATE, 0.0))

    def test_route_visible(self):
        self.assertEqual(self.one({'route_visible': True}, {'route_visible': True}), ('x', 0.9))
        self.assertEqual(self.one({'route_visible': True}, {'route_visible': False}), (UNKNOWN_STATE, 0.0))
        self.assertEqual(self.one({'route_visible': True}, {'dark': 0.1}), (UNKNOWN_STATE, 0.0))  # 신호 없음
        self.assertEqual(self.one({'route_visible': False}, {'route_visible': False}), ('x', 0.9))

    def test_route_arrow(self):
        self.assertEqual(self.one({'route_arrow': True}, {'route_arrow': True}), ('x', 0.9))
        self.assertEqual(self.one({'route_arrow': True}, {'route_arrow': False}), (UNKNOWN_STATE, 0.0))
        self.assertEqual(self.one({'route_arrow': True}, {'route_visible': True}), (UNKNOWN_STATE, 0.0))  # 신호 없음

    def test_roi_conditions(self):
        image = img(255)
        image[:90, :160] = 0  # 왼쪽 위 사분면이 검음
        dark = {'roi_dark_gt': {'rect': [0, 0, 0.5, 0.5], 'value': 0.8}}
        bright = {'roi_bright_gt': {'rect': [0.5, 0.5, 1, 1], 'value': 0.8}}
        self.assertEqual(self.one(dark, {}, image), ('x', 0.9))
        self.assertEqual(self.one(bright, {}, image), ('x', 0.9))
        self.assertEqual(self.one(dark, {}, img(255)), (UNKNOWN_STATE, 0.0))
        self.assertEqual(self.one({'roi_bright_gt': {'rect': [0, 0, 0.5, 0.5], 'value': 0.8}}, {}, image),
                         (UNKNOWN_STATE, 0.0))

    def test_conditions_in_one_rule_are_anded(self):
        rule = {'dark_gt': 0.5, 'motion_lt': 0.01}
        self.assertEqual(self.one(rule, {'dark': 0.9, 'motion': 0.0}), ('x', 0.9))
        self.assertEqual(self.one(rule, {'dark': 0.9, 'motion': 0.5}), (UNKNOWN_STATE, 0.0))
        self.assertEqual(self.one(rule, {'dark': 0.1, 'motion': 0.0}), (UNKNOWN_STATE, 0.0))

    def test_any_rule_matches(self):
        rc = RuleClassifier({'x': {'class': 'menu', 'detect': [{'dark_gt': 0.9}, {'motion_gt': 0.5}]}})
        self.assertEqual(rc.predict(img(), {'dark': 0.0, 'motion': 0.9}), ('x', 0.9))

    def test_missing_signal_is_false(self):
        self.assertEqual(self.one({'dark_gt': 0.1}, {}), (UNKNOWN_STATE, 0.0))

    def test_first_matching_state_wins(self):
        rc = RuleClassifier({
            'a': {'class': 'menu', 'detect': [{'dark_gt': 0.5}]},
            'b': {'class': 'menu', 'detect': [{'dark_gt': 0.5}]}})
        self.assertEqual(rc.predict(img(), {'dark': 0.9})[0], 'a')

    def test_default_only_when_others_fail(self):
        rc = RuleClassifier(STATES)  # default 상태가 맨 앞에 있어도 마지막에 쓰인다
        sig = {'dark': 0.95, 'motion': 0.0, 'letterbox': False}
        self.assertEqual(rc.predict(img(), sig), ('black', 0.9))
        self.assertEqual(rc.predict(img(), {'dark': 0.1, 'letterbox': True}), ('cutscene', 0.9))
        self.assertEqual(rc.predict(img(), {'dark': 0.1, 'motion': 0.0, 'letterbox': False}),
                         ('gameplay', 0.5))

    def test_no_match_no_default_is_unknown(self):
        rc = RuleClassifier({'black': STATES['black']})
        self.assertEqual(rc.predict(img(), {'dark': 0.1}), (UNKNOWN_STATE, 0.0))

    def test_default_false_never_matches(self):
        self.assertEqual(self.one({'default': False}, {}), (UNKNOWN_STATE, 0.0))

    def test_unknown_condition_key_rejected(self):
        with self.assertRaises(ValueError):
            RuleClassifier({'x': {'class': 'menu', 'detect': [{'dark_greater': 0.9}]}})
        with self.assertRaises(ValueError):
            RuleClassifier({'x': {'class': 'menu', 'detect': [{'dark_gt': 0.9, 'blink': True}]}})

    def test_malformed_conditions_rejected(self):
        for bad in ({'dark_gt': 'high'}, {'roi_dark_gt': {'rect': [0, 0, 1], 'value': 0.5}},
                    {'roi_dark_gt': {'rect': [0, 0, 1, 1]}}, {'letterbox': 'yes'}, {'route_visible': 1}, {'route_arrow': 'yes'},
                    'default'):
            with self.assertRaises(ValueError, msg=str(bad)):
                RuleClassifier({'x': {'class': 'menu', 'detect': [bad]}})


class Fixed:
    def __init__(self, state, conf):
        self.answer = (state, conf)
        self.calls = 0

    def predict(self, image, signals):
        self.calls += 1
        return self.answer


class ChainClassifierTest(unittest.TestCase):
    def test_first_confident_answer_wins(self):
        a, b, c = Fixed('a', 0.3), Fixed('b', 0.7), Fixed('c', 0.99)
        self.assertEqual(ChainClassifier([a, b, c]).predict(None, {}), ('b', 0.7))
        self.assertEqual(c.calls, 0)  # 더 묻지 않는다

    def test_threshold_is_inclusive(self):
        self.assertEqual(ChainClassifier([Fixed('a', 0.6)], min_confidence=0.6).predict(None, {}), ('a', 0.6))

    def test_falls_back_to_highest(self):
        chain = ChainClassifier([Fixed('a', 0.2), Fixed('b', 0.5), Fixed('c', 0.4)])
        self.assertEqual(chain.predict(None, {}), ('b', 0.5))

    def test_tie_prefers_earlier(self):
        chain = ChainClassifier([Fixed('a', 0.3), Fixed('b', 0.3)])
        self.assertEqual(chain.predict(None, {})[0], 'a')

    def test_all_zero_returns_first_answer(self):
        chain = ChainClassifier([Fixed('a', 0.0), Fixed('b', 0.0)])
        self.assertEqual(chain.predict(None, {}), ('a', 0.0))

    def test_empty_chain_is_unknown(self):
        self.assertEqual(ChainClassifier([]).predict(None, {}), (UNKNOWN_STATE, 0.0))

    def test_custom_min_confidence(self):
        chain = ChainClassifier([Fixed('a', 0.3), Fixed('b', 0.9)], min_confidence=0.2)
        self.assertEqual(chain.predict(None, {})[0], 'a')

    def test_rules_only_state_from_later_classifier_is_dropped(self):
        knn = Fixed('main_menu', 0.63)
        chain = ChainClassifier([Fixed('gameplay', 0.5), knn], rules_only=['main_menu'])
        self.assertEqual(chain.predict(None, {}), ('gameplay', 0.5))
        self.assertEqual(knn.calls, 1)

    def test_rules_only_does_not_touch_first_classifier(self):
        chain = ChainClassifier([Fixed('main_menu', 0.9), Fixed('gameplay', 0.3)], rules_only=['main_menu'])
        self.assertEqual(chain.predict(None, {}), ('main_menu', 0.9))
        low = ChainClassifier([Fixed('main_menu', 0.4), Fixed('gameplay', 0.3)], rules_only={'main_menu'})
        self.assertEqual(low.predict(None, {}), ('main_menu', 0.4))

    def test_empty_rules_only_is_unchanged(self):
        for kw in ({}, {'rules_only': ()}, {'rules_only': []}):
            with self.subTest(kw=kw):
                chain = ChainClassifier([Fixed('gameplay', 0.5), Fixed('main_menu', 0.63)], **kw)
                self.assertEqual(chain.predict(None, {}), ('main_menu', 0.63))

    def test_rules_only_other_states_from_later_classifier_still_count(self):
        chain = ChainClassifier([Fixed('gameplay', 0.5), Fixed('loading', 0.8)], rules_only=['main_menu'])
        self.assertEqual(chain.predict(None, {}), ('loading', 0.8))

    def test_rules_only_all_dropped_with_unknown_first_is_unknown(self):
        chain = ChainClassifier([Fixed(UNKNOWN_STATE, 0.0), Fixed('main_menu', 0.9)], rules_only=['main_menu'])
        self.assertEqual(chain.predict(None, {}), (UNKNOWN_STATE, 0.0))

    def test_route_rule_beats_low_confidence_knn_menu(self):
        # 16차 20261205-054241: 경로가 보이는 게임 화면을 kNN이 intro_splash 0.52로 읽었고 규칙 기본값 0.5를 이겼다
        states = {'cutscene': {'class': 'cutscene', 'detect': [{'letterbox': True}]},
                  'intro_splash': {'class': 'menu', 'detect': []},
                  'gameplay': {'class': 'gameplay', 'detect': [{'route_visible': True}, {'default': True}]}}
        chain = ChainClassifier([RuleClassifier(states), Fixed('intro_splash', 0.52)])
        self.assertEqual(chain.predict(img(), {'route_visible': True}), ('gameplay', 0.9))
        self.assertEqual(chain.predict(img(), {'route_visible': False}), ('intro_splash', 0.52))
        self.assertEqual(chain.predict(img(), {}), ('intro_splash', 0.52))
        # 앞 상태의 규칙이 먼저 맞는다(상태 순서)
        self.assertEqual(chain.predict(img(), {'route_visible': True, 'letterbox': True}), ('cutscene', 0.9))

    def test_minimap_arrow_rule_beats_low_confidence_knn_cutscene(self):
        # 31차 20261205-101547 521·547초: HUD는 다 보이고 경로 선만 없는 게임 화면을 kNN이 cutscene 0.58·0.65로 읽었다
        states = {'cutscene': {'class': 'cutscene', 'detect': [{'letterbox': True, 'route_visible': False}]},
                  'gameplay': {'class': 'gameplay',
                               'detect': [{'route_visible': True}, {'route_arrow': True}, {'default': True}]}}
        for conf in (0.58, 0.65):
            chain = ChainClassifier([RuleClassifier(states), Fixed('cutscene', conf)])
            self.assertEqual(chain.predict(img(), {'route_visible': False, 'route_arrow': True}), ('gameplay', 0.9))
            self.assertEqual(chain.predict(img(), {'route_visible': False, 'route_arrow': False}), ('cutscene', conf))
        # 화살표가 보여도 letterbox 컷신 규칙이 앞 순서라 먼저 맞는다
        chain = ChainClassifier([RuleClassifier(states), Fixed('cutscene', 0.65)])
        self.assertEqual(chain.predict(img(), {'route_visible': False, 'route_arrow': True, 'letterbox': True}),
                         ('cutscene', 0.9))

    def test_real_chain_rules_then_knn(self):
        knn = ThumbnailKnn()
        knn.add('menu', bars(True))
        knn.add('loading', bars(False))
        rules = RuleClassifier({'black': {'class': 'loading', 'detect': [{'dark_gt': 0.9}]}})
        chain = ChainClassifier([rules, knn])
        self.assertEqual(chain.predict(bars(True, seed=5), {'dark': 0.1}, )[0], 'menu')
        self.assertEqual(chain.predict(bars(True, seed=5), {'dark': 0.95})[0], 'black')


# ---------------------------------------------------------------- 템플릿·HSV 조건 (12-11 K1)

def textured(h=H, w=W, seed=1, block=4):
    """block 픽셀 단위의 무작위 무늬(밝기 차가 큰 회색 블록). 크기를 바꿔도 모양이 남는다."""
    small = np.random.default_rng(seed).integers(0, 255, (h // block, w // block, 3), dtype=np.uint8)
    return np.repeat(np.repeat(small, block, axis=0), block, axis=1)


def write_png(dirname, name, image):
    path = Path(dirname) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(path)
    return path


def tmpl_rc(base_dir, template, *before):
    """template 조건 하나(와 그 앞에 둘 조건들)를 가진 상태 x 하나짜리 분류기."""
    rule = {k: v for k, v in before}
    rule['template'] = template
    return RuleClassifier({'x': {'class': 'menu', 'detect': [rule]}}, base_dir=base_dir)


class TemplateRuleTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = self._tmp.name
        self.addCleanup(self._tmp.cleanup)
        self.scene = textured(seed=1)
        self.logo = textured(40, 80, seed=9)                       # 80x40 로고
        write_png(self.dir, 'logo.png', self.logo)

    def with_logo(self, x=200, y=100, scene=None):
        img = (self.scene if scene is None else scene).copy()
        img[y:y + 40, x:x + 80] = self.logo
        return img

    def test_positive_and_negative(self):
        rc = tmpl_rc(self.dir, {'path': 'logo.png'})
        self.assertEqual(rc.predict(self.with_logo(), {}), ('x', 0.9))
        self.assertEqual(rc.predict(self.scene, {}), (UNKNOWN_STATE, 0.0))

    def test_default_gt_is_08_and_gt_is_exclusive_threshold(self):
        noisy = self.with_logo().astype(np.int16)
        noisy[100:140, 200:280] += np.random.default_rng(3).integers(-60, 61, (40, 80, 3))
        noisy = np.clip(noisy, 0, 255).astype(np.uint8)
        loose = tmpl_rc(self.dir, {'path': 'logo.png', 'gt': 0.3})
        strict = tmpl_rc(self.dir, {'path': 'logo.png', 'gt': 0.999})
        self.assertEqual(loose.predict(noisy, {})[0], 'x')
        self.assertEqual(strict.predict(noisy, {})[0], UNKNOWN_STATE)
        self.assertEqual(tmpl_rc(self.dir, {'path': 'logo.png'}).predict(self.with_logo(), {})[0], 'x')

    def test_match_is_grayscale(self):
        # 색만 바뀌고 밝기 무늬가 같으면 회색조 상관은 그대로다
        tinted = self.with_logo().astype(np.float32)
        tinted[100:140, 200:280, 0] *= 0.9
        rc = tmpl_rc(self.dir, {'path': 'logo.png', 'gt': 0.9})
        self.assertEqual(rc.predict(tinted.astype(np.uint8), {})[0], 'x')

    def test_rect_limits_the_search(self):
        img = self.with_logo(x=40, y=20)                            # 왼쪽 위
        inside = tmpl_rc(self.dir, {'path': 'logo.png', 'rect': [0, 0, 0.5, 0.5]})
        outside = tmpl_rc(self.dir, {'path': 'logo.png', 'rect': [0.5, 0.5, 1, 1]})
        self.assertEqual(inside.predict(img, {})[0], 'x')
        self.assertEqual(outside.predict(img, {})[0], UNKNOWN_STATE)

    def test_template_larger_than_area_is_false_not_error(self):
        tiny = tmpl_rc(self.dir, {'path': 'logo.png', 'rect': [0.0, 0.0, 0.1, 0.1]})   # 32x18 px 영역
        self.assertEqual(tiny.predict(self.with_logo(), {}), (UNKNOWN_STATE, 0.0))
        small_frame = textured(30, 60, seed=2)
        self.assertEqual(tmpl_rc(self.dir, {'path': 'logo.png'}).predict(small_frame, {}), (UNKNOWN_STATE, 0.0))

    def test_ref_width_rescales_template_to_frame_width(self):
        big = np.repeat(np.repeat(self.with_logo(), 2, axis=0), 2, axis=1)      # 640x360, 같은 장면을 2배로
        plain = tmpl_rc(self.dir, {'path': 'logo.png'})
        scaled = tmpl_rc(self.dir, {'path': 'logo.png', 'ref_width': W})
        self.assertEqual(plain.predict(big, {})[0], UNKNOWN_STATE)
        self.assertEqual(scaled.predict(big, {})[0], 'x')
        self.assertEqual(scaled.predict(self.with_logo(), {})[0], 'x')          # 너비가 같으면 그대로
        small = np.ascontiguousarray(self.with_logo()[::2, ::2])                # 160x90: 템플릿을 줄인다
        self.assertEqual(scaled.predict(small, {})[0], 'x')

    def test_ref_width_template_is_scaled_once_per_width(self):
        rc = tmpl_rc(self.dir, {'path': 'logo.png', 'ref_width': W})
        big = np.repeat(np.repeat(self.with_logo(), 2, axis=0), 2, axis=1)
        rc.predict(big, {})
        tmpl = rc._states[0][1][0]['template']
        self.assertEqual(list(tmpl._scaled), [640])
        self.assertEqual(tmpl._scaled[640].shape, (80, 160))
        cached = tmpl._scaled[640]
        rc.predict(big, {})
        self.assertIs(tmpl._scaled[640], cached)

    def test_relative_path_uses_base_dir_and_absolute_path_does_not(self):
        write_png(self.dir, 'sub/logo2.png', self.logo)
        self.assertEqual(tmpl_rc(self.dir, {'path': 'sub/logo2.png'}).predict(self.with_logo(), {})[0], 'x')
        absolute = str(Path(self.dir) / 'logo.png')
        self.assertEqual(tmpl_rc(None, {'path': absolute}).predict(self.with_logo(), {})[0], 'x')
        self.assertEqual(tmpl_rc('/nonexistent-base', {'path': absolute}).predict(self.with_logo(), {})[0], 'x')

    def test_missing_unreadable_or_flat_template_fails_at_construction(self):
        with self.assertRaises(ValueError):
            tmpl_rc(self.dir, {'path': 'nope.png'})
        with self.assertRaises(ValueError):
            tmpl_rc(None, {'path': 'logo.png'})                    # base_dir 없이 상대 경로(현재 폴더에는 없다)
        (Path(self.dir) / 'broken.png').write_bytes(b'not a png')
        with self.assertRaises(ValueError):
            tmpl_rc(self.dir, {'path': 'broken.png'})
        write_png(self.dir, 'flat.png', np.full((20, 20, 3), 90, dtype=np.uint8))
        with self.assertRaises(ValueError):
            tmpl_rc(self.dir, {'path': 'flat.png'})

    def test_template_is_loaded_once_at_construction(self):
        rc = tmpl_rc(self.dir, {'path': 'logo.png'})
        (Path(self.dir) / 'logo.png').unlink()
        self.assertEqual(rc.predict(self.with_logo(), {})[0], 'x')

    def test_malformed_template_rules_rejected(self):
        for bad in ('logo.png', {}, {'path': ''}, {'path': 5}, {'path': 'logo.png', 'gt': 1.5},
                    {'path': 'logo.png', 'gt': 'high'}, {'path': 'logo.png', 'gt': True},
                    {'path': 'logo.png', 'rect': [0.5, 0, 0.4, 1]}, {'path': 'logo.png', 'rect': [0, 0, 1]},
                    {'path': 'logo.png', 'rect': [0, 0, 1.2, 1]}, {'path': 'logo.png', 'ref_width': 0},
                    {'path': 'logo.png', 'ref_width': 1.5}, {'path': 'logo.png', 'ref_width': True}):
            with self.assertRaises(ValueError, msg=str(bad)):
                tmpl_rc(self.dir, bad)

    def test_gray_and_hsv_conversion_once_per_rect_per_predict(self):
        write_png(self.dir, 'other.png', textured(30, 60, seed=5))
        rc = RuleClassifier({
            'a': {'class': 'menu', 'detect': [{'template': {'path': 'logo.png', 'rect': [0, 0, 0.5, 0.5]}}]},
            'b': {'class': 'menu', 'detect': [{'template': {'path': 'other.png', 'rect': [0, 0, 0.5, 0.5]}}]},
            'c': {'class': 'menu', 'detect': [{'template': {'path': 'other.png'}}]},
            'd': {'class': 'menu', 'detect': [{'hsv_frac': {'hsv_lo': [0, 0, 0], 'hsv_hi': [0, 0, 0], 'gt': 0.5}},
                                              {'hsv_frac': {'hsv_lo': [1, 0, 0], 'hsv_hi': [1, 0, 0], 'gt': 0.5}}]},
        }, base_dir=self.dir)
        real = cv2.cvtColor
        with mock.patch('agent.perception.classifier.cv2.cvtColor', side_effect=real) as spy:
            rc.predict(self.scene, {})
        codes = sorted(c.args[1] for c in spy.call_args_list)
        # 회색조: 왼쪽 위 영역 한 번 + 전체 한 번, HSV: 전체 한 번
        self.assertEqual(codes, sorted([cv2.COLOR_RGB2GRAY, cv2.COLOR_RGB2GRAY, cv2.COLOR_RGB2HSV]))

    def test_conditions_short_circuit_in_written_order(self):
        rc = RuleClassifier({'x': {'class': 'menu', 'detect': [
            {'dark_gt': 0.9, 'template': {'path': 'logo.png'}}]}}, base_dir=self.dir)
        with mock.patch('agent.perception.classifier.cv2.matchTemplate') as spy:
            self.assertEqual(rc.predict(self.scene, {'dark': 0.1}), (UNKNOWN_STATE, 0.0))
        spy.assert_not_called()
        self.assertEqual(rc.predict(self.with_logo(), {'dark': 0.95}), ('x', 0.9))

    def test_rule_order_and_default_unchanged_with_new_conditions(self):
        rc = RuleClassifier({
            'gameplay': {'class': 'gameplay', 'detect': [{'default': True}]},
            'menu': {'class': 'menu', 'detect': [{'template': {'path': 'logo.png'}}]},
            'black': {'class': 'loading', 'detect': [{'dark_gt': 0.9}]},
            'late': {'class': 'menu', 'detect': [{'template': {'path': 'logo.png', 'rect': [0, 0, 1, 1]}}]},
        }, base_dir=self.dir)
        self.assertEqual(rc.predict(self.scene, {'dark': 0.1}), ('gameplay', 0.5))
        self.assertEqual(rc.predict(self.with_logo(), {'dark': 0.1}), ('menu', 0.9))      # 'late'보다 앞 상태
        self.assertEqual(rc.predict(self.with_logo(), {'dark': 0.95}), ('menu', 0.9))     # 앞 상태 우선
        self.assertEqual(rc.predict(self.scene, {'dark': 0.95}), ('black', 0.9))

    def test_gray_frame_input_is_accepted(self):
        rc = tmpl_rc(self.dir, {'path': 'logo.png'})
        gray = cv2.cvtColor(self.with_logo(), cv2.COLOR_RGB2GRAY)
        self.assertEqual(rc.predict(gray, {})[0], 'x')


def hsv_image(green_frac_cols):
    """왼쪽 green_frac_cols 열이 순수한 초록(H=60, S=255, V=255), 나머지는 회색인 이미지."""
    img = np.full((H, W, 3), 128, dtype=np.uint8)
    img[:, :green_frac_cols] = (0, 255, 0)
    return img


GREEN = {'hsv_lo': [50, 200, 200], 'hsv_hi': [70, 255, 255]}


class HsvFracRuleTest(unittest.TestCase):
    def one(self, spec, image):
        return RuleClassifier({'x': {'class': 'menu', 'detect': [{'hsv_frac': spec}]}}).predict(image, {})

    def test_gt_and_lt(self):
        img = hsv_image(W // 4)                                      # 초록 25%
        yes, no = ('x', 0.9), (UNKNOWN_STATE, 0.0)
        self.assertEqual(self.one(dict(GREEN, gt=0.2), img), yes)
        self.assertEqual(self.one(dict(GREEN, gt=0.3), img), no)
        self.assertEqual(self.one(dict(GREEN, lt=0.3), img), yes)
        self.assertEqual(self.one(dict(GREEN, lt=0.2), img), no)
        self.assertEqual(self.one(dict(GREEN, gt=0.2, lt=0.3), img), yes)
        self.assertEqual(self.one(dict(GREEN, gt=0.26, lt=0.3), img), no)
        self.assertEqual(self.one(dict(GREEN, gt=0.1, lt=0.25), img), no)        # lt는 포함하지 않는다
        self.assertEqual(self.one(dict(GREEN, gt=0.25), img), no)                # gt도 포함하지 않는다

    def test_zero_fraction_with_lt(self):
        self.assertEqual(self.one(dict(GREEN, lt=0.01), img_gray()), ('x', 0.9))

    def test_rect(self):
        img = hsv_image(W // 4)
        left = dict(GREEN, rect=[0, 0, 0.25, 1], gt=0.99)
        right = dict(GREEN, rect=[0.5, 0, 1, 1], gt=0.01)
        self.assertEqual(self.one(left, img), ('x', 0.9))
        self.assertEqual(self.one(right, img), (UNKNOWN_STATE, 0.0))

    def test_bounds_are_inclusive_and_in_opencv_units(self):
        img = hsv_image(W)                                           # 전부 초록 (60, 255, 255)
        exact = {'hsv_lo': [60, 255, 255], 'hsv_hi': [60, 255, 255], 'gt': 0.99}
        self.assertEqual(self.one(exact, img), ('x', 0.9))
        self.assertEqual(self.one(dict(exact, hsv_lo=[61, 255, 255], hsv_hi=[70, 255, 255]), img),
                         (UNKNOWN_STATE, 0.0))
        self.assertEqual(self.one(dict(exact, hsv_lo=[50, 255, 255], hsv_hi=[59, 255, 255]), img),
                         (UNKNOWN_STATE, 0.0))
        self.assertEqual(self.one(dict(exact, hsv_lo=[59.5, 255, 255], hsv_hi=[60.4, 255, 255]), img), ('x', 0.9))

    def test_input_is_rgb_not_bgr(self):
        red = np.zeros((H, W, 3), dtype=np.uint8)
        red[..., 0] = 255                                            # RGB의 빨강: H=0
        spec = {'hsv_lo': [0, 200, 200], 'hsv_hi': [5, 255, 255], 'gt': 0.9}
        self.assertEqual(self.one(spec, red), ('x', 0.9))
        self.assertEqual(self.one(spec, red[..., ::-1].copy()), (UNKNOWN_STATE, 0.0))

    def test_combined_with_template_in_one_rule(self):
        with tempfile.TemporaryDirectory() as d:
            logo = textured(40, 80, seed=9)
            write_png(d, 'l.png', logo)
            rc = RuleClassifier({'x': {'class': 'menu', 'detect': [
                {'hsv_frac': dict(GREEN, gt=0.2), 'template': {'path': 'l.png'}}]}}, base_dir=d)
            img = hsv_image(W // 4)
            self.assertEqual(rc.predict(img, {})[0], UNKNOWN_STATE)           # 초록은 있고 로고는 없다
            img[100:140, 200:280] = logo
            self.assertEqual(rc.predict(img, {})[0], 'x')

    def test_malformed_hsv_rules_rejected(self):
        for bad in ('green', {}, {'hsv_lo': [0, 0, 0], 'hsv_hi': [1, 1, 1]},                      # gt·lt 없음
                    dict(GREEN, gt=1.5), dict(GREEN, lt=-0.1), dict(GREEN, gt='a'),
                    dict(GREEN, gt=0.5, lt=0.5), dict(GREEN, gt=0.6, lt=0.4),
                    {'hsv_lo': [60, 0, 0], 'hsv_hi': [50, 255, 255], 'gt': 0.1},                    # lo > hi
                    {'hsv_lo': [0, 0, 0], 'hsv_hi': [180, 255, 255], 'gt': 0.1},                    # H > 179
                    {'hsv_lo': [0, 0, 0], 'hsv_hi': [10, 256, 255], 'gt': 0.1},
                    {'hsv_lo': [0, 0], 'hsv_hi': [10, 10, 10], 'gt': 0.1},
                    {'hsv_lo': [-1, 0, 0], 'hsv_hi': [10, 10, 10], 'gt': 0.1},
                    dict(GREEN, gt=0.1, rect=[0.6, 0, 0.5, 1])):
            with self.assertRaises(ValueError, msg=str(bad)):
                RuleClassifier({'x': {'class': 'menu', 'detect': [{'hsv_frac': bad}]}})


def img_gray():
    return np.full((H, W, 3), 128, dtype=np.uint8)


# ---------------------------------------------------------------- 아레나 불변 (옛 규칙과 같은 답)

def legacy_predict(states, image, signals):
    """K1 전 RuleClassifier.predict의 복사본(옛 조건 키 6종만). 새 구현이 옛 카드에서 같은 답을 내는지 비교하는 기준."""
    from agent.perception.signals import mean_luma, roi
    thresholds = {'dark_gt': ('dark', lambda s, v: s > v), 'dark_lt': ('dark', lambda s, v: s < v),
                  'motion_lt': ('motion', lambda s, v: s < v), 'motion_gt': ('motion', lambda s, v: s > v)}

    def holds(key, value):
        if key in thresholds:
            name, cmp = thresholds[key]
            s = signals.get(name)
            return s is not None and bool(cmp(float(s), float(value)))
        if key == 'letterbox':
            s = signals.get('letterbox')
            return s is not None and bool(s) == value
        if key == 'default':
            return value
        luma = mean_luma(roi(image, tuple(float(x) for x in value['rect'])))
        return 1.0 - luma > float(value['value']) if key == 'roi_dark_gt' else luma > float(value['value'])

    def default_only(rule):
        return set(rule) == {'default'}

    for name, spec in states.items():
        for rule in spec.get('detect') or []:
            if not default_only(rule) and all(holds(k, v) for k, v in rule.items()):
                return name, 0.9
    for name, spec in states.items():
        if any(default_only(r) and r['default'] for r in spec.get('detect') or []):
            return name, 0.5
    return UNKNOWN_STATE, 0.0


OLD_STYLE_CARDS = {
    'arena-like': {'gameplay': {'class': 'gameplay', 'detect': [{'default': True}]}},
    'stardew-like': {
        'title': {'class': 'menu', 'detect': [{'default': True}]},
        'coop_menu': {'class': 'forbidden', 'detect': []},
        'loading': {'class': 'loading', 'detect': [{'dark_gt': 0.85, 'motion_lt': 0.02}]},
        'gameplay': {'class': 'gameplay', 'detect': []}},
    'rich': {
        'gameplay': {'class': 'gameplay', 'detect': [{'default': True}]},
        'black': {'class': 'loading', 'detect': [{'dark_gt': 0.9}, {'dark_gt': 0.5, 'motion_lt': 0.01}]},
        'cutscene': {'class': 'cutscene', 'detect': [{'letterbox': True}]},
        'menu': {'class': 'menu', 'detect': [{'roi_bright_gt': {'rect': [0.2, 0.2, 0.8, 0.5], 'value': 0.6},
                                              'motion_lt': 0.05}]},
        'dead': {'class': 'dead', 'detect': [{'roi_dark_gt': {'rect': [0, 0, 0.5, 0.5], 'value': 0.7}},
                                             {'motion_gt': 0.5, 'dark_lt': 0.3}]},
        'off': {'class': 'forbidden', 'detect': [{'default': False}]}},
}


def random_scene(rng):
    kind = int(rng.integers(0, 4))
    if kind == 0:
        return rng.integers(0, 255, (H, W, 3), dtype=np.uint8)
    if kind == 1:
        return np.full((H, W, 3), int(rng.integers(0, 255)), dtype=np.uint8)
    img = np.full((H, W, 3), int(rng.integers(0, 255)), dtype=np.uint8)
    y0, x0 = int(rng.integers(0, H // 2)), int(rng.integers(0, W // 2))
    img[y0:y0 + H // 2, x0:x0 + W // 2] = int(rng.integers(0, 255))
    if kind == 3:
        img[:12] = 0
        img[-12:] = 0
    return img


class ArenaInvarianceTest(unittest.TestCase):
    def test_old_key_cards_give_the_same_answers_as_the_old_logic(self):
        rng = np.random.default_rng(2026)
        scenes = [random_scene(rng) for _ in range(40)]
        for name, states in OLD_STYLE_CARDS.items():
            rc = RuleClassifier(states)
            seen = set()
            for image in scenes:
                for _ in range(3):
                    signals = {'dark': float(rng.random()), 'motion': float(rng.random() ** 3),
                               'letterbox': bool(rng.integers(0, 2))}
                    if rng.random() < 0.15:
                        signals.pop(['dark', 'motion', 'letterbox'][int(rng.integers(0, 3))])
                    got = rc.predict(image, signals)
                    self.assertEqual(got, legacy_predict(states, image, signals), name)
                    seen.add(got)
            if name == 'rich':
                self.assertGreaterEqual(len(seen), 4, '시험이 여러 상태를 건드려야 의미가 있다')

    def test_base_dir_does_not_change_old_key_answers(self):
        rng = np.random.default_rng(5)
        a, b = RuleClassifier(OLD_STYLE_CARDS['rich']), RuleClassifier(OLD_STYLE_CARDS['rich'], base_dir='/x')
        for _ in range(20):
            image, signals = random_scene(rng), {'dark': float(rng.random()), 'motion': float(rng.random())}
            self.assertEqual(a.predict(image, signals), b.predict(image, signals))

    def test_arena_and_stardew_cards_build_a_plain_rule_classifier(self):
        for game in ('arena', 'stardew'):
            card = GameCard.load(GAMES / game / 'gamecard.json')
            built = build_classifier(card)
            self.assertIs(type(built), RuleClassifier, game)
            ref = RuleClassifier(card.data['states'])
            rng = np.random.default_rng(1)
            for _ in range(10):
                image, signals = random_scene(rng), {'dark': float(rng.random()), 'motion': float(rng.random())}
                self.assertEqual(built.predict(image, signals), ref.predict(image, signals), game)
                self.assertEqual(built.predict(image, signals),
                                 legacy_predict(card.data['states'], image, signals), game)

    def test_arena_card_has_none_of_the_new_keys(self):
        card = GameCard.load(GAMES / 'arena' / 'gamecard.json')
        self.assertIsNone(card.knn())
        self.assertIsNone(card.motion_roi())
        self.assertEqual(card.data['states'], {'gameplay': {'class': 'gameplay', 'detect': [{'default': True}]}})
        self.assertEqual(build_classifier(card).predict(img(), {}), ('gameplay', 0.5))
        self.assertEqual(build_classifier(card).describe(), 'rules')


# ---------------------------------------------------------------- build_classifier

def knn_card(states=None, knn=None, base_dir=None):
    d = copy.deepcopy(VIRTUAL_CARD)
    d['states'] = copy.deepcopy(states or {
        'gameplay': {'class': 'gameplay', 'detect': [{'default': True}]},
        'menu': {'class': 'menu', 'detect': []},
        'loading': {'class': 'loading', 'detect': []},
    })
    d['transitions'] = []
    d['rules']['forbidden_states'] = []
    d['default_actions'] = {'gameplay': 'explore_forward', 'menu': 'back_to_gameplay', 'loading': 'wait'}
    if knn is not None:
        d['perception'] = {'knn': knn}
    return GameCard.from_dict(d, base_dir)


def make_knn_dir(root, labels=(('menu', True), ('loading', False)), per=3):
    for label, vertical in labels:
        for i in range(per):
            write_png(root, f'{label}/{i}.png', bars(vertical, seed=i))


class BuildClassifierTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def test_without_knn_it_is_the_rule_classifier(self):
        built = build_classifier(knn_card(base_dir=self.dir))
        self.assertIs(type(built), RuleClassifier)

    def test_rules_use_the_card_base_dir_for_templates(self):
        logo = textured(40, 80, seed=9)
        write_png(self.dir, 'ui/logo.png', logo)
        states = {'gameplay': {'class': 'gameplay', 'detect': [{'default': True}]},
                  'menu': {'class': 'menu', 'detect': [{'template': {'path': 'ui/logo.png'}}]},
                  'loading': {'class': 'loading', 'detect': []}}
        built = build_classifier(knn_card(states, base_dir=self.dir))
        scene = textured(seed=1)
        scene[100:140, 200:280] = logo
        self.assertEqual(built.predict(scene, {}), ('menu', 0.9))
        self.assertEqual(built.predict(textured(seed=1), {}), ('gameplay', 0.5))

    def test_knn_directory_makes_a_rules_then_knn_chain(self):
        make_knn_dir(self.dir / 'frames')
        built = build_classifier(knn_card(knn={'path': 'frames', 'k': 3}, base_dir=self.dir))
        self.assertIsInstance(built, ChainClassifier)
        self.assertEqual(built.min_confidence, 0.6)
        self.assertEqual(built.describe(), "rules+knn(6 frames, labels=['loading', 'menu'])")
        # 규칙은 default만 맞아 0.5 < 0.6이므로 kNN의 답이 쓰인다
        label, conf = built.predict(bars(True, seed=40), {})
        self.assertEqual(label, 'menu')
        self.assertGreater(conf, 0.8)
        self.assertEqual(built.predict(bars(False, seed=41), {})[0], 'loading')

    def test_without_knn_the_same_scene_stays_gameplay(self):
        plain = build_classifier(knn_card(base_dir=self.dir))
        self.assertEqual(plain.predict(bars(True, seed=40), {}), ('gameplay', 0.5))

    def test_confident_rule_beats_knn(self):
        make_knn_dir(self.dir / 'frames')
        states = {'gameplay': {'class': 'gameplay', 'detect': [{'default': True}]},
                  'menu': {'class': 'menu', 'detect': []},
                  'loading': {'class': 'loading', 'detect': [{'dark_gt': 0.9}]}}
        built = build_classifier(knn_card(states, {'path': 'frames'}, self.dir))
        self.assertEqual(built.predict(bars(True, seed=40), {'dark': 0.95}), ('loading', 0.9))

    def test_min_confidence_comes_from_the_card(self):
        make_knn_dir(self.dir / 'frames')
        low = build_classifier(knn_card(knn={'path': 'frames', 'min_confidence': 0.4}, base_dir=self.dir))
        self.assertEqual(low.min_confidence, 0.4)
        self.assertEqual(low.predict(bars(True, seed=40), {}), ('gameplay', 0.5))   # 0.5 >= 0.4라 규칙의 답

    def test_low_confidence_knn_falls_back_to_the_best_answer(self):
        make_knn_dir(self.dir / 'frames')
        built = build_classifier(knn_card(knn={'path': 'frames'}, base_dir=self.dir))
        flat = np.full((H, W, 3), 128, dtype=np.uint8)                     # 단색은 kNN 신뢰도 0
        self.assertEqual(built.predict(flat, {}), ('gameplay', 0.5))

    def test_directory_k_applies(self):
        make_knn_dir(self.dir / 'frames')
        built = build_classifier(knn_card(knn={'path': 'frames', 'k': 5}, base_dir=self.dir))
        self.assertEqual(built._classifiers[1].k, 5)
        default = build_classifier(knn_card(knn={'path': 'frames'}, base_dir=self.dir))
        self.assertEqual(default._classifiers[1].k, 3)

    def make_npz(self, saved_k):
        knn = ThumbnailKnn(k=saved_k)
        for i in range(3):
            knn.add('menu', bars(True, seed=i))
            knn.add('loading', bars(False, seed=10 + i))
        knn.save(self.dir / 'knn.npz')

    def test_npz_file_is_loaded_and_keeps_its_saved_k_unless_card_sets_k(self):
        self.make_npz(saved_k=1)
        built = build_classifier(knn_card(knn={'path': 'knn.npz'}, base_dir=self.dir))
        self.assertEqual(built._classifiers[1].k, 1)
        self.assertEqual(built.predict(bars(True, seed=40), {})[0], 'menu')
        self.assertEqual(built.describe(), "rules+knn(6 frames, labels=['loading', 'menu'])")
        explicit = build_classifier(knn_card(knn={'path': 'knn.npz', 'k': 4}, base_dir=self.dir))
        self.assertEqual(explicit._classifiers[1].k, 4)

    def test_absolute_knn_path(self):
        make_knn_dir(self.dir / 'frames')
        built = build_classifier(knn_card(knn={'path': str(self.dir / 'frames')}, base_dir='/elsewhere'))
        self.assertIsInstance(built, ChainClassifier)

    def test_label_not_in_card_raises_and_lists_labels(self):
        make_knn_dir(self.dir / 'frames', labels=(('menu', True), ('bogus', False), ('ghost', True)))
        with self.assertRaises(ValueError) as cm:
            build_classifier(knn_card(knn={'path': 'frames'}, base_dir=self.dir))
        self.assertIn('bogus', str(cm.exception))
        self.assertIn('ghost', str(cm.exception))
        self.assertNotIn("'menu'", str(cm.exception).split('카드의 상태')[0])

    def test_npz_label_not_in_card_raises(self):
        knn = ThumbnailKnn()
        knn.add('bogus', bars(True))
        knn.save(self.dir / 'k.npz')
        with self.assertRaises(ValueError):
            build_classifier(knn_card(knn={'path': 'k.npz'}, base_dir=self.dir))

    def test_missing_empty_or_corrupt_knn_source_raises(self):
        with self.assertRaises(ValueError):
            build_classifier(knn_card(knn={'path': 'nowhere'}, base_dir=self.dir))
        (self.dir / 'empty').mkdir()
        with self.assertRaises(ValueError):
            build_classifier(knn_card(knn={'path': 'empty'}, base_dir=self.dir))
        ThumbnailKnn().save(self.dir / 'empty.npz')
        with self.assertRaises(ValueError):
            build_classifier(knn_card(knn={'path': 'empty.npz'}, base_dir=self.dir))
        (self.dir / 'bad.npz').write_bytes(b'garbage')
        with self.assertRaises(ValueError):
            build_classifier(knn_card(knn={'path': 'bad.npz'}, base_dir=self.dir))

    def test_rule_construction_errors_propagate(self):
        states = {'gameplay': {'class': 'gameplay', 'detect': [{'default': True}]},
                  'menu': {'class': 'menu', 'detect': [{'template': {'path': 'missing.png'}}]},
                  'loading': {'class': 'loading', 'detect': []}}
        with self.assertRaises(ValueError):
            build_classifier(knn_card(states, base_dir=self.dir))


if __name__ == '__main__':
    unittest.main()
