"""perception.classifier 단위 시험. 합성 이미지와 가짜 분류기를 쓴다."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from agent.contracts import UNKNOWN_STATE
from agent.perception.classifier import ChainClassifier, RuleClassifier, ThumbnailKnn

H, W = 180, 320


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
                    {'roi_dark_gt': {'rect': [0, 0, 1, 1]}}, {'letterbox': 'yes'}, 'default'):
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

    def test_real_chain_rules_then_knn(self):
        knn = ThumbnailKnn()
        knn.add('menu', bars(True))
        knn.add('loading', bars(False))
        rules = RuleClassifier({'black': {'class': 'loading', 'detect': [{'dark_gt': 0.9}]}})
        chain = ChainClassifier([rules, knn])
        self.assertEqual(chain.predict(bars(True, seed=5), {'dark': 0.1}, )[0], 'menu')
        self.assertEqual(chain.predict(bars(True, seed=5), {'dark': 0.95})[0], 'black')


if __name__ == '__main__':
    unittest.main()
