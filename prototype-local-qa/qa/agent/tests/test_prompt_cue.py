"""perception.prompt_cue 시험: 안내 키 상자 템플릿 신호. 합성 그림만 쓴다. 시험: python -m unittest agent.tests.test_prompt_cue"""
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from agent.perception.prompt_cue import color_frac, cue_score, load_template, make_signals

RECT = [0.4, 0.77, 0.5, 0.87]
RED = [[[0, 90, 90], [10, 255, 255]], [[170, 90, 90], [179, 255, 255]]]        # 사이버펑크 카드 deny_ranges
# 실제 녹화에서 맞춘 키 상자의 획·배경 화소 중앙값(RGB). 빨강: 사람 녹화 20261204-000857 329초 'Break in'.
# 청록: 같은 녹화 425초 'Take', 24차 20261205-080558 424초 'Continue conversation'
BREAK_IN = ((105, 57, 49), (61, 38, 28))
TAKE = ((87, 166, 165), (1, 30, 26))
CONVERSATION = ((92, 171, 170), (11, 38, 38))


def key_box() -> np.ndarray:
    """F 키 상자 비슷한 회색 무늬(테두리 + 가운데 글자 획)."""
    t = np.full((22, 22), 30, np.uint8)
    cv2.rectangle(t, (1, 1), (20, 20), 220, 2)
    cv2.line(t, (8, 6), (8, 16), 220, 2)
    cv2.line(t, (8, 6), (14, 6), 220, 2)
    cv2.line(t, (8, 11), (13, 11), 220, 2)
    return t


def frame(w=1280, h=720, at=(552, 579)) -> np.ndarray:
    """어두운 RGB 프레임. at이 있으면 그 자리(1280 기준 좌표를 폭에 비례)에 키 상자를 그린다."""
    img = np.full((h, w, 3), 25, np.uint8)
    if at is not None:
        s = w / 1280
        box = cv2.resize(key_box(), None, fx=s, fy=s)
        x, y = int(at[0] * s), int(at[1] * s)
        img[y:y + box.shape[0], x:x + box.shape[1]] = box[..., None]
    return img


def colored_frame(stroke, bg, at=(552, 579)) -> np.ndarray:
    """bg 색 1280x720 RGB 프레임의 at 자리에 키 상자 획을 stroke 색으로 그린다."""
    img = np.empty((720, 1280, 3), np.uint8)
    img[:] = bg
    box = key_box() > 100
    x, y = at
    img[y:y + box.shape[0], x:x + box.shape[1]][box] = stroke
    return img


class PromptCueTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.base = Path(self.dir.name)
        Image.fromarray(key_box()).save(self.base / 'key.png')
        Image.fromarray(np.full((10, 10), 128, np.uint8)).save(self.base / 'flat.png')
        self.spec = {'template': 'key.png', 'rect': RECT, 'gt': 0.7, 'ref_width': 1280}

    def tearDown(self):
        self.dir.cleanup()

    def test_box_in_the_rect_is_a_cue(self):
        out = make_signals(self.spec, self.base)(frame())
        self.assertTrue(out['prompt_cue'])
        self.assertGreater(out['prompt_cue_score'], 0.9)

    def test_no_box_or_box_outside_the_rect_is_not(self):
        f = make_signals(self.spec, self.base)
        self.assertFalse(f(frame(at=None))['prompt_cue'])
        self.assertFalse(f(frame(at=(390, 530)))['prompt_cue'])     # 대화 선택 상자 자리(상자 밖)

    def test_template_follows_the_frame_width(self):
        self.assertTrue(make_signals(self.spec, self.base)(frame(1920, 1080))['prompt_cue'])

    def test_threshold_is_strict(self):
        tmpl = load_template('key.png', self.base)
        score = cue_score(frame(), tmpl, RECT, 1280, {})
        self.assertFalse(make_signals(dict(self.spec, gt=score), self.base)(frame())['prompt_cue'])

    def test_rect_smaller_than_template_scores_zero(self):
        tmpl = load_template('key.png', self.base)
        self.assertEqual(cue_score(frame(), tmpl, [0.4, 0.8, 0.401, 0.801], 1280, {}), 0.0)

    def test_bad_template_raises(self):
        for name in ('missing.png', 'flat.png'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                make_signals(dict(self.spec, template=name), self.base)

    def test_red_key_box_is_denied_by_color(self):
        # Head 조건(12-05): 빨간 안내(불법 'Break in', 막힌 '(Disabled)')는 누르지 않는다. 모양은 같아 점수는 넘는다
        f = make_signals(dict(self.spec, deny_ranges=RED, deny_gt=0.1), self.base)
        out = f(colored_frame(*BREAK_IN))
        self.assertGreater(out['prompt_cue_score'], 0.9)
        self.assertGreater(out['prompt_cue_deny'], 0.1)
        self.assertFalse(out['prompt_cue'])
        for name, colors in (('take', TAKE), ('conversation', CONVERSATION)):
            with self.subTest(name=name):
                out = f(colored_frame(*colors))
                self.assertEqual((out['prompt_cue'], out['prompt_cue_deny']), (True, 0.0))

    def test_without_deny_ranges_color_is_ignored(self):
        out = make_signals(self.spec, self.base)(colored_frame(*BREAK_IN))
        self.assertEqual((out['prompt_cue'], out['prompt_cue_deny']), (True, 0.0))

    def test_deny_gt_is_strict(self):
        f = make_signals(dict(self.spec, deny_ranges=RED, deny_gt=1.0), self.base)
        self.assertTrue(f(colored_frame(*BREAK_IN))['prompt_cue'])           # 상자 전체가 빨강이어도 1.0을 넘지 않는다

    def test_color_frac(self):
        self.assertEqual(color_frac(np.full((19, 21, 3), BREAK_IN[0], np.uint8), RED), 1.0)
        self.assertEqual(color_frac(np.full((19, 21, 3), TAKE[0], np.uint8), RED), 0.0)
        self.assertEqual(color_frac(None, RED), 0.0)
        self.assertEqual(color_frac(np.zeros((4, 4), np.uint8), RED), 0.0)    # 회색조
        self.assertEqual(color_frac(np.full((4, 4, 3), BREAK_IN[0], np.uint8), []), 0.0)

    def test_signal_name_is_an_argument(self):
        out = make_signals(self.spec, self.base, name='talk_cue')(frame())
        self.assertEqual(set(out), {'talk_cue', 'talk_cue_score', 'talk_cue_deny', 'talk_cue_x'})
        self.assertTrue(out['talk_cue'])

    def test_cyberpunk_talk_cue_spec_loads(self):
        from agent.world.gamecard import GameCard
        card = GameCard.load(Path(__file__).resolve().parents[2] / 'games' / 'cyberpunk2077' / 'gamecard.json')
        spec = card.talk_cue()
        self.assertEqual((spec['template'], spec['rect'], spec['gt']), ('templates/skip_ahead.png', [0.85, 0.6, 1.0, 1.0], 0.8))
        self.assertFalse(make_signals(spec, card.base_dir, name='talk_cue')(frame(at=None))['talk_cue'])

    def test_cyberpunk_card_spec_loads(self):
        from agent.world.gamecard import GameCard
        card = GameCard.load(Path(__file__).resolve().parents[2] / 'games' / 'cyberpunk2077' / 'gamecard.json')
        spec = card.prompt_cue()
        self.assertEqual((spec['rect'], spec['gt'], spec['ref_width']), ([0.4, 0.77, 0.55, 0.87], 0.7, 1280))
        self.assertEqual((spec['deny_ranges'], spec['deny_gt']), (RED, 0.1))
        self.assertFalse(make_signals(spec, card.base_dir)(frame(at=None))['prompt_cue'])

    def test_cyberpunk_rect_reaches_the_short_talk_prompt(self):
        # 28차(20261205-092514) 130초: '[F] Talk'은 글자가 짧아 F 상자가 (636, 580)에 있었고 옛 rect(x 640까지)는 그 상자를 다 담지 못했다
        from agent.world.gamecard import GameCard
        card = GameCard.load(Path(__file__).resolve().parents[2] / 'games' / 'cyberpunk2077' / 'gamecard.json')
        spec = card.prompt_cue()
        key = load_template(spec['template'], card.base_dir)
        for x, want in ((552, True), (636, True)):                 # 'Continue conversation' 자리, 'Talk' 자리
            with self.subTest(x=x):
                img = np.full((720, 1280, 3), 25, np.uint8)
                img[580:580 + key.shape[0], x:x + key.shape[1]] = key[..., None]
                self.assertIs(make_signals(spec, card.base_dir)(img)['prompt_cue'], want)
                old = make_signals(dict(spec, rect=[0.4, 0.77, 0.5, 0.87]), card.base_dir)(img)['prompt_cue']
                self.assertIs(old, x == 552)

    def test_cue_x_is_the_left_edge_of_the_match(self):
        # 27·28·30차 프레임의 F 상자 x: 'Continue conversation' 552(0.431), 'Talk' 636(0.497). 1920 폭에서도 같은 비율이다
        from agent.world.gamecard import GameCard
        card = GameCard.load(Path(__file__).resolve().parents[2] / 'games' / 'cyberpunk2077' / 'gamecard.json')
        spec = card.prompt_cue()
        key = load_template(spec['template'], card.base_dir)
        for x, want in ((552, 0.4313), (636, 0.4969)):
            with self.subTest(x=x):
                img = np.full((720, 1280, 3), 25, np.uint8)
                img[580:580 + key.shape[0], x:x + key.shape[1]] = key[..., None]
                self.assertAlmostEqual(make_signals(spec, card.base_dir)(img)['prompt_cue_x'], want, places=3)
        img = np.full((20, 1280, 3), 25, np.uint8)                       # 영역(높이 2 px)이 템플릿보다 작다
        self.assertEqual(make_signals(spec, card.base_dir)(img)['prompt_cue_x'], -1.0)


if __name__ == '__main__':
    unittest.main()
