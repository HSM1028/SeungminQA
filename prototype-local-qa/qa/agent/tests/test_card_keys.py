"""12-11 세 게임 적용의 카드 키(K0) 시험: detect의 template·hsv_frac, perception.motion_roi·knn,
build.launch·window_wait_s, screen.ocr_lang. 모두 선택 항목이다."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

from agent.tests.test_gamecard import VIRTUAL_CARD, card_with
from agent.world.gamecard import GameCard, validate_card

GAMES = Path(__file__).resolve().parents[2] / 'games'


class ThreeGameKeysTest(unittest.TestCase):

    def assertProblem(self, data, text):
        problems = validate_card(data)
        self.assertTrue(any(text in p for p in problems), f'{text!r} not in {problems}')

    def with_perception(self, **spec):
        d = copy.deepcopy(VIRTUAL_CARD)
        d['perception'] = copy.deepcopy(spec)
        return d

    def with_rule(self, rule):
        d = copy.deepcopy(VIRTUAL_CARD)
        d['states']['paused']['detect'] = [copy.deepcopy(rule)]
        return d

    # ---------------------------------------------------------- 문서

    def test_keys_are_documented_in_contracts(self):
        from agent.contracts import CARD_KEYS, SELF_MOTION
        self.assertEqual(SELF_MOTION, 'self_motion')
        for key in ('states.<s>.detect[].template', 'states.<s>.detect[].hsv_frac', 'perception.motion_roi',
                    'perception.knn', 'build.launch', 'build.window_wait_s', 'screen.ocr_lang'):
            with self.subTest(key=key):
                self.assertIn(key, CARD_KEYS)

    # ---------------------------------------------------------- 기존 카드와 기본값

    def test_existing_cards_still_pass_and_keep_defaults(self):
        for game in ('arena', 'stardew'):
            with self.subTest(game=game):
                card = GameCard.load(GAMES / game / 'gamecard.json')
                self.assertIsNone(card.motion_roi())
                self.assertIsNone(card.knn())
                self.assertEqual(card.ocr_lang(), 'eng')
                self.assertEqual(card.window_wait_s(), 60.0)
                self.assertEqual(card.base_dir, (GAMES / game).resolve())
        self.assertIsNone(GameCard.load(GAMES / 'arena' / 'gamecard.json').launch())
        self.assertEqual(GameCard.load(GAMES / 'stardew' / 'gamecard.json').launch(), 'steam://rungameid/413150')

    def test_from_dict_has_no_base_dir(self):
        card = GameCard.from_dict(copy.deepcopy(VIRTUAL_CARD))
        self.assertIsNone(card.base_dir)
        self.assertEqual(card.resolve_path('a/b.png'), Path('a/b.png'))

    def test_resolve_path_uses_card_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'gamecard.json'
            path.write_text(json.dumps(VIRTUAL_CARD), encoding='utf-8')
            card = GameCard.load(path)
            self.assertEqual(card.resolve_path('templates/x.png'), Path(tmp).resolve() / 'templates' / 'x.png')
            absolute = Path(tmp).resolve() / 'other.png'
            self.assertEqual(card.resolve_path(str(absolute)), absolute)

    # ---------------------------------------------------------- motion_roi

    def test_motion_roi_defaults_and_copy(self):
        card = GameCard.from_dict(self.with_perception(motion_roi={'exclude': [[0, 0.7, 0.25, 1]]}))
        self.assertEqual(card.motion_roi(), {'exclude': [[0, 0.7, 0.25, 1]], 'include': [0.0, 0.0, 1.0, 1.0],
                                             'stat': 'mean', 'low': 0.01, 'ok': 0.03})
        card.motion_roi()['exclude'][0][0] = 0.5
        self.assertEqual(card.motion_roi()['exclude'][0][0], 0)
        full = {'exclude': [], 'include': [0.1, 0.1, 0.9, 0.9], 'stat': 'median', 'low': 0.002, 'ok': 0.006}
        self.assertEqual(GameCard.from_dict(self.with_perception(motion_roi=full)).motion_roi(), full)
        self.assertEqual(GameCard.from_dict(self.with_perception(motion_roi={})).motion_roi()['exclude'], [])

    def test_bad_motion_roi_is_reported(self):
        cases = (
            ('perception.motion_roi: 객체가 아님', 'x'),
            ('perception.motion_roi.exclude', {'exclude': [0, 0, 1, 1]}),
            ('perception.motion_roi.exclude', {'exclude': [[0, 0, 1.2, 1]]}),
            ('perception.motion_roi.exclude', {'exclude': [[0.5, 0, 0.4, 1]]}),
            ('perception.motion_roi.include', {'include': [0, 0, 1]}),
            ('perception.motion_roi.stat', {'stat': 'max'}),
            ('perception.motion_roi.low', {'low': -0.1}),
            ('perception.motion_roi.ok', {'ok': 1.5}),
            ('perception.motion_roi.ok', {'ok': True}),
            ('perception.motion_roi: low가 ok보다', {'low': 0.05}),            # 기본 ok 0.03보다 크다
            ('perception.motion_roi: low가 ok보다', {'low': 0.02, 'ok': 0.01}),
            ('perception.motion_roi: low가 ok보다', {'ok': 0.005}),             # 기본 low 0.01보다 작다
            ('perception.motion_roi.exclude: include 영역을 통째로',
             {'include': [0.4, 0.4, 0.6, 0.6], 'exclude': [[0, 0, 1, 1]]}),
            ('perception.motion_roi.exclude: include 영역을 통째로', {'exclude': [[0, 0, 1, 1]]}),
        )
        for text, spec in cases:
            with self.subTest(text=text, spec=spec):
                self.assertProblem(self.with_perception(motion_roi=spec), text)

    # ---------------------------------------------------------- knn

    def test_knn_defaults_and_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'gamecard.json'
            path.write_text(json.dumps(self.with_perception(knn={'path': 'frames'})), encoding='utf-8')
            self.assertEqual(GameCard.load(path).knn(),
                             {'path': Path(tmp).resolve() / 'frames', 'k': 3, 'min_confidence': 0.6})
        card = GameCard.from_dict(self.with_perception(knn={'path': 'k.npz', 'k': 5, 'min_confidence': 0.7}))
        self.assertEqual(card.knn(), {'path': Path('k.npz'), 'k': 5, 'min_confidence': 0.7})

    def test_bad_knn_is_reported(self):
        cases = (
            ('perception.knn: 객체가 아님', []),
            ('perception.knn.path', {}),
            ('perception.knn.path', {'path': ''}),
            ('perception.knn.k', {'path': 'x', 'k': 0}),
            ('perception.knn.k', {'path': 'x', 'k': 2.0}),
            ('perception.knn.min_confidence', {'path': 'x', 'min_confidence': 1.5}),
        )
        for text, spec in cases:
            with self.subTest(text=text, spec=spec):
                self.assertProblem(self.with_perception(knn=spec), text)

    # ---------------------------------------------------------- detect 규칙

    def test_good_detect_rules_pass(self):
        rules = (
            {'template': {'path': 't/pause.png'}},
            {'template': {'path': 't/pause.png', 'rect': [0.3, 0.1, 0.7, 0.3], 'gt': 0.85, 'ref_width': 1280}},
            {'hsv_frac': {'hsv_lo': [0, 0, 200], 'hsv_hi': [179, 40, 255], 'gt': 0.5}},
            {'hsv_frac': {'rect': [0, 0, 1, 0.1], 'hsv_lo': [0, 0, 0], 'hsv_hi': [179, 255, 30], 'lt': 0.2}},
            {'template': {'path': 'a.png'}, 'dark_lt': 0.5},
        )
        for rule in rules:
            with self.subTest(rule=rule):
                self.assertEqual(validate_card(self.with_rule(rule)), [])

    def test_bad_detect_rules_are_reported(self):
        w = 'states.paused.detect[0]'
        hsv = {'hsv_lo': [0, 0, 0], 'hsv_hi': [1, 1, 1], 'gt': 0.5}
        cases = (
            (f'{w}.template: 객체가 아님', {'template': 'a.png'}),
            (f'{w}.template.path', {'template': {}}),
            (f'{w}.template.rect', {'template': {'path': 'a', 'rect': [0, 0, 2, 1]}}),
            (f'{w}.template.gt', {'template': {'path': 'a', 'gt': 1.1}}),
            (f'{w}.template.ref_width', {'template': {'path': 'a', 'ref_width': 0}}),
            (f'{w}.hsv_frac: 객체가 아님', {'hsv_frac': [1]}),
            (f'{w}.hsv_frac.hsv_lo', {'hsv_frac': dict(hsv, hsv_lo=[0, 0])}),
            (f'{w}.hsv_frac.hsv_hi', {'hsv_frac': dict(hsv, hsv_hi=None)}),
            (f'{w}.hsv_frac: gt나 lt', {'hsv_frac': {'hsv_lo': [0, 0, 0], 'hsv_hi': [1, 1, 1]}}),
            (f'{w}.hsv_frac.lt', {'hsv_frac': dict(hsv, lt=-0.1)}),
            (f'{w}.hsv_frac.rect', {'hsv_frac': dict(hsv, rect=[0.5, 0.5, 0.5, 0.6])}),
            (f'{w}.hsv_frac.hsv_lo', {'hsv_frac': dict(hsv, hsv_lo=[180, 0, 0])}),
            (f'{w}.hsv_frac.hsv_hi', {'hsv_frac': dict(hsv, hsv_hi=[10, 300, 255])}),
            (f'{w}.hsv_frac.hsv_lo', {'hsv_frac': dict(hsv, hsv_lo=[0, -5, 0])}),
            (f'{w}.hsv_frac: hsv_lo가 hsv_hi보다', {'hsv_frac': dict(hsv, hsv_lo=[170, 50, 50], hsv_hi=[10, 255, 255])}),
            (f'{w}.hsv_frac: gt가 lt보다', {'hsv_frac': dict(hsv, gt=0.6, lt=0.4)}),
            (f'{w}.hsv_frac: gt가 lt보다', {'hsv_frac': dict(hsv, gt=0.5, lt=0.5)}),
        )
        for text, rule in cases:
            with self.subTest(text=text, rule=rule):
                self.assertProblem(self.with_rule(rule), text)

    # ---------------------------------------------------------- build, screen

    def test_build_launch_and_wait(self):
        d = copy.deepcopy(VIRTUAL_CARD)
        d['build'].update(launch='steam://rungameid/1091500', window_wait_s=180)
        card = GameCard.from_dict(d)
        self.assertEqual(card.launch(), 'steam://rungameid/1091500')
        self.assertEqual(card.window_wait_s(), 180.0)
        d['build']['launch'] = None
        self.assertIsNone(GameCard.from_dict(d).launch())
        for key, value in (('launch', ''), ('launch', 3), ('window_wait_s', 0), ('window_wait_s', 'x')):
            bad = copy.deepcopy(VIRTUAL_CARD)
            bad['build'][key] = value
            with self.subTest(key=key, value=value):
                self.assertProblem(bad, f'build.{key}')

    def test_screen_ocr_lang(self):
        for lang in ('eng', 'kor', 'kor+eng', 'chi_sim'):
            d = card_with(screen={'ocr_lang': lang, 'text_rois': {}})
            with self.subTest(lang=lang):
                self.assertEqual(validate_card(d), [])
                self.assertEqual(GameCard.from_dict(d).ocr_lang(), lang)
        self.assertEqual(GameCard.from_dict(card_with(screen={'text_rois': {}})).ocr_lang(), 'eng')
        for lang in ('', 'eng kor', 'eng;rm', 3, 'eng+'):
            with self.subTest(lang=lang):
                self.assertProblem(card_with(screen={'ocr_lang': lang}), 'screen.ocr_lang')
        self.assertProblem(card_with(screen=[]), 'screen: 객체가 아님')

    def test_null_means_absent(self):
        card = GameCard.from_dict(self.with_perception(motion_roi=None, knn=None))
        self.assertIsNone(card.motion_roi())
        self.assertIsNone(card.knn())
        self.assertEqual(validate_card(card_with(screen=None)), [])
        self.assertEqual(GameCard.from_dict(card_with(screen=None)).ocr_lang(), 'eng')

    def test_rebuilt_card_can_keep_base_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'gamecard.json'
            path.write_text(json.dumps(VIRTUAL_CARD), encoding='utf-8')
            card = GameCard.load(path)
            self.assertIsNone(GameCard.from_dict(card.data).base_dir)
            self.assertEqual(GameCard.from_dict(card.data, card.base_dir).base_dir, card.base_dir)

    def test_garbage_does_not_raise(self):
        for g in (None, 1, 'x', [], {}, {'path': None}, {'exclude': None}, {'exclude': [[None] * 4]}):
            validate_card(self.with_perception(motion_roi=g, knn=g))
            validate_card(self.with_rule({'template': g, 'hsv_frac': g}))
            validate_card(card_with(screen=g))


if __name__ == '__main__':
    unittest.main()
