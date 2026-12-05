"""hp_number 시험: 숫자 템플릿으로 체력 숫자 읽기와 확정 규칙. 그림은 카드의 숫자 템플릿 띠로 만든 가짜 HUD다
(빨간 글자, 어두운 바탕, 왼쪽 가장자리에 막대 끝 삼각형). 실제 프레임 정확도는 모듈 설명과 카드 노트에 있다.
시험: python -m unittest agent.tests.test_hp_number"""
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from agent.perception.hp_number import (HpStabilizer, LEFT_MAX, NARROW, WIDE, crop_hp, load_digits, make_signals,
                                        read_number, width_splits)
from agent.perception import hp_number

GAME = Path(__file__).resolve().parents[2] / 'games' / 'cyberpunk2077'
DIGITS = load_digits('templates/hp_digits.png', GAME)
SPEC = {'template': 'templates/hp_digits.png', 'rect': [0.0, 0.0, 1.0, 1.0], 'ref_width': 64, 'level': 0.6,
        'match_min': 0.75, 'max_hp': 200, 'tol': 3, 'stale_reads': 3}


def hud(text: str, gap: int = 1, bg=(20, 10, 10), fg=(235, 80, 80), x: int = 10) -> np.ndarray:
    """64x29 RGB 상자: 템플릿 숫자를 x(기본 10)부터 gap px 띄워 그린다. 왼쪽 가장자리에 삼각형 덩어리를 붙인다."""
    img = np.zeros((29, 64, 3), np.uint8)
    img[:] = bg
    for ch in text:
        d = int(ch)
        w = NARROW if d == 1 else WIDE
        m = DIGITS[d][:, :w] > 0.5
        img[7:7 + m.shape[0], x:x + w][m] = fg
        x += w + gap
    img[12:20, 0:4] = fg                                  # 막대 끝 삼각형(가장자리에 닿아 지워진다)
    return img


class ReadTest(unittest.TestCase):
    def test_template_strip_has_ten_digits(self):
        self.assertEqual(DIGITS.shape, (10, 15, WIDE))
        self.assertEqual(float(DIGITS[1][:, NARROW:].max()), 0.0)          # '1'은 왼쪽 5 px만 쓴다

    def test_reads_numbers_with_gaps(self):
        for text in ('200', '78', '102', '0', '13', '65', '90', '163', '111'):
            with self.subTest(text=text):
                v, raw, score = read_number(hud(text), DIGITS, 0.6, 0.75)
                self.assertEqual((v, raw), (int(text), text))
                self.assertGreaterEqual(score, 0.75)

    def test_reads_touching_digits(self):
        # 32차 '200'은 글리치 번짐으로 '20'이 한 덩어리였다
        for text in ('200', '86', '104'):
            with self.subTest(text=text):
                self.assertEqual(read_number(hud(text, gap=0), DIGITS, 0.6, 0.75)[0], int(text))

    def test_a_number_starting_right_of_the_left_edge_lost_its_leading_digits(self):
        # 39차 20261205-165235 밝은 하늘 앞: 실제 172~200에서 앞자리가 묻혀 '4'·'0'만 26~30 px에서 읽혔다
        for text, x in (('0', 28), ('4', 26), ('3', 22), ('96', 19)):
            with self.subTest(text=text, x=x):
                self.assertEqual(read_number(hud(text, x=x), DIGITS, 0.6, 0.75)[:2], (None, text))
        for x in (9, 11, LEFT_MAX):                                            # 왼쪽 정렬 자리(9~11 px)는 읽는다
            with self.subTest(x=x):
                self.assertEqual(read_number(hud('0', x=x), DIGITS, 0.6, 0.75)[0], 0)

    def test_a_zero_with_a_faint_middle_bar_is_a_faded_eight(self):
        # 40차 20261205-181721 53.2초: 밝은 하늘 앞 화면 186의 가운데 8 가로획이 문턱 아래로 흐려 106으로 읽혔다
        h = DIGITS.shape[1]
        hole = DIGITS[0][int(h * 0.4):int(h * 0.6) + 1, 3:6] <= 0.5
        self.assertTrue(hole.all())                             # 템플릿 '0'의 가운데는 비어 있다
        # 밝힘(R - G/2) 108은 편 값 약 0.52(문턱 0.6 아래), 65는 약 0.28이다. 바탕 15, 글자 195
        self.assertLess((65 - 15) / 180, hp_number.ZERO_CENTER_MAX)
        self.assertLess(hp_number.ZERO_CENTER_MAX, (108 - 15) / 180)
        for gap in (1, 0):                                      # gap 0: 글자가 붙어 한 덩어리로 나뉠 때
            with self.subTest(gap=gap):
                img = hud('106', gap=gap)
                self.assertEqual(read_number(img, DIGITS, 0.6, 0.75)[:2], (106, '106'))
                x = 10 + NARROW + gap                           # '0' 글자의 왼쪽 끝
                rows, cols = slice(7 + int(h * 0.4), 7 + int(h * 0.6) + 1), slice(x + 3, x + 6)
                img[rows, cols] = (130, 45, 45)
                self.assertEqual(read_number(img, DIGITS, 0.6, 0.75)[:2], (None, '106'))
                img[rows, cols] = (80, 30, 30)                  # 가운데가 어두우면 진짜 0으로 읽는다
                self.assertEqual(read_number(img, DIGITS, 0.6, 0.75)[:2], (106, '106'))

    def test_bright_background_reads(self):
        # 42차 20261205-184418 95~250초 베이지 벽, 40차 239~252초 흰 하늘 앞 색. 깨끗한 가짜 글자는 옛 읽기로도 읽혀서
        # 이 시험은 밝은 바탕 길이 읽기를 망치지 않는지만 본다(실제 프레임 효과는 모듈 설명)
        for bg in ((235, 215, 185), (240, 240, 235)):
            for text in ('84', '4', '176'):
                with self.subTest(bg=bg, text=text):
                    img = hud(text, bg=bg, fg=(230, 90, 100))
                    self.assertGreaterEqual(np.percentile(hp_number._feature(img, 'rg2'), 5), hp_number.BRIGHT_LO)
                    self.assertEqual(read_number(img, DIGITS, 0.6, 0.75)[:2], (int(text), text))

    def test_bright_background_takes_a_value_only_when_enough_reads_agree(self):
        img = hud('84', bg=(235, 215, 185), fg=(230, 90, 100))
        n = len(hp_number.BRIGHT_VOTES)
        for votes, want in (([81, 81] + [None] * (n - 2), 81),        # 두 자리는 둘이면 받는다
                            ([81] + [None] * (n - 1), None),
                            ([81, 81, 61, 61] + [None] * (n - 4), None),  # 가장 많은 값이 둘이면 버린다
                            ([81, 81, 81, 61, 61, 8][:n], 81),
                            ([8, 8] + [None] * (n - 2), None),          # 한 자리는 셋이어야 한다
                            ([8, 8, 8] + [None] * (n - 3), 8),
                            ([0, 0] + [None] * (n - 2), None),          # 0도 한 자리다
                            ([8, 8, 8, 81, 81, 81][:n], None),          # 한 자리와 두 자리가 비기면 버린다
                            ([None] * n, None)):
            with self.subTest(votes=votes):
                it = iter(votes)
                with mock.patch.object(hp_number, '_read', side_effect=lambda *a: (next(it), 'x', 0.8)):
                    self.assertEqual(read_number(img, DIGITS, 0.6, 0.75)[0], want)
        it = iter([None, 81] + [None] * (n - 2))                      # 못 받으면 첫 읽기(인자 level의 R - G/2)의 글자·점수
        with mock.patch.object(hp_number, '_read', side_effect=lambda *a: (next(it), a[4], 0.5)):
            self.assertEqual(read_number(img, DIGITS, 0.6, 0.75), (None, 'rg2', 0.5))
        with mock.patch.object(hp_number, '_read', return_value=(84, '84', 0.9)) as r:   # 어두운 바탕은 한 번만 읽는다
            self.assertEqual(read_number(hud('84'), DIGITS, 0.6, 0.75)[0], 84)
            r.assert_called_once_with(mock.ANY, DIGITS, 0.6, 0.75, 'rg2')

    def test_no_text_or_low_contrast_is_none(self):
        self.assertEqual(read_number(np.full((29, 64, 3), 30, np.uint8), DIGITS, 0.6, 0.75)[0], None)
        self.assertIsNone(read_number(hud('78', fg=(40, 15, 15)), DIGITS, 0.6, 0.75)[0])

    def test_shapes_that_are_not_digits_fall_below_match_min(self):
        img = np.zeros((29, 64, 3), np.uint8)
        img[7:22, 10:19] = (235, 80, 80)                   # 꽉 찬 사각형
        self.assertIsNone(read_number(img, DIGITS, 0.6, 0.75)[0])

    def test_width_splits(self):
        self.assertIn((1,), width_splits(5))
        self.assertIn((0, 0), width_splits(18))
        self.assertIn((1, 0, 0), width_splits(23))
        self.assertEqual(width_splits(2), [])

    def test_crop_scales_to_the_reference_width(self):
        big = np.repeat(np.repeat(hud('78'), 2, axis=0), 2, axis=1)       # 128 폭 프레임
        self.assertEqual(crop_hp(big, (0.0, 0.0, 1.0, 1.0), 64).shape[1], 64)
        self.assertEqual(read_number(crop_hp(big, (0.0, 0.0, 1.0, 1.0), 64), DIGITS, 0.6, 0.75)[0], 78)


class StabilizerTest(unittest.TestCase):
    def test_two_agreeing_reads_confirm(self):
        s = HpStabilizer(200, 3, 5)
        self.assertIsNone(s.feed(163))
        self.assertEqual(s.feed(163), 163)
        self.assertEqual(s.feed(125), 163)                  # 한 번은 확정하지 않는다
        self.assertEqual(s.feed(126), 126)                  # tol 안이면 같은 값으로 본다

    def test_none_breaks_the_pair_but_keeps_the_value(self):
        s = HpStabilizer(200, 3, 5)
        s.feed(90), s.feed(90)
        self.assertEqual(s.feed(None), 90)
        self.assertEqual(s.feed(156), 90)
        self.assertEqual(s.feed(None), 90)
        self.assertEqual(s.feed(156), 90)                   # 사이에 None이 끼면 짝이 아니다
        self.assertEqual(s.feed(156), 156)

    def test_out_of_range_and_dropped_digits_are_not_used(self):
        s = HpStabilizer(200, 3, 30)
        s.feed(112), s.feed(112)
        self.assertEqual([s.feed(1) for _ in range(8)], [112] * 8)   # 33차 157초 밝은 하늘 앞 '112' -> '1'(한 자리는 늘 거른다)
        self.assertEqual((s.feed(250), s.feed(250)), (112, 112))     # max_hp를 넘는다
        self.assertEqual((s.feed(12), s.feed(12)), (112, 112))       # 자리가 빠진 꼴
        self.assertEqual((s.feed(13), s.feed(13)), (112, 13))        # '13'은 '112' 안에 없다

    def test_a_real_drop_that_looks_like_dropped_digits_is_taken_after_repeated_reads(self):
        # 12-05 reviewer: 150 -> 15는 자리 빠짐과 같은 꼴이다. 같은 두 자리 읽기가 DROP_READS(5)번 잇따르면 받는다
        s = HpStabilizer(200, 3, 20)
        s.feed(150), s.feed(150)
        self.assertEqual([s.feed(15) for _ in range(5)], [150, 150, 150, 150, 15])
        s = HpStabilizer(200, 3, 20)
        s.feed(150), s.feed(150)
        self.assertEqual([s.feed(v) for v in (15, 15, None, 15, 15, 15)], [150] * 6)   # 사이에 끊기면 다시 센다

    def test_falling_reads_below_the_value_confirm_the_larger(self):
        # 35차 20261205-114609 목숨1: 131 확정 뒤 98·12·13이 짝이 안 맞아 22.42초 회복 탭까지 hp 131이었다
        s = HpStabilizer(200, 3, 20)
        s.feed(131), s.feed(131)
        self.assertEqual([s.feed(v) for v in (98, 12, 13)], [131, 98, 13])
        s = HpStabilizer(200, 3, 20)
        s.feed(180), s.feed(180)
        self.assertEqual([s.feed(v) for v in (150, 120, 95, 60)], [180, 150, 120, 95])   # 계속 떨어지면 한 읽기 늦게 따라간다

    def test_falling_rule_needs_two_reads_below_the_value_and_at_least_ten(self):
        s = HpStabilizer(200, 3, 20)
        s.feed(100), s.feed(100)
        self.assertEqual((s.feed(120), s.feed(60)), (100, 100))          # 하나가 확정값보다 크다
        self.assertEqual((s.feed(None), s.feed(50)), (100, 100))         # None이 끼면 짝이 아니다
        self.assertEqual((s.feed(5), s.feed(40)), (100, 100))            # 한 자리 읽기는 이 규칙에 쓰지 않는다
        self.assertEqual(s.feed(30), 40)
        s = HpStabilizer(200, 3, 20)
        self.assertEqual((s.feed(90), s.feed(60)), (None, None))         # 확정값이 없으면 쓰지 않는다

    def test_dropped_digit_reads_do_not_join_the_falling_pair(self):
        s = HpStabilizer(200, 3, 20)
        s.feed(150), s.feed(150)
        self.assertEqual((s.feed(90), s.feed(15), s.feed(80)), (150, 150, 150))   # '15'는 '150'의 자리 빠짐 꼴이라 짝을 끊는다
        self.assertEqual(s.feed(70), 80)

    def test_falling_rule_skips_a_pair_whose_smaller_read_is_digits_of_the_larger(self):
        # 12-05 reviewer: 150, 15에서 150을 확정하면 뒤따르는 진짜 15가 '150'의 자리 빠짐 꼴로 걸려 다섯 번째에야 받는다
        for hi, lo in ((150, 15), (120, 12)):
            with self.subTest(hi=hi):
                s = HpStabilizer(200, 3, 20)
                s.feed(200), s.feed(200)
                self.assertEqual([s.feed(v) for v in (hi, lo, lo)], [200, 200, lo])

    def test_falling_rule_leaves_dropped_digit_pairs_to_drop_reads(self):
        # 34차 20261205-113256 121.17·121.27초: 화면은 200인데 '20'으로 두 번 읽었다(둘 다 확정값보다 작고 10 이상)
        s = HpStabilizer(200, 3, 20)
        s.feed(200), s.feed(200)
        self.assertEqual([s.feed(v) for v in (20, 20, None, None, None, 200)], [200] * 6)
        s = HpStabilizer(200, 3, 20)
        s.feed(131), s.feed(131)
        self.assertEqual([s.feed(13) for _ in range(4)], [131] * 4)      # 131 -> 13도 DROP_READS(5)번째에야 받는다
        self.assertEqual(s.feed(13), 13)

    def test_stale_after_unconfirmed_reads(self):
        s = HpStabilizer(200, 3, 3)
        s.feed(70), s.feed(70)
        self.assertEqual((s.feed(None), s.feed(None)), (70, 70))
        self.assertIsNone(s.feed(None))

    def test_signals(self):
        fn = make_signals(SPEC, GAME)
        self.assertEqual(fn(hud('78')), {'hp_read': 78, 'hp': None, 'hp_frac': None})
        self.assertEqual(fn(hud('78')), {'hp_read': 78, 'hp': 78, 'hp_frac': 0.39})
        self.assertEqual(fn(np.zeros((29, 64, 3), np.uint8))['hp'], 78)


if __name__ == '__main__':
    unittest.main()
