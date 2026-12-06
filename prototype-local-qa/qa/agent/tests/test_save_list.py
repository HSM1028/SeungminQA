"""perception.save_list 단위 시험. 합성 그림과 가짜 OCR 대역만 쓴다(실제 프레임·Tesseract 없음).
시험: python -m unittest agent.tests.test_save_list"""
import unittest

import numpy as np

from agent.perception import save_list as S
from agent.perception.ocr import Word
from agent.perception.save_list import Row

TEAL = (0, 200, 200)          # RGB -> HSV (90, 255, 200)
HSV_LO = [80, 100, 100]
HSV_HI = [100, 255, 255]
TIME_RE = r'(\d{1,2})/(\d{1,2})/(\d{2}),?\s+(\d{1,2}):(\d{2})\s*([AaPp][Mm])'
NAME_PAT = r'^(AutoSave|ManualSave|QuickSave)-\d+$'


class FakeOcr:
    """read(image)가 정해진 글자를 돌려주는 대역. 받은 그림 모양을 적어 둔다."""

    def __init__(self, text=''):
        self.text = text
        self.shapes = []

    def read(self, image):
        self.shapes.append(image.shape)
        return self.text


def frame(h=100, w=200):
    return np.zeros((h, w, 3), dtype=np.uint8)


def W(text, conf, x0, y0, x1=None, y1=None):
    return Word(text, conf, x0, y0, x0 + 40 if x1 is None else x1, y0 + 14 if y1 is None else y1)


class TestCropAndRead(unittest.TestCase):
    def test_crop_uses_ratios(self):
        img = frame()
        img[25, 25] = (7, 7, 7)
        part = S.crop(img, [0.1, 0.2, 0.5, 0.6])
        self.assertEqual(part.shape, (40, 80, 3))
        self.assertEqual(int(part[5, 5, 0]), 7)

    def test_crop_clamps_and_empty(self):
        img = frame()
        self.assertEqual(S.crop(img, [-0.5, -0.5, 2.0, 2.0]).shape, (100, 200, 3))
        self.assertEqual(S.crop(img, [0.5, 0.5, 0.5, 0.9]).size, 0)
        self.assertEqual(S.crop(img, [0.6, 0.1, 0.4, 0.9]).size, 0)
        self.assertEqual(S.crop(img, [1.2, 1.2, 1.5, 1.5]).size, 0)

    def test_title_text_reads_cropped_region(self):
        ocr = FakeOcr('LOAD GAME')
        self.assertEqual(S.title_text(frame(), [0.25, 0.0, 0.75, 0.1], ocr), 'LOAD GAME')
        self.assertEqual(ocr.shapes, [(10, 100, 3)])

    def test_title_text_empty_region_does_not_read(self):
        ocr = FakeOcr('x')
        self.assertEqual(S.title_text(frame(), [0.5, 0.5, 0.5, 0.5], ocr), '')
        self.assertEqual(ocr.shapes, [])

    def test_item_text_centers_on_point(self):
        ocr = FakeOcr('load game')
        self.assertEqual(S.item_text(frame(), [0.5, 0.5], [0.2, 0.1], ocr), 'load game')
        self.assertEqual(ocr.shapes, [(10, 40, 3)])

    def test_item_text_near_edge_is_clipped(self):
        ocr = FakeOcr('a')
        S.item_text(frame(), [0.0, 0.5], [0.2, 0.1], ocr)
        self.assertEqual(ocr.shapes, [(10, 20, 3)])


class TestHsvFrac(unittest.TestCase):
    def setUp(self):
        self.img = frame(100, 100)
        self.img[20:40, :] = TEAL

    def test_fraction_of_rect(self):
        self.assertAlmostEqual(S.hsv_frac(self.img, [0, 0, 1, 1], HSV_LO, HSV_HI), 0.2)
        self.assertAlmostEqual(S.hsv_frac(self.img, [0, 0.2, 1, 0.4], HSV_LO, HSV_HI), 1.0)
        self.assertAlmostEqual(S.hsv_frac(self.img, [0, 0.5, 1, 1.0], HSV_LO, HSV_HI), 0.0)

    def test_other_hue_is_not_counted(self):
        red = frame(100, 100)
        red[:, :] = (200, 0, 0)
        self.assertEqual(S.hsv_frac(red, [0, 0, 1, 1], HSV_LO, HSV_HI), 0.0)

    def test_empty_rect_is_zero(self):
        self.assertEqual(S.hsv_frac(self.img, [0.5, 0.5, 0.5, 0.5], HSV_LO, HSV_HI), 0.0)

    def test_stats_give_the_same_fraction_and_the_vertical_center(self):
        frac, cy = S.hsv_stats(self.img, [0, 0, 1, 1], HSV_LO, HSV_HI)
        self.assertAlmostEqual(frac, 0.2)
        self.assertAlmostEqual(cy, 0.30)                       # 줄 20~39의 중심은 y 30 px = 0.30
        frac, cy = S.hsv_stats(self.img, [0, 0, 1, 0.3], HSV_LO, HSV_HI)   # 잘린 영역 안의 화소만: 줄 20~29
        self.assertAlmostEqual(frac, 10 / 30)
        self.assertAlmostEqual(cy, 0.25)                       # 프레임 대비 비율이다(잘린 영역 기준이 아니다)

    def test_stats_without_pixels_or_with_an_empty_rect_have_no_center(self):
        self.assertEqual(S.hsv_stats(self.img, [0, 0.5, 1, 1.0], HSV_LO, HSV_HI), (0.0, None))
        self.assertEqual(S.hsv_stats(self.img, [0.5, 0.5, 0.5, 0.5], HSV_LO, HSV_HI), (0.0, None))


class TestParseWhen(unittest.TestCase):
    def test_pm_screen_format(self):
        self.assertEqual(S.parse_when('12/4/26, 12:22 PM', TIME_RE), (2026, 12, 4, 12, 22))

    def test_noon_and_midnight(self):
        self.assertEqual(S.parse_when('12/4/26, 12:05 AM', TIME_RE), (2026, 12, 4, 0, 5))
        self.assertEqual(S.parse_when('12/4/26, 12:00 PM', TIME_RE), (2026, 12, 4, 12, 0))

    def test_afternoon_hour_is_24h(self):
        self.assertEqual(S.parse_when('12/3/26, 6:04 PM', TIME_RE), (2026, 12, 3, 18, 4))
        self.assertEqual(S.parse_when('1/9/27, 1:07 AM', TIME_RE), (2027, 1, 9, 1, 7))

    def test_found_inside_longer_text(self):
        self.assertEqual(S.parse_when('Latest save 12/4/26, 12:22 AM', TIME_RE), (2026, 12, 4, 0, 22))

    def test_unreadable_is_none(self):
        self.assertIsNone(S.parse_when('', TIME_RE))
        self.assertIsNone(S.parse_when('garbled', TIME_RE))
        self.assertIsNone(S.parse_when('12/4/26', TIME_RE))
        self.assertIsNone(S.parse_when(None, TIME_RE))

    def test_impossible_values_are_none(self):
        self.assertIsNone(S.parse_when('13/4/26, 12:22 PM', TIME_RE))
        self.assertIsNone(S.parse_when('2/30/26, 12:22 PM', TIME_RE))
        self.assertIsNone(S.parse_when('12/4/26, 13:22 PM', TIME_RE))
        self.assertIsNone(S.parse_when('12/4/26, 0:22 PM', TIME_RE))
        self.assertIsNone(S.parse_when('12/4/26, 12:60 PM', TIME_RE))

    def test_regex_without_enough_groups_is_none(self):
        self.assertIsNone(S.parse_when('12/4/26', r'\d+/\d+/\d+'))


class TestParseCliWhen(unittest.TestCase):
    def test_iso_24h(self):
        self.assertEqual(S.parse_cli_when('2026-12-04 12:22'), (2026, 12, 4, 12, 22))
        self.assertEqual(S.parse_cli_when('2026-12-04 00:05'), (2026, 12, 4, 0, 5))
        self.assertEqual(S.parse_cli_when('  2026-12-04 18:04 '), (2026, 12, 4, 18, 4))

    def test_screen_format(self):
        self.assertEqual(S.parse_cli_when('12/4/26, 12:22 PM'), (2026, 12, 4, 12, 22))
        self.assertEqual(S.parse_cli_when('12/4/26, 12:22 AM'), (2026, 12, 4, 0, 22))
        self.assertEqual(S.parse_cli_when('12/3/26, 6:04 PM'), (2026, 12, 3, 18, 4))

    def test_errors(self):
        for bad in ['', 'garbled', '2026-12-04', '2026-12-04 24:00', '2026-13-01 10:00', '2026-02-30 10:00',
                    '2026-12-04 10:60', '12/4/26, 13:00 PM', '12/4/26', 'x 12/4/26, 12:22 PM', None]:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    S.parse_cli_when(bad)


class TestParseRows(unittest.TestCase):
    SHAPE = (720, 1280, 3)
    RECT = [0.19, 0.2, 0.81, 0.87]          # 위쪽 y 144px

    def words(self):
        return [
            # 그룹 머리: 이름 낱말이 없으니 제외
            W('Latest', 90, 400, 0), W('save', 90, 450, 0), W('12/4/26,', 90, 500, 0),
            W('12:22', 90, 560, 0), W('AM', 90, 620, 0),
            # 행 1: 시각 낱말이 이름보다 1px 위에 있어도 같은 줄
            W('Coastview', 80, 100, 71), W('Level', 30, 200, 71), W('19', 30, 250, 71),
            W('AutoSave-9', 95, 560, 71), W('12/4/26,', 91, 640, 69), W('12:22', 85, 700, 69),
            W('AM', 93, 760, 69),
            # 행 2
            W('AutoSave-8', 97, 560, 143), W('12/4/26,', 96, 640, 143), W('12:17', 94, 700, 143),
            W('AM', 90, 760, 143),
            # 행 3: 시각을 못 읽음
            W('ManualSave-21', 88, 540, 216), W('xx', 40, 700, 216),
        ]

    def parse(self, words=None, pattern=NAME_PAT):
        words = self.words() if words is None else words
        return S.parse_rows(words, self.RECT, self.SHAPE, pattern, TIME_RE)

    def test_rows_in_order_without_group_header(self):
        rows = self.parse()
        self.assertEqual([r.name for r in rows], ['AutoSave-9', 'AutoSave-8', 'ManualSave-21'])

    def test_input_order_does_not_matter(self):
        words = self.words()
        rows = self.parse(list(reversed(words)))
        self.assertEqual(rows, self.parse(words))

    def test_when_and_conf(self):
        a, b, c = self.parse()
        self.assertEqual(a.when, (2026, 12, 4, 0, 22))
        self.assertEqual(a.name_conf, 95)
        self.assertEqual(a.time_conf, 85)           # 시각에 걸친 낱말(91·85·93)의 최솟값. Level·19(30)는 아님
        self.assertEqual(b.when, (2026, 12, 4, 0, 17))
        self.assertEqual(b.time_conf, 90)
        self.assertEqual((c.when, c.time_conf, c.name_conf), (None, 0.0, 88))

    def test_y_is_row_center_ratio_of_frame(self):
        a, b, _c = self.parse()
        self.assertAlmostEqual(a.y, (144 + (69 + 85) / 2) / 720)
        self.assertAlmostEqual(b.y, (144 + (143 + 157) / 2) / 720)

    def test_name_pattern_filters_tokens(self):
        rows = self.parse(pattern=r'^ManualSave-\d+$')
        self.assertEqual([r.name for r in rows], ['ManualSave-21'])

    def test_name_token_is_stripped(self):
        rows = self.parse([W(' ManualSave-21 ', 90, 540, 10), W('12/4/26,', 90, 640, 10),
                           W('12:22', 90, 700, 10), W('PM', 90, 760, 10)], pattern=r'^ManualSave-\d+$')
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].name, 'ManualSave-21')
        self.assertEqual(rows[0].when, (2026, 12, 4, 12, 22))

    # ---- 이름이 쪼개진 줄: 이름 낱말 바로 오른쪽이 숫자로 시작하고 시각의 일부가 아니면 그 줄은 행이 아니다

    MANUAL = r'^ManualSave-\d+$'

    @staticmethod
    def time_words(y0=10, x0=640):
        return [W('12/4/26,', 90, x0, y0), W('12:22', 90, x0 + 60, y0), W('PM', 90, x0 + 120, y0)]

    def test_a_split_name_is_not_a_row(self):
        # OCR이 ManualSave-21을 'ManualSave-2' + '1'로 나눴다: 앞 조각만으로 name_pattern이 맞지만 행으로 치지 않는다
        words = [W('ManualSave-2', 90, 540, 10), W('1', 90, 625, 10)] + self.time_words()
        self.assertEqual(self.parse(words, pattern=self.MANUAL), [])

    def test_a_split_name_with_misread_or_glued_pieces_is_rejected(self):
        # 조각 '1'을 글자로 읽었거나, 구두점이 붙었거나, 시각 낱말에 붙은 경우(U3d 리뷰 P3-1)
        for piece in ('l', 'I', '|', '-1', '.1', "'1"):
            with self.subTest(piece=piece):
                words = [W('ManualSave-2', 90, 540, 10), W(piece, 90, 625, 10)] + self.time_words()
                self.assertEqual(self.parse(words, pattern=self.MANUAL), [])
        glued = [W('ManualSave-2', 90, 540, 10), W('112/4/26,', 90, 625, 10),
                 W('12:22', 90, 700, 10), W('PM', 90, 760, 10)]
        self.assertEqual(self.parse(glued, pattern=self.MANUAL), [])

    def test_a_split_name_never_gives_a_unique_save(self):
        # 대상은 ManualSave-2(조각과 같은 이름·같은 시각): 조각을 행으로 쳤다면 unique가 나와 클릭했을 것이다
        words = [W('ManualSave-2', 90, 540, 10), W('1', 90, 625, 10)] + self.time_words()
        rows = self.parse(words, pattern=self.MANUAL)
        self.assertEqual(S.find_save(rows, 'ManualSave-2', (2026, 12, 4, 12, 22), 80)[0], 'none')

    def test_a_split_name_with_spaces_or_other_digits_is_rejected_too(self):
        for piece in ('1', '12', ' 7 ', '1x', '9,'):
            with self.subTest(piece=piece):
                words = [W('ManualSave-3', 90, 540, 10), W(piece, 90, 625, 10)] + self.time_words()
                self.assertEqual(self.parse(words, pattern=self.MANUAL), [])

    def test_a_whole_name_followed_by_its_time_is_unaffected(self):
        words = [W('ManualSave-21', 90, 540, 10)] + self.time_words()
        rows = self.parse(words, pattern=self.MANUAL)
        self.assertEqual([(r.name, r.when) for r in rows], [('ManualSave-21', (2026, 12, 4, 12, 22))])

    def test_a_time_that_starts_with_a_digit_is_not_a_split_name(self):
        # 오른쪽 낱말 '12/4/26,'는 숫자로 시작하지만 time_regex 일치의 일부라 정상 줄이다. 시각 값이 틀린 날짜(13월)여도 줄은 남고 when만 None이다
        bad = [W('13/4/26,', 90, 640, 10), W('12:22', 90, 700, 10), W('PM', 90, 760, 10)]
        rows = self.parse([W('ManualSave-21', 90, 540, 10)] + bad, pattern=self.MANUAL)
        self.assertEqual([(r.name, r.when) for r in rows], [('ManualSave-21', None)])

    def test_a_time_with_a_wide_gap_after_the_name_is_still_a_time(self):
        # 이름과 시각 사이가 멀어도('12/4/26,' '12:22' 'PM' 세 낱말) 첫 낱말이 시각 일치에 걸리면 쪼개짐이 아니다
        words = [W('ManualSave-21', 90, 540, 10), W('12/4/26,', 90, 800, 10), W('12:22', 90, 880, 10), W('PM', 90, 940, 10)]
        self.assertEqual(len(self.parse(words, pattern=self.MANUAL)), 1)

    def test_a_digit_word_after_the_name_that_cannot_be_confirmed_as_time_drops_the_line(self):
        # 시각을 알아볼 수 없게 깨진 줄('12/4/26' 하나뿐): 쪼개진 이름인지 시각인지 확인할 수 없으니 행이 아니다
        words = [W('ManualSave-21', 90, 540, 10), W('12/4/26', 90, 640, 10)]
        self.assertEqual(self.parse(words, pattern=self.MANUAL), [])

    def test_a_non_digit_word_after_the_name_keeps_the_line_even_without_a_time(self):
        rows = self.parse([W('ManualSave-21', 90, 540, 10), W('xx', 40, 700, 10)], pattern=self.MANUAL)
        self.assertEqual([(r.name, r.when, r.time_conf) for r in rows], [('ManualSave-21', None, 0.0)])

    def test_digit_words_left_of_the_name_do_not_matter(self):
        words = [W('19', 30, 400, 10), W('ManualSave-21', 90, 540, 10)] + self.time_words()
        self.assertEqual(len(self.parse(words, pattern=self.MANUAL)), 1)

    def test_only_the_split_line_is_dropped_other_rows_stay(self):
        words = ([W('ManualSave-2', 90, 540, 10), W('1', 90, 625, 10)] + self.time_words()
                 + [W('ManualSave-30', 90, 540, 100)] + self.time_words(100))
        rows = self.parse(words, pattern=self.MANUAL)
        self.assertEqual([r.name for r in rows], ['ManualSave-30'])

    def test_no_words_no_rows(self):
        self.assertEqual(self.parse([]), [])

    def test_two_rows_with_close_y_stay_apart(self):
        rows = self.parse([W('ManualSave-1', 90, 540, 10), W('ManualSave-2', 90, 540, 60)],
                          pattern=r'^ManualSave-\d+$')
        self.assertEqual([r.name for r in rows], ['ManualSave-1', 'ManualSave-2'])


def row(name, when, name_conf=95.0, time_conf=90.0, y=0.3):
    return Row(name, name_conf, when, time_conf, y)


class TestFindSave(unittest.TestCase):
    WHEN = (2026, 12, 4, 12, 22)

    def rows(self):
        return [row('ManualSave-27', self.WHEN, y=0.3), row('ManualSave-21', self.WHEN, y=0.4),
                row('AutoSave-9', (2026, 12, 4, 0, 22), y=0.5)]

    def test_unique(self):
        status, r = S.find_save(self.rows(), 'ManualSave-21', self.WHEN, 80)
        self.assertEqual(status, 'unique')
        self.assertEqual(r.y, 0.4)

    def test_none_when_name_absent(self):
        self.assertEqual(S.find_save(self.rows(), 'ManualSave-22', self.WHEN, 80), ('none', None))
        self.assertEqual(S.find_save([], 'ManualSave-21', self.WHEN, 80), ('none', None))

    def test_one_digit_off_is_not_a_match(self):
        rows = [row('ManualSave-27', self.WHEN)]
        self.assertEqual(S.find_save(rows, 'ManualSave-21', self.WHEN, 80), ('none', None))
        rows = [row('ManualSave-21', self.WHEN)]
        self.assertEqual(S.find_save(rows, 'ManualSave-27', self.WHEN, 80), ('none', None))

    def test_one_minute_difference_is_not_a_match(self):
        for minute in (21, 23):
            with self.subTest(minute=minute):
                rows = [row('ManualSave-21', (2026, 12, 4, 12, minute))]
                self.assertEqual(S.find_save(rows, 'ManualSave-21', self.WHEN, 80), ('none', None))

    def test_unreadable_time_is_not_a_match(self):
        rows = [row('ManualSave-21', None, time_conf=0.0)]
        self.assertEqual(S.find_save(rows, 'ManualSave-21', self.WHEN, 80), ('none', None))

    def test_name_normalized_for_case_and_spaces(self):
        rows = [row('manualsave-21', self.WHEN)]
        self.assertEqual(S.find_save(rows, 'Manual Save-21', self.WHEN, 80)[0], 'unique')

    def test_ambiguous_when_two_lines_match(self):
        rows = [row('ManualSave-21', self.WHEN, y=0.3), row('ManualSave-21', self.WHEN, y=0.5)]
        self.assertEqual(S.find_save(rows, 'ManualSave-21', self.WHEN, 80), ('ambiguous', None))

    def test_low_conf_uses_min_of_name_and_time(self):
        rows = [row('ManualSave-21', self.WHEN, name_conf=95, time_conf=70)]
        status, r = S.find_save(rows, 'ManualSave-21', self.WHEN, 80)
        self.assertEqual(status, 'low_conf')
        self.assertIs(r, rows[0])
        rows = [row('ManualSave-21', self.WHEN, name_conf=60, time_conf=99)]
        self.assertEqual(S.find_save(rows, 'ManualSave-21', self.WHEN, 80)[0], 'low_conf')
        rows = [row('ManualSave-21', self.WHEN, name_conf=80, time_conf=80)]
        self.assertEqual(S.find_save(rows, 'ManualSave-21', self.WHEN, 80)[0], 'unique')


class TestHighlightedRow(unittest.TestCase):
    RECT = [0.19, 0.2, 0.81, 0.87]

    def spec(self, **kw):
        s = {'rect': self.RECT, 'row_h': 0.1, 'hsv_lo': HSV_LO, 'hsv_hi': HSV_HI, 'min_frac': 0.04, 'margin': 0.5}
        s.update(kw)
        return s

    def rows(self):
        return [row('A', None, y=0.3), row('B', None, y=0.5), row('C', None, y=0.7)]

    def painted(self, *bands):
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        for y0, y1 in bands:
            img[y0:y1, 243:1037] = TEAL
        return img

    def test_returns_row_with_most_teal(self):
        r = S.highlighted_row(self.painted((330, 390)), self.rows(), self.spec())
        self.assertEqual(r.name, 'B')

    def test_below_min_frac_is_none(self):
        self.assertIsNone(S.highlighted_row(self.painted((356, 358)), self.rows(), self.spec()))
        self.assertIsNone(S.highlighted_row(self.painted(), self.rows(), self.spec()))

    def test_tie_is_none(self):
        img = self.painted((180, 252), (468, 540))        # 행 A와 C 띠를 똑같이
        self.assertIsNone(S.highlighted_row(img, [self.rows()[0], self.rows()[2]], self.spec()))

    def test_no_rows_is_none(self):
        self.assertIsNone(S.highlighted_row(self.painted((330, 390)), [], self.spec()))

    def test_y_offset_moves_band(self):
        img = self.painted((404, 432))                     # 행 B 중심(0.5=360px)보다 0.08(57.6 px) 아래의 띠 하나(row_h 0.04 = 28.8 px)
        self.assertIsNone(S.highlighted_row(img, [self.rows()[1]], self.spec(row_h=0.04)))
        r = S.highlighted_row(img, [self.rows()[1]], self.spec(row_h=0.04, y_offset=0.08))
        self.assertEqual(r.name, 'B')

    # ---- 모든 줄(이름 패턴 밖·못 읽은 줄 포함)을 비교한다

    def test_row_band_scores_cover_every_line_of_the_list(self):
        img = self.painted((324, 396))                     # 대상 줄(y 0.5)의 띠 하나
        scores = S.row_band_scores(img, self.spec(), anchor=0.5)
        self.assertEqual(len(scores), 7)                   # 0.2 ~ 0.8, 간격 0.1(목록 사각형 세로 0.2~0.87 안의 줄 전부)
        for (y, s), want_y in zip(scores, (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)):
            self.assertAlmostEqual(y, want_y)
        self.assertAlmostEqual(dict((round(y, 3), s) for y, s in scores)[0.5], 1.0)
        self.assertEqual(sum(1 for _y, s in scores if s > 0), 1)

    def test_row_band_scores_without_anchor_start_at_the_top_of_the_list(self):
        scores = S.row_band_scores(self.painted(), self.spec())
        self.assertEqual(len(scores), 7)
        self.assertAlmostEqual(scores[0][0], 0.25)         # 첫 줄의 띠(0.2~0.3)가 목록 맨 위에 붙는다
        self.assertAlmostEqual(scores[-1][0], 0.85)
        off = S.row_band_scores(self.painted(), self.spec(y_offset=-0.025))
        self.assertAlmostEqual(off[0][0], 0.275)           # 줄 y는 띠 중심 - y_offset

    def test_target_alone_is_accepted(self):
        img = self.painted((324, 396))
        self.assertTrue(S.highlighted_target(img, self.rows()[1], self.spec()))
        self.assertTrue(S.highlighted_target(img, 0.5, self.spec()))        # y 숫자도 받는다
        self.assertEqual(S.highlighted_row(img, self.rows(), self.spec()).name, 'B')

    def test_highlight_on_the_unread_line_below_the_target_is_not_the_target(self):
        # 대상 B 바로 아래 줄(y 0.6, AutoSave 같은 줄이라 rows에 없다)만 강조됐다
        img = self.painted((396, 468))
        rows = [self.rows()[1]]
        self.assertFalse(S.highlighted_target(img, rows[0], self.spec()))
        self.assertIsNone(S.highlighted_row(img, rows, self.spec()))

    def test_highlight_on_an_unnamed_line_is_not_accepted_for_any_row(self):
        img = self.painted((252, 324))                     # y 0.4: A(0.3)·B(0.5) 사이 이름을 못 읽은 줄
        self.assertIsNone(S.highlighted_row(img, self.rows(), self.spec()))

    def test_target_plus_neighbour_with_similar_score_is_rejected(self):
        img = self.painted((324, 396), (396, 468))         # 대상과 아래 줄이 똑같이 강조
        self.assertFalse(S.highlighted_target(img, self.rows()[1], self.spec()))
        img = self.painted((324, 396), (396, 450))         # 아래 줄 점수 0.75: 대상(1.0)과 차이 0.25 < margin 0.5
        self.assertFalse(S.highlighted_target(img, self.rows()[1], self.spec()))
        self.assertIsNone(S.highlighted_row(img, self.rows(), self.spec()))

    def test_neighbour_far_below_the_target_is_tolerated(self):
        img = self.painted((324, 396), (396, 417))         # 아래 줄 점수 약 0.29: 차이 0.71 >= 0.5
        self.assertTrue(S.highlighted_target(img, self.rows()[1], self.spec()))

    def test_margin_comes_from_the_spec(self):
        img = self.painted((324, 396), (396, 450))         # 점수 1.0 대 0.75
        self.assertTrue(S.highlighted_target(img, self.rows()[1], self.spec(margin=0.2)))
        self.assertFalse(S.highlighted_target(img, self.rows()[1], self.spec(margin=0.3)))

    def test_half_row_shifted_highlight_is_rejected(self):
        img = self.painted((360, 432))                     # 대상 띠(324~396)와 아래 줄 띠(396~468)에 반씩 걸친 강조
        self.assertFalse(S.highlighted_target(img, self.rows()[1], self.spec()))
        self.assertIsNone(S.highlighted_row(img, self.rows(), self.spec()))

    def test_target_below_min_frac_is_rejected_even_without_other_scores(self):
        self.assertFalse(S.highlighted_target(self.painted((356, 358)), self.rows()[1], self.spec()))
        self.assertFalse(S.highlighted_target(self.painted(), self.rows()[1], self.spec()))


class TestRowStrip(unittest.TestCase):
    """줄 띠(회색조 64x16)와 평균 절대 차이: OCR 없이 '그 줄에 무엇이 그려졌는가'를 비교한다."""
    SPEC = {'rect': [0.19, 0.2, 0.81, 0.87], 'row_h': 0.1}        # 줄 y 0.5의 띠: y 324~396, x 243~1037

    @staticmethod
    def image(bg=None, blocks=()):
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        if bg is not None:
            img[324:396, 243:1037] = bg
        for x0, x1, y0, y1 in blocks:
            img[y0:y1, x0:x1] = 255
        return img

    def test_shape_dtype_and_range(self):
        strip = S.row_strip(self.image(blocks=[(300, 700, 340, 370)]), self.SPEC, 0.5)
        self.assertEqual(strip.shape, (16, 64))
        self.assertEqual(strip.dtype, np.float32)
        self.assertTrue(0.0 <= float(strip.min()) and float(strip.max()) <= 1.0)
        self.assertEqual(S.STRIP_SIZE, (64, 16))

    def test_blank_and_white_bands(self):
        self.assertEqual(float(S.row_strip(self.image(), self.SPEC, 0.5).max()), 0.0)
        white = S.row_strip(self.image(bg=(255, 255, 255)), self.SPEC, 0.5)
        self.assertAlmostEqual(float(white.min()), 1.0, places=5)

    def test_identical_pictures_have_zero_difference(self):
        a = S.row_strip(self.image(bg=(0, 90, 90), blocks=[(300, 700, 340, 370)]), self.SPEC, 0.5)
        b = S.row_strip(self.image(bg=(0, 90, 90), blocks=[(300, 700, 340, 370)]), self.SPEC, 0.5)
        self.assertEqual(S.strip_diff(a, b), 0.0)

    def test_text_shape_change_under_the_same_highlight_color_is_a_large_difference(self):
        a = S.row_strip(self.image(bg=(0, 90, 90), blocks=[(300, 700, 340, 370)]), self.SPEC, 0.5)
        b = S.row_strip(self.image(bg=(0, 90, 90), blocks=[(700, 1100, 340, 370)]), self.SPEC, 0.5)
        self.assertGreater(S.strip_diff(a, b), 0.06)

    def test_list_moved_by_one_row_is_a_large_difference(self):
        # 한 칸(row_h = 72 px) 올라가면 같은 y 띠에 아래 줄의 글자가 온다
        before = self.image(bg=(0, 90, 90), blocks=[(300, 700, 340, 370), (700, 1100, 412, 442)])
        after = self.image(bg=(0, 90, 90), blocks=[(300, 700, 268, 298), (700, 1100, 340, 370)])
        self.assertGreater(S.strip_diff(S.row_strip(before, self.SPEC, 0.5), S.row_strip(after, self.SPEC, 0.5)), 0.06)

    def test_tiny_change_is_below_the_threshold(self):
        a = S.row_strip(self.image(bg=(0, 90, 90), blocks=[(300, 700, 340, 370)]), self.SPEC, 0.5)
        b = S.row_strip(self.image(bg=(0, 90, 90), blocks=[(300, 700, 340, 370), (900, 905, 345, 350)]), self.SPEC, 0.5)
        self.assertGreater(S.strip_diff(a, b), 0.0)
        self.assertLess(S.strip_diff(a, b), 0.01)

    def test_other_lines_do_not_leak_into_the_band(self):
        a = S.row_strip(self.image(blocks=[(300, 700, 340, 370)]), self.SPEC, 0.5)
        b = S.row_strip(self.image(blocks=[(300, 700, 340, 370), (300, 700, 410, 440), (300, 700, 250, 280)]), self.SPEC, 0.5)
        self.assertEqual(S.strip_diff(a, b), 0.0)              # 띠(324~396) 밖의 글자는 영향이 없다

    def test_y_offset_moves_the_band(self):
        img = self.image(blocks=[(300, 900, 400, 440)])        # y 0.5 + 0.08(57.6 px) 아래 띠(381~454) 안
        plain = S.row_strip(img, self.SPEC, 0.5)
        shifted = S.row_strip(img, {**self.SPEC, 'y_offset': 0.08}, 0.5)
        self.assertEqual(float(plain.max()), 0.0)
        self.assertGreater(float(shifted.mean()), 0.1)

    def test_empty_region_is_none(self):
        self.assertIsNone(S.row_strip(self.image(), self.SPEC, 2.0))
        self.assertIsNone(S.row_strip(self.image(), {**self.SPEC, 'rect': [0.5, 0.2, 0.5, 0.8]}, 0.5))

    def test_missing_or_mismatched_strips_count_as_different(self):
        a = S.row_strip(self.image(), self.SPEC, 0.5)
        self.assertEqual(S.strip_diff(None, a), 1.0)
        self.assertEqual(S.strip_diff(a, None), 1.0)
        self.assertEqual(S.strip_diff(a, np.zeros((8, 8), dtype=np.float32)), 1.0)

    def test_rect_strip_is_the_same_reduction_for_any_rect(self):
        img = self.image(blocks=[(300, 700, 340, 370)])
        a = S.rect_strip(img, [0.19, 0.45, 0.81, 0.55])        # 줄 y 0.5의 띠(y 324~396, x 243~1037)와 같은 영역
        self.assertEqual(a.shape, (16, 64))
        self.assertEqual(S.strip_diff(a, S.row_strip(img, self.SPEC, 0.5)), 0.0)
        self.assertIsNone(S.rect_strip(img, [0.5, 0.5, 0.5, 0.9]))
        self.assertIsNone(S.rect_strip(img, [0.2, 1.5, 0.8, 1.9]))


class TestStripNeighborMin(unittest.TestCase):
    """대상 띠와 위·아래 이웃 띠의 차이 최솟값(자기 보정). 띠(row_h 0.1 = 72 px): 위 252~324, 대상 324~396, 아래 396~468, x 243~1037."""
    SPEC = TestRowStrip.SPEC
    UP, TARGET, DOWN = 268, 340, 412                           # 각 띠 안 같은 높이(띠 윗선 + 16)의 글자 시작 y

    @classmethod
    def image(cls, widths=(200, 200, 200), highlight_target=False):
        """위·대상·아래 줄에 x 300부터 widths만큼 긴 글자 덩어리(높이 30)를 그린다."""
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        if highlight_target:
            img[324:396, 243:1037] = (0, 90, 90)
        for y, w in zip((cls.UP, cls.TARGET, cls.DOWN), widths):
            img[y:y + 30, 300:300 + w] = 255
        return img

    def test_identical_neighbors_give_zero(self):
        self.assertEqual(S.strip_neighbor_min(self.image(), self.SPEC, 0.5), 0.0)

    def test_it_is_the_smallest_of_the_three_pair_differences(self):
        # 글자 길이 위 300·대상 200·아래 500: (대상,위) 100px 차, (대상,아래) 300px 차, (위,아래) 200px 차 -> 가장 작은 (대상,위)
        m = S.strip_neighbor_min(self.image(widths=(300, 200, 500)), self.SPEC, 0.5)
        self.assertGreater(m, 0.04)
        self.assertLess(m, 0.07)                                # 100*30 / (794*72) = 0.0525
        pair = lambda a, b: S.strip_diff(S.row_strip(self.image(widths=(300, 200, 500)), self.SPEC, a),
                                         S.row_strip(self.image(widths=(300, 200, 500)), self.SPEC, b))
        self.assertAlmostEqual(m, min(pair(0.5, 0.4), pair(0.5, 0.6), pair(0.4, 0.6)), places=6)

    def test_the_highlight_color_of_the_target_does_not_make_neighbors_look_different(self):
        # 대상 띠만 강조 색이면 (대상,이웃) 차이는 크지만 강조 없는 두 이웃끼리는 같다: 최솟값은 0(구분 불가)
        img = self.image(highlight_target=True)
        self.assertGreater(S.strip_diff(S.row_strip(img, self.SPEC, 0.5), S.row_strip(img, self.SPEC, 0.6)), 0.05)
        self.assertEqual(S.strip_neighbor_min(img, self.SPEC, 0.5), 0.0)

    def test_bands_outside_the_frame_are_left_out(self):
        img = self.image()
        # y 0.06: 위 띠가 프레임 위로 나간다 -> (대상, 아래) 한 쌍만 남아 값이 나온다
        self.assertIsNotNone(S.strip_neighbor_min(img, self.SPEC, 0.06))
        # y 0.03: 대상 띠와 위 띠가 모두 프레임 밖으로 걸친다 -> 비교할 쌍이 없어 None
        self.assertIsNone(S.strip_neighbor_min(img, self.SPEC, 0.03))
        self.assertIsNone(S.strip_neighbor_min(img, self.SPEC, 2.0))

    def test_y_offset_is_applied_to_all_three_bands(self):
        spec = {**self.SPEC, 'y_offset': 0.08}                  # 줄 y 0.5의 띠가 381~453, 위 309~381, 아래 453~525
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        img[330:360, 300:800] = 255                             # 위 띠 안에만 글자(대상·아래 띠는 비어 있다)
        pair = lambda a, b: S.strip_diff(S.row_strip(img, spec, a), S.row_strip(img, spec, b))
        self.assertGreater(pair(0.5, 0.4), 0.0)
        self.assertEqual(S.strip_neighbor_min(img, spec, 0.5), min(pair(0.5, 0.4), pair(0.5, 0.6), pair(0.4, 0.6)))
        self.assertEqual(S.strip_neighbor_min(img, spec, 0.5), 0.0)       # (대상, 아래)는 둘 다 비어 있어 0


class TestTitleAndEntry(unittest.TestCase):
    FORBID = ['save']

    def test_load_title(self):
        self.assertTrue(S.is_load_title('LOAD GAME', self.FORBID))
        self.assertTrue(S.is_load_title('  Load  Game ', self.FORBID))
        self.assertTrue(S.is_load_title('L0AD GAME', self.FORBID))        # 한 글자 오독

    def test_other_titles_are_false(self):
        for text in ['SAVE GAME', 'save game', 'NEW GAME', '', 'LOAD GAME SAVE', 'load game save', 'SETTINGS']:
            with self.subTest(text=text):
                self.assertFalse(S.is_load_title(text, self.FORBID))

    def test_no_forbid_words(self):
        self.assertTrue(S.is_load_title('load game save', []))

    def test_menu_entry(self):
        self.assertTrue(S.is_menu_entry('LOAD GAME', 'load game'))
        self.assertTrue(S.is_menu_entry('LOAD GAMF', 'load game'))
        self.assertFalse(S.is_menu_entry('SAVE GAME', 'load game'))
        self.assertFalse(S.is_menu_entry('NEW GAME', 'load game'))
        self.assertFalse(S.is_menu_entry('', 'load game'))


if __name__ == '__main__':
    unittest.main()
