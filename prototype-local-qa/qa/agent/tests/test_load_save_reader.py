"""세이브 불러오기 reader 래퍼·요청 검사·dry 확인 시험(U5). 게임·Tesseract 없이 가짜 OCR로 돈다.
시험: python -m unittest agent.tests.test_load_save_reader"""
import unittest

import numpy as np

from agent.contracts import Frame
from agent.perception.ocr import Word
from agent.runtime.load_save import LoadSaveRequest
from agent.runtime.load_save_reader import SaveListReader, build_reader, build_request, dry_check
from agent.runtime.session import QA_DIR
from agent.world.gamecard import GameCard

SPEC = {
    'name_pattern': r'^ManualSave-\d+$',
    'time_regex': r'(\d{1,2})/(\d{1,2})/(\d{2}),?\s+(\d{1,2}):(\d{2})\s*([AaPp][Mm])',
    'start_states': ['pause_menu', 'main_menu'],
    'start_min_conf': 0.9,
    'start_stable_reads': 3,
    'entries': {
        'pause_menu': {'point': [0.13, 0.515], 'rect': [0.097, 0.5, 0.166, 0.531], 'text': 'load game',
                       'neighbors': ['save game']},
        'main_menu': {'point': [0.13, 0.506], 'rect': [0.097, 0.49, 0.166, 0.521], 'text': 'load game',
                      'neighbors': ['new game']},
    },
    'neighbor_rects': {'pause_menu': [[0.097, 0.443, 0.166, 0.474], [0.097, 0.557, 0.166, 0.588]],
                       'main_menu': [[0.097, 0.437, 0.166, 0.468], [0.097, 0.54, 0.166, 0.571]]},
    'entry_y_tol': 0.006,
    'frame_size': {'w': 1280, 'h': 720, 'tol': 0.03},
    'highlight': {'hsv_lo': [80, 80, 30], 'hsv_hi': [110, 255, 140], 'min_frac': 0.15, 'margin': 0.5, 'y_offset': -0.025},
    'menu_highlight': {'hsv_lo': [15, 120, 150], 'hsv_hi': [40, 255, 255], 'min_frac': 0.08},
    'title': {'rect': [0.473, 0.024, 0.555, 0.066], 'text': 'load game', 'forbid': ['save']},
    'list': {'rect': [0.197, 0.228, 0.797, 0.835], 'row_h': 0.102, 'click_x': 0.5, 'neutral_point': [0.06, 0.5]},
}


class FakeOcr:
    """read(image) -> 정해진 글자, read_words(image, psm) -> 정해진 낱말. 받은 그림 크기를 남긴다."""

    def __init__(self, text='', words=()):
        self.text = text
        self.words = list(words)
        self.read_shapes = []
        self.word_shapes = []

    def read(self, image):
        self.read_shapes.append(image.shape[:2])
        return self.text

    def read_words(self, image, psm=6):
        self.word_shapes.append(image.shape[:2])
        return list(self.words)


def line(name, when, y0, conf=95.0):
    """이름 낱말 하나와 시각 낱말 세 개가 한 줄(y0~y0+20)에 있는 낱말들(목록 잘라낸 그림 기준 픽셀)."""
    x = 100
    out = [Word(name, conf, x, y0, x + 100, y0 + 20)]
    for i, text in enumerate(when.split()):
        out.append(Word(text, 90.0, 300 + 70 * i, y0, 360 + 70 * i, y0 + 20))
    return out


def blank():
    return np.zeros((720, 1280, 3), dtype=np.uint8)


def paint_highlight(frame, y0, y1):
    """청록 어두운 띠(카드 highlight 범위 안): RGB (0, 90, 90) = HSV (90, 255, 90)."""
    frame[y0:y1, 252:1020] = (0, 90, 90)
    return frame


WORDS = (line('ManualSave-21', '12/4/26, 12:22 PM', 100) + line('ManualSave-27', '12/4/26, 12:30 PM', 200)
         + line('AutoSave-7', '12/4/26, 12:16 PM', 300) + [Word('Latest', 90.0, 100, 20, 160, 40),
                                                            Word('save', 90.0, 170, 20, 220, 40)])


class ReaderRowsTest(unittest.TestCase):
    def test_rows_are_parsed_from_the_list_crop_and_non_matching_lines_are_dropped(self):
        ocr = FakeOcr(words=WORDS)
        rows, hl = SaveListReader(SPEC, ocr).rows(blank())
        self.assertEqual([r.name for r in rows], ['ManualSave-21', 'ManualSave-27'])   # AutoSave·그룹 머리는 name_pattern 밖
        self.assertEqual(rows[0].when, (2026, 12, 4, 12, 22))
        self.assertEqual(rows[1].when, (2026, 12, 4, 12, 30))
        self.assertAlmostEqual(rows[1].y, (164 + 210) / 720, places=3)
        self.assertEqual(ocr.word_shapes, [(437, 768)])        # list.rect 크기로 잘라 읽는다
        self.assertIsNone(hl)                                  # 칠하지 않았으니 강조 행 없음

    def test_highlighted_row_is_the_same_object_in_the_rows_list(self):
        ocr = FakeOcr(words=WORDS)
        frame = paint_highlight(blank(), 320, 392)             # 두 번째 행의 띠(y 약 319~393)만 덮는다(이웃 줄 띠에는 안 걸친다)
        rows, hl = SaveListReader(SPEC, ocr).rows(frame)
        self.assertEqual(len(rows), 2)
        self.assertIs(hl, rows[1])                              # == 가 아니라 같은 객체여야 한다
        self.assertEqual(hl.name, 'ManualSave-27')

    def test_highlight_spec_takes_y_offset_from_the_card_highlight(self):
        ocr = FakeOcr(words=WORDS)
        # 첫 행의 띠는 y_offset -0.025를 반영하면 y 219~293이다(반영 안 하면 237~311). 윗부분 219~245만 칠한다:
        # 반영하면 띠의 35%(기준 15% 이상), 반영 안 하면 11%(기준 미만)다
        frame = paint_highlight(blank(), 219, 245)
        rows, hl = SaveListReader(SPEC, ocr).rows(frame)
        self.assertIs(hl, rows[0])
        no_offset = {**SPEC, 'highlight': {**SPEC['highlight'], 'y_offset': 0.0}}
        _rows, hl2 = SaveListReader(no_offset, FakeOcr(words=WORDS)).rows(frame)
        self.assertIsNone(hl2)

    def test_empty_ocr_gives_no_rows(self):
        rows, hl = SaveListReader(SPEC, FakeOcr()).rows(blank())
        self.assertEqual((rows, hl), ([], None))

    def test_empty_list_rect_does_not_read(self):
        spec = {**SPEC, 'list': {**SPEC['list'], 'rect': [0.5, 0.5, 0.5, 0.5]}}
        ocr = FakeOcr(words=WORDS)
        self.assertEqual(SaveListReader(spec, ocr).rows(blank()), ([], None))
        self.assertEqual(ocr.word_shapes, [])

    def test_highlight_on_a_line_that_is_not_a_named_row_is_not_a_highlighted_row(self):
        # 두 번째 행(ManualSave-27, y 0.519) 바로 아래 줄(행 간격 0.102 아래)만 강조: 그 줄은 rows에 없다(AutoSave 등)
        ocr = FakeOcr(words=WORDS)
        frame = paint_highlight(blank(), 394, 467)
        rows, hl = SaveListReader(SPEC, ocr).rows(frame)
        self.assertEqual(len(rows), 2)
        self.assertIsNone(hl)

    def test_row_light_accepts_only_the_target_line(self):
        reader = SaveListReader(SPEC, FakeOcr())
        frame = paint_highlight(blank(), 320, 393)             # 줄 y 0.52의 띠(0.444~0.546 -> 320~393 px)만
        self.assertTrue(reader.row_light(frame, 0.52))
        self.assertFalse(reader.row_light(frame, 0.52 + 0.102))     # 다른 줄을 대상으로 보면 점수 0
        self.assertFalse(reader.row_light(blank(), 0.52))
        half = paint_highlight(blank(), 357, 430)              # 대상 줄과 아래 줄에 반씩 걸친 강조
        self.assertFalse(reader.row_light(half, 0.52))
        both = paint_highlight(paint_highlight(blank(), 320, 393), 393, 467)     # 대상과 아래 줄 둘 다
        self.assertFalse(reader.row_light(both, 0.52))

    def test_row_light_never_reads_text(self):
        ocr = FakeOcr(words=WORDS)
        SaveListReader(SPEC, ocr).row_light(blank(), 0.52)
        self.assertEqual((ocr.read_shapes, ocr.word_shapes), ([], []))

    def test_row_diff_is_zero_for_the_same_picture_and_large_when_the_line_content_changes(self):
        reader = SaveListReader(SPEC, FakeOcr())
        base = blank()
        base[330:360, 300:700] = 255                           # 줄 y 0.52의 띠(y 320~393, x 252~1020) 안 글자 모양 덩어리
        strip = reader.row_strip(base, 0.52)
        self.assertEqual(strip.shape, (16, 64))
        self.assertEqual(reader.row_diff(strip, base.copy(), 0.52), 0.0)
        swapped = blank()
        swapped[330:360, 600:1000] = 255                       # 같은 줄에 다른 이름이 그려졌다(글자 자리가 다르다)
        moved = blank()
        moved[366:396, 300:700] = 255                          # 목록이 반 줄쯤 밀려 같은 글자가 다른 높이에 있다
        for name, img in (('swapped', swapped), ('moved', moved), ('empty', blank())):
            with self.subTest(name=name):
                self.assertGreater(reader.row_diff(strip, img, 0.52), 0.06)
        tiny = base.copy()
        tiny[340:345, 400:405] = 0                             # 작은 점 하나 차이(압축 잡음 수준)는 기준 아래
        self.assertLess(reader.row_diff(strip, tiny, 0.52), 0.06)

    def test_row_neighbor_min_is_the_smallest_difference_between_the_target_band_and_its_neighbors(self):
        reader = SaveListReader(SPEC, FakeOcr())
        self.assertEqual(reader.row_neighbor_min(blank(), 0.52), 0.0)           # 아무것도 없으면 이웃과 구분이 안 된다
        img = blank()
        img[340:370, 300:700] = 255                            # 대상 띠(y 0.52 + y_offset -0.025 -> 320~393)에만 글자
        self.assertEqual(reader.row_neighbor_min(img, 0.52), 0.0)             # 강조 없는 두 이웃(위·아래)은 같다
        img2 = blank()
        img2[340:370, 300:700] = 255                           # 대상 띠
        img2[266:296, 300:500] = 255                           # 위 이웃 띠(대상 - row_h 0.102 = 73 px 위)
        img2[414:444, 300:900] = 255                           # 아래 이웃 띠
        m = reader.row_neighbor_min(img2, 0.52)
        self.assertGreater(m, 0.05)
        self.assertLess(m, 0.15)                               # 가장 가까운 (대상, 이웃) 쌍: 200열 x 30행 차이 / (768 x 73) 약 0.107
        self.assertIsNone(reader.row_neighbor_min(blank(), 0.02))              # 띠가 프레임 밖으로 걸치면 못 잰다
        ocr = FakeOcr(words=WORDS)
        SaveListReader(SPEC, ocr).row_neighbor_min(blank(), 0.52)
        self.assertEqual((ocr.read_shapes, ocr.word_shapes), ([], []))

    def test_row_recheck_reads_only_the_target_band_and_passes_on_the_exact_name_and_time(self):
        ocr = FakeOcr(words=line('ManualSave-21', '12/4/26, 12:22 PM', 26))       # y 0.52: 띠 338~411, 줄 중심 338 + 36 = 374 px
        ok, info = SaveListReader(SPEC, ocr).row_recheck(blank(), 0.52, 'ManualSave-21', (2026, 12, 4, 12, 22))
        self.assertTrue(ok)
        self.assertEqual((info['name'], info['when']), ('ManualSave-21', [2026, 12, 4, 12, 22]))
        self.assertAlmostEqual(info['y'], 374 / 720, places=3)
        self.assertEqual(ocr.word_shapes, [(73, 768)])          # list.rect 가로폭 × (y ± row_h/2)만 읽는다(이웃 줄은 안 들어온다)
        self.assertEqual(ocr.read_shapes, [])

    def test_row_recheck_rejects_another_name_another_time_and_fuzzy_names(self):
        words = line('ManualSave-21', '12/4/26, 12:22 PM', 26)
        cases = (('ManualSave-27', (2026, 12, 4, 12, 22)),     # 이름이 다르다
                 ('ManualSave-2', (2026, 12, 4, 12, 22)),      # 편집 거리 1(fuzzy 금지)
                 ('ManualSave-21', (2026, 12, 4, 12, 23)),     # 분이 다르다
                 ('ManualSave-21', (2026, 12, 5, 12, 22)),     # 날짜가 다르다
                 ('ManualSave-21', (2026, 12, 4, 0, 22)))      # 오전/오후가 다르다
        for name, when in cases:
            with self.subTest(name=name, when=when):
                ok, info = SaveListReader(SPEC, FakeOcr(words=words)).row_recheck(blank(), 0.52, name, when)
                self.assertFalse(ok)
                self.assertEqual((info['why'], info['detail']), ('row_text_mismatch', 'none'))
                self.assertEqual(info['read'][0]['name'], 'ManualSave-21')

    def test_row_recheck_rejects_low_confidence(self):
        ocr = FakeOcr(words=line('ManualSave-21', '12/4/26, 12:22 PM', 26, conf=70.0))
        ok, info = SaveListReader(SPEC, ocr).row_recheck(blank(), 0.52, 'ManualSave-21', (2026, 12, 4, 12, 22))
        self.assertEqual((ok, info['why'], info['detail']), (False, 'row_text_mismatch', 'low_conf'))
        spec = {**SPEC, 'min_conf': 60}                         # min_conf는 카드 값을 따른다
        ok, _info = SaveListReader(spec, FakeOcr(words=line('ManualSave-21', '12/4/26, 12:22 PM', 26, conf=70.0))).row_recheck(
            blank(), 0.52, 'ManualSave-21', (2026, 12, 4, 12, 22))
        self.assertTrue(ok)

    def test_row_recheck_ignores_rows_that_are_not_on_the_target_line(self):
        # 읽은 줄의 중심이 요청 y에서 2*y_tol(0.012) 넘게 벗어나면 그 줄이 아니다(반 줄 밀림): 이름·시각이 맞아도 막는다
        words = line('ManualSave-21', '12/4/26, 12:22 PM', 62)  # 중심 338 + 72 = 410 px = 0.569
        ok, info = SaveListReader(SPEC, FakeOcr(words=words)).row_recheck(blank(), 0.52, 'ManualSave-21', (2026, 12, 4, 12, 22))
        self.assertEqual((ok, info['why'], info['read']), (False, 'row_text_mismatch', []))
        two = line('ManualSave-27', '12/4/26, 12:30 PM', 55) + line('ManualSave-21', '12/4/26, 12:22 PM', 26)
        ok, info = SaveListReader(SPEC, FakeOcr(words=two)).row_recheck(blank(), 0.52, 'ManualSave-21', (2026, 12, 4, 12, 22))
        self.assertTrue(ok)                                    # 띠 안에 다른 줄이 걸쳐 있어도 요청 y의 줄만 본다

    def test_row_recheck_with_nothing_read_or_an_empty_band_is_a_read_failure(self):
        ocr = FakeOcr()
        ok, info = SaveListReader(SPEC, ocr).row_recheck(blank(), 0.52, 'ManualSave-21', (2026, 12, 4, 12, 22))
        self.assertEqual((ok, info['why'], info['detail']), (False, 'row_recheck_failed', 'no_words'))
        ocr = FakeOcr(words=WORDS)
        ok, info = SaveListReader(SPEC, ocr).row_recheck(blank(), 2.0, 'ManualSave-21', (2026, 12, 4, 12, 22))
        self.assertEqual((ok, info['why'], info['detail']), (False, 'row_recheck_failed', 'empty_crop'))
        self.assertEqual(ocr.word_shapes, [])                  # 띠가 비면 읽지 않는다

    def test_title_strip_and_diff_compare_the_title_rect(self):
        reader = SaveListReader(SPEC, FakeOcr())
        ref_img = blank()
        ref_img[20:45, 620:700] = 255                          # 제목 rect(x 605~710, y 17~48) 안 글자 덩어리(영역의 약 61%)
        ref = reader.title_strip(ref_img)
        self.assertEqual(ref.shape, (16, 64))
        self.assertEqual(reader.title_diff(ref, ref_img.copy()), 0.0)
        self.assertGreater(reader.title_diff(ref, blank()), 0.1)                 # 글자가 사라졌다
        small = ref_img.copy()
        small[20:23, 620:623] = 0
        self.assertLess(reader.title_diff(ref, small), 0.01)                     # 9 화소(영역의 0.3%): 잡음 수준 변화
        outside = ref_img.copy()
        outside[200:300, 300:900] = 255                        # 제목 rect 밖은 영향이 없다
        self.assertEqual(reader.title_diff(ref, outside), 0.0)

    def test_title_diff_is_unknown_not_one_when_a_strip_is_missing(self):
        reader = SaveListReader(SPEC, FakeOcr())
        self.assertIsNone(reader.title_diff(None, blank()))
        empty = {**SPEC, 'title': {**SPEC['title'], 'rect': [0.5, 0.5, 0.5, 0.6]}}
        self.assertIsNone(SaveListReader(empty, FakeOcr()).title_strip(blank()))
        self.assertIsNone(SaveListReader(empty, FakeOcr()).title_diff(reader.title_strip(blank()), blank()))

    def test_row_diff_without_a_stored_strip_is_one_and_it_never_reads_text(self):
        ocr = FakeOcr(words=WORDS)
        reader = SaveListReader(SPEC, ocr)
        self.assertEqual(reader.row_diff(None, blank(), 0.52), 1.0)
        reader.row_diff(reader.row_strip(blank(), 0.52), blank(), 0.52)
        self.assertEqual((ocr.read_shapes, ocr.word_shapes), ([], []))


class ReaderMenuTitleTest(unittest.TestCase):
    def test_menu_reads_the_entry_rect_and_returns_the_highlight_ratio(self):
        ocr = FakeOcr(text='LOAD GAME')
        text, hl, hl_y = SaveListReader(SPEC, ocr).menu(blank(), 'pause_menu')
        self.assertEqual(text, 'LOAD GAME')
        self.assertEqual(hl, 0.0)                              # 검은 그림: 노란 화소가 없다(None이 아니라 잰 값)
        self.assertIsNone(hl_y)                                # 노란 화소가 없으니 중심 y도 없다
        self.assertEqual(ocr.read_shapes, [(22, 88)])

    def test_menu_highlight_ratio_is_high_for_a_yellow_cell_and_zero_for_a_black_one(self):
        yellow = (255, 220, 0)                                 # RGB, HSV (26, 255, 255): menu_highlight 범위 안
        lit = blank()
        lit[360:382, 124:212] = yellow                         # pause_menu 칸 사각형(x 124~212, y 360~382) 전체
        half = blank()
        half[360:382, 124:168] = yellow                        # 칸의 왼쪽 절반
        elsewhere = blank()
        elsewhere[0:200, 600:900] = yellow                     # 칸 밖에만 노랗다
        reader = SaveListReader(SPEC, FakeOcr(text='LOAD GAME'))
        self.assertAlmostEqual(reader.menu(lit, 'pause_menu')[1], 1.0)
        self.assertAlmostEqual(reader.menu(half, 'pause_menu')[1], 0.5)
        self.assertEqual(reader.menu(blank(), 'pause_menu')[1], 0.0)
        self.assertEqual(reader.menu(elsewhere, 'pause_menu')[1], 0.0)
        self.assertGreaterEqual(reader.menu(half, 'pause_menu')[1], SPEC['menu_highlight']['min_frac'])

    def test_menu_highlight_ignores_colors_outside_the_card_range(self):
        cyan = blank()
        cyan[360:382, 124:212] = (0, 90, 90)                   # 행 강조 색(청록)은 메뉴 칸 강조가 아니다
        white = blank()
        white[360:382, 124:212] = (255, 255, 255)              # 글자 흰색(S 0)도 아니다
        reader = SaveListReader(SPEC, FakeOcr(text='LOAD GAME'))
        self.assertEqual(reader.menu(cyan, 'pause_menu')[1], 0.0)
        self.assertEqual(reader.menu(white, 'pause_menu')[1], 0.0)

    def test_menu_highlight_uses_the_rect_of_the_given_state(self):
        main = blank()
        main[353:375, 124:212] = (255, 220, 0)                 # main_menu 칸(y 353~375)을 칠한다
        main[360:375, 124:212] = (0, 0, 0)                     # pause_menu 칸(y 360~382)과 겹치는 부분은 지운다
        reader = SaveListReader(SPEC, FakeOcr(text='LOAD GAME'))
        self.assertGreater(reader.menu(main, 'main_menu')[1], 0.0)
        self.assertEqual(reader.menu(main, 'pause_menu')[1], 0.0)

    def test_menu_uses_the_entry_of_the_given_state(self):
        ocr = FakeOcr(text='x')
        SaveListReader(SPEC, ocr).menu(blank(), 'main_menu')
        self.assertEqual(ocr.read_shapes, [(22, 88)])          # main_menu rect: y 0.49~0.521 = 352.8~375.1 -> 353~375

    def test_menu_of_unknown_state_reads_nothing(self):
        ocr = FakeOcr(text='LOAD GAME')
        self.assertEqual(SaveListReader(SPEC, ocr).menu(blank(), 'gameplay'), ('', None, None))
        self.assertEqual(ocr.read_shapes, [])

    def test_menu_returns_the_vertical_center_of_the_yellow_pixels_as_a_frame_ratio(self):
        yellow = (255, 220, 0)
        lit = blank()
        lit[360:382, 124:212] = yellow                         # 칸 사각형 전체(y 360~381)
        top = blank()
        top[360:371, 124:212] = yellow                         # 칸의 윗부분만(y 360~370)
        reader = SaveListReader(SPEC, FakeOcr(text='LOAD GAME'))
        self.assertAlmostEqual(reader.menu(lit, 'pause_menu')[2], 371 / 720)
        self.assertAlmostEqual(reader.menu(top, 'pause_menu')[2], 365.5 / 720)
        self.assertIsNone(reader.menu(blank(), 'pause_menu')[2])

    def test_menu_center_is_measured_over_the_rect_expanded_by_one_cell_pitch(self):
        yellow = (255, 220, 0)
        reader = SaveListReader(SPEC, FakeOcr(text='LOAD GAME'))
        shifted = blank()
        shifted[340:362, 124:212] = yellow                     # 칸 rect(y 360~381) 밖으로 반 칸 가까이 밀린 상자(y 340~361)
        _text, frac, hl_y = reader.menu(shifted, 'pause_menu')
        self.assertAlmostEqual(frac, 2 / 22)                   # 비율은 rect 기준: 두 줄(360, 361)만 겹친다
        self.assertAlmostEqual(hl_y, 351 / 720)                # 중심은 넓힌 영역에서: 상자 전체의 중심(rect 안 두 줄이 아니다)
        above = blank()
        above[330:341, 124:212] = yellow                       # rect와 안 겹치고 이웃(위) 칸 자리에만 노랗다
        _text, frac, hl_y = reader.menu(above, 'pause_menu')
        self.assertEqual(frac, 0.0)
        self.assertAlmostEqual(hl_y, 335.5 / 720)              # 비율은 0이어도 중심은 잰다(그래서 이웃 노랑이 어긋남으로 드러난다)
        far = blank()
        far[100:110, 124:212] = yellow                         # 넓힌 영역 밖
        self.assertEqual(reader.menu(far, 'pause_menu')[1:], (0.0, None))
        no_rects = {k: v for k, v in SPEC.items() if k != 'neighbor_rects'}
        _text, _frac, hl_y = SaveListReader(no_rects, FakeOcr()).menu(shifted, 'pause_menu')
        self.assertAlmostEqual(hl_y, 361 / 720)                # neighbor_rects가 없으면 넓히지 않고 rect만 본다

    def test_menu_neighbors_is_the_max_yellow_fraction_over_the_neighbor_rects(self):
        yellow = (255, 220, 0)
        reader = SaveListReader(SPEC, FakeOcr(text='LOAD GAME'))
        above = blank()
        above[319:341, 124:212] = yellow                       # pause_menu 위 이웃 사각형(y 319~340) 전체
        below_half = blank()
        below_half[401:412, 124:212] = yellow                  # 아래 이웃 사각형(y 401~422)의 위쪽 절반
        self.assertAlmostEqual(reader.menu_neighbors(above, 'pause_menu'), 1.0)
        self.assertAlmostEqual(reader.menu_neighbors(below_half, 'pause_menu'), 0.5)
        self.assertEqual(reader.menu_neighbors(blank(), 'pause_menu'), 0.0)
        lit = blank()
        lit[360:382, 124:212] = yellow                         # 칸 자신만 노랗다: 이웃은 0
        self.assertEqual(reader.menu_neighbors(lit, 'pause_menu'), 0.0)

    def test_menu_neighbors_is_none_when_it_cannot_be_measured(self):
        reader = SaveListReader(SPEC, FakeOcr())
        self.assertIsNone(reader.menu_neighbors(blank(), 'gameplay'))
        no_rects = {k: v for k, v in SPEC.items() if k != 'neighbor_rects'}
        self.assertIsNone(SaveListReader(no_rects, FakeOcr()).menu_neighbors(blank(), 'pause_menu'))
        self.assertIsNone(SaveListReader({**SPEC, 'neighbor_rects': {'pause_menu': []}}, FakeOcr())
                          .menu_neighbors(blank(), 'pause_menu'))

    def test_menu_light_gives_fraction_center_and_neighbors_without_reading_text(self):
        yellow = (255, 220, 0)
        ocr = FakeOcr(text='LOAD GAME')
        reader = SaveListReader(SPEC, ocr)
        lit = blank()
        lit[360:382, 124:212] = yellow
        hl, hl_y, nb = reader.menu_light(lit, 'pause_menu')
        self.assertAlmostEqual(hl, 1.0)
        self.assertAlmostEqual(hl_y, 371 / 720)
        self.assertEqual(nb, 0.0)
        self.assertEqual(reader.menu_light(blank(), 'pause_menu'), (0.0, None, 0.0))
        self.assertEqual(reader.menu_light(lit, 'gameplay'), (None, None, None))
        self.assertEqual(ocr.read_shapes, [])

    def test_title_reads_the_title_rect(self):
        ocr = FakeOcr(text='LOAD GAME')
        self.assertEqual(SaveListReader(SPEC, ocr).title(blank()), 'LOAD GAME')
        self.assertEqual(ocr.read_shapes, [(31, 105)])

    def test_real_card_spec_has_the_keys_the_reader_reads(self):
        spec = GameCard.load(QA_DIR / 'games' / 'cyberpunk2077' / 'gamecard.json').save_load()
        reader = SaveListReader(spec, FakeOcr(text='LOAD GAME', words=WORDS))
        self.assertEqual(reader.rows(blank())[0][0].name, 'ManualSave-21')
        self.assertEqual(reader.title(blank()), 'LOAD GAME')
        for state in spec['start_states']:
            self.assertEqual(reader.menu(blank(), state), ('LOAD GAME', 0.0, None))
            self.assertEqual(reader.menu_neighbors(blank(), state), 0.0)         # 카드에 상태별 neighbor_rects가 있다
        self.assertEqual(spec['menu_highlight']['min_frac'], 0.08)
        self.assertEqual((spec['entry_y_tol'], spec['highlight']['margin'], spec['after_click_reads']), (0.006, 0.5, 3))
        self.assertEqual((spec['row_diff_max'], spec['title_diff_min']), (0.01, 0.05))
        self.assertEqual((spec['limits_ms']['sample_age'], spec['frame_size']), (500, {'w': 1280, 'h': 720, 'tol': 0.03}))

    def test_build_reader_uses_the_injected_ocr(self):
        ocr = FakeOcr(text='t')
        reader = build_reader(None, SPEC, ocr)                 # ocr를 주면 카드는 안 본다
        self.assertEqual(reader.title(blank()), 't')


class BuildRequestTest(unittest.TestCase):
    def test_valid_request_from_iso_and_screen_formats(self):
        a = build_request(SPEC, 'ManualSave-3', '2026-12-06 14:05')
        b = build_request(SPEC, 'ManualSave-3', '12/6/26, 2:05 PM', True)
        self.assertEqual(a, LoadSaveRequest('ManualSave-3', (2026, 12, 6, 14, 5), False))
        self.assertEqual(b, LoadSaveRequest('ManualSave-3', (2026, 12, 6, 14, 5), True))

    def test_each_bad_input_is_a_value_error(self):
        cases = [(SPEC, 'ManualSave-3', None), (SPEC, None, '2026-12-06 14:05'), (SPEC, '', '2026-12-06 14:05'),
                 (SPEC, None, None), (SPEC, 'AutoSave-7', '2026-12-06 14:05'),
                 (SPEC, 'ManualSave-3\n', '2026-12-06 14:05'), (SPEC, 'ManualSave-x', '2026-12-06 14:05'),
                 (SPEC, 'ManualSave-3', 'tomorrow'), (SPEC, 'ManualSave-3', '2026-13-40 99:99'),
                 (None, 'ManualSave-3', '2026-12-06 14:05')]
        for spec, name, when in cases:
            with self.subTest(name=name, when=when, spec=spec is not None):
                with self.assertRaises(ValueError):
                    build_request(spec, name, when)


class FakeClock:
    """부를 때마다 step_ns씩 흐르는 시계. 시험이 실제 시간을 기다리지 않는다."""

    def __init__(self, step_ms=50):
        self.t = 0
        self.step = step_ms * 1_000_000

    def __call__(self):
        self.t += self.step
        return self.t


class FakeSource:
    def __init__(self, clock, image=None, frames=True):
        self.clock = clock
        self.image = blank() if image is None else image          # 카드 기준 크기(1280x720)
        self.frames = frames
        self.n = 0

    def latest(self):
        if not self.frames:
            return None
        self.n += 1
        return Frame(self.n, self.clock(), self.image)


class MenuReader:
    def __init__(self, text='LOAD GAME'):
        self.text = text
        self.calls = []

    def menu(self, image, state):
        self.calls.append(state)
        return self.text, None, None


class DryCheckTest(unittest.TestCase):
    REQ = LoadSaveRequest('ManualSave-3', (2026, 12, 6, 14, 5))

    def run_dry(self, classify, reader=None, frames=True, stop=lambda: False, image=None):
        clock = FakeClock()
        events = []
        reader = reader or MenuReader()
        result = dry_check(SPEC, self.REQ, source=FakeSource(clock, image=image, frames=frames), classify=classify,
                           reader=reader, emit=lambda kind, data: events.append((kind, data)), clock=clock,
                           sleep=lambda s: None, stop=stop)
        return result, events, reader

    def test_verified_with_no_input_when_start_state_and_entry_text_match(self):
        result, events, reader = self.run_dry(lambda image: ('pause_menu', 0.95))
        self.assertEqual((result.result, result.reason, result.phase), ('verified', 'dry_input', 'p1'))
        self.assertEqual(result.start_state, 'pause_menu')
        self.assertEqual(sum(result.counts.values()), 0)
        self.assertEqual(result.read['menu_text'], 'LOAD GAME')
        self.assertEqual(reader.calls, ['pause_menu'])
        self.assertEqual([k for k, _ in events], ['load_save_step', 'load_save_end'])
        self.assertEqual(events[0][1]['action'], 'begin')
        self.assertTrue(events[0][1]['detail']['dry_input'])
        self.assertEqual(events[1][1]['counts'], result.counts)

    def test_start_state_outside_the_card_list_fails_without_reading_the_menu(self):
        result, _, reader = self.run_dry(lambda image: ('gameplay', 0.99))
        self.assertEqual((result.result, result.reason), ('failed', 'start_state_not_allowed'))
        self.assertEqual(reader.calls, [])
        self.assertEqual(sum(result.counts.values()), 0)

    def test_wrong_entry_text_fails(self):
        result, _, _ = self.run_dry(lambda image: ('pause_menu', 0.95), MenuReader('SAVE GAME'))
        self.assertEqual((result.result, result.reason), ('failed', 'menu_entry_not_confirmed'))

    def test_low_confidence_never_stabilizes(self):
        result, _, reader = self.run_dry(lambda image: ('pause_menu', 0.5))
        self.assertEqual((result.result, result.reason), ('failed', 'start_state_unstable'))
        self.assertEqual(reader.calls, [])

    def test_no_frames_is_frame_stale(self):
        result, _, _ = self.run_dry(lambda image: ('pause_menu', 0.95), frames=False)
        self.assertEqual((result.result, result.reason), ('failed', 'frame_stale'))

    def test_stop_is_stopped(self):
        result, _, _ = self.run_dry(lambda image: ('pause_menu', 0.95), stop=lambda: True)
        self.assertEqual((result.result, result.reason), ('stopped', 'stop'))

    def test_frame_size_off_the_card_base_fails_without_reading_the_menu(self):
        for shape in ((360, 640, 3), (720, 1920, 3), (690, 1280, 3), (720, 1380, 3)):
            with self.subTest(shape=shape):
                result, _, reader = self.run_dry(lambda image: ('pause_menu', 0.95),
                                                 image=np.zeros(shape, dtype=np.uint8))
                self.assertEqual((result.result, result.reason, result.phase), ('failed', 'frame_size_mismatch', 'p0'))
                self.assertEqual(reader.calls, [])
                self.assertEqual(sum(result.counts.values()), 0)

    def test_frame_size_within_tolerance_passes(self):
        for shape in ((720, 1280, 3), (709, 1280, 3), (700, 1280, 3)):       # 709는 오프라인 프레임 크기(1.5%)
            with self.subTest(shape=shape):
                result, _, _ = self.run_dry(lambda image: ('pause_menu', 0.95), image=np.zeros(shape, dtype=np.uint8))
                self.assertEqual(result.result, 'verified')


if __name__ == '__main__':
    unittest.main()
