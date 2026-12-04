"""목표 마커 거리 글자(perception.marker_dist) 시험: parse_dist, label_crop, binarize, MarkerDistReader, TesseractOcr config.
OCR은 가짜 객체라 Tesseract가 없어도 돈다. 합성 프레임은 test_quest_marker의 노란 원판을 쓴다."""
import time
import unittest

import cv2
import numpy as np

from agent.contracts import Blackboard, Frame
from agent.perception.marker_dist import DistParams, MarkerDistReader, binarize, dropped_digits, label_crop, parse_dist
from agent.perception.ocr import OcrUnavailable, TesseractOcr
from agent.perception.quest_marker import MarkerObs, MarkerParams
from agent.tests.test_ocr import FakeRun
from agent.tests.test_quest_marker import SPEC, blank, disc

TEXT = (230, 200, 40)      # 거리 글자의 노란색(RGB)
P = DistParams()


def obs_at(x, y):
    return MarkerObs(True, x, y)


def marker_frame(w=1280, h=720, cx=640, cy=300):
    """(cx, cy)에 마커 원판, 그 아래 글자 상자 안에 노란 글자 덩어리를 그린 프레임."""
    img = disc(blank(w, h), cx, cy)
    cv2.rectangle(img, (cx - 15, cy + 15), (cx, cy + 22), TEXT, -1)
    return img


class ParseDistTest(unittest.TestCase):
    def test_valid(self):
        for text, want in (('500M', 500), ('15M', 15), (' 450M\n', 450), ('4 5 0 M', 450), ('0M', 0), ('9999M', 9999)):
            with self.subTest(text=text):
                self.assertEqual(parse_dist(text, P), want)

    def test_invalid(self):
        for text in ('4754', '', '   ', '50OM', 'M', '500', '500m', '12345M', '500MM', 'x500M', '500M x', '-5M'):
            with self.subTest(text=text):
                self.assertIsNone(parse_dist(text, P))

    def test_custom_pattern(self):
        p = DistParams.from_spec({'pattern': r'^(\d+)m$'})
        self.assertEqual(parse_dist('12345m', p), 12345)
        self.assertIsNone(parse_dist('12M', p))

    def test_pattern_without_anchor_still_needs_full_match(self):
        p = DistParams.from_spec({'pattern': r'(\d+)M'})
        self.assertEqual(parse_dist('500M', p), 500)
        self.assertIsNone(parse_dist('500MX', p))


class DistParamsTest(unittest.TestCase):
    def test_defaults(self):
        p = DistParams.from_spec({})
        self.assertEqual((p.box_px, p.ref_width, p.scale, p.level, p.chars, p.pattern, p.hz),
                         ((-24.0, 10.0, 24.0, 27.0), 1280, 5, 0.75, '0123456789M', r'^(\d{1,4})M$', 2.0))
        self.assertEqual((p.jump_m, p.jump_reads, p.suspect_reads), (100, 4, 10))

    def test_overrides(self):
        p = DistParams.from_spec({'box_px': [-10, 5, 10, 20], 'scale': 3, 'level': 0.5, 'hz': 4})
        self.assertEqual((p.box_px, p.scale, p.level, p.hz), ((-10.0, 5.0, 10.0, 20.0), 3, 0.5, 4.0))


class LabelCropTest(unittest.TestCase):
    def test_geometry_at_reference_width(self):
        img = np.arange(720 * 1280 * 3, dtype=np.uint32).reshape(720, 1280, 3).astype(np.uint8)
        crop = label_crop(img, obs_at(0.5, 0.5), P)          # 중심 (640, 360)
        self.assertEqual(crop.shape, (17, 48, 3))
        self.assertTrue(np.array_equal(crop, img[370:387, 616:664]))

    def test_scales_with_frame_width(self):
        img = np.zeros((1080, 1920, 3), np.uint8)
        crop = label_crop(img, obs_at(0.5, 0.5), P)          # k = 1.5, 중심 (960, 540)
        self.assertEqual(crop.shape, (25, 72, 3))

    def test_not_seen_is_none(self):
        self.assertIsNone(label_crop(blank(), MarkerObs(False), P))

    def test_clips_at_bottom(self):
        crop = label_crop(blank(), obs_at(0.5, 0.97), P)     # cy 698.4 -> 708..720
        self.assertEqual(crop.shape, (12, 48, 3))

    def test_below_frame_is_none(self):
        self.assertIsNone(label_crop(blank(), obs_at(0.5, 0.99), P))   # cy 712.8 -> y0 722 > 720

    def test_clips_at_left_and_right_edges(self):
        left = label_crop(blank(), obs_at(0.01, 0.5), P)     # cx 12.8 -> x 0..36
        self.assertEqual(left.shape, (17, 36, 3))
        right = label_crop(blank(), obs_at(0.99, 0.5), P)    # cx 1267.2 -> x 1243..1280
        self.assertEqual(right.shape, (17, 37, 3))

    def test_box_fully_left_of_frame_is_none(self):
        self.assertIsNone(label_crop(blank(), obs_at(0.0, 0.5), DistParams(box_px=(-50.0, 10.0, -30.0, 27.0))))


class BinarizeTest(unittest.TestCase):
    def test_yellow_text_becomes_dark_on_white(self):
        img = marker_frame()
        crop = label_crop(img, obs_at(640 / 1280, 300 / 720), P)     # x 616..664, y 310..327
        b = binarize(crop, P)
        self.assertEqual(b.dtype, np.uint8)
        self.assertEqual(b.ndim, 2)
        self.assertEqual(b.shape, (17 * 5 + 24, 48 * 5 + 24))
        self.assertTrue(set(np.unique(b)) <= {0, 255})
        self.assertTrue((b[:12] == 255).all() and (b[-12:] == 255).all())          # 흰 테두리
        self.assertTrue((b[:, :12] == 255).all() and (b[:, -12:] == 255).all())
        # 글자 덩어리: 프레임 x 625..640, y 315..322 -> 상자 안 x 9..24, y 5..12 -> 확대·테두리 뒤 가운데
        self.assertEqual(b[12 + 45, 12 + 80], 0)
        self.assertEqual(b[12 + 5, 12 + 200], 255)                                  # 글자 없는 곳은 흰색

    def test_blue_sky_is_not_text(self):
        crop = np.zeros((17, 48, 3), np.uint8)
        crop[:] = (20, 20, 250)                                                     # R·G가 낮다
        crop[5:12, 9:24] = TEXT
        b = binarize(crop, P)
        self.assertEqual(b[12 + 45, 12 + 80], 0)
        self.assertEqual(b[12 + 5, 12 + 200], 255)

    def test_flat_crop_does_not_crash(self):
        b = binarize(np.full((17, 48, 3), 100, np.uint8), P)
        self.assertEqual(b.ndim, 2)


class FakeSource:
    def __init__(self, image=None):
        self.frame = None
        self.image = image

    def put(self, frame_id, t_ns, image):
        self.frame = Frame(frame_id, t_ns, image)

    def latest(self):
        return self.frame


class CountingSource:
    """latest()를 부를 때마다 새 프레임 번호를 준다(스레드 시험용)."""

    def __init__(self, image):
        self.image = image
        self.n = 0

    def latest(self):
        self.n += 1
        return Frame(self.n, self.n * 1000, self.image)


class FakeOcr:
    def __init__(self, texts=(), raises=None):
        self.texts = list(texts)
        self.raises = raises
        self.calls = []
        self.errors = 0
        self.last_error = None

    def read(self, image):
        self.calls.append(image)
        if self.raises is not None:
            raise self.raises
        return self.texts.pop(0) if self.texts else ''


class Rig:
    def __init__(self, texts=(), raises=None, hz=2.0):
        self.bb = Blackboard()
        self.src = FakeSource()
        self.ocr = FakeOcr(texts, raises)
        self.events = []
        self.reader = MarkerDistReader(
            self.src, MarkerParams.from_spec(SPEC), DistParams(hz=hz), self.ocr, self.bb,
            emit=lambda s, k, d: self.events.append((s, k, dict(d))))
        self.n = 0
        self.seen_img = marker_frame()
        self.none_img = blank()

    def step(self, seen=True):
        self.n += 1
        self.src.put(self.n, self.n * 1000, self.seen_img if seen else self.none_img)
        return self.reader.step()


class ReaderTest(unittest.TestCase):
    def test_no_frame_or_same_frame_is_skipped(self):
        rig = Rig(['500M'])
        self.assertIsNone(rig.reader.step())                     # 프레임 없음
        rig.step()
        self.assertIsNone(rig.reader.step())                     # 같은 frame_id
        self.assertEqual(len(rig.ocr.calls), 1)

    def test_marker_not_seen_calls_no_ocr_and_records_invalid(self):
        rig = Rig(['500M'])
        out = rig.step(seen=False)
        self.assertEqual(rig.ocr.calls, [])
        self.assertEqual(out, {'m': None, 'raw': '', 'valid': False, 't_ns': 1000,
                               'stable_m': None, 'stable_t_ns': None, 'reads': 0})
        self.assertEqual(rig.bb.get('objective_dist'), out)
        self.assertEqual(rig.reader.stats()['processed'], 1)

    def test_marker_seen_but_crop_empty_calls_no_ocr(self):
        rig = Rig(['500M'])
        rig.seen_img = marker_frame(cy=713)                      # 마커는 잡히지만 상자가 프레임 밖
        out = rig.step()
        self.assertEqual(rig.ocr.calls, [])
        self.assertFalse(out['valid'])

    def test_ocr_gets_binarized_2d_image(self):
        rig = Rig(['500M'])
        rig.step()
        img = rig.ocr.calls[0]
        self.assertEqual((img.dtype, img.ndim), (np.uint8, 2))

    def test_first_read_is_not_stable_second_equal_read_is(self):
        rig = Rig(['500M', '500M', '500M'])
        a = rig.step()
        self.assertEqual((a['m'], a['valid'], a['stable_m'], a['stable_t_ns'], a['reads']), (500, True, None, None, 1))
        self.assertEqual(rig.events, [])
        b = rig.step()
        self.assertEqual((b['stable_m'], b['stable_t_ns'], b['reads']), (500, 2000, 2))
        self.assertEqual(rig.events, [('perception', 'objective_dist', {'m': 500, 'raw': '500M', 't_ns': 2000})])
        c = rig.step()
        self.assertEqual((c['stable_m'], c['stable_t_ns']), (500, 3000))       # 확정이 이어지면 시각이 갱신된다
        self.assertEqual(len(rig.events), 1)                                    # 값이 같으니 사건은 한 번
        self.assertEqual(rig.bb.get('objective_dist'), c)

    def test_misread_between_keeps_old_stable_and_breaks_the_pair(self):
        rig = Rig(['500M', '500M', '5OOM', '500M', '550M', '550M'])
        rig.step(); rig.step()
        bad = rig.step()
        self.assertEqual((bad['m'], bad['valid'], bad['raw']), (None, False, '5OOM'))
        self.assertEqual((bad['stable_m'], bad['stable_t_ns']), (500, 2000))
        after = rig.step()                                       # 짝이 끊겼으니 이 읽기는 확정이 아니다
        self.assertEqual((after['m'], after['stable_m'], after['stable_t_ns']), (500, 500, 2000))
        diff = rig.step()                                        # 다른 값: 짝이 안 되고 지난 값은 남는다
        self.assertEqual((diff['m'], diff['stable_m'], diff['stable_t_ns']), (550, 500, 2000))
        new = rig.step()
        self.assertEqual((new['stable_m'], new['stable_t_ns']), (550, 6000))
        self.assertEqual([e[2]['m'] for e in rig.events], [500, 550])

    def test_far_jump_needs_four_equal_reads(self):
        # 14차 실측: 오른쪽 끝에 붙은 마커의 '500M'을 '300M'으로 3번 연달아 읽었다. 100 M 넘는 변화는 4번이 필요하다
        rig = Rig(['500M', '500M', '300M', '300M', '300M', '500M'])
        rig.step(); rig.step()
        for _ in range(3):
            out = rig.step()
            self.assertEqual(out['stable_m'], 500)
        self.assertEqual((rig.step()['stable_m'], [e[2]['m'] for e in rig.events]), (500, [500]))

    def test_far_jump_confirms_after_four_reads(self):
        rig = Rig(['15M', '15M', '500M', '500M', '500M', '500M'])        # 목표가 바뀌어 거리가 크게 뛴다
        rig.step(); rig.step()
        outs = [rig.step()['stable_m'] for _ in range(4)]
        self.assertEqual(outs, [15, 15, 15, 500])
        self.assertEqual([e[2]['m'] for e in rig.events], [15, 500])

    def test_edge_marker_far_jump_needs_ten_reads(self):
        # 21차(20261205-070830) 382~385초: 오른쪽 끝에 붙은 마커의 '500M'을 '0M'·'00M'으로 4번 넘게 읽어 0 M가 확정됐다
        rig = Rig(['500M', '500M'] + ['0M', '00M'] * 5)
        rig.step(); rig.step()
        rig.seen_img = marker_frame(cx=1262)                     # x 0.986 >= 1 - edge_margin: right
        outs = [rig.step()['stable_m'] for _ in range(10)]
        self.assertEqual(outs, [500] * 9 + [0])                  # 막지 않고 늦춘다(5초)
        self.assertEqual(rig.reader.stats()['suspect_reads'], 10)

    def test_edge_marker_near_change_is_unaffected(self):
        rig = Rig(['500M', '500M', '550M', '550M'])
        rig.step(); rig.step()
        rig.seen_img = marker_frame(cx=1262)
        self.assertEqual([rig.step()['stable_m'] for _ in range(2)], [500, 550])
        self.assertEqual(rig.reader.stats()['suspect_reads'], 0)

    def test_dropped_digit_far_jump_needs_ten_reads_on_screen_too(self):
        rig = Rig(['500M', '500M'] + ['00M'] * 4 + ['500M'])
        rig.step(); rig.step()
        outs = [rig.step()['stable_m'] for _ in range(5)]
        self.assertEqual(outs, [500] * 5)
        self.assertEqual([e[2]['m'] for e in rig.events], [500])

    def test_on_screen_far_jump_still_needs_four(self):
        rig = Rig(['500M', '500M'] + ['1200M'] * 4)              # 목표가 바뀌어 더 멀어졌다: 빠진 자리가 아니다
        rig.step(); rig.step()
        self.assertEqual([rig.step()['stable_m'] for _ in range(4)], [500, 500, 500, 1200])

    def test_dropped_digits(self):
        for raw, stable, want in (('00M', 500, True), ('0M', 500, True), ('50M', 500, True), ('300M', 500, False),
                                  ('1200M', 500, False), ('5M', 15, True), ('00M', None, False), ('M', 500, False),
                                  ('60M', 500, False)):
            with self.subTest(raw=raw, stable=stable):
                self.assertEqual(dropped_digits(raw, stable), want)

    def test_near_range_reads_within_tolerance_agree(self):
        # 걸으면서 가까운 거리를 읽으면 매번 몇 M씩 바뀐다(42, 39, 36). 100 M 아래에서는 5 M 차이까지 같은 값으로 본다
        rig = Rig(['42M', '39M', '36M', '20M'])
        outs = [rig.step()['stable_m'] for _ in range(4)]
        self.assertEqual(outs, [None, 39, 36, 36])                         # 36 -> 20은 16 M 차이라 짝이 아니다

    def test_far_range_needs_exact_equal_reads(self):
        rig = Rig(['500M', '503M', '503M'])                                 # 100 M 위에서는 똑같아야 한다
        outs = [rig.step()['stable_m'] for _ in range(3)]
        self.assertEqual(outs, [None, None, 503])

    def test_near_change_still_needs_two_reads(self):
        rig = Rig(['500M', '500M', '525M', '525M', '600M', '600M'])        # 25 M·75 M 변화는 두 번으로 확정
        for _ in range(6):
            rig.step()
        self.assertEqual([e[2]['m'] for e in rig.events], [500, 525, 600])

    def test_unseen_frame_neither_breaks_nor_extends_the_pair(self):
        rig = Rig(['500M', '500M'])
        rig.step()
        gap = rig.step(seen=False)
        self.assertEqual((gap['m'], gap['valid'], gap['reads']), (None, False, 1))
        done = rig.step()
        self.assertEqual((done['stable_m'], done['stable_t_ns'], done['reads']), (500, 3000, 2))

    def test_ocr_exception_is_counted_and_never_escapes(self):
        rig = Rig(raises=RuntimeError('boom'))
        self.assertIsNone(rig.step())
        self.assertIsNone(rig.step())
        st = rig.reader.stats()
        self.assertEqual(st['errors'], 2)
        self.assertIn('boom', st['last_error'])
        self.assertTrue(rig.reader.available)
        self.assertIsNone(rig.bb.get('objective_dist'))

    def test_ocr_self_counted_error_is_counted(self):
        rig = Rig(['500M'])
        orig = rig.ocr.read

        def failing(image):
            rig.ocr.errors += 1
            rig.ocr.last_error = 'timeout'
            return orig(image) and ''

        rig.ocr.read = failing
        self.assertIsNone(rig.step())
        self.assertEqual((rig.reader.stats()['errors'], rig.reader.stats()['last_error']), (1, 'timeout'))

    def test_unavailable_ocr_turns_off(self):
        rig = Rig(raises=OcrUnavailable('no tesseract'))
        self.assertIsNone(rig.step())
        self.assertFalse(rig.reader.available)
        self.assertEqual(rig.reader.stats()['errors'], 0)
        rig.reader.start()
        self.assertIsNone(rig.reader._thread)
        self.assertIsNone(rig.step())

    def test_none_ocr_is_unavailable(self):
        reader = MarkerDistReader(FakeSource(), MarkerParams.from_spec(SPEC), DistParams(), None, Blackboard())
        self.assertFalse(reader.available)
        self.assertIsNone(reader.step())

    def test_emit_failure_is_counted_not_raised(self):
        rig = Rig(['500M', '500M'])
        rig.reader._emit = lambda s, k, d: (_ for _ in ()).throw(ValueError('bad emit'))
        rig.step()
        out = rig.step()
        self.assertEqual(out['stable_m'], 500)
        self.assertEqual(rig.reader.stats()['errors'], 1)

    def test_source_error_is_counted(self):
        rig = Rig()
        rig.src.latest = lambda: (_ for _ in ()).throw(OSError('gone'))
        self.assertIsNone(rig.reader.step())
        self.assertEqual(rig.reader.stats()['errors'], 1)

    def test_stats_shape_and_timing(self):
        rig = Rig(['500M', '500M'])
        rig.step(); rig.step()
        st = rig.reader.stats()
        self.assertEqual((st['processed'], st['reads'], st['stable_m'], st['available']), (2, 2, 500, True))
        for k in ('errors', 'last_error', 'ocr_p50_ms', 'ocr_p95_ms'):
            self.assertIn(k, st)

    def test_bad_hz_is_rejected(self):
        with self.assertRaises(ValueError):
            MarkerDistReader(FakeSource(), MarkerParams.from_spec(SPEC), DistParams(hz=0), FakeOcr(), Blackboard())


class ThreadTest(unittest.TestCase):
    def test_thread_reads_and_stats_are_safe_while_running(self):
        bb = Blackboard()
        ocr = FakeOcr(['500M'] * 1000)
        reader = MarkerDistReader(CountingSource(marker_frame()), MarkerParams.from_spec(SPEC),
                                  DistParams(hz=100.0), ocr, bb)
        reader.start()
        first = reader._thread
        reader.start()                                            # 이미 돌면 새 스레드를 만들지 않는다
        self.assertIs(reader._thread, first)
        snaps = []
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and (not snaps or snaps[-1]['processed'] < 3):
            snaps.append(reader.stats())
            time.sleep(0.01)
        reader.stop()
        self.assertFalse(first.is_alive())
        self.assertGreaterEqual(reader.stats()['processed'], 3)
        self.assertEqual(bb.get('objective_dist')['stable_m'], 500)
        self.assertEqual(reader.stats()['errors'], 0)

    def test_thread_survives_ocr_errors(self):
        reader = MarkerDistReader(CountingSource(marker_frame()), MarkerParams.from_spec(SPEC),
                                  DistParams(hz=100.0), FakeOcr(raises=RuntimeError('x')), Blackboard())
        reader.start()
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and reader.stats()['errors'] < 3:
            time.sleep(0.01)
        alive = reader._thread.is_alive()
        reader.stop()
        self.assertTrue(alive)
        self.assertGreaterEqual(reader.stats()['errors'], 3)


class TesseractConfigTest(unittest.TestCase):
    def test_config_is_appended_to_command(self):
        run = FakeRun()
        TesseractOcr(exe='t', lang='eng', psm=7, run=run, config=['-c', 'tessedit_char_whitelist=0123456789M']).read(
            np.zeros((10, 20), np.uint8))
        self.assertEqual(run.calls[0][0], ['t', 'stdin', 'stdout', '--psm', '7', '-l', 'eng',
                                           '-c', 'tessedit_char_whitelist=0123456789M'])

    def test_default_command_is_unchanged(self):
        run = FakeRun()
        TesseractOcr(exe='t', run=run).read(np.zeros((10, 20), np.uint8))
        self.assertEqual(run.calls[0][0], ['t', 'stdin', 'stdout', '--psm', '7', '-l', 'eng'])


if __name__ == '__main__':
    unittest.main()
