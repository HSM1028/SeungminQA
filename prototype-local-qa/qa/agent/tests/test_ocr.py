"""perception.ocr 단위 시험. 가짜 run으로 실제 Tesseract 없이 명령줄과 stdin을 확인한다."""
import io
import subprocess
import unittest
from unittest import mock

import numpy as np
from PIL import Image

from agent.perception import ocr as O
from agent.perception.ocr import OcrUnavailable, TesseractOcr, fuzzy, matches, normalize, prepare


class FakeRun:
    def __init__(self, stdout=b'Hold E\n\x0c', returncode=0, raises=None):
        self.stdout = stdout
        self.returncode = returncode
        self.raises = raises
        self.calls = []

    def __call__(self, cmd, **kw):
        self.calls.append((cmd, kw))
        if self.raises is not None:
            raise self.raises
        return subprocess.CompletedProcess(cmd, self.returncode, stdout=self.stdout, stderr=b'')


def img(h=10, w=20, v=0):
    return np.full((h, w, 3), v, dtype=np.uint8)


class TestTesseractOcr(unittest.TestCase):
    def test_command_line_and_png_stdin(self):
        run = FakeRun()
        ocr = TesseractOcr(exe='tess.exe', lang='eng', psm=7, timeout_s=2.5, run=run)
        image = np.zeros((12, 30, 3), dtype=np.uint8)
        image[:, :15] = 255
        self.assertEqual(ocr.read(image), 'Hold E')
        cmd, kw = run.calls[0]
        self.assertEqual(cmd, ['tess.exe', 'stdin', 'stdout', '--psm', '7', '-l', 'eng'])
        self.assertEqual(kw['timeout'], 2.5)
        self.assertTrue(kw['capture_output'])
        self.assertEqual(kw['input'][:8], b'\x89PNG\r\n\x1a\n')
        back = np.asarray(Image.open(io.BytesIO(kw['input'])).convert('RGB'))
        self.assertTrue(np.array_equal(back, image))

    def test_options_reach_command_line(self):
        run = FakeRun()
        TesseractOcr(exe='t', lang='kor', psm=6, run=run).read(img())
        self.assertEqual(run.calls[0][0][3:], ['--psm', '6', '-l', 'kor'])

    def test_timeout_gives_empty_and_counts_error(self):
        ocr = TesseractOcr(exe='t', run=FakeRun(raises=subprocess.TimeoutExpired('t', 3)))
        self.assertEqual(ocr.read(img()), '')
        self.assertEqual(ocr.errors, 1)

    def test_nonzero_exit_gives_empty_and_counts_error(self):
        ocr = TesseractOcr(exe='t', run=FakeRun(returncode=1, stdout=b'junk'))
        self.assertEqual(ocr.read(img()), '')
        self.assertEqual(ocr.errors, 1)

    def test_os_error_gives_empty(self):
        ocr = TesseractOcr(exe='t', run=FakeRun(raises=OSError('boom')))
        self.assertEqual(ocr.read(img()), '')
        self.assertEqual(ocr.errors, 1)

    def test_success_does_not_count_error(self):
        ocr = TesseractOcr(exe='t', run=FakeRun())
        ocr.read(img())
        self.assertEqual(ocr.errors, 0)

    def test_bad_utf8_is_replaced(self):
        ocr = TesseractOcr(exe='t', run=FakeRun(stdout=b'ab\xffcd'))
        self.assertEqual(ocr.read(img()), 'ab�cd')

    def test_gray_image_is_accepted(self):
        run = FakeRun()
        TesseractOcr(exe='t', run=run).read(np.zeros((5, 6), dtype=np.uint8))
        self.assertEqual(Image.open(io.BytesIO(run.calls[0][1]['input'])).size, (6, 5))

    def test_preprocess_enlarges_before_encoding(self):
        run = FakeRun()
        TesseractOcr(exe='t', run=run, preprocess=True).read(img(10, 20))
        self.assertEqual(Image.open(io.BytesIO(run.calls[0][1]['input'])).size, (40, 20))

    def test_no_window_flag(self):
        run = FakeRun()
        TesseractOcr(exe='t', run=run).read(img())
        self.assertEqual(run.calls[0][1]['creationflags'], getattr(subprocess, 'CREATE_NO_WINDOW', 0))


class TestFindExecutable(unittest.TestCase):
    def test_explicit_exe_wins(self):
        with mock.patch.object(O.shutil, 'which', return_value='/usr/bin/tesseract'):
            self.assertEqual(O.find_tesseract('mine.exe'), 'mine.exe')

    def test_path_before_default(self):
        with mock.patch.object(O.shutil, 'which', return_value='/usr/bin/tesseract'), \
                mock.patch.object(O.os.path, 'isfile', return_value=True):
            self.assertEqual(O.find_tesseract(), '/usr/bin/tesseract')

    def test_default_install_path(self):
        with mock.patch.object(O.shutil, 'which', return_value=None), \
                mock.patch.object(O.os.path, 'isfile', return_value=True):
            self.assertEqual(O.find_tesseract(), O.DEFAULT_EXE)

    def test_missing_raises_unavailable(self):
        with mock.patch.object(O.shutil, 'which', return_value=None), \
                mock.patch.object(O.os.path, 'isfile', return_value=False):
            with self.assertRaises(OcrUnavailable):
                O.find_tesseract()
            with self.assertRaises(OcrUnavailable):
                TesseractOcr()


class TestPrepare(unittest.TestCase):
    def bright_text_on_dark(self):
        a = np.zeros((10, 20, 3), dtype=np.uint8)
        a[3:7, 8:12] = 255
        return a

    def test_dark_background_is_inverted_in_auto(self):
        out = prepare(self.bright_text_on_dark())
        self.assertEqual(out.dtype, np.uint8)
        self.assertGreater(out.mean(), 190)          # 바탕이 밝아졌다
        self.assertLess(out[10, 20], 50)             # 글자 자리는 어둡다(확대 좌표)

    def test_light_background_is_kept_in_auto(self):
        a = 255 - self.bright_text_on_dark()
        out = prepare(a)
        self.assertGreater(out.mean(), 190)
        self.assertLess(out[10, 20], 50)

    def test_forced_invert_and_no_invert(self):
        a = self.bright_text_on_dark()
        self.assertLess(prepare(a, invert=False).mean(), 60)
        self.assertGreater(prepare(a, invert=True).mean(), 190)
        light = 255 - a
        self.assertLess(prepare(light, invert=True).mean(), 60)

    def test_scale_sets_output_size(self):
        a = np.zeros((10, 20, 3), dtype=np.uint8)
        self.assertEqual(prepare(a).shape, (20, 40))
        self.assertEqual(prepare(a, scale=3).shape, (30, 60))
        self.assertEqual(prepare(a, scale=1).shape, (10, 20))

    def test_gray_input(self):
        self.assertEqual(prepare(np.zeros((4, 6), dtype=np.uint8)).shape, (8, 12))


class TestCompare(unittest.TestCase):
    def test_normalize(self):
        self.assertEqual(normalize('  Hold   E \n'), 'hold e')
        self.assertEqual(normalize('A\tB\nC'), 'a b c')
        self.assertEqual(normalize(''), '')

    def test_matches(self):
        self.assertTrue(matches('  Press  HOLD E to open', 'hold e'))
        self.assertTrue(matches('hold e', 'Hold  E'))
        self.assertFalse(matches('terminal on', 'hold e'))
        self.assertFalse(matches('hold e', ''))

    def test_fuzzy_tolerates_one_edit(self):
        self.assertTrue(fuzzy('hoid e', 'hold e'))
        self.assertTrue(fuzzy('press hoid e to open', 'hold e'))
        self.assertTrue(fuzzy('[HOLD E]', 'hold e'))
        self.assertTrue(fuzzy('hold e', 'hold e'))

    def test_fuzzy_rejects_different_text(self):
        self.assertFalse(fuzzy('terminal on', 'hold e'))
        self.assertFalse(fuzzy('', 'hold e'))
        self.assertFalse(fuzzy('hold e', ''))

    def test_fuzzy_does_not_confuse_on_and_off(self):
        self.assertFalse(fuzzy('terminal off', 'terminal on'))
        self.assertTrue(fuzzy('terminai on', 'terminal on'))

    def test_fuzzy_short_pattern_must_be_exact(self):
        self.assertFalse(fuzzy('oq', 'ok'))
        self.assertTrue(fuzzy('ok', 'ok'))

    def test_fuzzy_max_edits(self):
        self.assertFalse(fuzzy('termixal oo', 'terminal on'))
        self.assertTrue(fuzzy('termixal oo', 'terminal on', max_edits=2))
        self.assertFalse(fuzzy('hoxd x', 'hold e', max_edits=2))   # 짧은 문구는 오차 1까지
        self.assertFalse(fuzzy('hoid e', 'hold e', max_edits=0))


if __name__ == '__main__':
    unittest.main()
