"""perception.encoder 시험. torch 없이 도는 CPU 시험이다(인코더 모델은 올리지 않는다).

핵심은 재생 경로(녹화기가 저장한 JPEG를 읽음)와 실행 경로(메모리 프레임을 jpeg_roundtrip)가 같은 인코더 입력을 만든다는 것이다.
"""
import ast
import inspect
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from agent.contracts import Frame
from agent.eval import place_eval
from agent.harness.recorder import FrameRecorder
from agent.perception import encoder


def pattern(h=90, w=160):
    """무작위가 아닌 결정적 무늬: 가로 기울기(R), 세로 기울기(G), 블록 몇 개(B와 밝은 칸)."""
    y, x = np.mgrid[0:h, 0:w]
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[..., 0] = (x * 255 // (w - 1)).astype(np.uint8)
    img[..., 1] = (y * 255 // (h - 1)).astype(np.uint8)
    img[..., 2] = (((x // 16) + (y // 16)) % 2 * 200).astype(np.uint8)
    img[30:50, 40:70] = (250, 20, 30)
    img[60:80, 100:150] = (10, 240, 120)
    return img


class FakeSource:
    def __init__(self, image):
        self.frame = Frame(1, 1_000_000_000, image)

    def latest(self):
        return self.frame


class ReplayRuntimeParityTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def record(self, image):
        """FrameRecorder의 실제 저장 경로로 JPEG를 쓰고 그 경로를 돌려준다."""
        r = FrameRecorder(FakeSource(image), self.dir, clock=lambda: 0)
        path = r.step()
        self.assertIsNotNone(path)
        return path

    def test_runtime_path_equals_replay_path(self):
        orig = pattern()
        path = self.record(orig)
        with Image.open(path) as im:                                # place_eval._rows와 같은 읽기
            replay = np.asarray(im.convert('RGB'))
        runtime = encoder.jpeg_roundtrip(orig)
        self.assertEqual((runtime.shape, runtime.dtype), (orig.shape, np.uint8))
        self.assertFalse(np.array_equal(runtime, orig))             # JPEG 손실이 실제로 있다
        self.assertTrue(np.array_equal(runtime, replay))
        self.assertTrue(np.array_equal(encoder.encoder_input(runtime), encoder.encoder_input(replay)))

    def test_recorder_default_quality_matches_replay_quality(self):
        default = inspect.signature(FrameRecorder.__init__).parameters['quality'].default
        self.assertEqual(default, encoder.REPLAY_JPEG_QUALITY)
        self.assertEqual(encoder.REPLAY_JPEG_QUALITY, 80)

    def test_jpeg_roundtrip_uses_given_quality(self):
        orig = pattern()
        self.assertFalse(np.array_equal(encoder.jpeg_roundtrip(orig, quality=10), encoder.jpeg_roundtrip(orig)))


class AliasTest(unittest.TestCase):
    def test_place_eval_uses_the_same_function_objects(self):
        self.assertIs(place_eval._load_encoder, encoder.load_encoder)
        self.assertIs(place_eval._encoder_input, encoder.encoder_input)

    def test_place_eval_hud_crop_is_the_same_value(self):
        self.assertEqual(place_eval._HUD_FRAC, encoder.HUD_FRAC)

    def test_encoder_input_shape_and_hud_crop(self):
        arr = np.zeros((100, 80, 3), dtype=np.uint8)
        arr[:14] = (250, 0, 250)
        arr[14:] = (10, 100, 200)
        out = encoder.encoder_input(arr)
        self.assertEqual((out.shape, out.dtype), ((224, 224, 3), np.uint8))
        self.assertTrue(np.all(out == (10, 100, 200)))


class NormalizeRowsTest(unittest.TestCase):
    V = np.random.default_rng(0).standard_normal((7, 768)).astype(np.float32)

    def test_bit_identical_to_the_old_expression(self):
        v = self.V
        old = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
        got = encoder.normalize_rows(v)
        self.assertEqual(got.dtype, np.float32)
        self.assertTrue(np.array_equal(got, old))

    def test_float64_input_gives_float32(self):
        got = encoder.normalize_rows(self.V.astype(np.float64))
        self.assertEqual(got.dtype, np.float32)
        self.assertTrue(np.array_equal(got, encoder.normalize_rows(self.V)))

    def test_one_row_at_a_time_equals_batch(self):
        batch = encoder.normalize_rows(self.V)
        for i in range(len(self.V)):
            self.assertTrue(np.array_equal(encoder.normalize_rows(self.V[i:i + 1])[0], batch[i]), i)

    def test_zero_vector_stays_finite(self):
        v = self.V.copy()
        v[2] = 0.0
        got = encoder.normalize_rows(v)
        self.assertTrue(np.isfinite(got).all())
        self.assertTrue(np.all(got[2] == 0.0))
        self.assertAlmostEqual(float(np.linalg.norm(got[0])), 1.0, places=5)


class LoadEncoderTest(unittest.TestCase):
    def test_no_module_level_torch_or_timm_import(self):
        tree = ast.parse(inspect.getsource(encoder))
        heavy = ('torch', 'timm')
        for node in tree.body:
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or '']
            else:
                continue
            for n in names:
                self.assertNotIn(n.split('.')[0], heavy, f'모듈 최상단에서 {n}을 가져온다')

    def test_unknown_name_raises_before_importing_torch(self):
        with mock.patch.dict(sys.modules, {'torch': None, 'timm': None}):    # 가져오면 ImportError가 난다
            with self.assertRaisesRegex(ValueError, '모르는 인코더'):
                encoder.load_encoder('없는이름')

    def test_missing_torch_raises_value_error(self):
        with mock.patch.dict(sys.modules, {'torch': None, 'timm': None}):
            with self.assertRaisesRegex(ValueError, '인코더를 쓰려면 torch와 timm이 필요합니다'):
                encoder.load_encoder('dinov2_vits14')


if __name__ == '__main__':
    unittest.main()
