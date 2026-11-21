"""perception.signals 단위 시험. 합성 이미지로 신호 함수를 검증한다."""
import unittest

import numpy as np

from agent.perception import signals as sg

H, W = 180, 320


def solid(v):
    return np.full((H, W, 3), v, dtype=np.uint8)


def left_bright():
    img = np.full((H, W, 3), 50, dtype=np.uint8)
    img[:, :W // 2] = 200
    return img


def top_bright():
    img = np.full((H, W, 3), 50, dtype=np.uint8)
    img[:H // 2] = 200
    return img


def cells(seed):
    """10픽셀 칸마다 무작위 회색인 이미지. 썸네일(32x18)의 한 칸과 정확히 겹친다."""
    g = np.random.default_rng(seed).integers(0, 256, size=(18, 32), dtype=np.uint8)
    big = np.repeat(np.repeat(g, 10, axis=0), 10, axis=1)
    return np.stack([big] * 3, axis=2)


class ThumbnailTest(unittest.TestCase):
    def test_shape_dtype_range(self):
        t = sg.thumbnail(left_bright())
        self.assertEqual(t.shape, (18, 32))
        self.assertEqual(t.dtype, np.float32)
        self.assertGreaterEqual(float(t.min()), 0.0)
        self.assertLessEqual(float(t.max()), 1.0)

    def test_custom_size_and_values(self):
        t = sg.thumbnail(solid(255), size=(16, 9))
        self.assertEqual(t.shape, (9, 16))
        self.assertTrue(np.allclose(t, 1.0))
        self.assertTrue(np.allclose(sg.thumbnail(solid(0)), 0.0))


class MotionDarknessTest(unittest.TestCase):
    def test_motion(self):
        a = sg.thumbnail(left_bright())
        self.assertEqual(sg.motion(a, a), 0.0)
        self.assertEqual(sg.motion(None, a), 0.0)
        black, white = sg.thumbnail(solid(0)), sg.thumbnail(solid(255))
        self.assertAlmostEqual(sg.motion(black, white), 1.0, places=5)
        self.assertGreater(sg.motion(sg.thumbnail(left_bright()), sg.thumbnail(top_bright())), 0.1)

    def test_darkness(self):
        self.assertAlmostEqual(sg.darkness(sg.thumbnail(solid(0))), 1.0, places=5)
        self.assertAlmostEqual(sg.darkness(sg.thumbnail(solid(255))), 0.0, places=5)
        self.assertGreater(sg.darkness(sg.thumbnail(solid(30))), sg.darkness(sg.thumbnail(solid(200))))


class LetterboxTest(unittest.TestCase):
    def test_true_with_black_bands(self):
        img = solid(128)
        img[:20] = 0
        img[-20:] = 0
        self.assertTrue(sg.letterbox(img))

    def test_false_cases(self):
        self.assertFalse(sg.letterbox(solid(0)))      # 전부 검음
        self.assertFalse(sg.letterbox(solid(128)))    # 띠 없음
        only_top = solid(128)
        only_top[:20] = 0
        self.assertFalse(sg.letterbox(only_top))      # 한쪽만


class RoiTest(unittest.TestCase):
    def test_crop_content(self):
        img = np.zeros((100, 200, 3), dtype=np.uint8)
        img[:50, 100:] = 255
        r = sg.roi(img, (0.5, 0.0, 1.0, 0.5))
        self.assertEqual(r.shape, (50, 100, 3))
        self.assertTrue((r == 255).all())

    def test_out_of_range_is_clipped(self):
        img = np.zeros((100, 200, 3), dtype=np.uint8)
        self.assertEqual(sg.roi(img, (-0.5, -0.5, 0.25, 1.5)).shape, (100, 50, 3))
        self.assertEqual(sg.roi(img, (0.0, 0.0, 1.0, 1.0)).shape, (100, 200, 3))

    def test_never_empty(self):
        img = np.zeros((100, 200, 3), dtype=np.uint8)
        self.assertEqual(sg.roi(img, (2.0, 2.0, 3.0, 3.0)).shape, (1, 1, 3))
        self.assertEqual(sg.roi(img, (0.5, 0.5, 0.5, 0.5)).shape, (1, 1, 3))


class FingerprintTest(unittest.TestCase):
    def test_format(self):
        fp = sg.place_fingerprint(left_bright())
        self.assertEqual(len(fp), 16)
        int(fp, 16)

    def test_same_image_same_fingerprint(self):
        a = sg.place_fingerprint(left_bright())
        self.assertEqual(a, sg.place_fingerprint(left_bright()))
        self.assertEqual(sg.fingerprint_distance(a, a), 0)

    def test_small_noise_is_close(self):
        rng = np.random.default_rng(1)
        img = left_bright().astype(np.int16) + rng.integers(-3, 4, size=(H, W, 3))
        noisy = np.clip(img, 0, 255).astype(np.uint8)
        d = sg.fingerprint_distance(sg.place_fingerprint(left_bright()), sg.place_fingerprint(noisy))
        self.assertLessEqual(d, 4)

    def test_small_shift_is_close(self):
        shifted = np.full((H, W, 3), 50, dtype=np.uint8)
        shifted[:, :W // 2 + 10] = 200
        d = sg.fingerprint_distance(sg.place_fingerprint(left_bright()), sg.place_fingerprint(shifted))
        self.assertLessEqual(d, 8)

    def test_different_image_is_far(self):
        d = sg.fingerprint_distance(sg.place_fingerprint(left_bright()), sg.place_fingerprint(top_bright()))
        self.assertEqual(d, 32)

    def test_distance_rejects_length_mismatch(self):
        with self.assertRaises(ValueError):
            sg.fingerprint_distance('00ff', '00ff00')


class FlowBiasTest(unittest.TestCase):
    def test_none_and_static(self):
        t = sg.thumbnail(cells(0))
        self.assertEqual(sg.flow_bias(None, t), (0.0, 0.0))
        self.assertEqual(sg.flow_bias(t, t), (0.0, 0.0))

    def test_shift_right(self):
        prev = sg.thumbnail(cells(0))
        cur = sg.thumbnail(np.roll(cells(0), 20, axis=1))  # 두 칸 오른쪽
        fx, fy = sg.flow_bias(prev, cur)
        self.assertGreater(fx, 0.0)
        self.assertEqual(fy, 0.0)

    def test_shift_left(self):
        prev = sg.thumbnail(cells(0))
        cur = sg.thumbnail(np.roll(cells(0), -20, axis=1))
        fx, fy = sg.flow_bias(prev, cur)
        self.assertLess(fx, 0.0)
        self.assertEqual(fy, 0.0)

    def test_shift_down_and_up(self):
        prev = sg.thumbnail(cells(0))
        fx, fy = sg.flow_bias(prev, sg.thumbnail(np.roll(cells(0), 10, axis=0)))
        self.assertGreater(fy, 0.0)
        self.assertEqual(fx, 0.0)
        fx, fy = sg.flow_bias(prev, sg.thumbnail(np.roll(cells(0), -10, axis=0)))
        self.assertLess(fy, 0.0)

    def test_range(self):
        prev = sg.thumbnail(cells(0))
        fx, fy = sg.flow_bias(prev, sg.thumbnail(np.roll(cells(0), 30, axis=1)))
        self.assertLessEqual(abs(fx), 1.0)
        self.assertLessEqual(abs(fy), 1.0)


if __name__ == '__main__':
    unittest.main()
