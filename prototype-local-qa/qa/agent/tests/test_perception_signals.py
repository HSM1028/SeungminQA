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


def hud_frame(seed=0, hud=None):
    """1280x720 장면. hud=(x0, y0, x1, y1) 픽셀 사각형이 있으면 그 안을 seed가 1이면 어둡게(40), 아니면 밝게(220) 채운다."""
    img = np.random.default_rng(100).integers(0, 255, (720, 1280, 3), dtype=np.uint8)
    img = np.repeat(np.repeat(img[::40, ::40], 40, axis=0), 40, axis=1)[:720, :1280].copy()
    if hud is not None:
        x0, y0, x1, y1 = hud
        img[y0:y1, x0:x1] = 40 if seed == 1 else 220
    return img


MINIMAP = [0.8, 0.0, 1.0, 0.3]
MINIMAP_PX = (1024, 0, 1280, 216)


class CellMaskTest(unittest.TestCase):
    SHAPE = (36, 64)

    def test_default_include_is_everything(self):
        self.assertTrue(sg.cell_mask(self.SHAPE, [0, 0, 1, 1]).all())

    def test_exclude_removes_overlapping_cells(self):
        m = sg.cell_mask(self.SHAPE, [0, 0, 1, 1], [MINIMAP])
        self.assertEqual(m.shape, self.SHAPE)
        self.assertFalse(m[0, 51:].any())          # 0.8*64 = 51.2 -> 51번 칸부터 뺀다(조금이라도 겹치면 뺀다)
        self.assertTrue(m[0, :51].all())
        self.assertFalse(m[:11, 63].any())         # 0.3*36 = 10.8 -> 0..10행
        self.assertTrue(m[11:, 51:].all())

    def test_cell_edges_do_not_leak_on_float_error(self):
        # 0.1*30 같은 값이 칸 경계 바로 위로 올라가도 한 칸이 더 빠지면 안 된다
        m = sg.cell_mask((10, 30), [0, 0, 1, 1], [[0.0, 0.0, 0.1, 1.0]])
        self.assertEqual(int((~m[0]).sum()), 3)

    def test_include_limits_cells(self):
        m = sg.cell_mask(self.SHAPE, [0, 0.5, 1, 1])
        self.assertFalse(m[:18].any())
        self.assertTrue(m[18:].all())

    def test_include_minus_exclude(self):
        m = sg.cell_mask(self.SHAPE, [0, 0, 0.5, 0.5], [[0.25, 0.0, 0.5, 0.5]])
        self.assertEqual(int(m.sum()), 18 * 16)

    def test_everything_excluded_leaves_nothing(self):
        self.assertFalse(sg.cell_mask(self.SHAPE, [0, 0, 0.5, 0.5], [[0, 0, 0.6, 0.6]]).any())


class MaskedMotionTest(unittest.TestCase):
    SHAPE = (36, 64)

    def thumbs(self, a, b):
        return sg.thumbnail(a, sg.SELF_MOTION_SIZE), sg.thumbnail(b, sg.SELF_MOTION_SIZE)

    def test_size_constant(self):
        self.assertEqual(sg.SELF_MOTION_SIZE, (64, 36))

    def test_first_frame_is_zero(self):
        mask = sg.cell_mask(self.SHAPE, [0, 0, 1, 1])
        self.assertEqual(sg.masked_motion(None, sg.thumbnail(hud_frame(), sg.SELF_MOTION_SIZE), mask), 0.0)

    def test_empty_mask_is_none(self):
        mask = np.zeros(self.SHAPE, dtype=bool)
        t = sg.thumbnail(hud_frame(), sg.SELF_MOTION_SIZE)
        self.assertIsNone(sg.masked_motion(t, t, mask))
        self.assertIsNone(sg.masked_motion(None, t, mask))     # 첫 프레임이어도 잴 칸이 없으면 None

    def test_full_mask_mean_equals_plain_motion(self):
        a, b = self.thumbs(solid(30), solid(130))
        mask = sg.cell_mask(self.SHAPE, [0, 0, 1, 1])
        self.assertAlmostEqual(sg.masked_motion(a, b, mask), sg.motion(a, b), places=6)

    def test_hud_only_change_is_zero_when_masked(self):
        a, b = self.thumbs(hud_frame(1, MINIMAP_PX), hud_frame(2, MINIMAP_PX))
        plain = sg.motion(a, b)
        masked = sg.masked_motion(a, b, sg.cell_mask(self.SHAPE, [0, 0, 1, 1], [MINIMAP]))
        self.assertGreater(plain, 0.01)
        self.assertEqual(masked, 0.0)

    def test_scene_change_outside_hud_is_seen(self):
        a = hud_frame(1, MINIMAP_PX)
        b = hud_frame(1, MINIMAP_PX)
        b[300:700, 100:900] = 255 - b[300:700, 100:900]
        ta, tb = self.thumbs(a, b)
        self.assertGreater(sg.masked_motion(ta, tb, sg.cell_mask(self.SHAPE, [0, 0, 1, 1], [MINIMAP])), 0.05)

    def test_median_ignores_a_small_moving_patch_but_mean_does_not(self):
        a = np.zeros(self.SHAPE, dtype=np.float32)
        b = a.copy()
        b[:4, :8] = 1.0                                     # 2304칸 중 32칸(1.4%)만 크게 바뀐다
        mask = np.ones(self.SHAPE, dtype=bool)
        self.assertGreater(sg.masked_motion(a, b, mask, 'mean'), 0.01)
        self.assertEqual(sg.masked_motion(a, b, mask, 'median'), 0.0)

    def test_median_of_odd_cells(self):
        a = np.zeros((1, 3), dtype=np.float32)
        b = np.array([[0.1, 0.5, 0.2]], dtype=np.float32)
        self.assertAlmostEqual(sg.masked_motion(a, b, np.ones((1, 3), dtype=bool), 'median'), 0.2, places=6)
        self.assertAlmostEqual(sg.masked_motion(a, b, np.ones((1, 3), dtype=bool), 'mean'), 0.8 / 3, places=6)

    def test_unknown_stat_rejected(self):
        t = sg.thumbnail(solid(1), sg.SELF_MOTION_SIZE)
        with self.assertRaises(ValueError):
            sg.masked_motion(t, t, np.ones(self.SHAPE, dtype=bool), 'max')

    def test_result_is_a_python_float_in_range(self):
        a, b = self.thumbs(solid(0), solid(255))
        v = sg.masked_motion(a, b, sg.cell_mask(self.SHAPE, [0, 0, 1, 1]))
        self.assertIs(type(v), float)
        self.assertLessEqual(v, 1.0)


if __name__ == '__main__':
    unittest.main()
