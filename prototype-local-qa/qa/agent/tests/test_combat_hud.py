"""perception.combat 단위 시험. 1280x720 합성 프레임에 빨강/초록 띠를 칠해 비율과 히스테리시스를 검증한다."""
import unittest

import cv2
import numpy as np

from agent.perception.combat_hud import combat_ratio, make_signals

H, W = 720, 1280
RECT = (0.855, 0.235, 0.965, 0.27)
RED = [[[0, 120, 150], [8, 255, 255]], [[172, 120, 150], [180, 255, 255]]]
GREEN = [[[50, 100, 100], [80, 255, 255]]]


def _rgb(hsv):
    return tuple(int(v) for v in cv2.cvtColor(np.uint8([[hsv]]), cv2.COLOR_HSV2RGB)[0, 0])


def _frame(hsv=None, rect=RECT, frac=1.0):
    """검은 프레임. hsv가 있으면 rect 가로 앞쪽 frac 비율만 그 색으로 칠한다."""
    img = np.zeros((H, W, 3), np.uint8)
    if hsv is not None:
        x0, y0, x1, y1 = int(rect[0] * W), int(rect[1] * H), int(rect[2] * W), int(rect[3] * H)
        xe = x0 + int((x1 - x0) * frac)
        img[y0:y1, x0:xe] = _rgb(hsv)
    return img


def _spec(**kw):
    spec = {'checks': [{'rect': list(RECT), 'ranges': RED, 'gt': 0.3}]}
    spec.update(kw)
    return spec


class CombatRatioTest(unittest.TestCase):
    def test_full_red_band(self):
        self.assertAlmostEqual(combat_ratio(_frame((2, 200, 230)), RECT, RED), 1.0, places=3)

    def test_green_band_is_not_red(self):
        self.assertEqual(combat_ratio(_frame((60, 200, 200)), RECT, RED), 0.0)
        self.assertAlmostEqual(combat_ratio(_frame((60, 200, 200)), RECT, GREEN), 1.0, places=3)

    def test_partial_ratio(self):
        r = combat_ratio(_frame((2, 200, 230), frac=0.5), RECT, RED)
        self.assertAlmostEqual(r, 0.5, delta=0.03)

    def test_red_ranges_union(self):
        low, high = _frame((3, 200, 230)), _frame((176, 200, 230))
        self.assertAlmostEqual(combat_ratio(low, RECT, RED), 1.0, places=3)
        self.assertAlmostEqual(combat_ratio(high, RECT, RED), 1.0, places=3)
        self.assertEqual(combat_ratio(high, RECT, RED[:1]), 0.0)   # 한 범위만으로는 못 잡는다
        self.assertEqual(combat_ratio(low, RECT, RED[1:]), 0.0)

    def test_half_low_half_high_hue_sum(self):
        img = _frame((3, 200, 230), frac=0.5)
        x0, x1 = int(RECT[0] * W), int(RECT[2] * W)
        y0, y1 = int(RECT[1] * H), int(RECT[3] * H)
        img[y0:y1, x0 + (x1 - x0) // 2:x1] = _rgb((176, 200, 230))
        self.assertAlmostEqual(combat_ratio(img, RECT, RED), 1.0, delta=0.03)
        self.assertAlmostEqual(combat_ratio(img, RECT, RED[:1]), 0.5, delta=0.03)

    def test_range_bounds_inclusive(self):
        img = np.zeros((10, 10, 3), np.uint8)
        img[:] = _rgb((8, 120, 150))
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)[0, 0]
        edge = [[[int(hsv[0]), int(hsv[1]), int(hsv[2])], [int(hsv[0]), int(hsv[1]), int(hsv[2])]]]
        self.assertEqual(combat_ratio(img, (0, 0, 1, 1), edge), 1.0)

    def test_low_saturation_or_value_excluded(self):
        self.assertEqual(combat_ratio(_frame((2, 60, 230)), RECT, RED), 0.0)    # 옅은 색
        self.assertEqual(combat_ratio(_frame((2, 200, 90)), RECT, RED), 0.0)    # 어두운 색

    def test_empty_rect(self):
        img = _frame((2, 200, 230))
        self.assertEqual(combat_ratio(img, (0.5, 0.5, 0.5, 0.5), RED), 0.0)
        self.assertEqual(combat_ratio(img, (0.9, 0.9, 0.1, 0.1), RED), 0.0)


class MakeSignalsTest(unittest.TestCase):
    def test_return_shape(self):
        out = make_signals(_spec())(_frame())
        self.assertEqual(set(out), {'combat', 'combat_frac'})
        self.assertIs(type(out['combat']), bool)
        self.assertIs(type(out['combat_frac']), float)

    def test_signal_name_is_an_argument(self):
        # perception.talk_sub(대사 자막)가 같은 계산을 다른 이름으로 쓴다
        f = make_signals(_spec(on_frames=1), name='talk_sub')
        out = f(_frame((2, 200, 230)))
        self.assertEqual(set(out), {'talk_sub', 'talk_sub_frac'})
        self.assertIs(out['talk_sub'], True)

    def test_frac_is_first_check(self):
        spec = {'checks': [{'rect': list(RECT), 'ranges': RED, 'gt': 0.3},
                           {'rect': list(RECT), 'ranges': GREEN, 'gt': 0.3}]}
        out = make_signals(spec)(_frame((2, 200, 230)))
        self.assertAlmostEqual(out['combat_frac'], 1.0, places=3)

    def test_on_after_on_frames(self):
        sig = make_signals(_spec())
        red = _frame((2, 200, 230))
        self.assertFalse(sig(red)['combat'])
        self.assertFalse(sig(red)['combat'])
        self.assertTrue(sig(red)['combat'])           # 기본 on_frames 3
        self.assertTrue(sig(red)['combat'])

    def test_short_blip_ignored(self):
        sig = make_signals(_spec())
        red, safe = _frame((2, 200, 230)), _frame((60, 200, 200))
        for _ in range(5):
            self.assertFalse(sig(red)['combat'])      # 한 장 깜빡임
            self.assertFalse(sig(safe)['combat'])
        self.assertFalse(sig(red)['combat'])
        self.assertFalse(sig(red)['combat'])          # 연속 2장뿐이면 켜지지 않는다
        self.assertFalse(sig(safe)['combat'])

    def test_off_after_off_frames(self):
        sig = make_signals(_spec())
        red, safe = _frame((2, 200, 230)), _frame((60, 200, 200))
        for _ in range(3):
            sig(red)
        for _ in range(9):
            self.assertTrue(sig(safe)['combat'])      # 기본 off_frames 10 전에는 유지
        self.assertFalse(sig(safe)['combat'])

    def test_short_gap_does_not_end_combat(self):
        sig = make_signals(_spec())
        red, safe = _frame((2, 200, 230)), _frame((60, 200, 200))
        for _ in range(3):
            sig(red)
        for _ in range(9):
            sig(safe)
        self.assertTrue(sig(red)['combat'])           # 거짓 연속이 끊기면 꺼지지 않는다
        for _ in range(9):
            self.assertTrue(sig(safe)['combat'])
        self.assertFalse(sig(safe)['combat'])

    def test_custom_frames(self):
        sig = make_signals(_spec(on_frames=1, off_frames=2))
        red, safe = _frame((2, 200, 230)), _frame((60, 200, 200))
        self.assertTrue(sig(red)['combat'])
        self.assertTrue(sig(safe)['combat'])
        self.assertFalse(sig(safe)['combat'])

    def test_all_checks_must_pass(self):
        spec = _spec(on_frames=1, off_frames=1)
        spec['checks'].append({'rect': [0.0, 0.0, 0.1, 0.1], 'ranges': RED, 'gt': 0.3})   # 검은 자리: 거짓
        self.assertFalse(make_signals(spec)(_frame((2, 200, 230)))['combat'])
        img = _frame((2, 200, 230))
        img[0:int(0.1 * H), 0:int(0.1 * W)] = _rgb((2, 200, 230))
        self.assertTrue(make_signals(spec)(img)['combat'])

    def test_gt_is_strict(self):
        sig = make_signals(_spec(on_frames=1))
        spec = _spec(on_frames=1)
        spec['checks'][0]['gt'] = 1.0
        self.assertFalse(make_signals(spec)(_frame((2, 200, 230)))['combat'])   # 비율 1.0 > 1.0 은 거짓
        self.assertTrue(sig(_frame((2, 200, 230)))['combat'])

    def test_partial_band_threshold(self):
        sig = make_signals(_spec(on_frames=1))
        self.assertFalse(sig(_frame((2, 200, 230), frac=0.2))['combat'])
        self.assertTrue(make_signals(_spec(on_frames=1))(_frame((2, 200, 230), frac=0.5))['combat'])

    def test_empty_rect_never_combat(self):
        spec = {'checks': [{'rect': [0.5, 0.5, 0.5, 0.5], 'ranges': RED, 'gt': 0.0}], 'on_frames': 1}
        out = make_signals(spec)(_frame((2, 200, 230)))
        self.assertFalse(out['combat'])
        self.assertEqual(out['combat_frac'], 0.0)

    def test_instances_have_separate_state(self):
        a, b = make_signals(_spec(on_frames=1)), make_signals(_spec(on_frames=1))
        self.assertTrue(a(_frame((2, 200, 230)))['combat'])
        self.assertFalse(b(_frame((60, 200, 200)))['combat'])


if __name__ == '__main__':
    unittest.main()
