"""perception.motion 단위 시험. 난수로 만든 지도 그림을 미니맵 ROI에 붙이고 평행이동해 MotionTracker.update()를 직접 부른다."""
import unittest
from unittest import mock

import cv2
import numpy as np

from agent.perception import motion
from agent.perception.motion import (CROP_H, CROP_W, ROW_BOTTOM, ROW_TOP, SEG_MAX_AGE_MS, STALL_LOOK_MS,
                                     STALL_SPRINT_PX_S, STALL_WALK_PX_S, MotionTracker, minimap_crop, shift_px)

H, W = 338, 304
ROI = (0.25, 0.25, 0.75, 0.75)          # 이 프레임에서 x 76..228(152 px), y 84..253(169 px)
WORLD = cv2.GaussianBlur(np.random.default_rng(0).integers(0, 256, (600, 600)).astype(np.float32), (0, 0), 1.0)
OLD_LOOK = -10 ** 18
WALK = (0.0, False)
SPRINT = (0.0, True)
STILL = (None, False)


def ms_ns(ms):
    return int(ms * 1_000_000)


def frame(dy=0, dx=0):
    """지도 그림의 (dx, dy)부터를 ROI에 붙인 프레임."""
    img = np.zeros((H, W, 3), dtype=np.uint8)
    img[84:253, 76:228] = WORLD[200 + dy:369 + dy, 200 + dx:352 + dx, None]
    return img


class Rig:
    def __init__(self):
        self.tracker = MotionTracker(ROI)

    def step(self, t_ms, image=None, yaw=0.0, look=OLD_LOOK, move=WALK):
        return self.tracker.update(ms_ns(t_ms), frame() if image is None else image, yaw, look, move)


class TestMinimapCrop(unittest.TestCase):
    def test_shape_and_type(self):
        got = minimap_crop(frame(), ROI)
        self.assertEqual(got.shape, (int(ROW_BOTTOM * CROP_H) - int(ROW_TOP * CROP_H), CROP_W))
        self.assertEqual(got.dtype, np.float32)

    def test_a_dark_or_empty_roi_is_none(self):
        self.assertIsNone(minimap_crop(np.zeros((H, W, 3), dtype=np.uint8), ROI))
        self.assertIsNone(minimap_crop(np.full((H, W, 3), 120, dtype=np.uint8), ROI))
        self.assertIsNone(minimap_crop(frame(), (0.5, 0.5, 0.5, 0.5)))

    def test_shift_is_measured_in_pixels(self):
        base = minimap_crop(frame(), ROI)
        self.assertLess(shift_px(base, minimap_crop(frame(), ROI)), 0.05)
        self.assertAlmostEqual(shift_px(base, minimap_crop(frame(dy=6), ROI)), 6.0, delta=0.5)
        self.assertAlmostEqual(shift_px(base, minimap_crop(frame(dx=3, dy=4), ROI)), 5.0, delta=0.5)


class TestStalled(unittest.TestCase):
    def test_a_still_minimap_with_a_move_key_is_stalled_and_the_time_grows(self):
        r = Rig()
        got = [r.step(t) for t in (0, 500, 1000, 1500, 2000, 2500)]
        self.assertEqual([g['motion_stalled'] for g in got], [None, None, True, True, True, True])
        self.assertEqual([g['stalled_ms'] for g in got], [None, None, 1000, 1500, 2000, 2500])

    def test_a_flowing_minimap_is_not_stalled(self):
        r = Rig()
        got = [r.step(500 * i, frame(dy=-4 * i)) for i in range(5)]
        self.assertEqual([g['motion_stalled'] for g in got], [None, None, False, False, False])
        self.assertEqual([g['stalled_ms'] for g in got], [None, None, 0, 0, 0])

    def test_movement_ends_the_run_and_a_new_stall_counts_from_its_own_reference(self):
        r = Rig()
        for t in (0, 500, 1000):
            r.step(t)
        self.assertEqual(r.step(1500, frame(dy=8))['stalled_ms'], 0)
        self.assertIs(r.step(2000, frame(dy=16))['motion_stalled'], False)
        r.step(2500, frame(dy=16))
        got = r.step(3000, frame(dy=16))                       # 기준은 2000의 표본
        self.assertEqual((got['motion_stalled'], got['stalled_ms']), (True, 1000))

    def test_a_look_since_the_reference_is_unknown(self):
        for look_ms, want in ((900, None), (-STALL_LOOK_MS, None), (-STALL_LOOK_MS - 1, True)):
            with self.subTest(look_ms=look_ms):
                r = Rig()
                r.step(0)
                r.step(500)
                got = r.step(1000, look=ms_ns(look_ms))        # 기준은 0의 표본
                self.assertIs(got['motion_stalled'], want)
                self.assertEqual(got['stalled_ms'], 1000 if want else None)

    def test_a_missing_move_key_in_the_span_is_unknown(self):
        for gap in (0, 500, 1000):
            with self.subTest(gap=gap):
                r = Rig()
                for t in (0, 500, 1000):
                    got = r.step(t, move=STILL if t == gap else WALK)
                self.assertIsNone(got['motion_stalled'])
                self.assertIsNone(got['stalled_ms'])

    def test_unknown_forgets_the_run(self):
        r = Rig()
        for t in (0, 500, 1000):
            r.step(t)
        self.assertIsNone(r.step(1500, move=STILL)['stalled_ms'])
        for t in (2000, 2500):
            r.step(t)
        got = r.step(3000)
        self.assertEqual((got['motion_stalled'], got['stalled_ms']), (True, 1000))

    def test_too_few_or_too_old_samples_are_unknown(self):
        r = Rig()
        self.assertIsNone(r.step(0)['motion_stalled'])
        self.assertIsNone(r.step(700)['motion_stalled'])       # 800 ms보다 가깝다
        r = Rig()
        r.step(0)
        self.assertIsNone(r.step(1500)['motion_stalled'])      # 1400 ms보다 멀다

    def test_a_dark_frame_is_unknown(self):
        black = np.zeros((H, W, 3), dtype=np.uint8)
        for dark in (0, 1000):
            with self.subTest(dark=dark):
                r = Rig()
                for t in (0, 500, 1000):
                    got = r.step(t, black if t == dark else None)
                self.assertIsNone(got['motion_stalled'])

    def test_walking_and_sprinting_have_their_own_thresholds(self):
        between = (STALL_WALK_PX_S + STALL_SPRINT_PX_S) / 2
        cases = (('walk slow', (WALK,) * 3, STALL_WALK_PX_S / 2, True),
                 ('walk', (WALK,) * 3, between, False),
                 ('sprint', (SPRINT,) * 3, between, True),
                 ('sprint fast', (SPRINT,) * 3, STALL_SPRINT_PX_S * 1.5, False),
                 ('mixed', (SPRINT, WALK, SPRINT), between, False))
        for name, moves, px, want in cases:
            with self.subTest(name), mock.patch.object(motion, 'shift_px', return_value=px):
                r = Rig()
                for t, move in zip((0, 500, 1000), moves):
                    got = r.step(t, move=move)
                self.assertIs(got['motion_stalled'], want)     # 기준까지 1초라 px가 곧 px/s다

    def test_the_rate_is_per_second(self):
        with mock.patch.object(motion, 'shift_px', return_value=STALL_WALK_PX_S * 1.1):
            r = Rig()
            r.step(0)
            self.assertIs(r.step(1250)['motion_stalled'], True)     # 1.25초에 걸친 흐름이라 초당으로는 문턱 아래다

    def test_clear_forgets_everything(self):
        r = Rig()
        for t in (0, 500, 1000):
            r.step(t)
        r.tracker.clear()
        self.assertEqual(r.step(1500), {'motion_stalled': None, 'stalled_ms': None, 'came_from_bearing_deg': None})


class TestCameFrom(unittest.TestCase):
    def walk(self, r, moves, yaw=0.0, start=0):
        """500 ms 간격으로 지도가 흐르는 프레임을 주며 걷는다. 마지막 결과를 낸다."""
        for i, move in enumerate(moves):
            got = r.step(start + 500 * i, frame(dy=-4 * i), yaw=yaw, move=move)
        return got

    def test_after_walking_forward_the_way_back_is_behind(self):
        self.assertEqual(self.walk(Rig(), (WALK,) * 3)['came_from_bearing_deg'], 180.0)

    def test_after_turning_around_the_way_back_is_ahead(self):
        r = Rig()
        self.walk(r, (WALK,) * 3)
        got = r.step(1500, yaw=180.0, look=ms_ns(1400), move=STILL)
        self.assertEqual(got['came_from_bearing_deg'], 0.0)

    def test_the_bearing_follows_the_move_direction_and_the_current_yaw(self):
        self.assertEqual(self.walk(Rig(), ((90.0, False),) * 3)['came_from_bearing_deg'], -90.0)
        self.assertEqual(self.walk(Rig(), ((180.0, False),) * 3)['came_from_bearing_deg'], 0.0)
        r = Rig()
        self.walk(r, (WALK,) * 3, yaw=30.0)
        self.assertEqual(r.step(1500, yaw=90.0, move=STILL)['came_from_bearing_deg'], 120.0)   # world 210, 몸은 90

    def test_a_short_walk_is_unknown_but_a_sprint_counts_three_times(self):
        self.assertIsNone(self.walk(Rig(), (WALK,) * 2)['came_from_bearing_deg'])
        self.assertEqual(self.walk(Rig(), (SPRINT,) * 2)['came_from_bearing_deg'], 180.0)

    def test_a_long_gap_counts_as_half_a_second(self):
        r = Rig()
        r.step(0)
        self.assertIsNone(r.step(1900, frame(dy=-8))['came_from_bearing_deg'])

    def test_going_back_and_forth_is_unknown(self):
        got = self.walk(Rig(), (WALK, (180.0, False), WALK, (180.0, False), WALK))
        self.assertIsNone(got['came_from_bearing_deg'])

    def test_old_segments_are_dropped(self):
        r = Rig()
        self.walk(r, (WALK, WALK, STILL))
        self.assertEqual(r.step(500 + SEG_MAX_AGE_MS, move=STILL)['came_from_bearing_deg'], 180.0)
        self.assertIsNone(r.step(501 + SEG_MAX_AGE_MS, move=STILL)['came_from_bearing_deg'])

    def test_stalled_segments_are_not_counted(self):
        r = Rig()
        self.walk(r, (WALK,) * 3)                              # 북쪽으로 1초(마지막 지도 위치 dy=-8)
        r.step(1500, frame(dy=-8), yaw=90.0)
        got = r.step(2000, frame(dy=-8), yaw=90.0)             # 1000부터 정체: 그 뒤 구간을 지운다
        self.assertIs(got['motion_stalled'], True)
        self.assertEqual(got['came_from_bearing_deg'], 90.0)   # 남쪽(world 180)은 동쪽을 보는 몸의 오른쪽
        for t in (2500, 3000):
            got = r.step(t, frame(dy=-8), yaw=90.0)
        self.assertEqual(got['came_from_bearing_deg'], 90.0)


if __name__ == '__main__':
    unittest.main()
