"""perception.freespace 단위 시험. 1280x720 합성 이미지로 값싼 화면 단서를 검증한다."""
import json
import unittest

import numpy as np

from agent.perception import freespace as fs

H, W = 720, 1280
TASK = [0.008, 0.015, 0.24, 0.085]
PROMPT = [0.40, 0.545, 0.60, 0.62]
DOOR_LO = [5, 45, 30]
DOOR_HI = [25, 200, 125]
DOOR_RGB = (102, 85, 72)  # 실제 문 판(밝은 쪽)의 색. HSV로 약 (13, 76, 102)
WALL_RGB = (90, 100, 110)


def solid(rgb):
    img = np.empty((H, W, 3), dtype=np.uint8)
    img[:] = rgb
    return img


def noisy(seed, amp=60, base=128):
    rng = np.random.default_rng(seed)
    cells = rng.integers(-amp, amp + 1, size=(36, 64)).astype(np.int16) + base
    big = np.repeat(np.repeat(cells, 20, axis=0), 20, axis=1)
    return np.stack([np.clip(big, 0, 255).astype(np.uint8)] * 3, axis=2)


def px(rect):
    """비율 영역을 픽셀 (x0, y0, x1, y1)로."""
    return int(rect[0] * W), int(rect[1] * H), int(np.ceil(rect[2] * W)), int(np.ceil(rect[3] * H))


def with_prompt_box(bg, fill_scale=0.4):
    """bg 위에 아레나 안내 상자(1280x720에서 220x40 px)와 획 모양 흰 글자를 그린다."""
    img = bg.copy()
    box = img[400:440, 530:750].astype(np.float32) * fill_scale
    img[400:440, 530:750] = box.astype(np.uint8)
    for x in range(600, 680, 8):  # 세로 획 10개. 글자 픽셀이 안쪽 영역의 약 6 %
        img[412:428, x:x + 2] = 255
    return img


def with_door(bg, x0, x1, y0, y1):
    img = bg.copy()
    img[y0:y1, x0:x1] = DOOR_RGB
    return img


class NearWallTest(unittest.TestCase):
    def test_range_and_type(self):
        for img in (solid(0), solid(255), solid(WALL_RGB), noisy(1), noisy(2, amp=127)):
            v = fs.near_wall(img, [TASK, PROMPT])
            self.assertIsInstance(v, float)
            self.assertGreaterEqual(v, 0.0)
            self.assertLessEqual(v, 1.0)

    def test_blank_screen_is_closer_than_busy_screen(self):
        self.assertGreater(fs.near_wall(solid(WALL_RGB)), fs.near_wall(noisy(3)))
        self.assertAlmostEqual(fs.near_wall(solid(WALL_RGB)), 1.0)
        self.assertAlmostEqual(fs.near_wall(noisy(3, amp=100)), 0.0)

    def test_monotone_in_texture(self):
        vals = [fs.near_wall(noisy(4, amp=a)) for a in (0, 2, 6, 20, 80)]
        self.assertEqual(vals, sorted(vals, reverse=True))
        self.assertGreater(vals[0], vals[-1])

    def test_hud_only_pattern_barely_changes_value(self):
        base = solid(WALL_RGB)
        busy_hud = base.copy()
        pat = noisy(5, amp=120)
        for r in (TASK, PROMPT):
            x0, y0, x1, y1 = px(r)
            busy_hud[y0:y1, x0:x1] = pat[y0:y1, x0:x1]
        rois = [TASK, PROMPT]
        self.assertAlmostEqual(fs.near_wall(busy_hud, rois), fs.near_wall(base, rois), delta=0.02)
        # 가리지 않으면 그 무늬가 값을 크게 바꾼다(시험이 의미 있다는 증거)
        self.assertLess(fs.near_wall(busy_hud), fs.near_wall(base) - 0.3)

    def test_crosshair_is_ignored(self):
        base = solid(WALL_RGB)
        cross = base.copy()
        cross[352:368, 639:641] = 255
        cross[359:361, 632:648] = 255
        self.assertAlmostEqual(fs.near_wall(cross), fs.near_wall(base), delta=0.02)

    def test_deterministic(self):
        img = noisy(6)
        self.assertEqual(fs.near_wall(img, [TASK, PROMPT]), fs.near_wall(img.copy(), [TASK, PROMPT]))


class PromptPresentTest(unittest.TestCase):
    def test_dark_box_with_text_on_dark_scene(self):
        self.assertTrue(fs.prompt_present(with_prompt_box(solid((50, 45, 40))), PROMPT))

    def test_box_on_bright_floor_and_mid_scene(self):
        self.assertTrue(fs.prompt_present(with_prompt_box(solid((215, 210, 195))), PROMPT))
        self.assertTrue(fs.prompt_present(with_prompt_box(solid(WALL_RGB)), PROMPT))

    def test_bright_flat_floor_is_false(self):
        self.assertFalse(fs.prompt_present(solid((215, 210, 195)), PROMPT))
        self.assertFalse(fs.prompt_present(solid(255), PROMPT))

    def test_dark_flat_is_false(self):
        self.assertFalse(fs.prompt_present(solid(30), PROMPT))
        self.assertFalse(fs.prompt_present(solid(0), PROMPT))

    def test_floor_edge_in_roi_is_false(self):
        """밝은 바닥판의 경계가 영역을 가로질러도 안내가 아니다."""
        img = solid((70, 72, 72))
        img[425:, :] = (222, 214, 200)
        self.assertFalse(fs.prompt_present(img, PROMPT))
        slant = solid((70, 72, 72))
        for x in range(512, 768):
            slant[400 + (x - 512) // 8:, x] = (222, 214, 200)
        self.assertFalse(fs.prompt_present(slant, PROMPT))

    def test_box_without_text_is_false(self):
        img = solid(WALL_RGB)
        img[400:440, 530:750] = (img[400:440, 530:750] * 0.4).astype(np.uint8)
        self.assertFalse(fs.prompt_present(img, PROMPT))

    def test_result_is_bool_and_deterministic(self):
        img = with_prompt_box(solid(WALL_RGB))
        a, b = fs.prompt_present(img, PROMPT), fs.prompt_present(img.copy(), PROMPT)
        self.assertIs(type(a), bool)
        self.assertEqual(a, b)


class DoorBlobTest(unittest.TestCase):
    def find(self, img, min_width=0.04, rois=None, **kw):
        return fs.door_blob(img, DOOR_LO, DOOR_HI, min_width, rois, **kw)

    def test_tall_plate_right_is_door_with_positive_bearing(self):
        seen, bearing, width = self.find(with_door(solid(WALL_RGB), 900, 1000, 0, 400))
        self.assertTrue(seen)
        self.assertGreater(bearing, 0.0)
        self.assertAlmostEqual(bearing, 33.5, delta=2.0)  # atan(0.484 * tan(53.75 도))
        self.assertAlmostEqual(width, 100 / W, delta=0.01)

    def test_tall_plate_left_has_negative_bearing(self):
        seen, bearing, _ = self.find(with_door(solid(WALL_RGB), 280, 380, 0, 400))
        self.assertTrue(seen)
        self.assertAlmostEqual(bearing, -33.5, delta=2.0)

    def test_centered_plate_has_zero_bearing(self):
        seen, bearing, _ = self.find(with_door(solid(WALL_RGB), 600, 680, 0, 400))
        self.assertTrue(seen)
        self.assertAlmostEqual(bearing, 0.0, delta=1.5)

    def test_hfov_changes_bearing(self):
        img = with_door(solid(WALL_RGB), 900, 1000, 0, 400)
        wide = self.find(img, hfov_deg=107.5)[1]
        narrow = self.find(img, hfov_deg=60.0)[1]
        self.assertGreater(wide, narrow)
        self.assertAlmostEqual(narrow, np.degrees(np.arctan(0.484 * np.tan(np.radians(30)))), delta=2.0)

    def test_low_box_is_not_door(self):
        img = with_door(solid(WALL_RGB), 400, 600, 520, 700)  # 높이 0.25, 폭 0.16
        self.assertEqual(self.find(img), (False, 0.0, 0.0))

    def test_narrow_plate_is_not_door(self):
        img = with_door(solid(WALL_RGB), 900, 920, 0, 500)  # 폭 0.016 < 0.04
        self.assertEqual(self.find(img, min_width=0.04), (False, 0.0, 0.0))
        self.assertTrue(self.find(img, min_width=0.01)[0])

    def test_no_color_match_is_not_door(self):
        self.assertEqual(self.find(solid(WALL_RGB)), (False, 0.0, 0.0))

    def test_largest_tall_blob_wins(self):
        img = with_door(solid(WALL_RGB), 200, 260, 0, 450)
        img = with_door(img, 800, 1000, 0, 450)
        seen, bearing, width = self.find(img)
        self.assertTrue(seen)
        self.assertGreater(bearing, 0.0)
        self.assertAlmostEqual(width, 200 / W, delta=0.01)

    def test_prompt_box_over_door_does_not_split_it(self):
        img = with_door(solid(WALL_RGB), 520, 760, 0, 720)  # 문 폭이 안내 영역(512..768) 안에 든다
        x0, y0, x1, y1 = px(PROMPT)
        img[y0:y1, x0:x1] = (240, 240, 240)
        seen, bearing, width = self.find(img, rois=[PROMPT], min_height=0.9)
        self.assertTrue(seen)
        self.assertAlmostEqual(width, 240 / W, delta=0.01)
        self.assertFalse(self.find(img, rois=None, min_height=0.9)[0])  # 가림을 모르면 갈라져 세로가 모자라다

    def test_result_types_and_determinism(self):
        img = with_door(solid(WALL_RGB), 900, 1000, 0, 400)
        a, b = self.find(img), self.find(img.copy())
        self.assertEqual(a, b)
        self.assertIs(type(a[0]), bool)
        self.assertIs(type(a[1]), float)
        self.assertIs(type(a[2]), float)
        self.assertEqual(self.find(solid(WALL_RGB))[1:], (0.0, 0.0))


def card(door=True):
    c = {
        'screen': {'text_rois': {'task': TASK, 'prompt': PROMPT}},
        'map': {'camera': {'hfov_deg': 107.5, 'vfov_deg': 75, 'eye_m': 1.6}},
        'perception': {},
    }
    if door:
        c['perception']['door'] = {'hsv_lo': DOOR_LO, 'hsv_hi': DOOR_HI, 'min_width': 0.04}
    return c


class MakeSignalsTest(unittest.TestCase):
    KEYS = {'near_wall', 'prompt_on', 'door_seen', 'door_bearing', 'door_width'}

    def test_keys_and_types(self):
        out = fs.make_signals(card())(with_door(solid(WALL_RGB), 900, 1000, 0, 400))
        self.assertEqual(set(out), self.KEYS)
        self.assertIs(type(out['near_wall']), float)
        self.assertIs(type(out['prompt_on']), bool)
        self.assertIs(type(out['door_seen']), bool)
        self.assertIs(type(out['door_bearing']), float)
        self.assertIs(type(out['door_width']), float)
        self.assertTrue(0.0 <= out['near_wall'] <= 1.0)
        self.assertTrue(0.0 <= out['door_width'] <= 1.0)
        json.dumps(out)  # 숫자와 불리언만이다

    def test_door_and_prompt_signals(self):
        fn = fs.make_signals(card())
        out = fn(with_prompt_box(with_door(solid(WALL_RGB), 900, 1000, 0, 400)))
        self.assertTrue(out['door_seen'])
        self.assertAlmostEqual(out['door_bearing'], 33.5, delta=2.0)
        self.assertTrue(out['prompt_on'])
        none = fn(solid(WALL_RGB))
        self.assertFalse(none['door_seen'])
        self.assertFalse(none['prompt_on'])
        self.assertEqual((none['door_bearing'], none['door_width']), (0.0, 0.0))

    def test_card_without_door_gives_no_door_signals(self):
        out = fs.make_signals(card(door=False))(with_door(solid(WALL_RGB), 900, 1000, 0, 400))
        self.assertEqual((out['door_seen'], out['door_bearing'], out['door_width']), (False, 0.0, 0.0))
        self.assertEqual(set(out), self.KEYS)

    def test_empty_card_uses_defaults(self):
        out = fs.make_signals({})(with_prompt_box(solid(WALL_RGB)))
        self.assertEqual(set(out), self.KEYS)
        self.assertFalse(out['prompt_on'])  # 안내 영역을 모르면 보지 않는다
        self.assertFalse(out['door_seen'])
        self.assertGreaterEqual(out['near_wall'], 0.0)

    def test_hud_text_rois_are_masked(self):
        busy = solid(WALL_RGB)
        x0, y0, x1, y1 = px(TASK)
        busy[y0:y1, x0:x1] = noisy(7, amp=120)[y0:y1, x0:x1]
        fn = fs.make_signals(card())
        self.assertAlmostEqual(fn(busy)['near_wall'], fn(solid(WALL_RGB))['near_wall'], delta=0.02)

    def test_deterministic(self):
        img = with_door(noisy(8), 900, 1000, 0, 400)
        fn = fs.make_signals(card())
        self.assertEqual(fn(img), fn(img.copy()))

    def test_works_as_extra_signal_on_other_sizes(self):
        small = np.full((180, 320, 3), 100, dtype=np.uint8)
        out = fs.make_signals(card())(small)
        self.assertEqual(set(out), self.KEYS)


if __name__ == '__main__':
    unittest.main()
