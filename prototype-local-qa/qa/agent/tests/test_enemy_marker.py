"""적 표시 탐지(find_enemies, detect_enemy, make_signals) 시험. 합성 프레임(검은 바탕에 빨간 해골 + 아래 작은 갈매기표)."""
import math
import unittest

import cv2
import numpy as np

from agent.perception.enemy_marker import EnemyParams, detect_enemy, find_cover, find_enemies, make_signals

RED = (255, 0, 0)           # RGB. HSV(OpenCV)는 H 0, S 255, V 255
RED_H175 = (255, 0, 43)     # H 175 (두 번째 범위 [172, 179])

# 사이버펑크 카드의 12-05 WU-2 이전 값(알고리즘 시험용). 지금 카드 값은 CyberpunkCardMarkerTest가 카드에서 읽는다
SPEC = {
    'ranges': [[[0, 150, 150], [8, 255, 255]], [[172, 150, 150], [179, 255, 255]]],
    'w_px': [8, 12], 'h_px': [9, 14], 'aspect': [0.6, 1.05], 'fill': [0.70, 0.92],
    'chevron': {'w_px': [3, 12], 'h_px': [2, 10], 'dx_px': 5, 'dy_px': [12, 30]},
    'aim_dy': 0.06, 'hfov_deg': 80,
    'exclude': [[0, 0, 0.25, 0.12], [0.78, 0, 1, 0.42], [0.7, 0.72, 1, 1], [0, 0.78, 0.16, 1], [0, 0, 1, 0.03]],
}


def skull_patch() -> np.ndarray:
    """10x12 빨간 사각형에 눈구멍 둘(3x3). 채움 102/120 = 0.85."""
    p = np.zeros((12, 10), np.uint8)
    p[:] = 1
    p[3:6, 1:4] = 0
    p[3:6, 6:9] = 0
    return p


def chevron_patch() -> np.ndarray:
    """7x6 'v'. 한 줄마다 양쪽이 안으로 한 칸씩 좁아진다(8-연결)."""
    p = np.zeros((6, 7), np.uint8)
    for row in range(6):
        left = round(row * 3 / 5)
        p[row, left] = 1
        p[row, 6 - left] = 1
    return p


def blank(w=1280, h=720) -> np.ndarray:
    return np.zeros((h, w, 3), np.uint8)


def paste(img, patch, cx, cy, scale=1.0, color=RED):
    """patch를 scale배(최근접)로 키워 중심이 (cx, cy)가 되게 붙인다."""
    if scale != 1.0:
        patch = cv2.resize(patch, (round(patch.shape[1] * scale), round(patch.shape[0] * scale)),
                           interpolation=cv2.INTER_NEAREST)
    h, w = patch.shape
    x0, y0 = int(cx - w // 2), int(cy - h // 2)
    img[y0:y0 + h, x0:x0 + w][patch > 0] = color
    return img


def skull(img, cx, cy, scale=1.0, chevron=True, color=RED):
    """해골 중심 (cx, cy), 갈매기표는 그 20 px(scale배) 아래."""
    paste(img, skull_patch(), cx, cy, scale, color)
    if chevron:
        paste(img, chevron_patch(), cx, cy + 20 * scale, scale, color)
    return img


def params(**over) -> EnemyParams:
    return EnemyParams.from_spec({**SPEC, **over})


def expected_angles(cx, cy, w=1280, h=720, hfov=80.0, aim_dy=0.06):
    f = (w / 2) / math.tan(math.radians(hfov) / 2)
    return (math.degrees(math.atan((cx - w / 2) / f)),
            math.degrees(math.atan((cy + aim_dy * h - h / 2) / f)))


class DetectEnemyTest(unittest.TestCase):
    def test_blank_frame_signals(self):
        sig = make_signals(SPEC)(blank())
        self.assertEqual(sig, {'enemy_seen': False, 'enemy_count': 0, 'enemy_x': -1.0, 'enemy_y': -1.0,
                               'enemy_yaw': 0.0, 'enemy_pitch': 0.0})
        self.assertEqual(set(sig), {'enemy_seen', 'enemy_count', 'enemy_x', 'enemy_y', 'enemy_yaw', 'enemy_pitch'})
        obs = detect_enemy(blank(), params())
        self.assertEqual((obs.seen, obs.count, obs.x, obs.y, obs.yaw_deg, obs.pitch_deg),
                         (False, 0, -1.0, -1.0, 0.0, 0.0))
        self.assertEqual(find_enemies(blank(), params()), [])

    def test_skull_with_chevron_position_and_angles(self):
        obs = detect_enemy(skull(blank(), 320, 360), params())
        self.assertTrue(obs.seen)
        self.assertEqual(obs.count, 1)
        self.assertAlmostEqual(obs.x, 320 / 1280, delta=0.002)
        self.assertAlmostEqual(obs.y, 360 / 720, delta=0.002)
        yaw, pitch = expected_angles(320, 360)
        self.assertLess(obs.yaw_deg, 0)                       # 왼쪽은 음수
        self.assertAlmostEqual(obs.yaw_deg, yaw, delta=0.2)
        self.assertAlmostEqual(obs.pitch_deg, pitch, delta=0.2)
        right = detect_enemy(skull(blank(), 960, 360), params())
        self.assertGreater(right.yaw_deg, 0)
        self.assertAlmostEqual(right.yaw_deg, expected_angles(960, 360)[0], delta=0.2)

    def test_pinhole_numbers_at_screen_centre(self):
        obs = detect_enemy(skull(blank(), 640, 360), params())
        self.assertTrue(obs.seen)
        f = 640 / math.tan(math.radians(40))                  # 약 762.7
        self.assertAlmostEqual(obs.yaw_deg, 0.0, places=6)
        self.assertAlmostEqual(obs.pitch_deg, math.degrees(math.atan(0.06 * 720 / f)), places=6)   # aim_dy 반영 약 3.24
        flat = detect_enemy(skull(blank(), 640, 360), params(aim_dy=0.0))
        self.assertAlmostEqual(flat.pitch_deg, 0.0, places=6)
        self.assertGreater(obs.pitch_deg, flat.pitch_deg)     # 아래는 양수

    def test_pitch_sign_above_centre(self):
        obs = detect_enemy(skull(blank(), 640, 200), params(aim_dy=0.0))
        self.assertTrue(obs.seen)
        self.assertLess(obs.pitch_deg, 0)

    def test_lone_skull_needs_chevron_only_when_spec_has_it(self):
        lone = skull(blank(), 640, 360, chevron=False)
        self.assertFalse(detect_enemy(lone, params()).seen)
        no_chev = {k: v for k, v in SPEC.items() if k != 'chevron'}
        obs = detect_enemy(lone, EnemyParams.from_spec(no_chev))
        self.assertTrue(obs.seen)
        self.assertEqual(obs.count, 1)

    def test_chevron_too_far_or_misaligned_rejects(self):
        far = skull(blank(), 640, 360, chevron=False)
        paste(far, chevron_patch(), 640, 360 + 45)             # dy 45 > 30
        self.assertFalse(detect_enemy(far, params()).seen)
        side = skull(blank(), 640, 360, chevron=False)
        paste(side, chevron_patch(), 640 + 12, 360 + 20)       # dx 12 > 5
        self.assertFalse(detect_enemy(side, params()).seen)
        above = skull(blank(), 640, 360, chevron=False)
        paste(above, chevron_patch(), 640, 360 - 20)           # 위쪽은 안 됨
        self.assertFalse(detect_enemy(above, params()).seen)

    def test_solid_red_square_rejected(self):
        img = blank()
        img[354:366, 635:645] = RED                            # 10x12, 채움 1.0 > 0.92
        paste(img, chevron_patch(), 640, 380)
        self.assertFalse(detect_enemy(img, params()).seen)

    def test_oversized_blob_rejected(self):
        img = blank()
        patch = np.ones((15, 13), np.uint8)
        patch[4:7, 2:5] = 0
        patch[4:7, 8:11] = 0                                   # 13x15, 채움은 맞아도 w 13 > 12, h 15 > 14
        paste(img, patch, 640, 360)
        paste(img, chevron_patch(), 640, 382)
        self.assertFalse(detect_enemy(img, params()).seen)

    def test_skull_inside_exclude_rect_rejected(self):
        img = skull(blank(), 100, 50)                          # exclude [0, 0, 0.25, 0.12]
        self.assertFalse(detect_enemy(img, params()).seen)
        self.assertTrue(detect_enemy(skull(blank(), 100, 150), params()).seen)   # 같은 x, 구역 밖

    def test_two_skulls_nearest_centre_wins(self):
        img = skull(skull(blank(), 300, 300), 700, 380)
        obs = detect_enemy(img, params())
        self.assertTrue(obs.seen)
        self.assertEqual(obs.count, 2)
        self.assertAlmostEqual(obs.x, 700 / 1280, delta=0.002)
        self.assertAlmostEqual(obs.y, 380 / 720, delta=0.002)
        self.assertEqual(len(find_enemies(img, params())), 2)

    def test_hue_175_is_accepted(self):
        obs = detect_enemy(skull(blank(), 640, 360, color=RED_H175), params())
        self.assertTrue(obs.seen)
        self.assertEqual(obs.count, 1)

    def test_scaled_1920x1080_frame(self):
        img = skull(blank(1920, 1080), 480, 540, scale=1.5)
        obs = detect_enemy(img, params())
        self.assertTrue(obs.seen)
        self.assertEqual(obs.count, 1)
        self.assertAlmostEqual(obs.x, 0.25, delta=0.002)
        self.assertAlmostEqual(obs.y, 0.5, delta=0.002)
        yaw, pitch = expected_angles(480, 540, 1920, 1080)
        self.assertAlmostEqual(obs.yaw_deg, yaw, delta=0.2)
        self.assertAlmostEqual(obs.pitch_deg, pitch, delta=0.2)
        # 같은 크기(1.0배) 해골은 1920 폭에서는 너무 작아 못 찾는다
        self.assertFalse(detect_enemy(skull(blank(1920, 1080), 480, 540), params()).seen)

    def test_find_enemies_candidate_fields(self):
        found = find_enemies(skull(blank(), 640, 360), params())
        self.assertEqual(len(found), 1)
        c = found[0]
        self.assertEqual((c.x, c.y, c.w, c.h), (635, 354, 10, 12))
        self.assertEqual((c.cx, c.cy), (640.0, 360.0))
        self.assertEqual(c.area, 102)

    def test_signals_are_plain_python_types(self):
        for img in (blank(), skull(blank(), 320, 360)):
            sig = make_signals(SPEC)(img)
            self.assertIs(type(sig['enemy_seen']), bool)
            self.assertIs(type(sig['enemy_count']), int)
            for key in ('enemy_x', 'enemy_y', 'enemy_yaw', 'enemy_pitch'):
                self.assertIs(type(sig[key]), float, key)
        sig = make_signals(SPEC)(skull(blank(), 320, 360))
        self.assertEqual((sig['enemy_seen'], sig['enemy_count']), (True, 1))
        self.assertAlmostEqual(sig['enemy_x'], 0.25, delta=0.002)
        self.assertNotIn('enemy_cover', sig)                  # spec에 cover가 없으면 enemy_cover·enemy_cover_yaw를 내지 않는다
        self.assertNotIn('enemy_cover_yaw', sig)


def diamond_patch() -> np.ndarray:
    """18x19 빨간 마름모(채움 약 0.63). 12-05 35차 근거리 적 머리 위 표시(16~18x17~19 px, 채움 0.56~0.64)."""
    w, h = 18, 19
    yy, xx = np.mgrid[0:h, 0:w]
    return ((np.abs(xx - (w - 1) / 2) / ((w - 1) / 2) + np.abs(yy - (h - 1) / 2) / ((h - 1) / 2)) <= 1.2).astype(np.uint8)


class CyberpunkCardMarkerTest(unittest.TestCase):
    """지금 사이버펑크 카드(perception.enemy_marker) 값으로 돈다. 12-05 Head WU-2: 근거리 마름모를 잡고, 리스폰 자리의 녹슨 빨간 차처럼
    주황빛(H 5~6)·어두운(V 170~180) 빨강은 버린다."""

    @classmethod
    def setUpClass(cls) -> None:
        from pathlib import Path
        from agent.world.gamecard import GameCard
        card = GameCard.load(Path(__file__).resolve().parents[2] / 'games' / 'cyberpunk2077' / 'gamecard.json')
        cls.card_spec = card.enemy_marker()
        cls.params = EnemyParams.from_spec(cls.card_spec)

    def marker(self, chevron=True, color=RED):
        img = blank()
        paste(img, diamond_patch(), 700, 300, color=color)
        if chevron:
            paste(img, chevron_patch(), 700, 322, color=color)
        return img

    def test_near_diamond_with_chevron_is_found(self):
        found = find_enemies(self.marker(), self.params)
        self.assertEqual(len(found), 1)
        c = found[0]
        self.assertEqual((c.w, c.h), (18, 19))
        self.assertTrue(0.55 <= c.area / (c.w * c.h) <= 0.65)

    def test_diamond_without_chevron_is_rejected(self):
        self.assertEqual(find_enemies(self.marker(chevron=False), self.params), [])

    def test_orange_or_dark_red_is_rejected(self):
        for name, color in (('hue 6 (rusty car paint)', (255, 51, 0)), ('V 180', (180, 0, 0))):
            with self.subTest(name):
                self.assertEqual(find_enemies(self.marker(color=color), self.params), [])
                self.assertEqual(find_enemies(skull(blank(), 640, 300, color=color), self.params), [])

    def test_far_skull_is_still_found(self):
        self.assertEqual(len(find_enemies(skull(blank(), 640, 300), self.params)), 1)
        self.assertEqual(len(find_enemies(skull(blank(), 640, 300, color=RED_H175), self.params)), 1)

    # 12-05 Head U2: 38차 20261205-163408 전투 프레임 45장의 갈매기표 없는 마름모(엄폐물 뒤 적)는 enemy_cover로만 낸다
    def test_diamond_without_chevron_is_cover_not_a_skull(self):
        sig = make_signals(self.card_spec)(self.marker(chevron=False))
        self.assertFalse(sig['enemy_seen'])
        self.assertTrue(sig['enemy_cover'])
        f = (1280 / 2) / math.tan(math.radians(80) / 2)
        self.assertAlmostEqual(sig['enemy_cover_yaw'], math.degrees(math.atan((700 - 640) / f)), delta=0.2)

    def test_diamond_with_chevron_is_a_skull_not_cover(self):
        sig = make_signals(self.card_spec)(self.marker())
        self.assertTrue(sig['enemy_seen'])
        self.assertFalse(sig['enemy_cover'])
        self.assertEqual(sig['enemy_cover_yaw'], 0.0)

    def test_small_skull_orange_or_dark_diamond_is_not_cover(self):
        self.assertEqual(find_cover(skull(blank(), 640, 300, chevron=False), self.params), [])
        for color in ((255, 51, 0), (180, 0, 0)):
            self.assertEqual(find_cover(self.marker(chevron=False, color=color), self.params), [])

    def test_nearest_cover_to_the_centre_is_the_target(self):
        img = blank()
        paste(img, diamond_patch(), 300, 300)
        paste(img, diamond_patch(), 600, 300)
        sig = make_signals(self.card_spec)(img)
        self.assertTrue(sig['enemy_cover'])
        f = (1280 / 2) / math.tan(math.radians(80) / 2)
        self.assertAlmostEqual(sig['enemy_cover_yaw'], math.degrees(math.atan((600 - 640) / f)), delta=0.2)   # 300이 아니라 600


if __name__ == '__main__':
    unittest.main()
