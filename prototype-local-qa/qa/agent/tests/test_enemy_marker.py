"""적 표시 탐지(find_enemies, detect_enemy, make_signals) 시험. 합성 프레임(검은 바탕에 빨간 해골 + 아래 작은 갈매기표)."""
import math
import unittest

import cv2
import numpy as np

from agent.perception.enemy_marker import (EnemyParams, detect_enemy, find_cover, find_crosshair, find_enemies, find_lone_chevrons,
                                           make_signals)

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

    # 12-05 Head U3: 39차 적은 해골 없이 머리 위 갈매기표(8x5 안팎)만 보였다. 둘레가 비어 있는(고립) 것만 enemy_chevron으로 낸다
    def lone(self, cx=660, cy=300, img=None):
        return paste(blank() if img is None else img, thick_chevron_patch(), cx, cy)

    def test_isolated_chevron_gives_enemy_chevron_with_aim_below_it(self):
        sig = make_signals(self.card_spec)(self.lone())
        self.assertFalse(sig['enemy_seen'])
        self.assertTrue(sig['enemy_chevron'])
        self.assertEqual((sig['enemy_chevron_w'], sig['enemy_chevron_h']), (8, 5))
        self.assertAlmostEqual(sig['enemy_chevron_x'], 660 / 1280, delta=0.002)
        self.assertAlmostEqual(sig['enemy_chevron_y'], 300 / 720, delta=0.004)
        self.assertEqual(sig['enemy_chevron_ring'], 0.0)
        f = (1280 / 2) / math.tan(math.radians(80) / 2)
        dy = self.card_spec['lone_chevron']['aim_dy_px']
        self.assertAlmostEqual(sig['enemy_chevron_yaw'], math.degrees(math.atan((660 - 640) / f)), delta=0.2)
        self.assertAlmostEqual(sig['enemy_chevron_pitch'], math.degrees(math.atan((300 + dy - 360) / f)), delta=0.2)

    def test_chevron_under_a_skull_is_not_lone(self):
        img = blank()
        paste(img, diamond_patch(), 660, 278)
        self.lone(660, 300, img)
        sig = make_signals(self.card_spec)(img)
        self.assertTrue(sig['enemy_seen'])                                     # 해골 교전 몫이다
        self.assertFalse(sig['enemy_chevron'])
        self.assertEqual(find_lone_chevrons(img, self.params), [])

    def test_chevron_next_to_a_red_object_is_not_lone(self):
        img = self.lone()
        img[280:296, 640:700] = RED                                            # 위쪽 고리(2줄 띄움)
        img[280:320, 665:700] = RED                                            # 오른쪽 고리(1칸 띄움)
        sig = make_signals(self.card_spec)(img)
        self.assertFalse(sig['enemy_chevron'])
        self.assertEqual((sig['enemy_chevron_x'], sig['enemy_chevron_yaw'], sig['enemy_chevron_w']), (-1.0, 0.0, 0))

    def test_dim_red_neighbour_also_breaks_isolation(self):
        img = self.lone()
        img[280:320, 665:700] = (190, 60, 60)                                  # 해골 범위 밖(S·V 낮음)이지만 느슨한 빨강
        img[280:296, 640:700] = (190, 60, 60)
        self.assertEqual(find_lone_chevrons(img, self.params), [])

    def test_outside_the_region_or_wrong_shape_is_not_lone(self):
        for name, img in (('left edge', self.lone(40, 300)), ('bottom', self.lone(660, 600)),
                          ('thin v (fill 0.29)', paste(blank(), chevron_patch(), 660, 300)),
                          ('square blob', paste(blank(), np.ones((6, 6), np.uint8), 660, 300))):
            with self.subTest(name):
                self.assertFalse(make_signals(self.card_spec)(img)['enemy_chevron'])

    def test_v527_peripheral_flanker_chevron_inside_widened_region(self):
        # Round O 11715.jpg: shooting flanker at x=0.132, y=0.427 (~168, 307) was clipped by old x>=0.22 region
        sig = make_signals(self.card_spec)(self.lone(168, 307))
        self.assertTrue(sig['enemy_chevron'])
        self.assertAlmostEqual(sig['enemy_chevron_x'], 168 / 1280, delta=0.002)

    def test_the_run_54_far_chevron_position_is_inside_the_wider_region(self):
        # 54차 20261205-215246 272.0초: 뒤쪽 갱 머리 위 갈매기표 중심 (424, 464)는 옛 region(x 0.34~0.66, y 0.2~0.63) 밖이라 놓쳤다
        sig = make_signals(self.card_spec)(self.lone(424, 464))
        self.assertTrue(sig['enemy_chevron'])
        self.assertAlmostEqual(sig['enemy_chevron_x'], 424 / 1280, delta=0.002)

    def test_nearest_lone_chevron_to_the_aim_is_chosen(self):
        img = self.lone(500, 300)
        self.lone(650, 330, img)
        sig = make_signals(self.card_spec)(img)
        self.assertAlmostEqual(sig['enemy_chevron_x'], 650 / 1280, delta=0.002)

    def test_no_lone_chevron_spec_no_keys(self):
        sig = make_signals({k: v for k, v in self.card_spec.items() if k != 'lone_chevron'})(self.lone())
        self.assertFalse(any(k.startswith('enemy_chevron') for k in sig))
        self.assertEqual(find_lone_chevrons(self.lone(), params()), [])


def thick_chevron_patch() -> np.ndarray:
    """8x5 'v', 팔 두께 2(채움 18/40 = 0.45, 가로세로비 1.6). 39차 적 머리 위 갈매기표 크기."""
    p = np.zeros((5, 8), np.uint8)
    for row, left in enumerate((0, 1, 2, 2, 3)):
        p[row, left:left + 2] = 1
        p[row, 8 - left - 2:8 - left] = 1
    return p


XH = {'tick_half_px': 5, 'tick_dx_px': [6, 44], 'min_px': 5, 'mark_d_px': [6, 17], 'mark_min': 3, 'mark_quads': 3,
      'red': [60, 45, 40], 'cyan': [90, 90, 40, 70]}
CYAN_TICK = (60, 200, 200)          # 40~42차 엄폐물 위 조준선(RGB)
RED_TICK = (230, 70, 55)
DARK_RED_TICK = (80, 12, 10)        # 40차 어두운 근접 적 위


def ticks(img, color, sides=('L', 'R'), scale=1.0, dy=0):
    """화면 중심 좌우 가로 눈금(중심에서 18~30 px, 두께 2 px)."""
    h, w = img.shape[:2]
    cx, cy = w // 2, h // 2
    a, b, t = round(18 * scale), round(30 * scale), max(1, round(2 * scale))
    for side in sides:
        x0, x1 = (cx - b, cx - a) if side == 'L' else (cx + a, cx + b)
        img[cy + dy:cy + dy + t, x0:x1 + 1] = color
    return img


def xmark(img, color=(200, 40, 40), quads=4, scale=1.0):
    h, w = img.shape[:2]
    cx, cy = w // 2, h // 2
    for q, (sx, sy) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1))):
        if q >= quads:
            break
        for d in range(round(8 * scale), round(14 * scale) + 1):
            img[cy + sy * d, cx + sx * d] = color
    return img


class CrosshairTest(unittest.TestCase):
    """12-05 Head U5: 조준선 색(적대 대상 위 빨강, 아니면 청록)과 명중 X 표시."""

    def p(self):
        return params(crosshair=XH)

    def test_colors(self):
        for name, img, want in (('cyan', ticks(blank(), CYAN_TICK), 'cyan'), ('red', ticks(blank(), RED_TICK), 'red'),
                                ('dark red', ticks(blank(), DARK_RED_TICK), 'red'), ('none', blank(), 'unknown'),
                                ('one side only', ticks(blank(), CYAN_TICK, sides=('L',)), 'unknown'),
                                ('white', ticks(blank(), (230, 230, 230)), 'unknown'),
                                ('outside the tick rows', ticks(blank(), CYAN_TICK, dy=12), 'unknown')):
            with self.subTest(name):
                self.assertEqual(find_crosshair(img, self.p()), (want, False))

    def test_red_background_reads_neither_red_nor_hit(self):
        # 리뷰 P2: 빨간 차체·주황 불길·빨간 네온이 눈금 칸을 덮으면 가장 많은 줄이 빨강이라 'red'·명중이 되어 청록 문이 늘 열렸다
        for name, bg, x_on_it in (('red car', (180, 20, 20), False), ('orange fire', (255, 140, 0), True),
                                  ('dark red', DARK_RED_TICK, False), ('beige wall', (245, 190, 146), True)):
            with self.subTest(name):
                img = blank()
                img[:] = bg
                self.assertEqual(find_crosshair(img, self.p()), ('unknown', False))
                self.assertEqual(find_crosshair(ticks(img.copy(), CYAN_TICK), self.p()), ('cyan', False))
                # 빨간 면 위 X는 면과 구별이 안 된다. 주황·베이지(빨강 아님) 위 빨간 X는 명중이다
                self.assertEqual(find_crosshair(xmark(ticks(img.copy(), CYAN_TICK)), self.p()), ('cyan', x_on_it))
        img = blank()
        cx, cy = img.shape[1] // 2, img.shape[0] // 2
        img[cy:cy + 30, cx + 16:cx + 80] = (230, 60, 60)                        # X 옆 명중 피해 숫자('24 CRITICAL'): X는 본다
        self.assertEqual(find_crosshair(xmark(ticks(img, CYAN_TICK)), self.p())[1], True)
        img = blank()
        for y in range(0, img.shape[0], 6):                                      # 죽는 화면 가로 빨간 줄무늬
            img[y:y + 2] = (230, 60, 60)
        self.assertEqual(find_crosshair(img, self.p())[1], False)

    def test_pale_cyan_ticks_on_a_bright_background_read_by_contrast(self):
        # 46차 20261205-202527 2.7~3.9초: 해 비친 베이지 밴 위 왼쪽 눈금만 (172,213,203)으로 옅어 G-R 문턱(40)에 걸려 'unknown'이었다
        beige, pale_cyan = (173, 149, 121), (175, 210, 200)         # 눈금 G-R 35 < 40이라 절대 문턱으로는 못 읽는다
        for name, bg, tick, want in (
                ('pale cyan on beige', beige, pale_cyan, 'cyan'),
                ('pale cyan on a cyan wall', pale_cyan, pale_cyan, 'unknown'),           # 바탕과 같은 색이면 눈금이 아니다
                ('white on beige', beige, (240, 240, 240), 'unknown')):
            with self.subTest(name):
                img = blank()
                img[:] = bg
                self.assertEqual(find_crosshair(ticks(img, tick), self.p()), (want, False))
        img = blank()
        img[:] = beige
        self.assertEqual(find_crosshair(img, self.p()), ('unknown', False))
        self.assertEqual(find_crosshair(ticks(img.copy(), pale_cyan, sides=('L',)), self.p()), ('unknown', False))   # 한쪽만이면 모름

    def test_pale_ticks_in_the_left_only_like_the_46th_run(self):
        # 오른쪽은 어두운 바탕 위 또렷한 눈금, 왼쪽만 밝은 베이지 위 옅은 눈금(46차 3.16초)
        img = blank()
        h, w = img.shape[:2]
        img[:, :w // 2] = (173, 149, 121)
        self.assertEqual(find_crosshair(ticks(img, (172, 213, 203), sides=('L',)), self.p())[0], 'unknown')   # 한쪽만이면 모름
        ticks(img, (160, 220, 215), sides=('R',))
        self.assertEqual(find_crosshair(img, self.p()), ('cyan', False))

    def test_red_has_no_contrast_rule(self):
        # 리뷰 P1: 색 차이만 보는 빨강 대비 조건은 벽돌·피부·불빛 면·녹슨 띠를 빨강으로 읽어 청록(발사 금지)을 뒤집었다
        def band(color):
            img = blank()
            h, w = img.shape[:2]
            img[h // 2 - 4:h // 2 + 5, w // 2 - 60:w // 2 + 61] = color
            return img
        for name, color in (('brick', (150, 80, 60)), ('skin', (200, 140, 120)), ('lit orange', (230, 140, 110))):
            with self.subTest(name):
                self.assertEqual(find_crosshair(band(color), self.p()), ('unknown', False))
                self.assertEqual(find_crosshair(ticks(band(color), CYAN_TICK), self.p()), ('cyan', False))
        for name, tick in (('pale red', (215, 130, 120)), ('orange', (255, 140, 0))):
            with self.subTest(name):
                self.assertEqual(find_crosshair(ticks(blank(), tick), self.p()), ('unknown', False))

    def test_contrast_gain_boundary(self):
        # 바탕 (140,130,125): G-R -10, B-R -15. 눈금 G-R이 바탕보다 REL_GAIN(45) 커야 한다(절대 문턱 40 미만으로 맞춘다)
        for gain, want in ((45, 'cyan'), (44, 'unknown')):
            with self.subTest(gain=gain):
                img = blank()
                img[:] = (140, 130, 125)
                tick = (150, 150 + (-10 + gain), 150 + (-15 + gain))
                self.assertEqual(find_crosshair(ticks(img, tick), self.p()), (want, False))

    def test_contrast_scales_with_frame_width(self):
        img = blank(1920, 1080)
        img[:] = (173, 149, 121)
        self.assertEqual(find_crosshair(ticks(img, (175, 210, 200), scale=1.5), self.p()), ('cyan', False))

    def test_more_red_than_cyan_wins_and_ties_are_unknown(self):
        img = ticks(blank(), CYAN_TICK)
        ticks(img, RED_TICK, dy=3)
        self.assertEqual(find_crosshair(img, self.p())[0], 'unknown')        # 같은 길이: 모름
        img = ticks(blank(), CYAN_TICK)
        h, w = img.shape[:2]
        img[h // 2 + 3, w // 2 - 40:w // 2 - 7] = RED_TICK                   # 빨강이 더 길다
        img[h // 2 + 3, w // 2 + 7:w // 2 + 40] = RED_TICK
        self.assertEqual(find_crosshair(img, self.p())[0], 'red')

    def test_hit_marker_needs_three_diagonals(self):
        for quads, want in ((4, True), (3, True), (2, False), (0, False)):
            with self.subTest(quads=quads):
                img = xmark(ticks(blank(), CYAN_TICK), quads=quads)
                self.assertEqual(find_crosshair(img, self.p()), ('cyan', want))  # 청록인데 맞은 발사(41차 178초)

    def test_scales_with_frame_width(self):
        img = xmark(ticks(blank(2560, 1440), CYAN_TICK, scale=2.0), scale=2.0)
        self.assertEqual(find_crosshair(img, self.p()), ('cyan', True))
        self.assertIsNone(find_crosshair(blank(1280, 20), self.p()))          # 눈금 자리가 프레임 밖(낮은 프레임)
        self.assertIsNone(find_crosshair(ticks(blank(), CYAN_TICK), params()))   # crosshair 절 없음

    def test_reach_includes_the_hit_marker_side_samples(self):
        # P3: X 대각선 끝 화소의 가로 양옆 표본(±MARK_SIDE_PX)이 검사 영역 반경에 안 들어가 가장자리 프레임에서 인덱스가 밖을 보았다
        small = lambda w: params(ref_width=w, crosshair={**XH, 'tick_dx_px': [6, 10]})   # 프레임 폭 = ref_width라 배율 1
        self.assertIsNone(find_crosshair(blank(40, 40), small(40)))           # 반경 19로는 통과해 IndexError였다
        self.assertEqual(find_crosshair(blank(50, 50), small(50)), ('unknown', False))   # 양옆 표본까지 들어가는 크기는 읽는다

    def test_signals_only_with_the_spec(self):
        sig = make_signals({**SPEC, 'crosshair': XH})
        out = sig(xmark(ticks(blank(), RED_TICK)))
        self.assertEqual((out['reticle_state'], out['hit_confirm']), ('red', True))
        self.assertEqual((sig(blank())['reticle_state'], sig(blank())['hit_confirm']), ('unknown', False))
        self.assertEqual((sig(blank(64, 36))['reticle_state'], sig(blank(64, 36))['hit_confirm']), ('unknown', False))
        plain = make_signals(SPEC)(ticks(blank(), RED_TICK))
        self.assertNotIn('reticle_state', plain)
        self.assertNotIn('hit_confirm', plain)

    def test_card_values(self):
        from pathlib import Path
        from agent.world.gamecard import GameCard
        card = GameCard.load(Path(__file__).resolve().parents[2] / 'games' / 'cyberpunk2077' / 'gamecard.json')
        p = EnemyParams.from_spec(card.enemy_marker())
        self.assertEqual(find_crosshair(ticks(blank(), CYAN_TICK), p), ('cyan', False))
        self.assertEqual(find_crosshair(xmark(ticks(blank(), DARK_RED_TICK)), p), ('red', True))


if __name__ == '__main__':
    unittest.main()
