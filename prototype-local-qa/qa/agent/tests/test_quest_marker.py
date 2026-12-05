"""화면 안 퀘스트 마커 탐지(detect_marker, make_signals) 시험. 합성 프레임(검은 바탕에 노란 원 + 가운데 어두운 막대)."""
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from agent.perception.quest_marker import MarkerParams, detect_marker, make_signals
from agent.tests.test_mission_card import MARKER, card
from agent.world.gamecard import GameCard, validate_card

YELLOW = (255, 220, 0)      # RGB. HSV(OpenCV)는 H 26, S 255, V 255
DARK = (30, 30, 30)

SPEC = {'hsv_lo': [15, 120, 170], 'hsv_hi': [35, 255, 255], 'size_px': [10, 20], 'hfov_deg': 80}


def blank(w=1280, h=720) -> np.ndarray:
    return np.zeros((h, w, 3), np.uint8)


def disc(img, cx, cy, r=8, bang=True):
    """노란 원판. bang이면 가운데에 어두운 막대("!"의 몸통)를 낸다."""
    cv2.circle(img, (cx, cy), r, YELLOW, -1)
    if bang:
        cv2.rectangle(img, (cx, cy - r // 2 - 1), (cx, cy + r // 2 + 1), DARK, -1)
    return img


def params(**over) -> MarkerParams:
    return MarkerParams.from_spec({**SPEC, **over})


class DetectMarkerTest(unittest.TestCase):
    def test_empty_frame_is_not_seen(self):
        obs = detect_marker(blank(), params())
        self.assertEqual((obs.seen, obs.x, obs.y, obs.bearing_deg, obs.edge), (False, -1.0, -1.0, 0.0, 'none'))

    def test_marker_position_and_bearing_sign(self):
        left = detect_marker(disc(blank(), 320, 360), params())
        self.assertTrue(left.seen)
        self.assertAlmostEqual(left.x, 0.25, delta=0.01)
        self.assertAlmostEqual(left.y, 0.5, delta=0.01)
        self.assertEqual(left.edge, 'none')
        self.assertLess(left.bearing_deg, 0)                  # 왼쪽은 음수
        self.assertAlmostEqual(left.bearing_deg, -20.0, delta=1.0)
        right = detect_marker(disc(blank(), 960, 360), params())
        self.assertGreater(right.bearing_deg, 0)
        self.assertAlmostEqual(right.bearing_deg, 20.0, delta=1.0)

    def test_center_marker_bearing_is_near_zero(self):
        obs = detect_marker(disc(blank(), 640, 360), params())
        self.assertTrue(obs.seen)
        self.assertAlmostEqual(obs.bearing_deg, 0.0, delta=1.0)

    def test_left_and_right_edges(self):
        left = detect_marker(disc(blank(), 10, 360), params())
        self.assertEqual((left.seen, left.edge, left.bearing_deg), (True, 'left', -90.0))
        right = detect_marker(disc(blank(), 1270, 360), params())
        self.assertEqual((right.seen, right.edge, right.bearing_deg), (True, 'right', 90.0))

    def test_behind(self):
        a = detect_marker(disc(blank(), 320, 665), params())
        self.assertEqual((a.seen, a.edge, a.bearing_deg), (True, 'behind', -180.0))
        b = detect_marker(disc(blank(), 960, 665), params())
        self.assertEqual((b.edge, b.bearing_deg), ('behind', 180.0))

    def test_behind_is_decided_before_left_right(self):
        obs = detect_marker(disc(blank(), 10, 665), params())
        self.assertEqual((obs.edge, obs.bearing_deg), ('behind', -180.0))
        obs = detect_marker(disc(blank(), 1270, 665), params())
        self.assertEqual((obs.edge, obs.bearing_deg), ('behind', 180.0))

    def test_exclude_rect_ignores_yellow_inside(self):
        img = disc(blank(), 100, 50)
        self.assertTrue(detect_marker(img, params()).seen)
        self.assertFalse(detect_marker(img, params(exclude=[[0.0, 0.0, 0.2, 0.2]])).seen)
        both = disc(img, 960, 360)                              # 바깥 원은 잡힌다
        obs = detect_marker(both, params(exclude=[[0.0, 0.0, 0.2, 0.2]]))
        self.assertTrue(obs.seen)
        self.assertAlmostEqual(obs.x, 0.75, delta=0.01)

    def test_long_yellow_bar_is_rejected_by_aspect(self):
        img = blank()
        cv2.rectangle(img, (600, 300), (615, 307), YELLOW, -1)  # 16 x 8, 비 2.0
        wide = params(size_px=[5, 40])
        self.assertFalse(detect_marker(img, wide).seen)
        self.assertTrue(detect_marker(img, params(size_px=[5, 40], aspect=[0.5, 2.5])).seen)

    def test_too_big_or_too_small_is_rejected(self):
        self.assertFalse(detect_marker(disc(blank(), 640, 360, r=15), params()).seen)   # 31 px
        self.assertFalse(detect_marker(disc(blank(), 640, 360, r=3, bang=False), params()).seen)   # 7 px

    def test_low_fill_ring_is_rejected(self):
        img = blank()
        cv2.circle(img, (640, 360), 8, YELLOW, 2)
        self.assertFalse(detect_marker(img, params()).seen)
        self.assertTrue(detect_marker(img, params(min_fill=0.1)).seen)

    def test_min_hole_requires_the_bang(self):
        solid = disc(blank(), 640, 360, bang=False)
        bang = disc(blank(), 640, 360)
        self.assertTrue(detect_marker(solid, params()).seen)                   # 끄면(0) 둘 다 잡힌다
        self.assertTrue(detect_marker(bang, params()).seen)
        self.assertFalse(detect_marker(solid, params(min_hole=0.15)).seen)
        self.assertTrue(detect_marker(bang, params(min_hole=0.15)).seen)

    def test_highest_hole_wins_even_when_the_other_is_larger(self):
        img = disc(blank(), 320, 360, r=9, bang=False)         # 넓다, 구멍 없음
        disc(img, 960, 360, r=7)                                # 작지만 "!"가 있다
        obs = detect_marker(img, params())
        self.assertTrue(obs.seen)
        self.assertAlmostEqual(obs.x, 0.75, delta=0.01)

    def test_equal_hole_prefers_larger_area(self):
        img = blank()                                           # 꽉 찬 정사각형은 hole이 둘 다 0이다
        cv2.rectangle(img, (300, 350), (311, 361), YELLOW, -1)  # 12 x 12
        cv2.rectangle(img, (900, 350), (914, 364), YELLOW, -1)  # 15 x 15
        obs = detect_marker(img, params())
        self.assertTrue(obs.seen)
        self.assertAlmostEqual(obs.x, 907.5 / 1280, delta=0.002)   # 큰 쪽

    def test_size_scales_with_frame_width(self):
        wide = blank(1920, 1080)
        disc(wide, 960, 540, r=12)                              # 25 px: 1920 폭에서는 [15, 30] 안
        self.assertTrue(detect_marker(wide, params()).seen)
        self.assertFalse(detect_marker(disc(blank(), 640, 360, r=12), params()).seen)   # 1280 폭에서는 25 > 20
        small = disc(blank(1920, 1080), 960, 540, r=5, bang=False)   # 11 px: 1920 폭에서는 15 미만
        self.assertFalse(detect_marker(small, params()).seen)
        self.assertTrue(detect_marker(disc(blank(), 640, 360, r=5, bang=False), params()).seen)

    def test_position_is_a_frame_fraction_on_other_sizes(self):
        img = disc(blank(1920, 1080), 480, 270, r=12)
        obs = detect_marker(img, params())
        self.assertAlmostEqual(obs.x, 0.25, delta=0.01)
        self.assertAlmostEqual(obs.y, 0.25, delta=0.01)

    def test_color_out_of_range_is_ignored(self):
        img = blank()
        cv2.circle(img, (640, 360), 8, (255, 0, 0), -1)         # 빨강
        self.assertFalse(detect_marker(img, params()).seen)


DIM = (150, 120, 20)        # RGB. 고리 아이콘의 어두운 노랑(V 150: SPEC의 V>=170 밖)


def ring_icon(img, cx, cy):
    """얇은 고리 + 가운데 막대 + 아래 삼각형. 채운 원 조건에는 걸리지 않는다."""
    cv2.circle(img, (cx, cy - 2), 7, DIM, 2)
    cv2.line(img, (cx, cy - 6), (cx, cy + 1), DIM, 2)
    cv2.fillPoly(img, [np.array([(cx, cy + 5), (cx - 5, cy + 9), (cx + 5, cy + 9)])], DIM)
    return img


class RingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        gray = cv2.cvtColor(ring_icon(blank(40, 40), 20, 20)[11:30, 11:30], cv2.COLOR_RGB2GRAY)
        cls.path = Path(cls.dir.name) / '고리.png'
        Image.fromarray(gray).save(cls.path)
        cls.ring = {'template': str(cls.path), 'hsv_lo': [15, 90, 80], 'hsv_hi': [35, 255, 255], 'gt': 0.7}

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def test_ring_icon_is_found_only_with_ring_section(self):
        img = ring_icon(blank(), 320, 200)
        self.assertFalse(detect_marker(img, params()).seen)
        obs = detect_marker(img, params(ring=self.ring))
        self.assertTrue(obs.seen)
        self.assertAlmostEqual(obs.x, 320 / 1280, delta=0.003)
        self.assertAlmostEqual(obs.y, 200 / 720, delta=0.005)
        self.assertLess(obs.bearing_deg, 0)

    def test_filled_marker_wins_over_ring(self):
        img = disc(ring_icon(blank(), 320, 200), 960, 360)
        self.assertAlmostEqual(detect_marker(img, params(ring=self.ring)).x, 0.75, delta=0.01)

    def test_ring_at_edge_and_excluded(self):
        img = ring_icon(blank(), 31, 300)
        self.assertEqual(detect_marker(img, params(ring=self.ring)).edge, 'left')
        self.assertFalse(detect_marker(img, params(ring=self.ring, exclude=[[0.0, 0.0, 0.2, 1.0]])).seen)

    def test_other_yellow_shapes_are_not_rings(self):
        img = blank()
        cv2.line(img, (600, 300), (603, 322), DIM, 3)            # 배관 같은 막대
        cv2.rectangle(img, (800, 300), (815, 318), DIM, -1)      # 꽉 찬 상자
        self.assertFalse(detect_marker(img, params(ring=self.ring)).seen)

    def test_ring_scales_with_frame_width(self):
        big = cv2.resize(ring_icon(blank(), 640, 360), (1920, 1080), interpolation=cv2.INTER_LINEAR)
        obs = detect_marker(big, params(ring=self.ring))
        self.assertTrue(obs.seen)
        self.assertAlmostEqual(obs.x, 0.5, delta=0.005)

    def test_card_resolves_template_and_rejects_bad_section(self):
        data = card(None, quest_marker={**MARKER, 'ring': {**self.ring, 'template': '고리.png'}})
        q = GameCard.from_dict(data, Path(self.dir.name)).quest_marker()
        self.assertEqual(Path(q['ring']['template']), self.path)
        self.assertTrue(detect_marker(ring_icon(blank(), 320, 200), MarkerParams.from_spec(q)).seen)
        bad = card(None, quest_marker={**MARKER, 'ring': {'template': '', 'hsv_lo': [1, 2, 3], 'gt': 2, 'near': 1}})
        problems = '\n'.join(validate_card(bad))
        for key in ('ring.template', 'ring.hsv_hi', 'ring.gt', 'ring.near'):
            self.assertIn(key, problems)

    def test_near_ring_reports_objective_close_only_from_the_ring(self):
        signals = make_signals({**SPEC, 'ring': {**self.ring, 'near': True}})
        self.assertIs(signals(ring_icon(blank(), 31, 300))['objective_close'], True)
        self.assertIs(signals(disc(blank(), 320, 360))['objective_close'], False)
        behind = signals(ring_icon(blank(), 640, 675))
        self.assertEqual((behind['marker_edge'], behind['objective_close']), ('behind', False))
        self.assertIs(signals(blank())['objective_close'], False)
        self.assertNotIn('objective_close', make_signals({**SPEC, 'ring': self.ring})(ring_icon(blank(), 31, 300)))

    def test_unreadable_template_fails_loudly(self):
        with self.assertRaisesRegex(ValueError, '없는.png'):
            make_signals({**SPEC, 'ring': {**self.ring, 'template': str(Path(self.dir.name) / '없는.png')}})

    def test_cyberpunk_card_loads_its_ring_template(self):
        spec = GameCard.load(Path(__file__).resolve().parents[2] / 'games' / 'cyberpunk2077' / 'gamecard.json').quest_marker()
        self.assertEqual(MarkerParams.from_spec(spec).ring.template.shape, (19, 19))


class MakeSignalsTest(unittest.TestCase):
    KEYS = {'marker_seen', 'marker_x', 'marker_y', 'marker_bearing', 'marker_edge'}

    def test_signal_keys_and_types_when_seen(self):
        sig = make_signals(SPEC)(disc(blank(), 320, 360))
        self.assertEqual(set(sig), self.KEYS)
        self.assertIs(sig['marker_seen'], True)
        self.assertIsInstance(sig['marker_x'], float)
        self.assertIsInstance(sig['marker_y'], float)
        self.assertIsInstance(sig['marker_bearing'], float)
        self.assertEqual(sig['marker_edge'], 'none')
        self.assertLess(sig['marker_bearing'], 0)

    def test_signal_defaults_when_not_seen(self):
        sig = make_signals(SPEC)(blank())
        self.assertEqual(sig, {'marker_seen': False, 'marker_x': -1.0, 'marker_y': -1.0,
                               'marker_bearing': 0.0, 'marker_edge': 'none'})

    def test_edge_value_passes_through(self):
        self.assertEqual(make_signals(SPEC)(disc(blank(), 10, 360))['marker_edge'], 'left')

    def test_from_spec_fills_defaults(self):
        p = MarkerParams.from_spec(SPEC)
        self.assertEqual((p.ref_width, p.aspect, p.min_fill, p.min_hole, p.exclude, p.edge_margin, p.behind_y),
                         (1280, (0.75, 1.33), 0.6, 0.0, (), 0.035, 0.9))


if __name__ == '__main__':
    unittest.main()
