"""미니맵 문 틈 신호(agent.perception.minimap_openings) 시험. 합성 프레임과 사이버펑크 카드 배선을 본다.
시험: python -m unittest agent.tests.test_minimap_openings"""
import unittest
from pathlib import Path

import cv2
import numpy as np

from agent.perception import minimap_openings as mo
from agent.perception import registry, vocab
from agent.world.gamecard import GameCard, validate_card

CYBERPUNK = Path(__file__).resolve().parents[2] / 'games' / 'cyberpunk2077' / 'gamecard.json'
ROI = (0.85, 0.035, 0.969, 0.27)
W, H = 1280, 709
AX, AY = 1164, 110                      # 화살표 중심(프레임 좌표)
GRAY = (90, 90, 90)
YELLOW = (255, 180, 0)
GREEN = (46, 230, 156)                  # OpenCV H 78


def card():
    return GameCard.load(CYBERPUNK)


def spec():
    entries = card().data['perception']['concepts']['route']['detectors']
    return next(e for e in entries if e['detector'] == 'minimap_openings')


def frame(arrow=True, walls=(), dots=(), route=False):
    img = np.zeros((H, W, 3), np.uint8)
    if arrow:
        cv2.circle(img, (AX, AY), 4, GREEN, -1)
    for (x0, y0, x1, y1) in walls:
        cv2.line(img, (x0, y0), (x1, y1), GRAY, 1)
    for (x, y) in dots:
        cv2.rectangle(img, (x, y), (x + 1, y + 1), GRAY, -1)
    if route:
        cv2.line(img, (AX, AY - 5), (AX, AY - 70), YELLOW, 2)
    return img


def signals_for(img):
    c = card()
    return registry.TYPES['minimap_openings'].build({k: v for k, v in spec().items() if k != 'detector'}, c)(img)


GAP_WALLS = ((1120, 70, 1160, 70), (1168, 70, 1210, 70))      # 가운데에 8 px 틈, 화살표 바로 앞 40 px


class DetectTest(unittest.TestCase):
    def test_no_arrow_gives_empty_list(self):
        self.assertEqual(signals_for(frame(arrow=False, walls=GAP_WALLS))['minimap_openings'], [])

    def test_wall_gap_ahead_is_a_gap_with_bearing_and_distance(self):
        out = signals_for(frame(walls=GAP_WALLS))['minimap_openings']
        self.assertEqual(len(out), 1)
        o = out[0]
        self.assertEqual(o['kind'], 'gap')
        self.assertLess(abs(o['bearing_deg']), 6)
        self.assertAlmostEqual(o['dist_px'], 40, delta=3)
        self.assertEqual(set(o), {'bearing_deg', 'dist_px', 'width_px', 'kind'})

    def test_gap_to_the_right_has_positive_bearing(self):
        walls = ((1200, 50, 1200, 100), (1200, 108, 1200, 140))      # 세로 벽, 화살표 오른쪽 36 px에 틈
        out = signals_for(frame(walls=walls))['minimap_openings']
        self.assertTrue(out)
        self.assertGreater(out[0]['bearing_deg'], 45)

    def test_route_crossing_gap_is_marked_route_gap(self):
        out = signals_for(frame(walls=GAP_WALLS, route=True))['minimap_openings']
        self.assertEqual([o['kind'] for o in out], ['route_gap'])

    def test_dotted_threshold_is_a_dash(self):
        dots = [(1140 + 6 * i, 70) for i in range(5)]
        out = signals_for(frame(dots=dots))['minimap_openings']
        self.assertEqual([o['kind'] for o in out], ['dash'])

    def test_solid_wall_gives_nothing(self):
        self.assertEqual(signals_for(frame(walls=((1120, 70, 1210, 70),)))['minimap_openings'], [])

    def test_small_door_box_is_a_door(self):
        img = frame()
        cv2.rectangle(img, (1190, 60), (1196, 66), GRAY, -1)                 # 7x7 채운 상자
        out = signals_for(img)['minimap_openings']
        self.assertEqual([o['kind'] for o in out], ['door'])

    def test_beige_icon_zone_drops_candidates_next_to_it(self):
        img = frame(walls=GAP_WALLS)
        cv2.circle(img, (1164, 70), 4, (150, 130, 100), -1)                  # 틈 자리의 베이지 아이콘(H~19, S~66)
        self.assertEqual(signals_for(img)['minimap_openings'], [])

    def test_too_many_pieces_gives_empty_list(self):
        walls = tuple((1100 + (k % 4) * 3, 30 + k * 2, 1108 + (k % 4) * 3, 30 + k * 2) for k in range(70))
        s = {k: v for k, v in spec().items() if k != 'detector'}
        s['max_pieces'] = 5
        fn = registry.TYPES['minimap_openings'].build(s, card())
        self.assertEqual(fn(frame(walls=GAP_WALLS + walls))['minimap_openings'], [])

    def test_tiny_or_outside_roi_frames_do_not_raise(self):
        fn = registry.TYPES['minimap_openings'].build({k: v for k, v in spec().items() if k != 'detector'}, card())
        self.assertEqual(fn(np.zeros((8, 8, 3), np.uint8))['minimap_openings'], [])
        self.assertEqual(fn(np.zeros((H, W, 3), np.uint8))['minimap_openings'], [])

    def test_results_are_nearest_first_and_capped(self):
        dots = []
        for y in (100, 80, 60, 45, 30, 20):
            dots += [(1100 + 6 * i, y) for i in range(4)]
        out = signals_for(frame(dots=dots))['minimap_openings']
        self.assertGreater(len(out), 1)
        self.assertLessEqual(len(out), spec()['max_openings'])
        self.assertEqual([o['dist_px'] for o in out], sorted(o['dist_px'] for o in out))


class WiringTest(unittest.TestCase):
    def test_card_validates_and_registry_builds_function(self):
        import json
        self.assertEqual(validate_card(json.loads(CYBERPUNK.read_text(encoding='utf-8'))), [])
        fns = registry.build_signals(card())
        self.assertGreater(len(fns), 0)

    def test_vocab_has_standard_name_under_route(self):
        self.assertEqual(vocab.SIGNALS['minimap_openings'].concept, 'route')

    def test_only_one_signal_function_emits_the_key_and_no_route_name_is_reused(self):
        fns = registry.build_signals(card())
        outs = [set(fn(np.zeros((720, 1280, 3), np.uint8))) for fn in fns]
        self.assertEqual(sum('minimap_openings' in o for o in outs), 1)
        self.assertEqual(sum(1 for o in outs if 'minimap_openings' in o and len(o) > 1), 0)

    def test_check_reports_missing_keys_and_bad_shapes(self):
        full = {k: v for k, v in spec().items() if k not in ('detector', 'note')}
        check = registry.TYPES['minimap_openings'].check
        self.assertEqual(check(full), [])
        self.assertEqual(check({k: v for k, v in full.items() if k != 'merge_px'}), ['merge_px: 필요함'])
        self.assertEqual(check({**full, 'margin_px': [4, 12]}), ['margin_px: 수 4개 목록이어야 함'])
        self.assertEqual(check({**full, 'icon_hsv_lo': 'x'}), ['icon_hsv_lo: 수 3개 목록이어야 함'])
        self.assertEqual(check({**full, 'max_pieces': 'many'}), ['max_pieces: 수여야 함'])

    def test_card_without_minimap_route_is_rejected_by_validation(self):
        import json
        raw = json.loads(CYBERPUNK.read_text(encoding='utf-8'))
        raw['perception']['concepts']['route']['detectors'] = [
            e for e in raw['perception']['concepts']['route']['detectors'] if e['detector'] == 'minimap_openings']
        self.assertIn('perception.concepts.route: minimap_openings는 minimap_route가 필요함', validate_card(raw))

    def test_build_needs_route_card(self):
        class NoRoute:
            @staticmethod
            def minimap_route():
                return None
        with self.assertRaises(ValueError):
            mo.build({k: v for k, v in spec().items() if k != 'detector'}, NoRoute())


if __name__ == '__main__':
    unittest.main()
