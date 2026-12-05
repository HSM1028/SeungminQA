"""hit_direction 시험: 조준선 둘레 피격 방향 호를 그린 가짜 화면으로 방향 읽기와 거르기.
시험: python -m unittest agent.tests.test_hit_direction"""
import unittest
from pathlib import Path

import cv2
import numpy as np

from agent.contracts import CARD_KEYS
from agent.perception.hit_direction import HitDirection, make_signals
from agent.tests.test_gamecard import VIRTUAL_CARD
from agent.world.gamecard import GameCard, validate_card

CARD = GameCard.load(Path(__file__).resolve().parents[2] / 'games' / 'cyberpunk2077' / 'gamecard.json')
SPEC = CARD.hit_direction()
RED = (230, 70, 75)                                   # 40~43차 호 화소(R 190~230, G·B 70~95)


def blank(w=1280, h=720):
    return np.full((h, w, 3), (30, 34, 40), np.uint8)


def arc(img, deg, span=50, color=RED, r_in=128, r_out=138):
    """화면 중심 둘레에 deg 방향(정면 0, 시계 방향 +)으로 span도 띠를 그린다(반지름은 1280 폭 기준)."""
    k = img.shape[1] / 1280
    c = (img.shape[1] // 2, img.shape[0] // 2)
    r, th = int(round((r_in + r_out) / 2 * k)), max(1, int(round((r_out - r_in) * k)))
    cv2.ellipse(img, c, (r, r), 0, deg - 90 - span / 2, deg - 90 + span / 2, color, th)   # cv2 각: +x에서 시계 방향
    return img


def diff(a, b):
    return abs((a - b + 180) % 360 - 180)


class ReadTest(unittest.TestCase):
    def setUp(self):
        self.rd = HitDirection(SPEC)

    def test_reads_the_arc_direction_front_zero_clockwise_plus(self):
        for deg in (0, 10, 45, 90, 135, 180, -135, -90, -45):
            with self.subTest(deg=deg):
                got = self.rd.read_direction(arc(blank(), deg))
                self.assertIsNotNone(got)
                self.assertLessEqual(diff(got, deg), 3)
                self.assertTrue(-180 <= got <= 180)

    def test_other_frame_sizes_read_the_same(self):
        for w, h in ((1920, 1080), (2560, 1440)):
            with self.subTest(w=w):
                self.assertLessEqual(diff(self.rd.read_direction(arc(blank(w, h), -100)), -100), 3)

    def test_no_arc_or_a_teal_arc_is_none(self):
        self.assertIsNone(self.rd.read_direction(blank()))
        self.assertIsNone(self.rd.read_direction(arc(blank(), 60, color=(40, 200, 200))))   # 청록 호는 피격이 아니다
        self.assertIsNone(self.rd.read_direction(arc(blank(), 60, color=(120, 40, 40))))    # 어두운 빨강
        self.assertIsNone(self.rd.read_direction(np.zeros((720, 1280), np.uint8)))

    def test_a_short_piece_is_none(self):
        # 호 칸이 min_bins(4)보다 적으면 거른다: 32~43차 전투 밖 오탐 7번(빨간 차체·간판·문 위 조명)이 모두 칸 3개였다
        self.assertIsNone(self.rd.read_direction(arc(blank(), 30, span=8)))
        self.assertIsNotNone(self.rd.read_direction(arc(blank(), 30, span=20)))

    def test_a_wide_red_object_on_the_ring_is_none(self):
        img = blank()
        cv2.rectangle(img, (640 + 100, 300), (640 + 170, 420), RED, -1)  # 반지름 띠를 넘어 넓게 빨간 물체(차체)
        self.assertIsNone(self.rd.read_direction(img))

    def test_of_two_arcs_the_larger_wins(self):
        img = arc(arc(blank(), -90, span=60), 150, span=30)
        self.assertLessEqual(diff(self.rd.read_direction(img), -90), 3)

    def test_signals(self):
        sig = make_signals(SPEC)
        self.assertEqual(sig(blank()), {'hit_direction_deg': None})
        self.assertLessEqual(diff(sig(arc(blank(), 120))['hit_direction_deg'], 120), 3)


class CardTest(unittest.TestCase):
    def test_cyberpunk_card_section(self):
        spec = dict(SPEC)
        spec.pop('note')
        self.assertEqual(spec, {'edge_r': [128, 132], 'ring_r': [128, 140], 'window_r': [112, 156], 'center': [0.5, 0.5],
                                'ref_width': 1280, 'red_min': 150, 'red_over': 80, 'bin_deg': 5, 'edge_min': 8,
                                'conc': 0.8, 'min_bins': 4, 'min_px': 60})

    def test_without_the_section_it_is_off(self):
        data = dict(CARD.data, perception={k: v for k, v in CARD.data['perception'].items() if k != 'hit_direction'})
        data['mission'] = dict(data['mission'], combat={k: v for k, v in data['mission']['combat'].items() if k != 'hit_turn'})
        self.assertIsNone(GameCard.from_dict(data, base_dir=CARD.base_dir).hit_direction())

    def test_section_validation(self):
        self.assertIn('perception.hit_direction', CARD_KEYS)
        ok = {'edge_r': [128, 132], 'ring_r': [128, 140], 'window_r': [112, 156]}
        card = lambda sec: dict(VIRTUAL_CARD, perception={'hit_direction': sec})
        self.assertEqual(validate_card(card(ok)), [])
        for key, bad in (('edge_r', None), ('edge_r', [130, 130]), ('ring_r', [0, 140]), ('window_r', 5),
                         ('ring_r', [130, 140]), ('center', [0.5, 1.2]), ('ref_width', 0), ('bin_deg', 7), ('bin_deg', 0),
                         ('red_min', 300), ('red_over', -1), ('edge_min', 0), ('min_px', 'x'), ('conc', 0), ('conc', 1.5),
                         ('min_bins', 2.5)):
            with self.subTest(key=key, bad=bad):
                sec = dict(ok)
                if bad is None:
                    sec.pop(key)
                else:
                    sec[key] = bad
                problems = validate_card(card(sec))
                self.assertTrue(any(f'perception.hit_direction.{key}' in p for p in problems), problems)


class AgentWiringTest(unittest.TestCase):
    def test_the_agent_emits_hit_direction_deg_from_the_card(self):
        from agent.tests.test_mission_wiring import build_agent
        agent = build_agent('cyberpunk2077')
        out = {}
        for fn in agent.perception._extra:
            out.update(fn(arc(blank(), -90)))
        self.assertLessEqual(diff(out['hit_direction_deg'], -90), 3)


if __name__ == '__main__':
    unittest.main()
