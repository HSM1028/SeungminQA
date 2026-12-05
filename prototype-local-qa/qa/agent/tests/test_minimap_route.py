"""perception.minimap_route 단위 시험. 1280x720 검은 프레임에 화살표와 경로를 그려 방향을 검증한다."""
import copy
import dataclasses
import json
import math
import re
import unittest
from pathlib import Path

import cv2
import numpy as np

from agent.perception.minimap_route import (THUMB_N, RouteParams, detect_route, make_signals, route_thumb,
                                              threat_alerts, threat_icons)
from agent.perception.registry import flatten
from agent.runtime.route_leaves import thumb_diff
from agent.tests.test_gamecard import VIRTUAL_CARD
from agent.world.gamecard import validate_card

H, W = 720, 1280
ROI = (0.85, 0.035, 0.969, 0.27)
OX, OY = int(ROI[0] * W), int(ROI[1] * H)   # ROI 왼쪽 위의 프레임 좌표
ARROW_XY = (76, 100)                         # ROI 좌표
ARROW_HSV = (76, 200, 230)
ROUTE_HSV = (20, 180, 240)
PARAMS = RouteParams(                        # 2026-12-04 사이버펑크 2077 카드 값(그때 모듈 상수와 같다)
    arrow_lo=(70, 130, 150), arrow_hi=(82, 255, 255), arrow_area=(10, 200),
    route_lo=(10, 100, 150), route_hi=(30, 255, 255), route_min_extent=14, route_min_area=20,
    bottom_band=0.20, look_px=22, seed_slack_px=12.0)
SPEC = {'arrow': {'hsv_lo': [70, 130, 150], 'hsv_hi': [82, 255, 255], 'area_px': [10, 200]},
        'route': {'hsv_lo': [10, 100, 150], 'hsv_hi': [30, 255, 255], 'min_extent_px': 14, 'min_area_px': 20},
        'bottom_band': 0.20, 'look_px': 22, 'seed_slack_px': 12.0,
        'roi': [0.85, 0.035, 0.969, 0.27]}


def _rgb(hsv):
    return tuple(int(v) for v in cv2.cvtColor(np.uint8([[hsv]]), cv2.COLOR_HSV2RGB)[0, 0])


def _pt(p):
    return (OX + p[0], OY + p[1])


def blank():
    return np.zeros((H, W, 3), np.uint8)


def draw_arrow(img, cx=ARROW_XY[0], cy=ARROW_XY[1]):
    tri = np.array([_pt((cx, cy - 8)), _pt((cx - 6, cy + 6)), _pt((cx + 6, cy + 6))], np.int32)
    cv2.fillPoly(img, [tri], _rgb(ARROW_HSV))


def draw_line(img, points, thickness=3):
    pts = [_pt(p) for p in points]
    for a, b in zip(pts[:-1], pts[1:]):
        cv2.line(img, a, b, _rgb(ROUTE_HSV), thickness, cv2.LINE_8)


class MinimapRouteTest(unittest.TestCase):
    def test_diagonal_right_up(self):
        img = blank()
        draw_arrow(img)
        draw_line(img, [(80, 88), (130, 38)])
        obs = detect_route(img, ROI, params=PARAMS)
        self.assertTrue(obs.visible)
        # 화살표 중심(76, 101.3)에서 선을 따라 look_px칸 앞인 (102, 66) 쪽을 본다: atan2(26, 35.3) ≈ 36°.
        # 선이 45°로 뻗어도 화살표 중심이 선 시작보다 아래·왼쪽에 있어 각도가 조금 작다.
        self.assertAlmostEqual(obs.angle_deg, 36, delta=8)
        self.assertAlmostEqual(obs.arrow[0], ARROW_XY[0], delta=2)

    def test_straight_up_then_left(self):
        img = blank()
        draw_arrow(img)
        draw_line(img, [(76, 88), (76, 60), (20, 60)])
        obs = detect_route(img, ROI, params=PARAMS)
        self.assertTrue(obs.visible)
        self.assertAlmostEqual(obs.angle_deg, 0, delta=10)

    def test_quest_box_beside_arrow_loses_to_long_route(self):
        # 화살표 옆에 작은 노란 네모(퀘스트 구역)가 붙어 있고, 진짜 경로는 화살표에 가려 끊긴 채 아래로 길게 간다
        img = blank()
        draw_line(img, [(68, 96), (48, 96), (48, 76), (68, 76), (68, 96)])
        draw_line(img, [(78, 114), (118, 134)])
        draw_arrow(img)
        obs = detect_route(img, ROI, params=PARAMS)
        self.assertTrue(obs.visible)
        self.assertGreater(abs(obs.angle_deg), 90)              # 오른쪽 뒤(네모는 왼쪽 앞)

    def test_route_cut_by_an_icon_loses_to_the_box_unless_bridged(self):
        # 12-04 실측: 앞으로 가는 경로가 아이콘에 가려 끊기고(틈 6칸), 화살표 뒤에 구역 테두리(열린 네모)가 붙어 있다.
        # 잇지 않으면 화살표 쪽 토막(24칸)보다 네모가 멀리 뻗어 네모를 고른다. 이으면 경로가 훨씬 멀리 뻗는다.
        img = blank()
        draw_line(img, [(76, 88), (76, 64)])                    # 화살표 쪽 토막
        draw_line(img, [(76, 55), (76, 10)])                    # 틈 뒤의 경로
        draw_line(img, [(82, 112), (82, 142), (112, 142), (112, 112), (90, 112)])
        draw_arrow(img)
        cut = detect_route(img, ROI, params=PARAMS)
        self.assertGreater(abs(cut.angle_deg), 90, '잇지 않으면 뒤쪽 네모를 고른다')
        bridged = detect_route(img, ROI, params=dataclasses.replace(PARAMS, route_close_px=9))
        self.assertTrue(bridged.visible)
        self.assertAlmostEqual(bridged.angle_deg, 0, delta=10)

    def test_close_px_does_not_bridge_into_the_bottom_band(self):
        img = blank()
        draw_arrow(img)
        draw_line(img, [(80, 88), (130, 38)])
        a = detect_route(img, ROI, params=PARAMS)
        b = detect_route(img, ROI, params=dataclasses.replace(PARAMS, route_close_px=9))
        self.assertAlmostEqual(a.angle_deg, b.angle_deg, delta=3)

    def test_route_behind(self):
        img = blank()
        draw_arrow(img)
        draw_line(img, [(76, 112), (76, 130)])
        obs = detect_route(img, ROI, params=PARAMS)
        self.assertTrue(obs.visible)
        self.assertGreater(abs(obs.angle_deg), 90)              # 오른쪽 뒤(네모는 왼쪽 앞)

    def test_no_route(self):
        img = blank()
        draw_arrow(img)
        obs = detect_route(img, ROI, params=PARAMS)
        self.assertIsNotNone(obs.arrow)
        self.assertFalse(obs.visible)

    def test_no_arrow(self):
        img = blank()
        draw_line(img, [(80, 88), (130, 38)])
        obs = detect_route(img, ROI, params=PARAMS)
        self.assertIsNone(obs.arrow)
        self.assertFalse(obs.visible)

    def test_far_route_aims_nearest_point(self):
        img = blank()
        draw_arrow(img)
        draw_line(img, [(110, 40), (140, 40)])
        obs = detect_route(img, ROI, params=PARAMS)
        self.assertTrue(obs.visible)
        self.assertGreater(obs.dist_px, PARAMS.look_px)
        ax, ay = obs.arrow
        expected = float(np.degrees(np.arctan2(110 - ax, -(40 - ay))))   # 가장 가까운 끝점(약 29도)
        self.assertAlmostEqual(obs.angle_deg, expected, delta=5)
        self.assertLess(obs.angle_deg, 35)   # 먼 끝(약 46도)을 겨누면 안 된다

    def test_small_icon_is_not_route(self):
        img = blank()
        draw_arrow(img)
        x, y = _pt((100, 50))
        img[y:y + 5, x:x + 5] = _rgb(ROUTE_HSV)
        obs = detect_route(img, ROI, params=PARAMS)
        self.assertIsNotNone(obs.arrow)
        self.assertFalse(obs.visible)

    def test_bottom_band_is_ignored(self):
        # 아래 20% 띠(ROI 행 135 이상)의 초록·주황은 무시한다.
        img = blank()
        draw_arrow(img, cx=60, cy=100)
        draw_arrow(img, cx=76, cy=150)                      # 가로 가운데에 더 가깝지만 띠 안
        draw_line(img, [(30, 150), (120, 150)])
        obs = detect_route(img, ROI, params=PARAMS)
        self.assertAlmostEqual(obs.arrow[0], 60, delta=2)
        self.assertFalse(obs.visible)

        only_band = blank()
        draw_arrow(only_band, cx=76, cy=150)
        self.assertIsNone(detect_route(only_band, ROI, params=PARAMS).arrow)

    def test_from_spec_maps_every_field(self):
        spec = {'arrow': {'hsv_lo': [1, 2, 3], 'hsv_hi': [4, 5, 6], 'area_px': [7, 8]},
                'route': {'hsv_lo': [9, 10, 11], 'hsv_hi': [12, 13, 14], 'min_extent_px': 15, 'min_area_px': 16},
                'bottom_band': 0.3, 'look_px': 17, 'seed_slack_px': 18.5,
                'roi': [0.1, 0.2, 0.3, 0.4]}
        p = RouteParams.from_spec(spec)
        self.assertEqual(p.arrow_lo, (1, 2, 3))
        self.assertEqual(p.arrow_hi, (4, 5, 6))
        self.assertEqual(p.arrow_area, (7, 8))
        self.assertEqual(p.route_lo, (9, 10, 11))
        self.assertEqual(p.route_hi, (12, 13, 14))
        self.assertEqual(p.route_min_extent, 15)
        self.assertEqual(p.route_min_area, 16)
        self.assertEqual(p.bottom_band, 0.3)
        self.assertEqual(p.look_px, 17)
        self.assertEqual(p.seed_slack_px, 18.5)
        self.assertEqual(p.route_close_px, 0)
        spec['route']['close_px'] = 9
        self.assertEqual(RouteParams.from_spec(spec).route_close_px, 9)
        self.assertEqual(RouteParams.from_spec(SPEC), PARAMS)

    def test_route_color_outside_range_is_not_route(self):
        img = blank()
        draw_arrow(img)
        draw_line(img, [(80, 88), (130, 38)])
        blue_route = dataclasses.replace(PARAMS, route_lo=(100, 100, 150), route_hi=(120, 255, 255))
        obs = detect_route(img, ROI, params=blue_route)
        self.assertIsNotNone(obs.arrow)
        self.assertFalse(obs.visible)

    def test_arrow_color_outside_range_is_not_arrow(self):
        img = blank()
        draw_arrow(img)
        red_arrow = dataclasses.replace(PARAMS, arrow_lo=(0, 130, 150), arrow_hi=(5, 255, 255))
        self.assertIsNone(detect_route(img, ROI, params=red_arrow).arrow)

    def test_bottom_band_zero_keeps_bottom_route(self):
        img = blank()
        draw_arrow(img, cx=60, cy=100)
        draw_line(img, [(30, 150), (120, 150)])             # 기본 띠(아래 20%)에서는 무시되는 선
        self.assertFalse(detect_route(img, ROI, params=PARAMS).visible)
        obs = detect_route(img, ROI, params=dataclasses.replace(PARAMS, bottom_band=0.0))
        self.assertTrue(obs.visible)

    def test_make_signals_visible(self):
        img = blank()
        draw_arrow(img)
        draw_line(img, [(80, 88), (130, 38)])
        out = make_signals(SPEC)(img)
        self.assertEqual(set(out), {'route_visible', 'route_bearing', 'route_arrow'})
        self.assertIs(type(out['route_visible']), bool)
        self.assertIs(out['route_arrow'], True)
        self.assertIs(type(out['route_bearing']), float)
        self.assertTrue(out['route_visible'])
        self.assertEqual(out['route_bearing'], detect_route(img, ROI, params=PARAMS).angle_deg)

    def test_make_signals_hidden_bearing_is_zero(self):
        img = blank()
        draw_arrow(img)                                     # 경로 없음
        out = make_signals(SPEC)(img)
        self.assertIs(out['route_visible'], False)
        self.assertEqual(out['route_bearing'], 0.0)
        self.assertIs(type(out['route_bearing']), float)
        self.assertIs(out['route_arrow'], True)                 # 경로가 없어도 화살표는 보인다(HUD가 그려진다)
        self.assertEqual(make_signals(SPEC)(blank()),           # 화살표도 없음
                         {'route_visible': False, 'route_bearing': 0.0, 'route_arrow': False})

    def test_params_is_required(self):
        with self.assertRaises(TypeError):
            detect_route(blank(), ROI)


BRANCH_PARAMS = dataclasses.replace(PARAMS, route_close_px=9, branch_ring_px=40)
SPEC_RING = dict(SPEC, branch_ring_px=40)
BX, BY = 76, 80                              # 갈래 시험의 화살표 자리(위아래로 반지름 40 원이 ROI 안에 든다)
TURN = [(74, 72), (74, 64), (36, 64)]        # ㄴ자 팔: 끝이 화살표 바로 위에서 닿고, 위로 조금 가다 왼쪽으로 꺾는다
PASSING = [(84, 30), (84, 130)]              # 화살표 옆 8 px를 지나 위아래로 뻗는 직선


def rotated(points, deg):
    """화살표 중심(삼각형 넓이 중심 y+1.33) 둘레로 deg도 돌린 점들. +는 시계 방향(방향각이 +deg만큼 는다)."""
    t = math.radians(deg)
    cy = BY + 1.33
    return [(round(BX + (x - BX) * math.cos(t) - (y - cy) * math.sin(t)),
             round(cy + (y - cy) * math.cos(t) + (x - BX) * math.sin(t))) for x, y in points]


def three_branch_scene(deg=0):
    """지하 갈림길: 화살표 옆을 지나는 직선과 ㄴ자 팔. 지도가 deg도 돌았다(화살표는 늘 위를 본다)."""
    img = blank()
    draw_line(img, rotated(TURN, deg))
    draw_line(img, rotated(PASSING, deg))
    draw_arrow(img, BX, BY)
    return img


def circ(a, b):
    return abs((a - b + 180) % 360 - 180)


class BranchRingTest(unittest.TestCase):
    def test_three_branches_around_the_arrow(self):
        obs = detect_route(three_branch_scene(), ROI, params=BRANCH_PARAMS)
        self.assertTrue(obs.visible)
        self.assertEqual(len(obs.branches), 3)
        self.assertEqual(obs.branches[0], obs.angle_deg)
        self.assertEqual(len(set(round(b) for b in obs.branches)), 3)

    def test_branches_follow_the_map_rotation(self):
        # 같은 그림을 화살표 둘레로 돌려도 갈래 개수가 같고 갈래마다 원래 방향 + 회전각 근처에 있다(실측 최대 8도).
        # 주 갈래(angle_deg)는 직선거리로 가장 먼 끝을 고르는 기존 규칙이라 이 그림에서는 같은 갈래를 따라 돌지만,
        # 실제 프레임에서는 지도가 돌 때 다른 갈래로 바뀌었다(12-05). 갈래 목록은 그때 쓸 수 있는 묶음이다.
        base = detect_route(three_branch_scene(0), ROI, params=BRANCH_PARAMS)
        self.assertEqual(len(base.branches), 3)
        for deg in (-20, 20):
            with self.subTest(deg=deg):
                obs = detect_route(three_branch_scene(deg), ROI, params=BRANCH_PARAMS)
                self.assertEqual(len(obs.branches), 3)
                self.assertEqual(obs.branches[0], obs.angle_deg)
                matched = set()
                for b in base.branches:
                    near = min(range(3), key=lambda i: circ(obs.branches[i], b + deg))
                    self.assertLessEqual(circ(obs.branches[near], b + deg), 10)
                    matched.add(near)
                self.assertEqual(len(matched), 3, '원래 갈래마다 다른 갈래에 짝지어져야 한다')

    def test_single_line_is_one_branch(self):
        img = blank()
        draw_arrow(img)
        draw_line(img, [(76, 88), (76, 30)])
        obs = detect_route(img, ROI, params=BRANCH_PARAMS)
        self.assertTrue(obs.visible)
        self.assertEqual(obs.branches, (obs.angle_deg,))

    def test_fork_after_look_px_inside_the_ring_is_one_branch(self):
        # look_px(22)까지 같은 길이고 그 뒤 원(40) 안에서 갈라지는 두 팔은 겨눌 점이 같아 하나로 낸다(지금 조향이 같다)
        img = blank()
        draw_line(img, [(BX, BY - 8), (BX, BY - 32), (BX - 36, BY - 72)])
        draw_line(img, [(BX, BY - 32), (BX + 36, BY - 72)])
        draw_arrow(img, BX, BY)
        obs = detect_route(img, ROI, params=BRANCH_PARAMS)
        self.assertTrue(obs.visible)
        self.assertEqual(obs.branches, (obs.angle_deg,))
        self.assertLess(abs(obs.angle_deg), 10)

    def test_thick_slanted_line_is_one_branch(self):
        # 굵은 비스듬한 선에서 주 갈래의 길과 호까지의 길이 굵기 안에서 갈라져 몇 도 차이의 같은 갈래가 둘 나왔다.
        # 주 갈래의 길이 지나는 호는 주 갈래 자신으로 본다.
        for end in [(130, 34), (110, 28), (120, 54), (30, 40)]:
            with self.subTest(end=end):
                img = blank()
                draw_arrow(img)
                draw_line(img, [(78, 86), end])
                obs = detect_route(img, ROI, params=BRANCH_PARAMS)
                self.assertTrue(obs.visible)
                self.assertEqual(obs.branches, (obs.angle_deg,))

    def test_small_box_inside_the_ring_is_not_a_branch(self):
        # 화살표에 붙은 작은 구역 테두리(가장 먼 모서리가 화살표에서 약 34 px)는 반지름 40 원에 닿지 않는다.
        box = [(68, 96), (52, 96), (52, 78), (68, 78), (68, 96)]
        img = blank()
        draw_line(img, box)
        draw_line(img, [(78, 88), (78, 30)])
        draw_arrow(img)
        obs = detect_route(img, ROI, params=BRANCH_PARAMS)
        self.assertEqual(obs.branches, (obs.angle_deg,))
        self.assertGreater(obs.angle_deg, -10)                  # 네모(왼쪽 앞)가 아니라 직선
        alone = blank()                                         # 네모만 있으면 경로는 보이지만 원과 만나는 갈래가 없다
        draw_line(alone, box)
        draw_arrow(alone)
        only = detect_route(alone, ROI, params=BRANCH_PARAMS)
        self.assertTrue(only.visible)
        self.assertEqual(only.branches, (only.angle_deg,))

    def test_loop_inside_the_ring_keeps_the_forward_branch(self):
        # 주차장: 경로가 앞에서 작은 닫힌 고리를 그리고 고리가 모두 반지름 40 원 안에 든다. 바깥 원에는 뒤로 가는 선만 닿아
        # [173]처럼 앞 갈래가 사라졌다(12-05 실행 034856·040056). look_px 원에서 고리의 오른쪽 변(앞)을 갈래로 더한다.
        img = blank()
        draw_line(img, [(BX, 130), (BX, 76)])                                     # 아래에서 화살표를 지나 위로
        draw_line(img, [(BX, 76), (BX - 20, 76), (BX - 20, 50), (BX, 50), (BX, 76)])  # 20x26 닫힌 고리, 오른쪽 변이 선의 연장
        draw_arrow(img, BX, BY)
        obs = detect_route(img, ROI, params=BRANCH_PARAMS)
        self.assertTrue(obs.visible)
        self.assertEqual(obs.branches[0], obs.angle_deg)
        self.assertTrue(any(circ(b, 180) < 15 for b in obs.branches), obs.branches)   # 뒤로 가는 선
        self.assertTrue(any(circ(b, 0) < 15 for b in obs.branches), obs.branches)     # 고리의 오른쪽 변(앞)
        self.assertEqual(len(obs.branches), 3, obs.branches)                         # 고리의 왼쪽 변(왼쪽 앞)도 갈래다

    def test_loop_behind_the_arrow_adds_no_inner_branch(self):
        # 위 시험의 거울: 앞(위)으로 선이 뻗고 고리가 뒤에 있다. 바깥 원의 유일한 갈래가 앞을 향하므로 안쪽 호는 더하지 않는다.
        img = blank()
        draw_line(img, [(BX, 30), (BX, 86)])
        draw_line(img, [(BX, 86), (BX - 20, 86), (BX - 20, 112), (BX, 112), (BX, 86)])
        draw_arrow(img, BX, BY)
        obs = detect_route(img, ROI, params=BRANCH_PARAMS)
        self.assertTrue(obs.visible)
        self.assertLess(circ(obs.angle_deg, 0), 15)
        self.assertEqual(obs.branches, (obs.angle_deg,))

    def test_box_beside_a_line_through_the_ring_adds_no_inner_branch(self):
        # 바깥 원이 위아래 두 갈래를 보면 안쪽 원 호(화살표 옆 구역 테두리)는 더하지 않는다.
        box = [(BX - 8, BY - 4), (BX - 24, BY - 4), (BX - 24, BY - 22), (BX - 8, BY - 22), (BX - 8, BY - 4)]
        img = blank()
        draw_line(img, box)
        draw_line(img, [(BX + 2, 30), (BX + 2, 130)])
        draw_arrow(img, BX, BY)
        obs = detect_route(img, ROI, params=BRANCH_PARAMS)
        self.assertEqual(len(obs.branches), 2, obs.branches)
        self.assertLess(circ(obs.branches[0], 0), 15)
        self.assertLess(circ(obs.branches[1], 180), 15)

    def test_box_ahead_with_only_a_line_behind_becomes_a_branch(self):
        # 받아들인 대가: 바깥 원의 유일한 갈래가 뒤를 향하면 화살표 근처 덩어리를 모두 보므로, 앞에 있는 구역 테두리도
        # 갈래로 낀다(고리가 화살표에 가려 따로 떨어진 덩어리가 되기 때문). 첫 원소는 그대로 뒤로 가는 주 판독이다.
        box = [(BX - 8, BY - 4), (BX - 24, BY - 4), (BX - 24, BY - 22), (BX - 8, BY - 22), (BX - 8, BY - 4)]
        img = blank()
        draw_line(img, box)
        draw_line(img, [(BX + 2, BY + 8), (BX + 2, 130)])
        draw_arrow(img, BX, BY)
        obs = detect_route(img, ROI, params=BRANCH_PARAMS)
        self.assertLess(circ(obs.branches[0], 180), 15)
        self.assertGreater(len(obs.branches), 1, obs.branches)
        self.assertTrue(all(-90 < b < 0 for b in obs.branches[1:]), obs.branches)   # 왼쪽 앞의 네모

    def test_short_stub_inside_the_look_circle_is_not_a_branch(self):
        # 길이가 look_px(22)보다 짧아 안쪽 원에 닿지 않는 막다른 토막은 갈래가 아니다.
        img = blank()
        draw_line(img, [(BX, 130), (BX, 88)])
        draw_line(img, [(BX, 92), (BX + 12, 92)])
        draw_arrow(img, BX, BY)
        obs = detect_route(img, ROI, params=BRANCH_PARAMS)
        self.assertTrue(obs.visible)
        self.assertEqual(obs.branches, (obs.angle_deg,))

    def test_no_ring_means_no_branches_and_same_other_fields(self):
        scenes = []
        img = blank(); draw_arrow(img); draw_line(img, [(80, 88), (130, 38)]); scenes.append(img)
        img = blank(); draw_arrow(img); draw_line(img, [(76, 88), (76, 60), (20, 60)]); scenes.append(img)
        img = blank()
        draw_line(img, [(68, 96), (48, 96), (48, 76), (68, 76), (68, 96)])
        draw_line(img, [(78, 114), (118, 134)])
        draw_arrow(img)
        scenes.append(img)
        img = blank(); draw_arrow(img); draw_line(img, [(110, 40), (140, 40)]); scenes.append(img)   # 먼 경로
        img = blank(); draw_arrow(img); scenes.append(img)                                            # 경로 없음
        img = blank(); draw_line(img, [(80, 88), (130, 38)]); scenes.append(img)                      # 화살표 없음
        scenes.append(three_branch_scene(20))
        for close in (0, 9):
            for i, img in enumerate(scenes):
                with self.subTest(scene=i, close=close):
                    off = detect_route(img, ROI, params=dataclasses.replace(PARAMS, route_close_px=close))
                    on = detect_route(img, ROI, params=dataclasses.replace(PARAMS, route_close_px=close,
                                                                           branch_ring_px=40))
                    self.assertEqual(off.branches, ())
                    self.assertEqual(dataclasses.replace(on, branches=()), off)
                    if on.visible:
                        self.assertEqual(on.branches[0], on.angle_deg)
                    else:
                        self.assertEqual(on.branches, ())

    def test_ring_outside_the_roi_or_band_does_not_crash(self):
        img = blank()
        draw_arrow(img)
        draw_line(img, [(80, 88), (130, 38)])
        for ring in (1, 120, 200):
            with self.subTest(ring=ring):
                obs = detect_route(img, ROI, params=dataclasses.replace(PARAMS, branch_ring_px=ring))
                self.assertTrue(obs.visible)
                self.assertEqual(obs.branches[0], obs.angle_deg)

    def test_from_spec_branch_ring(self):
        self.assertEqual(RouteParams.from_spec(SPEC).branch_ring_px, 0)
        self.assertEqual(RouteParams.from_spec(dict(SPEC, branch_ring_px=40)).branch_ring_px, 40)
        self.assertEqual(RouteParams.from_spec(dict(SPEC, branch_ring_px=None)).branch_ring_px, 0)

    def test_make_signals_keys_without_ring_are_unchanged(self):
        img = three_branch_scene()
        self.assertEqual(set(make_signals(SPEC)(img)), {'route_visible', 'route_bearing', 'route_arrow'})
        self.assertEqual(set(make_signals(dict(SPEC, branch_ring_px=0))(img)), {'route_visible', 'route_bearing', 'route_arrow'})

    def test_make_signals_route_branches(self):
        img = three_branch_scene()
        out = make_signals(SPEC_RING)(img)
        self.assertEqual(set(out), {'route_visible', 'route_bearing', 'route_arrow', 'route_branches'})
        self.assertIs(type(out['route_branches']), list)
        self.assertTrue(out['route_visible'])
        self.assertGreaterEqual(len(out['route_branches']), 1)
        self.assertEqual(out['route_branches'][0], out['route_bearing'])
        self.assertTrue(all(type(b) is float for b in out['route_branches']))
        hidden = blank()
        draw_arrow(hidden)                                      # 경로 없음
        self.assertEqual(make_signals(SPEC_RING)(hidden),
                         {'route_visible': False, 'route_bearing': 0.0, 'route_arrow': True, 'route_branches': []})
        self.assertEqual(make_signals(SPEC_RING)(blank()),      # 화살표도 없음
                         {'route_visible': False, 'route_bearing': 0.0, 'route_arrow': False, 'route_branches': []})

    def test_card_check_for_branch_ring_px(self):
        def problems(**extra):
            d = copy.deepcopy(VIRTUAL_CARD)
            d['perception'] = {'minimap_route': dict(copy.deepcopy(SPEC), **extra)}
            return validate_card(d)

        self.assertEqual(problems(), [])
        for ok in (40, 0, 200, None):
            with self.subTest(ok=ok):
                self.assertEqual(problems(branch_ring_px=ok), [])
        for bad in (-1, 201, 1.5, True, '40'):
            with self.subTest(bad=bad):
                self.assertTrue(any('perception.minimap_route.branch_ring_px' in p
                                    for p in problems(branch_ring_px=bad)), bad)

    def test_card_check_for_turn_deadzone_deg(self):
        def problems(**extra):
            d = copy.deepcopy(VIRTUAL_CARD)
            d['perception'] = {'minimap_route': dict(copy.deepcopy(SPEC), **extra)}
            return validate_card(d)

        for ok in (8, 0, 45, 7.5, None):
            with self.subTest(ok=ok):
                self.assertEqual(problems(turn_deadzone_deg=ok), [])
        for bad in (-1, 46, True, '8', float('nan')):
            with self.subTest(bad=bad):
                self.assertTrue(any('perception.minimap_route.turn_deadzone_deg' in p
                                    for p in problems(turn_deadzone_deg=bad)), bad)

    def test_card_check_for_detour(self):
        good = {'bout_ms': 5000, 'step_deg': 40, 'max_deg': 120, 'flip_deg': 500.5, 'walk_ms': 1000}

        def problems(**over):
            d = copy.deepcopy(VIRTUAL_CARD)
            detour = dict(good, **over)
            d['perception'] = {'minimap_route': dict(copy.deepcopy(SPEC), detour={k: v for k, v in detour.items()
                                                                                  if v is not None})}
            return [p for p in validate_card(d) if 'perception.minimap_route.detour' in p]

        self.assertEqual(problems(), [])
        self.assertEqual(problems(bout_ms=0, step_deg=1, max_deg=1, flip_deg=30, walk_ms=100), [])
        self.assertEqual(problems(bout_ms=60000, step_deg=180, max_deg=180, flip_deg=1080, walk_ms=10000), [])
        for key in good:                                           # 키가 하나 없으면 오류 하나
            with self.subTest(missing=key):
                self.assertEqual(len(problems(**{key: None})), 1)
        for bad in (dict(max_deg=39), dict(bout_ms=-1), dict(bout_ms=60001), dict(bout_ms=1.5), dict(step_deg=0.5),
                    dict(step_deg=181, max_deg=181), dict(max_deg=181), dict(flip_deg=29), dict(flip_deg=1081), dict(flip_deg=119),
                    dict(walk_ms=99), dict(walk_ms=10001), dict(walk_ms=True), dict(step_deg='40')):
            with self.subTest(bad=bad):
                self.assertTrue(problems(**bad), bad)
        for name in ('bout_ms', 'step_deg', 'max_deg', 'flip_deg', 'walk_ms'):
            with self.subTest(single=name):
                self.assertEqual(len(problems(**{name: -5})), 1)
        d = copy.deepcopy(VIRTUAL_CARD)
        d['perception'] = {'minimap_route': dict(copy.deepcopy(SPEC), detour=[1])}
        self.assertEqual(len([p for p in validate_card(d) if 'detour' in p]), 1)

    def test_card_check_for_detour_jump_keys(self):
        good = {'bout_ms': 5000, 'step_deg': 40, 'max_deg': 120, 'flip_deg': 500, 'walk_ms': 1000}

        def problems(**over):
            d = copy.deepcopy(VIRTUAL_CARD)
            d['perception'] = {'minimap_route': dict(copy.deepcopy(SPEC), detour=dict(good, **over))}
            return [p for p in validate_card(d) if 'perception.minimap_route.detour' in p]

        for ok in ({}, dict(jump_max=1), dict(jump_max=3, jump_cut_ms=1000), dict(jump_cut_ms=0), dict(jump_cut_ms=999.5),
                   dict(jump_cut_ms=10000)):
            with self.subTest(ok=ok):
                self.assertEqual(problems(**ok), [])
        for key, values in (('jump_max', (0, -1, True, 2.0, '3')),
                            ('jump_cut_ms', (-1, 10001, True, '1000', float('nan'), float('inf')))):
            for bad in values:
                with self.subTest(key=key, bad=bad):
                    got = problems(**{key: bad})
                    self.assertEqual(len(got), 1, got)
                    self.assertIn(f'detour.{key}', got[0])
        path = Path(__file__).resolve().parents[2] / 'games' / 'cyberpunk2077' / 'gamecard.json'
        data = flatten(json.loads(path.read_text(encoding='utf-8')))[0]
        detour = data['perception']['minimap_route']['detour']
        self.assertEqual((detour['jump_max'], detour['jump_cut_ms']), (3, 1000))
        self.assertEqual(validate_card(data), [])


STALL = {'top_band': 0.1, 'arrow_r_px': 20, 'lag_ms': 1000, 'still_max': 0.5, 'stall_ms': 4000}
SPEC_STALL = dict(SPEC, stall=STALL)
CW, CH = int(ROI[2] * W) - OX, int(ROI[3] * H) - OY   # ROI 크기(픽셀)


def textured():
    """ROI에 24칸 크기 무작위 밝기 블록을 깐 프레임(걸을 때 흐르는 미니맵 바닥 대신)."""
    img = blank()
    blocks = np.random.RandomState(1).randint(30, 200, (CH // 24 + 1, CW // 24 + 1)).astype(np.uint8)
    gray = cv2.resize(blocks, (CW, CH), interpolation=cv2.INTER_NEAREST)
    img[OY:OY + CH, OX:OX + CW] = gray[..., None]
    return img


def thumb_of(img, arrow=ARROW_XY, top=0.1, r=20):
    return route_thumb(img, ROI, arrow, top_band=top, bottom_band=PARAMS.bottom_band, arrow_r_px=r)


def brighten(img, x0, y0, x1, y1):
    """ROI 좌표 사각형을 밝게 만든 복사본."""
    out = img.copy()
    out[OY + y0:OY + y1, OX + x0:OX + x1] = 255
    return out


class RouteThumbTest(unittest.TestCase):
    def test_is_256_lowercase_hex_digits(self):
        t = thumb_of(textured())
        self.assertEqual(THUMB_N, 16)
        self.assertEqual(len(t), THUMB_N * THUMB_N)
        self.assertIsNotNone(re.fullmatch(r'[0-9a-f]{256}', t))
        self.assertNotEqual(set(t), {'0'})                                 # 블록 그림이 실제로 담긴다
        self.assertEqual(thumb_of(blank()), '0' * 256)

    def test_identical_frames_have_zero_diff(self):
        a, b = thumb_of(textured()), thumb_of(textured())
        self.assertEqual(a, b)
        self.assertEqual(thumb_diff(a, b), 0.0)

    def test_shifted_content_differs(self):
        img = textured()
        moved = img.copy()
        moved[OY:OY + CH, OX:OX + CW] = np.roll(img[OY:OY + CH, OX:OX + CW], 5, axis=1)
        a, b = thumb_of(img), thumb_of(moved)
        self.assertNotEqual(a, b)
        self.assertGreater(thumb_diff(a, b), 0.0)

    def test_change_in_the_open_area_differs(self):
        img = textured()
        self.assertNotEqual(thumb_of(img), thumb_of(brighten(img, 10, 40, 50, 80)))

    def test_change_inside_the_top_band_is_ignored(self):
        img = textured()
        self.assertEqual(thumb_of(img), thumb_of(brighten(img, 0, 0, CW, 13)))     # 위 10% = 16행, 흐림 한 칸 여유
        self.assertNotEqual(thumb_of(img), thumb_of(brighten(img, 0, 0, CW, 40)))
        self.assertNotEqual(thumb_of(img, top=0.0), thumb_of(brighten(img, 0, 0, CW, 13), top=0.0))

    def test_change_inside_the_bottom_band_is_ignored(self):
        img = textured()
        self.assertEqual(thumb_of(img), thumb_of(brighten(img, 0, CH - 25, CW, CH)))   # 아래 20% = 33행

    def test_change_inside_the_arrow_disk_is_ignored(self):
        img = textured()
        ax, ay = ARROW_XY
        self.assertEqual(thumb_of(img), thumb_of(brighten(img, ax - 12, ay - 12, ax + 12, ay + 12)))
        self.assertNotEqual(thumb_of(img), thumb_of(brighten(img, ax - 12, ay - 12, ax + 12, ay + 12), r=0))
        self.assertNotEqual(thumb_of(img), thumb_of(brighten(img, ax - 40, ay - 40, ax + 40, ay + 40)))

    def test_without_an_arrow_the_disk_is_at_the_roi_center(self):
        img = textured()
        cx, cy = CW // 2, CH // 2
        inner = brighten(img, cx - 12, cy - 12, cx + 12, cy + 12)
        self.assertEqual(thumb_of(img, arrow=None), thumb_of(inner, arrow=None))
        self.assertNotEqual(thumb_of(img), thumb_of(inner))

    def test_make_signals_adds_route_thumb_only_with_the_stall_key(self):
        img = textured()
        draw_arrow(img)
        draw_line(img, [(80, 88), (130, 38)])
        self.assertEqual(set(make_signals(SPEC)(img)), {'route_visible', 'route_bearing', 'route_arrow'})
        self.assertEqual(set(make_signals(dict(SPEC, stall=None))(img)), {'route_visible', 'route_bearing', 'route_arrow'})
        out = make_signals(SPEC_STALL)(img)
        self.assertEqual(set(out), {'route_visible', 'route_bearing', 'route_arrow', 'route_thumb'})
        self.assertTrue(out['route_visible'])
        self.assertIs(type(out['route_thumb']), str)
        self.assertEqual(len(out['route_thumb']), 256)
        self.assertEqual(out['route_thumb'], thumb_of(img, arrow=detect_route(img, ROI, params=PARAMS).arrow))
        self.assertEqual(set(make_signals(dict(SPEC_RING, stall=STALL))(img)),
                         {'route_visible', 'route_bearing', 'route_arrow', 'route_branches', 'route_thumb'})

    def test_make_signals_gives_route_thumb_when_the_route_is_hidden(self):
        no_route = textured()
        draw_arrow(no_route)
        out = make_signals(SPEC_STALL)(no_route)
        self.assertEqual((out['route_visible'], out['route_bearing']), (False, 0.0))
        self.assertEqual(len(out['route_thumb']), 256)
        self.assertEqual(out['route_thumb'], thumb_of(no_route, arrow=detect_route(no_route, ROI, params=PARAMS).arrow))
        no_arrow = textured()
        out = make_signals(SPEC_STALL)(no_arrow)
        self.assertFalse(out['route_visible'])
        self.assertEqual(out['route_thumb'], thumb_of(no_arrow, arrow=None))

    def test_card_check_for_stall(self):
        good = dict(STALL, still_max=0.5)

        def problems(**over):
            d = copy.deepcopy(VIRTUAL_CARD)
            stall = dict(good, **over)
            d['perception'] = {'minimap_route': dict(copy.deepcopy(SPEC), stall={k: v for k, v in stall.items()
                                                                                 if v is not None})}
            return [p for p in validate_card(d) if 'perception.minimap_route.stall' in p]

        self.assertEqual(problems(), [])
        self.assertEqual(problems(top_band=0, arrow_r_px=0, lag_ms=200, still_max=0, stall_ms=500), [])
        self.assertEqual(problems(top_band=0.99, arrow_r_px=100, lag_ms=5000, still_max=15, stall_ms=60000), [])
        for key in good:                                           # 키가 하나 없으면 오류 하나
            with self.subTest(missing=key):
                self.assertEqual(len(problems(**{key: None})), 1)
        for bad in (dict(top_band=1), dict(top_band=-0.1), dict(top_band=True), dict(top_band='0.1'),
                    dict(arrow_r_px=-1), dict(arrow_r_px=101), dict(arrow_r_px=2.5), dict(arrow_r_px=True),
                    dict(lag_ms=199), dict(lag_ms=5001), dict(lag_ms=1000.5), dict(lag_ms=True),
                    dict(still_max=-0.1), dict(still_max=15.1), dict(still_max=True), dict(still_max=float('nan')),
                    dict(stall_ms=499), dict(stall_ms=60001), dict(stall_ms=4000.5), dict(stall_ms=True)):
            with self.subTest(bad=bad):
                self.assertEqual(len(problems(**bad)), 1, bad)
        d = copy.deepcopy(VIRTUAL_CARD)
        d['perception'] = {'minimap_route': dict(copy.deepcopy(SPEC), stall=[1])}
        self.assertEqual(len([p for p in validate_card(d) if 'stall' in p]), 1)
        d['perception'] = {'minimap_route': dict(copy.deepcopy(SPEC), stall=None)}
        self.assertEqual([p for p in validate_card(d) if 'stall' in p], [])


_MISSING = object()                         # problems()의 인자에서 "이 키를 뺀다"는 표지
THREAT = {'hsv_lo': [5, 25, 110], 'hsv_hi': [25, 85, 210], 'area_px': [4, 80], 'min_dist_px': 6, 'top_band': 0.12,
          'hold_px': 45, 'front_deg': 90, 'hold_ms': 8000, 'face_deadzone_deg': 8, 'cooldown_ms': 45000}
SPEC_THREAT = dict(SPEC, threat=THREAT)
ICON_HSV = (15, 40, 140)                     # 실측 아이콘 픽셀: H 11~19, S 35~50, V 120~160
THREAT_KW = dict(hsv_lo=THREAT['hsv_lo'], hsv_hi=THREAT['hsv_hi'], area_px=THREAT['area_px'],
                 min_dist_px=THREAT['min_dist_px'], top_band=THREAT['top_band'], bottom_band=PARAMS.bottom_band)
ALERT = {'hsv_ranges': [[[0, 100, 90], [8, 255, 255]], [[172, 100, 90], [180, 255, 255]]],
         'area_px': [20, 90], 'max_side_px': 16}
WATCH = {'face_deg': 30, 'exit_px': 70, 'max_ms': 30000}
SPEC_ALERT = dict(SPEC, threat=dict(THREAT, alert=ALERT))
ALERT_KW = dict(hsv_ranges=ALERT['hsv_ranges'], area_px=ALERT['area_px'], max_side_px=ALERT['max_side_px'],
                min_dist_px=THREAT['min_dist_px'], top_band=THREAT['top_band'], bottom_band=PARAMS.bottom_band)
RED_LOW = (3, 150, 120)                      # 실측 경보 표시: H 0~6, S 108~187, V 100~156
RED_HIGH = (176, 150, 120)                   # H 176~179쪽


def draw_icon(img, cx, cy, w=5, h=5, hsv=ICON_HSV):
    """ROI 좌표 (cx, cy)가 중심인 w x h 사각 아이콘(w, h가 홀수면 중심이 정확히 cx, cy)."""
    x, y = _pt((cx - w // 2, cy - h // 2))
    img[y:y + h, x:x + w] = _rgb(hsv)


def threat(img, arrow=ARROW_XY, **over):
    return threat_icons(img, ROI, arrow, **dict(THREAT_KW, **over))


class ThreatIconsTest(unittest.TestCase):
    def test_nearest_icon_bearing_and_distance(self):
        img = blank()
        draw_arrow(img)
        draw_icon(img, 76 + 30, 100 - 40)                       # 앞 오른쪽: atan2(30, 40) = 36.87도, 거리 50
        draw_icon(img, 76 - 46, 100 - 60)                       # 더 먼 왼쪽 앞
        bearing, dist = threat(img)
        self.assertAlmostEqual(bearing, math.degrees(math.atan2(30, 40)), delta=0.5)
        self.assertAlmostEqual(dist, 50.0, delta=0.5)

    def test_bearing_sign_and_range(self):
        for (dx, dy), want in (((0, -30), 0.0), ((30, 0), 90.0), ((-30, 0), -90.0)):
            with self.subTest(dx=dx, dy=dy):
                img = blank()
                draw_icon(img, ARROW_XY[0] + dx, ARROW_XY[1] + dy)
                bearing, dist = threat(img)
                self.assertAlmostEqual(bearing, want, delta=0.5)
                self.assertAlmostEqual(dist, 30.0, delta=0.5)
        behind = blank()
        draw_icon(behind, ARROW_XY[0], ARROW_XY[1] + 30)
        self.assertAlmostEqual(abs(threat(behind)[0]), 180.0, delta=0.5)

    def test_returns_python_floats(self):
        img = blank()
        draw_icon(img, 106, 60)
        bearing, dist = threat(img)
        self.assertIs(type(bearing), float)
        self.assertIs(type(dist), float)

    def test_no_arrow_gives_none(self):
        img = blank()
        draw_icon(img, 106, 60)
        self.assertIsNone(threat(img, arrow=None))

    def test_no_icon_gives_none(self):
        img = blank()
        draw_arrow(img)
        self.assertIsNone(threat(img))

    def test_too_small_and_too_large_blobs_are_ignored(self):
        img = blank()
        draw_icon(img, 106, 60, w=2, h=1)                       # 넓이 2 < 4
        draw_icon(img, 46, 60, w=13, h=13)                      # 넓이 169 > 80
        self.assertIsNone(threat(img))
        draw_icon(img, 106, 40, w=4, h=1)                       # 넓이 4는 경계 안(양 끝 포함)
        self.assertIsNotNone(threat(img))
        only_edge_big = blank()
        draw_icon(only_edge_big, 106, 60, w=8, h=10)            # 넓이 80은 경계 안
        self.assertIsNotNone(threat(only_edge_big))

    def test_route_and_road_colours_are_ignored(self):
        img = blank()
        draw_icon(img, 106, 60, hsv=ROUTE_HSV)                  # 경로 선(주황·노랑): 채도 높음
        draw_icon(img, 46, 60, hsv=(95, 10, 100))               # 도로 선(회색 도는 청록): 색상·밝기 밖
        draw_icon(img, 46, 40, hsv=ARROW_HSV)                   # 화살표 초록
        draw_icon(img, 106, 40, hsv=(0, 200, 200))              # 경보가 켜진 붉은 원
        self.assertIsNone(threat(img))

    def test_hsv_range_ends_are_inclusive(self):
        img = blank()
        draw_icon(img, 106, 60)
        x, y = _pt((106, 60))
        actual = [int(v) for v in cv2.cvtColor(img[y:y + 1, x:x + 1], cv2.COLOR_RGB2HSV)[0, 0]]   # 그려진 실제 HSV
        self.assertIsNotNone(threat(img, hsv_lo=actual, hsv_hi=actual))                 # 양 끝 포함
        for ch in range(3):
            with self.subTest(channel=ch):
                lo, hi = list(actual), list(actual)
                lo[ch] += 1
                hi[ch] += 1
                self.assertIsNone(threat(img, hsv_lo=lo, hsv_hi=hi))
                lo, hi = list(actual), list(actual)
                lo[ch] -= 1
                hi[ch] -= 1
                self.assertIsNone(threat(img, hsv_lo=lo, hsv_hi=hi))
        for hsv in ((15, 40, 100), (15, 20, 140), (15, 100, 140), (15, 40, 230)):
            with self.subTest(out=hsv):
                other = blank()
                draw_icon(other, 106, 60, hsv=hsv)
                self.assertIsNone(threat(other))

    def test_top_and_bottom_bands_are_ignored(self):
        # ROI 높이 169: 위 12% = 20행, 아래 20% = 135행부터
        top, bottom = blank(), blank()
        draw_icon(top, 106, 8)
        draw_icon(bottom, 106, 150)
        self.assertIsNone(threat(top))
        self.assertIsNone(threat(bottom))
        self.assertIsNotNone(threat(top, top_band=0.0))
        self.assertIsNotNone(threat(bottom, bottom_band=0.0))
        inside = blank()
        draw_icon(inside, 106, 40)
        draw_icon(inside, 46, 125)
        self.assertIsNotNone(threat(inside))

    def test_icons_closer_than_min_dist_are_ignored(self):
        img = blank()
        draw_arrow(img)
        draw_icon(img, 76 + 16, 100)                            # 화살표 중심에서 16
        self.assertIsNotNone(threat(img, min_dist_px=6))
        self.assertIsNone(threat(img, min_dist_px=20))
        draw_icon(img, 76, 100 - 40)                            # 40 떨어진 아이콘은 남는다
        bearing, dist = threat(img, min_dist_px=20)
        self.assertAlmostEqual(bearing, 0.0, delta=0.5)
        self.assertAlmostEqual(dist, 40.0, delta=0.5)

    def test_make_signals_adds_the_keys_only_with_threat(self):
        img = blank()
        draw_arrow(img)
        draw_icon(img, 106, 60)
        base = {'route_visible', 'route_bearing', 'route_arrow'}
        self.assertEqual(set(make_signals(SPEC)(img)), base)
        self.assertEqual(set(make_signals(dict(SPEC, threat=None))(img)), base)
        out = make_signals(SPEC_THREAT)(img)
        self.assertEqual(set(out), base | {'threat_icon_bearing_deg', 'threat_icon_dist'})
        arrow = detect_route(img, ROI, params=PARAMS).arrow
        want = threat_icons(img, ROI, arrow, **THREAT_KW)
        self.assertEqual((out['threat_icon_bearing_deg'], out['threat_icon_dist']), want)
        self.assertIs(type(out['threat_icon_bearing_deg']), float)
        self.assertIs(type(out['threat_icon_dist']), float)
        self.assertEqual({k: v for k, v in out.items() if k in base}, make_signals(SPEC)(img))
        self.assertEqual(set(make_signals(dict(SPEC_RING, stall=STALL, threat=THREAT))(img)),
                         base | {'route_branches', 'route_thumb', 'threat_icon_bearing_deg', 'threat_icon_dist'})

    def test_make_signals_gives_none_without_arrow_or_icon(self):
        no_icon = blank()
        draw_arrow(no_icon)
        self.assertEqual(make_signals(SPEC_THREAT)(no_icon)['threat_icon_bearing_deg'], None)
        self.assertEqual(make_signals(SPEC_THREAT)(no_icon)['threat_icon_dist'], None)
        no_arrow = blank()
        draw_icon(no_arrow, 106, 60)
        out = make_signals(SPEC_THREAT)(no_arrow)
        self.assertIsNone(out['threat_icon_bearing_deg'])
        self.assertIsNone(out['threat_icon_dist'])
        self.assertFalse(out['route_arrow'])

    def test_card_check_for_threat(self):
        def problems(**over):
            d = copy.deepcopy(VIRTUAL_CARD)
            th = dict(copy.deepcopy(THREAT), **over)
            d['perception'] = {'minimap_route': dict(copy.deepcopy(SPEC), threat={k: v for k, v in th.items()
                                                                                  if v is not _MISSING})}
            return [p for p in validate_card(d) if 'perception.minimap_route.threat' in p]

        self.assertEqual(problems(), [])
        self.assertEqual(problems(hsv_lo=[0, 0, 0], hsv_hi=[180, 255, 255], area_px=[1, 1], min_dist_px=0, top_band=0,
                                  hold_px=0.5, front_deg=180, hold_ms=1, face_deadzone_deg=0, cooldown_ms=1), [])
        self.assertEqual(problems(hold_ms=8000, cooldown_ms=8000), [])        # cooldown_ms == hold_ms는 허용
        self.assertEqual(problems(top_band=1, front_deg=0.5, min_dist_px=2.5), [])
        for key in THREAT:                                         # 키가 하나 없으면 오류 하나
            with self.subTest(missing=key):
                self.assertEqual(len(problems(**{key: _MISSING})), 1)
        bad_cases = (
            dict(hsv_lo=[5, 25]), dict(hsv_lo=[181, 25, 110], hsv_hi=[182, 85, 210]), dict(hsv_hi=[25, 256, 210]),
            dict(hsv_lo=[5, -1, 110]), dict(hsv_lo=[5.5, 25, 110]), dict(hsv_lo=[5, True, 110]), dict(hsv_lo='x'),
            dict(hsv_lo=[26, 25, 110]), dict(hsv_lo=[5, 86, 110]), dict(hsv_lo=[5, 25, 211]),
            dict(area_px=[4]), dict(area_px=[0, 80]), dict(area_px=[-1, 80]), dict(area_px=[81, 80]),
            dict(area_px=[4.5, 80]), dict(area_px='4'),
            dict(min_dist_px=-1), dict(min_dist_px=True), dict(min_dist_px='6'), dict(min_dist_px=float('nan')),
            dict(top_band=-0.1), dict(top_band=1.1), dict(top_band='0.12'),
            dict(hold_px=0), dict(hold_px=-5), dict(hold_px=True),
            dict(front_deg=0), dict(front_deg=181), dict(front_deg=-90), dict(front_deg='90'),
            dict(hold_ms=0), dict(hold_ms=-1), dict(hold_ms=True),
            dict(face_deadzone_deg=-1), dict(face_deadzone_deg=True), dict(face_deadzone_deg='8'),
            dict(cooldown_ms=-1), dict(cooldown_ms=False), dict(cooldown_ms=float('inf')),
            dict(cooldown_ms=0), dict(hold_ms=8000, cooldown_ms=7999),         # hold_ms보다 작으면 같은 아이콘 앞에서 끝없이 멈춘다
        )
        for bad in bad_cases:
            with self.subTest(bad=bad):
                self.assertTrue(problems(**bad), bad)
        d = copy.deepcopy(VIRTUAL_CARD)
        d['perception'] = {'minimap_route': dict(copy.deepcopy(SPEC), threat=[1])}
        self.assertEqual(len([p for p in validate_card(d) if 'threat' in p]), 1)
        d['perception'] = {'minimap_route': dict(copy.deepcopy(SPEC), threat=None)}
        self.assertEqual([p for p in validate_card(d) if 'threat' in p], [])

    def test_real_cyberpunk_card_threat_is_valid_and_documented(self):
        path = Path(__file__).resolve().parents[2] / 'games' / 'cyberpunk2077' / 'gamecard.json'
        data = flatten(json.loads(path.read_text(encoding='utf-8')))[0]
        th = data['perception']['minimap_route']['threat']
        # 재생 보정값(R7, 39–46차): 넓이 하한 10(경로선 가장자리 4–6 px 제외), hold_px 35. 나머지는 THREAT와 같다
        # R7b(12-05 Head): alert(51차 실측 빨간 표시 · 긴 쪽 상한 16)·watch
        self.assertEqual({k: v for k, v in th.items() if k != 'note'},
                         dict(THREAT, area_px=[10, 80], hold_px=35, alert=ALERT, watch=WATCH))
        self.assertTrue(th['note'])
        self.assertIn('R7b', th['note'])
        self.assertIn('5x115', th['note'])
        self.assertEqual([p for p in validate_card(data) if 'threat' in p], [])
        # 카드 값으로 만든 신호 함수가 실제로 돈다
        spec = dict(SPEC, threat={k: v for k, v in th.items() if k != 'note'})
        self.assertIn('threat_icon_dist', make_signals(spec)(blank()))
        self.assertIn('threat_alert_dist', make_signals(spec)(blank()))
        img = blank()
        draw_arrow(img)
        draw_icon(img, 106, 60, w=7, h=7, hsv=RED_LOW)               # 실측 크기(넓이 49)의 빨간 표시, 중심이 정확히 (106, 60)
        draw_icon(img, 30, 40, w=5, h=115, hsv=RED_LOW)              # 전투 테두리 띠(5x115)는 거른다
        out = make_signals(spec)(img)
        ay = ARROW_XY[1] + 4 / 3                                     # 화살표 삼각형 무게중심은 그린 (cx, cy)보다 4/3 px 아래다
        self.assertAlmostEqual(out['threat_alert_dist'], math.hypot(30, ay - 60), delta=1.0)
        self.assertAlmostEqual(out['threat_alert_bearing_deg'], math.degrees(math.atan2(30, ay - 60)), delta=1.5)


def red(img, arrow=ARROW_XY, **over):
    return threat_alerts(img, ROI, arrow, **dict(ALERT_KW, **over))


class ThreatAlertTest(unittest.TestCase):
    def test_finds_a_red_blob_with_bearing_and_distance(self):
        img = blank()
        draw_arrow(img)
        draw_icon(img, 76 + 30, 100 - 40, w=5, h=5, hsv=RED_LOW)           # 넓이 25, 방위 36.87도, 거리 50
        bearing, dist = red(img)
        self.assertAlmostEqual(bearing, math.degrees(math.atan2(30, 40)), delta=0.5)
        self.assertAlmostEqual(dist, 50.0, delta=0.5)
        self.assertIs(type(bearing), float)
        self.assertIs(type(dist), float)

    def test_no_arrow_or_no_red_gives_none(self):
        img = blank()
        draw_icon(img, 106, 60, hsv=RED_LOW)
        self.assertIsNone(red(img, arrow=None))
        empty = blank()
        draw_arrow(empty)
        self.assertIsNone(red(empty))

    def test_rejects_a_long_thin_red_strip(self):
        img = blank()
        draw_arrow(img)
        draw_icon(img, 106, 70, w=5, h=17, hsv=RED_LOW)                    # 넓이 85는 안이지만 긴 쪽 17 > 16
        self.assertIsNone(red(img))
        draw_icon(img, 46, 70, w=1, h=20, hsv=RED_LOW)                     # 넓이 20, 긴 쪽 20
        self.assertIsNone(red(img))
        edge = blank()
        draw_arrow(edge)
        draw_icon(edge, 130, 60, w=5, h=115, hsv=RED_LOW)                  # 전투 테두리 5x115
        self.assertIsNone(red(edge))
        self.assertIsNone(red(edge, area_px=[1, 10000]))                   # 넓이 상한을 풀어도 긴 쪽 상한이 거른다
        ok = blank()
        draw_arrow(ok)
        draw_icon(ok, 106, 70, w=5, h=15, hsv=RED_LOW)                     # 긴 쪽 15 <= 16
        self.assertIsNotNone(red(ok))
        self.assertIsNotNone(red(ok, max_side_px=15))                      # 경계 안(양 끝 포함)
        self.assertIsNone(red(ok, max_side_px=14))

    def test_max_side_counts_the_wider_side_too(self):
        img = blank()
        draw_arrow(img)
        draw_icon(img, 100, 60, w=17, h=3, hsv=RED_LOW)                    # 넓이 51, 가로 17 > 16
        self.assertIsNone(red(img))

    def test_union_of_both_hue_ranges(self):
        low, high = blank(), blank()
        for img, hsv in ((low, RED_LOW), (high, RED_HIGH)):
            draw_arrow(img)
            draw_icon(img, 106, 60, hsv=hsv)
        self.assertIsNotNone(red(low))
        self.assertIsNotNone(red(high))
        self.assertIsNone(red(low, hsv_ranges=[[[172, 100, 90], [180, 255, 255]]]))    # 범위 하나만이면 반대쪽은 안 보인다
        self.assertIsNone(red(high, hsv_ranges=[[[0, 100, 90], [8, 255, 255]]]))
        both = blank()
        draw_arrow(both)
        draw_icon(both, 76, 100 - 30, hsv=RED_HIGH)                        # 가까운 것은 H 176쪽(거리 30)
        draw_icon(both, 76 + 50, 100, hsv=RED_LOW)                         # 먼 것은 H 3쪽(거리 50)
        bearing, dist = red(both)
        self.assertAlmostEqual(bearing, 0.0, delta=0.5)
        self.assertAlmostEqual(dist, 30.0, delta=0.5)
        gap = blank()
        draw_arrow(gap)
        draw_icon(gap, 106, 60, hsv=(90, 150, 120))                        # 두 범위 사이(청록)는 안 본다
        draw_icon(gap, 46, 60, hsv=(15, 40, 140))                          # 베이지 아이콘도 안 본다
        self.assertIsNone(red(gap))

    def test_area_cap_is_inclusive_on_both_ends(self):
        for w, h, found in ((4, 4, False), (4, 5, True), (9, 10, True), (10, 10, False), (3, 30, False)):
            with self.subTest(w=w, h=h):
                img = blank()
                draw_arrow(img)
                draw_icon(img, 106, 60, w=w, h=h, hsv=RED_LOW)
                self.assertEqual(red(img) is not None, found)

    def test_bands_and_min_dist_follow_the_threat_rules(self):
        top, bottom = blank(), blank()
        for img, y in ((top, 8), (bottom, 150)):
            draw_arrow(img)
            draw_icon(img, 106, y, hsv=RED_LOW)
        self.assertIsNone(red(top))
        self.assertIsNone(red(bottom))
        self.assertIsNotNone(red(top, top_band=0.0))
        self.assertIsNotNone(red(bottom, bottom_band=0.0))
        near = blank()
        draw_arrow(near)
        draw_icon(near, 76 + 16, 100, hsv=RED_LOW)
        self.assertIsNotNone(red(near, min_dist_px=6))
        self.assertIsNone(red(near, min_dist_px=20))

    def test_make_signals_adds_alert_keys_only_with_alert(self):
        img = blank()
        draw_arrow(img)
        draw_icon(img, 106, 60, hsv=RED_LOW)
        base = {'route_visible', 'route_bearing', 'route_arrow', 'threat_icon_bearing_deg', 'threat_icon_dist'}
        self.assertEqual(set(make_signals(SPEC_THREAT)(img)), base)             # alert가 없으면 키가 없다
        self.assertEqual(set(make_signals(dict(SPEC, threat=dict(THREAT, alert=None)))(img)), base)
        out = make_signals(SPEC_ALERT)(img)
        self.assertEqual(set(out), base | {'threat_alert_bearing_deg', 'threat_alert_dist'})
        arrow = detect_route(img, ROI, params=PARAMS).arrow
        want = threat_alerts(img, ROI, arrow, **ALERT_KW)
        self.assertEqual((out['threat_alert_bearing_deg'], out['threat_alert_dist']), want)
        self.assertEqual({k: v for k, v in out.items() if k in base}, make_signals(SPEC_THREAT)(img))   # 기존 키는 그대로
        self.assertIs(type(out['threat_alert_dist']), float)

    def test_make_signals_gives_none_without_red(self):
        no_red = blank()
        draw_arrow(no_red)
        draw_icon(no_red, 106, 60)                                              # 베이지 아이콘만
        out = make_signals(SPEC_ALERT)(no_red)
        self.assertIsNone(out['threat_alert_bearing_deg'])
        self.assertIsNone(out['threat_alert_dist'])
        self.assertIsNotNone(out['threat_icon_dist'])
        no_arrow = blank()
        draw_icon(no_arrow, 106, 60, hsv=RED_LOW)
        out = make_signals(SPEC_ALERT)(no_arrow)
        self.assertIsNone(out['threat_alert_bearing_deg'])
        self.assertIsNone(out['threat_alert_dist'])

    def test_card_check_for_alert_and_watch(self):
        def problems(**over):
            d = copy.deepcopy(VIRTUAL_CARD)
            d['controls'].update({'back': {'key': 's'}, 'left': {'key': 'a'}, 'right': {'key': 'd'}})   # watch가 걷는 w·a·s·d
            th = dict(copy.deepcopy(THREAT), **over)
            d['perception'] = {'minimap_route': dict(copy.deepcopy(SPEC), threat={k: v for k, v in th.items()
                                                                                  if v is not _MISSING})}
            return [p for p in validate_card(d) if 'perception.minimap_route.threat' in p]

        def alert(**over):
            return dict(copy.deepcopy(ALERT), **over)

        def watch(**over):
            return dict(copy.deepcopy(WATCH), **over)

        self.assertEqual(problems(alert=ALERT, watch=WATCH), [])
        self.assertEqual(problems(alert=ALERT), [])                              # 둘 다 선택
        self.assertEqual(problems(watch=WATCH), [])                              # alert 없이 watch만도 된다
        self.assertEqual(problems(alert=None, watch=None), [])
        self.assertEqual(problems(alert=alert(hsv_ranges=[[[0, 0, 0], [180, 255, 255]]], area_px=[1, 1], max_side_px=1)), [])
        self.assertEqual(problems(alert=alert(hsv_ranges=[[[5, 5, 5], [5, 5, 5]]])), [])        # lo == hi는 허용
        self.assertEqual(problems(watch=watch(face_deg=180, exit_px=0.5, max_ms=1000)), [])
        self.assertEqual(problems(watch=watch(face_deg=0.5, max_ms=1000.5)), [])
        for key in ALERT:                                                        # 키가 하나 없으면 오류 하나
            with self.subTest(alert_missing=key):
                self.assertEqual(len(problems(alert={k: v for k, v in ALERT.items() if k != key})), 1)
        for key in WATCH:
            with self.subTest(watch_missing=key):
                self.assertEqual(len(problems(watch={k: v for k, v in WATCH.items() if k != key})), 1)
        bad_alerts = (
            alert(hsv_ranges=[]), alert(hsv_ranges='x'), alert(hsv_ranges=[[0, 100, 90]]),
            alert(hsv_ranges=[[[0, 100, 90]]]), alert(hsv_ranges=[[[0, 100, 90], [8, 255]]]),
            alert(hsv_ranges=[[[0, 100, 90], [8, 255, 255], [9, 255, 255]]]),
            alert(hsv_ranges=[[[0, 100, 90], [181, 255, 255]]]), alert(hsv_ranges=[[[0, 100, 90], [8, 256, 255]]]),
            alert(hsv_ranges=[[[0, -1, 90], [8, 255, 255]]]), alert(hsv_ranges=[[[0.5, 100, 90], [8, 255, 255]]]),
            alert(hsv_ranges=[[[0, True, 90], [8, 255, 255]]]),
            alert(hsv_ranges=[[[9, 100, 90], [8, 255, 255]]]), alert(hsv_ranges=[[[0, 101, 90], [8, 100, 255]]]),
            alert(hsv_ranges=[[[0, 100, 91], [8, 255, 90]]]),
            alert(hsv_ranges=[[[0, 100, 90], [8, 255, 255]], [[173, 100, 90], [172, 255, 255]]]),   # 둘째 범위만 틀림
            alert(area_px=[20]), alert(area_px=[91, 90]), alert(area_px=[20.5, 90]), alert(area_px=[True, 90]),
            alert(area_px='20'), alert(area_px=[0, 90]), alert(area_px=[-1, 90]), alert(area_px=[0, 0]),
            alert(area_px=[20, 0]), alert(max_side_px=0), alert(max_side_px=-1), alert(max_side_px=1.5),
            alert(max_side_px=True), alert(max_side_px='16'),
        )
        for bad in bad_alerts:
            with self.subTest(bad_alert=bad):
                self.assertTrue(problems(alert=bad), bad)
        bad_watches = (
            watch(face_deg=0), watch(face_deg=181), watch(face_deg=-30), watch(face_deg=True), watch(face_deg='30'),
            watch(face_deg=float('nan')), watch(exit_px=0), watch(exit_px=-1), watch(exit_px=True),
            watch(exit_px='70'), watch(max_ms=999), watch(max_ms=True), watch(max_ms='30000'),
            watch(max_ms=float('inf')),
        )
        for bad in bad_watches:
            with self.subTest(bad_watch=bad):
                self.assertTrue(problems(watch=bad), bad)
        self.assertEqual(len(problems(alert=[1])), 1)
        self.assertEqual(len(problems(watch=[1])), 1)

    def test_card_check_for_scan(self):
        good = {'near_m': 15, 'marker_deg': 20, 'offsets_deg': [45, 90, 135], 'walk_ms': 2500, 'max_ms': 30000}
        detour = {'bout_ms': 5000, 'step_deg': 40, 'max_deg': 120, 'flip_deg': 500, 'walk_ms': 1000}

        def problems(with_detour=True, **over):
            d = copy.deepcopy(VIRTUAL_CARD)
            scan = {k: v for k, v in dict(good, **over).items() if v is not _MISSING}
            spec = dict(copy.deepcopy(SPEC), scan=scan)
            if with_detour:
                spec['detour'] = dict(detour)
            d['perception'] = {'minimap_route': spec}
            return [p for p in validate_card(d) if 'perception.minimap_route.scan' in p]

        self.assertEqual(problems(), [])
        self.assertEqual(problems(near_m=0.5, marker_deg=90, offsets_deg=[0.5], walk_ms=200, max_ms=1000), [])
        self.assertEqual(problems(marker_deg=0.5, offsets_deg=[179.5, 1], walk_ms=200.5, max_ms=1000.5), [])
        for key in good:                                           # 키가 하나 없으면 오류 하나
            with self.subTest(missing=key):
                self.assertEqual(len(problems(**{key: _MISSING})), 1)
        bad_values = (
            dict(near_m=0), dict(near_m=-1), dict(near_m=True), dict(near_m='15'), dict(near_m=float('nan')),
            dict(marker_deg=0), dict(marker_deg=91), dict(marker_deg=True), dict(marker_deg='20'),
            dict(offsets_deg=[]), dict(offsets_deg='45'), dict(offsets_deg=[0]), dict(offsets_deg=[180]),
            dict(offsets_deg=[45, 180]), dict(offsets_deg=[45, -45]), dict(offsets_deg=[True]), dict(offsets_deg=['45']),
            dict(offsets_deg=[float('inf')]), dict(offsets_deg=None),
            dict(walk_ms=199), dict(walk_ms=True), dict(walk_ms='2500'),
            dict(max_ms=999), dict(max_ms=True), dict(max_ms='30000'), dict(max_ms=float('inf')),
        )
        for bad in bad_values:
            with self.subTest(bad=bad):
                self.assertTrue(problems(**bad), bad)
        got = problems(with_detour=False)                          # detour 없이 scan만 있으면 오류
        self.assertEqual(len(got), 1, got)
        self.assertIn('detour', got[0])
        d = copy.deepcopy(VIRTUAL_CARD)
        d['perception'] = {'minimap_route': dict(copy.deepcopy(SPEC), detour=dict(detour), scan=[1])}
        self.assertEqual(len([p for p in validate_card(d) if 'minimap_route.scan' in p]), 1)

    def test_real_cyberpunk_card_scan_is_valid_and_documented(self):
        path = Path(__file__).resolve().parents[2] / 'games' / 'cyberpunk2077' / 'gamecard.json'
        data = flatten(json.loads(path.read_text(encoding='utf-8')))[0]
        sc = data['perception']['minimap_route']['scan']
        self.assertEqual({k: v for k, v in sc.items() if k != 'note'},
                         {'near_m': 15, 'marker_deg': 20, 'offsets_deg': [45, 90, 135], 'walk_ms': 2500, 'max_ms': 30000})
        self.assertIn('20261205-215246', sc['note'])
        self.assertEqual([p for p in validate_card(data) if 'minimap_route' in p], [])

    def test_card_check_watch_needs_the_wasd_controls(self):
        def problems(drop=(), **ctl):
            d = copy.deepcopy(VIRTUAL_CARD)
            d['controls'].update({'back': {'key': 's'}, 'left': {'key': 'a'}, 'right': {'key': 'd'}}, **ctl)
            for name in drop:
                d['controls'].pop(name, None)
            d['perception'] = {'minimap_route': dict(copy.deepcopy(SPEC), threat=dict(copy.deepcopy(THREAT), watch=WATCH))}
            return [p for p in validate_card(d) if 'perception.minimap_route.threat.watch' in p]

        self.assertEqual(problems(), [])
        for name in ('forward', 'back', 'left', 'right'):
            with self.subTest(missing=name):
                got = problems(drop=(name,))
                self.assertEqual(len(got), 1, got)
                self.assertIn(f'controls.{name}.key', got[0])
            with self.subTest(null=name):                                     # 그 게임에 없는 조작(null)도 같다
                self.assertEqual(len(problems(**{name: None})), 1)
            with self.subTest(no_key=name):
                self.assertEqual(len(problems(**{name: {}})), 1)
        self.assertEqual(len(problems(drop=('back', 'left'))), 2)
        d = copy.deepcopy(VIRTUAL_CARD)                                       # watch가 없으면 w·a·s·d가 없어도 된다
        d['perception'] = {'minimap_route': dict(copy.deepcopy(SPEC), threat=copy.deepcopy(THREAT))}
        self.assertEqual([p for p in validate_card(d) if 'threat' in p], [])


if __name__ == '__main__':
    unittest.main()
