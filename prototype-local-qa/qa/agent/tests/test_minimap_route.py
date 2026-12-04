"""perception.minimap_route 단위 시험. 1280x720 검은 프레임에 화살표와 경로를 그려 방향을 검증한다."""
import copy
import dataclasses
import math
import unittest

import cv2
import numpy as np

from agent.perception.minimap_route import RouteParams, detect_route, make_signals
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


if __name__ == '__main__':
    unittest.main()
