"""perception.minimap_route 단위 시험. 1280x720 검은 프레임에 화살표와 경로를 그려 방향을 검증한다."""
import unittest

import cv2
import numpy as np

from agent.perception.minimap_route import LOOK, detect_route

H, W = 720, 1280
ROI = (0.85, 0.035, 0.969, 0.27)
OX, OY = int(ROI[0] * W), int(ROI[1] * H)   # ROI 왼쪽 위의 프레임 좌표
ARROW_XY = (76, 100)                         # ROI 좌표
ARROW_HSV = (76, 200, 230)
ROUTE_HSV = (20, 180, 240)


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
        obs = detect_route(img, ROI)
        self.assertTrue(obs.visible)
        # 화살표 중심(76, 101.3)에서 선을 따라 LOOK칸 앞인 (102, 66) 쪽을 본다: atan2(26, 35.3) ≈ 36°.
        # 선이 45°로 뻗어도 화살표 중심이 선 시작보다 아래·왼쪽에 있어 각도가 조금 작다.
        self.assertAlmostEqual(obs.angle_deg, 36, delta=8)
        self.assertAlmostEqual(obs.arrow[0], ARROW_XY[0], delta=2)

    def test_straight_up_then_left(self):
        img = blank()
        draw_arrow(img)
        draw_line(img, [(76, 88), (76, 60), (20, 60)])
        obs = detect_route(img, ROI)
        self.assertTrue(obs.visible)
        self.assertAlmostEqual(obs.angle_deg, 0, delta=10)

    def test_quest_box_beside_arrow_loses_to_long_route(self):
        # 화살표 옆에 작은 노란 네모(퀘스트 구역)가 붙어 있고, 진짜 경로는 화살표에 가려 끊긴 채 아래로 길게 간다
        img = blank()
        draw_line(img, [(68, 96), (48, 96), (48, 76), (68, 76), (68, 96)])
        draw_line(img, [(78, 114), (118, 134)])
        draw_arrow(img)
        obs = detect_route(img, ROI)
        self.assertTrue(obs.visible)
        self.assertGreater(abs(obs.angle_deg), 90)              # 오른쪽 뒤(네모는 왼쪽 앞)

    def test_route_behind(self):
        img = blank()
        draw_arrow(img)
        draw_line(img, [(76, 112), (76, 130)])
        obs = detect_route(img, ROI)
        self.assertTrue(obs.visible)
        self.assertGreater(abs(obs.angle_deg), 90)              # 오른쪽 뒤(네모는 왼쪽 앞)

    def test_no_route(self):
        img = blank()
        draw_arrow(img)
        obs = detect_route(img, ROI)
        self.assertIsNotNone(obs.arrow)
        self.assertFalse(obs.visible)

    def test_no_arrow(self):
        img = blank()
        draw_line(img, [(80, 88), (130, 38)])
        obs = detect_route(img, ROI)
        self.assertIsNone(obs.arrow)
        self.assertFalse(obs.visible)

    def test_far_route_aims_nearest_point(self):
        img = blank()
        draw_arrow(img)
        draw_line(img, [(110, 40), (140, 40)])
        obs = detect_route(img, ROI)
        self.assertTrue(obs.visible)
        self.assertGreater(obs.dist_px, LOOK)
        ax, ay = obs.arrow
        expected = float(np.degrees(np.arctan2(110 - ax, -(40 - ay))))   # 가장 가까운 끝점(약 29도)
        self.assertAlmostEqual(obs.angle_deg, expected, delta=5)
        self.assertLess(obs.angle_deg, 35)   # 먼 끝(약 46도)을 겨누면 안 된다

    def test_small_icon_is_not_route(self):
        img = blank()
        draw_arrow(img)
        x, y = _pt((100, 50))
        img[y:y + 5, x:x + 5] = _rgb(ROUTE_HSV)
        obs = detect_route(img, ROI)
        self.assertIsNotNone(obs.arrow)
        self.assertFalse(obs.visible)

    def test_bottom_band_is_ignored(self):
        # 아래 20% 띠(ROI 행 135 이상)의 초록·주황은 무시한다.
        img = blank()
        draw_arrow(img, cx=60, cy=100)
        draw_arrow(img, cx=76, cy=150)                      # 가로 가운데에 더 가깝지만 띠 안
        draw_line(img, [(30, 150), (120, 150)])
        obs = detect_route(img, ROI)
        self.assertAlmostEqual(obs.arrow[0], 60, delta=2)
        self.assertFalse(obs.visible)

        only_band = blank()
        draw_arrow(only_band, cx=76, cy=150)
        self.assertIsNone(detect_route(only_band, ROI).arrow)


if __name__ == '__main__':
    unittest.main()
