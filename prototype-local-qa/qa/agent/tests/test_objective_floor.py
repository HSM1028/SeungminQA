"""perception.minimap_route.floor 단위 시험: 미니맵 목표 아이콘 위의 갈매기표로 목표 층을 읽는 objective_floor와 그 신호.
1280x720 검은 프레임에 아이콘·갈매기표·경로선을 그려 검증한다. 값은 12-06 사이버펑크 카드의 floor 절을 그대로 쓴다.
실제 프레임(저장 JPEG)으로 잰 정확도는 카드 floor.note에 있다(프레임은 저장소에 없다)."""
import copy
import json
import unittest
from pathlib import Path

import cv2
import numpy as np

from agent.perception import vocab
from agent.perception.minimap_route import objective_floor, make_signals
from agent.tests.test_gamecard import VIRTUAL_CARD
from agent.world.gamecard import validate_card

H, W = 720, 1280
ROI = (0.85, 0.035, 0.969, 0.27)
OX, OY = int(ROI[0] * W), int(ROI[1] * H)
CARD = json.loads((Path(__file__).resolve().parents[2] / 'games' / 'cyberpunk2077' / 'gamecard.json').read_text(encoding='utf-8'))
FLOOR = next(d for d in CARD['perception']['concepts']['route']['detectors'] if d['detector'] == 'minimap_route')['floor']
ARROW = {'hsv_lo': [70, 130, 150], 'hsv_hi': [82, 255, 255], 'area_px': [10, 200]}
SPEC = {'arrow': ARROW, 'route': {'hsv_lo': [10, 100, 150], 'hsv_hi': [30, 255, 255], 'min_extent_px': 14, 'min_area_px': 20},
        'bottom_band': 0.20, 'look_px': 22, 'seed_slack_px': 12.0, 'roi': list(ROI), 'floor': FLOOR}
YELLOW = (255, 200, 40)          # HSV 약 (23, 215, 255)
ICON_XY = (60, 70)               # ROI 좌표. 아이콘 위 y 65, 아래 y 75


def kwargs():
    f = {k: v for k, v in FLOOR.items() if k not in ('note', 'window', 'min_known')}
    f['bottom_band'] = 0.20
    return f


def blank():
    return np.zeros((H, W, 3), np.uint8)


def icon(img, cx=ICON_XY[0], cy=ICON_XY[1]):
    """채운 노란 원(지름 11)과 가운데 어두운 '!'."""
    cv2.circle(img, (OX + cx, OY + cy), 5, YELLOW, -1)
    cv2.line(img, (OX + cx, OY + cy - 2), (OX + cx, OY + cy + 1), (20, 10, 5), 1)


def chevron(img, cx, top, up=True):
    """높이 4 폭 7 쯤의 ^ (up) 또는 v. top은 ROI 좌표의 맨 윗행."""
    a, b = (top + 3, top) if up else (top, top + 3)
    cv2.polylines(img, [np.array([(OX + cx - 3, OY + a), (OX + cx, OY + b), (OX + cx + 3, OY + a)], np.int32)], False, YELLOW, 1)


def floor_of(img):
    return objective_floor(img, ROI, **kwargs())


class ObjectiveFloorTest(unittest.TestCase):
    def test_chevron_above_separate_is_up(self):
        img = blank()
        icon(img)
        chevron(img, ICON_XY[0], 59)              # 아이콘 윗끝 65 위로 빈 행 2개
        self.assertEqual(floor_of(img), 'up')

    def test_chevron_below_separate_is_down(self):
        img = blank()
        icon(img)
        chevron(img, ICON_XY[0], 78, up=False)    # 아이콘 아랫끝 75 아래로 빈 행 2개
        self.assertEqual(floor_of(img), 'down')

    def test_icon_alone_is_same(self):
        """채운 아이콘의 둥근 윗머리(1~2행)는 갈매기표가 아니다(034730 같은 층 프레임이 up으로 읽힌 원인이었다)."""
        img = blank()
        icon(img)
        self.assertEqual(floor_of(img), 'same')

    def test_chevron_touching_icon_is_up(self):
        img = blank()
        icon(img)
        cv2.rectangle(img, (OX + ICON_XY[0] - 2, OY + 59), (OX + ICON_XY[0] + 2, OY + 64), YELLOW, -1)   # 붙은 가는 6행
        self.assertEqual(floor_of(img), 'up')

    def test_nothing_is_unknown(self):
        self.assertEqual(floor_of(blank()), 'unknown')

    def test_route_line_from_above_is_not_chevron(self):
        """경로선이 아이콘 위에서 길게 이어지면 갈매기표가 아니다(far 행의 화소로 거른다)."""
        img = blank()
        icon(img)
        cv2.line(img, (OX + ICON_XY[0], OY + 36), (OX + ICON_XY[0], OY + 62), YELLOW, 2)
        self.assertNotEqual(floor_of(img), 'up')

    def test_route_line_attached_above_is_not_chevron(self):
        """경로선이 아이콘 위에 붙어 한 성분이 돼도(길면 몇 행, 비스듬하면 가운데에서 벗어난다) 갈매기표가 아니다(reviewer P1)."""
        for pts in (((60, 53), (60, 64)), ((46, 52), (58, 64)), ((60, 56), (60, 64))):
            img = blank()
            icon(img)
            cv2.line(img, (OX + pts[0][0], OY + pts[0][1]), (OX + pts[1][0], OY + pts[1][1]), YELLOW, 2)
            self.assertNotEqual(floor_of(img), 'up', pts)

    def test_horizontal_line_above_is_not_chevron(self):
        img = blank()
        icon(img)
        cv2.line(img, (OX + 40, OY + 61), (OX + 80, OY + 61), YELLOW, 1)
        self.assertNotEqual(floor_of(img), 'up')

    def test_ring_icon_with_and_without_chevron(self):
        """고리형 아이콘(속이 빈 원) 위 ^도 읽고, 갈매기표 없는 고리는 same이다. 점이 떨어진 점선 고리는 읽지 못한다(unknown)."""
        img = blank()
        cv2.circle(img, (OX + ICON_XY[0], OY + ICON_XY[1]), 5, YELLOW, 1)
        self.assertEqual(floor_of(img), 'same')
        chevron(img, ICON_XY[0], 59)
        self.assertEqual(floor_of(img), 'up')

    def test_chevron_far_from_icon_column_is_not_up(self):
        img = blank()
        icon(img)
        chevron(img, ICON_XY[0] + 20, 59)         # 아이콘과 x가 20 떨어진 작은 표시
        self.assertEqual(floor_of(img), 'same')

    def test_top_band_rows_are_ignored(self):
        """미니맵 맨 위 12%(시계·테두리) 행의 노란 표시는 아이콘으로 안 본다."""
        img = blank()
        icon(img, 60, 8)                          # ROI 높이 약 169의 12% = 20행 안
        self.assertEqual(floor_of(img), 'unknown')

    def test_rotation_does_not_matter(self):
        """아이콘이 화살표 어느 쪽에 있든 갈매기표는 화면 위다."""
        for cx, cy in ((30, 70), (110, 60), (60, 120)):
            img = blank()
            icon(img, cx, cy)
            chevron(img, cx, cy - 11)
            self.assertEqual(floor_of(img), 'up', (cx, cy))


class FloorSignalTest(unittest.TestCase):
    def frame(self, kind):
        img = blank()
        cv2.fillPoly(img, [np.array([(OX + 76, OY + 92), (OX + 70, OY + 106), (OX + 82, OY + 106)], np.int32)], (60, 255, 150))
        if kind in ('up', 'same', 'down'):
            icon(img)
        if kind == 'up':
            chevron(img, ICON_XY[0], 59)
        if kind == 'down':
            chevron(img, ICON_XY[0], 78, up=False)
        return img

    def test_signals_exist_only_with_floor(self):
        spec = copy.deepcopy(SPEC)
        self.assertIn('objective_floor', make_signals(spec)(self.frame('up')))
        del spec['floor']
        out = make_signals(spec)(self.frame('up'))
        self.assertNotIn('objective_floor', out)
        self.assertNotIn('objective_floor_raw', out)

    def test_vote_needs_min_known_and_strict_majority(self):
        sig = make_signals(copy.deepcopy(SPEC))
        outs = [sig(self.frame('up')) for _ in range(2)]
        self.assertEqual([o['objective_floor_raw'] for o in outs], ['up', 'up'])
        self.assertEqual(outs[-1]['objective_floor'], 'unknown')       # min_known 3 미만
        self.assertEqual(sig(self.frame('up'))['objective_floor'], 'up')
        for _ in range(3):
            sig(self.frame('same'))
        self.assertEqual(sig(self.frame('same'))['objective_floor'], 'same')   # up 3 : same 4
        # unknown(아이콘 안 보임)은 표에 안 들어가고 기록 자리만 민다
        for _ in range(9):
            out = sig(self.frame('none'))
        self.assertEqual((out['objective_floor_raw'], out['objective_floor']), ('unknown', 'unknown'))

    def test_tie_is_unknown(self):
        spec = copy.deepcopy(SPEC)
        spec['floor']['window'], spec['floor']['min_known'] = 4, 2
        sig = make_signals(spec)
        for kind in ('up', 'same', 'up', 'same'):
            out = sig(self.frame(kind))
        self.assertEqual(out['objective_floor'], 'unknown')

    def test_vocab_names(self):
        for name in ('objective_floor', 'objective_floor_raw'):
            self.assertIn(name, vocab.SIGNALS)
            self.assertEqual(vocab.SIGNALS[name].concept, 'route')


class FloorCardTest(unittest.TestCase):
    def test_cyberpunk_card_valid(self):
        self.assertEqual(validate_card(CARD), [])

    def check(self, **change):
        card = copy.deepcopy(VIRTUAL_CARD)
        spec = {'arrow': ARROW, 'route': SPEC['route'], 'bottom_band': 0.2, 'look_px': 22, 'seed_slack_px': 12.0,
                'roi': list(ROI), 'floor': {**copy.deepcopy(FLOOR), **change}}
        card.setdefault('perception', {})['minimap_route'] = spec
        return validate_card(card)

    def test_valid_floor_passes(self):
        self.assertEqual(self.check(), [])

    def test_tick_rows_order_is_free(self):
        self.assertEqual(self.check(tick_rows=[3, 2]), [])

    def test_bad_floor_is_reported(self):
        for change in ({'hsv_lo': [10, 90]}, {'icon_px': [16, 7, 7, 22]}, {'tick_mass': [40, 5]}, {'window': 0},
                       {'min_known': 20}, {'tick_rows': [1, 0]}, {'tick_mass': [0, 40]}, {'hsv_hi': [180, 255, 255]}, {'dx_px': -1}, {'top_band': 1.0}, {'narrow_w': 'x'}):
            errs = self.check(**change)
            self.assertTrue(any('floor' in e for e in errs), (change, errs))


if __name__ == '__main__':
    unittest.main()
