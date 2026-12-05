"""perception.stance 시험: 오른쪽 아래 빨간 자세 아이콘의 높이로 서기·웅크림을 읽고(read_stance), 같은 읽기가 이어지면 확정한다
(StanceStabilizer). 아이콘은 합성이다(37차 실측: 선 사람 12x42, 웅크린 사람 14x22, 전투·사망 아이콘 31x12, 1280x720).
시험: python -m unittest agent.tests.test_stance"""
import unittest

import numpy as np

from agent.perception.stance import StanceStabilizer, make_signals, read_stance

SPEC = {'rect': [0.944, 0.915, 0.968, 0.995], 'stand_h': [36, 48], 'crouch_h': [18, 28],
        'ref_width': 1280, 'red_min': 140, 'max_w': 20, 'confirm': 2, 'stale_reads': 10}


def frame(w=0, h=0, color=(230, 40, 40), size=(1280, 720)):
    """size 프레임 오른쪽 아래 아이콘 자리(1280 기준 x 1215, 아래 끝 y 712)에 w x h 빨간 사각형(1280 기준 px)."""
    W, H = size
    img = np.full((H, W, 3), 35, np.uint8)
    s = W / 1280
    x0, y1 = int(1215 * s), int(712 * s)
    if w and h:
        img[y1 - int(h * s):y1, x0:x0 + int(w * s)] = color
    return img


class ReadStanceTest(unittest.TestCase):
    def test_tall_icon_is_stand_short_icon_is_crouch(self):
        self.assertEqual(read_stance(frame(12, 42), SPEC), 'stand')
        self.assertEqual(read_stance(frame(14, 22), SPEC), 'crouch')
        self.assertEqual(read_stance(frame(12, 42, size=(2560, 1440)), SPEC), 'stand')     # 폭에 비례
        self.assertEqual(read_stance(frame(14, 22, size=(1920, 1080)), SPEC), 'crouch')

    def test_combat_icon_empty_dim_or_off_range_is_none(self):
        for name, img in (('combat/death icon', frame(31, 12)), ('nothing', frame()), ('dim red', frame(12, 42, (120, 20, 20))),
                          ('white', frame(12, 42, (240, 240, 240))), ('orange', frame(12, 42, (240, 200, 40))),
                          ('between', frame(12, 32)), ('too short', frame(12, 10))):
            with self.subTest(name):
                self.assertIsNone(read_stance(img, SPEC))

    def test_largest_component_wins_over_specks(self):
        img = frame(14, 22)
        img[662:664, 1230:1232] = (230, 40, 40)          # 떨어진 작은 빨간 점
        self.assertEqual(read_stance(img, SPEC), 'crouch')


class StabilizerTest(unittest.TestCase):
    def test_confirms_after_repeats_and_holds_through_short_misses(self):
        s = StanceStabilizer(confirm=2, stale_reads=10)
        self.assertIsNone(s.feed('stand'))
        self.assertEqual(s.feed('stand'), 'stand')
        self.assertEqual(s.feed('crouch'), 'stand')       # 한 번은 확정을 바꾸지 않는다(점프 깜빡임)
        self.assertEqual(s.feed(None), 'stand')
        self.assertEqual(s.feed('crouch'), 'stand')
        self.assertEqual(s.feed('crouch'), 'crouch')

    def test_clears_after_stale_reads_misses(self):
        s = StanceStabilizer(confirm=2, stale_reads=3)
        s.feed('crouch')
        s.feed('crouch')
        self.assertEqual(s.feed(None), 'crouch')
        self.assertEqual(s.feed(None), 'crouch')
        self.assertIsNone(s.feed(None))

    def test_flickering_icon_keeps_the_confirmed_stance(self):
        s = StanceStabilizer(confirm=2, stale_reads=3)
        s.feed('crouch')
        s.feed('crouch')
        for _ in range(10):                               # 붉은 불빛에 반쯤 가린 아이콘(리뷰 P3)
            self.assertEqual(s.feed(None), 'crouch')
            self.assertEqual(s.feed('crouch'), 'crouch')

    def test_make_signals_reports_read_and_confirmed(self):
        sig = make_signals(SPEC)
        self.assertEqual(sig(frame(12, 42)), {'stance_read': 'stand', 'stance': None})
        self.assertEqual(sig(frame(12, 42)), {'stance_read': 'stand', 'stance': 'stand'})
        self.assertEqual(sig(frame(31, 12)), {'stance_read': None, 'stance': 'stand'})


if __name__ == '__main__':
    unittest.main()
