"""eval.landmark_eval 시험. 손으로 만든 작은 header와 합성 세션을 쓴다(진짜 녹화에 의존하지 않는다).

정답 시야·pitch·BFS 시험은 freespace나 world.landmarks 없이 돈다. 단서·재생 시험은 둘에 기댄다(가짜로 대신하지 않는다)."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from agent.eval import landmark_eval
from agent.eval.arena_geom import ArenaGeometry

FREQ = 10_000_000
NS = 1_000_000_000
MS = 1_000_000
T0 = 5 * NS
CAM = {'hfov_deg': 107.5, 'vfov_deg': 75, 'eye_m': 1.6}
CARD_PATH = Path(__file__).resolve().parents[2] / 'games' / 'arena' / 'gamecard.json'


def room(i, cell, module='room'):
    return {'id': i, 'module': module, 'cell': list(cell), 'rot': 0, 'style': 0,
            'center': [cell[0] * 12, 0, cell[1] * 12], 'size': [12, 12]}


def door(i, a, b, pos, has_door=False):
    return {'id': i, 'a': a, 'b': b, 'pos': pos, 'door': has_door, 'bug': None}


def make_header(rooms, doors, exit_=None, terminal=None):
    h = {'type': 'header', 'version': 1, 'seed': 1, 'bugs': [], 'map_hash': 'h', 'rooms': rooms, 'doors': doors,
         'optimal_length': 1.0, 'qpc_freq': FREQ, 'clock': 'qpc_raw', 'start': 0}
    if exit_ is not None:
        h['exit'] = {'room': exit_[0], 'pos': exit_[1]}
    if terminal is not None:
        h['terminal'] = {'room': terminal[0], 'pos': terminal[1]}
    return h


# 방 0(칸 0,0)과 방 1(칸 1,0)이 x = 6의 문간 하나로 이어진다. 출구는 방 1 중심(12, 0), 단말기는 방 1의 남쪽 벽 앞(12, -5.4).
ROOMS2 = [room(0, (0, 0)), room(1, (1, 0))]
OPEN = make_header(ROOMS2, [door(0, 0, 1, [6, 0, 0])], (1, [12, 0, 0]), (1, [12, 0, -5.4]))
CLOSED = make_header(ROOMS2, [door(0, 0, 1, [6, 0, 0], True)], (1, [12, 0, 0]), (1, [12, 0, -5.4]))


def truth_of(header, x, z, yaw, pitch=0.0, t_ns=0, kind='exit', open_ns=None):
    return landmark_eval.target_truth(ArenaGeometry(header, open_ns), header, kind, x, z, yaw, pitch, t_ns, CAM)


class TargetTruthTest(unittest.TestCase):
    def test_같은_방에서_판을_향하면_표본점이_모두_보인다(self):
        t = truth_of(OPEN, 7.0, 0.0, 90.0)
        self.assertEqual((t['visible'], t['n']), (25, 25))
        self.assertAlmostEqual(t['dist'], 5.0)
        self.assertAlmostEqual(t['bearing'], 0.0, places=6)
        self.assertTrue(t['in_view'])

    def test_방위는_yaw_기준_오른쪽이_양수다(self):
        self.assertAlmostEqual(truth_of(OPEN, 7.0, 0.0, 60.0)['bearing'], 30.0, places=6)
        self.assertAlmostEqual(truth_of(OPEN, 7.0, 0.0, 120.0)['bearing'], -30.0, places=6)

    def test_등지면_보이지_않는다(self):
        t = truth_of(OPEN, 7.0, 0.0, 270.0)
        self.assertEqual(t['visible'], 0)
        self.assertFalse(t['in_view'])

    def test_벽_너머는_보이지_않는다(self):
        # (0, 4.5)에서 출구로 가는 광선은 문간(z +-1.2) 밖의 벽 면에 맞는다. 같은 문간을 정면으로 보는 (0, 0)은 보인다
        self.assertEqual(truth_of(OPEN, 0.0, 4.5, 104.0)['visible'], 0)
        self.assertEqual(truth_of(OPEN, 0.0, 0.0, 90.0)['visible'], 25)

    def test_닫힌_문_너머는_안_보이고_열린_뒤에는_보인다(self):
        self.assertEqual(truth_of(CLOSED, 0.0, 0.0, 90.0, t_ns=999, open_ns={0: 1000})['visible'], 0)
        self.assertEqual(truth_of(CLOSED, 0.0, 0.0, 90.0, t_ns=1000, open_ns={0: 1000})['visible'], 25)

    def test_pitch가_0이고_판이_가까우면_세로_시야_밖이다(self):
        near = truth_of(OPEN, 11.0, 0.0, 90.0, pitch=0.0)           # 눈높이 1.6 m, 판까지 0.2~1.8 m: 내려다보는 각이 37.5도 초과
        self.assertEqual(near['visible'], 0)
        self.assertFalse(near['in_view'])
        down = truth_of(OPEN, 11.0, 0.0, 90.0, pitch=45.0)
        self.assertGreaterEqual(down['visible'], 15)
        self.assertTrue(down['in_view'])

    def test_판의_표본점은_판_끝과_모서리까지_덮는다(self):
        pts, mid = landmark_eval.target_samples(OPEN, 'exit')
        self.assertEqual(len(pts), 25)
        self.assertEqual((pts[:, 0].min(), pts[:, 0].max(), pts[:, 2].min(), pts[:, 2].max()), (11.0, 13.0, -1.0, 1.0))
        self.assertEqual(sorted(set(pts[:, 0].round(6))), [11.0, 11.5, 12.0, 12.5, 13.0])
        self.assertEqual(tuple(pts[mid]), (12.0, 0.0, 0.0))
        dense, dmid = landmark_eval.target_samples(OPEN, 'exit', dense=True)
        self.assertEqual(len(dense), 441)
        self.assertEqual((dense[:, 0].min(), dense[:, 0].max(), dense[:, 2].min(), dense[:, 2].max()), (11.0, 13.0, -1.0, 1.0))
        self.assertEqual(tuple(dense[dmid]), (12.0, 0.0, 0.0))
        self.assertTrue(all(np.isclose(dense, p).all(axis=1).any() for p in pts))      # 성긴 격자는 촘촘한 격자의 부분집합

    def test_판_가장자리만_화면에_걸리면_성긴_격자에도_표본점이_잡힌다(self):
        # 카메라 (9.9, 0)에서 수직으로 내려다본다(pitch 90, yaw 90 = +x). 눈높이 1.6 m라 바닥의 화면 범위는
        # 앞뒤 +-tan(37.5도)*1.6 = +-1.2277 m(x 8.67~11.13), 좌우 +-tan(53.75도)*1.6 = +-2.18 m. 판은 x 11~13이므로
        # x = 11.0 열(성긴 5점)과 11.0, 11.1 두 열(촘촘한 42점)만 걸린다. 예전 칸 중심 격자(x 11.2부터)로는 0점이었다.
        t = truth_of(OPEN, 9.9, 0.0, 90.0, pitch=90.0)
        self.assertEqual((t['visible'], t['dense_visible'], t['n'], t['dense_n']), (5, 42, 25, 441))

    def test_촘촘한_격자로도_안_보이면_확실히_안_보임이다(self):
        # 같은 자세에서 카메라를 0.2 m 뒤로: 범위가 x 10.93까지라 판(x 11~)이 하나도 안 걸린다
        t = truth_of(OPEN, 9.7, 0.0, 90.0, pitch=90.0)
        self.assertEqual((t['visible'], t['dense_visible']), (0, 0))

    def test_성긴_격자는_모자라도_촘촘한_격자에는_보이는_애매한_경우(self):
        # yaw 0(+z), 카메라 (8.97, -2.08), 수직 내려다봄: x는 판 x 11.0, 11.1 열만(8.97 + 2.18 = 11.15), z는 판 z -1.0, -0.9
        # 줄만(-2.08 + 1.2277 = -0.85) 걸린다. 성긴 격자(x 11.0 열 x z -1.0 줄) 1점, 촘촘한 격자 2 x 2 = 4점.
        t = truth_of(OPEN, 8.97, -2.08, 0.0, pitch=90.0)
        self.assertEqual((t['visible'], t['dense_visible']), (1, 4))

    def test_단말기_화면은_표본점_15개다(self):
        t = truth_of(OPEN, 12.0, 0.0, 180.0, kind='terminal')
        self.assertEqual((t['visible'], t['n']), (15, 15))
        self.assertEqual((t['dense_visible'], t['dense_n']), (91, 91))
        self.assertAlmostEqual(t['dist'], 5.09)                       # 단말기 (12, -5.4)에서 방 안쪽으로 0.31 m 나온 화면
        self.assertEqual(truth_of(OPEN, 12.0, 0.0, 0.0, kind='terminal')['visible'], 0)

    def test_단말기_화면은_단말기가_붙은_벽과_나란하고_방_안쪽에_있다(self):
        # 방 1 중심 (12, 0), 벽 안쪽 면 +-5.7. 단말기 위치는 벽 쪽으로 5.4(= 5.7 - 0.6/2)
        cases = {'남쪽(-z)': ([12.0, 0.0, -5.4], (12.0, -5.09), 'z'), '북쪽(+z)': ([12.0, 0.0, 5.4], (12.0, 5.09), 'z'),
                 '동쪽(+x)': ([17.4, 0.0, 0.0], (17.09, 0.0), 'x'), '서쪽(-x)': ([6.6, 0.0, 0.0], (6.91, 0.0), 'x')}
        for name, (pos, center, const_axis) in cases.items():
            with self.subTest(name):
                header = make_header(ROOMS2, [door(0, 0, 1, [6, 0, 0])], (1, [12, 0, 0]), (1, pos))
                frame = landmark_eval.terminal_screen_frame(header)
                self.assertEqual(frame['orientation'], 'wall')
                self.assertAlmostEqual(frame['center'][0], center[0])
                self.assertAlmostEqual(frame['center'][1], center[1])
                pts, mid = landmark_eval.target_samples(header, 'terminal')
                self.assertEqual(len(pts), 15)
                # 화면은 벽과 나란하다: 벽에 수직인 좌표는 모두 같고, 벽을 따르는 좌표는 가로 0.9 m에 걸친다
                const, along = (0, 2) if const_axis == 'x' else (2, 0)
                self.assertTrue(np.allclose(pts[:, const], center[0 if const_axis == 'x' else 1]))
                self.assertAlmostEqual(pts[:, along].max() - pts[:, along].min(), 0.9)
                self.assertAlmostEqual(pts[:, 1].min(), 0.75)
                self.assertAlmostEqual(pts[:, 1].max(), 1.25)
                self.assertAlmostEqual(pts[mid][1], 1.0)

    def test_동쪽_벽_단말기_화면은_벽을_따라_옆에서_보면_정면에_놓인다(self):
        # 동쪽 벽의 화면은 x = 17.09 평면에서 z로 퍼진다. 같은 평면의 (17.09, 3)에서 -z(yaw 180)를 보면 화면 중심은
        # 정확히 정면(방위 0, 거리 3.0)이다. 화면이 x축과 나란하다고 본 근사(중심 x 17.4)였다면 방위가 0이 아니다.
        header = make_header(ROOMS2, [door(0, 0, 1, [6, 0, 0])], (1, [12, 0, 0]), (1, [17.4, 0, 0]))
        t = landmark_eval.target_truth(ArenaGeometry(header), header, 'terminal', 17.09, 3.0, 180.0, 0.0, 0, CAM)
        self.assertEqual((t['visible'], t['dense_visible']), (15, 91))
        self.assertAlmostEqual(t['dist'], 3.0)
        self.assertAlmostEqual(t['bearing'], 0.0, places=6)

    def test_방_정보가_없으면_화면은_x축과_나란하다고_본다(self):
        header = make_header(ROOMS2, [door(0, 0, 1, [6, 0, 0])], (1, [12, 0, 0]), (9, [12, 0, -5.4]))   # 방 9가 없다
        frame = landmark_eval.terminal_screen_frame(header)
        self.assertEqual((frame['orientation'], frame['center'], frame['tangent']),
                         ('assumed_x_axis', (12.0, -5.4), (1.0, 0.0)))
        pts, _ = landmark_eval.target_samples(header, 'terminal')
        self.assertTrue(np.allclose(pts[:, 2], -5.4))
        self.assertAlmostEqual(pts[:, 0].max() - pts[:, 0].min(), 0.9)

    def test_벽에_붙지_않은_단말기는_게임처럼_side_0으로_본다(self):
        # TerminalSide < 0이면 위치가 중심 + (3.5, 3.5)이고 MapBuilder가 side 0(Dir = +z)으로 돌린다 -> 화면은 z - 0.31
        header = make_header(ROOMS2, [door(0, 0, 1, [6, 0, 0])], (1, [12, 0, 0]), (1, [15.5, 0, 3.5]))
        frame = landmark_eval.terminal_screen_frame(header)
        self.assertEqual(frame['orientation'], 'no_wall_side0')
        self.assertAlmostEqual(frame['center'][0], 15.5)
        self.assertAlmostEqual(frame['center'][1], 3.19)
        self.assertEqual(frame['tangent'], (1.0, 0.0))

    def test_header에_없는_표지는_None이다(self):
        header = make_header(ROOMS2, [door(0, 0, 1, [6, 0, 0])], (1, [12, 0, 0]))
        self.assertIsNone(truth_of(header, 7.0, 0.0, 90.0, kind='terminal'))
        with self.assertRaises(ValueError):
            truth_of(header, 7.0, 0.0, 90.0, kind='door')


def intent(t, **data):
    return {'t_ns': t, 'kind': 'intent', 'data': {'kind': 'move', 'dx': 0, 'dy': 0, 'tag': 'look', **data}}


class PitchAndLookTest(unittest.TestCase):
    def test_pitch_track은_dy를_누적한다(self):
        events = [intent(1, dy=250), intent(2, dy=-150), intent(3, dy=-100)]
        track = landmark_eval.pitch_track(events, 10)
        self.assertEqual(track, [(1, 25.0), (2, 10.0), (3, 0.0)])

    def test_가로_이동과_dy_0과_다른_사건은_pitch에_넣지_않는다(self):
        events = [intent(1, dx=900), intent(2, dy=0), {'t_ns': 3, 'kind': 'pose_est', 'data': {'dy': 99}},
                  {'t_ns': 4, 'kind': 'intent', 'data': {'kind': 'tap', 'dy': 99}}, intent(5, dy=100)]
        self.assertEqual(landmark_eval.pitch_track(events, 10), [(5, 10.0)])

    def test_pitch_at은_그_시각_이전의_마지막_값이다(self):
        track = [(10, 25.0), (20, 10.0), (30, 0.0)]
        self.assertEqual([landmark_eval.pitch_at(track, t) for t in (5, 10, 15, 20, 29, 30, 99)],
                         [0.0, 25.0, 25.0, 10.0, 10.0, 0.0, 0.0])
        self.assertEqual(landmark_eval.pitch_at([], 5), 0.0)

    def test_pitch는_80도로_제한된다(self):
        # 게임이 pitch를 -80~80도로 자른다(PlayerController.cs:76). 1도당 10단위: 700 -> 70도, +300 -> 100도가 아니라 80도
        events = [intent(1, dy=700), intent(2, dy=300), intent(3, dy=-100), intent(4, dy=-2000), intent(5, dy=100)]
        self.assertEqual(landmark_eval.pitch_track(events, 10), [(1, 70.0), (2, 80.0), (3, 70.0), (4, -80.0), (5, -70.0)])

    def test_look_times는_모든_move_의도의_시각을_시각순으로_낸다(self):
        # runtime/monitors.py 84~85행: kind='move'면 dx=dy=0이어도 last_look_ns를 갱신한다
        events = [intent(30, dx=900), intent(10, dx=-5), intent(20, dy=250), intent(25),
                  {'t_ns': 5, 'kind': 'intent', 'data': {'kind': 'tap', 'key': 'w'}}]
        self.assertEqual(landmark_eval.look_times(events), [10, 20, 25, 30])

    def test_회전_뒤_150ms가_지난_프레임만_쓴다(self):
        looks = [1000 * MS]
        ok = lambda ms: landmark_eval.settled(ms * MS, looks)
        self.assertTrue(ok(900))               # 회전보다 앞선 프레임
        self.assertFalse(ok(1000))
        self.assertFalse(ok(1100))
        self.assertFalse(ok(1150))             # 150 ms가 딱 지난 것은 아직이다(explore._fresh와 같다)
        self.assertTrue(ok(1151))
        self.assertTrue(landmark_eval.settled(5, []))

    def test_마지막_회전만_본다(self):
        looks = [100 * MS, 400 * MS]
        self.assertTrue(landmark_eval.settled(300 * MS, looks[:1]))
        self.assertFalse(landmark_eval.settled(500 * MS, looks))
        self.assertTrue(landmark_eval.settled(551 * MS, looks))


# 방 4개: 0 - 1 - 2 가 가로로, 3은 1의 북쪽. 출구는 방 2.
ROOMS4 = [room(0, (0, 0)), room(1, (1, 0)), room(2, (2, 0)), room(3, (1, 1))]
DOORS4 = [door(0, 0, 1, [6, 0, 0]), door(1, 1, 2, [18, 0, 0]), door(2, 1, 3, [12, 0, 6])]
HEADER4 = make_header(ROOMS4, DOORS4, (2, [24, 0, 0]))


class RoomGraphTest(unittest.TestCase):
    def test_BFS_거리와_다음_방(self):
        g = landmark_eval.RoomGraph(HEADER4)
        self.assertEqual(g.distances(2), {2: 0, 1: 1, 0: 2, 3: 2})
        self.assertEqual(g.next_rooms(0, 2), {1})
        self.assertEqual(g.next_rooms(3, 2), {1})
        self.assertEqual(g.next_rooms(1, 2), {2})
        self.assertEqual(g.next_rooms(2, 2), set())

    def test_최단_경로가_둘이면_둘_다_다음_방이다(self):
        # 네모 고리: 0-1-2와 0-3-2가 같은 길이
        doors = [door(0, 0, 1, [6, 0, 0]), door(1, 1, 2, [18, 0, 0]), door(2, 0, 3, [0, 0, 6]), door(3, 3, 2, [18, 0, 12])]
        g = landmark_eval.RoomGraph(make_header(ROOMS4, doors, (2, [24, 0, 0])))
        self.assertEqual(g.next_rooms(0, 2), {1, 3})
        self.assertEqual(g.next_rooms(1, 2), {2})

    def test_닿지_못하는_방은_빈_집합이다(self):
        header = make_header(ROOMS4 + [room(4, (5, 5))], DOORS4, (2, [24, 0, 0]))
        self.assertEqual(landmark_eval.RoomGraph(header).next_rooms(4, 2), set())

    def test_방위에_가장_가까운_문_너머의_방을_고른다(self):
        g = landmark_eval.RoomGraph(HEADER4)
        # 방 1의 중심 (12, 0)에서 문: 방 0은 서쪽(270도), 방 2는 동쪽(90도), 방 3은 북쪽(0도)
        self.assertEqual(g.choose(1, 12.0, 0.0, 80.0), 2)
        self.assertEqual(g.choose(1, 12.0, 0.0, 350.0), 3)
        self.assertEqual(g.choose(1, 12.0, 0.0, 400.0), 3)              # 360도를 넘는 값도 감는다
        self.assertEqual(g.choose(1, 12.0, 0.0, 250.0), 0)
        self.assertIsNone(g.choose(9, 0.0, 0.0, 0.0))

    def test_문에_pos가_없으면_조용히_원점으로_두지_않고_오류다(self):
        for d in ({'id': 0, 'a': 0, 'b': 1, 'door': False, 'bug': None},
                  {'id': 0, 'a': 0, 'b': 1, 'pos': None, 'door': False, 'bug': None}):
            with self.assertRaises(ValueError):
                landmark_eval.RoomGraph(make_header(ROOMS2, [d]))

    def test_agree와_ceiling_기대값(self):
        g = landmark_eval.RoomGraph(HEADER4)
        ok = g.next_rooms(1, 2)
        # 정답 방위(90도)로는 방 2를 고르고, 추정 방위가 20도 틀리면 북쪽(방 3)으로 간다
        self.assertIn(g.choose(1, 12.0, 0.0, 90.0), ok)
        self.assertNotIn(g.choose(1, 12.0, 0.0, 20.0), ok)


class CountRunsTest(unittest.TestCase):
    def test_연속_2장_이상인_묶음만_센다(self):
        t = np.arange(10) * 0.1
        flags = [0, 1, 0, 1, 1, 0, 1, 1, 1, 0]
        self.assertEqual(landmark_eval.count_runs(flags, t), 2)
        self.assertEqual(landmark_eval.count_runs([1] * 10, t), 1)
        self.assertEqual(landmark_eval.count_runs([1, 0, 1, 0], t[:4]), 0)
        self.assertEqual(landmark_eval.count_runs([], []), 0)

    def test_시간이_끊기면_이어진_것이_아니다(self):
        t = np.array([0.0, 0.1, 0.2, 5.0, 5.1, 5.2])
        self.assertEqual(landmark_eval.count_runs([1, 0, 0, 1, 0, 0], t), 0)
        self.assertEqual(landmark_eval.count_runs([0, 0, 1, 1, 0, 0], t), 0)    # 2.0 -> 5.0이 끊김: 앞의 1은 거기서 끝난다
        self.assertEqual(landmark_eval.count_runs([0, 1, 1, 0, 1, 1], t), 2)


# ------------------------------------------------------------------ 합성 세션

def make_card_dict():
    d = json.loads(CARD_PATH.read_text(encoding='utf-8'))
    d['perception']['landmarks'] = {'exit': {'hsv_lo': [40, 100, 100], 'hsv_hi': [80, 255, 255],
                                             'min_area': 0.005, 'height_m': 0.0}}
    d.pop('screen', None)                     # 글자 영역이 합성 사각형을 가리지 않게 한다
    return d


# 방 0(칸 0,0)에서 동쪽 문(6, 0)으로 방 1, 북쪽 문(0, 6)으로 방 2. 출구는 방 1의 (8.5, 0). 방 0에 문이 둘이라 출구 선택이 갈린다.
ROOMS3 = ROOMS2 + [room(2, (0, 1))]
HEADER3 = make_header(ROOMS3, [door(0, 0, 1, [6, 0, 0]), door(1, 0, 2, [0, 0, 6])], (1, [8.5, 0, 0]))
# 초록 사각형(행 50~61, 열 70~89)의 화면 좌표: u = 2·(79.5 + 0.5)/160 - 1 = 0, v = 2·(55.5 + 0.5)/90 - 1 = 11/45.
# pitch 0에서 눈높이 1.6 m의 시선이 v = 11/45로 바닥에 닿는 거리 = 1.6 / (tan(37.5도) · 11/45) = 8.5302 m(손으로 계산)
AHEAD_M = 8.5302


def make_session(root, cue_frames=(), looks_ms=(), truth_yaw=90.0, est_yaw=90.0, n=20, t_on_ms=None, t_done_ms=None,
                 est_xz=(0.0, 0.0), header=None, pitch_moves=()):
    """프레임 n장(100 ms 간격). cue_frames의 프레임에는 초록 사각형을 그린다(화면 좌표 u 0, v 11/45 -> 출구 정면 AHEAD_M).

    에이전트는 방 0의 (0, 0)에 가만히 서 있고(정답 yaw truth_yaw), 추정 자세는 est_xz, est_yaw로 가만히 있다
    (추정 좌표계가 정답과 다르면 둘이 다르다). 출구는 방 1의 (8.5, 0)에 둔다(header를 주면 그것을 쓴다).
    pitch_moves: [(ms, dy)] 세로 시점 이동 의도(프레임 시각 기준 ms).
    (세션 폴더, 정답 로그 경로)를 돌려준다."""
    root = Path(root)
    sess = root / 'sess'
    (sess / 'frames').mkdir(parents=True)
    for i in range(n):
        img = np.full((90, 160, 3), 128, np.uint8)
        if i in cue_frames:
            img[50:62, 70:90] = (0, 200, 0)
        _, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        buf.tofile(str(sess / 'frames' / f'{T0 + i * 100 * MS}_{i}.jpg'))
    lines = [{'t_ns': T0 + k * 100 * MS, 'src': 'world', 'kind': 'pose_est',
              'data': {'x': est_xz[0], 'z': est_xz[1], 'yaw': est_yaw, 'lag_ms': 0, 'ox': 0.0, 'oz': 0.0}}
             for k in range(-5, n + 6)]
    lines += [{'t_ns': T0 + ms * MS, 'src': 'bt', 'kind': 'intent',
               'data': {'kind': 'move', 'key': None, 'ms': 0, 'dx': dx, 'dy': dy, 'x': None, 'y': None, 'tag': 'look'}}
              for ms, dx, dy in [(m, 900, 0) for m in looks_ms] + [(m, 0, d) for m, d in pitch_moves]]
    lines.sort(key=lambda e: e['t_ns'])
    (sess / 'timeline.jsonl').write_text('\n'.join(json.dumps(e) for e in lines) + '\n', encoding='utf-8')

    header = header or make_header(ROOMS2, [door(0, 0, 1, [6, 0, 0])], (1, [8.5, 0, 0]))
    rows = [header]
    for t in range(T0 - NS, T0 + n * 100 * MS + NS, 50 * MS):
        rows.append({'type': 'pose', 'qpc': t * FREQ // NS, 't': (t - T0) / NS, 'pos': [0.0, 0.05, 0.0],
                     'yaw': truth_yaw, 'room': 0, 'task': {'terminal_on': False, 'complete': False}})
    for name, ms in (('terminal_on', t_on_ms), ('task_complete', t_done_ms)):
        if ms is not None:
            rows.append({'type': 'event', 'qpc': (T0 + ms * MS) * FREQ // NS, 't': ms / 1000, 'name': name, 'detail': {}})
    truth = root / 'sess-truth.jsonl'
    truth.write_text('\n'.join(json.dumps(r) for r in rows) + '\n', encoding='utf-8')
    return sess, truth


class SessionTestCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        from agent.world.gamecard import GameCard
        self.card_dict = make_card_dict()
        self.card = GameCard.from_dict(self.card_dict)
        self.card_path = self.tmp / 'card.json'
        self.card_path.write_text(json.dumps(self.card_dict), encoding='utf-8')

    def session(self, name='a', **kw):
        root = self.tmp / name
        root.mkdir()
        return make_session(root, **kw)


class ScoreCuesTest(SessionTestCase):
    def test_정답상_보이는_프레임_가운데_단서가_난_비율(self):
        sess, truth = self.session(cue_frames={2, 3, 4, 5})
        r = landmark_eval.score_cues(sess, truth, self.card, step=1)
        e = r['kinds']['exit']
        self.assertEqual((e['recall']['hit'], e['recall']['n']), (4, 20))
        self.assertEqual(e['false_frames'], 0)
        self.assertLess(e['bearing_err_deg']['p50'], 3.0)
        self.assertLess(e['dist_err_m']['p50'], 1.0)
        self.assertEqual(e['by_room']['0']['hit'], 4)

    def test_표본점이_하나도_안_보이는데_난_단서를_오탐으로_센다(self):
        sess, truth = self.session(cue_frames={2, 3, 4, 5, 9}, truth_yaw=270.0)
        e = landmark_eval.score_cues(sess, truth, self.card, step=1)['kinds']['exit']
        self.assertEqual(e['recall']['n'], 0)
        self.assertEqual(e['false_frames'], 5)
        self.assertEqual(e['false_events']['n'], 1)              # 프레임 2~5가 한 묶음, 프레임 9는 혼자
        self.assertGreater(e['false_events']['per_min'], 0)

    def test_min_area를_덮어쓰면_작은_덩어리는_단서가_아니다(self):
        sess, truth = self.session(cue_frames={2, 3, 4, 5})
        data = landmark_eval.collect_cue_frames(sess, truth, self.card, 1)
        low = landmark_eval.tally_cues(data, min_area=0.001)['kinds']['exit']['recall']['hit']
        high = landmark_eval.tally_cues(data, min_area=0.5)['kinds']['exit']['recall']['hit']
        self.assertEqual((low, high), (4, 0))

    def test_세션을_합치면_분자와_분모를_더한다(self):
        a, ta = self.session('a', cue_frames={2, 3})
        b, tb = self.session('b', cue_frames={2, 3, 4, 5})
        parts = [landmark_eval.score_cues(s, t, self.card, step=1) for s, t in ((a, ta), (b, tb))]
        pooled = landmark_eval.pool_cues(parts)['exit']
        self.assertEqual((pooled['recall']['hit'], pooled['recall']['n']), (6, 40))
        self.assertEqual(pooled['sessions'], 2)


# 손으로 만든 정답 시야 결과로 채점 규칙만 본다. 단서 {u 0, v 0.25}를 pitch 0에서 투영한 거리 = 1.6 / (tan(37.5도) · 0.25) = 8.3406 m
V25_M = 8.3406


def cue_frame(i, dist, visible=25, dense=441, blob=True, room=0, kind='exit', blob_uv=(0.0, 0.25), bearing=0.0, n=25):
    t = T0 + i * 100 * MS
    tr = {'visible': visible, 'n': n, 'dist': dist, 'bearing': bearing, 'in_view': True, 'dense_visible': dense,
          'dense_n': 441}
    blobs = {kind: {'u': blob_uv[0], 'v': blob_uv[1], 'area': 0.1, 'width': 0.1}} if blob else {}
    return landmark_eval.CueFrame(t, t - 30 * MS, 0.0, 0.0, 90.0, 0.0, room, blobs, {kind: tr})


def cue_data(frames, kind='exit'):
    height = 0.0 if kind == 'exit' else 1.0
    return landmark_eval.CueData('t/s', frames, [kind], {kind: {'min_area': 0.0}}, CAM, {kind: height}, {}, OPEN)


class TallyCuesTest(unittest.TestCase):
    def test_확실히_안_보이는_프레임만_오탐이고_애매한_프레임은_어디에도_넣지_않는다(self):
        frames = [cue_frame(0, 8.0, 0, 0), cue_frame(1, 8.0, 0, 0),              # 확실히 안 보임 + 단서 2장 = 오탐 묶음 1개
                  cue_frame(2, 8.0, 0, 4),                                       # 성긴 격자 0점, 촘촘한 격자 4점: 애매(단서 있음)
                  cue_frame(3, 8.0, 1, 4, blob=False),                           # 성긴 격자 1점(< 3), 촘촘한 격자 4점: 애매
                  cue_frame(4, 8.0), cue_frame(5, 8.0, blob=False),              # 보임: 단서 1, 없음 1
                  cue_frame(6, 8.0, 0, 0, blob=False)]                           # 확실히 안 보임, 단서 없음
        e = landmark_eval.tally_cues(cue_data(frames))['kinds']['exit']
        self.assertEqual((e['recall']['hit'], e['recall']['n']), (1, 2))
        self.assertEqual(e['false_frames'], 2)
        self.assertEqual(e['ambiguous'], 2)
        self.assertEqual(e['false_events']['n'], 1)
        # 확실히 안 보이는 시간 = 프레임 0, 1, 6의 대표 시간 0.1 s씩
        self.assertAlmostEqual(e['false_events']['negative_min'], 0.3 / 60.0)

    def test_합치면_애매한_프레임_수도_더한다(self):
        a = landmark_eval.tally_cues(cue_data([cue_frame(0, 8.0, 1, 4), cue_frame(1, 8.0)]))
        b = landmark_eval.tally_cues(cue_data([cue_frame(0, 8.0, 0, 4)]))
        self.assertEqual(landmark_eval.pool_cues([a, b])['exit']['ambiguous'], 2)

    def test_거리_오차를_다가감_멈춤_멀어짐으로_나눈다(self):
        # 정답상 판 중심까지 거리: 다가감 8.0 -> 7.8 -> 7.6(0.1 s마다, -2 m/s), 멈춤 8.0 x 3, 멀어짐 8.0 -> 8.2 -> 8.4(+2 m/s).
        # 묶음 사이는 1.8 s 떨어져 서로 이웃이 아니다. 마지막 프레임은 이웃이 없어 움직임을 모른다.
        dists = {0: 8.0, 1: 7.8, 2: 7.6, 20: 8.0, 21: 8.0, 22: 8.0, 40: 8.0, 41: 8.2, 42: 8.4, 60: 8.0}
        frames = [cue_frame(i, d) for i, d in dists.items()]
        e = landmark_eval.tally_cues(cue_data(frames))['kinds']['exit']['dist_err_m']
        bm = e['by_motion']
        self.assertEqual({m: bm[m]['n'] for m in bm}, {'approach': 3, 'still': 3, 'away': 3})
        self.assertEqual(e['motion_unknown'], 1)
        # 오차 = 투영 거리 8.3406 - 정답 거리(부호 있음)
        self.assertAlmostEqual(bm['approach']['signed_p50'], V25_M - 7.8, delta=0.001)
        self.assertAlmostEqual(bm['approach']['p50'], V25_M - 7.8, delta=0.001)
        self.assertAlmostEqual(bm['still']['signed_p50'], V25_M - 8.0, delta=0.001)
        self.assertAlmostEqual(bm['away']['signed_p50'], V25_M - 8.2, delta=0.001)        # 0.3406, 0.1406, -0.0594의 가운데
        self.assertAlmostEqual(bm['away']['p50'], V25_M - 8.2, delta=0.001)               # 절댓값은 0.3406, 0.1406, 0.0594
        self.assertAlmostEqual(e['bias_p50'], V25_M - 8.0, delta=0.001)                   # 합친 값은 그대로(10개의 가운데)
        pooled = landmark_eval.pool_cues([landmark_eval.tally_cues(cue_data(frames))])['exit']['dist_err_m']
        self.assertEqual(pooled['by_motion']['approach']['n'], 3)
        self.assertEqual(pooled['motion_unknown'], 1)

    def test_움직임_문턱은_초속_0_5_m이다(self):
        # 프레임 0.1 s 간격으로 3장, 거리가 프레임마다 step씩 바뀐다 -> 변화율 = step / 0.1 s = 10 · step m/s(세 프레임 모두 같다)
        for step, want in ((-0.06, 'approach'), (-0.04, 'still'), (0.04, 'still'), (0.06, 'away')):
            with self.subTest(step=step):
                frames = [cue_frame(i, 8.0 + step * i) for i in range(3)]
                bm = landmark_eval.tally_cues(cue_data(frames))['kinds']['exit']['dist_err_m']['by_motion']
                self.assertEqual({m: bm[m]['n'] for m in bm}, {m: 3 if m == want else 0 for m in bm})

    def test_단말기_방위는_사영한_heading이고_면과_안_만나면_근사식으로_센다(self):
        # u 0.5, v -0.5(화면 위쪽)에서는 시선이 눈높이 위로 향해 높이 1.0 m 면과 만나지 않는다 -> 근사식 atan(0.5 · tan(53.75도)) = 34.29도
        # u 0.5, v 0.3(아래쪽)은 만난다: pitch 0이면 정확한 heading도 같은 34.29도다. 정답 방위는 0으로 둔다.
        frames = [cue_frame(0, 5.0, 15, 91, kind='terminal', blob_uv=(0.5, -0.5), n=15),
                  cue_frame(1, 5.0, 15, 91, kind='terminal', blob_uv=(0.5, 0.3), n=15)]
        t = landmark_eval.tally_cues(cue_data(frames, 'terminal'))['kinds']['terminal']
        self.assertEqual(t['bearing_fallback'], 1)
        self.assertEqual(t['bearing_err_deg']['n'], 2)
        self.assertAlmostEqual(t['bearing_err_deg']['p50'], 34.29, delta=0.1)
        self.assertEqual(t['screen_orientation'], 'wall')


class ReplayMemoryTest(SessionTestCase):
    def config(self, update='latest', confirm=1):
        from agent.world.landmarks import LandmarkConfig
        return LandmarkConfig(update=update, confirm_frames=confirm)

    def replay(self, sess, truth, **kw):
        return landmark_eval.replay_memory(sess, truth, self.card, self.config(**kw))

    def test_같은_종류의_단서가_연속_2장_이어질_때부터_observe한다(self):
        sess, truth = self.session(cue_frames={2, 3, 4, 6})
        r = self.replay(sess, truth)
        self.assertEqual(r['observations']['exit']['n'], 2)            # 프레임 3, 4. 프레임 6은 혼자라 부르지 않는다

    def test_회전_직후_프레임은_쓰지_않는다(self):
        cues = {9, 10, 11, 12}
        plain, tp = self.session('plain', cue_frames=cues)
        turned, tt = self.session('turned', cue_frames=cues, looks_ms=[850])      # 프레임 9, 10(900, 1000 ms)은 150 ms 안
        self.assertEqual(self.replay(plain, tp)['observations']['exit']['n'], 3)
        r = self.replay(turned, tt)
        self.assertEqual(r['frames']['unsettled'], 2)
        self.assertEqual(r['observations']['exit']['n'], 1)            # 쓰는 프레임 11이 첫 단서, 12가 둘째

    def test_같은_입력은_같은_출력이다(self):
        sess, truth = self.session(cue_frames={2, 3, 4, 5}, t_on_ms=1250, t_done_ms=1850)
        a = self.replay(sess, truth, confirm=2)
        b = self.replay(sess, truth, confirm=2)
        self.assertEqual(a, b)

    def test_R1_R3와_표지_위치_오차(self):
        sess, truth = self.session(cue_frames={2, 3, 4, 5}, t_on_ms=1250, t_done_ms=1850)
        r = self.replay(sess, truth, confirm=2)
        self.assertEqual(r['observations']['exit']['n'], 3)
        self.assertEqual(r['R1']['exit_visible_frames'], 13)           # 프레임 0~12가 terminal_on 전
        self.assertTrue(r['R1']['seen'])
        self.assertTrue(r['R1']['landmark_at_on'])
        self.assertLess(r['landmark_err_m']['abs_m'], 1.0)
        self.assertLess(r['landmark_err_m']['rel_m'], 1.0)
        r3 = r['R3']
        self.assertEqual((r3['frames'], r3['no_landmark']), (6, 0))     # 프레임 13~18
        self.assertLess(r3['bearing_err_deg']['p50'], 3.0)
        ch = r3['exit_choice']
        self.assertEqual((ch['n'], ch['agree'], ch['ceiling']), (6, 1.0, 1.0))

    def test_표지가_확정되기_전이면_R1은_없음이고_R3는_표지_없음으로_센다(self):
        sess, truth = self.session(cue_frames={2, 3, 4, 5}, t_on_ms=1250, t_done_ms=1850)
        r = self.replay(sess, truth, confirm=99)
        self.assertFalse(r['R1']['landmark_at_on'])
        self.assertIsNone(r['landmark_err_m'])
        self.assertEqual((r['R3']['frames'], r['R3']['no_landmark']), (6, 6))

    def test_정답상_안_보이는_프레임의_관측은_R2로_센다(self):
        sess, truth = self.session(cue_frames={2, 3, 4, 5}, truth_yaw=270.0)
        r2 = self.replay(sess, truth)['R2']['exit']
        self.assertEqual((r2['obs'], r2['false_obs']), (3, 3))
        self.assertGreaterEqual(r2['false_set_position'], 1)
        self.assertTrue(r2['ever_set_by_false'])

    def test_terminal_on이_없으면_R1_R3는_None이다(self):
        sess, truth = self.session(cue_frames={2, 3})
        r = self.replay(sess, truth)
        self.assertIsNone(r['R1'])
        self.assertIsNone(r['R3'])
        self.assertFalse(r['terminal_on'])

    def test_first와_latest를_모두_돌려_합친다(self):
        sess, truth = self.session(cue_frames={2, 3, 4, 5}, t_on_ms=1250, t_done_ms=1850)
        data = landmark_eval.collect_replay_frames(sess, truth, self.card)
        res = {u: landmark_eval.run_memory(data, self.config(u, 2)) for u in ('first', 'latest')}
        self.assertEqual({u: r['update'] for u, r in res.items()}, {'first': 'first', 'latest': 'latest'})
        pooled = landmark_eval.pool_replay([res['first']])
        self.assertEqual(pooled['R1'], {'with_terminal_on': 1, 'exit_seen': 1, 'landmark_given_seen': 1})
        self.assertEqual(pooled['R3']['exit_choice']['n'], 6)


def replay_frame(i, visible, dense, turning=False):
    t = T0 + i * 100 * MS
    tr = {'visible': visible, 'n': 25, 'dist': 8.0, 'bearing': 0.0, 'in_view': True, 'dense_visible': dense, 'dense_n': 441}
    return landmark_eval.ReplayFrame(t, t - 30 * MS, 0.0, 0.0, 90.0, turning, (0.0, 0.0, 90.0), 0.0, True,
                                     {'exit': {'u': 0.0, 'v': 0.25, 'area': 0.1, 'width': 0.1}}, 0, {'exit': tr})


class ReplayR2Test(unittest.TestCase):
    def test_회전_중과_애매한_프레임의_관측은_오탐_집계에서_뺀다(self):
        from agent.world.landmarks import LandmarkConfig
        frames = [replay_frame(0, 25, 441),                    # 연속 1장째: observe 안 함
                  replay_frame(1, 0, 0),                       # 확실히 안 보임: 오탐, 위치를 처음 정한 관측(new)
                  replay_frame(2, 0, 0, turning=True),         # 정답상 회전 중: 기억에는 들어가나 집계에서 뺀다
                  replay_frame(3, 1, 4),                       # 성긴 격자 1점(< 3), 촘촘한 격자 4점: 애매
                  replay_frame(4, 25, 441),                    # 보임: 오탐 아님
                  replay_frame(5, 0, 0)]                       # 확실히 안 보임: 오탐
        data = landmark_eval.ReplayData('t/s', OPEN, frames, ['exit'], {}, CAM, {'exit': 0.0}, None, None, None, [], [],
                                        {}, {})
        r = landmark_eval.run_memory(data, LandmarkConfig(update='latest', confirm_frames=1))
        o = r['observations']['exit']
        self.assertEqual((o['n'], o['turning_excluded'], o['ambiguous']), (5, 1, 1))     # 기억에는 5번 넣었다
        r2 = r['R2']['exit']
        self.assertEqual((r2['obs'], r2['false_obs'], r2['false_set_position']), (5, 2, 1))
        self.assertEqual((r2['turning_excluded'], r2['ambiguous']), (1, 1))
        self.assertTrue(r2['ever_set_by_false'])
        self.assertTrue(r2['final_set_by_false'])
        pooled = landmark_eval.pool_replay([r])['R2']['exit']
        self.assertEqual((pooled['false_obs'], pooled['turning_excluded'], pooled['ambiguous']), (2, 1, 1))

    def test_위치를_정한_관측이_애매하면_set_by_false는_모름이다(self):
        from agent.world.landmarks import LandmarkConfig
        frames = [replay_frame(0, 25, 441), replay_frame(1, 1, 4), replay_frame(2, 25, 441)]
        data = landmark_eval.ReplayData('t/s', OPEN, frames, ['exit'], {}, CAM, {'exit': 0.0}, None, None, None, [], [],
                                        {}, {})
        r2 = landmark_eval.run_memory(data, LandmarkConfig(confirm_frames=1))['R2']['exit']
        self.assertEqual((r2['false_obs'], r2['false_set_position'], r2['ambiguous']), (0, 0, 1))
        self.assertIsNone(r2['final_set_by_false'])


class AlignPointTest(unittest.TestCase):
    def test_추정_좌표계의_점을_정답_좌표계로_옮긴다(self):
        # 추정 첫 자세 (5, -3, yaw 0)이 정답 첫 자세 (2, 4, yaw 90)에 대응한다. 회전 = 정답 yaw - 추정 yaw = +90도.
        # 추정의 앞(+z)은 정답의 +x, 추정의 오른쪽(+x)은 정답의 -z다(yaw 90에서 오른쪽은 (cos 90, -sin 90) = (0, -1)).
        anchor = {'raw0': (5.0, -3.0, 0.0), 'truth0': (2.0, 4.0, 90.0)}
        for est, want in (((5.0, -3.0), (2.0, 4.0)), ((5.0, -2.0), (3.0, 4.0)), ((6.0, -3.0), (2.0, 3.0)),
                          ((7.0, -1.0), (4.0, 2.0))):
            with self.subTest(est=est):
                got = landmark_eval._align_point(anchor, *est)
                self.assertAlmostEqual(got[0], want[0], places=9)
                self.assertAlmostEqual(got[1], want[1], places=9)

    def test_추정_yaw가_180도면_회전은_음수다(self):
        # 추정 yaw 180이 정답 yaw 90: 회전 -90도. 추정의 앞(+z)은 정답의 -x
        anchor = {'raw0': (0.0, 0.0, 180.0), 'truth0': (0.0, 0.0, 90.0)}
        got = landmark_eval._align_point(anchor, 0.0, 1.0)
        self.assertAlmostEqual(got[0], -1.0, places=9)
        self.assertAlmostEqual(got[1], 0.0, places=9)


class ReplayCoordinateTest(SessionTestCase):
    """추정 자세가 정답과 달라도 표지 기억은 추정 쪽을 따라가고, 정답은 채점에만 쓴다.

    정답: 에이전트는 (0, 0)에서 yaw 90(+x)으로 서서 출구(8.5, 0)를 정면으로 본다. 단서 {u 0, v 11/45}의 투영 거리는
    AHEAD_M(8.5302 m). 추정 자세만 아래처럼 바꾼다. 표지는 추정 좌표로 (추정 위치 + 추정 yaw 방향으로 AHEAD_M)에 선다."""

    def replay(self, est_xz, est_yaw):
        from agent.world.landmarks import LandmarkConfig
        sess, truth = self.session(cue_frames={2, 3, 4, 5}, t_on_ms=1250, t_done_ms=1850, header=HEADER3,
                                   est_xz=est_xz, est_yaw=est_yaw)
        return landmark_eval.replay_memory(sess, truth, self.card, LandmarkConfig(update='latest', confirm_frames=2))

    def check(self, r, lm_xz):
        exit_lm = r['final']['exit']
        self.assertAlmostEqual(exit_lm['x'], lm_xz[0], delta=0.25)           # 표지는 추정 좌표를 따른다(정답 자세가 아니다)
        self.assertAlmostEqual(exit_lm['z'], lm_xz[1], delta=0.25)
        err = r['landmark_err_m']
        self.assertLess(err['abs_m'], 0.5)                                    # 정답 좌표계로 옮기면 실제 출구와 가깝다
        self.assertLess(err['rel_m'], 0.5)
        r3 = r['R3']
        self.assertEqual((r3['frames'], r3['no_landmark']), (6, 0))
        self.assertLess(r3['bearing_err_deg']['p50'], 1.0)
        ch = r3['exit_choice']
        self.assertEqual((ch['n'], ch['agree'], ch['ceiling']), (6, 1.0, 1.0))

    def test_추정_좌표계가_90도_돌고_옮겨졌다(self):
        # 추정 (5, -3), yaw 0: 추정의 +z가 정답의 +x다. 표지 = (5, -3 + 8.5302)
        self.check(self.replay((5.0, -3.0), 0.0), (5.0, -3.0 + AHEAD_M))

    def test_추정_좌표계가_반대로_90도_돌고_옮겨졌다(self):
        # 추정 (-4, 7), yaw 180: 추정의 앞이 -z다. 표지 = (-4, 7 - 8.5302)
        self.check(self.replay((-4.0, 7.0), 180.0), (-4.0, 7.0 - AHEAD_M))

    def test_추정_위치가_몇_m_틀어졌다(self):
        # 방향은 같고 위치만 (3, 2): 표지 = (3 + 8.5302, 2)
        self.check(self.replay((3.0, 2.0), 90.0), (3.0 + AHEAD_M, 2.0))

    def test_R3_방위는_추정_yaw로_잰다(self):
        # 추정 yaw 0, 표지는 추정 위치의 정확히 앞: 추정 쪽 상대 방위 0, 정답 쪽도 0(정답 yaw 90이 출구를 향함) -> 오차 0.
        # 추정 쪽에 정답 yaw를 쓰면 0 - 90 = -90도, 오차 90도가 된다.
        r = self.replay((5.0, -3.0), 0.0)
        self.assertLess(r['R3']['bearing_err_deg']['p50'], 1.0)
        self.assertLess(r['R3']['bearing_err_deg']['p90'], 1.0)

    def test_출구_선택은_정답_yaw에_추정_상대_방위를_더해_고른다(self):
        # 방 0의 문: 동쪽(방위 90, 방 1 = 출구 방), 북쪽(방위 0, 방 2). 정답 yaw 90 + 추정 상대 방위 0 = 90 -> 방 1(맞음).
        # 추정 yaw(0)를 쓰면 0 + 0 = 0 -> 방 2(틀림)다.
        ch = self.replay((5.0, -3.0), 0.0)['R3']['exit_choice']
        self.assertEqual((ch['agree_n'], ch['ceiling_n']), (6, 6))

    def test_프레임에_넣는_pitch는_프레임_시각까지_보낸_값이다(self):
        # 985 ms에 dy 250(= 25도 아래). 프레임 1000 ms의 정답 시각(970 ms)에는 아직 0도지만 프레임 시각에는 25도다.
        # 이 프레임은 회전 뒤 150 ms 안이라 observe에는 안 쓰이므로 프레임 자료로 본다.
        sess, truth = self.session(cue_frames={2, 3}, pitch_moves=[(985, 250)])
        data = landmark_eval.collect_replay_frames(sess, truth, self.card)
        by_t = {f.t_ns: f for f in data.frames}
        self.assertEqual(by_t[T0 + 900 * MS].pitch, 0.0)
        self.assertEqual(by_t[T0 + 1000 * MS].pitch, 25.0)
        self.assertFalse(by_t[T0 + 1000 * MS].settled)
        self.assertEqual(by_t[T0 + 1200 * MS].pitch, 25.0)
        self.assertTrue(by_t[T0 + 1200 * MS].settled)


class CliTest(SessionTestCase):
    def run_cli(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = landmark_eval.main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_replay는_out에만_쓰고_표준_출력에는_한_줄만_낸다(self):
        sess, truth = self.session(cue_frames={2, 3, 4, 5}, t_on_ms=1250, t_done_ms=1850)
        out = self.tmp / 'res' / 'replay.json'
        code, stdout, _ = self.run_cli(['replay', f'{sess}:{truth}', '--card', str(self.card_path),
                                        '--update', 'first,latest', '--confirm', '2', '--out', str(out)])
        self.assertEqual(code, 0)
        self.assertEqual(len(stdout.strip().splitlines()), 1)
        self.assertNotIn('"R3"', stdout)
        saved = json.loads(out.read_text(encoding='utf-8'))
        self.assertEqual(set(saved['updates']), {'first', 'latest'})
        self.assertNotIn('"raw"', out.read_text(encoding='utf-8'))
        self.assertEqual(saved['updates']['latest']['pooled']['R3']['exit_choice']['n'], 6)

    def test_cues는_min_area를_훑어_저장한다(self):
        sess, truth = self.session(cue_frames={2, 3, 4, 5})
        out = self.tmp / 'cues.json'
        code, stdout, _ = self.run_cli(['cues', f'{sess}:{truth}', '--card', str(self.card_path), '--step', '1',
                                        '--min-area', '0.001,0.5', '--out', str(out)])
        self.assertEqual(code, 0)
        self.assertEqual(len(stdout.strip().splitlines()), 1)
        self.assertNotIn('"kinds"', stdout)
        saved = json.loads(out.read_text(encoding='utf-8'))
        hits = {k: v['pooled']['exit']['recall']['hit'] for k, v in saved['results'].items()}
        self.assertEqual(hits, {'0.001': 4, '0.5': 0})

    def test_out이_없으면_전체_JSON을_찍는다(self):
        sess, truth = self.session(cue_frames={2, 3})
        code, stdout, _ = self.run_cli(['cues', f'{sess}:{truth}', '--card', str(self.card_path), '--step', '1'])
        self.assertEqual(code, 0)
        self.assertIn('card', json.loads(stdout)['results'])

    def test_잘못된_인자는_오류_코드를_낸다(self):
        code, _, err = self.run_cli(['replay', 'nowhere:nothing', '--card', str(self.card_path)])
        self.assertEqual(code, 2)
        self.assertIn('오류', err)
        sess, truth = self.session(cue_frames={2})
        code, _, err = self.run_cli(['replay', f'{sess}:{truth}', '--card', 'no_such_game'])
        self.assertEqual(code, 2)


# ------------------------------------------------------------------ live: 실행이 끝난 세션 채점

SUMMARY_OK = {'capture': {'frames': 1000, 'grabbed': 999},
              'agent': {'place_perception': {'available': True}, 'map': {'loop': {'observed': 7}}}}
EXIT85 = make_header(ROOMS2, [door(0, 0, 1, [6, 0, 0])], (1, [8.5, 0, 0]))
# 방 3 - 2 - 0 - 1 로 이어진 사슬. 출구는 방 1(그 이웃은 방 0)
HEADER_CHAIN = make_header(ROOMS2 + [room(2, (0, 1)), room(3, (0, 2))],
                           [door(0, 0, 1, [6, 0, 0]), door(1, 0, 2, [0, 0, 6]), door(2, 2, 3, [0, 0, 18])],
                           (1, [12, 0, 0]))
NONE_POSE = (0.0, 4.5, 90.0, 0)        # OPEN 헤더: 출구 판(12, 0)이 방 0의 벽 너머라 촘촘한 격자로도 안 보인다
SEEN_POSE = (7.0, 0.0, 90.0, 1)        # 같은 방에서 판을 정면으로 본다(표본점 25개가 모두 보임)


def S(ms):
    """합성 세션의 ms(프레임 기준 T0 + ms)를 세션의 첫 정답 pose 기준 초로. 정답 로그는 T0 - 1 s에서 시작한다."""
    return ms / 1000 + 1.0


def ev(at_ms, event, /, **data):
    """사건 한 줄. 시각과 사건 종류는 위치 인자로만 받는다(data에 'kind', 'ms' 필드가 따로 있다)."""
    return {'t_ns': T0 + at_ms * MS, 'src': 'test', 'kind': event, 'data': data}


def seen_ev(ms, kind='exit', cause='seen', frames=4, x=0.0, z=0.0):
    return ev(ms, 'landmark_seen', kind=kind, cause=cause, x=x, z=z, dist=5.0, heading=0.0, frames=frames,
              episodes=1, src='color')


def make_live_session(root, truth_fn=None, events=(), summary=SUMMARY_OK, t_on_ms=None, t_done_ms=None, end_ms=3000,
                      n_frames=10, est_fn=None, header=None):
    """live 채점용 합성 세션. 프레임 n_frames장(100 ms 간격, 작은 회색 그림), pose_est는 100 ms마다 est_fn(ms) -> (x, z, yaw),
    정답 pose는 50 ms마다 truth_fn(ms) -> (x, z, yaw, 방)(T0 - 1 s ~ T0 + end_ms + 1 s). events는 타임라인에 더할 사건.
    summary가 None이면 summary.json을 쓰지 않는다. (세션 폴더, 정답 로그 경로)를 돌려준다."""
    root = Path(root)
    sess = root / 'sess'
    (sess / 'frames').mkdir(parents=True)
    _, buf = cv2.imencode('.jpg', np.full((8, 8, 3), 128, np.uint8))
    for i in range(n_frames):
        buf.tofile(str(sess / 'frames' / f'{T0 + i * 100 * MS}_{i}.jpg'))
    est_fn = est_fn or (lambda ms: (0.0, 0.0, 90.0))
    lines = [{'t_ns': T0 + k * 100 * MS, 'src': 'world', 'kind': 'pose_est',
              'data': {'x': est_fn(k * 100)[0], 'z': est_fn(k * 100)[1], 'yaw': est_fn(k * 100)[2], 'lag_ms': 0,
                       'ox': 0.0, 'oz': 0.0}} for k in range(-5, n_frames + 6)]
    lines += list(events)
    lines.sort(key=lambda e: e['t_ns'])
    (sess / 'timeline.jsonl').write_text('\n'.join(json.dumps(e) for e in lines) + '\n', encoding='utf-8')
    if summary is not None:
        (sess / 'summary.json').write_text(json.dumps(summary), encoding='utf-8')

    truth_fn = truth_fn or (lambda ms: (0.0, 0.0, 90.0, 0))
    rows = [header or OPEN]
    for t in range(T0 - NS, T0 + end_ms * MS + NS, 50 * MS):
        x, z, yaw, rm = truth_fn((t - T0) // MS)
        rows.append({'type': 'pose', 'qpc': t * FREQ // NS, 't': (t - T0) / NS, 'pos': [x, 0.05, z], 'yaw': yaw,
                     'room': rm, 'task': {'terminal_on': False, 'complete': False}})
    for name, ms in (('terminal_on', t_on_ms), ('task_complete', t_done_ms)):
        if ms is not None:
            rows.append({'type': 'event', 'qpc': (T0 + ms * MS) * FREQ // NS, 't': ms / 1000, 'name': name, 'detail': {}})
    truth = root / 'sess-truth.jsonl'
    truth.write_text('\n'.join(json.dumps(r) for r in rows) + '\n', encoding='utf-8')
    return sess, truth


class LiveTestCase(SessionTestCase):
    def live(self, name='a', **kw):
        root = self.tmp / name
        root.mkdir()
        return make_live_session(root, **kw)

    def score(self, limit_s=600.0, **kw):
        sess, truth = self.live(**kw)
        return landmark_eval.score_live(sess, truth, self.card, limit_s)


class ScoreLiveTaskTest(LiveTestCase):
    def test_완주한_실행의_과제_시각(self):
        r = self.score(t_on_ms=2000, t_done_ms=12000, end_ms=13000)
        self.assertTrue(r['valid'])
        self.assertEqual(r['reasons'], [])
        self.assertAlmostEqual(r['task']['terminal_on_s'], 3.0)
        self.assertAlmostEqual(r['task']['complete_s'], 13.0)
        self.assertTrue(r['task']['completed'])

    def test_완주하지_못한_실행은_complete_s가_없다(self):
        r = self.score(t_on_ms=2000)
        self.assertAlmostEqual(r['task']['terminal_on_s'], 3.0)
        self.assertIsNone(r['task']['complete_s'])
        self.assertFalse(r['task']['completed'])

    def test_단말기도_못_켠_실행(self):
        r = self.score()
        self.assertEqual((r['task']['terminal_on_s'], r['task']['complete_s'], r['task']['completed']), (None, None, False))

    def test_제한_시간을_넘긴_완주는_완주가_아니다(self):
        r = self.score(limit_s=10.0, t_on_ms=2000, t_done_ms=12000, end_ms=13000)
        self.assertAlmostEqual(r['task']['complete_s'], 13.0)
        self.assertFalse(r['task']['completed'])
        self.assertTrue(self.score(name='b', limit_s=13.0, t_on_ms=2000, t_done_ms=12000, end_ms=13000)['task']['completed'])


class ScoreLiveValidTest(LiveTestCase):
    def test_summary가_없으면_무효다(self):
        r = self.score(summary=None)
        self.assertFalse(r['valid'])
        self.assertIn('summary.json', r['reasons'][0])

    def test_새_프레임_비율이_0_9_미만이면_무효다(self):
        r = self.score(summary={**SUMMARY_OK, 'capture': {'frames': 1000, 'grabbed': 300}})
        self.assertFalse(r['valid'])
        self.assertIn('capture_fresh', r['reasons'][0])
        self.assertAlmostEqual(r['meta']['capture_fresh'], 0.3)

    def test_capture_통계가_없으면_무효다(self):
        r = self.score(summary={'agent': SUMMARY_OK['agent']})
        self.assertFalse(r['valid'])
        self.assertIn('capture', r['reasons'][0])
        self.assertIsNone(r['meta']['capture_fresh'])

    def test_돌아온_곳_확인_값은_유효_판정에_쓰지_않고_meta에_남긴다(self):
        summary = {'capture': {'frames': 100, 'grabbed': 95},
                   'agent': {'place_perception': {'available': False}, 'map': {'loop': {'observed': 0}},
                             'landmarks': {'memory': {'exit': 1}}}}
        r = self.score(summary=summary)
        self.assertTrue(r['valid'])
        self.assertEqual((r['meta']['place_perception_available'], r['meta']['loop_observed']), (False, 0))
        self.assertEqual(r['meta']['landmarks'], {'memory': {'exit': 1}})
        self.assertEqual(r['meta']['frames'], 10)
        self.assertAlmostEqual(r['meta']['capture_fresh'], 0.95)


class ScoreLiveEntriesTest(LiveTestCase):
    @staticmethod
    def rooms(ms):
        in_exit = 500 <= ms < 1500 or 4000 <= ms < 20000 or ms >= 30000
        return 0.0, 0.0, 90.0, 1 if in_exit else 0

    def test_단말기_전의_진입은_세지_않고_뒤의_진입마다_15초_안_완주를_본다(self):
        r = self.score(truth_fn=self.rooms, t_on_ms=2000, t_done_ms=32000, end_ms=40000)
        er = r['exit_room']
        self.assertEqual((er['exit_room_entries'], er['completed_within_15s']), (2, 1))
        first, second = er['entries']
        self.assertAlmostEqual(first['enter_s'], S(4000))
        self.assertAlmostEqual(first['leave_s'], S(20000))
        self.assertFalse(first['completed_within_15s'])          # 들어가고도 판을 밟지 못하고 나왔다
        self.assertFalse(first['at_terminal_on'])
        self.assertAlmostEqual(second['enter_s'], S(30000))
        self.assertIsNone(second['leave_s'])
        self.assertTrue(second['completed_within_15s'])

    def test_완주한_뒤에_시작한_진입은_세지_않는다(self):
        r = self.score(truth_fn=self.rooms, t_on_ms=2000, t_done_ms=12000, end_ms=40000)
        er = r['exit_room']
        self.assertEqual((er['exit_room_entries'], er['completed_within_15s']), (1, 1))
        (only,) = er['entries']
        self.assertAlmostEqual(only['enter_s'], S(4000))
        self.assertTrue(only['completed_within_15s'])

    def test_들어간_뒤_15초가_넘어_완주하면_바로_완주가_아니다(self):
        def rooms(ms):
            return 0.0, 0.0, 90.0, 1 if ms >= 4000 else 0
        within = lambda done: self.score(name=f'n{done}', truth_fn=rooms, t_on_ms=2000, t_done_ms=done,
                                         end_ms=25000)['exit_room']['entries'][0]['completed_within_15s']
        self.assertTrue(within(19000))         # 정확히 15 s
        self.assertFalse(within(19001))        # 15.001 s

    def test_단말기를_켤_때_이미_출구_방_안이면_켠_시각부터_센다(self):
        def rooms(ms):
            return 0.0, 0.0, 90.0, 1 if ms < 3000 else 0
        r = self.score(truth_fn=rooms, t_on_ms=2000, t_done_ms=2500)
        (entry,) = r['exit_room']['entries']
        self.assertTrue(entry['at_terminal_on'])
        self.assertAlmostEqual(entry['enter_s'], S(2000))
        self.assertAlmostEqual(entry['leave_s'], S(3000))
        self.assertTrue(entry['completed_within_15s'])

    def test_단말기를_안_켰으면_진입은_없다(self):
        r = self.score(truth_fn=self.rooms, end_ms=40000)
        self.assertEqual((r['exit_room']['entries'], r['exit_room']['exit_room_entries']), ([], 0))


class ScoreLiveLandmarkTest(LiveTestCase):
    def known(self, kind='exit', **kw):
        return self.score(**kw)['landmarks'][kind]['known_at_terminal_on']

    def test_단말기_전에_frames_3_이상으로_본_표지는_안_것이다(self):
        self.assertTrue(self.known(t_on_ms=1000, events=[seen_ev(400, frames=3)]))

    def test_frames가_모자라면_모른다(self):
        self.assertFalse(self.known(t_on_ms=1000, events=[seen_ev(400, frames=2)]))

    def test_단말기_뒤에만_봤으면_모른다(self):
        self.assertFalse(self.known(t_on_ms=1000, events=[seen_ev(1500, frames=9)]))

    def test_단말기를_안_켰으면_모른다(self):
        self.assertFalse(self.known(events=[seen_ev(400, frames=9)]))

    def test_종류별로_처음_본_시각과_사건_수를_센다(self):
        r = self.score(t_on_ms=1000, events=[seen_ev(700, frames=1), seen_ev(400, frames=3), seen_ev(900, 'terminal', frames=5)])
        lm = r['landmarks']
        self.assertAlmostEqual(lm['exit']['first_seen_s'], S(400))
        self.assertEqual((lm['exit']['seen_events'], lm['exit']['known_at_terminal_on']), (2, True))
        self.assertAlmostEqual(lm['terminal']['first_seen_s'], S(900))
        self.assertEqual((lm['terminal']['seen_events'], lm['terminal']['known_at_terminal_on']), (1, True))
        r = self.score(name='b', events=[])
        self.assertEqual(r['landmarks']['exit'], {'first_seen_s': None, 'seen_events': 0, 'known_at_terminal_on': False})

    def test_표지_위치_오차는_돌고_옮겨진_추정_좌표계를_정답_좌표계로_옮겨_잰다(self):
        # 정답: (0, 0) yaw 90에 가만히 서서 출구 (8.5, 0). 추정 좌표계는 yaw 0이고 첫 자세 (5, -3)이 정답 첫 자세에 대응한다(회전 +90도:
        # 추정의 앞 +z = 정답의 +x, 추정의 오른쪽 +x = 정답의 -z). 추정 위치는 500 ms 뒤 (5, -2)로 1 m 앞으로 옮겨 있다.
        # 단말기(1000 ms) 직전의 마지막 표지(800 ms)가 추정 좌표 (6, 6.5)다.
        #   abs: 정답 좌표계로 옮기면 (0 + 9.5, 0 - 1) = (9.5, -1), 출구 (8.5, 0)과의 거리 sqrt(2).
        #   rel: 추정 자세 (5, -2, yaw 0)에서 표지까지 (1, 8.5) -> (오른쪽 1, 앞 8.5). 정답 자세에서 정답 출구까지 (0, 8.5).
        #        차 (1, 0)이라 rel_m 1.
        events = [seen_ev(500, x=99.0, z=99.0), seen_ev(800, cause='new', x=6.0, z=6.5), seen_ev(1500, x=-50.0, z=-50.0)]
        r = self.score(header=EXIT85, t_on_ms=1000, events=events,
                       est_fn=lambda ms: (5.0, -3.0, 0.0) if ms < 500 else (5.0, -2.0, 0.0))
        err = r['landmark_err_m']
        self.assertAlmostEqual(err['abs_m'], 2 ** 0.5, places=6)
        self.assertAlmostEqual(err['rel_m'], 1.0, places=6)
        self.assertAlmostEqual(err['rel_right_m'], 1.0, places=6)
        self.assertAlmostEqual(err['rel_fwd_m'], 0.0, places=6)
        self.assertAlmostEqual(err['seen_s'], S(800))

    def test_단말기_전에_본_출구_표지가_없으면_오차는_None이다(self):
        self.assertIsNone(self.score(header=EXIT85, t_on_ms=1000, events=[seen_ev(1500)])['landmark_err_m'])
        self.assertIsNone(self.score(name='b', header=EXIT85, events=[seen_ev(500)])['landmark_err_m'])


class ScoreLiveFalseLandmarkTest(LiveTestCase):
    def test_판이_벽_너머인_시각에_정해진_위치는_오탐이다(self):
        r = self.score(truth_fn=lambda ms: NONE_POSE,
                       events=[seen_ev(1000, cause='new'), seen_ev(1200, cause='moved'), seen_ev(1400, cause='seen'),
                               seen_ev(1600, 'terminal', cause='new')])
        fl = r['false_landmarks']
        self.assertEqual((fl['events'], fl['false_set'], fl['visible']), (2, 2, 0))
        self.assertEqual(len(fl['false_set_s']), 2)
        self.assertAlmostEqual(fl['false_set_s'][0], S(1000))

    def test_판이_보이는_시각의_표지는_오탐이_아니다(self):
        fl = self.score(truth_fn=lambda ms: SEEN_POSE, events=[seen_ev(1000, cause='new')])['false_landmarks']
        self.assertEqual((fl['events'], fl['false_set'], fl['visible']), (1, 0, 1))

    def test_앞뒤_150ms_안에_보이는_자세가_있으면_오탐이_아니다(self):
        # 사건 1000 ms. 1150 ms부터 보이는 자세(정확히 +150 ms)면 오탐이 아니고, 1200 ms부터면(+200 ms) 오탐이다
        def seen_from(ms0):
            return lambda ms: SEEN_POSE if ms >= ms0 else NONE_POSE
        fl = self.score(name='a', truth_fn=seen_from(1150), events=[seen_ev(1000, cause='new')])['false_landmarks']
        self.assertEqual((fl['false_set'], fl['window_visible']), (0, 1))
        fl = self.score(name='b', truth_fn=seen_from(1200), events=[seen_ev(1000, cause='new')])['false_landmarks']
        self.assertEqual((fl['false_set'], fl['window_visible']), (1, 0))

    def test_앞쪽_150ms_안에_보이는_자세가_있어도_오탐이_아니다(self):
        fl = self.score(truth_fn=lambda ms: NONE_POSE if ms > 850 else SEEN_POSE,      # 850 ms(-150 ms)까지 보이는 자세
                        events=[seen_ev(1000, cause='new')])['false_landmarks']
        self.assertEqual((fl['false_set'], fl['window_visible']), (0, 1))

    def test_회전_중인_시각의_표지는_따로_센다(self):
        fl = self.score(truth_fn=lambda ms: (0.0, 4.5, 90.0 + ms * 0.1, 0),
                        events=[seen_ev(1000, cause='new')])['false_landmarks']
        self.assertEqual((fl['false_set'], fl['turning_excluded']), (0, 1))

    def test_정답_로그_밖의_시각은_따로_센다(self):
        fl = self.score(truth_fn=lambda ms: NONE_POSE, events=[seen_ev(-990, cause='new')])['false_landmarks']
        self.assertEqual((fl['false_set'], fl['out_of_track']), (0, 1))


class ScoreLiveFalseTerminalTest(LiveTestCase):
    """단말기 landmark_seen도 정답 시야로 가른다. OPEN 헤더의 단말기 화면은 (12, -5.09)에서 +z를 본다(TargetTruthTest 참고)."""
    TERM_NONE_POSE = (12.0, 3.0, 0.0, 1)       # 방 1에서 +z를 본다: 단말기 화면이 등 뒤라 촘촘한 격자로도 안 보인다
    TERM_SEEN_POSE = (12.0, 0.0, 180.0, 1)     # 방 1 중심에서 -z를 본다: 화면 표본점 15개가 모두 보인다

    def setUp(self):
        super().setUp()
        from agent.world.gamecard import GameCard
        d = json.loads(json.dumps(self.card_dict))
        d['perception']['landmarks']['terminal'] = {'hsv_lo': [85, 150, 80], 'hsv_hi': [100, 255, 255],
                                                    'min_area': 0.0003, 'height_m': 1.0}
        self.term_card = GameCard.from_dict(d)

    def score_term(self, name='a', card=None, **kw):
        sess, truth = self.live(name, **kw)
        return landmark_eval.score_live(sess, truth, card or self.term_card)

    def test_단말기가_안_보이는_시각에_정해진_위치는_단말기_쪽_오탐이고_출구_쪽에는_안_들어간다(self):
        r = self.score_term(truth_fn=lambda ms: self.TERM_NONE_POSE,
                            events=[seen_ev(1000, 'terminal', cause='new'), seen_ev(1200, 'terminal', cause='moved'),
                                    seen_ev(1400, 'terminal', cause='seen')])
        ft = r['false_landmarks_terminal']
        self.assertEqual((ft['events'], ft['false_set'], ft['visible']), (2, 2, 0))
        self.assertEqual(len(ft['false_set_s']), 2)
        self.assertAlmostEqual(ft['false_set_s'][0], S(1000))
        self.assertEqual(r['false_landmarks']['events'], 0)
        self.assertEqual(r['false_landmarks']['false_set'], 0)

    def test_단말기가_보이는_시각의_표지는_visible로_센다(self):
        ft = self.score_term(truth_fn=lambda ms: self.TERM_SEEN_POSE,
                             events=[seen_ev(1000, 'terminal', cause='new')])['false_landmarks_terminal']
        self.assertEqual((ft['events'], ft['false_set'], ft['visible']), (1, 0, 1))

    def test_단말기_사건이_있어도_출구_쪽_값은_그대로다(self):
        exit_events = [seen_ev(1000, cause='new'), seen_ev(1200, cause='moved')]
        term_events = [seen_ev(1100, 'terminal', cause='new'), seen_ev(1300, 'terminal', cause='moved')]
        plain = self.score_term(name='a', truth_fn=lambda ms: self.TERM_NONE_POSE, events=exit_events)
        mixed = self.score_term(name='b', truth_fn=lambda ms: self.TERM_NONE_POSE, events=exit_events + term_events)
        self.assertEqual(mixed['false_landmarks'], plain['false_landmarks'])
        self.assertEqual(mixed['false_landmarks_terminal']['false_set'], 2)

    def test_evaluate_live는_단말기_오탐을_따로_더하고_게이트에는_넣지_않는다(self):
        done = {'t_on_ms': 1000, 't_done_ms': 2500}
        miss = {'t_on_ms': 1000}
        events = [seen_ev(1000, 'terminal', cause='new')]
        specs = [{**s, 'truth_fn': lambda ms: self.TERM_NONE_POSE, 'events': events} for s in [done] * 2 + [miss] * 3]
        pairs = [self.live(f'r{i}', **spec) for i, spec in enumerate(specs)]
        r = landmark_eval.evaluate_live(pairs, self.term_card)
        self.assertEqual((r['false_landmarks_terminal']['events'], r['false_landmarks_terminal']['false_set']), (5, 5))
        self.assertEqual((r['false_landmarks']['events'], r['false_landmarks']['false_set']), (0, 0))
        self.assertEqual((r['valid_runs'], r['completed']), (5, 2))
        self.assertFalse(r['gate_pass'])                    # 완주 2회라 미달 그대로(오탐 집계는 판정에 쓰지 않는다)

    def test_단말기_사건이_없거나_카드에_단말기_규칙이_없으면_0이다(self):
        ft = self.score_term(name='a', truth_fn=lambda ms: self.TERM_NONE_POSE,
                             events=[seen_ev(1000, cause='new')])['false_landmarks_terminal']
        self.assertEqual({k: v for k, v in ft.items() if k != 'false_set_s'}, {k: 0 for k in ft if k != 'false_set_s'})
        self.assertEqual(ft['false_set_s'], [])
        ft = self.score_term(name='b', card=self.card, truth_fn=lambda ms: self.TERM_NONE_POSE,
                             events=[seen_ev(1000, 'terminal', cause='new')])['false_landmarks_terminal']
        self.assertEqual((ft['events'], ft['false_set']), (0, 0))

    def test_live_요약_줄에_출구와_단말기_오탐_수가_붙는다(self):
        res = {'valid_runs': 5, 'runs': 5, 'completed': 3, 'gate_pass': True,
               'false_landmarks': {'false_set': 4}, 'false_landmarks_terminal': {'false_set': 2}}
        line = landmark_eval._live_line(res)
        self.assertTrue(line.startswith('유효 5/5회, 완주 3회, 게이트 통과'))
        self.assertTrue(line.endswith('출구 오탐 표지 4건, 단말기 오탐 표지 2건'))


class ScoreLiveGotoTest(LiveTestCase):
    def test_goto_시작과_끝을_짝지어_결과별로_센다(self):
        events = [ev(1000, 'goto_start', kind='exit', x=1.0, z=2.0, dist=12.0, heading=10.0),
                  ev(4000, 'goto_end', kind='exit', result='arrived', ms=3000, dist=0.8),
                  ev(5000, 'goto_end', kind='exit', result='failed', ms=10, dist=3.0),         # 시작 없는 끝은 버린다
                  ev(6000, 'goto_start', kind='exit', x=1.0, z=2.0, dist=9.0, heading=0.0),    # 끝 없이 다음 시작이 왔다
                  ev(8000, 'goto_start', kind='exit', x=1.0, z=2.0, dist=7.0, heading=0.0),
                  ev(12000, 'goto_end', kind='exit', result='timeout', ms=4000, dist=2.5),
                  ev(20000, 'goto_start', kind='terminal', x=1.0, z=2.0, dist=4.0, heading=0.0)]   # 로그가 끝났다
        g = self.score(events=events, end_ms=21000)['goto']
        self.assertEqual(g['attempts'][0], {'kind': 'exit', 'start_s': S(1000), 'ms': 3000, 'result': 'arrived',
                                            'dist_start': 12.0, 'dist_end': 0.8})
        self.assertEqual([a['result'] for a in g['attempts']], ['arrived', 'unfinished', 'timeout', 'unfinished'])
        self.assertEqual(g['attempts'][1]['ms'], None)
        self.assertEqual(g['attempts'][1]['dist_end'], None)
        self.assertEqual(g['attempts'][1]['dist_start'], 9.0)
        self.assertEqual(g['attempts'][3]['kind'], 'terminal')
        self.assertEqual(g['counts'], {'arrived': 1, 'no_cue': 0, 'timeout': 1, 'failed': 0, 'halted': 0, 'unfinished': 2})

    def test_goto가_없으면_모두_0이다(self):
        g = self.score()['goto']
        self.assertEqual(g['attempts'], [])
        self.assertEqual(sum(g['counts'].values()), 0)


class ScoreLiveReachedTest(LiveTestCase):
    @staticmethod
    def walk(ms):
        return 0.0, 0.0, 90.0, 3 if ms < 5000 else 2 if ms < 8000 else 0

    def test_표지를_알던_실행은_출구_방_이웃에_닿기까지_걸린_초를_낸다(self):
        r = self.score(header=HEADER_CHAIN, truth_fn=self.walk, t_on_ms=2000, end_ms=10000, events=[seen_ev(1000, frames=3)])
        self.assertAlmostEqual(r['reached_exit_side_s'], 6.0)        # 방 0에 든 8000 ms - 단말기 2000 ms

    def test_표지를_몰랐으면_None이다(self):
        r = self.score(header=HEADER_CHAIN, truth_fn=self.walk, t_on_ms=2000, end_ms=10000,
                       events=[seen_ev(1000, frames=2)])
        self.assertIsNone(r['reached_exit_side_s'])

    def test_닿지_못하면_None이고_이미_이웃_방이면_0이다(self):
        events = [seen_ev(1000, frames=3)]
        r = self.score(name='a', header=HEADER_CHAIN, truth_fn=lambda ms: (0.0, 0.0, 90.0, 3), t_on_ms=2000, events=events)
        self.assertIsNone(r['reached_exit_side_s'])
        r = self.score(name='b', header=HEADER_CHAIN, truth_fn=lambda ms: (0.0, 0.0, 90.0, 0), t_on_ms=2000, events=events)
        self.assertEqual(r['reached_exit_side_s'], 0.0)


class EvaluateLiveTest(LiveTestCase):
    DONE = {'t_on_ms': 1000, 't_done_ms': 2500}
    MISS = {'t_on_ms': 1000}

    def evaluate(self, specs, **kw):
        pairs = [self.live(f'r{i}', **spec) for i, spec in enumerate(specs)]
        return landmark_eval.evaluate_live(pairs, self.card, **kw)

    def test_완주_3_5는_통과다(self):
        r = self.evaluate([self.DONE] * 3 + [self.MISS] * 2)
        self.assertEqual((r['runs'], r['valid_runs'], r['completed']), (5, 5, 3))
        self.assertTrue(r['gate_pass'])
        self.assertEqual(r['completed_wilson'], list(landmark_eval.map_eval.wilson(3, 5)))
        self.assertEqual(r['complete_s'], [S(2500)] * 3)
        self.assertEqual(r['terminal_on'], {'runs': 5, 'median_s': S(1000)})
        self.assertEqual(r['invalid'], [])

    def test_완주_2_5는_통과하지_못한다(self):
        r = self.evaluate([self.DONE] * 2 + [self.MISS] * 3)
        self.assertEqual(r['completed'], 2)
        self.assertFalse(r['gate_pass'])

    def test_유효_실행이_4회면_완주가_3회여도_통과하지_못한다(self):
        r = self.evaluate([self.DONE] * 3 + [self.MISS])
        self.assertEqual((r['valid_runs'], r['completed']), (4, 3))
        self.assertFalse(r['gate_pass'])

    def test_무효_실행은_합에서_빠지고_이유가_남는다(self):
        bad = {**self.DONE, 'summary': {**SUMMARY_OK, 'capture': {'frames': 100, 'grabbed': 10}}}
        r = self.evaluate([self.DONE] * 3 + [self.MISS] * 2 + [bad])
        self.assertEqual((r['runs'], r['valid_runs'], r['completed']), (6, 5, 3))     # 무효 실행의 완주는 세지 않는다
        self.assertTrue(r['gate_pass'])
        self.assertEqual(len(r['results']), 6)
        self.assertEqual([i['name'] for i in r['invalid']], ['r5/sess'])
        self.assertIn('capture_fresh', r['invalid'][0]['reasons'][0])

    def test_timeline이_없는_세션은_무효로_남는다(self):
        pairs = [self.live('r0', **self.DONE), self.live('r1', **self.DONE)]
        (pairs[1][0] / 'timeline.jsonl').unlink()
        r = landmark_eval.evaluate_live(pairs, self.card)
        self.assertEqual((r['runs'], r['valid_runs'], r['completed']), (2, 1, 1))
        self.assertEqual(r['invalid'][0]['name'], 'r1/sess')
        self.assertIn('timeline.jsonl', r['invalid'][0]['reasons'][0])

    def test_합은_유효_실행들의_값을_더한다(self):
        a = {**self.DONE, 'events': [seen_ev(300, frames=3), ev(500, 'goto_start', kind='exit', dist=5.0),
                                     ev(900, 'goto_end', kind='exit', result='arrived', ms=400, dist=0.5)],
             'truth_fn': lambda ms: (0.0, 0.0, 90.0, 0 if ms < 1500 else 1)}
        b = {**self.MISS, 'truth_fn': lambda ms: (0.0, 0.0, 90.0, 0 if ms < 1500 else 1)}
        c = {'truth_fn': lambda ms: NONE_POSE, 'events': [seen_ev(1000, cause='new')]}
        r = self.evaluate([a, b, c])
        self.assertEqual(r['known_at_terminal_on'], {'exit': 1, 'terminal': 0})
        self.assertEqual(r['exit_room_entries'], {'entries': 2, 'completed_within_15s': 1, 'ratio': 0.5})
        self.assertEqual(r['goto']['arrived'], 1)
        self.assertEqual((r['false_landmarks']['events'], r['false_landmarks']['false_set']), (1, 1))
        self.assertEqual(r['reached_exit_side'], {'known_runs': 1, 'within_120s': 1})
        self.assertEqual(r['terminal_on']['runs'], 2)


class LiveCliTest(LiveTestCase):
    def run_cli(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = landmark_eval.main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_live는_out에만_쓰고_표준_출력에는_한_줄_요약만_낸다(self):
        sess, truth = self.live('a', t_on_ms=1000, t_done_ms=2500)
        out = self.tmp / 'res' / 'live.json'
        code, stdout, _ = self.run_cli(['live', f'{sess}:{truth}', '--card', str(self.card_path), '--limit-s', '3',
                                        '--out', str(out)])
        self.assertEqual(code, 0)
        self.assertEqual(len(stdout.strip().splitlines()), 1)
        self.assertNotIn('"results"', stdout)
        self.assertIn('유효 1/1', stdout)
        saved = json.loads(out.read_text(encoding='utf-8'))
        self.assertEqual((saved['limit_s'], saved['valid_runs'], saved['completed'], saved['gate_pass']), (3.0, 1, 0, False))
        self.assertEqual(len(saved['results']), 1)

    def test_out이_없으면_전체_JSON을_찍는다(self):
        sess, truth = self.live('a', t_on_ms=1000, t_done_ms=2500)
        code, stdout, _ = self.run_cli(['live', f'{sess}:{truth}', '--card', str(self.card_path)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(stdout)['completed'], 1)

    def test_잘못된_인자는_오류_코드를_낸다(self):
        code, _, err = self.run_cli(['live', 'nowhere:nothing', '--card', str(self.card_path)])
        self.assertEqual(code, 2)
        self.assertIn('오류', err)
        sess, truth = self.live('a')
        code, _, err = self.run_cli(['live', f'{sess}:{truth}', '--card', 'no_such_game'])
        self.assertEqual(code, 2)


if __name__ == '__main__':
    unittest.main()
