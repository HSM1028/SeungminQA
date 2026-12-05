"""perception.depth 단위 시험. torch 없이 돈다. 가짜 모델·가짜 소스·가짜 시계로 step()을 직접 부른다."""
import ast
import contextlib
import inspect
import json
import os
import subprocess
import sys
import threading
import time
import types
import unittest
from unittest import mock

import numpy as np

try:
    import torch
except ImportError:  # torch가 없으면 ViewPost 시험만 건너뛴다
    torch = None

from agent.contracts import Blackboard, Frame
from agent.perception import depth
from agent.perception.depth import (COVER_MIN, CUE_FUTURE_TOL_MS, CUE_MAX_AGE_MS, FRONT_BLOCK, FRONT_OPEN, GRID, LOOK_SETTLE_MS,
                                    RING_BIN_DEG, RING_MAX_AGE_MS, RING_MOVE_MAX_MS, DepthPerception, DepthRing,
                                    DepthUnavailable, ViewPost, column_cues, cover_cues, cues_from_grid, depth_cues,
                                    front_score, grid_from_disparity, input_size, strips_from_disparity)

H, W = 100, 200


class FakeClock:
    def __init__(self):
        self.now_ms = 0

    def __call__(self):
        return int(self.now_ms * 1_000_000)


class FakeSource:
    def __init__(self):
        self.frame = None

    def put(self, frame_id, t_ns=0):
        self.frame = Frame(frame_id, t_ns, np.zeros((H, W, 3), dtype=np.uint8))

    def latest(self):
        return self.frame


def left_far_disp(h=60, w=160):
    """왼쪽 절반이 멀고(작은 값) 오른쪽 절반이 가까운(큰 값) 역깊이."""
    d = np.full((h, w), 10.0)
    d[:, :w // 2] = 2.0
    return d


class FakeModel:
    """정해 둔 역깊이 배열을 돌려준다. 받은 이미지 모양과 호출 수를 기록한다."""

    def __init__(self, disp=None, clock=None, cost_ms=0):
        self.disp = left_far_disp() if disp is None else disp
        self.clock = clock
        self.cost_ms = cost_ms
        self.calls = 0
        self.shapes = []
        self.fail = None

    def infer(self, image):
        self.calls += 1
        self.shapes.append(image.shape)
        if self.clock is not None:
            self.clock.now_ms += self.cost_ms
        if self.fail is not None:
            raise self.fail
        return self.disp


class Rig:
    def __init__(self, model=None, **kw):
        self.clock = FakeClock()
        self.source = FakeSource()
        self.bb = Blackboard()
        self.events = []
        self.model = model if model is not None else FakeModel(clock=self.clock)
        self.dp = DepthPerception(self.source, self.bb, model=self.model, clock=self.clock,
                                  emit=lambda s, k, d: self.events.append((s, k, dict(d))), **kw)


class TestStripsFromDisparity(unittest.TestCase):
    def test_far_left_gives_larger_left_strips(self):
        s = strips_from_disparity(left_far_disp(), strips=16)
        self.assertGreater(min(s[:8]), max(s[8:]))

    def test_length_and_range(self):
        rng = np.random.default_rng(0)
        for n in (4, 8, 16):
            s = strips_from_disparity(rng.random((90, 160)) * 20, strips=n)
            self.assertEqual(len(s), n)
            self.assertTrue(all(isinstance(v, float) and 0.0 <= v <= 1.0 for v in s))

    def test_uniform_is_all_near_zero(self):
        s = strips_from_disparity(np.full((90, 160), 5.0), strips=16)
        self.assertTrue(all(v < 1e-3 for v in s))

    def test_zero_ref_does_not_raise(self):
        d = np.zeros((90, 160))
        d[:, :80] = 3.0
        s = strips_from_disparity(d, strips=16)
        self.assertEqual(len(s), 16)
        self.assertTrue(all(0.0 <= v <= 1.0 for v in s))
        self.assertEqual(len(strips_from_disparity(np.zeros((90, 160)), strips=16)), 16)

    def test_nan_does_not_raise(self):
        d = left_far_disp()
        d[10:20, :] = np.nan
        d[50:55, 100:110] = np.inf
        s = strips_from_disparity(d, strips=16)
        self.assertTrue(all(np.isfinite(v) and 0.0 <= v <= 1.0 for v in s))

    def test_tiny_array_does_not_raise(self):
        self.assertEqual(len(strips_from_disparity(np.ones((3, 5)), strips=16)), 16)

    def test_top_and_bottom_bands_are_ignored(self):
        d = np.full((100, 160), 10.0)
        d[:10, :] = 0.5                    # 맨 위 12 % 안(안내 상자 자리)의 아주 먼 값
        s = strips_from_disparity(d, strips=8)
        self.assertTrue(all(v < 1e-3 for v in s))


class TestGridFromDisparity(unittest.TestCase):
    def test_shape_rows_then_columns(self):
        g = grid_from_disparity(np.ones((90, 160)), cols=16, rows=9)
        self.assertEqual(len(g), 9)
        self.assertTrue(all(len(row) == 16 for row in g))
        self.assertTrue(all(type(v) is float for row in g for v in row))

    def test_uniform_is_one_and_far_left_is_small(self):
        self.assertTrue(all(v == 1.0 for row in grid_from_disparity(np.full((90, 160), 5.0)) for v in row))
        d = np.full((90, 160), 10.0)
        d[:, :40] = 2.0                      # 왼쪽 4분의 1이 멀다(ref는 아래 가운데 10)
        g = grid_from_disparity(d, cols=4, rows=2)
        self.assertTrue(all(row == [0.2, 1.0, 1.0, 1.0] for row in g))

    def test_near_object_is_above_one(self):
        d = np.full((90, 160), 4.0)
        d[:, :40] = 12.0                     # 왼쪽 벽(밴 옆면)이 발밑 바닥보다 가깝다
        g = grid_from_disparity(d, cols=4, rows=3)
        self.assertTrue(all(row[0] == 3.0 and row[1] == 1.0 for row in g))

    def test_bad_values_do_not_raise(self):
        d = left_far_disp()
        d[10:20, :] = np.nan
        d[50:55, 100:110] = np.inf
        g = grid_from_disparity(d)
        self.assertTrue(all(np.isfinite(v) and v >= 0.0 for row in g for v in row))
        self.assertEqual(len(grid_from_disparity(np.zeros((90, 160)))), GRID[1])
        self.assertTrue(all(v == 0.0 for row in grid_from_disparity(np.full((90, 160), -3.0)) for v in row))
        d = np.full((90, 160), 5.0)
        d[70:, 50:110] = 0.0                 # 아래 가운데(ref)가 0이고 나머지는 양수
        self.assertTrue(all(0.0 <= v <= depth.GRID_MAX for row in grid_from_disparity(d) for v in row))
        self.assertEqual(max(max(row) for row in grid_from_disparity(d)), depth.GRID_MAX)
        self.assertEqual(len(grid_from_disparity(np.ones((3, 5)), cols=16, rows=9)), 9)


def row_grid(row, rows=9):
    """가운데 행(rows // 2)만 row이고 나머지 행은 막힘·트임과 무관한 값(5.0)인 grid."""
    g = [[5.0] * len(row) for _ in range(rows)]
    g[rows // 2] = list(row)
    return g


class TestFrontScore(unittest.TestCase):
    def test_is_the_max_of_the_middle_columns_of_the_middle_row(self):
        row = [0.2] * 16
        row[5], row[6], row[9], row[10] = 3.0, 0.45, 0.8, 4.0          # 6~9열만 본다
        score = front_score(row_grid(row))
        self.assertEqual(score, 0.8)
        self.assertIs(type(score), float)
        self.assertEqual(FRONT_OPEN, 0.5)

    def test_cues_from_grid_uses_it(self):
        for v in (0.0, 0.3, 0.59, 0.6, 1.4):
            g = row_grid([v] * 16)
            self.assertEqual(cues_from_grid(g)['front_blocked'], front_score(g) >= FRONT_BLOCK)

    def test_small_grids_and_bad_grids(self):
        self.assertEqual(front_score([[0.1, 0.9, 0.5]]), 0.9)
        self.assertEqual(front_score([[0.3]]), 0.3)
        for bad in (None, [], [[]], 5):
            with self.subTest(bad=bad), self.assertRaises((TypeError, ValueError, IndexError)):
                front_score(bad)


class TestCuesFromGrid(unittest.TestCase):
    def test_front_blocked_uses_the_middle_columns_of_the_middle_row(self):
        for v, blocked in ((0.7, True), (FRONT_BLOCK, True), (0.59, False)):
            for col in (6, 7, 8, 9):
                with self.subTest(v=v, col=col):
                    row = [0.2] * 16
                    row[col] = v
                    self.assertIs(cues_from_grid(row_grid(row))['front_blocked'], blocked)

    def test_front_blocked_ignores_other_columns_and_rows(self):
        row = [0.2] * 16
        for col in (0, 5, 10, 15):
            row[col] = 3.0                      # 가운데 열 밖
        g = row_grid(row)
        self.assertIs(cues_from_grid(g)['front_blocked'], False)     # 다른 행의 5.0도 안 본다
        self.assertEqual(FRONT_BLOCK, 0.6)

    def test_side_open_is_one_minus_the_outer_median(self):
        row = [0.2] * 4 + [1.0] * 8 + [1.3] * 4
        cues = cues_from_grid(row_grid(row))
        self.assertEqual(cues['side_open_left'], 0.8)
        self.assertEqual(cues['side_open_right'], 0.0)             # 1 - 1.3은 0으로 자른다
        self.assertIs(type(cues['front_blocked']), bool)
        row = [0.0] * 3 + [0.9] + [0.5] * 8 + [0.3, 0.3, 0.9, 0.9]  # 중앙값은 이상치 하나에 안 흔들린다
        cues = cues_from_grid(row_grid(row))
        self.assertEqual(cues['side_open_left'], 1.0)
        self.assertEqual(cues['side_open_right'], 0.4)

    def test_side_open_is_rounded_to_three_places(self):
        row = [0.123456] * 16
        self.assertEqual(cues_from_grid(row_grid(row))['side_open_left'], 0.877)

    def test_small_grids_do_not_raise(self):
        cues = cues_from_grid([[0.1, 0.9, 0.5]])                   # 3x1: 가운데 열 1, 바깥 1열씩
        self.assertEqual(cues, {'front_blocked': True, 'side_open_left': 0.9, 'side_open_right': 0.5})
        for cols, rows in ((1, 1), (2, 2), (4, 3), (5, 4), (9, 9)):
            with self.subTest(cols=cols, rows=rows):
                cues = cues_from_grid([[0.3] * cols for _ in range(rows)])
                self.assertEqual(set(cues), {'front_blocked', 'side_open_left', 'side_open_right'})
                self.assertIs(cues['front_blocked'], False)


class TestDepthCues(unittest.TestCase):
    NOW = 5_000 * 1_000_000

    def snap(self, age_ms=100, **over):
        s = {'view': {'t_ns': self.NOW - int(age_ms * 1_000_000)}, 'front_blocked': True,
             'side_open_left': 0.25, 'side_open_right': 0.75}
        s.update(over)
        return s

    def none(self):
        return {'front_blocked': None, 'side_open_left': None, 'side_open_right': None, 'front': None}

    def test_fresh_values_are_passed_through(self):
        self.assertEqual(depth_cues(self.snap(), self.NOW),
                         {'front_blocked': True, 'side_open_left': 0.25, 'side_open_right': 0.75, 'front': None})   # grid가 없으면 front는 None
        self.assertEqual(depth_cues(self.snap(age_ms=CUE_MAX_AGE_MS), self.NOW)['side_open_left'], 0.25)   # 1000 ms는 아직 신선
        self.assertEqual(depth_cues(self.snap(front_blocked=False, side_open_left=1), self.NOW)['front_blocked'], False)
        self.assertEqual(depth_cues(self.snap(side_open_left=1), self.NOW)['side_open_left'], 1)

    def test_no_view_or_bad_view_is_all_none(self):
        self.assertEqual(depth_cues({}, self.NOW), self.none())
        for view in (None, [], 'x', {}, {'t_ns': None}, {'t_ns': 1.5e9}, {'t_ns': '1'}, {'t_ns': True}):
            with self.subTest(view=view):
                self.assertEqual(depth_cues(self.snap(view=view), self.NOW), self.none())

    def test_stale_or_future_view_is_all_none(self):
        self.assertEqual(depth_cues(self.snap(age_ms=CUE_MAX_AGE_MS + 1), self.NOW), self.none())
        self.assertEqual(depth_cues(self.snap(age_ms=-CUE_FUTURE_TOL_MS - 1), self.NOW), self.none())
        self.assertEqual(depth_cues(self.snap(age_ms=-80), self.NOW), self.none())
        self.assertEqual(depth_cues(self.snap(age_ms=1500), self.NOW, max_age_ms=2000)['front_blocked'], True)

    def test_a_view_slightly_in_the_future_is_still_fresh(self):
        want = {'front_blocked': True, 'side_open_left': 0.25, 'side_open_right': 0.75, 'front': None}
        for age_ms in (-1, -30, -CUE_FUTURE_TOL_MS):                        # 스냅샷이 틱의 now 뒤에 찍혔다
            with self.subTest(age_ms=age_ms):
                self.assertEqual(depth_cues(self.snap(age_ms=age_ms), self.NOW), want)

    def test_missing_or_mistyped_keys_are_none_each(self):
        s = self.snap()
        del s['front_blocked']
        self.assertEqual(depth_cues(s, self.NOW),
                         {'front_blocked': None, 'side_open_left': 0.25, 'side_open_right': 0.75, 'front': None})
        for bad in (1, 0, 'True', None):
            self.assertIsNone(depth_cues(self.snap(front_blocked=bad), self.NOW)['front_blocked'])
        for bad in (True, None, '0.5', float('nan'), float('inf')):
            with self.subTest(bad=bad):
                cues = depth_cues(self.snap(side_open_left=bad, side_open_right=bad), self.NOW)
                self.assertIsNone(cues['side_open_left'])
                self.assertIsNone(cues['side_open_right'])
                self.assertIs(cues['front_blocked'], True)


    def test_front_comes_from_the_fresh_view_grid(self):
        grid = row_grid([0.2] * 6 + [0.45] + [0.2] * 9)
        s = self.snap()
        s['view']['grid'] = grid
        self.assertEqual(depth_cues(s, self.NOW)['front'], 0.45)
        s = self.snap(age_ms=CUE_MAX_AGE_MS + 1)
        s['view']['grid'] = grid
        self.assertEqual(depth_cues(s, self.NOW), self.none())             # 낡으면 front도 None
        s = self.snap()
        s['view']['grid'] = grid
        del s['front_blocked']
        self.assertEqual(depth_cues(s, self.NOW)['front'], 0.45)           # bb 키와 무관하다

    def test_front_is_none_for_a_dict_shaped_grid(self):
        s = self.snap()
        s['view']['grid'] = {'a': 1}                                        # front_score가 KeyError를 던진다
        self.assertIsNone(depth_cues(s, self.NOW)['front'])
        self.assertIs(depth_cues(s, self.NOW)['front_blocked'], True)

    def test_front_is_none_for_a_missing_or_bad_grid(self):
        for grid in (None, [], [[]], 'x', [['a', 'b']], [[float('nan')] * 16], [[float('inf')] * 16]):
            with self.subTest(grid=grid):
                s = self.snap()
                s['view']['grid'] = grid
                self.assertIsNone(depth_cues(s, self.NOW)['front'])


class TestStep(unittest.TestCase):
    def test_step_writes_the_cues_with_the_view(self):
        r = Rig()
        r.source.put(1, t_ns=1_000_000_000)
        r.dp.step()
        view = r.bb.get('view')
        want = cues_from_grid(view['grid'])
        self.assertIs(want['front_blocked'], True)                  # left_far_disp: 오른쪽 절반이 가까워 가운데 열에 걸린다
        self.assertGreater(want['side_open_left'], 0.5)             # 왼쪽이 멀다
        self.assertEqual(want['side_open_right'], 0.0)
        snap = r.bb.snapshot()
        for key, value in want.items():
            self.assertEqual(snap[key], value)
        self.assertEqual(depth_cues(snap, 1_000_000_000 + 100_000_000), {**want, 'front': front_score(view['grid'])})
        self.assertEqual(set(view), {'t_ns', 'frame_id', 'strips', 'grid', 'hfov_deg'})   # view 모양은 그대로
        self.assertEqual(set(r.events[0][2]) - set(want), {'frame_id', 'strips', 'ms', 'cover_bearing_deg', 'cover_dist_rel',
                                                            'retreat_open_deg', 'retreat_open', 'depth_yaw_deg'})   # 사건 data는 깊이 신호를 함께 싣는다
        for key, value in want.items():
            self.assertEqual(r.events[0][2][key], value)

    def test_blackboard_format(self):
        r = Rig(hfov_deg=100.0)
        r.source.put(7, t_ns=12_345)
        out = r.dp.step()
        view = r.bb.get('view')
        self.assertEqual(set(view), {'t_ns', 'frame_id', 'strips', 'grid', 'hfov_deg'})
        self.assertEqual((len(view['grid'][0]), len(view['grid'])), GRID)
        self.assertEqual(view['grid'], grid_from_disparity(left_far_disp()))
        self.assertEqual(view['t_ns'], 12_345)
        self.assertEqual(view['frame_id'], 7)
        self.assertEqual(view['hfov_deg'], 100.0)
        self.assertEqual(len(view['strips']), 16)
        self.assertTrue(all(type(v) is float and 0.0 <= v <= 1.0 for v in view['strips']))
        self.assertIs(type(view['t_ns']), int)
        self.assertIs(type(view['frame_id']), int)
        self.assertEqual(out, view)
        self.assertGreater(min(view['strips'][:8]), max(view['strips'][8:]))

    def test_strips_count_follows_argument(self):
        r = Rig(strips=8)
        r.source.put(1)
        r.dp.step()
        self.assertEqual(len(r.bb.get('view')['strips']), 8)

    def test_model_gets_frame_image(self):
        r = Rig()
        r.source.put(1)
        r.dp.step()
        self.assertEqual(r.model.shapes, [(H, W, 3)])

    def test_view_is_replaced_whole(self):
        r = Rig()
        r.source.put(1, t_ns=1)
        r.dp.step()
        first = r.bb.get('view')
        r.source.put(2, t_ns=2)
        r.dp.step()
        second = r.bb.get('view')
        self.assertIsNot(first, second)
        self.assertEqual(first['t_ns'], 1)
        self.assertEqual(second['t_ns'], 2)

    def test_same_frame_is_skipped(self):
        r = Rig()
        r.source.put(1)
        self.assertIsNotNone(r.dp.step())
        self.assertIsNone(r.dp.step())
        self.assertEqual(r.model.calls, 1)
        r.source.put(2)
        self.assertIsNotNone(r.dp.step())
        self.assertEqual(r.dp.stats()['processed'], 2)

    def test_no_frame_does_nothing(self):
        r = Rig()
        self.assertIsNone(r.dp.step())
        self.assertIsNone(r.bb.get('view'))
        self.assertEqual(r.model.calls, 0)

    def test_model_exception_is_counted_and_next_frame_is_fine(self):
        r = Rig()
        r.model.fail = RuntimeError('모델 고장')
        r.source.put(1, t_ns=1)
        self.assertIsNone(r.dp.step())                  # 던지지 않는다
        st = r.dp.stats()
        self.assertEqual(st['errors'], 1)
        self.assertIn('RuntimeError', st['last_error'])
        self.assertTrue(st['available'])
        self.assertIsNone(r.bb.get('view'))
        r.model.fail = None
        r.source.put(2, t_ns=2)
        self.assertIsNotNone(r.dp.step())
        self.assertEqual(r.bb.get('view')['t_ns'], 2)
        self.assertEqual(r.dp.stats()['errors'], 1)

    def test_bad_disparity_is_counted(self):
        r = Rig(model=FakeModel(disp=np.zeros(5)))      # 2차원이 아니다
        r.source.put(1)
        self.assertIsNone(r.dp.step())
        self.assertEqual(r.dp.stats()['errors'], 1)

    def test_source_exception_is_counted(self):
        class Bad:
            def latest(self):
                raise RuntimeError('캡처 고장')

        r = Rig()
        r.dp._source = Bad()
        self.assertIsNone(r.dp.step())
        self.assertEqual(r.dp.stats()['errors'], 1)

    def test_unavailable_turns_off(self):
        r = Rig()
        r.model.fail = DepthUnavailable('GPU 없음')
        r.source.put(1)
        self.assertTrue(r.dp.available)
        self.assertIsNone(r.dp.step())
        self.assertFalse(r.dp.available)
        self.assertFalse(r.dp.stats()['available'])
        self.assertIn('GPU', r.dp.stats()['last_error'])
        r.model.fail = None
        r.source.put(2)
        self.assertIsNone(r.dp.step())
        self.assertEqual(r.model.calls, 1)
        self.assertIsNone(r.bb.get('view'))
        r.dp.start()
        self.assertIsNone(r.dp._thread)

    def test_time_is_measured_with_injected_clock(self):
        r = Rig()
        r.model.cost_ms = 40
        r.source.put(1)
        r.dp.step()
        self.assertEqual(r.events[0][2]['ms'], 40.0)
        st = r.dp.stats()
        self.assertEqual(st['ms_p50'], 40.0)
        self.assertEqual(st['ms_p95'], 40.0)


class TestEvents(unittest.TestCase):
    def test_event_shape(self):
        r = Rig()
        r.source.put(3)
        r.dp.step()
        self.assertEqual(len(r.events), 1)
        src, kind, data = r.events[0]
        self.assertEqual((src, kind), ('perception', 'view'))
        self.assertEqual(set(data), {'frame_id', 'strips', 'ms', 'front_blocked', 'side_open_left', 'side_open_right',
                                     'cover_bearing_deg', 'cover_dist_rel', 'retreat_open_deg', 'retreat_open',
                                     'depth_yaw_deg'})
        self.assertEqual(data['frame_id'], 3)
        self.assertEqual(len(data['strips']), 16)

    def test_event_carries_the_depth_cues_written_to_bb_without_yaw(self):
        r = Rig(model=FakeViewModel([0.0] * 16, col_grid({3: (2.0, 2.5), 8: (1.0, 1.0)})), hfov_deg=80.0)
        r.source.put(1, t_ns=ms_ns(10_000))
        r.dp.step()
        data = r.events[0][2]
        snap = r.bb.snapshot()
        for key in ('front_blocked', 'side_open_left', 'side_open_right', 'cover_bearing_deg', 'cover_dist_rel',
                    'retreat_open_deg', 'retreat_open', 'depth_yaw_deg'):
            self.assertEqual(data[key], snap[key], key)
        self.assertEqual(data['cover_bearing_deg'], -22.5)
        self.assertEqual(data['cover_dist_rel'], 0.5)
        self.assertIsNone(data['retreat_open_deg'])
        self.assertIsNone(data['retreat_open'])
        self.assertIsNone(data['depth_yaw_deg'])

    def test_event_carries_the_depth_cues_written_to_bb_with_yaw(self):
        yaw = FakeYaw((30.0, 0))
        r = Rig(model=FakeViewModel([0.0] * 16, col_grid({8: (1.0, 1.0)})), hfov_deg=80.0, yaw=yaw)
        t = ms_ns(10_000)
        r.source.put(1, t_ns=t)
        r.dp.step()
        yaw.val = (210.0, t + ms_ns(1000) - ms_ns(100))        # 프레임 100 ms 앞에 돌았다(뒤쪽 칸이 보인다)
        r.clock.now_ms = 1000                                   # 이벤트 간격(500 ms)을 넘긴다
        r.source.put(2, t_ns=t + ms_ns(1000))
        r.dp.step()
        self.assertEqual([e[2]['frame_id'] for e in r.events], [1, 2])
        data = r.events[1][2]
        snap = r.bb.snapshot()
        for key in ('front_blocked', 'side_open_left', 'side_open_right', 'cover_bearing_deg', 'cover_dist_rel',
                    'retreat_open_deg', 'retreat_open', 'depth_yaw_deg'):
            self.assertEqual(data[key], snap[key], key)
        self.assertEqual(data['cover_bearing_deg'], -175.0)
        self.assertEqual(data['retreat_open_deg'], 175.0)
        self.assertEqual(data['retreat_open'], 1.0)
        self.assertEqual(data['depth_yaw_deg'], 210.0)

    def test_events_are_throttled_to_event_hz(self):
        r = Rig(event_hz=2.0)                          # 500 ms에 한 번
        for i in range(1, 11):                         # 100 ms 간격으로 10장
            r.clock.now_ms = i * 100
            r.source.put(i)
            r.dp.step()
        self.assertEqual(r.dp.stats()['processed'], 10)
        self.assertEqual([e[2]['frame_id'] for e in r.events], [1, 6])   # 100 ms, 600 ms
        r.clock.now_ms = 1100
        r.source.put(11)
        r.dp.step()
        self.assertEqual([e[2]['frame_id'] for e in r.events], [1, 6, 11])

    def test_emit_exception_is_counted_and_view_is_written(self):
        def bad_emit(*a):
            raise RuntimeError('타임라인 고장')

        r = Rig()
        r.dp._emit = bad_emit
        r.source.put(1)
        r.dp.step()
        self.assertEqual(r.dp.stats()['errors'], 1)
        self.assertIsNotNone(r.bb.get('view'))


class TestThread(unittest.TestCase):
    def test_thread_runs_and_stops(self):
        bb = Blackboard()
        src = FakeSource()
        src.put(1, t_ns=9)
        dp = DepthPerception(src, bb, model=FakeModel(), hz=200)
        dp.start()
        try:
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and bb.get('view') is None:
                time.sleep(0.005)
        finally:
            dp.stop()
        self.assertFalse(dp._thread.is_alive())
        self.assertEqual(bb.get('view')['t_ns'], 9)

    def test_slow_first_infer_runs_in_thread_not_in_start(self):
        """첫 infer(적재 포함)는 스레드 안에서 돈다. start()는 바로 돌아온다."""
        gate = threading.Event()
        started = threading.Event()
        threads = []

        class SlowLoad:
            def infer(self, image):
                threads.append(threading.current_thread())
                started.set()
                gate.wait(2.0)                         # 적재가 오래 걸리는 모델
                return left_far_disp()

        src = FakeSource()
        src.put(1)
        dp = DepthPerception(src, Blackboard(), model=SlowLoad(), hz=100)
        t0 = time.monotonic()
        dp.start()
        try:
            self.assertLess(time.monotonic() - t0, 0.5)
            self.assertTrue(started.wait(2.0))
            self.assertIsNot(threads[0], threading.current_thread())
        finally:
            gate.set()
            dp.stop()

    def test_default_model_is_not_loaded_on_construct(self):
        dp = DepthPerception(FakeSource(), Blackboard())
        self.assertIsInstance(dp._model, depth.DepthModel)
        self.assertFalse(dp._model.loaded)

    def test_start_twice_keeps_one_thread(self):
        dp = DepthPerception(FakeSource(), Blackboard(), model=FakeModel(), hz=50)
        dp.start()
        t = dp._thread
        dp.start()
        try:
            self.assertIs(dp._thread, t)
        finally:
            dp.stop()


class TestConstruct(unittest.TestCase):
    def test_hz_must_be_positive(self):
        with self.assertRaises(ValueError):
            DepthPerception(FakeSource(), Blackboard(), model=FakeModel(), hz=0)
        with self.assertRaises(ValueError):
            DepthPerception(FakeSource(), Blackboard(), model=FakeModel(), event_hz=0)

    def test_grid_follows_argument_and_must_be_positive(self):
        r = Rig(grid=(8, 4))
        r.source.put(1)
        g = r.dp.step()['grid']
        self.assertEqual((len(g[0]), len(g)), (8, 4))
        for bad in ((0, 9), (16,), (16, 9, 1), (16, -1), (16.7, 9), ('16', 9), (True, 9), 16, None):
            with self.subTest(grid=bad), self.assertRaises(ValueError):
                DepthPerception(FakeSource(), Blackboard(), model=FakeModel(), grid=bad)
        self.assertEqual(Rig(grid=[8, 4]).dp._grid, (8, 4))          # 카드의 JSON 목록도 받는다

    def test_fp16_and_hfov_must_have_the_right_type(self):
        for kw in ({'fp16': 'false'}, {'fp16': 1}, {'hfov_deg': -5}, {'hfov_deg': 0}, {'hfov_deg': 180}, {'hfov_deg': True}):
            with self.subTest(**kw), self.assertRaises(ValueError):
                DepthPerception(FakeSource(), Blackboard(), model=FakeModel(), **kw)

    def test_fp16_reaches_the_default_model(self):
        self.assertTrue(DepthPerception(FakeSource(), Blackboard())._model._fp16)
        self.assertFalse(DepthPerception(FakeSource(), Blackboard(), fp16=False)._model._fp16)


class TestInputSize(unittest.TestCase):
    """모델 입력 크기. HF 이미지 처리기(keep_aspect_ratio, 14의 배수)와 같다. torch 없이 돈다."""

    def test_landscape_720p(self):
        self.assertEqual(input_size(720, 1280, 308), (308, 546))
        self.assertEqual(input_size(720, 1280, 252), (252, 448))
        self.assertEqual(input_size(720, 1280, 224), (224, 392))

    def test_portrait_swaps_the_axes(self):
        self.assertEqual(input_size(1280, 720, 308), (546, 308))

    def test_both_sides_are_multiples_of_14(self):
        for h, w in ((720, 1280), (1080, 1920), (600, 800), (101, 333)):
            th, tw = input_size(h, w, 308)
            self.assertEqual((th % 14, tw % 14), (0, 0))

    def test_tiny_values_stay_at_least_14(self):
        self.assertEqual(input_size(10, 10, 1), (14, 14))
        self.assertEqual(input_size(10, 1000, 1), (14, 98))     # 짧은 변만 최소로 오르고 긴 변은 비율대로(1000*0.1=100 -> 98)
        self.assertEqual(input_size(100, 200, 5), (14, 14))


class TestNoEagerTorch(unittest.TestCase):
    def test_no_module_level_torch_import(self):
        """torch·transformers 가져오기는 함수·메서드 안에만 있다(모듈 최상단에 없다)."""
        tree = ast.parse(inspect.getsource(depth))
        heavy = ('torch', 'transformers')
        for node in tree.body:
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or '']
            else:
                continue
            for n in names:
                self.assertNotIn(n.split('.')[0], heavy, f'모듈 최상단에서 {n}을 가져온다')

    def test_importing_depth_does_not_import_torch(self):
        """agent.perception.depth를 가져오는 것만으로는 torch가 올라오지 않는다(새 프로세스에서 sys.modules를 본다)."""
        qa_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        code = ('import sys; sys.path.insert(0, sys.argv[1]); import agent.perception.depth; '
                'sys.exit(1 if "torch" in sys.modules or "transformers" in sys.modules else 0)')
        done = subprocess.run([sys.executable, '-c', code, qa_root], capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 0, done.stderr)


class FakeViewModel:
    """infer_view만 있는 가짜 모델. infer는 불리면 안 된다. 받은 인자를 기록한다."""

    def __init__(self, strips, grid):
        self.strips = strips
        self.grid = grid
        self.view_calls = []
        self.fail = None

    def infer(self, image):
        raise AssertionError('infer_view가 있으면 infer는 쓰지 않는다')

    def infer_view(self, image, strips, cols, rows):
        self.view_calls.append((image.shape, strips, cols, rows))
        if self.fail is not None:
            raise self.fail
        return list(self.strips), [list(r) for r in self.grid]


class TestStepInferView(unittest.TestCase):
    def test_step_uses_infer_view_when_the_model_has_it(self):
        grid = [[0.0] * 5 for _ in range(3)]
        grid[1] = [0.0, 0.1, 0.9, 0.1, 0.0]           # 가운데 행 가운데 열이 가깝다
        model = FakeViewModel([0.1, 0.2, 0.3, 0.4], grid)
        r = Rig(model=model, strips=4, grid=(5, 3))
        r.source.put(3, t_ns=5)
        out = r.dp.step()
        self.assertEqual(model.view_calls, [((H, W, 3), 4, 5, 3)])
        view = r.bb.get('view')
        self.assertEqual(out, view)
        self.assertEqual(view['strips'], [0.1, 0.2, 0.3, 0.4])
        self.assertEqual(view['grid'], grid)
        self.assertEqual(set(view), {'t_ns', 'frame_id', 'strips', 'grid', 'hfov_deg'})
        snap = r.bb.snapshot()
        for key, value in cues_from_grid(grid).items():
            self.assertEqual(snap[key], value)
        self.assertIs(snap['front_blocked'], True)
        self.assertEqual(r.dp.stats()['processed'], 1)

    def test_infer_view_unavailable_turns_the_perception_off(self):
        model = FakeViewModel([0.0], [[0.0]])
        model.fail = DepthUnavailable('GPU 없음')
        r = Rig(model=model, strips=1, grid=(1, 1))
        r.source.put(1)
        self.assertIsNone(r.dp.step())
        self.assertFalse(r.dp.available)

    def test_infer_view_error_is_counted_not_raised(self):
        model = FakeViewModel([0.0], [[0.0]])
        model.fail = RuntimeError('boom')
        r = Rig(model=model, strips=1, grid=(1, 1))
        r.source.put(1)
        self.assertIsNone(r.dp.step())
        self.assertTrue(r.dp.available)
        self.assertEqual(r.dp.stats()['errors'], 1)
        self.assertIsNone(r.bb.get('view'))

    def test_step_keeps_the_infer_path_without_infer_view(self):
        model = FakeModel()
        self.assertFalse(hasattr(model, 'infer_view'))
        r = Rig(model=model)
        r.source.put(1)
        r.dp.step()
        self.assertEqual(model.calls, 1)
        view = r.bb.get('view')
        self.assertEqual(view['strips'], strips_from_disparity(left_far_disp()))
        self.assertEqual(view['grid'], grid_from_disparity(left_far_disp()))


def _post_cases():
    """(이름, 2차원 배열) 목록. 모델 출력 크기·작고 홀수인 모양·NaN/inf·상수·전부 0·음수."""
    rng = np.random.default_rng(1234)
    cases = []
    for h, w in ((308, 546), (60, 160), (13, 5), (7, 9), (1, 1), (1, 40), (40, 1), (28, 28), (14, 98), (100, 200)):
        cases.append((f'random {h}x{w}', rng.random((h, w)) * 40.0 + 0.1))
    base = rng.random((60, 160)) * 20.0 + 0.5
    bad = base.copy()
    bad[rng.random(bad.shape) < 0.05] = np.nan
    bad[rng.random(bad.shape) < 0.03] = np.inf
    bad[rng.random(bad.shape) < 0.03] = -np.inf
    cases.append(('nan inf', bad))
    cases.append(('all nan', np.full((30, 50), np.nan)))
    cases.append(('constant', np.full((60, 160), 3.5)))
    cases.append(('all zero (ref eps)', np.zeros((60, 160))))
    cases.append(('negative', base - 12.0))
    cases.append(('bottom zero, top large', np.vstack([np.full((50, 160), 30.0), np.zeros((10, 160))])))
    cases.append(('left far right near', left_far_disp()))
    ramp = np.tile(np.linspace(0.0, 25.0, 546), (308, 1))
    cases.append(('ramp 308x546', ramp))
    return cases


@unittest.skipIf(torch is None, 'torch가 없다')
class TestViewPost(unittest.TestCase):
    """ViewPost(텐서 후처리)가 CPU 함수 strips_from_disparity·grid_from_disparity와 같은 값을 낸다. CPU torch로 돈다."""

    def check(self, name, arr, strips=16, cols=16, rows=9, dtype=None):
        arr = arr if dtype is None else arr.astype(dtype)
        post = ViewPost(arr.shape[0], arr.shape[1], strips, cols, rows)
        got_strips, got_grid = post(torch.from_numpy(np.ascontiguousarray(arr)))
        want_strips = strips_from_disparity(arr, strips)
        want_grid = grid_from_disparity(arr, cols, rows)
        self.assertEqual(len(got_strips), strips, name)
        self.assertEqual((len(got_grid), len(got_grid[0])), (rows, cols), name)
        self.assertTrue(all(type(v) is float for v in got_strips), name)
        self.assertEqual(got_strips, want_strips, name)
        self.assertEqual(got_grid, want_grid, name)

    def test_matches_the_cpu_functions_float64(self):
        for name, arr in _post_cases():
            with self.subTest(name):
                self.check(name, arr)

    def test_matches_the_cpu_functions_float32_like_the_model_output(self):
        for name, arr in _post_cases():
            with self.subTest(name):
                self.check(name, arr, dtype=np.float32)

    def test_other_strip_and_grid_sizes(self):
        for name, arr in _post_cases()[:3]:
            for strips, cols, rows in ((1, 1, 1), (5, 4, 3), (7, 16, 9), (20, 3, 12)):
                with self.subTest(f'{name} {strips} {cols}x{rows}'):
                    self.check(name, arr, strips, cols, rows)

    def test_all_zero_uses_the_eps_reference(self):
        post = ViewPost(30, 50, 4, 5, 3)
        strips, grid = post(torch.zeros(30, 50))
        self.assertEqual(strips, [1.0] * 4)             # q05 0, ref eps -> 1 - 0 = 1
        self.assertEqual(grid, [[0.0] * 5] * 3)

    def test_grid_is_clipped_and_rounded(self):
        arr = np.full((60, 160), 0.001)
        arr[:, :80] = 500.0                              # ref(가운데)는 작고 왼쪽은 아주 크다
        arr[:, 70:90] = 0.001
        _, grid = ViewPost(60, 160, 16, 16, 9)(torch.from_numpy(arr))
        self.assertEqual(max(max(r) for r in grid), 10.0)
        self.assertTrue(all(v == round(v, 3) for r in grid for v in r))

    def test_zero_ref_raises_like_the_cpu_path(self):
        arr = np.full((90, 160), -depth._EPS)            # ref = 중앙값 + _EPS = 정확히 0
        with self.assertRaises(ZeroDivisionError):
            strips_from_disparity(arr, 4)
        with self.assertRaises(ValueError):
            ViewPost(90, 160, 4, 5, 3)(torch.from_numpy(arr))

    def test_wrong_shape_is_rejected(self):
        with self.assertRaises(ValueError):
            ViewPost(10, 10)(torch.zeros(10, 11))

    def test_indices_are_put_on_the_device_once(self):
        post = ViewPost(20, 30, 4, 5, 3)
        post(torch.zeros(20, 30))
        post(torch.ones(20, 30))
        self.assertEqual(list(post._on), [torch.device('cpu')])


class FakeTensor:
    """모양만 가진 가짜 텐서. [0]·.float()는 자기 자신(또는 앞 차원을 뗀 것)을 낸다."""

    def __init__(self, shape):
        self.shape = tuple(shape)

    def __getitem__(self, i):
        return FakeTensor(self.shape[1:])

    def float(self):
        return self


class FakeGraph:
    def __init__(self):
        self.replays = 0

    def replay(self):
        self.replays += 1


class FakeStaticIn:
    def __init__(self):
        self.copies = 0

    def copy_(self, x):
        self.copies += 1


class FakeHF:
    """즉시 실행 경로의 모델. 호출 수를 센다."""

    def __init__(self):
        self.calls = 0

    def __call__(self, pixel_values):
        self.calls += 1
        return types.SimpleNamespace(predicted_depth=FakeTensor((1,) + tuple(pixel_values.shape[2:])))


class FakePost:
    made = []

    def __init__(self, h, w, strips, cols, rows):
        self.key = (h, w, strips, cols, rows)
        FakePost.made.append(self.key)

    def __call__(self, d):
        return ([0.0] * self.key[2], [[0.0] * self.key[3]] * self.key[4])


class TestGraphLifecycle(unittest.TestCase):
    """DepthModel의 CUDA 그래프 수명을 CUDA·torch 없이 시험한다. _preprocess·_capture·모델을 가짜로 바꾼다."""

    def setUp(self):
        FakePost.made = []
        patcher = mock.patch.object(depth, 'ViewPost', FakePost)
        patcher.start()
        self.addCleanup(patcher.stop)

    def make(self, cuda_graph=True, capture_error=None):
        m = depth.DepthModel(cuda_graph=cuda_graph)
        m._torch = types.SimpleNamespace(inference_mode=contextlib.nullcontext)
        m._model = FakeHF()
        m._preprocess = lambda image: FakeTensor((1, 3) + tuple(image.shape[:2]))
        m.captures = []

        def capture(x):
            m.captures.append(tuple(x.shape))
            if capture_error is not None:
                raise capture_error
            m._graph, m._static_in, m._graph_shape = FakeGraph(), FakeStaticIn(), tuple(x.shape)
            m._static_out = FakeTensor((1,) + tuple(x.shape[2:]))

        m._capture = capture
        return m

    def run_view(self, m, h=28, w=42, strips=4, cols=5, rows=3):
        return m.infer_view(np.zeros((h, w, 3), np.uint8), strips, cols, rows)

    def test_capture_failure_falls_back_to_eager_for_good(self):
        m = self.make(capture_error=RuntimeError('boom'))
        self.assertIsNone(m.graph_active)                # 아직 돌지 않았다
        strips, grid = self.run_view(m)
        self.assertEqual((len(strips), len(grid), len(grid[0])), (4, 3, 5))
        self.assertEqual(m._model.calls, 1)              # 같은 호출이 즉시 실행 결과를 낸다
        self.assertEqual(m.graph_fallback_reason, 'RuntimeError: boom')
        self.assertIs(m.graph_active, False)
        self.assertIsNone(m._graph)
        for _ in range(2):
            self.run_view(m)
        self.assertEqual(m.captures, [(1, 3, 28, 42)])   # 다시 잡지 않는다
        self.assertEqual(m._model.calls, 3)

    def test_same_shape_replays_and_new_shape_recaptures(self):
        m = self.make()
        self.run_view(m)
        first = m._graph
        self.assertIs(m.graph_active, True)
        self.run_view(m)
        self.run_view(m)
        self.assertEqual(m.captures, [(1, 3, 28, 42)])
        self.assertIs(m._graph, first)
        self.assertEqual(first.replays, 3)
        self.assertEqual(m._static_in.copies, 3)
        self.assertEqual(m._model.calls, 0)              # 그래프가 도는 동안은 즉시 실행을 안 부른다
        self.run_view(m, h=14, w=70)
        self.assertEqual(m.captures, [(1, 3, 28, 42), (1, 3, 14, 70)])
        self.assertIsNot(m._graph, first)
        self.assertEqual(m._graph.replays, 1)
        self.assertIsNone(m.graph_fallback_reason)

    def test_cuda_graph_false_never_captures(self):
        m = self.make(cuda_graph=False)
        for _ in range(3):
            self.run_view(m)
        self.assertEqual(m.captures, [])
        self.assertEqual(m._model.calls, 3)
        self.assertIs(m.graph_active, False)
        self.assertIsNone(m.graph_fallback_reason)

    def test_infer_view_caches_view_post_per_key(self):
        m = self.make(cuda_graph=False)
        self.run_view(m)
        self.run_view(m)
        self.assertEqual(FakePost.made, [(28, 42, 4, 5, 3)])
        self.run_view(m, h=14, w=70)
        self.run_view(m, strips=8)
        self.run_view(m, cols=6)
        self.run_view(m, rows=2)
        self.run_view(m)
        self.assertEqual(FakePost.made, [(28, 42, 4, 5, 3), (14, 70, 4, 5, 3), (28, 42, 8, 5, 3),
                                         (28, 42, 4, 6, 3), (28, 42, 4, 5, 2)])


class TestGraphStats(unittest.TestCase):
    def test_stats_report_the_graph_state_and_are_json_serialisable(self):
        model = FakeViewModel([0.0], [[0.0]])
        model.graph_active = True
        model.graph_fallback_reason = None
        r = Rig(model=model, strips=1, grid=(1, 1))
        st = r.dp.stats()
        self.assertIs(st['graph'], True)
        self.assertIsNone(st['graph_fallback_reason'])
        model.graph_active = False
        model.graph_fallback_reason = 'RuntimeError: boom'
        st = r.dp.stats()
        self.assertIs(st['graph'], False)
        self.assertEqual(st['graph_fallback_reason'], 'RuntimeError: boom')
        json.dumps(st)

    def test_stats_graph_is_none_when_the_model_has_no_such_attribute(self):
        r = Rig()
        st = r.dp.stats()
        self.assertIsNone(st['graph'])
        self.assertIsNone(st['graph_fallback_reason'])
        json.dumps(st)


def col_grid(spec, cols=16, rows=9):
    """모두 먼(0.0) grid에서 spec {열: (가운데 행 값, 윗행 값)}만 바꾼 것."""
    g = [[0.0] * cols for _ in range(rows)]
    for c, (mid, up) in spec.items():
        g[rows // 2][c] = mid
        g[rows // 2 - 1][c] = up
    return g


def ms_ns(ms):
    return int(ms * 1_000_000)


class FakeYaw:
    """yaw 함수 대역. val이 예외면 던지고 아니면 그대로 돌려준다."""

    def __init__(self, val=(0.0, -10 ** 18)):
        self.val = val
        self.calls = 0

    def __call__(self):
        self.calls += 1
        if isinstance(self.val, BaseException):
            raise self.val
        return self.val


class TestColumnCues(unittest.TestCase):
    def test_angles_are_centred_and_right_is_positive(self):
        got = column_cues(col_grid({}), 80.0)
        self.assertEqual(len(got), 16)
        self.assertAlmostEqual(got[0][0], -37.5)
        self.assertAlmostEqual(got[15][0], 37.5)
        self.assertAlmostEqual(got[8][0], 2.5)
        self.assertAlmostEqual(got[7][0], -2.5)

    def test_open_and_tall_come_from_the_middle_row_and_the_row_above(self):
        got = column_cues(col_grid({3: (0.8, 0.7), 5: (0.2, 0.9), 6: (3.0, 2.0)}), 80.0)
        self.assertAlmostEqual(got[3][1], 0.2)         # near = 0.8
        self.assertAlmostEqual(got[3][2], 0.7)         # tall = 0.7
        self.assertAlmostEqual(got[5][1], 0.1)
        self.assertAlmostEqual(got[5][2], 0.2)
        self.assertEqual(got[6][1], 0.0)               # 1 - near가 음수면 0으로 자른다
        self.assertEqual(got[6][2], 2.0)
        self.assertEqual(got[0][1:], (1.0, 0.0))       # 먼 열은 완전히 트였고 키가 없다

    def test_one_row_grid_uses_the_middle_row_alone(self):
        got = column_cues([[0.9, 0.2]], 100.0)
        self.assertAlmostEqual(got[0][0], -25.0)
        self.assertAlmostEqual(got[0][1], 0.1)
        self.assertEqual(got[0][2], 0.9)
        self.assertAlmostEqual(got[1][1], 0.8)
        self.assertEqual(got[1][2], 0.2)


class TestDepthRing(unittest.TestCase):
    OPEN = col_grid({})                                   # 전부 먼 grid(open 1, tall 0)

    def test_the_rear_bin_seen_earlier_is_the_retreat_after_a_180_turn(self):
        ring = DepthRing()
        ring.add(0, 180.0, self.OPEN, 80.0)               # 뒤를 보고 있던 프레임
        got = ring.cues(ms_ns(1000), 0.0)                 # 지금은 앞을 본다
        self.assertAlmostEqual(abs(got['retreat_open_deg']), 180.0, delta=RING_BIN_DEG)
        self.assertGreaterEqual(abs(got['retreat_open_deg']), 90.0)
        self.assertIsNone(got['cover_bearing_deg'])
        self.assertIsNone(got['cover_dist_rel'])

    def test_front_only_memory_gives_no_retreat(self):
        ring = DepthRing()
        ring.add(0, 0.0, self.OPEN, 80.0)                 # 앞 ±37.5도뿐
        self.assertIsNone(ring.cues(0, 0.0)['retreat_open_deg'])

    def test_the_most_open_rear_bin_wins(self):
        ring = DepthRing()
        spec = {c: (0.9, 0.9) for c in range(16)}
        spec[0] = spec[1] = (0.0, 0.0)                    # 왼쪽 두 열(world 142.5, 147.5 = 같은 칸)만 트임
        ring.add(0, 180.0, col_grid(spec), 80.0)
        got = ring.cues(0, 0.0)
        self.assertEqual(got['retreat_open_deg'], 145.0)
        self.assertEqual(got['retreat_open'], 1.0)

    def test_retreat_open_is_low_when_the_whole_rear_is_blocked(self):
        ring = DepthRing()
        ring.add(0, 180.0, col_grid({c: (0.9, 0.9) for c in range(16)}), 80.0)
        got = ring.cues(0, 0.0)
        self.assertIsNotNone(got['retreat_open_deg'])          # 방향은 그래도 나온다
        self.assertEqual(got['retreat_open'], 0.1)             # 1 - 0.9 (소수 셋째 자리)
        self.assertLessEqual(got['retreat_open'], 0.4)
        none = DepthRing().cues(0, 0.0)
        self.assertIsNone(none['retreat_open'])                # retreat_open_deg와 함께 None
        self.assertIsNone(none['retreat_open_deg'])

    def test_world_180_and_minus_180_share_one_bin(self):
        ring = DepthRing()
        ring.add(10, 180.0, [[0.0]], 80.0)                     # 열 하나라 열 각도 0, world 정확히 180.0
        ring.add(20, -180.0 + 1e-9, [[0.9]], 80.0)             # 같은 방향(-180 바로 위)
        self.assertEqual(len(ring._bins), 1)                   # 180도가 따로 칸을 만들지 않는다
        (t_ns, open_, tall, _), = ring._bins.values()
        self.assertEqual(t_ns, 20)                             # 나중 것이 덮어쓴다
        self.assertAlmostEqual(tall, 0.9)

    def test_a_bin_with_several_columns_keeps_min_open_and_max_tall(self):
        ring = DepthRing()
        ring.add(0, 0.0, col_grid({8: (0.1, 0.1), 9: (1.0, 1.0)}), 80.0)   # 열 8·9는 world 2.5, 7.5 = 칸 0
        got = ring.cues(0, 0.0)
        self.assertEqual(got['cover_dist_rel'], 1.0)      # tall 최댓값 1.0
        self.assertEqual(got['cover_bearing_deg'], 5.0)

    def test_stale_bins_are_ignored(self):
        ring = DepthRing()
        ring.add(0, 180.0, self.OPEN, 80.0)
        self.assertIsNotNone(ring.cues(ms_ns(RING_MAX_AGE_MS), 0.0)['retreat_open_deg'])      # 8000 ms는 아직 신선
        got = ring.cues(ms_ns(RING_MAX_AGE_MS + 1), 0.0)
        self.assertEqual(got, {'cover_bearing_deg': None, 'cover_dist_rel': None, 'retreat_open_deg': None,
                               'retreat_open': None})
        self.assertEqual(RING_MAX_AGE_MS, 5000)
        self.assertIsNotNone(ring.cues(ms_ns(5000), 0.0, max_age_ms=6000)['retreat_open_deg'])
        self.assertIsNone(ring.cues(ms_ns(5000), 0.0, max_age_ms=4000)['retreat_open_deg'])

    def test_a_bin_in_the_far_future_is_ignored(self):
        ring = DepthRing()
        ring.add(ms_ns(1000), 180.0, self.OPEN, 80.0)
        self.assertIsNotNone(ring.cues(ms_ns(1000 - CUE_FUTURE_TOL_MS), 0.0)['retreat_open_deg'])
        self.assertIsNone(ring.cues(ms_ns(1000 - CUE_FUTURE_TOL_MS - 1), 0.0)['retreat_open_deg'])

    def test_cover_is_the_nearest_tall_column_with_dist_one_over_tall(self):
        ring = DepthRing()
        ring.add(0, 0.0, col_grid({8: (1.0, 1.0), 12: (0.7, 0.8)}), 80.0)
        got = ring.cues(0, 0.0)
        self.assertEqual(got['cover_bearing_deg'], 5.0)   # 열 8 (world 2.5 = 칸 0, 가운데 5도)
        self.assertEqual(got['cover_dist_rel'], 1.0)
        ring = DepthRing()
        ring.add(0, 0.0, col_grid({8: (1.0, 1.0), 12: (2.0, 2.5)}), 80.0)
        got = ring.cues(0, 0.0)
        self.assertEqual(got['cover_bearing_deg'], 25.0)  # 열 12 (world 22.5 = 칸 2)
        self.assertEqual(got['cover_dist_rel'], 0.5)
        ring = DepthRing()
        ring.add(0, 0.0, col_grid({8: (1.5, 1.5)}), 80.0)
        self.assertEqual(ring.cues(0, 0.0)['cover_dist_rel'], round(1 / 1.5, 3))

    def test_a_column_below_cover_min_is_not_cover(self):
        ring = DepthRing()
        ring.add(0, 0.0, col_grid({8: (COVER_MIN - 0.01, COVER_MIN - 0.01), 9: (0.9, 0.5), 10: (0.5, 0.9)}), 80.0)
        got = ring.cues(0, 0.0)
        self.assertIsNone(got['cover_bearing_deg'])       # 두 행이 모두 COVER_MIN 이상이어야 한다
        self.assertIsNone(got['cover_dist_rel'])
        ring.add(0, 0.0, col_grid({8: (COVER_MIN, COVER_MIN)}), 80.0)
        self.assertEqual(ring.cues(0, 0.0)['cover_bearing_deg'], 5.0)

    def test_bearings_wrap_at_plus_minus_180(self):
        ring = DepthRing()
        ring.add(0, 170.0, col_grid({15: (1.0, 1.0)}), 80.0)          # world 207.5 -> -152.5 (칸 -16, 가운데 -155)
        self.assertEqual(ring.cues(0, 170.0)['cover_bearing_deg'], 35.0)
        ring = DepthRing()
        ring.add(0, -170.0, col_grid({0: (1.0, 1.0)}), 80.0)          # world -207.5 -> 152.5 (칸 15, 가운데 155)
        self.assertEqual(ring.cues(0, -170.0)['cover_bearing_deg'], -35.0)

    def test_yaw_is_unbounded(self):
        ring = DepthRing()
        ring.add(0, 725.0, col_grid({8: (1.0, 1.0)}), 80.0)           # 725 = 5도
        self.assertEqual(ring.cues(0, 5.0)['cover_bearing_deg'], 0.0)

    def test_bins_seen_before_too_much_movement_are_ignored(self):
        ring = DepthRing()
        ring.add(0, 180.0, self.OPEN, 80.0, odo_ms=0.0)
        self.assertIsNotNone(ring.cues(0, 0.0, odo_ms=RING_MOVE_MAX_MS)['retreat_open_deg'])       # 2000 ms는 아직 신선
        self.assertIsNone(ring.cues(0, 0.0, odo_ms=2500.0)['retreat_open_deg'])
        self.assertIsNotNone(ring.cues(0, 0.0, odo_ms=2500.0, move_max_ms=3000)['retreat_open_deg'])

    def test_bins_seen_after_the_movement_are_kept(self):
        ring = DepthRing()
        ring.add(0, 180.0, self.OPEN, 80.0, odo_ms=3000.0)            # 이미 걸은 뒤에 봤다
        self.assertIsNotNone(ring.cues(0, 0.0, odo_ms=3000.0)['retreat_open_deg'])
        self.assertIsNotNone(ring.cues(0, 0.0, odo_ms=4900.0)['retreat_open_deg'])
        self.assertIsNone(ring.cues(0, 0.0, odo_ms=5100.0)['retreat_open_deg'])

    def test_clear_forgets_everything(self):
        ring = DepthRing()
        ring.add(0, 180.0, col_grid({8: (1.0, 1.0)}), 80.0)
        ring.clear()
        self.assertEqual(ring.cues(0, 180.0), {'cover_bearing_deg': None, 'cover_dist_rel': None, 'retreat_open_deg': None,
                                               'retreat_open': None})


class TestStepCover(unittest.TestCase):
    T = ms_ns(10_000)

    def rig(self, grid, yaw=None, **kw):
        return Rig(model=FakeViewModel([0.0] * 16, grid), hfov_deg=80.0, yaw=yaw, **kw)

    def test_step_writes_the_four_keys(self):
        r = self.rig(col_grid({8: (1.0, 1.0)}), yaw=FakeYaw((30.0, 0)))          # 2개짜리 반환
        r.source.put(1, t_ns=self.T)
        r.dp.step()
        snap = r.bb.snapshot()
        for key in ('cover_bearing_deg', 'cover_dist_rel', 'retreat_open_deg', 'retreat_open', 'depth_yaw_deg'):
            self.assertIn(key, snap)
        self.assertIsNone(snap['retreat_open'])
        self.assertEqual(snap['cover_bearing_deg'], 5.0)      # world 32.5 = 칸 3(가운데 35), 몸은 30도
        self.assertEqual(snap['cover_dist_rel'], 1.0)
        self.assertIsNone(snap['retreat_open_deg'])
        self.assertEqual(snap['depth_yaw_deg'], 30.0)
        self.assertEqual(set(r.bb.get('view')), {'t_ns', 'frame_id', 'strips', 'grid', 'hfov_deg'})
        self.assertEqual(cover_cues(snap, self.T, 30.0)['cover_bearing_deg'], 5.0)

    def test_a_look_close_to_the_frame_is_not_added_but_cues_still_come_out(self):
        yaw = FakeYaw((30.0, 0))
        r = self.rig(col_grid({8: (1.0, 1.0)}), yaw=yaw)
        r.source.put(1, t_ns=self.T)
        r.dp.step()
        before = dict(r.dp._ring._bins)
        yaw.val = (210.0, self.T + ms_ns(1000) - ms_ns(100))   # 프레임 100 ms 앞에 돌았다(LOOK_SETTLE_MS 안)
        r.source.put(2, t_ns=self.T + ms_ns(1000))
        r.dp.step()
        self.assertEqual(r.dp._ring._bins, before)             # 링에 넣지 않았다
        snap = r.bb.snapshot()
        self.assertEqual(snap['depth_yaw_deg'], 210.0)
        self.assertEqual(snap['cover_bearing_deg'], -175.0)    # 앞서 본 칸 3(가운데 35)은 이제 뒤쪽
        self.assertEqual(snap['retreat_open_deg'], 175.0)      # 칸 3은 막혀 있고 칸 2(가운데 25)가 가장 트이고 뒤쪽 180에 가깝다
        self.assertEqual(snap['retreat_open'], 1.0)
        self.assertEqual(r.dp.stats()['errors'], 0)

    def test_a_look_exactly_at_the_settle_boundary_is_added(self):
        yaw = FakeYaw((30.0, 0))
        r = self.rig(col_grid({8: (1.0, 1.0)}), yaw=yaw)
        r.source.put(1, t_ns=self.T)
        r.dp.step()
        t2 = self.T + ms_ns(1000)
        yaw.val = (210.0, t2 - ms_ns(LOOK_SETTLE_MS))
        r.source.put(2, t_ns=t2)
        r.dp.step()
        self.assertTrue(any(b[0] == t2 for b in r.dp._ring._bins.values()))

    def test_a_raising_yaw_counts_an_error_and_still_writes_the_view(self):
        r = self.rig(col_grid({8: (1.0, 1.0)}), yaw=FakeYaw(RuntimeError('yaw 고장')))
        r.source.put(1, t_ns=self.T)
        self.assertIsNotNone(r.dp.step())
        st = r.dp.stats()
        self.assertEqual(st['errors'], 1)
        self.assertIn('RuntimeError', st['last_error'])
        self.assertEqual(r.bb.get('view')['t_ns'], self.T)
        snap = r.bb.snapshot()
        self.assertIsNone(snap['depth_yaw_deg'])
        self.assertEqual(snap['cover_bearing_deg'], 2.5)       # 지금 프레임만 본다
        self.assertIsNone(snap['retreat_open_deg'])

    def test_without_yaw_cover_comes_from_the_current_frame_and_retreat_is_none(self):
        for yaw in (None, FakeYaw(None), FakeYaw('x'), FakeYaw((float('nan'), 0))):
            with self.subTest(yaw=yaw):
                r = self.rig(col_grid({3: (2.0, 2.5), 8: (1.0, 1.0)}), yaw=yaw)
                r.source.put(1, t_ns=self.T)
                r.dp.step()
                snap = r.bb.snapshot()
                self.assertEqual(snap['cover_bearing_deg'], -22.5)     # 가장 가까운 키 큰 열(tall 2.0)의 화면 각도
                self.assertEqual(snap['cover_dist_rel'], 0.5)
                self.assertIsNone(snap['retreat_open_deg'])
                self.assertIsNone(snap['depth_yaw_deg'])
                self.assertEqual(r.dp.stats()['errors'], 0)

    def test_without_yaw_no_tall_column_is_none(self):
        r = self.rig(col_grid({8: (0.5, 0.9)}))
        r.source.put(1, t_ns=self.T)
        r.dp.step()
        snap = r.bb.snapshot()
        self.assertIsNone(snap['cover_bearing_deg'])
        self.assertIsNone(snap['cover_dist_rel'])

    def test_the_odometer_counts_only_moving_steps_and_clips_a_gap(self):
        yaw = FakeYaw((0.0, -10 ** 18, True))
        r = self.rig(col_grid({}), yaw=yaw)
        seq = [(0, True, 0.0), (500, True, 500.0), (2500, False, 1500.0),    # 2000 ms 간격은 1000으로 자른다
               (3000, False, 1500.0), (3500, None, 1500.0), (4000, True, 1500.0), (4300, True, 1800.0)]
        for i, (t_ms, moving, want) in enumerate(seq, 1):
            yaw.val = None if moving is None else (0.0, -10 ** 18, moving)
            r.source.put(i, t_ns=ms_ns(t_ms))
            r.dp.step()
            self.assertEqual(r.dp._move_ms, want, f'step {i}')

    def test_a_two_tuple_provider_means_not_moving(self):
        yaw = FakeYaw((0.0, -10 ** 18))
        r = self.rig(col_grid({}), yaw=yaw)
        for i, t_ms in enumerate((0, 500, 1000), 1):
            r.source.put(i, t_ns=ms_ns(t_ms))
            r.dp.step()
        self.assertEqual(r.dp._move_ms, 0.0)

    def test_a_rear_bin_goes_stale_after_two_seconds_of_walking(self):
        yaw = FakeYaw((180.0, -10 ** 18, True))
        r = self.rig(col_grid({}), yaw=yaw)
        r.source.put(1, t_ns=0)
        r.dp.step()                                            # 뒤를 본다(걷는 중)
        yaw.val = (0.0, -10 ** 18, True)
        got = []
        for i, t_ms in enumerate((1000, 2000, 3000), 2):
            r.source.put(i, t_ns=ms_ns(t_ms))
            r.dp.step()
            got.append(r.bb.get('retreat_open_deg'))
        self.assertIsNotNone(got[0])                           # 누적 1000 ms
        self.assertIsNotNone(got[1])                           # 누적 2000 ms(경계는 아직 신선)
        self.assertIsNone(got[2])                              # 누적 3000 ms


class TestCoverCues(unittest.TestCase):
    NOW = 5_000 * 1_000_000

    def snap(self, age_ms=100, **over):
        s = {'view': {'t_ns': self.NOW - int(age_ms * 1_000_000)}, 'cover_bearing_deg': 170.0,
             'cover_dist_rel': 0.5, 'retreat_open_deg': -170.0, 'retreat_open': 0.35, 'depth_yaw_deg': 0.0}
        s.update(over)
        return s

    def none(self):
        return {'cover_bearing_deg': None, 'cover_dist_rel': None, 'retreat_open_deg': None, 'retreat_open': None}

    def test_fresh_values_are_passed_through(self):
        self.assertEqual(cover_cues(self.snap(), self.NOW),
                         {'cover_bearing_deg': 170.0, 'cover_dist_rel': 0.5, 'retreat_open_deg': -170.0,
                          'retreat_open': 0.35})
        self.assertEqual(cover_cues(self.snap(age_ms=CUE_MAX_AGE_MS), self.NOW)['cover_dist_rel'], 0.5)

    def test_stale_future_or_missing_view_is_all_none(self):
        self.assertEqual(cover_cues({}, self.NOW), self.none())
        self.assertEqual(cover_cues(self.snap(age_ms=CUE_MAX_AGE_MS + 1), self.NOW), self.none())
        self.assertEqual(cover_cues(self.snap(age_ms=-CUE_FUTURE_TOL_MS - 1), self.NOW), self.none())
        self.assertEqual(cover_cues(self.snap(age_ms=-CUE_FUTURE_TOL_MS), self.NOW)['cover_dist_rel'], 0.5)
        self.assertEqual(cover_cues(self.snap(age_ms=1500), self.NOW, max_age_ms=2000)['cover_dist_rel'], 0.5)
        for view in (None, [], {}, {'t_ns': True}, {'t_ns': 1.5e9}):
            with self.subTest(view=view):
                self.assertEqual(cover_cues(self.snap(view=view), self.NOW), self.none())

    def test_the_yaw_shift_is_applied_with_wrap(self):
        got = cover_cues(self.snap(), self.NOW, yaw_deg=-30.0)         # 프레임 뒤에 왼쪽으로 30도 돌았다 -> 대상은 30도 오른쪽으로 간다
        self.assertEqual(got['cover_bearing_deg'], -160.0)            # 170 + 30 = 200 -> -160
        self.assertEqual(got['retreat_open_deg'], -140.0)
        self.assertEqual(got['cover_dist_rel'], 0.5)                  # 거리는 그대로
        got = cover_cues(self.snap(depth_yaw_deg=350.0), self.NOW, yaw_deg=-10.0)
        self.assertEqual(got['cover_bearing_deg'], 170.0)             # 350 - (-10) = 360 -> 0
        got = cover_cues(self.snap(), self.NOW, yaw_deg=20.0)
        self.assertEqual(got['cover_bearing_deg'], 150.0)
        self.assertEqual(got['retreat_open_deg'], 170.0)              # -170 - 20 = -190 -> 170

    def test_no_shift_without_yaw_or_depth_yaw(self):
        want = {'cover_bearing_deg': 170.0, 'cover_dist_rel': 0.5, 'retreat_open_deg': -170.0, 'retreat_open': 0.35}
        self.assertEqual(cover_cues(self.snap(), self.NOW), want)
        self.assertEqual(cover_cues(self.snap(), self.NOW, yaw_deg=None), want)
        for bad in (None, True, float('nan'), '1'):
            with self.subTest(bad=bad):
                self.assertEqual(cover_cues(self.snap(depth_yaw_deg=bad), self.NOW, yaw_deg=40.0), want)
        self.assertEqual(cover_cues(self.snap(), self.NOW, yaw_deg=float('nan')), want)

    def test_bool_and_nan_values_are_rejected(self):
        for bad in (True, False, float('nan'), float('inf'), '1', None):
            with self.subTest(bad=bad):
                got = cover_cues(self.snap(cover_bearing_deg=bad, cover_dist_rel=bad, retreat_open_deg=bad,
                                           retreat_open=bad), self.NOW, yaw_deg=10.0)
                self.assertEqual(got, self.none())
        got = cover_cues(self.snap(cover_bearing_deg=True), self.NOW)
        self.assertIsNone(got['cover_bearing_deg'])
        self.assertEqual(got['cover_dist_rel'], 0.5)
        self.assertIsNone(cover_cues(self.snap(retreat_open=True), self.NOW)['retreat_open'])
        self.assertIsNone(cover_cues(self.snap(retreat_open=float('nan')), self.NOW)['retreat_open'])

    def test_retreat_open_is_passed_through_and_never_shifted(self):
        got = cover_cues(self.snap(), self.NOW, yaw_deg=-30.0)
        self.assertEqual(got['retreat_open'], 0.35)
        self.assertEqual(cover_cues(self.snap(age_ms=CUE_MAX_AGE_MS + 1), self.NOW)['retreat_open'], None)

    def test_depth_cues_keys_are_unchanged(self):
        self.assertEqual(set(depth_cues(self.snap(), self.NOW)), {'front_blocked', 'side_open_left', 'side_open_right', 'front'})


if __name__ == '__main__':
    unittest.main()
