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

from agent.contracts import Blackboard, Frame, Observation
from agent.perception import depth
from agent.perception.depth import (AT_COVER_MAX, AT_COVER_PERSIST_MS, AT_COVER_THREAT_DEG, COVER_BASE_MAX, COVER_BASE_MIN, COVER_NEAR, CUE_FUTURE_TOL_MS,
                                    CUE_MAX_AGE_MS, FRONT_BLOCK, FRONT_OPEN, GRID, LOOK_SETTLE_MS, RING_BIN_DEG,
                                    RING_MAX_AGE_MS, RING_MOVE_MAX_MS, THREAT_DIST_HIST_TOL_MS, THREAT_DIST_MAX_SKEW_MS,
                                    THREAT_DIST_MAX_TURN_DEG, THREAT_HOLD_MS, DepthPerception, DepthRing,
                                    DepthUnavailable, ViewPost, at_cover_from, column_cues, cover_blobs, cover_cues,
                                    cues_from_grid, depth_cues, front_score, grid_from_disparity, input_size,
                                    motion_cues, strips_from_disparity, threat_bearing, threat_cues, threat_distance)
from agent.perception.motion import MotionTracker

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
                                                            'retreat_open_deg', 'retreat_open', 'depth_yaw_deg',
                                                            'at_cover', 'motion_stalled', 'stalled_ms',
                                                            'came_from_bearing_deg', 'threat_dist_m',
                                                            'threat_dist_band'})   # 사건 data는 깊이 신호를 함께 싣는다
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
                                     'depth_yaw_deg', 'at_cover', 'motion_stalled', 'stalled_ms', 'came_from_bearing_deg',
                                     'threat_dist_m', 'threat_dist_band'})
        self.assertEqual(data['frame_id'], 3)
        self.assertEqual(len(data['strips']), 16)

    def test_event_carries_the_depth_cues_written_to_bb_without_yaw(self):
        r = Rig(model=FakeViewModel([0.0] * 16, blob_grid((2, 6, 1.6), (8, 12, 1.0))), hfov_deg=80.0)
        r.source.put(1, t_ns=ms_ns(10_000))
        r.dp.step()
        data = r.events[0][2]
        snap = r.bb.snapshot()
        for key in ('front_blocked', 'side_open_left', 'side_open_right', 'cover_bearing_deg', 'cover_dist_rel',
                    'retreat_open_deg', 'retreat_open', 'depth_yaw_deg', 'at_cover'):
            self.assertEqual(data[key], snap[key], key)
        self.assertEqual(data['cover_bearing_deg'], -20.0)
        self.assertEqual(data['cover_dist_rel'], 0.625)
        self.assertIsNone(data['at_cover'])                    # 가운데에 가까운 덩어리는 있지만 위협을 모른다(None 그대로 싣는다)
        self.assertIsNone(data['retreat_open_deg'])
        self.assertIsNone(data['retreat_open'])
        self.assertIsNone(data['depth_yaw_deg'])

    def test_event_carries_the_depth_cues_written_to_bb_with_yaw(self):
        yaw = FakeYaw((30.0, 0))
        r = Rig(model=FakeViewModel([0.0] * 16, blob_grid((8, 12, 1.0), solid=True)), hfov_deg=80.0, yaw=yaw)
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
                    'retreat_open_deg', 'retreat_open', 'depth_yaw_deg', 'at_cover'):
            self.assertEqual(data[key], snap[key], key)
        self.assertEqual(data['cover_bearing_deg'], -170.0)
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
        for g, w in zip(got_strips, want_strips):
            self.assertAlmostEqual(g, w, places=5, msg=name)
        for gr, wr in zip(got_grid, want_grid):
            for g, w in zip(gr, wr):
                self.assertAlmostEqual(g, w, places=3, msg=name)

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


def blob_grid(*blobs, cols=16, rows=9, solid=False):
    """모두 먼(0.0) grid에 덩어리 (c0, c1, d[, top[, below]])를 놓는다. base 행은 d, top 행은 top(기본 0.0), below 행은 below(기본 d)다.

    solid면 가운데 행과 윗행도 d로 채워 그 열의 open이 줄게 한다.
    """
    g = [[0.0] * cols for _ in range(rows)]
    m = rows // 2
    for c0, c1, d, *rest in blobs:
        for c in range(c0, c1):
            g[m - 2][c] = rest[0] if rest else 0.0
            g[m + 1][c] = d
            g[m + 2][c] = rest[1] if len(rest) > 1 else d
            if solid:
                g[m - 1][c] = g[m][c] = d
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

    def test_open_comes_from_the_middle_row_and_the_row_above(self):
        got = column_cues(col_grid({3: (0.8, 0.7), 5: (0.2, 0.9), 6: (3.0, 2.0)}), 80.0)
        self.assertAlmostEqual(got[3][1], 0.2)         # near = 0.8
        self.assertAlmostEqual(got[5][1], 0.1)
        self.assertEqual(got[6][1], 0.0)               # 1 - near가 음수면 0으로 자른다
        self.assertEqual(got[0][1], 1.0)               # 먼 열은 완전히 트였다
        self.assertTrue(all(len(col) == 2 for col in got))

    def test_one_row_grid_uses_the_middle_row_alone(self):
        got = column_cues([[0.9, 0.2]], 100.0)
        self.assertAlmostEqual(got[0][0], -25.0)
        self.assertAlmostEqual(got[0][1], 0.1)
        self.assertAlmostEqual(got[1][1], 0.8)


class TestCoverBlobs(unittest.TestCase):
    def test_a_wide_low_wall_is_one_blob_with_the_median_base_value(self):
        self.assertEqual(cover_blobs(blob_grid((3, 11, 1.0))), [(3, 11, 1.0)])
        g = blob_grid((4, 8, 1.0))
        for c, d in zip(range(4, 8), (0.8, 1.4, 1.0, 1.2)):
            g[5][c] = g[6][c] = d
        (c0, c1, d), = cover_blobs(g)
        self.assertEqual((c0, c1), (4, 8))
        self.assertAlmostEqual(d, 1.1)

    def test_blobs_are_listed_left_to_right_and_one_may_touch_the_right_edge(self):
        self.assertEqual(cover_blobs(blob_grid((0, 4, 0.8), (5, 9, 1.0), (12, 16, 1.5))),
                         [(0, 4, 0.8), (5, 9, 1.0), (12, 16, 1.5)])

    def test_a_tall_wall_is_excluded_because_the_top_is_near_too(self):
        self.assertEqual(cover_blobs(blob_grid((3, 11, 1.0, 1.0))), [])
        self.assertEqual(cover_blobs(blob_grid((3, 11, 1.0, 0.61))), [])
        self.assertEqual(cover_blobs(blob_grid((3, 11, 1.0, 0.6))), [(3, 11, 1.0)])      # top <= 0.6 * d

    def test_a_floor_slope_is_excluded(self):
        self.assertEqual(cover_blobs(blob_grid((3, 11, 1.0, 0.0, 1.26))), [])
        self.assertEqual(cover_blobs(blob_grid((3, 11, 1.0, 0.0, COVER_BASE_MAX))), [])
        self.assertEqual(cover_blobs(blob_grid((3, 11, 1.0, 0.0, 1.25))), [(3, 11, 1.0)])

    def test_columns_hidden_by_the_weapon_below_are_kept(self):
        g = blob_grid((8, 12, 1.0))
        g[6][10] = g[6][11] = 5.0
        self.assertEqual(cover_blobs(g), [(8, 12, 1.0)])

    def test_the_base_value_must_be_in_range(self):
        for d, kept in ((COVER_BASE_MIN - 0.01, False), (COVER_BASE_MIN, True), (COVER_BASE_MAX, True),
                        (COVER_BASE_MAX + 0.01, False), (5.0, False), (float('nan'), False)):
            with self.subTest(d=d):
                self.assertEqual(len(cover_blobs(blob_grid((3, 11, d)))), 1 if kept else 0)

    def test_three_columns_are_too_narrow_for_sixteen_columns(self):
        self.assertEqual(cover_blobs(blob_grid((6, 9, 1.0))), [])
        self.assertEqual(cover_blobs(blob_grid((6, 10, 1.0))), [(6, 10, 1.0)])
        g = blob_grid((4, 12, 1.0))
        g[2][7] = 1.0                                   # 가운데 한 열이 키 크면 4열과 4열로 갈린다
        self.assertEqual(cover_blobs(g), [(8, 12, 1.0)])   # 왼쪽 조각 4..7은 3열이라 빠진다

    def test_the_minimum_width_scales_with_the_columns(self):
        self.assertEqual(cover_blobs(blob_grid((2, 4, 1.0), cols=8)), [(2, 4, 1.0)])
        self.assertEqual(cover_blobs(blob_grid((2, 3, 1.0), cols=8)), [])
        self.assertEqual(cover_blobs(blob_grid((1, 2, 1.0), cols=3)), [(1, 2, 1.0)])      # 최소 1열

    def test_too_few_rows_give_nothing(self):
        for rows in range(5):
            with self.subTest(rows=rows):
                self.assertEqual(cover_blobs([[1.0] * 16 for _ in range(rows)]), [])
        self.assertEqual(cover_blobs(blob_grid((6, 10, 1.0), rows=5)), [(6, 10, 1.0)])


class TestDepthRing(unittest.TestCase):
    OPEN = col_grid({})                                   # 전부 먼 grid(open 1, 덩어리 없음)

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
        (t_ns, open_, cover, _), = ring._bins.values()
        self.assertEqual(t_ns, 20)                             # 나중 것이 덮어쓴다
        self.assertAlmostEqual(open_, 0.1)
        self.assertIsNone(cover)

    def test_a_bin_with_several_columns_keeps_min_open_and_the_nearest_blob(self):
        for left, right, bearing in ((1.0, 1.5, -1.0), (1.5, 1.0, -6.0)):
            with self.subTest(left=left, right=right):
                g = blob_grid((0, 4, left), (5, 9, right))
                g[4][6] = 0.9                                  # 열 6의 가운데 행만 가깝다
                ring = DepthRing()
                ring.add(0, 0.0, g, 16.0)                      # 열당 1도: 열 0..7이 칸 -1
                _, open_, cover, _ = ring._bins[-1]
                self.assertAlmostEqual(open_, 0.1)
                self.assertEqual(cover, (1.5, bearing))
                got = ring.cues(0, 0.0)
                self.assertEqual(got['cover_bearing_deg'], bearing)
                self.assertEqual(got['cover_dist_rel'], round(1 / 1.5, 3))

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

    def test_cover_is_the_nearest_blob_with_its_centre_bearing_and_dist_one_over_d(self):
        ring = DepthRing()
        ring.add(0, 0.0, blob_grid((6, 10, 1.0), (12, 16, 0.8)), 80.0)
        got = ring.cues(0, 0.0)
        self.assertEqual(got['cover_bearing_deg'], 0.0)   # 칸 가운데가 아니라 덩어리 가운데
        self.assertEqual(got['cover_dist_rel'], 1.0)
        ring = DepthRing()
        ring.add(0, 0.0, blob_grid((6, 10, 1.0), (12, 16, 1.6)), 80.0)
        got = ring.cues(0, 0.0)
        self.assertEqual(got['cover_bearing_deg'], 30.0)
        self.assertEqual(got['cover_dist_rel'], 0.625)

    def test_the_bearing_sign_follows_the_side_of_the_blob(self):
        for blob, bearing in (((0, 4, 1.0), -30.0), ((6, 10, 1.0), 0.0), ((12, 16, 1.0), 30.0)):
            with self.subTest(blob=blob):
                ring = DepthRing()
                ring.add(0, 0.0, blob_grid(blob), 80.0)
                self.assertEqual(ring.cues(0, 0.0)['cover_bearing_deg'], bearing)

    def test_the_cover_bearing_is_corrected_by_the_current_yaw(self):
        ring = DepthRing()
        ring.add(0, 0.0, blob_grid((12, 16, 1.0)), 80.0)               # world 30
        self.assertEqual(ring.cues(0, 30.0)['cover_bearing_deg'], 0.0)
        self.assertEqual(ring.cues(0, -60.0)['cover_bearing_deg'], 90.0)
        self.assertEqual(ring.cues(0, 210.0)['cover_bearing_deg'], 180.0)

    def test_a_new_frame_without_the_blob_overwrites_the_cover(self):
        ring = DepthRing()
        ring.add(0, 0.0, blob_grid((6, 10, 1.0)), 80.0)
        ring.add(100, 180.0, self.OPEN, 80.0)                           # 다른 쪽을 본 프레임은 지우지 않는다
        self.assertEqual(ring.cues(100, 0.0)['cover_dist_rel'], 1.0)
        ring.add(200, 0.0, self.OPEN, 80.0)
        got = ring.cues(200, 0.0)
        self.assertIsNone(got['cover_bearing_deg'])
        self.assertIsNone(got['cover_dist_rel'])

    def test_cover_follows_the_age_and_movement_rules(self):
        ring = DepthRing()
        ring.add(0, 0.0, blob_grid((6, 10, 1.0)), 80.0)
        self.assertEqual(ring.cues(ms_ns(RING_MAX_AGE_MS), 0.0)['cover_dist_rel'], 1.0)
        self.assertIsNone(ring.cues(ms_ns(RING_MAX_AGE_MS + 1), 0.0)['cover_dist_rel'])
        self.assertIsNone(ring.cues(0, 0.0, odo_ms=RING_MOVE_MAX_MS + 1)['cover_dist_rel'])

    def test_bearings_wrap_at_plus_minus_180(self):
        ring = DepthRing()
        ring.add(0, 170.0, blob_grid((12, 16, 1.0)), 80.0)             # world 200 -> -160
        self.assertEqual(ring.cues(0, 170.0)['cover_bearing_deg'], 30.0)
        self.assertEqual(ring.cues(0, -170.0)['cover_bearing_deg'], 10.0)
        ring = DepthRing()
        ring.add(0, -170.0, blob_grid((0, 4, 1.0)), 80.0)              # world -200 -> 160
        self.assertEqual(ring.cues(0, -170.0)['cover_bearing_deg'], -30.0)

    def test_yaw_is_unbounded(self):
        ring = DepthRing()
        ring.add(0, 725.0, blob_grid((6, 10, 1.0)), 80.0)              # 725 = 5도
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
        ring.add(0, 180.0, blob_grid((6, 10, 1.0)), 80.0)
        ring.clear()
        self.assertEqual(ring.cues(0, 180.0), {'cover_bearing_deg': None, 'cover_dist_rel': None, 'retreat_open_deg': None,
                                               'retreat_open': None})


class TestStepCover(unittest.TestCase):
    T = ms_ns(10_000)

    def rig(self, grid, yaw=None, **kw):
        return Rig(model=FakeViewModel([0.0] * 16, grid), hfov_deg=80.0, yaw=yaw, **kw)

    def test_step_writes_the_four_keys(self):
        r = self.rig(blob_grid((8, 12, 1.0)), yaw=FakeYaw((30.0, 0)))          # 2개짜리 반환
        r.source.put(1, t_ns=self.T)
        r.dp.step()
        snap = r.bb.snapshot()
        for key in ('cover_bearing_deg', 'cover_dist_rel', 'retreat_open_deg', 'retreat_open', 'depth_yaw_deg'):
            self.assertIn(key, snap)
        self.assertIsNone(snap['retreat_open'])
        self.assertEqual(snap['cover_bearing_deg'], 10.0)     # world 40(덩어리 가운데), 몸은 30도
        self.assertEqual(snap['cover_dist_rel'], 1.0)
        self.assertIsNone(snap['retreat_open_deg'])
        self.assertEqual(snap['depth_yaw_deg'], 30.0)
        self.assertEqual(set(r.bb.get('view')), {'t_ns', 'frame_id', 'strips', 'grid', 'hfov_deg'})
        self.assertEqual(cover_cues(snap, self.T, 30.0)['cover_bearing_deg'], 10.0)

    def test_a_look_close_to_the_frame_is_not_added_but_cues_still_come_out(self):
        yaw = FakeYaw((30.0, 0))
        r = self.rig(blob_grid((8, 12, 1.0), solid=True), yaw=yaw)
        r.source.put(1, t_ns=self.T)
        r.dp.step()
        before = dict(r.dp._ring._bins)
        yaw.val = (210.0, self.T + ms_ns(1000) - ms_ns(100))   # 프레임 100 ms 앞에 돌았다(LOOK_SETTLE_MS 안)
        r.source.put(2, t_ns=self.T + ms_ns(1000))
        r.dp.step()
        self.assertEqual(r.dp._ring._bins, before)             # 링에 넣지 않았다
        snap = r.bb.snapshot()
        self.assertEqual(snap['depth_yaw_deg'], 210.0)
        self.assertEqual(snap['cover_bearing_deg'], -170.0)    # 앞서 본 덩어리(world 40)는 이제 뒤쪽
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
        r = self.rig(blob_grid((8, 12, 1.0)), yaw=FakeYaw(RuntimeError('yaw 고장')))
        r.source.put(1, t_ns=self.T)
        self.assertIsNotNone(r.dp.step())
        st = r.dp.stats()
        self.assertEqual(st['errors'], 1)
        self.assertIn('RuntimeError', st['last_error'])
        self.assertEqual(r.bb.get('view')['t_ns'], self.T)
        snap = r.bb.snapshot()
        self.assertIsNone(snap['depth_yaw_deg'])
        self.assertEqual(snap['cover_bearing_deg'], 10.0)      # 지금 프레임만 본다
        self.assertIsNone(snap['retreat_open_deg'])

    def test_without_yaw_cover_comes_from_the_current_frame_and_retreat_is_none(self):
        for yaw in (None, FakeYaw(None), FakeYaw('x'), FakeYaw((float('nan'), 0))):
            with self.subTest(yaw=yaw):
                r = self.rig(blob_grid((2, 6, 1.6), (8, 12, 1.0)), yaw=yaw)
                r.source.put(1, t_ns=self.T)
                r.dp.step()
                snap = r.bb.snapshot()
                self.assertEqual(snap['cover_bearing_deg'], -20.0)     # 가장 가까운 덩어리(d 1.6)의 화면 각도
                self.assertEqual(snap['cover_dist_rel'], 0.625)
                self.assertIsNone(snap['retreat_open_deg'])
                self.assertIsNone(snap['depth_yaw_deg'])
                self.assertEqual(r.dp.stats()['errors'], 0)

    def test_without_yaw_a_tall_wall_is_not_cover(self):
        r = self.rig(blob_grid((3, 11, 1.0, 1.0), solid=True))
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
             'cover_dist_rel': 0.5, 'retreat_open_deg': -170.0, 'retreat_open': 0.35, 'depth_yaw_deg': 0.0,
             'at_cover': True}
        s.update(over)
        return s

    def none(self):
        return {'cover_bearing_deg': None, 'cover_dist_rel': None, 'retreat_open_deg': None, 'retreat_open': None,
                'at_cover': None}

    def test_fresh_values_are_passed_through(self):
        self.assertEqual(cover_cues(self.snap(), self.NOW),
                         {'cover_bearing_deg': 170.0, 'cover_dist_rel': 0.5, 'retreat_open_deg': -170.0,
                          'retreat_open': 0.35, 'at_cover': True})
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
        want = {'cover_bearing_deg': 170.0, 'cover_dist_rel': 0.5, 'retreat_open_deg': -170.0, 'retreat_open': 0.35,
                'at_cover': True}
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
                                           retreat_open=bad, at_cover=None), self.NOW, yaw_deg=10.0)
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

    def test_at_cover_is_a_bool_or_none_and_is_not_recomputed_by_yaw(self):
        for value in (True, False):
            self.assertIs(cover_cues(self.snap(at_cover=value), self.NOW)['at_cover'], value)
            self.assertIs(cover_cues(self.snap(at_cover=value), self.NOW, yaw_deg=170.0)['at_cover'], value)
        for bad in (None, 1, 0, 'True', 1.0):
            with self.subTest(bad=bad):
                self.assertIsNone(cover_cues(self.snap(at_cover=bad), self.NOW)['at_cover'])
        self.assertIsNone(cover_cues(self.snap(age_ms=CUE_MAX_AGE_MS + 1), self.NOW)['at_cover'])


def obs(t_ns, signals):
    return Observation(t_ns, 1, 'gameplay', 1.0, signals)


class TestThreatBearing(unittest.TestCase):
    NOW = 5_000 * 1_000_000
    ALL = {'enemy_seen': True, 'enemy_yaw': 10.0, 'enemy_chevron': True, 'enemy_chevron_yaw': 20.0,
           'enemy_cover': True, 'enemy_cover_yaw': 30.0, 'hit_direction_deg': 40.0}

    def read(self, signals, age_ms=100, **kw):
        return threat_bearing({'obs': obs(self.NOW - ms_ns(age_ms), signals)}, self.NOW, **kw)

    def test_priority_is_skull_then_chevron_then_cover_then_hit(self):
        signals = dict(self.ALL)
        self.assertEqual(self.read(signals), 10.0)
        signals['enemy_seen'] = False
        self.assertEqual(self.read(signals), 20.0)
        signals['enemy_chevron'] = False
        self.assertEqual(self.read(signals), 30.0)
        signals['enemy_cover'] = False
        self.assertEqual(self.read(signals), 40.0)
        signals['hit_direction_deg'] = None
        self.assertIsNone(self.read(signals))
        self.assertIsNone(self.read({}))

    def test_a_flag_must_be_true(self):
        self.assertEqual(self.read({**self.ALL, 'enemy_seen': 1}), 20.0)

    def test_a_bad_value_falls_through_to_the_next_source(self):
        for bad in (None, True, '1', float('nan'), float('inf')):
            with self.subTest(bad=bad):
                self.assertEqual(self.read({**self.ALL, 'enemy_yaw': bad}), 20.0)
                self.assertIsNone(self.read({'hit_direction_deg': bad}))

    def test_the_value_is_wrapped(self):
        self.assertEqual(self.read({'hit_direction_deg': 190}), -170.0)
        self.assertEqual(self.read({'hit_direction_deg': -180}), 180.0)

    def test_age_limits(self):
        for age_ms, fresh in ((CUE_MAX_AGE_MS, True), (CUE_MAX_AGE_MS + 1, False), (-CUE_FUTURE_TOL_MS, True),
                              (-CUE_FUTURE_TOL_MS - 1, False)):
            with self.subTest(age_ms=age_ms):
                self.assertEqual(self.read(self.ALL, age_ms=age_ms), 10.0 if fresh else None)
        self.assertEqual(self.read(self.ALL, age_ms=1500, max_age_ms=2000), 10.0)

    def test_a_missing_or_bad_observation_is_none(self):
        self.assertIsNone(threat_bearing({}, self.NOW))
        for bad in (None, {'t_ns': self.NOW, 'signals': self.ALL}, obs(True, self.ALL), obs(float(self.NOW), self.ALL),
                    obs(self.NOW, None), obs(self.NOW, [('hit_direction_deg', 1.0)])):
            with self.subTest(bad=bad):
                self.assertIsNone(threat_bearing({'obs': bad}, self.NOW))


class TestAtCoverFrom(unittest.TestCase):
    NEAR = blob_grid((6, 10, 1.0))

    def test_true_when_the_threat_is_ahead_of_a_near_middle_blob(self):
        for threat in (0.0, AT_COVER_THREAT_DEG, -AT_COVER_THREAT_DEG):
            with self.subTest(threat=threat):
                self.assertIs(at_cover_from(self.NEAR, threat), True)

    def test_false_when_the_threat_is_outside(self):
        for threat in (AT_COVER_THREAT_DEG + 0.1, -AT_COVER_THREAT_DEG - 0.1, 180.0):
            with self.subTest(threat=threat):
                self.assertIs(at_cover_from(self.NEAR, threat), False)

    def test_none_when_the_threat_is_unknown(self):
        self.assertIsNone(at_cover_from(self.NEAR, None))

    def test_false_without_a_near_middle_blob_even_if_the_threat_is_unknown(self):
        grids = {'none': col_grid({}), 'far': blob_grid((6, 10, COVER_NEAR - 0.01)), 'left': blob_grid((2, 6, 1.0)),
                 'right': blob_grid((10, 14, 1.0)), 'tall': blob_grid((3, 11, 1.0, 1.0)), 'tiny': [[1.0]], 'empty': []}
        for name, grid in grids.items():
            for threat in (None, 0.0):
                with self.subTest(grid=name, threat=threat):
                    self.assertIs(at_cover_from(grid, threat), False)

    def test_a_blob_closer_than_the_ground_is_a_body_not_cover(self):
        self.assertIs(at_cover_from(blob_grid((6, 10, AT_COVER_MAX)), 0.0), True)
        self.assertIs(at_cover_from(blob_grid((6, 10, AT_COVER_MAX + 0.01)), 0.0), False)
        self.assertIs(at_cover_from(blob_grid((6, 10, AT_COVER_MAX + 0.01)), None), False)

    def test_one_overlapping_column_and_the_near_boundary_count(self):
        self.assertIs(at_cover_from(blob_grid((3, 7, 1.0)), 0.0), True)       # 열 6 하나가 겹친다
        self.assertIs(at_cover_from(blob_grid((9, 13, 1.0)), 0.0), True)      # 열 9 하나가 겹친다
        self.assertIs(at_cover_from(blob_grid((6, 10, COVER_NEAR)), 0.0), True)


class TestStepAtCover(unittest.TestCase):
    T = ms_ns(10_000)

    def rig(self, yaw=None, grid=None):
        grid = blob_grid((6, 10, 1.0)) if grid is None else grid
        return Rig(model=FakeViewModel([0.0] * 16, grid), hfov_deg=80.0, yaw=yaw)

    def step(self, r, frame_id, t_ns, signals):
        """clock을 프레임 시각에 맞추고 같은 시각의 obs를 둔 뒤 한 걸음 돌려 bb의 at_cover를 낸다."""
        r.clock.now_ms = t_ns / 1e6
        r.bb.set('obs', obs(t_ns, signals))
        r.source.put(frame_id, t_ns=t_ns)
        self.assertIsNotNone(r.dp.step())
        return r.bb.get('at_cover')

    def prime(self, r, t_ns):
        """t_ns 앞에서 위협 없는 두 걸음을 돌려 가까운 덩어리가 이어져 보인 것으로 만든다(AT_COVER_PERSIST_FRAMES)."""
        for k, back in ((901, 660), (902, 330)):
            self.step(r, k, t_ns - ms_ns(back), {})
        r.events.clear()

    def test_true_needs_the_blob_in_two_of_the_previous_three_steps(self):
        r = self.rig()
        threat = {'enemy_seen': True, 'enemy_yaw': 0.0}
        self.assertIsNone(self.step(r, 1, self.T, threat))
        self.assertIsNone(self.step(r, 2, self.T + ms_ns(330), threat))
        self.assertIs(self.step(r, 3, self.T + ms_ns(660), threat), True)
        r = self.rig()                                           # 앞 걸음이 1.5초보다 낡았으면 세지 않는다
        self.prime(r, self.T)
        self.assertIsNone(self.step(r, 3, self.T + ms_ns(AT_COVER_PERSIST_MS), threat))

    def test_one_earlier_step_or_a_step_pushed_out_of_the_lookback_does_not_count(self):
        threat = {'enemy_seen': True, 'enemy_yaw': 0.0}
        r = self.rig()
        self.step(r, 1, self.T, {})
        self.assertIsNone(self.step(r, 2, self.T + ms_ns(330), threat))          # 앞 걸음 하나만
        r = self.rig()
        for k in (1, 2):
            self.step(r, k, self.T + ms_ns(100 * k), {})
        r.dp._model.grid = col_grid({})                                          # 덩어리 없는 두 걸음
        for k in (3, 4):
            self.step(r, k, self.T + ms_ns(100 * k), {})
        r.dp._model.grid = blob_grid((6, 10, 1.0))
        self.assertIsNone(self.step(r, 5, self.T + ms_ns(500), threat))          # 뒤 세 걸음 중 하나만

    def test_step_writes_at_cover_to_the_blackboard_and_the_event(self):
        for threat, want in ((10.0, True), (90.0, False)):
            with self.subTest(threat=threat):
                r = self.rig()
                self.prime(r, self.T)
                self.assertIs(self.step(r, 1, self.T, {'enemy_seen': True, 'enemy_yaw': threat}), want)
                self.assertIs(r.events[0][2]['at_cover'], want)
        r = self.rig()
        self.assertIsNone(self.step(r, 1, self.T, {}))
        self.assertIn('at_cover', r.bb.snapshot())
        self.assertIsNone(r.events[0][2]['at_cover'])
        r = self.rig(grid=col_grid({}))
        self.assertIs(self.step(r, 1, self.T, {}), False)

    def test_the_observation_age_is_read_against_the_clock(self):
        r = self.rig()
        self.prime(r, self.T)
        r.clock.now_ms = 12_000
        r.bb.set('obs', obs(ms_ns(12_000), {'hit_direction_deg': 0.0}))
        r.source.put(1, t_ns=self.T)                              # 프레임 시각 기준이면 obs가 2초 미래다
        r.dp.step()
        self.assertIs(r.bb.get('at_cover'), True)

    def test_the_threat_is_remembered_in_world_yaw_for_three_seconds(self):
        yaw = FakeYaw((0.0, -10 ** 18))
        r = self.rig(yaw=yaw)
        self.prime(r, self.T)
        self.assertIs(self.step(r, 1, self.T, {'enemy_seen': True, 'enemy_yaw': 10.0}), True)
        self.assertIs(self.step(r, 2, self.T + ms_ns(1000), {}), True)
        yaw.val = (90.0, -10 ** 18)                               # 몸이 돌아 위협(world 10)은 -80도
        self.assertIs(self.step(r, 3, self.T + ms_ns(2000), {}), False)
        yaw.val = (0.0, -10 ** 18)
        self.prime(r, self.T + ms_ns(THREAT_HOLD_MS))
        self.assertIs(self.step(r, 4, self.T + ms_ns(THREAT_HOLD_MS), {}), True)
        self.assertIsNone(self.step(r, 5, self.T + ms_ns(THREAT_HOLD_MS + 1), {}))
        self.assertEqual(r.dp.stats()['errors'], 0)

    def test_the_remembered_world_yaw_includes_the_yaw_at_the_sighting(self):
        yaw = FakeYaw((90.0, -10 ** 18))
        r = self.rig(yaw=yaw)
        self.prime(r, self.T)
        self.assertIs(self.step(r, 1, self.T, {'hit_direction_deg': -90.0}), False)      # world 0
        yaw.val = (0.0, -10 ** 18)
        self.assertIs(self.step(r, 2, self.T + ms_ns(500), {}), True)

    def test_without_yaw_nothing_is_remembered(self):
        r = self.rig()
        self.prime(r, self.T)
        self.assertIs(self.step(r, 1, self.T, {'enemy_seen': True, 'enemy_yaw': 0.0}), True)
        self.assertIsNone(self.step(r, 2, self.T + ms_ns(500), {}))
        yaw = FakeYaw(None)
        r = self.rig(yaw=yaw)
        self.prime(r, self.T)
        self.assertIs(self.step(r, 1, self.T, {'enemy_seen': True, 'enemy_yaw': 0.0}), True)
        yaw.val = (0.0, -10 ** 18)
        self.assertIsNone(self.step(r, 2, self.T + ms_ns(500), {}))

    def test_a_failing_computation_writes_none_and_counts_an_error(self):
        r = self.rig()
        with mock.patch.object(depth, 'at_cover_from', side_effect=RuntimeError('boom')):
            self.assertIsNone(self.step(r, 1, self.T, {}))
        st = r.dp.stats()
        self.assertEqual(st['errors'], 1)
        self.assertIn('RuntimeError', st['last_error'])
        self.assertEqual(r.bb.get('view')['t_ns'], self.T)


class FakeMotion:
    """MotionTracker 대역. 받은 인자와 clear 수를 기록하고 정해 둔 값을 낸다."""

    VALUES = {'motion_stalled': True, 'stalled_ms': 1200, 'came_from_bearing_deg': -135.0}

    def __init__(self):
        self.calls = []
        self.cleared = 0
        self.fail = None
        self.clear_fail = None

    def clear(self):
        self.cleared += 1
        if self.clear_fail is not None:
            raise self.clear_fail

    def update(self, t_ns, rgb, yaw_deg, last_look_ns, move):
        if self.fail is not None:
            raise self.fail
        self.calls.append((t_ns, rgb.shape, yaw_deg, last_look_ns, move))
        return dict(self.VALUES)


NO_MOTION = {'motion_stalled': None, 'stalled_ms': None, 'came_from_bearing_deg': None}


class TestStepMotion(unittest.TestCase):
    T = ms_ns(10_000)
    YAW = (30.0, 7, True, (90.0, False))

    def rig(self, yaw, tracker):
        return Rig(model=FakeViewModel([0.0] * 16, col_grid({})), hfov_deg=80.0, yaw=yaw, motion=tracker)

    def step(self, r, frame_id, t_ns, state='gameplay'):
        if state is not None:
            r.bb.set('obs', Observation(t_ns, frame_id, state, 1.0, {}))
        r.source.put(frame_id, t_ns=t_ns)
        self.assertIsNotNone(r.dp.step())
        snap = r.bb.snapshot()
        return {k: snap[k] for k in NO_MOTION}

    def test_step_writes_the_motion_keys_with_the_view_and_the_event(self):
        tracker = FakeMotion()
        r = self.rig(FakeYaw(self.YAW), tracker)
        self.assertEqual(self.step(r, 1, self.T), FakeMotion.VALUES)
        self.assertEqual(tracker.calls, [(self.T, (H, W, 3), 30.0, 7, (90.0, False))])
        self.assertEqual(tracker.cleared, 0)
        for key, value in FakeMotion.VALUES.items():
            self.assertEqual(r.events[0][2][key], value)

    def test_without_a_tracker_the_keys_are_none(self):
        r = self.rig(FakeYaw(self.YAW), None)
        self.assertEqual(self.step(r, 1, self.T), NO_MOTION)
        self.assertEqual(r.dp.stats()['errors'], 0)

    def test_outside_gameplay_the_tracker_is_cleared_and_the_keys_are_none(self):
        for state in (None, 'menu', 'unknown'):
            with self.subTest(state=state):
                tracker = FakeMotion()
                r = self.rig(FakeYaw(self.YAW), tracker)
                self.assertEqual(self.step(r, 1, self.T, state=state), NO_MOTION)
                self.assertEqual((tracker.calls, tracker.cleared), ([], 1))

    def test_without_a_yaw_or_a_good_move_the_tracker_is_cleared(self):
        for val in (None, (30.0, 7), (30.0, 7, True), (30.0, 7, True, None), (30.0, 7, True, (0.0,)),
                    (30.0, 7, True, ('0', False)), (30.0, 7, True, (float('nan'), False)), (30.0, 7, True, (0.0, 1)),
                    (30.0, 7, True, (0.0, False), 5)):
            with self.subTest(val=val):
                tracker = FakeMotion()
                r = self.rig(FakeYaw(val), tracker)
                self.assertEqual(self.step(r, 1, self.T), NO_MOTION)
                self.assertEqual((tracker.calls, tracker.cleared), ([], 1))
                self.assertEqual(r.dp.stats()['errors'], 0)

    def test_a_move_of_an_earlier_step_is_not_reused(self):
        tracker = FakeMotion()
        yaw = FakeYaw(self.YAW)
        r = self.rig(yaw, tracker)
        self.step(r, 1, self.T)
        yaw.val = (30.0, 7, True)
        self.assertEqual(self.step(r, 2, self.T + ms_ns(300)), NO_MOTION)
        self.assertEqual((len(tracker.calls), tracker.cleared), (1, 1))

    def test_a_four_tuple_keeps_the_yaw_and_the_odometer(self):
        yaw = FakeYaw((30.0, 0, True, 'bad'))
        r = self.rig(yaw, FakeMotion())
        self.step(r, 1, self.T)
        self.step(r, 2, self.T + ms_ns(500))
        self.assertEqual(r.bb.get('depth_yaw_deg'), 30.0)
        self.assertEqual(r.dp._move_ms, 500.0)

    def test_a_failing_tracker_writes_none_and_counts_an_error(self):
        tracker = FakeMotion()
        tracker.fail = RuntimeError('boom')
        r = self.rig(FakeYaw(self.YAW), tracker)
        self.assertEqual(self.step(r, 1, self.T), NO_MOTION)
        st = r.dp.stats()
        self.assertEqual(st['errors'], 1)
        self.assertIn('RuntimeError', st['last_error'])
        self.assertEqual(r.bb.get('view')['t_ns'], self.T)

    def test_a_failing_tracker_is_cleared_even_if_clear_raises_too(self):
        for clear_fail, errors in ((None, 1), (ValueError('clear 고장'), 2)):
            with self.subTest(clear_fail=clear_fail):
                tracker = FakeMotion()
                tracker.fail = RuntimeError('boom')
                tracker.clear_fail = clear_fail
                r = self.rig(FakeYaw(self.YAW), tracker)
                self.assertEqual(self.step(r, 1, self.T), NO_MOTION)
                self.assertEqual(tracker.cleared, 1)
                st = r.dp.stats()
                self.assertEqual(st['errors'], errors)
                self.assertIn('RuntimeError', st['last_error'])
                self.assertEqual(r.bb.get('view')['t_ns'], self.T)

    def test_a_real_tracker_reports_the_way_walked(self):
        r = self.rig(FakeYaw((0.0, -10 ** 18, True, (0.0, False))), MotionTracker((0.0, 0.0, 1.0, 1.0)))
        got = [self.step(r, i, self.T + ms_ns(500 * i)) for i in (1, 2, 3)]
        self.assertEqual(got[-1], {**NO_MOTION, 'came_from_bearing_deg': 180.0})    # 검은 프레임이라 정체는 모른다
        self.assertEqual(r.dp.stats()['errors'], 0)


class TestMotionCues(unittest.TestCase):
    NOW = 5_000 * 1_000_000

    def snap(self, age_ms=100, **over):
        s = {'view': {'t_ns': self.NOW - ms_ns(age_ms)}, 'motion_stalled': True, 'stalled_ms': 1500,
             'came_from_bearing_deg': 170.0, 'depth_yaw_deg': 0.0}
        s.update(over)
        return s

    def test_fresh_values_are_passed_through(self):
        want = {'motion_stalled': True, 'stalled_ms': 1500, 'came_from_bearing_deg': 170.0}
        self.assertEqual(motion_cues(self.snap(), self.NOW), want)
        self.assertEqual(motion_cues(self.snap(age_ms=CUE_MAX_AGE_MS), self.NOW), want)
        got = motion_cues(self.snap(motion_stalled=False, stalled_ms=0), self.NOW)
        self.assertEqual((got['motion_stalled'], got['stalled_ms']), (False, 0))

    def test_stale_future_or_missing_view_is_all_none(self):
        self.assertEqual(motion_cues({}, self.NOW), NO_MOTION)
        self.assertEqual(motion_cues(self.snap(age_ms=CUE_MAX_AGE_MS + 1), self.NOW), NO_MOTION)
        self.assertEqual(motion_cues(self.snap(age_ms=-CUE_FUTURE_TOL_MS - 1), self.NOW), NO_MOTION)
        self.assertEqual(motion_cues(self.snap(age_ms=1500), self.NOW, max_age_ms=2000)['stalled_ms'], 1500)

    def test_bad_types_are_none(self):
        for bad in (None, 'x', float('nan')):
            with self.subTest(bad=bad):
                got = motion_cues(self.snap(motion_stalled=bad, stalled_ms=bad, came_from_bearing_deg=bad), self.NOW,
                                  yaw_deg=10.0)
                self.assertEqual(got, NO_MOTION)
        got = motion_cues(self.snap(motion_stalled=1, stalled_ms=True, came_from_bearing_deg=True), self.NOW)
        self.assertEqual(got, NO_MOTION)
        self.assertIsNone(motion_cues(self.snap(stalled_ms=1500.0), self.NOW)['stalled_ms'])

    def test_the_bearing_is_shifted_by_the_turn_since_the_frame(self):
        got = motion_cues(self.snap(), self.NOW, yaw_deg=-30.0)
        self.assertEqual(got['came_from_bearing_deg'], -160.0)          # 170 + 30 = 200 -> -160
        self.assertEqual(got['stalled_ms'], 1500)
        self.assertEqual(motion_cues(self.snap(), self.NOW, yaw_deg=20.0)['came_from_bearing_deg'], 150.0)
        for bad in (None, True, float('nan')):
            with self.subTest(bad=bad):
                self.assertEqual(motion_cues(self.snap(depth_yaw_deg=bad), self.NOW, yaw_deg=40.0)['came_from_bearing_deg'], 170.0)
                self.assertEqual(motion_cues(self.snap(), self.NOW, yaw_deg=bad)['came_from_bearing_deg'], 170.0)


def cell_grid(cells, cols=16, rows=9):
    """모두 0.0인 grid에서 cells {(행, 열): 값}만 바꾼 것."""
    g = [[0.0] * cols for _ in range(rows)]
    for (r, c), v in cells.items():
        g[r][c] = v
    return g


class TestThreatDistance(unittest.TestCase):
    def test_distance_and_band_boundaries(self):
        for g, want in ((10.0, (0.2, 'near')), (0.4, (5.0, 'near')), (0.39, (5.1, 'mid')), (0.08, (25.0, 'mid')),
                        (0.079, (25.3, 'far')), (0.05, (40.0, 'far')), (0.03, (40.0, 'far')), (0.029, (None, None)),
                        (0.0, (None, None)), (float('nan'), (None, None)), (float('inf'), (None, None))):
            with self.subTest(g=g):
                self.assertEqual(threat_distance([[g] * 16 for _ in range(9)], 0.5, 0.4), want)

    def test_the_cell_one_row_below_the_marker_is_read(self):
        grid = cell_grid({(4, 8): 0.4})
        self.assertEqual(threat_distance(grid, 0.5, 0.35), (5.0, 'near'))           # 표시는 3행, 몸은 4행
        self.assertEqual(threat_distance(grid, 0.5, 0.46), (None, None))            # 표시가 4행이면 5행을 본다

    def test_the_last_row_and_column_are_clamped(self):
        grid = cell_grid({(8, 15): 0.4})
        for x, y in ((1.0, 1.0), (0.99, 0.95), (1.0, 0.80)):
            with self.subTest(x=x, y=y):
                self.assertEqual(threat_distance(grid, x, y), (5.0, 'near'))


class TestStepThreatDist(unittest.TestCase):
    T = ms_ns(10_000)
    GRID_BY_COL = [[2.0 / (c + 1) for c in range(16)] for _ in range(9)]       # c열의 거리는 c + 1 m
    SEEN = {'enemy_seen': True, 'enemy_x': 2.5 / 16, 'enemy_y': 0.4,
            'enemy_chevron': True, 'enemy_chevron_x': 12.5 / 16, 'enemy_chevron_y': 0.4}
    MIDDLE = {'enemy_seen': True, 'enemy_x': 0.5, 'enemy_y': 0.4}                # 8열 = 9 m

    def rig(self, yaw=None):
        return Rig(model=FakeViewModel([0.0] * 16, self.GRID_BY_COL), hfov_deg=90.0, yaw=yaw)

    def step(self, r, frame_id, t_ns, signals=None, obs_t_ns=None, state='gameplay', now_ns=None):
        """obs를 둔 뒤 프레임 한 장을 돌려 bb의 (threat_dist_m, threat_dist_band)를 낸다. clock은 기본이 프레임과 obs 가운데 늦은 시각이다."""
        obs_t_ns = t_ns if obs_t_ns is None else obs_t_ns
        r.clock.now_ms = (max(t_ns, obs_t_ns) if now_ns is None else now_ns) / 1e6
        if signals is not None:
            r.bb.set('obs', Observation(obs_t_ns, frame_id, state, 1.0, signals))
        r.source.put(frame_id, t_ns=t_ns)
        self.assertIsNotNone(r.dp.step())
        snap = r.bb.snapshot()
        return snap['threat_dist_m'], snap['threat_dist_band']

    def test_step_writes_the_distance_to_the_blackboard_and_the_event(self):
        r = self.rig()
        self.assertEqual(self.step(r, 1, self.T, self.SEEN), (3.0, 'near'))
        self.assertEqual((r.events[0][2]['threat_dist_m'], r.events[0][2]['threat_dist_band']), (3.0, 'near'))
        self.assertEqual(threat_cues(r.bb.snapshot(), self.T), {'threat_dist_m': 3.0, 'threat_dist_band': 'near'})
        r = self.rig()
        self.assertEqual(self.step(r, 1, self.T), (None, None))                  # obs가 없다
        self.assertEqual((r.events[0][2]['threat_dist_m'], r.events[0][2]['threat_dist_band']), (None, None))
        self.assertEqual(r.dp.stats()['errors'], 0)

    def test_the_skull_comes_before_the_chevron(self):
        self.assertEqual(self.step(self.rig(), 1, self.T, self.SEEN), (3.0, 'near'))
        for over in ({'enemy_seen': False}, {'enemy_seen': 1}, {'enemy_x': -1.0}, {'enemy_y': -1.0}, {'enemy_x': 1.5},
                     {'enemy_y': float('nan')}, {'enemy_x': True}, {'enemy_x': None}):
            with self.subTest(over=over):
                self.assertEqual(self.step(self.rig(), 1, self.T, {**self.SEEN, **over}), (13.0, 'mid'))

    def test_without_a_usable_point_it_is_unknown(self):
        for signals in ({}, {**self.SEEN, 'enemy_seen': False, 'enemy_chevron': False},
                        {**self.SEEN, 'enemy_x': -1.0, 'enemy_chevron_y': -1.0},
                        {'enemy_cover': True, 'enemy_cover_yaw': 0.0}):
            with self.subTest(signals=signals):
                r = self.rig()
                self.assertEqual(self.step(r, 1, self.T, signals), (None, None))
                self.assertEqual(r.dp.stats()['errors'], 0)

    def test_outside_gameplay_it_is_unknown(self):
        for state in ('menu', 'unknown'):
            with self.subTest(state=state):
                self.assertEqual(self.step(self.rig(), 1, self.T, self.SEEN, state=state), (None, None))

    def test_the_observation_must_be_close_to_the_frame(self):
        for skew_ms, want in ((-THREAT_DIST_MAX_SKEW_MS, (3.0, 'near')), (-THREAT_DIST_MAX_SKEW_MS - 1, (None, None)),
                              (THREAT_DIST_MAX_SKEW_MS, (3.0, 'near')), (THREAT_DIST_MAX_SKEW_MS + 1, (None, None))):
            with self.subTest(skew_ms=skew_ms):
                self.assertEqual(self.step(self.rig(), 1, self.T, self.SEEN, obs_t_ns=self.T + ms_ns(skew_ms)), want)

    def test_the_observation_age_is_also_read_against_the_clock(self):
        got = self.step(self.rig(), 1, self.T, self.SEEN, now_ns=self.T + ms_ns(CUE_MAX_AGE_MS + 1))
        self.assertEqual(got, (None, None))

    def turned(self, yaw_before, yaw_after, obs_back_ms=300, signals=None):
        """T-300에 yaw_before, T에 yaw_after로 두 걸음을 돌리고 T-obs_back_ms의 obs로 T 걸음의 값을 낸다."""
        yaw = FakeYaw((yaw_before, -10 ** 18))
        r = self.rig(yaw)
        self.step(r, 1, self.T - ms_ns(300))
        yaw.val = (yaw_after, -10 ** 18)
        got = self.step(r, 2, self.T, self.MIDDLE if signals is None else signals, obs_t_ns=self.T - ms_ns(obs_back_ms))
        self.assertEqual(r.dp.stats()['errors'], 0)
        return got

    def test_a_turn_since_the_observation_moves_x_the_other_way(self):
        self.assertEqual(self.turned(0.0, 0.0), (9.0, 'mid'))
        self.assertEqual(self.turned(0.0, 10.0), (7.0, 'mid'))                 # 오른쪽으로 돌면 표적은 화면 왼쪽으로
        self.assertEqual(self.turned(0.0, -10.0), (10.0, 'mid'))
        self.assertEqual(self.turned(355.0, 365.0), (7.0, 'mid'))

    def test_the_yaw_at_the_observation_is_interpolated_and_clamped(self):
        self.assertEqual(self.turned(0.0, 10.0, obs_back_ms=150), (8.0, 'mid'))        # obs 때 yaw 5
        edge = 300 + THREAT_DIST_HIST_TOL_MS                                           # 기록의 맨 앞은 T-300이다
        self.assertEqual(self.turned(0.0, 10.0, obs_back_ms=edge), (7.0, 'mid'))       # 맨 앞보다 조금 앞이면 맨 앞 값
        self.assertEqual(self.turned(0.0, 10.0, obs_back_ms=edge + 1), (None, None))   # 더 앞이면 그때 yaw를 모른다

    def newer(self, now_yaw, obs_ahead_ms=200, clock_ahead_ms=200):
        """T의 프레임은 yaw 0이고 obs는 T+obs_ahead_ms다. 두 번째로 읽는 지금 yaw가 now_yaw(예외면 던진다)다."""
        reads = [(0.0, -10 ** 18), now_yaw]

        def yaw():
            got = reads.pop(0)
            if isinstance(got, BaseException):
                raise got
            return got

        r = self.rig(yaw)
        got = self.step(r, 1, self.T, self.MIDDLE, obs_t_ns=self.T + ms_ns(obs_ahead_ms),
                        now_ns=self.T + ms_ns(clock_ahead_ms))
        self.assertEqual(reads, [])                                    # 지금 yaw를 한 번 더 읽었다
        self.assertEqual(list(r.dp._yaw_hist), [(self.T, 0.0)])        # 임시 점은 기록에 남지 않는다
        return got, r.dp.stats()['errors']

    def test_a_turn_up_to_a_newer_observation_is_corrected(self):
        self.assertEqual(self.newer((40.0, -10 ** 18)), ((None, None), 0))
        self.assertEqual(self.newer((10.0, -10 ** 18)), ((10.0, 'mid'), 0))        # obs 때까지 오른쪽 10도: 프레임에서는 더 오른쪽
        self.assertEqual(self.newer((20.0, -10 ** 18), obs_ahead_ms=100), ((10.0, 'mid'), 0))      # 그 절반 시점은 10도
        self.assertEqual(self.newer((10.0, -10 ** 18), obs_ahead_ms=40, clock_ahead_ms=0), ((10.0, 'mid'), 0))  # obs가 clock보다 새것

    def test_an_unreadable_current_yaw_is_unknown(self):
        self.assertEqual(self.newer(None), ((None, None), 0))
        self.assertEqual(self.newer(('x', 0)), ((None, None), 0))
        self.assertEqual(self.newer(RuntimeError('boom')), ((None, None), 1))

    def test_a_large_turn_or_a_point_turned_off_screen_is_unknown(self):
        self.assertEqual(self.turned(0.0, THREAT_DIST_MAX_TURN_DEG), (6.0, 'mid'))
        self.assertEqual(self.turned(0.0, THREAT_DIST_MAX_TURN_DEG + 0.1), (None, None))
        self.assertEqual(self.turned(0.0, -THREAT_DIST_MAX_TURN_DEG - 0.1), (None, None))
        edge = {**self.MIDDLE, 'enemy_x': 0.01}
        self.assertEqual(self.turned(0.0, 10.0, signals=edge), (None, None))

    def test_a_step_without_yaw_uses_x_as_is_and_forgets_the_record(self):
        yaw = FakeYaw((0.0, -10 ** 18))
        r = self.rig(yaw)
        self.step(r, 1, self.T - ms_ns(600))
        yaw.val = None
        self.assertEqual(self.step(r, 2, self.T - ms_ns(300), self.MIDDLE, obs_t_ns=self.T - ms_ns(600)), (9.0, 'mid'))
        yaw.val = (10.0, -10 ** 18)
        self.assertEqual(self.step(r, 3, self.T, self.MIDDLE, obs_t_ns=self.T - ms_ns(300)), (None, None))   # 남은 기록은 T뿐이다

    def test_a_failing_computation_writes_none_and_counts_an_error(self):
        r = self.rig()
        with mock.patch.object(depth, 'threat_distance', side_effect=RuntimeError('boom')):
            self.assertEqual(self.step(r, 1, self.T, self.SEEN), (None, None))
        st = r.dp.stats()
        self.assertEqual(st['errors'], 1)
        self.assertIn('RuntimeError', st['last_error'])
        self.assertEqual(r.bb.get('view')['t_ns'], self.T)


class TestThreatCues(unittest.TestCase):
    NOW = 5_000 * 1_000_000
    NONE = {'threat_dist_m': None, 'threat_dist_band': None}

    def snap(self, age_ms=100, **over):
        s = {'view': {'t_ns': self.NOW - ms_ns(age_ms)}, 'threat_dist_m': 12.5, 'threat_dist_band': 'mid'}
        s.update(over)
        return s

    def test_fresh_values_are_passed_through(self):
        want = {'threat_dist_m': 12.5, 'threat_dist_band': 'mid'}
        self.assertEqual(threat_cues(self.snap(), self.NOW), want)
        self.assertEqual(threat_cues(self.snap(age_ms=CUE_MAX_AGE_MS), self.NOW), want)
        for band in ('near', 'mid', 'far'):
            self.assertEqual(threat_cues(self.snap(threat_dist_band=band), self.NOW)['threat_dist_band'], band)

    def test_stale_future_or_missing_view_is_all_none(self):
        self.assertEqual(threat_cues({}, self.NOW), self.NONE)
        self.assertEqual(threat_cues(self.snap(age_ms=CUE_MAX_AGE_MS + 1), self.NOW), self.NONE)
        self.assertEqual(threat_cues(self.snap(age_ms=-CUE_FUTURE_TOL_MS - 1), self.NOW), self.NONE)
        self.assertEqual(threat_cues(self.snap(age_ms=1500), self.NOW, max_age_ms=2000)['threat_dist_m'], 12.5)

    def test_bad_values_are_none(self):
        for bad in (None, True, 'x', float('nan'), float('inf')):
            with self.subTest(bad=bad):
                self.assertEqual(threat_cues(self.snap(threat_dist_m=bad, threat_dist_band=bad), self.NOW), self.NONE)
        self.assertIsNone(threat_cues(self.snap(threat_dist_band='NEAR'), self.NOW)['threat_dist_band'])


if __name__ == '__main__':
    unittest.main()
