"""perception.depth 단위 시험. torch 없이 돈다. 가짜 모델·가짜 소스·가짜 시계로 step()을 직접 부른다."""
import ast
import inspect
import threading
import time
import unittest

import numpy as np

from agent.contracts import Blackboard, Frame
from agent.perception import depth
from agent.perception.depth import (GRID, DepthPerception, DepthUnavailable, grid_from_disparity, input_size,
                                    strips_from_disparity)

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


class TestStep(unittest.TestCase):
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
        self.assertEqual(set(data), {'frame_id', 'strips', 'ms'})
        self.assertEqual(data['frame_id'], 3)
        self.assertEqual(len(data['strips']), 16)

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


if __name__ == '__main__':
    unittest.main()
