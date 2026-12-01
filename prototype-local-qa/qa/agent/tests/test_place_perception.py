"""perception.place 단위 시험. torch 없이 돈다. 가짜 인코더·소스·시계로 step()을 직접 부른다.

encoder 모듈의 전처리 함수(jpeg_roundtrip, encoder_input, normalize_rows)는 실제 것을 쓴다(CPU에서 돈다).
"""
import ast
import inspect
import threading
import time
import unittest
from unittest import mock

import numpy as np

from agent.contracts import Blackboard, Frame
from agent.perception import encoder, place
from agent.perception.place import PlacePerception

H, W = 360, 640
D = 8


class FakeClock:
    def __init__(self):
        self.now_ms = 0

    def __call__(self):
        return int(self.now_ms * 1_000_000)


def make_image(seed=0):
    return np.random.default_rng(seed).integers(0, 256, size=(H, W, 3), dtype=np.uint8)


class FakeSource:
    def __init__(self):
        self.frame = None

    def put(self, frame_id, t_ns=0, seed=0):
        self.frame = Frame(frame_id, t_ns, make_image(seed))

    def latest(self):
        return self.frame


class FakeEncode:
    """받은 묶음을 기록하고 정해 둔 서술자를 돌려준다."""

    def __init__(self, clock=None, cost_ms=0):
        self.clock = clock
        self.cost_ms = cost_ms
        self.calls = 0
        self.batches = []
        self.fail = None
        self.nan = False

    def __call__(self, batch):
        self.calls += 1
        self.batches.append(np.array(batch))
        if self.clock is not None:
            self.clock.now_ms += self.cost_ms
        if self.fail is not None:
            raise self.fail
        mean = np.arange(1, D + 1, dtype=np.float32)[None] * (self.calls + 1)
        if self.nan:
            mean = mean.copy()
            mean[0, 3] = np.nan
        return {'cls': mean * 0.5, 'mean': mean}


class Rig:
    def __init__(self, encode=None, **kw):
        self.clock = FakeClock()
        self.source = FakeSource()
        self.bb = Blackboard()
        self.encode = encode if encode is not None else FakeEncode(clock=self.clock)
        self.pp = PlacePerception(self.source, self.bb, encode=self.encode, clock=self.clock, **kw)


class TestStep(unittest.TestCase):
    def test_blackboard_format(self):
        r = Rig()
        r.source.put(7, t_ns=12_345)
        out = r.pp.step()
        pv = r.bb.get('place_vec')
        self.assertEqual(set(pv), {'t_ns', 'frame_id', 'vec'})
        self.assertEqual(pv['t_ns'], 12_345)
        self.assertEqual(pv['frame_id'], 7)
        self.assertIs(type(pv['t_ns']), int)
        self.assertIs(type(pv['frame_id']), int)
        self.assertEqual(pv['vec'].dtype, np.float32)
        self.assertEqual(pv['vec'].shape, (D,))
        self.assertAlmostEqual(float(np.linalg.norm(pv['vec'])), 1.0, places=5)
        self.assertIs(out, pv)

    def test_place_vec_is_replaced_whole(self):
        r = Rig()
        r.source.put(1, t_ns=1)
        r.pp.step()
        first = r.bb.get('place_vec')
        r.source.put(2, t_ns=2)
        r.pp.step()
        second = r.bb.get('place_vec')
        self.assertIsNot(first, second)
        self.assertEqual(first['t_ns'], 1)
        self.assertEqual(second['t_ns'], 2)

    def test_same_frame_is_skipped(self):
        r = Rig()
        r.source.put(1)
        self.assertIsNotNone(r.pp.step())
        self.assertIsNone(r.pp.step())
        self.assertEqual(r.encode.calls, 1)
        r.source.put(2)
        self.assertIsNotNone(r.pp.step())
        self.assertEqual(r.encode.calls, 2)
        self.assertEqual(r.pp.stats()['processed'], 2)

    def test_no_frame_does_nothing(self):
        r = Rig()
        self.assertIsNone(r.pp.step())
        self.assertIsNone(r.bb.get('place_vec'))
        self.assertEqual(r.encode.calls, 0)

    def test_encoder_gets_jpeg_roundtrip_input(self):
        r = Rig()
        r.source.put(1, seed=3)
        r.pp.step()
        self.assertEqual(len(r.encode.batches), 1)
        batch = r.encode.batches[0]
        self.assertEqual(batch.shape, (1, 224, 224, 3))
        expect = encoder.encoder_input(encoder.jpeg_roundtrip(make_image(3)))
        self.assertTrue(np.array_equal(batch[0], expect))

    def test_nan_is_counted_and_blackboard_keeps_previous(self):
        r = Rig()
        r.source.put(1, t_ns=1)
        r.pp.step()
        before = r.bb.get('place_vec')
        r.encode.nan = True
        r.source.put(2, t_ns=2)
        self.assertIsNone(r.pp.step())
        st = r.pp.stats()
        self.assertEqual(st['errors'], 1)
        self.assertEqual(st['processed'], 1)
        self.assertTrue(st['available'])
        self.assertIs(r.bb.get('place_vec'), before)

    def test_encode_exception_is_counted_and_next_frame_is_fine(self):
        r = Rig()
        r.encode.fail = RuntimeError('인코더 고장')
        r.source.put(1, t_ns=1)
        self.assertIsNone(r.pp.step())                  # 던지지 않는다
        st = r.pp.stats()
        self.assertEqual(st['errors'], 1)
        self.assertIn('RuntimeError', st['last_error'])
        self.assertTrue(st['available'])
        self.assertIsNone(r.bb.get('place_vec'))
        r.encode.fail = None
        r.source.put(2, t_ns=2)
        self.assertIsNotNone(r.pp.step())
        self.assertEqual(r.bb.get('place_vec')['t_ns'], 2)
        self.assertEqual(r.pp.stats()['errors'], 1)

    def test_source_exception_is_counted(self):
        class Bad:
            def latest(self):
                raise RuntimeError('캡처 고장')

        r = Rig()
        r.pp._source = Bad()
        self.assertIsNone(r.pp.step())
        self.assertEqual(r.pp.stats()['errors'], 1)

    def test_stats_for_injected_encoder(self):
        r = Rig()
        r.encode.cost_ms = 40
        r.source.put(1)
        r.pp.step()
        st = r.pp.stats()
        self.assertEqual(set(st), {'processed', 'errors', 'last_error', 'available', 'load_ms',
                                   'ms_p50', 'ms_p95', 'vram_peak_mb'})
        self.assertIsNone(st['load_ms'])
        self.assertIsNone(st['vram_peak_mb'])
        self.assertEqual(st['ms_p50'], 40.0)
        self.assertEqual(st['ms_p95'], 40.0)


class TestLoad(unittest.TestCase):
    def test_construct_does_not_load(self):
        with mock.patch.object(encoder, 'load_encoder') as load:
            PlacePerception(FakeSource(), Blackboard())
            load.assert_not_called()

    def test_first_step_loads_once_and_records_load_ms(self):
        fake = FakeEncode()
        src = FakeSource()
        src.put(1)
        with mock.patch.object(encoder, 'load_encoder', return_value=fake) as load:
            pp = PlacePerception(src, Blackboard(), encoder_name='dinov2_test')
            self.assertIsNotNone(pp.step())
            src.put(2)
            self.assertIsNotNone(pp.step())
            load.assert_called_once_with('dinov2_test')
        self.assertEqual(fake.calls, 2)
        self.assertGreaterEqual(pp.stats()['load_ms'], 0.0)

    def test_load_failure_turns_off_and_does_not_retry(self):
        src = FakeSource()
        src.put(1)
        with mock.patch.object(encoder, 'load_encoder', side_effect=ValueError('가중치 없음')) as load:
            pp = PlacePerception(src, Blackboard())
            self.assertTrue(pp.available)
            self.assertIsNone(pp.step())
            self.assertFalse(pp.available)
            st = pp.stats()
            self.assertFalse(st['available'])
            self.assertIn('ValueError', st['last_error'])
            self.assertIsNone(st['load_ms'])
            src.put(2)
            self.assertIsNone(pp.step())
            pp.start()
            self.assertIsNone(pp._thread)
            self.assertEqual(load.call_count, 1)
        self.assertIsNone(pp._bb.get('place_vec'))

    def test_load_failure_with_any_exception(self):
        src = FakeSource()
        src.put(1)
        with mock.patch.object(encoder, 'load_encoder', side_effect=ImportError('torch 없음')):
            pp = PlacePerception(src, Blackboard())
            self.assertIsNone(pp.step())
            self.assertFalse(pp.available)
            self.assertIn('ImportError', pp.stats()['last_error'])


class TestConstruct(unittest.TestCase):
    def test_hz_must_be_positive(self):
        with self.assertRaises(ValueError):
            PlacePerception(FakeSource(), Blackboard(), encode=FakeEncode(), hz=0)
        with self.assertRaises(ValueError):
            PlacePerception(FakeSource(), Blackboard(), encode=FakeEncode(), hz=-1)


class TestThread(unittest.TestCase):
    def test_thread_runs_and_stops(self):
        bb = Blackboard()
        src = FakeSource()
        src.put(1, t_ns=9)
        pp = PlacePerception(src, bb, encode=FakeEncode(), hz=200)
        pp.start()
        try:
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and bb.get('place_vec') is None:
                time.sleep(0.005)
        finally:
            pp.stop()
        self.assertEqual(pp._thread.name, 'place-perception')
        self.assertFalse(pp._thread.is_alive())
        self.assertEqual(bb.get('place_vec')['t_ns'], 9)

    def test_encode_exception_does_not_kill_thread(self):
        enc = FakeEncode()
        enc.fail = RuntimeError('인코더 고장')
        src = FakeSource()
        src.put(1)
        pp = PlacePerception(src, Blackboard(), encode=enc, hz=200)
        pp.start()
        try:
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and pp.stats()['errors'] == 0:
                time.sleep(0.005)
            self.assertTrue(pp._thread.is_alive())
        finally:
            pp.stop()
        self.assertEqual(pp.stats()['errors'], 1)

    def test_start_twice_keeps_one_thread(self):
        pp = PlacePerception(FakeSource(), Blackboard(), encode=FakeEncode(), hz=50)
        pp.start()
        t = pp._thread
        pp.start()
        try:
            self.assertIs(pp._thread, t)
        finally:
            pp.stop()

    def test_first_load_runs_in_thread_not_in_start(self):
        gate = threading.Event()
        started = threading.Event()
        threads = []

        def slow_load(name):
            threads.append(threading.current_thread())
            started.set()
            gate.wait(2.0)
            return FakeEncode()

        src = FakeSource()
        src.put(1)
        with mock.patch.object(encoder, 'load_encoder', side_effect=slow_load):
            pp = PlacePerception(src, Blackboard(), hz=100)
            t0 = time.monotonic()
            pp.start()
            try:
                self.assertLess(time.monotonic() - t0, 0.5)
                self.assertTrue(started.wait(2.0))
                self.assertIsNot(threads[0], threading.current_thread())
            finally:
                gate.set()
                pp.stop()


class TestNoEagerTorch(unittest.TestCase):
    def test_no_module_level_heavy_import(self):
        """torch·timm·agent.eval 가져오기는 모듈 최상단에 없다."""
        tree = ast.parse(inspect.getsource(place))
        heavy = ('torch', 'timm')
        for node in tree.body:
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or '']
            else:
                continue
            for n in names:
                self.assertNotIn(n.split('.')[0], heavy, f'모듈 최상단에서 {n}을 가져온다')
                self.assertFalse(n == 'agent.eval' or n.startswith('agent.eval.'),
                                 f'모듈 최상단에서 {n}을 가져온다')


if __name__ == '__main__':
    unittest.main()
