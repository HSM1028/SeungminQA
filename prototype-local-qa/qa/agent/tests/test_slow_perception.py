"""perception.slow 단위 시험. 가짜 OCR·가짜 소스·가짜 시계로 step()을 직접 부른다."""
import threading
import time
import unittest

import numpy as np

from agent.contracts import EVENT_DATA, EVENT_KINDS, Blackboard, Frame
from agent.perception.ocr import OcrUnavailable
from agent.perception.slow import SlowPerception

H, W = 100, 200
ROIS = {'prompt': [0.0, 0.0, 0.5, 0.5], 'task': [0.5, 0.5, 1.0, 0.75]}   # 잘린 크기: (50, 100), (25, 100)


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


class FakeOcr:
    """crop 크기로 영역을 구분해 정해 둔 글자를 돌려준다. 받은 이미지 모양을 기록한다."""

    def __init__(self, answers=None):
        self.answers = dict(answers or {})
        self.shapes = []
        self.errors = 0
        self.last_error = None

    def read(self, image):
        self.shapes.append(image.shape)
        return self.answers.get(image.shape[:2], '')


class Rig:
    def __init__(self, ocr=None, rois=ROIS, **kw):
        self.clock = FakeClock()
        self.source = FakeSource()
        self.bb = Blackboard()
        self.events = []
        self.ocr = ocr if ocr is not None else FakeOcr({(50, 100): 'Hold E'})
        self.sp = SlowPerception(self.source, rois, self.ocr, self.bb, clock=self.clock,
                                 emit=lambda s, k, d: self.events.append((s, k, dict(d))), **kw)


class TestStep(unittest.TestCase):
    def test_crops_each_region_by_ratio(self):
        r = Rig()
        r.source.put(1)
        r.sp.step()
        self.assertEqual(r.ocr.shapes, [(50, 100, 3), (25, 100, 3)])
        r2 = Rig(rois={'a': [0.0, 0.0, 0.25, 0.5], 'b': [0.5, 0.0, 1.0, 1.0]})
        r2.source.put(1)
        r2.sp.step()
        self.assertEqual(r2.ocr.shapes, [(50, 50, 3), (100, 100, 3)])

    def test_blackboard_format(self):
        r = Rig(ocr=FakeOcr({(50, 100): ' Hold  E\n'}))
        r.source.put(1, t_ns=7_000)
        r.sp.step()
        text = r.bb.get('text')
        self.assertEqual(set(text), {'prompt', 'task'})
        self.assertEqual(text['prompt'], {'text': 'hold e', 'raw': ' Hold  E\n', 't_ns': 7_000})

    def test_text_is_replaced_whole(self):
        r = Rig()
        r.source.put(1)
        r.sp.step()
        first = r.bb.get('text')
        r.source.put(2, t_ns=5)
        r.sp.step()
        second = r.bb.get('text')
        self.assertIsNot(first, second)
        self.assertEqual(first['prompt']['t_ns'], 0)
        self.assertEqual(second['prompt']['t_ns'], 5)

    def test_event_only_for_changed_regions(self):
        r = Rig(ocr=FakeOcr({(50, 100): 'Hold E'}))
        r.source.put(1)
        r.sp.step()
        kinds = [(k, d['roi'], d['text']) for _, k, d in r.events]
        self.assertEqual(kinds, [('text_read', 'prompt', 'hold e')])    # task는 빈 글자라 변화 없음
        r.source.put(2)
        r.sp.step()
        self.assertEqual(len(r.events), 1)                              # 같은 글자
        r.ocr.answers[(50, 100)] = 'Terminal ON'
        r.source.put(3)
        r.sp.step()
        self.assertEqual([e[2]['text'] for e in r.events], ['hold e', 'terminal on'])
        r.ocr.answers[(50, 100)] = ''
        r.source.put(4)
        r.sp.step()
        self.assertEqual(r.events[-1][2]['text'], '')                   # 사라진 것도 변화

    def test_event_shape_matches_contract(self):
        r = Rig(ocr=FakeOcr({(50, 100): 'Hold E'}))
        r.clock.now_ms = 0
        r.source.put(1)
        r.sp.step()
        src, kind, data = r.events[0]
        self.assertIn(kind, EVENT_KINDS)
        self.assertEqual(set(data), {k.strip() for k in EVENT_DATA[kind].split(',')})
        self.assertEqual(src, 'perception')
        self.assertEqual(data['ms'], 0.0)

    def test_same_frame_is_skipped(self):
        r = Rig()
        r.source.put(1)
        self.assertIsNotNone(r.sp.step())
        n = len(r.ocr.shapes)
        self.assertIsNone(r.sp.step())
        self.assertEqual(len(r.ocr.shapes), n)
        r.source.put(2)
        self.assertIsNotNone(r.sp.step())
        self.assertEqual(r.sp.stats()['processed'], 2)

    def test_no_frame_does_nothing(self):
        r = Rig()
        self.assertIsNone(r.sp.step())
        self.assertIsNone(r.bb.get('text'))

    def test_ocr_exception_keeps_running_and_keeps_old_text(self):
        class Flaky(FakeOcr):
            def __init__(self):
                super().__init__({(50, 100): 'Hold E'})
                self.fail = False

            def read(self, image):
                if self.fail:
                    raise RuntimeError('ocr 고장')
                return super().read(image)

        ocr = Flaky()
        r = Rig(ocr=ocr)
        r.source.put(1, t_ns=1)
        r.sp.step()
        ocr.fail = True
        r.source.put(2, t_ns=2)
        r.sp.step()                                    # 던지지 않는다
        st = r.sp.stats()
        self.assertEqual(st['errors'], 2)              # 영역 두 개
        self.assertIn('RuntimeError', st['last_error'])
        self.assertEqual(r.bb.get('text')['prompt']['text'], 'hold e')
        self.assertEqual(r.bb.get('text')['prompt']['t_ns'], 1)         # 지난 값을 그대로 둔다
        ocr.fail = False
        r.source.put(3, t_ns=3)
        r.sp.step()
        self.assertEqual(r.bb.get('text')['prompt']['t_ns'], 3)
        self.assertEqual(len(r.events), 1)                              # 같은 글자라 사건은 한 번

    def test_error_counted_by_ocr_itself_keeps_old_text(self):
        class Counting(FakeOcr):
            def read(self, image):
                self.errors += 1
                self.last_error = 'timeout'
                return ''

        ocr = Counting()
        r = Rig(ocr=ocr)
        r.source.put(1)
        r.sp.step()
        self.assertEqual(r.sp.stats()['errors'], 2)
        self.assertEqual(r.events, [])

    def test_source_exception_is_counted(self):
        class Bad:
            def latest(self):
                raise RuntimeError('캡처 고장')

        r = Rig()
        r.sp._source = Bad()
        self.assertIsNone(r.sp.step())
        self.assertEqual(r.sp.stats()['errors'], 1)

    def test_emit_exception_is_counted(self):
        def bad_emit(*a):
            raise RuntimeError('타임라인 고장')

        r = Rig(ocr=FakeOcr({(50, 100): 'Hold E'}))
        r.sp._emit = bad_emit
        r.source.put(1)
        r.sp.step()
        self.assertEqual(r.sp.stats()['errors'], 1)
        self.assertEqual(r.bb.get('text')['prompt']['text'], 'hold e')

    def test_no_regions_does_nothing(self):
        r = Rig(rois={})
        r.source.put(1)
        self.assertIsNone(r.sp.step())
        self.assertIsNone(r.bb.get('text'))
        self.assertEqual(r.ocr.shapes, [])
        r.sp.start()
        self.assertIsNone(r.sp._thread)

    def test_ocr_time_is_measured_with_injected_clock(self):
        class Slow(FakeOcr):
            def __init__(self, clock):
                super().__init__({(50, 100): 'Hold E'})
                self.clock = clock

            def read(self, image):
                self.clock.now_ms += 40
                return super().read(image)

        r = Rig()
        r.sp._ocr = Slow(r.clock)
        r.source.put(1)
        r.sp.step()
        self.assertEqual(r.events[0][2]['ms'], 40.0)


class TestAvailability(unittest.TestCase):
    def test_none_ocr_is_unavailable_and_starts_no_thread(self):
        bb = Blackboard()
        sp = SlowPerception(FakeSource(), ROIS, None, bb, clock=FakeClock())
        self.assertFalse(sp.available)
        sp.start()
        self.assertIsNone(sp._thread)
        sp.stop()

    def test_ocr_unavailable_during_step_turns_off(self):
        class Gone(FakeOcr):
            def read(self, image):
                raise OcrUnavailable('없음')

        r = Rig(ocr=Gone())
        self.assertTrue(r.sp.available)
        r.source.put(1)
        r.sp.step()
        self.assertFalse(r.sp.available)
        self.assertFalse(r.sp.stats()['available'])
        r.source.put(2)
        self.assertIsNone(r.sp.step())
        r.sp.start()
        self.assertIsNone(r.sp._thread)


class TestThread(unittest.TestCase):
    def test_thread_reads_and_stops(self):
        done = threading.Event()

        class Signal(FakeOcr):
            def read(self, image):
                done.set()
                return 'Hold E'

        bb = Blackboard()
        src = FakeSource()
        src.put(1)
        sp = SlowPerception(src, ROIS, Signal(), bb, hz=200)
        sp.start()
        try:
            self.assertTrue(done.wait(2.0))
        finally:
            sp.stop()
        self.assertFalse(sp._thread.is_alive())
        self.assertEqual(bb.get('text')['prompt']['text'], 'hold e')

    def test_thread_survives_ocr_failures(self):
        calls = []

        class Flaky(FakeOcr):
            def read(self, image):
                calls.append(1)
                if len(calls) <= 2:
                    raise RuntimeError('고장')
                return 'Hold E'

        bb = Blackboard()
        src = FakeSource()
        sp = SlowPerception(src, {'a': [0, 0, 1, 1]}, Flaky(), bb, hz=500)
        sp.start()
        try:
            deadline = time.monotonic() + 3.0
            i = 0
            while time.monotonic() < deadline and not bb.get('text'):
                i += 1
                src.put(i)
                time.sleep(0.005)
        finally:
            sp.stop()
        self.assertGreaterEqual(sp.stats()['errors'], 2)
        self.assertEqual(bb.get('text')['a']['text'], 'hold e')

    def test_start_twice_keeps_one_thread(self):
        sp = SlowPerception(FakeSource(), ROIS, FakeOcr(), Blackboard(), hz=50)
        sp.start()
        t = sp._thread
        sp.start()
        try:
            self.assertIs(sp._thread, t)
        finally:
            sp.stop()


class TestConstruct(unittest.TestCase):
    def test_hz_must_be_positive(self):
        with self.assertRaises(ValueError):
            SlowPerception(FakeSource(), ROIS, FakeOcr(), Blackboard(), hz=0)


if __name__ == '__main__':
    unittest.main()
