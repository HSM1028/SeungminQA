"""timeline 스키마·버스·저장소 시험. 시계는 가짜, 스레드는 Event/join으로 맞춘다."""
import itertools
import json
import os
import tempfile
import threading
import unittest

from agent.contracts import EVENT_KINDS
from agent.timeline.bus import TimelineBus
from agent.timeline.schema import make_event, validate_event
from agent.timeline.store import JsonlWriter, iter_events, read_events


class StepClock:
    """부를 때마다 1씩 오르는 가짜 시계."""

    def __init__(self):
        self._c = itertools.count(1)

    def __call__(self):
        return next(self._c)


class ManualClock:
    def __init__(self, t=1000):
        self.t = t

    def __call__(self):
        return self.t


class SchemaTest(unittest.TestCase):
    def test_valid_event(self):
        ev = make_event(5, 'bt', 'progress', 's1', {'signal': 'x', 'value': 1})
        self.assertIsNone(validate_event(ev))

    def test_rejects_bad_events(self):
        good = make_event(5, 'bt', 'progress', 's1', {})
        bad = [
            None,
            [],
            {k: v for k, v in good.items() if k != 'src'},
            {**good, 'extra': 1},
            {**good, 't_ns': 1.5},
            {**good, 't_ns': True},
            {**good, 'src': 3},
            {**good, 'kind': 'nope'},
            {**good, 'session': None},
            {**good, 'data': None},
            {**good, 'data': {'x': object()}},
            {**good, 'data': [1]},
        ]
        for ev in bad:
            self.assertIsNotNone(validate_event(ev), ev)

    def test_all_contract_kinds_are_valid(self):
        for k in EVENT_KINDS:
            self.assertIsNone(validate_event(make_event(0, 's', k, 'x', {})))


class BusTest(unittest.TestCase):
    def test_order_preserved_single_thread(self):
        bus = TimelineBus('s', clock=StepClock())
        sub = bus.subscribe('all')
        for i in range(50):
            bus.emit('t', 'progress', {'signal': 'n', 'value': i})
        evs = sub.drain()
        self.assertEqual([e['data']['value'] for e in evs], list(range(50)))
        self.assertEqual([e['t_ns'] for e in evs], sorted(e['t_ns'] for e in evs))
        self.assertEqual(evs[0]['session'], 's')
        self.assertEqual(evs[0]['src'], 't')

    def test_order_by_time_with_many_threads(self):
        bus = TimelineBus('s', clock=StepClock())
        sub = bus.subscribe('all')
        start = threading.Event()

        def work(n):
            start.wait()
            for i in range(200):
                bus.emit(f'th{n}', 'progress', {'signal': 'n', 'value': i})

        threads = [threading.Thread(target=work, args=(n,)) for n in range(4)]
        for t in threads:
            t.start()
        start.set()
        for t in threads:
            t.join()
        evs = sub.drain()
        self.assertEqual(len(evs), 800)
        ts = [e['t_ns'] for e in evs]
        self.assertEqual(ts, sorted(ts))
        self.assertEqual(len(set(ts)), 800)
        for n in range(4):   # 스레드별 순서도 유지
            vals = [e['data']['value'] for e in evs if e['src'] == f'th{n}']
            self.assertEqual(vals, list(range(200)))

    def test_subscribe_filter(self):
        bus = TimelineBus('s', clock=StepClock())
        only = bus.subscribe('only', kinds={'progress'})
        everything = bus.subscribe('all')
        bus.emit('t', 'progress', {})
        bus.emit('t', 'tick_stats', {})
        bus.emit('t', 'progress', {})
        self.assertEqual([e['kind'] for e in only.drain()], ['progress', 'progress'])
        self.assertEqual(len(everything.drain()), 3)

    def test_each_subscriber_gets_every_event(self):
        bus = TimelineBus('s', clock=StepClock())
        a, b = bus.subscribe('a'), bus.subscribe('b')
        bus.emit('t', 'progress', {})
        self.assertIsNotNone(a.poll())
        self.assertIsNotNone(b.poll())
        self.assertIsNone(a.poll())

    def test_data_is_copied(self):
        bus = TimelineBus('s', clock=StepClock())
        sub = bus.subscribe('a')
        data = {'signal': 'x'}
        bus.emit('t', 'progress', data)
        data['signal'] = 'changed'
        self.assertEqual(sub.poll()['data']['signal'], 'x')

    def test_overflow_drops_oldest_and_reports_drop_event(self):
        bus = TimelineBus('s', clock=StepClock(), drop_report_s=0)
        slow = bus.subscribe('slow', maxsize=2, kinds={'progress'})
        watcher = bus.subscribe('watch', kinds={'drop'})
        for i in range(5):
            bus.emit('t', 'progress', {'signal': 'n', 'value': i})   # 막히면 여기서 멈춘다
        self.assertEqual(slow.dropped, 3)
        self.assertEqual([e['data']['value'] for e in slow.drain()], [3, 4])
        drops = watcher.drain()
        self.assertTrue(drops)
        for d in drops:
            self.assertEqual(d['kind'], 'drop')
            self.assertEqual(d['data']['subscriber'], 'slow')
        self.assertEqual(sum(d['data']['count'] for d in drops), 3)

    def test_drop_report_is_batched_by_clock(self):
        clock = ManualClock()
        bus = TimelineBus('s', clock=clock, drop_report_s=10)
        slow = bus.subscribe('slow', maxsize=2, kinds={'progress'})
        watcher = bus.subscribe('watch', kinds={'drop'})
        for i in range(5):
            bus.emit('t', 'progress', {})
        self.assertEqual(watcher.drain(), [])     # 아직 알릴 때가 아니다
        clock.t += 11 * 1_000_000_000
        bus.emit('t', 'progress', {})
        drops = watcher.drain()
        self.assertEqual(len(drops), 1)
        self.assertEqual(drops[0]['data'], {'subscriber': 'slow', 'count': 4})
        self.assertEqual(drops[0]['t_ns'], clock.t)
        self.assertEqual(slow.dropped, 4)

    def test_drop_event_does_not_recurse(self):
        """drop 사건을 받는 큐가 넘쳐도 drop 사건이 끝없이 늘지 않는다."""
        bus = TimelineBus('s', clock=StepClock(), drop_report_s=0)
        tiny = bus.subscribe('tiny', maxsize=1)    # 모든 kind를 받는다(drop 포함)
        for _ in range(20):
            bus.emit('t', 'progress', {})
        self.assertLessEqual(len(tiny), 1)
        self.assertEqual(bus.emitted, 20)

    def test_close_reports_remaining_drops_and_ends_get(self):
        bus = TimelineBus('s', clock=ManualClock(), drop_report_s=1000)
        slow = bus.subscribe('slow', maxsize=1, kinds={'progress'})
        watcher = bus.subscribe('watch', kinds={'drop'})
        for _ in range(3):
            bus.emit('t', 'progress', {})
        bus.close()
        drops = watcher.drain()
        self.assertEqual([d['data']['count'] for d in drops], [2])
        self.assertIsNotNone(slow.get(timeout=0))  # 남은 1건은 읽는다
        self.assertIsNone(slow.get(timeout=5))    # 닫혔으니 기다리지 않고 None
        bus.emit('t', 'progress', {})             # 닫힌 뒤 emit은 조용히 무시
        self.assertEqual(bus.emitted, 3)

    def test_emit_never_raises(self):
        def bad_clock():
            raise RuntimeError('clock down')

        bus = TimelineBus('s', clock=StepClock())
        sub = bus.subscribe('a')
        bus.emit('t', 'no_such_kind', {})
        bus.emit('t', 'progress', {'x': object()})
        bus.emit('t', 'progress', None)
        bus.emit('t', 'progress', 'text')
        bus.emit(None, 'progress', {})
        bus.emit('t', 'progress', {1: 'a', (2, 3): 'b'})
        bus.emit('t', ['progress'], {})
        self.assertEqual(sub.drain(), [])
        self.assertEqual(bus.invalid, 7)
        self.assertEqual(bus.emitted, 0)
        bus.emit('t', 'progress', {})
        self.assertEqual(len(sub.drain()), 1)

        broken = TimelineBus('s', clock=bad_clock)
        broken.emit('t', 'progress', {})          # 시계가 죽어도 던지지 않는다
        self.assertEqual(broken.errors, 1)

    def test_get_timeout_and_wake(self):
        bus = TimelineBus('s', clock=StepClock())
        sub = bus.subscribe('a')
        self.assertIsNone(sub.get(timeout=0))
        self.assertIsNone(sub.poll())
        result = []
        started = threading.Event()

        def waiter():
            started.set()
            result.append(sub.get())      # 무한 대기

        t = threading.Thread(target=waiter)
        t.start()
        started.wait()
        bus.emit('t', 'progress', {})
        t.join(5)
        self.assertFalse(t.is_alive())
        self.assertEqual(result[0]['kind'], 'progress')

        t2 = threading.Thread(target=lambda: result.append(sub.get()))
        t2.start()
        sub.wake()
        t2.join(5)
        self.assertFalse(t2.is_alive())
        self.assertIsNone(result[1])


class StoreTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.path = os.path.join(self._tmp.name, 'sub', 'timeline.jsonl')

    def test_flush_makes_events_readable_while_running(self):
        bus = TimelineBus('s', clock=StepClock())
        w = JsonlWriter(self.path, bus.subscribe('file'), flush_s=0)
        w.start()
        try:
            for i in range(10):
                bus.emit('t', 'progress', {'signal': 'n', 'value': i})
            self.assertTrue(w.wait_flushed(10, timeout=10))
            evs = read_events(self.path)      # 아직 stop 전이다
            self.assertEqual([e['data']['value'] for e in evs], list(range(10)))
        finally:
            w.stop()

    def test_stop_writes_everything(self):
        bus = TimelineBus('s', clock=StepClock())
        w = JsonlWriter(self.path, bus.subscribe('file'), flush_s=3600)
        w.start()
        for i in range(500):
            bus.emit('t', 'progress', {'signal': 'n', 'value': i})
        w.stop()
        evs = read_events(self.path)
        self.assertEqual([e['data']['value'] for e in evs], list(range(500)))
        self.assertEqual(w.written, 500)
        self.assertEqual(w.flushed, 500)

    def test_events_queued_before_start_are_written(self):
        bus = TimelineBus('s', clock=StepClock())
        sub = bus.subscribe('file')
        for i in range(30):
            bus.emit('t', 'progress', {'value': i})
        w = JsonlWriter(self.path, sub)
        w.start()
        w.stop()
        self.assertEqual(len(read_events(self.path)), 30)

    def test_writer_ends_when_bus_closes(self):
        bus = TimelineBus('s', clock=StepClock())
        w = JsonlWriter(self.path, bus.subscribe('file'), flush_s=3600)
        w.start()
        bus.emit('t', 'progress', {})
        bus.close()
        w._thread.join(10)
        self.assertFalse(w._thread.is_alive())
        self.assertEqual(len(read_events(self.path)), 1)

    def test_one_line_per_event_and_utf8(self):
        bus = TimelineBus('s', clock=StepClock())
        w = JsonlWriter(self.path, bus.subscribe('file'))
        w.start()
        bus.emit('t', 'objective_start', {'id': 1, 'type': 'go', 'text': '문으로 가라\n두 줄'})
        w.stop()
        with open(self.path, 'rb') as f:
            raw = f.read()
        self.assertEqual(raw.count(b'\n'), 1)
        self.assertIn('문으로 가라'.encode('utf-8'), raw)     # ensure_ascii=False
        self.assertEqual(read_events(self.path)[0]['data']['text'], '문으로 가라\n두 줄')

    def test_append_to_existing_file(self):
        for _ in range(2):
            bus = TimelineBus('s', clock=StepClock())
            w = JsonlWriter(self.path, bus.subscribe('file'))
            w.start()
            bus.emit('t', 'progress', {})
            w.stop()
        self.assertEqual(len(read_events(self.path)), 2)

    def test_truncated_tail_is_dropped(self):
        os.makedirs(os.path.dirname(self.path))
        good = [make_event(i, 't', 'progress', 's', {'value': i}) for i in range(3)]
        with open(self.path, 'wb') as f:
            for ev in good:
                f.write((json.dumps(ev, ensure_ascii=False) + '\n').encode('utf-8'))
            f.write(b'{"t_ns": 4, "src": "t", "ki')           # 잘린 마지막 줄
        self.assertEqual(read_events(self.path), good)
        self.assertEqual(list(iter_events(self.path)), good)

    def test_truncated_in_middle_of_multibyte_char(self):
        os.makedirs(os.path.dirname(self.path))
        ev = make_event(1, 't', 'objective_start', 's', {'text': '가나다'})
        line = (json.dumps(ev, ensure_ascii=False) + '\n').encode('utf-8')
        with open(self.path, 'wb') as f:
            f.write(line)
            f.write(line[:-6])      # 한글 한가운데에서 잘림
        self.assertEqual(read_events(self.path), [ev])

    def test_empty_file_and_blank_lines(self):
        os.makedirs(os.path.dirname(self.path))
        with open(self.path, 'wb') as f:
            f.write(b'\n\n')
        self.assertEqual(read_events(self.path), [])


if __name__ == '__main__':
    unittest.main()
