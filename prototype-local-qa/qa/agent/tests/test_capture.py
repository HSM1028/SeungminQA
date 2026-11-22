"""capture 단위 시험. 가짜 백엔드와 가짜 시계로 스레드 없이 step()을 돌린다."""
import threading
import unittest

import numpy as np

from agent.contracts import EVENT_DATA, FrameSource
from agent.harness import capture as cap

MS = 1_000_000


class FakeClock:
    def __init__(self, start=1_000 * MS):
        self.now = start

    def __call__(self):
        return self.now

    def advance(self, ms):
        self.now += int(ms * MS)


class FakeBackend:
    """items를 차례로 준다. ndarray는 이미지, None은 변화 없음, 예외 인스턴스는 던진다.
    다 쓰면 마지막 항목을 반복한다. cost_ms는 grab이 시계를 얼마나 쓰는지."""
    name = 'fake'

    def __init__(self, clock, items, cost_ms=2):
        self.clock = clock
        self.items = list(items)
        self.cost_ms = cost_ms
        self.calls = 0
        self.closed = False

    def grab(self):
        self.calls += 1
        item = self.items.pop(0) if len(self.items) > 1 else self.items[0]
        self.clock.advance(self.cost_ms(self.calls) if callable(self.cost_ms) else self.cost_ms)
        if isinstance(item, Exception):
            raise item
        return item

    def close(self):
        self.closed = True


def img(v=0):
    return np.full((4, 6, 3), v, dtype=np.uint8)


class Events:
    def __init__(self, clock):
        self.clock = clock
        self.items = []

    def __call__(self, src, kind, data):
        self.items.append((self.clock(), src, kind, dict(data)))

    def of(self, kind):
        return [e for e in self.items if e[2] == kind]


def make(items, cost_ms=2, **kw):
    clock = FakeClock()
    backend = FakeBackend(clock, items, cost_ms)
    events = Events(clock)
    ct = cap.CaptureThread(backend, clock=clock, emit=events, **kw)
    return ct, backend, clock, events


def run(ct, clock, n, tick_ms=25):
    """step()을 n번 돌린다. 한 틱이 tick_ms가 되도록 grab 비용을 뺀 만큼 시계를 민다."""
    for _ in range(n):
        t0 = clock.now
        ct.step()
        spent = (clock.now - t0) / MS
        if tick_ms > spent:
            clock.advance(tick_ms - spent)


class StepTests(unittest.TestCase):
    def test_ids_and_times_increase(self):
        ct, _, clock, _ = make([img(1), img(2), img(3)])
        frames = []
        for _ in range(3):
            frames.append(ct.step())
            clock.advance(30)
        self.assertEqual([f.frame_id for f in frames], [1, 2, 3])
        self.assertTrue(frames[0].t_ns < frames[1].t_ns < frames[2].t_ns)
        self.assertEqual(frames[0].image.shape, (4, 6, 3))

    def test_is_frame_source(self):
        ct, *_ = make([img()])
        self.assertIsInstance(ct, FrameSource)

    def test_latest_none_without_frames(self):
        ct, *_ = make([img()])
        self.assertIsNone(ct.latest())
        self.assertEqual(ct.recent(), [])

    def test_ring_size_kept(self):
        ct, _, clock, _ = make([img(i) for i in range(6)], ring=3)
        run(ct, clock, 5)
        self.assertEqual([f.frame_id for f in ct.recent()], [3, 4, 5])
        self.assertEqual(ct.latest().frame_id, 5)

    def test_unchanged_republishes_previous_image_with_new_time(self):
        first = img(9)
        ct, _, clock, _ = make([first, None], ring=3)
        f1 = ct.step()
        clock.advance(33)
        f2 = ct.step()
        self.assertEqual(f2.frame_id, f1.frame_id + 1)
        self.assertGreater(f2.t_ns, f1.t_ns)
        self.assertIs(f2.image, f1.image)
        self.assertEqual(ct.stats()['unchanged'], 1)
        self.assertEqual(ct.stats()['grabbed'], 1)

    def test_without_reissue_an_unchanged_grab_makes_no_frame_and_the_last_one_ages(self):
        # 세션이 "게임은 그리는데 캡처가 멎었다"고 보면 reissue를 끈다. 낡은 화면이 새 시각을 달고 나가면 안 된다
        ct, _, clock, ev = make([img(1), None, None, img(2)], stale_ms=200)
        first = ct.step()
        ct.reissue = False
        clock.advance(150)
        self.assertIsNone(ct.step())
        clock.advance(150)
        self.assertIsNone(ct.step())
        self.assertEqual(ct.latest().t_ns, first.t_ns)              # 마지막 프레임이 그대로라 나이가 든다
        self.assertEqual(len(ev.of('capture_stale')), 1)
        clock.advance(33)
        again = ct.step()                                           # 새 이미지는 그대로 나간다
        self.assertIsNotNone(again)
        self.assertGreater(again.t_ns, first.t_ns)
        self.assertEqual(ct.stats()['unchanged'], 2)

    def test_unchanged_before_any_image_is_skipped(self):
        ct, _, clock, _ = make([None])
        self.assertIsNone(ct.step())
        self.assertIsNone(ct.latest())
        self.assertEqual(ct.stats()['frames'], 0)
        self.assertEqual(ct.stats()['unchanged'], 1)

    def test_image_is_read_only(self):
        ct, *_ = make([img()])
        self.assertFalse(ct.step().image.flags.writeable)

    def test_continues_after_error_and_error_events_are_rate_limited(self):
        boom = RuntimeError('boom')
        ct, _, clock, events = make([img(1), boom, boom, img(2)])
        ct._backend.items = [img(1)] + [boom] * 120 + [img(2)]
        run(ct, clock, 1)
        run(ct, clock, 120)                      # 오류 3초
        self.assertEqual(ct.stats()['errors'], 120)
        n = len(events.of('capture_error'))
        self.assertGreaterEqual(n, 3)
        self.assertLessEqual(n, 4)
        self.assertEqual(events.of('capture_error')[0][3], {'error': 'RuntimeError: boom'})
        gaps = [b[0] - a[0] for a, b in zip(events.of('capture_error'), events.of('capture_error')[1:])]
        self.assertTrue(all(g >= cap.CaptureThread.ERROR_INTERVAL_MS * MS for g in gaps))
        run(ct, clock, 1)                        # 회복: 다시 프레임이 나온다
        self.assertEqual(ct.latest().image[0, 0, 0], 2)
        self.assertEqual(ct.latest().frame_id, 2)

    def test_error_event_fires_again_after_recovery(self):
        boom = RuntimeError('boom')
        ct, _, clock, events = make([boom])
        ct._backend.items = [boom, img(), boom]
        run(ct, clock, 1)
        run(ct, clock, 1)
        run(ct, clock, 1)
        self.assertEqual(len(events.of('capture_error')), 2)

    def test_stale_fires_once_then_again_after_recovery(self):
        ct, _, clock, events = make([img(1)], stale_ms=200)
        run(ct, clock, 1)
        ct._backend.items = [RuntimeError('x')]
        run(ct, clock, 20)                       # 500 ms 오류
        self.assertEqual(len(events.of('capture_stale')), 1)
        self.assertIn('age_ms', events.of('capture_stale')[0][3])
        ct._backend.items = [img(2)]
        run(ct, clock, 3)                        # 회복
        self.assertEqual(len(events.of('capture_stale')), 1)
        ct._backend.items = [RuntimeError('y')]
        run(ct, clock, 20)
        self.assertEqual(len(events.of('capture_stale')), 2)

    def test_no_stale_while_frames_flow(self):
        ct, _, clock, events = make([img(1), None])
        run(ct, clock, 40)
        self.assertEqual(events.of('capture_stale'), [])

    def test_stale_without_any_frame(self):
        ct, _, clock, events = make([RuntimeError('never')], stale_ms=200)
        run(ct, clock, 20)
        self.assertEqual(len(events.of('capture_stale')), 1)

    def test_frame_events_are_sampled_at_event_hz(self):
        ct, _, clock, events = make([img()], event_hz=10)
        run(ct, clock, 40, tick_ms=25)           # 1초, 한 틱 25 ms
        frames = events.of('frame')
        self.assertEqual(len(frames), 10)
        self.assertTrue(all(b[0] - a[0] >= 100 * MS for a, b in zip(frames, frames[1:])))
        self.assertEqual(set(frames[0][3]), {'frame_id', 'backend', 'grab_ms'})
        self.assertEqual(set(frames[0][3]), set(EVENT_DATA['frame'].replace(' ', '').split(',')))
        self.assertEqual(frames[0][3]['backend'], 'fake')
        self.assertEqual(frames[0][3]['frame_id'], 1)

    def test_stats(self):
        ct, _, clock, _ = make([img(), None, RuntimeError('e'), img()], cost_ms=4)
        run(ct, clock, 4, tick_ms=25)
        s = ct.stats()
        self.assertEqual(s['frames'], 3)
        self.assertEqual(s['grabbed'], 2)
        self.assertEqual(s['unchanged'], 1)
        self.assertEqual(s['errors'], 1)
        self.assertEqual(s['grab_ms_p50'], 4.0)
        self.assertEqual(s['grab_ms_p95'], 4.0)
        self.assertEqual(s['backend'], 'fake')

    def test_stats_fps_and_percentiles(self):
        ct, _, clock, _ = make([img()], cost_ms=lambda n: n)   # grab n번째는 n ms
        run(ct, clock, 20, tick_ms=50)
        s = ct.stats()
        # 틱 50 ms에 grab 비용이 1 ms씩 늘어 프레임 간격은 51 ms. 19간격 = 969 ms
        self.assertAlmostEqual(s['fps'], 19 / 0.969, places=3)
        self.assertEqual(s['grab_ms_p50'], 10.0)
        self.assertEqual(s['grab_ms_p95'], 19.0)

    def test_stats_empty(self):
        ct, *_ = make([img()])
        s = ct.stats()
        self.assertEqual((s['frames'], s['fps']), (0, 0.0))
        self.assertIsNone(s['grab_ms_p50'])


class ThreadTests(unittest.TestCase):
    def test_start_stop(self):
        done = threading.Event()

        class Counting:
            name = 'count'
            calls = 0

            def grab(self):
                self.calls += 1
                if self.calls >= 5:
                    done.set()
                return np.zeros((2, 2, 3), dtype=np.uint8)

            def close(self):
                pass

        backend = Counting()
        ct = cap.CaptureThread(backend, fps=500)
        self.assertIsNone(ct.latest())
        ct.start()
        self.assertTrue(done.wait(5))
        ct.stop()
        self.assertIsNone(ct._thread)
        self.assertIsNotNone(ct.latest())
        calls = backend.calls
        threading.Event().wait(0.05)
        self.assertEqual(backend.calls, calls)       # stop 뒤에는 더 잡지 않는다


class FactoryTests(unittest.TestCase):
    def test_available_backends_is_list_of_known_names(self):
        names = cap.available_backends()
        self.assertIsInstance(names, list)
        self.assertTrue(set(names) <= {'dxcam', 'wgc', 'gdi'})

    def test_make_backend_argument_errors(self):
        with self.assertRaises(ValueError):
            cap.make_backend('nope')
        with self.assertRaises(ValueError):
            cap.make_backend('dxcam')
        with self.assertRaises(ValueError):
            cap.make_backend('gdi')
        with self.assertRaises(ValueError):
            cap.make_backend('wgc')


if __name__ == '__main__':
    unittest.main()
