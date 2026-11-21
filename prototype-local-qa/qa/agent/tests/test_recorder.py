"""harness.recorder 시험. 합성 프레임, 가짜 시계, 임시 폴더. 스레드 없이 step()으로 돈다."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from agent.contracts import Frame
from agent.harness.recorder import FrameRecorder, frame_name, list_frames

NS = 1_000_000_000


def T(s):
    return round(s * NS)


_IMG = np.random.default_rng(0).integers(0, 256, (48, 64, 3), dtype=np.uint8)


class FakeSource:
    def __init__(self):
        self.frame = None

    def put(self, frame_id, t_ns, image=_IMG):
        self.frame = Frame(frame_id, t_ns, image)

    def latest(self):
        return self.frame


class Clock:
    def __init__(self):
        self.now = 0

    def __call__(self):
        return self.now


class RecorderTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        self.src = FakeSource()
        self.clock = Clock()
        self.events = []

    def rec(self, **kw):
        kw.setdefault('hz', 10)
        return FrameRecorder(self.src, self.dir, clock=self.clock,
                             emit=lambda s, k, d: self.events.append((s, k, dict(d))), **kw)

    def grab(self, r, frame_id, t_s):
        self.clock.now = T(t_s)
        self.src.put(frame_id, T(t_s))
        return r.step()

    def test_no_frame_returns_none(self):
        self.assertIsNone(self.rec().step())

    def test_saves_and_name_format(self):
        r = self.rec()
        p = self.grab(r, 7, 1.5)
        self.assertEqual(p.name, f'{1_500_000_000:019d}_7.jpg')
        self.assertEqual(p.name, frame_name(1_500_000_000, 7))
        self.assertTrue(p.is_file())
        self.assertEqual(p.parent, self.dir / 'frames')
        self.assertEqual(r.stats()['saved'], 1)

    def test_same_frame_id_not_saved_twice(self):
        r = self.rec()
        self.assertIsNotNone(self.grab(r, 1, 0.0))
        self.assertIsNone(self.grab(r, 1, 0.5))
        self.assertEqual(r.stats()['saved'], 1)

    def test_period_respected(self):
        r = self.rec(hz=10)
        self.assertIsNotNone(self.grab(r, 1, 0.0))
        self.assertIsNone(self.grab(r, 2, 0.05))       # 0.1초 전
        self.assertIsNotNone(self.grab(r, 2, 0.10))    # 같은 프레임이어도 아직 안 저장했으므로 저장
        self.assertEqual(r.stats()['saved'], 2)

    def test_sorted_by_name_and_frames_between(self):
        r = self.rec()
        for i, t in enumerate([0.0, 0.1, 0.2, 0.3, 0.4]):
            self.grab(r, 100 - i, t)  # frame_id가 거꾸로여도 시각순
        names = sorted(p.name for p in (self.dir / 'frames').glob('*.jpg'))
        self.assertEqual([int(n[:19]) for n in names], [T(t) for t in (0.0, 0.1, 0.2, 0.3, 0.4)])
        got = r.frames_between(T(0.1), T(0.3))
        self.assertEqual([int(p.name[:19]) for p in got], [T(0.1), T(0.2), T(0.3)])
        self.assertEqual(r.frames_between(10 * NS, 11 * NS), [])

    def test_frames_between_skips_deleted_files(self):
        r = self.rec()
        p = self.grab(r, 1, 0.0)
        self.grab(r, 2, 0.2)
        p.unlink()
        self.assertEqual(len(r.frames_between(0, NS)), 1)

    def test_list_frames_without_recorder(self):
        r = self.rec()
        for i in range(4):
            self.grab(r, i, i * 0.2)
        (self.dir / 'frames' / 'memo.txt').write_text('x')
        (self.dir / 'frames' / 'bad_name.jpg').write_bytes(b'x')
        got = list_frames(self.dir / 'frames', T(0.2), T(0.4))
        self.assertEqual([p.name[:19] for p in got], [f'{T(0.2):019d}', f'{T(0.4):019d}'])
        self.assertEqual(list_frames(self.dir / 'none', 0, NS), [])

    def test_disk_cap_deletes_oldest_first(self):
        probe = self.rec()
        size = self.grab(probe, 1, 0.0).stat().st_size
        (self.dir / 'frames' / frame_name(0, 1)).unlink()
        with tempfile.TemporaryDirectory() as other:
            r = FrameRecorder(self.src, other, clock=self.clock, hz=10, max_bytes=int(size * 2.5))
            for i in range(5):
                self.grab(r, 10 + i, i * 0.2)
            kept = sorted(p.name for p in (Path(other) / 'frames').glob('*.jpg'))
            self.assertEqual(len(kept), 2)
            self.assertEqual([int(n[:19]) for n in kept], [T(0.6), T(0.8)])
            st = r.stats()
            self.assertEqual((st['saved'], st['deleted']), (5, 3))
            self.assertLessEqual(st['bytes'], int(size * 2.5))
            self.assertEqual(len(r.frames_between(0, 10 * NS)), 2)

    def test_save_error_counted_and_continues(self):
        r = self.rec()
        self.clock.now = 0
        self.src.put(1, 0, image=None)  # 인코딩할 수 없는 프레임
        self.assertIsNone(r.step())
        self.assertEqual(r.stats()['errors'], 1)
        self.assertEqual(list((self.dir / 'frames').iterdir()), [])  # 임시 파일도 남지 않는다
        self.assertEqual(self.events[0][1], 'capture_error')
        self.assertIsNone(r.step())                     # 같은 프레임을 되풀이해 시도하지 않는다
        self.assertEqual(r.stats()['errors'], 1)
        self.assertIsNotNone(self.grab(r, 2, 0.01))     # 오류는 주기를 소비하지 않는다
        self.assertEqual(r.stats()['saved'], 1)

    def test_existing_files_count_toward_cap(self):
        r = self.rec()
        self.grab(r, 1, 0.0)
        r2 = self.rec()
        self.assertEqual(r2.stats()['bytes'], r.stats()['bytes'])

    def test_invalid_hz(self):
        with self.assertRaises(ValueError):
            self.rec(hz=0)


if __name__ == '__main__':
    unittest.main()
