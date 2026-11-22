"""eval.place_eval 시험. 임시 폴더에 합성 녹화와 정답 로그를 만들어 쓴다(실제 녹화에 의존하지 않는다)."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from agent.eval import place_eval
from agent.harness.recorder import frame_name

BASE_NS = 5_000_000_000_000
FREQ = 10_000_000
RED, GREEN, BLUE = (200, 30, 30), (30, 200, 30), (30, 30, 200)
ROOM_COLOR = {0: RED, 1: GREEN, 2: BLUE}


def pose_row(sec, room, yaw, x):
    return {'type': 'pose', 'qpc': (BASE_NS // 100) + sec * FREQ, 't': float(sec), 'pos': [x, 0, 0], 'yaw': yaw, 'room': room}


def make_session(root, sched, last_sec, extra_frame_secs=()):
    """pose는 0..last_sec초에 1개씩. 프레임은 sec-0.5초에 찍어 바로 뒤 pose(sec)가 정답이 되게 한다.

    sched(sec) -> (room, yaw, x, color). 반환: (session_dir, truth_path)."""
    root = Path(root)
    frames = root / 'sess' / 'frames'
    frames.mkdir(parents=True)
    header = {'type': 'header', 'seed': 1, 'bugs': [], 'map_hash': 'x', 'rooms': [], 'optimal_length': 0,
              'qpc_freq': FREQ, 'clock': 'qpc_raw'}
    lines = [header]
    lines.append(pose_row(0, *sched(0)[:3]))                      # 0초 pose는 첫 프레임이 뒤의 pose를 찾게 하는 용도
    for sec in range(1, last_sec + 1):
        room, yaw, x, color = sched(sec)
        lines.append(pose_row(sec, room, yaw, x))
        arr = np.zeros((64, 64, 3), dtype=np.uint8)
        arr[:] = color
        arr[:8] = 255                                             # HUD 띠
        t_ns = BASE_NS + sec * 1_000_000_000 - 500_000_000
        Image.fromarray(arr).save(frames / frame_name(t_ns, sec), quality=95, subsampling=0)
    for sec in extra_frame_secs:
        arr = np.zeros((64, 64, 3), dtype=np.uint8)
        t_ns = BASE_NS + sec * 1_000_000_000 - 500_000_000
        Image.fromarray(arr).save(frames / frame_name(t_ns, 1000 + sec), quality=95, subsampling=0)
    truth = root / 'sess-truth.jsonl'
    truth.write_text('\n'.join(json.dumps(r) for r in lines) + '\n', encoding='utf-8')
    return root / 'sess', truth


def by_name(result, name):
    return next(m for m in result['methods'] if m['name'] == name)


def single_room(sec, room=0, yaw=0.0, x=0.0):
    return room, yaw, x, ROOM_COLOR[room]


class DescribeTest(unittest.TestCase):
    def test_top_band_ignored_and_shapes(self):
        rng = np.random.default_rng(0)
        a = rng.integers(0, 256, (100, 80, 3), dtype=np.uint8)
        b = a.copy()
        b[:14] = rng.integers(0, 256, (14, 80, 3), dtype=np.uint8)    # 위 14 %만 다르다
        shapes = {'ahash': 64, 'gray': 512, 'color': 1536, 'hist': 24}
        self.assertEqual(set(shapes), set(place_eval.DESCRIPTORS))
        for kind, n in shapes.items():
            da, db = place_eval.describe(a, kind), place_eval.describe(b, kind)
            self.assertEqual(da.shape, (n,), kind)
            self.assertTrue(np.array_equal(da, db), kind)
        self.assertAlmostEqual(float(place_eval.describe(a, 'hist').sum()), 1.0, places=5)

    def test_unknown_kind(self):
        with self.assertRaises(ValueError):
            place_eval.describe(np.zeros((10, 10, 3), dtype=np.uint8), 'nope')


class ScoreTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = self._tmp.name

    def test_room_colors_hist_matches_and_baseline_lower(self):
        def sched(sec):
            room = (sec // 20) % 3                                  # 방마다 여러 블록에 걸쳐 방문
            return room, 0.0, room * 20.0, ROOM_COLOR[room]
        sess, truth = make_session(self.root, sched, 360)
        r = place_eval.score(sess, truth, step=1)
        m = by_name(r, 'color histogram, no compass')
        self.assertEqual(m['same_room'], 1.0)
        self.assertEqual(m['within_3m'], 1.0)
        self.assertEqual(m['median_m'], 0.0)
        self.assertEqual(r['rooms'], 3)
        self.assertLess(r['baseline']['most_common_room'], 1.0)
        self.assertEqual([x['name'] for x in r['methods']][:3],
                         ['8x8 hash (now), no compass', '8x8 hash, compass +-15', 'color histogram, no compass'])

    def test_block_split(self):
        sess, truth = make_session(self.root, single_room, 120)
        r = place_eval.score(sess, truth, step=1)
        self.assertEqual((r['frames'], r['memory'], r['queries']), (120, 60, 60))
        self.assertEqual(by_name(r, 'gray 32x16, no compass')['n'], 60)

    def test_step_thins_frames(self):
        sess, truth = make_session(self.root, single_room, 120)
        self.assertEqual(place_eval.score(sess, truth, step=3)['frames'], 40)

    def test_exclude_20s_around_query(self):
        # 방 A(1)의 기억은 블록 0의 마지막 10초뿐이고 질문(방 A)과 20초 안이다. 나머지 기억은 방 B(0).
        def sched(sec):
            room = 1 if 51 <= sec <= 60 or sec > 60 else 0
            return room, 0.0, 0.0, ROOM_COLOR[room]
        sess, truth = make_session(self.root, sched, 70)
        r = place_eval.score(sess, truth, step=1)
        m = by_name(r, 'color histogram, no compass')
        self.assertEqual(r['queries'], 10)
        self.assertEqual(m['n'], 10)
        self.assertEqual(m['same_room'], 0.0)                       # 가까운 같은 방 기억은 후보에서 빠졌다

    def test_compass_limit_leaves_no_candidates(self):
        def sched(sec):
            return 0, (0.0 if sec <= 60 else 90.0), 0.0, RED
        sess, truth = make_session(self.root, sched, 120)
        r = place_eval.score(sess, truth, step=1)
        self.assertEqual(by_name(r, 'color histogram, no compass')['n'], 60)
        for name in ('8x8 hash, compass +-15', 'gray 32x16, compass +-15', 'color 32x16, compass +-5'):
            m = by_name(r, name)
            self.assertEqual(m['n'], 0, name)
            self.assertIsNone(m['same_room'], name)
            self.assertIsNone(m['median_m'], name)

    def test_yaw_wraps_around_360(self):
        def sched(sec):
            return 0, (359.0 if sec <= 60 else 5.0), 0.0, RED     # 차이는 6도
        sess, truth = make_session(self.root, sched, 120)
        r = place_eval.score(sess, truth, step=1)
        self.assertEqual(by_name(r, 'color 32x16, compass +-15')['n'], 60)
        self.assertEqual(by_name(r, 'color 32x16, compass +-5')['n'], 0)

    def test_null_room_and_out_of_range_frames_dropped(self):
        def sched(sec):
            return (None if 10 <= sec <= 12 else 0), 0.0, 0.0, RED
        sess, truth = make_session(self.root, sched, 120, extra_frame_secs=(121,))   # 121초 프레임은 마지막 pose 뒤
        r = place_eval.score(sess, truth, step=1)
        self.assertEqual(r['frames'], 117)

    def test_no_frames_gives_none_result(self):
        sess, truth = make_session(self.root, single_room, 5)
        for p in (sess / 'frames').iterdir():
            p.unlink()
        r = place_eval.score(sess, truth, step=1)
        self.assertEqual((r['frames'], r['queries']), (0, 0))
        self.assertEqual(len(r['methods']), 8)
        for m in r['methods']:
            self.assertEqual(m['n'], 0)
            self.assertIsNone(m['same_room'])
        self.assertIsNone(r['baseline']['most_common_room'])

    def test_deterministic_and_json(self):
        sess, truth = make_session(self.root, single_room, 120)
        a = place_eval.score(sess, truth, step=2)
        b = place_eval.score(sess, truth, step=2)
        self.assertEqual(a, b)
        self.assertEqual(json.dumps(a), json.dumps(b))
        self.assertEqual(a['session'], 'sess')
        self.assertEqual(a['step'], 2)


class MainTest(unittest.TestCase):
    def test_main_ok_writes_out_and_missing_path_is_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            sess, truth = make_session(tmp, single_room, 120)
            out = Path(tmp) / 'result.json'
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                code = place_eval.main([str(sess), str(truth), '--step', '2', '--out', str(out)])
            self.assertEqual(code, 0)
            self.assertTrue(out.is_file())
            self.assertEqual(json.loads(out.read_text(encoding='utf-8')), json.loads(buf.getvalue()))
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                self.assertEqual(place_eval.main([str(Path(tmp) / 'none'), str(truth)]), 2)
                self.assertEqual(place_eval.main([str(sess), str(Path(tmp) / 'none.jsonl')]), 2)


if __name__ == '__main__':
    unittest.main()
