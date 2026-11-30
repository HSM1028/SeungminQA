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

    def test_keep_unroomed_keeps_null_room_rows(self):
        def sched(sec):
            return (None if 10 <= sec <= 12 else 0), 0.0, 0.0, RED
        sess, truth = make_session(self.root, sched, 120)
        self.assertEqual(len(place_eval._rows(sess, truth, 1)), 117)            # 기본값은 버린다
        rows = place_eval._rows(sess, truth, 1, keep_unroomed=True)
        self.assertEqual(len(rows), 120)
        self.assertEqual(sum(1 for r in rows if r['room'] is None), 3)
        self.assertEqual([r['t'] for r in rows], sorted(r['t'] for r in rows))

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


BASE_METHOD_NAMES = [n for n, _, _ in place_eval._METHODS]


def make_fake_factory(calls=None, sizes=None):
    """torch 없이 쓰는 가짜 인코더 공장. 입력은 (N,224,224,3) uint8이어야 하고, 정규화 안 된 색 평균 벡터를 돌려준다."""
    def factory(name):
        if calls is not None:
            calls.append(name)

        def encode(batch):
            assert batch.shape[1:] == (224, 224, 3) and batch.dtype == np.uint8, (batch.shape, batch.dtype)
            if sizes is not None:
                sizes.append(len(batch))
            mean = batch.reshape(len(batch), -1, 3).astype(np.float64).mean(axis=1)
            return {'cls': mean * 7.0, 'mean': mean + 1.0}
        return encode
    return factory


def three_rooms(sec):
    room = (sec // 20) % 3
    return room, 0.0, room * 20.0, ROOM_COLOR[room]


def yaw_split_sched(sec):
    """모두 RED, x=0. 91초부터 방향이 90도다(기억은 yaw 0)."""
    return 0, (0.0 if sec <= 90 else 90.0), 0.0, RED


class EncoderTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = self._tmp.name

    def test_encoder_methods_follow_base_eight(self):
        sess, truth = make_session(self.root, three_rooms, 120)
        r = place_eval.score(sess, truth, step=1, encoders=('fake',), encoder_factory=make_fake_factory())
        names = [m['name'] for m in r['methods']]
        self.assertEqual(names[:8], BASE_METHOD_NAMES)
        self.assertEqual(names[8:], ['fake cls, no compass', 'fake cls, compass +-22.5',
                                     'fake mean, no compass', 'fake mean, compass +-22.5'])
        self.assertEqual([m['descriptor'] for m in r['methods'][8:]], ['fake:cls'] * 2 + ['fake:mean'] * 2)
        self.assertEqual([m['compass_deg'] for m in r['methods'][8:]], [None, 22.5, None, 22.5])

    def test_extra_compass_sits_between_base_and_encoder(self):
        sess, truth = make_session(self.root, three_rooms, 120)
        r = place_eval.score(sess, truth, step=1, encoders=('fake',), extra_compass=True,
                             encoder_factory=make_fake_factory())
        names = [m['name'] for m in r['methods']]
        self.assertEqual(names[:8], BASE_METHOD_NAMES)
        self.assertEqual(names[8], 'color histogram, compass +-22.5')
        self.assertEqual(names[9], 'fake cls, no compass')
        self.assertEqual(len(names), 13)

    def test_room_distinct_vectors_give_same_room(self):
        sess, truth = make_session(self.root, three_rooms, 360)
        r = place_eval.score(sess, truth, step=1, encoders=('fake',), encoder_factory=make_fake_factory())
        for name in ('fake cls, no compass', 'fake mean, no compass', 'fake cls, compass +-22.5'):
            self.assertGreaterEqual(by_name(r, name)['same_room'], 0.99, name)

    def test_rows_are_l2_normalized_and_batched(self):
        sess, truth = make_session(self.root, three_rooms, 100)
        sizes = []
        encode = make_fake_factory(sizes=sizes)('fake')
        rows = place_eval._rows(sess, truth, 1, [('fake', encode)])
        self.assertEqual(len(rows), 100)
        for r in rows:
            for kind in ('cls', 'mean'):
                v = r[f'fake:{kind}']
                self.assertEqual(v.dtype, np.float32)
                self.assertAlmostEqual(float(np.linalg.norm(v)), 1.0, places=5)
        self.assertEqual(sum(sizes), 100)
        self.assertLessEqual(max(sizes), 32)
        self.assertGreater(len(sizes), 1)

    def test_non_finite_encoder_output_raises(self):
        sess, truth = make_session(self.root, three_rooms, 10)

        def factory(name):
            def encode(batch):
                v = np.ones((len(batch), 3))
                v[0, 0] = np.nan
                return {'cls': np.ones((len(batch), 3)), 'mean': v}
            return encode
        with self.assertRaisesRegex(ValueError, 'fake.*mean'):
            place_eval.score(sess, truth, step=1, encoders=('fake',), encoder_factory=factory)

    def test_encoder_input_crops_hud_and_keeps_rgb_order(self):
        arr = np.zeros((100, 80, 3), dtype=np.uint8)
        arr[:14] = (250, 0, 250)                                    # HUD 띠
        arr[14:] = (10, 100, 200)
        out = place_eval._encoder_input(arr)
        self.assertEqual((out.shape, out.dtype), ((224, 224, 3), np.uint8))
        self.assertTrue(np.all(out == (10, 100, 200)))              # HUD 색이 없고 채널 순서는 R, G, B 그대로

    def test_unknown_descriptor_key_raises(self):
        rows = [{'t': 0, 'yaw': 0.0, 'room': 0, 'x': 0.0, 'z': 0.0, 'nope': np.zeros(3)}]
        with self.assertRaises(KeyError):
            place_eval._collect(rows, rows, 'nope', None)

    def test_no_encoders_keeps_base_methods_and_values(self):
        sess, truth = make_session(self.root, three_rooms, 120)
        calls = []
        a = place_eval.score(sess, truth, step=2, encoder_factory=make_fake_factory(calls))
        b = place_eval.score(sess, truth, step=2, extra_compass=True)
        self.assertEqual(calls, [])                                 # 인코더를 요청하지 않았으면 공장을 부르지 않는다
        self.assertEqual([m['name'] for m in a['methods']], BASE_METHOD_NAMES)
        self.assertEqual(len(b['methods']), 9)
        self.assertEqual(a['methods'], b['methods'][:8])
        for m in a['methods']:
            for k in ('same_room', 'within_3m', 'median_m', 'n', 'within_5m', 'accept'):
                self.assertIn(k, m)


class AcceptTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = self._tmp.name

    def test_hand_computed_curve(self):
        # 서술자 거리 1..30. 1~24는 1 m, 25~27은 4 m, 28~30은 10 m.
        recs = [(float(i), 1.0 if i <= 24 else 4.0 if i <= 27 else 10.0, True) for i in range(1, 31)]
        recs.reverse()                                              # 정렬은 함수가 한다
        a = place_eval._accept(recs, 30)
        self.assertEqual(a['p90_5m'], {'rate': 1.0, 'threshold': 30.0, 'precision': 0.9})
        self.assertEqual(a['p95_5m'], {'rate': 0.933, 'threshold': 28.0, 'precision': 0.964})
        self.assertEqual(a['p90_3m'], {'rate': 0.867, 'threshold': 26.0, 'precision': 0.923})

    def test_ties_are_accepted_together(self):
        # 거리 0인 20개는 맞고, 거리 1인 20개는 절반만 맞다. 동점 묶음 안쪽(k=30)은 볼 수 없다.
        recs = [(0.0, 1.0, True)] * 20 + [(1.0, 1.0, True)] * 10 + [(1.0, 10.0, True)] * 10
        a = place_eval._accept(recs, 40)
        self.assertEqual(a['p90_5m'], {'rate': 0.5, 'threshold': 0.0, 'precision': 1.0})

    def test_rate_uses_total_queries_and_threshold_has_four_digits(self):
        recs = [(0.00012345, 1.0, True)] * 20
        a = place_eval._accept(recs, 80)                            # 후보가 없던 질문 60개가 분모에 든다
        self.assertEqual(a['p90_5m'], {'rate': 0.25, 'threshold': 0.0001, 'precision': 1.0})

    def test_no_k_satisfies_gives_none(self):
        recs = [(float(i), 10.0, False) for i in range(25)]
        for v in place_eval._accept(recs, 25).values():
            self.assertEqual(v, {'rate': 0.0, 'threshold': None, 'precision': None})

    def test_fewer_than_20_queries_gives_zero(self):
        recs = [(float(i), 1.0, True) for i in range(19)]
        for v in place_eval._accept(recs, 19).values():
            self.assertEqual(v, {'rate': 0.0, 'threshold': None, 'precision': None})
        self.assertEqual(place_eval._accept([], 0)['p90_5m']['rate'], 0.0)

    def test_accept_from_recording(self):
        # 기억은 전부 RED, x=0. 질문 앞 30개는 RED(서술자 거리 0, 0 m), 뒤 30개는 GREEN(거리 > 0, 100 m).
        def sched(sec):
            if sec <= 90:
                return 0, 0.0, 0.0, RED
            return 0, 0.0, 100.0, GREEN
        sess, truth = make_session(self.root, sched, 120)
        r = place_eval.score(sess, truth, step=1)
        m = by_name(r, 'color histogram, no compass')
        self.assertEqual(m['n'], 60)
        self.assertEqual(m['within_3m'], 0.5)
        self.assertEqual(m['within_5m'], 0.5)
        for key in ('p90_5m', 'p95_5m', 'p90_3m'):
            a = m['accept'][key]
            self.assertEqual(a['rate'], 0.5, key)
            self.assertAlmostEqual(a['threshold'], 0.0, places=3)
            self.assertEqual(a['precision'], 1.0, key)

    def test_rate_denominator_counts_queries_without_candidates(self):
        # 질문 91~120초는 방향이 90도 달라 방향 제한 방식에서는 후보가 없다(n=30). rate의 분모는 전체 질문 60개다.
        sess, truth = make_session(self.root, yaw_split_sched, 120)
        r = place_eval.score(sess, truth, step=1)
        m = by_name(r, 'color 32x16, compass +-15')
        self.assertEqual(m['n'], 30)
        self.assertEqual(m['within_3m'], 1.0)                       # 기존 키의 분모는 n 그대로
        self.assertEqual(m['accept']['p90_5m']['rate'], 0.5)
        self.assertEqual(m['accept']['p90_5m']['precision'], 1.0)
        m = by_name(r, 'color 32x16, no compass')
        self.assertEqual((m['n'], m['accept']['p90_5m']['rate']), (60, 1.0))

    def test_few_queries_in_recording_give_zero_rate(self):
        sess, truth = make_session(self.root, single_room, 70)     # 질문 10개
        r = place_eval.score(sess, truth, step=1)
        a = by_name(r, 'color histogram, no compass')['accept']['p90_5m']
        self.assertEqual(a, {'rate': 0.0, 'threshold': None, 'precision': None})

    def test_within_5m_at_least_within_3m(self):
        def sched(sec):
            return 0, 0.0, (0.0 if sec <= 60 else 4.0), RED          # 질문은 기억에서 4 m
        sess, truth = make_session(self.root, sched, 120)
        r = place_eval.score(sess, truth, step=1)
        for m in r['methods']:
            self.assertGreaterEqual(m['within_5m'], m['within_3m'], m['name'])
        m = by_name(r, 'color histogram, no compass')
        self.assertEqual((m['within_3m'], m['within_5m']), (0.0, 1.0))
        self.assertEqual(m['accept']['p90_5m']['rate'], 1.0)
        self.assertEqual(m['accept']['p90_3m']['rate'], 0.0)

    def test_empty_methods_have_accept_and_none(self):
        sess, truth = make_session(self.root, single_room, 5)
        for p in (sess / 'frames').iterdir():
            p.unlink()
        r = place_eval.score(sess, truth, step=1)
        for m in r['methods']:
            self.assertIsNone(m['within_5m'])
            self.assertEqual(m['accept']['p90_5m']['rate'], 0.0)


class CeilingTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = self._tmp.name

    def test_mixed_queries(self):
        # 기억은 x=0, yaw 0. 질문 61~70초: 같은 자리·같은 방향, 71~80: 같은 자리·yaw 90, 81~100: x=4, 101~120: x=50.
        def sched(sec):
            if sec <= 70:
                return 0, 0.0, 0.0, RED
            if sec <= 80:
                return 0, 90.0, 0.0, RED
            if sec <= 100:
                return 0, 0.0, 4.0, RED
            return 0, 0.0, 50.0, RED
        sess, truth = make_session(self.root, sched, 120)
        c = place_eval.score(sess, truth, step=1)['ceiling']
        self.assertEqual(c, {'within_3m': 0.333, 'within_3m_yaw22': 0.167, 'within_5m': 0.667, 'n': 60})
        self.assertLessEqual(c['within_3m_yaw22'], c['within_3m'])

    def test_memory_within_20s_not_counted(self):
        # 3 m 안의 기억이 질문과 20초 안이면 세지 않고, 20초 밖이면 센다.
        def near_late(sec):
            return 0, 0.0, (0.0 if sec > 60 or 51 <= sec <= 60 else 100.0), RED
        def near_early(sec):
            return 0, 0.0, (0.0 if sec > 60 or 31 <= sec <= 40 else 100.0), RED
        sess, truth = make_session(self.root, near_late, 70)
        c = place_eval.score(sess, truth, step=1)['ceiling']
        self.assertEqual(c, {'within_3m': 0.0, 'within_3m_yaw22': 0.0, 'within_5m': 0.0, 'n': 10})
        with tempfile.TemporaryDirectory() as tmp2:
            sess2, truth2 = make_session(tmp2, near_early, 70)
            c2 = place_eval.score(sess2, truth2, step=1)['ceiling']
        self.assertEqual(c2, {'within_3m': 1.0, 'within_3m_yaw22': 1.0, 'within_5m': 1.0, 'n': 10})

    def test_no_queries_gives_none(self):
        sess, truth = make_session(self.root, single_room, 5)
        for p in (sess / 'frames').iterdir():
            p.unlink()
        c = place_eval.score(sess, truth, step=1)['ceiling']
        self.assertEqual(c, {'within_3m': None, 'within_3m_yaw22': None, 'within_5m': None, 'n': 0})


class ScoreManyTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = self._tmp.name

    def make_pair(self):
        """같은 방 번호 0, 다른 색. A: 기억 RED·질문 BLUE, 모두 x=0. B: 기억 BLUE·질문 RED, 모두 x=50."""
        def a(sec):
            return 0, 0.0, 0.0, (RED if sec <= 60 else BLUE)

        def b(sec):
            return 0, 0.0, 50.0, (BLUE if sec <= 60 else RED)
        ra = make_session(Path(self.root) / 'a', a, 120)
        rb = make_session(Path(self.root) / 'b', b, 120)
        return [ra, rb]

    def test_pooled_sums_and_does_not_mix_memories(self):
        runs = self.make_pair()
        r = place_eval.score_many(runs, step=1)
        self.assertEqual(len(r['sessions']), 2)
        self.assertEqual(r['pooled']['queries'], sum(s['queries'] for s in r['sessions']))
        self.assertEqual(r['pooled']['queries'], 120)
        m = by_name(r['pooled'], 'color histogram, no compass')
        self.assertEqual(m['n'], 120)
        # 섞였다면 BLUE 질문(x=0)이 B의 BLUE 기억(x=50)을 골라 50 m가 된다. 따로면 자기 기억(0 m)이다.
        self.assertEqual(m['within_3m'], 1.0)
        self.assertEqual(r['pooled']['ceiling']['n'], 120)
        self.assertEqual(r['pooled']['ceiling']['within_3m'], 1.0)
        self.assertEqual(r['pooled']['methods'][0]['name'], BASE_METHOD_NAMES[0])

    def test_pooled_accept_denominator_is_all_queries(self):
        runs = [make_session(Path(self.root) / n, yaw_split_sched, 120) for n in ('a', 'b')]
        r = place_eval.score_many(runs, step=1)
        m = by_name(r['pooled'], 'color 32x16, compass +-15')
        self.assertEqual((r['pooled']['queries'], m['n']), (120, 60))
        self.assertEqual(m['accept']['p90_5m']['rate'], 0.5)

    def test_single_run_pooled_equals_score(self):
        sess, truth = make_session(self.root, three_rooms, 120)
        one = place_eval.score(sess, truth, step=2)
        many = place_eval.score_many([(sess, truth)], step=2)
        self.assertEqual(many['sessions'], [one])
        self.assertEqual(many['pooled']['methods'], one['methods'])
        self.assertEqual(many['pooled']['ceiling'], one['ceiling'])
        json.dumps(many)

    def test_encoder_loaded_once_and_pooled_methods(self):
        calls = []
        r = place_eval.score_many(self.make_pair(), step=1, encoders=('fake',), extra_compass=True,
                                  encoder_factory=make_fake_factory(calls))
        self.assertEqual(calls, ['fake'])
        names = [m['name'] for m in r['pooled']['methods']]
        self.assertEqual(names[:8], BASE_METHOD_NAMES)
        self.assertEqual(names[8], 'color histogram, compass +-22.5')
        self.assertEqual(names[9:], ['fake cls, no compass', 'fake cls, compass +-22.5',
                                     'fake mean, no compass', 'fake mean, compass +-22.5'])
        self.assertEqual([m['name'] for m in r['sessions'][0]['methods']], names)

    def test_no_runs(self):
        r = place_eval.score_many([], step=1)
        self.assertEqual(r['pooled']['queries'], 0)
        self.assertEqual(len(r['pooled']['methods']), 8)
        self.assertEqual(r['pooled']['ceiling']['n'], 0)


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

    def test_more_switches_to_sessions_and_pooled_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            sess, truth = make_session(Path(tmp) / 'a', single_room, 120)
            sess2, truth2 = make_session(Path(tmp) / 'b', single_room, 120)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                code = place_eval.main([str(sess), str(truth), '--step', '2', '--more', f'{sess2}:{truth2}',
                                        '--extra-compass'])
            self.assertEqual(code, 0)
            out = json.loads(buf.getvalue())
            self.assertEqual(set(out), {'sessions', 'pooled'})
            self.assertEqual(len(out['sessions']), 2)
            self.assertEqual(out['pooled']['queries'], sum(s['queries'] for s in out['sessions']))
            self.assertEqual(len(out['pooled']['methods']), 9)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(place_eval.main([str(sess), str(truth), '--step', '2']), 0)
            out = json.loads(buf.getvalue())
            self.assertIn('methods', out)
            self.assertNotIn('sessions', out)
            self.assertEqual(len(out['methods']), 8)

    def test_bad_more_is_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            sess, truth = make_session(tmp, single_room, 5)
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                self.assertEqual(place_eval.main([str(sess), str(truth), '--more', 'nonsense']), 2)
                self.assertEqual(place_eval.main([str(sess), str(truth), '--more', f'{sess}:{Path(tmp) / "none.jsonl"}']), 2)
            self.assertIn('--more', err.getvalue())


if __name__ == '__main__':
    unittest.main()
