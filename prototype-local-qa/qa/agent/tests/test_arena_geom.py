"""eval.arena_geom 시험. 손으로 만든 작은 header와 합성 정답 로그를 쓴다(실제 녹화에 의존하지 않는다)."""
import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

from agent.eval import arena_geom
from agent.eval.arena_geom import ArenaGeometry

FREQ = 10_000_000
NS = 1_000_000_000


def room(i, cell, module='room'):
    return {'id': i, 'module': module, 'cell': list(cell), 'rot': 0, 'style': 0,
            'center': [cell[0] * 12, 0, cell[1] * 12], 'size': [12, 12]}


def door(i, a, b, has_door=False, bug=None):
    return {'id': i, 'a': a, 'b': b, 'pos': [0, 0, 0], 'door': has_door, 'bug': bug}


def make_header(rooms, doors):
    return {'type': 'header', 'version': 1, 'seed': 1, 'bugs': [], 'map_hash': 'h', 'rooms': rooms,
            'doors': doors, 'optimal_length': 1.0, 'qpc_freq': FREQ, 'clock': 'qpc_raw'}


# 0: 시작 칸(0,0). 1: 북(0,1) 열린 문간. 2: 동(1,0) 닫힌 문. 3: 남(0,-1) 접합부. 4: 서(-1,0) 복도.
ROOMS = [room(0, (0, 0)), room(1, (0, 1)), room(2, (1, 0)), room(3, (0, -1), 'junction'),
         room(4, (-1, 0), 'corridor')]
DOORS = [door(0, 0, 1), door(1, 0, 2, has_door=True), door(2, 0, 3), door(3, 0, 4)]


def geo(open_ns=None, doors=DOORS):
    return ArenaGeometry(make_header(ROOMS, doors), open_ns)


class GeometryTest(unittest.TestCase):
    def test_doorway_center_ray_reaches_next_room_wall(self):
        self.assertAlmostEqual(geo().free_distance(0, 0, 0, 0), 17.7, places=6)   # 옆방 먼 벽 12 + 5.7

    def test_ray_missing_doorway_stops_at_wall(self):
        self.assertAlmostEqual(geo().free_distance(2.0, 0, 0, 0), 5.7, places=6)
        self.assertAlmostEqual(geo().free_distance(-2.0, 0, 0, 0), 5.7, places=6)

    def test_ray_clipping_doorway_edge_hits_wall(self):
        # (0,0)에서 문간 가장자리(x=1.2, z=5.7~6.0)를 넘는 각도는 벽에 맞는다
        yaw = math.degrees(math.atan2(1.3, 5.7))
        self.assertAlmostEqual(geo().free_distance(0, 0, yaw, 0), 5.7 / math.cos(math.radians(yaw)), places=6)

    def test_closed_door_blocks_until_opened(self):
        g = geo({1: 1000})
        self.assertAlmostEqual(g.free_distance(0, 0, 90, 999), 5.9, places=6)      # 문 앞면
        self.assertAlmostEqual(g.free_distance(0, 0, 90, 1000), 17.7, places=6)    # 열린 시각부터 통과
        self.assertAlmostEqual(g.free_distance(0, 0, 90, 5000), 17.7, places=6)

    def test_door_false_is_open_doorway(self):
        self.assertAlmostEqual(geo().free_distance(0, 0, 180, 0), 17.7, places=6)   # 접합부 칸 안쪽 먼 벽

    def test_stuck_door_never_opens(self):
        header = make_header(ROOMS, [door(0, 0, 1), door(1, 0, 2, has_door=True, bug='B08')])
        events = [{'type': 'event', 'qpc': 10, 'name': 'interact', 'detail': {'target': 'door', 'door': 1}}]
        self.assertEqual(arena_geom.door_open_times(header, events), {})

    def test_door_open_times_uses_first_interact_and_qpc_freq(self):
        header = make_header(ROOMS, DOORS)
        events = [{'type': 'event', 'qpc': FREQ, 'name': 'interact', 'detail': {'target': 'door', 'door': 1}},
                  {'type': 'event', 'qpc': 3 * FREQ, 'name': 'interact', 'detail': {'target': 'door', 'door': 1}},
                  {'type': 'event', 'qpc': 5, 'name': 'interact', 'detail': {'target': 'crate'}}]
        self.assertEqual(arena_geom.door_open_times(header, events), {1: NS})

    def test_junction_block_blocks(self):
        # (0,-3)에서 문간(z=-6)을 x=0.9로 지나 접합부 블록 면(x=2)에 맞는다
        yaw = 180 - math.degrees(math.atan(0.3))
        self.assertAlmostEqual(geo().free_distance(0, -3, yaw, 0), 2.0 / math.sin(math.atan(0.3)), places=6)
        # 같은 각도라도 블록이 없으면 지나간다: 접합부가 보통 방이면 더 멀리 간다
        plain = ArenaGeometry(make_header([room(0, (0, 0)), room(3, (0, -1))], [door(2, 0, 3)]))
        self.assertGreater(plain.free_distance(0, -3, yaw, 0), 10.0)

    def test_corridor_inner_wall_blocks(self):
        # 서쪽 복도(-12,0) 안, (-7,0)에서 위로 30도 비껴 가면 안쪽 벽(z=2)에 맞는다
        self.assertAlmostEqual(geo().free_distance(-7, 0, 300, 0), 4.0, places=6)
        # 복도를 따라 곧장 가면 복도 끝 벽
        self.assertAlmostEqual(geo().free_distance(-7, 0, 270, 0), 10.7, places=6)

    def test_far_caps_distance(self):
        self.assertEqual(geo().free_distance(0, 0, 0, 0, far=10.0), 10.0)

    def test_cast_matches_free_distance(self):
        g = geo()
        d = g.cast(0, -3, [0, 90, 180], 0)
        self.assertEqual([round(float(v), 6) for v in d],
                         [round(g.free_distance(0, -3, y, 0), 6) for y in (0, 90, 180)])


class StripTest(unittest.TestCase):
    POS = (3.0, -3.0, 0.0)      # 정면(+z)은 벽이고, 왼쪽 앞(x=0 중심)에 문간이 있는 자리

    def setUp(self):
        self.g = ArenaGeometry(make_header([room(0, (0, 0)), room(1, (0, 1))], [door(0, 0, 1)]))

    def strips(self, **kw):
        return self.g.strip_distances(*self.POS, 0, 107.5, 8, **kw)

    def test_left_strip_farther_when_doorway_on_left(self):
        d = self.strips()
        self.assertEqual(len(d), 8)
        self.assertTrue(all(v > 0 for v in d))
        self.assertGreater(max(d[2:4]), 15.0)               # 문간을 지나 옆방 벽까지
        self.assertGreater(max(d[:4]), max(d[4:]) + 5)

    def test_front_wall_is_near_for_right_center_strip(self):
        self.assertLess(self.strips()[4], 10.0)             # 정면 벽(z=5.7)까지 8.7 m

    def test_count_and_rays_take_farthest(self):
        one, many = self.strips(rays=1), self.strips(rays=9)
        self.assertEqual((len(one), len(many)), (8, 8))
        self.assertEqual(len(self.g.strip_distances(0, 0, 0, 0, 90, 3)), 3)
        self.assertGreaterEqual(max(many), max(one) - 1e-9)

    def test_single_strip_equals_farthest_ray(self):
        d = self.g.strip_distances(*self.POS, 0, 90, 1, rays=5)
        half = math.tan(math.radians(45))
        rays = [math.degrees(math.atan(((j + 0.5) / 5 * 2 - 1) * half)) for j in range(5)]
        self.assertAlmostEqual(d[0], max(self.g.free_distance(3.0, -3.0, r, 0) for r in rays), places=9)


class MatchPosesTest(unittest.TestCase):
    def track(self, yaws, step_ns=200_000_000, t0=10 * NS):
        return [(t0 + i * step_ns, i * 1.0, 2.0 * i, y) for i, y in enumerate(yaws)]

    def test_interpolates_and_applies_lag(self):
        tr = self.track([0] * 10)
        t = tr[0][0] + 500_000_000                      # 두 정답 사이(0.4~0.6 s의 한가운데 아님: 0.5 s)
        out = arena_geom.match_poses([(Path('a.jpg'), t + 30_000_000)], tr, lag_ns=30_000_000)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].pose_ns, t)
        self.assertAlmostEqual(out[0].x, 2.5, places=6)
        self.assertAlmostEqual(out[0].z, 5.0, places=6)
        self.assertFalse(out[0].turning)

    def test_turning_frame_marked(self):
        tr = self.track([0, 0, 0, 0, 0, 90, 90, 90, 90, 90])   # 1.0 s에서 1.2 s 사이에 90도 돈다
        frames = [(Path('still.jpg'), tr[2][0]), (Path('turn.jpg'), tr[5][0]), (Path('after.jpg'), tr[8][0])]
        out = {f.path.name: f for f in arena_geom.match_poses(frames, tr, lag_ns=0)}
        self.assertFalse(out['still.jpg'].turning)
        self.assertTrue(out['turn.jpg'].turning)
        self.assertFalse(out['after.jpg'].turning)

    def test_small_yaw_change_is_not_turning(self):
        tr = self.track([0, 0.5, 1.0, 1.5, 2.0, 2.5])          # 0.3 s 동안 0.75도
        out = arena_geom.match_poses([(Path('a.jpg'), tr[2][0])], tr, lag_ns=0)
        self.assertFalse(out[0].turning)

    def test_yaw_wraparound_is_not_turning(self):
        tr = self.track([359, 359.5, 0, 0.5, 1.0, 1.5])
        out = arena_geom.match_poses([(Path('a.jpg'), tr[2][0])], tr, lag_ns=0)
        self.assertFalse(out[0].turning)
        self.assertAlmostEqual(out[0].yaw, 0.0, places=6)

    def test_out_of_range_frames_dropped(self):
        tr = self.track([0] * 6)
        t0, t1 = tr[0][0], tr[-1][0]
        frames = [(Path('early.jpg'), t0 + 100_000_000), (Path('ok.jpg'), t0 + 600_000_000),
                  (Path('late.jpg'), t1 - 100_000_000), (Path('way_late.jpg'), t1 + NS)]
        out = arena_geom.match_poses(frames, tr, lag_ns=0)
        self.assertEqual([f.path.name for f in out], ['ok.jpg'])

    def test_too_short_track_gives_nothing(self):
        self.assertEqual(arena_geom.match_poses([(Path('a.jpg'), 5)], [(5, 0, 0, 0)]), [])


class AurocTest(unittest.TestCase):
    def test_perfect_separation(self):
        self.assertEqual(arena_geom.auroc([1, 2, 3, 4], [False, False, True, True]), 1.0)

    def test_inverted(self):
        self.assertEqual(arena_geom.auroc([1, 2, 3, 4], [True, True, False, False]), 0.0)

    def test_one_label_only_is_none(self):
        self.assertIsNone(arena_geom.auroc([1, 2, 3], [True, True, True]))
        self.assertIsNone(arena_geom.auroc([1, 2, 3], [False, False, False]))

    def test_ties_count_half(self):
        self.assertEqual(arena_geom.auroc([1, 1, 1, 1], [True, False, True, False]), 0.5)


class SessionCliTest(unittest.TestCase):
    def make_session(self, root, poses, frame_ts):
        header = make_header(ROOMS, DOORS)
        lines = [json.dumps(header)]
        for t, x, z, yaw in poses:
            lines.append(json.dumps({'type': 'pose', 'qpc': t * FREQ // NS, 't': t / NS, 'pos': [x, 0.08, z],
                                     'yaw': yaw, 'room': 0}))
        truth = root / 'truth.jsonl'
        truth.write_text('\n'.join(lines) + '\n', encoding='utf-8')
        sess = root / 'sess'
        (sess / 'frames').mkdir(parents=True)
        for i, t in enumerate(frame_ts):
            (sess / 'frames' / f'{t:019d}_{i + 1}.jpg').write_bytes(b'')
        (sess / 'frames' / 'notes.txt').write_text('x', encoding='utf-8')
        return sess, truth

    def test_list_session_frames_sorted_and_filtered(self):
        with tempfile.TemporaryDirectory() as tmp:
            sess, _ = self.make_session(Path(tmp), [], [3 * NS, NS, 2 * NS])
            got = arena_geom.list_session_frames(sess)
            self.assertEqual([t for _, t in got], [NS, 2 * NS, 3 * NS])
            self.assertEqual(arena_geom.list_session_frames(Path(tmp) / 'none'), [])

    def test_cli_summary(self):
        # (0,0)에서 문간 한가운데로 +z를 보고 서 있다: 정면 거리 17.7 m
        poses = [(10 * NS + i * 200_000_000, 0.0, 0.0, 0.0) for i in range(30)]
        frame_ts = [10 * NS + 1_000_000_000 + i * 100_000_000 for i in range(20)]
        with tempfile.TemporaryDirectory() as tmp:
            sess, truth = self.make_session(Path(tmp), poses, frame_ts)
            out = Path(tmp) / 'r.json'
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                code = arena_geom.main([str(sess), str(truth), '--step', '2', '--out', str(out)])
            self.assertEqual(code, 0)
            res = json.loads(out.read_text(encoding='utf-8'))
            self.assertEqual(json.loads(buf.getvalue()), res)
            self.assertEqual(res['frames'], 10)
            self.assertEqual(res['turning_excluded'], 0)
            self.assertAlmostEqual(res['front_median_m'], 17.7, places=3)
            self.assertEqual(res['front_lt_1p5_ratio'], 0.0)
            self.assertEqual(res['front_lt_2p5_ratio'], 0.0)

    def test_cli_rejects_missing_inputs(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(arena_geom.main(['nope', 'nope.jsonl']), 2)

    def test_load_truth_rejects_stopwatch_clock(self):
        with tempfile.TemporaryDirectory() as tmp:
            header = make_header(ROOMS, DOORS)
            header['clock'] = 'stopwatch'
            p = Path(tmp) / 't.jsonl'
            p.write_text(json.dumps(header) + '\n', encoding='utf-8')
            with self.assertRaises(ValueError):
                arena_geom.load_truth(p)


if __name__ == '__main__':
    unittest.main()
