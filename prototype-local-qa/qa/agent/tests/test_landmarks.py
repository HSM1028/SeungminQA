import ast
import inspect
import math
import unittest

from agent.world import landmarks
from agent.world.landmarks import Landmark, LandmarkConfig, LandmarkMemory, project_to_plane
from agent.world.spatial import bearing

MS = 1_000_000
HFOV = 90.0
VFOV = 60.0
EYE = 1.6


def _turn(a: float, b: float) -> float:
    """a에서 b까지 도는 각의 크기, [0, 180]."""
    return abs((b - a + 180.0) % 360.0 - 180.0)


def _proj(yaw=0.0, u=0.0, v=0.0, pitch=30.0, eye=EYE, height=0.0, max_dist=15.0, x=1.0, z=-2.0):
    return project_to_plane(x, z, yaw, u, v, pitch, HFOV, VFOV, eye, height, max_dist)


class ProjectToPlaneTest(unittest.TestCase):
    def test_center_pitch_gives_forward_distance(self):
        for yaw in (0.0, 90.0, 200.0, 350.0):
            with self.subTest(yaw=yaw):
                lx, lz, dist, heading = _proj(yaw=yaw)
                self.assertAlmostEqual(dist, EYE / math.tan(math.radians(30.0)), places=9)
                self.assertAlmostEqual(_turn(heading, yaw), 0.0, places=9)
                self.assertAlmostEqual(math.hypot(lx - 1.0, lz + 2.0), dist, places=9)
                self.assertAlmostEqual(_turn(bearing(1.0, -2.0, lx, lz), heading), 0.0, places=9)

    def test_heading_matches_spatial_bearing(self):
        for yaw in (0.0, 45.0, 135.0, 270.0):
            for u in (-0.7, 0.4):
                with self.subTest(yaw=yaw, u=u):
                    lx, lz, _, heading = _proj(yaw=yaw, u=u, v=0.3)
                    self.assertAlmostEqual(_turn(bearing(1.0, -2.0, lx, lz), heading), 0.0, places=9)

    def test_zero_pitch_below_center_hits_floor(self):
        v = 0.5
        lx, lz, dist, heading = _proj(yaw=0.0, v=v, pitch=0.0)
        self.assertAlmostEqual(dist, EYE / (math.tan(math.radians(VFOV / 2.0)) * v), places=9)
        self.assertAlmostEqual(heading, 0.0, places=9)
        self.assertAlmostEqual(lx, 1.0, places=9)
        self.assertAlmostEqual(lz, -2.0 + dist, places=9)

    def test_horizon_and_above_are_none(self):
        self.assertIsNone(_proj(v=0.0, pitch=0.0))
        self.assertIsNone(_proj(v=-0.3, pitch=0.0))
        self.assertIsNone(_proj(v=0.0, pitch=-10.0))

    def test_too_far_is_none(self):
        self.assertIsNone(_proj(pitch=5.0))               # 1.6 / tan(5도) = 18.3 m
        self.assertIsNotNone(_proj(pitch=5.0, max_dist=20.0))

    def test_positive_u_is_to_the_right(self):
        for yaw in (0.0, 90.0, 200.0):
            with self.subTest(yaw=yaw):
                lx, lz, _, heading = _proj(yaw=yaw, u=0.5)
                turn = (bearing(1.0, -2.0, lx, lz) - yaw) % 360.0
                self.assertTrue(0.0 < turn < 180.0, turn)
                lx, lz, _, heading = _proj(yaw=yaw, u=-0.5)
                turn = (bearing(1.0, -2.0, lx, lz) - yaw) % 360.0
                self.assertTrue(180.0 < turn < 360.0, turn)

    def test_right_is_plus_x_at_yaw_zero(self):
        lx, lz, _, _ = _proj(yaw=0.0, u=0.5)
        self.assertGreater(lx, 1.0)
        self.assertGreater(lz, -2.0)

    def test_heading_is_exact_not_the_approximation(self):
        u = 0.8
        approx = math.degrees(math.atan(u * math.tan(math.radians(HFOV / 2.0))))
        exact = math.degrees(math.atan2(u * math.tan(math.radians(HFOV / 2.0)), math.cos(math.radians(25.0))))
        self.assertAlmostEqual(exact, 41.43, delta=0.05)         # 손으로 계산한 값
        for yaw in (0.0, 120.0):
            for sign in (1.0, -1.0):
                with self.subTest(yaw=yaw, sign=sign):
                    heading = _proj(yaw=yaw, u=sign * u, pitch=25.0)[3]
                    self.assertGreater(_turn(heading, (yaw + sign * approx) % 360.0), 1.0)
                    self.assertAlmostEqual(_turn(heading, (yaw + sign * exact) % 360.0), 0.0, places=9)

    def test_pitch_u_v_together_match_independent_ray(self):
        # pitch != 0, u != 0, v != 0를 함께 쓰는 점 하나. 구현의 식을 베끼지 않고 카메라 기저 벡터로 시선을 만든다:
        # 세계 축 (x, y 위, z)에서 yaw만 돈 기저(앞 f0, 오른쪽 r0, 위 (0,1,0))를 pitch만큼 아래로 기울이고
        # (앞 = f0·cos p - 위·sin p, 위 = 위·cos p + f0·sin p), 시선 = tan(h/2)·u·오른쪽 - tan(v/2)·v·위 + 앞.
        x, z, yaw, pitch, u, v, eye = 1.0, -2.0, 30.0, 20.0, 0.5, 0.4, 1.6
        y, p = math.radians(yaw), math.radians(pitch)
        f0, r0, up0 = (math.sin(y), 0.0, math.cos(y)), (math.cos(y), 0.0, -math.sin(y)), (0.0, 1.0, 0.0)
        fwd = [f0[i] * math.cos(p) - up0[i] * math.sin(p) for i in range(3)]
        up = [up0[i] * math.cos(p) + f0[i] * math.sin(p) for i in range(3)]
        ray = [math.tan(math.radians(HFOV) / 2.0) * u * r0[i] - math.tan(math.radians(VFOV) / 2.0) * v * up[i] + fwd[i]
               for i in range(3)]
        t = (0.0 - eye) / ray[1]
        want = (x + t * ray[0], z + t * ray[2], t * math.hypot(ray[0], ray[2]),
                math.degrees(math.atan2(ray[0], ray[2])) % 360.0)
        got = project_to_plane(x, z, yaw, u, v, pitch, HFOV, VFOV, eye, 0.0)
        for g, w in zip(got, want):
            self.assertAlmostEqual(g, w, places=9)
        # 같은 점을 따로 풀어 상수로 적은 값(교차항 부호가 뒤집히면 달라진다)
        for g, w in zip(got, (3.47103, -0.58214, 2.84891, 60.1531)):
            self.assertAlmostEqual(g, w, places=3)

    def test_surface_above_eye_is_hit_only_when_looking_up(self):
        lx, lz, dist, heading = _proj(pitch=-20.0, height=2.5)
        self.assertAlmostEqual(dist, (2.5 - EYE) / math.tan(math.radians(20.0)), places=9)
        self.assertAlmostEqual(heading, 0.0, places=9)
        self.assertIsNone(_proj(pitch=20.0, height=2.5))
        self.assertIsNone(_proj(pitch=0.0, height=2.5))

    def test_surface_at_eye_height_is_none(self):
        self.assertIsNone(_proj(height=EYE))

    def test_same_input_same_output(self):
        a = _proj(yaw=33.0, u=0.3, v=0.2, pitch=12.0)
        b = _proj(yaw=33.0, u=0.3, v=0.2, pitch=12.0)
        self.assertEqual(a, b)

    def test_heading_in_range(self):
        for yaw in range(-720, 721, 45):
            with self.subTest(yaw=yaw):
                heading = _proj(yaw=float(yaw), u=0.2)[3]
                self.assertTrue(0.0 <= heading < 360.0, heading)


class LandmarkConfigTest(unittest.TestCase):
    def test_defaults(self):
        c = LandmarkConfig()
        self.assertEqual((c.update, c.confirm_frames, c.episode_gap_ms), ('latest', 3, 2000.0))
        self.assertEqual(c.backoff_ms, (30000.0, 60000.0, 120000.0))

    def test_bad_values(self):
        for kw in ({'update': 'oldest'}, {'confirm_frames': 0}, {'episode_gap_ms': 0.0}, {'backoff_ms': ()}):
            with self.subTest(**kw):
                with self.assertRaises(ValueError):
                    LandmarkConfig(**kw)


class LandmarkMemoryTest(unittest.TestCase):
    def test_new_then_closer_moves_farther_stays(self):
        m = LandmarkMemory()
        lm, ev = m.observe('exit', 1 * MS, 5.0, 5.0, 4.0)
        self.assertEqual(ev, 'new')
        self.assertIsInstance(lm, Landmark)
        self.assertEqual((lm.frames, lm.episodes, lm.refutes, lm.retry_ns, lm.src), (1, 1, 0, 0, 'color'))
        self.assertEqual((lm.first_ns, lm.last_ns, lm.dist), (1 * MS, 1 * MS, 4.0))
        lm, ev = m.observe('exit', 101 * MS, 5.5, 5.0, 3.0)
        self.assertEqual(ev, 'moved')
        self.assertEqual((lm.x, lm.z, lm.dist, lm.frames, lm.last_ns), (5.5, 5.0, 3.0, 2, 101 * MS))
        lm, ev = m.observe('exit', 201 * MS, 9.0, 9.0, 6.0)
        self.assertEqual(ev, 'seen')
        self.assertEqual((lm.x, lm.z, lm.dist, lm.frames, lm.episodes), (5.5, 5.0, 3.0, 3, 1))
        self.assertEqual(lm.first_ns, 1 * MS)

    def test_latest_moves_after_gap_even_if_farther(self):
        m = LandmarkMemory(LandmarkConfig(update='latest'))
        m.observe('exit', 0, 5.0, 5.0, 3.0)
        lm, ev = m.observe('exit', 5000 * MS, 7.0, 7.0, 8.0)
        self.assertEqual(ev, 'moved')
        self.assertEqual((lm.x, lm.z, lm.dist, lm.episodes), (7.0, 7.0, 8.0, 2))
        lm, ev = m.observe('exit', 5100 * MS, 7.5, 7.0, 6.0)      # 새 에피소드 안에서 더 가깝다
        self.assertEqual(ev, 'moved')
        self.assertEqual((lm.x, lm.dist, lm.episodes), (7.5, 6.0, 2))
        lm, ev = m.observe('exit', 5200 * MS, 9.0, 9.0, 7.0)      # 더 멀다
        self.assertEqual(ev, 'seen')
        self.assertEqual((lm.x, lm.dist), (7.5, 6.0))

    def test_first_ignores_later_episodes(self):
        m = LandmarkMemory(LandmarkConfig(update='first'))
        m.observe('exit', 0, 5.0, 5.0, 3.0)
        lm, ev = m.observe('exit', 5000 * MS, 7.0, 7.0, 8.0)
        self.assertEqual(ev, 'seen')
        self.assertEqual((lm.x, lm.z, lm.dist, lm.episodes), (5.0, 5.0, 3.0, 2))
        lm, ev = m.observe('exit', 5100 * MS, 7.0, 7.0, 1.0)      # 뒤 에피소드에서는 더 가까워도 그대로
        self.assertEqual(ev, 'seen')
        self.assertEqual((lm.x, lm.dist), (5.0, 3.0))

    def test_first_still_refines_within_first_episode(self):
        m = LandmarkMemory(LandmarkConfig(update='first'))
        m.observe('exit', 0, 5.0, 5.0, 3.0)
        lm, ev = m.observe('exit', 100 * MS, 5.2, 5.0, 2.0)
        self.assertEqual(ev, 'moved')
        self.assertEqual((lm.x, lm.dist), (5.2, 2.0))

    def test_gap_boundary(self):
        m = LandmarkMemory(LandmarkConfig(episode_gap_ms=2000.0))
        m.observe('exit', 0, 0.0, 0.0, 5.0)
        lm, _ = m.observe('exit', 2000 * MS, 0.0, 0.0, 5.0)       # 같은 값: 이어진 에피소드
        self.assertEqual(lm.episodes, 1)
        lm, _ = m.observe('exit', 2000 * MS + 2000 * MS + 1, 0.0, 0.0, 5.0)
        self.assertEqual(lm.episodes, 2)

    def test_best_needs_confirm_frames(self):
        m = LandmarkMemory(LandmarkConfig(confirm_frames=3))
        m.observe('exit', 0, 1.0, 1.0, 4.0)
        self.assertIsNone(m.best('exit', 10 * MS))
        m.observe('exit', 100 * MS, 1.0, 1.0, 4.0)
        self.assertIsNone(m.best('exit', 200 * MS))
        m.observe('exit', 200 * MS, 1.0, 1.0, 4.0)
        lm = m.best('exit', 300 * MS)
        self.assertIsNotNone(lm)
        self.assertEqual(lm.frames, 3)
        self.assertIs(m.get('exit'), lm)

    def test_refute_backoff_and_recovery(self):
        m = LandmarkMemory(LandmarkConfig(confirm_frames=1))
        m.observe('exit', 0, 1.0, 1.0, 4.0)
        now = 10_000 * MS
        expect_s = (30, 60, 120, 120)
        for n, secs in enumerate(expect_s, start=1):
            with self.subTest(n=n):
                lm = m.refute('exit', now)
                self.assertEqual(lm.refutes, n)
                self.assertEqual(lm.retry_ns, now + secs * 1000 * MS)
                self.assertIsNone(m.best('exit', now))
                self.assertIsNone(m.best('exit', lm.retry_ns - 1))
                self.assertIs(m.best('exit', lm.retry_ns), lm)
                self.assertIsNotNone(m.get('exit'))             # 지우지 않는다
                now = lm.retry_ns + 1000 * MS

    def test_observe_after_refute_clears_backoff(self):
        m = LandmarkMemory(LandmarkConfig(confirm_frames=1))
        m.observe('exit', 0, 1.0, 1.0, 4.0)
        m.refute('exit', 1000 * MS)
        self.assertIsNone(m.best('exit', 2000 * MS))
        lm, _ = m.observe('exit', 3000 * MS, 1.0, 1.0, 4.0)
        self.assertEqual((lm.refutes, lm.retry_ns), (0, 0))
        self.assertIs(m.best('exit', 3000 * MS), lm)

    def test_unknown_kind(self):
        m = LandmarkMemory()
        self.assertIsNone(m.get('exit'))
        self.assertIsNone(m.best('exit', 0))
        self.assertIsNone(m.refute('exit', 0))
        self.assertEqual(m.stats(), {})

    def test_kinds_do_not_mix(self):
        m = LandmarkMemory(LandmarkConfig(confirm_frames=1))
        m.observe('exit', 0, 1.0, 2.0, 3.0)
        m.observe('terminal', 10 * MS, 8.0, 9.0, 3.0, src='ocr')
        m.refute('exit', 20 * MS)
        self.assertIsNone(m.best('exit', 30 * MS))
        t = m.best('terminal', 30 * MS)
        self.assertEqual((t.x, t.z, t.refutes, t.src), (8.0, 9.0, 0, 'ocr'))
        self.assertEqual((m.get('exit').x, m.get('exit').z), (1.0, 2.0))
        self.assertIsNone(m.refute('other', 0))

    def test_time_going_backwards_raises(self):
        m = LandmarkMemory()
        m.observe('exit', 100 * MS, 1.0, 1.0, 4.0)
        with self.assertRaises(ValueError):
            m.observe('exit', 99 * MS, 1.0, 1.0, 4.0)
        m.observe('exit', 100 * MS, 1.0, 1.0, 4.0)                 # 같은 시각은 된다
        m.observe('terminal', 1 * MS, 1.0, 1.0, 4.0)                # 다른 종류는 따로 센다

    def test_stats_format(self):
        m = LandmarkMemory()
        m.observe('exit', 0, 1.0, 2.0, 3.0)
        m.observe('exit', 5000 * MS, 1.5, 2.5, 2.0)
        m.refute('exit', 6000 * MS)
        self.assertEqual(m.stats(), {'exit': {'x': 1.5, 'z': 2.5, 'frames': 2, 'episodes': 2, 'refutes': 1,
                                              'x0': 1.0, 'z0': 2.0}})

    def test_first_episode_position_follows_the_closest_sighting(self):
        m = LandmarkMemory()
        lm, _ = m.observe('exit', 0, 5.0, 5.0, 4.0)
        self.assertEqual((lm.x0, lm.z0), (5.0, 5.0))               # 처음 본 관측
        lm, _ = m.observe('exit', 100 * MS, 5.5, 5.2, 3.0)         # 더 가깝다
        self.assertEqual((lm.x0, lm.z0), (5.5, 5.2))
        lm, _ = m.observe('exit', 200 * MS, 9.0, 9.0, 6.0)         # 더 멀다
        self.assertEqual((lm.x0, lm.z0), (5.5, 5.2))
        lm, _ = m.observe('exit', 300 * MS, 6.0, 5.5, 2.0)         # 더 가깝다
        self.assertEqual((lm.x0, lm.z0), (6.0, 5.5))

    def test_first_episode_position_is_frozen_after_the_first_episode(self):
        m = LandmarkMemory(LandmarkConfig(update='latest'))
        m.observe('exit', 0, 5.0, 5.0, 3.0)
        lm, ev = m.observe('exit', 5000 * MS, 7.0, 7.0, 8.0)       # 두 번째 에피소드가 x, z를 바꾼다
        self.assertEqual((ev, lm.x, lm.z, lm.episodes), ('moved', 7.0, 7.0, 2))
        self.assertEqual((lm.x0, lm.z0), (5.0, 5.0))
        lm, ev = m.observe('exit', 5100 * MS, 7.5, 7.0, 0.5)       # 훨씬 가까이 봐도 그대로
        self.assertEqual((ev, lm.x, lm.z), ('moved', 7.5, 7.0))
        self.assertEqual((lm.x0, lm.z0), (5.0, 5.0))
        lm, _ = m.observe('exit', 20000 * MS, 1.0, 1.0, 0.1)       # 세 번째 에피소드도 그대로
        self.assertEqual((lm.x0, lm.z0), (5.0, 5.0))

    def test_first_episode_position_with_the_first_rule(self):
        m = LandmarkMemory(LandmarkConfig(update='first'))
        lm, _ = m.observe('exit', 0, 5.0, 5.0, 3.0)
        self.assertEqual((lm.x0, lm.z0), (5.0, 5.0))
        lm, _ = m.observe('exit', 100 * MS, 5.2, 5.0, 2.0)
        self.assertEqual((lm.x0, lm.z0, lm.x, lm.z), (5.2, 5.0, 5.2, 5.0))
        lm, _ = m.observe('exit', 200 * MS, 9.0, 9.0, 6.0)
        self.assertEqual((lm.x0, lm.z0), (5.2, 5.0))
        lm, _ = m.observe('exit', 5000 * MS, 7.0, 7.0, 0.5)        # 뒤 에피소드는 가까워도 그대로
        self.assertEqual((lm.x0, lm.z0, lm.x, lm.z), (5.2, 5.0, 5.2, 5.0))

    def test_stats_carry_the_first_episode_position(self):
        m = LandmarkMemory()
        m.observe('exit', 0, 1.0, 2.0, 3.0)
        m.observe('exit', 100 * MS, 1.2, 2.2, 2.0)
        m.observe('exit', 5000 * MS, 8.0, 9.0, 4.0)
        m.seed('terminal', 3.0, 4.0, 2)
        stats = m.stats()
        self.assertEqual((stats['exit']['x0'], stats['exit']['z0']), (1.2, 2.2))
        self.assertEqual((stats['exit']['x'], stats['exit']['z']), (8.0, 9.0))
        self.assertEqual((stats['terminal']['x0'], stats['terminal']['z0']), (3.0, 4.0))


class SeededLandmarkTest(unittest.TestCase):
    def test_seed_is_usable_at_once_when_confirmed(self):
        m = LandmarkMemory(LandmarkConfig(confirm_frames=3))
        lm = m.seed('exit', 5.0, 6.0, 3)
        self.assertEqual((lm.kind, lm.x, lm.z, lm.frames, lm.episodes, lm.refutes, lm.retry_ns, lm.src),
                         ('exit', 5.0, 6.0, 3, 0, 0, 0, 'prior'))
        self.assertEqual((lm.dist, lm.first_ns, lm.last_ns), (math.inf, 0, 0))
        self.assertIs(m.best('exit', 0), lm)
        self.assertIs(m.get('exit'), lm)

    def test_seed_below_confirm_frames_is_not_usable(self):
        m = LandmarkMemory(LandmarkConfig(confirm_frames=3))
        lm = m.seed('exit', 5.0, 6.0, 2)
        self.assertIsNone(m.best('exit', 10_000 * MS))
        self.assertIs(m.get('exit'), lm)

    def test_seed_twice_or_after_observe_raises(self):
        m = LandmarkMemory()
        m.seed('exit', 1.0, 1.0, 3)
        with self.assertRaises(ValueError):
            m.seed('exit', 2.0, 2.0, 3)
        self.assertEqual((m.get('exit').x, m.get('exit').z), (1.0, 1.0))
        m.observe('terminal', 0, 1.0, 1.0, 4.0)
        with self.assertRaises(ValueError):
            m.seed('terminal', 2.0, 2.0, 3)

    def test_live_sighting_replaces_seed_even_with_first_rule(self):
        for update in ('first', 'latest'):
            with self.subTest(update=update):
                m = LandmarkMemory(LandmarkConfig(update=update))
                m.seed('exit', 5.0, 6.0, 3)
                lm, ev = m.observe('exit', 0, 7.0, 8.0, 4.0)      # t_ns == 0도 새 에피소드로 센다
                self.assertEqual(ev, 'moved')
                self.assertEqual((lm.x, lm.z, lm.dist, lm.src, lm.episodes, lm.frames),
                                 (7.0, 8.0, 4.0, 'color', 1, 4))
                self.assertIs(m.get('exit'), lm)

    def test_after_replacement_it_behaves_like_a_live_landmark(self):
        m = LandmarkMemory(LandmarkConfig(update='first', confirm_frames=1))
        m.seed('exit', 5.0, 6.0, 3)
        m.observe('exit', 1000 * MS, 7.0, 8.0, 4.0)
        lm, ev = m.observe('exit', 1100 * MS, 9.0, 9.0, 6.0)      # 같은 에피소드, 더 멀다
        self.assertEqual((ev, lm.x, lm.dist, lm.episodes), ('seen', 7.0, 4.0, 1))
        lm, ev = m.observe('exit', 1200 * MS, 7.5, 8.0, 2.0)      # 같은 에피소드, 더 가깝다
        self.assertEqual((ev, lm.x, lm.dist, lm.src), ('moved', 7.5, 2.0, 'color'))
        lm = m.refute('exit', 2000 * MS)
        self.assertIsNotNone(m.get('exit'))                        # 지우지 않고 쉬는 시간을 건다
        self.assertEqual((lm.refutes, lm.retry_ns), (1, 2000 * MS + 30_000 * MS))
        self.assertIsNone(m.best('exit', 2000 * MS))

    def test_seeded_landmark_takes_its_first_episode_position_from_the_first_live_sighting(self):
        for update in ('first', 'latest'):
            with self.subTest(update=update):
                m = LandmarkMemory(LandmarkConfig(update=update))
                lm = m.seed('exit', 5.0, 6.0, 3)
                self.assertEqual((lm.x0, lm.z0), (5.0, 6.0))       # 쓰이지 않는 자리 채움
                lm, _ = m.observe('exit', 0, 7.0, 8.0, 4.0)
                self.assertEqual((lm.x0, lm.z0), (7.0, 8.0))
                lm, _ = m.observe('exit', 100 * MS, 9.0, 9.0, 6.0)  # 같은 에피소드, 더 멀다
                self.assertEqual((lm.x0, lm.z0), (7.0, 8.0))
                lm, _ = m.observe('exit', 200 * MS, 7.5, 8.0, 2.0)  # 같은 에피소드, 더 가깝다
                self.assertEqual((lm.x0, lm.z0), (7.5, 8.0))
                lm, _ = m.observe('exit', 5000 * MS, 1.0, 1.0, 0.5)  # 두 번째 에피소드
                self.assertEqual((lm.x0, lm.z0), (7.5, 8.0))

    def test_refute_forgets_a_seeded_landmark(self):
        m = LandmarkMemory(LandmarkConfig(confirm_frames=1))
        seeded = m.seed('exit', 5.0, 6.0, 3)
        got = m.refute('exit', 1000 * MS)
        self.assertIs(got, seeded)
        self.assertEqual(got.refutes, 1)
        self.assertEqual(got.retry_ns, 1000 * MS)
        self.assertIsNone(m.get('exit'))
        self.assertIsNone(m.best('exit', 10_000_000 * MS))
        self.assertNotIn('exit', m.stats())
        self.assertIsNone(m.refute('exit', 2000 * MS))

    def test_refute_keeps_a_live_landmark(self):
        m = LandmarkMemory(LandmarkConfig(confirm_frames=1))
        m.observe('exit', 0, 1.0, 1.0, 4.0)
        lm = m.refute('exit', 1000 * MS)
        self.assertIs(m.get('exit'), lm)
        self.assertEqual((lm.refutes, lm.retry_ns), (1, 1000 * MS + 30_000 * MS))
        self.assertIn('exit', m.stats())


class NoForbiddenImportTest(unittest.TestCase):
    def test_module_imports(self):
        tree = ast.parse(inspect.getsource(landmarks))
        names = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names += [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names.append(node.module or '')
        for name in names:
            top = name.split('.')[0]
            self.assertNotIn(top, ('time', 'threading', 'numpy'), name)
            self.assertFalse(name == 'agent.eval' or name.startswith('agent.eval.'), name)


if __name__ == '__main__':
    unittest.main()
