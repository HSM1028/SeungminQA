"""공간 그래프 시험. 칸·방위 규약, 노드 만들기와 들어가기, 믿는 시간, 막힘 표시, 다음 목표 고르기."""
import math
import time
import unittest

from agent.contracts import Pose
from agent.world.spatial import (BLOCKED, OPEN, SECTORS, UNKNOWN, SpatialMap, Target,
                                 bearing, sector_of)

S = 1_000_000_000


def P(x=0.0, z=0.0, yaw=0.0, move_yaw=None):
    return Pose(0, x, z, yaw, move_yaw)


class ConventionTest(unittest.TestCase):
    def test_sector_of(self):
        for deg, want in [(0, 0), (22.4, 0), (22.6, 1), (90, 2), (-45, 7), (359, 0), (725, 0)]:
            self.assertEqual(sector_of(deg), want, deg)

    def test_bearing(self):
        for (x1, z1), want in [((0, 1), 0), ((1, 0), 90), ((0, -1), 180), ((-1, 0), 270)]:
            self.assertAlmostEqual(bearing(0, 0, x1, z1), want, msg=str((x1, z1)))
        self.assertLess(bearing(0, 0, -1e-12, 1), 360.0)


class UpdateTest(unittest.TestCase):
    def setUp(self):
        self.m = SpatialMap()

    def test_first_update_creates_node(self):
        out = self.m.update(P(1.0, 2.0), False, 5 * S)
        node = self.m.current
        self.assertEqual(out, [('new', node)])
        self.assertEqual((node.id, node.x, node.z, node.visits), (0, 1.0, 2.0, 1))
        self.assertEqual(node.dirs_text(), UNKNOWN * SECTORS)
        self.assertEqual((node.created_ns, node.anchor_ns), (5 * S, 5 * S))

    def test_moving_inside_radius_changes_nothing_but_anchor(self):
        self.m.update(P(), False, 0)
        node = self.m.current
        self.assertEqual(self.m.update(P(1.5, 1.0), False, 3 * S), [])
        self.assertIs(self.m.current, node)
        self.assertEqual(node.anchor_ns, 3 * S)
        self.assertEqual(self.m.stats()['nodes'], 1)

    def test_leaving_radius_makes_new_node_with_open_dirs_and_edge(self):
        self.m.update(P(), False, 0)
        a = self.m.current
        out = self.m.update(P(0.0, 2.5), False, S)
        b = self.m.current
        self.assertNotEqual(a.id, b.id)
        self.assertEqual(out, [('new', b), ('dir', a)])
        self.assertEqual(a.dirs[0], OPEN)
        self.assertEqual(b.dirs[4], OPEN)
        self.assertEqual(self.m.stats()['edges'], 1)

    def test_coming_back_enters_existing_node(self):
        self.m.update(P(), False, 0)
        a = self.m.current
        self.m.update(P(0.0, 2.5), False, S)
        out = self.m.update(P(0.3, 0.2), False, 2 * S)
        self.assertEqual(out, [('enter', a)])
        self.assertIs(self.m.current, a)
        self.assertEqual(a.visits, 2)
        st = self.m.stats()
        self.assertEqual((st['nodes'], st['edges']), (2, 1))

    def test_enter_picks_nearest_trusted_node(self):
        m = SpatialMap(radius_m=2.0)
        m.update(P(0, 0), False, 0)
        m.update(P(0, 2.5), False, S)           # 노드 1
        m.update(P(0, 5.0), False, 2 * S)       # 노드 2
        m.update(P(0, 10.0), False, 3 * S)      # 노드 3
        m.update(P(0, 3.4), False, 4 * S)       # 1(0.9 m)과 2(1.6 m) 모두 반경 안, 1이 가깝다
        self.assertEqual(m.current.id, 1)

    def test_node_older_than_trust_is_not_entered_but_stays_queryable(self):
        self.m.update(P(), False, 0)
        a = self.m.current
        self.m.update(P(0.0, 2.5), False, S)
        out = self.m.update(P(0.0, 0.0), False, 62 * S)
        c = self.m.current
        self.assertEqual(out[0], ('new', c))
        self.assertNotIn(c.id, (0, 1))
        self.assertEqual(self.m.stats()['nodes'], 3)
        self.assertIs(self.m.node(a.id), a)
        self.assertIsNone(self.m.node(99))

    def test_staying_inside_radius_keeps_current_node(self):
        self.m.update(P(), False, 0)
        a = self.m.current
        for sec in range(10, 131, 10):
            self.assertEqual(self.m.update(P(0.5, 0.5), False, sec * S), [])
        self.assertIs(self.m.current, a)
        self.assertEqual(a.anchor_ns, 130 * S)
        self.assertEqual(self.m.stats()['trusted'], 1)

    def test_trusted_count_drops_old_nodes(self):
        self.m.update(P(), False, 0)
        self.m.update(P(0.0, 2.5), False, S)
        self.m.update(P(0.0, 2.5), False, 100 * S)
        st = self.m.stats()
        self.assertEqual((st['nodes'], st['trusted']), (2, 1))


class BlockedTest(unittest.TestCase):
    def setUp(self):
        self.m = SpatialMap()
        self.m.update(P(), False, 0)
        self.a = self.m.current

    def test_only_rising_edge_marks_blocked(self):
        out = self.m.update(P(yaw=0), True, S)
        self.assertEqual(out, [('dir', self.a)])
        self.assertEqual(self.a.dirs[0], BLOCKED)
        self.assertEqual(self.m.update(P(yaw=90), True, 2 * S), [])      # 계속 참이면 다시 표시하지 않는다
        self.assertEqual(self.a.dirs[2], UNKNOWN)
        self.m.update(P(yaw=90), False, 3 * S)
        self.assertEqual(self.m.update(P(yaw=90), True, 4 * S), [('dir', self.a)])
        self.assertEqual(self.a.dirs[2], BLOCKED)

    def test_open_dir_is_not_overwritten(self):
        self.m.update(P(0.0, 2.5), False, S)
        b = self.m.current
        self.assertEqual(self.m.update(P(0.0, 2.5, yaw=180), True, 2 * S), [])
        self.assertEqual(b.dirs[4], OPEN)

    def test_move_yaw_wins_over_yaw(self):
        self.m.update(P(yaw=0, move_yaw=90), True, S)
        self.assertEqual(self.a.dirs_text(), '??x?????')

    def test_negative_yaw(self):
        self.m.update(P(yaw=-90), True, S)
        self.assertEqual(self.a.dirs[6], BLOCKED)
        self.m.update(P(yaw=-45), False, 2 * S)
        self.m.update(P(yaw=-45), True, 3 * S)
        self.assertEqual(self.a.dirs[7], BLOCKED)

    def test_blocked_on_the_first_update_marks_the_new_node(self):
        m = SpatialMap()
        out = m.update(P(yaw=45), True, 0)
        self.assertEqual([c for c, _ in out], ['new', 'dir'])
        self.assertEqual(m.current.dirs[1], BLOCKED)

    def test_dir_after_move_comes_last(self):
        out = self.m.update(P(0.0, 2.5, yaw=90), True, S)
        self.assertEqual([c for c, _ in out], ['new', 'dir', 'dir'])
        self.assertEqual(out[1][1], self.a)
        self.assertEqual(out[2][1], self.m.current)


class ChooseHereTest(unittest.TestCase):
    def setUp(self):
        self.m = SpatialMap()
        self.m.update(P(), False, 0)

    def test_picks_least_turn(self):
        self.assertEqual(self.m.choose(P(yaw=0), S), Target('here', 0, 0, 0.0, 0))
        self.assertEqual(self.m.choose(P(yaw=180), S), Target('here', 0, 4, 180.0, 0))
        self.assertEqual(self.m.choose(P(yaw=-80), S).dir, 6)

    def test_goes_away_from_a_blocked_dir(self):
        self.m.update(P(yaw=0), True, S)        # 0번 막힘(벽)
        t = self.m.choose(P(yaw=0), 2 * S)
        self.assertEqual((t.mode, t.dir, t.heading), ('here', 4, 180.0))   # 바로 옆 칸이 아니라 벽에서 가장 먼 칸

    def test_among_equally_clear_dirs_least_turn_then_lower_dir(self):
        self.m.update(P(yaw=0), True, S)        # 0번 막힘
        self.m.current.dirs[4] = 'o'            # 반대쪽은 이미 지나온 길
        t = self.m.choose(P(yaw=0), 2 * S)      # 3번과 5번이 벽에서 같은 거리, 도는 양도 같다 → 번호가 작은 쪽
        self.assertEqual(t.dir, 3)
        self.assertEqual(self.m.choose(P(yaw=270), 2 * S).dir, 5)          # 덜 도는 쪽

    def test_skips_side_with_trusted_node_beyond_radius(self):
        # 0번 칸 방향 3 m에 노드를 두되 0번 칸은 모름으로 둔다(다른 노드에서 건너가 지도에 노드만 만든다)
        m = SpatialMap()
        m.update(P(0, 0), False, 0)
        m.update(P(-2.5, 0), False, S)          # 노드 1
        m.update(P(0, 3.0), False, 2 * S)       # 노드 2, 0번 칸 방향 3 m
        m.update(P(-2.5, 0), False, 3 * S)      # 노드 1로
        m.update(P(0, 0), False, 4 * S)         # 노드 0으로(1에서 왔으니 0의 6번 칸만 열림)
        a = m.current
        self.assertEqual((a.id, a.dirs[0]), (0, UNKNOWN))
        before = a.dirs_text()
        self.assertEqual(m.choose(P(yaw=0), 5 * S).dir, 1)
        self.assertEqual(a.dirs_text(), before)                  # choose는 지도를 바꾸지 않는다
        # 노드 2가 믿는 시간을 넘기면 0번 칸을 다시 고른다(노드 0은 머물러 있어 믿는다)
        m.update(P(0.1, 0), False, 70 * S)
        self.assertEqual(m.choose(P(yaw=0), 70 * S).dir, 0)

    def test_pose_exactly_on_radius_enters_node_and_pose_is_not_a_seen_side(self):
        m = SpatialMap()
        m.update(P(0, 0), False, 0)
        m.update(P(-2.5, 0), False, S)
        m.update(P(0, 2.0), False, 2 * S)        # 반경(2.0) 안: 노드 0으로 들어간다
        self.assertEqual(m.current.id, 0)
        self.assertEqual(m.choose(P(yaw=0), 3 * S).dir, 0)


class ChoosePathTest(unittest.TestCase):
    def build(self):
        """A(0,0) - B(0,2.5) - C(0,5), A - D(3,5) - C. 지금 A, A·B·D는 칸이 모두 찼고 C만 모름."""
        m = SpatialMap()
        for i, (x, z) in enumerate([(0, 0), (0, 2.5), (0, 5), (3, 5), (0, 0)]):
            m.update(P(x, z), False, (i + 1) * S)
        self.assertEqual(m.current.id, 0)
        for nid in (0, 1, 3):
            m.node(nid).dirs[:] = [BLOCKED] * SECTORS
        return m

    def test_path_to_nearest_node_with_unknown(self):
        m = self.build()
        t = m.choose(P(0.5, 0), 6 * S)
        self.assertEqual((t.mode, t.node, t.goal, t.dir), ('path', 1, 2, 0))
        self.assertAlmostEqual(t.heading, bearing(0.5, 0, 0, 2.5))

    def test_fail_edge_reroutes_then_expires(self):
        m = self.build()
        m.fail_edge(0, 1, 10 * S)
        t = m.choose(P(), 11 * S)
        self.assertEqual((t.node, t.goal, t.dir), (3, 2, sector_of(bearing(0, 0, 3, 5))))
        m.fail_edge(1, 0, 10 * S)               # 반대 순서로 불러도 같은 간선
        self.assertEqual(m.choose(P(), 39 * S).node, 3)
        self.assertEqual(m.choose(P(), 40 * S).node, 1)          # 30초 뒤 다시 그 경로

    def test_no_route_when_all_edges_failed(self):
        m = self.build()
        m.fail_edge(0, 1, 10 * S)
        m.fail_edge(0, 3, 10 * S)
        self.assertIsNone(m.choose(P(), 11 * S))

    def test_fail_edge_on_missing_edge_is_noop(self):
        m = self.build()
        m.fail_edge(0, 2, 10 * S)
        m.fail_edge(7, 8, 10 * S)
        self.assertEqual(m.choose(P(), 11 * S).node, 1)

    def test_untrusted_nodes_are_not_routed_through(self):
        m = self.build()
        # 노드 0은 머물러 믿고, 1·2·3은 앵커가 2~4초라 62초 뒤에는 믿지 않는다
        m.update(P(0.1, 0), False, 70 * S)
        self.assertIsNone(m.choose(P(), 70 * S))


class ChooseNoneTest(unittest.TestCase):
    def test_none_before_update(self):
        self.assertIsNone(SpatialMap().choose(P(), 0))

    def test_none_when_nothing_left(self):
        m = SpatialMap()
        m.update(P(), False, 0)
        m.current.dirs[:] = [BLOCKED] * SECTORS
        self.assertIsNone(m.choose(P(), S))


class StatsTest(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(SpatialMap().stats(),
                         {'nodes': 0, 'trusted': 0, 'edges': 0, 'visits': 0, 'unknown': 0, 'current': None})

    def test_values(self):
        m = SpatialMap()
        m.update(P(), False, 0)
        m.update(P(0, 2.5), False, S)
        self.assertEqual(m.stats(), {'nodes': 2, 'trusted': 2, 'edges': 1, 'visits': 2,
                                     'unknown': 7, 'current': 1})
        m.update(P(0, 0), False, 2 * S)
        self.assertEqual(m.stats(), {'nodes': 2, 'trusted': 2, 'edges': 1, 'visits': 3,
                                     'unknown': 7, 'current': 0})


class ScaleTest(unittest.TestCase):
    def test_thousands_of_nodes_do_not_slow_update(self):
        m = SpatialMap()
        for i in range(3000):                    # 1초마다 3 m씩: 새 노드가 계속 생기고 믿는 노드는 60개쯤
            m.update(P(0, 3.0 * i), False, i * S)
        self.assertEqual(m.stats()['nodes'], 3000)
        self.assertLess(m.stats()['trusted'], 100)
        t0 = time.perf_counter()
        for i in range(3000, 4000):
            m.update(P(0, 3.0 * i), False, i * S)
        self.assertLess(time.perf_counter() - t0, 1.0)
        self.assertEqual(m.stats()['nodes'], 4000)


class SetDirTest(unittest.TestCase):
    def setUp(self):
        self.m = SpatialMap()
        self.m.update(P(), False, 0)

    def test_marks_an_unknown_dir_and_the_next_update_reports_it(self):
        self.assertTrue(self.m.set_dir(0, 2, 'x'))
        self.assertEqual(self.m.current.dirs_text(), '??x?????')
        out = self.m.update(P(), False, S)
        self.assertEqual([(c, n.id) for c, n in out], [('dir', 0)])
        self.assertEqual(self.m.update(P(), False, 2 * S), [])          # 한 번만 알린다

    def test_does_not_overwrite_a_known_dir_or_accept_bad_input(self):
        self.m.set_dir(0, 2, 'o')
        self.assertFalse(self.m.set_dir(0, 2, 'x'))                      # 실제로 지나간 칸을 막힘으로 바꾸지 않는다
        self.assertEqual(self.m.current.dirs[2], 'o')
        self.assertFalse(self.m.set_dir(99, 0, 'x'))
        self.assertFalse(self.m.set_dir(0, 8, 'x'))
        self.assertFalse(self.m.set_dir(0, 0, '?'))

    def test_a_marked_dir_is_not_chosen_again(self):
        for k in range(8):
            t = self.m.choose(P(yaw=0), S)
            self.assertIsNotNone(t)
            self.assertTrue(self.m.set_dir(0, t.dir, 'x'))
        self.assertIsNone(self.m.choose(P(yaw=0), S))                    # 여덟 칸을 다 해 보면 고를 것이 없다


HFOV = 107.5
N = 16


def one_hot(i, v=1.0, n=N):
    s = [0.0] * n
    s[i] = v
    return s


def strip_bearing(i, yaw, n=N, hfov=HFOV):
    u = (i + 0.5) / n * 2 - 1
    return (yaw + math.degrees(math.atan(u * math.tan(math.radians(hfov) / 2)))) % 360.0


class ObserveViewTest(unittest.TestCase):
    def setUp(self):
        self.m = SpatialMap()
        self.m.update(P(), False, 0)
        self.node = self.m.current

    def test_no_node_gives_empty_list(self):
        self.assertEqual(SpatialMap().observe_view(0.0, [1.0] * N, HFOV, 0), [])

    def test_new_node_has_empty_visual_layer(self):
        n = self.node
        self.assertEqual((n.view, n.prefer), ([None] * 8, [None] * 8))
        self.assertEqual((n.door, n.scanned), ([False] * 8, [False] * 8))

    def test_strips_map_to_sectors_at_yaw_0(self):
        for i, want in [(7, 0), (8, 0), (0, 7), (1, 7), (15, 1), (14, 1)]:
            m = SpatialMap()
            m.update(P(), False, 0)
            self.assertIn(want, m.observe_view(0.0, one_hot(i), HFOV, S), i)
            self.assertEqual(m.current.view[want], 1.0, i)
            self.assertEqual(m.current.prefer[want], strip_bearing(i, 0.0), i)

    def test_yaw_90_shifts_sectors_by_two(self):
        # 칸은 45도 간격이라 yaw 90은 두 칸 옮겨진다(0→2, 7→1, 1→3)
        for i, want in [(8, 2), (0, 1), (15, 3)]:
            m = SpatialMap()
            m.update(P(), False, 0)
            m.observe_view(90.0, one_hot(i), HFOV, S)
            self.assertEqual(m.current.view[want], 1.0, i)

    def test_yaw_45_shifts_by_one_sector(self):
        self.m.observe_view(45.0, one_hot(8), HFOV, S)                          # 정면 띠(8)는 방위 45도 근처
        self.assertEqual(self.node.view[1], 1.0)

    def test_view_is_max_of_strips_in_sector_and_prefer_is_its_bearing(self):
        strips = [0.0] * N
        strips[7], strips[8] = 0.3, 0.8
        self.m.observe_view(0.0, strips, HFOV, S)
        self.assertEqual(self.node.view[0], 0.8)
        self.assertEqual(self.node.prefer[0], strip_bearing(8, 0.0))

    def test_repeated_observations_keep_the_max(self):
        self.m.observe_view(0.0, one_hot(8, 0.4), HFOV, S)
        self.assertEqual(self.m.observe_view(10.0, one_hot(8, 0.9), HFOV, 2 * S).count(0), 1)
        self.assertEqual((self.node.view[0], self.node.prefer[0]), (0.9, strip_bearing(8, 10.0)))
        self.m.observe_view(5.0, one_hot(8, 0.5), HFOV, 3 * S)
        self.assertEqual((self.node.view[0], self.node.prefer[0]), (0.9, strip_bearing(8, 10.0)))

    def test_untouched_sector_stays_none_and_returns_changed_sectors(self):
        changed = self.m.observe_view(0.0, [0.7] * N, HFOV, S)
        self.assertEqual(changed, [0, 1, 7])                            # 한 장은 정면 3칸만 덮는다
        self.assertEqual([k for k in range(8) if self.node.view[k] is None], [2, 3, 4, 5, 6])
        self.assertEqual(self.m.observe_view(0.0, [0.7] * N, HFOV, 2 * S), [])   # 같은 값은 바뀐 것이 아니다

    def test_scanned_front_sectors_only_then_four_views_cover_all(self):
        self.m.observe_view(0.0, [0.5] * N, HFOV, S)
        self.assertEqual(self.node.scanned, [True, True, False, False, False, False, False, True])
        for yaw in (90.0, 180.0, 270.0):
            self.m.observe_view(yaw, [0.5] * N, HFOV, S)
        self.assertEqual(self.node.scanned, [True] * 8)
        self.assertIsNone(self.m.needs_scan(S))

    def test_a_sector_barely_touched_at_the_edge_is_not_scanned(self):
        # hfov 107.5의 오른쪽 끝은 +53.75도. 1번 칸(22.5~67.5)은 31.25도 덮여 참이고, hfov 80이면 17.5도라 거짓이다
        self.m.observe_view(0.0, [0.5] * N, 80.0, S)
        self.assertEqual(self.node.scanned, [True, False, False, False, False, False, False, False])

    def test_door_bearing_marks_the_door_sector(self):
        self.m.observe_view(90.0, [0.5] * N, HFOV, S, door_bearing=-40.0)       # 절대 50도 → 1번 칸
        self.assertEqual(self.node.door, [False, True] + [False] * 6)

    def test_door_alone_counts_as_changed(self):
        self.m.observe_view(0.0, [0.5] * N, HFOV, S)
        self.assertEqual(self.m.observe_view(0.0, [0.5] * N, HFOV, 2 * S, door_bearing=90.0), [2])
        self.assertTrue(self.node.door[2])

    def test_next_update_reports_dir_once(self):
        self.m.observe_view(0.0, [0.5] * N, HFOV, S)
        out = self.m.update(P(), False, 2 * S)
        self.assertEqual([(c, n.id) for c, n in out], [('dir', 0)])
        self.m.observe_view(0.0, [0.5] * N, HFOV, 3 * S)                        # 바뀐 것이 없다
        self.assertEqual(self.m.update(P(), False, 4 * S), [])

    def test_dirs_text_is_not_touched(self):
        self.m.observe_view(0.0, [0.9] * N, HFOV, S)
        self.assertEqual(self.node.dirs_text(), UNKNOWN * SECTORS)
        self.assertEqual(self.m.stats()['unknown'], 8)


class NeedsScanTest(unittest.TestCase):
    def test_none_without_node(self):
        self.assertIsNone(SpatialMap().needs_scan(0))

    def test_before_any_observation_returns_a_bearing_deterministically(self):
        m = SpatialMap()
        m.update(P(), False, 0)
        first = m.needs_scan(S)
        self.assertIsNotNone(first)
        self.assertEqual(first, m.needs_scan(2 * S))
        self.assertEqual(m.needs_scan(S, yaw_deg=100.0), m.needs_scan(S, yaw_deg=100.0))
        self.assertEqual(m.needs_scan(S, yaw_deg=100.0), 90.0)                  # 가장 적게 도는 칸의 중심

    def test_points_at_an_unscanned_sector_far_from_the_scanned_ones(self):
        m = SpatialMap()
        m.update(P(), False, 0)
        m.observe_view(0.0, [0.5] * N, HFOV, S)                                 # 7, 0, 1을 봤다
        self.assertEqual(m.needs_scan(S), 180.0)                                # 본 칸에서 가장 먼 4번 칸
        self.assertEqual(m.needs_scan(S, yaw_deg=0.0), 90.0)                    # 도는 양이 같으면 번호가 작은 2번 칸

    def test_sweeping_by_needs_scan_finishes_in_four_views(self):
        m = SpatialMap()
        m.update(P(), False, 0)
        yaw, views = 0.0, 0
        while True:
            want = m.needs_scan(S, yaw_deg=yaw)
            if want is None:
                break
            yaw = want
            m.observe_view(yaw, [0.5] * N, HFOV, S)
            views += 1
            self.assertLessEqual(views, 8)
        self.assertEqual(views, 4)


class ChooseViewTest(unittest.TestCase):
    def setUp(self):
        self.m = SpatialMap()
        self.m.update(P(), False, 0)
        self.node = self.m.current

    def test_door_sector_before_open_looking_sector(self):
        self.node.view[0] = 0.9
        self.node.view[3] = 0.6
        self.node.door[3] = True
        t = self.m.choose(P(yaw=0), S)
        self.assertEqual((t.mode, t.dir, t.why), ('here', 3, 'door'))

    def test_door_sector_is_chosen_even_if_view_is_low(self):
        self.node.view[5] = 0.1
        self.node.door[5] = True
        self.assertEqual(self.m.choose(P(), S).dir, 5)

    def test_open_sectors_by_view_descending(self):
        self.node.view[1], self.node.view[5], self.node.view[6] = 0.6, 0.9, 0.7
        t = self.m.choose(P(yaw=0), S)
        self.assertEqual((t.dir, t.why), (5, 'open'))
        self.m.set_dir(0, 5, OPEN)
        self.assertEqual(self.m.choose(P(yaw=0), S).dir, 6)
        self.m.set_dir(0, 6, BLOCKED)
        self.assertEqual(self.m.choose(P(yaw=0), S).dir, 1)

    def test_equal_view_prefers_less_turn_then_lower_number(self):
        self.node.view[2] = self.node.view[6] = 0.8
        self.assertEqual(self.m.choose(P(yaw=270), S).dir, 6)
        self.assertEqual(self.m.choose(P(yaw=0), S).dir, 2)

    def test_view_below_open_min_is_never_chosen(self):
        self.node.view[:] = [0.4] * 8
        self.assertIsNone(self.m.choose(P(), S))                                # 다른 노드도 없다
        self.node.view[3] = None                                                # 모르는 칸 하나만 남으면 그것(why unknown)
        t = self.m.choose(P(), S)
        self.assertEqual((t.dir, t.why), (3, 'unknown'))

    def test_open_min_is_a_constructor_argument(self):
        m = SpatialMap(open_min=0.3)
        m.update(P(), False, 0)
        m.current.view[:] = [0.4] * 8
        t = m.choose(P(), S)
        self.assertEqual((t.dir, t.why), (0, 'open'))

    def test_walked_sectors_are_not_chosen(self):
        self.node.view[0] = 0.9
        self.node.view[1] = 0.8
        self.node.door[2] = True
        for k, state in ((2, BLOCKED), (0, OPEN)):
            self.assertTrue(self.m.set_dir(0, k, state))
        t = self.m.choose(P(yaw=0), S)
        self.assertEqual((t.dir, t.why), (1, 'open'))
        self.m.set_dir(0, 1, OPEN)
        t = self.m.choose(P(yaw=0), S)
        self.assertEqual(t.why, 'unknown')
        self.assertNotIn(t.dir, (0, 1, 2))

    def test_unknown_view_sectors_come_after_open_ones_and_use_old_order(self):
        self.node.view[4] = 0.6
        self.assertEqual(self.m.choose(P(yaw=0), S).dir, 4)
        self.assertEqual(self.m.choose(P(yaw=0), S).why, 'open')

    def test_plain_choose_has_why_unknown(self):
        t = self.m.choose(P(), S)
        self.assertEqual((t.dir, t.why), (0, 'unknown'))

    def test_heading_is_prefer_when_known(self):
        self.node.view[5] = 0.9
        self.assertEqual(self.m.choose(P(), S).heading, 225.0)
        self.node.prefer[5] = 233.5
        self.assertEqual(self.m.choose(P(), S).heading, 233.5)

    def test_choose_after_real_observation(self):
        strips = [0.2] * N
        strips[8] = 0.9
        self.m.observe_view(0.0, strips, HFOV, S)
        t = self.m.choose(P(), S)
        self.assertEqual((t.dir, t.why, t.heading), (0, 'open', strip_bearing(8, 0.0)))

    def test_choose_does_not_change_the_map(self):
        self.node.view[3] = 0.9
        self.node.door[2] = True
        before = (list(self.node.view), list(self.node.door), self.node.dirs_text())
        self.m.choose(P(), S)
        self.assertEqual(before, (self.node.view, self.node.door, self.node.dirs_text()))


class ChooseViewPathTest(unittest.TestCase):
    def build(self):
        """A(0,0) - B(0,2.5). 지금 A, A의 칸은 모두 막힘, B는 4번 칸만 열림."""
        m = SpatialMap()
        for i, (x, z) in enumerate([(0, 0), (0, 2.5), (0, 0)]):
            m.update(P(x, z), False, (i + 1) * S)
        self.assertEqual(m.current.id, 0)
        m.node(0).dirs[:] = [BLOCKED] * SECTORS
        return m

    def test_path_to_node_with_open_looking_sector(self):
        m = self.build()
        m.node(1).view[2] = 0.8
        t = m.choose(P(), 4 * S)
        self.assertEqual((t.mode, t.node, t.goal, t.why), ('path', 1, 1, 'path'))

    def test_path_to_node_with_door(self):
        m = self.build()
        m.node(1).door[6] = True
        self.assertEqual(m.choose(P(), 4 * S).why, 'path')

    def test_path_beats_unknown_sectors_of_the_current_node(self):
        m = self.build()
        m.node(0).dirs[3] = UNKNOWN                 # 지금 노드에 화면 정보 없는 모르는 칸
        self.assertEqual(m.choose(P(), 4 * S).why, 'unknown')
        m.node(1).view[2] = 0.8
        t = m.choose(P(), 4 * S)
        self.assertEqual((t.mode, t.goal), ('path', 1))

    def test_node_whose_sectors_are_all_too_closed_is_not_a_goal(self):
        m = self.build()
        m.node(1).view[:] = [0.2] * SECTORS
        m.node(1).scanned[:] = [True] * SECTORS
        self.assertIsNone(m.choose(P(), 4 * S))

    def test_observed_node_with_unscanned_sectors_is_a_goal(self):
        m = self.build()
        m.node(1).scanned[0] = True                 # 화면으로 본 적은 있고 안 본 칸이 남았다
        t = m.choose(P(), 4 * S)
        self.assertEqual((t.mode, t.goal, t.why), ('path', 1, 'path'))


class SkipScanTest(unittest.TestCase):
    def build(self):
        """A(0,0) - B(0,2.5). B는 부분만 봤고(0번 칸) 모든 칸이 너무 닫혀 보인다. 지금 B, A의 칸은 모두 막힘."""
        m = SpatialMap()
        m.update(P(0, 0), False, S)
        m.update(P(0, 2.5), False, 2 * S)
        self.assertEqual(m.current.id, 1)
        m.node(0).dirs[:] = [BLOCKED] * SECTORS
        m.node(1).view[:] = [0.2] * SECTORS
        m.node(1).scanned[0] = True
        return m

    def go(self, m, z, t):
        m.update(P(0, z), False, t * S)
        return m

    def test_no_node_or_nothing_to_skip_returns_false(self):
        self.assertFalse(SpatialMap().skip_scan())
        m = SpatialMap()
        m.update(P(), False, 0)
        m.current.scanned[:] = [True] * SECTORS
        self.assertFalse(m.skip_scan())

    def test_marks_every_sector_scanned_and_nothing_else(self):
        m = self.build()
        node = m.node(1)
        node.door[3] = True
        before = (list(node.view), list(node.prefer), list(node.door), list(node.door_at), node.dirs_text())
        self.assertTrue(m.skip_scan())
        self.assertEqual(node.scanned, [True] * SECTORS)
        self.assertEqual(before, (node.view, node.prefer, node.door, node.door_at, node.dirs_text()))
        self.assertFalse(m.skip_scan())                                         # 두 번째는 바뀐 것이 없다

    def test_needs_scan_is_none_afterwards(self):
        m = self.build()
        self.assertIsNotNone(m.needs_scan(3 * S))
        m.skip_scan()
        self.assertIsNone(m.needs_scan(3 * S))

    def test_a_skipped_node_is_not_a_path_goal_for_unscanned_sectors(self):
        m = self.build()
        self.go(m, 0.0, 3)
        t = m.choose(P(0, 0), 4 * S)                                            # 안 본 칸이 남은 B가 목표다
        self.assertEqual((t.mode, t.goal, t.why), ('path', 1, 'path'))
        self.go(m, 2.5, 5)
        self.assertTrue(m.skip_scan())
        self.go(m, 0.0, 6)
        self.assertIsNone(m.choose(P(0, 0), 7 * S))                             # 더는 B로 왕복하지 않는다

    def test_a_skipped_node_with_an_open_looking_sector_is_still_a_goal(self):
        m = self.build()
        m.skip_scan()
        m.node(1).view[2] = 0.8
        self.go(m, 0.0, 3)
        t = m.choose(P(0, 0), 4 * S)
        self.assertEqual((t.mode, t.goal), ('path', 1))


class NoObservationUnchangedTest(unittest.TestCase):
    def run_script(self, m):
        out = []
        m.update(P(), False, 0)
        out.append(m.choose(P(yaw=0), S))
        m.update(P(yaw=0), True, S)             # 0번 막힘
        out.append(m.choose(P(yaw=0), 2 * S))
        m.update(P(0.0, 2.5, yaw=90), False, 3 * S)
        out.append(m.choose(P(0.0, 2.5, yaw=90), 4 * S))
        for t in range(5, 25):
            c = m.choose(P(0.0, 2.5, yaw=45.0 * t), t * S)
            out.append(c)
            if c is not None and c.mode == 'here':
                m.set_dir(c.node, c.dir, 'x')
        out.append(m.stats())
        return out

    def test_open_min_does_not_matter_without_observations(self):
        base = self.run_script(SpatialMap())
        self.assertEqual(base, self.run_script(SpatialMap(open_min=0.9)))
        self.assertEqual(base, self.run_script(SpatialMap(open_min=0.0)))
        self.assertTrue(any(isinstance(t, Target) and t.mode == 'here' for t in base))
        self.assertTrue(all(t.why in ('unknown', 'path') for t in base if isinstance(t, Target)))

    def test_seen_far_m_does_not_matter_without_observations(self):
        base = self.run_script(SpatialMap())
        self.assertEqual(base, self.run_script(SpatialMap(seen_far_m=1.0)))
        self.assertEqual(base, self.run_script(SpatialMap(seen_far_m=100.0)))


class DoorHeadingTest(unittest.TestCase):
    """문이 보인 칸으로 갈 때는 가장 트여 보인 방위가 아니라 문의 방위로 향한다(닫힌 문은 트여 보이지 않는다)."""

    def test_door_target_heads_to_the_door_bearing(self):
        m = SpatialMap(radius_m=5.0)
        m.update(Pose(0, 0.0, 0.0, 0.0), False, 0)
        strips = [0.9] * 4 + [0.1] * 12          # 왼쪽이 트여 보이고 정면과 오른쪽은 가깝다
        m.observe_view(0.0, strips, 107.5, 0, door_bearing=12.0)
        t = m.choose(Pose(0, 0.0, 0.0, 0.0), 0)
        self.assertEqual((t.mode, t.why, t.dir), ('here', 'door', 0))
        self.assertAlmostEqual(t.heading, 12.0)

    def test_the_latest_sighting_wins(self):
        m = SpatialMap(radius_m=5.0)
        m.update(Pose(0, 0.0, 0.0, 0.0), False, 0)
        m.observe_view(0.0, [0.1] * 16, 107.5, 0, door_bearing=12.0)
        m.observe_view(0.0, [0.1] * 16, 107.5, 1, door_bearing=-8.0)
        self.assertAlmostEqual(m.choose(Pose(0, 0.0, 0.0, 0.0), 1).heading, 352.0)


class SeenAlongTest(unittest.TestCase):
    """열려 보이는 칸이라도 그쪽으로 이미 가 봤으면(heading 방향 ±22.5도, 거리 (반경, seen_far_m]에 믿는 노드) 고르지 않는다."""

    def room(self, far=8.0, cells=(4,), **kw):
        """A(0,0)에서 +z로 far만큼 가 만든 노드 B가 지금 노드. A의 칸은 모두 막혔고 B는 cells만 모름이다(4번 칸이 A 쪽)."""
        m = SpatialMap(**kw)
        m.update(P(0, 0), False, S)
        m.update(P(0, far), False, 2 * S)
        b = m.current
        self.assertEqual(b.id, 1)
        m.node(0).dirs[:] = [BLOCKED] * SECTORS
        b.dirs[:] = [UNKNOWN if k in cells else BLOCKED for k in range(SECTORS)]
        return m, b

    def test_does_not_walk_back_to_the_node_it_came_from(self):
        m, b = self.room(cells=(4, 2))
        b.view[4], b.view[2] = 0.9, 0.7              # 되돌아가는 쪽이 더 트여 보여도
        t = m.choose(P(0, 8.0), 3 * S)
        self.assertEqual((t.mode, t.dir, t.why), ('here', 2, 'open'))
        lone = SpatialMap()                         # 그쪽에 노드가 없으면 4번 칸이 먼저다
        lone.update(P(0, 8.0), False, S)
        lone.current.view[4], lone.current.view[2] = 0.9, 0.7
        self.assertEqual(lone.choose(P(0, 8.0), 2 * S).dir, 4)

    def test_node_off_the_heading_by_more_than_22_5_degrees_is_not_seen(self):
        m, b = self.room()
        b.view[4], b.prefer[4] = 0.9, 150.0           # A는 180도 방향, 30도 벗어났다
        t = m.choose(P(0, 8.0), 3 * S)
        self.assertEqual((t.dir, t.why, t.heading), (4, 'open', 150.0))
        b.prefer[4] = 160.0                          # 20도 벗어난 것은 가 본 쪽이다(열린 칸이 이것뿐이라 revisit)
        t = m.choose(P(0, 8.0), 3 * S)
        self.assertEqual((t.dir, t.why, t.heading), (4, 'revisit', 160.0))

    def test_node_beyond_seen_far_m_is_not_seen(self):
        m, b = self.room(far=16.0)
        b.view[4] = 0.9
        t = m.choose(P(0, 16.0), 3 * S)
        self.assertEqual((t.dir, t.why), (4, 'open'))
        m2, b2 = self.room(far=16.0, seen_far_m=20.0)
        b2.view[4] = 0.9
        self.assertEqual(m2.choose(P(0, 16.0), 3 * S).why, 'revisit')

    def test_node_just_outside_the_radius_counts_as_seen(self):
        m, b = self.room(far=2.5)
        b.view[4] = 0.9
        self.assertEqual(m.choose(P(0, 2.5), 3 * S).why, 'revisit')

    def test_prefer_decides_not_the_sector_center(self):
        m, b = self.room(cells=(3,))
        b.view[3], b.prefer[3] = 0.9, 170.0          # 3번 칸(중심 135도)이지만 실제 향할 곳은 A 쪽
        t = m.choose(P(0, 8.0), 3 * S)
        self.assertEqual((t.dir, t.why, t.heading), (3, 'revisit', 170.0))
        b.prefer[3] = None                           # 칸 중심(135도)으로는 A(180도)가 45도 벗어났다
        t = m.choose(P(0, 8.0), 3 * S)
        self.assertEqual((t.dir, t.why, t.heading), (3, 'open', 135.0))

    def test_path_to_another_node_with_an_unvisited_open_sector(self):
        m = SpatialMap()
        for i, z in enumerate([0, 8, 0]):             # A, B, 다시 A
            m.update(P(0, z), False, (i + 1) * S)
        a, b = m.node(0), m.node(1)
        self.assertEqual(m.current.id, 0)
        a.dirs[:] = [BLOCKED] * SECTORS
        a.dirs[0], a.view[0] = UNKNOWN, 0.9           # 열려 보이지만 B 쪽(이미 가 봤다)
        b.dirs[:] = [BLOCKED] * SECTORS
        b.dirs[2], b.view[2] = UNKNOWN, 0.7           # B의 동쪽은 안 가 봤다
        t = m.choose(P(0, 0), 4 * S)
        self.assertEqual((t.mode, t.node, t.goal, t.why), ('path', 1, 1, 'path'))

    def three(self, east):
        """A(0,0)에서 B(0,8)와 C(east,0)를 만든 뒤 A로 돌아온다. 모든 칸이 막혔고 A의 0·2번 칸만 열려 보인다."""
        m = SpatialMap()
        for i, (x, z) in enumerate([(0, 0), (0, 8), (0, 0), (east, 0), (0, 0)]):
            m.update(P(x, z), False, (i + 1) * S)
        self.assertEqual((m.current.id, m.stats()['nodes']), (0, 3))
        for n in (m.node(0), m.node(1), m.node(2)):
            n.dirs[:] = [BLOCKED] * SECTORS
        a = m.node(0)
        a.dirs[0] = a.dirs[2] = UNKNOWN
        return m, a

    def test_revisit_picks_the_least_visited_side(self):
        m, a = self.three(east=11.0)
        a.view[0], a.view[2] = 0.9, 0.6               # B는 8 m, C는 11 m. 더 먼 쪽이 덜 가 본 쪽이다
        t = m.choose(P(0, 0), 6 * S)
        self.assertEqual((t.mode, t.dir, t.why, t.heading), ('here', 2, 'revisit', 90.0))

    def test_revisit_tie_goes_to_the_larger_view(self):
        m, a = self.three(east=8.0)
        a.view[0], a.view[2] = 0.7, 0.9
        t = m.choose(P(0, 0), 6 * S)
        self.assertEqual((t.dir, t.why), (2, 'revisit'))

    def test_no_revisit_without_an_open_looking_sector(self):
        m, a = self.three(east=11.0)
        a.view[0], a.view[2] = 0.3, 0.2
        self.assertIsNone(m.choose(P(0, 0), 6 * S))

    def test_revisit_comes_last(self):
        m, a = self.three(east=11.0)
        a.view[0], a.view[2] = 0.9, 0.6
        a.dirs[5] = UNKNOWN                          # 화면 정보 없는 모르는 칸이 있으면 그쪽이 먼저다
        t = m.choose(P(0, 0), 6 * S)
        self.assertEqual((t.dir, t.why), (5, 'unknown'))

    def test_door_sector_ignores_the_seen_along_rule(self):
        m, b = self.room()
        b.view[4], b.door[4] = 0.9, True
        t = m.choose(P(0, 8.0), 3 * S)
        self.assertEqual((t.dir, t.why, t.heading), (4, 'door', 180.0))


class ChooseTowardTest(unittest.TestCase):
    """지금 노드에서 목표 좌표 쪽으로 가장 가까운, 갈 수 있는 칸(지도 경로는 쓰지 않는다)."""

    EAST = (10.0, 0.0)             # 지금 노드(0,0)에서 방위 90도 = 2번 칸
    SOUTH = (0.0, -10.0)           # 방위 180도 = 4번 칸

    def setUp(self):
        self.m = SpatialMap()
        self.m.update(P(), False, 0)
        self.node = self.m.current

    def toward(self, goal, yaw=0.0, avoid=frozenset()):
        return self.m.choose_toward(P(yaw=yaw), goal[0], goal[1], S, avoid)

    def test_picks_the_open_looking_sector_toward_the_goal(self):
        self.node.view[2], self.node.view[0] = 0.9, 0.9
        t = self.toward(self.EAST)
        self.assertEqual((t.mode, t.node, t.dir, t.goal, t.why), ('here', 0, 2, 0, 'goal'))
        self.assertEqual(t.heading, 90.0)

    def test_blocked_sector_falls_back_to_the_next_closest(self):
        self.node.view[:] = [0.9] * SECTORS
        self.node.dirs[2] = BLOCKED
        self.assertIn(self.toward(self.EAST).dir, (1, 3))
        self.node.dirs[1] = BLOCKED
        self.assertEqual(self.toward(self.EAST).dir, 3)
        self.node.dirs[3] = BLOCKED
        self.assertEqual(self.toward(self.EAST).dir, 0)                         # 0번과 4번은 90도 차로 같고 yaw 0에서 덜 도는 0번

    def test_walked_sector_is_a_candidate_unlike_choose(self):
        self.assertTrue(self.m.set_dir(0, 2, OPEN))
        self.assertNotEqual(self.m.choose(P(), S).dir, 2)                        # choose는 가 본 칸을 고르지 않는다
        t = self.toward(self.EAST)
        self.assertEqual((t.dir, t.why, t.heading), (2, 'goal', 90.0))

    def test_unknown_sector_is_not_chosen(self):
        self.node.view[2] = 0.4                                                  # open_min(0.5)에 못 미침
        self.node.view[6] = 0.9
        t = self.toward(self.EAST)
        self.assertEqual(t.dir, 6)
        self.node.view[6] = None
        self.assertIsNone(self.toward(self.EAST))                                # 모르는 칸(화면 정보 없음)도 아니다
        self.node.view[:] = [0.4] * SECTORS
        self.assertIsNone(self.toward(self.EAST))

    def test_open_min_is_the_constructor_value(self):
        m = SpatialMap(open_min=0.3)
        m.update(P(), False, 0)
        m.current.view[2] = 0.4
        self.assertEqual(m.choose_toward(P(), *self.EAST, S).dir, 2)

    def test_door_sector_is_a_candidate_with_low_view_and_heads_to_the_door(self):
        self.node.view[2], self.node.door[2], self.node.door_at[2] = 0.1, True, 100.0
        t = self.toward(self.EAST)
        self.assertEqual((t.dir, t.why, t.heading), (2, 'door', 100.0))
        self.node.door_at[2] = None                                              # 방위를 모르면 칸 중심
        self.assertEqual(self.toward(self.EAST).heading, 90.0)

    def test_door_heading_decides_the_angle_not_the_sector_center(self):
        self.node.door[1], self.node.door_at[1] = True, 80.0                     # 1번 칸(45도)이지만 문은 80도
        self.node.view[2], self.node.prefer[2] = 0.9, 110.0                      # 2번 칸은 110도로 트였다
        t = self.toward(self.EAST)
        self.assertEqual((t.dir, t.why, t.heading), (1, 'door', 80.0))

    def test_open_sector_heading_is_prefer_when_known(self):
        self.node.view[3], self.node.prefer[3] = 0.9, 150.0
        t = self.toward(self.SOUTH)
        self.assertEqual((t.dir, t.heading), (3, 150.0))

    def test_avoid_skips_that_node_and_sector_only(self):
        self.node.view[1], self.node.view[2], self.node.view[3] = 0.9, 0.9, 0.9
        self.assertEqual(self.toward(self.EAST, avoid=frozenset({(1, 2)})).dir, 2)   # 다른 노드의 것은 영향이 없다
        self.assertEqual(self.toward(self.EAST, avoid=frozenset({(0, 1)})).dir, 2)   # 같은 노드라도 다른 칸이면 영향이 없다
        self.assertEqual(self.toward(self.EAST, avoid=frozenset({(0, 2)})).dir, 1)
        self.assertIsNone(self.toward(self.EAST, avoid=frozenset({(0, 1), (0, 2), (0, 3)})))

    def test_equal_angle_prefers_less_turn_then_lower_number(self):
        self.node.view[3] = self.node.view[5] = 0.9                              # 목표 180도에서 둘 다 45도 차
        self.assertEqual(self.toward(self.SOUTH, yaw=90).dir, 3)
        self.assertEqual(self.toward(self.SOUTH, yaw=270).dir, 5)
        self.assertEqual(self.toward(self.SOUTH, yaw=180).dir, 3)

    def test_angle_difference_comes_before_the_turn(self):
        self.node.view[2] = self.node.view[6] = 0.9
        self.assertEqual(self.toward(self.EAST, yaw=270).dir, 2)                 # 지금 보는 방향이 6번 쪽이어도 목표에 가까운 칸

    def test_deeper_view_wins_over_a_closer_angle_toward_the_goal(self):
        self.node.view[2], self.node.view[1] = 0.5, 0.9
        self.assertEqual(self.toward(self.EAST).dir, 1)                          # 각 차는 2번이 작지만 1번이 더 깊이 보인다

    def test_equal_views_fall_back_to_the_closer_angle(self):
        self.node.view[2], self.node.view[1] = 0.9, 0.9
        self.assertEqual(self.toward(self.EAST).dir, 2)

    def test_a_door_toward_the_goal_wins_over_a_deeper_view(self):
        self.node.view[2], self.node.door[2] = 0.1, True
        self.node.view[1] = 0.9
        t = self.toward(self.EAST)
        self.assertEqual((t.dir, t.why), (2, 'door'))

    def test_a_sector_beyond_toward_deg_loses_to_any_sector_toward_the_goal(self):
        self.node.view[2] = 0.5                                                  # 목표 쪽(0도 차)
        self.node.view[5] = 1.0                                                  # 135도 차라 목표 쪽이 아니다
        self.node.view[6] = 1.0
        self.assertEqual(self.toward(self.EAST).dir, 2)

    def test_sectors_away_from_the_goal_keep_the_angle_order(self):
        self.node.view[7], self.node.view[0] = 0.5, 1.0                          # 목표 180도에서 135도, 180도 차
        self.assertEqual(self.toward(self.SOUTH).dir, 7)                         # 목표 쪽이 없으면 깊이가 아니라 각 차

    def test_a_walked_sector_without_a_view_ranks_after_viewed_sectors(self):
        self.assertTrue(self.m.set_dir(0, 2, OPEN))                              # view가 None인 걸어 본 칸
        self.node.view[1] = 0.5
        self.assertEqual(self.toward(self.EAST).dir, 1)
        self.node.view[1] = None
        self.assertEqual(self.toward(self.EAST).dir, 2)                          # 다른 후보가 없으면 그 칸이다

    def test_toward_deg_boundary(self):
        self.node.view[2], self.node.prefer[2] = 0.5, 200.0                      # 목표 90도에서 정확히 110도 차
        self.node.view[3], self.node.prefer[3] = 1.0, 201.0                      # 111도 차
        self.assertEqual(self.toward(self.EAST).dir, 2)                          # 110도는 목표 쪽이고 111도는 아니다
        self.node.prefer[2] = 201.0                                              # 둘 다 111도 차라 목표 쪽이 아니다
        self.assertEqual(self.toward(self.EAST).dir, 2)                          # 깊이(3번)가 아니라 각 차·번호 순서
    def test_no_candidate_or_no_node_gives_none(self):
        self.assertIsNone(self.toward(self.EAST))
        self.node.dirs[:] = [BLOCKED] * SECTORS
        self.node.view[:] = [0.9] * SECTORS
        self.assertIsNone(self.toward(self.EAST))
        self.assertIsNone(SpatialMap().choose_toward(P(), 1.0, 1.0, S))

    def test_does_not_change_the_map(self):
        self.node.view[3], self.node.door[2] = 0.9, True
        self.m.set_dir(0, 4, OPEN)
        self.m.update(P(), False, S)                                             # set_dir이 쌓은 알림을 비운다
        before = (self.m.stats(), self.node.dirs_text(), list(self.node.view), list(self.node.door),
                  list(self.node.scanned))
        self.toward(self.EAST)
        self.toward(self.SOUTH, avoid=frozenset({(0, 4)}))
        self.assertEqual(before, (self.m.stats(), self.node.dirs_text(), self.node.view, self.node.door,
                                  self.node.scanned))
        self.assertEqual(self.m.update(P(), False, 2 * S), [])                   # 알릴 변경도 없다

    def test_target_fields_are_all_filled(self):
        self.node.view[2] = 0.9
        t = self.toward(self.EAST)
        self.assertIsInstance(t, Target)
        self.assertEqual((t.mode, t.node, t.dir, t.heading, t.goal, t.why), ('here', 0, 2, 90.0, 0, 'goal'))
        self.node.door[2] = True
        self.assertEqual(self.toward(self.EAST).why, 'door')


class RelocateTest(unittest.TestCase):
    """보정으로 추정 위치가 튄 것은 걸어서 간 것이 아니므로 간선과 열림 칸을 만들지 않는다."""

    def build(self):
        """A(0,0) - B(0,2.5) - C(5,2.5). 지금 C. 간선 2개, A는 0번 칸, B는 4·2번 칸, C는 6번 칸이 열림."""
        m = SpatialMap()
        for i, (x, z) in enumerate([(0, 0), (0, 2.5), (5, 2.5)]):
            m.update(P(x, z), False, i * S)
        self.assertEqual((m.current.id, m.stats()['nodes'], m.stats()['edges']), (2, 3, 2))
        return m, m.node(0), m.node(1), m.node(2)

    def test_empty_spot_makes_new_node_without_edge_or_open_dirs(self):
        m, a, b, c = self.build()
        before = (a.dirs_text(), b.dirs_text(), c.dirs_text())
        out = m.relocate(P(20.0, 20.0), 3 * S)
        d = m.current
        self.assertEqual(out, [('new', d)])
        self.assertEqual((d.id, d.x, d.z, d.visits), (3, 20.0, 20.0, 1))
        self.assertEqual(d.dirs_text(), UNKNOWN * SECTORS)
        self.assertEqual((a.dirs_text(), b.dirs_text(), c.dirs_text()), before)
        st = m.stats()
        self.assertEqual((st['nodes'], st['edges'], st['current']), (4, 2, 3))

    def test_near_trusted_node_is_entered_without_edge(self):
        m, a, b, c = self.build()
        before = (a.dirs_text(), b.dirs_text(), c.dirs_text())
        out = m.relocate(P(0.3, 0.2), 3 * S)
        self.assertEqual(out, [('enter', a)])
        self.assertIs(m.current, a)
        self.assertEqual((a.visits, a.anchor_ns), (2, 3 * S))
        self.assertEqual((a.dirs_text(), b.dirs_text(), c.dirs_text()), before)
        st = m.stats()
        self.assertEqual((st['nodes'], st['edges'], st['visits'], st['current']), (3, 2, 4, 0))

    def test_inside_radius_only_refreshes_anchor(self):
        m, a, b, c = self.build()
        before = (a.dirs_text(), b.dirs_text(), c.dirs_text())
        self.assertEqual(m.relocate(P(5.5, 2.0), 3 * S), [])
        self.assertIs(m.current, c)
        self.assertEqual((c.visits, c.anchor_ns), (1, 3 * S))
        self.assertEqual((a.dirs_text(), b.dirs_text(), c.dirs_text()), before)
        st = m.stats()
        self.assertEqual((st['nodes'], st['edges'], st['visits']), (3, 2, 3))

    def test_node_older_than_trust_is_not_entered(self):
        m, a, b, c = self.build()
        out = m.relocate(P(0.3, 0.2), 70 * S)            # A의 앵커는 0초라 70초 뒤에는 믿지 않는다
        d = m.current
        self.assertEqual(out, [('new', d)])
        self.assertNotIn(d.id, (0, 1, 2))
        self.assertEqual((a.visits, m.stats()['edges']), (1, 2))

    def test_without_any_node_does_nothing_and_next_update_makes_the_first_node(self):
        m = SpatialMap()
        self.assertEqual(m.relocate(P(1.0, 2.0), 0), [])
        self.assertEqual(m.stats(), {'nodes': 0, 'trusted': 0, 'edges': 0, 'visits': 0, 'unknown': 0, 'current': None})
        out = m.update(P(1.0, 2.0), False, S)
        node = m.current
        self.assertEqual(out, [('new', node)])
        self.assertEqual((node.id, node.x, node.z, node.visits), (0, 1.0, 2.0, 1))

    def test_update_at_the_same_pose_changes_nothing_then_walking_makes_edge_and_open_dirs(self):
        m, a, b, c = self.build()
        m.relocate(P(20.0, 20.0), 3 * S)
        d = m.current
        self.assertEqual(m.update(P(20.0, 20.0), False, 3 * S), [])
        self.assertIs(m.current, d)
        self.assertEqual(m.stats()['edges'], 2)
        self.assertEqual(d.dirs_text(), UNKNOWN * SECTORS)
        out = m.update(P(20.0, 23.0), False, 4 * S)       # 걸어서 반경을 넘었다
        e = m.current
        self.assertEqual(out, [('new', e), ('dir', d)])
        self.assertEqual((d.dirs[0], e.dirs[4]), (OPEN, OPEN))
        self.assertEqual(m.stats()['edges'], 3)

    def test_without_relocate_the_same_jump_makes_edge_and_open_dir(self):
        m, a, b, c = self.build()
        out = m.update(P(20.0, 20.0), False, 3 * S)
        d = m.current
        self.assertEqual(out, [('new', d), ('dir', c)])
        self.assertEqual(c.dirs[sector_of(bearing(c.x, c.z, d.x, d.z))], OPEN)
        self.assertEqual(m.stats()['edges'], 3)
        m2, a2, b2, c2 = self.build()
        m2.update(P(0.3, 0.2), False, 3 * S)             # 믿는 노드로 돌아와도 같다
        self.assertEqual(m2.stats()['edges'], 3)


if __name__ == '__main__':
    unittest.main()
