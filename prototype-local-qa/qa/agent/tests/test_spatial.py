"""공간 그래프 시험. 칸·방위 규약, 노드 만들기와 들어가기, 믿는 시간, 막힘 표시, 다음 목표 고르기."""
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


if __name__ == '__main__':
    unittest.main()
