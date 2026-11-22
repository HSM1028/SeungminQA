"""explore_unvisited 잎 시험. 가짜 지도(choose가 줄 목표는 시험이 정한다)·가짜 Actuator만 쓴다."""
import unittest
from types import SimpleNamespace

from agent.bt import default_registry, validate_tree
from agent.contracts import EVENT_DATA, MAX_MOVE, Pose, Status
from agent.runtime.leaves import ExploreUnvisited, register_runtime_leaves
from agent.tests.simgame import sim_card
from agent.world.gamecard import GameCard
from agent.world.spatial import Target

S, F, R = Status.SUCCESS, Status.FAILURE, Status.RUNNING
MS = 1_000_000


def make_card(units_per_degree=10, forward=True) -> GameCard:
    card = sim_card()
    card['controls']['look'] = {'units_per_degree': units_per_degree}
    if not forward:
        del card['controls']['forward']
    return GameCard.from_dict(card)


def here(heading, node=0) -> Target:
    return Target('here', node, 0, heading, node)


def path(next_node, heading=0.0, goal=9) -> Target:
    return Target('path', next_node, 0, heading, goal)


class FakeMap:
    def __init__(self, targets=(), current=0, nodes=None) -> None:
        self.current = SimpleNamespace(id=current)
        self.nodes = nodes if nodes is not None else {}
        self.targets = list(targets)
        self.choose_calls = []
        self.failed = []
        self.marked = []

    def set_dir(self, id, k, state):
        self.marked.append((id, k, state))
        return True

    def node(self, id):
        return self.nodes.get(id)

    def choose(self, pose, now_ns):
        self.choose_calls.append(now_ns)
        return self.targets.pop(0) if self.targets else None

    def fail_edge(self, a, b, now_ns):
        self.failed.append((a, b, now_ns))

    def move_to(self, id) -> None:
        self.current = SimpleNamespace(id=id)


class Rig:
    """가짜 ctx 하나를 들고 있다. step()이 틱 한 번을 돌리고 그 틱에 보낸 의도를 돌려준다."""

    def __init__(self, smap, leaf=None, card=None, yaw=0.0, blocked=False) -> None:
        self.map = smap
        self.leaf = leaf or ExploreUnvisited(ms=60_000)
        self.now_ms = 0
        self.sent = []
        self.events = []
        self.accept = True
        self.snap = {'pose': Pose(0, 0.0, 0.0, yaw), 'blocked': blocked}
        self.services = {'card': card or make_card(), 'map': smap}
        self.ctx = SimpleNamespace(now_ns=0, snap=self.snap, services=self.services, actuator=self,
                                   emit=lambda src, kind, data: self.events.append((src, kind, dict(data))))
        self.leaf.start(self.ctx)

    def send(self, intent) -> bool:
        self.sent.append(intent)
        return self.accept

    def set_yaw(self, yaw) -> None:
        self.snap['pose'] = Pose(0, self.snap['pose'].x, self.snap['pose'].z, yaw)

    def step(self, at_ms=None):
        if at_ms is not None:
            self.now_ms = at_ms
        self.ctx.now_ns = int(self.now_ms * MS)
        self.sent.clear()
        status = self.leaf.tick(self.ctx)
        return status, [(i.kind, i.key, i.dx) if i.kind == 'move' else (i.kind, i.key) for i in self.sent]

    def targets_emitted(self):
        return [d for _, kind, d in self.events if kind == 'explore_target']


class PreconditionTest(unittest.TestCase):
    def test_missing_map_pose_or_forward_fails_and_sends_nothing(self):
        rig = Rig(FakeMap([here(0)]))
        del rig.services['map']
        self.assertEqual(rig.step(), (F, []))
        rig = Rig(FakeMap([here(0)]))
        rig.snap['pose'] = None
        self.assertEqual(rig.step(), (F, []))
        rig = Rig(FakeMap([here(0)]), card=make_card(forward=False))
        self.assertEqual(rig.step(), (F, []))

    def test_releases_a_held_key_when_the_inputs_disappear(self):
        rig = Rig(FakeMap([here(0)]))
        self.assertEqual(rig.step(), (R, [('hold', 'w')]))
        rig.snap['pose'] = None
        self.assertEqual(rig.step(100), (F, [('release', 'w')]))

    def test_choose_none_fails(self):
        rig = Rig(FakeMap([]))
        self.assertEqual(rig.step(), (F, []))
        self.assertEqual(rig.targets_emitted(), [])

    def test_choose_none_releases_a_held_key(self):
        rig = Rig(FakeMap([here(0)]))
        rig.step()
        rig.map.move_to(1)
        self.assertEqual(rig.step(100), (F, [('release', 'w')]))


class SteeringTest(unittest.TestCase):
    def test_turns_first_then_walks(self):
        rig = Rig(FakeMap([here(90.0)]))
        self.assertEqual(rig.step(), (R, [('move', None, 900)]))
        rig.set_yaw(90.0)
        self.assertEqual(rig.step(100), (R, [('hold', 'w')]))

    def test_error_inside_tolerance_walks_without_turning(self):
        rig = Rig(FakeMap([here(20.0)]))
        self.assertEqual(rig.step(), (R, [('hold', 'w')]))
        self.assertEqual(rig.sent[0].ms, 500)
        self.assertEqual(rig.sent[0].tag, 'forward')

    def test_big_error_while_walking_releases_first_then_turns(self):
        rig = Rig(FakeMap([here(0.0)]))
        self.assertEqual(rig.step(), (R, [('hold', 'w')]))
        rig.set_yaw(-100.0)                                      # 오차 100도
        self.assertEqual(rig.step(100), (R, [('release', 'w')]))
        self.assertEqual(rig.step(200), (R, [('move', None, 1000)]))

    def test_medium_error_while_walking_turns_without_releasing(self):
        rig = Rig(FakeMap([here(0.0)]))
        rig.step()
        rig.set_yaw(-40.0)                                       # 오차 40도: 25 < 40 <= 45
        self.assertEqual(rig.step(100), (R, [('move', None, 400)]))

    def test_error_is_wrapped_to_plus_minus_180(self):
        rig = Rig(FakeMap([here(190.0)]))                        # 190 - 0 = 190 -> -170
        self.assertEqual(rig.step(), (R, [('move', None, -1700)]))

    def test_turn_is_clamped_to_max_move(self):
        rig = Rig(FakeMap([here(90.0)]), card=make_card(units_per_degree=30))
        self.assertEqual(rig.step(), (R, [('move', None, MAX_MOVE)]))
        rig = Rig(FakeMap([here(270.0)]), card=make_card(units_per_degree=30))
        self.assertEqual(rig.step(), (R, [('move', None, -MAX_MOVE)]))

    def test_path_mode_aims_at_the_next_node_every_tick(self):
        nodes = {5: SimpleNamespace(id=5, x=10.0, z=0.0)}        # +x = 오른쪽 = 90도
        rig = Rig(FakeMap([path(5, heading=0.0)], nodes=nodes))
        self.assertEqual(rig.step(), (R, [('move', None, 900)]))  # Target.heading(0)이 아니라 노드를 본다
        rig.set_yaw(90.0)
        self.assertEqual(rig.step(100), (R, [('hold', 'w')]))

    def test_path_mode_with_a_missing_node_fails_the_hop(self):
        rig = Rig(FakeMap([path(5), path(5)], nodes={}))
        self.assertEqual(rig.step(), (R, []))
        self.assertEqual(rig.map.failed, [(0, 5, 0)])
        self.assertEqual(rig.step(100), (F, []))

    def test_rejected_move_releases_and_fails(self):
        rig = Rig(FakeMap([here(0.0), here(40.0)]))
        rig.step()
        rig.map.move_to(1)                                       # 새 hop: 40도(걸으면서 돌 수 있는 크기)
        rig.accept = False
        self.assertEqual(rig.step(100), (F, [('move', None, 400), ('release', 'w')]))
        rig = Rig(FakeMap([here(90.0)]))
        rig.accept = False
        self.assertEqual(rig.step(), (F, [('move', None, 900)]))

    def test_rejected_hold_fails(self):
        rig = Rig(FakeMap([here(0.0)]))
        rig.accept = False
        self.assertEqual(rig.step(), (F, [('hold', 'w')]))


class HopTest(unittest.TestCase):
    def test_here_hop_completes_when_the_current_node_changes(self):
        rig = Rig(FakeMap([here(0.0), here(0.0, node=1)]))
        rig.step()
        self.assertEqual(len(rig.map.choose_calls), 1)
        rig.map.move_to(1)
        self.assertEqual(rig.step(100), (R, [('hold', 'w')]))     # 키를 떼지 않고 새로 골랐다
        self.assertEqual(len(rig.map.choose_calls), 2)
        self.assertEqual(len(rig.targets_emitted()), 2)

    def test_explore_target_event_matches_the_contract(self):
        rig = Rig(FakeMap([Target('here', 0, 3, 135.0, 0)]))
        rig.step()
        rig.step(100)
        rig.step(200)
        self.assertEqual(len(rig.events), 1)                      # 고를 때 한 번만
        src, kind, data = rig.events[0]
        self.assertEqual((src, kind), ('bt', 'explore_target'))
        self.assertEqual(set(data), set(EVENT_DATA['explore_target'].split(', ')))
        self.assertEqual(data, {'mode': 'here', 'node': 0, 'dir': 3, 'goal': 0})

    def test_path_hop_completes_at_the_target_node(self):
        nodes = {5: SimpleNamespace(id=5, x=0.0, z=10.0)}
        rig = Rig(FakeMap([path(5), here(0.0, node=5)], nodes=nodes))
        rig.step()
        rig.map.move_to(7)                                        # 다른 노드: 아직 아니다
        rig.step(100)
        self.assertEqual(len(rig.map.choose_calls), 1)
        rig.map.move_to(5)
        self.assertEqual(rig.step(200), (R, [('hold', 'w')]))
        self.assertEqual(len(rig.map.choose_calls), 2)
        self.assertEqual(rig.map.failed, [])


class FailureTest(unittest.TestCase):
    def test_blocked_rising_edge_fails_the_hop(self):
        rig = Rig(FakeMap([here(0.0), here(0.0), here(0.0)]))
        self.assertEqual(rig.step(), (R, [('hold', 'w')]))
        rig.snap['blocked'] = True
        self.assertEqual(rig.step(100), (R, [('release', 'w')]))
        self.assertEqual(rig.map.failed, [])                      # here 모드는 간선이 없다
        self.assertEqual(rig.step(200), (R, [('hold', 'w')]))     # 다음 틱에 새로 골랐다(이미 True: 세지 않는다)
        self.assertEqual(len(rig.map.choose_calls), 2)
        rig.snap['blocked'] = False
        rig.step(300)
        rig.snap['blocked'] = True
        self.assertEqual(rig.step(400), (F, [('release', 'w')]))  # 연속 2회

    def test_blocked_already_true_at_hop_start_is_not_a_failure(self):
        rig = Rig(FakeMap([here(0.0)]), blocked=True)
        for t in (0, 100, 200):
            self.assertEqual(rig.step(t), (R, [('hold', 'w')]))
        self.assertEqual(len(rig.map.choose_calls), 1)

    def test_path_failure_blocks_the_edge(self):
        nodes = {5: SimpleNamespace(id=5, x=0.0, z=10.0)}
        rig = Rig(FakeMap([path(5), path(5)], nodes=nodes))
        rig.step()
        rig.snap['blocked'] = True
        rig.step(300)
        self.assertEqual(rig.map.failed, [(0, 5, 300 * MS)])

    def test_completion_resets_the_failure_count(self):
        rig = Rig(FakeMap([here(0.0)] * 6))
        rig.step()
        rig.snap['blocked'] = True
        self.assertEqual(rig.step(100)[0], R)                     # 실패 1
        rig.snap['blocked'] = False
        rig.step(200)                                             # 새 hop
        rig.map.move_to(1)
        rig.step(300)                                             # 완료 -> 0, 새 hop
        rig.snap['blocked'] = True
        self.assertEqual(rig.step(400)[0], R)                     # 다시 1회째
        rig.snap['blocked'] = False
        rig.step(500)
        rig.snap['blocked'] = True
        self.assertEqual(rig.step(600)[0], F)

    def test_hop_timeout_counts_as_a_failure(self):
        rig = Rig(FakeMap([here(0.0), here(0.0)]))
        self.assertEqual(rig.step(0), (R, [('hold', 'w')]))
        self.assertEqual(rig.step(4900), (R, [('hold', 'w')]))
        self.assertEqual(rig.step(5000), (R, [('release', 'w')]))
        self.assertEqual(rig.step(5100), (R, [('hold', 'w')]))
        self.assertEqual(rig.step(10_100), (F, [('release', 'w')]))

    def test_hop_timeout_on_a_path_blocks_the_edge(self):
        nodes = {5: SimpleNamespace(id=5, x=0.0, z=10.0)}
        rig = Rig(FakeMap([path(5)], nodes=nodes))
        rig.step(1000)
        rig.step(6000)
        self.assertEqual(rig.map.failed, [(0, 5, 6000 * MS)])


class DirResultTest(unittest.TestCase):
    """시도한 칸의 결과를 지도에 적는다. 적지 않으면 같은 칸을 계속 다시 고른다."""

    def test_completed_here_hop_marks_the_chosen_dir_open(self):
        m = FakeMap([here(90), here(0, node=1)])
        rig = Rig(m, yaw=90)
        rig.step(0)
        rig.step(200)
        m.move_to(1)
        rig.step(400)
        self.assertEqual(m.marked, [(0, 0, 'o')])          # (출발 노드, 고른 칸, 결과). 시험용 목표의 칸은 0

    def test_leaving_the_node_before_walking_does_not_mark_the_dir_open(self):
        # 위치는 프레임이 올 때 한두 틱 늦게 더해진다. 방향을 새로 고른 직후에 앞 구간의 이동으로
        # 노드를 벗어나면, 고른 칸으로는 걷지 않았으므로 열림으로 적지 않는다
        m = FakeMap([here(90), here(0, node=1)])
        rig = Rig(m, yaw=90)
        rig.step(0)
        m.move_to(1)
        rig.step(100)
        self.assertEqual(m.marked, [])
        m2 = FakeMap([here(90), here(0, node=1)])
        rig2 = Rig(m2, yaw=0)                               # 아직 도는 중: 전진 키를 누른 적이 없다
        rig2.step(0)
        m2.move_to(1)
        rig2.step(500)
        self.assertEqual(m2.marked, [])

    def test_failed_here_hop_marks_the_chosen_dir_blocked(self):
        m = FakeMap([here(90), here(180)])
        rig = Rig(m, yaw=90)
        rig.step(0)
        rig.snap['blocked'] = True
        rig.step(100)
        self.assertEqual(m.marked, [(0, 0, 'x')])

    def test_timed_out_here_hop_marks_the_chosen_dir_blocked(self):
        m = FakeMap([here(0), here(180)])
        rig = Rig(m, leaf=ExploreUnvisited(ms=60_000, hop_ms=1000))
        rig.step(0)
        rig.step(1000)
        self.assertEqual(m.marked, [(0, 0, 'x')])

    def test_path_hops_do_not_mark_dirs(self):
        m = FakeMap([path(1), path(2)], nodes={1: SimpleNamespace(x=0.0, z=5.0), 2: SimpleNamespace(x=0.0, z=10.0)})
        rig = Rig(m)
        rig.step(0)
        m.move_to(1)
        rig.step(100)
        rig.snap['blocked'] = True
        rig.step(200)
        self.assertEqual(m.marked, [])


class LifecycleTest(unittest.TestCase):
    def test_success_after_ms_releases_first(self):
        rig = Rig(FakeMap([here(0.0)]), leaf=ExploreUnvisited(ms=1000, hop_ms=5000))
        self.assertEqual(rig.step(0), (R, [('hold', 'w')]))
        self.assertEqual(rig.step(999), (R, [('hold', 'w')]))
        self.assertEqual(rig.step(1000), (S, [('release', 'w')]))

    def test_halt_releases_and_start_begins_again(self):
        rig = Rig(FakeMap([here(0.0), here(0.0), here(0.0)]), leaf=ExploreUnvisited(ms=1000, hop_ms=5000))
        rig.step(0)
        rig.leaf.halt(rig.ctx)
        self.assertEqual([(i.kind, i.key) for i in rig.sent], [('hold', 'w'), ('release', 'w')])
        rig.sent.clear()
        rig.leaf.halt(rig.ctx)                                    # 누르지 않은 상태: 아무것도 안 보낸다
        self.assertEqual(rig.sent, [])
        rig.now_ms = 5000                                         # 처음 시작한 지 1초가 한참 지났다
        rig.ctx.now_ns = rig.now_ms * MS
        rig.leaf.start(rig.ctx)
        self.assertEqual(rig.step(5000), (R, [('hold', 'w')]))    # 시작 시각을 새로 잡았다
        self.assertEqual(len(rig.map.choose_calls), 2)            # hop을 새로 골랐다

    def test_start_clears_the_failure_count(self):
        rig = Rig(FakeMap([here(0.0), here(0.0), here(0.0)]))
        rig.step()
        rig.snap['blocked'] = True
        self.assertEqual(rig.step(100)[0], R)                     # 실패 1
        rig.leaf.halt(rig.ctx)
        rig.leaf.start(rig.ctx)
        rig.snap['blocked'] = False
        rig.step(200)
        rig.snap['blocked'] = True
        self.assertEqual(rig.step(300)[0], R)                     # 다시 1회째: FAILURE가 아니다

    def test_halt_without_pressing_sends_nothing(self):
        rig = Rig(FakeMap([here(90.0)]))
        rig.step()                                                # 돌기만 했다
        rig.sent.clear()
        rig.leaf.halt(rig.ctx)
        self.assertEqual(rig.sent, [])


class RegistryTest(unittest.TestCase):
    def setUp(self):
        self.registry = default_registry()
        register_runtime_leaves(self.registry)
        self.leaf = {'type': 'Action', 'action': 'explore_unvisited', 'args': {}}

    def test_registered_as_a_persistent_action(self):
        spec = self.registry.get_action('explore_unvisited')
        self.assertIsNotNone(spec)
        self.assertFalse(spec.instant)
        self.assertIs(spec.impl, ExploreUnvisited)

    def test_loader_requires_a_timeout_ancestor(self):
        self.assertNotEqual(validate_tree(self.leaf, self.registry), [])
        wrapped = {'type': 'Timeout', 'ms': 20000, 'child': self.leaf}
        self.assertEqual(validate_tree(wrapped, self.registry), [])


if __name__ == '__main__':
    unittest.main()
