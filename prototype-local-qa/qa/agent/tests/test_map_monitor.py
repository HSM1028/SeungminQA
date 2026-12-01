"""TrackingActuator의 의도 훅과 MapMonitor 시험. 실제 Odometry와 SpatialMap을 쓴다."""
import json
import unittest

from agent.contracts import EVENT_DATA, EVENT_KINDS, Belief, Intent, Observation
from agent.runtime.monitors import MapMonitor, TrackingActuator
from agent.world.odometry import Odometry
from agent.world.spatial import SpatialMap

MS = 1_000_000
KEYS = {'w': (0, 1), 's': (0, -1), 'a': (-1, 0), 'd': (1, 0)}


class Clock:
    def __init__(self) -> None:
        self.t = 0

    def __call__(self) -> int:
        return self.t

    def advance(self, ms: float) -> None:
        self.t += int(ms * MS)


class Inner:
    """보낸 것을 모으는 가짜 actuator. accept가 False면 거절한다."""

    def __init__(self) -> None:
        self.sent = []
        self.accept = True
        self.released = 0

    def send(self, intent) -> bool:
        if not self.accept:
            return False
        self.sent.append(intent)
        return True

    def release_all(self) -> None:
        self.released += 1

    def stopped(self) -> bool:
        return False


def belief(state_class='gameplay'):
    return Belief(state='s', state_class=state_class, since_ns=0, version=1, confidence=1.0)


class HookTest(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.inner = Inner()
        self.events = []
        self.calls = []
        self.act = TrackingActuator(self.inner, lambda *e: self.events.append(e), self.clock,
                                    on_intent=lambda t, d: self.calls.append((t, d)))

    def intents(self):
        return [e for e in self.events if e[1] == 'intent']

    def test_hook_runs_for_every_accepted_intent_even_a_deadline_extension(self):
        self.assertTrue(self.act.send(Intent('hold', key='w', ms=1000)))
        self.clock.advance(100)
        self.assertTrue(self.act.send(Intent('hold', key='w', ms=1000)))
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(len(self.intents()), 1)                 # 기한만 늘린 hold는 다시 적지 않는다
        self.assertEqual([t for t, _ in self.calls], [0, 100 * MS])

    def test_refused_intent_does_not_call_the_hook(self):
        self.inner.accept = False
        self.assertFalse(self.act.send(Intent('hold', key='w', ms=1000)))
        self.assertEqual(self.calls, [])
        self.assertEqual(self.act.refused, 1)

    def test_hook_data_has_the_same_keys_as_the_intent_event(self):
        self.act.send(Intent('move', dx=900))
        data = self.calls[0][1]
        self.assertEqual(data, self.intents()[0][2])
        self.assertEqual(set(data), {'kind', 'key', 'ms', 'dx', 'dy', 'x', 'y', 'tag'})
        self.assertEqual(data['dx'], 900)

    def test_release_all_calls_the_hook(self):
        self.clock.advance(250)
        self.act.release_all()
        self.assertEqual(self.calls, [(250 * MS, {'kind': 'release_all'})])
        self.assertEqual(self.inner.released, 1)

    def test_a_raising_hook_is_swallowed_and_counted(self):
        def boom(t, d):
            raise RuntimeError('x')
        self.act.on_intent = boom
        self.assertTrue(self.act.send(Intent('tap', key='w', ms=80)))
        self.assertEqual(len(self.intents()), 1)
        self.assertEqual(self.act.hook_errors, 1)
        self.act.release_all()                                   # 여기서도 던지지 않는다
        self.assertEqual(self.act.hook_errors, 2)

    def test_no_hook_behaves_as_before_and_one_can_be_attached_later(self):
        act = TrackingActuator(self.inner, lambda *e: self.events.append(e), self.clock)
        self.assertIsNone(act.on_intent)
        self.assertEqual(act.hook_errors, 0)
        self.assertTrue(act.send(Intent('hold', key='w', ms=1000)))
        act.release_all()
        self.assertEqual([e[-1]['kind'] for e in self.intents()], ['hold', 'release_all'])   # 재생이 뗀 것을 알게 타임라인에도 남긴다
        act.release_all()
        self.assertEqual(len(self.intents()), 2)                    # 누른 것이 없으면 다시 적지 않는다
        got = []
        act.on_intent = lambda t, d: got.append(d['kind'])
        act.send(Intent('tap', key='a', ms=80))
        self.assertEqual(got, ['tap'])


class Rig:
    """실제 Odometry/SpatialMap + 가짜 actuator. 0.1초마다 새 프레임을 넣는다."""

    def __init__(self, **kw) -> None:
        self.clock = Clock()
        self.events = []
        emit = lambda *e: self.events.append(e)          # noqa: E731
        self.odo = Odometry(KEYS, walk_mps=4, units_per_degree=10)
        self.space = SpatialMap()
        self.act = TrackingActuator(Inner(), emit, self.clock, on_intent=self.odo.on_intent)
        self.mon = MapMonitor(self.odo, self.space, emit, **kw)
        self.frame = 0

    def tick(self, motion=0.05, state_class='gameplay', blocked=False, new_frame=True, step_ms=100):
        self.clock.advance(step_ms)
        if new_frame:
            self.frame += 1
        now = self.clock.t
        snap = {'belief': belief(state_class),
                'obs': Observation(now, self.frame, 's', 1.0, {'motion': motion})}
        return self.mon.update(snap, blocked, now)

    def of(self, kind):
        return [e[2] for e in self.events if e[1] == kind]


class MapMonitorTest(unittest.TestCase):
    def test_walking_forward_moves_the_pose_and_grows_the_map(self):
        rig = Rig()
        rig.act.send(Intent('hold', key='w', ms=5000))
        for _ in range(10):
            pose = rig.tick()
        self.assertTrue(3.6 <= pose.z <= 4.0 + 1e-6, pose.z)
        self.assertGreaterEqual(rig.space.stats()['nodes'], 2)

    def test_still_frames_do_not_move_and_a_repeated_frame_id_is_not_fed_again(self):
        rig = Rig()
        rig.act.send(Intent('hold', key='w', ms=5000))
        for _ in range(10):
            pose = rig.tick(motion=0.0)
        self.assertEqual(pose.z, 0.0)
        self.assertEqual(rig.mon.stats()['frames'], 10)
        self.assertEqual(rig.mon.stats()['still'], 10)
        rig.tick(motion=0.0, new_frame=False)
        rig.tick(motion=0.0, new_frame=False)
        self.assertEqual(rig.mon.stats()['frames'], 10)

    def test_non_numeric_motion_counts_as_moving(self):
        rig = Rig()
        rig.tick(motion=None)
        rig.tick(motion='x')
        self.assertEqual(rig.mon.stats()['frames'], 2)
        self.assertEqual(rig.mon.stats()['still'], 0)

    def test_yaw_is_up_to_date_without_a_new_frame(self):
        rig = Rig()
        rig.tick()
        rig.act.send(Intent('move', dx=900))
        pose = rig.tick(new_frame=False)
        self.assertEqual(pose.yaw, 90)

    def test_pose_est_every_500ms_and_events_match_the_contract(self):
        rig = Rig()
        rig.act.send(Intent('hold', key='w', ms=5000))
        for _ in range(20):
            rig.tick()
        poses = rig.of('pose_est')
        self.assertIn(len(poses), (4, 5))
        self.assertEqual(rig.mon.stats()['pose_events'], len(poses))
        nodes = rig.of('map_node')
        self.assertGreaterEqual(len(nodes), 2)
        self.assertEqual(nodes[0]['cause'], 'new')
        self.assertIsNone(nodes[0]['prev'])
        self.assertEqual(nodes[1]['prev'], nodes[0]['id'])
        self.assertEqual(rig.mon.stats()['node_events'], len(nodes))
        for e in rig.events:
            if e[1] in ('pose_est', 'map_node'):
                self.assertEqual(e[0], 'world')
                self.assertIn(e[1], EVENT_KINDS)
                self.assertEqual(set(e[2]), {n.strip() for n in EVENT_DATA[e[1]].split(',')})
                json.dumps(e[2])

    def test_without_a_closer_pose_is_the_odometry_pose_with_zero_offset(self):
        rig = Rig()
        rig.act.send(Intent('hold', key='w', ms=5000))
        for _ in range(10):
            pose = rig.tick()
        self.assertEqual(pose, rig.odo.pose())
        self.assertEqual(pose.fix_ns, 0)
        for e in rig.of('pose_est'):
            self.assertEqual((e['ox'], e['oz']), (0.0, 0.0))
        self.assertTrue(rig.of('pose_est'))
        self.assertEqual(rig.of('loop_closed'), [])
        self.assertIsNone(rig.mon.stats()['loop'])

    def test_blocked_rising_edge_gives_a_dir_event_without_prev(self):
        rig = Rig()
        rig.tick()
        rig.tick(blocked=True)
        rig.tick(blocked=True)                                   # 상승 에지에서만
        nodes = rig.of('map_node')
        self.assertEqual([n['cause'] for n in nodes], ['new', 'dir'])
        self.assertIsNone(nodes[1]['prev'])
        self.assertEqual(nodes[1]['dirs'], 'x???????')
        json.dumps(nodes[1])

    def test_outside_gameplay_the_map_is_frozen_but_pose_events_continue(self):
        rig = Rig()
        rig.act.send(Intent('hold', key='w', ms=5000))
        for _ in range(5):
            rig.tick()
        z_before = rig.odo.pose().z
        rig.tick(state_class='menu')                             # 전환 구간의 이동량이 한 번 들어갈 수 있다
        nodes_before = len(rig.of('map_node'))
        poses_before = len(rig.of('pose_est'))
        z_menu = rig.odo.pose().z
        self.assertGreaterEqual(z_menu, z_before)
        rig.act.send(Intent('hold', key='w', ms=5000))           # 메뉴에서 누른 것은 무시된다
        for _ in range(10):
            pose = rig.tick(state_class='menu')
        self.assertEqual(pose.z, z_menu)
        self.assertEqual(len(rig.of('map_node')), nodes_before)
        self.assertGreater(len(rig.of('pose_est')), poses_before)
        rig.tick()                                               # 다시 게임플레이
        rig.act.send(Intent('hold', key='w', ms=5000))
        for _ in range(10):
            pose = rig.tick()
        self.assertGreater(pose.z, z_menu + 3.0)
        self.assertGreater(len(rig.of('map_node')), nodes_before)

    def test_empty_snapshot_gives_a_pose_without_raising(self):
        rig = Rig()
        pose = rig.mon.update({}, False, 100 * MS)
        self.assertEqual((pose.x, pose.z, pose.yaw), (0.0, 0.0, 0.0))
        self.assertIsNone(rig.space.current)
        self.assertEqual(len(rig.of('pose_est')), 1)
        self.assertEqual(rig.of('pose_est')[0]['node'], None)
        pose = rig.mon.update({'belief': None, 'obs': None}, None, 200 * MS)
        self.assertEqual(pose.z, 0.0)


if __name__ == '__main__':
    unittest.main()
