"""MapMonitor의 돌아온 곳 확인 시험. 가짜 오도메트리와 지도(또는 실제 SpatialMap), 실제 LoopCloser를 쓴다.

재생(eval.loop_eval.replay)과 같은 입력에서 같은 보정이 나오는지도 본다."""
import json
import unittest
from collections import deque
from unittest import mock

import numpy as np

from agent.contracts import EVENT_DATA, EVENT_KINDS, Belief, Pose
from agent.eval import loop_eval
from agent.runtime import monitors
from agent.runtime.monitors import MapMonitor
from agent.tests.test_loop_eval import CORRECT, KEY, make_loop_run
from agent.world.loopclose import LoopCloser, LoopConfig
from agent.world.spatial import SpatialMap

NS = 1_000_000_000
NEVER = LoopConfig(accept_dist=-1.0)                 # 아무것도 받지 않는다(observe만 센다)
ACCEPT = LoopConfig(accept_dist=0.5)
WIDE = LoopConfig(accept_dist=0.5, gate_base_m=20.0)  # 10 m가 넘는 보정도 받는다


def belief(state_class='gameplay'):
    return Belief(state='s', state_class=state_class, since_ns=0, version=1, confidence=1.0)


def vec(i, n=4):
    return np.eye(n, dtype=np.float32)[i]


def place(t_ns, frame_id, v):
    return {'t_ns': t_ns, 'frame_id': frame_id, 'vec': v}


class FakeOdo:
    def __init__(self) -> None:
        self.p = Pose(0, 0.0, 0.0, 0.0)

    def set_active(self, active, now_ns) -> None:
        pass

    def on_frame(self, t_ns, still) -> None:
        pass

    def pose(self) -> Pose:
        return self.p


class FakeNode:
    def __init__(self, id, x, z) -> None:
        self.id, self.x, self.z, self.visits = id, x, z, 1

    def dirs_text(self) -> str:
        return '????????'


class FakeSpace:
    """부른 순서를 적는 가짜 지도. relocate가 돌려줄 것은 reloc에 둔다."""

    def __init__(self) -> None:
        self.calls = []
        self.reloc = []
        self.current = None

    def update(self, pose, blocked, now_ns):
        self.calls.append(('update', pose))
        return []

    def relocate(self, pose, now_ns):
        self.calls.append(('relocate', pose))
        return self.reloc


class Rig:
    def __init__(self, config=NEVER, space=None) -> None:
        self.odo = FakeOdo()
        self.space = space if space is not None else FakeSpace()
        self.events = []
        self.closer = LoopCloser(config)
        self.closer.observe = mock.Mock(wraps=self.closer.observe)
        self.mon = MapMonitor(self.odo, self.space, lambda *e: self.events.append(e), closer=self.closer)

    def tick(self, t_ns, x=0.0, z=0.0, yaw=0.0, pv=None, state_class='gameplay', now_ns=None):
        self.odo.p = Pose(t_ns, x, z, yaw)
        snap = {'belief': belief(state_class)}
        if pv is not None:
            snap['place_vec'] = pv
        return self.mon.update(snap, False, t_ns if now_ns is None else now_ns)

    def of(self, kind):
        return [e[2] for e in self.events if e[1] == kind]

    def loop(self):
        return self.mon.stats()['loop']


def closure_rig(config=ACCEPT, space=None, mid=None):
    """t=0에 (0, 0)에서 e0를 보고, t=30초에 오도메트리가 (dx, 0)으로 치우친 채 같은 장면을 본다. 보정이 한 번 나온다.
    mid=(t_ns, x)가 있으면 그 사이에 그 위치로 한 틱 지난다(장면 없이)."""
    rig = Rig(config, space)
    rig.tick(0, 0.0, 0.0, 0.0, place(0, 0, vec(0)))
    if mid is not None:
        rig.tick(mid[0], mid[1])
    return rig


class PlaceFlowTest(unittest.TestCase):
    def test_a_descriptor_older_than_the_history_is_dropped_as_stale(self):
        rig = Rig()
        for s in (10, 11):
            rig.tick(s * NS)
        rig.tick(12 * NS, pv=place(5 * NS, 1, vec(0)))
        self.assertEqual(rig.loop()['stale'], 1)
        self.assertEqual(rig.loop()['observed'], 0)
        rig.closer.observe.assert_not_called()
        rig.tick(13 * NS, pv=place(5 * NS, 1, vec(0)))              # 같은 frame_id는 다시 받지 않는다
        self.assertEqual(rig.loop()['stale'], 1)

    def test_a_descriptor_newer_than_the_history_waits_for_the_next_tick(self):
        rig = Rig()
        pv = place(10 * NS + NS // 2, 1, vec(0))
        rig.tick(10 * NS, 0.0, 0.0, 0.0, pv)
        self.assertEqual((rig.loop()['observed'], rig.loop()['stale']), (0, 0))
        rig.closer.observe.assert_not_called()
        rig.tick(11 * NS, 10.0, 0.0, 0.0, pv)
        self.assertEqual(rig.loop()['observed'], 1)
        t, x, z, yaw, v = rig.closer.observe.call_args.args
        self.assertEqual((t, x, z, yaw), (10 * NS + NS // 2, 5.0, 0.0, 0.0))       # 두 자세의 한가운데
        self.assertTrue(np.array_equal(v, vec(0)))
        rig.tick(12 * NS, 10.0, 0.0, 0.0, pv)
        self.assertEqual(rig.closer.observe.call_count, 1)
        self.assertEqual(rig.loop()['lag_ms_p50'], 500.0)                            # 틱 11초 − 장면 10.5초

    def test_a_waiting_descriptor_overwritten_by_a_newer_frame_counts_as_stale(self):
        rig = Rig()
        rig.tick(10 * NS, pv=place(10 * NS + NS // 2, 1, vec(0)))
        rig.tick(10 * NS + NS // 10, pv=place(10 * NS + 6 * NS // 10, 2, vec(1)))
        self.assertEqual(rig.loop()['stale'], 1)
        rig.tick(11 * NS, pv=place(10 * NS + 6 * NS // 10, 2, vec(1)))
        self.assertEqual((rig.loop()['observed'], rig.loop()['stale']), (1, 1))
        self.assertTrue(np.array_equal(rig.closer.observe.call_args.args[4], vec(1)))

    def test_outside_gameplay_the_descriptor_is_dropped_without_observe(self):
        rig = Rig()
        rig.tick(10 * NS)
        pv = place(10 * NS, 1, vec(0))
        rig.tick(11 * NS, pv=pv, state_class='menu')
        self.assertEqual((rig.loop()['inactive'], rig.loop()['observed']), (1, 0))
        rig.closer.observe.assert_not_called()
        rig.tick(12 * NS, pv=pv)                                     # 게임플레이로 돌아와도 같은 frame_id는 다시 받지 않는다
        self.assertEqual((rig.loop()['inactive'], rig.loop()['observed']), (1, 0))
        self.assertEqual(rig.closer.keyframes, 0)

    def test_the_same_frame_id_is_not_observed_twice(self):
        rig = Rig()
        pv = place(10 * NS, 1, vec(0))
        for s in (10, 11, 12):
            rig.tick(s * NS, pv=pv)
        self.assertEqual(rig.closer.observe.call_count, 1)
        self.assertEqual(rig.loop()['observed'], 1)
        rig.tick(13 * NS, pv=place(13 * NS, 2, vec(1)))
        self.assertEqual(rig.closer.observe.call_count, 2)
        self.assertEqual(rig.loop()['keyframes'], 2)

    def test_the_history_keeps_only_about_three_seconds(self):
        rig = Rig()
        for s in range(10, 20):
            rig.tick(s * NS)
        self.assertEqual([h[0] for h in rig.mon._hist], [16 * NS, 17 * NS, 18 * NS, 19 * NS])


class LerpTest(unittest.TestCase):
    def test_same_values_as_loop_eval_including_the_yaw_wrap(self):
        rows = [(0, 0.0, 0.0, 350.0), (10, 4.0, -2.0, 10.0), (20, 4.0, 6.0, 100.0), (30, -5.0, 6.0, 20.0)]
        lt = [r[0] for r in rows]
        for hist in (rows, deque(rows)):
            for t in (0, 1, 5, 9, 10, 13, 20, 25, 29, 30):
                self.assertEqual(monitors._lerp_pose(hist, t), loop_eval._lerp_pose(lt, rows, t), t)
        x, z, yaw = monitors._lerp_pose(rows, 5)
        self.assertAlmostEqual(yaw, 360.0)                            # 350 → 10은 짧은 쪽(+20)으로 돈다


class CorrectionTest(unittest.TestCase):
    def test_event_keys_match_the_contract(self):
        rig = closure_rig()
        rig.tick(30 * NS, 2.0, 0.0, 0.0, place(30 * NS, 1, vec(0)))
        self.assertEqual(len(rig.of('loop_closed')), 1)
        for e in rig.events:
            self.assertEqual(e[0], 'world')
            self.assertIn(e[1], EVENT_KINDS)
            self.assertEqual(set(e[2]), {n.strip() for n in EVENT_DATA[e[1]].split(',')})
            json.dumps(e[2])
        self.assertEqual({e[1] for e in rig.events}, {'pose_est', 'loop_closed'})
        lc = rig.of('loop_closed')[0]
        self.assertEqual((lc['frame_ns'], lc['key_ns'], lc['keyframe']), (30 * NS, 0, 0))
        self.assertEqual((lc['dx'], lc['dz'], lc['dist']), (-2.0, 0.0, 0.0))
        self.assertEqual(rig.loop()['closures'], 1)

    def test_corrected_pose_is_odometry_plus_offset_and_carries_fix_ns(self):
        rig = closure_rig()
        first = rig.mon.update({'belief': belief()}, False, 0)
        self.assertEqual(first.fix_ns, 0)
        pose = rig.tick(30 * NS, 2.0, 0.5, 15.0, place(30 * NS, 1, vec(0)))
        ox, oz = rig.closer.offset
        self.assertEqual((ox, oz), (-2.0, -0.5))
        self.assertEqual((pose.x, pose.z), (2.0 + ox, 0.5 + oz))
        self.assertEqual((pose.t_ns, pose.yaw), (30 * NS, 15.0))      # 나머지 필드는 오도메트리 그대로
        self.assertEqual(pose.fix_ns, 30 * NS)
        est = rig.of('pose_est')[-1]
        self.assertEqual((est['ox'], est['oz']), (-2.0, -0.5))
        self.assertAlmostEqual(est['x'] - est['ox'], 2.0)             # 보정 전 = x − ox
        self.assertAlmostEqual(est['z'] - est['oz'], 0.5)
        later = rig.tick(31 * NS, 3.0, 0.5, 15.0)
        self.assertEqual((later.x, later.fix_ns), (1.0, 30 * NS))     # 보정은 이어진다
        loop = rig.loop()
        self.assertEqual((loop['ox'], loop['oz'], loop['observed'], loop['keyframes']), (-2.0, -0.5, 2, 2))

    def test_relocate_runs_before_update_on_a_jump_and_its_events_have_no_prev(self):
        space = FakeSpace()
        space.reloc = [('enter', FakeNode(3, 0.0, 0.0))]
        rig = closure_rig(WIDE, space, mid=(10 * NS, 6.0))
        self.assertEqual([c[0] for c in space.calls], ['update', 'update'])   # 보정 전에는 relocate를 부르지 않는다
        pose = rig.tick(30 * NS, 12.0, 0.0, 0.0, place(30 * NS, 1, vec(0)))
        self.assertEqual(rig.of('loop_closed')[0]['dx'], -12.0)
        self.assertEqual([c[0] for c in space.calls], ['update', 'update', 'relocate', 'update'])
        self.assertEqual(space.calls[2][1], pose)                    # 둘 다 보정된 자세로 부른다
        self.assertEqual(space.calls[3][1], pose)
        self.assertEqual(pose.x, 0.0)
        nodes = rig.of('map_node')
        self.assertEqual([(n['cause'], n['id'], n['prev']) for n in nodes], [('enter', 3, None)])
        self.assertEqual(rig.mon.stats()['node_events'], 1)

    def test_no_relocate_without_a_correction(self):
        space = FakeSpace()
        rig = closure_rig(NEVER, space)
        rig.tick(30 * NS, 2.0, 0.0, 0.0, place(30 * NS, 1, vec(0)))
        self.assertEqual([c[0] for c in space.calls], ['update', 'update'])

    def test_real_spatial_map_jumps_without_a_new_edge(self):
        space = SpatialMap()
        rig = closure_rig(WIDE, space, mid=(10 * NS, 10.0))
        self.assertEqual((space.stats()['nodes'], space.stats()['edges']), (2, 1))   # 걸어서 두 번째 노드로
        before = len(rig.of('map_node'))
        rig.tick(30 * NS, 12.0, 0.0, 0.0, place(30 * NS, 1, vec(0)))
        self.assertEqual(len(rig.of('loop_closed')), 1)
        stats = space.stats()
        self.assertEqual(stats['edges'], 1)                          # 보정으로 튄 것은 간선이 아니다
        self.assertEqual(stats['current'], 0)                        # 처음 노드로 되돌아왔다
        causes = [(n['cause'], n['prev']) for n in rig.of('map_node')[before:]]
        self.assertEqual(causes, [('enter', None)])


class ReplayAgreementTest(unittest.TestCase):
    """같은 합성 run을 재생(loop_eval.replay)과 MapMonitor로 흘려 같은 보정이 나오는지 본다."""

    @classmethod
    def setUpClass(cls):
        cls.rec = make_loop_run(2.0)
        cls.track, cls.closures, _ = loop_eval.replay(cls.rec, KEY, CORRECT)

    def drive(self, lag):
        """틱 i에 오도메트리 i를 넣고 장면 i는 틱 i + lag에 넣는다. 끝나면 lag틱 더 돌려 남은 장면을 비운다."""
        run = self.rec
        t, odo, vecs = run['t'], run['odo'], run['vecs'][KEY]
        n = len(t)
        rig = Rig(CORRECT)
        poses = []
        for k in range(n + lag):
            if k < n:
                ti, x, z, yaw = int(t[k]), float(odo[k, 0]), float(odo[k, 1]), float(odo[k, 2])
            else:                                                    # 끝난 뒤의 틱. 자세는 마지막에 선 채 시간만 흐른다
                ti, x, z, yaw = int(t[-1]) + (k - n + 1) * NS, float(odo[-1, 0]), float(odo[-1, 1]), float(odo[-1, 2])
            j = k - lag
            pv = place(int(t[j]), j, vecs[j]) if j >= 0 else None
            poses.append(rig.tick(ti, x, z, yaw, pv))
        return rig, poses[:n]

    def test_the_synthetic_run_has_corrections(self):
        self.assertGreater(len(self.closures), 0)

    def test_same_tick_gives_the_replay_closures_and_track(self):
        rig, poses = self.drive(0)
        got = rig.of('loop_closed')
        self.assertEqual(len(got), len(self.closures))
        for e, c in zip(got, self.closures):
            self.assertEqual((e['frame_ns'], e['keyframe']), (c['t_ns'], c['keyframe']))
            self.assertEqual((e['dx'], e['dz'], e['dist']), (round(c['dx'], 3), round(c['dz'], 3), round(c['dist'], 4)))
        self.assertTrue(np.allclose([(p.x, p.z) for p in poses], self.track))
        self.assertEqual((rig.loop()['observed'], rig.loop()['stale'], rig.loop()['inactive']), (len(self.rec['t']), 0, 0))

    def test_descriptors_two_ticks_late_give_the_same_closures_and_offset(self):
        rig, poses = self.drive(2)
        got = rig.of('loop_closed')
        self.assertEqual([(e['frame_ns'], e['keyframe']) for e in got],
                         [(c['t_ns'], c['keyframe']) for c in self.closures])
        final = self.track[-1] - self.rec['odo'][-1, :2]
        self.assertTrue(np.allclose(rig.closer.offset, final))
        self.assertEqual((rig.loop()['observed'], rig.loop()['stale']), (len(self.rec['t']), 0))
        self.assertAlmostEqual(rig.loop()['lag_ms_p50'], 2000.0)      # 틱이 장면보다 2초 뒤(1초 간격 × 2틱)


if __name__ == '__main__':
    unittest.main()
