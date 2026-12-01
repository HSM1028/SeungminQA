"""ExploreVisual 잎 시험. 실제 SpatialMap과 가짜 ctx·가짜 Actuator를 쓴다.

가짜 Actuator는 보낸 시점 이동을 자세의 yaw에 바로 반영하고(units_per_degree 10) last_look_ns를 갱신한다.
"""
import unittest
from types import SimpleNamespace

from agent.contracts import EVENT_DATA, Observation, Pose, Status
from agent.runtime.explore import ExploreVisual
from agent.tests.simgame import sim_card
from agent.world.gamecard import GameCard
from agent.world.spatial import BLOCKED, OPEN, SpatialMap

S, F, R = Status.SUCCESS, Status.FAILURE, Status.RUNNING
MS = 1_000_000
UNITS = 10
HFOV = 107.5
NEAR = [0.9] * 16
NEAR[7] = NEAR[8] = 0.1                                                      # 가운데 띠 2개가 가깝다(near 0.9)
SIDES_NEAR = [0.1] * 16
SIDES_NEAR[7] = SIDES_NEAR[8] = 0.9                                          # 가운데는 멀고 옆만 가깝다(near 0.1)


def make_leaf(**kw) -> ExploreVisual:
    """시험의 기본 잎. view가 없을 때 기다리지 않는다(view_wait_ms=0). 기다리는 시험만 인자로 바꾼다."""
    return ExploreVisual(**{'ms': 60_000, 'view_wait_ms': 0, **kw})


class NoSkipMap:
    """skip_scan이 없는 지도(가짜 지도)처럼 SpatialMap을 감싼다."""

    def __init__(self, inner) -> None:
        self._inner = inner

    def __getattr__(self, name):
        if name == 'skip_scan':
            raise AttributeError(name)
        return getattr(self._inner, name)


def make_card(forward=True) -> GameCard:
    card = sim_card()
    card['controls']['look'] = {'units_per_degree': UNITS}
    if not forward:
        del card['controls']['forward']
    return GameCard.from_dict(card)


class Rig:
    """가짜 ctx 하나를 들고 있다. step()이 틱 한 번을 돌리고 그 틱에 보낸 의도를 돌려준다."""

    def __init__(self, leaf=None, yaw=0.0, card=None) -> None:
        self.map = SpatialMap()
        self.map.update(Pose(0, 0.0, 0.0, yaw), False, 0)
        self.leaf = leaf or make_leaf()
        self.now_ms = 0
        self.sent = []
        self.events = []
        self.accept = True
        self.turn_applies = True
        self.last_look_ns = -10 ** 18
        self.snap = {'pose': Pose(0, 0.0, 0.0, yaw), 'blocked': False, 'obs': None, 'view': None}
        self.services = {'card': card or make_card(), 'map': self.map}
        self.ctx = SimpleNamespace(now_ns=0, snap=self.snap, services=self.services, actuator=self,
                                   emit=lambda src, kind, data: self.events.append((src, kind, dict(data))))
        self.leaf.start(self.ctx)

    def send(self, intent) -> bool:
        self.sent.append(intent)
        if intent.kind == 'move' and self.accept:
            self.last_look_ns = self.ctx.now_ns
            if self.turn_applies:
                self.set_yaw(self.snap['pose'].yaw + intent.dx / UNITS)
        return self.accept

    def set_yaw(self, yaw) -> None:
        self.snap['pose'] = Pose(0, self.snap['pose'].x, self.snap['pose'].z, yaw)

    def view(self, t_ms, frame_id, level=0.9, strips=None) -> None:
        self.snap['view'] = {'t_ns': int(t_ms * MS), 'frame_id': frame_id,
                             'strips': list(strips) if strips is not None else [level] * 16, 'hfov_deg': HFOV}

    def obs(self, t_ms, **signals) -> None:
        self.snap['obs'] = Observation(int(t_ms * MS), int(t_ms), 'gameplay', 1.0, signals)

    def step(self, at_ms=None):
        if at_ms is not None:
            self.now_ms = at_ms
        self.ctx.now_ns = int(self.now_ms * MS)
        self.sent.clear()
        status = self.leaf.tick(self.ctx)
        return status, [(i.kind, i.key, i.dx) if i.kind == 'move' else (i.kind, i.key) for i in self.sent]

    def of(self, kind):
        return [d for _, k, d in self.events if k == kind]

    @property
    def node(self):
        return self.map.current


def scanned_all(rig) -> None:
    rig.node.scanned[:] = [True] * 8


class ScanTest(unittest.TestCase):
    def test_scans_four_directions_before_walking(self):
        rig = Rig()
        rig.view(0, 1)
        self.assertEqual(rig.step(0), (R, [('move', None, 900)]))           # 안 본 가장 가까운 칸(2번, 90도)
        self.assertEqual(rig.of('explore_target'), [])
        self.assertEqual(rig.step(100), (R, []))                             # 새 view를 기다린다
        rig.view(200, 2)
        self.assertEqual(rig.step(210), (R, [('move', None, 900)]))          # 180도
        rig.view(400, 3)
        self.assertEqual(rig.step(410), (R, [('move', None, 900)]))          # 270도
        self.assertEqual(rig.of('explore_target'), [])
        rig.view(600, 4)
        status, sent = rig.step(610)                                         # 네 장째: 훑기 끝, 고른다
        self.assertEqual(status, R)
        self.assertEqual(len(rig.of('explore_target')), 1)
        self.assertTrue(all(rig.node.scanned))
        scans = rig.of('scan')
        self.assertEqual([s['step'] for s in scans], [1, 2, 3, 4])
        self.assertEqual([s['yaw'] for s in scans], [0.0, 90.0, 180.0, 270.0])
        for s in scans:
            self.assertEqual(set(s), set(EVENT_DATA['scan'].split(', ')))
            self.assertEqual((s['node'], s['steps']), (0, 4))

    def test_next_turn_waits_for_a_view_after_the_turn_settles(self):
        rig = Rig()
        rig.view(0, 1)
        rig.step(0)                                                          # 회전을 보낸 시각 0
        rig.view(100, 2, strips=[0.2] * 16)
        self.assertEqual(rig.step(110), (R, []))                             # 회전 전 프레임
        rig.view(150, 3, strips=[0.2] * 16)
        self.assertEqual(rig.step(160), (R, []))                             # 회전 150 ms 뒤는 아직 아니다(초과여야)
        self.assertFalse(rig.node.scanned[2])
        self.assertEqual(rig.of('scan')[-1]['step'], 1)
        rig.view(200, 4, strips=[0.2] * 16)
        self.assertEqual(rig.step(210), (R, [('move', None, 900)]))          # 이제 받아들이고 다음 칸으로
        self.assertTrue(rig.node.scanned[2])

    def test_look_by_someone_else_also_delays_acceptance(self):
        rig = Rig()
        scanned_all(rig)
        rig.last_look_ns = 5000 * MS                                         # 다른 곳이 5000 ms에 돌렸다
        rig.view(5100, 1)
        rig.step(5110)
        self.assertEqual(rig.node.view, [None] * 8)
        rig.view(5200, 2)
        rig.step(5210)
        self.assertIsNotNone(rig.node.view[0])

    def test_no_view_means_no_scan_and_the_old_choice(self):
        rig = Rig()
        status, sent = rig.step(0)
        expect = SpatialMap()
        expect.update(Pose(0, 0.0, 0.0, 0.0), False, 0)
        want = expect.choose(Pose(0, 0.0, 0.0, 0.0), 0)
        self.assertEqual((status, sent), (R, [('hold', 'w')]))
        self.assertEqual(rig.of('scan'), [])
        self.assertEqual(rig.of('explore_target'), [{'mode': want.mode, 'node': want.node,
                                                       'dir': want.dir, 'goal': want.goal}])

    def test_dead_view_means_no_scan(self):
        rig = Rig()
        rig.view(0, 1)
        rig.step(2500)                                                       # 2.5초 묵었다: 살아 있지 않다
        status, sent = rig.step(2600)
        self.assertEqual(status, R)
        self.assertEqual(rig.of('scan'), [])
        self.assertEqual(sent, [('hold', 'w')])

    def test_arriving_at_a_new_node_releases_the_key_and_scans_there(self):
        rig = Rig()
        scanned_all(rig)
        self.assertEqual(rig.step(0), (R, [('hold', 'w')]))
        rig.snap['pose'] = Pose(0, 0.0, 3.0, 0.0)
        rig.map.update(rig.snap['pose'], False, 100)                         # 새 노드 1
        rig.view(100, 1)
        self.assertEqual(rig.step(110), (R, [('release', 'w'), ('move', None, 900)]))
        self.assertEqual(rig.of('scan')[0]['node'], 1)
        self.assertEqual(len(rig.of('explore_target')), 1)                   # 새 노드에서는 훑은 뒤에 고른다

    def test_no_scan_while_a_hop_is_walking(self):
        rig = Rig()
        scanned_all(rig)
        rig.step(0)
        rig.node.scanned[4] = False
        rig.view(100, 1)
        self.assertEqual(rig.step(110), (R, [('hold', 'w')]))
        self.assertEqual(rig.of('scan'), [])


class ViewFreshnessTest(unittest.TestCase):
    def test_a_view_older_than_500_ms_is_not_recorded(self):
        rig = Rig()
        rig.view(0, 1)
        rig.step(501)
        self.assertEqual(rig.node.view, [None] * 8)
        self.assertEqual(rig.of('scan'), [])

    def test_a_view_exactly_500_ms_old_is_recorded(self):
        rig = Rig()
        rig.view(0, 1)
        rig.step(500)
        self.assertIsNotNone(rig.node.view[0])

    def test_the_same_frame_id_is_recorded_once(self):
        rig = Rig()
        rig.turn_applies = False
        rig.view(0, 1, level=0.3)
        rig.step(0)
        self.assertEqual(rig.node.view[0], 0.3)
        rig.view(190, 1, level=0.9)                                          # 같은 frame_id, 더 새 시각
        rig.step(200)
        self.assertEqual(rig.node.view[0], 0.3)
        self.assertEqual(len(rig.of('scan')), 1)
        rig.view(190, 2, level=0.9)
        rig.step(210)
        self.assertEqual(rig.node.view[0], 0.9)

    def test_a_frame_from_before_the_turn_is_never_recorded_later(self):
        rig = Rig()
        rig.view(0, 1, level=0.3)
        rig.step(0)                                                          # 회전을 보냈다(90도)
        rig.view(100, 2, level=0.8)                                          # 회전 전 프레임이 90도 자세로 적힐 뻔했다
        rig.step(110)
        rig.step(400)
        self.assertIsNone(rig.node.view[2])


class WalkStopTest(unittest.TestCase):
    """view가 없을 때(값싼 near_wall 신호로 멈추는 경우)의 벽 앞 멈춤."""

    def test_two_near_wall_observations_stop_before_blocked(self):
        rig = Rig()
        self.assertEqual(rig.step(0), (R, [('hold', 'w')]))
        rig.obs(100, near_wall=0.8)
        self.assertEqual(rig.step(110), (R, [('hold', 'w')]))                # 1번은 멈추지 않는다
        rig.obs(200, near_wall=0.8)
        self.assertEqual(rig.step(210), (R, [('release', 'w')]))
        self.assertEqual(rig.node.dirs[0], BLOCKED)
        stops = rig.of('explore_stop')
        self.assertEqual(stops, [{'node': 0, 'reason': 'near_wall'}])
        self.assertEqual(set(stops[0]), set(EVENT_DATA['explore_stop'].split(', ')))

    def test_one_near_wall_observation_does_not_stop(self):
        rig = Rig()
        rig.step(0)
        rig.obs(100, near_wall=0.9)
        rig.step(110)
        rig.obs(200, near_wall=0.1)                                          # 이어지지 않았다
        rig.step(210)
        rig.obs(300, near_wall=0.9)
        self.assertEqual(rig.step(310), (R, [('hold', 'w')]))
        self.assertEqual(rig.of('explore_stop'), [])

    def test_the_same_observation_is_counted_once(self):
        rig = Rig()
        rig.step(0)
        rig.obs(100, near_wall=0.9)
        for t in (110, 120, 130):
            self.assertEqual(rig.step(t), (R, [('hold', 'w')]))

    def test_the_threshold_comes_from_the_card(self):
        card = make_card()
        card.data['perception'] = {'near_wall': {'stop': 0.5, 'frames': 3}}
        rig = Rig(card=card)
        rig.step(0)
        for t in (100, 200):
            rig.obs(t, near_wall=0.6)
            self.assertEqual(rig.step(t + 10), (R, [('hold', 'w')]))
        rig.obs(300, near_wall=0.6)
        self.assertEqual(rig.step(310), (R, [('release', 'w')]))

    def test_near_wall_from_a_frame_before_the_turn_does_not_stop(self):
        rig = Rig()
        rig.map.set_dir(0, 0, BLOCKED)                                       # 다음 칸은 4번(180도): 먼저 돈다(정확히 180도는 왼쪽으로 돈다)
        self.assertEqual(rig.step(0), (R, [('move', None, -1800)]))
        rig.obs(100, near_wall=0.9)                                          # 돌기 전 프레임
        self.assertEqual(rig.step(110), (R, [('hold', 'w')]))
        rig.obs(200, near_wall=0.9)                                          # 돈 뒤 첫 프레임: 1번
        self.assertEqual(rig.step(210), (R, [('hold', 'w')]))
        self.assertEqual(rig.of('explore_stop'), [])
        rig.obs(300, near_wall=0.9)
        self.assertEqual(rig.step(310), (R, [('release', 'w')]))

    def test_a_stale_observation_does_not_stop(self):
        rig = Rig()
        rig.step(0)
        rig.obs(100, near_wall=0.9)
        rig.step(110)
        rig.obs(200, near_wall=0.9)
        rig.step(900)                                                        # 700 ms 묵은 관측
        self.assertEqual(rig.of('explore_stop'), [])

    def test_a_door_hop_does_not_stop_at_a_near_wall(self):
        rig = Rig()
        rig.node.scanned[:] = [True] * 8
        rig.map.observe_view(0.0, [0.1] * 16, HFOV, 0, door_bearing=0.0)
        self.assertEqual(rig.step(0), (R, [('hold', 'w')]))
        self.assertEqual(rig.of('explore_target')[0]['dir'], 0)
        for t in (100, 200, 300, 400):
            rig.obs(t, near_wall=0.95)
            self.assertEqual(rig.step(t + 10), (R, [('hold', 'w')]))
        self.assertEqual(rig.of('explore_stop'), [])
        self.assertEqual(rig.node.dirs[0], '?')

    def test_blocked_rising_marks_blocked_and_emits_the_stop(self):
        rig = Rig()
        rig.step(0)
        rig.snap['blocked'] = True
        self.assertEqual(rig.step(100), (R, [('release', 'w')]))
        self.assertEqual(rig.node.dirs[0], BLOCKED)
        self.assertEqual(rig.of('explore_stop'), [{'node': 0, 'reason': 'blocked'}])

    def test_blocked_already_true_at_hop_start_is_not_a_stop(self):
        rig = Rig()
        rig.snap['blocked'] = True
        for t in (0, 100, 200):
            self.assertEqual(rig.step(t), (R, [('hold', 'w')]))
        self.assertEqual(rig.of('explore_stop'), [])

    def test_completed_hop_marks_the_dir_open_after_300_ms_of_walking(self):
        rig = Rig()
        rig.step(0)                                                          # 0번 칸으로 걷는다
        rig.snap['pose'] = Pose(0, 3.0, 0.0, 0.0)
        rig.map.update(rig.snap['pose'], False, 400)                         # 반경 2 m 밖(2번 칸 쪽)에 새 노드
        self.assertEqual(rig.map.node(0).dirs[0], '?')                       # 지도의 추정은 2번 칸만 적었다
        rig.step(400)
        self.assertEqual(rig.map.node(0).dirs[0], OPEN)

    def test_leaving_the_node_before_300_ms_of_walking_does_not_mark_open(self):
        rig = Rig()
        rig.step(0)
        rig.snap['pose'] = Pose(0, 3.0, 0.0, 0.0)
        rig.map.update(rig.snap['pose'], False, 200)
        rig.step(200)
        self.assertEqual(rig.map.node(0).dirs[0], '?')


class PromptTest(unittest.TestCase):
    def prompt_rig(self):
        rig = Rig()
        rig.step(0)
        rig.obs(200, prompt_on=True)
        return rig

    def test_one_prompt_observation_releases_and_waits_without_turning(self):
        rig = self.prompt_rig()
        self.assertEqual(rig.step(210), (R, [('release', 'w')]))
        self.assertEqual(rig.step(300), (R, []))
        self.assertEqual(rig.step(1000), (R, []))
        self.assertEqual(rig.of('explore_stop'), [])

    def test_prompt_frames_2_needs_two_observations(self):
        rig = Rig(leaf=make_leaf(prompt_frames=2))
        rig.step(0)
        rig.obs(100, prompt_on=True)
        self.assertEqual(rig.step(110), (R, [('hold', 'w')]))                # 1번은 멈추지 않는다
        rig.obs(200, prompt_on=False)
        self.assertEqual(rig.step(210), (R, [('hold', 'w')]))                # 이어지지 않았다
        rig.obs(300, prompt_on=True)
        rig.step(310)
        rig.obs(400, prompt_on=True)
        self.assertEqual(rig.step(410), (R, [('release', 'w')]))

    def test_walks_on_when_the_prompt_goes_away(self):
        rig = self.prompt_rig()
        rig.step(210)
        rig.obs(400, prompt_on=False)
        self.assertEqual(rig.step(410), (R, [('hold', 'w')]))
        self.assertEqual(len(rig.of('explore_target')), 1)                   # 같은 hop
        self.assertEqual(rig.of('explore_stop'), [])

    def test_a_prompt_that_stays_marks_blocked_and_emits_the_stop(self):
        rig = self.prompt_rig()
        rig.step(210)
        self.assertEqual(rig.step(1700), (R, []))
        self.assertEqual(rig.step(1710), (R, []))                            # 210 + 1500
        self.assertEqual(rig.of('explore_stop'), [{'node': 0, 'reason': 'prompt'}])
        self.assertEqual(rig.node.dirs[0], BLOCKED)

    def test_no_second_prompt_stop_within_three_seconds(self):
        rig = self.prompt_rig()
        rig.step(210)
        rig.step(1710)                                                       # 안내로 막힘. 쿨다운은 4710까지
        self.assertEqual(rig.step(1800)[0], R)                               # 다음 칸을 골라 돈다(4번, 180도)
        for t in (2000, 2100, 2200, 2300):
            rig.obs(t, prompt_on=True)
            status, sent = rig.step(t + 10)
            self.assertNotIn(('release', 'w'), sent)
        self.assertEqual(len(rig.of('explore_stop')), 1)
        rig.obs(4800, prompt_on=True)
        self.assertEqual(rig.step(4810), (R, [('release', 'w')]))            # 쿨다운이 지나면 다시 멈춘다

    def test_no_prompt_stop_right_after_a_prompt_cleared(self):
        rig = self.prompt_rig()
        rig.step(210)
        rig.obs(1600, prompt_on=False)
        rig.step(1610)                                                       # 이어 걷기. 쿨다운은 4610까지
        rig.obs(1700, prompt_on=True)
        self.assertEqual(rig.step(1710), (R, [('hold', 'w')]))

    def test_hop_time_is_measured_again_after_the_wait(self):
        rig = self.prompt_rig()
        rig.step(210)
        rig.obs(1600, prompt_on=False)
        rig.step(1610)
        self.assertEqual(rig.step(5100), (R, [('hold', 'w')]))               # 처음 시각으로는 5000 ms가 지났다
        self.assertEqual(rig.step(6609), (R, [('hold', 'w')]))
        self.assertEqual(rig.step(6610), (R, [('release', 'w')]))
        self.assertEqual(rig.node.dirs[0], BLOCKED)
        self.assertEqual(rig.of('explore_stop'), [])                         # 시간 초과는 explore_stop이 아니다

    def test_halt_during_the_wait_forgets_the_wait(self):
        rig = self.prompt_rig()
        rig.step(210)
        rig.leaf.halt(rig.ctx)
        rig.leaf.start(rig.ctx)
        self.assertEqual(rig.step(300), (R, [('hold', 'w')]))                # 새로 골라 걷는다


class PromptRepeatTest(unittest.TestCase):
    """안 열리는 문·상자 앞에서 E와 재시작이 끝없이 되풀이되지 않게 한다."""

    def waited_rig(self, **kw):
        """안내로 기다리다(210 ms) 선점돼 다시 시작한 잎. 같은 칸(0번)을 다시 고른다."""
        rig = Rig(leaf=make_leaf(**kw))
        rig.step(0)
        rig.obs(200, prompt_on=True)
        self.assertEqual(rig.step(210), (R, [('release', 'w')]))
        rig.leaf.halt(rig.ctx)
        rig.leaf.start(rig.ctx)
        return rig

    def test_no_prompt_stop_during_the_cooldown_after_a_halt_in_the_wait(self):
        rig = self.waited_rig()
        self.assertEqual(rig.step(300), (R, [('hold', 'w')]))                # 같은 칸으로 다시 걷는다
        rig.obs(400, prompt_on=True)
        self.assertEqual(rig.step(410), (R, [('hold', 'w')]))                # 쿨다운(3210까지) 동안은 멈추지 않는다
        self.assertEqual(rig.of('explore_stop'), [])

    def test_the_second_wait_at_the_same_node_and_dir_stops_at_once(self):
        rig = self.waited_rig()
        rig.step(300)
        rig.obs(3300, prompt_on=True)
        self.assertEqual(rig.step(3310), (R, [('release', 'w')]))            # 기다리지 않고 막힘
        self.assertEqual(rig.of('explore_stop'), [{'node': 0, 'reason': 'prompt'}])
        self.assertEqual(rig.node.dirs[0], BLOCKED)

    def test_another_node_waits_once_more(self):
        rig = self.waited_rig()
        rig.snap['pose'] = Pose(0, 3.0, 0.0, 0.0)
        rig.map.update(rig.snap['pose'], False, 300)                         # 새 노드 1
        self.assertEqual(rig.step(3300), (R, [('hold', 'w')]))
        rig.obs(3400, prompt_on=True)
        self.assertEqual(rig.step(3410), (R, [('release', 'w')]))            # 기다린다
        self.assertEqual(rig.of('explore_stop'), [])
        self.assertEqual(rig.node.dirs[0], '?')

    def test_prompt_tries_2_allows_two_waits(self):
        rig = self.waited_rig(prompt_tries=2)
        rig.step(300)
        rig.obs(3300, prompt_on=True)
        self.assertEqual(rig.step(3310), (R, [('release', 'w')]))            # 두 번째 기다림
        self.assertEqual(rig.of('explore_stop'), [])
        rig.leaf.halt(rig.ctx)
        rig.leaf.start(rig.ctx)
        self.assertEqual(rig.step(3400), (R, [('hold', 'w')]))
        rig.obs(6400, prompt_on=True)
        self.assertEqual(rig.step(6410), (R, [('release', 'w')]))            # 세 번째는 바로 막힘
        self.assertEqual(rig.of('explore_stop'), [{'node': 0, 'reason': 'prompt'}])
        self.assertEqual(rig.node.dirs[0], BLOCKED)

    def test_a_node_change_during_the_wait_does_not_carry_the_wait_over(self):
        rig = Rig()
        rig.step(0)
        rig.obs(200, prompt_on=True)
        rig.step(210)                                                        # 기다리기 시작(210)
        rig.snap['pose'] = Pose(0, 3.0, 0.0, 0.0)
        rig.map.update(rig.snap['pose'], False, 300)                         # 오도메트리가 늦게 반영돼 노드를 넘었다
        self.assertEqual(rig.step(400), (R, [('hold', 'w')]))                # hop이 끝나고 새 hop을 걷는다
        self.assertEqual(rig.step(2000), (R, [('hold', 'w')]))               # 옛 대기 시간(1500 ms)을 이어받지 않는다
        self.assertEqual(rig.of('explore_stop'), [])
        self.assertEqual(rig.node.dirs[0], '?')


class ScanBudgetTest(unittest.TestCase):
    def counted(self, rig):
        calls = []
        orig = rig.map.skip_scan
        rig.map.skip_scan = lambda: calls.append(1) or orig()
        return calls

    def test_giving_up_after_the_budget_calls_skip_scan_even_across_a_halt(self):
        rig = Rig()
        rig.turn_applies = False                                             # 돌아도 자세가 안 바뀌어 훑기가 끝나지 않는다
        calls = self.counted(rig)
        rig.view(0, 1)
        rig.step(10)                                                         # 훑기 시작 10 ms
        self.assertEqual(rig.of('explore_target'), [])
        rig.leaf.halt(rig.ctx)
        rig.ctx.now_ns = 7000 * MS
        rig.leaf.start(rig.ctx)                                              # 노드를 떠난 적 없이 6초 넘게 지났다
        rig.view(7000, 2)
        rig.step(7010)
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(rig.of('explore_target')), 1)                   # 포기하고 고른다
        self.assertIsNone(rig.map.needs_scan(7010 * MS))
        self.assertTrue(all(rig.node.scanned))

    def test_leaving_and_re_entering_gives_a_new_budget(self):
        rig = Rig()
        rig.turn_applies = False
        calls = self.counted(rig)
        rig.view(0, 1)
        rig.step(10)
        self.assertEqual(rig.of('scan')[-1]['step'], 1)
        rig.snap['pose'] = Pose(0, 3.0, 0.0, 0.0)
        rig.map.update(rig.snap['pose'], False, 100 * MS)                    # 노드 1로 떠났다
        rig.snap['pose'] = Pose(0, 0.0, 0.0, 0.0)
        rig.map.update(rig.snap['pose'], False, 7000 * MS)                   # 7초 뒤 노드 0으로 돌아왔다
        self.assertEqual(rig.node.id, 0)
        rig.view(7000, 2)
        self.assertEqual(rig.step(7010), (R, [('move', None, 900)]))         # 예산이 새로 주어져 다시 훑는다
        self.assertEqual(calls, [])
        self.assertEqual(rig.of('explore_target'), [])
        self.assertEqual(rig.of('scan')[-1]['step'], 1)                      # 장 수도 이번 방문부터 센다
        self.assertFalse(all(rig.node.scanned))

    def test_a_dead_view_stops_scanning_without_giving_up(self):
        rig = Rig()
        rig.turn_applies = False
        calls = self.counted(rig)
        rig.view(0, 1)
        rig.step(10)
        status, sent = rig.step(7000)                                        # view가 죽었다(7초 묵음)
        self.assertEqual(status, R)
        self.assertEqual(len(rig.of('explore_target')), 1)                   # 훑기를 접고 지금 방식으로 고른다
        self.assertEqual(calls, [])
        self.assertFalse(all(rig.node.scanned))

    def test_a_map_without_skip_scan_still_moves_on(self):
        rig = Rig()
        rig.turn_applies = False
        rig.map = NoSkipMap(rig.map)
        rig.services['map'] = rig.map
        rig.view(0, 1)
        rig.step(10)
        rig.view(6000, 2)
        rig.step(6010)
        self.assertEqual(len(rig.of('explore_target')), 1)


class ViewWaitTest(unittest.TestCase):
    def waiting_rig(self, **kw):
        rig = Rig(leaf=ExploreVisual(**{'ms': 60_000, **kw}))
        rig.services['view_pending'] = lambda: True                           # 깊이 지각이 올라오는 중
        return rig

    def test_it_does_not_wait_when_no_depth_perception_is_coming(self):
        rig = Rig(leaf=ExploreVisual(ms=60_000))                             # view_pending을 알려 주지 않는다
        self.assertEqual(rig.step(0), (R, [('hold', 'w')]))

    def test_it_stops_waiting_when_the_depth_perception_becomes_unavailable(self):
        rig = self.waiting_rig()
        self.assertEqual(rig.step(0), (R, []))
        rig.services['view_pending'] = lambda: False                          # 모델 적재 실패
        self.assertEqual(rig.step(100), (R, [('hold', 'w')]))

    def test_without_any_view_it_sends_nothing_until_the_wait_is_over(self):
        rig = self.waiting_rig()
        self.assertEqual(rig.step(0), (R, []))
        self.assertEqual(rig.step(10_000), (R, []))
        self.assertEqual(rig.step(19_999), (R, []))
        self.assertEqual(rig.step(20_000), (R, [('hold', 'w')]))             # 지금의 대체 방식(view 없음 경로)
        self.assertEqual(len(rig.of('explore_target')), 1)

    def test_it_releases_a_held_key_while_waiting(self):
        rig = self.waiting_rig()
        rig.leaf._pressed = 'w'
        self.assertEqual(rig.step(0), (R, [('release', 'w')]))
        self.assertEqual(rig.step(100), (R, []))

    def test_a_view_that_arrives_starts_the_scan(self):
        rig = self.waiting_rig()
        self.assertEqual(rig.step(0), (R, []))
        rig.view(5000, 1)
        self.assertEqual(rig.step(5010), (R, [('move', None, 900)]))
        self.assertEqual(rig.of('scan')[0]['step'], 1)

    def test_it_does_not_wait_again_after_a_view_was_received(self):
        rig = self.waiting_rig()
        rig.step(0)
        rig.view(100, 1, strips=[0.2] * 16)
        rig.step(110)
        rig.snap['view'] = None
        status, sent = rig.step(200)
        self.assertEqual(status, R)
        self.assertNotEqual(sent, [])

    def test_the_waited_time_carries_over_halt_and_start(self):
        rig = self.waiting_rig()
        rig.step(0)
        rig.leaf.halt(rig.ctx)
        rig.ctx.now_ns = 10_000 * MS
        rig.leaf.start(rig.ctx)
        self.assertEqual(rig.step(19_000), (R, []))
        self.assertEqual(rig.step(20_000), (R, [('hold', 'w')]))

    def test_the_time_limit_still_ends_the_wait_with_success(self):
        rig = self.waiting_rig(ms=1000)
        self.assertEqual(rig.step(0), (R, []))
        self.assertEqual(rig.step(1000), (S, []))
        rig.ctx.now_ns = 1000 * MS
        rig.leaf.start(rig.ctx)                                              # 트리가 다시 시작한다
        self.assertEqual(rig.step(1500), (R, []))                            # 처음 tick된 시각이 남아 있어 계속 기다린다


class DepthStopTest(unittest.TestCase):
    """view가 살아 있을 때의 벽 앞 멈춤: 가운데 띠의 깊이 근접."""

    def test_one_close_view_stops_before_blocked(self):
        rig = Rig()
        self.assertEqual(rig.step(0), (R, [('hold', 'w')]))
        rig.view(100, 1, strips=NEAR)
        self.assertEqual(rig.step(110), (R, [('release', 'w')]))             # 1장으로 멈춘다
        self.assertEqual(rig.node.dirs[0], BLOCKED)
        stops = rig.of('explore_stop')
        self.assertEqual(stops, [{'node': 0, 'reason': 'near_wall'}])
        self.assertEqual(set(stops[0]), set(EVENT_DATA['explore_stop'].split(', ')))

    def test_close_sides_with_a_far_center_do_not_stop(self):
        rig = Rig()
        rig.step(0)
        for i, t in enumerate((100, 200, 300)):
            rig.view(t, i + 1, strips=SIDES_NEAR)
            self.assertEqual(rig.step(t + 10), (R, [('hold', 'w')]))
        self.assertEqual(rig.of('explore_stop'), [])

    def test_a_view_older_than_250_ms_is_recorded_but_does_not_stop(self):
        rig = Rig()
        rig.step(0)
        rig.view(100, 1, strips=NEAR)
        self.assertEqual(rig.step(400), (R, [('hold', 'w')]))                # 300 ms 묵은 프레임
        self.assertEqual(rig.of('explore_stop'), [])
        self.assertIsNotNone(rig.node.view[0])                               # 지도에는 적힌다
        rig.view(500, 2, strips=NEAR)
        self.assertEqual(rig.step(750), (R, [('release', 'w')]))             # 250 ms는 멈춘다(경계 포함)

    def test_a_view_from_before_the_turn_does_not_stop(self):
        rig = Rig()
        rig.map.set_dir(0, 0, BLOCKED)                                       # 다음 칸은 4번: 먼저 돈다
        self.assertEqual(rig.step(0), (R, [('move', None, -1800)]))
        rig.view(100, 1, strips=NEAR)                                        # 돌기 전 프레임
        self.assertEqual(rig.step(110), (R, [('hold', 'w')]))
        self.assertEqual(rig.of('explore_stop'), [])
        rig.view(200, 2, strips=NEAR)                                        # 돈 뒤 첫 프레임
        self.assertEqual(rig.step(210), (R, [('release', 'w')]))

    def test_the_cheap_near_wall_is_ignored_while_the_view_is_alive(self):
        rig = Rig()
        rig.step(0)
        for i, t in enumerate((100, 200, 300)):
            rig.view(t, i + 1, level=0.9)                                    # 깊이는 멀다
            rig.obs(t, near_wall=0.95)
            self.assertEqual(rig.step(t + 10), (R, [('hold', 'w')]))
        self.assertEqual(rig.of('explore_stop'), [])

    def test_the_cheap_near_wall_works_again_when_the_view_is_dead(self):
        rig = Rig()
        rig.step(0)
        rig.view(0, 1, level=0.9)                                            # 2.9초가 지나면 죽은 view
        rig.obs(2900, near_wall=0.9)
        self.assertEqual(rig.step(2910), (R, [('hold', 'w')]))               # 2번째가 올 때까지
        rig.obs(3000, near_wall=0.9)
        self.assertEqual(rig.step(3010), (R, [('release', 'w')]))
        self.assertEqual(rig.of('explore_stop'), [{'node': 0, 'reason': 'near_wall'}])

    def test_a_door_hop_does_not_stop_for_a_close_view(self):
        rig = Rig()
        scanned_all(rig)
        rig.map.observe_view(0.0, [0.1] * 16, HFOV, 0, door_bearing=0.0)
        self.assertEqual(rig.step(0), (R, [('hold', 'w')]))
        for i, t in enumerate((100, 200, 300)):
            rig.view(t, i + 1, strips=NEAR)
            self.assertEqual(rig.step(t + 10), (R, [('hold', 'w')]))
        self.assertEqual(rig.of('explore_stop'), [])
        self.assertEqual(rig.node.dirs[0], '?')

    def test_thresholds_come_from_the_card(self):
        card = make_card()
        card.data['perception'] = {'depth': {'near_stop': 0.5, 'near_frames': 2}}
        rig = Rig(card=card)
        rig.step(0)
        close = [0.9] * 16
        close[7] = close[8] = 0.4                                            # near 0.6: 0.8에는 못 미치고 0.5는 넘는다
        rig.view(100, 1, strips=close)
        self.assertEqual(rig.step(110), (R, [('hold', 'w')]))                # 1장
        rig.view(200, 2, strips=[0.9] * 16)
        rig.step(210)                                                        # 이어지지 않았다
        rig.view(300, 3, strips=close)
        self.assertEqual(rig.step(310), (R, [('hold', 'w')]))
        rig.view(400, 4, strips=close)
        self.assertEqual(rig.step(410), (R, [('release', 'w')]))             # 2장째

    def test_near_strips_from_the_card_widen_the_center(self):
        card = make_card()
        card.data['perception'] = {'depth': {'near_strips': 4}}
        rig = Rig(card=card)
        rig.step(0)
        rig.view(100, 1, strips=NEAR)                                        # 6번·9번 띠는 멀다: 가운데 4개의 최댓값이 0.9
        self.assertEqual(rig.step(110), (R, [('hold', 'w')]))
        wide = [0.9] * 16
        for i in (6, 7, 8, 9):
            wide[i] = 0.1
        rig.view(200, 2, strips=wide)
        self.assertEqual(rig.step(210), (R, [('release', 'w')]))

    def test_a_turn_resets_the_close_count(self):
        card = make_card()
        card.data['perception'] = {'depth': {'near_frames': 2}}
        rig = Rig(card=card)
        rig.step(0)
        rig.view(100, 1, strips=NEAR)
        rig.step(110)                                                        # 1장째
        rig.set_yaw(30.0)                                                    # 목표 0도와 30도 어긋났다: 돌아서 맞춘다
        self.assertEqual(rig.step(200), (R, [('move', None, -300)]))
        rig.view(400, 2, strips=NEAR)
        self.assertEqual(rig.step(410), (R, [('hold', 'w')]))                # 돌기 전의 1장은 세지 않는다
        rig.view(500, 3, strips=NEAR)
        self.assertEqual(rig.step(510), (R, [('release', 'w')]))

    def test_defaults_when_the_card_has_no_depth_accessor(self):
        rig = Rig(card=SimpleNamespace(control=make_card().control))
        rig.step(0)
        rig.view(100, 1, strips=NEAR)
        self.assertEqual(rig.step(110), (R, [('release', 'w')]))


class DoorSeenTest(unittest.TestCase):
    def door_rig(self, bearing=20.0):
        rig = Rig()
        scanned_all(rig)
        rig.view(0, 1, level=0.1)
        rig.obs(0, door_seen=True, door_bearing=bearing, door_width=0.2, near_wall=0.0)
        return rig

    def test_a_door_seen_event_once_and_the_next_target_is_the_door(self):
        rig = self.door_rig()
        self.assertEqual(rig.step(0), (R, [('move', None, 200)]))            # 문의 방위 20도로 돈다
        events = rig.of('door_seen')
        self.assertEqual(events, [{'node': 0, 'bearing': 20.0, 'width': 0.2}])
        self.assertEqual(set(events[0]), set(EVENT_DATA['door_seen'].split(', ')))
        self.assertTrue(rig.node.door[0])
        self.assertEqual(rig.node.door_at[0], 20.0)
        self.assertEqual(rig.of('explore_target')[0]['dir'], 0)
        rig.view(300, 2, level=0.1)
        rig.obs(300, door_seen=True, door_bearing=0.0, door_width=0.2, near_wall=0.0)
        rig.step(310)
        self.assertEqual(len(rig.of('door_seen')), 1)                        # 같은 칸에서 다시 나지 않는다

    def test_a_door_seen_before_its_view_arrives_is_recorded_with_the_next_view(self):
        rig = Rig()
        scanned_all(rig)
        rig.step(0)
        rig.obs(100, door_seen=True, door_bearing=0.0, door_width=0.3, near_wall=0.0)
        rig.step(110)
        self.assertEqual(rig.of('door_seen'), [])
        rig.view(150, 1, level=0.5)
        rig.step(160)
        self.assertEqual(rig.of('door_seen'), [{'node': 0, 'bearing': 0.0, 'width': 0.3}])

    def test_a_door_seen_with_a_stale_observation_is_ignored(self):
        rig = self.door_rig()
        rig.step(900)
        self.assertEqual(rig.of('door_seen'), [])
        self.assertFalse(any(rig.node.door))


class HaltRestartTest(unittest.TestCase):
    def test_halt_releases_the_key(self):
        rig = Rig()
        rig.step(0)
        rig.leaf.halt(rig.ctx)
        self.assertEqual([(i.kind, i.key) for i in rig.sent], [('hold', 'w'), ('release', 'w')])
        rig.sent.clear()
        rig.leaf.halt(rig.ctx)
        self.assertEqual(rig.sent, [])

    def test_directions_already_seen_are_not_scanned_again_after_restart(self):
        rig = Rig()
        rig.view(0, 1)
        rig.step(0)                                                          # 7·0·1번을 봤고 90도로 도는 중
        self.assertEqual(rig.node.scanned, [True, True, False, False, False, False, False, True])
        rig.leaf.halt(rig.ctx)
        rig.leaf.start(rig.ctx)
        rig.set_yaw(0.0)
        rig.view(200, 2)
        status, sent = rig.step(210)
        self.assertEqual(sent, [('move', None, 900)])                        # 2번부터 이어서(0번은 다시 안 본다)
        self.assertEqual([s['step'] for s in rig.of('scan')], [1, 2])

    def test_the_scan_time_limit_survives_halt_and_restart(self):
        rig = Rig(leaf=ExploreVisual(ms=60_000, hop_ms=60_000))
        rig.turn_applies = False                                             # 돌아도 자세가 안 바뀌어 훑기가 끝나지 않는다
        t = 0
        frame = 1
        while t < 6000:
            rig.view(t, frame)
            frame += 1
            rig.step(t + 10)
            t += 200
        self.assertEqual(rig.of('explore_target'), [])
        rig.view(6000, frame)
        rig.step(6010)                                                       # 훑기를 시작한 10 ms부터 6초가 지났다
        rig.view(6200, frame + 1)
        rig.step(6210)
        self.assertEqual(len(rig.of('explore_target')), 1)
        scans = len(rig.of('scan'))
        rig.leaf.halt(rig.ctx)
        rig.leaf.start(rig.ctx)
        rig.view(6400, frame + 2)
        rig.step(6410)
        self.assertEqual(len(rig.of('scan')), scans)                         # 다시 훑지 않는다
        self.assertEqual(len(rig.of('explore_target')), 2)


class FailureTest(unittest.TestCase):
    def test_two_hop_timeouts_fail(self):
        rig = Rig()
        self.assertEqual(rig.step(0), (R, [('hold', 'w')]))
        self.assertEqual(rig.step(4999), (R, [('hold', 'w')]))
        self.assertEqual(rig.step(5000), (R, [('release', 'w')]))            # 1회: 칸을 막힘으로 적는다
        self.assertEqual(rig.node.dirs[0], BLOCKED)
        self.assertEqual(rig.step(5100)[0], R)                               # 다음 칸을 골라 돈다
        self.assertEqual(rig.step(5200), (R, [('hold', 'w')]))
        self.assertEqual(rig.step(10_100), (F, [('release', 'w')]))          # 2회

    def test_near_wall_stops_are_not_failures(self):
        rig = Rig()
        statuses = []
        for i in range(14):                                                  # 칸 8개가 다 막히기 전까지
            t = i * 100
            rig.obs(t, near_wall=0.9)
            statuses.append(rig.step(t + 10)[0])
        self.assertNotIn(F, statuses)
        self.assertGreaterEqual(len(rig.of('explore_stop')), 3)
        self.assertTrue(all(d['reason'] == 'near_wall' for d in rig.of('explore_stop')))

    def test_bumps_are_not_failures(self):
        rig = Rig()
        statuses = []
        for i in range(10):
            rig.snap['blocked'] = i % 2 == 1
            statuses.append(rig.step(i * 100)[0])
        self.assertNotIn(F, statuses)
        self.assertGreaterEqual(len(rig.of('explore_stop')), 3)

    def test_an_open_hop_resets_the_failure_count(self):
        rig = Rig()
        rig.step(0)
        rig.step(5000)                                                       # 실패 1
        rig.step(5100)
        rig.step(5200)
        rig.snap['pose'] = Pose(0, 0.0, 3.0, 180.0)
        rig.map.update(rig.snap['pose'], False, 6000)
        rig.step(6000)                                                       # 노드를 벗어났다: 완료, 횟수 0
        self.assertEqual(rig.map.node(0).dirs[4], OPEN)
        rig.step(6100)
        self.assertEqual(rig.step(11_000)[0], R)                             # 시간 초과 1회째: FAILURE가 아니다

    def test_success_after_ms_releases_first(self):
        rig = Rig(leaf=make_leaf(ms=1000))
        self.assertEqual(rig.step(0), (R, [('hold', 'w')]))
        self.assertEqual(rig.step(999), (R, [('hold', 'w')]))
        self.assertEqual(rig.step(1000), (S, [('release', 'w')]))

    def test_choose_none_fails(self):
        rig = Rig()
        for k in range(8):
            rig.map.set_dir(0, k, BLOCKED)
        self.assertEqual(rig.step(0), (F, []))

    def test_rejected_hold_fails(self):
        rig = Rig()
        rig.accept = False
        self.assertEqual(rig.step(0), (F, [('hold', 'w')]))

    def test_rejected_turn_fails(self):
        rig = Rig()
        rig.view(0, 1)
        rig.accept = False
        self.assertEqual(rig.step(0), (F, [('move', None, 900)]))


class PreconditionTest(unittest.TestCase):
    def test_missing_map_pose_or_forward_fails_and_sends_nothing(self):
        rig = Rig()
        del rig.services['map']
        self.assertEqual(rig.step(0), (F, []))
        rig = Rig()
        rig.snap['pose'] = None
        self.assertEqual(rig.step(0), (F, []))
        rig = Rig(card=make_card(forward=False))
        self.assertEqual(rig.step(0), (F, []))

    def test_releases_a_held_key_when_the_inputs_disappear(self):
        rig = Rig()
        self.assertEqual(rig.step(0), (R, [('hold', 'w')]))
        rig.snap['pose'] = None
        self.assertEqual(rig.step(100), (F, [('release', 'w')]))

    def test_defaults_when_the_card_has_no_near_wall_accessor(self):
        rig = Rig(card=SimpleNamespace(control=make_card().control))
        rig.step(0)
        rig.obs(100, near_wall=0.7)
        rig.step(110)
        rig.obs(200, near_wall=0.7)
        self.assertEqual(rig.step(210), (R, [('release', 'w')]))


def with_fix(rig, fix_ns, x=None, z=None) -> None:
    """자세를 (x, z)로 두고 fix_ns를 fix_ns로 한다. 인자를 안 주면 위치는 그대로."""
    p = rig.snap['pose']
    rig.snap['pose'] = Pose(0, p.x if x is None else x, p.z if z is None else z, p.yaw, None, fix_ns)


class RelocatedHopTest(unittest.TestCase):
    """hop 중 보정(pose.fix_ns가 바뀜)으로 지금 노드가 바뀐 것은 걸어서 도착한 것이 아니다."""

    def walk_then_jump(self, fixed: bool):
        rig = Rig()
        self.assertEqual(rig.step(0), (R, [('hold', 'w')]))                  # 0번 칸으로 걷는다
        if fixed:
            with_fix(rig, 1, x=3.0, z=0.0)
            rig.map.relocate(rig.snap['pose'], 400 * MS)                     # 보정: 걷지 않고 새 노드 1로 옮겨진다
        else:
            with_fix(rig, 0, x=3.0, z=0.0)
            rig.map.update(rig.snap['pose'], False, 400 * MS)                # 걸어서 새 노드 1로 갔다
        return rig

    def test_relocation_during_a_here_hop_marks_nothing_and_picks_again(self):
        rig = self.walk_then_jump(fixed=True)
        self.assertEqual(rig.node.id, 1)
        status, _ = rig.step(400)                                            # 300 ms 넘게 걸은 뒤
        self.assertEqual(status, R)
        self.assertEqual(rig.map.node(0).dirs[0], '?')                       # 열림도 막힘도 적지 않는다
        self.assertEqual(rig.of('explore_stop'), [])
        self.assertEqual(rig.leaf._fails, 0)
        targets = rig.of('explore_target')
        self.assertEqual(len(targets), 2)                                    # 같은 틱에 새 hop을 골랐다
        self.assertEqual(targets[1]['node'], 1)

    def test_the_same_scene_without_a_fix_marks_the_dir_open(self):
        rig = self.walk_then_jump(fixed=False)
        rig.step(400)
        self.assertEqual(rig.map.node(0).dirs[0], OPEN)

    def test_a_fix_before_a_here_hop_is_chosen_does_not_drop_it(self):
        rig = Rig()
        with_fix(rig, 3)
        rig.step(0)
        with_fix(rig, 3)
        self.assertEqual(rig.step(100), (R, [('hold', 'w')]))                # 고를 때와 같은 fix_ns
        self.assertEqual(len(rig.of('explore_target')), 1)

    def path_rig(self):
        """0번 노드의 칸은 다 알고, 1번 노드에는 모르는 칸이 남아 0 -> 1 path hop을 고르게 한다."""
        rig = Rig()
        with_fix(rig, 0, x=3.0, z=0.0)
        rig.map.update(rig.snap['pose'], False, 0)                           # 새 노드 1
        with_fix(rig, 0, x=0.0, z=0.0)
        rig.map.update(rig.snap['pose'], False, 100 * MS)                    # 0번 노드로 돌아왔다
        for k in range(8):
            rig.map.set_dir(0, k, BLOCKED)
        self.assertEqual(rig.node.id, 0)
        rig.step(100)
        self.assertEqual((rig.of('explore_target')[0]['mode'], rig.of('explore_target')[0]['node']), ('path', 1))
        rig.leaf._fails = 1                                                  # 도착으로 세면 0이 된다
        self.edges = []
        rig.map.fail_edge = lambda a, b, now: self.edges.append((a, b))
        return rig

    def test_relocation_into_the_goal_node_of_a_path_hop_is_not_an_arrival(self):
        rig = self.path_rig()
        with_fix(rig, 1, x=3.0, z=0.0)
        rig.map.relocate(rig.snap['pose'], 400 * MS)                         # 보정으로 목표 노드 1에 들어갔다
        self.assertEqual(rig.node.id, 1)
        rig.step(400)
        self.assertEqual(rig.leaf._fails, 1)                                 # 도착(_done)이 아니라 버렸다: 횟수를 건드리지 않는다
        self.assertEqual(self.edges, [])
        self.assertEqual(rig.of('explore_stop'), [])
        self.assertEqual(len(rig.of('explore_target')), 2)
        self.assertEqual(rig.of('explore_target')[1]['mode'], 'here')

    def test_walking_into_the_goal_node_of_a_path_hop_is_an_arrival(self):
        rig = self.path_rig()
        with_fix(rig, 0, x=3.0, z=0.0)
        rig.map.update(rig.snap['pose'], False, 400 * MS)
        self.assertEqual(rig.node.id, 1)
        rig.step(400)
        self.assertEqual(rig.leaf._fails, 0)
        self.assertEqual(self.edges, [])

    def test_a_fix_while_no_hop_is_running_changes_nothing(self):
        rig = Rig()
        rig.view(0, 1)
        self.assertEqual(rig.step(0), (R, [('move', None, 900)]))            # 훑는 중: hop이 없다
        with_fix(rig, 5)
        rig.view(200, 2)
        self.assertEqual(rig.step(210), (R, [('move', None, 900)]))
        rig.view(400, 3)
        rig.step(410)
        with_fix(rig, 7)
        rig.view(600, 4)
        rig.step(610)                                                        # 훑기가 끝나 hop을 고른다
        self.assertEqual(len(rig.of('explore_target')), 1)
        with_fix(rig, 7)                                                     # (Rig의 회전이 fix_ns를 0으로 되돌렸을 수 있다)
        rig.step(700)
        self.assertEqual(len(rig.of('explore_target')), 1)                   # 고를 때의 fix_ns라 버리지 않는다
        self.assertEqual(rig.of('explore_stop'), [])


if __name__ == '__main__':
    unittest.main()
