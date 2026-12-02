"""표지 기억 잎 시험: cue_seen, landmark_known, ApproachCue, GoToLandmark.

test_explore_visual.py의 Rig(실제 SpatialMap, 가짜 ctx, 가짜 Actuator)를 그대로 쓴다. 가짜 Actuator는 보낸 시점 이동을
자세의 yaw에 바로 반영한다(units_per_degree 10). GoToLandmark 시험은 SpatialMap.choose_toward가 있어야 돈다(가짜로 대신하지 않는다).
"""
import ast
import inspect
import unittest
from types import SimpleNamespace

from agent.bt.registry import Registry
from agent.contracts import EVENT_DATA, Pose, Status
from agent.runtime import landmark_leaves
from agent.runtime.landmark_leaves import (ApproachCue, GoToLandmark, cue_seen, landmark_known,
                                           register_landmark_leaves)
from agent.tests.simgame import sim_card
from agent.tests.test_explore_visual import MS, UNITS, Rig, with_fix
from agent.world.gamecard import GameCard
from agent.world.landmarks import LandmarkConfig, LandmarkMemory
from agent.world.spatial import BLOCKED, OPEN

S, F, R = Status.SUCCESS, Status.FAILURE, Status.RUNNING
KIND = 'exit'


def make_walk_card(walk=4.0, forward=True) -> GameCard:
    data = sim_card()
    data['controls']['look'] = {'units_per_degree': UNITS}
    data['map'] = {'pose_source': 'odometry', 'walk_mps': walk}
    card = GameCard.from_dict(data)
    if not forward:
        del card.data['controls']['forward']
    return card


def put_cue(rig, t_ms, heading=0.0, dist=5.0) -> None:
    rig.snap['cues'] = {KIND: {'t_ns': int(t_ms * MS), 'x': 0.0, 'z': 0.0, 'dist': dist, 'heading': heading,
                               'u': 0.0, 'v': 0.0, 'area': 0.1}}


def cond_ctx(now_ms, cues=None, landmarks=None) -> SimpleNamespace:
    services = {} if landmarks is None else {'landmarks': landmarks}
    return SimpleNamespace(now_ns=int(now_ms * MS), snap={'cues': cues} if cues is not None else {},
                           services=services)


def memory(frames=1, config_frames=1, x=0.0, z=30.0) -> LandmarkMemory:
    lms = LandmarkMemory(LandmarkConfig(confirm_frames=config_frames))
    for i in range(frames):
        lms.observe(KIND, i, x, z, 5.0)
    return lms


# ---------------------------------------------------------------- 조건

class ConditionTest(unittest.TestCase):
    def cue(self, t_ms):
        return {KIND: {'t_ns': int(t_ms * MS), 'heading': 0.0}}

    def test_cue_seen_fresh_old_and_missing(self):
        self.assertTrue(cue_seen(cond_ctx(1000, self.cue(0)), KIND))             # 정확히 1000 ms
        self.assertFalse(cue_seen(cond_ctx(1001, self.cue(0)), KIND))
        self.assertFalse(cue_seen(cond_ctx(0, {}), KIND))
        self.assertFalse(cue_seen(cond_ctx(0), KIND))                            # cues 자체가 없다
        self.assertFalse(cue_seen(cond_ctx(0, self.cue(0)), 'terminal'))

    def test_cue_seen_max_age_ms(self):
        self.assertTrue(cue_seen(cond_ctx(300, self.cue(0)), KIND, max_age_ms=300))
        self.assertFalse(cue_seen(cond_ctx(301, self.cue(0)), KIND, max_age_ms=300))

    def test_landmark_known_needs_a_confirmed_landmark(self):
        lms = memory(frames=2, config_frames=3)
        self.assertFalse(landmark_known(cond_ctx(10, landmarks=lms), KIND))      # 확정 전
        lms.observe(KIND, 5, 0.0, 30.0, 5.0)
        self.assertTrue(landmark_known(cond_ctx(10, landmarks=lms), KIND))
        self.assertFalse(landmark_known(cond_ctx(10, landmarks=lms), 'terminal'))

    def test_landmark_known_is_false_during_the_rest_and_true_after(self):
        lms = memory()
        lms.refute(KIND, 100 * MS)                                               # 30초 쉰다
        self.assertFalse(landmark_known(cond_ctx(100, landmarks=lms), KIND))
        self.assertFalse(landmark_known(cond_ctx(30_099, landmarks=lms), KIND))
        self.assertTrue(landmark_known(cond_ctx(30_100, landmarks=lms), KIND))

    def test_landmark_known_without_the_service_is_false(self):
        self.assertFalse(landmark_known(cond_ctx(0), KIND))


# ---------------------------------------------------------------- ApproachCue

def approach_rig(card=None, **kw) -> Rig:
    rig = Rig(leaf=ApproachCue(KIND, **kw), card=card or make_walk_card())
    rig.snap['cues'] = {}
    return rig


class ApproachTurnTest(unittest.TestCase):
    def test_turns_toward_a_cue_outside_the_tolerance_then_walks(self):
        rig = approach_rig()
        put_cue(rig, 0, heading=30.0)
        self.assertEqual(rig.step(0), (R, [('move', None, 300)]))                # 오른쪽(+)으로 30도
        self.assertEqual(rig.step(100), (R, [('hold', 'w')]))                    # 돌았으니 걷는다
        self.assertEqual(rig.sent[0].tag, 'forward')

    def test_turns_left_with_a_negative_sign(self):
        rig = approach_rig()
        put_cue(rig, 0, heading=330.0)
        self.assertEqual(rig.step(0), (R, [('move', None, -300)]))

    def test_the_turn_intent_is_a_look(self):
        rig = approach_rig()
        put_cue(rig, 0, heading=30.0)
        rig.step(0)
        self.assertEqual((rig.sent[0].kind, rig.sent[0].tag, rig.sent[0].dy), ('move', 'look', 0))

    def test_inside_the_tolerance_walks_straight(self):
        rig = approach_rig()
        put_cue(rig, 0, heading=8.0)                                             # 8도는 tol_deg 이하
        self.assertEqual(rig.step(0), (R, [('hold', 'w')]))
        rig = approach_rig()
        put_cue(rig, 0, heading=9.0)
        self.assertEqual(rig.step(0), (R, [('move', None, 90)]))

    def test_a_large_turn_while_walking_releases_first(self):
        rig = approach_rig()
        put_cue(rig, 0, heading=0.0)
        self.assertEqual(rig.step(0), (R, [('hold', 'w')]))
        put_cue(rig, 100, heading=90.0)
        self.assertEqual(rig.step(110), (R, [('release', 'w')]))
        self.assertEqual(rig.step(120), (R, [('move', None, 900)]))


class ApproachLostTest(unittest.TestCase):
    def test_walks_the_last_distance_plus_extra_after_the_cue_is_lost(self):
        rig = approach_rig()
        put_cue(rig, 0, heading=0.0, dist=6.0)                                   # (6 + 0.6) / 4 = 1.65초
        self.assertEqual(rig.step(0), (R, [('hold', 'w')]))
        self.assertEqual(rig.step(1000), (R, [('hold', 'w')]))                   # 아직 신선하다(1000 ms)
        self.assertEqual(rig.step(1001), (R, [('hold', 'w')]))                   # 잃었다: 더 걷는다
        self.assertEqual(rig.step(1648), (R, [('hold', 'w')]))
        self.assertEqual(rig.step(1651), (F, [('release', 'w')]))                # 마지막 프레임부터 1650 ms

    def test_the_last_seen_distance_is_the_one_used(self):
        rig = approach_rig()
        put_cue(rig, 0, dist=6.0)
        rig.step(0)
        put_cue(rig, 300, dist=2.0)                                              # 더 가까이서 다시 봤다: (2 + 0.6) / 4 = 650 ms
        self.assertEqual(rig.step(310), (R, [('hold', 'w')]))
        self.assertEqual(rig.step(1300), (R, [('hold', 'w')]))                   # 이 프레임은 1300 ms까지 신선하다
        self.assertEqual(rig.step(1301), (F, [('release', 'w')]))                # 잃은 뒤 650 ms가 이미 지났다(처음 거리 6 m였다면 1950 ms까지 걷는다)

    def test_the_walk_time_uses_the_cards_walk_mps(self):
        rig = approach_rig(card=make_walk_card(walk=2.0))                        # (6 + 0.6) / 2 = 3.3초
        put_cue(rig, 0, dist=6.0)
        rig.step(0)
        self.assertEqual(rig.step(3298)[0], R)
        self.assertEqual(rig.step(3302)[0], F)

    def test_a_cue_that_comes_back_resumes_the_approach(self):
        rig = approach_rig()
        put_cue(rig, 0, heading=0.0, dist=6.0)
        rig.step(0)
        rig.step(1100)                                                           # 잃었다
        put_cue(rig, 1200, heading=30.0, dist=5.0)
        self.assertEqual(rig.step(1210), (R, [('move', None, 300)]))             # 다시 보인 방위로 돈다

    def test_never_having_seen_a_fresh_cue_fails_at_once(self):
        rig = approach_rig()
        self.assertEqual(rig.step(0), (F, []))                                   # 단서가 없다
        rig = approach_rig()
        put_cue(rig, 0)
        self.assertEqual(rig.step(1100), (F, []))                                # 있어도 첫 틱에 이미 낡았다(1000 ms 넘음)

    def test_the_default_freshness_equals_the_trees_cue_seen_age(self):
        self.assertEqual(ApproachCue(KIND).fresh_ms, landmark_leaves.CUE_FRESH_MS)
        rig = approach_rig()
        put_cue(rig, 0, heading=0.0)
        self.assertEqual(rig.step(700), (R, [('hold', 'w')]))                    # 나이 700 ms: FAILURE가 아니라 걷는다
        rig = approach_rig()
        put_cue(rig, 0, heading=30.0)
        self.assertEqual(rig.step(700), (R, [('move', None, 300)]))              # 돈다
        rig = approach_rig()
        put_cue(rig, 0)
        self.assertEqual(rig.step(1000)[0], R)                                   # 경계: 1000 ms는 신선하다
        rig = approach_rig()
        put_cue(rig, 0)
        self.assertEqual(rig.step(1100), (F, []))                                # 나이 1100 ms: 본 적 없음


class ApproachStopTest(unittest.TestCase):
    def test_a_new_block_fails_and_releases(self):
        rig = approach_rig()
        put_cue(rig, 0)
        rig.step(0)
        rig.snap['blocked'] = True
        put_cue(rig, 100)
        self.assertEqual(rig.step(100), (F, [('release', 'w')]))

    def test_blocked_already_at_the_start_is_not_a_new_block(self):
        rig = approach_rig()
        rig.snap['blocked'] = True
        rig.leaf.start(rig.ctx)
        put_cue(rig, 0)
        self.assertEqual(rig.step(0), (R, [('hold', 'w')]))
        self.assertEqual(rig.step(100), (R, [('hold', 'w')]))

    def test_the_time_limit_fails_and_releases(self):
        rig = approach_rig(ms=1000)
        for t in (0, 500, 999):
            put_cue(rig, t)
            self.assertEqual(rig.step(t), (R, [('hold', 'w')]))
        put_cue(rig, 1000)
        self.assertEqual(rig.step(1000), (F, [('release', 'w')]))

    def test_halt_releases_once(self):
        rig = approach_rig()
        put_cue(rig, 0)
        rig.step(0)
        rig.sent.clear()
        rig.leaf.halt(rig.ctx)
        self.assertEqual([(i.kind, i.key) for i in rig.sent], [('release', 'w')])
        rig.sent.clear()
        rig.leaf.halt(rig.ctx)
        self.assertEqual(rig.sent, [])

    def test_a_rejected_hold_fails(self):
        rig = approach_rig()
        put_cue(rig, 0)
        rig.accept = False
        self.assertEqual(rig.step(0), (F, [('hold', 'w')]))

    def test_a_rejected_turn_fails(self):
        rig = approach_rig()
        put_cue(rig, 0, heading=90.0)
        rig.accept = False
        self.assertEqual(rig.step(0), (F, [('move', None, 900)]))

    def test_missing_pose_or_forward_fails_and_sends_nothing(self):
        rig = approach_rig()
        put_cue(rig, 0)
        rig.snap['pose'] = None
        self.assertEqual(rig.step(0), (F, []))
        rig = approach_rig(card=make_walk_card(forward=False))
        put_cue(rig, 0)
        self.assertEqual(rig.step(0), (F, []))

    def test_no_events(self):
        rig = approach_rig()
        put_cue(rig, 0)
        rig.step(0)
        rig.step(2000)
        self.assertEqual(rig.events, [])


# ---------------------------------------------------------------- GoToLandmark

def make_goto(**kw) -> GoToLandmark:
    return GoToLandmark(KIND, **{'view_wait_ms': 0, **kw})


class GRig(Rig):
    """Rig에 표지 기억(확정된 표지 하나)과 cues를 더한다. 표지는 기본으로 (0, 30)에 있고 자세는 (0, 0)이다."""

    def __init__(self, leaf=None, lm=(0.0, 30.0)) -> None:
        super().__init__(leaf=leaf or make_goto(), card=make_walk_card())
        self.lms = memory(x=lm[0], z=lm[1]) if lm is not None else LandmarkMemory()
        self.services['landmarks'] = self.lms
        self.snap['cues'] = {}

    def last_end(self):
        return self.of('goto_end')[-1]


def spy_choose_toward(rig, answer=None):
    """choose_toward를 부르는 것을 적는다. answer(avoid, orig_result)가 있으면 그 값으로 바꿔 돌려준다."""
    calls = []
    orig = rig.map.choose_toward

    def wrapped(*args, **kw):
        calls.append(kw.get('avoid'))
        got = orig(*args, **kw)
        return answer(kw.get('avoid'), got) if answer is not None else got

    rig.map.choose_toward = wrapped
    return calls


def spy_choose(rig):
    """평소 고르기(SpatialMap.choose)가 돌려준 목표를 적는다."""
    got = []
    orig = rig.map.choose

    def wrapped(*args, **kw):
        t = orig(*args, **kw)
        got.append(t)
        return t

    rig.map.choose = wrapped
    return got


def target_event(t) -> dict:
    """목표 t가 explore_target 사건으로 나올 때의 데이터."""
    return {'mode': t.mode, 'node': t.node, 'dir': t.dir, 'goal': t.goal}


class GoToStartTest(unittest.TestCase):
    def test_without_a_landmark_it_fails_and_emits_nothing(self):
        rig = GRig(lm=None)
        self.assertEqual(rig.step(0), (F, []))
        self.assertEqual(rig.events, [])
        del rig.services['landmarks']                                            # 표지를 쓰지 않는 구성
        self.assertEqual(rig.step(100), (F, []))
        self.assertEqual(rig.events, [])

    def test_an_unconfirmed_landmark_does_not_start(self):
        rig = GRig(lm=None)
        rig.lms = rig.services['landmarks'] = memory(frames=1, config_frames=3)
        self.assertEqual(rig.step(0), (F, []))
        self.assertEqual(rig.events, [])

    def test_start_emits_goto_start_once_with_the_landmark_and_the_view_from_here(self):
        rig = GRig(lm=(0.0, 30.0))
        for t in (0, 100, 200):
            self.assertEqual(rig.step(t)[0], R)
        starts = rig.of('goto_start')
        self.assertEqual(starts, [{'kind': KIND, 'x': 0.0, 'z': 30.0, 'dist': 30.0, 'heading': 0.0}])
        self.assertEqual(set(starts[0]), set(EVENT_DATA['goto_start'].split(', ')))

    def test_goto_start_heading_is_the_bearing_to_the_landmark(self):
        rig = GRig(lm=(30.0, 0.0))
        rig.step(0)
        start = rig.of('goto_start')[0]
        self.assertEqual((start['dist'], start['heading']), (30.0, 90.0))


def open_cells(rig, *cells):
    """지금 노드의 칸들을 걸어 본 칸(OPEN)으로 적는다. 화면 정보가 없는 새 노드에는 choose_toward의 후보가 없다."""
    for k in cells:
        rig.map.set_dir(rig.node.id, k, OPEN)


class GoToChooseTest(unittest.TestCase):
    def test_the_first_target_is_the_choose_toward_cell(self):
        rig = GRig()
        open_cells(rig, 0, 2)
        want = rig.map.choose_toward(rig.snap['pose'], 0.0, 30.0, 0, avoid=frozenset())
        rig.step(0)
        self.assertEqual(rig.of('explore_target'), [{'mode': want.mode, 'node': want.node,
                                                       'dir': want.dir, 'goal': want.goal}])

    def test_a_cell_already_picked_is_avoided_the_next_time(self):
        rig = GRig()
        open_cells(rig, 0, 2)
        calls = spy_choose_toward(rig)
        rig.step(0)
        first = rig.of('explore_target')[0]
        with_fix(rig, 1)                                                         # 보정: hop을 버리고 같은 틱에 다시 고른다
        rig.step(100)
        second = rig.of('explore_target')[1]
        self.assertEqual(calls[0], frozenset())
        self.assertIn((first['node'], first['dir']), calls[1])
        self.assertNotEqual((second['node'], second['dir']), (first['node'], first['dir']))

    def test_the_cell_straight_back_is_avoided_first_and_freed_only_for_the_second_query(self):
        rig = GRig()
        calls = spy_choose_toward(rig)
        usual = spy_choose(rig)
        rig.step(0)                                                              # 노드 0에서 hop
        first = rig.of('explore_target')[0]
        with_fix(rig, 0, x=3.0, z=0.0)
        rig.map.update(rig.snap['pose'], False, 400 * MS)                        # 오른쪽(90도)으로 걸어 새 노드 1
        self.assertEqual(rig.node.id, 1)
        rig.step(400)
        self.assertEqual(len(calls), 3)                                          # 노드 0에서 한 번, 도착 노드에서 두 번
        self.assertIn((1, 6), calls[1])                                          # 90도로 왔으니 되돌아가는 칸은 270도(6번).
        self.assertEqual(calls[2], frozenset({(first['node'], first['dir'])}))   # 두 번째는 되돌아가는 칸만 빠진 그때의 _picked다
        self.assertNotIn(frozenset(), calls[1:])                                 # avoid를 통째로 비워 다시 묻지 않는다
        self.assertEqual(len(usual), 1)                                          # 평소 고르기는 노드 0에서만 불렸다
        self.assertEqual(rig.of('explore_target')[-1], {'mode': 'here', 'node': 1, 'dir': 6, 'goal': 1})   # 풀어 준 칸을 고른다

    def test_it_falls_to_the_usual_choice_instead_of_asking_again_without_avoid(self):
        rig = GRig()
        open_cells(rig, 0, 2)
        calls = spy_choose_toward(rig, answer=lambda avoid, got: None if avoid else got)
        usual = spy_choose(rig)
        rig.step(0)
        first = rig.of('explore_target')[0]
        with_fix(rig, 1)
        rig.step(100)
        self.assertEqual(len(calls), 2)
        self.assertNotIn(frozenset(), calls[1:])                                 # 처음 호출만 아직 고른 칸이 없어 빈 avoid다
        self.assertIn((first['node'], first['dir']), calls[1])
        second = rig.of('explore_target')[1]
        self.assertEqual(second, target_event(usual[-1]))                        # 평소 고르기가 준 목표다
        self.assertNotEqual((second['node'], second['dir']), (first['node'], first['dir']))

    def test_the_same_cell_is_not_chosen_toward_the_landmark_twice_in_one_try(self):
        rig = GRig()
        open_cells(rig, 0)                                                       # 표지(0, 30) 쪽 후보는 걸어 본 0번 칸 하나뿐
        toward, usual = [], spy_choose(rig)
        orig = rig.map.choose_toward

        def wrapped(*args, **kw):
            got = orig(*args, **kw)
            if got is not None:
                toward.append((got.node, got.dir))
            return got

        rig.map.choose_toward = wrapped
        for i in range(5):                                                       # hop을 내고 버리고(보정) 같은 노드에서 다시 고른다
            rig.step(i * 100)
            with_fix(rig, i + 1)
        # 고치기 전에는 0번 칸을 avoid로 거른 choose_toward가 None이면 avoid를 비워 다시 물어 0번 칸이 또 나왔다.
        self.assertEqual(toward, [(0, 0)])
        targets = rig.of('explore_target')
        self.assertEqual(len(targets), 5)
        self.assertEqual(targets[0], {'mode': 'here', 'node': 0, 'dir': 0, 'goal': 0})
        self.assertEqual(targets[1:], [target_event(t) for t in usual])          # 나머지는 모두 평소 고르기의 목표다
        self.assertNotIn(0, [t['dir'] for t in targets[1:]])

    def test_it_walks_out_of_a_dead_end_through_the_cell_straight_back(self):
        rig = GRig()
        open_cells(rig, 0)
        for k in range(1, 8):
            rig.map.set_dir(0, k, BLOCKED)                                       # 노드 0에서 갈 곳은 표지 쪽 0번 칸 하나
        calls = spy_choose_toward(rig)
        usual = spy_choose(rig)
        rig.step(0)                                                              # 0번 칸으로 hop
        with_fix(rig, 0, x=0.0, z=3.0)
        rig.map.update(rig.snap['pose'], False, 400 * MS)                        # +z로 걸어 새 노드 1(도착한 칸은 4번, OPEN)
        self.assertEqual(rig.node.id, 1)
        for k in range(8):
            if rig.node.dirs[k] != OPEN:
                rig.map.set_dir(1, k, BLOCKED)                                   # 막다른 곳: 나머지는 모두 벽
        self.assertEqual(rig.node.dirs_text(), 'xxxxoxxx')
        status, _ = rig.step(400)
        self.assertEqual(status, R)
        self.assertEqual(len(calls), 3)
        self.assertEqual(calls[0], frozenset())
        self.assertIn((1, 4), calls[1])                                          # 되돌아가는 칸을 피하면 갈 칸이 없다
        self.assertEqual(calls[2], frozenset({(0, 0)}))                          # 되돌아가는 칸만 풀어 다시 묻는다
        self.assertEqual(usual, [])                                              # 평소 고르기까지 내려가지 않는다
        self.assertEqual(rig.of('explore_target')[-1], {'mode': 'here', 'node': 1, 'dir': 4, 'goal': 1})
        self.assertEqual(rig.of('goto_end'), [])
        self.assertEqual(rig.of('landmark_refuted'), [])

    def test_an_open_cell_that_ended_at_a_wall_stop_is_not_chosen_toward_the_landmark_again(self):
        rig = GRig()
        open_cells(rig, 0)                                                       # 표지 쪽 후보는 걸어 본 0번 칸 하나뿐
        toward, usual = [], spy_choose(rig)
        orig = rig.map.choose_toward

        def wrapped(*args, **kw):
            got = orig(*args, **kw)
            if got is not None:
                toward.append((got.node, got.dir))
            return got

        rig.map.choose_toward = wrapped
        self.assertEqual(rig.step(0), (R, [('hold', 'w')]))                      # 0번 칸으로 걷는다
        rig.obs(100, near_wall=0.8)
        rig.step(110)
        rig.obs(200, near_wall=0.8)                                              # view가 없어 값싼 near_wall이 2번 이어지면 멈춘다
        self.assertEqual(rig.step(210), (R, [('release', 'w')]))
        self.assertEqual(rig.of('explore_stop'), [{'node': 0, 'reason': 'near_wall'}])
        self.assertEqual(rig.map.node(0).dirs[0], OPEN)                          # set_dir은 모르는 칸만 바꾼다: 막힘으로 적히지 않는다
        rig.step(220)                                                            # 멈춘 칸을 또 고르던 곳(실행에서 0.1초마다 되풀이)
        for i in range(1, 5):
            with_fix(rig, i)                                                     # 이어서 hop을 버리고 다시 고른다
            rig.step(220 + i * 100)
        self.assertEqual(toward, [(0, 0)])                                       # 표지 쪽 고르기로는 그 칸이 한 번뿐이다
        targets = rig.of('explore_target')
        self.assertEqual(len(targets), 6)
        self.assertEqual(targets[0], {'mode': 'here', 'node': 0, 'dir': 0, 'goal': 0})
        self.assertEqual(targets[1:], [target_event(t) for t in usual])          # 멈춘 뒤는 모두 평소 고르기의 목표다
        self.assertNotIn(0, [t['dir'] for t in targets[1:]])

    def test_it_falls_back_to_the_usual_choice_when_choose_toward_has_nothing(self):
        rig = GRig()
        spy_choose_toward(rig, answer=lambda avoid, got: None)
        want = rig.map.choose(rig.snap['pose'], 0)
        rig.step(0)
        self.assertEqual(rig.of('explore_target'), [{'mode': want.mode, 'node': want.node,
                                                       'dir': want.dir, 'goal': want.goal}])

    def test_a_fix_during_a_hop_drops_it_and_marks_nothing(self):
        rig = GRig()
        rig.step(0)
        first = rig.of('explore_target')[0]
        with_fix(rig, 1, x=3.0, z=0.0)
        rig.map.relocate(rig.snap['pose'], 400 * MS)                             # 걷지 않고 새 노드 1로 옮겨졌다
        status, _ = rig.step(400)
        self.assertEqual(status, R)
        self.assertEqual(rig.map.node(0).dirs[first['dir']], '?')
        self.assertEqual(rig.of('explore_stop'), [])
        self.assertEqual(len(rig.of('explore_target')), 2)
        self.assertEqual(rig.of('explore_target')[1]['node'], 1)


class GoToArriveTest(unittest.TestCase):
    def test_inside_the_arrive_distance_it_releases_and_looks_around_by_90_degrees(self):
        rig = GRig(lm=(0.0, 30.0))
        rig.step(0)
        rig.leaf._pressed = 'w'                                                  # 걷는 중이었다
        rig.snap['pose'] = Pose(0, 0.0, 26.0, 0.0)                               # 표지까지 4.0 m
        self.assertEqual(rig.step(100), (R, [('release', 'w')]))
        self.assertIsNone(rig.leaf._hop)
        self.assertEqual(rig.step(899), (R, []))                                 # 한 방향에 800 ms 머문다
        self.assertEqual(rig.step(900), (R, [('move', None, 900)]))
        self.assertEqual(rig.step(1700), (R, [('move', None, 900)]))
        self.assertEqual(rig.step(2500), (R, [('move', None, 900)]))
        self.assertEqual(rig.of('goto_end'), [])

    def test_outside_the_arrive_distance_it_keeps_walking(self):
        rig = GRig(lm=(0.0, 30.0))
        rig.step(0)
        rig.snap['pose'] = Pose(0, 0.0, 25.9, 0.0)                               # 4.1 m
        status, sent = rig.step(100)
        self.assertEqual(status, R)
        self.assertNotIn(('move', None, 900), sent)
        self.assertEqual(rig.leaf._looking, False)

    def test_a_cue_while_looking_arrives_with_success(self):
        rig = GRig(lm=(0.0, 3.0))
        self.assertEqual(rig.step(0), (R, []))
        put_cue(rig, 700)
        self.assertEqual(rig.step(710), (S, []))
        self.assertEqual(rig.of('goto_end'), [{'kind': KIND, 'result': 'arrived', 'ms': 710.0, 'dist': 3.0}])
        self.assertEqual(rig.lms.get(KIND).refutes, 0)

    def test_no_cue_after_one_full_look_refutes_and_fails(self):
        rig = GRig(lm=(0.0, 3.0))
        self.assertEqual(rig.step(0), (R, []))
        for t in (800, 1600, 2400):
            self.assertEqual(rig.step(t), (R, [('move', None, 900)]))
        self.assertEqual(rig.step(3199), (R, []))
        self.assertEqual(rig.step(3200), (F, []))                                # 네 방향을 다 봤다
        self.assertEqual(rig.lms.get(KIND).refutes, 1)
        self.assertIsNone(rig.lms.best(KIND, 3200 * MS))
        refuted = rig.of('landmark_refuted')
        self.assertEqual(refuted, [{'kind': KIND, 'refutes': 1, 'retry_ms': 30_000.0}])
        self.assertEqual(set(refuted[0]), set(EVENT_DATA['landmark_refuted'].split(', ')))
        end = rig.last_end()
        self.assertEqual((end['result'], end['ms'], end['dist']), ('no_cue', 3200.0, 3.0))
        self.assertEqual(len(rig.of('goto_end')), 1)

    def test_a_cue_after_the_last_turn_still_arrives(self):
        rig = GRig(lm=(0.0, 3.0))
        for t in (0, 800, 1600, 2400):
            rig.step(t)
        put_cue(rig, 3100)
        self.assertEqual(rig.step(3110)[0], S)
        self.assertEqual(rig.of('landmark_refuted'), [])

    def test_a_rejected_look_fails(self):
        rig = GRig(lm=(0.0, 3.0))
        rig.step(0)
        rig.accept = False
        self.assertEqual(rig.step(800), (F, [('move', None, 900)]))
        self.assertEqual(rig.last_end()['result'], 'failed')
        self.assertEqual(rig.lms.get(KIND).refutes, 0)                           # 입력 거부는 표지 탓이 아니다
        self.assertEqual(rig.of('landmark_refuted'), [])


class GoToCueWhileWalkingTest(unittest.TestCase):
    def test_a_fresh_cue_while_walking_ends_with_arrived(self):
        rig = GRig()
        rig.step(0)
        rig.leaf._pressed = 'w'
        put_cue(rig, 100)
        self.assertEqual(rig.step(110), (S, [('release', 'w')]))
        end = rig.last_end()
        self.assertEqual((end['result'], end['ms'], end['dist']), ('arrived', 110.0, 30.0))

    def test_a_cue_exactly_1000_ms_old_counts_and_older_does_not(self):
        rig = GRig()
        put_cue(rig, 0)
        self.assertEqual(rig.step(1000)[0], S)
        rig = GRig()
        put_cue(rig, 0)
        self.assertEqual(rig.step(1001)[0], R)


class GoToEndTest(unittest.TestCase):
    def test_the_time_limit_is_a_timeout(self):
        rig = GRig(leaf=make_goto(ms=1000))
        rig.step(0)
        rig.leaf._pressed = 'w'
        self.assertEqual(rig.step(999)[0], R)
        self.assertEqual(rig.step(1000), (F, [('release', 'w')]))
        end = rig.last_end()
        self.assertEqual((end['result'], end['ms']), ('timeout', 1000.0))

    def assert_refuted_before_end(self, rig, result, now_ms) -> None:
        """refute가 한 번 불렸고 landmark_refuted가 goto_end(result) 앞에 한 번 나왔다. 30초 동안 표지가 쉰다."""
        self.assertEqual(rig.lms.get(KIND).refutes, 1)
        self.assertEqual(rig.of('landmark_refuted'), [{'kind': KIND, 'refutes': 1, 'retry_ms': 30_000.0}])
        kinds = [k for _, k, _ in rig.events]
        self.assertEqual(kinds.count('goto_end'), 1)
        self.assertLess(kinds.index('landmark_refuted'), kinds.index('goto_end'))
        self.assertEqual(rig.last_end()['result'], result)
        self.assertFalse(landmark_known(cond_ctx(now_ms, landmarks=rig.lms), KIND))
        self.assertFalse(landmark_known(cond_ctx(now_ms + 29_999, landmarks=rig.lms), KIND))
        self.assertTrue(landmark_known(cond_ctx(now_ms + 30_000, landmarks=rig.lms), KIND))

    def assert_not_refuted(self, rig, result) -> None:
        self.assertEqual(rig.lms.get(KIND).refutes, 0)
        self.assertEqual(rig.of('landmark_refuted'), [])
        self.assertEqual(rig.last_end()['result'], result)

    def test_a_timeout_refutes_the_landmark_before_goto_end(self):
        rig = GRig(leaf=make_goto(ms=1000))
        rig.step(0)
        self.assertEqual(rig.step(1000)[0], F)
        self.assert_refuted_before_end(rig, 'timeout', 1000)

    def test_refuting_a_seeded_landmark_forgets_it_and_reports_no_backoff(self):
        rig = GRig(leaf=make_goto(ms=1000), lm=None)
        rig.lms.seed(KIND, 0.0, 30.0, 5)                                         # 지난 실행의 표지. frames가 확정 문턱 이상
        rig.step(0)
        self.assertEqual(rig.step(1000)[0], F)
        self.assertEqual(rig.of('landmark_refuted'), [{'kind': KIND, 'refutes': 1, 'retry_ms': 0.0}])
        kinds = [k for _, k, _ in rig.events]
        self.assertEqual(kinds.count('goto_end'), 1)
        self.assertLess(kinds.index('landmark_refuted'), kinds.index('goto_end'))
        self.assertEqual(rig.last_end()['result'], 'timeout')
        self.assertIsNone(rig.lms.get(KIND))
        self.assertFalse(landmark_known(cond_ctx(1000, landmarks=rig.lms), KIND))
        self.assertFalse(landmark_known(cond_ctx(1000 + 30_000, landmarks=rig.lms), KIND))

    def test_a_success_from_the_explore_leaf_itself_is_a_timeout(self):
        rig = GRig(leaf=make_goto(ms=1000))                                      # start가 0, 첫 tick이 500: 탐색 잎이 먼저 찬다
        rig.step(500)
        status, _ = rig.step(1000)
        self.assertEqual(status, F)
        end = rig.last_end()
        self.assertEqual((end['result'], end['ms']), ('timeout', 500.0))

    def test_a_success_from_the_explore_leaf_itself_also_refutes(self):
        rig = GRig(leaf=make_goto(ms=1000))
        rig.step(500)
        self.assertEqual(rig.step(1000)[0], F)
        self.assert_refuted_before_end(rig, 'timeout', 1000)

    def test_two_hop_timeouts_end_with_failed(self):
        rig = GRig()
        status = R
        for i in range(400):
            status, _ = rig.step(i * 100)
            if status is not R:
                break
        self.assertEqual(status, F)
        self.assertEqual(rig.last_end()['result'], 'failed')
        self.assertEqual(len(rig.of('goto_end')), 1)

    def test_consecutive_hop_failures_refute_the_landmark_before_goto_end(self):
        rig = GRig()
        for i in range(400):
            status, _ = rig.step(i * 100)
            if status is not R:
                break
        self.assertEqual(status, F)
        self.assert_refuted_before_end(rig, 'failed', i * 100)

    def test_nothing_left_to_choose_even_by_the_usual_choice_ends_with_failed_and_refutes(self):
        rig = GRig()
        open_cells(rig, 0)
        for k in range(1, 8):
            rig.map.set_dir(0, k, BLOCKED)                                       # 갈 칸은 0번 하나
        usual = spy_choose(rig)
        rig.step(0)                                                              # 0번 칸으로 hop
        with_fix(rig, 1)                                                         # 보정: hop을 버리고 다시 고른다
        status, _ = rig.step(100)                                                # 0번은 이미 골랐고 평소 고르기도 고를 칸이 없다
        self.assertEqual(status, F)
        self.assertEqual(usual, [None])
        self.assertEqual(len(rig.of('explore_target')), 1)
        self.assert_refuted_before_end(rig, 'failed', 100)                       # 갈 곳이 없으면 표지를 쉬게 하고 다른 가지에 넘긴다

    def test_a_landmark_that_goes_away_ends_with_failed(self):
        rig = GRig()
        rig.step(0)
        rig.leaf._pressed = 'w'
        rig.lms.refute(KIND, 50 * MS)                                            # 쉬는 시간에 들어갔다
        self.assertEqual(rig.step(100), (F, [('release', 'w')]))
        end = rig.last_end()
        self.assertEqual((end['result'], end['ms']), ('failed', 100.0))
        self.assertEqual(rig.lms.get(KIND).refutes, 1)                           # 위에서 시험이 부른 한 번뿐이다
        self.assertEqual(rig.of('landmark_refuted'), [])

    def test_a_missing_pose_ends_with_failed_without_refuting(self):
        rig = GRig()
        rig.step(0)
        rig.snap['pose'] = None
        self.assertEqual(rig.step(100)[0], F)
        self.assert_not_refuted(rig, 'failed')

    def test_the_landmark_service_going_away_ends_with_failed(self):
        rig = GRig()
        rig.step(0)
        del rig.services['landmarks']
        self.assertEqual(rig.step(100)[0], F)
        self.assertEqual(rig.last_end()['result'], 'failed')

    def test_the_end_event_keys_match_the_contract(self):
        rig = GRig(lm=(0.0, 3.0))
        put_cue(rig, 0)
        rig.step(0)
        self.assertEqual(set(rig.last_end()), set(EVENT_DATA['goto_end'].split(', ')))


class GoToHaltTest(unittest.TestCase):
    def test_halt_emits_halted_once_and_releases(self):
        rig = GRig()
        rig.step(0)
        rig.leaf._pressed = 'w'
        rig.sent.clear()
        rig.leaf.halt(rig.ctx)
        self.assertEqual([(i.kind, i.key) for i in rig.sent], [('release', 'w')])
        self.assertEqual(rig.of('goto_end'), [{'kind': KIND, 'result': 'halted', 'ms': 0.0, 'dist': 30.0}])
        rig.leaf.halt(rig.ctx)
        self.assertEqual(len(rig.of('goto_end')), 1)
        self.assertEqual(rig.lms.get(KIND).refutes, 0)                           # halt는 표지를 쉬게 하지 않는다
        self.assertEqual(rig.of('landmark_refuted'), [])

    def test_halt_before_it_began_emits_nothing(self):
        rig = GRig()
        rig.leaf.halt(rig.ctx)
        self.assertEqual(rig.of('goto_end'), [])
        rig = GRig(lm=None)
        rig.step(0)
        rig.leaf.halt(rig.ctx)
        self.assertEqual(rig.events, [])

    def test_halt_after_the_end_emits_nothing(self):
        rig = GRig(lm=(0.0, 3.0))
        put_cue(rig, 0)
        self.assertEqual(rig.step(0)[0], S)
        rig.leaf.halt(rig.ctx)
        self.assertEqual([e['result'] for e in rig.of('goto_end')], ['arrived'])

    def test_a_restart_begins_a_new_attempt(self):
        rig = GRig()
        rig.step(0)
        rig.leaf.halt(rig.ctx)
        rig.leaf.start(rig.ctx)
        rig.step(100)
        self.assertEqual(len(rig.of('goto_start')), 2)
        rig.leaf.halt(rig.ctx)
        self.assertEqual([e['result'] for e in rig.of('goto_end')], ['halted', 'halted'])


# ---------------------------------------------------------------- 등록과 경계

class RegistrationTest(unittest.TestCase):
    def test_registers_two_conditions_and_two_actions(self):
        reg = Registry()
        register_landmark_leaves(reg)
        self.assertIsNotNone(reg.get_condition('cue_seen'))
        self.assertIsNotNone(reg.get_condition('landmark_known'))
        self.assertEqual(reg.get_condition('cue_seen').required, frozenset({'kind'}))
        approach = reg.get_action('approach_cue')
        self.assertFalse(approach.instant)
        self.assertEqual(approach.params, ('kind', 'ms', 'tol_deg', 'extra_m', 'fresh_ms'))
        self.assertEqual(approach.required, frozenset({'kind'}))

    def test_go_to_landmark_accepts_the_explore_arguments(self):
        reg = Registry()
        register_landmark_leaves(reg)
        goto = reg.get_action('go_to_landmark')
        self.assertFalse(goto.instant)
        self.assertEqual(goto.required, frozenset({'kind'}))
        for name in ('kind', 'ms', 'arrive_m', 'hop_ms', 'scan_ms', 'prompt_tries', 'view_wait_ms'):
            self.assertIn(name, goto.params)
        self.assertEqual(len(goto.params), len(set(goto.params)))
        goto.impl(**{'kind': KIND, 'hop_ms': 3000})                              # 넘긴 인자로 만들어진다

    def test_the_module_does_not_import_the_eval_package(self):
        tree = ast.parse(inspect.getsource(landmark_leaves))
        modules = [n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
        modules += [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
        self.assertFalse([m for m in modules if m and m.startswith('agent.eval')])


if __name__ == '__main__':
    unittest.main()
