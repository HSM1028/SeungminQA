"""follow_minimap_route 잎과 RouteSteer 시험. ctx는 SimpleNamespace, 입력은 가짜 Actuator로 받는다."""
import copy
import random
import unittest
from types import SimpleNamespace

from agent.bt import default_registry, load_tree, validate_tree
from agent.contracts import EVENT_DATA, EVENT_KINDS, MAX_MOVE, Observation, Status
from agent.runtime.leaves import look_units
from agent.runtime.route_leaves import (END_HOLD_MS, FAST_MAX, FAST_WINDOW_MS, LOOK_SETTLE_MS, MARKER_WALK_MS, MATCH_DEG,
                                        MAX_SHIFT_DEG, REANCHOR_DEG, RESYNC_MS, SWITCH_N, YAW_MEMORY_MS, FollowMinimapRoute, RouteDetour, RouteSteer, StallWatch,
                                        _diff, register_route_leaves, thumb_diff)
from agent.runtime.route_leaves import WATCH_GONE_MS, WATCH_MAX_TURN_DEG, WATCH_SIDESTEP_MS, WATCH_STALL_MAX, WATCH_TURN_GAIN
from agent.tests.simgame import sim_card
from agent.world.gamecard import GameCard

S, F, R = Status.SUCCESS, Status.FAILURE, Status.RUNNING
MS = 1_000_000
BASE = (-22.0, 21.0, 159.0)                  # 지하에서 세 갈래로 보이는 경로(도, 0 정면, + 오른쪽)


def check_event(kind: str, data) -> None:
    """잎이 낸 사건이 타임라인 계약(EVENT_KINDS, EVENT_DATA)에 맞는지 본다. 안 맞으면 타임라인이 버린다(15차 실행에서 겪었다)."""
    assert kind in EVENT_KINDS, f'EVENT_KINDS에 없는 사건: {kind}'
    keys = {k.strip() for k in EVENT_DATA[kind].split(',') if k.strip()}
    assert set(data) <= keys, f'{kind}: EVENT_DATA에 없는 키 {set(data) - keys}'


def wrap(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def rotated_set(rot: float, k: int) -> tuple:
    """BASE를 rot도 돌린 갈래 묶음. 주 판독(첫 원소)은 k번째 관측마다 다른 갈래다."""
    ring = [wrap(b + rot) for b in BASE]
    i = k % len(ring)
    return tuple([ring[i]] + ring[:i] + ring[i + 1:])


def swing(k: int) -> float:
    """지도가 매 관측 +17/-17도씩 번갈아 돈 누적 회전."""
    return 17.0 if k % 2 else 0.0


def make_card(units_per_degree=20, forward=True, sprint=True, deadzone=None) -> GameCard:
    card = sim_card()
    if deadzone is not None:
        card['screen'] = {'hud_rois': {'minimap': [0.85, 0.035, 0.969, 0.27]}}
        card['perception'] = {'minimap_route': {
            'arrow': {'hsv_lo': [50, 100, 100], 'hsv_hi': [70, 255, 255], 'area_px': [10, 200]},
            'route': {'hsv_lo': [5, 100, 100], 'hsv_hi': [25, 255, 255], 'min_extent_px': 10, 'min_area_px': 20},
            'look_px': 5, 'seed_slack_px': 12, 'turn_deadzone_deg': deadzone}}
    card['controls']['look'] = {'units_per_degree': units_per_degree}
    if sprint:
        card['controls']['sprint'] = {'key': 'shift'}
    if not forward:
        del card['controls']['forward']
    return GameCard.from_dict(card)


def sig(intents) -> list:
    return [(i.kind, i.key, i.dx) if i.kind == 'move' else (i.kind, i.key) for i in intents]


class Rig:
    """가짜 ctx 하나를 들고 있다. observe가 관측을 새로 올리고, tick이 잎을 한 번 돌려 그 틱에 보낸 의도를 준다."""

    def __init__(self, card=None, leaf=None, stats=False, ms=20_000) -> None:
        self.leaf = leaf or FollowMinimapRoute(ms=ms)
        self.sent = []
        self.refuse = set()
        self.stats = {} if stats else None
        self.frame = 0
        self.t_ms = 0
        self.snap = {'obs': None}
        services = {'card': card or make_card()}
        if stats:
            services['route_stats'] = self.stats
        self.bb = {}
        self.ctx = SimpleNamespace(now_ns=0, snap=self.snap, services=services, actuator=self, bb=self.bb,
                                   emit=lambda src, kind, data: check_event(kind, data))
        self.leaf.start(self.ctx)

    def send(self, intent) -> bool:
        self.sent.append(intent)
        return intent.kind not in self.refuse

    def observe(self, bearing=None, state='gameplay', visible=True, dt_ms=100, branches=None, thumb=None,
                marker=None) -> None:
        self.frame += 1
        self.t_ms += dt_ms
        signals = {'route_visible': visible}
        if marker is not None:                     # 화면 목표 마커 (marker_seen, marker_bearing)
            signals['marker_seen'], signals['marker_bearing'] = marker
        if bearing is not None:
            signals['route_bearing'] = bearing
        if branches is not None:
            signals['route_branches'] = branches
        if thumb is not None:
            signals['route_thumb'] = thumb
        self.snap['obs'] = Observation(int(self.t_ms * MS), self.frame, state, 1.0, signals)
        self.ctx.now_ns = int(self.t_ms * MS)

    def tick(self):
        self.sent.clear()
        status = self.leaf.tick(self.ctx)
        return status, sig(self.sent)

    def step(self, bearing=None, **kw):
        self.observe(bearing, **kw)
        return self.tick()

    def halt(self) -> list:
        self.sent.clear()
        self.leaf.halt(self.ctx)
        return sig(self.sent)


def dxs(sent) -> list:
    return [t[2] for t in sent if t[0] == 'move']


class RouteSteerTest(unittest.TestCase):
    def test_accepts_and_steers(self):
        steer = RouteSteer()
        got = steer.step(30.0, 0)
        self.assertEqual((got.turn_deg, got.forward, got.sprint), (15.0, True, False))
        got = RouteSteer().step(10.0, 0)
        self.assertEqual((got.turn_deg, got.forward, got.sprint), (5.0, True, True))
        got = RouteSteer().step(-10.0, 0)
        self.assertEqual(got.turn_deg, -5.0)

    def test_turn_is_clamped_to_30_degrees_and_forward_is_released_at_70(self):
        got = RouteSteer().step(70.0, 0)
        self.assertEqual((got.turn_deg, got.forward, got.sprint), (30.0, False, False))
        self.assertEqual(RouteSteer().step(-70.0, 0).turn_deg, -30.0)

    def test_deadzone_does_not_turn(self):
        for angle in (-3.0, 4.0, 0.0):
            got = RouteSteer().step(angle, 0)
            self.assertEqual((got.turn_deg, got.forward, got.sprint), (0.0, True, True), angle)

    def test_behind_keeps_turn_direction(self):
        steer = RouteSteer()
        self.assertEqual(steer.step(175.0, 0).turn_deg, 30.0)
        self.assertEqual(steer.step(-175.0, 100 * MS).turn_deg, 30.0)       # 등 뒤에서 부호만 바뀐 읽기

    def test_behind_before_any_turn_keeps_the_reading_sign(self):
        self.assertEqual(RouteSteer().step(-175.0, 0).turn_deg, -30.0)

    def test_expected_angle_is_counted_in_degrees(self):
        # 70도에서 30도를 돌렸으면 예상은 40도다. 20도는 직전 판독(70)과 50도 다르지만 같은 가지다
        steer = RouteSteer()
        steer.step(70.0, 0)
        got = steer.step(20.0, 100 * MS)
        self.assertEqual(got.turn_deg, 10.0)

    def test_jump_returns_none_and_counts(self):
        steer = RouteSteer()
        steer.step(10.0, 0)
        self.assertIsNone(steer.step(-120.0, 100 * MS))
        self.assertEqual((steer.seen, steer.accepted, steer.jumps, steer.switches), (2, 1, 1, 0))

    def test_alternating_branches_follow_the_first_one(self):
        # 12-04 실측: 구역 테두리와 진짜 경로를 번갈아 읽어 134/-73이 번갈아 나왔다
        steer = RouteSteer()
        turns = []
        for k in range(12):
            got = steer.step((134.0, -73.0)[k % 2], k * 100 * MS)
            if got is not None:
                turns.append(got.turn_deg)
        self.assertTrue(turns)
        self.assertTrue(all(t > 0 for t in turns), turns)
        self.assertEqual(steer.jumps, 6)

    def test_new_branch_wins_after_switch_n_consistent_readings(self):
        steer = RouteSteer()
        steer.step(10.0, 0)
        got = [steer.step(-100.0, (k + 1) * 100 * MS) for k in range(SWITCH_N)]
        self.assertEqual(SWITCH_N, 4)
        self.assertEqual(got[:SWITCH_N - 1], [None] * (SWITCH_N - 1))
        self.assertEqual(got[-1].turn_deg, -30.0)
        self.assertEqual((steer.jumps, steer.switches), (SWITCH_N, 1))

    def test_inconsistent_jumps_restart_the_switch_count(self):
        steer = RouteSteer()
        steer.step(10.0, 0)
        got = [steer.step(a, (k + 1) * 100 * MS) for k, a in enumerate((-100, 120, -100, 120, -100, 120))]
        self.assertEqual(got, [None] * 6)
        self.assertEqual(steer.switches, 0)

    def test_resync_after_a_long_gap(self):
        steer = RouteSteer()
        steer.step(10.0, 0)
        self.assertIsNone(steer.step(-100.0, 1000 * MS))                    # 1000 ms는 아직 안 지났다
        got = steer.step(-100.0, 2100 * MS)                                  # 마지막 받아들임(0)에서 1000 ms 넘게 지났다
        self.assertEqual(got.turn_deg, -30.0)


class BranchSetSteerTest(unittest.TestCase):
    def test_swinging_map_keeps_following_the_first_branch(self):
        # 매 관측 지도가 +17/-17도 번갈아 돌고 주 판독은 매번 다른 갈래다
        steer = RouteSteer()
        n = 12
        for k in range(n):
            br = rotated_set(swing(k), k)
            self.assertIsNotNone(steer.step(br[0], k * 100 * MS, br), k)
            self.assertAlmostEqual(_diff(steer._prev, BASE[0] + swing(k)), 0.0, places=6, msg=k)
        self.assertEqual((steer.seen, steer.accepted, steer.jumps, steer.switches), (n, n, 0, 0))
        self.assertEqual(steer.alt, sum(1 for k in range(1, n) if k % 3))

    def test_the_same_series_without_branches_jumps(self):
        steer = RouteSteer()
        for k in range(12):
            steer.step(rotated_set(swing(k), k)[0], k * 100 * MS)
        self.assertGreater(steer.jumps, 0)
        self.assertEqual(steer.alt, 0)

    def test_map_turned_by_own_steering_keeps_the_branch(self):
        # 이번에 돌린 만큼 묶음 전체가 -turn만큼 돈다
        steer = RouteSteer()
        cum = 0.0
        for k in range(6):
            br = rotated_set(cum, k)
            got = steer.step(br[0], k * 100 * MS, br)
            self.assertIsNotNone(got, k)
            self.assertAlmostEqual(_diff(steer._prev, BASE[0] + cum), 0.0, places=6, msg=k)
            cum -= got.turn_deg
        self.assertNotEqual(cum, 0.0)
        self.assertEqual((steer.jumps, steer.switches), (0, 0))
        self.assertEqual(steer.alt, 4)                                      # k = 1, 2, 4, 5

    def test_vanished_branch_falls_back_to_accept_and_switches_after_switch_n(self):
        steer = RouteSteer()
        steer.step(-22.0, 0, BASE)
        other = (100.0, -120.0)                                             # 지도 회전으로는 BASE와 맞출 수 없다
        got = [steer.step(100.0, (k + 1) * 100 * MS, other) for k in range(SWITCH_N)]
        self.assertEqual(got[:SWITCH_N - 1], [None] * (SWITCH_N - 1))
        self.assertIsNotNone(got[-1])
        self.assertEqual((steer.jumps, steer.switches, steer.alt), (SWITCH_N, 1, 0))
        self.assertEqual((steer._prev, steer._set), (100.0, other))

    def test_first_observation_and_resync_follow_the_main_reading(self):
        steer = RouteSteer()
        steer.step(159.0, 0, BASE)                                          # 처음: 주 판독을 따른다
        self.assertEqual((steer._prev, steer._set), (159.0, BASE))
        later = rotated_set(17.0, 1)                                        # 38, -5, 176
        steer.step(later[0], int((RESYNC_MS + 100) * MS), later)            # 오래 못 받아들였다: 주 판독을 따른다
        self.assertEqual((steer._prev, steer.alt), (38.0, 0))
        self.assertEqual(steer._set, later)

    def test_single_element_sets_use_the_plain_rules(self):
        bearings = (10.0, -120.0, 10.0, -100.0, -100.0, -100.0, -100.0, 20.0, 150.0)
        plain, single = RouteSteer(), RouteSteer()
        for k, b in enumerate(bearings):
            self.assertEqual(plain.step(b, k * 100 * MS), single.step(b, k * 100 * MS, (b,)), k)
        for name in ('seen', 'accepted', 'jumps', 'switches', 'alt'):
            self.assertEqual(getattr(plain, name), getattr(single, name), name)
        self.assertEqual(single.alt, 0)

    def test_a_rejected_reading_keeps_the_last_accepted_set(self):
        steer = RouteSteer()
        steer.step(-22.0, 0, BASE)
        self.assertIsNone(steer.step(100.0, 100 * MS, (100.0, -120.0)))
        self.assertEqual(steer._set, BASE)

    def test_rotation_beyond_max_shift_falls_back_to_the_plain_rules(self):
        steer = RouteSteer()
        steer.step(-22.0, 0, BASE)
        rot = MAX_SHIFT_DEG + 15.0
        br = tuple(wrap(b + rot) for b in BASE)
        steer.step(br[1], 100 * MS, (br[1], br[0], br[2]))     # 묶음으로는 못 맞추고 주 판독이 기존 규칙을 탄다
        self.assertEqual(steer.alt, 0)
        self.assertEqual(steer.jumps, 1)

    def test_one_coincident_pair_is_not_a_rotation(self):
        # 직전 (0, 100), 이번 (170, 30): 30도 회전이면 한 쌍만 맞는다. 새 갈림길로 보고 기존 규칙(주 판독)으로 넘어간다
        steer = RouteSteer()
        steer.step(0.0, 0, (0.0, 100.0))
        self.assertIsNone(steer.step(170.0, 100 * MS, (170.0, 30.0)))
        self.assertEqual((steer.alt, steer.jumps), (0, 1))

    def test_main_reading_that_keeps_pointing_elsewhere_does_not_pull_the_leaf(self):
        # 묶음이 맞는 동안에는 주 판독이 계속 다른 갈래여도 따르던 갈래를 지킨다. 받아들이지 못한 채 RESYNC_MS가 지나면 놓는다
        steer = RouteSteer()
        steer.step(0.0, 0, (0.0, 90.0))
        for k in range(1, 30):
            steer.step(90.0, k * 100 * MS, (90.0, 0.0))
        self.assertAlmostEqual(steer._prev, 0.0)
        self.assertEqual((steer.switches, steer.alt), (0, 29))
        later = 29 * 100 * MS + int((RESYNC_MS + 1) * MS)
        steer.step(90.0, later, (90.0,))                        # 묶음이 하나뿐이고 오래 비었다: 주 판독을 받는다
        self.assertAlmostEqual(steer._prev, 90.0)

    def test_followed_branch_across_plus_minus_180(self):
        steer = RouteSteer()
        steer.step(175.0, 0, (175.0, 10.0, -60.0))
        out = steer.step(10.0 + 10.0, 100 * MS, (20.0, wrap(175.0 + 10.0), -50.0))
        self.assertIsNotNone(out)
        self.assertAlmostEqual(_diff(steer._prev, -175.0), 0.0, places=6)
        self.assertEqual(steer.alt, 1)

    def test_near_duplicate_branches_still_follow_the_same_direction(self):
        steer = RouteSteer()
        steer.step(-22.0, 0, (-22.0, -19.0, 21.0, 159.0))
        steer.step(40.0, 100 * MS, (40.0, -5.0, -2.0, 162.0))
        self.assertLessEqual(_diff(steer._prev, -22.0 + 18.0), MATCH_DEG)
        self.assertEqual(steer.jumps, 0)

    def test_halt_then_a_new_observation_inside_resync_keeps_the_branch(self):
        rig = Rig()
        rig.step(-22.0, branches=list(BASE))
        rig.halt()
        rig.leaf.start(rig.ctx)
        br = rotated_set(17.0, 1)
        rig.step(br[0], branches=list(br), dt_ms=300)
        self.assertAlmostEqual(_diff(rig.leaf._steer._prev, BASE[0] + 17.0), 0.0, places=6)


class CardDeadzoneTest(unittest.TestCase):
    def test_default_deadzone_is_4(self):
        self.assertEqual(dxs(Rig().step(6)[1]), [60])

    def test_card_deadzone_is_used(self):
        rig = Rig(card=make_card(deadzone=8))
        self.assertEqual(rig.leaf._steer.deadzone_deg, 8.0)
        self.assertEqual(dxs(rig.step(6)[1]), [])
        self.assertEqual(dxs(rig.step(-7.5)[1]), [])
        self.assertEqual(dxs(rig.step(10)[1]), [100])

    def test_steer_constructor_takes_the_deadzone(self):
        self.assertEqual(RouteSteer(8.0).step(6.0, 0).turn_deg, 0.0)
        self.assertEqual(RouteSteer().step(6.0, 0).turn_deg, 3.0)


class CombatSprintTest(unittest.TestCase):
    def combat_step(self, angle, combat):
        rig = Rig()
        rig.observe(angle)
        rig.snap['obs'].signals['combat'] = combat
        return rig.tick()

    def test_combat_sprints_while_walking_even_at_30_degrees(self):
        self.assertEqual(self.combat_step(30, True), (R, [('move', None, 300), ('hold', 'w'), ('hold', 'shift')]))

    def test_combat_without_forward_does_not_sprint(self):
        self.assertEqual(self.combat_step(70, True), (R, [('move', None, 600), ('release', 'w'), ('release', 'shift')]))

    def test_non_bool_or_false_combat_is_ignored(self):
        for combat in (False, 1, 'yes', None):
            with self.subTest(combat=combat):
                self.assertEqual(self.combat_step(30, combat),
                                 (R, [('move', None, 300), ('hold', 'w'), ('release', 'shift')]))

    def test_renewal_keeps_the_combat_sprint(self):
        rig = Rig()
        rig.observe(30)
        rig.snap['obs'].signals['combat'] = True
        rig.tick()
        self.assertEqual(rig.tick(), (R, [('hold', 'w'), ('hold', 'shift')]))


class NavTest(unittest.TestCase):
    def test_angle_30_turns_and_holds_forward_without_sprint(self):
        rig = Rig()
        status, sent = rig.step(30)
        self.assertEqual((status, sent), (R, [('move', None, 300), ('hold', 'w'), ('release', 'shift')]))
        hold = [i for i in rig.sent if i.kind == 'hold']
        self.assertEqual([(i.ms, i.tag) for i in hold], [(500, 'forward')])
        self.assertEqual([i.tag for i in rig.sent if i.kind == 'move'], ['route'])

    def test_angle_10_also_sprints(self):
        status, sent = Rig().step(10)
        self.assertEqual((status, sent), (R, [('move', None, 100), ('hold', 'w'), ('hold', 'shift')]))

    def test_angle_70_releases_forward_and_only_turns(self):
        status, sent = Rig().step(70)
        self.assertEqual((status, sent), (R, [('move', None, 600), ('release', 'w'), ('release', 'shift')]))

    def test_turn_units_do_not_depend_on_the_look_sensitivity(self):
        status, sent = Rig(card=make_card(units_per_degree=10)).step(70)
        self.assertEqual(sent[0], ('move', None, 300))                      # 30도 * 10
        self.assertEqual(sent[0][2], look_units(make_card(units_per_degree=10), 30.0))

    def test_move_is_clamped_to_max_move(self):
        _, sent = Rig(card=make_card(units_per_degree=100)).step(70)
        self.assertEqual(sent[0], ('move', None, MAX_MOVE))

    def test_behind_keeps_turn_direction(self):
        rig = Rig()
        first = dxs(rig.step(175)[1])
        second = dxs(rig.step(-175)[1])
        self.assertEqual((first, second), ([600], [600]))

    def test_alternating_branches_do_not_shake(self):
        rig = Rig(stats=True)
        moves = []
        for k in range(12):
            moves += dxs(rig.step((134, -73)[k % 2])[1])
        self.assertTrue(moves)
        self.assertTrue(all(dx > 0 for dx in moves), moves)
        self.assertEqual(rig.leaf._steer.jumps, 6)
        self.assertEqual(rig.stats['jumps'], 6)

    def test_jump_tick_sends_no_move_and_only_renews_the_previous_walk(self):
        rig = Rig()
        rig.step(10)
        self.assertEqual(rig.step(-120), (R, [('hold', 'w'), ('hold', 'shift')]))   # release도 새로 보내지 않는다
        rig = Rig()
        rig.step(70)                                                        # 이때 걷기 상태는 (전진 아님, 달리기 아님)
        self.assertEqual(rig.step(-120), (R, []))

    def test_jump_tick_without_an_accepted_steer_sends_nothing(self):
        rig = Rig()
        rig.step(10)
        rig.halt()                                                          # 걷기 기억을 지운다. 조향 상태는 남는다
        rig.leaf.start(rig.ctx)
        self.assertEqual(rig.step(-120), (R, []))

    def test_new_branch_wins_after_switch_n(self):
        rig = Rig(stats=True)
        rig.step(10)
        moves = [dxs(rig.step(-100)[1]) for _ in range(SWITCH_N)]
        self.assertEqual(moves[:SWITCH_N - 1], [[]] * (SWITCH_N - 1))
        self.assertEqual(moves[-1], [-600])
        self.assertEqual((rig.stats['jumps'], rig.stats['switches']), (SWITCH_N, 1))

    def test_inconsistent_jumps_do_not_switch(self):
        rig = Rig()
        rig.step(10)
        moves = []
        for a in (-100, 120, -100, 120, -100, 120):
            moves += dxs(rig.step(a)[1])
        self.assertEqual(moves, [])

    def test_resync_after_the_route_was_hidden_for_over_a_second(self):
        rig = Rig()
        rig.step(10)
        for _ in range(11):                                                 # RESYNC_MS(1000)보다 오래 안 보인다
            self.assertEqual(rig.step(0.0, visible=False)[0], F)
        self.assertEqual(rig.step(-100), (R, [('move', None, -600), ('release', 'w'), ('release', 'shift')]))

    def test_turning_follows_the_predicted_angle(self):
        rig = Rig()
        rig.step(70)                                                        # 30도(600) 돌렸으니 예상은 40도
        self.assertEqual(dxs(rig.step(20)[1]), [200])

    def test_small_angle_does_not_turn(self):
        status, sent = Rig().step(-3)
        self.assertEqual((status, sent), (R, [('hold', 'w'), ('hold', 'shift')]))

    def test_negative_angle_turns_left(self):
        self.assertEqual(dxs(Rig().step(-10)[1]), [-100])

    def test_card_without_sprint_never_touches_it(self):
        status, sent = Rig(card=make_card(sprint=False)).step(10)
        self.assertEqual((status, sent), (R, [('move', None, 100), ('hold', 'w')]))
        rig = Rig(card=make_card(sprint=False))
        rig.step(10)
        self.assertEqual(rig.halt(), [('release', 'w')])


class OncePerObservationTest(unittest.TestCase):
    def test_same_frame_id_moves_once_and_renews_forward_every_tick(self):
        rig = Rig()
        rig.observe(30)
        results = []
        for _ in range(5):
            results.append(rig.tick())
            self.assertEqual([i.ms for i in rig.sent if i.kind == 'hold'], [500])
        self.assertEqual(results[0], (R, [('move', None, 300), ('hold', 'w'), ('release', 'shift')]))
        for status, sent in results[1:]:
            self.assertEqual((status, sent), (R, [('hold', 'w')]))          # 새 조향이 없으니 release도 move도 없다
        self.assertEqual(sum(len(dxs(sent)) for _, sent in results), 1)

    def test_renewal_repeats_sprint_too(self):
        rig = Rig()
        rig.observe(10)
        rig.tick()
        self.assertEqual(rig.tick(), (R, [('hold', 'w'), ('hold', 'shift')]))

    def test_refused_renewal_releases_walking_keys_and_fails(self):
        rig = Rig()
        rig.step(10)
        rig.refuse.add('hold')
        self.assertEqual(rig.tick(), (F, [('hold', 'w'), ('release', 'w'), ('release', 'shift')]))
        rig.refuse.clear()
        self.assertEqual(rig.tick(), (R, []))                               # 걷기 기억을 지웠다

    def test_restart_after_halt_with_the_same_observation_does_not_turn_again(self):
        rig = Rig()
        rig.step(30)
        rig.halt()
        rig.leaf.start(rig.ctx)
        self.assertEqual(rig.tick(), (R, []))

    def test_steer_state_survives_halt(self):
        rig = Rig()
        rig.step(70)
        rig.halt()
        rig.leaf.start(rig.ctx)
        self.assertEqual(dxs(rig.step(20)[1]), [200])                       # 예상 각도 40도를 이어 쓴다

    def test_move_sequence_is_the_same_for_one_and_three_ticks_per_observation(self):
        rng = random.Random(7)
        bearings = [rng.uniform(-180, 180) for _ in range(50)]
        one, three = Rig(ms=10**9), Rig(ms=10**9)
        moves_one, moves_three = [], []
        for b in bearings:
            moves_one += dxs(one.step(b)[1])
            moves_three += dxs(three.step(b)[1])
            for _ in range(2):
                moves_three += dxs(three.tick()[1])
        self.assertTrue(moves_one)
        self.assertEqual(moves_one, moves_three)


class BranchSignalTest(unittest.TestCase):
    def test_swinging_map_through_the_leaf_counts_alt_and_never_jumps(self):
        rig = Rig(stats=True)
        n = 12
        for k in range(n):
            br = rotated_set(swing(k), k)
            status, _ = rig.step(br[0], branches=list(br))
            self.assertEqual(status, R, k)
        expected_alt = sum(1 for k in range(1, n) if k % 3)
        self.assertGreater(expected_alt, 0)
        self.assertEqual((rig.stats['accepted'], rig.stats['jumps'], rig.stats['switches'], rig.stats['alt']),
                         (n, 0, 0, expected_alt))
        self.assertEqual(rig.leaf._steer.alt, expected_alt)

    def test_same_frame_id_moves_once_with_branches(self):
        rig = Rig()
        rig.step(BASE[0], branches=list(BASE))
        later = rotated_set(-17.0, 1)                         # 따르는 갈래가 -39도로 와 데드존 밖이다
        rig.observe(later[0], branches=list(later))
        moves = []
        for _ in range(4):
            moves += dxs(rig.tick()[1])
        self.assertEqual(len(moves), 1)

    def test_malformed_branches_are_ignored_without_failure(self):
        for raw in (True, 'x', {'a': 1.0}, 5.0, None):
            rig = Rig()
            status, sent = rig.step(10, branches=raw)
            self.assertEqual(status, R, raw)
            self.assertIn(('hold', 'w'), sent)
            self.assertEqual(rig.leaf._steer._set, (), raw)

    def test_bad_elements_are_filtered_out(self):
        rig = Rig()
        status, _ = rig.step(10, branches=[1.0, float('nan'), True, 'a', float('inf'), 7])
        self.assertEqual(status, R)
        self.assertEqual(rig.leaf._steer._set, (1.0, 7.0))
        rig = Rig()
        rig.step(10, branches=(5, -30.5))
        self.assertEqual(rig.leaf._steer._set, (5.0, -30.5))

    def test_missing_branches_leave_the_set_empty(self):
        rig = Rig()
        self.assertEqual(rig.step(10)[0], R)
        self.assertEqual(rig.leaf._steer._set, ())


class FailureTest(unittest.TestCase):
    def test_failure_ticks_send_no_move_or_hold(self):
        rig = Rig()
        self.assertEqual(rig.tick(), (F, []))                               # obs 없음
        self.assertEqual(Rig().step(0.0, visible=False), (F, []))           # 경로 안 보임
        self.assertEqual(Rig().step(None), (F, []))                         # route_bearing 없음
        self.assertEqual(Rig().step(True), (F, []))                         # bool은 숫자가 아니다
        self.assertEqual(Rig().step(float('nan')), (F, []))
        self.assertEqual(Rig(card=make_card(forward=False)).step(10), (F, []))

    def test_failure_after_walking_only_releases(self):
        rig = Rig()
        rig.step(10)
        status, sent = rig.step(0.0, visible=False)
        self.assertEqual(status, F)
        self.assertEqual(sent, [('release', 'w'), ('release', 'shift')])
        self.assertTrue(all(i.kind == 'release' for i in rig.sent))
        self.assertEqual(rig.step(0.0, visible=False), (F, []))             # 이미 뗐으니 되풀이하지 않는다

    def test_failure_clears_the_walk_state(self):
        rig = Rig()
        rig.step(10)
        rig.step(0.0, visible=False)
        self.assertEqual(rig.step(-120), (R, []))                           # 튀는 판독이어도 낡은 hold를 다시 보내지 않는다

    def test_keys_are_released_by_a_failure_after_success_and_restart(self):
        rig = Rig(ms=300)
        statuses = [rig.step(10)[0] for _ in range(3)]
        self.assertEqual(statuses, [R, R, S])                               # SUCCESS는 키를 떼지 않는다
        rig.leaf.start(rig.ctx)                                             # 트리가 다음 틱에 다시 시작한다
        self.assertEqual(rig.step(0.0, visible=False), (F, [('release', 'w'), ('release', 'shift')]))

    def test_refused_move_releases_walking_keys_and_fails(self):
        rig = Rig()
        rig.refuse.add('move')
        status, sent = rig.step(10)
        self.assertEqual(status, F)
        self.assertEqual(sent, [('move', None, 100), ('release', 'w'), ('release', 'shift')])

    def test_refused_hold_releases_walking_keys_and_fails(self):
        rig = Rig()
        rig.refuse.add('hold')
        status, sent = rig.step(0.0)
        self.assertEqual(status, F)
        self.assertEqual(sent, [('hold', 'w'), ('release', 'w'), ('release', 'shift')])


class GameplayOnlyTest(unittest.TestCase):
    def test_menu_observation_sends_nothing_and_is_consumed(self):
        rig = Rig(stats=True)
        self.assertEqual(rig.step(30, state='paused'), (R, []))
        self.assertEqual(rig.tick(), (R, []))
        self.assertEqual((rig.stats['obs'], rig.stats['accepted']), (1, 0))
        self.assertEqual(dxs(rig.step(30)[1]), [300])                       # 다음 gameplay 관측은 움직인다

    def test_non_gameplay_observation_releases_held_keys_and_sends_no_move_or_hold(self):
        for state in ('paused', 'dead'):
            rig = Rig()
            rig.step(10)                                                    # forward·sprint를 누른다
            self.assertEqual(rig.step(10, state=state),
                             (R, [('release', 'w'), ('release', 'shift')]), state)
            self.assertEqual(rig.tick(), (R, []), state)                    # 걷기 기억을 지웠다: hold를 다시 보내지 않는다
            self.assertEqual(rig.step(-3, state=state), (R, []), state)     # 이미 뗐으니 되풀이하지 않는다
            status, sent = rig.step(10)                                     # gameplay로 돌아오면 다시 걷는다
            self.assertEqual(status, R)
            self.assertIn(('hold', 'w'), sent)

    def test_menu_observation_does_not_feed_the_steering_state(self):
        rig = Rig()
        rig.step(30, state='paused')
        self.assertEqual(rig.leaf._steer.seen, 0)


class LifecycleTest(unittest.TestCase):
    def test_halt_releases_forward_and_sprint(self):
        rig = Rig()
        rig.step(10)
        self.assertEqual(rig.halt(), [('release', 'w'), ('release', 'shift')])

    def test_success_after_ms_without_releasing(self):
        rig = Rig(ms=500)
        statuses = []
        for _ in range(5):
            statuses.append(rig.step(10))
        self.assertEqual([s for s, _ in statuses], [R, R, R, R, S])
        self.assertTrue(all(t[0] != 'release' for t in statuses[-1][1]))     # 키를 떼지 않는다

    def test_success_also_on_a_tick_without_a_new_observation(self):
        rig = Rig(ms=250)
        rig.step(10)
        rig.step(10)
        rig.ctx.now_ns += 300 * MS                                          # 관측은 그대로, 시간만 흐른다
        status, sent = rig.tick()
        self.assertEqual(status, S)
        self.assertTrue(all(t[0] != 'release' for t in sent))

    def test_statistics(self):
        rig = Rig(stats=True)
        rig.step(10)                                                        # 받아들임, move 1
        rig.step(-120)                                                      # 튐
        rig.step(30, state='paused')                                        # 소비만
        rig.tick()                                                          # 같은 관측: 세지 않는다
        self.assertEqual(rig.stats, {'obs': 3, 'accepted': 1, 'jumps': 1, 'switches': 0, 'alt': 0, 'moves': 1})

    def test_no_stats_service_is_fine(self):
        rig = Rig()
        self.assertIsNone(rig.stats)
        self.assertEqual(rig.step(10)[0], R)


class TreeTest(unittest.TestCase):
    def registry(self):
        reg = default_registry()
        register_route_leaves(reg)
        return reg

    def test_without_a_timeout_ancestor_the_validator_reports_i3(self):
        problems = validate_tree({'type': 'Action', 'action': 'follow_minimap_route'}, self.registry())
        self.assertTrue(any('I3' in p for p in problems), problems)

    def test_with_a_timeout_ancestor_it_passes(self):
        spec = {'type': 'Timeout', 'ms': 30000, 'child': {'type': 'Action', 'action': 'follow_minimap_route'}}
        self.assertEqual(validate_tree(spec, self.registry()), [])
        spec['child']['args'] = {'ms': 5000}
        self.assertEqual(validate_tree(spec, self.registry()), [])
        load_tree(spec, self.registry())


class RouteDetourTest(unittest.TestCase):
    def make(self, **kw):
        cfg = dict(bout_ms=1000, step_deg=40, max_deg=100, flip_deg=1000, walk_ms=1000)
        cfg.update(kw)
        return RouteDetour(**cfg)

    def test_first_side_follows_the_track_sign(self):
        for track, side in ((5.0, 1), (-5.0, -1), (None, 1), (0.0, 1)):
            with self.subTest(track=track):
                self.assertEqual(self.make().begin(0, track)[0], side)

    def test_turns_grow_by_step_and_stop_at_max_within_a_bout(self):
        det, now, got = self.make(), 0, []
        for _ in range(5):
            got.append(det.begin(now, -1.0))
            det.end(now)
            now += 500 * MS
        self.assertEqual(got, [(-1, 40.0), (-1, 80.0), (-1, 100.0), (-1, 100.0), (-1, 100.0)])
        self.assertEqual((det.bouts, det.steps, det.flips), (1, 5, 0))

    def test_flips_when_the_cumulative_turn_would_exceed_flip_deg(self):
        det = self.make(flip_deg=150)
        got = []
        for k in range(5):
            got.append(det.begin(k * 500 * MS, 3.0))
            self.assertEqual(det.last_flip, k in (2, 4))
            det.end(k * 500 * MS)
        # 40, 80(합 120), 100은 220이라 넘는다: 반대쪽으로 바꾸고 step부터 다시, 합 40
        self.assertEqual(got, [(1, 40.0), (1, 80.0), (-1, 40.0), (-1, 80.0), (1, 40.0)])
        self.assertEqual((det.flips, det.bouts), (2, 1))

    def test_new_bout_after_bout_ms_recomputes_side_and_restarts_the_count(self):
        det = self.make()
        self.assertEqual(det.begin(0, 5.0), (1, 40.0))
        det.end(0)
        self.assertEqual(det.begin(1000 * MS, -5.0), (1, 80.0))            # bout_ms 정확히는 같은 묶음
        det.end(1000 * MS)
        self.assertEqual(det.begin(2001 * MS, -5.0), (-1, 40.0))           # 1001 ms 지났다: 새 묶음
        self.assertEqual(det.bouts, 2)

    def test_jump_step_is_the_first_step_of_a_new_bout_only(self):
        det = self.make()
        self.assertEqual(det.begin(0, -3.0, jump=True), (-1, 0.0))
        self.assertEqual((det.k, det.cum, det.steps, det.jumps, det.bouts), (0, 0.0, 0, 1, 1))
        det.end(0)
        self.assertEqual(det.begin(100 * MS, 9.0, jump=True), (-1, 40.0))   # 같은 묶음: 첫 돌기, 쪽은 묶음 첫 값
        det.end(100 * MS)
        self.assertEqual(det.begin(5000 * MS, 9.0, jump=True), (1, 0.0))    # 새 묶음은 다시 점프
        self.assertEqual((det.jumps, det.bouts, det.steps), (2, 2, 1))

    def test_prefer_side_picks_the_first_side_of_a_new_bout_over_the_track(self):
        for track, prefer, side, src in ((5.0, -1, -1, 'depth'), (-5.0, 1, 1, 'depth'), (None, -1, -1, 'depth'),
                                         (-5.0, None, -1, 'track'), (5.0, 0, 1, 'track'), (-5.0, 2, -1, 'track')):
            with self.subTest(track=track, prefer=prefer):
                det = self.make()
                self.assertEqual(det.begin(0, track, prefer_side=prefer), (side, 40.0))
                self.assertEqual(det.side_src, src)
        self.assertEqual(self.make().side_src, 'track')

    def test_prefer_side_is_ignored_inside_a_bout_that_already_turned(self):
        det = self.make()
        self.assertEqual(det.begin(0, 5.0), (1, 40.0))
        det.end(0)
        self.assertEqual(det.begin(500 * MS, 5.0, prefer_side=-1), (1, 80.0))
        self.assertEqual(det.side_src, 'track')
        self.assertEqual((det.flips, det.last_flip), (0, False))

    def test_prefer_side_sets_the_side_of_the_first_turn_after_a_jump_without_a_flip(self):
        det = self.make()
        self.assertEqual(det.begin(0, -3.0, jump=True), (-1, 0.0))
        self.assertEqual(det.side_src, 'track')
        det.end(0)
        self.assertEqual(det.begin(100 * MS, 9.0, jump=True, prefer_side=1), (1, 40.0))
        self.assertEqual((det.side_src, det.last_flip, det.flips, det.k, det.cum, det.steps, det.bouts), ('depth', False, 0, 1, 40.0, 1, 1))
        det.end(100 * MS)
        self.assertEqual(det.begin(200 * MS, 9.0, prefer_side=-1), (1, 80.0))   # 그 뒤는 묶음의 쪽
        # prefer가 없으면 점프 때 정한 쪽 그대로
        det = self.make()
        self.assertEqual(det.begin(0, -3.0, jump=True, prefer_side=1), (1, 0.0))
        self.assertEqual(det.side_src, 'depth')
        det.end(0)
        self.assertEqual(det.begin(100 * MS, -9.0, jump=True), (1, 40.0))
        self.assertEqual(det.side_src, 'depth')

    def test_a_flip_is_not_from_depth(self):
        det = self.make(flip_deg=150)
        got = []
        for k in range(3):
            got.append((det.begin(k * 500 * MS, 3.0, prefer_side=-1 if k == 0 else None), det.side_src))
            det.end(k * 500 * MS)
        self.assertEqual(got, [((-1, 40.0), 'depth'), ((-1, 80.0), 'depth'), ((1, 40.0), 'track')])


DETOUR = {'bout_ms': 5000, 'step_deg': 40, 'max_deg': 120, 'flip_deg': 500, 'walk_ms': 1000}


def detour_card(jump=False, stall=None, detour=True, **over) -> GameCard:
    card = sim_card()
    card['screen'] = {'hud_rois': {'minimap': [0.85, 0.035, 0.969, 0.27]}}
    card['perception'] = {'minimap_route': {
        'arrow': {'hsv_lo': [50, 100, 100], 'hsv_hi': [70, 255, 255], 'area_px': [10, 200]},
        'route': {'hsv_lo': [5, 100, 100], 'hsv_hi': [25, 255, 255], 'min_extent_px': 10, 'min_area_px': 20},
        'look_px': 5, 'seed_slack_px': 12, 'detour': dict(DETOUR, **over)}}
    if stall is not None:
        card['perception']['minimap_route']['stall'] = dict(stall)
    if not detour:
        del card['perception']['minimap_route']['detour']
    card['controls']['look'] = {'units_per_degree': 20}
    card['controls']['sprint'] = {'key': 'shift'}
    if not jump:
        del card['controls']['jump']
    return GameCard.from_dict(card)


def detour_rig(card) -> Rig:
    rig = Rig(card)
    rig.events = []
    rig.ctx.emit = lambda src, kind, data: (check_event(kind, data), rig.events.append((kind, data)))
    return rig


def tags(rig) -> list:
    return [(i.kind, i.tag) for i in rig.sent]


def kinds(rig, name) -> list:
    return [d for k, d in rig.events if k == name]


class DetourLeafTest(unittest.TestCase):
    def test_blocked_turns_in_place_on_new_frames_then_walks_then_steers_again(self):
        rig = detour_rig(detour_card(step_deg=70, max_deg=140))
        rig.step(30.0)
        rig.snap['blocked'] = True
        status, sent = rig.step(30.0)                      # 새 틱: 앞·달리기를 떼고 첫 30도
        self.assertEqual(status, R)
        self.assertEqual(sent[:3], [('release', 'w'), ('release', 'shift'), ('move', None, 600)])
        self.assertEqual(tags(rig)[2], ('move', 'detour'))
        rig.snap['blocked'] = False
        status, sent = rig.tick()                          # 같은 frame_id: 보내지 않는다
        self.assertEqual(sent, [])
        dx = [600]
        for expect in (600, 200):                          # 70도 = 30 + 30 + 10
            status, sent = rig.step(30.0)
            self.assertEqual(dxs(sent), [expect])
            dx.append(expect)
        self.assertEqual(sum(dx), look_units(rig.ctx.services['card'], 70.0))
        self.assertTrue(all(abs(d) <= MAX_MOVE for d in dx))
        self.assertIn(('hold', 'w'), sent)                 # 다 돈 틱부터 걷는다
        walk_start = rig.t_ms
        while rig.t_ms - walk_start < 900:
            status, sent = rig.step(30.0)
            self.assertEqual(sent, [('hold', 'w')])        # 걷는 동안 경로 조향(route 이동)이 없다
        self.assertEqual(kinds(rig, 'route_detour_end'), [])
        status, sent = rig.step(30.0)                      # walk_ms가 찬 틱
        self.assertEqual(sent, [('hold', 'w')])
        self.assertEqual(kinds(rig, 'route_detour_end')[0]['reason'], 'walked')
        status, sent = rig.step(30.0)                      # 다음 관측부터 경로 조향이 돌아온다
        self.assertEqual(tags(rig)[0], ('move', 'route'))
        self.assertEqual(sent[0][0], 'move')

    def test_events_have_the_documented_fields(self):
        rig = detour_rig(detour_card())
        rig.step(-30.0)
        rig.snap['blocked'] = True
        rig.step(-30.0)
        rig.snap['blocked'] = False
        self.assertEqual(kinds(rig, 'route_detour'), [
            {'kind': 'turn', 'side': -1, 'turn_deg': 40.0, 'step': 1, 'bout': 1, 'flip': False, 'side_src': 'track'}])
        for _ in range(12):
            rig.step(-30.0)
        end = kinds(rig, 'route_detour_end')
        self.assertEqual([e['reason'] for e in end], ['walked'])
        self.assertIsInstance(end[0]['ms'], int)
        self.assertGreaterEqual(end[0]['ms'], 1000)

    def test_second_block_within_the_bout_turns_the_same_side_by_two_steps(self):
        rig = detour_rig(detour_card())
        rig.step(30.0)
        rig.snap['blocked'] = True
        rig.step(30.0)
        rig.snap['blocked'] = False
        for _ in range(12):
            rig.step(-30.0)                                # 경로 쪽이 바뀌어도 묶음의 쪽은 그대로다
        rig.snap['blocked'] = True
        _, sent = rig.step(-30.0)
        rig.snap['blocked'] = False
        self.assertEqual(dxs(sent), [600])                 # 80도의 첫 30도, 같은 오른쪽
        got = kinds(rig, 'route_detour')
        self.assertEqual([(e['side'], e['turn_deg'], e['step'], e['bout']) for e in got], [(1, 40.0, 1, 1), (1, 80.0, 2, 1)])
        total = 600
        for _ in range(2):
            total += sum(dxs(rig.step(-30.0)[1]))
        self.assertEqual(total, 1600)

    def test_blocked_during_the_walk_ends_it_and_starts_the_next_step(self):
        rig = detour_rig(detour_card())
        rig.step(30.0)
        rig.snap['blocked'] = True
        rig.step(30.0)
        rig.snap['blocked'] = False
        rig.step(30.0)
        rig.snap['blocked'] = True
        _, sent = rig.step(30.0)
        rig.snap['blocked'] = False
        self.assertEqual(sent[:3], [('release', 'w'), ('release', 'shift'), ('move', None, 600)])
        self.assertEqual([e['reason'] for e in kinds(rig, 'route_detour_end')], ['blocked'])
        self.assertEqual([e['step'] for e in kinds(rig, 'route_detour')], [1, 2])

    def test_jump_first_step_keeps_forward_and_taps_jump(self):
        rig = detour_rig(detour_card(jump=True))
        rig.step(30.0)
        rig.snap['blocked'] = True
        status, sent = rig.step(-30.0)
        rig.snap['blocked'] = False
        self.assertEqual(status, R)
        self.assertEqual(sent, [('tap', 'space'), ('hold', 'w'), ('release', 'shift')])   # 앞은 쥔 채, 달리기는 뗀다
        self.assertEqual((rig.sent[0].ms, rig.sent[0].tag), (80, 'jump'))
        self.assertEqual(kinds(rig, 'route_detour'), [{'kind': 'jump', 'bout': 1, 'step': 0}])
        start = rig.t_ms
        while rig.t_ms - start < 900:
            self.assertEqual(rig.step(30.0)[1], [('hold', 'w')])
        self.assertEqual(kinds(rig, 'route_detour_end'), [])
        rig.step(30.0)
        self.assertEqual([e['reason'] for e in kinds(rig, 'route_detour_end')], ['walked'])

    def test_block_after_the_jump_turns_by_step_with_the_side_from_the_bout_start(self):
        rig = detour_rig(detour_card(jump=True))
        rig.step(-30.0)                                    # 남은 각도 -15: 왼쪽
        rig.snap['blocked'] = True
        rig.step(-30.0)
        rig.snap['blocked'] = False
        rig.step(30.0)
        rig.snap['blocked'] = True                         # 점프로 걷는 중 또 막혔다
        _, sent = rig.step(30.0)
        rig.snap['blocked'] = False
        self.assertEqual(sent[:3], [('release', 'w'), ('release', 'shift'), ('move', None, -600)])
        self.assertEqual([e['reason'] for e in kinds(rig, 'route_detour_end')], ['blocked'])
        self.assertEqual([(e['kind'], e.get('side'), e.get('turn_deg'), e.get('step')) for e in kinds(rig, 'route_detour')],
                         [('jump', None, None, 0), ('turn', -1, 40.0, 1)])
        self.assertEqual({e['bout'] for e in kinds(rig, 'route_detour')}, {1})

    def test_jump_that_does_not_free_walks_out_then_turns_in_the_same_bout(self):
        # 점프는 시점을 돌리지 않아 막힘 신호가 계속 True로 남는다. 그 신호로 점프 걸음을 바로 끝내지 않고 walk_ms를 다 걷는다.
        rig = detour_rig(detour_card(jump=True))
        rig.step(30.0)
        rig.snap['blocked'] = True
        rig.step(30.0)
        start = rig.t_ms
        while rig.t_ms - start < 900:
            self.assertEqual(rig.step(30.0)[1], [('hold', 'w')])
        self.assertEqual(kinds(rig, 'route_detour_end'), [])
        rig.step(30.0)                                     # walk_ms가 찬 틱
        self.assertEqual([e['reason'] for e in kinds(rig, 'route_detour_end')], ['walked'])
        _, sent = rig.step(30.0)                           # 아직 막혀 있다: 같은 묶음의 첫 회전
        self.assertEqual(sent[:3], [('release', 'w'), ('release', 'shift'), ('move', None, 600)])
        self.assertEqual([(e['kind'], e['bout']) for e in kinds(rig, 'route_detour')], [('jump', 1), ('turn', 1)])

    def test_card_without_jump_starts_with_a_turn(self):
        rig = detour_rig(detour_card(jump=False))
        rig.step(30.0)
        rig.snap['blocked'] = True
        rig.step(30.0)
        self.assertEqual(kinds(rig, 'route_detour')[0]['kind'], 'turn')
        self.assertNotIn(('tap', 'jump'), tags(rig))

    def test_no_route_moves_during_the_detour(self):
        rig = detour_rig(detour_card())
        rig.step(30.0)
        rig.snap['blocked'] = True
        rig.step(30.0)
        rig.snap['blocked'] = False
        seen = []
        while not kinds(rig, 'route_detour_end'):
            rig.step(30.0)
            seen += [t for t in tags(rig) if t[0] == 'move']
        self.assertTrue(seen)
        self.assertTrue(all(t == ('move', 'detour') for t in seen))

    def test_route_lost_during_a_detour_fails_and_ends_it(self):
        rig = detour_rig(detour_card())
        rig.step(30.0)
        rig.snap['blocked'] = True
        rig.step(30.0)
        rig.snap['blocked'] = False
        status, _ = rig.step(30.0, visible=False)
        self.assertEqual(status, F)
        self.assertEqual([e['reason'] for e in kinds(rig, 'route_detour_end')], ['aborted'])

    def test_refused_move_fails_and_ends_it(self):
        rig = detour_rig(detour_card())
        rig.step(30.0)
        rig.snap['blocked'] = True
        rig.refuse.add('move')
        status, _ = rig.step(30.0)
        self.assertEqual(status, F)
        self.assertEqual([e['reason'] for e in kinds(rig, 'route_detour_end')], ['aborted'])

    def test_halt_ends_the_step_releases_keys_and_keeps_the_memory(self):
        rig = detour_rig(detour_card())
        rig.step(30.0)
        rig.snap['blocked'] = True
        rig.step(30.0)
        rig.snap['blocked'] = False
        sent = rig.halt()
        self.assertEqual(sent, [('release', 'w'), ('release', 'shift')])
        self.assertEqual([e['reason'] for e in kinds(rig, 'route_detour_end')], ['halted'])
        rig.leaf.start(rig.ctx)                            # 다시 시작해도 묶음 기억이 남는다
        rig.snap['blocked'] = True
        rig.step(30.0)
        self.assertEqual([e['step'] for e in kinds(rig, 'route_detour')], [1, 2])

    def test_card_without_detour_ignores_blocked(self):
        rig = detour_rig(make_card())
        rig.snap['blocked'] = True
        status, sent = rig.step(30.0)
        self.assertEqual(tags(rig)[0], ('move', 'route'))
        self.assertNotIn(('release', 'w'), sent)           # 돌아가기 없이 경로 조향이 이어진다
        self.assertEqual(rig.events, [])

    def first_side(self, track, marker, deadzone=None):
        rig = detour_rig(detour_card())
        if deadzone is not None:
            rig.leaf._steer.deadzone_deg = deadzone        # 카드 turn_deadzone_deg를 start가 넣은 것과 같다
        rig.step(track, marker=marker)
        rig.snap['blocked'] = True
        rig.step(track, marker=marker)
        return kinds(rig, 'route_detour')[0]['side']

    def test_near_straight_track_turns_toward_the_screen_marker(self):
        # 36차 20261205-155347 278초: 경로 +2(정면)인데 오른쪽 벽으로 돌았다. 마커는 왼쪽 -20이었다
        for track, marker, side in ((2.0, (True, -20.0), -1), (-2.0, (True, 20.0), 1), (0.0, (True, -90.0), -1),
                                    (4.0, (True, -20.0), -1)):    # 4.0은 기본 deadzone과 같다(이하)
            with self.subTest(track=track, marker=marker):
                self.assertEqual(self.first_side(track, marker), side)

    def test_clear_track_or_no_usable_marker_keeps_the_track_sign(self):
        # _track은 이번 조향 뒤 남은 각(9도면 4.5도를 돌아 4.5가 남아 deadzone 4 위다)
        for track, marker, side in ((20.0, (True, -20.0), 1), (-20.0, (True, 20.0), -1), (9.0, (True, -20.0), 1),
                                    (2.0, None, 1), (-2.0, None, -1), (2.0, (False, -20.0), 1), (2.0, (True, 0.0), 1),
                                    (2.0, (True, float('nan')), 1), (2.0, (True, True), 1), (2.0, (True, '-20'), 1)):
            with self.subTest(track=track, marker=marker):
                self.assertEqual(self.first_side(track, marker), side)

    def test_card_deadzone_sets_the_bound(self):
        # 사이버펑크 카드는 8: 6도는 돌지 않아 6이 남고 마커 쪽, 20도는 10도를 돌아 10이 남아 경로 쪽이다
        self.assertEqual(self.first_side(6.0, (True, -20.0), deadzone=8.0), -1)
        self.assertEqual(self.first_side(20.0, (True, -20.0), deadzone=8.0), 1)

    def test_marker_side_only_picks_the_first_side_of_a_new_bout(self):
        rig = detour_rig(detour_card())
        rig.step(2.0, marker=(True, -20.0))
        rig.snap['blocked'] = True
        rig.step(2.0, marker=(True, -20.0))
        rig.snap['blocked'] = False
        for _ in range(12):
            rig.step(2.0, marker=(True, 20.0))             # 마커가 반대로 가도 같은 묶음의 쪽은 그대로다
        rig.snap['blocked'] = True
        rig.step(2.0, marker=(True, 20.0))
        self.assertEqual([(e['side'], e['bout']) for e in kinds(rig, 'route_detour')], [(-1, 1), (-1, 1)])

    def walk_out(self, route, marker, combat=False, then=None, after_ms=None, steps=60, jump=False, stuck=False):
        """경로 route·마커 marker로 막힘 돌아가기 한 걸음(jump면 점프, 아니면 40도 돌기. walk_ms 1000)을 하고 걸음이 끝날 때까지
        관측을 올린다. then이 있으면 막힘 틱 뒤 after_ms부터 마커를 then으로 바꾼다. stuck이면 막힘이 끝까지 안 풀린다."""
        rig = detour_rig(detour_card(jump=jump))
        rig.step(route, marker=marker)
        rig.snap['blocked'] = True
        rig.step(route, marker=marker)
        rig.snap['blocked'] = stuck
        start = rig.t_ms
        for _ in range(steps):
            now = then if then is not None and rig.t_ms + 100 - start >= after_ms else marker
            rig.observe(route, marker=now)
            if combat:
                rig.snap['obs'].signals['combat'] = True
            _, sent = rig.tick()
            if kinds(rig, 'route_detour_end'):
                break
            self.assertNotIn(('move', 'route'), tags(rig))     # 걷는 동안(더 걷는 동안도) 경로 조향이 없다
        return rig

    def test_walk_goes_on_toward_a_marker_ahead_when_the_route_turns_back(self):
        # 40차 20261205-181721 297초: 상자 수레를 돌아 마커 -5도 정면인데 경로 -64도로 되돌아 밴 옆면에 붙었다
        rig = self.walk_out(-60.0, (True, -5.0))
        self.assertEqual(kinds(rig, 'route_detour_marker'), [{'marker': -5.0, 'route': -60.0}])
        end = kinds(rig, 'route_detour_end')
        self.assertEqual(end[0]['reason'], 'walked')
        self.assertGreaterEqual(end[0]['ms'], 1000 + MARKER_WALK_MS)          # walk_ms + MARKER_WALK_MS에서 끊는다
        self.assertLess(end[0]['ms'], 1000 + MARKER_WALK_MS + 300)

    def test_extra_walk_ends_when_the_marker_leaves_the_front(self):
        rig = self.walk_out(-60.0, (True, -5.0), then=(True, -30.0), after_ms=1800)
        self.assertEqual(len(kinds(rig, 'route_detour_marker')), 1)
        ms = kinds(rig, 'route_detour_end')[0]['ms']
        self.assertGreaterEqual(ms, 1800)
        self.assertLess(ms, 2100)

    def test_no_extra_walk_without_a_front_marker_or_a_split_route(self):
        for route, marker, combat in ((-60.0, None, False), (-60.0, (False, -5.0), False), (-60.0, (True, -25.0), False),
                                      (-40.0, (True, -5.0), False),     # 경로와 마커 차 35도 < 45
                                      (-120.0, (True, -5.0), False),    # 경로가 등 뒤(되돌아가기)
                                      (-60.0, (True, float('nan')), False), (-60.0, (True, True), False),
                                      (-60.0, (True, -5.0), True)):    # 전투 중
            with self.subTest(route=route, marker=marker, combat=combat):
                rig = self.walk_out(route, marker, combat=combat)
                self.assertEqual(kinds(rig, 'route_detour_marker'), [])
                self.assertLess(kinds(rig, 'route_detour_end')[0]['ms'], 1300)

    def test_new_block_during_the_extra_walk_ends_it_and_starts_the_next_step(self):
        rig = detour_rig(detour_card())
        rig.step(-60.0, marker=(True, -5.0))
        rig.snap['blocked'] = True
        rig.step(-60.0, marker=(True, -5.0))
        rig.snap['blocked'] = False
        for _ in range(15):                                # 1.5초: walk_ms를 넘겨 더 걷는 중
            rig.step(-60.0, marker=(True, -5.0))
        self.assertEqual(len(kinds(rig, 'route_detour_marker')), 1)
        self.assertEqual(kinds(rig, 'route_detour_end'), [])
        rig.snap['blocked'] = True
        rig.step(-60.0, marker=(True, -5.0))
        self.assertEqual([e['reason'] for e in kinds(rig, 'route_detour_end')], ['blocked'])
        self.assertEqual([e['step'] for e in kinds(rig, 'route_detour')], [1, 2])

    def test_block_that_never_clears_does_not_walk_on(self):
        # 리뷰 P1: 점프 걸음은 시점을 안 돌려 막힘이 남는다. 안 풀리면 마커가 정면이어도 walk_ms에 끝낸다
        for jump in (True, False):
            with self.subTest(jump=jump):
                rig = self.walk_out(-60.0, (True, -5.0), jump=jump, stuck=True)
                self.assertEqual(kinds(rig, 'route_detour_marker'), [])
                end = kinds(rig, 'route_detour_end')[0]
                self.assertEqual(end['reason'], 'walked')
                self.assertLess(end['ms'], 1300)

    def test_jump_step_walks_on_toward_a_front_marker_once_the_block_clears(self):
        rig = self.walk_out(-60.0, (True, -5.0), jump=True)
        self.assertEqual([e['kind'] for e in kinds(rig, 'route_detour')], ['jump'])
        self.assertEqual(len(kinds(rig, 'route_detour_marker')), 1)
        self.assertGreaterEqual(kinds(rig, 'route_detour_end')[0]['ms'], 1000 + MARKER_WALK_MS)

    def test_marker_walk_bounds_are_inclusive(self):
        for route, marker, on in ((70.0, (True, 20.0), True), (65.0, (True, 20.0), True),     # 마커 20, 차 45
                                  (90.0, (True, 20.0), True), (-90.0, (True, -20.0), True),   # 경로 90
                                  (90.5, (True, 20.0), False), (70.0, (True, 20.5), False), (64.5, (True, 20.0), False)):
            with self.subTest(route=route, marker=marker):
                rig = self.walk_out(route, marker)
                self.assertEqual(len(kinds(rig, 'route_detour_marker')), int(on))

    def test_leaf_time_up_waits_for_the_extra_walk(self):
        rig = detour_rig(detour_card())
        rig.leaf.ms = 500
        rig.step(-60.0, marker=(True, -5.0))
        rig.snap['blocked'] = True
        rig.step(-60.0, marker=(True, -5.0))
        rig.snap['blocked'] = False
        statuses = []
        for _ in range(60):
            statuses.append(rig.step(-60.0, marker=(True, -5.0))[0])
            if kinds(rig, 'route_detour_end'):
                break
        self.assertEqual(len(kinds(rig, 'route_detour_marker')), 1)
        self.assertTrue(all(s == R for s in statuses[:-1]))     # ms가 지나도 더 걷는 동안은 RUNNING
        self.assertEqual(statuses[-1], S)                        # 걸음이 끝난 틱에 SUCCESS

    def test_halt_during_the_extra_walk_ends_it_once_and_the_next_walk_can_extend_again(self):
        rig = detour_rig(detour_card())
        rig.step(-60.0, marker=(True, -5.0))
        rig.snap['blocked'] = True
        rig.step(-60.0, marker=(True, -5.0))
        rig.snap['blocked'] = False
        for _ in range(15):
            rig.step(-60.0, marker=(True, -5.0))
        rig.halt()
        rig.halt()
        self.assertEqual([e['reason'] for e in kinds(rig, 'route_detour_end')], ['halted'])
        rig.leaf.start(rig.ctx)
        rig.step(-60.0, marker=(True, -5.0))
        rig.snap['blocked'] = True
        rig.step(-60.0, marker=(True, -5.0))
        rig.snap['blocked'] = False
        for _ in range(15):
            rig.step(-60.0, marker=(True, -5.0))
        self.assertEqual(len(kinds(rig, 'route_detour_marker')), 2)

    def test_stale_route_or_heading_does_not_walk_on(self):
        for case in ('stale', 'none', 'heading'):
            with self.subTest(case=case):
                rig = detour_rig(detour_card())
                rig.step(-60.0, marker=(True, -5.0))
                rig.snap['blocked'] = True
                rig.step(-60.0, marker=(True, -5.0))
                rig.snap['blocked'] = False
                for _ in range(9):                         # walk_ms 직전까지
                    rig.step(-60.0, marker=(True, -5.0))
                steer = rig.leaf._steer
                if case == 'heading':
                    rig.leaf._hd = {'id': 'h', 'target': 0, 'until_ns': FAR_FUTURE, 'release': None, 't0_ns': 0, 'front': True}
                for _ in range(5):
                    rig.observe(-60.0, marker=(True, -5.0))
                    if case == 'stale':
                        steer._track_ns = rig.snap['obs'].t_ns - int((RESYNC_MS + 1) * MS)
                    elif case == 'none':
                        steer._prev = None
                    rig.leaf._detour_tick(rig.ctx, True)   # 조향(step) 없이 걸음만 본다: 경로 기억이 그대로 남는다
                self.assertEqual(kinds(rig, 'route_detour_marker'), [])
                self.assertEqual([e['reason'] for e in kinds(rig, 'route_detour_end')], ['walked'])


def set_depth(rig, left, right, front=False, age_ms=0) -> None:
    """블랙보드의 깊이 신호를 지금 시각 기준 age_ms 전 view로 놓는다(DepthPerception이 쓰는 모양)."""
    rig.snap.update({'view': {'t_ns': rig.ctx.now_ns - int(age_ms * MS)}, 'front_blocked': front,
                     'side_open_left': left, 'side_open_right': right})


CARD_JUMP = dict(bout_ms=6000, step_deg=60, max_deg=150, flip_deg=330, walk_ms=1500,   # cyberpunk2077 카드의 detour 값
                 jump_max=3, jump_cut_ms=1000)


class RouteDetourJumpTest(unittest.TestCase):
    """R18 점프 규칙(jump_max). 66차 20261206-011102: 점프 걸음이 390 ms 만에 halt로 끊겼는데 쓴 것으로 세어 5.9초 뒤 막힘이 돌기가 됐다."""

    def test_a_jump_cut_at_390_ms_is_jumped_again_5900_ms_later(self):
        det = RouteDetour(**CARD_JUMP)
        self.assertEqual(det.begin(0, 3.0, jump=True), (1, 0.0))
        self.assertIsNone(det.jump_why)
        det.end(390 * MS, 'halted')
        self.assertEqual(det.begin(6290 * MS, 3.0, jump=True), (1, 0.0))        # 끊긴 때에서 5900 ms
        self.assertEqual((det.jump_why, det.bouts, det.bout_counted, det.k, det.steps), ('retry', 1, 0, 0, 0))
        det.end(7790 * MS, 'walked')
        self.assertEqual(det.begin(7890 * MS, 3.0, jump=True), (1, 60.0))
        self.assertIsNone(det.jump_why)
        self.assertEqual(det.bout_counted, 1)

    def test_only_halted_or_aborted_before_jump_cut_ms_is_a_cut(self):
        for ms, reason, cut in ((999, 'halted', True), (1000, 'halted', False), (999, 'aborted', True),
                                (1000, 'aborted', False), (390, 'walked', False), (390, 'blocked', False)):
            with self.subTest(ms=ms, reason=reason):
                det = RouteDetour(**CARD_JUMP)
                det.begin(0, 3.0, jump=True)
                det.end(ms * MS, reason)
                turn = det.begin((ms + 100) * MS, 3.0, jump=True)[1]
                self.assertEqual((turn, det.jump_why), (0.0, 'retry') if cut else (60.0, None))

    def test_a_cut_jump_followed_by_a_block_after_the_bout_is_a_plain_first_jump(self):
        det = RouteDetour(**CARD_JUMP)
        det.begin(0, 3.0, jump=True)
        det.end(390 * MS, 'halted')
        self.assertEqual(det.begin(6391 * MS, 3.0, jump=True), (1, 0.0))
        self.assertEqual((det.jump_why, det.bouts, det.bout_retries, det.bout_counted), (None, 2, 0, 0))

    def flip_bout(self):
        """jump, 40, 80까지 걷고 다음 돌기(100)가 flip_deg 150을 넘는 자리까지 간 RouteDetour."""
        det = RouteDetour(bout_ms=1000, step_deg=40, max_deg=100, flip_deg=150, walk_ms=1000, jump_max=3, jump_cut_ms=1000)
        got = []
        for t in (0, 100, 200):
            got.append(det.begin(t * MS, 3.0, jump=True))
            det.end(t * MS, 'walked')
        self.assertEqual(got, [(1, 0.0), (1, 40.0), (1, 80.0)])
        return det

    def test_a_flip_jumps_first_then_turns_the_new_side_over_the_depth_side(self):
        det = self.flip_bout()
        self.assertEqual(det.begin(300 * MS, 3.0, jump=True, prefer_side=1), (-1, 0.0))
        self.assertEqual((det.jump_why, det.k, det.cum, det.flips, det.side_src), ('flip', 0, 0.0, 1, 'track'))
        det.end(1300 * MS, 'walked')
        self.assertEqual(det.begin(1400 * MS, 3.0, jump=True, prefer_side=1), (-1, 40.0))
        self.assertEqual((det.jump_why, det.side_src, det.last_flip, det.flips, det.k), (None, 'track', False, 1, 1))
        det.end(1400 * MS, 'walked')
        self.assertEqual(det.begin(1500 * MS, 3.0, jump=True, prefer_side=1), (-1, 80.0))

    def test_a_cut_flip_jump_is_jumped_again_and_still_turns_the_new_side(self):
        det = self.flip_bout()
        det.begin(300 * MS, 3.0, jump=True)
        det.end(690 * MS, 'halted')
        self.assertEqual(det.begin(790 * MS, 3.0, jump=True, prefer_side=1), (-1, 0.0))
        self.assertEqual((det.jump_why, det.flips), ('retry', 1))
        det.end(1790 * MS, 'walked')
        self.assertEqual(det.begin(1890 * MS, 3.0, jump=True, prefer_side=1), (-1, 40.0))

    def long_bout(self, jump_ms, jump_reason, n=60):
        """카드 값으로 계속 막히는 한 묶음 n걸음. (걸음마다 부호 있는 돌 각도(점프는 0), RouteDetour)."""
        det, got = RouteDetour(**CARD_JUMP), []
        for i in range(n):
            t = i * 2000
            side, turn = det.begin(t * MS, 3.0, jump=True)
            got.append(side * turn)
            if turn:
                det.end((t + 1500) * MS, 'walked')
            else:
                det.end((t + jump_ms) * MS, jump_reason)
        return got, det

    def test_counted_jumps_stop_at_jump_max_in_a_long_bout(self):
        got, det = self.long_bout(1500, 'walked')
        self.assertEqual(got[:16], [0, 60, 120, 150, 0, -60, -120, -150, 0, 60, 120, 150, -60, -120, -150, 60])
        self.assertEqual((det.bouts, det.jumps, det.bout_counted, got.count(0)), (1, 3, 3, 3))

    def test_when_every_jump_is_cut_the_taps_in_a_bout_stop_at_twice_jump_max(self):
        got, det = self.long_bout(390, 'halted')
        self.assertEqual(got[:15], [0, 0, 0, 0, 60, 120, 150, 0, -60, -120, -150, 0, 60, 120, 150])
        self.assertEqual((det.bouts, det.jumps, det.bout_retries, det.bout_counted, got.count(0)), (1, 6, 3, 3, 6))
        self.assertEqual(det.begin(200_000 * MS, 3.0, jump=True), (1, 0.0))      # 새 묶음: 수를 다시 센다
        self.assertEqual((det.bouts, det.bout_retries, det.bout_counted), (2, 0, 0))

    def test_without_a_valid_jump_max_the_old_rules_hold(self):
        for jump_max in (None, 0, -1, True, 2.5, '3'):
            with self.subTest(jump_max=jump_max):
                det = RouteDetour(bout_ms=1000, step_deg=40, max_deg=100, flip_deg=150, walk_ms=1000, jump_max=jump_max)
                self.assertIsNone(det.jump_max)
                got = [det.begin(0, 3.0, jump=True)]
                det.end(390 * MS, 'halted')
                for t in (500, 600, 700):
                    got.append(det.begin(t * MS, 3.0, jump=True))
                    self.assertIsNone(det.jump_why)
                    det.end(t * MS, 'walked')
                self.assertEqual(got, [(1, 0.0), (1, 40.0), (1, 80.0), (-1, 40.0)])
                self.assertTrue(det.last_flip)

    def test_a_missing_or_wrong_jump_cut_ms_is_1000(self):
        for bad in (None, True, '500', -1, float('nan')):
            with self.subTest(jump_cut_ms=bad):
                self.assertEqual(RouteDetour(jump_max=3, jump_cut_ms=bad).jump_cut_ms, 1000.0)
        self.assertEqual(RouteDetour(jump_max=3, jump_cut_ms=500).jump_cut_ms, 500.0)


class DetourJumpLeafTest(unittest.TestCase):
    def cut_then_block(self, cut_ms, **over):
        """66차 순서: 막힘 → 점프 → cut_ms 뒤 halt(프레임 지연 release_all) → 다시 시작해 걷다가 5.9초 뒤 다시 막힘."""
        rig = detour_rig(detour_card(jump=True, bout_ms=6000, **over))
        rig.step(30.0)
        rig.snap['blocked'] = True
        rig.step(30.0)
        rig.snap['blocked'] = False
        rig.observe(30.0, dt_ms=cut_ms)
        rig.halt()
        rig.leaf.start(rig.ctx)
        rig.step(30.0)
        rig.snap['blocked'] = True
        rig.step(30.0, dt_ms=5800)
        rig.snap['blocked'] = False
        return rig

    def test_run66_a_jump_cut_by_a_halt_is_jumped_again(self):
        rig = self.cut_then_block(390, jump_max=3, jump_cut_ms=1000)
        self.assertEqual(kinds(rig, 'route_detour'), [{'kind': 'jump', 'bout': 1, 'step': 0},
                                                      {'kind': 'jump', 'bout': 1, 'step': 0, 'why': 'retry'}])
        self.assertEqual([e['reason'] for e in kinds(rig, 'route_detour_end')], ['halted'])
        self.assertIn(('tap', 'jump'), tags(rig))
        for _ in range(15):                                    # 다시 한 점프는 끝까지 간다
            rig.step(30.0)
        self.assertEqual([e['reason'] for e in kinds(rig, 'route_detour_end')], ['halted', 'walked'])
        rig.snap['blocked'] = True
        rig.step(30.0)
        last = kinds(rig, 'route_detour')[-1]
        self.assertEqual((last['kind'], last['step'], last['bout']), ('turn', 1, 1))

    def test_a_jump_halted_at_jump_cut_ms_counts_and_the_next_block_turns(self):
        rig = self.cut_then_block(1000, jump_max=3, jump_cut_ms=1000)
        self.assertEqual([e['reason'] for e in kinds(rig, 'route_detour_end')], ['halted'])
        self.assertEqual([e['kind'] for e in kinds(rig, 'route_detour')], ['jump', 'turn'])

    def test_a_card_without_jump_max_turns_after_a_cut_jump(self):
        rig = self.cut_then_block(390)
        self.assertEqual([e['kind'] for e in kinds(rig, 'route_detour')], ['jump', 'turn'])
        self.assertNotIn(('tap', 'jump'), tags(rig))

    def test_a_refused_jump_tap_counts_and_the_next_block_turns(self):
        rig = detour_rig(detour_card(jump=True, jump_max=3, jump_cut_ms=1000))
        rig.step(30.0)
        rig.refuse.add('tap')
        rig.snap['blocked'] = True
        status, _ = rig.step(30.0)
        self.assertEqual(status, F)
        self.assertEqual([e['reason'] for e in kinds(rig, 'route_detour_end')], ['aborted'])
        rig.refuse.clear()
        rig.step(30.0)                                         # 묶음 안의 다음 막힘
        self.assertEqual([(e['kind'], e['bout']) for e in kinds(rig, 'route_detour')], [('jump', 1), ('turn', 1)])

    def test_a_flip_in_the_leaf_jumps_with_why_flip_then_turns_the_new_side(self):
        rig = detour_rig(detour_card(jump=True, flip_deg=120, jump_max=3, jump_cut_ms=1000))
        rig.step(30.0)
        rig.snap['blocked'] = True                             # 계속 막힘: 걸음마다 walk_ms를 다 걷고 다음 걸음
        for _ in range(200):
            rig.step(30.0)
            if len(kinds(rig, 'route_detour')) == 4:
                break
        self.assertEqual(kinds(rig, 'route_detour')[3], {'kind': 'jump', 'bout': 1, 'step': 0, 'why': 'flip'})
        self.assertIn(('tap', 'jump'), tags(rig))
        for _ in range(40):
            set_depth(rig, 0.2, 0.8)                           # 깊이는 바꾸기 전 쪽(오른쪽)이 트였다고 한다
            rig.step(30.0)
            if len(kinds(rig, 'route_detour')) == 5:
                break
        got = kinds(rig, 'route_detour')[4]
        self.assertEqual((got['kind'], got['side'], got['turn_deg'], got['step'], got['flip'], got['side_src']),
                         ('turn', -1, 40.0, 1, False, 'track'))


class DepthDetourTest(unittest.TestCase):
    def first_turn(self, track, left, right, age_ms=0):
        """경로 쪽 track으로 걷다가 막혀(깊이 신호를 놓고) 돌아가기를 시작한 틱의 (보낸 의도, route_detour 사건들)."""
        rig = detour_rig(detour_card())
        rig.step(track)
        set_depth(rig, left, right, age_ms=age_ms)
        rig.snap['blocked'] = True
        _, sent = rig.step(track)
        rig.snap['blocked'] = False
        return sent, kinds(rig, 'route_detour')

    def test_without_depth_the_first_side_follows_the_track(self):
        for track, side in ((-30.0, -1), (30.0, 1)):
            rig = detour_rig(detour_card())
            rig.step(track)
            rig.snap['blocked'] = True
            _, sent = rig.step(track)
            self.assertEqual(dxs(sent), [side * 600])
            self.assertEqual([(e['side'], e['side_src']) for e in kinds(rig, 'route_detour')], [(side, 'track')])

    def test_open_side_beats_the_track_for_a_new_bout(self):
        sent, ev = self.first_turn(-30.0, 0.2, 0.8)          # 경로는 왼쪽, 오른쪽이 트였다
        self.assertEqual(dxs(sent), [600])
        self.assertEqual(ev, [{'kind': 'turn', 'side': 1, 'turn_deg': 40.0, 'step': 1, 'bout': 1, 'flip': False,
                               'side_src': 'depth'}])
        sent, ev = self.first_turn(30.0, 0.9, 0.3)           # 경로는 오른쪽, 왼쪽이 트였다
        self.assertEqual(dxs(sent), [-600])
        self.assertEqual([(e['side'], e['side_src']) for e in ev], [(-1, 'depth')])

    def test_margin_is_inclusive_and_smaller_differences_follow_the_track(self):
        for left, right, side, src in ((0.0, 0.2, 1, 'depth'), (0.2, 0.0, -1, 'depth'),
                                       (0.0, 0.19, -1, 'track'), (0.19, 0.0, -1, 'track'),
                                       (0.5, 0.6, -1, 'track'), (0.6, 0.5, -1, 'track')):
            with self.subTest(left=left, right=right):
                sent, ev = self.first_turn(-30.0, left, right)
                self.assertEqual([(e['side'], e['side_src']) for e in ev], [(side, src)])
                self.assertEqual(dxs(sent), [side * 600])

    def test_margin_boundary_survives_float_error(self):
        # 0.7 - 0.5 == 0.19999999999999996, 0.3 - 0.1 == 0.19999999999999998: 소수 셋째 자리로 반올림해 비교한다
        for track, left, right, side in ((-30.0, 0.5, 0.7, 1), (30.0, 0.7, 0.5, -1),
                                         (-30.0, 0.1, 0.3, 1), (30.0, 0.3, 0.1, -1)):
            with self.subTest(left=left, right=right):
                sent, ev = self.first_turn(track, left, right)
                self.assertEqual([(e['side'], e['side_src']) for e in ev], [(side, 'depth')])
                self.assertEqual(dxs(sent), [side * 600])

    def test_stale_or_future_view_follows_the_track(self):
        for age_ms in (1500, -500):
            with self.subTest(age_ms=age_ms):
                sent, ev = self.first_turn(-30.0, 0.2, 0.8, age_ms=age_ms)
                self.assertEqual(dxs(sent), [-600])
                self.assertEqual([(e['side'], e['side_src']) for e in ev], [(-1, 'track')])

    def test_depth_without_the_view_follows_the_track(self):
        rig = detour_rig(detour_card())
        rig.step(-30.0)
        rig.snap.update({'side_open_left': 0.2, 'side_open_right': 0.8, 'front_blocked': False})   # view가 없다
        rig.snap['blocked'] = True
        _, sent = rig.step(-30.0)
        self.assertEqual(dxs(sent), [-600])
        self.assertEqual([e['side_src'] for e in kinds(rig, 'route_detour')], ['track'])

    def test_depth_chooses_the_side_of_the_first_turn_after_a_jump(self):
        rig = detour_rig(detour_card(jump=True))
        rig.step(-30.0)
        rig.snap['blocked'] = True
        rig.step(-30.0)                                      # 새 묶음의 점프(깊이 없음: 쪽은 경로 쪽 왼쪽)
        rig.snap['blocked'] = False
        rig.step(30.0)
        set_depth(rig, 0.2, 0.8)
        rig.snap['blocked'] = True                           # 점프로 걷는 중 또 막혔다
        _, sent = rig.step(30.0)
        rig.snap['blocked'] = False
        self.assertEqual(sent[:3], [('release', 'w'), ('release', 'shift'), ('move', None, 600)])
        got = kinds(rig, 'route_detour')
        self.assertEqual(got[0], {'kind': 'jump', 'bout': 1, 'step': 0})
        self.assertEqual(got[1], {'kind': 'turn', 'side': 1, 'turn_deg': 40.0, 'step': 1, 'bout': 1, 'flip': False,
                                  'side_src': 'depth'})
        self.assertEqual(rig.leaf._dt.flips, 0)

    def test_depth_also_picks_the_side_at_a_jump_bout_start(self):
        rig = detour_rig(detour_card(jump=True))
        rig.step(-30.0)
        set_depth(rig, 0.2, 0.8)
        rig.snap['blocked'] = True
        rig.step(-30.0)
        self.assertEqual((rig.leaf._dt.side, rig.leaf._dt.side_src), (1, 'depth'))
        self.assertEqual(kinds(rig, 'route_detour'), [{'kind': 'jump', 'bout': 1, 'step': 0}])    # jump 사건에는 side_src가 없다

    def extra_walk(self, front, age_ms=0):
        """마커가 정면이고 경로가 되돌아가는 돌아가기 한 걸음을, 걷는 내내 깊이 신호 front_blocked=front로 끝까지 본다."""
        rig = detour_rig(detour_card())
        rig.step(-60.0, marker=(True, -5.0))
        rig.snap['blocked'] = True
        rig.step(-60.0, marker=(True, -5.0))
        rig.snap['blocked'] = False
        for _ in range(60):
            if rig.leaf._dt_phase == 'walk':                   # 돌기 전에는 깊이를 주지 않는다(돈 뒤 앞 확인이 끼지 않게)
                set_depth(rig, 0.5, 0.5, front=front, age_ms=age_ms)
            rig.step(-60.0, marker=(True, -5.0))
            if kinds(rig, 'route_detour_end'):
                break
        return rig

    def test_front_blocked_stops_the_extra_walk_toward_the_marker(self):
        rig = self.extra_walk(True)
        self.assertEqual(kinds(rig, 'route_detour_marker'), [])
        end = kinds(rig, 'route_detour_end')
        self.assertEqual([e['reason'] for e in end], ['walked'])
        self.assertLess(end[0]['ms'], 1300)

    def test_open_or_stale_front_still_walks_on_toward_the_marker(self):
        for front, age_ms in ((False, 0), (True, 1500), (True, -500)):
            with self.subTest(front=front, age_ms=age_ms):
                rig = self.extra_walk(front, age_ms)
                self.assertEqual(len(kinds(rig, 'route_detour_marker')), 1)
                self.assertGreaterEqual(kinds(rig, 'route_detour_end')[0]['ms'], 1000 + MARKER_WALK_MS)


def set_depth_grid(rig, front, age_ms=0) -> None:
    """set_depth에 더해 view['grid']의 가운데 행 값을 모두 front로 놓는다(depth_cues의 'front'가 front가 된다)."""
    set_depth(rig, 0.5, 0.5, front=front >= 0.6, age_ms=age_ms)
    rig.snap['view']['grid'] = [[front] * 16 for _ in range(9)]


class DepthStallTest(unittest.TestCase):
    """(a) 걷는 중 front_blocked view가 FRONT_STALL_MS 이어지면 막힘(src depth)으로 돌아가기를 시작한다."""

    @staticmethod
    def feed(rig, view_ms, dt_ms, front=True, combat=False, bearing=0.0) -> None:
        """t_ns가 view_ms인 view를 놓고 관측을 dt_ms 뒤로 올려 한 틱 돈다."""
        rig.snap.update({'view': {'t_ns': int(view_ms * MS)}, 'front_blocked': front,
                         'side_open_left': 0.5, 'side_open_right': 0.5})
        rig.observe(bearing, dt_ms=dt_ms)
        if combat:
            rig.snap['obs'].signals['combat'] = True
        rig.tick()

    def walking_rig(self):
        rig = detour_rig(detour_card())
        rig.step(0.0)                                      # t=100: 걷기 시작(조향을 받아들인다)
        return rig

    def test_front_blocked_view_for_600_ms_starts_a_detour_with_a_depth_stall(self):
        rig = self.walking_rig()
        self.feed(rig, 100, 100)                           # 첫 True view
        self.feed(rig, 700, 600)                           # 700 - 100 = 600 ms
        self.assertEqual(kinds(rig, 'route_stall'), [{'ms': 600, 'diff': None, 'src': 'depth'}])
        self.assertEqual([e['kind'] for e in kinds(rig, 'route_detour')], ['turn'])
        self.assertEqual(rig.leaf._dt_phase, 'turn')

    def test_599_ms_is_not_a_stall_and_the_next_view_is(self):
        rig = self.walking_rig()
        self.feed(rig, 100, 100)
        self.feed(rig, 699, 500)
        self.assertEqual(kinds(rig, 'route_stall'), [])
        self.assertEqual(kinds(rig, 'route_detour'), [])
        self.feed(rig, 700, 10)
        self.assertEqual([e['ms'] for e in kinds(rig, 'route_stall')], [600])
        self.assertEqual(len(kinds(rig, 'route_detour')), 1)

    def test_the_same_view_is_counted_once(self):
        rig = self.walking_rig()
        self.feed(rig, 100, 100)
        self.feed(rig, 100, 100)
        self.feed(rig, 100, 500)                           # 관측은 700 ms 지났지만 view는 그대로
        self.assertEqual(kinds(rig, 'route_stall'), [])

    def test_a_clear_view_in_between_restarts_the_count(self):
        rig = self.walking_rig()
        self.feed(rig, 100, 100)
        self.feed(rig, 400, 300, front=False)
        self.feed(rig, 500, 100)                           # 여기서 다시 센다
        self.feed(rig, 1000, 500)                          # 500 ms: 처음부터 이었다면 900 ms라 여기서 났을 것
        self.assertEqual(kinds(rig, 'route_stall'), [])
        self.feed(rig, 1100, 100)
        self.assertEqual([e['ms'] for e in kinds(rig, 'route_stall')], [600])

    def test_no_depth_or_combat_or_not_walking_never_stalls(self):
        rig = self.walking_rig()
        for _ in range(40):
            rig.step(0.0)                                  # 깊이가 없다
        self.assertEqual(kinds(rig, 'route_stall'), [])
        self.assertEqual(kinds(rig, 'route_detour'), [])
        rig = self.walking_rig()
        for _ in range(20):
            self.feed(rig, rig.t_ms, 100, combat=True)
        self.assertEqual(kinds(rig, 'route_stall'), [])
        rig = detour_rig(detour_card())
        rig.step(100.0)                                    # 걷지 않는다: 경로가 100도 옆이라 제자리에서 돈다(전진 아님)
        self.assertEqual(rig.leaf._walk, (False, False))
        for _ in range(20):                                # gameplay 관측이라 걷는지 확인에 닿는다
            self.feed(rig, rig.t_ms, 100, bearing=100.0)
            self.assertEqual(rig.leaf._walk, (False, False))
        self.assertEqual(kinds(rig, 'route_stall'), [])
        self.assertIsNone(rig.leaf._fs_first)              # 막힌 view여도 세지 않았다
        rig = self.walking_rig()                           # 대조: 같은 입력에 전투만 빼면 막힘이 난다
        for _ in range(20):
            self.feed(rig, rig.t_ms, 100)
        self.assertEqual(len(kinds(rig, 'route_stall')), 1)
        self.assertEqual(kinds(rig, 'route_stall')[0]['src'], 'depth')

    def test_stale_view_never_stalls(self):
        rig = self.walking_rig()
        for _ in range(20):
            self.feed(rig, rig.t_ms - 2000, 100)           # 늘 2초 낡은 view
        self.assertEqual(kinds(rig, 'route_stall'), [])

    @staticmethod
    def episode(rig, max_ticks=15) -> bool:
        """앞이 막혔다는 신선한 view를 틱마다 주며 막힘(src depth)이 나는지 본다. 나면 깊이를 끊고 돌아가기 걸음이 끝나 다시 걸을 때까지 돈다."""
        n = len(kinds(rig, 'route_stall'))
        for _ in range(max_ticks):
            rig.observe(0.0)
            set_depth(rig, 0.5, 0.5, front=True)
            rig.tick()
            if len(kinds(rig, 'route_stall')) > n:
                break
        else:
            return False
        rig.snap.pop('view')
        for _ in range(30):
            rig.step(0.0)
            if rig.leaf._dt_phase is None:
                break
        rig.step(0.0)
        return True

    def test_a_persistent_depth_false_positive_fires_only_fast_max_times_in_the_window(self):
        rig = self.walking_rig()
        self.assertEqual(FAST_MAX, 2)
        self.assertEqual(FAST_WINDOW_MS, 15000)
        self.assertEqual([self.episode(rig) for _ in range(3)], [True, True, False])    # 세 번째 막힘 에피소드는 안 난다
        self.assertEqual([e['src'] for e in kinds(rig, 'route_stall')], ['depth', 'depth'])
        self.assertLess(rig.t_ms, FAST_WINDOW_MS)                                      # 세 에피소드 모두 15초 안
        self.assertEqual(len(kinds(rig, 'route_detour')), 2)                           # 세 번째는 돌아가기도 없다

    def test_the_depth_stall_fires_again_after_the_window_passes(self):
        rig = self.walking_rig()
        self.assertEqual([self.episode(rig) for _ in range(3)], [True, True, False])
        first = rig.leaf._fs_fires[0]
        n = len(kinds(rig, 'route_stall'))
        for _ in range(300):                               # 앞이 계속 막혀 보인다: 첫 기록이 창 밖으로 나가면 난다
            rig.observe(0.0)
            set_depth(rig, 0.5, 0.5, front=True)
            rig.tick()
            if len(kinds(rig, 'route_stall')) > n:
                break
        self.assertEqual(len(kinds(rig, 'route_stall')), n + 1)
        self.assertEqual(kinds(rig, 'route_stall')[-1]['src'], 'depth')
        self.assertGreater(rig.ctx.now_ns - first, FAST_WINDOW_MS * MS)

    def test_the_thumb_stall_still_fires_while_the_depth_stall_is_used_up(self):
        rig = detour_rig(detour_card(stall=STALL))
        rig.leaf._fs_fires = [0, 0]                        # (a)가 창 안에서 이미 FAST_MAX번 났다
        for _ in range(21):
            rig.observe(0.0, thumb=THUMB)
            set_depth(rig, 0.5, 0.5, front=True)
            rig.tick()
        rig.step(0.0, thumb=THUMB)                         # 2200: 썸네일 막힘이 선다
        self.assertEqual(kinds(rig, 'route_stall'), [{'ms': 2000, 'diff': 0.0, 'src': 'thumb'}])
        self.assertEqual(len(kinds(rig, 'route_detour')), 1)

    def test_halt_clears_the_depth_stall_count_and_its_fire_log_but_start_keeps_the_log(self):
        rig = self.walking_rig()
        self.assertEqual([self.episode(rig) for _ in range(2)], [True, True])
        self.assertEqual(len(rig.leaf._fs_fires), 2)
        rig.leaf.start(rig.ctx)                            # start는 20초쯤마다 다시 불린다: 기록은 남는다
        self.assertEqual(len(rig.leaf._fs_fires), 2)
        rig.step(0.0)
        self.assertFalse(self.episode(rig))
        rig.halt()
        self.assertEqual(rig.leaf._fs_fires, [])
        rig.step(0.0)
        self.assertTrue(self.episode(rig))

    def test_halt_or_start_restarts_the_600_ms_count(self):
        for how in ('halt', 'start'):
            with self.subTest(how=how):
                rig = self.walking_rig()
                self.feed(rig, 100, 100)                   # 첫 True view
                self.feed(rig, 500, 300)                   # 400 ms
                self.assertEqual(rig.leaf._fs_first, 100 * MS)
                if how == 'halt':
                    rig.halt()
                else:
                    rig.leaf.start(rig.ctx)
                self.assertIsNone(rig.leaf._fs_first)
                self.assertIsNone(rig.leaf._fs_last)
                rig.snap.pop('view')                       # 옛 view가 새 셈의 첫 view가 되지 않게
                rig.step(0.0)                              # 다시 걷기 시작(조향을 받아들인다)
                self.feed(rig, 600, 100)                   # 여기서 다시 센다
                self.feed(rig, 1000, 400)                  # 400 ms: 끊기지 않았다면 900 ms라 여기서 났을 것
                self.assertEqual(kinds(rig, 'route_stall'), [])
                self.feed(rig, 1200, 100)                  # 600 ms
                self.assertEqual([e['ms'] for e in kinds(rig, 'route_stall')], [600])


class DepthLookTest(unittest.TestCase):
    """(b) 돈 뒤 앞 확인('look' 단계)."""

    @staticmethod
    def at_look(depth=True, front=False, age_ms=0, combat=False):
        """왼쪽 경로로 걷다 막혀 40도를 돌고(t=200에 30도, t=300에 10도) 돈 끝 틱(t=300)까지 간 rig."""
        rig = detour_rig(detour_card())
        rig.step(-30.0)
        rig.snap['blocked'] = True
        rig.step(-30.0)
        rig.snap['blocked'] = False
        if depth:
            set_depth(rig, 0.5, 0.5, front=front, age_ms=age_ms)
        if combat:
            rig.observe(-30.0)
            rig.snap['obs'].signals['combat'] = True
            rig.tick()
        else:
            rig.step(-30.0)
        return rig

    def test_blocked_view_after_the_turn_ends_the_step_and_starts_the_next_turn_in_the_same_tick(self):
        rig = self.at_look()
        self.assertEqual(rig.leaf._dt_phase, 'look')
        self.assertEqual(rig.leaf._dt_look_t0, 300 * MS)
        for _ in range(2):                                 # t=400, 500: view 300, 400은 돈 끝 + 100(400)보다 뒤가 아니다
            set_depth(rig, 0.5, 0.5, front=True)
            _, sent = rig.step(-30.0)
            self.assertEqual(sent, [])                     # 키는 뗀 채 기다린다
            self.assertEqual(rig.leaf._dt_phase, 'look')
        self.assertEqual(kinds(rig, 'route_detour_end'), [])
        set_depth(rig, 0.5, 0.5, front=True)
        _, sent = rig.step(-30.0)                          # t=600: view 500 > 400
        self.assertEqual(kinds(rig, 'route_detour_end'), [{'reason': 'still_blocked', 'ms': 400}])
        turns = kinds(rig, 'route_detour')
        self.assertEqual([(e['step'], e['turn_deg'], e['side'], e['bout']) for e in turns], [(1, 40.0, -1, 1), (2, 80.0, -1, 1)])
        self.assertEqual(sent[:3], [('release', 'w'), ('release', 'shift'), ('move', None, -600)])
        self.assertEqual(rig.leaf._dt_phase, 'turn')

    def test_clear_view_after_the_turn_walks(self):
        rig = self.at_look()
        for _ in range(2):
            set_depth(rig, 0.5, 0.5)
            rig.step(-30.0)
        set_depth(rig, 0.5, 0.5, front=False)
        _, sent = rig.step(-30.0)                          # t=600
        self.assertEqual(rig.leaf._dt_phase, 'walk')
        self.assertIn(('hold', 'w'), sent)
        self.assertEqual(kinds(rig, 'route_detour_end'), [])
        self.assertEqual(len(kinds(rig, 'route_detour')), 1)

    def test_a_view_that_never_comes_waits_700_ms_then_walks(self):
        for case in ('old_view', 'view_gone'):
            with self.subTest(case=case):
                rig = self.at_look()                       # 돈 끝 t=300, 이때의 view는 t=200
                if case == 'view_gone':
                    rig.snap.pop('view')
                for _ in range(6):                         # t=400..900: 700 ms가 안 됐다
                    _, sent = rig.step(-30.0)
                    self.assertEqual((rig.leaf._dt_phase, sent), ('look', []))
                _, sent = rig.step(-30.0)                  # t=1000: 700 ms
                self.assertEqual(rig.leaf._dt_phase, 'walk')
                self.assertIn(('hold', 'w'), sent)
                self.assertEqual(kinds(rig, 'route_detour_end'), [])

    def test_without_usable_depth_it_walks_at_once_like_before(self):
        for kw in ({'depth': False}, {'age_ms': 1500}, {'age_ms': -500}, {'combat': True}):
            with self.subTest(kw=kw):
                rig = self.at_look(**kw)
                self.assertEqual(rig.leaf._dt_phase, 'walk')
                self.assertEqual(sig(rig.sent), [('move', None, -200), ('hold', 'w')])   # 마지막 10도(왼쪽)를 돌고 곧바로 걷는다
                self.assertEqual(rig.leaf._dt_look_t0, 0)

    def test_halt_during_the_look_phase_ends_cleanly(self):
        rig = self.at_look()
        self.assertEqual(rig.leaf._dt_phase, 'look')
        sent = rig.halt()
        self.assertEqual(sent, [('release', 'w'), ('release', 'shift')])
        self.assertIsNone(rig.leaf._dt_phase)
        self.assertFalse(rig.leaf._pressed)
        self.assertEqual(kinds(rig, 'route_detour_end'), [{'reason': 'halted', 'ms': 100}])
        rig.halt()                                         # 두 번 불러도 한 번만 끝낸다
        self.assertEqual(len(kinds(rig, 'route_detour_end')), 1)
        rig.step(-30.0)
        self.assertIsNone(rig.leaf._dt_phase)              # look이 되살아나지 않는다

    def test_still_blocked_is_capped_per_bout(self):
        rig = detour_rig(detour_card())
        rig.step(-30.0)
        rig.snap['blocked'] = True
        rig.step(-30.0)
        rig.snap['blocked'] = False
        for _ in range(600):
            set_depth(rig, 0.5, 0.5, front=True)
            rig.step(-30.0)
            if 'walked' in [e['reason'] for e in kinds(rig, 'route_detour_end')]:
                break
        self.assertEqual([e['reason'] for e in kinds(rig, 'route_detour_end')], ['still_blocked'] * 6 + ['walked'])
        self.assertEqual(len(kinds(rig, 'route_detour')), 7)                 # 7번째 돌기 뒤에는 깊이를 무시하고 걷는다
        self.assertEqual({e['bout'] for e in kinds(rig, 'route_detour')}, {1})

    def test_the_cap_restarts_with_a_new_bout(self):
        rig = detour_rig(detour_card())
        rig.leaf._still_n, rig.leaf._still_bout = 6, rig.leaf._dt.bouts      # 이미 상한이던 묶음
        rig.step(-30.0)
        rig.snap['blocked'] = True
        rig.step(-30.0)                                    # 새 묶음 1
        self.assertEqual((rig.leaf._still_bout, rig.leaf._still_n), (1, 0))


class StallVetoTest(unittest.TestCase):
    """(c) 썸네일 막힘을 깊이 front로 거르기, 그리고 깊이가 없을 때의 동치."""

    @staticmethod
    def hit(front, age_ms=0):
        rig = detour_rig(detour_card(stall=STALL))
        for _ in range(21):
            rig.step(0.0, thumb=THUMB)
        if front is not None:
            set_depth_grid(rig, front, age_ms)
        rig.step(0.0, thumb=THUMB)                         # 2200: 썸네일 막힘이 선다
        return rig

    def test_open_front_vetoes_the_thumb_stall(self):
        for front in (0.3, 0.08, 0.49):
            with self.subTest(front=front):
                rig = self.hit(front)
                self.assertEqual(kinds(rig, 'route_stall'), [])
                self.assertEqual(kinds(rig, 'route_stall_veto'), [{'ms': 2000, 'diff': 0.0, 'front': front}])
                self.assertEqual(kinds(rig, 'route_detour'), [])
                self.assertIsNone(rig.leaf._dt_phase)

    def test_blocked_or_unknown_front_keeps_the_thumb_stall(self):
        for front, age_ms in ((0.6, 0), (1.2, 0), (0.5, 0), (None, 0), (0.3, 1500), (0.3, -500)):
            with self.subTest(front=front, age_ms=age_ms):
                rig = self.hit(front, age_ms)
                self.assertEqual(kinds(rig, 'route_stall'), [{'ms': 2000, 'diff': 0.0, 'src': 'thumb'}])
                self.assertEqual(kinds(rig, 'route_stall_veto'), [])
                self.assertEqual(len(kinds(rig, 'route_detour')), 1)

    def test_a_second_stall_within_the_window_is_not_vetoed_and_the_window_reopens_after_it(self):
        rig = detour_rig(detour_card(stall=STALL))
        log, seen, last_veto = [], 0, None
        for _ in range(400):                               # 앞이 늘 트여 보인다(front 0.1). 썸네일은 늘 그대로
            set_depth_grid(rig, 0.1)
            rig.step(0.0, thumb=THUMB)
            for kind, _data in rig.events[seen:]:
                if kind in ('route_stall', 'route_stall_veto'):
                    log.append((kind, rig.t_ms))
            seen = len(rig.events)
            if sum(1 for k, _ in log if k == 'route_stall_veto') >= 2:
                break
        self.assertEqual(log[0], ('route_stall_veto', 2200))                       # (1) front 0.1: 거른다
        self.assertEqual(log[1][0], 'route_stall')                                  # (2) 곧 다시 막히면 거르지 않는다
        self.assertLess(log[1][1] - 2200, 10000)
        for kind, t in log:                                                          # 거른 뒤 10초 안은 거르지 않고, 지나면 다시 거른다
            expect = 'route_stall_veto' if last_veto is None or t - last_veto > 10000 else 'route_stall'
            self.assertEqual(kind, expect, (kind, t, last_veto))
            if kind == 'route_stall_veto':
                last_veto = t
        vetoes = [t for k, t in log if k == 'route_stall_veto']
        self.assertEqual(len(vetoes), 2)                                            # (3) 10초 넘어 다시 거른다
        self.assertGreater(vetoes[1] - vetoes[0], 10000)
        self.assertGreaterEqual(len(kinds(rig, 'route_detour')), 1)

    def test_combat_turns_the_veto_off(self):
        rig = detour_rig(detour_card(stall=STALL))
        for _ in range(21):
            rig.step(0.0, thumb=THUMB)
        set_depth_grid(rig, 0.3)
        rig.observe(0.0, thumb=THUMB)
        rig.snap['obs'].signals['combat'] = True
        rig.tick()
        self.assertEqual([e['src'] for e in kinds(rig, 'route_stall')], ['thumb'])
        self.assertEqual(kinds(rig, 'route_stall_veto'), [])

    @staticmethod
    def scenario(stale_depth):
        """갇힘 → 돌아가기 → 막힘 신호로 또 돌아가기. 틱마다 보낸 입력과 사건을 모은다."""
        rig = detour_rig(detour_card(stall=STALL))
        if stale_depth:                                    # 늘 낡은 깊이(앞이 트였고 오른쪽이 트였다고 우길 값들)
            rig.snap.update({'view': {'t_ns': -10_000 * MS, 'grid': [[0.1] * 16 for _ in range(9)]},
                             'front_blocked': True, 'side_open_left': 0.0, 'side_open_right': 1.0})
        sent = []
        for _ in range(60):
            rig.step(0.0, thumb=THUMB)
            sent.append(sig(rig.sent))
        rig.snap['blocked'] = True
        rig.step(0.0, thumb=THUMB)
        sent.append(sig(rig.sent))
        rig.snap['blocked'] = False
        for _ in range(40):
            rig.step(0.0, thumb=THUMB)
            sent.append(sig(rig.sent))
        return sent, rig.events

    def test_unusable_depth_changes_neither_inputs_nor_events(self):
        base_sent, base_events = self.scenario(False)
        stale_sent, stale_events = self.scenario(True)
        self.assertEqual(stale_sent, base_sent)
        self.assertEqual(stale_events, base_events)
        names = [k for k, _ in base_events]
        self.assertIn('route_stall', names)
        self.assertIn('route_detour', names)
        self.assertNotIn('route_stall_veto', names)
        self.assertTrue(all(d['src'] == 'thumb' for k, d in base_events if k == 'route_stall'))
        self.assertTrue(all(d['side_src'] == 'track' for k, d in base_events if k == 'route_detour' and d['kind'] == 'turn'))
        self.assertTrue(all(d['reason'] in ('walked', 'blocked') for k, d in base_events if k == 'route_detour_end'))


class DepthHeadingTest(unittest.TestCase):
    """heading 중에는 깊이 보태기((a)(b)(c))가 꺼진다."""

    @staticmethod
    def heading_rig(card=None):
        rig = YawRig(card or detour_card())
        rig.step(-30.0)                                    # 100 ms
        rig.bb['route_bias'] = heading_of(deg=0.0, t_ms=200)
        rig.step(-30.0)                                    # 200 ms: heading 시작(err 0이라 전진)
        assert rig.leaf._hd is not None and rig.leaf._walk == (True, True)
        return rig

    def test_the_fast_stall_does_not_fire_during_a_heading(self):
        rig = self.heading_rig()
        for _ in range(20):
            rig.observe(-30.0)
            set_depth(rig, 0.5, 0.5, front=True)
            rig.tick()
        self.assertIsNotNone(rig.leaf._hd)
        self.assertEqual(kinds(rig, 'route_stall'), [])
        self.assertEqual(kinds(rig, 'route_detour'), [])

    def test_the_thumb_stall_is_not_vetoed_during_a_heading(self):
        rig = self.heading_rig(detour_card(stall=STALL))
        for _ in range(40):
            rig.observe(-30.0, thumb=THUMB)
            set_depth_grid(rig, 0.1)                       # 깊이는 앞이 트였다고 한다
            rig.tick()
        self.assertIsNotNone(rig.leaf._hd)
        self.assertEqual(kinds(rig, 'route_stall_veto'), [])
        self.assertEqual([e['src'] for e in kinds(rig, 'route_stall')], ['thumb'])
        self.assertEqual(len(kinds(rig, 'route_detour')), 1)

    def test_no_look_phase_after_a_detour_turn_during_a_heading(self):
        rig = self.heading_rig()
        rig.snap['blocked'] = True
        phases = []
        for _ in range(8):
            rig.observe(-30.0)
            set_depth(rig, 0.5, 0.5, front=True)           # 앞이 막혔다고 해도 기다리지 않는다
            rig.tick()
            rig.snap['blocked'] = False
            phases.append(rig.leaf._dt_phase)
        self.assertIsNotNone(rig.leaf._hd)
        self.assertEqual(phases[0], 'turn')
        self.assertIn('walk', phases)
        self.assertNotIn('look', phases)
        self.assertEqual(kinds(rig, 'route_detour_end'), [])


TWO = (-25.0, 60.0)                          # 편향 시험의 두 갈래(첫 원소가 주 판독)
FAR_FUTURE = 10_000 * MS


def two(rot: float, main: int = 0) -> list:
    ring = [wrap(b + rot) for b in TWO]
    return [ring[main], ring[1 - main]]


def bias_of(deg=58.0, t_ms=100, id=1, until_ns=FAR_FUTURE, src='test') -> dict:
    return {'deg': deg, 't_ns': int(t_ms * MS), 'until_ns': until_ns, 'src': src, 'id': id}


def bias_events(rig) -> list:
    return kinds(rig, 'route_bias')


class RouteBiasTest(unittest.TestCase):
    def start(self, card=None) -> Rig:
        rig = detour_rig(card or make_card())
        rig.step(TWO[0], branches=list(TWO))             # 100ms: 주 판독은 -25, 갈래는 -25와 60
        return rig

    def test_no_bias_gives_identical_intents_with_empty_bb_or_without_bb(self):
        seqs = []
        for mode in ('empty', 'none', 'absent'):
            rig = Rig(stats=True)
            if mode == 'none':
                rig.bb['route_bias'] = None
            elif mode == 'absent':
                del rig.ctx.bb
            out = []
            for k in range(12):
                br = rotated_set(swing(k), k)
                out.append(rig.step(br[0], branches=list(br)))
            seqs.append((out, dict(rig.stats), rig.leaf._steer._prev))
        self.assertEqual(seqs[0], seqs[1])
        self.assertEqual(seqs[0], seqs[2])

    def test_bias_adopts_the_branch_and_keeps_following_it_through_rotations(self):
        ref = self.start()
        _, sent = ref.step(wrap(TWO[0] - 30), branches=two(-30))   # 편향 없이: 지도가 -30도 돌면 주 판독 쪽을 따른다
        self.assertLess(dxs(sent)[0], 0)
        rig = self.start()
        rig.bb['route_bias'] = bias_of(deg=58.0, t_ms=100)
        _, sent = rig.step(wrap(TWO[0] - 30), branches=two(-30))
        self.assertGreater(dxs(sent)[0], 0)                          # 60도 갈래(지금 30도)로 오른쪽
        self.assertEqual(bias_events(rig), [{'id': 1, 'src': 'test', 'applied': True, 'reason': 'ok', 'deg': 58.0, 'pick': 60.0}])
        rot = -30.0
        for step_rot in (35.0, -40.0, 45.0, -20.0):                  # 관측마다 45도 이하로 돌고 주 판독은 낡은 갈래다
            rot += step_rot
            _, sent = rig.step(two(rot, main=1)[0], branches=two(rot, main=1))
            self.assertTrue(_diff(rig.leaf._steer._prev, wrap(60.0 + rot)) < 1e-9)
        self.assertEqual(len(bias_events(rig)), 1)                   # 같은 id는 다시 다루지 않는다

    def test_bias_on_the_current_observation_itself(self):
        rig = detour_rig(make_card())
        rig.bb['route_bias'] = bias_of(deg=60.0, t_ms=100)
        rig.step(TWO[0], branches=list(TWO))
        self.assertEqual([(e['applied'], e['reason']) for e in bias_events(rig)], [(True, 'ok')])
        self.assertTrue(_diff(rig.leaf._steer._prev, 60.0) < 1e-9)

    def test_far_when_no_branch_is_within_40_degrees(self):
        rig = self.start()
        rig.bb['route_bias'] = bias_of(deg=-170.0)
        rig.step(TWO[0], branches=list(TWO))
        got = bias_events(rig)
        self.assertEqual([(e['applied'], e['reason']) for e in got], [(False, 'far')])
        self.assertEqual(got[0]['deg'], -170.0)
        self.assertTrue(_diff(rig.leaf._steer._prev, TWO[0]) < 1e-9)
        rig.step(TWO[0], branches=list(TWO))
        self.assertEqual(len(bias_events(rig)), 1)                   # 같은 id는 한 번만
        rig.bb['route_bias'] = bias_of(deg=60.0 - 40.0 - 1.0, id=2)  # 가장 가까운 갈래가 41도 밖
        rig.step(TWO[0], branches=list(TWO))
        self.assertEqual([e['reason'] for e in bias_events(rig)], ['far', 'far'])
        rig.bb['route_bias'] = bias_of(deg=60.0 - 39.0, id=3)        # 39도는 안
        rig.step(TWO[0], branches=list(TWO))
        self.assertEqual([e['reason'] for e in bias_events(rig)][-1], 'ok')

    def test_no_frame_when_no_history_entry_is_within_150ms(self):
        rig = self.start()
        rig.bb['route_bias'] = bias_of(t_ms=100 - 151)              # 가장 가까운 관측이 151ms 밖
        rig.step(TWO[0], branches=list(TWO))
        self.assertEqual([(e['applied'], e['reason'], e['pick']) for e in bias_events(rig)], [(False, 'no_frame', None)])
        rig.step(TWO[0], branches=list(TWO))
        self.assertEqual(len(bias_events(rig)), 1)
        rig = detour_rig(make_card())
        rig.step(TWO[0], branches=[TWO[0]])                          # 100ms 관측은 갈래 하나
        rig.bb['route_bias'] = bias_of(t_ms=40)                      # 가까운 100ms(갈래 하나)가 bias 프레임이다. 58도와 -25는 40도 밖
        rig.step(TWO[0], branches=list(TWO))
        self.assertEqual([(e['reason'], e['pick']) for e in bias_events(rig)], [('far', TWO[0])])
        rig = detour_rig(make_card())
        rig.bb['route_bias'] = bias_of(t_ms=150)                     # 100ms 관측이 50ms 안이면 맞는다
        rig.step(TWO[0], branches=list(TWO))
        self.assertEqual([e['reason'] for e in bias_events(rig)], ['ok'])

    def test_lost_when_a_later_entry_has_a_single_branch_or_fails_to_match(self):
        rig = self.start()
        rig.step(TWO[0], branches=[TWO[0]])                          # 200ms: 갈래 하나
        rig.bb['route_bias'] = bias_of(t_ms=100)
        rig.step(TWO[0], branches=list(TWO))
        self.assertEqual([(e['applied'], e['reason'], e['pick']) for e in bias_events(rig)], [(False, 'lost', 60.0)])
        rig.step(TWO[0], branches=list(TWO))
        self.assertEqual(len(bias_events(rig)), 1)
        rig = self.start()
        rig.step(wrap(TWO[0] + 170), branches=two(170))              # 200ms: 170도 돌았다(MAX_SHIFT_DEG 밖, 카운터 없는 기대각 60에서 JUMP_DEG 밖)
        rig.bb['route_bias'] = bias_of(t_ms=100)
        rig.step(wrap(TWO[0] + 170), branches=two(170))
        self.assertEqual([e['reason'] for e in bias_events(rig)], ['lost'])

    def test_expired_is_reported_once_at_first_sight(self):
        rig = self.start()
        rig.bb['route_bias'] = bias_of(until_ns=200 * MS)           # 다음 관측(200ms)이 until_ns와 같다
        rig.step(TWO[0], branches=list(TWO))
        self.assertEqual([(e['applied'], e['reason'], e['pick']) for e in bias_events(rig)], [(False, 'expired', None)])
        self.assertTrue(_diff(rig.leaf._steer._prev, TWO[0]) < 1e-9)
        rig.step(TWO[0], branches=list(TWO))
        self.assertEqual(len(bias_events(rig)), 1)

    def test_a_new_id_applies_again(self):
        rig = self.start()
        rig.bb['route_bias'] = bias_of(deg=-170.0, id=1)
        rig.step(TWO[0], branches=list(TWO))
        rig.bb['route_bias'] = bias_of(deg=58.0, t_ms=200, id=2)
        rig.step(TWO[0], branches=list(TWO))
        self.assertEqual([(e['id'], e['reason']) for e in bias_events(rig)], [(1, 'far'), (2, 'ok')])
        self.assertTrue(_diff(rig.leaf._steer._prev, 60.0) < 1e-9)
        rig.bb['route_bias'] = bias_of(deg=-20.0, t_ms=300, id=3)
        rig.step(TWO[0], branches=list(TWO))
        self.assertEqual([(e['id'], e['reason']) for e in bias_events(rig)][-1], (3, 'ok'))
        self.assertTrue(_diff(rig.leaf._steer._prev, TWO[0]) < 1e-9)

    def test_malformed_bias_is_ignored_without_event_or_change(self):
        good = bias_of()
        bad = [
            [], 'x', 5, {k: v for k, v in good.items() if k != 'id'}, {k: v for k, v in good.items() if k != 'deg'},
            {k: v for k, v in good.items() if k != 't_ns'}, {k: v for k, v in good.items() if k != 'until_ns'},
            {k: v for k, v in good.items() if k != 'src'}, dict(good, deg=True), dict(good, deg=float('nan')),
            dict(good, deg=float('inf')), dict(good, deg='58'), dict(good, id=[1]), dict(good, id=float('nan')), dict(good, id=None),
            dict(good, t_ns=True), dict(good, t_ns=float('nan')), dict(good, until_ns=float('nan')),
            dict(good, until_ns=False), dict(good, src=None)]
        ref = self.start()
        want = ref.step(wrap(TWO[0] - 30), branches=two(-30))
        for raw in bad:
            rig = self.start()
            rig.bb['route_bias'] = raw
            self.assertEqual(rig.step(wrap(TWO[0] - 30), branches=two(-30)), want, raw)
            self.assertEqual(bias_events(rig), [], raw)
            self.assertEqual((rig.leaf._steer._prev, rig.leaf._steer._track), (ref.leaf._steer._prev, ref.leaf._steer._track), raw)

    def test_detour_after_an_adopted_bias_turns_to_the_bias_branch_side(self):
        for biased, side in ((False, -1), (True, 1)):
            rig = self.start(detour_card())
            if biased:
                rig.bb['route_bias'] = bias_of(deg=58.0, t_ms=100)
            rig.step(wrap(TWO[0] - 30), branches=two(-30))           # 갈래는 -55와 30
            rig.snap['blocked'] = True
            rig.step(wrap(TWO[0] - 30), branches=two(-30))
            rig.snap['blocked'] = False
            got = kinds(rig, 'route_detour')
            self.assertEqual([(e['kind'], e['side']) for e in got], [('turn', side)], biased)
            self.assertEqual([e['applied'] for e in bias_events(rig)], [True] if biased else [])

    def test_string_id_applies_and_is_handled_once(self):
        rig = self.start()
        rig.bb['route_bias'] = bias_of(deg=58.0, t_ms=100, id='a1b2')
        for _ in range(3):
            rig.step(TWO[0], branches=list(TWO))
        self.assertEqual([(e['id'], e['reason']) for e in bias_events(rig)], [('a1b2', 'ok')])
        rig.bb['route_bias'] = bias_of(deg=-20.0, t_ms=400, id='c3d4')
        rig.step(TWO[0], branches=list(TWO))
        self.assertEqual([(e['id'], e['reason']) for e in bias_events(rig)], [('a1b2', 'ok'), ('c3d4', 'ok')])

    def test_time_going_backwards_clears_the_history(self):
        rig = self.start()
        rig.step(TWO[0], branches=list(TWO))                          # 200ms
        self.assertEqual(len(rig.leaf._hist), 2)
        rig.bb['route_bias'] = bias_of(t_ms=200)
        rig.step(TWO[0], branches=list(TWO), dt_ms=-250)              # -50ms: 시각이 뒤로 갔다
        self.assertEqual([h[0] for h in rig.leaf._hist], [-50 * MS])
        self.assertEqual([(e['applied'], e['reason']) for e in bias_events(rig)], [(False, 'no_frame')])

    def test_turn_sign_is_carried_into_the_temporary_steer(self):
        rig = self.start()
        rig.step(TWO[0], branches=list(TWO))
        self.assertEqual(rig.leaf._steer._turn_sign, -1)              # -25도로 왼쪽으로 돌았다
        self.assertEqual(rig.leaf._carry_bias(60.0, 100 * MS), (60.0, 'ok'))
        self.assertEqual(rig.leaf._steer._turn_sign, -1)

    def test_carry_through_intermediate_observations_moves_the_pick_by_the_cumulative_rotation(self):
        rig = self.start()
        rot = 0.0
        for step_rot in (20.0, -15.0, 30.0, 10.0):                    # 중간 관측 넷(주 판독은 따르던 -25 갈래)
            rot += step_rot
            rig.step(two(rot)[0], branches=two(rot))
        self.assertTrue(_diff(rig.leaf._steer._prev, wrap(TWO[0] + rot)) < 1e-9)
        rig.bb['route_bias'] = bias_of(deg=58.0, t_ms=100)
        rot += 20.0                                                   # 누적 65도: 이어 옮기지 않으면 한 번에 맞출 수 없다
        rig.step(two(rot)[0], branches=two(rot))
        self.assertEqual([(e['applied'], e['reason'], e['pick']) for e in bias_events(rig)], [(True, 'ok', 60.0)])
        self.assertTrue(_diff(rig.leaf._steer._prev, wrap(60.0 + rot)) < 1e-9)

    def test_boundaries_are_inclusive(self):
        for kw, reason in ((dict(t_ms=100 - 150), 'ok'),               # 정확히 150ms
                           (dict(t_ms=100 - 150, deg=20.0), 'ok'),     # 정확히 40도 (60과)
                           (dict(until_ns=200 * MS + 1), 'ok'),        # 지금(200ms)이 until_ns - 1
                           (dict(t_ms=100 - 150 - 0.001), 'no_frame'),
                           (dict(until_ns=200 * MS), 'expired')):
            rig = self.start()
            rig.bb['route_bias'] = bias_of(**kw)
            rig.step(TWO[0], branches=list(TWO))
            self.assertEqual([e['reason'] for e in bias_events(rig)], [reason], kw)


class YawRig(Rig):
    """Rig에 look_dx_total·last_look_ns를 단다: 받아들인 move의 dx를 세고 시각을 적는다. other_look이 남이 보낸 look을 흉내 낸다."""

    def __init__(self, card=None, **kw) -> None:
        self.look_dx_total = 0
        self.last_look_ns = -10**18
        super().__init__(card, **kw)
        self.events = []
        self.ctx.emit = lambda src, kind, data: (check_event(kind, data), self.events.append((kind, data)))

    def send(self, intent) -> bool:
        ok = super().send(intent)
        if ok and intent.kind == 'move':
            self.look_dx_total += intent.dx
            self.last_look_ns = int(self.t_ms * MS)
        return ok

    def other_look(self, deg: float) -> None:
        self.look_dx_total += int(deg * 20)
        self.last_look_ns = int(self.t_ms * MS)


def resume_after(rig, deg=0.0, dt_ms=2000, bearing=80.0, branches=(80.0, -90.0)):
    """0도 갈래를 따르다 halt, 남이 deg도 돌리고 dt_ms 뒤 재개해 첫 관측의 (status, sent)를 준다."""
    rig.step(0.0, branches=[0.0, 170.0])
    rig.halt()
    if deg:
        rig.other_look(deg)
    rig.leaf.start(rig.ctx)
    return rig.step(bearing, branches=list(branches), dt_ms=dt_ms)


class ReanchorTest(unittest.TestCase):
    def test_steer_reanchor_without_memory_or_with_old_memory_does_nothing(self):
        steer = RouteSteer()
        self.assertIsNone(steer.reanchor(-90.0, 0, (80.0, -90.0)))
        steer.step(0.0, 0, (0.0, 170.0))
        before = (steer._track, steer._prev, steer._set, steer._track_ns)
        self.assertIsNone(steer.reanchor(-90.0, int((YAW_MEMORY_MS + 1) * MS), (-90.0, 80.0)))
        self.assertEqual((steer._track, steer._prev, steer._set, steer._track_ns), before)

    def test_steer_reanchor_picks_the_branch_nearest_the_expected_angle(self):
        steer = RouteSteer()
        steer.step(20.0, 0, (20.0, 170.0))                       # 20도 따르는 중: 10도 돌고 남은 10도
        seen, sign = steer.seen, steer._turn_sign
        self.assertEqual(steer.reanchor(60.0, 500 * MS, (170.0, 70.0, -100.0)), 70.0)   # 기대 70
        self.assertEqual((steer._prev, steer._track, steer._track_ns), (70.0, 70.0, 500 * MS))
        self.assertEqual((steer._set, steer._cand), ((170.0, 70.0, -100.0), []))
        self.assertEqual((steer.seen, steer._turn_sign), (seen, sign))

    def test_steer_reanchor_miss_drops_the_memory_and_the_next_step_uses_the_main_reading(self):
        for branches in ((), (80.0, 170.0)):
            steer = RouteSteer()
            steer.step(0.0, 0, (0.0, 170.0))
            self.assertIsNone(steer.reanchor(-90.0, 100 * MS, branches))
            self.assertEqual((steer._track, steer._prev, steer._set, steer._cand), (None, None, (), []))
            steer.step(80.0, 200 * MS, (80.0, 170.0))
            self.assertEqual(steer._prev, 80.0)

    def test_steer_reanchor_tolerance_is_reanchor_deg(self):
        steer = RouteSteer()
        steer.step(0.0, 0, (0.0, 170.0))
        self.assertEqual(steer.reanchor(0.0, 100 * MS, (REANCHOR_DEG, 170.0)), REANCHOR_DEG)
        steer = RouteSteer()
        steer.step(0.0, 0, (0.0, 170.0))
        self.assertIsNone(steer.reanchor(0.0, 100 * MS, (REANCHOR_DEG + 0.5, 170.0)))

    def test_a_missing_counter_leaves_halt_and_resume_as_before(self):
        rig = detour_rig(make_card())
        _, sent = resume_after(rig)
        self.assertEqual(dxs(sent), [600])                       # RESYNC_MS가 지나 주 판독 80으로 떨어진다
        self.assertEqual(kinds(rig, 'route_reanchor'), [])

    def test_a_malformed_counter_is_ignored_like_a_missing_one(self):
        for bad in (None, True, 90.0, '1800'):
            rig = detour_rig(make_card())
            rig.look_dx_total = bad
            _, sent = resume_after(rig)
            self.assertEqual(dxs(sent), [600], bad)
            self.assertEqual(kinds(rig, 'route_reanchor'), [], bad)

    def test_other_rotation_while_halted_rotates_the_followed_branch(self):
        rig = YawRig()
        _, sent = resume_after(rig, deg=90.0)                    # 카메라가 오른쪽으로 90도: 0 갈래는 -90에 보인다
        self.assertEqual(kinds(rig, 'route_reanchor'), [
            {'rot_deg': -90.0, 'expected': -90.0, 'pick': -90.0, 'ok': True, 'age_ms': 2000}])
        self.assertEqual(dxs(sent), [-600])                      # -90 쪽(주 판독 80이 아니다)
        self.assertAlmostEqual(_diff(rig.leaf._steer._prev, -90.0), 0.0, places=6)

    def test_left_rotation_by_another_goes_the_other_way(self):
        rig = YawRig()
        _, sent = resume_after(rig, deg=-60.0, bearing=-100.0, branches=(-100.0, 60.0))
        self.assertEqual(kinds(rig, 'route_reanchor')[0]['expected'], 60.0)
        self.assertEqual(dxs(sent), [600])

    def test_no_branch_near_the_expected_angle_falls_back_to_the_main_reading(self):
        rig = YawRig()
        _, sent = resume_after(rig, deg=90.0, branches=(80.0, 170.0))   # 기대 -90에서 100도 이상 떨어졌다
        self.assertEqual(kinds(rig, 'route_reanchor'), [
            {'rot_deg': -90.0, 'expected': -90.0, 'pick': None, 'ok': False, 'age_ms': 2000}])
        self.assertEqual(dxs(sent), [600])

    def test_old_memory_is_not_reanchored_and_makes_no_event(self):
        rig = YawRig()
        _, sent = resume_after(rig, deg=90.0, dt_ms=YAW_MEMORY_MS + 500)
        self.assertEqual(kinds(rig, 'route_reanchor'), [])
        self.assertEqual(dxs(sent), [600])
        rig = YawRig()                                           # 정확히 YAW_MEMORY_MS는 아직 안이다
        resume_after(rig, deg=90.0, dt_ms=YAW_MEMORY_MS)
        self.assertEqual([e['ok'] for e in kinds(rig, 'route_reanchor')], [True])

    def test_own_moves_are_not_taken_for_external_rotation(self):
        rig = YawRig()
        for _ in range(8):
            rig.step(30.0, branches=[30.0, -150.0])
        self.assertTrue(rig.look_dx_total > 0)
        self.assertEqual(kinds(rig, 'route_reanchor'), [])

    def test_own_detour_turns_are_absorbed_too(self):
        rig = YawRig(detour_card())
        rig.step(30.0, branches=[30.0, -150.0])
        rig.snap['blocked'] = True
        for _ in range(6):
            rig.step(30.0, branches=[30.0, -150.0])
        self.assertTrue(kinds(rig, 'route_detour'))
        self.assertTrue(rig.look_dx_total > 600)                 # 돌아가기 회전이 센 값에 들어 있다
        self.assertEqual(kinds(rig, 'route_reanchor'), [])

    def test_resume_without_rotation_beyond_resync_still_keeps_the_followed_branch(self):
        rig = YawRig()
        rig.step(0.0, branches=[0.0, 170.0])
        rig.halt()
        rig.leaf.start(rig.ctx)
        _, sent = rig.step(170.0, branches=[170.0, 10.0], dt_ms=1500)   # 주 판독은 뒤쪽 170
        self.assertEqual(kinds(rig, 'route_reanchor'), [
            {'rot_deg': 0.0, 'expected': 0.0, 'pick': 10.0, 'ok': True, 'age_ms': 1500}])
        self.assertEqual(dxs(sent), [100])                       # 10도 갈래의 절반
        self.assertAlmostEqual(_diff(rig.leaf._steer._prev, 10.0), 0.0, places=6)

    def test_quick_resume_without_rotation_behaves_the_same_with_or_without_the_counter(self):
        def run(rig, branches):
            rig.step(0.0, branches=[0.0, 170.0])
            rig.halt()
            rig.leaf.start(rig.ctx)
            out = [rig.step(120.0, branches=branches, dt_ms=300) for _ in range(2)]    # RESYNC_MS 안에서 120도로 튄다
            steer = rig.leaf._steer
            return out, dict(rig.stats), steer._track, steer._prev, steer._cand

        for branches in ([], [120.0]):
            plain = run(Rig(stats=True), branches)
            counted_rig = YawRig(stats=True)
            counted = run(counted_rig, branches)
            self.assertEqual(counted, plain, branches)
            self.assertEqual(plain[1]['jumps'], 2, branches)             # 튀는 판독은 SWITCH_N 보호를 받는다
            self.assertEqual(kinds(counted_rig, 'route_reanchor'), [])

    def test_a_look_just_before_the_frame_defers_the_reanchor_to_the_next_frame(self):
        rig = YawRig()
        rig.step(0.0, branches=[0.0, 170.0])
        rig.halt()
        rig.other_look(90.0)
        rig.leaf.start(rig.ctx)
        status, sent = rig.step(0.0, branches=[0.0, 170.0], dt_ms=50)     # 아직 돌기 전 화면
        self.assertEqual((status, dxs(sent)), (R, []))
        self.assertEqual(kinds(rig, 'route_reanchor'), [])
        self.assertEqual(rig.leaf._steer._track, 0.0)                     # 이 화면으로 조향 상태를 바꾸지 않았다
        _, sent = rig.step(80.0, branches=[-90.0, 80.0], dt_ms=200)
        self.assertEqual(kinds(rig, 'route_reanchor'), [
            {'rot_deg': -90.0, 'expected': -90.0, 'pick': -90.0, 'ok': True, 'age_ms': 250}])
        self.assertEqual(dxs(sent), [-600])

    def test_look_exactly_settle_ms_before_the_frame_is_not_deferred(self):
        rig = YawRig()
        rig.step(0.0, branches=[0.0, 170.0])
        rig.halt()
        rig.other_look(90.0)
        rig.leaf.start(rig.ctx)
        rig.step(-90.0, branches=[-90.0, 80.0], dt_ms=LOOK_SETTLE_MS)
        self.assertEqual([e['ok'] for e in kinds(rig, 'route_reanchor')], [True])

    def test_missing_or_malformed_last_look_skips_the_settle_check(self):
        for bad in ('absent', None, True, 5.5):
            rig = YawRig()
            rig.step(0.0, branches=[0.0, 170.0])
            rig.halt()
            rig.other_look(90.0)
            if bad == 'absent':
                del rig.last_look_ns
            else:
                rig.last_look_ns = bad
            rig.leaf.start(rig.ctx)
            rig.step(-90.0, branches=[-90.0, 80.0], dt_ms=10)
            self.assertEqual([e['ok'] for e in kinds(rig, 'route_reanchor')], [True], bad)

    def test_restart_on_the_same_frame_does_not_absorb_the_outside_look(self):
        rig = YawRig()
        rig.step(0.0, branches=[0.0, 170.0])
        rig.halt()
        rig.other_look(90.0)
        rig.leaf.start(rig.ctx)
        status, sent = rig.tick()                                         # 새 관측 없이 다시 시작한 틱
        self.assertEqual(kinds(rig, 'route_reanchor'), [])
        rig.step(-90.0, branches=[-90.0, 80.0], dt_ms=2000)
        self.assertEqual([(e['rot_deg'], e['ok']) for e in kinds(rig, 'route_reanchor')], [(-90.0, True)])

    def test_outside_look_while_the_leaf_keeps_running_is_reanchored(self):
        rig = YawRig()
        rig.step(0.0, branches=[0.0, 170.0])
        rig.other_look(90.0)                                              # halt 없이 남이 시점을 돌렸다
        _, sent = rig.step(80.0, branches=[80.0, -90.0], dt_ms=200)
        self.assertEqual(kinds(rig, 'route_reanchor'), [
            {'rot_deg': -90.0, 'expected': -90.0, 'pick': -90.0, 'ok': True, 'age_ms': 200}])
        self.assertEqual(dxs(sent), [-600])

    def test_rotation_by_another_is_used_once(self):
        rig = YawRig()
        resume_after(rig, deg=90.0)
        rig.step(80.0, branches=[80.0, -90.0])
        rig.step(80.0, branches=[80.0, -90.0])
        self.assertEqual(len(kinds(rig, 'route_reanchor')), 1)


class EndHoldTest(unittest.TestCase):
    """앞쪽 갈래를 따르다 뒤쪽 판독만 남으면(끝 전환) END_HOLD_MS 동안 기다린다. 프레임 간격은 100 ms."""

    def start(self, first=0.0, branches=(0.0, 170.0)) -> Rig:
        rig = detour_rig(make_card())
        rig.step(first, branches=list(branches) if branches is not None else None)          # 100 ms: 앞 갈래를 따른다
        return rig

    def hold_then_switch(self, rig, bearing, branches):
        """200 ms부터 뒤쪽 판독만 보낸다. 1.5초 전까지는 돌지 않고 1700 ms(후보 열 시작 + 1500 ms)에 돈다."""
        for i in range(1, 16):
            status, sent = rig.step(bearing, branches=branches)
            self.assertEqual((status, dxs(sent)), (R, []), i)
            self.assertEqual(len(kinds(rig, 'route_end')), 1, i)
            self.assertEqual(kinds(rig, 'route_end_switch'), [], i)
        self.assertEqual(rig.leaf._steer.ends, 1)
        _, sent = rig.step(bearing, branches=branches)
        self.assertGreater(dxs(sent)[0], 0)
        self.assertEqual(kinds(rig, 'route_end_switch'), [{'angle': round(bearing, 1), 'held_ms': 1500}])
        self.assertEqual((rig.leaf._steer.ends, rig.leaf._steer.end_switches, rig.leaf._steer.switches), (1, 1, 1))

    def test_the_front_branch_vanishing_waits_for_the_hold_before_turning_behind(self):
        rig = self.start()
        for i in range(SWITCH_N):                                          # 0.4초(SWITCH_N 프레임)
            _, sent = rig.step(170.0, branches=[170.0])
            self.assertEqual(dxs(sent), [], i)
        self.assertEqual(kinds(rig, 'route_end'), [
            {'track': 0.0, 'angle': 170.0, 'branches': [170.0], 'hold_ms': END_HOLD_MS, 'blocked_by_bias': False}])
        rig = self.start()
        self.hold_then_switch(rig, 170.0, [170.0])

    def test_a_main_reading_behind_with_no_front_branch_also_waits(self):
        rig = self.start()
        self.hold_then_switch(rig, 175.0, [175.0, -130.0, -140.0])

    def test_the_hold_is_not_cut_short_by_resync_while_observations_continue(self):
        rig = self.start()
        for _ in range(12):                                                # 1.2초: 마지막 받아들임에서 RESYNC_MS를 넘었다
            _, sent = rig.step(170.0, branches=[170.0])
            self.assertEqual(dxs(sent), [])
        self.assertEqual((rig.leaf._steer.ends, rig.leaf._steer.end_switches, rig.leaf._steer.switches), (1, 0, 0))

    def test_a_long_observation_gap_still_resyncs_to_the_main_reading(self):
        steer = RouteSteer()
        steer.step(0.0, 0, (0.0, 170.0))
        self.assertIsNone(steer.step(170.0, 100 * MS, (170.0,)))
        got = steer.step(170.0, int((100 + RESYNC_MS + 1) * MS), (170.0,))   # 후보 열이 끊긴 지 RESYNC_MS를 넘었다
        self.assertIsNotNone(got)
        self.assertEqual((steer.ends, steer.end_switches), (1, 0))

    def test_a_memory_that_is_behind_or_sideways_switches_after_switch_n_without_a_hold(self):
        for follow, reading in ((100.0, 170.0), (-100.0, -170.0), (140.0, -170.0)):     # 기억 70, -70, 110(모두 앞쪽이 아니다)
            rig = self.start(follow, branches=None)
            for i in range(SWITCH_N - 1):
                _, sent = rig.step(reading)
                self.assertEqual(dxs(sent), [], (follow, i))
            _, sent = rig.step(reading)
            self.assertEqual(len(dxs(sent)), 1, follow)
            self.assertEqual(kinds(rig, 'route_end'), [], follow)
            self.assertEqual(kinds(rig, 'route_end_switch'), [], follow)
            self.assertEqual((rig.leaf._steer.ends, rig.leaf._steer.end_switches, rig.leaf._steer.switches), (0, 0, 1), follow)

    def test_a_reading_that_is_not_behind_switches_after_switch_n(self):
        rig = self.start()
        for i in range(SWITCH_N - 1):
            _, sent = rig.step(90.0, branches=[90.0])
            self.assertEqual(dxs(sent), [], i)
        _, sent = rig.step(90.0, branches=[90.0])
        self.assertEqual(len(dxs(sent)), 1)
        self.assertEqual((kinds(rig, 'route_end'), kinds(rig, 'route_end_switch')), ([], []))
        self.assertEqual((rig.leaf._steer.ends, rig.leaf._steer.end_switches), (0, 0))

    def test_an_adopted_bias_blocks_the_end_switch_until_its_until_ns(self):
        rig = self.start()
        rig.bb['route_bias'] = bias_of(deg=0.0, t_ms=100, until_ns=rig.ctx.now_ns + 20_000 * MS)
        rig.step(0.0, branches=[0.0, 170.0])                               # 200 ms: 편향을 채택한다
        self.assertEqual([e['reason'] for e in bias_events(rig)], ['ok'])
        self.assertEqual(rig.leaf._steer.hold_behind_until_ns, rig.ctx.now_ns + 19_900 * MS)
        while rig.t_ms < 3000:                                             # 1.5초가 지나고도 3초까지 돌지 않는다
            _, sent = rig.step(170.0, branches=[170.0])
            self.assertEqual(dxs(sent), [], rig.t_ms)
        self.assertEqual([e['blocked_by_bias'] for e in kinds(rig, 'route_end')], [True])
        self.assertEqual((kinds(rig, 'route_end_switch'), rig.leaf._steer.end_switches), ([], 0))

    def test_the_end_switch_happens_once_the_bias_until_ns_passes(self):
        rig = self.start()
        rig.bb['route_bias'] = bias_of(deg=0.0, t_ms=100, until_ns=2700 * MS)
        rig.step(0.0, branches=[0.0, 170.0])                               # 200 ms
        while rig.t_ms < 2600:
            _, sent = rig.step(170.0, branches=[170.0])
            self.assertEqual(dxs(sent), [], rig.t_ms)
        _, sent = rig.step(170.0, branches=[170.0])                        # 2700 ms == until_ns
        self.assertEqual(len(dxs(sent)), 1)
        self.assertEqual(kinds(rig, 'route_end_switch'), [{'angle': 170.0, 'held_ms': 2400}])

    def test_a_bias_that_is_not_adopted_leaves_the_hold_alone(self):
        rig = self.start()
        rig.bb['route_bias'] = bias_of(deg=-90.0, t_ms=100)                # far
        rig.step(0.0, branches=[0.0, 170.0])
        self.assertEqual([e['reason'] for e in bias_events(rig)], ['far'])
        self.assertIsNone(rig.leaf._steer.hold_behind_until_ns)

    def test_the_front_branch_returning_during_the_hold_keeps_walking_forward(self):
        rig = self.start()
        for _ in range(5):                                                 # 200~600 ms
            rig.step(170.0, branches=[170.0])
        _, sent = rig.step(2.0, branches=[2.0, 170.0])                     # 700 ms: 앞 갈래가 돌아왔다
        self.assertEqual(dxs(sent), [])
        self.assertEqual(rig.leaf._steer._cand, [])
        self.assertFalse(rig.leaf._steer.end_holding)
        self.assertAlmostEqual(rig.leaf._steer._track, 2.0)
        self.assertIn(('hold', 'w'), sig(rig.sent))
        for _ in range(20):                                                # 1.5초가 훨씬 지나도 그대로 앞 갈래다
            _, sent = rig.step(2.0, branches=[2.0, 170.0])
            self.assertEqual(dxs(sent), [])
        self.assertEqual((len(kinds(rig, 'route_end')), kinds(rig, 'route_end_switch')), (1, []))
        self.assertEqual(rig.leaf._steer.end_switches, 0)

    def test_a_new_hold_is_counted_again_after_the_candidate_row_is_cleared(self):
        rig = self.start()
        for _ in range(3):
            rig.step(170.0, branches=[170.0])
        rig.step(2.0, branches=[2.0, 170.0])
        for _ in range(3):
            rig.step(170.0, branches=[170.0])
        self.assertEqual(len(kinds(rig, 'route_end')), 2)
        self.assertEqual(rig.leaf._steer.ends, 2)

    def behind(self, rig, bearings):
        """뒤쪽(또는 그 근처) 판독을 100 ms 간격으로 보내고 (시각, 이번 틱에 돌았는가)를 모은다."""
        out = []
        for b in bearings:
            _, sent = rig.step(b, branches=[b])
            out.append((rig.t_ms, bool(dxs(sent))))
        return out

    def test_a_reading_inside_150_degrees_does_not_end_the_hold(self):
        rig = self.start()
        got = self.behind(rig, [170.0] * 3 + [140.0] + [170.0] * 12)            # 200~1700 ms
        self.assertEqual([t for t, turned in got if turned], [1700])
        self.assertEqual(kinds(rig, 'route_end_switch'), [{'angle': 170.0, 'held_ms': 1500}])
        self.assertEqual(rig.leaf._steer.ends, 1)

    def test_a_reading_inside_150_degrees_does_not_end_the_hold_under_a_bias(self):
        rig = self.start()
        rig.bb['route_bias'] = bias_of(deg=0.0, t_ms=100, until_ns=rig.ctx.now_ns + 20_000 * MS)
        rig.step(0.0, branches=[0.0, 170.0])
        got = self.behind(rig, [170.0] * 3 + [145.0] + [170.0] * 25)            # 300~3300 ms
        self.assertEqual([t for t, turned in got if turned], [])
        self.assertEqual((rig.leaf._steer.ends, rig.leaf._steer.end_switches), (1, 0))

    def test_a_reading_that_is_not_behind_in_the_hold_does_not_resync_the_leaf_to_behind(self):
        rig = self.start()
        got = self.behind(rig, [170.0] * 11 + [90.0] + [170.0] * 3)             # 200~1200 ms 뒤, 1300 ms 90, 1400~1600 ms 뒤
        self.assertEqual([t for t, turned in got if turned], [])
        self.assertEqual((rig.leaf._steer.ends, rig.leaf._steer.end_switches), (1, 0))
        self.assertTrue(rig.leaf._steer.end_holding)
        rig = self.start()
        rig.bb['route_bias'] = bias_of(deg=0.0, t_ms=100, until_ns=rig.ctx.now_ns + 20_000 * MS)
        rig.step(0.0, branches=[0.0, 170.0])
        got = self.behind(rig, ([170.0] * 11 + [90.0]) * 2 + [170.0] * 8)       # 90이 끼어도 until_ns 전에는 돌지 않는다
        self.assertEqual([t for t, turned in got if turned], [])

    def test_a_single_odd_reading_after_the_hold_has_passed_does_not_switch_to_it(self):
        rig = self.start()
        got = self.behind(rig, [170.0] * 14 + [90.0] + [170.0] * 4)             # 200~1500 ms 뒤, 1600 ms 90, 1700~2000 ms 뒤
        self.assertEqual([t for t, turned in got if turned], [2000])             # 90은 따르지 않고 뒤쪽 열이 SWITCH_N 차면 돈다

    def test_the_hold_walks_forward_without_sprinting(self):
        rig = self.start()
        self.assertIn(('hold', 'shift'), sig(rig.sent))                      # 앞 갈래를 따를 때는 달린다
        rig.step(170.0, branches=[170.0])
        self.assertEqual(sig(rig.sent), [('hold', 'w'), ('release', 'shift')])
        rig.step(170.0, branches=[170.0])
        self.assertEqual(sig(rig.sent), [('hold', 'w')])
        rig.tick()
        self.assertEqual(sig(rig.sent), [('hold', 'w')])                      # 같은 관측으로 다시 돌린 틱도 전진만

    def test_time_going_backwards_drops_the_bias_hold_but_start_keeps_it(self):
        rig = self.start()
        rig.bb['route_bias'] = bias_of(deg=0.0, t_ms=100, until_ns=rig.ctx.now_ns + 20_000 * MS)
        rig.step(0.0, branches=[0.0, 170.0])
        self.assertIsNotNone(rig.leaf._steer.hold_behind_until_ns)
        rig.leaf.start(rig.ctx)
        self.assertIsNotNone(rig.leaf._steer.hold_behind_until_ns)
        rig.step(0.0, branches=[0.0, 170.0], dt_ms=-500)
        self.assertIsNone(rig.leaf._steer.hold_behind_until_ns)

    def test_stat_keys_are_unchanged(self):
        rig = Rig(stats=True)
        rig.step(0.0, branches=[0.0, 170.0])
        rig.step(170.0, branches=[170.0])
        self.assertEqual(sorted(rig.stats), sorted(('obs', 'accepted', 'jumps', 'switches', 'alt', 'moves')))


class SetBB:
    """set 메서드로만 쓰이는 bb(dict 항목 대입이 아니라 set을 부르는지 본다)."""

    def __init__(self) -> None:
        self.data = {}
        self.sets = []

    def get(self, key, default=None):
        return self.data.get(key, default)

    def set(self, key, value) -> None:
        self.sets.append(key)
        self.data[key] = value


class RouteEndBBTest(unittest.TestCase):
    def start(self, rig=None) -> Rig:
        rig = rig or detour_rig(make_card())
        rig.step(0.0, branches=[0.0, 170.0])                               # 100 ms: 앞 갈래를 따른다
        return rig

    def test_each_route_end_event_writes_the_bb_with_a_rising_count(self):
        rig = self.start()
        self.assertNotIn('route_end', rig.bb)
        for _ in range(3):                                                 # 200 ms에 보류가 시작된다
            rig.step(170.0, branches=[170.0])
        self.assertEqual(rig.bb['route_end'], {'t_ns': 200 * MS, 'n': 1})
        rig.step(2.0, branches=[2.0, 170.0])                               # 500 ms: 앞 갈래 복귀
        for _ in range(3):                                                 # 600 ms에 두 번째 보류
            rig.step(170.0, branches=[170.0])
        self.assertEqual(len(kinds(rig, 'route_end')), 2)
        self.assertEqual(rig.bb['route_end'], {'t_ns': 600 * MS, 'n': 2})

    def test_a_bb_with_set_gets_set_and_a_missing_bb_is_skipped(self):
        rig = detour_rig(make_card())
        rig.ctx.bb = SetBB()
        self.start(rig)
        for _ in range(2):
            rig.step(170.0, branches=[170.0])
        self.assertEqual(rig.ctx.bb.sets, ['route_end'])
        self.assertEqual(rig.ctx.bb.data['route_end'], {'t_ns': 200 * MS, 'n': 1})
        rig = detour_rig(make_card())
        del rig.ctx.bb
        self.start(rig)
        for _ in range(2):
            rig.step(170.0, branches=[170.0])
        self.assertEqual(len(kinds(rig, 'route_end')), 1)


class BiasAckTest(unittest.TestCase):
    def ack_matches(self, rig, event_kind, now_ns=None):
        ev = kinds(rig, event_kind)[-1]
        self.assertEqual(rig.bb['route_bias_ack'], {'id': ev['id'], 'applied': ev['applied'], 'reason': ev['reason'],
                                                    't_ns': rig.ctx.now_ns if now_ns is None else now_ns})

    def test_branch_bias_ok_and_far_write_the_ack(self):
        rig = detour_rig(make_card())
        rig.step(TWO[0], branches=list(TWO))
        self.assertNotIn('route_bias_ack', rig.bb)
        rig.bb['route_bias'] = bias_of(deg=58.0, id=7)
        rig.step(TWO[0], branches=list(TWO))
        self.assertEqual(rig.bb['route_bias_ack'], {'id': 7, 'applied': True, 'reason': 'ok', 't_ns': 200 * MS})
        self.ack_matches(rig, 'route_bias')
        rig.bb['route_bias'] = bias_of(deg=-170.0, id=8)
        rig.step(TWO[0], branches=list(TWO))
        self.assertEqual(rig.bb['route_bias_ack'], {'id': 8, 'applied': False, 'reason': 'far', 't_ns': 300 * MS})
        self.ack_matches(rig, 'route_bias')
        rig.step(TWO[0], branches=list(TWO))                               # 같은 id는 다시 쓰지 않는다
        self.assertEqual(rig.bb['route_bias_ack']['t_ns'], 300 * MS)

    def test_heading_ok_and_no_frame_write_the_ack(self):
        rig = YawRig(make_card())
        rig.step(0.0, branches=[0.0, 170.0])
        rig.bb['route_bias'] = heading_of(deg=30.0, id=5)
        rig.step(0.0, branches=[0.0, 170.0])
        self.assertEqual(rig.bb['route_bias_ack'], {'id': 5, 'applied': True, 'reason': 'ok', 't_ns': 200 * MS})
        self.ack_matches(rig, 'route_heading')
        rig = YawRig(make_card())
        rig.step(0.0, dt_ms=1000, branches=[0.0, 170.0])
        rig.step(0.0, dt_ms=1000, branches=[0.0, 170.0])
        rig.other_look(10.0)                                               # t_ns(1500 ms) 뒤에 보낸 look
        rig.bb['route_bias'] = heading_of(deg=30.0, t_ms=1500, id=6)
        rig.step(0.0, dt_ms=1000, branches=[0.0, 170.0])
        self.assertEqual(rig.bb['route_bias_ack'], {'id': 6, 'applied': False, 'reason': 'no_frame', 't_ns': 3000 * MS})
        self.ack_matches(rig, 'route_heading')


def heading_of(deg=90.0, t_ms=100, id=1, until_ns=FAR_FUTURE, **extra) -> dict:
    return dict(bias_of(deg, t_ms, id, until_ns), mode='heading', **extra)


class HeadingTest(unittest.TestCase):
    """bb['route_bias'] mode 'heading': look 누적 카운터 목표로 돈다. 카드 look은 20단위/도, 프레임 간격 100 ms."""

    def start(self, card=None, first=(0.0, [0.0, 170.0])) -> YawRig:
        rig = YawRig(card or make_card())
        rig.step(first[0], branches=first[1])                              # 100 ms, 카운터 0
        return rig

    def running(self, deg=90.0, **extra) -> YawRig:
        """heading을 시작한 리그(200 ms 관측에서 시작, 목표 카운터는 deg * 20)."""
        rig = self.start()
        rig.bb['route_bias'] = heading_of(deg=deg, **extra)
        rig.step(-120.0, branches=[-120.0])
        return rig

    def end_reasons(self, rig) -> list:
        return [e['reason'] for e in kinds(rig, 'route_heading_end')]

    def test_heading_turns_right_then_walks_forward_without_following_the_branches(self):
        rig = self.start()
        rig.bb['route_bias'] = heading_of(deg=90.0)
        _, sent = rig.step(-120.0, branches=[-120.0])                      # 갈래는 왼쪽 뒤인데 오른쪽으로 돈다
        self.assertEqual(dxs(sent), [600])
        self.assertEqual(tags(rig)[0], ('move', 'route'))
        self.assertEqual(kinds(rig, 'route_heading'), [{'id': 1, 'src': 'test', 'deg': 90.0, 'applied': True, 'reason': 'ok'}])
        self.assertEqual(rig.leaf._hd['target'], 1800)
        self.assertEqual(sent[1:], [('release', 'w'), ('release', 'shift')])    # 아직 60도 넘게 남아 걷지 않는다
        for i in range(30):
            bearing = 150.0 if i % 2 else -150.0
            _, sent = rig.step(bearing, branches=[bearing])
            if not dxs(sent):
                break
            self.assertGreater(dxs(sent)[0], 0, i)
        self.assertLessEqual(abs(rig.look_dx_total - 1800), 80)           # 데드존(4도) 안
        self.assertEqual(sent, [('hold', 'w'), ('hold', 'shift')])        # 목표에 닿으면 돌지 않고 전진
        self.assertEqual(rig.leaf._steer.seen, 1)                          # RouteSteer.step은 첫 관측뿐이다
        self.assertEqual((kinds(rig, 'route_end'), kinds(rig, 'route_heading_end')), ([], []))
        self.assertNotIn('route_end', rig.bb)

    def test_heading_turns_left_for_a_negative_deg(self):
        rig = self.start()
        rig.bb['route_bias'] = heading_of(deg=-90.0)
        _, sent = rig.step(0.0, branches=[0.0, 170.0])
        self.assertEqual(dxs(sent), [-600])

    def test_the_counter_target_survives_a_detour_turn(self):
        rig = YawRig(detour_card(step_deg=120, max_deg=120))
        rig.step(0.0)                                                      # 100 ms
        rig.bb['route_bias'] = heading_of(deg=-90.0)
        rig.step(0.0)                                                      # 200 ms: 목표 -1800
        self.assertEqual(rig.look_dx_total, -600)
        rig.snap['blocked'] = True
        rig.step(0.0)                                                      # 300 ms: 막힘 돌아가기 첫 30도(목표 쪽인 왼쪽, 모두 120도)
        rig.snap['blocked'] = False
        self.assertEqual(tags(rig)[2:], [('move', 'detour')])
        self.assertEqual(rig.look_dx_total, -1200)
        lowest = rig.look_dx_total
        for _ in range(45):
            rig.step(0.0)
            lowest = min(lowest, rig.look_dx_total)
        self.assertLess(lowest, -1800 - 1000)                              # 돌아가기가 목표를 지나쳐 돌았다(-3000)
        self.assertEqual([e['reason'] for e in kinds(rig, 'route_detour_end')], ['walked'])
        self.assertLessEqual(abs(rig.look_dx_total + 1800), 80)           # 돌아가기 뒤 다시 목표 쪽으로 돌았다
        self.assertIsNotNone(rig.leaf._hd)

    def test_the_first_detour_side_follows_the_sign_of_the_remaining_heading_error(self):
        rig = YawRig(detour_card())
        rig.step(-30.0)                                                    # 100 ms: 경로 기억은 왼쪽(-15)
        rig.bb['route_bias'] = heading_of(deg=90.0, t_ms=200)
        rig.step(-30.0)                                                    # 200 ms: 목표는 오른쪽
        rig.snap['blocked'] = True
        _, sent = rig.step(-30.0)
        self.assertEqual(dxs(sent), [600])                                 # 경로 기억(왼쪽)이 아니라 err(오른쪽)를 따른다
        self.assertEqual(kinds(rig, 'route_detour')[0]['side'], 1)

    def test_the_first_detour_side_falls_back_to_the_track_when_the_error_is_zero(self):
        rig = YawRig(detour_card())
        rig.step(-30.0)                                                    # 100 ms: 따르는 각 -15
        rig.bb['route_bias'] = heading_of(deg=0.0, t_ms=200)               # 200 ms 관측의 카운터가 목표다: err 0
        rig.step(-30.0)
        self.assertEqual(rig.leaf._steer._track, -15.0)
        rig.snap['blocked'] = True
        _, sent = rig.step(-30.0)
        self.assertEqual(dxs(sent), [-600])
        self.assertEqual(kinds(rig, 'route_detour')[0]['side'], -1)

    def test_starting_a_heading_during_an_end_hold_ends_the_hold_and_stops_the_sprint_flapping(self):
        rig = self.start()
        for _ in range(2):                                                 # 200~300 ms: 앞 갈래가 빠져 끝 보류가 시작된다
            rig.step(170.0, branches=[170.0])
        self.assertTrue(rig.leaf._steer.end_holding)
        rig.bb['route_bias'] = heading_of(deg=0.0, t_ms=400)
        _, sent = rig.step(170.0, branches=[170.0])                        # 400 ms: heading 시작(err 0, 전진·달리기)
        self.assertFalse(rig.leaf._steer.end_holding)
        self.assertEqual(rig.leaf._steer._cand, [])
        self.assertEqual(sent, [('hold', 'w'), ('hold', 'shift')])
        _, sent = rig.tick()                                               # 같은 프레임의 다음 틱
        self.assertEqual(sent, [('hold', 'w'), ('hold', 'shift')])
        self.assertNotIn(('release', 'shift'), sig(rig.sent))

    def test_no_route_end_happens_during_a_heading_that_started_in_an_end_hold(self):
        rig = self.start()
        for _ in range(2):
            rig.step(170.0, branches=[170.0])
        self.assertEqual(rig.bb['route_end'], {'t_ns': 200 * MS, 'n': 1})
        rig.bb['route_bias'] = heading_of(deg=0.0, t_ms=400)
        for _ in range(25):                                                # 보류 한도(1.5초)를 지나도록 뒤쪽 판독만 보낸다
            _, sent = rig.step(170.0, branches=[170.0])
            self.assertEqual(dxs(sent), [])
        self.assertEqual(len(kinds(rig, 'route_end')), 1)
        self.assertEqual(kinds(rig, 'route_end_switch'), [])
        self.assertEqual(rig.bb['route_end'], {'t_ns': 200 * MS, 'n': 1})
        self.assertIsNotNone(rig.leaf._hd)

    def test_a_deg_that_wraps_turns_the_short_way(self):
        rig = self.start()
        rig.bb['route_bias'] = heading_of(deg=200.0)                       # 오른쪽 200도 = 왼쪽 160도
        _, sent = rig.step(0.0, branches=[0.0, 170.0])
        self.assertEqual(dxs(sent), [-600])
        self.assertEqual(rig.leaf._hd['target'], 4000)

    def test_an_error_beyond_180_degrees_wraps_to_the_short_way(self):
        rig = self.running(deg=90.0)                                       # 카운터 600, 목표 1800
        rig.other_look(-140.0)                                             # 카운터 -2200: 원래 err 200도
        _, sent = rig.step(-120.0, branches=[-120.0])
        self.assertEqual(dxs(sent), [-600])                                # 접으면 -160도: 왼쪽
        rig.other_look(420.0)                                              # 카운터 5600: 원래 err -190도(-180 아래)
        total = rig.look_dx_total
        raw = (1800 - total) / 20
        self.assertLess(raw, -180)
        _, sent = rig.step(-120.0, branches=[-120.0])
        self.assertGreater(dxs(sent)[0], 0)                                # 접으면 양수: 오른쪽

    def test_looks_sent_by_others_during_a_heading_leave_no_stale_reanchor_after_it_ends(self):
        rig = self.start()
        rig.bb['route_bias'] = heading_of(deg=90.0, until_ns=500 * MS)
        for _ in range(2):                                                 # 200~300 ms
            rig.step(-120.0, branches=[-120.0])
        rig.step(-120.0, branches=[-120.0])                                # 400 ms
        rig.other_look(20.0)                                               # 끝나는 관측 바로 앞에서 남이 look을 보냈다
        rig.step(80.0, branches=[80.0, -90.0])                             # 500 ms: until로 끝난다
        self.assertEqual(self.end_reasons(rig), ['until'])
        for _ in range(3):
            rig.step(80.0, branches=[80.0, -90.0])
        self.assertEqual(kinds(rig, 'route_reanchor'), [])

    def test_until_ends_it_and_the_next_reading_starts_from_the_main_reading(self):
        rig = self.start()
        rig.bb['route_bias'] = heading_of(deg=90.0, until_ns=500 * MS)
        rig.step(-120.0, branches=[-120.0])                                # 200 ms
        for _ in range(2):
            rig.step(-120.0, branches=[-120.0])
        self.assertEqual(kinds(rig, 'route_heading_end'), [])
        _, sent = rig.step(80.0, branches=[80.0, -90.0])                   # 500 ms == until_ns
        self.assertEqual(kinds(rig, 'route_heading_end'), [{'id': 1, 'reason': 'until', 'ms': 300}])
        self.assertIsNone(rig.leaf._hd)
        self.assertEqual(rig.leaf._steer._prev, 80.0)                      # 주 판독으로 시작
        self.assertEqual((dxs(sent), tags(rig)[0]), ([600], ('move', 'route')))
        self.assertEqual(rig.leaf._steer.seen, 2)

    def test_a_new_branch_bias_ends_it_with_new_bias_and_is_handled_as_usual(self):
        rig = self.start(first=(TWO[0], list(TWO)))
        rig.bb['route_bias'] = heading_of(deg=90.0)
        for _ in range(2):                                                 # 200~300 ms
            rig.step(TWO[0], branches=list(TWO))
        rig.bb['route_bias'] = bias_of(deg=58.0, t_ms=400, id=2)
        _, sent = rig.step(TWO[0], branches=list(TWO))                     # 400 ms
        self.assertEqual([k for k, _ in rig.events if k.startswith('route_')],
                         ['route_heading', 'route_heading_end', 'route_bias'])
        self.assertEqual(self.end_reasons(rig), ['new_bias'])
        self.assertEqual([(e['reason'], e['pick']) for e in kinds(rig, 'route_bias')], [('ok', 60.0)])
        self.assertEqual(rig.leaf._steer._prev, 60.0)
        self.assertEqual((dxs(sent), tags(rig)[0]), ([600], ('move', 'route')))

    def test_a_new_heading_bias_replaces_the_running_one(self):
        rig = self.running(deg=90.0)
        rig.bb['route_bias'] = heading_of(deg=-90.0, t_ms=300, id=3)
        rig.step(0.0, branches=[0.0, 170.0])                               # 300 ms
        self.assertEqual(self.end_reasons(rig), ['new_bias'])
        self.assertEqual([(e['id'], e['reason']) for e in kinds(rig, 'route_heading')], [(1, 'ok'), (3, 'ok')])
        self.assertEqual(rig.leaf._hd['id'], 3)

    def test_halt_ends_it_and_start_does_not(self):
        rig = self.running()
        rig.leaf.start(rig.ctx)                                            # 20초마다 다시 start되어도 이어진다
        self.assertEqual(kinds(rig, 'route_heading_end'), [])
        _, sent = rig.step(-120.0, branches=[-120.0])
        self.assertEqual(dxs(sent), [600])
        rig.halt()
        self.assertEqual(kinds(rig, 'route_heading_end'), [{'id': 1, 'reason': 'halted', 'ms': 100}])
        self.assertIsNone(rig.leaf._hd)
        self.assertIsNone(rig.leaf._steer._track)
        self.assertEqual(self.end_reasons(rig), ['halted'])
        rig.halt()
        self.assertEqual(len(kinds(rig, 'route_heading_end')), 1)

    def test_release_forward_branch_ends_when_a_front_branch_appears_after_none(self):
        rig = self.start()
        rig.bb['route_bias'] = heading_of(deg=90.0, release='forward_branch')
        for _ in range(3):                                                 # 200~400 ms: 앞 갈래 없음
            rig.step(170.0, branches=[170.0])
        self.assertEqual(kinds(rig, 'route_heading_end'), [])
        _, sent = rig.step(20.0, branches=[20.0, 170.0])                   # 500 ms: 60도 안 갈래가 생겼다
        self.assertEqual(kinds(rig, 'route_heading_end'), [{'id': 1, 'reason': 'released', 'ms': 300}])
        self.assertEqual(rig.leaf._steer._prev, 20.0)

    def test_release_needs_a_no_front_observation_first_and_is_off_without_release(self):
        rig = self.start()
        rig.bb['route_bias'] = heading_of(deg=90.0, release='forward_branch')
        for _ in range(4):                                                 # 앞 갈래가 처음부터 있으면 풀리지 않는다
            rig.step(0.0, branches=[0.0, 170.0])
        self.assertEqual(kinds(rig, 'route_heading_end'), [])
        rig = self.start()
        rig.bb['route_bias'] = heading_of(deg=90.0)
        for _ in range(3):
            rig.step(170.0, branches=[170.0])
        for _ in range(4):
            rig.step(20.0, branches=[20.0, 170.0])
        self.assertEqual(kinds(rig, 'route_heading_end'), [])
        self.assertIsNotNone(rig.leaf._hd)

    def test_every_end_writes_route_heading_end_to_the_blackboard(self):
        def check(rig, reason):
            ev = kinds(rig, 'route_heading_end')
            self.assertEqual([e['reason'] for e in ev], [reason])
            self.assertEqual(rig.bb['route_heading_end'], dict(ev[0], t_ns=rig.ctx.now_ns))
        rig = self.running()
        self.assertNotIn('route_heading_end', rig.bb)                      # 진행 중에는 쓰지 않는다
        rig.halt()
        check(rig, 'halted')
        rig = self.running(until_ns=400 * MS)
        rig.step(-120.0, branches=[-120.0])
        rig.step(-120.0, branches=[-120.0])                                # 400 ms
        check(rig, 'until')
        rig = self.running()
        rig.bb['route_bias'] = heading_of(deg=-90.0, t_ms=300, id=3)
        rig.step(0.0, branches=[0.0, 170.0])
        check(rig, 'new_bias')
        rig = self.running()
        rig.look_dx_total = 90.0
        rig.step(-120.0, branches=[-120.0])
        check(rig, 'lost')

    def test_a_counter_that_disappears_ends_it_as_lost(self):
        rig = self.running()
        rig.look_dx_total = 90.0                                           # 정수가 아니면 카운터가 없는 것으로 본다
        rig.step(-120.0, branches=[-120.0])
        self.assertEqual(self.end_reasons(rig), ['lost'])
        self.assertEqual(rig.leaf._steer._prev, -120.0)

    def test_no_counter_is_reported_and_nothing_starts(self):
        rig = detour_rig(make_card())
        rig.step(0.0, branches=[0.0, 170.0])
        rig.bb['route_bias'] = heading_of(deg=90.0)
        _, sent = rig.step(0.0, branches=[0.0, 170.0])
        self.assertEqual(kinds(rig, 'route_heading'), [{'id': 1, 'src': 'test', 'deg': 90.0, 'applied': False, 'reason': 'no_counter'}])
        self.assertIsNone(rig.leaf._hd)
        self.assertEqual(kinds(rig, 'route_bias'), [])

    def test_expired_is_reported_and_nothing_starts(self):
        rig = self.start()
        rig.bb['route_bias'] = heading_of(deg=90.0, until_ns=200 * MS)
        rig.step(0.0, branches=[0.0, 170.0])
        self.assertEqual([(e['applied'], e['reason']) for e in kinds(rig, 'route_heading')], [(False, 'expired')])
        self.assertIsNone(rig.leaf._hd)

    def test_a_t_ns_missing_from_the_history_needs_no_look_after_it(self):
        rig = YawRig(make_card())
        rig.step(0.0, dt_ms=1000, branches=[0.0, 170.0])                   # 1000 ms
        rig.other_look(10.0)                                               # 1000 ms에 보낸 look: 카운터 200
        rig.step(0.0, dt_ms=1000, branches=[0.0, 170.0])                   # 2000 ms
        rig.bb['route_bias'] = heading_of(deg=90.0, t_ms=1500)             # 두 관측과 500 ms씩 떨어져 있다
        rig.step(0.0, dt_ms=1000, branches=[0.0, 170.0])                   # 3000 ms
        self.assertEqual([(e['applied'], e['reason']) for e in kinds(rig, 'route_heading')], [(True, 'ok')])
        self.assertEqual(rig.leaf._hd['target'], 200 + 1800)               # 지금 카운터가 기준이다

    def test_a_t_ns_missing_from_the_history_with_a_later_look_is_no_frame(self):
        rig = YawRig(make_card())
        rig.step(0.0, dt_ms=1000, branches=[0.0, 170.0])
        rig.step(0.0, dt_ms=1000, branches=[0.0, 170.0])
        rig.other_look(10.0)                                               # 2000 ms: t_ns(1500 ms) 뒤에 보낸 look
        rig.bb['route_bias'] = heading_of(deg=90.0, t_ms=1500)
        rig.step(0.0, dt_ms=1000, branches=[0.0, 170.0])
        self.assertEqual([(e['applied'], e['reason']) for e in kinds(rig, 'route_heading')], [(False, 'no_frame')])
        self.assertIsNone(rig.leaf._hd)

    def test_the_history_counter_is_the_reference_when_the_t_ns_frame_is_remembered(self):
        rig = self.start()                                                 # 100 ms 카운터 0
        rig.other_look(10.0)                                               # 그 뒤 카운터가 200이 됐다
        rig.bb['route_bias'] = heading_of(deg=90.0, t_ms=100)
        rig.step(0.0, branches=[0.0, 170.0])
        self.assertEqual(rig.leaf._hd['target'], 1800)                     # 기준은 100 ms 관측 때의 0이다

    def test_a_wrong_mode_or_release_is_ignored(self):
        for extra in ({'mode': 'turn'}, {'mode': 5}, {'release': 'x'}, {'release': 1}):
            rig = self.start()
            bias = heading_of(deg=90.0)
            bias.update(extra)
            rig.bb['route_bias'] = bias
            rig.step(0.0, branches=[0.0, 170.0])
            self.assertEqual([k for k, _ in rig.events if k.startswith('route_')], [], extra)
            self.assertIsNone(rig.leaf._hd, extra)
            self.assertNotIn('route_bias_ack', rig.bb, extra)

    def test_an_ignored_bias_does_not_end_a_running_heading(self):
        rig = self.running()
        rig.bb['route_bias'] = dict(heading_of(deg=0.0, id=2), release='x')
        rig.step(-120.0, branches=[-120.0])
        self.assertEqual(kinds(rig, 'route_heading_end'), [])
        self.assertEqual(rig.leaf._hd['id'], 1)

    def test_mode_branch_is_the_same_as_no_mode(self):
        rig = detour_rig(make_card())
        rig.step(TWO[0], branches=list(TWO))
        rig.bb['route_bias'] = dict(bias_of(deg=58.0), mode='branch')
        rig.step(TWO[0], branches=list(TWO))
        self.assertEqual([(e['applied'], e['reason']) for e in bias_events(rig)], [(True, 'ok')])


def own_turn(rig, deg: float) -> None:
    """잎 자신의 move가 deg도 돌린 것을 흉내 낸다: 카운터와 잎의 기준(_yaw_ref)을 같이 올린다(남의 look이 아니다)."""
    units = int(deg * 20)
    rig.look_dx_total += units
    rig.leaf._yaw_ref += units
    rig.last_look_ns = int(rig.t_ms * MS)


class SingleBranchBiasTest(unittest.TestCase):
    """실제 17차 실행에서 bt/route_bias 26번 중 25번이 no_frame이었다: 갈래 하나인 관측과 잎이 halt된 동안 낸 bias."""

    def got(self, rig) -> list:
        return [(e['reason'], e['pick']) for e in bias_events(rig)]

    def test_a_single_branch_frame_adopts_deg_0_and_blocks_the_behind_switch(self):
        turned = {}
        for biased in (True, False):
            rig = detour_rig(make_card())
            rig.step(0.0, branches=[0.0])                                  # 100 ms: 갈래 하나
            if biased:
                rig.bb['route_bias'] = bias_of(deg=0.0, t_ms=100)
            rig.step(0.0, branches=[0.0])
            if biased:
                self.assertEqual(self.got(rig), [('ok', 0.0)])
                self.assertEqual(rig.leaf._steer.hold_behind_until_ns, FAR_FUTURE)
            turned[biased] = []
            while rig.t_ms < 3000:                                         # 1.5초가 지나고도 until_ns 전에는 뒤로 돌지 않는다
                _, sent = rig.step(175.0, branches=[175.0])
                turned[biased] += dxs(sent)
        self.assertEqual(turned[True], [])
        self.assertTrue(turned[False])                                     # 편향이 없으면 뒤로 돈다

    def test_a_single_branch_frame_is_far_for_deg_180(self):
        rig = detour_rig(make_card())
        rig.step(0.0, branches=[0.0])
        rig.bb['route_bias'] = bias_of(deg=180.0, t_ms=100)
        rig.step(0.0, branches=[0.0])
        self.assertEqual(self.got(rig), [('far', 0.0)])
        self.assertIsNone(rig.leaf._steer.hold_behind_until_ns)

    def halted(self, look_ms=None) -> YawRig:
        """100 ms에 따르다 halt, 600 ms에 bias(t_ns 600 ms)가 나온 뒤 재개해 1600 ms 새 관측을 소비한다. look_ms에 남이 look을 보낸다."""
        rig = YawRig(make_card())
        rig.step(0.0, branches=[0.0])
        rig.halt()
        if look_ms is not None:
            rig.t_ms = look_ms
            rig.other_look(10.0)
        rig.t_ms = 600
        rig.bb['route_bias'] = bias_of(deg=0.0, t_ms=600)
        rig.leaf.start(rig.ctx)
        rig.step(0.0, dt_ms=1000, branches=[0.0])
        return rig

    def test_a_bias_given_while_halted_is_adopted_on_the_first_new_frame_when_no_look_came(self):
        rig = self.halted()
        self.assertEqual(self.got(rig), [('ok', 0.0)])
        self.assertEqual(rig.leaf._steer.hold_behind_until_ns, FAR_FUTURE)
        rig = self.halted(look_ms=100)                                     # t_ns(600 ms)보다 앞선 look은 상관없다
        self.assertEqual(self.got(rig), [('ok', 0.0)])

    def test_a_bias_given_while_halted_is_no_frame_when_a_look_came_after_its_t_ns(self):
        rig = self.halted(look_ms=700)
        self.assertEqual(self.got(rig), [('no_frame', None)])
        self.assertIsNone(rig.leaf._steer.hold_behind_until_ns)

    def test_single_branch_frames_are_carried_by_nearness(self):
        rig = detour_rig(make_card())
        rig.step(0.0, branches=[0.0])
        rig.step(5.0, branches=[5.0])
        rig.bb['route_bias'] = bias_of(deg=0.0, t_ms=100)
        rig.step(3.0, branches=[3.0])                                      # _match_set은 불가(갈래 하나)
        self.assertEqual(self.got(rig), [('ok', 0.0)])
        self.assertTrue(_diff(rig.leaf._steer._prev, 3.0) < 1e-9)

    def test_the_look_counter_corrects_the_carry_across_the_leafs_own_turn(self):
        rig = YawRig(make_card())                                          # (a) 카운터 +300(15도): 갈래 0이 -16으로 보인다
        rig.step(0.0, branches=[0.0])
        own_turn(rig, 15.0)
        rig.bb['route_bias'] = bias_of(deg=0.0, t_ms=100)
        rig.step(-16.0, branches=[-16.0])
        self.assertEqual(self.got(rig), [('ok', 0.0)])
        rig = YawRig(make_card())                                          # (b) 사이 관측을 거친다(잎이 그 관측에서 또 돌아 카운터가 150 줄었다)
        rig.step(0.0, branches=[0.0])
        own_turn(rig, 15.0)
        rig.step(-15.0, branches=[-15.0])                                  # 200 ms: 카운터 300, 잎이 -7.5도 돈다
        self.assertEqual(rig.look_dx_total, 150)
        rig.bb['route_bias'] = bias_of(deg=0.0, t_ms=100)
        rig.step(-7.5, branches=[-7.5])                                    # 300 ms: 카운터 150
        self.assertEqual(self.got(rig), [('ok', 0.0)])

    def test_the_correction_is_needed_when_the_turn_exceeds_the_jump(self):
        rig = YawRig(make_card())                                          # 카운터 +900(45도): 갈래 0이 -47로 보인다
        rig.step(0.0, branches=[0.0])
        own_turn(rig, 45.0)
        rig.bb['route_bias'] = bias_of(deg=0.0, t_ms=100)
        _, sent = rig.step(-47.0, branches=[-47.0])
        self.assertEqual(self.got(rig), [('ok', 0.0)])
        steer = rig.leaf._steer                                            # 채택한 각이 지금 관측(-47)으로 옮겨져 바로 그쪽으로 돈다
        self.assertTrue(_diff(steer._prev, -47.0) < 1e-9)
        self.assertEqual((steer._cand, steer.jumps), ([], 0))
        self.assertTrue(dxs(sent) and dxs(sent)[0] < 0)
        rig = detour_rig(make_card())                                      # 카운터가 없으면 기대각 0에서 47도라 못 잇는다
        rig.step(0.0, branches=[0.0])
        rig.bb['route_bias'] = bias_of(deg=0.0, t_ms=100)
        rig.step(-47.0, branches=[-47.0])
        self.assertEqual(self.got(rig), [('lost', 0.0)])
        rig = YawRig(make_card())                                          # 카운터가 있어도 기대각(-45)에서 45도 밖이면 못 잇는다
        rig.step(0.0, branches=[0.0])
        own_turn(rig, 45.0)
        rig.bb['route_bias'] = bias_of(deg=0.0, t_ms=100)
        rig.step(-90.0, branches=[-90.0])
        self.assertEqual(self.got(rig), [('lost', 0.0)])

    def test_a_carry_that_is_not_near_is_lost(self):
        rig = detour_rig(make_card())
        rig.step(0.0, branches=[0.0])
        rig.bb['route_bias'] = bias_of(deg=0.0, t_ms=100)
        rig.step(90.0, branches=[90.0])
        self.assertEqual(self.got(rig), [('lost', 0.0)])
        self.assertIsNone(rig.leaf._steer.hold_behind_until_ns)


    def test_a_bias_carried_across_a_reanchor_keeps_the_reanchored_angle(self):
        rig = YawRig(make_card())                                          # 0을 따르다 halt, 남이 170도 돌리고 재개: 다시 잡기와 bias가 같은 틱
        rig.step(0.0, branches=[0.0])
        rig.halt()
        rig.t_ms = 300
        rig.other_look(170.0)
        rig.bb['route_bias'] = bias_of(deg=0.0, t_ms=100)
        rig.t_ms = 600
        rig.leaf.start(rig.ctx)
        _, sent = rig.step(-170.0, branches=[-170.0])
        self.assertEqual(self.got(rig), [('ok', 0.0)])
        self.assertTrue(_diff(rig.leaf._steer._prev, -170.0) < 1e-9)
        self.assertTrue(dxs(sent) and dxs(sent)[0] < 0)                    # 앞을 0으로 되돌려 끝 보류에 걸리지 않고 바로 돈다

    def test_a_long_gap_is_not_carried_by_the_counter(self):
        rig = detour_rig(make_card())
        rig.step(0.0, branches=[0.0])                                      # 100 ms
        rig.step(5.0, branches=[5.0], dt_ms=int(RESYNC_MS) + 200)          # 1300 ms: 1.2초 끊김
        rig.bb['route_bias'] = bias_of(deg=0.0, t_ms=100)
        rig.step(5.0, branches=[5.0])
        self.assertEqual(self.got(rig), [('lost', 0.0)])
        self.assertIsNone(rig.leaf._steer.hold_behind_until_ns)

    def test_set_matching_and_counter_links_mix(self):
        rig = detour_rig(make_card())
        rig.step(0.0, branches=[0.0, 170.0])
        rig.step(2.0, branches=[2.0, 172.0])                               # 묶음 맞추기로 잇는다
        rig.bb['route_bias'] = bias_of(deg=0.0, t_ms=100)
        rig.step(4.0, branches=[4.0])                                      # 갈래 하나: 근접으로 잇는다
        self.assertEqual(self.got(rig), [('ok', 0.0)])
        self.assertTrue(_diff(rig.leaf._steer._prev, 4.0) < 1e-9)


class ThumbDiffTest(unittest.TestCase):
    def test_mean_digit_difference(self):
        self.assertEqual(thumb_diff('a' * 256, 'a' * 256), 0.0)
        self.assertEqual(thumb_diff('ab', 'ba'), 1.0)
        self.assertEqual(thumb_diff('00', '0f'), 7.5)
        self.assertEqual(thumb_diff('aB', 'ab'), 0.0)                      # 대문자도 16진이다

    def test_invalid_inputs_are_none(self):
        for a, b in ((None, 'aa'), ('aa', None), (1, 1), ('aa', 'aaa'), ('', ''), ('ag', 'aa'), ('aa', 'a-'), (b'aa', b'aa')):
            with self.subTest(a=a, b=b):
                self.assertIsNone(thumb_diff(a, b))


STALL = {'top_band': 0.1, 'arrow_r_px': 20, 'lag_ms': 500, 'still_max': 0.5, 'stall_ms': 2000}
THUMB = 'a' * 256


def watch(**over) -> StallWatch:
    sw = StallWatch()
    sw.configure(**dict({k: STALL[k] for k in ('lag_ms', 'still_max', 'stall_ms')}, **over))
    return sw


def feed(sw, t_ms, thumb=THUMB, walking=True):
    return sw.update(int(t_ms * MS), thumb, walking)


class StallWatchTest(unittest.TestCase):
    def test_still_for_stall_ms_hits_once_and_resets(self):
        sw = watch()
        hits = [(t, feed(sw, t)) for t in range(0, 2100, 100)]
        self.assertEqual([t for t, h in hits if h], [2000])                # 기준(lag 500 전)은 0부터, 0 + 2000
        self.assertEqual(dict(hits)[2000], {'ms': 2000, 'diff': 0.0})
        later = {t: feed(sw, t) for t in range(2100, 4200, 100)}           # 기억을 지웠다: 2100부터 새로 센다
        self.assertEqual([t for t, h in later.items() if h], [4100])
        self.assertEqual(later[4100], {'ms': 2000, 'diff': 0.0})

    def test_no_reference_before_the_lag(self):
        sw = watch(stall_ms=500)
        self.assertEqual([feed(sw, t) for t in range(0, 500, 100)], [None] * 5)
        self.assertEqual(feed(sw, 500), {'ms': 500, 'diff': 0.0})

    def test_small_diff_counts_as_still(self):
        sw = watch()
        got = [feed(sw, t, THUMB if t % 200 else 'a' * 255 + 'b') for t in range(0, 2100, 100)]
        self.assertEqual(got[-1], {'ms': 2000, 'diff': 0.004})

    def test_one_changed_frame_resets_the_still_time(self):
        sw = watch()
        got = {t: feed(sw, t, 'f' * 256 if t >= 2000 else THUMB) for t in range(0, 5000, 100)}
        self.assertEqual([t for t, h in got.items() if h], [4000])         # 바뀐 뒤 새 그림이 기준이 되는 2000에서 2000 더
        self.assertEqual(got[4000], {'ms': 2000, 'diff': 0.0})

    def test_not_walking_resets(self):
        sw = watch()
        got = {t: feed(sw, t, walking=t != 1600) for t in range(0, 4000, 100)}
        self.assertIsNone(got[1600])
        self.assertEqual([t for t, h in got.items() if h], [3700])         # 1700부터 다시 센다

    def test_invalid_thumb_resets(self):
        sw = watch()
        got = {t: feed(sw, t, None if t == 1600 else THUMB) for t in range(0, 4000, 100)}
        self.assertEqual([t for t, h in got.items() if h], [3700])

    def test_time_going_backward_resets(self):
        sw = watch()
        for t in range(0, 1600, 100):
            self.assertIsNone(feed(sw, t))
        self.assertIsNone(feed(sw, 1000))                                  # 뒤로 갔다
        got = {t: feed(sw, t) for t in range(1100, 3500, 100)}
        self.assertEqual([t for t, h in got.items() if h], [3100])

    def test_unmeasurable_diff_is_not_still(self):
        sw = watch()
        got = [feed(sw, t, 'zz' if t >= 1000 else THUMB) for t in range(0, 4000, 100)]
        self.assertEqual(got, [None] * 40)                                 # 길이가 다른 그림은 잴 수 없다


class StallLeafTest(unittest.TestCase):
    @staticmethod
    def walk(rig, n, thumb=lambda k: THUMB):
        for k in range(n):
            rig.step(0.0, thumb=thumb(k))

    def test_still_thumb_while_walking_starts_a_detour_once(self):
        rig = detour_rig(detour_card(stall=STALL))
        self.walk(rig, 21)                                                 # 100 ms 틱: 200부터 걸어 2200에 2000 ms
        self.assertEqual(kinds(rig, 'route_stall'), [])
        self.assertEqual(kinds(rig, 'route_detour'), [])
        status, sent = rig.step(0.0, thumb=THUMB)
        self.assertEqual(status, R)
        self.assertEqual(kinds(rig, 'route_stall'), [{'ms': 2000, 'diff': 0.0, 'src': 'thumb'}])
        self.assertEqual(len(kinds(rig, 'route_detour')), 1)
        self.assertEqual(kinds(rig, 'route_detour')[0]['kind'], 'turn')
        self.assertEqual(sent[:2], [('release', 'w'), ('release', 'shift')])
        self.walk(rig, 20)                                                 # 돌아가는 동안(턴 2틱 + 걷기 1000 ms)은 새 감지가 없다
        self.assertEqual(len(kinds(rig, 'route_stall')), 1)

    def test_stall_hits_again_after_the_detour_when_still_stuck(self):
        rig = detour_rig(detour_card(stall=STALL))
        self.walk(rig, 22)                                                 # 첫 감지 2200
        self.walk(rig, 32)                                                 # 걷기가 3300에 끝나고 3400부터 다시 센다: 5400에 둘째 감지
        self.assertEqual(len(kinds(rig, 'route_stall')), 2)
        self.assertEqual([e['reason'] for e in kinds(rig, 'route_detour_end')], ['walked'])
        self.assertEqual([(e['step'], e['bout']) for e in kinds(rig, 'route_detour')][:2], [(1, 1), (2, 1)])

    def test_changing_thumbs_do_not_stall(self):
        rig = detour_rig(detour_card(stall=STALL))
        self.walk(rig, 80, thumb=lambda k: '0123456789abcdef'[k % 16] * 256)
        self.assertEqual(kinds(rig, 'route_stall'), [])
        self.assertEqual(kinds(rig, 'route_detour'), [])

    def test_no_stall_key_or_no_detour_means_no_stall(self):
        for card in (detour_card(), detour_card(stall=STALL, detour=False)):
            rig = detour_rig(card)
            self.walk(rig, 60)
            self.assertEqual(kinds(rig, 'route_stall'), [])
            self.assertEqual(kinds(rig, 'route_detour'), [])

    def test_missing_thumb_signal_does_not_stall(self):
        rig = detour_rig(detour_card(stall=STALL))
        for _ in range(60):
            rig.step(0.0)
        self.assertEqual(kinds(rig, 'route_stall'), [])

    def test_not_walking_is_not_a_stall(self):
        rig = detour_rig(detour_card(stall=STALL))
        for _ in range(60):
            rig.step(0.0, thumb=THUMB, state='paused')                     # gameplay가 아니면 걷지 않고 기억도 쌓지 않는다
        self.assertEqual(kinds(rig, 'route_stall'), [])
        rig = detour_rig(detour_card(stall=STALL))
        self.walk(rig, 15)
        rig.step(0.0, thumb=THUMB, state='paused')                         # _stop이 기억을 지운다
        self.walk(rig, 14)                                                 # 지우지 않았다면 2200에 감지된다(새로 세면 3800)
        self.assertEqual(kinds(rig, 'route_stall'), [])

    def test_halt_resets_the_watch(self):
        rig = detour_rig(detour_card(stall=STALL))
        self.walk(rig, 15)
        rig.halt()
        self.walk(rig, 15)                                                 # halt 뒤에는 새로 센다(이어 셌다면 여기서 감지된다)
        self.assertEqual(kinds(rig, 'route_stall'), [])


THREAT = {'hsv_lo': [0, 120, 120], 'hsv_hi': [10, 255, 255], 'area_px': [4, 400], 'min_dist_px': 8, 'top_band': 0.6,
          'hold_px': 45, 'front_deg': 90, 'hold_ms': 8000, 'face_deadzone_deg': 8, 'cooldown_ms': 45000}


def threat_card(stall=None, threat=True, **over) -> GameCard:
    """detour_card에 perception.minimap_route.threat(THREAT)를 더한 카드(점프 없음)."""
    card = sim_card()
    card['screen'] = {'hud_rois': {'minimap': [0.85, 0.035, 0.969, 0.27]}}
    card['perception'] = {'minimap_route': {
        'arrow': {'hsv_lo': [50, 100, 100], 'hsv_hi': [70, 255, 255], 'area_px': [10, 200]},
        'route': {'hsv_lo': [5, 100, 100], 'hsv_hi': [25, 255, 255], 'min_extent_px': 10, 'min_area_px': 20},
        'look_px': 5, 'seed_slack_px': 12, 'detour': dict(DETOUR)}}
    if stall is not None:
        card['perception']['minimap_route']['stall'] = dict(stall)
    if threat:
        card['perception']['minimap_route']['threat'] = dict(THREAT, **over)
    card['controls']['look'] = {'units_per_degree': 20}
    card['controls']['sprint'] = {'key': 'shift'}
    del card['controls']['jump']
    return GameCard.from_dict(card)


def look(rig, icon=None, combat=False, route=0.0, front=None, **kw):
    """관측 한 장을 올리고 위협 아이콘 신호(icon = (방위, 거리), 없으면 둘 다 None)를 달아 한 틱 돈다. front가 있으면 신선한 깊이 view(front_blocked)도 단다."""
    rig.observe(route, **kw)
    signals = rig.snap['obs'].signals
    signals['threat_icon_bearing_deg'], signals['threat_icon_dist'] = icon if icon else (None, None)
    if combat:
        signals['combat'] = True
    if front is not None:
        set_depth(rig, 0.5, 0.5, front=front)
    return rig.tick()


class ThreatHoldTest(unittest.TestCase):
    """카드 perception.minimap_route.threat가 있으면 위협 아이콘이 앞쪽 가까이 있을 때 멈춰 서서 아이콘을 향한다."""

    @staticmethod
    def rig(**kw):
        rig = detour_rig(threat_card(**kw))
        rig.step(0.0)                                       # 100 ms: 걷기 시작
        assert rig.leaf._walk == (True, True)
        return rig

    def hold_until(self, rig, until_ms, icon=(0.0, 30.0), **kw):
        """관측 시각이 until_ms가 될 때까지 100 ms씩 올리며 한 틱씩 돈다. 보낸 의도를 모두 모아 돌려준다."""
        out = []
        while rig.t_ms < until_ms:
            look(rig, icon, **kw)
            out.extend(sig(rig.sent))
        return out

    def test_trigger_releases_forward_turns_and_emits_once(self):
        rig = self.rig()
        status, sent = look(rig, (30.0, 40.0))              # 200 ms
        self.assertEqual(status, R)
        self.assertEqual(sent, [('release', 'w'), ('release', 'shift'), ('move', None, look_units(rig.ctx.services['card'], 15.0))])
        self.assertEqual(tags(rig)[2], ('move', 'threat'))
        self.assertEqual(kinds(rig, 'route_threat_hold'), [{'bearing': 30.0, 'dist': 40.0}])
        self.assertIsNotNone(rig.leaf._th_hold)
        status, sent = rig.tick()                           # 같은 관측: 보낼 것이 없다
        self.assertEqual((status, sent), (R, []))
        look(rig, (30.0, 40.0))
        self.assertEqual(len(kinds(rig, 'route_threat_hold')), 1)

    def test_trigger_only_in_the_front_half_and_within_hold_px(self):
        for icon, held in (((90.0, 45.0), True), ((-90.0, 45.0), True), ((90.1, 30.0), False), ((-91.0, 30.0), False),
                           ((0.0, 45.1), False), ((170.0, 20.0), False), ((0.0, 0.0), True)):
            with self.subTest(icon=icon):
                rig = self.rig()
                look(rig, icon)
                self.assertEqual(len(kinds(rig, 'route_threat_hold')), int(held))
                self.assertEqual(rig.leaf._th_hold is not None, held)

    def test_missing_or_partial_icon_signals_do_not_trigger(self):
        for icon in (None, (None, 20.0), (10.0, None), (float('nan'), 20.0), (10.0, float('inf')), (True, 20.0)):
            with self.subTest(icon=icon):
                rig = self.rig()
                look(rig, icon)
                self.assertEqual(kinds(rig, 'route_threat_hold'), [])
        rig = self.rig()
        rig.step(0.0)                                       # 신호가 아예 없다
        self.assertEqual(kinds(rig, 'route_threat_hold'), [])

    def test_no_trigger_while_combat_or_heading_or_a_detour_step(self):
        rig = self.rig()
        _, sent = look(rig, (0.0, 20.0), combat=True)
        self.assertEqual(kinds(rig, 'route_threat_hold'), [])
        self.assertIn(('hold', 'w'), sent)                  # 평소처럼 걷는다(전투 중이라 달린다)
        rig = YawRig(threat_card())
        rig.step(-30.0)
        rig.bb['route_bias'] = heading_of(deg=0.0, t_ms=200)
        rig.step(-30.0)
        self.assertIsNotNone(rig.leaf._hd)
        for _ in range(5):
            look(rig, (0.0, 20.0), route=-30.0)
        self.assertEqual(kinds(rig, 'route_threat_hold'), [])
        rig = self.rig()
        rig.snap['blocked'] = True
        rig.step(0.0)                                       # 돌아가기 걸음 시작
        rig.snap['blocked'] = False
        self.assertIsNotNone(rig.leaf._dt_phase)
        while rig.leaf._dt_phase is not None:
            look(rig, (0.0, 20.0))
            if rig.leaf._dt_phase is not None:
                self.assertEqual(kinds(rig, 'route_threat_hold'), [])
        self.assertEqual(kinds(rig, 'route_detour_end')[0]['reason'], 'walked')
        look(rig, (0.0, 20.0))                              # 걸음이 끝난 뒤에는 멈춘다
        self.assertEqual(len(kinds(rig, 'route_threat_hold')), 1)

    def test_turns_toward_the_icon_and_stops_inside_the_deadzone(self):
        rig = self.rig()
        card = rig.ctx.services['card']
        look(rig, (30.0, 40.0))
        for bearing, turn in ((-20.0, -10.0), (80.0, 30.0), (-100.0, -30.0), (8.1, 4.05)):
            _, sent = look(rig, (bearing, 40.0))
            self.assertEqual(sent, [('move', None, look_units(card, turn))], bearing)
            self.assertEqual(tags(rig), [('move', 'threat')])
            self.assertEqual(sent[0][2] > 0, bearing > 0)
        for bearing in (8.0, 7.9, -8.0, 0.0):               # 8도 이하는 돌지 않는다
            self.assertEqual(look(rig, (bearing, 40.0))[1], [])
        self.assertEqual(look(rig, None)[1], [])            # 아이콘이 사라져도 선 채 기다린다
        self.assertIsNotNone(rig.leaf._th_hold)
        self.assertEqual(look(rig, (-40.0, 40.0))[1], [('move', None, look_units(card, -20.0))])   # 다시 보이면 다시 향한다
        self.assertEqual(kinds(rig, 'route_threat_hold_end'), [])

    def test_the_hold_sends_only_mouse_moves_and_never_forward_or_mouse_left(self):
        rig = self.rig()
        look(rig, (30.0, 40.0))
        sent = self.hold_until(rig, 7900, icon=(25.0, 40.0))
        self.assertTrue(sent)
        self.assertTrue(all(s[0] == 'move' for s in sent), sent)
        self.assertEqual(rig.leaf._walk, None)

    def test_timeout_ends_the_hold_and_walking_resumes_with_forward(self):
        rig = self.rig()
        look(rig, (0.0, 40.0))                              # 200 ms: 시작
        self.hold_until(rig, 8100)
        self.assertEqual(kinds(rig, 'route_threat_hold_end'), [])
        status, sent = look(rig, (0.0, 40.0))               # 8200 ms: 시작 + 8000
        self.assertEqual(status, R)
        self.assertEqual(kinds(rig, 'route_threat_hold_end'), [{'reason': 'timeout', 'ms': 8000}])
        self.assertIn(('hold', 'w'), sent)
        self.assertIsNone(rig.leaf._th_hold)
        self.assertEqual(len(kinds(rig, 'route_threat_hold')), 1)    # 쿨다운이라 다시 멈추지 않는다
        self.assertIn(('hold', 'w'), look(rig, (0.0, 40.0))[1])

    def test_halt_ends_once_with_halted_and_releases_keys(self):
        rig = self.rig()
        look(rig, (0.0, 40.0))
        self.hold_until(rig, 1000)
        sent = rig.halt()
        self.assertEqual(kinds(rig, 'route_threat_hold_end'), [{'reason': 'halted', 'ms': 800}])
        self.assertEqual(sent, [('release', 'w'), ('release', 'shift')])
        rig.halt()
        self.assertEqual(len(kinds(rig, 'route_threat_hold_end')), 1)
        self.assertIsNone(rig.leaf._th_hold)

    def test_leaving_gameplay_or_losing_the_route_ends_with_halted(self):
        rig = self.rig()
        look(rig, (0.0, 40.0))
        look(rig, (0.0, 40.0), state='paused')
        self.assertEqual([e['reason'] for e in kinds(rig, 'route_threat_hold_end')], ['halted'])
        rig = self.rig()
        look(rig, (0.0, 40.0))
        status, _ = look(rig, (0.0, 40.0), visible=False)
        self.assertEqual(status, F)
        self.assertEqual([e['reason'] for e in kinds(rig, 'route_threat_hold_end')], ['halted'])

    def test_combat_seen_by_the_leaf_ends_the_hold_and_sends_nothing(self):
        rig = self.rig()
        look(rig, (30.0, 40.0))
        self.hold_until(rig, 1000)
        status, sent = look(rig, (30.0, 40.0), combat=True)
        self.assertEqual(status, R)
        self.assertEqual(sent, [])
        self.assertEqual(kinds(rig, 'route_threat_hold_end'), [{'reason': 'combat', 'ms': 900}])
        self.assertIsNone(rig.leaf._th_hold)
        rig.halt()                                          # 이미 끝났으니 사건이 또 나지 않는다
        self.assertEqual(len(kinds(rig, 'route_threat_hold_end')), 1)

    def test_cooldown_blocks_a_second_hold_and_survives_start_and_halt(self):
        rig = self.rig()
        look(rig, (0.0, 40.0))                              # 200 ms
        self.hold_until(rig, 8100)
        look(rig, (0.0, 40.0))                              # 8200 ms: timeout. 쿨다운은 여기서부터 45000 ms
        end_ms = rig.t_ms
        rig.halt()
        rig.leaf.start(rig.ctx)                             # start·halt를 거쳐도 쿨다운은 남는다
        for dt, held in ((20000, False), (24900, False), (100, True)):
            rig.observe(0.0, dt_ms=dt)
            signals = rig.snap['obs'].signals
            signals['threat_icon_bearing_deg'], signals['threat_icon_dist'] = 0.0, 40.0
            rig.tick()
            self.assertEqual(len(kinds(rig, 'route_threat_hold')), 2 if held else 1, rig.t_ms - end_ms)
        self.assertEqual(rig.t_ms - end_ms, 45000)

    def test_a_halted_hold_also_starts_the_cooldown(self):
        rig = self.rig()
        look(rig, (0.0, 40.0))
        rig.halt()
        rig.leaf.start(rig.ctx)
        look(rig, (0.0, 40.0), dt_ms=1000)
        self.assertEqual(len(kinds(rig, 'route_threat_hold')), 1)

    def test_the_thumb_stall_does_not_count_the_hold_and_restarts_after_it(self):
        rig = self.rig(stall=STALL)
        for _ in range(4):
            rig.step(0.0, thumb=THUMB)                      # 그림이 안 변한 채 걸었다(500 ms)
        look(rig, (0.0, 40.0), thumb=THUMB)                 # 600 ms: 시작
        self.hold_until(rig, 8500, thumb=THUMB)             # 멈춰 선 8초 동안 그림이 그대로다
        self.assertEqual(kinds(rig, 'route_stall'), [])
        self.assertEqual(kinds(rig, 'route_detour'), [])
        self.assertEqual(kinds(rig, 'route_threat_hold_end'), [])
        look(rig, (0.0, 40.0), thumb=THUMB)                 # 8600 ms: 시작 + 8000
        self.assertEqual([e['reason'] for e in kinds(rig, 'route_threat_hold_end')], ['timeout'])
        end_ms = rig.t_ms
        while rig.t_ms < end_ms + 1500:                     # 끝난 뒤 새로 센다: 걷기 2000 ms 전에는 안 난다
            look(rig, (0.0, 40.0), thumb=THUMB)
        self.assertEqual(kinds(rig, 'route_stall'), [])
        while rig.t_ms < end_ms + 3000:
            look(rig, (0.0, 40.0), thumb=THUMB)
        self.assertEqual([e['src'] for e in kinds(rig, 'route_stall')], ['thumb'])

    def test_the_depth_fast_block_does_not_count_the_hold_and_restarts_after_it(self):
        rig = self.rig()
        look(rig, (0.0, 40.0), front=True)
        self.hold_until(rig, 8200, front=True)              # 앞이 막혔다는 view가 8초 이어진다(시작 200 ms, 8200 ms 관측에서 timeout)
        self.assertEqual(kinds(rig, 'route_stall'), [])
        self.assertEqual(kinds(rig, 'route_detour'), [])
        self.assertEqual([e['reason'] for e in kinds(rig, 'route_threat_hold_end')], ['timeout'])
        end_ms = rig.t_ms
        while rig.t_ms < end_ms + 500:                      # 끝난 뒤 새로 센다: 600 ms 전에는 안 난다
            look(rig, (0.0, 40.0), front=True)
        self.assertEqual(kinds(rig, 'route_stall'), [])
        while rig.t_ms < end_ms + 1500:
            look(rig, (0.0, 40.0), front=True)
        self.assertEqual([e['src'] for e in kinds(rig, 'route_stall')], ['depth'])

    def test_a_blocked_signal_does_not_start_a_detour_during_the_hold(self):
        rig = self.rig()
        look(rig, (0.0, 40.0))
        rig.snap['blocked'] = True                          # 막힘 신호가 서도 선 채로 돌아가기를 시작하지 않는다
        self.hold_until(rig, 2000)
        self.assertEqual(kinds(rig, 'route_detour'), [])
        self.assertIsNone(rig.leaf._dt_phase)

    @staticmethod
    def scenario(card, icon):
        """걷다가 막혀 돌아가기까지 하는 대본을 돌려 틱마다 보낸 입력과 사건을 모은다."""
        rig = detour_rig(card)
        out = []
        for k in range(60):
            if k == 20:
                rig.snap['blocked'] = True
            if k == 21:
                rig.snap['blocked'] = False
            look(rig, icon, route=(0.0, 12.0, -25.0)[k % 3] if k > 30 else 0.0)
            out.append(sig(rig.sent))
        return out, rig.events

    def test_without_threat_in_the_card_or_without_the_icon_inputs_and_events_are_identical(self):
        base_sent, base_events = self.scenario(threat_card(threat=False), None)
        self.assertIn('route_detour', [k for k, _ in base_events])
        for card, icon in ((threat_card(threat=False), (10.0, 20.0)),        # 카드에 threat가 없으면 신호가 있어도 같다
                           (threat_card(), None),                            # 카드에 threat가 있어도 아이콘이 없으면 같다
                           (threat_card(), (None, None)),
                           (threat_card(), (10.0, 80.0)),                    # 멀거나 뒤쪽이면 멈추지 않는다
                           (threat_card(), (120.0, 20.0))):
            with self.subTest(icon=icon):
                sent, events = self.scenario(card, icon)
                self.assertEqual(sent, base_sent)
                self.assertEqual(events, base_events)
        self.assertNotIn('route_threat_hold', [k for k, _ in base_events])

    def test_event_kinds_and_fields_are_documented(self):
        for kind, keys in (('route_threat_hold', {'bearing', 'dist'}), ('route_threat_hold_end', {'reason', 'ms'})):
            self.assertIn(kind, EVENT_KINDS)
            self.assertEqual({k.strip() for k in EVENT_DATA[kind].split(',')}, keys)


WATCH_CFG = {'face_deg': 30, 'exit_px': 70, 'max_ms': 30000}
SAME = object()                                              # enter()의 마지막 관측에서 "아이콘을 그대로"라는 표지


def wlook(rig, icon=None, red=None, combat=False, route=0.0, front=None, grid=None, sides=None, **kw):
    """관측 한 장을 올리고 베이지 아이콘 신호(icon)와 빨간 경보 신호(red. None이면 키 자체가 없다. 없는 것은 (None, None))를 달아 한 틱 돈다."""
    rig.observe(route, **kw)
    signals = rig.snap['obs'].signals
    signals['threat_icon_bearing_deg'], signals['threat_icon_dist'] = icon if icon else (None, None)
    if red is not None:
        signals['threat_alert_bearing_deg'], signals['threat_alert_dist'] = red
    if combat:
        signals['combat'] = True
    if front is not None:
        set_depth(rig, 0.5, 0.5, front=front)
    if grid is not None:
        set_depth_grid(rig, grid)
    if sides is not None:                                    # 신선한 깊이 view의 side_open (왼쪽, 오른쪽)
        set_depth(rig, *sides)
    return rig.tick()


def held(sent) -> set:
    return {s[1] for s in sent if s[0] == 'hold'}


class WatchModeTest(unittest.TestCase):
    """카드 threat.watch가 있으면 R7 멈춤이 timeout으로 끝난 뒤 위협을 보며 w·a·s·d로 경로를 따라 걷는다(R7b)."""

    @staticmethod
    def rig(**kw):
        rig = detour_rig(threat_card(watch=dict(WATCH_CFG), **kw))
        rig.step(0.0)                                        # 100 ms: 걷기 시작
        return rig

    @staticmethod
    def enter(rig, icon=(0.0, 40.0), red=None, route=0.0, final=SAME, **kw):
        """멈춤을 200 ms에 열고 8200 ms에 timeout으로 끝낸다. 그 8200 ms 틱(지켜보기가 시작되는 틱)의 (status, sent)를 돌려준다."""
        wlook(rig, icon, red=red, route=route, **kw)
        while rig.t_ms < 8100:
            wlook(rig, icon, red=red, route=route, **kw)
        return wlook(rig, icon if final is SAME else final, red=red, route=route, **kw)

    def watching(self, **kw):
        rig = self.rig(**kw)
        self.enter(rig)
        self.assertIsNotNone(rig.leaf._wt)
        return rig

    # ---- 시작

    def test_starts_after_a_timeout_hold_with_the_current_target(self):
        rig = self.rig()
        status, sent = self.enter(rig)
        self.assertEqual(status, R)
        self.assertEqual(kinds(rig, 'route_threat_hold_end'), [{'reason': 'timeout', 'ms': 8000}])
        self.assertEqual(kinds(rig, 'route_watch_start'), [{'bearing': 0.0, 'dist': 40.0, 'alert': False}])
        self.assertEqual(sent, [('release', 'shift'), ('hold', 'w')])            # 달리기는 떼고 경로(정면)로 걷는다
        self.assertEqual(rig.leaf._wt, {'t0_ns': 8200 * MS, 'turns': 0, 'missing_ns': None, 'stalls': 0, 'side_t0_ns': None,
                                        'side_until_ns': None, 'side_tag': None, 'last_side': None})
        self.assertEqual(len(kinds(rig, 'route_threat_hold')), 1)

    def test_not_after_a_combat_or_halted_hold_or_without_a_hold(self):
        rig = self.rig()
        wlook(rig, (0.0, 40.0))
        wlook(rig, (0.0, 40.0), combat=True)
        self.assertEqual([e['reason'] for e in kinds(rig, 'route_threat_hold_end')], ['combat'])
        self.assertIsNone(rig.leaf._wt)
        self.assertEqual(kinds(rig, 'route_watch_start'), [])
        rig = self.rig()
        wlook(rig, (0.0, 40.0))
        rig.halt()
        self.assertEqual([e['reason'] for e in kinds(rig, 'route_threat_hold_end')], ['halted'])
        self.assertIsNone(rig.leaf._wt)
        rig = self.rig()
        wlook(rig, (0.0, 40.0))
        wlook(rig, (0.0, 40.0), state='paused')
        self.assertEqual([e['reason'] for e in kinds(rig, 'route_threat_hold_end')], ['halted'])
        rig = self.rig()
        for _ in range(20):
            wlook(rig, None)
        self.assertEqual(kinds(rig, 'route_watch_start'), [])
        self.assertEqual(kinds(rig, 'route_watch_end'), [])

    def test_a_card_without_watch_never_starts_one(self):
        rig = detour_rig(threat_card())
        rig.step(0.0)
        self.enter(rig)
        self.assertEqual([e['reason'] for e in kinds(rig, 'route_threat_hold_end')], ['timeout'])
        self.assertIsNone(rig.leaf._wt)
        self.assertEqual(kinds(rig, 'route_watch_start'), [])

    def test_start_without_a_target_reports_none_and_ends_gone(self):
        rig = self.rig()
        self.enter(rig, final=None)
        self.assertEqual(kinds(rig, 'route_watch_start'), [{'bearing': None, 'dist': None, 'alert': False}])
        for _ in range(20):
            wlook(rig, None)
        self.assertEqual([e['reason'] for e in kinds(rig, 'route_watch_end')], ['gone'])

    def test_running_while_watching_even_past_ms_and_same_observation_renews(self):
        rig = self.rig()
        self.enter(rig)
        rig.leaf.ms = 1000.0                                  # 시작한 지 8초가 넘었다
        status, sent = rig.tick()                             # 같은 관측: 눌린 키의 hold만 갱신한다
        self.assertEqual((status, sent), (R, [('hold', 'w')]))
        status, _ = wlook(rig, (0.0, 40.0))
        self.assertEqual(status, R)

    # ---- 대상

    def test_target_is_the_nearer_of_the_beige_icon_and_the_red_alert(self):
        for icon, red, want in (((0.0, 40.0), (50.0, 30.0), (50.0, 30.0, True)),
                                ((0.0, 30.0), (50.0, 40.0), (0.0, 30.0, False)),
                                ((0.0, 30.0), (50.0, 30.0), (0.0, 30.0, False)),         # 같으면 아이콘
                                ((0.0, 40.0), None, (0.0, 40.0, False)),
                                ((0.0, 40.0), (None, None), (0.0, 40.0, False)),
                                ((0.0, 40.0), (float('nan'), 10.0), (0.0, 40.0, False)),   # 낡거나 틀린 경보는 건너뛴다
                                ((0.0, 40.0), (True, 10.0), (0.0, 40.0, False)),
                                (None, (-20.0, 60.0), (-20.0, 60.0, True))):
            with self.subTest(icon=icon, red=red):
                rig = self.rig()
                self.enter(rig, icon=(0.0, 40.0), red=red, final=icon)
                self.assertEqual(kinds(rig, 'route_watch_start'),
                                 [{'bearing': want[0], 'dist': want[1], 'alert': want[2]}])

    def test_the_red_alert_alone_never_starts_the_hold(self):
        rig = self.rig()
        for _ in range(5):
            wlook(rig, None, red=(0.0, 20.0))
        self.assertEqual(kinds(rig, 'route_threat_hold'), [])

    def test_while_watching_the_nearer_target_drives_far_and_the_turn(self):
        rig = self.watching()
        _, sent = wlook(rig, (0.0, 60.0), red=(-45.0, 50.0))     # 빨간 쪽이 가깝다: 왼쪽으로 45도
        self.assertEqual([s for s in sent if s[0] == 'move'], [('move', None, look_units(rig.ctx.services['card'], -45.0))])
        wlook(rig, (0.0, 60.0), red=(-45.0, 90.0))                # 아이콘이 가깝고 70 안: 계속
        self.assertIsNotNone(rig.leaf._wt)
        wlook(rig, (0.0, 90.0), red=(-45.0, 80.0))                # 둘 다 70 밖: far
        self.assertEqual([e['reason'] for e in kinds(rig, 'route_watch_end')], ['far'])

    # ---- 돌기

    def test_turn_only_beyond_face_deg_with_gain_and_cap(self):
        rig = self.watching()
        card = rig.ctx.services['card']
        for bearing in (30.0, -30.0, 0.0, 29.9, -12.0):
            with self.subTest(still=bearing):
                _, sent = wlook(rig, (bearing, 40.0))
                self.assertEqual([s for s in sent if s[0] == 'move'], [])
        self.assertEqual(WATCH_TURN_GAIN, 1.0)
        self.assertEqual(WATCH_MAX_TURN_DEG, 60.0)
        n = 0
        for bearing in (30.1, -30.1, 45.0, -45.0, 59.0, 100.0, -170.0, 60.0):
            with self.subTest(turn=bearing):
                _, sent = wlook(rig, (bearing, 40.0))
                n += 1
                deg = max(-WATCH_MAX_TURN_DEG, min(WATCH_MAX_TURN_DEG, bearing * WATCH_TURN_GAIN))
                self.assertEqual([s for s in sent if s[0] == 'move'], [('move', None, look_units(card, deg))])
                self.assertIn(('move', 'watch'), tags(rig))
                self.assertEqual(sent[0][0], 'move')                  # 돈 뒤에 키를 정한다
        self.assertEqual(rig.leaf._wt['turns'], n)
        self.assertEqual(len(kinds(rig, 'route_threat_hold')), 1)    # 지켜보는 동안 새 멈춤은 없다

    def test_turn_is_clamped_to_60_degrees_not_30(self):
        rig = self.watching()
        _, sent = wlook(rig, (100.0, 40.0))
        self.assertEqual(sent[0], ('move', None, look_units(rig.ctx.services['card'], 60.0)))
        _, sent = wlook(rig, (-100.0, 40.0))
        self.assertEqual(sent[0], ('move', None, look_units(rig.ctx.services['card'], -60.0)))

    def test_the_turn_count_is_reported_at_the_end(self):
        rig = self.watching()
        wlook(rig, (45.0, 40.0))
        wlook(rig, (10.0, 40.0))
        wlook(rig, (-45.0, 40.0))
        wlook(rig, (0.0, 80.0))
        self.assertEqual([(e['reason'], e['turns']) for e in kinds(rig, 'route_watch_end')], [('far', 2)])

    # ---- 걷기

    def test_key_choice_for_each_route_angle(self):
        rig = self.watching()
        table = ((0.0, {'w'}), (45.0, {'w', 'd'}), (90.0, {'d'}), (135.0, {'s', 'd'}), (180.0, {'s'}),
                 (-45.0, {'w', 'a'}), (-90.0, {'a'}), (-135.0, {'s', 'a'}), (-180.0, {'s'}),
                 (22.5, {'w'}), (22.6, {'w', 'd'}), (67.4, {'w', 'd'}), (67.5, {'d'}), (112.5, {'d'}), (112.6, {'s', 'd'}),
                 (157.4, {'s', 'd'}), (157.5, {'s'}), (-22.5, {'w'}), (-22.6, {'w', 'a'}), (-67.5, {'a'}),
                 (-112.6, {'s', 'a'}), (-157.5, {'s'}))
        for route, keys in table:
            with self.subTest(route=route):
                _, sent = wlook(rig, (0.0, 40.0), route=route)
                self.assertEqual(held(sent), keys)
                self.assertEqual([s for s in sent if s[0] == 'move'], [])
                names = {'w': 'forward', 's': 'back', 'a': 'left', 'd': 'right'}
                self.assertEqual(sorted(t for k, t in tags(rig) if k == 'hold'), sorted(names[k] for k in keys))
                self.assertEqual(set(rig.leaf._wt_keys), {names[k] for k in keys})
        for i in rig.sent:
            if i.kind == 'hold':
                self.assertEqual(i.ms, 500)                      # HOLD_LEASE_MS

    def test_the_route_angle_is_corrected_by_the_turn_sent_this_tick(self):
        rig = self.watching()
        _, sent = wlook(rig, (45.0, 40.0), route=45.0)           # 45도 돌면 경로는 정면: r = 0
        self.assertEqual(held(sent), {'w'})
        _, sent = wlook(rig, (-100.0, 40.0), route=0.0)          # -60도 돌면 경로는 +60: 앞과 오른쪽
        self.assertEqual(held(sent), {'w', 'd'})
        _, sent = wlook(rig, (100.0, 40.0), route=0.0)           # +60도 돌면 경로는 -60: 앞과 왼쪽
        self.assertEqual(held(sent), {'w', 'a'})
        _, sent = wlook(rig, (31.0, 40.0), route=90.0)           # 31도 돌면 r = 59: 앞과 오른쪽(돌지 않으면 오른쪽만)
        self.assertEqual(held(sent), {'w', 'd'})
        _, sent = wlook(rig, (20.0, 40.0), route=90.0)           # 돌지 않으면 보정도 없다: 오른쪽만
        self.assertEqual(held(sent), {'d'})
        _, sent = wlook(rig, (60.0, 40.0), route=-150.0)         # 60도 돌면 r = -210 -> 150: 뒤와 오른쪽
        self.assertEqual(held(sent), {'s', 'd'})

    def test_keys_no_longer_wanted_are_released_and_kept_ones_are_renewed(self):
        rig = self.watching()
        self.assertEqual(rig.leaf._wt_keys, {'forward': 'w'})
        _, sent = wlook(rig, (0.0, 40.0), route=90.0)
        self.assertEqual(sent, [('release', 'w'), ('hold', 'd')])
        _, sent = wlook(rig, (0.0, 40.0), route=0.0)
        self.assertEqual(sent, [('release', 'd'), ('hold', 'w')])
        _, sent = wlook(rig, (0.0, 40.0), route=45.0)
        self.assertEqual(sent, [('hold', 'w'), ('hold', 'd')])
        _, sent = wlook(rig, (0.0, 40.0), route=45.0)              # 그대로면 hold만 갱신한다
        self.assertEqual(sent, [('hold', 'w'), ('hold', 'd')])
        self.assertEqual(rig.tick()[1], [('hold', 'w'), ('hold', 'd')])        # 같은 관측도 눌린 키만 갱신한다
        _, sent = wlook(rig, (0.0, 40.0), route=180.0)
        self.assertEqual(sent, [('release', 'w'), ('release', 'd'), ('hold', 's')])
        self.assertEqual(rig.leaf._wt_keys, {'back': 's'})

    def test_no_sprint_during_the_watch(self):
        rig = self.watching()
        for k in range(40):
            _, sent = wlook(rig, (0.0, 40.0), route=(0.0, 10.0, -15.0)[k % 3])
            self.assertNotIn('shift', held(sent))
            self.assertNotIn(('hold', 'shift'), sent)
        rig = self.rig()
        _, sent = self.enter(rig, route=0.0)
        self.assertEqual(sent[0], ('release', 'shift'))

    def test_a_missing_target_keeps_the_keys_and_does_not_turn(self):
        rig = self.watching()
        wlook(rig, (0.0, 40.0), route=90.0)
        _, sent = wlook(rig, None, route=0.0)                    # 키를 새로 고르지 않는다(경로가 정면이어도 d를 유지)
        self.assertEqual(sent, [('hold', 'd')])
        _, sent = wlook(rig, None, route=-90.0)
        self.assertEqual(sent, [('hold', 'd')])
        self.assertEqual(rig.leaf._wt['missing_ns'], rig.t_ms * MS - 100 * MS)

    # ---- 끝

    def test_ends_far_when_the_target_is_beyond_exit_px_and_walking_resumes(self):
        rig = self.watching()
        wlook(rig, (0.0, 70.0))
        self.assertEqual(kinds(rig, 'route_watch_end'), [])
        _, sent = wlook(rig, (0.0, 70.1))
        self.assertEqual(kinds(rig, 'route_watch_end'), [{'reason': 'far', 'ms': 200, 'turns': 0, 'stalls': 0}])
        self.assertIsNone(rig.leaf._wt)
        self.assertEqual(rig.leaf._wt_keys, {})
        self.assertEqual(sent[0], ('release', 'w'))
        self.assertIn(('hold', 'w'), sent)                       # 이 관측부터 평소 걷기
        self.assertIn(('hold', 'shift'), sent)

    def test_ends_gone_only_after_1500_ms_without_a_target(self):
        rig = self.watching()                                    # 8200
        self.assertEqual(WATCH_GONE_MS, 1500.0)
        while rig.t_ms < 9800:                                   # 8300에 처음 사라졌고 9800이면 1500 ms: 아직
            wlook(rig, None)
        self.assertEqual(kinds(rig, 'route_watch_end'), [])
        self.assertIsNotNone(rig.leaf._wt)
        _, sent = wlook(rig, None)                               # 9900: 1600 ms
        self.assertEqual(kinds(rig, 'route_watch_end'), [{'reason': 'gone', 'ms': 1700, 'turns': 0, 'stalls': 0}])
        self.assertEqual(sent[0], ('release', 'w'))
        self.assertIn(('hold', 'w'), sent)

    def test_the_gone_clock_restarts_when_the_target_reappears(self):
        rig = self.watching()
        while rig.t_ms < 9100:                                   # 8300부터 800 ms 안 보임
            wlook(rig, None)
        wlook(rig, (0.0, 40.0))                                  # 9200: 다시 보인다
        self.assertIsNone(rig.leaf._wt['missing_ns'])
        while rig.t_ms < 10600:                                  # 다시 9300부터 1300 ms 안 보임
            wlook(rig, None)
        self.assertEqual(kinds(rig, 'route_watch_end'), [])
        while rig.t_ms < 10900:
            wlook(rig, None)
        self.assertEqual([e['reason'] for e in kinds(rig, 'route_watch_end')], ['gone'])

    def test_ends_max_after_max_ms(self):
        rig = self.watching()                                    # 시작 8200
        while rig.t_ms < 38200:                                  # 경과 30000 ms는 아직
            wlook(rig, (0.0, 40.0))
        self.assertEqual(kinds(rig, 'route_watch_end'), [])
        wlook(rig, (0.0, 40.0))                                  # 38300: 30100 ms
        self.assertEqual(kinds(rig, 'route_watch_end'), [{'reason': 'max', 'ms': 30100, 'turns': 0, 'stalls': 0}])

    def test_time_going_backwards_ends_the_watch_with_max(self):
        for icon in ((0.0, 40.0), None):                         # 대상이 보이든 안 보이든
            with self.subTest(icon=icon):
                rig = self.watching()                            # 시작 8200
                wlook(rig, (0.0, 40.0))
                _, sent = wlook(rig, icon, dt_ms=-500)           # 7900: 시작보다 앞선 관측
                self.assertEqual([e['reason'] for e in kinds(rig, 'route_watch_end')], ['max'])
                self.assertIsNone(rig.leaf._wt)
                self.assertEqual(rig.leaf._wt_keys, {})
                self.assertEqual(sent[0], ('release', 'w'))

    def test_time_going_backwards_reanchors_the_gone_clock(self):
        rig = self.watching()                                    # 시작 8200
        wlook(rig, (0.0, 40.0))                                  # 8300
        wlook(rig, None)                                         # 8400: 처음 사라졌다
        wlook(rig, None)                                         # 8500
        self.assertEqual(rig.leaf._wt['missing_ns'], 8400 * MS)
        wlook(rig, None, dt_ms=-250)                             # 8250: 시작 뒤지만 사라진 시각보다 앞선다 -> 지금부터 다시 센다
        self.assertEqual(rig.leaf._wt['missing_ns'], 8250 * MS)
        self.assertEqual(kinds(rig, 'route_watch_end'), [])
        while rig.t_ms < 9750:                                   # 8250부터 1500 ms는 아직
            wlook(rig, None)
        self.assertEqual(kinds(rig, 'route_watch_end'), [])
        wlook(rig, None)                                         # 9850: 1600 ms
        self.assertEqual([e['reason'] for e in kinds(rig, 'route_watch_end')], ['gone'])

    def test_max_also_ends_a_flickering_target(self):
        rig = self.watching()
        k = 0
        while rig.t_ms < 38300 and not kinds(rig, 'route_watch_end'):
            k += 1
            wlook(rig, None if k % 10 == 0 else (0.0, 40.0))        # 1초에 한 번만 안 보인다(gone이 서지 않는다)
        self.assertEqual([e['reason'] for e in kinds(rig, 'route_watch_end')], ['max'])

    def test_combat_ends_it_releases_the_keys_and_sends_nothing_else(self):
        rig = self.watching()
        wlook(rig, (0.0, 40.0), route=135.0)                     # s·d를 누른 채
        status, sent = wlook(rig, (90.0, 40.0), route=0.0, combat=True)
        self.assertEqual(status, R)
        self.assertEqual(sorted(sent), [('release', 'd'), ('release', 's')])        # 떼기만 하고 돌지도 걷지도 않는다
        self.assertEqual(kinds(rig, 'route_watch_end'), [{'reason': 'combat', 'ms': 200, 'turns': 0, 'stalls': 0}])
        self.assertIsNone(rig.leaf._wt)
        self.assertEqual(rig.leaf._wt_keys, {})
        rig.halt()                                               # 이미 끝났으니 사건이 또 나지 않는다
        self.assertEqual(len(kinds(rig, 'route_watch_end')), 1)

    def test_halt_ends_with_halted_and_releases_every_key_pressed_by_the_watch(self):
        rig = self.watching()
        wlook(rig, (0.0, 40.0), route=135.0)
        sent = rig.halt()
        self.assertEqual(kinds(rig, 'route_watch_end'), [{'reason': 'halted', 'ms': 100, 'turns': 0, 'stalls': 0}])
        self.assertTrue({('release', 's'), ('release', 'd'), ('release', 'w'), ('release', 'shift')} <= set(sent), sent)
        self.assertIsNone(rig.leaf._wt)
        self.assertEqual(rig.leaf._wt_keys, {})
        rig.halt()
        self.assertEqual(len(kinds(rig, 'route_watch_end')), 1)

    def test_leaving_gameplay_or_losing_the_route_ends_with_halted(self):
        rig = self.watching()
        wlook(rig, (0.0, 40.0), route=-135.0)
        _, sent = wlook(rig, (0.0, 40.0), state='paused')
        self.assertEqual([e['reason'] for e in kinds(rig, 'route_watch_end')], ['halted'])
        self.assertTrue({('release', 's'), ('release', 'a')} <= set(sent), sent)
        rig = self.watching()
        wlook(rig, (0.0, 40.0), route=135.0)
        status, sent = wlook(rig, (0.0, 40.0), visible=False)
        self.assertEqual(status, F)
        self.assertEqual([e['reason'] for e in kinds(rig, 'route_watch_end')], ['halted'])
        self.assertTrue({('release', 's'), ('release', 'd')} <= set(sent), sent)

    def test_a_refused_hold_or_move_ends_with_halted_and_fails(self):
        rig = self.watching()
        rig.refuse = {'hold'}
        status, _ = wlook(rig, (0.0, 40.0))
        self.assertEqual(status, F)
        self.assertEqual([e['reason'] for e in kinds(rig, 'route_watch_end')], ['halted'])
        self.assertIsNone(rig.leaf._wt)
        rig = self.watching()
        rig.refuse = {'move'}
        status, _ = wlook(rig, (60.0, 40.0))
        self.assertEqual(status, F)
        self.assertEqual([(e['reason'], e['turns']) for e in kinds(rig, 'route_watch_end')], [('halted', 1)])

    def test_the_cooldown_restarts_when_the_watch_ends(self):
        rig = self.watching()                                    # 쿨다운은 8200(멈춤 끝)부터 45000이면 53200
        wlook(rig, (0.0, 80.0))                                  # 8300: far로 끝 -> 쿨다운은 8300부터 53300
        end_ms = rig.t_ms
        self.assertEqual(len(kinds(rig, 'route_watch_end')), 1)
        for dt, again in ((44900, False), (99, False), (1, True)):
            wlook(rig, (0.0, 40.0), dt_ms=dt)
            self.assertEqual(len(kinds(rig, 'route_threat_hold')), 2 if again else 1, rig.t_ms - end_ms)
        self.assertEqual(rig.t_ms - end_ms, 45000)

    def test_a_second_hold_can_lead_to_a_second_watch(self):
        rig = self.watching()
        wlook(rig, (0.0, 80.0))                                  # far로 끝
        wlook(rig, (0.0, 40.0), dt_ms=45000)                     # 쿨다운이 지나 다시 멈춘다
        self.assertEqual(len(kinds(rig, 'route_threat_hold')), 2)
        start = rig.t_ms
        while rig.t_ms < start + 7900:
            wlook(rig, (0.0, 40.0))
        self.assertEqual(len(kinds(rig, 'route_watch_start')), 1)
        wlook(rig, (0.0, 40.0))
        self.assertEqual(len(kinds(rig, 'route_watch_start')), 2)
        self.assertIsNotNone(rig.leaf._wt)

    # ---- 막힘

    def test_the_third_thumb_stall_while_watching_ends_it_and_starts_the_detour(self):
        rig = self.rig(stall=STALL)
        self.enter(rig, thumb=THUMB)                             # 8200: 지켜보기 시작(걷는 키를 누른다)
        while rig.t_ms < 10100:
            wlook(rig, (0.0, 40.0), thumb=THUMB, grid=0.1)       # 깊이는 앞이 트였다고 하지만 지켜보는 동안은 거르지 않는다
        self.assertEqual(kinds(rig, 'route_stall'), [])
        self.assertIsNotNone(rig.leaf._wt)
        wlook(rig, (0.0, 40.0), thumb=THUMB, grid=0.1)           # 10200: 2000 ms
        self.assertEqual(kinds(rig, 'route_stall'), [{'ms': 2000, 'diff': 0.0, 'src': 'thumb'}])
        self.assertEqual(kinds(rig, 'route_stall_veto'), [])
        self.assertEqual(kinds(rig, 'route_watch_end'), [])      # 첫 막힘은 옆걸음으로 이어간다(R7c)
        while not kinds(rig, 'route_watch_end'):
            self.assertLess(rig.t_ms, 20000)
            wlook(rig, (0.0, 40.0), thumb=THUMB, grid=0.1)
        self.assertEqual(len(kinds(rig, 'route_stall')), 3)
        self.assertEqual([e['reason'] for e in kinds(rig, 'route_watch_end')], ['stall'])
        self.assertEqual([e['kind'] for e in kinds(rig, 'route_detour')], ['turn'])
        self.assertIsNotNone(rig.leaf._dt_phase)
        self.assertIsNone(rig.leaf._wt)
        self.assertEqual(rig.leaf._wt_keys, {})

    def test_changing_thumbs_do_not_stall_the_watch(self):
        rig = self.rig(stall=STALL)
        self.enter(rig, thumb=THUMB)
        for k in range(60):
            wlook(rig, (0.0, 40.0), thumb='0123456789abcdef'[k % 16] * 256)
        self.assertEqual(kinds(rig, 'route_stall'), [])
        self.assertIsNotNone(rig.leaf._wt)

    def test_the_depth_fast_block_is_off_while_watching(self):
        rig = self.watching()
        for _ in range(30):                                      # 앞이 막혔다는 신선한 view가 3초 이어진다
            wlook(rig, (0.0, 40.0), front=True)
        self.assertEqual(kinds(rig, 'route_stall'), [])
        self.assertEqual(kinds(rig, 'route_detour'), [])
        self.assertIsNotNone(rig.leaf._wt)

    # ---- 동치

    @staticmethod
    def scripted(card, end):
        """멈춤을 열었다가 combat·halt로 끝내고 걷는 대본의 틱별 입력과 사건."""
        rig = detour_rig(card)
        rig.step(0.0)
        out = []
        wlook(rig, (30.0, 40.0))
        out.append(sig(rig.sent))
        while rig.t_ms < 1000:
            wlook(rig, (25.0, 40.0))
            out.append(sig(rig.sent))
        if end == 'combat':
            wlook(rig, (25.0, 40.0), combat=True)
            out.append(sig(rig.sent))
        else:
            out.append(rig.halt())
        for k in range(40):
            wlook(rig, (25.0, 40.0), route=(0.0, 12.0, -25.0)[k % 3])
            out.append(sig(rig.sent))
        return out, rig.events

    def test_a_card_with_watch_behaves_like_before_unless_a_hold_times_out(self):
        for end in ('combat', 'halt'):
            with self.subTest(end=end):
                base = self.scripted(threat_card(), end)
                self.assertEqual(self.scripted(threat_card(watch=dict(WATCH_CFG)), end), base)
                self.assertNotIn('route_watch_start', [k for k, _ in base[1]])
        for icon in (None, (None, None), (10.0, 80.0), (120.0, 20.0)):
            with self.subTest(icon=icon):
                base = ThreatHoldTest.scenario(threat_card(), icon)
                self.assertEqual(ThreatHoldTest.scenario(threat_card(watch=dict(WATCH_CFG)), icon), base)

    def test_a_card_without_watch_after_a_timeout_hold_walks_like_r7(self):
        rig = detour_rig(threat_card())
        rig.step(0.0)
        wlook(rig, (0.0, 40.0))
        while rig.t_ms < 8100:
            wlook(rig, (0.0, 40.0))
        _, sent = wlook(rig, (0.0, 40.0), route=90.0)
        self.assertTrue(any(s[0] == 'move' for s in sent))           # R7처럼 경로 쪽으로 돈다(90°면 제자리에서 돌고 w는 뗀다)
        self.assertEqual(held(sent) & {'s', 'a', 'd'}, set())
        self.assertEqual([k for k, _ in rig.events if k.startswith('route_watch')], [])

    def test_event_kinds_and_fields_are_documented(self):
        for kind, keys in (('route_watch_start', {'bearing', 'dist', 'alert'}),
                           ('route_watch_end', {'reason', 'ms', 'turns', 'stalls'}),
                           ('route_watch_sidestep', {'n', 'side', 'src'})):
            self.assertIn(kind, EVENT_KINDS)
            self.assertEqual({k.strip() for k in EVENT_DATA[kind].split(',')}, keys)


class WatchSidestepTest(unittest.TestCase):
    """지켜보는 중 막히면(썸네일) 끝내지 않고 WATCH_SIDESTEP_MS 동안 옆키 하나로 옆걸음을 한다. 막힘이 WATCH_STALL_MAX번째면 끝낸다(R7c)."""

    @staticmethod
    def watching():
        """막힘 감시가 있는 카드로 8200 ms에 지켜보기를 시작한 rig(대상은 정면 40 px, 경로는 정면)."""
        rig = WatchModeTest.rig(stall=STALL)
        WatchModeTest.enter(rig, thumb=THUMB)
        assert rig.leaf._wt is not None
        return rig

    @staticmethod
    def stall_once(rig, icon=(0.0, 40.0), **kw):
        """다음 막힘(route_stall)이 날 때까지 같은 그림(thumb)으로 돌린다. 막힘이 난 틱의 (status, sent)."""
        n = len(kinds(rig, 'route_stall'))
        for _ in range(100):
            out = wlook(rig, icon, thumb=THUMB, **kw)
            if len(kinds(rig, 'route_stall')) > n:
                return out
        raise AssertionError('막힘이 안 났다')

    def test_the_first_stall_sidesteps_and_the_watch_goes_on(self):
        self.assertEqual((WATCH_STALL_MAX, WATCH_SIDESTEP_MS), (3, 1500.0))
        rig = self.watching()
        while rig.t_ms < 10100:
            wlook(rig, (0.0, 40.0), thumb=THUMB)
        status, sent = wlook(rig, (0.0, 40.0), thumb=THUMB)                      # 10200: 첫 막힘
        self.assertEqual(status, R)
        self.assertEqual(kinds(rig, 'route_stall'), [{'ms': 2000, 'diff': 0.0, 'src': 'thumb'}])
        self.assertEqual(kinds(rig, 'route_watch_sidestep'), [{'n': 1, 'side': 1, 'src': 'default'}])
        self.assertEqual(kinds(rig, 'route_watch_end'), [])
        self.assertEqual(sent[-2:], [('release', 'w'), ('hold', 'd')])           # 이 틱부터 앞을 떼고 오른쪽만
        self.assertEqual(rig.leaf._wt_keys, {'right': 'd'})
        self.assertIsNotNone(rig.leaf._wt)
        self.assertFalse(rig.leaf._stall)
        self.assertIsNone(rig.leaf._dt_phase)
        self.assertEqual(rig.tick()[1], [('hold', 'd')])                         # 같은 관측의 틱도 옆키만 갱신한다
        while rig.t_ms < 11600:                                                  # 11700 전까지(1500 ms) 옆키만, 대상 쪽으로 도는 것은 그대로
            _, sent = wlook(rig, (45.0, 40.0), thumb=THUMB)
            self.assertEqual(held(sent), {'d'}, rig.t_ms)
            self.assertEqual([s[0] for s in sent if s[0] == 'move'], ['move'])
            self.assertEqual(rig.leaf._wt_keys, {'right': 'd'})
        _, sent = wlook(rig, (45.0, 40.0), thumb=THUMB)                          # 11700: 끝, 평소 키(r = -45: 앞과 왼쪽)로
        self.assertEqual(held(sent), {'w', 'a'})
        self.assertIn(('release', 'd'), sent)
        self.assertEqual(rig.leaf._wt_keys, {'forward': 'w', 'left': 'a'})
        self.assertIsNone(rig.leaf._wt['side_tag'])
        self.assertEqual(kinds(rig, 'route_watch_end'), [])

    def test_the_depth_side_open_picks_the_side(self):
        for sides, side, key in (((0.2, 0.8), 1, 'd'), ((0.8, 0.2), -1, 'a')):
            with self.subTest(sides=sides):
                rig = self.watching()
                self.stall_once(rig, sides=sides)
                self.assertEqual(kinds(rig, 'route_watch_sidestep'), [{'n': 1, 'side': side, 'src': 'depth'}])
                self.assertEqual(set(rig.leaf._wt_keys.values()), {key})

    def test_without_depth_the_side_flips_from_the_pressed_lateral_key_else_the_last_side(self):
        for route, side, key in ((90.0, -1, 'a'), (-90.0, 1, 'd')):              # 오른쪽(왼쪽) 키를 누른 채 막혔다
            with self.subTest(route=route):
                rig = self.watching()
                self.stall_once(rig, route=route)
                self.assertEqual(kinds(rig, 'route_watch_sidestep'), [{'n': 1, 'side': side, 'src': 'flip'}])
                self.assertEqual(set(rig.leaf._wt_keys.values()), {key})
        rig = self.watching()                                                    # 옆키 없이 걷다 막힘: 처음은 오른쪽, 다음은 직전의 반대
        self.stall_once(rig)
        self.stall_once(rig)
        self.assertEqual(kinds(rig, 'route_watch_sidestep'),
                         [{'n': 1, 'side': 1, 'src': 'default'}, {'n': 2, 'side': -1, 'src': 'flip'}])
        self.assertEqual(rig.leaf._wt_keys, {'left': 'a'})
        rig = self.watching()                                                    # 깊이가 갈리면 직전과 상관없이 깊이를 따른다
        self.stall_once(rig)
        self.stall_once(rig, sides=(0.2, 0.8))
        self.assertEqual(kinds(rig, 'route_watch_sidestep')[1], {'n': 2, 'side': 1, 'src': 'depth'})

    def test_the_third_stall_ends_the_watch_with_stall_and_the_detour_starts(self):
        rig = self.watching()
        self.stall_once(rig)
        self.stall_once(rig)
        self.assertEqual(kinds(rig, 'route_watch_end'), [])
        self.assertEqual([e['n'] for e in kinds(rig, 'route_watch_sidestep')], [1, 2])
        status, sent = self.stall_once(rig)
        self.assertEqual(len(kinds(rig, 'route_stall')), 3)
        self.assertEqual(len(kinds(rig, 'route_watch_sidestep')), 2)             # 세 번째는 옆걸음이 아니다
        self.assertEqual(kinds(rig, 'route_watch_end'),
                         [{'reason': 'stall', 'ms': rig.t_ms - 8200, 'turns': 0, 'stalls': 3}])
        self.assertIsNone(rig.leaf._wt)
        self.assertEqual(rig.leaf._wt_keys, {})
        self.assertEqual([e['kind'] for e in kinds(rig, 'route_detour')], ['turn'])      # 평소 돌아가기가 같은 틱에 시작한다
        self.assertIsNotNone(rig.leaf._dt_phase)

    def test_a_sidestep_holds_the_lateral_key_while_the_target_is_missing(self):
        rig = self.watching()
        self.stall_once(rig)                                                     # 10200: 오른쪽 옆걸음
        for _ in range(3):
            status, sent = wlook(rig, None, thumb=THUMB)
            self.assertEqual((status, sent), (R, [('hold', 'd')]))
        self.assertEqual(rig.leaf._wt_keys, {'right': 'd'})
        self.assertEqual(kinds(rig, 'route_watch_end'), [])

    def test_a_sidestep_expiring_without_a_target_holds_the_route_keys_once_then_keeps_them(self):
        rig = self.watching()
        self.stall_once(rig)                                                     # 10200: 오른쪽 옆걸음(1500 ms)
        while rig.t_ms < 11600:
            wlook(rig, None, thumb=THUMB)
            self.assertEqual(rig.leaf._wt_keys, {'right': 'd'})
        status, sent = wlook(rig, None, thumb=THUMB, route=-90.0)                # 11700: 만료, 대상 없음 -> 경로(왼쪽)로
        self.assertEqual((status, sent), (R, [('release', 'd'), ('hold', 'a')]))
        self.assertEqual(rig.leaf._wt_keys, {'left': 'a'})
        self.assertIsNone(rig.leaf._wt['side_tag'])
        status, sent = wlook(rig, None, thumb=THUMB, route=0.0)                  # 11800: 그 뒤는 누른 키를 그대로
        self.assertEqual((status, sent), (R, [('hold', 'a')]))
        self.assertEqual(kinds(rig, 'route_watch_end'), [])

    def test_every_end_path_during_a_sidestep_releases_the_side_key(self):
        def stalled():
            rig = self.watching()
            self.stall_once(rig)                                                 # 10200: 오른쪽(d) 옆걸음
            return rig

        def halt():
            rig = stalled()
            return rig, None, rig.halt()

        def stop():
            rig = stalled()
            return (rig,) + wlook(rig, (0.0, 40.0), thumb=THUMB, state='paused')

        def combat():
            rig = stalled()
            return (rig,) + wlook(rig, (0.0, 40.0), thumb=THUMB, combat=True)

        def refused_at_start():
            rig = self.watching()
            send = rig.send
            rig.send = lambda i: send(i) and not (i.kind == 'hold' and i.key == 'd')      # 옆걸음 hold만 거절한다
            return (rig,) + self.stall_once(rig)

        def refused_same_observation():
            rig = stalled()
            rig.refuse = {'hold'}
            return (rig,) + rig.tick()

        def gone():
            rig = self.watching()
            while rig.t_ms < 9400:
                wlook(rig, (0.0, 40.0), thumb=THUMB)
            self.stall_once(rig, icon=None)                                      # 9500부터 대상이 없다(1500 ms는 11000 뒤): 10200에 옆걸음
            while not kinds(rig, 'route_watch_end'):
                self.assertLess(rig.t_ms, 11700)                                 # 옆걸음이 아직 끝나기 전에 gone이 선다
                out = wlook(rig, None, thumb=THUMB)
            return (rig,) + out

        for name, make, reason, status in (('halt', halt, 'halted', None), ('stop', stop, 'halted', None),
                                           ('combat', combat, 'combat', R), ('refused_at_start', refused_at_start, 'halted', F),
                                           ('refused_same_observation', refused_same_observation, 'halted', F),
                                           ('gone', gone, 'gone', None)):
            with self.subTest(name):
                rig, got, sent = make()
                if status is not None:
                    self.assertEqual(got, status)
                self.assertIn(('release', 'd'), sent)
                self.assertEqual(rig.leaf._wt_keys, {})
                self.assertIsNone(rig.leaf._wt)
                ends = kinds(rig, 'route_watch_end')
                self.assertEqual([(e['reason'], e['stalls']) for e in ends], [(reason, 1)])
                if name == 'combat':
                    self.assertEqual(sent, [('release', 'd')])                   # 돌지도 걷지도 않는다

    def test_the_target_missing_branch_swaps_old_keys_for_the_sidestep_key(self):
        rig = self.watching()
        self.stall_once(rig, route=90.0)                                         # 오른쪽 키를 누른 채 막힘 -> 왼쪽 옆걸음
        _, sent = wlook(rig, None, thumb=THUMB, route=90.0)
        self.assertEqual(sent, [('hold', 'a')])
        self.assertEqual(rig.leaf._wt_keys, {'left': 'a'})

    def test_time_going_backwards_cancels_the_sidestep(self):
        rig = self.watching()
        self.stall_once(rig)                                                     # 10200
        wlook(rig, (0.0, 40.0), thumb=THUMB)
        _, sent = wlook(rig, (0.0, 40.0), thumb=THUMB, dt_ms=-300)               # 10000: 옆걸음 시작보다 앞선 관측
        self.assertIsNone(rig.leaf._wt['side_tag'])
        self.assertEqual(held(sent), {'w'})                                      # 평소 키로 돌아온다
        self.assertIn(('release', 'd'), sent)
        self.assertEqual(kinds(rig, 'route_watch_end'), [])
        self.assertIsNotNone(rig.leaf._wt)

    def test_every_watch_end_carries_the_stall_count(self):
        rig = self.watching()
        self.stall_once(rig)
        wlook(rig, (0.0, 80.0), thumb=THUMB)                                     # far로 끝: 막힘은 한 번 겪었다
        self.assertEqual(kinds(rig, 'route_watch_end'), [{'reason': 'far', 'ms': rig.t_ms - 8200, 'turns': 0, 'stalls': 1}])

    def test_a_card_without_watch_has_no_sidestep_events(self):
        rig = detour_rig(threat_card(stall=STALL))
        rig.step(0.0)
        WatchModeTest.enter(rig, thumb=THUMB)
        for _ in range(60):
            wlook(rig, (0.0, 40.0), thumb=THUMB)
        self.assertEqual([k for k, _ in rig.events if k.startswith('route_watch')], [])
        self.assertGreaterEqual(len(kinds(rig, 'route_stall')), 1)               # 막힘은 났고 평소처럼 돌아가기를 시작했다
        self.assertGreaterEqual(len(kinds(rig, 'route_detour')), 1)


SCAN_CFG = {'near_m': 15, 'marker_deg': 20, 'offsets_deg': [45, 90, 135], 'walk_ms': 2500, 'max_ms': 30000}
UNREAD = {'valid': False}                                    # 목표가 멀어도 '멀다는 유효한 읽기'를 남기지 않는 읽기(far 기억과 무관한 시험용)
AUTO = object()                                              # sview()의 marker 인자: 월드 마커 yaw에서 방위를 계산한다


def scan_card(scan=True, stall=None, **over) -> GameCard:
    """detour_card(점프 없음)에 perception.minimap_route.scan(SCAN_CFG)을 더한 카드. stall이 있으면 stall도 단다."""
    d = copy.deepcopy(detour_card(stall=stall).data)
    if scan:
        d['perception']['minimap_route']['scan'] = dict(SCAN_CFG, **over)
    return GameCard.from_dict(d)


def scan_threat_card(stall=None, **over) -> GameCard:
    """threat_card(watch 포함)에 scan(SCAN_CFG)을 더한 카드."""
    d = copy.deepcopy(threat_card(stall=stall, watch=dict(WATCH_CFG)).data)
    d['perception']['minimap_route']['scan'] = dict(SCAN_CFG, **over)
    return GameCard.from_dict(d)


def scan_rig(card=None, yaw=True) -> Rig:
    """yaw=True면 look_dx_total·last_look_ns를 가진 YawRig, 아니면 카운터가 없는 Rig."""
    card = card or scan_card()
    return YawRig(card) if yaw else detour_rig(card)


def sview(rig, world_marker=0.0, marker=AUTO, bearing=0.0, dist=10, stable_age_ms=0, raw=None, raw_age_ms=0, no_dist=False,
          depth=True, front=False, left=0.5, right=0.5, blocked=None, dt_ms=100, combat=False, thumb=None, icon=None):
    """관측 한 장을 올리고 한 틱 돈다. 마커는 월드 yaw world_marker를 지금 시점(카운터/20)에서 본 방위(|방위| <= 60이면 보임)이고,
    marker가 None이면 안 보이고 수면 그 방위로 보인다. objective_dist(m=dist, stable_m=dist)·깊이 view·blocked를 snap에 단다."""
    yaw = getattr(rig, 'look_dx_total', 0) / 20.0
    b = wrap(world_marker - yaw)
    if marker is AUTO:
        mk = (True, b) if abs(b) <= 60 else (False, 0.0)
    else:
        mk = None if marker is None else (True, float(marker))
    rig.observe(bearing, dt_ms=dt_ms, marker=mk, thumb=thumb)
    signals = rig.snap['obs'].signals
    if combat:
        signals['combat'] = True
    if icon is not None:                                         # 위협 아이콘 (방위, 거리)
        signals['threat_icon_bearing_deg'], signals['threat_icon_dist'] = icon
    now = rig.ctx.now_ns
    if no_dist:
        rig.snap.pop('objective_dist', None)
    else:
        od = {'m': dist, 'valid': True, 't_ns': now, 'stable_m': dist, 'stable_t_ns': now - int(stable_age_ms * MS)}
        if raw:
            od.update(raw)
            if 't_ns' not in raw:
                od['t_ns'] = now - int(raw_age_ms * MS)
        rig.snap['objective_dist'] = od
    if depth:
        set_depth(rig, left, right, front=front)
    else:
        rig.snap.pop('view', None)
    rig.snap['blocked'] = blocked
    return rig.tick()


def begin_scan(rig, **kw):
    """한 걸음 걷고(100 ms) 200 ms에 막혀(깊이 왼쪽이 트임: side -1) 벽 훑기를 시작하는 틱의 (status, sent)."""
    sview(rig)
    return sview(rig, **dict(dict(blocked=True, left=0.8, right=0.2), **kw))


def drive(rig, until, limit=80, **kw) -> list:
    """until(rig)가 참이 될 때까지 sview를 반복한다(참이 된 틱까지의 (status, sent) 목록)."""
    out = []
    for _ in range(limit):
        out.append(sview(rig, **kw))
        if until(rig):
            return out
    raise AssertionError(f'{limit}틱 안에 조건이 안 섰다(phase={rig.leaf._sc_phase})')


def phase_is(name):
    return lambda rig: rig.leaf._sc_phase == name


class WallScanTest(unittest.TestCase):
    """카드 perception.minimap_route.scan이 있으면 목표 근처 막힘에서 돌아가기 걸음 대신 벽 훑기(R9)를 한다."""

    # ---- 카드가 없거나 시작 조건이 안 서면 돌아가기 그대로

    def test_a_card_without_scan_behaves_exactly_like_before(self):
        def scenario(rig, view):
            if view:
                sview(rig, bearing=30.0)
                out = sview(rig, bearing=30.0, blocked=True)
            else:
                rig.step(30.0)
                rig.snap['blocked'] = True
                out = rig.step(30.0)
            return out, list(rig.events), set(rig.bb)

        plain = scenario(detour_rig(detour_card()), False)
        near = scenario(scan_rig(scan_card(scan=False)), True)         # 목표 근처·마커 정면·깊이 있음
        self.assertEqual(near, plain)
        self.assertIn('route_detour', [k for k, _ in near[1]])
        self.assertEqual(near[2], set())

    def test_a_failed_start_condition_runs_the_detour_and_writes_nothing(self):
        cases = {
            'no dist': dict(no_dist=True), 'stale stable dist': dict(stable_age_ms=6000), 'far stable dist': dict(dist=16),
            'no marker': dict(marker=None), 'marker too wide': dict(marker=25.0), 'no depth': dict(depth=False),
            'fresh far raw read': dict(raw={'m': 125}),
        }
        for name, kw in cases.items():
            with self.subTest(name):
                rig = scan_rig()
                sview(rig)
                sview(rig, blocked=True, **kw)
                self.assertEqual(kinds(rig, 'route_scan_start'), [])
                self.assertEqual(len(kinds(rig, 'route_detour')), 1)
                self.assertNotIn('route_scan_active', rig.bb)
                self.assertNotIn(('move', 'scan'), tags(rig))
        rig = scan_rig(yaw=False)                                   # 카운터가 없다
        sview(rig)
        sview(rig, blocked=True)
        self.assertEqual(kinds(rig, 'route_scan_start'), [])
        self.assertEqual(len(kinds(rig, 'route_detour')), 1)

    def test_boundary_values_and_unusable_far_reads_still_start(self):
        cases = {'dist at near_m': dict(dist=15), 'marker at marker_deg': dict(marker=20.0, dist=10),
                 'invalid far read': dict(raw={'m': 125, 'valid': False}), 'far read without m': dict(raw={'m': None}),
                 'bool far read': dict(raw={'m': True}), 'stale far read': dict(raw={'m': 125}, raw_age_ms=6000),
                 'near raw read': dict(raw={'m': 20})}
        for name, kw in cases.items():
            with self.subTest(name):
                rig = scan_rig()
                sview(rig)
                sview(rig, blocked=True, left=0.8, right=0.2, **kw)
                self.assertEqual(len(kinds(rig, 'route_scan_start')), 1)
                self.assertEqual(kinds(rig, 'route_detour'), [])

    # ---- 시작과 돌기

    def test_start_emits_event_writes_bb_and_turns_toward_the_depth_side_in_chunks(self):
        rig = scan_rig()
        status, sent = begin_scan(rig)
        self.assertEqual(status, R)
        self.assertEqual(kinds(rig, 'route_scan_start'), [{'dist': 10, 'marker': 0.0, 'side': -1}])
        self.assertIs(rig.bb['route_scan_active'], True)
        self.assertEqual(rig.bb['route_scan_until_ns'], 200 * MS + 30000 * MS)
        self.assertEqual(sent, [('release', 'w'), ('release', 'shift'), ('move', None, -600)])        # 왼쪽 45도의 첫 30도
        self.assertEqual(tags(rig)[2], ('move', 'scan'))
        self.assertEqual(rig.leaf._sc_phase, 'turn')
        self.assertEqual(rig.leaf._sc_target, -45.0)
        self.assertEqual(kinds(rig, 'route_detour'), [])
        _, sent = sview(rig, blocked=True)                          # 다음 관측: 남은 15도
        self.assertEqual(dxs(sent), [-300])
        sview(rig, blocked=True)                                    # 겨눴다: 돌지 않고 앞을 본다
        self.assertEqual(rig.leaf._sc_phase, 'look')

    def test_marker_sign_decides_the_side_when_depth_has_no_preference(self):
        rig = scan_rig()
        sview(rig)
        sview(rig, marker=-10.0, blocked=True)                      # 깊이 차이 없음: 마커가 왼쪽이면 -1
        self.assertEqual(kinds(rig, 'route_scan_start')[0]['side'], -1)
        rig = scan_rig()
        sview(rig)
        sview(rig, marker=10.0, blocked=True)
        self.assertEqual(kinds(rig, 'route_scan_start')[0]['side'], 1)
        self.assertEqual(rig.leaf._sc_target, 55.0)                 # 마커 월드 yaw 10 + 45

    # ---- 보기

    def test_blocked_look_remembers_and_tries_the_other_side_without_walking(self):
        rig = scan_rig()
        begin_scan(rig, front=True)
        drive(rig, lambda r: kinds(r, 'route_scan_try'), front=True, left=0.8, right=0.2)
        self.assertEqual(kinds(rig, 'route_scan_try'), [{'off': -45.0, 'yaw': -45.0, 'result': 'blocked'}])
        self.assertEqual(rig.leaf._sc['tried'], [-45.0])
        self.assertEqual(rig.leaf._sc['tries'], 1)
        sent = sig(rig.sent)
        self.assertEqual(sent, [('release', 'w'), ('release', 'shift'), ('move', None, 600)])        # 같은 틱에 +45 쪽으로
        self.assertEqual(rig.leaf._sc_target, 45.0)
        self.assertNotIn('hold', [s[0] for s in sent])

    def test_tried_directions_within_20_degrees_are_skipped(self):
        rig = scan_rig()
        sview(rig)
        rig.leaf._sc = {'t0_ns': rig.ctx.now_ns, 'marker_yaw': 0.0, 'tried': [-50.0], 'last_side': None, 'steps': 0, 'tries': 0}
        sview(rig, blocked=True, left=0.8, right=0.2)               # 이어가는 세션: 시작 사건 없이 -45(시도한 -50 안)는 건너뛴다
        self.assertEqual(kinds(rig, 'route_scan_start'), [])
        self.assertEqual(rig.leaf._sc_target, 45.0)
        rig.leaf._sc['tried'] = [-50.0, 45.0 + 19.0, 45.0 - 21.0]   # 64: +45는 19 차이, 24: 21 차이
        drive(rig, phase_is('look'), left=0.8, right=0.2, front=True)
        drive(rig, lambda r: kinds(r, 'route_scan_try'), left=0.8, right=0.2, front=True)
        self.assertEqual(rig.leaf._sc_target, -90.0)                # +45 시도하고 -45는 건너뛰고 -90

    def test_open_look_walks_without_sprint_then_faces_the_marker_and_steers_again(self):
        rig = scan_rig()
        begin_scan(rig)
        drive(rig, phase_is('walk'))
        self.assertEqual(kinds(rig, 'route_scan_try'), [{'off': -45.0, 'yaw': -45.0, 'result': 'open'}])
        self.assertEqual(sig(rig.sent), [('hold', 'w')])
        walked = drive(rig, phase_is('face'))
        for _, sent in walked[:-1]:
            self.assertEqual(sent, [('hold', 'w')])                 # 달리기 없이 앞만 누른다
        walk = kinds(rig, 'route_scan_walk')
        self.assertEqual(walk, [{'off': -45.0, 'ms': 2500, 'reason': 'walked'}])
        self.assertEqual(rig.leaf._sc['last_side'], -1)
        self.assertEqual(rig.leaf._sc['steps'], 1)
        self.assertIn(('release', 'w'), sig(rig.sent))              # 마커를 다시 향하는 동안 앞은 뗀다
        self.assertEqual(dxs(sig(rig.sent)), [600])                 # -45에서 마커(0)로: 첫 30도
        drive(rig, lambda r: r.leaf._sc_phase is None)              # 마커 쪽 앞이 트였다: 한 걸음이 끝난다
        self.assertIs(rig.bb['route_scan_active'], True)            # 세션은 남는다
        self.assertIsNotNone(rig.leaf._sc)
        self.assertEqual(kinds(rig, 'route_scan_end'), [])
        _, sent = sview(rig)
        self.assertIn(('hold', 'w'), sent)                          # 평소 조향이 이어 걷는다
        self.assertEqual(kinds(rig, 'route_detour'), [])

    def test_a_blocked_marker_direction_after_the_walk_starts_the_next_candidate_at_once(self):
        rig = scan_rig()
        begin_scan(rig)
        drive(rig, phase_is('walk'))
        drive(rig, phase_is('face'))
        drive(rig, lambda r: r.leaf._sc_look_t0 is not None and r.leaf._sc_phase == 'face')
        sview(rig, front=True)
        _, sent = sview(rig, front=True)                            # 마커 쪽 앞이 막혔다
        self.assertEqual(rig.leaf._sc_phase, 'turn')
        self.assertIn(('release', 'w'), sent)
        self.assertEqual(len(dxs(sent)), 1)
        self.assertEqual(rig.leaf._sc['last_side'], -1)

    def test_walk_ends_early_when_newly_blocked_and_remembers_the_direction(self):
        rig = scan_rig()
        begin_scan(rig)
        drive(rig, phase_is('walk'))
        sview(rig, blocked=False)
        sview(rig, blocked=True)
        self.assertEqual(rig.leaf._sc_phase, 'face')
        self.assertEqual(kinds(rig, 'route_scan_walk'), [{'off': -45.0, 'ms': 200, 'reason': 'blocked'}])
        self.assertEqual(rig.leaf._sc['tried'], [-45.0])
        self.assertIsNone(rig.leaf._sc['last_side'])                # 걸은 시간이 walk_ms의 절반 미만

    def test_walk_ends_early_on_a_fresh_blocked_depth_after_500_ms(self):
        rig = scan_rig()
        begin_scan(rig)
        drive(rig, phase_is('walk'))
        for _ in range(4):
            sview(rig)
        self.assertEqual(kinds(rig, 'route_scan_walk'), [])
        sview(rig, front=True)                                      # 걷기 시작 500 ms
        self.assertEqual(kinds(rig, 'route_scan_walk'), [{'off': -45.0, 'ms': 500, 'reason': 'blocked'}])
        self.assertEqual(rig.leaf._sc['tried'], [-45.0])

    def test_no_depth_view_after_the_wait_walks_with_result_nodepth(self):
        rig = scan_rig()
        begin_scan(rig)
        drive(rig, phase_is('walk'), depth=False)
        self.assertEqual(kinds(rig, 'route_scan_try'), [{'off': -45.0, 'yaw': -45.0, 'result': 'nodepth'}])

    def test_running_even_past_ms_while_a_scan_step_is_pending(self):
        rig = scan_rig()
        begin_scan(rig)
        rig.leaf.ms = 1.0
        for _ in range(3):
            status, _ = sview(rig, blocked=True)
            self.assertEqual(status, R)
        drive(rig, phase_is('walk'))
        status, _ = sview(rig)
        self.assertEqual(status, R)

    # ---- halt·start를 거쳐도 이어간다

    def test_halt_during_a_walk_then_an_external_turn_re_aims_at_the_same_world_yaw(self):
        rig = scan_rig()
        begin_scan(rig, front=True)
        drive(rig, lambda r: kinds(r, 'route_scan_try'), front=True)            # -45는 막혔다
        drive(rig, phase_is('walk'))                                            # +45는 트였다
        self.assertEqual(rig.leaf._sc_target, 45.0)
        sview(rig)
        self.assertEqual(rig.halt(), [('release', 'w'), ('release', 'shift')])
        self.assertEqual(rig.leaf._sc_phase, 'turn')
        self.assertIs(rig.bb['route_scan_active'], True)
        rig.other_look(150.0)                                                   # 다른 서브트리의 hit_turn
        rig.leaf.start(rig.ctx)
        _, sent = sview(rig)
        self.assertEqual(dxs(sent), [-600])                                     # 목표까지 -150도: 한 번에 30도
        self.assertEqual(rig.leaf._sc_target, 45.0)
        self.assertEqual(rig.leaf._sc['tried'], [-45.0])
        self.assertEqual(len(kinds(rig, 'route_scan_start')), 1)
        drive(rig, phase_is('look'))
        self.assertLessEqual(abs(wrap(rig.look_dx_total / 20.0 - 45.0)), 5.0)
        self.assertEqual(kinds(rig, 'route_scan_end'), [])

    def test_halt_during_face_keeps_face_and_re_aims_the_marker(self):
        rig = scan_rig()
        begin_scan(rig)
        drive(rig, phase_is('walk'))
        drive(rig, phase_is('face'))
        rig.halt()
        self.assertEqual(rig.leaf._sc_phase, 'face')
        self.assertIsNone(rig.leaf._sc_look_t0)
        rig.other_look(-100.0)
        rig.leaf.start(rig.ctx)
        _, sent = sview(rig)
        self.assertEqual(dxs(sent), [600])                                      # 시점이 -115도로 돌아갔다: 마커(월드 0)까지 +115도 중 30도
        self.assertEqual(len(kinds(rig, 'route_scan_start')), 1)

    def test_a_non_gameplay_observation_pauses_but_keeps_the_session(self):
        rig = scan_rig()
        begin_scan(rig)
        drive(rig, phase_is('walk'))
        rig.observe(0.0, state='paused')
        rig.tick()
        self.assertEqual(rig.leaf._sc_phase, 'turn')
        self.assertIsNotNone(rig.leaf._sc)
        self.assertEqual(kinds(rig, 'route_scan_end'), [])

    def test_a_refused_input_fails_the_leaf_but_keeps_the_session(self):
        rig = scan_rig()
        begin_scan(rig)
        drive(rig, phase_is('walk'))
        rig.refuse.add('hold')
        status, _ = sview(rig)
        self.assertEqual(status, F)
        self.assertEqual(rig.leaf._sc_phase, 'turn')
        self.assertIsNotNone(rig.leaf._sc)
        self.assertIs(rig.bb['route_scan_active'], True)

    # ---- 세션 끝

    def test_session_ends_at_max_ms_and_the_detour_runs_on_the_next_block(self):
        rig = scan_rig()
        begin_scan(rig)
        sview(rig, dt_ms=31000, blocked=True, left=0.8, right=0.2)
        self.assertEqual(kinds(rig, 'route_scan_end'), [{'reason': 'max', 'ms': 31000, 'steps': 0, 'tries': 0}])
        self.assertIs(rig.bb['route_scan_active'], False)
        self.assertIsNone(rig.bb['route_scan_until_ns'])
        self.assertIsNone(rig.leaf._sc)
        self.assertEqual(len(kinds(rig, 'route_detour')), 1)                    # 같은 틱에 평소 돌아가기
        self.assertEqual(len(kinds(rig, 'route_scan_start')), 1)
        drive(rig, lambda r: r.leaf._dt_phase is None)
        sview(rig, blocked=True)                                                # 쿨다운(30초) 안: 또 막혀도 돌아가기
        self.assertEqual(len(kinds(rig, 'route_scan_start')), 1)
        self.assertEqual(len(kinds(rig, 'route_detour')), 2)
        drive(rig, lambda r: r.leaf._dt_phase is None)
        sview(rig, dt_ms=31000)
        sview(rig, blocked=True, left=0.8, right=0.2, marker=0.0)               # 쿨다운이 지나면 새 세션(돌아가기가 시점을 돌려 마커는 정면으로 둔다)
        self.assertEqual(len(kinds(rig, 'route_scan_start')), 2)

    def test_a_clock_going_backwards_ends_the_session_as_max(self):
        rig = scan_rig()
        begin_scan(rig)
        sview(rig, dt_ms=-1000)
        self.assertEqual(kinds(rig, 'route_scan_end'), [{'reason': 'max', 'ms': -1000, 'steps': 0, 'tries': 0}])
        self.assertIsNone(rig.leaf._sc)
        self.assertIsNone(rig.leaf._sc_phase)

    def test_max_is_checked_at_the_next_tick_after_a_halt(self):
        rig = scan_rig()
        begin_scan(rig)
        rig.halt()
        self.assertEqual(kinds(rig, 'route_scan_end'), [])
        rig.leaf.start(rig.ctx)
        sview(rig, dt_ms=31000)
        self.assertEqual([e['reason'] for e in kinds(rig, 'route_scan_end')], ['max'])

    def test_exhausted_ends_the_session_and_the_detour_starts_the_same_tick(self):
        rig = scan_rig(scan_card(offsets_deg=[45]))
        begin_scan(rig, front=True)
        drive(rig, lambda r: kinds(r, 'route_scan_end'), front=True, left=0.8, right=0.2)
        self.assertEqual([(e['off'], e['result']) for e in kinds(rig, 'route_scan_try')], [(-45.0, 'blocked'), (45.0, 'blocked')])
        end = kinds(rig, 'route_scan_end')
        self.assertEqual([(e['reason'], e['steps'], e['tries']) for e in end], [('exhausted', 0, 2)])
        self.assertEqual(len(kinds(rig, 'route_detour')), 1)                    # 같은 틱
        self.assertIs(rig.bb['route_scan_active'], False)
        self.assertIsNone(rig.bb['route_scan_until_ns'])
        self.assertIsNone(rig.leaf._sc_phase)

    def test_far_stable_distance_ends_the_session(self):
        rig = scan_rig()
        begin_scan(rig)
        sview(rig, dist=21, blocked=True)
        self.assertEqual([e['reason'] for e in kinds(rig, 'route_scan_end')], ['far'])
        self.assertEqual(len(kinds(rig, 'route_detour')), 1)                    # 시작 조건도 안 서니 돌아가기
        rig = scan_rig()
        begin_scan(rig)
        sview(rig, dist=20)                                                     # near_m + 5 = 20은 아직 안 먼 것이다
        self.assertEqual(kinds(rig, 'route_scan_end'), [])

    def test_a_fresh_far_raw_read_blocks_the_start_and_ends_an_active_session(self):
        rig = scan_rig()                                                        # stable_m은 10인데 방금 읽은 값이 125 m
        sview(rig)
        sview(rig, blocked=True, left=0.8, right=0.2, raw={'m': 125})
        self.assertEqual(kinds(rig, 'route_scan_start'), [])
        self.assertEqual(len(kinds(rig, 'route_detour')), 1)
        rig = scan_rig()
        begin_scan(rig)
        sview(rig, blocked=True, raw={'m': 125})
        end = kinds(rig, 'route_scan_end')
        self.assertEqual([(e['reason'], e['steps'], e['tries']) for e in end], [('far', 0, 0)])
        self.assertIs(rig.bb['route_scan_active'], False)
        self.assertEqual(len(kinds(rig, 'route_detour')), 1)                    # 같은 틱에 돌아가기
        rig = scan_rig()                                                        # 없음·무효·낡은 읽기는 세션을 끝내지 않는다
        begin_scan(rig)
        for raw, age in (({'m': None}, 0), ({'m': 125, 'valid': False}, 0), ({'m': 125}, 6000)):
            sview(rig, blocked=True, raw=raw, raw_age_ms=age)
        self.assertEqual(kinds(rig, 'route_scan_end'), [])

    def test_off_when_the_yaw_counter_disappears(self):
        rig = scan_rig()
        begin_scan(rig)
        del rig.look_dx_total
        sview(rig)
        self.assertEqual([e['reason'] for e in kinds(rig, 'route_scan_end')], ['off'])
        self.assertIsNone(rig.leaf._sc_phase)

    def test_scan_does_not_feed_stall_watch_or_front_stall(self):
        rig = scan_rig()
        begin_scan(rig)
        drive(rig, phase_is('walk'))
        self.assertIsNone(rig.leaf._fs_first)
        sview(rig, front=True)
        self.assertIsNone(rig.leaf._fs_first)

    # ---- 돌아가기를 다시 시작하는 자리에서도 벽 훑기 조건을 본다

    def test_a_detour_walk_newly_blocked_after_the_scan_conditions_became_true_restarts_as_a_scan(self):
        rig = scan_rig()
        sview(rig, dist=50, raw=UNREAD)
        sview(rig, dist=50, raw=UNREAD, blocked=True, depth=False)                          # 목표에서 멀다: 평소 돌아가기
        self.assertEqual(len(kinds(rig, 'route_detour')), 1)
        drive(rig, lambda r: r.leaf._dt_phase == 'walk', dist=50, raw=UNREAD, depth=False)
        self.assertEqual(kinds(rig, 'route_scan_start'), [])
        sview(rig, dist=10, marker=0.0, blocked=True, left=0.8, right=0.2)      # 걷는 중 새로 막혔는데 이제 근처·마커 정면
        self.assertEqual([e['reason'] for e in kinds(rig, 'route_detour_end')], ['blocked'])
        self.assertEqual(len(kinds(rig, 'route_scan_start')), 1)
        self.assertEqual(len(kinds(rig, 'route_detour')), 1)                    # 돌아가기 돌기가 아니라 훑기
        self.assertIsNone(rig.leaf._dt_phase)
        self.assertEqual(rig.leaf._sc_phase, 'turn')
        self.assertIn(('move', 'scan'), tags(rig))

    def test_a_detour_look_ending_still_blocked_with_the_scan_conditions_true_restarts_as_a_scan(self):
        rig = scan_rig()
        sview(rig, dist=50, raw=UNREAD)
        sview(rig, dist=50, raw=UNREAD, blocked=True)
        drive(rig, lambda r: r.leaf._dt_phase == 'look', dist=50, raw=UNREAD)               # 돌고 앞을 본다
        self.assertEqual(len(kinds(rig, 'route_detour')), 1)
        drive(rig, lambda r: kinds(r, 'route_detour_end'), dist=10, marker=0.0, front=True)
        self.assertEqual([e['reason'] for e in kinds(rig, 'route_detour_end')], ['still_blocked'])
        self.assertEqual(len(kinds(rig, 'route_scan_start')), 1)
        self.assertEqual(len(kinds(rig, 'route_detour')), 1)
        self.assertEqual(rig.leaf._sc_phase, 'turn')
        self.assertIn(('move', 'scan'), tags(rig))

    def test_a_detour_restart_far_from_the_objective_stays_a_detour(self):
        rig = scan_rig()
        sview(rig, dist=50)
        sview(rig, dist=50, blocked=True)
        drive(rig, lambda r: r.leaf._dt_phase == 'look', dist=50)
        drive(rig, lambda r: kinds(r, 'route_detour_end'), dist=50, marker=0.0, front=True)
        self.assertEqual(kinds(rig, 'route_scan_start'), [])
        self.assertEqual(len(kinds(rig, 'route_detour')), 2)                    # still_blocked 뒤 같은 묶음의 다음 걸음

    # ---- heading 중에는 새 세션을 열지 않는다

    @staticmethod
    def heading_rig():
        rig = scan_rig()
        sview(rig)
        rig.bb['route_bias'] = heading_of(deg=0.0, t_ms=200)
        sview(rig)                                                              # 200 ms: heading 시작
        assert rig.leaf._hd is not None
        return rig

    def test_heading_with_scan_conditions_runs_the_detour_and_opens_no_session(self):
        rig = self.heading_rig()
        sview(rig, blocked=True, left=0.8, right=0.2)
        self.assertIsNotNone(rig.leaf._hd)                                      # 그 틱에도 heading 중이었다
        self.assertEqual(kinds(rig, 'route_scan_start'), [])
        self.assertEqual(len(kinds(rig, 'route_detour')), 1)
        self.assertNotIn('route_scan_active', rig.bb)
        self.assertNotIn(('move', 'scan'), tags(rig))

    def test_an_already_active_session_continues_during_heading(self):
        rig = scan_rig()
        sview(rig)
        rig.leaf._sc = {'t0_ns': rig.ctx.now_ns, 'marker_yaw': 0.0, 'tried': [], 'last_side': None, 'steps': 0, 'tries': 0}
        rig.bb['route_bias'] = heading_of(deg=0.0, t_ms=200)
        sview(rig)
        self.assertIsNotNone(rig.leaf._hd)
        sview(rig, blocked=True, left=0.8, right=0.2)                           # 이어가는 세션: 훑기 걸음을 시작한다
        self.assertEqual(kinds(rig, 'route_scan_start'), [])
        self.assertEqual(kinds(rig, 'route_detour'), [])
        self.assertEqual(rig.leaf._sc_phase, 'turn')
        self.assertIn(('move', 'scan'), tags(rig))
        self.assertEqual(kinds(rig, 'route_scan_end'), [])

    # ---- 멀다는 읽기 기억(마커 거리 글자는 사이사이 ''·'M' 같은 무효 읽기가 낀다)

    def test_a_valid_far_read_is_remembered_for_five_seconds_even_if_the_latest_read_is_invalid(self):
        for gap_ms, starts in ((1000, False), (4900, False), (6000, True)):
            with self.subTest(gap_ms=gap_ms):
                rig = scan_rig()
                sview(rig)
                sview(rig, raw={'m': 125})                                       # 유효한 125 m 읽기 (200 ms)
                sview(rig, dt_ms=gap_ms, blocked=True, left=0.8, right=0.2, raw={'valid': False, 'm': None})
                self.assertEqual(len(kinds(rig, 'route_scan_start')), int(starts))
                self.assertEqual(len(kinds(rig, 'route_detour')), int(not starts))
        rig = scan_rig()                                                         # start·halt를 거쳐도 남는다
        sview(rig)
        sview(rig, raw={'m': 125})
        rig.halt()
        rig.leaf.start(rig.ctx)
        sview(rig, dt_ms=1000, blocked=True, left=0.8, right=0.2, raw={'valid': False})
        self.assertEqual(kinds(rig, 'route_scan_start'), [])

    def test_far_memory_is_also_noted_while_not_blocked_and_ignores_near_or_invalid_reads(self):
        rig = scan_rig()
        sview(rig)
        sview(rig, raw={'m': 20})                                                # near_m + 5 = 20: 멀지 않다
        sview(rig, raw={'m': 125, 'valid': False})
        sview(rig, raw={'m': True})
        self.assertIsNone(rig.leaf._sc_far_ns)
        sview(rig, raw={'m': 21})
        self.assertEqual(rig.leaf._sc_far_ns, rig.ctx.now_ns)

    # ---- 시작 직후 화면이 아직 안 돌았으면 settle

    def test_a_start_inside_the_look_settle_window_waits_without_sending_then_uses_the_settled_marker(self):
        rig = scan_rig()
        sview(rig)                                                               # 100 ms
        rig.other_look(5.0)                                                      # 남이 100 ms에 시점을 5도 돌렸다
        status, sent = sview(rig, dt_ms=50, marker=0.0, blocked=True, left=0.8, right=0.2)   # 150 ms: 화면은 아직 안 돌았다(마커 방위 0)
        self.assertEqual(status, R)
        self.assertEqual(sent, [])
        self.assertEqual(rig.leaf._sc_phase, 'settle')
        self.assertEqual(len(kinds(rig, 'route_scan_start')), 1)
        self.assertIs(rig.bb['route_scan_active'], True)
        self.assertEqual(rig.leaf._sc['marker_yaw'], 5.0)                        # 시작 화면 값(틀렸다)
        status, sent = sview(rig, blocked=True, left=0.8, right=0.2)             # 250 ms: 돈 화면에서 마커는 -5도
        self.assertEqual(rig.leaf._sc['marker_yaw'], 0.0)
        self.assertEqual(rig.leaf._sc_phase, 'turn')
        self.assertEqual(rig.leaf._sc_target, -45.0)
        self.assertEqual(sent, [('release', 'w'), ('release', 'shift'), ('move', None, -600)])                # -50도 중 첫 30도
        self.assertEqual(len(kinds(rig, 'route_scan_start')), 1)

    def test_settle_gives_up_after_look_wait_and_uses_the_start_frame_value(self):
        rig = scan_rig()
        sview(rig)
        rig.other_look(5.0)
        sview(rig, dt_ms=50, marker=0.0, blocked=True, left=0.8, right=0.2)
        for _ in range(6):                                                       # 마커가 안 보인다: 700 ms가 안 됐다
            _, sent = sview(rig, marker=None, blocked=True, left=0.8, right=0.2)
            self.assertEqual(sent, [])
            self.assertEqual(rig.leaf._sc_phase, 'settle')
        _, sent = sview(rig, marker=None, blocked=True, left=0.8, right=0.2)     # 150 + 700 = 850 ms
        self.assertEqual(rig.leaf._sc_phase, 'turn')
        self.assertEqual(rig.leaf._sc_target, 5.0 - 45.0)
        self.assertEqual(len(dxs(sent)), 1)

    def test_halt_during_settle_keeps_settle_and_waits_again(self):
        rig = scan_rig()
        sview(rig)
        rig.other_look(5.0)
        sview(rig, dt_ms=50, marker=0.0, blocked=True, left=0.8, right=0.2)
        rig.halt()
        self.assertEqual(rig.leaf._sc_phase, 'settle')
        rig.leaf.start(rig.ctx)
        _, sent = sview(rig, dt_ms=5000, marker=None)                            # 한참 뒤 첫 관측: 기다린 시간을 새로 센다
        self.assertEqual((rig.leaf._sc_phase, sent), ('settle', []))
        sview(rig)
        self.assertEqual(rig.leaf._sc_phase, 'turn')
        self.assertEqual(len(kinds(rig, 'route_scan_start')), 1)

    # ---- 동치와 기존 기능과의 만남

    def test_a_failing_start_condition_gives_the_same_inputs_and_events_as_a_card_without_scan(self):
        cases = {
            'no dist': dict(no_dist=True), 'stale stable dist': dict(stable_age_ms=6000), 'far stable dist': dict(dist=16),
            'no marker': dict(marker=None), 'marker too wide': dict(marker=25.0), 'no depth': dict(depth=False),
            'fresh far raw read': dict(raw={'m': 125}), 'combat and no depth': dict(combat=True, depth=False),
        }

        def record(card, kw, yaw=True):
            rig = scan_rig(card, yaw=yaw)
            out = [sview(rig, **kw)]
            for blocked in [True] * 6 + [None] * 10 + [True] * 6:
                out.append(sview(rig, blocked=blocked, left=0.8, right=0.2, **kw))
            return out, list(rig.events), set(rig.bb)

        for name, kw in cases.items():
            with self.subTest(name):
                got = record(scan_card(), kw)
                self.assertEqual(got, record(scan_card(scan=False), kw))
                self.assertNotIn('route_scan_start', [k for k, _ in got[1]])
                self.assertIn('route_detour', [k for k, _ in got[1]])
        with self.subTest('no yaw counter'):
            got = record(scan_card(), {}, yaw=False)
            self.assertEqual(got, record(scan_card(scan=False), {}, yaw=False))
            self.assertIn('route_detour', [k for k, _ in got[1]])

    def test_scan_probes_depth_and_walks_without_sprint_during_combat(self):
        rig = scan_rig()
        begin_scan(rig, combat=True)
        self.assertEqual(len(kinds(rig, 'route_scan_start')), 1)
        drive(rig, phase_is('walk'), combat=True)
        self.assertEqual(kinds(rig, 'route_scan_try'), [{'off': -45.0, 'yaw': -45.0, 'result': 'open'}])
        self.assertEqual(sig(rig.sent), [('hold', 'w')])
        for _ in range(5):
            _, sent = sview(rig, combat=True)
            self.assertEqual(sent, [('hold', 'w')])                              # 전투 중에도 달리기 없이 앞만
        rig = scan_rig()                                                         # 전투 중 막힌 look도 깊이로 본다
        begin_scan(rig, combat=True, front=True)
        drive(rig, lambda r: kinds(r, 'route_scan_try'), combat=True, front=True, left=0.8, right=0.2)
        self.assertEqual(kinds(rig, 'route_scan_try')[0]['result'], 'blocked')

    def test_a_thumb_stall_near_the_objective_starts_a_scan_and_stallwatch_stays_off_during_the_walk(self):
        rig = scan_rig(scan_card(stall=STALL))
        for _ in range(21):
            sview(rig, thumb=THUMB)                                              # 200부터 걸어 2200에 2000 ms
        self.assertEqual(kinds(rig, 'route_stall'), [])
        sview(rig, thumb=THUMB)
        self.assertEqual(kinds(rig, 'route_stall'), [{'ms': 2000, 'diff': 0.0, 'src': 'thumb'}])
        self.assertEqual(len(kinds(rig, 'route_scan_start')), 1)
        self.assertEqual(kinds(rig, 'route_detour'), [])
        self.assertIn(('move', 'scan'), tags(rig))
        drive(rig, phase_is('walk'), thumb=THUMB)
        drive(rig, phase_is('face'), thumb=THUMB)                                # 2500 ms를 그림 한 장 안 변한 채 걸었다
        self.assertEqual(len(kinds(rig, 'route_stall')), 1)                      # 걷는 동안은 세지 않는다
        self.assertEqual(kinds(rig, 'route_detour'), [])

    def test_a_watch_ending_with_a_stall_near_the_objective_leads_into_a_scan(self):
        rig = scan_rig(scan_threat_card(stall=STALL))
        sview(rig, thumb=THUMB)                                                  # 100 ms: 걷기 시작
        sview(rig, icon=(0.0, 40.0), thumb=THUMB)                                # 200 ms: 위협 멈춤
        while rig.t_ms < 8100:
            sview(rig, icon=(0.0, 40.0), thumb=THUMB)
        sview(rig, icon=(0.0, 40.0), thumb=THUMB)                                # 8200: 멈춤이 시간으로 끝나 지켜보기
        self.assertIsNotNone(rig.leaf._wt)
        drive(rig, lambda r: kinds(r, 'route_watch_end'), limit=200, icon=(0.0, 40.0), thumb=THUMB)     # 막힘 3번째(앞 둘은 옆걸음)
        self.assertEqual([e['reason'] for e in kinds(rig, 'route_watch_end')], ['stall'])
        self.assertEqual(len(kinds(rig, 'route_scan_start')), 1)                # 같은 틱에 훑기
        self.assertEqual(kinds(rig, 'route_detour'), [])
        self.assertIn(('move', 'scan'), tags(rig))
        self.assertIsNotNone(rig.leaf._sc_phase)

    def test_a_threat_hold_does_not_start_while_a_scan_step_is_pending_even_after_a_halt(self):
        rig = scan_rig(scan_threat_card())
        begin_scan(rig)
        icon = (0.0, 30.0)                                                       # 앞쪽 hold_px 안
        sview(rig, icon=icon, blocked=True, left=0.8, right=0.2)
        self.assertEqual(kinds(rig, 'route_threat_hold'), [])
        self.assertIn(rig.leaf._sc_phase, ('turn', 'look'))
        drive(rig, phase_is('walk'), icon=icon)
        self.assertEqual(kinds(rig, 'route_threat_hold'), [])
        rig.halt()
        self.assertEqual(rig.leaf._sc_phase, 'turn')
        rig.leaf.start(rig.ctx)
        sview(rig, icon=icon)
        self.assertEqual(kinds(rig, 'route_threat_hold'), [])
        self.assertIsNone(rig.leaf._th_hold)
        self.assertIsNotNone(rig.leaf._sc_phase)
        drive(rig, lambda r: r.leaf._sc_phase is None, icon=icon)                # 걸음이 끝난 뒤에는 평소대로 멈출 수 있다
        sview(rig, icon=icon)
        self.assertEqual(len(kinds(rig, 'route_threat_hold')), 1)

    def test_event_kinds_and_fields_are_documented(self):
        for kind, keys in (('route_scan_start', {'dist', 'marker', 'side'}), ('route_scan_try', {'off', 'yaw', 'result'}),
                           ('route_scan_walk', {'off', 'ms', 'reason'}),
                           ('route_scan_end', {'reason', 'ms', 'steps', 'tries'})):
            self.assertIn(kind, EVENT_KINDS)
            self.assertEqual({k.strip() for k in EVENT_DATA[kind].split(',')}, keys)


if __name__ == '__main__':
    unittest.main()
