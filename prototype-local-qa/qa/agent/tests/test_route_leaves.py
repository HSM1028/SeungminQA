"""follow_minimap_route 잎과 RouteSteer 시험. ctx는 SimpleNamespace, 입력은 가짜 Actuator로 받는다."""
import random
import unittest
from types import SimpleNamespace

from agent.bt import default_registry, load_tree, validate_tree
from agent.contracts import MAX_MOVE, Observation, Status
from agent.runtime.leaves import look_units
from agent.runtime.route_leaves import (MATCH_DEG, MAX_SHIFT_DEG, RESYNC_MS, SWITCH_N, FollowMinimapRoute, RouteSteer, _diff,
                                        register_route_leaves)
from agent.tests.simgame import sim_card
from agent.world.gamecard import GameCard

S, F, R = Status.SUCCESS, Status.FAILURE, Status.RUNNING
MS = 1_000_000
BASE = (-22.0, 21.0, 159.0)                  # 지하에서 세 갈래로 보이는 경로(도, 0 정면, + 오른쪽)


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
        self.ctx = SimpleNamespace(now_ns=0, snap=self.snap, services=services, actuator=self,
                                   emit=lambda src, kind, data: None)
        self.leaf.start(self.ctx)

    def send(self, intent) -> bool:
        self.sent.append(intent)
        return intent.kind not in self.refuse

    def observe(self, bearing=None, state='gameplay', visible=True, dt_ms=100, branches=None) -> None:
        self.frame += 1
        self.t_ms += dt_ms
        signals = {'route_visible': visible}
        if bearing is not None:
            signals['route_bearing'] = bearing
        if branches is not None:
            signals['route_branches'] = branches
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


if __name__ == '__main__':
    unittest.main()
