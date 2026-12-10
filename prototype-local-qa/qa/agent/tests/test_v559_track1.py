"""Unit tests for v5.59–v5.62 Track 1 combat reactivity & continuous depth steering."""
from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from agent.contracts import Belief, Blackboard, Observation, Status
from agent.perception.enemy_marker import make_signals as make_enemy_signals
from agent.runtime.mission_combat import (
    _at_cover,
    _chevron_target,
    _config,
    _record_cyan_world_yaw,
)
from agent.runtime.mission_hitturn import hit_turn_ready, radar_turn_ready, turn_to_radar
from agent.runtime.mission_relocate import CombatRelocate
from agent.runtime.route_leaves import FollowMinimapRoute, blend_depth_steering, torso_open_from_grid
from agent.tests.test_mission_combat import FakeCard
from agent.tests.test_mission_relocate import LCard


class _FakeActuator:
    def __init__(self) -> None:
        self.sent: list = []
        self.last_look_ns = None
        self.look_dx_total = 0

    def send(self, intent) -> bool:
        self.sent.append(intent)
        if getattr(intent, 'kind', None) == 'move' and self.look_dx_total is not None:
            self.look_dx_total += int(getattr(intent, 'dx', 0) or 0)
        return True


FakeActuator = _FakeActuator


def _ctx(card, bb, act, now_ns: int, *, subgoal: bool = True):
    svcs = {'card': card}
    if subgoal:
        svcs['subgoal_monitor'] = object()
    if getattr(bb.get('belief'), 'state_class', None) != 'gameplay':
        bb.set('belief', Belief('play', 'gameplay', 0, 1, 1.0))
    if bb.get('frame_age_ms') is None:
        bb.set('frame_age_ms', 0)
    snap = bb.snapshot()
    return SimpleNamespace(
        card=card,
        services=svcs,
        bb=bb,
        snap=snap,
        actuator=act,
        now_ns=now_ns,
        events=[],
        emit=lambda src, kind, data: None,
    )


def _obs(fid: int, t_ns: int, **signals) -> Observation:
    return Observation(frame_id=fid, t_ns=t_ns, state='play', confidence=1.0, signals=dict(signals))


def _radar_card():
    return FakeCard(
        hit_turn={'min_deg': 60, 'streak': 2, 'gap_ms': 2000, 'hold_ms': 1200, 'gain': 0.5, 'behind_gain': 1.0, 'target_ms': 1000},
        reflex={'radar_turn': True, 'radar_min_deg': 45, 'radar_max_dist': 40, 'radar_gap_ms': 2200, 'radar_gain': 0.85, 'radar_target_ms': 1100},
    )


class CloseRadarInterruptTest(unittest.TestCase):
    def test_close_alert_overrides_relocate_and_cyan_chevron_in_subgoal(self):
        card = _radar_card()
        bb = Blackboard()
        act = FakeActuator()
        t = 5_000_000_000
        bb.set('obs', _obs(
            1, t, combat=True, hp=180, enemy_seen=False, enemy_chevron=True,
            reticle_state='cyan', threat_alert_bearing_deg=-95.0, threat_alert_dist=18.0,
        ))
        bb.set('combat_relocate', {'running': True})
        bb.set('combat_target_ns', t - 50_000_000)

        self.assertFalse(radar_turn_ready(_ctx(card, bb, act, t, subgoal=False)))
        self.assertTrue(radar_turn_ready(_ctx(card, bb, act, t, subgoal=True)))

        # Still yields when actively hitting/firing, locked red, or seeing skull.
        bb.set('combat_fire_ns', t - 300_000_000)
        self.assertFalse(radar_turn_ready(_ctx(card, bb, act, t, subgoal=True)))
        bb.set('combat_fire_ns', t - 2_000_000_000)
        bb.set('obs', _obs(
            2, t, combat=True, hp=180, enemy_seen=False, enemy_chevron=True,
            reticle_state='red', threat_alert_bearing_deg=-95.0, threat_alert_dist=12.0,
        ))
        self.assertFalse(radar_turn_ready(_ctx(card, bb, act, t, subgoal=True)))
        bb.set('obs', _obs(
            3, t, combat=True, hp=180, enemy_seen=True, enemy_chevron=False,
            reticle_state='unknown', threat_alert_bearing_deg=-95.0, threat_alert_dist=12.0,
        ))
        self.assertFalse(radar_turn_ready(_ctx(card, bb, act, t, subgoal=True)))

        # Never preempts retreat or breakaway.
        bb.set('obs', _obs(
            4, t, combat=True, hp=180, enemy_seen=False, enemy_chevron=False,
            reticle_state='unknown', threat_alert_bearing_deg=-95.0, threat_alert_dist=12.0,
        ))
        bb.set('combat_retreat', {'running': True})
        self.assertFalse(radar_turn_ready(_ctx(card, bb, act, t, subgoal=True)))
        bb.set('combat_retreat', {'running': False})

        # Point-blank gap (900 ms) & flip window (2200 ms), aim-only (zero fire).
        self.assertIs(turn_to_radar(_ctx(card, bb, act, t, subgoal=True)), Status.SUCCESS)
        self.assertFalse(any(i.key == 'mouse_left' for i in act.sent))
        act.last_look_ns = t
        t2 = t + 700_000_000
        bb.set('obs', _obs(5, t2, combat=True, hp=180, threat_alert_bearing_deg=110.0, threat_alert_dist=12.0))
        self.assertFalse(radar_turn_ready(_ctx(card, bb, act, t2, subgoal=True)))
        t3 = t + 1_100_000_000
        bb.set('obs', _obs(6, t3, combat=True, hp=180, threat_alert_bearing_deg=110.0, threat_alert_dist=12.0))
        self.assertFalse(radar_turn_ready(_ctx(card, bb, act, t3, subgoal=True)))  # flip window active without fresh hit
        bb.set('hit_ns', t + 400_000_000)
        self.assertTrue(radar_turn_ready(_ctx(card, bb, act, t3, subgoal=True)))   # fresh hit bypasses flip guard

    def test_flank_hit_overrides_unshootable_target_window_in_subgoal(self):
        card = _radar_card()
        bb = Blackboard()
        act = FakeActuator()
        t = 6_000_000_000
        bb.set('obs', _obs(10, t, combat=True, hp=150, enemy_seen=False, enemy_chevron=True, reticle_state='unknown'))
        bb.set('combat_target_ns', t - 100_000_000)
        bb.set('hit_ns', t - 200_000_000)
        bb.set('hit_dir_streak', {'n': 2, 'sign': 1, 'deg': 75.0, 'behind_n': 0, 'frame_id': 10,
                                  'recent_ns': [t - 80_000_000, t]})
        self.assertFalse(hit_turn_ready(_ctx(card, bb, act, t, subgoal=False)))
        self.assertTrue(hit_turn_ready(_ctx(card, bb, act, t, subgoal=True)))
        bb.set('combat_fire_ns', t - 300_000_000)
        self.assertFalse(hit_turn_ready(_ctx(card, bb, act, t, subgoal=True)))


class RelocateLookServoTest(unittest.TestCase):
    def _make_card(self):
        c = LCard()
        c._mission['retreat'] = {
            'run_ms': 3500, 'settle_ms': 1000, 'max_retreats': 3, 'hold_max_ms': 45000,
            'relocate': {'stall_ms': 1500, 'strafe_ms': 1200, 'advance_ms': 1200},
        }
        return c

    def test_strafe_tracks_exposed_chevron_and_respects_interval(self):
        card = self._make_card()
        bb = Blackboard()
        act = FakeActuator()
        t0 = 10_000_000_000
        bb.set('combat_since_ns', t0 - 5_000_000_000)
        bb.set('obs', _obs(1, t0, combat=True, hp=186, enemy_chevron=True, enemy_chevron_yaw=-23.11, reticle_state='unknown'))
        leaf = CombatRelocate()
        leaf.start(_ctx(card, bb, act, t0, subgoal=True))
        act.sent.clear()
        self.assertIs(leaf.tick(_ctx(card, bb, act, t0, subgoal=True)), Status.RUNNING)
        moves = [i for i in act.sent if i.kind == 'move']
        self.assertEqual(len(moves), 1)
        self.assertLess(moves[0].dx, 0)
        self.assertFalse(any(i.key == 'mouse_left' for i in act.sent))

        # Throttled within 260 ms interval.
        act.sent.clear()
        t1 = t0 + 150_000_000
        bb.set('obs', _obs(2, t1, combat=True, hp=186, enemy_chevron=True, enemy_chevron_yaw=-15.0, reticle_state='unknown'))
        leaf.tick(_ctx(card, bb, act, t1, subgoal=True))
        self.assertEqual([i for i in act.sent if i.kind == 'move'], [])

        # Fires again after >= 260 ms with settled frame.
        act.last_look_ns = t0
        t2 = t0 + 270_000_000
        bb.set('obs', _obs(3, t2, combat=True, hp=186, enemy_chevron=True, enemy_chevron_yaw=-15.0, reticle_state='unknown'))
        leaf.tick(_ctx(card, bb, act, t2, subgoal=True))
        self.assertEqual(len([i for i in act.sent if i.kind == 'move']), 1)

    def test_strafe_pivots_to_alt_chevron_when_primary_cyan_and_legacy_silent(self):
        card = self._make_card()
        bb = Blackboard()
        act = FakeActuator()
        t0 = 10_000_000_000
        bb.set('combat_since_ns', t0 - 5_000_000_000)
        bb.set('obs', _obs(
            1, t0, combat=True, hp=146, enemy_chevron=True, enemy_chevron_yaw=-3.0,
            enemy_chevron_alts=((20.2, -1.5), (-28.0, -0.5)), reticle_state='cyan',
        ))
        leaf_legacy = CombatRelocate()
        leaf_legacy.start(_ctx(card, bb, act, t0, subgoal=False))
        act.sent.clear()
        leaf_legacy.tick(_ctx(card, bb, act, t0, subgoal=False))
        self.assertEqual([i for i in act.sent if i.kind == 'move'], [])

        leaf_sg = CombatRelocate()
        leaf_sg.start(_ctx(card, bb, act, t0, subgoal=True))
        act.sent.clear()
        leaf_sg.tick(_ctx(card, bb, act, t0, subgoal=True))
        moves = [i for i in act.sent if i.kind == 'move']
        self.assertEqual(len(moves), 1)
        self.assertGreater(moves[0].dx, 0)

    def test_advance_ignores_rear_radar_alert(self):
        card = self._make_card()
        bb = Blackboard()
        act = FakeActuator()
        t0 = 10_000_000_000
        bb.set('combat_since_ns', t0 - 5_000_000_000)
        bb.set('combat_relocate', {'episode': t0 - 5_000_000_000, 'n': 1, 'strafes': 1, 'running': False, 'last_end_ns': None})
        bb.set('obs', _obs(1, t0, combat=True, hp=180, threat_alert_bearing_deg=140.0, threat_alert_dist=20.0, reticle_state='unknown'))
        leaf = CombatRelocate()
        leaf.start(_ctx(card, bb, act, t0, subgoal=True))
        act.sent.clear()
        leaf.tick(_ctx(card, bb, act, t0, subgoal=True))
        self.assertEqual([i for i in act.sent if i.kind == 'move'], [])


class MultiChevronAcquisitionTest(unittest.TestCase):
    def test_enemy_marker_alt_chevron_opt_in_and_dedup(self):
        spec = {
            'ranges': [[[0, 150, 150], [10, 255, 255]]],
            'w_px': [20, 30], 'h_px': [20, 30], 'hfov_deg': 80.0, 'ref_width': 1280,
            'lone_chevron': {
                'w_px': [5, 10], 'h_px': [3, 6], 'fill': [0.3, 1.0], 'aspect': [1.3, 2.6],
                'region': [0.05, 0.1, 0.95, 0.8], 'ring_px': 4, 'ring_max': 0.25,
                'loose_ranges': [[[0, 80, 100], [12, 255, 255]]], 'aim_dy_px': 10,
            },
        }
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        for cx in (620, 910, 926, 240):
            img[320:324, cx:cx + 8] = (255, 10, 10)
        default_out = make_enemy_signals(spec)(img)
        self.assertNotIn('enemy_chevron_alts', default_out)
        alt_out = make_enemy_signals(spec, include_alt_chevron=True)(img)
        alts = alt_out['enemy_chevron_alts']
        self.assertEqual(len(alts), 2)
        self.assertGreater(alts[0][0], 15.0)
        self.assertLess(alts[1][0], -20.0)

    def test_alt_chevron_switches_away_from_cyan_world_yaw_without_pingpong(self):
        card = FakeCard()
        bb = Blackboard()
        act = FakeActuator()
        act.look_dx_total = 0
        t0 = 12_000_000_000
        bb.set('combat_since_ns', t0 - 3_000_000_000)
        bb.set('combat_cyan_end_ns', t0 - 200_000_000)
        _record_cyan_world_yaw(_ctx(card, bb, act, t0 - 200_000_000, subgoal=True))
        sigs = dict(
            combat=True, hp=150, enemy_seen=False, enemy_chevron=True,
            enemy_chevron_yaw=-2.0, enemy_chevron_pitch=0.0,
            enemy_chevron_alts=((22.0, -1.0), (-28.0, -1.0)),
            reticle_state='cyan',
        )
        bb.set('obs', _obs(1, t0, **sigs))
        self.assertIsNone(_chevron_target(_ctx(card, bb, act, t0, subgoal=True)))  # streak 1/2
        bb.set('obs', _obs(2, t0 + 33_000_000, **sigs))
        tgt = _chevron_target(_ctx(card, bb, act, t0 + 33_000_000, subgoal=True))
        self.assertEqual(tgt, (22.0, -1.0))
        cfg = _config(_ctx(card, bb, act, t0 + 33_000_000, subgoal=True))
        self.assertFalse(_at_cover(_ctx(card, bb, act, t0 + 33_000_000, subgoal=True), cfg, tgt, running=False))
        # Also recording +22 deg as cyan moves selection cleanly to -28 deg (no ping-pong back to 0 deg).
        upd = card.control('look')['units_per_degree']
        act.look_dx_total = int(round(22.0 * upd))
        _record_cyan_world_yaw(_ctx(card, bb, act, t0 + 50_000_000, subgoal=True))
        act.look_dx_total = 0
        bb.set('obs', _obs(3, t0 + 66_000_000, **sigs))
        self.assertIsNone(_chevron_target(_ctx(card, bb, act, t0 + 66_000_000, subgoal=True)))  # streak 1/2 on new alt
        bb.set('obs', _obs(4, t0 + 99_000_000, **sigs))
        self.assertEqual(_chevron_target(_ctx(card, bb, act, t0 + 99_000_000, subgoal=True)), (-28.0, -1.0))
        # Blocked lane stays suppressed by _at_cover.
        self.assertTrue(_at_cover(_ctx(card, bb, act, t0 + 99_000_000, subgoal=True), cfg, (-2.0, 0.0), running=False))


class ContinuousDepthSteeringTest(unittest.TestCase):
    def test_blend_depth_steering_profiles(self):
        self.assertIsNone(blend_depth_steering(0.0, [0.85] * 16))
        self.assertIsNone(blend_depth_steering(0.0, [0.20] * 16))
        self.assertIsNone(blend_depth_steering(55.0, [0.15] * 8 + [0.95] * 8))
        # Left container wall, open right street (T1_7443 profile).
        right = blend_depth_steering(0.0, [0.15] * 8 + [0.95] * 8, hfov_deg=80.0)
        self.assertIsNotNone(right)
        self.assertGreaterEqual(right, 7.5)
        self.assertLessEqual(right, 34.0)
        # torso_open_from_grid ignores sky/floor rows and converts inverse depth to openness.
        grid = [[0.0] * 8 for _ in range(9)]
        for r in (3, 4, 5):
            grid[r][3] = 0.9
            grid[r][4] = 1.4
        torso = torso_open_from_grid(grid)
        self.assertEqual([round(x, 2) for x in torso], [1.0, 1.0, 1.0, 0.1, 0.0, 1.0, 1.0, 1.0])
        self.assertIsNone(torso_open_from_grid([[0.1] * 4] * 9))
        # Symmetric center palm trunk (T1_8286 profile): hysteresis keeps consistent side.
        sym = [0.92, 0.92, 0.92, 0.90, 0.80, 0.45, 0.15, 0.12, 0.12, 0.15, 0.45, 0.80, 0.90, 0.92, 0.92, 0.92]
        self.assertGreater(blend_depth_steering(0.0, sym, prev_sign=1), 0.0)
        self.assertLess(blend_depth_steering(0.0, sym, prev_sign=-1), 0.0)

    def test_follow_route_applies_depth_steer_only_in_subgoal(self):
        class RCard:
            def minimap_route(self):
                return {'turn_deadzone_deg': 4.0}
            def state_class(self, s):
                return 'gameplay' if s in ('play', 'gameplay') else s
            def control(self, name):
                if name == 'forward':
                    return {'key': 'w'}
                if name == 'sprint':
                    return {'key': 'shift'}
                if name == 'look':
                    return {'units_per_degree': 10.0}
                return None
            def camera(self):
                return {'hfov_deg': 80.0}

        t0 = 2_000_000_000
        strips = [0.15] * 8 + [0.95] * 8
        for use_sg, expect_turn in ((False, False), (True, True)):
            bb = Blackboard()
            act = FakeActuator()
            act.look_dx_total = 0
            bb.set('obs', _obs(1, t0, combat=False, route_visible=True, route_bearing=0.0))
            bb.set('view', {'t_ns': t0, 'strips': strips, 'hfov_deg': 80.0})
            leaf = FollowMinimapRoute(ms=5000)
            leaf.start(_ctx(RCard(), bb, act, t0, subgoal=use_sg))
            leaf.tick(_ctx(RCard(), bb, act, t0, subgoal=use_sg))
            moves = [i for i in act.sent if i.kind == 'move']
            if expect_turn:
                self.assertEqual(len(moves), 1)
                self.assertGreater(moves[0].dx, 0)
            else:
                self.assertEqual(moves, [])


class ReviewRegressionTest(unittest.TestCase):
    def test_p1_at_cover_keeps_fine_aligned_live_cyan_block_on_distinct_lane(self):
        card = FakeCard()
        bb = Blackboard()
        act = FakeActuator()
        upd = card.control('look')['units_per_degree']
        t0 = 15_000_000_000
        bb.set('combat_since_ns', t0 - 2_000_000_000)
        bb.set('combat_cyan_end_ns', t0 - 200_000_000)
        act.look_dx_total = 0
        _record_cyan_world_yaw(_ctx(card, bb, act, t0 - 200_000_000, subgoal=True))
        act.look_dx_total = int(round(22.0 * upd))
        bb.set('obs', _obs(1, t0, combat=True, hp=180, reticle_state='cyan'))
        ctx = _ctx(card, bb, act, t0, subgoal=True)
        cfg = _config(ctx)
        self.assertTrue(_at_cover(ctx, cfg, (0.0, 0.0), running=False))
        self.assertFalse(_at_cover(ctx, cfg, (12.0, 0.0), running=False))

    def test_p1_alt_chevron_track_ttl_same_frame_swap_and_no_cyan_fallback(self):
        card = FakeCard()
        bb = Blackboard()
        act = FakeActuator()
        t0 = 16_000_000_000
        bb.set('combat_since_ns', t0 - 2_000_000_000)
        _record_cyan_world_yaw(_ctx(card, bb, act, t0 - 100_000_000, subgoal=True))
        s1 = dict(combat=True, hp=150, enemy_seen=False, enemy_chevron=True,
                  enemy_chevron_yaw=0.0, enemy_chevron_pitch=0.0,
                  enemy_chevron_alts=((22.0, 0.0),), reticle_state='cyan')
        bb.set('chevron_track', {'frame_id': 2, 'n': 5, 'x': 0.5, 'y': 0.5})
        bb.set('obs', _obs(1, t0, **s1))
        self.assertIsNone(_chevron_target(_ctx(card, bb, act, t0, subgoal=True)))
        # Expired after 700 ms -> restarts at streak 1, does NOT fall through to recorded cyan primary (0.0).
        bb.set('obs', _obs(2, t0 + 700_000_000, **s1))
        self.assertIsNone(_chevron_target(_ctx(card, bb, act, t0 + 700_000_000, subgoal=True)))
        # Reach streak 2 on frame 3, then swap candidate on same frame_id=3 -> must NOT inherit n=2.
        bb.set('obs', _obs(3, t0 + 740_000_000, **s1))
        self.assertEqual(_chevron_target(_ctx(card, bb, act, t0 + 740_000_000, subgoal=True)), (22.0, 0.0))
        s_swap = dict(s1, enemy_chevron_alts=((-28.0, 0.0),))
        bb.set('obs', _obs(3, t0 + 745_000_000, **s_swap))
        self.assertIsNone(_chevron_target(_ctx(card, bb, act, t0 + 745_000_000, subgoal=True)))

    def test_p1_relocate_servo_skull_no_alt_pingpong_and_visual_aim_settle(self):
        c = LCard()
        c._mission['retreat'] = {
            'run_ms': 3500, 'settle_ms': 1000, 'max_retreats': 3, 'hold_max_ms': 45000,
            'relocate': {'stall_ms': 1500, 'strafe_ms': 1500, 'advance_ms': 1500},
        }
        t0 = 20_000_000_000
        # 1) Skull target is tracked while strafing.
        bb = Blackboard()
        act = FakeActuator()
        bb.set('combat_since_ns', t0 - 4_000_000_000)
        bb.set('obs', _obs(1, t0, combat=True, hp=180, enemy_seen=True, enemy_yaw=-25.0, reticle_state='unknown'))
        leaf = CombatRelocate()
        leaf.start(_ctx(c, bb, act, t0, subgoal=True))
        act.sent.clear()
        leaf.tick(_ctx(c, bb, act, t0, subgoal=True))
        moves = [i for i in act.sent if i.kind == 'move']
        self.assertEqual(len(moves), 1)
        self.assertLess(moves[0].dx, 0)

        # 2) Alt chevron pivot remembers original cyan world yaw (0 deg) and refuses A<->B ping-pong at t0+270ms.
        bb2 = Blackboard()
        act2 = FakeActuator()
        bb2.set('combat_since_ns', t0 - 4_000_000_000)
        bb2.set('combat_fire_ns', t0 - 1_000_000_000)  # stay in strafe (skip distant chevron_push promotion)
        bb2.set('obs', _obs(1, t0, combat=True, hp=180, enemy_chevron=True, enemy_chevron_yaw=0.0,
                            enemy_chevron_alts=((20.0, 0.0),), reticle_state='cyan'))
        leaf2 = CombatRelocate()
        leaf2.start(_ctx(c, bb2, act2, t0, subgoal=True))
        self.assertEqual(leaf2._kind, 'strafe')
        act2.sent.clear()
        leaf2.tick(_ctx(c, bb2, act2, t0, subgoal=True))
        self.assertEqual(len([i for i in act2.sent if i.kind == 'move']), 1)
        act2.last_look_ns = t0
        act2.sent.clear()
        t1 = t0 + 270_000_000
        bb2.set('obs', _obs(2, t1, combat=True, hp=180, enemy_chevron=True, enemy_chevron_yaw=7.0,
                            enemy_chevron_alts=((-13.0, 0.0),), reticle_state='cyan'))
        leaf2.tick(_ctx(c, bb2, act2, t1, subgoal=True))
        # Must NOT whip negative back to original cyan lane A (0 deg); may finish converging positive toward B (+7 deg).
        moves2 = [i for i in act2.sent if i.kind == 'move']
        self.assertTrue(all(m.dx > 0 for m in moves2))

        # 3) Unsettled / duplicate visual_aim frame is ignored after look.
        bb3 = Blackboard()
        act3 = FakeActuator()
        bb3.set('combat_since_ns', t0 - 4_000_000_000)
        bb3.set('visual_aim', {'t_ns': t0, 'frame_id': 77, 'prob': 0.85, 'yaw_deg': 40.0})
        bb3.set('obs', _obs(1, t0, combat=True, hp=180, reticle_state='unknown'))
        leaf3 = CombatRelocate()
        leaf3.start(_ctx(c, bb3, act3, t0, subgoal=True))
        act3.sent.clear()
        leaf3.tick(_ctx(c, bb3, act3, t0, subgoal=True))
        self.assertEqual(len([i for i in act3.sent if i.kind == 'move']), 1)
        act3.last_look_ns = t0
        act3.sent.clear()
        bb3.set('obs', _obs(2, t1, combat=True, hp=180, reticle_state='unknown'))
        leaf3.tick(_ctx(c, bb3, act3, t1, subgoal=True))
        self.assertEqual([i for i in act3.sent if i.kind == 'move'], [])

        # 4) Back wedge-escape suppresses look servo, and wall_escape suppresses close radar interrupt.
        leaf._kind = 'back'
        leaf._servo_look_ns = None
        act.sent.clear()
        bb.set('obs', _obs(9, t1, combat=True, hp=180, enemy_seen=True, enemy_yaw=-25.0, reticle_state='unknown'))
        leaf._tick_look_servo(_ctx(c, bb, act, t1, subgoal=True))
        self.assertEqual([i for i in act.sent if i.kind == 'move'], [])

        rcard = _radar_card()
        bbr = Blackboard()
        bbr.set('combat_relocate', {'running': True, 'wall_escape': True})
        bbr.set('obs', _obs(1, t0, combat=True, hp=180, threat_alert_bearing_deg=-90.0, threat_alert_dist=12.0))
        self.assertFalse(radar_turn_ready(_ctx(rcard, bbr, FakeActuator(), t0, subgoal=True)))

    def test_p1_depth_steer_uses_depth_yaw_deg_origin(self):
        class RCard:
            def minimap_route(self):
                return {'turn_deadzone_deg': 4.0}
            def state_class(self, s):
                return 'gameplay' if s in ('play', 'gameplay') else s
            def control(self, name):
                return {'forward': {'key': 'w'}, 'sprint': {'key': 'shift'}, 'look': {'units_per_degree': 10.0}}.get(name)
            def camera(self):
                return {'hfov_deg': 80.0}

        t0 = 25_000_000_000
        strips = [0.15] * 8 + [0.95] * 8
        bb = Blackboard()
        act = FakeActuator()
        # World route is 0 deg; depth captured at +5 deg (so base_in_view=-5 deg), current yaw already +18 deg (base=-18 deg).
        act.look_dx_total = 180
        bb.set('depth_yaw_deg', 5.0)
        bb.set('obs', _obs(1, t0, combat=False, route_visible=True, route_bearing=-18.0))
        bb.set('view', {'t_ns': t0, 'strips': strips, 'hfov_deg': 80.0})
        leaf = FollowMinimapRoute(ms=5000)
        leaf.start(_ctx(RCard(), bb, act, t0, subgoal=True))
        leaf.tick(_ctx(RCard(), bb, act, t0, subgoal=True))
        expected_in_view = blend_depth_steering(-5.0, strips, 80.0)
        self.assertIsNotNone(expected_in_view)
        self.assertAlmostEqual(leaf._ds_world_yaw, 5.0 + expected_in_view, places=4)

        # P2-3 fallback without look_dx_total: subtracting delta_turn never exceeds DEPTH_STEER_MAX_OFFSET_DEG.
        bb_fb = Blackboard()
        act_fb = FakeActuator()
        act_fb.look_dx_total = None
        bb_fb.set('obs', _obs(1, t0, combat=False, route_visible=True, route_bearing=-40.0))
        bb_fb.set('view', {'t_ns': t0, 'strips': [0.10] * 6 + [0.95] * 10, 'hfov_deg': 80.0})
        leaf_fb = FollowMinimapRoute(ms=5000)
        leaf_fb.start(_ctx(RCard(), bb_fb, act_fb, t0, subgoal=True))
        leaf_fb.tick(_ctx(RCard(), bb_fb, act_fb, t0, subgoal=True))
        self.assertLessEqual(abs(leaf_fb._ds_off_deg), 34.0)


    def test_v560_overhead_bump_loop_hands_back_on_far_unfolded_route(self):
        from agent.runtime.subgoal_leaves import SubgoalMonitor, SubgoalPlan, ROUTE_RETURN_STREAK
        mon = SubgoalMonitor(FakeCard())
        events = []
        mon._emit = lambda src, kind, data: events.append((src, kind, dict(data)))
        t0 = 30_000_000_000
        mon.plan = SubgoalPlan(
            subgoal_id=4, goal_kind='walk_through_exit', target_world_yaw=80.0,
            created_ns=t0 - 1_000_000_000, commit_until_ns=t0 + 10_000_000_000,
            climb_taps=0, crouch=False, source='affordance', reason='bump_loop:exit',
            start_dist_m=10, start_marker_y=0.3, overhead_mode=True,
        )
        mon._plan_root_trap = 'bump_loop'
        mon._unfolded_route_streak = ROUTE_RETURN_STREAK
        # Still close (15 m) -> keep overhead subgoal active.
        mon._check_active_plan({}, t0, 80.0, {'route_visible': True, 'route_reach_px': 80.0}, None, 15, 0.4)
        self.assertIsNotNone(mon.plan)
        # Escaped outdoors (80 m) with short stub (30 px) -> keep active.
        mon._check_active_plan({}, t0, 80.0, {'route_visible': True, 'route_reach_px': 30.0}, None, 80, 0.4)
        self.assertIsNotNone(mon.plan)
        # Escaped outdoors (80 m) with long unfolded route (80 px >= 55 px) -> hand back as route_restored.
        mon._check_active_plan({}, t0, 80.0, {'route_visible': True, 'route_reach_px': 80.0}, None, 80, 0.4)
        self.assertIsNone(mon.plan)
        self.assertEqual(mon._plan_root_trap, '')
        self.assertTrue(any(k == 'subgoal_end' and d.get('result') == 'route_restored' for _, k, d in events))


if __name__ == '__main__':
    unittest.main()
