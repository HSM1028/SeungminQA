"""Unit tests for v6 3-pillar layer: LocalCostmap2D, MultiThreatTracker, and ChannelController."""
from __future__ import annotations

import unittest
from types import SimpleNamespace

from agent.contracts import Belief, Blackboard, Observation, Status
from agent.control.channel_controller import ChannelController, MoveChannel
from agent.runtime.mission_combat import _chevron_target, _record_cyan_world_yaw
from agent.runtime.mission_hitturn import radar_turn_ready
from agent.runtime.mission_relocate import CombatRelocate
from agent.runtime.route_leaves import FollowMinimapRoute
from agent.tests.test_mission_combat import FakeCard
from agent.tests.test_mission_relocate import LCard
from agent.world.local_costmap import LocalCostmap2D
from agent.world.threat_tracker import MultiThreatTracker


class _Act:
    def __init__(self, dx: int = 0) -> None:
        self.sent: list = []
        self.look_dx_total: int = dx
        self.last_look_ns = None

    def send(self, intent) -> bool:
        self.sent.append(intent)
        if intent.kind == 'move':
            self.look_dx_total += int(intent.dx or 0)
        return True


def _obs(fid: int, t_ns: int, state: str = 'play', **signals) -> Observation:
    return Observation(frame_id=fid, t_ns=t_ns, state=state, confidence=1.0, signals=dict(signals))


def _ctx(card, bb, act, now_ns: int, *, state_class: str = 'gameplay', **extra_svcs):
    svcs = {'card': card, 'subgoal_monitor': object(), **extra_svcs}
    bb.set('belief', Belief('play' if state_class == 'gameplay' else 'menu', state_class, 0, 1, 1.0))
    bb.set('frame_age_ms', 0)
    return SimpleNamespace(
        card=card, services=svcs, bb=bb, snap=bb.snapshot(), actuator=act,
        now_ns=now_ns, emit=lambda src, kind, data: None,
    )


class LocalCostmap2DTest(unittest.TestCase):
    def test_plans_right_around_left_wall_and_rolls_on_motion(self):
        cm = LocalCostmap2D()
        t0 = 1_000_000_000
        # Left 9 columns very close (g=1.2 -> ~1.67 m), right 7 columns open (g=0.1).
        row = [1.2] * 9 + [0.1] * 7
        grid = [list(row) for _ in range(9)]
        snap = {'view': {'t_ns': t0, 'grid': grid, 'hfov_deg': 80.0}, 'depth_yaw_deg': 0.0, 'obs': _obs(1, t0)}
        cm.update(snap, t0, 0.0, in_gameplay=True)
        plan = cm.plan_steering(0.0, 0.0)
        self.assertIsNotNone(plan)
        self.assertGreater(plan.steer_bearing_deg, 10.0)
        self.assertIn(plan.source, ('astar_dwa', 'dwa'))
        # Open view clears smoothly to source='clear'.
        cm2 = LocalCostmap2D()
        open_grid = [[0.1] * 16 for _ in range(9)]
        cm2.update({'view': {'t_ns': t0, 'grid': open_grid, 'hfov_deg': 80.0}, 'depth_yaw_deg': 0.0}, t0, 0.0)
        plan_open = cm2.plan_steering(0.0, 0.0)
        self.assertEqual(plan_open.source, 'clear')
        self.assertEqual(plan_open.strafe_bias, 0.0)
        # Verify ego-frame motion roll shifts occupied cells backward along +z travel.
        import numpy as np
        ys_before, xs_before = np.where(cm._log >= 0.70)
        mean_z_before = float(np.mean(ys_before))
        cm.update({'obs': _obs(2, t0 + 400_000_000, self_motion=0.05)}, t0 + 400_000_000, 0.0, move_fwd=1.0, in_gameplay=True)
        ys_after, _ = np.where(cm._log >= 0.50)
        self.assertGreater(len(ys_after), 0)
        self.assertLess(float(np.mean(ys_after)), mean_z_before)
        # Non-gameplay resets grid cleanly and disables plan_steering until next depth grid.
        occ_before = cm.stats()['occ_cells']
        self.assertGreater(occ_before, 0)
        cm.update(snap, t0 + 500_000_000, 0.0, in_gameplay=False)
        self.assertEqual(cm.stats()['occ_cells'], 0)
        self.assertIsNone(cm.plan_steering(0.0, 0.0))

    def test_thin_single_column_obstacle_survives_adjacent_open_rays(self):
        cm = LocalCostmap2D()
        t0 = 1_500_000_000
        row = [0.1] * 8 + [1.4] + [0.1] * 7
        cm.update({'view': {'t_ns': t0, 'grid': [row] * 9, 'hfov_deg': 80.0}, 'depth_yaw_deg': 0.0}, t0, 0.0)
        self.assertGreater(cm.stats()['occ_cells'], 0)

    def test_combat_move_vec_avoids_blocked_side(self):
        cm = LocalCostmap2D()
        t0 = 2_000_000_000
        # Obstacle immediately on the right.
        row = [0.1] * 8 + [1.6] * 8
        grid = [list(row) for _ in range(9)]
        cm.update({'view': {'t_ns': t0, 'grid': grid, 'hfov_deg': 80.0}, 'depth_yaw_deg': 0.0}, t0, 0.0)
        fwd, side = cm.best_combat_move_vec(0.0, 0.0, preferred_strafe_sign=1, want_advance=True)
        self.assertGreater(fwd, 0.0)
        self.assertLessEqual(side, 0.0)
        # Locked forward axis only returns achievable vectors with fwd=1.0 and avoids blocked right.
        lf_fwd, lf_side = cm.best_combat_move_vec(0.0, 0.0, preferred_strafe_sign=1, want_advance=True, lock_fwd=1.0)
        self.assertEqual(lf_fwd, 1.0)
        self.assertLessEqual(lf_side, 0.0)
        # Locked strafe axis respects allow_back=False even at point-blank distance.
        ls_fwd, ls_side = cm.best_combat_move_vec(0.0, 0.0, preferred_strafe_sign=1, target_dist_px=8.0, lock_side=1.0, allow_back=False)
        self.assertEqual(ls_side, 1.0)
        self.assertGreaterEqual(ls_fwd, 0.0)

    def test_depth_yaw_deg_projects_into_world_frame(self):
        cm = LocalCostmap2D()
        t0 = 3_000_000_000
        row = [1.5] * 16
        grid = [list(row) for _ in range(9)]
        cm.update({'view': {'t_ns': t0, 'grid': grid, 'hfov_deg': 80.0}, 'depth_yaw_deg': 90.0}, t0, 0.0)
        self.assertLess(cm.ray_clearance(90.0, 2.5), cm.ray_clearance(0.0, 2.5))


class MultiThreatTrackerTest(unittest.TestCase):
    def test_prefers_closer_flank_chevron_over_far_center_and_applies_hysteresis(self):
        tr = MultiThreatTracker()
        t0 = 5_000_000_000
        # Matches T1_12860 geometry: center -3 deg is 49.8 px far, left -28 deg is 27.5 px close.
        sigs = dict(
            combat=True,
            enemy_chevron=True, enemy_chevron_yaw=-3.0, enemy_chevron_pitch=0.0,
            enemy_chevron_alts=((-28.0, 0.0), (19.5, -1.5)),
            threat_alerts=((-34.0, 27.5), (28.0, 38.4), (-2.1, 49.8)),
        )
        tr.update({'combat_since_ns': t0 - 1_000_000_000, 'obs': _obs(1, t0, **sigs)}, t0, 0.0)
        dec = tr.update({'combat_since_ns': t0 - 1_000_000_000, 'obs': _obs(2, t0 + 33_000_000, **sigs)}, t0 + 33_000_000, 0.0)
        self.assertIsNotNone(dec)
        self.assertEqual(dec.threat_count, 3)
        self.assertLess(dec.rel_yaw_deg, -20.0)
        picked = tr.best_visual_chevron(0.0, t0 + 33_000_000)
        self.assertIsNotNone(picked)
        self.assertLess(picked[0], -20.0)

        # Marking left track occluded cleanly transfers focus to right exposed track (+19.5 deg).
        snap_occ = {
            'combat_since_ns': t0 - 1_000_000_000,
            'combat_cyan_world_yaw': [{'t_ns': t0 + 40_000_000, 'yaw': -28.0}, {'t_ns': t0 + 40_000_000, 'yaw': -3.0}],
            'obs': _obs(3, t0 + 66_000_000, **sigs),
        }
        dec2 = tr.update(snap_occ, t0 + 66_000_000, 0.0)
        self.assertGreater(dec2.rel_yaw_deg, 12.0)

    def test_hit_arc_boosts_attacking_flanker_and_resets_out_of_combat(self):
        tr = MultiThreatTracker()
        t0 = 6_000_000_000
        sigs = dict(combat=True, threat_alerts=((100.0, 22.0), (-100.0, 20.0)), hit_direction_deg=105.0)
        dec = tr.update({'combat_since_ns': t0, 'obs': _obs(1, t0, **sigs)}, t0, 0.0)
        self.assertIsNotNone(dec)
        self.assertGreater(dec.rel_yaw_deg, 80.0)
        self.assertIsNone(tr.update({'obs': _obs(2, t0 + 50_000_000, combat=False)}, t0 + 50_000_000, 0.0))
        self.assertEqual(tr.stats()['tracks'], 0)

    def test_mission_combat_and_hitturn_consume_tracker(self):
        card = FakeCard(
            hit_turn={'min_deg': 60, 'streak': 2, 'gap_ms': 2000, 'hold_ms': 1200, 'gain': 0.5, 'behind_gain': 1.0, 'target_ms': 1000},
            reflex={'radar_turn': True, 'radar_min_deg': 45, 'radar_max_dist': 40, 'radar_gap_ms': 2200, 'radar_gain': 0.85, 'radar_target_ms': 1100},
        )
        bb = Blackboard()
        act = _Act(0)
        tr = MultiThreatTracker()
        t0 = 8_000_000_000
        bb.set('combat_since_ns', t0 - 2_000_000_000)
        sigs = dict(
            combat=True, hp=170, enemy_seen=False, enemy_chevron=True,
            enemy_chevron_yaw=-2.0, enemy_chevron_pitch=0.0,
            enemy_chevron_alts=((-26.0, -1.0),),
            threat_alerts=((-26.0, 19.0), (-2.0, 52.0)),
            reticle_state='unknown',
        )
        bb.set('obs', _obs(1, t0, **sigs))
        tr.update(bb.snapshot(), t0, 0.0)
        bb.set('obs', _obs(2, t0 + 33_000_000, **sigs))
        tr.update(bb.snapshot(), t0 + 33_000_000, 0.0)
        tgt = _chevron_target(_ctx(card, bb, act, t0 + 33_000_000, threat_tracker=tr))
        self.assertIsNotNone(tgt)
        self.assertLess(tgt[0], -20.0)

        # Off-axis close unoccluded tracked threat enables radar_turn.
        bb2 = Blackboard()
        tr2 = MultiThreatTracker()
        bb2.set('combat_since_ns', t0 - 2_000_000_000)
        bb2.set('obs', _obs(1, t0, combat=True, hp=170, threat_alerts=((-95.0, 18.0),), reticle_state='unknown'))
        tr2.update(bb2.snapshot(), t0, 0.0)
        self.assertTrue(radar_turn_ready(_ctx(card, bb2, _Act(0), t0, threat_tracker=tr2)))

    def test_tracker_dedup_chevron_streak_radar_freshness_and_episode_cyan(self):
        tr = MultiThreatTracker()
        t0 = 9_000_000_000
        # Same-tick twin radar pips keep closer distance (T2_18039 pattern).
        dec_twin = tr.update({
            'combat_since_ns': t0,
            'obs': _obs(1, t0, combat=True, threat_alerts=((-28.6, 27.8), (-32.7, 42.7))),
        }, t0, 0.0)
        self.assertIsNotNone(dec_twin)
        self.assertAlmostEqual(dec_twin.radar_dist_px, 27.8, places=2)
        self.assertAlmostEqual(dec_twin.dist_px, 27.8, places=2)
        # Radar pip at 15.5 deg still merges into the track within RADAR_ASSOC_DEG=16.0.
        dec_merge = tr.update({
            'combat_since_ns': t0,
            'obs': _obs(2, t0 + 33_000_000, combat=True, threat_alerts=((-13.1, 25.0),)),
        }, t0 + 33_000_000, 0.0)
        self.assertEqual(dec_merge.threat_count, 1)

        # Cached visual_aim & targets payloads with same (t_ns, frame_id) are ingested only once.
        tr_d = MultiThreatTracker()
        va = {'t_ns': t0, 'frame_id': 7, 'prob': 0.9, 'yaw_deg': 12.0, 'pitch_deg': 0.0}
        ext = {'t_ns': t0, 'frame_id': 7, 'items': [{'yaw_deg': -18.0, 'pitch_deg': 0.0}]}
        tr_d.update({'combat_since_ns': t0, 'visual_aim': va, 'targets': ext, 'obs': _obs(1, t0, combat=True)}, t0, 0.0)
        dec_d = tr_d.update({'combat_since_ns': t0, 'visual_aim': va, 'targets': ext, 'obs': _obs(2, t0 + 33_000_000, combat=True)}, t0 + 33_000_000, 0.0)
        self.assertIsNone(dec_d)  # neither single-shot async cue auto-confirmed to hits>=2

        # Cross-cue visual_aim + single-frame chevron or large pitch jump cannot confirm best_visual_chevron.
        tr_d.update({'combat_since_ns': t0, 'obs': _obs(3, t0 + 66_000_000, combat=True, enemy_chevron=True, enemy_chevron_yaw=12.0, enemy_chevron_pitch=0.0)}, t0 + 66_000_000, 0.0)
        self.assertIsNone(tr_d.best_visual_chevron(0.0, t0 + 66_000_000))
        tr_d.update({'combat_since_ns': t0, 'obs': _obs(4, t0 + 99_000_000, combat=True, enemy_chevron=True, enemy_chevron_yaw=12.0, enemy_chevron_pitch=10.5)}, t0 + 99_000_000, 0.0)
        self.assertIsNone(tr_d.best_visual_chevron(0.0, t0 + 99_000_000))

        # Prior-episode cyan world yaw (t_ns < combat_since_ns) does not occlude a new episode track.
        tr_ep = MultiThreatTracker()
        dec_ep = tr_ep.update({
            'combat_since_ns': t0,
            'combat_cyan_world_yaw': [{'t_ns': t0 - 100_000_000, 'yaw': 20.0}],
            'obs': _obs(1, t0 + 30_000_000, combat=True, threat_alerts=((20.0, 22.0),)),
        }, t0 + 30_000_000, 0.0)
        self.assertFalse(dec_ep.occluded)

        # Depth-only distance (no minimap radar pip) and stale radar pip (>250 ms) do not fire radar_turn_ready.
        card = FakeCard(
            reflex={'radar_turn': True, 'radar_min_deg': 45, 'radar_max_dist': 40, 'radar_gap_ms': 2200, 'radar_gain': 0.85, 'radar_target_ms': 1100},
        )
        bb_grid = Blackboard()
        tr_grid = MultiThreatTracker()
        bb_grid.set('combat_since_ns', t0 - 1_000_000_000)
        bb_grid.set('view', {'t_ns': t0, 'grid': [[1.5] * 16 for _ in range(9)], 'hfov_deg': 120.0})
        bb_grid.set('obs', _obs(1, t0, combat=True, hp=170, enemy_seen=True, enemy_yaw=55.0, enemy_pitch=0.0, reticle_state='unknown'))
        dec_g = tr_grid.update(bb_grid.snapshot(), t0, 0.0)
        self.assertFalse(dec_g.has_radar_dist)
        bb_grid.set('obs', _obs(2, t0 + 33_000_000, combat=True, hp=170, enemy_chevron=True, enemy_chevron_yaw=0.0, enemy_chevron_pitch=0.0, reticle_state='unknown'))
        self.assertFalse(radar_turn_ready(_ctx(card, bb_grid, _Act(0), t0 + 33_000_000, threat_tracker=tr_grid)))

        bb_stale = Blackboard()
        tr_stale = MultiThreatTracker()
        bb_stale.set('combat_since_ns', t0 - 1_000_000_000)
        bb_stale.set('obs', _obs(1, t0, combat=True, hp=170, threat_alerts=((-95.0, 16.0),), reticle_state='unknown'))
        tr_stale.update(bb_stale.snapshot(), t0, 0.0)
        bb_stale.set('obs', _obs(2, t0 + 400_000_000, combat=True, hp=170, reticle_state='unknown'))
        tr_stale.update(bb_stale.snapshot(), t0 + 400_000_000, 0.0)
        self.assertFalse(radar_turn_ready(_ctx(card, bb_stale, _Act(0), t0 + 400_000_000, threat_tracker=tr_stale)))

        # Live center_cyan prevents _chevron_target from returning the occluded primary chevron via tracker.
        bb_cy = Blackboard()
        tr_cy = MultiThreatTracker()
        bb_cy.set('combat_since_ns', t0 - 1_000_000_000)
        sigs_cy = dict(combat=True, hp=170, enemy_chevron=True, enemy_chevron_yaw=1.0, enemy_chevron_pitch=0.0, reticle_state='cyan')
        bb_cy.set('obs', _obs(1, t0, **sigs_cy))
        tr_cy.update(bb_cy.snapshot(), t0, 0.0)
        bb_cy.set('obs', _obs(2, t0 + 33_000_000, **sigs_cy))
        tr_cy.update(bb_cy.snapshot(), t0 + 33_000_000, 0.0)
        self.assertIsNone(_chevron_target(_ctx(card, bb_cy, _Act(0), t0 + 33_000_000, threat_tracker=tr_cy)))


class ChannelControllerTest(unittest.TestCase):
    def test_move_channel_dwell_and_restricted_key_guard(self):
        card = LCard()
        card._controls['back'] = {'key': 's'}
        bb = Blackboard()
        act = _Act(0)
        mc = MoveChannel(min_dwell_ms=180.0)
        t0 = 10_000_000_000
        bb.set('obs', _obs(1, t0))
        mc.apply_side(_ctx(card, bb, act, t0), 0.8)
        self.assertEqual(mc.held_keys(), ('d',))
        # Flip within 180 ms dwell stays on 'd'.
        mc.apply_side(_ctx(card, bb, act, t0 + 80_000_000), -0.8)
        self.assertEqual(mc.held_keys(), ('d',))
        # Flip after dwell switches cleanly to 'a'.
        mc.apply_side(_ctx(card, bb, act, t0 + 200_000_000), -0.8)
        self.assertEqual(mc.held_keys(), ('a',))
        # Restricted 's' key blocked outside gameplay.
        mc.release_all(_ctx(card, bb, act, t0 + 210_000_000))
        bb.set('obs', _obs(2, t0 + 220_000_000, state='menu'))
        mc.apply_fwd(_ctx(card, bb, act, t0 + 220_000_000, state_class='menu'), -0.9)
        self.assertEqual(mc.held_keys(), ())
        # Stale snap belief (non-gameplay) blocks restricted 's' even when live bb.belief is gameplay.
        bb.set('obs', _obs(3, t0 + 240_000_000, state='play'))
        ctx_stale = _ctx(card, bb, act, t0 + 240_000_000, state_class='menu')
        bb.set('belief', Belief('play', 'gameplay', 0, 1, 1.0))
        mc.apply_fwd(ctx_stale, -0.9)
        self.assertEqual(mc.held_keys(), ())
        # allow_back=False releases held 's' immediately without waiting for dwell, and rejects bool/None.
        mc.apply_fwd(_ctx(card, bb, act, t0 + 260_000_000), -0.9, allow_back=True)
        self.assertEqual(mc.held_keys(), ('s',))
        mc.apply_fwd(_ctx(card, bb, act, t0 + 290_000_000), -0.9, allow_back=False)
        self.assertEqual(mc.held_keys(), ())
        self.assertTrue(mc.apply_fwd(_ctx(card, bb, act, t0 + 300_000_000), None, allow_back=False))
        self.assertTrue(mc.apply_fwd(_ctx(card, bb, act, t0 + 310_000_000), True, allow_back=False))
        self.assertEqual(mc.held_keys(), ())

        # Failed renewal of a held key sends release before dropping it from tracking.
        class _FailRenew(_Act):
            def __init__(self):
                super().__init__(0)
                self.holds = 0
            def send(self, intent) -> bool:
                self.sent.append(intent)
                if intent.kind == 'hold':
                    self.holds += 1
                    return self.holds == 1
                return True

        fr = _FailRenew()
        mc2 = MoveChannel(min_dwell_ms=180.0)
        self.assertTrue(mc2.apply_side(_ctx(card, bb, fr, t0 + 320_000_000), 0.8))
        self.assertFalse(mc2.apply_side(_ctx(card, bb, fr, t0 + 350_000_000), 0.8))
        self.assertEqual(fr.sent[-1].kind, 'release')
        self.assertEqual(mc2.held_keys(), ())

    def test_relocate_look_servo_enforces_distance_blocked_hit_and_cyan_guards(self):
        lcard = LCard()
        t0 = 12_000_000_000
        # Far radar alert (>36 px) suppressed during strafe.
        tr_far = MultiThreatTracker()
        bb = Blackboard()
        bb.set('combat_since_ns', t0 - 2_000_000_000)
        bb.set('obs', _obs(1, t0, combat=True, hp=180, threat_alerts=((60.0, 52.0),), reticle_state='unknown'))
        tr_far.update(bb.snapshot(), t0, 0.0)
        act = _Act(0)
        leaf = CombatRelocate()
        leaf._active, leaf._kind, leaf._orig_kind, leaf._started_blocked = True, 'strafe', 'strafe', False
        leaf._wall_escape = False
        leaf._in_chained_advance = False
        leaf._servo_look_ns = None
        leaf._servo_look_fid = None
        leaf._servo_va_fid = None
        leaf._servo_cyan_yaws = []
        leaf._tick_look_servo(_ctx(lcard, bb, act, t0, threat_tracker=tr_far, channel_controller=ChannelController()))
        self.assertEqual([i for i in act.sent if i.kind == 'move'], [])
        # Hit track suppressed when started_blocked=True.
        tr_hit = MultiThreatTracker()
        bb.set('obs', _obs(2, t0 + 300_000_000, combat=True, hp=180, hit_direction_deg=80.0, reticle_state='unknown'))
        tr_hit.update(bb.snapshot(), t0 + 300_000_000, 0.0)
        leaf._started_blocked = True
        leaf._tick_look_servo(_ctx(lcard, bb, act, t0 + 300_000_000, threat_tracker=tr_hit, channel_controller=ChannelController()))
        self.assertEqual([i for i in act.sent if i.kind == 'move'], [])
        # Local cyan-blocked yaw suppressed (and unblocked close alert DOES emit a look move).
        tr_cy = MultiThreatTracker()
        bb.set('obs', _obs(3, t0 + 600_000_000, combat=True, hp=180, threat_alerts=((30.0, 18.0),), reticle_state='unknown'))
        tr_cy.update(bb.snapshot(), t0 + 600_000_000, 0.0)
        leaf._started_blocked = False
        leaf._servo_cyan_yaws = [30.0]
        leaf._tick_look_servo(_ctx(lcard, bb, act, t0 + 600_000_000, threat_tracker=tr_cy, channel_controller=ChannelController()))
        self.assertEqual([i for i in act.sent if i.kind == 'move'], [])
        leaf._servo_cyan_yaws = []
        leaf._tick_look_servo(_ctx(lcard, bb, act, t0 + 600_000_000, threat_tracker=tr_cy, channel_controller=ChannelController()))
        self.assertEqual(len([i for i in act.sent if i.kind == 'move']), 1)

    def test_look_channel_resets_velocity_on_external_aim_and_relocate_releases_aux(self):
        chan = ChannelController()
        act = _Act(0)
        t0 = 11_000_000_000
        s1 = chan.look.step_deg('nav', 30.0, t0, act)
        act.look_dx_total += int(round(s1 * 10))
        chan.look.note_sent(act)
        self.assertGreater(abs(chan.look._states['nav'].vel_deg), 0.0)
        # External fine aim updates look_dx_total -> LookChannel resets velocity automatically.
        act.look_dx_total += 55
        chan.look.step_deg('nav', 0.0, t0 + 50_000_000, act)
        self.assertEqual(chan.look._states['nav'].vel_deg, 0.0)

        # FollowMinimapRoute releases nav_move on halt.
        class RCard:
            def minimap_route(self): return {'turn_deadzone_deg': 4.0}
            def state_class(self, s): return 'gameplay' if s == 'play' else s
            def control(self, n):
                return {'forward': {'key': 'w'}, 'sprint': {'key': 'shift'}, 'left': {'key': 'a'},
                        'right': {'key': 'd'}, 'look': {'units_per_degree': 10.0}}.get(n)
            def camera(self): return {'hfov_deg': 80.0}

        cm = LocalCostmap2D()
        row = [1.4] * 9 + [0.1] * 7
        cm.update({'view': {'t_ns': t0, 'grid': [row] * 9, 'hfov_deg': 80.0}, 'depth_yaw_deg': 0.0}, t0, 0.0)
        bb = Blackboard()
        bb.set('obs', _obs(1, t0, combat=False, route_visible=True, route_bearing=0.0))
        rleaf = FollowMinimapRoute(ms=5000)
        ctx = _ctx(RCard(), bb, _Act(0), t0, local_costmap=cm, channel_controller=chan)
        rleaf.start(ctx)
        rleaf.tick(ctx)
        rleaf.halt(ctx)
        self.assertEqual(chan.nav_move.held_keys(), ())

        # CombatRelocate releases combat_move on halt.
        lcard = LCard()
        lcard._mission['retreat'] = {
            'run_ms': 3500, 'settle_ms': 1000, 'max_retreats': 3, 'hold_max_ms': 45000,
            'relocate': {'stall_ms': 1500, 'strafe_ms': 1200, 'advance_ms': 1200},
        }
        bbc = Blackboard()
        bbc.set('combat_since_ns', t0 - 4_000_000_000)
        bbc.set('obs', _obs(1, t0, combat=True, hp=180, reticle_state='unknown'))
        c_act = _Act(0)
        cleaf = CombatRelocate()
        cctx = _ctx(lcard, bbc, c_act, t0, local_costmap=cm, threat_tracker=MultiThreatTracker(), channel_controller=chan)
        cleaf.start(cctx)
        cleaf.tick(cctx)
        cleaf.halt(cctx)
        self.assertEqual(chan.combat_move.held_keys(), ())


class CloseMarkerHomingTest(unittest.TestCase):
    def test_unlabeled_close_marker_starts_direct_probe_and_refaces_on_passby(self):
        from agent.runtime.mission_leaves import _near_objective_for_prompt
        from agent.runtime.subgoal_leaves import ExecuteSubgoal, SubgoalMonitor

        card = LCard()
        t0 = 20_000_000_000
        mon = SubgoalMonitor(card)
        obs1 = _obs(1, t0, combat=False, route_visible=False, marker_seen=True, marker_edge='none',
                    marker_bearing=-8.0, marker_y=0.58, marker_dist_m=None)
        plan = mon._start_fallback_plan(
            snap={'obs': obs1}, now_ns=t0, current_yaw=100.0, depth=None,
            stable_m=None, marker_y=0.58, overhead_mode=False, trap_reason='route_missing',
        )
        self.assertEqual(plan.reason, 'route_missing:direct_push_probe')

        # Live homing updates heading toward shifted -10 deg marker while advancing.
        leaf = ExecuteSubgoal()
        act = _Act(dx=1000)  # 100.0 deg at units_per_degree=10
        bb = Blackboard()
        bb.set('obs', _obs(2, t0 + 200_000_000, combat=False, route_visible=False, marker_seen=True,
                           marker_edge='none', marker_bearing=-10.0, marker_y=0.58))
        ctx = _ctx(card, bb, act, t0 + 200_000_000)
        ctx.services['subgoal_monitor'] = mon
        leaf.start(ctx)
        self.assertEqual(leaf.tick(ctx), Status.RUNNING)
        self.assertTrue(leaf._probe_saw_front)
        self.assertAlmostEqual(mon.plan.target_world_yaw, 90.0, delta=1.5)
        self.assertTrue(any(i.kind == 'hold' and i.key == 'w' for i in act.sent))

        # Walking past the marker (edge flips to 'left') releases 'w' and turns left.
        act.sent.clear()
        t_pass = t0 + 800_000_000
        bb.set('obs', _obs(3, t_pass, combat=False, route_visible=False, marker_seen=True,
                           marker_edge='left', marker_bearing=-90.0, marker_y=0.72))
        ctx2 = _ctx(card, bb, act, t_pass)
        ctx2.services['subgoal_monitor'] = mon
        self.assertEqual(leaf.tick(ctx2), Status.RUNNING)
        self.assertEqual(leaf._probe_reface_side, -1.0)
        self.assertTrue(any(i.kind == 'release' and i.key == 'w' for i in act.sent))
        moves = [i.dx for i in act.sent if i.kind == 'move']
        self.assertTrue(moves and moves[-1] < 0)

        # Re-acquiring marker near center enters dwell, tilts down (<=4 deg/step), glances laterally,
        # restores net pitch dy back to 0, and escalates to report_blocked after dwell completes.
        act.sent.clear()
        t_center = t_pass + 300_000_000
        bb.set('obs', _obs(4, t_center, combat=False, route_visible=False, marker_seen=True,
                           marker_edge='none', marker_bearing=-3.0, marker_y=0.58))
        ctx3 = _ctx(card, bb, act, t_center)
        ctx3.services['subgoal_monitor'] = mon
        leaf.tick(ctx3)
        self.assertTrue(leaf._probe_dwelling)
        orig_id = mon.plan.subgoal_id
        for step in range(12):
            ts = t_center + (step + 1) * 350_000_000
            bb.set('obs', _obs(5 + step, ts, combat=False, route_visible=False, marker_seen=True,
                               marker_edge='none', marker_bearing=-1.0, marker_y=0.58))
            ctxs = _ctx(card, bb, act, ts)
            ctxs.services['subgoal_monitor'] = mon
            leaf.tick(ctxs)
            if mon.plan is None or mon.plan.subgoal_id != orig_id:
                break
        self.assertTrue(mon.plan is None or mon.plan.subgoal_id != orig_id)
        dys = [int(i.dy or 0) for i in act.sent if i.kind == 'move' and int(i.dy or 0) != 0]
        self.assertTrue(any(d > 0 for d in dys))
        self.assertTrue(all(abs(d) <= 40 for d in dys))
        self.assertEqual(sum(dys), 0)

        # Edge-clamped launch uses +-48 deg and opposite-edge overshoot ('left' -> 'right') snaps back right.
        mon2 = SubgoalMonitor(card)
        obs_l = _obs(20, t0, combat=False, route_visible=False, marker_seen=True, marker_edge='left', marker_bearing=-90.0, marker_y=0.55)
        p2 = mon2._start_fallback_plan(snap={'obs': obs_l}, now_ns=t0, current_yaw=100.0, depth=None, stable_m=8, marker_y=0.55, overhead_mode=False, trap_reason='route_missing')
        self.assertEqual(p2.reason, 'route_missing:direct_push_probe')
        self.assertAlmostEqual(p2.target_world_yaw, 52.0, delta=0.5)
        leaf2 = ExecuteSubgoal()
        bb2 = Blackboard()
        act2 = _Act(dx=1000)
        bb2.set('obs', obs_l)
        c2a = _ctx(card, bb2, act2, t0 + 100_000_000)
        c2a.services['subgoal_monitor'] = mon2
        leaf2.start(c2a)
        leaf2.tick(c2a)
        self.assertEqual(leaf2._probe_init_edge, 'left')
        bb2.set('obs', _obs(21, t0 + 400_000_000, combat=False, route_visible=False, marker_seen=True, marker_edge='right', marker_bearing=90.0, marker_y=0.55))
        c2b = _ctx(card, bb2, act2, t0 + 400_000_000)
        c2b.services['subgoal_monitor'] = mon2
        leaf2.tick(c2b)
        self.assertEqual(leaf2._probe_reface_side, 1.0)

        # _near_objective_for_prompt extends to 180s for same-objective unlabeled close marker.
        bb_p = Blackboard()
        bb_p.set('objective', {'id': 'q1', 't_ns': t0})
        bb_p.set('objective_dist', {'stable_m': 10, 'stable_t_ns': t0 + 1_000_000_000})
        bb_p.set('obs', _obs(10, t0 + 91_000_000_000, marker_seen=True, marker_dist_m=None, route_visible=False))
        self.assertTrue(_near_objective_for_prompt(_ctx(card, bb_p, act, t0 + 91_000_000_000)))
        bb_p.set('objective', {'id': 'q2', 't_ns': t0 + 50_000_000_000})
        self.assertFalse(_near_objective_for_prompt(_ctx(card, bb_p, act, t0 + 91_000_000_000)))

        # Mid-dwell stage-1 right-side marker (+32 deg) keeps turning right to lock on (9162.jpg regression).
        from agent.perception.prompt_classifier import classify_prompt
        self.assertFalse(classify_prompt('a turn on r distract an', quest_text='Connect to the van.').allow_press)
        self.assertTrue(classify_prompt('f distract guard', quest_text='Distract the guard.').allow_press)
        leaf2._probe_dwelling = True
        leaf2._probe_dwell_done = False
        leaf2._probe_dwell_stage = 1
        leaf2._probe_pitch_units = 140
        leaf2._probe_lock_ms = 0.0
        leaf2._probe_locked_hold_ms = 0.0
        act2.sent.clear()
        bb2.set('obs', _obs(22, t0 + 800_000_000, combat=False, route_visible=False, marker_seen=True,
                            marker_edge='none', marker_bearing=32.0, marker_y=0.55))
        c2c = _ctx(card, bb2, act2, t0 + 800_000_000)
        c2c.services['subgoal_monitor'] = mon2
        leaf2.tick(c2c)
        dxs = [int(i.dx or 0) for i in act2.sent if i.kind == 'move']
        self.assertTrue(dxs and dxs[-1] > 0)

        # SlowPerception bright-stroke top-hat fallback recovers text when global invert returns <3-char noise.
        import numpy as np
        from agent.perception.slow import SlowPerception

        class _FakeOcr:
            preprocess = True
            errors = 0
            def __init__(self):
                self.prep_calls = 0
            def read(self, img):
                return ''
            def read_prepared(self, img):
                self.prep_calls += 1
                return '[F] Jack In'

        f_ocr = _FakeOcr()
        bb_s = Blackboard()
        frame = SimpleNamespace(frame_id=1, t_ns=t0, image=np.zeros((72, 128, 3), dtype=np.uint8))
        sp = SlowPerception(SimpleNamespace(latest=lambda: frame), {'prompt': [0.0, 0.0, 1.0, 1.0]}, f_ocr, bb_s)
        res = sp.step()
        self.assertEqual(f_ocr.prep_calls, 1)
        self.assertEqual(res['prompt']['text'], '[f] jack in')

        # ExecuteSubgoal.halt() defers pitch restore when PressPrompt just tapped (370.99s regression).
        leaf3 = ExecuteSubgoal()
        leaf3._probe_pitch_units = 265
        act3 = _Act(0)
        bb3 = Blackboard()
        bb3.set('obs', _obs(30, t0, combat=False))
        bb3.set('prompt_active_ns', t0)
        c3 = _ctx(card, bb3, act3, t0)
        leaf3.halt(c3)
        self.assertEqual([i for i in act3.sent if i.kind == 'move' and int(i.dy or 0) != 0], [])
        self.assertEqual(leaf3._probe_pitch_units, 265)
        leaf3.start(_ctx(card, bb3, act3, t0 + 1_500_000_000))
        self.assertEqual(leaf3._probe_pitch_units, 0)
        self.assertEqual(sum(int(i.dy or 0) for i in act3.sent if i.kind == 'move'), -265)

        # Ambient turn on/off paired with secondary [R] <word> distract typo is rejected; plain switch allowed.
        for noisy in ('f) turn on [r) distigee', '7 turn off [r) digtract', '3 turn off r vbtact'):
            self.assertFalse(classify_prompt(noisy, quest_text='Connect to the van.').allow_press)
        self.assertTrue(classify_prompt('[F] Turn on power', quest_text='Connect to the van.').allow_press)
        self.assertTrue(classify_prompt('[F] Turn off reactor', quest_text='Connect to the van.').allow_press)

    def test_v66_hostile_banner_hold_and_close_radar_guards(self):
        from unittest import mock
        import numpy as np
        from agent.perception import combat_hud
        from agent.runtime.mission_hitturn import turn_to_radar
        from agent.tests.test_v559_track1 import FakeActuator, _radar_card

        spec = {
            'checks': [{'rect': [0.0, 0.0, 1.0, 1.0], 'ranges': [[[0, 120, 150], [10, 255, 255]]], 'gt': 0.3}],
            'on_frames': 2,
            'off_frames': 2,
            'banner': {'ref_size': [16, 16], 'search_px': [0, 0, 16, 16], 'match_min': 0.55, 'margin': 0.10, 'hostile_max_frac': 0.62},
        }
        dummy = np.zeros((16, 16, 3), dtype=np.uint8)
        fake_banner = dict(spec['banner'], templates={})
        seq_frac = [0.56, 0.66, 0.66, 0.66, 0.74, 0.74]
        seq_scores = [
            {'hostile': 0.83, 'combat': 0.54},
            {'hostile': 0.81, 'combat': 0.53},
            {'hostile': 0.80, 'combat': 0.53},
            {'hostile': 0.79, 'combat': 0.52},
            {'hostile': 0.47, 'combat': 0.94},
            {'hostile': 0.46, 'combat': 0.95},
        ]
        with mock.patch.object(combat_hud, 'load_banner', return_value=fake_banner), \
             mock.patch.object(combat_hud, 'combat_ratio', side_effect=seq_frac), \
             mock.patch.object(combat_hud, 'banner_scores', side_effect=seq_scores):
            sig = combat_hud.make_signals(spec)
            outs = [sig(dummy) for _ in range(len(seq_frac))]
        self.assertEqual([o['combat'] for o in outs], [False, False, False, False, False, True])
        self.assertEqual([o['area_hostile'] for o in outs[:4]], [True, True, True, True])
        self.assertEqual([o['area_hostile'] for o in outs[4:]], [False, False])

        # Cold-start without established hostile hold still enforces hostile_max_frac.
        with mock.patch.object(combat_hud, 'load_banner', return_value=fake_banner), \
             mock.patch.object(combat_hud, 'combat_ratio', return_value=0.66), \
             mock.patch.object(combat_hud, 'banner_scores', return_value={'hostile': 0.83, 'combat': 0.53}):
            sig_cold = combat_hud.make_signals(spec)
            self.assertFalse(sig_cold(dummy)['combat'])
            self.assertTrue(sig_cold(dummy)['combat'])

        # Non-point-blank (16..24px) close radar turn waits CLOSE_RADAR_GAP_MS (1600ms) instead of 900ms.
        card = _radar_card()
        bb = Blackboard()
        act = FakeActuator()
        t0 = 10_000_000_000
        bb.set('obs', _obs(1, t0, combat=True, hp=180, threat_alert_bearing_deg=170.0, threat_alert_dist=18.5))
        self.assertIs(turn_to_radar(_ctx(card, bb, act, t0, subgoal=True)), Status.SUCCESS)
        act.last_look_ns = t0
        t1 = t0 + 1_100_000_000
        bb.set('obs', _obs(2, t1, combat=True, hp=180, threat_alert_bearing_deg=70.0, threat_alert_dist=17.5))
        self.assertFalse(radar_turn_ready(_ctx(card, bb, act, t1, subgoal=True)))
        t2 = t0 + 1_700_000_000
        bb.set('obs', _obs(3, t2, combat=True, hp=180, threat_alert_bearing_deg=70.0, threat_alert_dist=17.5))
        self.assertTrue(radar_turn_ready(_ctx(card, bb, act, t2, subgoal=True)))

        # Non-point-blank close radar yields to a frontal chevron actively hitting from ahead (<30 deg); point-blank still overrides.
        bb2 = Blackboard()
        act2 = FakeActuator()
        bb2.set('obs', _obs(
            10, t0, combat=True, hp=180, enemy_chevron=True, reticle_state='cyan',
            hit_direction_deg=-15.0, threat_alert_bearing_deg=134.0, threat_alert_dist=17.1,
        ))
        self.assertFalse(radar_turn_ready(_ctx(card, bb2, act2, t0, subgoal=True)))
        bb2.set('obs', _obs(
            11, t0 + 200_000_000, combat=True, hp=180, enemy_chevron=True, reticle_state='cyan',
            hit_direction_deg=-15.0, threat_alert_bearing_deg=134.0, threat_alert_dist=13.0,
        ))
        self.assertTrue(radar_turn_ready(_ctx(card, bb2, act2, t0 + 200_000_000, subgoal=True)))

    def test_v67_dialog_stack_upward_template_match(self):
        import tempfile
        from pathlib import Path
        import numpy as np
        from PIL import Image
        from agent.perception.classifier import RuleClassifier, UNKNOWN_STATE

        rng = np.random.default_rng(7)
        tmpl = rng.integers(30, 230, size=(19, 21, 3), dtype=np.uint8)
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        # Paste template at y=0.65 (above rect y0=0.68, simulating a 5+ line bottom-anchored dialogue stack).
        y_top = int(0.65 * 360)
        x_left = int(0.30 * 640)
        frame[y_top:y_top + 19, x_left:x_left + 21] = tmpl
        with tempfile.TemporaryDirectory() as tmp:
            Image.fromarray(tmpl).save(Path(tmp) / 'dlg.png')
            rule = [{'template': {'path': 'dlg.png', 'rect': [0.22, 0.68, 0.62, 0.82], 'gt': 0.68}}]
            rc_dlg = RuleClassifier({'dialogue': {'class': 'dialog', 'detect': rule}}, base_dir=tmp)
            rc_menu = RuleClassifier({'menu': {'class': 'menu', 'detect': rule}}, base_dir=tmp)
            self.assertEqual(rc_dlg.predict(frame, {'combat': False})[0], 'dialogue')
            self.assertEqual(rc_dlg.predict(frame, {})[0], 'dialogue')
            self.assertEqual(rc_dlg.predict(frame, {'combat': True})[0], UNKNOWN_STATE)
            self.assertEqual(rc_menu.predict(frame, {'combat': False})[0], UNKNOWN_STATE)

    def test_v68_away_route_dialog_disengage(self):
        from agent.runtime.mission_talk import TalkHold

        class _TCard:
            def mission(self):
                return {'talk_hold': {'idle_ms': 20000, 'max_ms': 180000, 'confirm_ms': 10000, 'block_ms': [60000]}}

        evts = []
        th = TalkHold(_TCard(), lambda s, k, d: evts.append((k, d)), subgoal=True)
        bb = Blackboard()
        obj = {'id': 'quest:4', 'type': 'quest', 'text': 'Leave the building.'}
        bb.set('objective', obj)
        t0 = 1_000_000_000

        def step(dt_ms: int, cls: str, **sigs):
            now = t0 + dt_ms * 1_000_000
            snap = {'belief': Belief(state=cls, state_class=cls, confidence=0.9, since_ns=now, version=1),
                    'obs': _obs(dt_ms, now, state=cls, **sigs)}
            th.update(snap, now, bb)
            return bb.get('talk_hold')

        # Mandatory dialog (route hidden) never disengages across repeated turns.
        for i in range(4):
            self.assertNotIn('disengage', step(i * 5000, 'dialog', route_visible=False, route_bearing=0.0))
            step(i * 5000 + 200, 'gameplay', route_visible=False, talk_sub=True)
        self.assertTrue(bb.get('talk_hold')['active'])

        # Two dialog rises with an active exit route pointing behind (>=95 deg) disengage and clear talk_hold.
        s1 = step(25_000, 'dialog', route_visible=True, route_bearing=173.7)
        self.assertNotIn('disengage', s1)
        step(25_200, 'gameplay', route_visible=True, route_bearing=173.7, talk_sub=True)
        s2 = step(35_000, 'dialog', route_visible=True, route_bearing=173.9)
        self.assertFalse(s2['active'])
        self.assertTrue(s2.get('disengage'))
        self.assertEqual(evts[-1], ('talk_hold_end', {'reason': 'away_route', 'ms': 35000.0}))

        # Disengage holds for 15s, blocking TalkHold re-entry, then expires cleanly.
        s3 = step(45_000, 'dialog', route_visible=True, route_bearing=174.0)
        self.assertFalse(s3['active'])
        self.assertTrue(s3.get('disengage'))
        s4 = step(51_000, 'gameplay', route_visible=True, route_bearing=10.0)
        self.assertNotIn('disengage', s4)

        # Non-subgoal TalkHold stays unchanged.
        th_leg = TalkHold(_TCard(), lambda *_: None, subgoal=False)
        bb_l = Blackboard()
        bb_l.set('objective', obj)
        for i, dt in enumerate((0, 200, 10000)):
            cls = 'gameplay' if i == 1 else 'dialog'
            now = t0 + dt * 1_000_000
            th_leg.update({'belief': Belief(state=cls, state_class=cls, confidence=0.9, since_ns=now, version=1),
                           'obs': _obs(i, now, state=cls, route_visible=True, route_bearing=174.0)}, now, bb_l)
        self.assertTrue(bb_l.get('talk_hold')['active'])
        self.assertNotIn('disengage', bb_l.get('talk_hold'))

        # Verify build_root(..., subgoal=True) passes strict BT loader validation (including I3 Timeout invariant).
        from pathlib import Path
        from agent.bt import default_registry, load_tree
        from agent.runtime import trees
        from agent.runtime.leaves import register_runtime_leaves
        from agent.world.gamecard import GameCard
        cpath = Path(__file__).resolve().parents[2] / 'games' / 'cyberpunk2077' / 'gamecard.json'
        gcard = GameCard.load(cpath)
        reg = default_registry()
        register_runtime_leaves(reg)
        lib = dict(trees.core_library(gcard))
        spec = trees.build_root(gcard, lib, subgoal=True)
        dlg_branch = next(ch for ch in spec['children'] if ch.get('name') == 'recover_dialog_branch')
        load_tree(dlg_branch, reg, lib)

    def test_v69_locked_door_bypass_and_overhead_handback(self):
        from agent.runtime.subgoal_leaves import SubgoalMonitor, SubgoalPlan, ROUTE_RETURN_STREAK

        mon = SubgoalMonitor(FakeCard())
        events = []
        mon._emit = lambda src, kind, data: events.append((src, kind, dict(data)))
        t0 = 40_000_000_000
        # 1. Plan spawned already far (>= 35m) at a detour loop must NOT self-cancel at ms=0 via overhead_escaped.
        mon.plan = SubgoalPlan(
            subgoal_id=59, goal_kind='walk_through_exit', target_world_yaw=12.0,
            created_ns=t0, commit_until_ns=t0 + 8_000_000_000,
            climb_taps=0, crouch=False, source='vlm_shifted', reason='prefer_flat_exit_over_climb',
            start_dist_m=45, start_marker_y=0.45, overhead_mode=True,
        )
        mon._plan_root_trap = 'route_detour_loop'
        mon._unfolded_route_streak = ROUTE_RETURN_STREAK
        mon._check_active_plan({}, t0, 12.0, {'route_visible': True, 'route_reach_px': 80.0}, None, 45, 0.45)
        self.assertIsNotNone(mon.plan)

        # 2. Fresh locked_door_event blacklists +-40 deg arc, aborts aligned plan, latches bypass, and clears after >=12m drop.
        bb = Blackboard()
        bb.set('locked_door_event', {'t_ns': t0, 'yaw': 10.0, 'label': 'force open'})
        snap = {
            'belief': Belief(state='play', state_class='gameplay', confidence=0.9, since_ns=t0 - 10_000_000_000, version=1),
            'obs': _obs(1, t0, combat=False, route_visible=True, route_reach_px=80.0),
            'objective': {'id': 'quest:3', 'type': 'quest', 'text': 'Meet contacts.'},
            'objective_dist': {'stable_m': 45, 'stable_t_ns': t0},
        }
        mon.update(snap, t0, bb, look_total=0, bumps=0)
        self.assertEqual(mon._last_trap_reason, 'locked_door_bypass')
        self.assertGreater(mon._locked_bypass_until_ns, t0)
        self.assertTrue(any(k == 'subgoal_end' and d.get('id') == 59 and d.get('result') == 'blocked' for _, k, d in events))
        self.assertTrue(mon.memory.is_blocked(10.0, t0 + 1_000_000_000))
        self.assertTrue(mon.memory.is_blocked(50.0, t0 + 1_000_000_000))
        self.assertTrue(mon.memory.is_blocked(330.0, t0 + 1_000_000_000))
        # Distance dropping 45 -> 30 (drop 15 >= 12) clears the bypass latch early.
        snap2 = dict(snap, obs=_obs(2, t0 + 5_000_000_000, combat=False, route_visible=True, route_reach_px=80.0),
                     objective_dist={'stable_m': 30, 'stable_t_ns': t0 + 5_000_000_000})
        mon.update(snap2, t0 + 5_000_000_000, bb, look_total=0, bumps=0)
        self.assertEqual(mon._locked_bypass_until_ns, 0)

    def test_v610_locked_bypass_memory_and_affordance_cross_edge_guard(self):
        from agent.runtime.subgoal_leaves import SubgoalMonitor, SubgoalPlan

        mon = SubgoalMonitor(FakeCard())
        t0 = 50_000_000_000
        # 1. Blocked non-turn_search at 297.0 deg (sector 7) blocks an immediate affordance pick at 291.3 deg (sector 6).
        mon.plan = SubgoalPlan(
            subgoal_id=113, goal_kind='walk_through_exit', target_world_yaw=297.0,
            created_ns=t0 - 5_000_000_000, commit_until_ns=t0 + 9_000_000_000,
            climb_taps=0, crouch=False, source='affordance', reason='bump_loop:affordance_open_0.97',
            start_dist_m=250, start_marker_y=0.5, overhead_mode=False,
        )
        mon._finish_plan('blocked', t0, progressed=False)
        self.assertAlmostEqual(mon._last_blocked_yaw, 297.0, places=2)
        aff = SimpleNamespace(t_ns=t0, best_walk_deg=-5.7, best_walk_score=0.89, best_climb_deg=None, best_climb_score=0.0)
        snap = {'affordance': aff, 'obs': _obs(1, t0, combat=False, route_visible=True)}
        mon._start_fallback_plan(
            snap=snap, now_ns=t0, current_yaw=297.0, depth=None,
            stable_m=250, marker_y=0.5, overhead_mode=False, trap_reason='bump_loop',
        )
        self.assertIsNotNone(mon.plan)
        self.assertNotEqual(mon.plan.source, 'affordance')

        # 2. Affordance walk heading within +-55 deg of active locked_door_bypass yaw is also skipped.
        mon2 = SubgoalMonitor(FakeCard())
        mon2._locked_bypass_yaw = 10.0
        mon2._locked_bypass_until_ns = t0 + 20_000_000_000
        aff2 = SimpleNamespace(t_ns=t0, best_walk_deg=45.0, best_walk_score=0.95, best_climb_deg=None, best_climb_score=0.0)
        mon2._start_fallback_plan(
            snap={'affordance': aff2, 'obs': _obs(2, t0, combat=False, route_visible=True)},
            now_ns=t0, current_yaw=0.0, depth=None,
            stable_m=45, marker_y=0.5, overhead_mode=False, trap_reason='locked_door_bypass',
        )
        self.assertIsNotNone(mon2.plan)
        self.assertNotEqual(mon2.plan.source, 'affordance')

    def test_v611_chain_overhead_handback_and_skill_check_noise_filter(self):
        from agent.runtime.mission_leaves import _usable_text
        from agent.runtime.subgoal_leaves import SubgoalMonitor, SubgoalPlan, ROUTE_RETURN_STREAK

        mon = SubgoalMonitor(FakeCard())
        events = []
        mon._emit = lambda src, kind, data: events.append((src, kind, dict(data)))
        t0 = 60_000_000_000
        # Superseded overhead child plan starting at 40m after chain visited 25m hands back once distance drifts to 50m (>= 25+20).
        mon._chain_min_dist_m = 25
        mon.plan = SubgoalPlan(
            subgoal_id=19, goal_kind='climb_stairs', target_world_yaw=138.0,
            created_ns=t0 - 1_500_000_000, commit_until_ns=t0 + 8_500_000_000,
            climb_taps=0, crouch=False, source='vlm', reason='stairs',
            start_dist_m=40, start_marker_y=0.35, overhead_mode=True,
        )
        mon._unfolded_route_streak = ROUTE_RETURN_STREAK
        mon._check_active_plan({}, t0, 138.0, {'route_visible': True, 'route_reach_px': 70.0}, None, 50, 0.35)
        self.assertIsNone(mon.plan)
        self.assertTrue(any(k == 'subgoal_end' and d.get('result') == 'route_restored' for _, k, d in events))

        # Noisy fraction '9/95' OCR garbage must NOT write locked_door_event, while garbled 'fimegpen 4/12' DOES.
        bb = Blackboard()
        act = _Act(0)
        cfg = {'semantic': True, 'roi': 'prompt', 'control': 'advance'}
        ctx_n = _ctx(FakeCard(), bb, act, t0)
        self.assertIsNone(_usable_text(ctx_n, cfg, {'text': '9/95 maman ahiig sih niel em en by'}))
        self.assertIsNone(bb.get('locked_door_event'))
        ctx_r = _ctx(FakeCard(), bb, act, t0 + 3_000_000_000)
        self.assertIsNone(_usable_text(ctx_r, cfg, {'text': 'f ae fimegpen 4/12 rae'}))
        self.assertIsNotNone(bb.get('locked_door_event'))

    def test_v612_stair_parkour_downgrade_and_take_control_trap(self):
        from agent.perception.prompt_classifier import classify_prompt
        from agent.runtime.subgoal_leaves import SubgoalMonitor

        # 1. Ambient 'Take control' (including OCR typo 'take contro!') is rejected unless quest requests it.
        for noisy in ('(f] (@ | take contro! w4/5', '[F] Take control', 'f take contro w45'):
            self.assertFalse(classify_prompt(noisy, quest_text='Head to the hotel.').allow_press)
        self.assertTrue(classify_prompt('[F] Take control', quest_text='Take control of the turret.').allow_press)
        self.assertTrue(classify_prompt('[F] Take keycard', quest_text='Head to the hotel.').allow_press)

        # 2. VLM parkour_climb targeting stairs/ramp under low headroom downgrades to walk-up climb_stairs (climb_taps=0).
        replies = [SimpleNamespace(
            ticket=1, kind='subgoal_v4', ok=True, ms=120.0, error='',
            data={
                'goal_kind': 'parkour_climb', 'target_x': 0.5,
                'commit_s': 8, 'climb_taps': 2, 'crouch': False,
                'reason': 'climb stairs to upper level',
            },
        )]
        adv = SimpleNamespace(
            poll=lambda: replies.pop(0) if replies else None,
            busy=lambda: False,
        )
        mon = SubgoalMonitor(FakeCard(), advisor=adv)
        t0 = 70_000_000_000
        mon._pending_ticket = 1
        mon._pending_req_yaw = 200.0
        mon._pending_req_hfov = 80.0
        mon._pending_req_overhead = True
        mon._pending_req_was_trapped = True
        mon._pending_req_had_plan = True
        mon._pending_req_hazard_front = True  # would otherwise trip _climb_low_headroom veto
        mon._poll_vlm({'obs': _obs(1, t0, combat=False, route_visible=True)}, t0, 200.0, None, is_trapped=True)
        self.assertIsNotNone(mon.plan)
        self.assertEqual(mon.plan.goal_kind, 'climb_stairs')
        self.assertEqual(mon.plan.climb_taps, 0)
        self.assertFalse(mon.memory.is_blocked(200.0, t0 + 100_000_000))


if __name__ == '__main__':
    unittest.main()
