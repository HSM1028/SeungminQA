"""Comprehensive unit tests for arch-v5.0 -> v5.7 (Cyberpunk 2077 understanding & natural play).

Verifies:
  - v5.0 VisionBus (mock encoder + micro-head dispatch + lazy init) & low-headroom ceiling guard
  - v5.1 SpatialAffordanceHead feature extraction, 16-col summary, save/load, promotion gate, and SubgoalMonitor wiring
  - v5.2 SmoothMotor exact-sum S-curve invariance, velocity ramp/damping, move-while-turning, corner slide
  - v5.3 PromptClassifier (mission_interact / dialogue / locked / vehicle_trap / quest-vehicle override) + LockedPromptMemory
  - v5.4 VisualEnemyAim (strict=True v38 load when present + Tier-3 aim-only bridge: NEVER fires!)
  - v5.5 MissionAds (mouse_right engage/release verified against REAL input_watchdog.Watch!), tactical reload, per-slot recoil EMA
  - v5.6 TemporalStuckHead (save/load + real stuck_head_v5.pt check when present + emergency VLM gate + outcome-verified distiller)
  - v5.7 NaturalnessScorecard + objective-change SubgoalMonitor reset + video.py 16-col heatmap overlay
"""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from agent.bt import TickContext
from agent.contracts import Blackboard, Frame, Observation, Status
from agent.control.smooth_motor import (
    SmoothLookState,
    corner_slide_direction,
    plan_scurve_units,
    send_smooth_look,
    smooth_turn_step_deg,
)
from agent.eval.distill_affordance_v5 import mine_verified_session_samples
from agent.eval.train_affordance_v5 import (
    _dense_depth_supervision,
    check_promotion_gate,
    draw_column_ruler,
    sanitize_teacher_labels,
)
from agent.metrics.naturalness_score import score_events
from agent.perception.affordance_head import (
    SpatialAffordanceHead,
    compute_auroc,
    extract_depth_col_features,
    extract_dino_col_bands,
    make_affordance_module,
    summarize_affordance,
)
from agent.perception.prompt_classifier import LockedPromptMemory, classify_prompt, roi_red_locked
from agent.perception.stuck_head import (
    STEP_DIM,
    StuckWindowTracker,
    TemporalStuckHead,
    encode_step,
    make_stuck_module,
)
from agent.perception.vision_bus import VisionBus, default_models_dir, merge_lora_checkpoint
from agent.perception.visual_enemy_aim import SpatialEnemyAimHead, _make_spatial_aim_module
from agent.report.video import _HudState, _draw_overlay
from agent.runtime.mission_ads import ads_active, ads_clause, ads_engage, ads_guard, ads_look_scale, ads_release
from agent.runtime.mission_combat import EngageEnemy, track_visual_aim, visual_aim_ready
from agent.runtime.mission_firehold import fire_hold_guard
from agent.runtime.mission_leaves import PressPrompt, prompt_cue_near, prompt_usable
from agent.runtime.mission_weapon import reload_ready
from agent.runtime.subgoal_leaves import ExecuteSubgoal, SubgoalMonitor
from agent.spikes.input_watchdog import Watch
from agent.tests.test_mission_combat import FakeCard, Rig
from agent.tests.test_mission_firehold import HoldRig, hold_card
from agent.tests.test_v4_subgoal import FakeAdvisor, FakeClock, FakeFrameSource, SimGame, _img
from agent.timeline.bus import TimelineBus
from agent.timeline.schema import make_event, validate_event
from agent.world.gamecard import GameCard, validate_card
from agent.world.subgoal_memory import DepthSectors, depth_open_sectors


class V5VisionAndAffordanceTest(unittest.TestCase):
    def test_lora_merge_exact_math_and_vision_bus_step(self) -> None:
        import torch
        import torch.nn as nn

        base_lin = nn.Linear(8, 12, bias=False)
        with torch.no_grad():
            base_lin.weight.copy_(torch.eye(12, 8))
        orig_w = base_lin.weight.detach().clone()
        la = torch.randn(4, 8)
        lb = torch.randn(12, 4)
        mod = nn.Module()
        mod.qkv = base_lin
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'test.lora.pt'
            torch.save({
                'format': 'local_vision_lora_v1',
                'config': {'rank': 4, 'alpha': 8.0, 'layers': {'qkv': {'rank': 4, 'alpha': 8.0}}},
                'state_dict': {'qkv.lora_A': la, 'qkv.lora_B': lb},
            }, p)
            info = merge_lora_checkpoint(mod, p)
        self.assertEqual(info['merged_layers'], 1)
        expected = orig_w + (lb @ la) * (8.0 / 4.0)
        self.assertTrue(torch.allclose(mod.qkv.weight, expected, atol=1e-5))

        # VisionBus runs synchronous step_once with fake encoder & attached CPU micro-heads
        clock = FakeClock()
        class _StaticFrameSource:
            def __init__(self, img):
                self.fid = 1
                self.img = img
            def latest(self):
                return Frame(self.fid, clock(), self.img)
        src = _StaticFrameSource(_img(80))
        bb = Blackboard({'view': {'t_ns': clock(), 'grid': [[0.4] * 16 for _ in range(9)], 'hfov_deg': 80.0}})
        def fake_enc(crop):
            return {
                'cls': np.ones((1, 384), dtype=np.float32) / np.sqrt(384.0),
                'patches': np.zeros((1, 16, 16, 384), dtype=np.float16),
            }
        bus = VisionBus(src, bb, clock=clock, encoder_fn=fake_enc, adapter_tag='unit_test')
        bus._aff_head = SpatialAffordanceHead(net=make_affordance_module(), device='cpu')
        bus._aim_head = SpatialEnemyAimHead(net=_make_spatial_aim_module(), device='cpu')
        self.assertTrue(bus.step_once())
        self.assertFalse(bus.step_once())  # same frame_id skipped
        src.fid = 2
        clock.advance(1500)  # stale view (>1000ms) falls back to vision-only depth=None cleanly
        self.assertTrue(bus.step_once())
        self.assertEqual(bb.get('vision').cls_vec.shape, (384,))
        self.assertEqual(bb.get('affordance').probs.shape, (16, 4))
        self.assertIn('prob', bb.get('visual_aim'))

    def test_affordance_features_summary_roundtrip_and_gate(self) -> None:
        patches = np.random.RandomState(0).randn(16, 16, 384).astype(np.float16)
        bands = extract_dino_col_bands(patches)
        self.assertEqual(bands.shape, (16, 3, 384))
        dc_none = extract_depth_col_features(None)
        self.assertEqual(dc_none.shape, (16, 24))
        self.assertEqual(float(dc_none.sum()), 0.0)
        grid = np.full((9, 16), 0.3, dtype=np.float32)
        grid[0:2, 6:10] = 1.2
        dc = extract_depth_col_features(grid)
        self.assertGreater(float(dc[7, 23]), float(dc[1, 23]))  # ceiling closeness higher at center

        # DepthSectors exposes ceiling_close cleanly
        ds = depth_open_sectors({'grid': grid.tolist(), 'hfov_deg': 80.0})
        assert ds is not None
        self.assertGreaterEqual(ds.ceiling_close, 1.1)

        probs = np.zeros((16, 4), dtype=np.float32)
        probs[2:5, 1] = 0.90   # clear climb step on left
        probs[6:10, 3] = 0.85  # low headroom hazard at center
        probs[12:15, 0] = 0.88 # open passage on right
        amap = summarize_affordance(probs, t_ns=100, hfov_deg=80.0)
        self.assertTrue(amap.hazard_front)
        assert amap.best_climb_deg is not None and amap.best_climb_deg < -15.0
        assert amap.best_walk_deg is not None and amap.best_walk_deg > 15.0

        head = SpatialAffordanceHead(net=make_affordance_module(), device='cpu', metadata={'tag': 'rt'})
        with tempfile.TemporaryDirectory() as td:
            p = head.save(Path(td) / 'aff.pt')
            reloaded = SpatialAffordanceHead.load(p, device='cpu')
        self.assertEqual(reloaded.metadata['tag'], 'rt')
        self.assertEqual(reloaded.predict(patches, grid).probs.shape, (16, 4))

        # Pure-NumPy AUROC & promotion non-regression gate
        self.assertAlmostEqual(compute_auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]), 1.0)
        # v5.8: ruler padding never alters width, adds 2*bar_h height; sanitizer isolates open∩trap overlaps
        ruled = draw_column_ruler(np.zeros((100, 160, 3), dtype=np.uint8), bar_h=20)
        self.assertEqual(ruled.shape, (140, 160, 3))
        cln, ign = sanitize_teacher_labels({
            'open_cols': [4, 5, 6, 99],
            'climb_cols': [10, 11],
            'trap_cols': [6, 7, 11],
            'low_headroom_cols': [-1, 0, 1],
        })
        self.assertEqual(cln['open_cols'], [4, 5])
        self.assertEqual(cln['climb_cols'], [10])
        self.assertEqual(cln['trap_cols'], [7])
        self.assertEqual(cln['low_headroom_cols'], [0, 1])
        self.assertEqual(ign['open_cols'], {6})
        self.assertEqual(ign['climb_cols'], {11})
        # v5.8: smooth perspective flat floor MUST NOT be stamped as climb_step=1!
        flat_floor = np.tile(np.linspace(0.15, 0.85, 9, dtype=np.float32)[:, None], (1, 16))
        fy, fm = _dense_depth_supervision(flat_floor)
        self.assertEqual(int(((fy[:, 1] > 0.5) & (fm[:, 1] > 0.0)).sum()), 0)
        # Sharp non-linear waist/chest vertical ledge still triggers conservative positive
        ledge = np.full((9, 16), 0.25, dtype=np.float32)
        ledge[4:9, 7:9] = 0.68
        ly, lm = _dense_depth_supervision(ledge)
        self.assertTrue(bool((ly[7:9, 1] > 0.5).all() and (lm[7:9, 1] > 0.0).all()))
        good_rep = {
            'holdout_fused': {
                'mean_auroc': 0.91, 'mean_f1': 0.80,
                'per_channel': {
                    'open_passage': {'auroc': 0.92}, 'climb_step': {'auroc': 0.88}, 'closed_trap': {'auroc': 0.90},
                },
                'peak_col_mae': {'climb_step': 0.9},
            },
            'holdout_vision_only': {'mean_auroc': 0.84},
        }
        self.assertEqual(check_promotion_gate(good_rep)[0], True)
        worse_rep = json.loads(json.dumps(good_rep))
        worse_rep['holdout_fused']['mean_auroc'] = 0.86
        self.assertFalse(check_promotion_gate(worse_rep, prev_report=good_rep)[0])

    def test_real_checkpoints_load_strict_when_present(self) -> None:
        mdir = default_models_dir('cyberpunk2077')
        if (mdir / 'visual_enemy_aim_v38.pt').is_file():
            aim = SpatialEnemyAimHead.load(mdir / 'visual_enemy_aim_v38.pt', device='cpu')
            out = aim.predict(np.zeros((16, 16, 384), dtype=np.float32))
            self.assertTrue(0.0 <= out['prob'] <= 1.0)
        if (mdir / 'affordance_head_v5.pt').is_file():
            aff = SpatialAffordanceHead.load(mdir / 'affordance_head_v5.pt', device='cpu')
            out = aff.predict(np.zeros((16, 16, 384), dtype=np.float32), None)
            self.assertEqual(out.probs.shape, (16, 4))
        if (mdir / 'stuck_head_v5.pt').is_file():
            stk = TemporalStuckHead.load(mdir / 'stuck_head_v5.pt')
            p = stk.predict(np.zeros((20, STEP_DIM), dtype=np.float32))
            self.assertTrue(0.0 <= p.p_stuck_physical <= 1.0)


class V5MotorPromptAndSubgoalTest(unittest.TestCase):
    def _card(self) -> GameCard:
        cp_path = Path(__file__).resolve().parents[2] / 'games' / 'cyberpunk2077' / 'gamecard.json'
        return GameCard.from_dict(json.loads(cp_path.read_text(encoding='utf-8')))

    def test_smooth_motor_exact_sum_and_ramp(self) -> None:
        for val in (0, 1, -1, 150, -240, 501, -999, 1137, -1411):
            chunks = plan_scurve_units(val, max_chunk=240, max_parts=4)
            self.assertEqual(sum(chunks), val)
        st = SmoothLookState()
        s1 = smooth_turn_step_deg(90.0, st, dt_ms=100.0, max_vel_deg=28.0, max_accel_deg=14.0)
        s2 = smooth_turn_step_deg(76.0, st, dt_ms=100.0, max_vel_deg=28.0, max_accel_deg=14.0)
        self.assertGreater(s2, s1)
        self.assertLessEqual(s2, 28.0 + 1e-6)
        # P1-8: long dt_ms gap must never exceed max_vel_deg per tick
        s_gap = smooth_turn_step_deg(120.0, SmoothLookState(), dt_ms=500.0, max_vel_deg=28.0, max_accel_deg=14.0)
        self.assertLessEqual(s_gap, 28.0 + 1e-6)
        self.assertEqual(corner_slide_direction(0.20, 0.72), 'right')
        self.assertEqual(corner_slide_direction(0.75, 0.25), 'left')
        self.assertIsNone(corner_slide_direction(0.50, 0.55))

        clock = FakeClock()
        sim = SimGame(clock)
        sent = send_smooth_look(sim, 713, dy=0, max_chunk=240, max_parts=4)
        self.assertEqual(sent, 713)
        self.assertEqual(sum(i.dx for i in sim.intents), 713)

    def test_prompt_classifier_and_locked_memory(self) -> None:
        self.assertTrue(classify_prompt('[F] Open').allow_press)
        self.assertEqual(classify_prompt('[F] Jack In').category, 'mission_interact')
        self.assertEqual(classify_prompt('[F] Call Elevator').category, 'mission_interact')
        self.assertEqual(classify_prompt('[F] Continue conversation').category, 'dialogue_choice')
        self.assertFalse(classify_prompt('[BODY 10] Force Open').allow_press)
        self.assertEqual(classify_prompt('Locked (Unpowered)').category, 'locked_or_blocked')
        self.assertFalse(classify_prompt('[F] Ride', quest_text='Find the van in the lobby.').allow_press)
        self.assertTrue(classify_prompt('[F] Drive', quest_text='Drive to the garage.').allow_press)
        self.assertFalse(classify_prompt('[F] Open', red_locked_hint=True).allow_press)
        # P1-6: word boundaries & compound nouns must not false-block valid prompts
        self.assertTrue(classify_prompt('[F] Override').allow_press)
        self.assertEqual(classify_prompt('[F] Override').category, 'mission_interact')
        self.assertTrue(classify_prompt('[F] Take Hard Drive').allow_press)
        self.assertEqual(classify_prompt('[F] Take Hard Drive').category, 'mission_interact')
        self.assertTrue(classify_prompt('[F] Pick Up Body').allow_press)
        self.assertEqual(classify_prompt('[F] Pick Up Body').category, 'mission_interact')

        red_img = np.zeros((20, 40, 3), dtype=np.uint8)
        red_img[:, :15, 0] = 230
        self.assertTrue(roi_red_locked(red_img))

        mem = LockedPromptMemory(ttl_ms=60_000.0)
        v1 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        v2 = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        mem.mark_locked(90.0, 0, label='locked', cls_vec=v1)
        self.assertTrue(mem.is_locked(95.0, 10_000_000_000, cls_vec=v1))
        self.assertFalse(mem.is_locked(95.0, 10_000_000_000, cls_vec=v2))  # different room -> not blocked!

        # Semantic prompt_usable integrates cleanly with mission_leaves
        card = self._card()
        bb = Blackboard({})
        events = []
        sim = SimGame(FakeClock())
        belief = SimpleNamespace(state_class='gameplay', version=1)
        obs = Observation(1000, 1, 'gameplay', 0.9, {'combat': False})
        ctx_open = TickContext(bb, {'belief': belief, 'obs': obs, 'text': {'prompt': {'text': '[F] Jack In', 't_ns': 1000}},
                                    'objective': {'text': 'Find the van in the lobby.'}}, 1000, sim,
                               lambda s, k, d: events.append((s, k, d)), {'card': card})
        self.assertTrue(prompt_usable(ctx_open))
        ctx_lock = TickContext(bb, {'belief': belief, 'obs': obs, 'text': {'prompt': {'text': 'Locked [TECH 12]', 't_ns': 1000}},
                                    'objective': {'text': 'Find the van in the lobby.'}}, 1000, sim,
                               lambda s, k, d: events.append((s, k, d)), {'card': card})
        self.assertFalse(prompt_usable(ctx_lock))
        self.assertEqual(sum(1 for _, k, _ in events if k == 'prompt_locked_skip'), 1)
        # P1-6: repeated check at the same yaw/scene must NOT spam prompt_locked_skip
        self.assertFalse(prompt_usable(ctx_lock))
        self.assertEqual(sum(1 for _, k, _ in events if k == 'prompt_locked_skip'), 1)

        # P1-6: prompt_cue_near blocked when fresh OCR says locked_or_blocked
        obs_cue = Observation(1000, 1, 'gameplay', 0.9, {'combat': False, 'prompt_cue': True, 'prompt_cue_x': 0.5, 'prompt_cue_y': 0.5})
        ctx_cue = TickContext(
            Blackboard({}),
            {
                'belief': belief, 'obs': obs_cue,
                'objective_dist': {'stable_m': 2},
                'text': {'prompt': {'text': 'Locked [TECH 12]', 't_ns': 1000}},
                'objective': {'text': 'Find the van.'},
            },
            1000, sim, lambda *a: None, {'card': card},
        )
        self.assertFalse(prompt_cue_near(ctx_cue))

        # P1-6: PressPrompt on mission_interact must NOT set talk_pressed_ns (no 10s TalkHold freeze),
        # while dialogue_choice MUST set talk_pressed_ns.
        for label, expect_talk in (('[F] Jack In', False), ('[F] Talk', True)):
            pbb = Blackboard({})
            pclk = FakeClock()
            psim = SimGame(pclk)
            pp = PressPrompt()
            pobs = Observation(pclk(), 1, 'gameplay', 0.9, {'combat': False})
            pp.start(TickContext(pbb, {'belief': belief, 'obs': pobs}, pclk(), psim, lambda *a: None, {'card': card}))
            pclk.advance(100)
            psnap = {
                'belief': belief,
                'obs': Observation(pclk(), 2, 'gameplay', 0.9, {'combat': False}),
                'text': {'prompt': {'text': label, 't_ns': pclk()}},
                'objective': {'text': 'Inspect area.'},
            }
            pp.tick(TickContext(pbb, psnap, pclk(), psim, lambda *a: None, {'card': card}))
            if expect_talk:
                self.assertIsNotNone(pbb.get('talk_pressed_ns'), label)
            else:
                self.assertIsNone(pbb.get('talk_pressed_ns'), label)

    def test_subgoal_affordance_emergency_vlm_headroom_and_objective_reset(self) -> None:
        card = self._card()
        clock = FakeClock()
        adv = FakeAdvisor()
        src = FakeFrameSource(clock, _img(30))
        mon = SubgoalMonitor(card, advisor=adv, frame_source=src)
        bb = Blackboard({})
        belief = SimpleNamespace(state_class='gameplay', version=1)
        obs = Observation(clock(), 1, 'gameplay', 0.9, {'marker_seen': False, 'route_visible': False})

        probs = np.zeros((16, 4), dtype=np.float32)
        probs[11:14, 0] = 0.92
        amap = summarize_affordance(probs, t_ns=clock(), hfov_deg=80.0)
        snap = {'belief': belief, 'obs': obs, 'affordance': amap, 'objective': {'id': 1, 'text': 'Find van'}}
        plan = mon._start_fallback_plan(
            snap=snap, now_ns=clock(), current_yaw=0.0, depth=None,
            stable_m=15, marker_y=0.4, overhead_mode=False, trap_reason='test',
        )
        self.assertEqual(plan.source, 'affordance')
        self.assertEqual(plan.goal_kind, 'walk_through_exit')

        # Emergency VLM mode skips slow VLM calls while affordance is confident and unblocked
        with mock.patch.dict(os.environ, {'QA_VLM_MODE': 'emergency'}):
            mon._maybe_request_vlm(
                snap=snap, now_ns=clock(), current_yaw=0.0, depth=None,
                stable_m=15, marker_y=0.4, overhead_mode=False, trap_reason='test',
            )
            self.assertEqual(len(adv.requests), 0)

        # Low-headroom backstep triggers without pressing space when pinched under overhead ceiling beam
        sim = SimGame(clock)
        mon._activate_plan(
            goal_kind='parkour_climb', target_world_yaw=0.0, commit_s=8,
            climb_taps=2, crouch=False, source='affordance', reason='test_ceil',
            now_ns=clock(), snap=snap, stable_m=10, marker_y=0.2, overhead_mode=True,
        )
        act = ExecuteSubgoal()
        ceil_grid = [[1.3] * 16, [1.2] * 16] + [[0.4] * 16 for _ in range(7)]
        ctx = TickContext(bb, {'belief': belief, 'obs': obs, 'blocked': True, 'view': {'grid': ceil_grid, 'hfov_deg': 80.0}},
                          clock(), sim, lambda *a: None, {'card': card, 'subgoal_monitor': mon})
        act.start(ctx)
        act._blocked_ms = 500.0
        clock.advance(100)
        act.tick(TickContext(bb, {'belief': belief, 'obs': obs, 'blocked': True, 'view': {'grid': ceil_grid, 'hfov_deg': 80.0}},
                             clock(), sim, lambda *a: None, {'card': card, 'subgoal_monitor': mon}))
        self.assertTrue(any(i.kind == 'hold' and i.key == 's' for i in sim.intents))
        self.assertFalse(any(i.key == 'space' for i in sim.intents))

        # P0-3: halt() outside gameplay MUST NOT emit explicit 's' release intent (Watchdog rule)
        w = Watch()
        self.assertIsNone(w.feed({'t_ns': 0, 'kind': 'belief_change', 'data': {'from': 'unknown', 'to': 'gameplay'}}))
        self.assertIsNone(w.feed({'t_ns': 50_000_000, 'kind': 'intent', 'data': {'kind': 'hold', 'key': 's', 'ms': 280, 'tag': 'subgoal'}}))
        sim.intents.clear()
        act._backstep_rem_ms = 200.0
        pause_belief = SimpleNamespace(state_class='pause', version=2)
        pause_obs = Observation(clock(), 2, 'pause', 0.95, {})
        self.assertIsNone(w.feed({'t_ns': 100_000_000, 'kind': 'belief_change', 'data': {'from': 'gameplay', 'to': 'pause'}}))
        act.halt(TickContext(bb, {'belief': pause_belief, 'obs': pause_obs}, clock(), sim, lambda *a: None, {'card': card, 'subgoal_monitor': mon}))
        self.assertFalse(any(i.kind == 'release' and i.key == 's' for i in sim.intents))
        for it in sim.intents:
            self.assertIsNone(w.feed({'t_ns': 100_000_000, 'kind': 'intent', 'data': {'kind': it.kind, 'key': it.key, 'ms': it.ms, 'tag': it.tag}}))

        # Objective ID transition clears stale blacklists and turn_search_streak
        mon.memory.mark_failed(45.0, clock())
        mon._turn_search_streak = 3
        mon.update(snap, clock(), bb, look_total=0)
        snap2 = {'belief': belief, 'obs': obs, 'objective': {'id': 2, 'text': 'Connect to the van'}}
        clock.advance(200)
        mon.update(snap2, clock(), bb, look_total=0)
        self.assertFalse(mon.memory.is_blocked(45.0, clock()))
        self.assertEqual(mon._turn_search_streak, 0)

        # v5.8: ExecuteSubgoal reads top-level motion_stalled & fresh stuck_v5 (ignoring false_freeze)
        # and nudges steering away from aff.trap_front during walk_through_exit.
        sim2 = SimGame(clock)
        mon._activate_plan(
            goal_kind='walk_through_exit', target_world_yaw=0.0, commit_s=8,
            climb_taps=0, crouch=False, source='affordance', reason='test_v58',
            now_ns=clock(), snap=snap, stable_m=15, marker_y=0.4, overhead_mode=False,
        )
        act2 = ExecuteSubgoal()
        act2.start(TickContext(bb, {'belief': belief, 'obs': obs}, clock(), sim2, lambda *a: None, {'card': card, 'subgoal_monitor': mon}))
        clock.advance(100)
        act2.tick(TickContext(bb, {'belief': belief, 'obs': obs, 'motion_stalled': True}, clock(), sim2, lambda *a: None, {'card': card, 'subgoal_monitor': mon}))
        self.assertGreater(act2._blocked_ms, 0.0)
        act2._blocked_ms = 0.0
        clock.advance(100)
        # False freeze (p_false_freeze=0.9) MUST NOT count as physically_blocked
        sv_ff = {'t_ns': clock(), 'p_stuck': 0.80, 'p_false_freeze': 0.90, 'streak_ms': 2000.0}
        act2.tick(TickContext(bb, {'belief': belief, 'obs': obs, 'stuck_v5': sv_ff}, clock(), sim2, lambda *a: None, {'card': card, 'subgoal_monitor': mon}))
        self.assertEqual(act2._blocked_ms, 0.0)
        clock.advance(100)
        # True sustained stuck_v5 MUST increment _blocked_ms
        sv_ok = {'t_ns': clock(), 'p_stuck': 0.80, 'p_false_freeze': 0.05, 'streak_ms': 1800.0}
        act2.tick(TickContext(bb, {'belief': belief, 'obs': obs, 'stuck_v5': sv_ok}, clock(), sim2, lambda *a: None, {'card': card, 'subgoal_monitor': mon}))
        self.assertGreater(act2._blocked_ms, 0.0)
        # Emergency VLM mode MUST escalate (not suppress) while stuck_v5 is active
        with mock.patch.dict(os.environ, {'QA_VLM_MODE': 'emergency'}):
            adv_em = FakeAdvisor()
            mon_em = SubgoalMonitor(card, advisor=adv_em, frame_source=src)
            amap_em = summarize_affordance(probs, t_ns=clock(), hfov_deg=80.0)
            mon_em._maybe_request_vlm(
                snap={'belief': belief, 'obs': obs, 'affordance': amap_em, 'stuck_v5': sv_ok},
                now_ns=clock(), current_yaw=0.0, depth=None,
                stable_m=15, marker_y=0.4, overhead_mode=False, trap_reason='test_stuck',
            )
            self.assertEqual(len(adv_em.requests), 1)
        # trap_front with open passage on right nudges dx > 0
        tp = np.zeros((16, 4), dtype=np.float32)
        tp[6:10, 2] = 0.92   # trap at center
        tp[12:15, 0] = 0.90  # genuine open gap on right
        sim2.intents.clear()
        clock.advance(100)
        act2.tick(TickContext(
            bb, {'belief': belief, 'obs': obs, 'affordance': summarize_affordance(tp, t_ns=clock(), hfov_deg=80.0)},
            clock(), sim2, lambda *a: None, {'card': card, 'subgoal_monitor': mon},
        ))
        self.assertTrue(any(i.kind == 'move' and i.dx > 0 for i in sim2.intents))


class V5CombatStuckAndShowcaseTest(unittest.TestCase):
    def test_ads_guard_passes_real_input_watchdog(self) -> None:
        card = FakeCard(ads={'enabled': True, 'key': 'mouse_right', 'min_dist_m': 6.0,
                             'release_dist_m': 4.2, 'align_deg': 16.0, 'turn_scale': 0.65, 'pitch_scale': 0.70})
        # P0-2: lease_ms is capped to <=280ms and gamecard validation rejects >280ms
        self.assertEqual(ads_clause({'ads': {'lease_ms': 999}})['lease_ms'], 280)
        cp_path = Path(__file__).resolve().parents[2] / 'games' / 'cyberpunk2077' / 'gamecard.json'
        bad_card = json.loads(cp_path.read_text(encoding='utf-8'))
        bad_card['mission']['combat']['ads']['lease_ms'] = 350
        self.assertTrue(any('lease_ms' in e for e in validate_card(bad_card)))

        rig = Rig(card)
        watch = Watch()
        def feed_ev(kind, data, t_ns):
            err = watch.feed({'kind': kind, 'data': data, 't_ns': t_ns})
            self.assertIsNone(err, f'Watchdog violation: {err}')

        feed_ev('belief_change', {'from': 'unknown', 'to': 'gameplay'}, 0)
        feed_ev('combat_start', {}, 10_000_000)
        rig.observe(100, combat=True, enemy_seen=True, enemy_yaw=4.0, enemy_pitch=0.0, hp=180, weapon_class='pistol')
        # No depth -> blind ADS refused
        self.assertFalse(ads_engage(rig.make_ctx(), yaw_deg=4.0, aligned_ok=True))
        # Stale view -> ADS refused
        rig.bb.set('threat_dist_m', 12.0)
        rig.bb.set('threat_dist_band', 'mid')
        rig.bb.set('view', {'t_ns': rig.make_ctx().now_ns - 2_000_000_000})
        self.assertFalse(ads_engage(rig.make_ctx(), yaw_deg=4.0, aligned_ok=True))
        # Fresh view + top-level DepthPerception keys -> ADS engages cleanly
        rig.bb.set('view', {'t_ns': rig.make_ctx().now_ns})
        ctx = rig.make_ctx()
        self.assertTrue(ads_engage(ctx, yaw_deg=4.0, aligned_ok=True))
        self.assertTrue(ads_active(ctx))
        self.assertEqual(ads_look_scale(ctx), (0.65, 0.70))
        for it in rig.sent:
            feed_ev('intent', {'kind': it.kind, 'key': it.key, 'ms': it.ms, 'tag': it.tag}, ctx.now_ns)
        rig.sent.clear()

        # Combat drops -> ads_guard releases IMMEDIATELY (100ms << 500ms watchdog limit!)
        rig.observe(100, combat=False, enemy_seen=False, hp=180)
        ctx2 = rig.make_ctx()
        feed_ev('combat_end', {}, ctx2.now_ns)
        self.assertIs(ads_guard(ctx2), Status.FAILURE)
        self.assertFalse(ads_active(ctx2))
        self.assertTrue(any(i.kind == 'release' and i.key == 'mouse_right' for i in rig.sent))
        for it in rig.sent:
            feed_ev('intent', {'kind': it.kind, 'key': it.key, 'ms': it.ms, 'tag': it.tag}, ctx2.now_ns)
        feed_ev('session_end', {}, ctx2.now_ns + 100_000_000)

        # P0-2: EngageEnemy.halt() releases mouse_right even when interrupted mid-combat
        rig2 = Rig(card)
        rig2.observe(100, combat=True, enemy_seen=True, enemy_yaw=4.0, enemy_pitch=0.0, hp=180, weapon_class='pistol')
        rig2.bb.set('threat_dist_m', 12.0)
        rig2.bb.set('threat_dist_band', 'mid')
        rig2.bb.set('view', {'t_ns': rig2.make_ctx().now_ns})
        eng = EngageEnemy()
        eng.start(rig2.make_ctx())
        eng.tick(rig2.make_ctx())
        self.assertTrue(ads_active(rig2.make_ctx()))
        rig2.sent.clear()
        eng.halt(rig2.make_ctx())
        self.assertFalse(ads_active(rig2.make_ctx()))
        self.assertTrue(any(i.kind == 'release' and i.key == 'mouse_right' for i in rig2.sent))

    def test_visual_aim_tier3_is_strictly_aim_only_and_tactical_reload_and_recoil_ema(self) -> None:
        # Tier-3 visual aim bridges dropped HUD marker without EVER firing (using real bb['combat_seen_ns'])
        card = FakeCard(align_deg=5, max_pitch_deg=3.0, keep_pitch_in_combat=True, pitch_scale=1.0,
                        visual_aim={'enabled': True, 'min_prob': 0.72, 'streak': 2, 'max_age_ms': 500, 'bridge_ms': 1500})
        rig = Rig(card)
        rig.observe(100, combat=True, enemy_seen=False, enemy_chevron=False, hp=150)
        rig.bb.set('combat_seen_ns', rig.make_ctx().now_ns - 300_000_000)
        rig.bb.set('visual_aim', {'t_ns': rig.make_ctx().now_ns, 'frame_id': 1, 'prob': 0.85, 'yaw_deg': 14.0, 'pitch_deg': 10.0})
        self.assertFalse(visual_aim_ready(rig.make_ctx()))  # streak 1 < 2
        rig.observe(100, combat=True, enemy_seen=False, enemy_chevron=False, hp=150)
        rig.bb.set('visual_aim', {'t_ns': rig.make_ctx().now_ns, 'frame_id': 2, 'prob': 0.85, 'yaw_deg': 14.0, 'pitch_deg': 10.0})
        self.assertTrue(visual_aim_ready(rig.make_ctx()))
        rig.sent.clear()
        self.assertIs(track_visual_aim(rig.make_ctx()), Status.SUCCESS)
        self.assertTrue(any(i.kind == 'move' and i.dx > 0 for i in rig.sent))
        self.assertFalse(any(i.key == 'mouse_left' for i in rig.sent))  # NEVER fires!
        # P1-2: pitch clamped to max_pitch_deg (3.0 deg * 10 units/deg = 30) & duplicate frame_id rejected
        self.assertLessEqual(sum(abs(i.dy) for i in rig.sent if i.kind == 'move'), 30)
        self.assertFalse(visual_aim_ready(rig.make_ctx()))  # duplicate frame_id 2 blocked
        rig.observe(60, combat=True, enemy_seen=False, enemy_chevron=False, hp=150)  # 60ms < 90ms settle guard
        rig.bb.set('visual_aim', {'t_ns': rig.make_ctx().now_ns, 'frame_id': 3, 'prob': 0.85, 'yaw_deg': 14.0, 'pitch_deg': 0.0})
        self.assertFalse(visual_aim_ready(rig.make_ctx()))
        rig.observe(40, combat=True, enemy_seen=False, enemy_chevron=False, hp=150)  # 100ms >= 90ms settle guard
        rig.bb.set('visual_aim', {'t_ns': rig.make_ctx().now_ns, 'frame_id': 4, 'prob': 0.85, 'yaw_deg': 14.0, 'pitch_deg': 0.0})
        self.assertTrue(visual_aim_ready(rig.make_ctx()))

        # Tactical reload reads mission.combat.tactical_reload (leaving weapon.reload exact 4 keys!)
        rcard = FakeCard(tactical_reload={'frac': 0.35, 'idle_ms': 1500})
        rcard._mission['weapon'] = {'reload': {'key': 'r', 'gap_ms': 3000, 'tap_ms': 80, 'mag_max': 0}}
        rr = Rig(rcard)
        rr.observe(100, combat=False, hp=150, ammo_mag=20, ammo_reserve=100)
        rr.bb.set('ammo_confirmed', {'mag': 20, 'reserve': 100, 't_ns': rr.make_ctx().now_ns})
        self.assertFalse(reload_ready(rr.make_ctx()))  # full mag, records peak=20
        rr.observe(2000, combat=False, hp=150, ammo_mag=6, ammo_reserve=100)
        rr.bb.set('ammo_confirmed', {'mag': 6, 'reserve': 100, 't_ns': rr.make_ctx().now_ns})
        self.assertTrue(reload_ready(rr.make_ctx()))  # 6 <= 7 (35% of 20) out of combat!
        # In-combat tactical reload requires top-level bb['at_cover'] = True
        rr.observe(200, combat=True, hp=150, ammo_mag=6, ammo_reserve=100, reticle_state='white')
        rr.bb.set('ammo_confirmed', {'mag': 6, 'reserve': 100, 't_ns': rr.make_ctx().now_ns})
        rr.bb.set('at_cover', False)
        self.assertFalse(reload_ready(rr.make_ctx()))
        rr.bb.set('at_cover', True)
        self.assertTrue(reload_ready(rr.make_ctx()))

        # fire_hold_guard uses per-slot combat_recoil_ema when populated (100ms * 16 deg/s * 10 units/deg = 16)
        hr = HoldRig(hold_card({'ms': 270, 'gap_ms': 150, 'recoil_deg_per_s': 6.0}, pitch_scale=1.0))
        hr.bb.set('combat_weapon', {'slot': '2'})
        hr.bb.set('combat_recoil_ema', {'2': 16.0})
        hr.start_reticle()
        hr.advance(100)
        hr.see(0, enemy_seen=False)
        hr.sent.clear()
        fire_hold_guard(hr.make_ctx())
        dy_high = sum(i.dy for i in hr.sent if i.kind == 'move')
        self.assertEqual(dy_high, 16)

        # P1-3: Bidirectional online recoil EMA updates only on fire_hold burst & decreases on negative kick
        ecard = hold_card({'ms': 270, 'gap_ms': 150, 'recoil_deg_per_s': 8.0}, pitch_scale=1.0, keep_pitch_in_combat=True)
        er = Rig(ecard)
        er.observe(100, combat=True, enemy_seen=True, enemy_yaw=0.0, enemy_pitch=0.0, hp=150)
        eng = EngageEnemy()
        eng.start(er.make_ctx())
        er.bb.set('combat_weapon', {'slot': '1'})
        er.bb.set('combat_recoil_ema', {'1': 10.0})
        t0 = er.make_ctx().now_ns
        eng._prev_target_obs = (t0, 0.0, 0.0, 0, t0, 0)
        er.observe(150, combat=True, enemy_seen=True, enemy_yaw=0.0, enemy_pitch=-4.0, hp=150)
        er.bb.set('combat_fire_ns', er.make_ctx().now_ns - 50_000_000)
        # Without fire_hold burst -> unchanged
        eng._credit_recoil(er.make_ctx(), 0.0, -4.0)
        self.assertEqual(er.bb.get('combat_recoil_ema')['1'], 10.0)
        # With fire_hold burst & negative kick (-4 deg overcompensation) -> EMA decreases!
        eng._prev_target_obs = (t0, 0.0, 0.0, 0, t0, 0)
        er.bb.set('fire_hold', {'active': True, 'ms': 180})
        eng._credit_recoil(er.make_ctx(), 0.0, -4.0)
        self.assertLess(er.bb.get('combat_recoil_ema')['1'], 10.0)
        self.assertGreaterEqual(er.bb.get('combat_recoil_ema')['1'], 4.0)  # >= 0.5x base (8.0)

    def test_stuck_head_naturalness_score_distiller_and_video_overlay(self) -> None:
        stk = TemporalStuckHead(net=make_stuck_module(), metadata={'stuck_thresh': 0.625})
        with tempfile.TemporaryDirectory() as td:
            p = stk.save(Path(td) / 'stk.pt')
            stk2 = TemporalStuckHead.load(p)
        tracker = StuckWindowTracker(stk2)
        self.assertAlmostEqual(tracker.stuck_thresh, 0.625, places=3)
        self.assertAlmostEqual(StuckWindowTracker(TemporalStuckHead(net=make_stuck_module(), metadata={'stuck_thresh': 0.2})).stuck_thresh, 0.55, places=3)
        for i in range(12):
            pred = tracker.push(encode_step(move_key=True, fwd_key=True, motion=0.001), i * 100_000_000)
        assert pred is not None
        self.assertTrue(0.0 <= pred.p_stuck_physical <= 1.0)

        # Naturalness scorecard penalizes giant snaps & long stationary scan vs smooth run
        smooth_evs = [
            {'t_ns': 0, 'kind': 'belief_change', 'data': {'to': 'gameplay'}},
            {'t_ns': 100_000_000, 'kind': 'intent', 'data': {'kind': 'hold', 'key': 'w'}},
            {'t_ns': 200_000_000, 'kind': 'intent', 'data': {'kind': 'move', 'dx': 190}},
            {'t_ns': 300_000_000, 'kind': 'intent', 'data': {'kind': 'move', 'dx': 190}},
            {'t_ns': 400_000_000, 'kind': 'intent', 'data': {'kind': 'move', 'dx': 190}},
            {'t_ns': 500_000_000, 'kind': 'intent', 'data': {'kind': 'move', 'dx': 190}},
            {'t_ns': 600_000_000, 'kind': 'intent', 'data': {'kind': 'move', 'dx': 190}},
            {'t_ns': 5_000_000_000, 'kind': 'intent', 'data': {'kind': 'release', 'key': 'w'}},
        ]
        choppy_evs = [
            {'t_ns': 0, 'kind': 'belief_change', 'data': {'to': 'gameplay'}},
            {'t_ns': 100_000_000, 'kind': 'subgoal_start', 'data': {'kind': 'turn_search', 'source': 'vlm'}},
            {'t_ns': 200_000_000, 'kind': 'intent', 'data': {'kind': 'move', 'dx': 700}},
            {'t_ns': 300_000_000, 'kind': 'intent', 'data': {'kind': 'move', 'dx': 700}},
            {'t_ns': 400_000_000, 'kind': 'intent', 'data': {'kind': 'move', 'dx': 700}},
            {'t_ns': 500_000_000, 'kind': 'intent', 'data': {'kind': 'move', 'dx': 700}},
            {'t_ns': 600_000_000, 'kind': 'intent', 'data': {'kind': 'move', 'dx': 700}},
            {'t_ns': 5_000_000_000, 'kind': 'subgoal_end', 'data': {'result': 'superseded'}},
        ]
        self.assertGreater(score_events(smooth_evs)['total'], score_events(choppy_evs)['total'] + 30.0)

        # P1-8: splitting a 700-unit snap inside the same 50ms bucket MUST NOT game snap_ge30_ratio
        split_evs = [
            {'t_ns': 0, 'kind': 'belief_change', 'data': {'to': 'gameplay'}},
            {'t_ns': 100_000_000, 'kind': 'intent', 'data': {'kind': 'move', 'dx': 175}},
            {'t_ns': 105_000_000, 'kind': 'intent', 'data': {'kind': 'move', 'dx': 175}},
            {'t_ns': 110_000_000, 'kind': 'intent', 'data': {'kind': 'move', 'dx': 175}},
            {'t_ns': 115_000_000, 'kind': 'intent', 'data': {'kind': 'move', 'dx': 175}},
            {'t_ns': 200_000_000, 'kind': 'objective_start', 'data': {'id': 2}},
            {'t_ns': 300_000_000, 'kind': 'slm_request', 'data': {'id': 1}},
            {'t_ns': 400_000_000, 'kind': 'slm_timeout', 'data': {'id': 1}},
            {'t_ns': 2_000_000_000, 'kind': 'session_end', 'data': {'reason': 'done'}},
        ]
        split_sc = score_events(split_evs)
        self.assertEqual(split_sc['raw']['snap_ge30_ratio'], 1.0)
        self.assertGreaterEqual(split_sc['raw']['quest_changes'], 1)
        self.assertLessEqual(split_sc['raw']['stationary_vlm_wait_s'], 0.2)

        # P0-1: All 9 v5 event kinds validate cleanly through real TimelineBus (invalid == 0)
        v5_kinds = (
            'affordance_hint', 'headroom_backstep', 'mission_phase',
            'vision_bus_ready', 'visual_aim_track', 'ads_start',
            'ads_end', 'prompt_locked_skip', 'stuck_v5_alert',
        )
        t_val = [100]
        def _tclk():
            t_val[0] += 10
            return t_val[0]
        bus = TimelineBus(session='v5_test', clock=_tclk)
        sub = bus.subscribe('v5_test')
        for k in v5_kinds:
            self.assertIsNone(validate_event(make_event(1, 'bt', k, 'v5_test', {})))
            bus.emit('bt', k, {})
        self.assertEqual(bus.invalid, 0)
        self.assertEqual([ev['kind'] for ev in sub.drain()], list(v5_kinds))

        # Holdout sessions are NEVER mined by distiller
        self.assertEqual(mine_verified_session_samples(Path('sqa-hub-mission_v4-20261208-053804')), [])

        # Video overlay renders bottom 16-column affordance bar + ADS/VIS/SG badges cleanly
        hud = _HudState()
        hud.apply({'kind': 'subgoal_start', 'data': {'kind': 'parkour_climb', 'source': 'affordance'}})
        hud.apply({'kind': 'ads_start', 'data': {}})
        hud.apply({'kind': 'visual_aim_track', 'data': {'prob': 0.88, 'yaw': -6.0}})
        hud.apply({'kind': 'affordance_hint', 'data': {
            'walk': [0.8] * 8 + [0.1] * 8, 'climb': [0.1] * 8 + [0.9] * 8,
            'trap': [0.05] * 16, 'head': [0.05] * 16,
        }})
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        rendered = _draw_overlay(frame, 'cp2077_v5', 12.3, hud)
        self.assertEqual(rendered.shape, frame.shape)
        self.assertGreater(int(rendered[-5:, :, :].sum()), 0)

        # Real cyberpunk2077/gamecard.json validates cleanly with all v5 keys
        cp_path = Path(__file__).resolve().parents[2] / 'games' / 'cyberpunk2077' / 'gamecard.json'
        self.assertEqual(validate_card(json.loads(cp_path.read_text(encoding='utf-8'))), [])

    def test_v59_doorway_relocate_and_flank_combat_reflexes(self) -> None:
        from agent.runtime.mission_breakaway import CombatBreakaway, breakaway_ready
        from agent.runtime.mission_hitturn import hit_turn_ready
        from agent.runtime.mission_relocate import CombatRelocate
        from agent.runtime.mission_skill import combat_skill
        from agent.tests.test_mission_relocate import LCard

        # 1) Mid-strafe doorway capture stops 'd' and immediately chains into 'w' forward
        rc = LCard()
        rc._mission['retreat'] = {
            'run_ms': 3500, 'settle_ms': 1000, 'max_retreats': 3, 'hold_max_ms': 45000,
            'relocate': {'stall_ms': 3000, 'strafe_ms': 1000, 'advance_ms': 2000},
        }
        rig = Rig(rc)
        rig.observe(100, combat=True, hp=180, reticle_state='cyan')
        t0 = rig.make_ctx().now_ns
        rig.bb.set('combat_since_ns', t0)
        rig.bb.set('front_blocked', True)
        rig.bb.set('side_open_left', 0.0)
        rig.bb.set('side_open_right', 0.96)
        rig.bb.set('view', {'t_ns': t0, 'strips': [0.0] * 11 + [1.0] * 5})
        rel = CombatRelocate()
        rel.start(rig.make_ctx())
        rig.advance(100)
        rel.tick(rig.make_ctx())
        self.assertTrue(any(i.kind == 'hold' and i.key == 'd' for i in rig.sent))
        # At +250ms, new depth view reveals the wide-open doorway center (like 080714 t=134.2s!)
        rig.sent.clear()
        rig.advance(200)
        t_open = rig.make_ctx().now_ns
        rig.bb.set('front_blocked', False)
        rig.bb.set('view', {'t_ns': t_open, 'strips': [0.0, 0.0] + [0.9] * 14})
        self.assertIs(rel.tick(rig.make_ctx()), Status.RUNNING)
        self.assertTrue(any(i.kind == 'release' and i.key == 'd' for i in rig.sent))
        self.assertTrue(any(i.kind == 'hold' and i.key == 'w' for i in rig.sent))

        # 2) Oscillation breaker (a -> d -> a while front_blocked): half-step strafe then chains 'w'
        rig_o = Rig(rc)
        rig_o.observe(100, combat=True, hp=180, reticle_state='cyan')
        t_ep = rig_o.make_ctx().now_ns
        rig_o.bb.set('combat_since_ns', t_ep)
        rig_o.bb.set('front_blocked', True)
        rig_o.bb.set('view', {'t_ns': t_ep, 'strips': [0.0] * 16})
        rig_o.bb.set('_relocate_osc', {'episode': t_ep, 'last_key': 'd', 'osc': 1, 'last_end_ns': t_ep})
        rig_o.bb.set('side_open_left', 0.98)
        rig_o.bb.set('side_open_right', 0.0)
        ro = CombatRelocate()
        ro.start(rig_o.make_ctx())
        self.assertLess(ro._ms, 600)
        self.assertTrue(ro._chain_advance)
        rig_o.advance(500)
        rig_o.sent.clear()
        self.assertIs(ro.tick(rig_o.make_ctx()), Status.RUNNING)
        self.assertTrue(any(i.kind == 'hold' and i.key == 'w' for i in rig_o.sent))

        # 3) Breakaway does NOT preempt active red-reticle fire, and aborts early on stuck_v5 + hit
        bc = LCard()
        bc._mission['retreat'] = {
            'run_ms': 3500, 'settle_ms': 1000, 'max_retreats': 3, 'hold_max_ms': 45000,
            'breakaway': {'near_m': 80, 'run_ms': 8000, 'hp_hits': 2, 'max_per_combat': 2, 'stall_max': 2},
        }
        brig = Rig(bc)
        brig.observe(100, combat=True, hp=180, reticle_state='red', route_visible=True, route_bearing=10.0)
        tb = brig.make_ctx().now_ns
        brig.bb.set('combat_since_ns', tb)
        brig.bb.set('objective_dist', {'stable_m': 35, 'stable_t_ns': tb})
        brig.bb.set('combat_fire_ns', tb)
        brig.bb.set('hit_ns', tb + 1)
        breakaway_ready(brig.make_ctx())
        brig.advance(200)
        brig.observe(0, combat=True, hp=170, reticle_state='red', route_visible=True, route_bearing=10.0)
        brig.bb.set('hit_ns', brig.make_ctx().now_ns)
        self.assertFalse(breakaway_ready(brig.make_ctx()))  # suppressed while shooting red!
        brig.observe(0, combat=True, hp=170, reticle_state='cyan', route_visible=True, route_bearing=10.0)
        self.assertTrue(breakaway_ready(brig.make_ctx()))
        ba = CombatBreakaway()
        ba.start(brig.make_ctx())
        brig.advance(1600)
        brig.observe(0, combat=True, hp=150, reticle_state='cyan', route_visible=True, route_bearing=10.0)
        brig.bb.set('hit_ns', brig.make_ctx().now_ns)
        brig.bb.set('stuck_v5', {'t_ns': brig.make_ctx().now_ns, 'p_stuck': 0.95, 'p_false_freeze': 0.0, 'streak_ms': 2000.0})
        self.assertIs(ba.tick(brig.make_ctx()), Status.FAILURE)
        self.assertTrue(any(k == 'breakaway_end' and d.get('reason') == 'stalled' for _, k, d in brig.events))

        # 4) Rear flank hit_turn bypasses stale target_ms when reticle is cyan + strong rear hit
        hc = FakeCard(hit_turn={'min_deg': 45, 'streak': 2, 'gap_ms': 1600, 'hold_ms': 800, 'target_ms': 700, 'gain': 0.5, 'behind_gain': 1.0})
        hr = Rig(hc)
        hr.observe(100, combat=True, hp=120, reticle_state='cyan', hit_direction_deg=-160.0)
        th = hr.make_ctx().now_ns
        obs_h = hr.bb.get('obs')
        hr.bb.set('combat_target_ns', th - 200_000_000)
        hr.bb.set('hit_ns', th - 100_000_000)
        hr.bb.set('hit_dir_streak', {'n': 2, 'sign': -1, 'deg': -160.0, 'behind_n': 2, 'frame_id': obs_h.frame_id, 'recent_ns': [th - 200_000_000, th]})
        self.assertTrue(hit_turn_ready(hr.make_ctx()))

        # 5) Rear/flank ambush dodge fires without forward near depth
        sc = LCard()
        sc._mission['skill'] = {'dodge': {'key': 'ctrl', 'tap_ms': 80, 'move_ms': 250, 'cooldown_ms': 3500, 'hit_ms': 2000}}
        sr = Rig(sc)
        sr.observe(100, combat=True, hp=140, weapon_drawn=True, hit_direction_deg=115.0)
        sr.bb.set('hit_ns', sr.make_ctx().now_ns - 200_000_000)
        sr.bb.set('front_blocked', False)
        sr.bb.set('view', {'t_ns': sr.make_ctx().now_ns})
        combat_skill(sr.make_ctx())
        self.assertTrue(any(i.kind == 'tap' and i.key == 'ctrl' for i in sr.sent))
        self.assertTrue(any(i.kind == 'hold' and i.key == 'a' for i in sr.sent))  # hit from right -> dash left!

        # 6) ADS cooldown prevents immediate re-engage right after too_close release
        ac = FakeCard(ads={'enabled': True, 'key': 'mouse_right', 'min_dist_m': 6.0, 'release_dist_m': 4.2, 'align_deg': 16.0})
        ar = Rig(ac)
        ar.observe(100, combat=True, enemy_seen=True, enemy_yaw=2.0, hp=180, weapon_class='pistol')
        ar.bb.set('threat_dist_m', 10.0)
        ar.bb.set('threat_dist_band', 'mid')
        ar.bb.set('view', {'t_ns': ar.make_ctx().now_ns})
        self.assertTrue(ads_engage(ar.make_ctx(), yaw_deg=2.0, aligned_ok=True))
        ar.bb.set('threat_dist_m', 2.5)
        ar.bb.set('threat_dist_band', 'near')
        self.assertFalse(ads_engage(ar.make_ctx(), yaw_deg=2.0, aligned_ok=True))  # releases 'too_close'
        ar.advance(200)
        ar.bb.set('threat_dist_m', 10.0)
        ar.bb.set('threat_dist_band', 'mid')
        ar.bb.set('view', {'t_ns': ar.make_ctx().now_ns})
        self.assertFalse(ads_engage(ar.make_ctx(), yaw_deg=2.0, aligned_ok=True))  # still inside 600ms cooldown
        ar.advance(500)
        ar.bb.set('view', {'t_ns': ar.make_ctx().now_ns})
        self.assertTrue(ads_engage(ar.make_ctx(), yaw_deg=2.0, aligned_ok=True))

    def test_v510_combat_awr_policy_and_radar_turn(self) -> None:
        from agent.perception.combat_policy_v5 import (
            ACTIONS,
            STATE_DIM,
            CombatPolicyHead,
            encode_combat_state,
            make_combat_awr_module,
            select_strafe_side,
        )
        from agent.runtime.mission_hitturn import radar_turn_ready, turn_to_radar, turn_to_hit
        from agent.runtime.mission_relocate import CombatRelocate
        from agent.runtime.mission_skill import combat_skill
        from agent.runtime.mission_trees import mission_library
        from agent.timeline.bus import TimelineBus

        # 1) CombatPolicyHead roundtrip, shape, bounds, and tie-break helper
        vec = encode_combat_state(
            hp_frac=0.65, hit_age_s=0.4, hit_count_5s=2, hit_dir_deg=-135.0,
            enemy_chevron=True, enemy_yaw_deg=12.0, reticle_state='cyan',
            threat_icon_bearing_deg=95.0, threat_icon_dist_px=18.0,
            front_blocked=True, side_open_left=0.5, side_open_right=0.52, threat_dist_m=7.5,
        )
        self.assertEqual(vec.shape, (STATE_DIM,))
        self.assertTrue(np.all(np.isfinite(vec)))
        head = CombatPolicyHead(net=make_combat_awr_module(), ret_mean=0.5, ret_std=2.0, metadata={'ver': 'v5.10'})
        with tempfile.TemporaryDirectory() as td:
            ckpt = head.save(Path(td) / 'combat_policy_v5.pt')
            head2 = CombatPolicyHead.load(ckpt)
        tac = head2.predict(vec, t_ns=1_000_000_000)
        self.assertIn(tac.best_action, ACTIONS)
        self.assertAlmostEqual(sum(tac.probs.values()), 1.0, places=4)
        self.assertTrue(0.0 <= tac.danger_prob <= 1.0)
        bb_tac = tac.to_bb()
        bb_tac['probs'] = {'hold_engage': 0.10, 'strafe_left': 0.12, 'strafe_right': 0.48,
                           'advance_push': 0.10, 'retreat_back': 0.10, 'turn_flank': 0.10}
        self.assertEqual(select_strafe_side(bb_tac, 1_200_000_000), 'right')
        self.assertIsNone(select_strafe_side(bb_tac, 2_500_000_000))  # stale (>600ms)

        # 2) RL tie-break guides CombatRelocate when side depth is balanced (and preserves src='alt')
        from agent.tests.test_mission_relocate import LCard

        rc = LCard()
        rc._mission['retreat'] = {
            'run_ms': 3500, 'settle_ms': 1000, 'max_retreats': 3, 'hold_max_ms': 45000,
            'relocate': {'stall_ms': 1500, 'strafe_ms': 800, 'advance_ms': 1000},
        }
        rr = Rig(rc)
        rr.observe(100, combat=True, hp=180)
        t_now = rr.make_ctx().now_ns
        rr.bb.set('combat_since_ns', t_now - 3_000_000_000)
        rr.bb.set('view', {'t_ns': t_now})
        rr.bb.set('side_open_left', 0.50)
        rr.bb.set('side_open_right', 0.52)
        rr.bb.set('combat_tactics', {**bb_tac, 't_ns': t_now})
        rel = CombatRelocate()
        rel.start(rr.make_ctx())
        starts = [d for _, k, d in rr.events if k == 'relocate_start']
        self.assertEqual(len(starts), 1)
        self.assertEqual(starts[0]['key'], 'd')   # strafe_right overrides default even-strafes 'a'
        self.assertEqual(starts[0]['src'], 'alt') # preserves event contract

        # 3) RL tie-break guides near-depth dodge when side depth is balanced
        sc = LCard()
        sc._mission['skill'] = {'dodge': {'key': 'ctrl', 'tap_ms': 80, 'move_ms': 250, 'cooldown_ms': 3500, 'hit_ms': 2000}}
        sr = Rig(sc)
        sr.observe(100, combat=True, hp=140, weapon_drawn=True)
        t1 = sr.make_ctx().now_ns
        sr.bb.set('threat_dist_band', 'near')
        sr.bb.set('threat_dist_m', 3.0)
        sr.bb.set('view', {'t_ns': t1})
        combat_skill(sr.make_ctx())  # read #1
        sr.observe(150, combat=True, hp=130, weapon_drawn=True)
        t2 = sr.make_ctx().now_ns
        sr.bb.set('hit_ns', t2 - 100_000_000)
        sr.bb.set('side_open_left', 0.50)
        sr.bb.set('side_open_right', 0.51)
        sr.bb.set('view', {'t_ns': t2})
        sr.bb.set('combat_tactics', {**bb_tac, 't_ns': t2})
        combat_skill(sr.make_ctx())  # read #2 -> triggers dodge right via RL prior!
        self.assertTrue(any(i.kind == 'tap' and i.key == 'ctrl' for i in sr.sent))
        self.assertTrue(any(i.kind == 'hold' and i.key == 'd' for i in sr.sent))

        # 4) Proactive minimap radar_turn: gated to subgoal=True, aim-only, exact S-curve sum, valid TimelineBus event
        card_r = FakeCard(
            hit_turn={'min_deg': 60, 'streak': 2, 'gap_ms': 2000, 'hold_ms': 1200, 'gain': 0.5, 'behind_gain': 1.0, 'target_ms': 1000},
            reflex={'radar_turn': True, 'radar_min_deg': 40, 'radar_max_dist': 36, 'radar_gap_ms': 1800, 'radar_gain': 0.85, 'radar_target_ms': 1200},
        )
        lib_legacy = mission_library(card_r, subgoal=False)
        lib_sg = mission_library(card_r, subgoal=True)
        self.assertNotIn('mission_radar_turn', json.dumps(lib_legacy))
        self.assertIn('mission_radar_turn', json.dumps(lib_sg))

        rig_r = Rig(card_r)
        rig_r.observe(2000, combat=True, enemy_seen=False, hp=180, reticle_state='unknown',
                      threat_icon_bearing_deg=110.0, threat_icon_dist=20.0)
        self.assertTrue(radar_turn_ready(rig_r.make_ctx()))
        # Suppressed while relocating
        rig_r.bb.set('combat_relocate', {'running': True})
        self.assertFalse(radar_turn_ready(rig_r.make_ctx()))
        rig_r.bb.set('combat_relocate', {'running': False})
        # Suppressed when front enemy is visible
        rig_r.observe(100, combat=True, enemy_seen=False, hp=180, enemy_chevron=True,
                      threat_icon_bearing_deg=110.0, threat_icon_dist=20.0)
        self.assertFalse(radar_turn_ready(rig_r.make_ctx()))
        # Suppressed when radar target is too far (> 36px)
        rig_r.observe(100, combat=True, enemy_seen=False, hp=180, reticle_state='unknown',
                      threat_icon_bearing_deg=110.0, threat_icon_dist=50.0)
        self.assertFalse(radar_turn_ready(rig_r.make_ctx()))
        # Fires cleanly with exact S-curve chunk sum and NEVER fires mouse_left
        rig_r.observe(100, combat=True, enemy_seen=False, hp=180, reticle_state='unknown',
                      threat_icon_bearing_deg=110.0, threat_icon_dist=20.0)
        rig_r.sent.clear()
        self.assertIs(turn_to_radar(rig_r.make_ctx()), Status.SUCCESS)
        moves = [i for i in rig_r.sent if i.kind == 'move']
        self.assertGreater(len(moves), 1)
        self.assertFalse(any(i.key == 'mouse_left' for i in rig_r.sent))
        revs = [d for _, k, d in rig_r.events if k == 'radar_turn']
        self.assertEqual(len(revs), 1)
        self.assertEqual(sum(m.dx for m in moves), revs[0]['units'])
        self.assertTrue(all(abs(m.dx) <= 280 for m in moves))
        # Cooldown blocks immediate repeat
        rig_r.observe(400, combat=True, enemy_seen=False, hp=180, reticle_state='unknown',
                      threat_icon_bearing_deg=110.0, threat_icon_dist=20.0)
        self.assertFalse(radar_turn_ready(rig_r.make_ctx()))
        # TimelineBus accepts radar_turn with 0 invalid events
        bus = TimelineBus('test-v510')
        bus.emit('bt', 'radar_turn', revs[0])
        self.assertEqual(bus.invalid, 0)

        # 5) Large turn_to_hit splits smoothly with exact sum invariance
        hr2 = Rig(card_r)
        hr2.observe(3000, combat=True, hp=120, reticle_state='unknown', hit_direction_deg=-160.0)
        th2 = hr2.make_ctx().now_ns
        hr2.bb.set('hit_dir_streak', {'n': 2, 'sign': -1, 'deg': -160.0, 'behind_n': 2,
                                      'frame_id': hr2.bb.get('obs').frame_id,
                                      'recent_ns': [th2 - 200_000_000, th2]})
        hr2.sent.clear()
        self.assertIs(turn_to_hit(hr2.make_ctx()), Status.SUCCESS)
        hmoves = [i for i in hr2.sent if i.kind == 'move']
        self.assertGreater(len(hmoves), 1)
        self.assertTrue(all(abs(m.dx) <= 280 for m in hmoves))
        hevs = [d for _, k, d in hr2.events if k == 'hit_turn']
        self.assertEqual(sum(m.dx for m in hmoves), hevs[0]['units'])

        # 6) Reflex timing overrides stay dormant in legacy (subgoal_monitor=None) and activate in v5 subgoal mode
        from agent.runtime.mission_hitturn import _spec as _ht_spec
        c_rfx = FakeCard(
            hit_turn={'min_deg': 60, 'streak': 2, 'gap_ms': 4000, 'hold_ms': 1500, 'target_ms': 1000},
            reflex={'hit_min_deg': 45, 'hit_gap_ms': 1600, 'hit_hold_ms': 800, 'hit_target_ms': 700},
        )
        ctx_leg = Rig(c_rfx).make_ctx()
        self.assertEqual(_ht_spec(ctx_leg)['gap_ms'], 4000.0)
        self.assertEqual(_ht_spec(ctx_leg)['hold_ms'], 1500.0)
        ctx_v5 = TickContext(ctx_leg.bb, ctx_leg.snap, ctx_leg.now_ns, ctx_leg.actuator, ctx_leg.emit,
                             {**ctx_leg.services, 'subgoal_monitor': object()})
        self.assertEqual(_ht_spec(ctx_v5)['gap_ms'], 1600.0)
        self.assertEqual(_ht_spec(ctx_v5)['hold_ms'], 800.0)

        # 7) Real combat_policy_v5.pt loads strictly when present on disk
        from agent.perception.vision_bus import default_models_dir
        real_rl = default_models_dir('cyberpunk2077') / 'combat_policy_v5.pt'
        if real_rl.is_file():
            loaded_rl = CombatPolicyHead.load(real_rl)
            out_rl = loaded_rl.predict(vec, t_ns=123)
            self.assertIn(out_rl.best_action, ACTIONS)
            self.assertAlmostEqual(sum(out_rl.probs.values()), 1.0, places=4)

    def test_v511_relocate_route_wall_escape_radar_alert_and_score_expiry(self) -> None:
        from agent.metrics.naturalness_score import score_events
        from agent.runtime.mission_hitturn import radar_turn_ready, turn_to_radar
        from agent.runtime.mission_relocate import CombatRelocate
        from agent.tests.test_mission_relocate import LCard

        # 1) naturalness_score expires un-released hold intents (e.g. dodge 250ms hold)
        evs = [
            {'t_ns': 0, 'kind': 'belief_change', 'data': {'to': 'gameplay'}},
            {'t_ns': 100_000_000, 'kind': 'intent', 'data': {'kind': 'hold', 'key': 's', 'ms': 250}},
            # Move at +150ms (inside 250ms lease -> overlap!)
            {'t_ns': 250_000_000, 'kind': 'intent', 'data': {'kind': 'move', 'dx': 100, 'dy': 0}},
            # Moves long after lease expired (must NOT count as moving!)
            {'t_ns': 2_000_000_000, 'kind': 'intent', 'data': {'kind': 'move', 'dx': 100, 'dy': 0}},
            {'t_ns': 3_000_000_000, 'kind': 'intent', 'data': {'kind': 'move', 'dx': 100, 'dy': 0}},
            {'t_ns': 4_000_000_000, 'kind': 'intent', 'data': {'kind': 'move', 'dx': 100, 'dy': 0}},
        ]
        sc = score_events(evs)
        self.assertAlmostEqual(sc['raw']['move_turn_overlap_ratio'], 0.25, places=3)

        # 2) visual_aim_ready does NOT preempt active combat_relocate
        vc = FakeCard(align_deg=5, visual_aim={'enabled': True, 'min_prob': 0.72, 'streak': 1, 'max_age_ms': 500, 'bridge_ms': 1500})
        vr = Rig(vc)
        vr.observe(200, combat=True, enemy_seen=False, enemy_chevron=False, hp=150)
        tv = vr.make_ctx().now_ns
        vr.bb.set('combat_seen_ns', tv - 100_000_000)
        vr.bb.set('visual_aim', {'t_ns': tv, 'frame_id': 9, 'prob': 0.92, 'yaw_deg': 12.0, 'pitch_deg': 0.0})
        vr.bb.set('combat_relocate', {'running': True})
        self.assertFalse(visual_aim_ready(vr.make_ctx()))
        vr.bb.set('combat_relocate', {'running': False})
        self.assertTrue(visual_aim_ready(vr.make_ctx()))

        # 3) CombatRelocate in subgoal mode prefers walkable route_bearing over wall-piercing marker_bearing,
        #    and escapes after >=2 wall-blocked strafes by turning smoothly toward route_bearing
        rc = LCard()
        rc._mission['retreat'] = {
            'run_ms': 3500, 'settle_ms': 1000, 'max_retreats': 3, 'hold_max_ms': 45000,
            'relocate': {'stall_ms': 1500, 'strafe_ms': 800, 'advance_ms': 1200},
        }
        rr = Rig(rc)
        rr.observe(200, combat=True, hp=160, marker_seen=True, marker_bearing=180.0, route_visible=True, route_bearing=-55.0)
        tr = rr.make_ctx().now_ns
        rr.bb.set('combat_since_ns', tr - 4_000_000_000)
        rr.bb.set('combat_relocate', {'episode': tr - 4_000_000_000, 'n': 1, 'strafes': 1, 'running': False, 'last_end_ns': None})
        rr.bb.set('front_blocked', False)
        rr.bb.set('view', {'t_ns': tr})
        base_r = rr.make_ctx()
        ctx_sg = TickContext(rr.bb, base_r.snap, tr, base_r.actuator, base_r.emit, {**base_r.services, 'subgoal_monitor': object()})
        rel_r = CombatRelocate()
        rel_r.start(ctx_sg)
        st_r = [d for _, k, d in rr.events if k == 'relocate_start']
        self.assertEqual(st_r[-1]['kind'], 'advance')
        self.assertAlmostEqual(st_r[-1]['bearing'], -55.0, places=1)  # NOT 180.0!

        # Wall-stare escape when front_blocked=True and wall_strafes >= 2
        rr2 = Rig(rc)
        rr2.observe(200, combat=True, hp=140, route_visible=True, route_bearing=-72.0)
        tr2 = rr2.make_ctx().now_ns
        ep2 = tr2 - 5_000_000_000
        rr2.bb.set('combat_since_ns', ep2)
        rr2.bb.set('front_blocked', True)
        rr2.bb.set('view', {'t_ns': tr2})
        rr2.bb.set('_relocate_osc', {'episode': ep2, 'last_key': 'a', 'osc': 0, 'wall_strafes': 2, 'last_end_ns': tr2 - 100})
        base_w = rr2.make_ctx()
        ctx_w = TickContext(rr2.bb, base_w.snap, tr2, base_w.actuator, base_w.emit, {**base_w.services, 'subgoal_monitor': object()})
        rel_w = CombatRelocate()
        rel_w.start(ctx_w)
        st_w = [d for _, k, d in rr2.events if k == 'relocate_start']
        self.assertEqual(st_w[-1]['kind'], 'advance')
        self.assertAlmostEqual(st_w[-1]['bearing'], -72.0, places=1)
        self.assertTrue(rel_w._in_chained_advance)

        # 4) radar_turn reads active red threat_alert + enforces anti-spin repeat window on occluded bearing
        card_a = FakeCard(
            hit_turn={'min_deg': 60, 'streak': 2, 'gap_ms': 2000, 'hold_ms': 1200, 'gain': 0.5, 'behind_gain': 1.0, 'target_ms': 1000},
            reflex={'radar_turn': True, 'radar_min_deg': 45, 'radar_max_dist': 48, 'radar_gap_ms': 2000, 'radar_gain': 0.85, 'radar_target_ms': 1100},
        )
        ra = Rig(card_a)
        ra.observe(2000, combat=True, enemy_seen=False, hp=160, reticle_state='cyan',
                   threat_alert_bearing_deg=-105.0, threat_alert_dist=22.0,
                   threat_icon_bearing_deg=80.0, threat_icon_dist=26.0)
        self.assertTrue(radar_turn_ready(ra.make_ctx()))
        self.assertIs(turn_to_radar(ra.make_ctx()), Status.SUCCESS)
        rev = [d for _, k, d in ra.events if k == 'radar_turn'][-1]
        self.assertAlmostEqual(rev['deg'], -105.0, places=1)
        # At +2500ms (> gap_ms=2000, < 4500ms repeat guard), identical occluded bearing -100 is suppressed!
        ra.observe(2500, combat=True, enemy_seen=False, hp=160, reticle_state='cyan',
                   threat_alert_bearing_deg=-100.0, threat_alert_dist=22.0)
        self.assertFalse(radar_turn_ready(ra.make_ctx()))
        # Opposite-sign +-100 deg flip within RADAR_FLIP_WINDOW_MS without fresh hit is blocked (v5.23 anti-ping-pong),
        # while a distinct same-side bearing (-55, diff=50 >= 25) still passes!
        ra.observe(100, combat=True, enemy_seen=False, hp=160, reticle_state='cyan',
                   threat_alert_bearing_deg=95.0, threat_alert_dist=22.0)
        self.assertFalse(radar_turn_ready(ra.make_ctx()))
        ra.observe(100, combat=True, enemy_seen=False, hp=160, reticle_state='cyan',
                   threat_alert_bearing_deg=-55.0, threat_alert_dist=22.0)
        self.assertTrue(radar_turn_ready(ra.make_ctx()))

        # 5) v5.12: hybrid mode skips redundant VLM call while a fresh high-confidence affordance plan walks cleanly,
        #    and escalates immediately when stuck_v5 activates or trap_front appears.
        clk = FakeClock()
        src = FakeFrameSource(clk, _img(30))
        adv_h = FakeAdvisor()
        mon_h = SubgoalMonitor(FakeCard(), advisor=adv_h, frame_source=src)
        bel_h = SimpleNamespace(state_class='gameplay', version=1)
        obs_h = Observation(clk(), 1, 'gameplay', 0.95, {})
        pr_clear = np.zeros((16, 4), dtype=np.float32)
        pr_clear[6:11, 0] = 0.92
        aff_clear = summarize_affordance(pr_clear, t_ns=clk(), hfov_deg=80.0)
        mon_h._activate_plan(
            goal_kind='walk_through_exit', target_world_yaw=0.0, commit_s=12,
            climb_taps=0, crouch=False, source='affordance', reason='bump_loop:affordance_open_0.92',
            now_ns=clk(), snap={'belief': bel_h, 'obs': obs_h}, stable_m=50, marker_y=0.5, overhead_mode=False,
        )
        with mock.patch.dict(os.environ, {'QA_VLM_MODE': 'hybrid'}):
            mon_h._maybe_request_vlm(
                snap={'belief': bel_h, 'obs': obs_h, 'affordance': aff_clear},
                now_ns=clk(), current_yaw=0.0, depth=None,
                stable_m=50, marker_y=0.5, overhead_mode=False, trap_reason='bump_loop',
            )
            self.assertEqual(len(adv_h.requests), 0)
            sv_blk = {'t_ns': clk(), 'p_stuck': 0.92, 'p_false_freeze': 0.02, 'streak_ms': 2000.0}
            mon_h._maybe_request_vlm(
                snap={'belief': bel_h, 'obs': obs_h, 'affordance': aff_clear, 'stuck_v5': sv_blk},
                now_ns=clk(), current_yaw=0.0, depth=None,
                stable_m=50, marker_y=0.5, overhead_mode=False, trap_reason='bump_loop',
            )
            self.assertEqual(len(adv_h.requests), 1)

    def test_v513_rechargeable_heal_weapon_antiflicker_and_death_breakaway_guard(self) -> None:
        from agent.runtime.mission_breakaway import breakaway_ready
        from agent.runtime.mission_retreat import _heal_spec, heal_ready
        from agent.runtime.mission_weapon import weapon_switch_ready
        from agent.tests.test_mission_relocate import LCard

        # 1) Rechargeable heal overrides apply ONLY in subgoal mode (legacy keeps max_taps=2)
        hc = FakeCard(reflex={'heal_max_taps': 8, 'heal_hp_frac': 0.58, 'heal_min_gap_ms': 9000})
        hc._mission['retreat'] = {
            'run_ms': 3500, 'settle_ms': 1000, 'max_retreats': 3, 'hold_max_ms': 45000,
            'heal': {'key': 'x', 'max_taps': 2, 'hp_frac': 0.75, 'min_gap_ms': 2000},
        }
        hr = Rig(hc)
        hr.observe(100, combat=True, hp=100)
        ep = hr.make_ctx().now_ns
        hr.bb.set('combat_since_ns', ep)
        hr.bb.set('combat_retreat', {'episode': ep, 'heals': 2})
        ctx_leg = hr.make_ctx()
        self.assertEqual(_heal_spec(ctx_leg)['max_taps'], 2)
        self.assertFalse(heal_ready(ctx_leg))
        ctx_sg = TickContext(hr.bb, ctx_leg.snap, ep, ctx_leg.actuator, ctx_leg.emit,
                             {**ctx_leg.services, 'subgoal_monitor': object()})
        self.assertEqual(_heal_spec(ctx_sg)['max_taps'], 8)
        self.assertAlmostEqual(_heal_spec(ctx_sg)['hp_frac'], 0.58, places=2)
        self.assertTrue(heal_ready(ctx_sg))

        # 2) weapon_switch_ready ignores 1-frame ADS/muzzle weapon_class=None flicker in subgoal mode,
        #    while still switching immediately on confirmed melee class ('melee').
        wc = FakeCard()
        wc._mission['weapon'] = {'switch': {'keys': ['1', '2', '3'], 'wait_ms': 1500, 'tap_ms': 80}}
        wr = Rig(wc)
        wr.observe(100, combat=True, hp=160, weapon_drawn=True, weapon_class='pistol', ammo_mag=12, ammo_reserve=90)
        wep = wr.make_ctx().now_ns
        wr.bb.set('combat_since_ns', wep)
        wr.bb.set('ammo_confirmed', {'mag': 12, 'reserve': 90, 't_ns': wep})
        def _wctx():
            b = wr.make_ctx()
            return TickContext(b.bb, b.snap, b.now_ns, b.actuator, b.emit, {**b.services, 'subgoal_monitor': object()})
        self.assertFalse(weapon_switch_ready(_wctx()))  # records _weapon_ranged_ns
        # 6s later, 1-frame flicker to weapon_class=None, ammo=None MUST NOT cycle to slot 2/3!
        wr.observe(6000, combat=True, hp=150, weapon_drawn=True, weapon_class=None, ammo_mag=None, ammo_reserve=None)
        self.assertFalse(weapon_switch_ready(_wctx()))
        # Confirmed melee class STILL switches immediately!
        wr.observe(100, combat=True, hp=150, weapon_drawn=True, weapon_class='melee', ammo_mag=None, ammo_reserve=None)
        self.assertTrue(weapon_switch_ready(_wctx()))

        # 3) Backwards (>=115 deg) 'death' breakaway suppressed while healthy (hp>=95), allowed when low HP (<95)
        bc = LCard()
        bc._mission['retreat'] = {
            'run_ms': 3500, 'settle_ms': 1000, 'max_retreats': 3, 'hold_max_ms': 45000,
            'breakaway': {'near_m': 80, 'run_ms': 8000, 'hp_hits': 4, 'deaths': 1, 'max_per_combat': 2, 'stall_max': 2},
        }
        br = Rig(bc)
        br.observe(100, combat=True, hp=140, reticle_state='cyan', route_visible=True, route_bearing=168.0)
        tb = br.make_ctx().now_ns
        br.bb.set('combat_since_ns', tb)
        br.bb.set('objective_dist', {'stable_m': 45, 'stable_t_ns': tb})
        br.bb.set('breakaway', {'objective_deaths': 1})
        b0 = br.make_ctx()
        b_sg = TickContext(b0.bb, b0.snap, tb, b0.actuator, b0.emit, {**b0.services, 'subgoal_monitor': object()})
        self.assertFalse(breakaway_ready(b_sg))
        br.observe(100, combat=True, hp=70, reticle_state='cyan', route_visible=True, route_bearing=168.0)
        b1 = br.make_ctx()
        b_sg2 = TickContext(b1.bb, b1.snap, b1.now_ns, b1.actuator, b1.emit, {**b1.services, 'subgoal_monitor': object()})
        self.assertTrue(breakaway_ready(b_sg2))

    def test_v514_combat_kiting_watchdog_safe_and_startup_death_neutral(self) -> None:
        from agent.metrics.naturalness_score import score_events
        from agent.tests.test_mission_relocate import LCard

        # 1) Point-blank melee rush (near / <=4.5m) backpedals 's' while fighting; mid-range strafes 'a'/'d';
        #    exiting gameplay (dying/pause) NEVER emits a stray release('s') (input_watchdog compliance!).
        kc = LCard()
        kc._controls['back'] = {'key': 's'}
        kr = Rig(kc)
        kr.observe(100, combat=True, enemy_seen=True, enemy_yaw=1.0, enemy_pitch=0.0, hp=160)
        tk = kr.make_ctx().now_ns
        kr.bb.set('view', {'t_ns': tk})
        kr.bb.set('threat_dist_band', 'near')
        kr.bb.set('threat_dist_m', 2.4)
        def _kctx():
            b = kr.make_ctx()
            return TickContext(b.bb, b.snap, b.now_ns, b.actuator, b.emit, {**b.services, 'subgoal_monitor': object()})
        eng = EngageEnemy()
        eng.start(_kctx())
        watch = Watch()
        self.assertIsNone(watch.feed({'t_ns': 0, 'kind': 'belief_change', 'data': {'to': 'gameplay'}}))
        self.assertIsNone(watch.feed({'t_ns': 10_000_000, 'kind': 'combat_start', 'data': {}}))
        kr.sent.clear()
        eng.tick(_kctx())
        self.assertTrue(any(i.kind == 'hold' and i.key == 's' and i.tag == 'combat_kite' for i in kr.sent))
        for it in kr.sent:
            self.assertIsNone(watch.feed({'t_ns': tk, 'kind': 'intent', 'data': {'kind': it.kind, 'key': it.key, 'ms': it.ms, 'tag': it.tag}}))
        # Mid-range (10m, right more open) switches cleanly from 's' -> 'd'
        kr.observe(100, combat=True, enemy_seen=True, enemy_yaw=1.0, enemy_pitch=0.0, hp=160)
        t2 = kr.make_ctx().now_ns
        kr.bb.set('view', {'t_ns': t2})
        kr.bb.set('threat_dist_band', 'mid')
        kr.bb.set('threat_dist_m', 10.0)
        kr.bb.set('side_open_left', 0.20)
        kr.bb.set('side_open_right', 0.85)
        kr.sent.clear()
        eng.tick(_kctx())
        self.assertTrue(any(i.kind == 'release' and i.key == 's' for i in kr.sent))
        self.assertTrue(any(i.kind == 'hold' and i.key == 'd' and i.tag == 'combat_kite' for i in kr.sent))
        for it in kr.sent:
            self.assertIsNone(watch.feed({'t_ns': t2, 'kind': 'intent', 'data': {'kind': it.kind, 'key': it.key, 'ms': it.ms, 'tag': it.tag}}))
        # Transition straight to death while holding 's' -> halt() MUST NOT emit release('s') outside gameplay!
        kr.observe(100, combat=True, enemy_seen=True, enemy_yaw=1.0, enemy_pitch=0.0, hp=160)
        t3 = kr.make_ctx().now_ns
        kr.bb.set('view', {'t_ns': t3})
        kr.bb.set('threat_dist_band', 'near')
        kr.bb.set('threat_dist_m', 2.0)
        eng.tick(_kctx())
        kr.sent.clear()
        kr.bb.set('belief', SimpleNamespace(state='death', state_class='dead', version=9))
        t4 = t3 + 100_000_000
        self.assertIsNone(watch.feed({'t_ns': t4, 'kind': 'belief_change', 'data': {'from': 'gameplay', 'to': 'death'}}))
        base4 = kr.make_ctx()
        eng.halt(TickContext(base4.bb, {**base4.snap, 'belief': SimpleNamespace(state='death', state_class='dead', version=9)},
                             t4, base4.actuator, base4.emit, {**base4.services, 'subgoal_monitor': object()}))
        self.assertFalse(any(i.key == 's' for i in kr.sent))
        for it in kr.sent:
            self.assertIsNone(watch.feed({'t_ns': t4, 'kind': 'intent', 'data': {'kind': it.kind, 'key': it.key, 'ms': it.ms, 'tag': it.tag}}))

        # 2) Startup unknown->death does NOT count as an in-session death in naturalness_score
        sc = score_events([
            {'t_ns': 0, 'kind': 'belief_change', 'data': {'from': 'unknown', 'to': 'death'}},
            {'t_ns': 5_000_000_000, 'kind': 'belief_change', 'data': {'from': 'death', 'to': 'loading'}},
            {'t_ns': 12_000_000_000, 'kind': 'belief_change', 'data': {'from': 'loading', 'to': 'gameplay'}},
            {'t_ns': 50_000_000_000, 'kind': 'belief_change', 'data': {'from': 'gameplay', 'to': 'dying'}},
            {'t_ns': 52_000_000_000, 'kind': 'belief_change', 'data': {'from': 'dying', 'to': 'death'}},
        ])
        self.assertEqual(sc['raw']['deaths'], 1)

    def test_v515_reviewer_p1_fixes(self) -> None:
        import torch
        from agent.eval.train_combat_rl_v5 import extract_combat_transitions
        from agent.metrics.naturalness_score import score_events
        from agent.perception.combat_policy_v5 import ACTION_TO_IDX, CombatPolicyHead, STATE_DIM
        from agent.runtime.mission_breakaway import breakaway_ready
        from agent.runtime.mission_hitturn import hit_turn_ready, turn_to_hit
        from agent.runtime.mission_monitor import MissionMonitor
        from agent.runtime.mission_relocate import CombatRelocate
        from agent.runtime.mission_trees import mission_library
        from agent.runtime.mission_weapon import switch_weapon, weapon_switch_ready
        from agent.tests.test_mission_relocate import LCard

        # 1) P1-1: Naturalness score uses physical input_sent/input_released (single initial hold, no renewal intents!)
        phys_evs = [
            {'t_ns': 0, 'kind': 'belief_change', 'data': {'from': 'unknown', 'to': 'gameplay'}},
            {'t_ns': 50_000_000, 'kind': 'intent', 'data': {'kind': 'hold', 'key': 'w', 'ms': 100}},
            {'t_ns': 50_000_000, 'kind': 'input_sent', 'data': {'key': 'w', 'down': True}},
        ]
        for i in range(1, 7):
            phys_evs.append({'t_ns': i * 500_000_000, 'kind': 'intent', 'data': {'kind': 'move', 'dx': 120}})
        phys_evs.append({'t_ns': 3_500_000_000, 'kind': 'input_released', 'data': {'keys': ['w']}})
        phys_evs.append({'t_ns': 4_000_000_000, 'kind': 'intent', 'data': {'kind': 'move', 'dx': 120}})
        sc_p = score_events(phys_evs)
        self.assertAlmostEqual(sc_p['raw']['move_turn_overlap_ratio'], 6 / 7, places=2)
        # Addendum P2-4: partial slice timeline honors data['from'] when initial belief is unknown
        sc_slice = score_events([{'t_ns': 1_000_000_000, 'kind': 'belief_change', 'data': {'from': 'gameplay', 'to': 'death'}}])
        self.assertEqual(sc_slice['raw']['deaths'], 1)

        # 2) Addendum P1-1 / P2-2 / P2-3: combat_kite 350ms blocked dwell, dodge yield, and non-'s' release on exit
        kc = LCard()
        kc._controls['back'] = {'key': 's'}
        kr = Rig(kc)
        kr.observe(100, combat=True, enemy_seen=True, enemy_yaw=0.5, enemy_pitch=0.0, hp=160)
        def _kctx():
            b = kr.make_ctx()
            return TickContext(b.bb, b.snap, b.now_ns, b.actuator, b.emit, {**b.services, 'subgoal_monitor': object()})
        kr.bb.set('view', {'t_ns': kr.make_ctx().now_ns})
        kr.bb.set('threat_dist_band', 'mid')
        kr.bb.set('threat_dist_m', 9.0)
        kr.bb.set('blocked', True)
        eng = EngageEnemy()
        eng.start(_kctx())
        eng.tick(_kctx())
        first_side = eng._kite_side
        # At +100ms & +200ms while blocked=True, must NOT oscillate (< 350ms dwell)
        for _ in range(2):
            kr.observe(100, combat=True, enemy_seen=True, enemy_yaw=0.5, enemy_pitch=0.0, hp=160)
            kr.bb.set('view', {'t_ns': kr.make_ctx().now_ns})
            eng.tick(_kctx())
            self.assertEqual(eng._kite_side, first_side)
        # At +400ms total (>= 350ms dwell), flips once cleanly
        kr.observe(200, combat=True, enemy_seen=True, enemy_yaw=0.5, enemy_pitch=0.0, hp=160)
        kr.bb.set('view', {'t_ns': kr.make_ctx().now_ns})
        eng.tick(_kctx())
        self.assertNotEqual(eng._kite_side, first_side)
        # Fresh dodge yields _step_kite for 250ms without releasing the active dash key
        kr.observe(100, combat=True, enemy_seen=True, enemy_yaw=0.5, enemy_pitch=0.0, hp=160)
        td = kr.make_ctx().now_ns
        kr.bb.set('view', {'t_ns': td})
        kr.bb.set('combat_skill', {'last': {'dodge': td - 50_000_000}, 'reads': []})
        kr.bb.set('threat_dist_band', 'far')
        kr.bb.set('threat_dist_m', 30.0)
        kr.sent.clear()
        eng.tick(_kctx())
        self.assertFalse(any(i.tag == 'combat_kite' for i in kr.sent))
        # Exiting gameplay DOES release 'a'/'d' (non-'s'/'r') so strafe never sticks
        kr.sent.clear()
        b_dead = kr.make_ctx()
        eng.halt(TickContext(b_dead.bb, {**b_dead.snap, 'belief': SimpleNamespace(state='death', state_class='dead', version=9)},
                             b_dead.now_ns + 50_000_000, b_dead.actuator, b_dead.emit, {**b_dead.services, 'subgoal_monitor': object()}))
        self.assertTrue(any(i.kind == 'release' and i.key in ('a', 'd') and i.tag == 'combat_kite' for i in kr.sent))

        # 3) P1-3: weapon_switch resets _weapon_no_hud on melee switch and respects ads_active ('held': True)
        wc = FakeCard()
        wc._mission['weapon'] = {'switch': {'keys': ['1', '2', '3'], 'wait_ms': 1500, 'tap_ms': 80}}
        wr = Rig(wc)
        wr.observe(100, combat=True, hp=160, weapon_drawn=True, weapon_class='melee', ammo_mag=None, ammo_reserve=None)
        wep = wr.make_ctx().now_ns
        wr.bb.set('combat_since_ns', wep)
        wr.bb.set('_weapon_no_hud', {'episode': wep, 'fid': 1, 'n': 3, 't_ns': wep})
        def _wctx():
            b = wr.make_ctx()
            return TickContext(b.bb, b.snap, b.now_ns, b.actuator, b.emit, {**b.services, 'subgoal_monitor': object()})
        self.assertTrue(weapon_switch_ready(_wctx()))
        switch_weapon(_wctx())
        self.assertEqual(wr.bb.get('_weapon_no_hud')['n'], 0)
        # ADS held blocks no-HUD increment on bare weapon_class=None
        wr.observe(2000, combat=True, hp=160, weapon_drawn=True, weapon_class=None, ammo_mag=None, ammo_reserve=None)
        wr.bb.set('combat_ads', {'held': True, 'until_ns': wr.make_ctx().now_ns + 200_000_000})
        self.assertFalse(weapon_switch_ready(_wctx()))

        # 4) P1-4: wall-stare escape reads float retreat_open from cover_cues (not boolean is True)
        rc = LCard()
        rc._mission['retreat'] = {
            'run_ms': 3500, 'settle_ms': 1000, 'max_retreats': 3, 'hold_max_ms': 45000,
            'relocate': {'stall_ms': 2500, 'strafe_ms': 900, 'advance_ms': 1800},
        }
        rr = Rig(rc)
        rr.observe(100, combat=True, hp=180, reticle_state='cyan', route_visible=False)
        tr = rr.make_ctx().now_ns
        rr.bb.set('combat_since_ns', tr)
        rr.bb.set('_relocate_osc', {'episode': tr, 'last_key': 'a', 'osc': 0, 'wall_strafes': 2, 'last_end_ns': tr})
        rr.bb.set('front_blocked', True)
        rr.bb.set('side_open_left', 0.05)
        rr.bb.set('side_open_right', 0.05)
        rr.bb.set('retreat_open', 0.85)
        rr.bb.set('retreat_open_deg', 135.0)
        rr.bb.set('view', {'t_ns': tr, 'strips': [0.0] * 16})
        rb = rr.make_ctx()
        rctx = TickContext(rb.bb, rb.snap, tr, rb.actuator, rb.emit, {**rb.services, 'subgoal_monitor': object()})
        rel = CombatRelocate()
        rel.start(rctx)
        self.assertTrue(rel._wall_escape)
        self.assertEqual(rel._kind, 'advance')

        # 5) P1-5: MissionMonitor(subgoal=True) picks up reflex.hit_min_deg=45
        mc = FakeCard(hit_turn={'min_deg': 90, 'streak': 2, 'gap_ms': 4000, 'hold_ms': 1500, 'target_ms': 1000, 'gain': 0.5},
                      reflex={'hit_min_deg': 45})
        self.assertAlmostEqual(MissionMonitor(mc, lambda *a, **k: None, subgoal=False)._hit_min, 90.0)
        self.assertAlmostEqual(MissionMonitor(mc, lambda *a, **k: None, subgoal=True)._hit_min, 45.0)

        # 6) P1-6: mission_radar_turn is guarded by combat_on when retreat is configured
        cp_path = Path(__file__).resolve().parents[2] / 'games' / 'cyberpunk2077' / 'gamecard.json'
        trees = mission_library(GameCard.load(cp_path), subgoal=True)
        txt = json.dumps(trees)
        self.assertIn('radar_turn_guard', txt)
        self.assertIn('combat_on', txt)
        self.assertIn('radar_turn_ready', txt)
        # P2-4: heal_hp_frac == 1.0 rejected by validate_card
        bad_heal = json.loads(cp_path.read_text(encoding='utf-8'))
        bad_heal['mission']['combat']['reflex']['heal_hp_frac'] = 1.0
        self.assertTrue(any('heal_hp_frac' in e for e in validate_card(bad_heal)))

        # 7) P1-11: unread HP (hp=None) is NOT assumed healthy -> allows fail-safe breakaway;
        #    confirmed hp_frac >= 0.475 suppresses backwards death breakaway, while < 0.475 allows it.
        bc = LCard()
        bc._mission['retreat'] = {
            'run_ms': 3500, 'settle_ms': 1000, 'max_retreats': 3, 'hold_max_ms': 45000,
            'breakaway': {'near_m': 80, 'run_ms': 8000, 'hp_hits': 4, 'deaths': 1, 'max_per_combat': 2, 'stall_max': 2},
        }
        br = Rig(bc)
        br.observe(100, combat=True, hp=None, reticle_state='cyan', route_visible=True, route_bearing=170.0)
        tb = br.make_ctx().now_ns
        br.bb.set('combat_since_ns', tb)
        br.bb.set('objective_dist', {'stable_m': 40, 'stable_t_ns': tb})
        br.bb.set('breakaway', {'objective_deaths': 1})
        b_fade = br.make_ctx()
        # v5.22: during the first 1.2s with 0 hits, wait for auto-hidden HP HUD bar to fade in
        self.assertFalse(breakaway_ready(TickContext(b_fade.bb, b_fade.snap, tb, b_fade.actuator, b_fade.emit, {**b_fade.services, 'subgoal_monitor': object()})))
        # After 1.5s if HP is STILL unread (genuine mid-combat OCR failure), fail-safe allows breakaway (P1-11)
        br.observe(1500, combat=True, hp=None, reticle_state='cyan', route_visible=True, route_bearing=170.0)
        b0 = br.make_ctx()
        self.assertTrue(breakaway_ready(TickContext(b0.bb, b0.snap, b0.now_ns, b0.actuator, b0.emit, {**b0.services, 'subgoal_monitor': object()})))
        br.observe(100, combat=True, hp=150, hp_frac=0.50, reticle_state='cyan', route_visible=True, route_bearing=170.0)
        b1 = br.make_ctx()
        self.assertFalse(breakaway_ready(TickContext(b1.bb, b1.snap, b1.now_ns, b1.actuator, b1.emit, {**b1.services, 'subgoal_monitor': object()})))
        br.observe(100, combat=True, hp=105, hp_frac=0.35, reticle_state='cyan', route_visible=True, route_bearing=170.0)
        b2 = br.make_ctx()
        self.assertTrue(breakaway_ready(TickContext(b2.bb, b2.snap, b2.now_ns, b2.actuator, b2.emit, {**b2.services, 'subgoal_monitor': object()})))

        # 8) BEHIND_REPEAT_GAP_MS suppresses rapid back-to-back 180 deg sandwich whip & keeps exact 3-key bb dict
        hc = FakeCard(hit_turn={'min_deg': 45, 'streak': 2, 'gap_ms': 1500, 'hold_ms': 600, 'target_ms': 700, 'gain': 0.5, 'behind_gain': 1.0})
        hr = Rig(hc)
        hr.observe(100, combat=True, hp=140, reticle_state='cyan', hit_direction_deg=170.0)
        th = hr.make_ctx().now_ns
        hr.bb.set('hit_ns', th)
        hr.bb.set('hit_dir_streak', {'n': 2, 'sign': 1, 'deg': 170.0, 'behind_n': 2, 'frame_id': hr.bb.get('obs').frame_id, 'recent_ns': [th - 100_000_000, th]})
        def _hctx():
            b = hr.make_ctx()
            return TickContext(b.bb, b.snap, b.now_ns, b.actuator, b.emit, {**b.services, 'subgoal_monitor': object()})
        self.assertIs(turn_to_hit(_hctx()), Status.SUCCESS)
        self.assertEqual(set(hr.bb.get('combat_hit_turn').keys()), {'t_ns', 'deg', 'frame_id'})
        hr.observe(2000, combat=True, hp=120, reticle_state='cyan', hit_direction_deg=-172.0)
        th2 = hr.make_ctx().now_ns
        hr.bb.set('hit_ns', th2)
        hr.bb.set('hit_dir_streak', {'n': 2, 'sign': -1, 'deg': -172.0, 'behind_n': 2, 'frame_id': hr.bb.get('obs').frame_id, 'recent_ns': [th2 - 100_000_000, th2]})
        self.assertFalse(hit_turn_ready(_hctx()))  # 2000ms < 3200ms behind repeat gap

        # 9) P2-1: CombatPolicyHead.load rejects mismatched state_dim
        with tempfile.TemporaryDirectory() as td:
            bad_pt = Path(td) / 'bad.pt'
            torch.save({'state_dim': STATE_DIM + 3, 'num_actions': 6, 'hidden': 128, 'state_dict': {}}, bad_pt)
            with self.assertRaises(ValueError):
                CombatPolicyHead.load(bad_pt)

        # 10) P1-2 / P1-7 / P1-8: causal states[b], physical input_sent action, single trailing death across gap
        with tempfile.TemporaryDirectory() as td:
            tl = Path(td) / 'timeline.jsonl'
            rows = [
                {'t_ns': 0, 'kind': 'belief_change', 'data': {'to': 'gameplay'}},
                {'t_ns': 10_000_000, 'kind': 'combat_start', 'data': {}},
                {'t_ns': 20_000_000, 'kind': 'observation', 'data': {'signals': {'hp': 200, 'enemy_seen': False}}},
                {'t_ns': 110_000_000, 'kind': 'input_sent', 'data': {'key': 'a', 'down': True}},
                # Inside bin 6 (600..700ms): enemy_seen flips True — MUST NOT leak into states of bin 6!
                {'t_ns': 650_000_000, 'kind': 'observation', 'data': {'signals': {'hp': 200, 'enemy_seen': True}}},
                # End combat -> ep_ids == -1 gap -> trailing combat_death inside 3s horizon (plus dying once)
                {'t_ns': 950_000_000, 'kind': 'combat_end', 'data': {}},
                {'t_ns': 1_200_000_000, 'kind': 'combat_death', 'data': {}},
                {'t_ns': 1_500_000_000, 'kind': 'session_end', 'data': {}},
                {'t_ns': 1_510_000_000, 'kind': 'noop', 'data': {}},
                {'t_ns': 1_520_000_000, 'kind': 'noop', 'data': {}},
            ]
            tl.write_text('\n'.join(json.dumps(r) for r in rows), encoding='utf-8')
            tr_data = extract_combat_transitions(tl)
            self.assertIsNotNone(tr_data)
            # Physical 'a' held continuously without renewal intents
            self.assertIn(ACTION_TO_IDX['strafe_left'], tr_data['actions'].tolist())
            # Trailing death attributed with danger=1.0 and return near -8*gamma^k (NOT double -16!)
            self.assertTrue(bool((tr_data['danger'] == 1.0).all()))
            self.assertGreater(float(tr_data['returns'].min()), -9.0)
            self.assertLess(float(tr_data['returns'].min()), -6.5)
            self.assertLess(float(tr_data['returns'].max()), -4.0)
            # Pre-bin causal check: enemy_seen (state col 7) is 0 before bin 7 and 1 at bin 7+
            self.assertEqual(float(tr_data['states'][5, 7]), 0.0)
            self.assertEqual(float(tr_data['states'][6, 7]), 1.0)

    def test_v516_tactical_reload_smart_kite_and_breakaway_avoid(self) -> None:
        from agent.runtime.mission_breakaway import CombatBreakaway
        from agent.runtime.mission_relocate import CombatRelocate
        from agent.tests.test_mission_relocate import LCard

        # 1) Magazine peak persists across combat_end (ep -> None) so post-combat reload fires at <=60% (e.g. 13/32!)
        rc = FakeCard(tactical_reload={'frac': 0.40, 'idle_ms': 1200})
        rc._mission['weapon'] = {'reload': {'key': 'r', 'gap_ms': 3000, 'tap_ms': 80, 'mag_max': 0}}
        rr = Rig(rc)
        rr.observe(100, combat=True, hp=180, ammo_mag=32, ammo_reserve=120)
        ep = rr.make_ctx().now_ns
        rr.bb.set('combat_since_ns', ep)
        rr.bb.set('ammo_confirmed', {'mag': 32, 'reserve': 120, 't_ns': ep})
        def _rctx():
            b = rr.make_ctx()
            return TickContext(b.bb, b.snap, b.now_ns, b.actuator, b.emit, {**b.services, 'subgoal_monitor': object()})
        self.assertFalse(reload_ready(_rctx()))  # records peak=32
        # Combat ends -> combat_since_ns cleared -> 13/32 (40.6% <= 60%) triggers post-combat reload!
        rr.observe(2000, combat=False, hp=180, ammo_mag=13, ammo_reserve=48)
        rr.bb.set('combat_since_ns', None)
        rr.bb.set('ammo_confirmed', {'mag': 13, 'reserve': 48, 't_ns': rr.make_ctx().now_ns})
        self.assertTrue(reload_ready(_rctx()))
        # Live bb.belief death blocks 'r' even if snap is still gameplay (watchdog safety!)
        rr.bb.set('belief', SimpleNamespace(state='death', state_class='dead', version=5))
        self.assertFalse(reload_ready(_rctx()))
        rr.bb.set('belief', SimpleNamespace(state='gameplay', state_class='gameplay', version=6))
        # In-combat safe lull: 8/32 (25% <= 28%) behind cyan sightline (no enemy_seen) reloads; red reticle blocks it
        rr.observe(2000, combat=True, hp=160, ammo_mag=8, ammo_reserve=80, reticle_state='cyan', enemy_seen=False)
        rr.bb.set('combat_since_ns', ep)
        rr.bb.set('ammo_confirmed', {'mag': 8, 'reserve': 80, 't_ns': rr.make_ctx().now_ns})
        self.assertTrue(reload_ready(_rctx()))
        rr.observe(100, combat=True, hp=160, ammo_mag=8, ammo_reserve=80, reticle_state='red', enemy_seen=True)
        self.assertFalse(reload_ready(_rctx()))

        # 2) combat_kite caps consecutive 's' backpedal at 900ms when a side is open, then transitions to lateral strafe;
        #    between 3.0..16.0m with balanced openness, biases toward route_bearing!
        kc = LCard()
        kc._controls['back'] = {'key': 's'}
        kr = Rig(kc)
        kr.observe(100, combat=True, enemy_seen=True, enemy_yaw=0.5, enemy_pitch=0.0, hp=160, route_visible=True, route_bearing=45.0)
        def _kctx():
            b = kr.make_ctx()
            return TickContext(b.bb, b.snap, b.now_ns, b.actuator, b.emit, {**b.services, 'subgoal_monitor': object()})
        kr.bb.set('view', {'t_ns': kr.make_ctx().now_ns})
        kr.bb.set('threat_dist_band', 'near')
        kr.bb.set('threat_dist_m', 2.2)
        kr.bb.set('side_open_left', 0.80)
        kr.bb.set('side_open_right', 0.80)
        eng = EngageEnemy()
        eng.start(_kctx())
        saw_s = False
        switched_lateral = False
        for _ in range(10):
            kr.sent.clear()
            kr.observe(150, combat=True, enemy_seen=True, enemy_yaw=0.5, enemy_pitch=0.0, hp=160, route_visible=True, route_bearing=45.0)
            kr.bb.set('view', {'t_ns': kr.make_ctx().now_ns})
            eng.tick(_kctx())
            keys = [i.key for i in kr.sent if i.kind == 'hold' and i.tag == 'combat_kite']
            if 's' in keys:
                saw_s = True
            if saw_s and 'd' in keys:  # biased right toward route_bearing=+45!
                switched_lateral = True
                break
        self.assertTrue(saw_s)
        self.assertTrue(switched_lateral)

        # 3) CombatBreakaway._steer_around_obstacle reads real AffordanceMap.probs (16, 4) and bends into clear doorway
        pr = np.zeros((16, 4), dtype=np.float32)
        pr[5:11, 2] = 0.85   # center shelf/trap blocked
        pr[12:15, 0] = 0.92  # open doorway on the right (+22..+32 deg)
        aff = summarize_affordance(pr, t_ns=kr.make_ctx().now_ns, hfov_deg=80.0)
        kr.bb.set('affordance', aff)
        aim = CombatBreakaway._steer_around_obstacle(_kctx(), 5.0)
        self.assertGreater(aim, 15.0)
        self.assertLess(aim, 40.0)

        # 4) CombatRelocate strafe tie-breaks toward route_bearing when openness is equal
        rlc = LCard()
        rlc._mission['retreat'] = {
            'run_ms': 3500, 'settle_ms': 1000, 'max_retreats': 3, 'hold_max_ms': 45000,
            'relocate': {'stall_ms': 2500, 'strafe_ms': 900, 'advance_ms': 1800},
        }
        rlr = Rig(rlc)
        rlr.observe(100, combat=True, hp=180, reticle_state='cyan', route_visible=True, route_bearing=55.0)
        tr = rlr.make_ctx().now_ns
        rlr.bb.set('combat_since_ns', tr)
        rlr.bb.set('front_blocked', False)
        rlr.bb.set('side_open_left', 0.85)
        rlr.bb.set('side_open_right', 0.85)
        rlr.bb.set('view', {'t_ns': tr, 'strips': [0.85] * 16})
        rb = rlr.make_ctx()
        rel = CombatRelocate()
        rel.start(TickContext(rb.bb, rb.snap, tr, rb.actuator, rb.emit, {**rb.services, 'subgoal_monitor': object()}))
        self.assertEqual(rel._key, 'd')

        # 5) v5.17: Emergency 2nd inhaler charge fires after 4s when HP keeps dropping <= 38% (not when steady/above)
        from agent.runtime.mission_retreat import _hp_due
        hc = FakeCard(reflex={'heal_max_taps': 30, 'heal_hp_frac': 0.62, 'heal_min_gap_ms': 8500})
        hr = Rig(hc)
        hr.observe(100, combat=True, hp=100)
        t_h0 = hr.make_ctx().now_ns
        hspec = {'hp_frac': 0.62, 'min_gap_ms': 8500}
        hst = {'heal_last_ns': t_h0, 'heal_last_hp': 110, 'heal_armed': False}
        hr.advance(5200)
        hb = hr.make_ctx()
        hctx_sg = TickContext(hb.bb, hb.snap, hb.now_ns, hb.actuator, hb.emit, {**hb.services, 'subgoal_monitor': object()})
        self.assertFalse(_hp_due(hctx_sg, hspec, dict(hst), 90, 200))   # 45% > 38% -> waits full 8.5s
        self.assertTrue(_hp_due(hctx_sg, hspec, dict(hst), 70, 200))    # 35% <= 38% & < 110 -> allows emergency 2nd charge!
        self.assertFalse(_hp_due(hctx_sg, hspec, {'heal_last_ns': t_h0, 'heal_last_hp': 60, 'heal_armed': False}, 70, 200))  # recovering (70 > 60) -> waits!
        self.assertFalse(_hp_due(hb, hspec, dict(hst), 70, 200))        # legacy mode -> waits full 8.5s

        # 6) v5.18: calibrated Cyberpunk 2077 aim_dy_px/aim_dy & slow 15s empty-ammo slot-1 recovery in subgoal mode
        cp_path = Path(__file__).resolve().parents[2] / 'games' / 'cyberpunk2077' / 'gamecard.json'
        cp_em = GameCard.load(cp_path).enemy_marker()
        self.assertEqual(cp_em['lone_chevron']['aim_dy_px'], 33)
        self.assertAlmostEqual(cp_em['aim_dy'], 0.072, places=3)
        from agent.runtime.mission_weapon import switch_weapon, weapon_switch_ready
        wc = FakeCard()
        wc._mission['weapon'] = {'switch': {'keys': ['1', '2', '3'], 'wait_ms': 1500, 'tap_ms': 80}}
        wr = Rig(wc)
        wr.observe(100, combat=True, hp=140, weapon_drawn=True, weapon_class=None, ammo_mag=None, ammo_reserve=None)
        wep = wr.make_ctx().now_ns
        wr.bb.set('combat_since_ns', wep)
        wr.bb.set('ammo_empty', True)
        wr.bb.set('combat_weapon', {'episode': wep, 'slot': '1', 'tries': 3, 'last_ns': wep})
        wb0 = wr.make_ctx()
        self.assertFalse(weapon_switch_ready(wb0))  # legacy stops permanently at 3
        self.assertFalse(weapon_switch_ready(TickContext(wb0.bb, wb0.snap, wb0.now_ns, wb0.actuator, wb0.emit, {**wb0.services, 'subgoal_monitor': object()})))
        wr.observe(16000, combat=True, hp=140, weapon_drawn=True, weapon_class=None, ammo_mag=None, ammo_reserve=None)
        wb1 = wr.make_ctx()
        self.assertFalse(weapon_switch_ready(wb1))  # legacy still False after 16s
        wctx_sg = TickContext(wb1.bb, wb1.snap, wb1.now_ns, wb1.actuator, wb1.emit, {**wb1.services, 'subgoal_monitor': object()})
        self.assertTrue(weapon_switch_ready(wctx_sg))
        wr.sent.clear()
        switch_weapon(wctx_sg)
        self.assertTrue(any(i.kind == 'tap' and i.key == '1' for i in wr.sent))

    def test_v519_combat_prompt_reload_kite_and_objective_reset(self) -> None:
        from agent.runtime.mission_breakaway import _state as ba_state
        from agent.runtime.mission_leaves import combat_prompt_usable, tap_combat_prompt
        from agent.runtime.mission_trees import mission_library
        from agent.tests.test_mission_relocate import LCard

        # 1) Explicit mission_interact OCR ('Jack in') allowed in lingering combat at <=20m; loot/ride/red blocked
        pc = LCard()
        pc._controls['advance'] = {'key': 'f', 'ms': 80}
        pc._mission['prompt'] = {'roi': 'prompt', 'control': 'advance', 'allow': ['talk'], 'semantic': True}
        pr = Rig(pc)
        pr.observe(100, combat=True, hp=150, reticle_state='cyan')
        tp = pr.make_ctx().now_ns
        pr.bb.set('objective', {'id': 'quest:4', 'text': 'Connect to the van.'})
        pr.bb.set('objective_dist', {'stable_m': 8, 'stable_t_ns': tp})
        pr.bb.set('text', {'prompt': {'text': 'Jack in', 't_ns': tp}})
        def _pctx():
            b = pr.make_ctx()
            return TickContext(b.bb, b.snap, b.now_ns, b.actuator, b.emit, {**b.services, 'subgoal_monitor': object()})
        self.assertFalse(combat_prompt_usable(pr.make_ctx()))  # legacy False
        self.assertTrue(combat_prompt_usable(_pctx()))
        pr.sent.clear()
        self.assertIs(tap_combat_prompt(_pctx()), Status.FAILURE)  # non-blocking side-tap
        self.assertTrue(any(i.kind == 'tap' and i.key == 'f' for i in pr.sent))
        self.assertIsNone(validate_event(make_event(1, 'bt', 'prompt_pressed', 't', {'text': 'jack in', 'tries': 1, 'in_combat': True})))
        self.assertFalse(combat_prompt_usable(_pctx()))  # 3500ms cooldown active
        pr.advance(4000)
        tp2 = pr.make_ctx().now_ns
        pr.bb.set('objective_dist', {'stable_m': 8, 'stable_t_ns': tp2})
        # Loot and vehicle_trap MUST stay blocked during combat
        pr.bb.set('text', {'prompt': {'text': 'Loot Pistol', 't_ns': tp2}})
        self.assertFalse(combat_prompt_usable(_pctx()))
        pr.bb.set('text', {'prompt': {'text': 'Ride motorcycle', 't_ns': tp2}})
        self.assertFalse(combat_prompt_usable(_pctx()))
        # Red reticle pauses [F] so active fire bursts win
        pr.observe(100, combat=True, hp=150, reticle_state='red')
        pr.bb.set('text', {'prompt': {'text': 'Connect personal link', 't_ns': pr.make_ctx().now_ns}})
        self.assertFalse(combat_prompt_usable(_pctx()))
        # Tree wiring includes mission_combat_prompt only when subgoal=True
        cp_path = Path(__file__).resolve().parents[2] / 'games' / 'cyberpunk2077' / 'gamecard.json'
        self.assertIn('mission_combat_prompt', json.dumps(mission_library(GameCard.load(cp_path), subgoal=True)))
        self.assertNotIn('mission_combat_prompt', json.dumps(mission_library(GameCard.load(cp_path), subgoal=False)))

        # 2) Breakaway close_count resets when confirmed objective advances mid-combat (keeping exact schema!)
        bc = LCard()
        bc._mission['retreat'] = {
            'run_ms': 3500, 'settle_ms': 1000, 'max_retreats': 3, 'hold_max_ms': 45000,
            'breakaway': {'near_m': 80, 'run_ms': 8000, 'close_m': 15, 'close_max': 3},
        }
        br = Rig(bc)
        br.observe(100, combat=True, hp=150)
        ep = br.make_ctx().now_ns
        br.bb.set('combat_since_ns', ep)
        br.bb.set('combat_breakaway', {'episode': ep, 'done': True, 'running': False, 'n': 3, 'count': 1, 'close_count': 3,
                                       'end_ns': ep, 'hits': (), 'chevron_ns': None, 'chevron_last_ns': None, 'close_strafes': 2, 'close_side': 'left'})
        br.bb.set('objective', {'id': 'quest:3', 'text': 'Deal with the enemies near the van.'})
        def _bctx():
            b = br.make_ctx()
            return TickContext(b.bb, b.snap, b.now_ns, b.actuator, b.emit, {**b.services, 'subgoal_monitor': object()})
        self.assertEqual(ba_state(_bctx(), ep)['close_count'], 3)
        br.bb.set('objective', {'id': 'quest:4', 'text': 'Connect to the van.'})
        st_new = ba_state(_bctx(), ep)
        self.assertEqual(st_new['close_count'], 0)
        self.assertNotIn('obj_key', st_new)  # legacy schema preserved

        # 3) Reloading / empty-mag combat_kite widens backpedal to 5.5m (4.5m -> 's' when ammo_mag==0, 'a'/'d' when full!)
        kc = LCard()
        kc._controls['back'] = {'key': 's'}
        kr = Rig(kc)
        kr.observe(100, combat=True, enemy_seen=True, enemy_yaw=0.5, enemy_pitch=0.0, hp=160, ammo_mag=18)
        def _kctx():
            b = kr.make_ctx()
            return TickContext(b.bb, b.snap, b.now_ns, b.actuator, b.emit, {**b.services, 'subgoal_monitor': object()})
        kr.bb.set('view', {'t_ns': kr.make_ctx().now_ns})
        kr.bb.set('threat_dist_band', 'mid')
        kr.bb.set('threat_dist_m', 4.5)
        eng = EngageEnemy()
        eng.start(_kctx())
        kr.sent.clear()
        eng.tick(_kctx())
        self.assertTrue(any(i.kind == 'hold' and i.key in ('a', 'd') and i.tag == 'combat_kite' for i in kr.sent))
        kr.observe(100, combat=True, enemy_seen=True, enemy_yaw=0.5, enemy_pitch=0.0, hp=160, ammo_mag=0)
        kr.bb.set('view', {'t_ns': kr.make_ctx().now_ns})
        kr.sent.clear()
        eng.tick(_kctx())
        self.assertTrue(any(i.kind == 'hold' and i.key == 's' and i.tag == 'combat_kite' for i in kr.sent))

    def test_v520_reviewer_p1_and_combat_clear_fixes(self) -> None:
        from agent.runtime.mission_breakaway import CombatBreakaway, _state as ba_state, breakaway_ready
        from agent.runtime.mission_leaves import PressPrompt, combat_prompt_usable, prompt_usable
        from agent.runtime.mission_weapon import weapon_switch_ready
        from agent.tests.test_mission_relocate import LCard

        # 1) P1-1: PressPrompt._press honors the same after_combat explicit mission_interact bypass as prompt_usable
        pc = LCard()
        pc._controls['advance'] = {'key': 'f', 'ms': 80}
        pc._mission['prompt'] = {'roi': 'prompt', 'control': 'advance', 'allow': ['talk'], 'semantic': True}
        pc._mission['safety_gate'] = {'after_combat_ms': 10000, 'threat_ms': 2000, 'confirm': 2, 'stale_ms': 5000, 'unknown_rest_ms': 3000}
        pr = Rig(pc)
        pr.observe(100, combat=False, hp=180)
        tp = pr.make_ctx().now_ns
        pr.bb.set('safety_gate', {'combat_end_ns': tp - 2_000_000_000})  # inside 10s after_combat window!
        pr.bb.set('objective', {'id': 'quest:4', 'text': 'Connect to the van.'})
        pr.bb.set('objective_dist', {'stable_m': 5, 'stable_t_ns': tp})
        pr.bb.set('text', {'prompt': {'text': 'Jack in', 't_ns': tp}})
        def _pctx():
            b = pr.make_ctx()
            return TickContext(b.bb, b.snap, b.now_ns, b.actuator, b.emit, {**b.services, 'subgoal_monitor': object()})
        self.assertTrue(prompt_usable(_pctx()))
        pp = PressPrompt()
        pp.start(_pctx())
        pr.sent.clear()
        self.assertIs(pp._press(_pctx(), 'jack in'), Status.RUNNING)
        self.assertTrue(any(i.kind == 'tap' and i.key == 'f' for i in pr.sent))
        # P2-3: pre-death objective_dist rejected & hp==0 rejected
        pr.observe(100, combat=True, hp=150, reticle_state='cyan')
        t_dead = pr.make_ctx().now_ns
        pr.bb.set('death_seen_ns', t_dead)
        pr.bb.set('objective_dist', {'stable_m': 5, 'stable_t_ns': t_dead - 500_000_000})
        pr.bb.set('text', {'prompt': {'text': 'Jack in', 't_ns': t_dead}})
        self.assertFalse(combat_prompt_usable(_pctx()))

        # 2) P1-2: mid-breakaway objective change (running=True) is NOT lost before reset!
        bc = LCard()
        bc._mission['retreat'] = {
            'run_ms': 3500, 'settle_ms': 1000, 'max_retreats': 3, 'hold_max_ms': 45000,
            'breakaway': {'near_m': 80, 'run_ms': 8000, 'close_m': 15, 'close_max': 3, 'hp_hits': 2, 'deaths': 1},
        }
        br = Rig(bc)
        br.observe(100, combat=True, hp=180, route_visible=True, route_bearing=10.0)
        ep = br.make_ctx().now_ns
        br.bb.set('combat_since_ns', ep)
        br.bb.set('objective', {'id': 'quest:2', 'text': 'Reach the van.'})
        br.bb.set('combat_breakaway', {'episode': ep, 'done': True, 'running': True, 'n': 3, 'count': 1, 'close_count': 3,
                                       'end_ns': ep, 'hits': (), 'chevron_ns': None, 'chevron_last_ns': None, 'close_strafes': 1, 'close_side': 'left'})
        def _bctx():
            b = br.make_ctx()
            return TickContext(b.bb, b.snap, b.now_ns, b.actuator, b.emit, {**b.services, 'subgoal_monitor': object()})
        ba_state(_bctx(), ep)  # seeds _breakaway_obj_key = quest:2
        # Objective changes WHILE running=True -> must NOT consume transition yet
        br.bb.set('objective', {'id': 'quest:4', 'text': 'Connect to the van.'})
        self.assertEqual(ba_state(_bctx(), ep)['close_count'], 3)
        self.assertEqual(br.bb.get('_breakaway_obj_key'), 'quest:2')
        # Once running becomes False -> resets close_count to 0 cleanly!
        br.bb.set('combat_breakaway', {**br.bb.get('combat_breakaway'), 'running': False})
        self.assertEqual(ba_state(_bctx(), ep)['close_count'], 0)
        self.assertEqual(br.bb.get('_breakaway_obj_key'), 'quest:4')

        # 3) Combat-clear quest objective ('Deal with the enemies...') suppresses non-shooting breakaway!
        br.bb.set('objective', {'id': 'quest:3', 'text': 'Deal with the enemies near the van.'})
        br.bb.set('objective_dist', {'stable_m': 8, 'stable_t_ns': br.make_ctx().now_ns})
        br.advance(5000)
        br.observe(0, combat=True, hp=160, route_visible=True, route_bearing=5.0)
        br.bb.set('objective_dist', {'stable_m': 8, 'stable_t_ns': br.make_ctx().now_ns})
        self.assertFalse(breakaway_ready(_bctx()))
        # Switching to 'Connect to the van.' allows close approach again!
        br.bb.set('objective', {'id': 'quest:4', 'text': 'Connect to the van.'})
        self.assertTrue(breakaway_ready(_bctx()))

        # 4) P1-3: _follow turns toward 40 deg AffordanceMap doorway even with multi-branch route & >35 deg JUMP_DEG
        ba = CombatBreakaway()
        ba.start(_bctx())
        br.observe(100, combat=True, hp=160, route_visible=True, route_bearing=0.0, route_branches=(0.0, -90.0))
        ba._follow(_bctx())  # seeds RouteSteer._set with multi-branch (0.0, -90.0)
        br.observe(100, combat=True, hp=160, route_visible=True, route_bearing=0.0, route_branches=(0.0, -90.0))
        pr_aff = np.zeros((16, 4), dtype=np.float32)
        pr_aff[4:12, 2] = 0.90   # wide center blocker
        pr_aff[15, 0] = 0.95     # clear doorway at +37.5 deg (> JUMP_DEG=35!)
        br.bb.set('affordance', summarize_affordance(pr_aff, t_ns=br.make_ctx().now_ns, hfov_deg=80.0))
        br.sent.clear()
        ba._follow(_bctx())
        self.assertTrue(any(i.kind == 'move' and i.dx > 0 for i in br.sent))

        # 5) P2-1: 15s empty-ammo retry does NOT switch off a non-empty slot during 1-frame pre-confirm window
        wc = FakeCard()
        wc._mission['weapon'] = {'switch': {'keys': ['1', '2', '3'], 'wait_ms': 1500, 'tap_ms': 80}}
        wr = Rig(wc)
        wr.observe(100, combat=True, hp=150, ammo_mag=0, ammo_reserve=0)
        wep = wr.make_ctx().now_ns
        wr.bb.set('combat_since_ns', wep)
        wr.bb.set('ammo_empty', True)
        wr.bb.set('combat_weapon', {'episode': wep, 'slot': '2', 'tries': 3, 'last_ns': wep})
        wr.observe(16000, combat=True, hp=150, ammo_mag=12, ammo_reserve=40)  # non-empty 1-frame read!
        wb = wr.make_ctx()
        self.assertFalse(weapon_switch_ready(TickContext(wb.bb, wb.snap, wb.now_ns, wb.actuator, wb.emit, {**wb.services, 'subgoal_monitor': object()})))

    def test_v521_head_peek_regex_and_dead_quest_guard(self) -> None:
        from agent.runtime.mission_breakaway import _is_clear_enemy_objective
        from agent.runtime.mission_monitor import MissionMonitor

        # 1) One-shot upward head-peek micro-nudge on FINE cyan cover (NEVER shoots cyan; holds on first red!)
        hc = FakeCard(align_deg=5, turn_gain=0.85, pitch_scale=1.0, cyan_unlock_streak=2,
                      survive={'lost_ms': 1200, 'glitch_ms': 400, 'cyan_streak': 1})
        hr = Rig(hc)
        hr.observe(100, combat=True, enemy_seen=True, enemy_yaw=0.2, enemy_pitch=0.1, hp=160, reticle_state='cyan')
        def _hctx():
            b = hr.make_ctx()
            return TickContext(b.bb, b.snap, b.now_ns, b.actuator, b.emit, {**b.services, 'subgoal_monitor': object()})
        eng = EngageEnemy()
        eng.start(_hctx())
        hr.sent.clear()
        self.assertIs(eng.tick(_hctx()), Status.RUNNING)  # did NOT exit cyan yet; nudged UP!
        self.assertTrue(eng._head_peek_tried)
        self.assertTrue(any(i.kind == 'move' and i.dy < 0 for i in hr.sent))
        self.assertFalse(any(i.key == 'mouse_left' for i in hr.sent))
        # First red frame after nudge (pitch=+1.8 deg) holds steady instead of pulling back down onto planter!
        hr.observe(200, combat=True, enemy_seen=True, enemy_yaw=0.2, enemy_pitch=1.8, hp=160, reticle_state='red')
        hr.bb.set('reticle_red_streak', {'n': 1, 'frame_id': hr.bb.get('obs').frame_id, 't_ns': hr.make_ctx().now_ns})
        hr.sent.clear()
        self.assertIs(eng.tick(_hctx()), Status.RUNNING)
        self.assertFalse(any(i.kind == 'move' and i.dy > 0 for i in hr.sent))
        # If instead a solid wall stays cyan at pitch=+1.8, exits cyan cleanly without oscillating!
        hr2 = Rig(hc)
        hr2.observe(100, combat=True, enemy_seen=True, enemy_yaw=0.2, enemy_pitch=0.1, hp=160, reticle_state='cyan')
        def _h2():
            b = hr2.make_ctx()
            return TickContext(b.bb, b.snap, b.now_ns, b.actuator, b.emit, {**b.services, 'subgoal_monitor': object()})
        e2 = EngageEnemy()
        e2.start(_h2())
        e2.tick(_h2())
        hr2.observe(200, combat=True, enemy_seen=True, enemy_yaw=0.2, enemy_pitch=1.8, hp=160, reticle_state='cyan')
        self.assertIs(e2.tick(_h2()), Status.SUCCESS)  # ended reason='cyan'

        # 2) Reviewer P2 regex: word boundaries & negation prevent 'skill' / "don't kill" false matches
        self.assertTrue(_is_clear_enemy_objective('Deal with the enemies near the van.'))
        self.assertTrue(_is_clear_enemy_objective('Defeat'))
        self.assertFalse(_is_clear_enemy_objective('Use technical skill check.'))
        self.assertFalse(_is_clear_enemy_objective("Don't kill the guard."))
        self.assertFalse(_is_clear_enemy_objective('Connect to the van.'))

        # 3) MissionMonitor(subgoal=True) ignores quest OCR transitions while HP == 0 (death-ragdoll aggro drop)
        qc = FakeCard()
        qc._mission['quest'] = {'roi': 'quest', 'stable_reads': 2, 'min_change': 0.25, 'min_chars': 5}
        emitted = []
        mon = MissionMonitor(qc, lambda s, k, d: emitted.append((k, d)), subgoal=True)
        bb = Blackboard()
        bel = SimpleNamespace(state_class='gameplay', since_ns=0)
        for i in range(1, 4):
            obs = Observation(i * 500_000_000, i, 'gameplay', 0.95, {'hp': 0})
            mon.update({'belief': bel, 'obs': obs, 'text': {'quest': {'text': 'Connect to the van.', 't_ns': i * 500_000_000}}}, i * 500_000_000, bb)
        self.assertEqual([k for k, _ in emitted if k == 'objective_start'], [])

    def test_v523_melee_fallback_radar_antiflip_ads_debounce_and_cyan_bail(self) -> None:
        from agent.runtime.mission_ads import ads_active, ads_engage, ads_guard
        from agent.runtime.mission_breakaway import breakaway_ready
        from agent.runtime.mission_combat import EngageEnemy, _melee_fallback_active, enemy_engageable, fire_reticle_red
        from agent.runtime.mission_hitturn import radar_turn_ready, turn_to_radar
        from agent.runtime.mission_weapon import switch_weapon, weapon_switch_ready
        from agent.tests.test_mission_relocate import LCard

        # 1) Empty-ammo weapon_switch stays on confirmed melee slot '3' after checking '1' and '2',
        #    returns to remembered melee slot '2' if slot '3' is empty ranged, and avoids '1'->'1' no-op.
        wc = FakeCard()
        wc._mission['weapon'] = {'switch': {'keys': ['1', '2', '3'], 'wait_ms': 1500, 'tap_ms': 80}}
        wr = Rig(wc)
        wr.observe(100, combat=True, hp=140, weapon_drawn=True, weapon_class='pistol', ammo_mag=0, ammo_reserve=0)
        ep = wr.make_ctx().now_ns
        wr.bb.set('combat_since_ns', ep)
        wr.bb.set('ammo_empty', True)
        wr.bb.set('ammo_confirmed', {'mag': 0, 'reserve': 0, 't_ns': ep})
        def _sg(rig):
            b = rig.make_ctx()
            return TickContext(b.bb, b.snap, b.now_ns, b.actuator, b.emit, {**b.services, 'subgoal_monitor': object()})
        self.assertTrue(weapon_switch_ready(_sg(wr)))
        switch_weapon(_sg(wr))
        self.assertEqual(wr.sent[-1].key, '2')
        wr.observe(1600, combat=True, hp=130, weapon_drawn=True, weapon_class='pistol', ammo_mag=0, ammo_reserve=0)
        self.assertTrue(weapon_switch_ready(_sg(wr)))
        switch_weapon(_sg(wr))
        self.assertEqual(wr.sent[-1].key, '3')
        # Slot 3 is confirmed melee (e.g. satori) -> STOP switching! Do NOT revert to empty pistol '1'.
        wr.observe(1600, combat=True, hp=120, weapon_drawn=True, weapon_class='melee', ammo_mag=None, ammo_reserve=None)
        self.assertFalse(weapon_switch_ready(_sg(wr)))
        # Legacy mode (no subgoal_monitor) still cycles to '1' per original U6 contract.
        self.assertTrue(weapon_switch_ready(wr.make_ctx()))

        # Case B: slot '2' is melee, slot '3' is empty rifle -> switches back to '2' (not '1')!
        wr2 = Rig(wc)
        wr2.observe(100, combat=True, hp=140, weapon_drawn=True, weapon_class='pistol', ammo_mag=0, ammo_reserve=0)
        ep2 = wr2.make_ctx().now_ns
        wr2.bb.set('combat_since_ns', ep2)
        wr2.bb.set('ammo_empty', True)
        wr2.bb.set('ammo_confirmed', {'mag': 0, 'reserve': 0, 't_ns': ep2})
        switch_weapon(_sg(wr2))  # -> '2'
        wr2.observe(1600, combat=True, hp=135, weapon_drawn=True, weapon_class='melee', ammo_mag=None, ammo_reserve=None)
        self.assertTrue(weapon_switch_ready(_sg(wr2)))  # still probes slot '3' in case it is loaded
        switch_weapon(_sg(wr2))  # -> '3'
        wr2.observe(1600, combat=True, hp=130, weapon_drawn=True, weapon_class='rifle', ammo_mag=0, ammo_reserve=0)
        self.assertTrue(weapon_switch_ready(_sg(wr2)))
        switch_weapon(_sg(wr2))
        self.assertEqual(wr2.sent[-1].key, '2')

        # Case C: 15s extra retry on confirmed empty slot '1' cycles to '2' instead of no-op '1'->'1'
        wr3 = Rig(wc)
        wr3.observe(100, combat=True, hp=120, weapon_drawn=True, weapon_class='pistol', ammo_mag=0, ammo_reserve=0)
        ep3 = wr3.make_ctx().now_ns
        wr3.bb.set('combat_since_ns', ep3)
        wr3.bb.set('ammo_empty', True)
        wr3.bb.set('combat_weapon', {'episode': ep3, 'slot': '1', 'tries': 3, 'last_ns': ep3})
        wr3.observe(16000, combat=True, hp=110, weapon_drawn=True, weapon_class='pistol', ammo_mag=0, ammo_reserve=0)
        self.assertTrue(weapon_switch_ready(_sg(wr3)))
        switch_weapon(_sg(wr3))
        self.assertEqual(wr3.sent[-1].key, '2')

        # 2) Melee fallback combat closes with 'w' (never 's') and taps mouse_left only within reach (never fire_hold)
        mc = LCard()
        mc._controls['forward'] = {'key': 'w'}
        mc._controls['back'] = {'key': 's'}
        mc._mission['combat']['fire_hold'] = {'ms': 270, 'gap_ms': 150}
        mc._mission['combat']['reticle_red'] = {'streak': 2}
        mr = Rig(mc)
        mr.observe(100, combat=True, enemy_seen=True, enemy_yaw=0.5, enemy_pitch=0.0, hp=150,
                   weapon_drawn=True, weapon_class='melee', ammo_mag=None, ammo_reserve=None, reticle_state='cyan')
        mr.bb.set('ammo_empty', True)
        mr.bb.set('view', {'t_ns': mr.make_ctx().now_ns})
        mr.bb.set('threat_dist_m', 9.0)
        mr.bb.set('threat_dist_band', 'mid')
        self.assertTrue(_melee_fallback_active(_sg(mr)))
        self.assertFalse(_melee_fallback_active(mr.make_ctx()))  # legacy stays blocked
        self.assertTrue(enemy_engageable(_sg(mr)))
        self.assertFalse(enemy_engageable(mr.make_ctx()))
        eng = EngageEnemy()
        eng.start(_sg(mr))
        mr.sent.clear()
        eng.tick(_sg(mr))
        self.assertTrue(any(i.kind == 'hold' and i.key == 'w' for i in mr.sent))
        self.assertFalse(any(i.key == 'mouse_left' for i in mr.sent))  # 9.0 m is out of melee reach
        # Close in to 2.5 m -> taps mouse_left (never hold!) even on cyan reticle
        mr.observe(300, combat=True, enemy_seen=True, enemy_yaw=0.4, enemy_pitch=0.0, hp=145,
                   weapon_drawn=True, weapon_class='melee', ammo_mag=None, ammo_reserve=None, reticle_state='cyan')
        mr.bb.set('view', {'t_ns': mr.make_ctx().now_ns})
        mr.bb.set('threat_dist_m', 2.5)
        mr.bb.set('threat_dist_band', 'near')
        mr.sent.clear()
        eng.tick(_sg(mr))
        self.assertTrue(any(i.kind == 'tap' and i.key == 'mouse_left' for i in mr.sent))
        self.assertFalse(any(i.kind == 'hold' and i.key == 'mouse_left' for i in mr.sent))
        # Red streak with melee_fb via fire_reticle_red also taps instead of fire_hold
        mr.observe(600, combat=True, enemy_seen=True, enemy_yaw=0.0, enemy_pitch=0.0, hp=140,
                   weapon_drawn=True, weapon_class='melee', ammo_mag=None, ammo_reserve=None, reticle_state='red')
        mr.bb.set('view', {'t_ns': mr.make_ctx().now_ns})
        mr.bb.set('reticle_red_streak', {'n': 3, 'frame_id': mr.bb.get('obs').frame_id, 't_ns': mr.make_ctx().now_ns})
        mr.sent.clear()
        self.assertIs(fire_reticle_red(_sg(mr)), Status.SUCCESS)
        self.assertTrue(any(i.kind == 'tap' and i.key == 'mouse_left' for i in mr.sent))
        self.assertFalse(any(i.kind == 'hold' and i.key == 'mouse_left' for i in mr.sent))

        # 3) radar_turn yields 1800ms after hit_turn and blocks +-110 deg opposite-sign ping-pong within 5s
        rc = FakeCard(
            hit_turn={'min_deg': 60, 'streak': 2, 'gap_ms': 2000, 'hold_ms': 1200, 'gain': 0.5, 'behind_gain': 1.0, 'target_ms': 1000},
            reflex={'radar_turn': True, 'radar_min_deg': 45, 'radar_max_dist': 48,
                    'radar_gap_ms': 2200, 'radar_gain': 0.85, 'radar_target_ms': 1100},
        )
        rr = Rig(rc)
        rr.observe(2000, combat=True, enemy_seen=False, hp=160, threat_alert_bearing_deg=-110.0, threat_alert_dist=30.0)
        rr.bb.set('combat_hit_turn', {'t_ns': rr.make_ctx().now_ns - 700_000_000, 'deg': 160.0, 'frame_id': 0})
        self.assertFalse(radar_turn_ready(rr.make_ctx()))  # yielded after fresh hit_turn
        rr.observe(1500, combat=True, enemy_seen=False, hp=160, threat_alert_bearing_deg=-110.0, threat_alert_dist=30.0)
        self.assertTrue(radar_turn_ready(rr.make_ctx()))
        self.assertIs(turn_to_radar(rr.make_ctx()), Status.SUCCESS)
        # 2.5s later opposite +110 deg without fresh hit -> suppressed!
        rr.observe(2500, combat=True, enemy_seen=False, hp=160, threat_alert_bearing_deg=110.0, threat_alert_dist=25.0)
        self.assertFalse(radar_turn_ready(rr.make_ctx()))
        # Fresh hit allows immediate opposite turn once gap_ms passed
        rr.bb.set('hit_ns', rr.make_ctx().now_ns)
        self.assertTrue(radar_turn_ready(rr.make_ctx()))

        # 4) ADS bridges single 100ms cyan recoil flicker in subgoal mode, releases at >=220ms, waits 750ms cooldown
        ac = FakeCard(ads={'enabled': True, 'key': 'mouse_right', 'min_dist_m': 6.0, 'release_dist_m': 4.2, 'align_deg': 16.0})
        ar = Rig(ac)
        ar.observe(100, combat=True, enemy_seen=True, hp=160, weapon_class='pistol', reticle_state='red')
        ar.bb.set('view', {'t_ns': ar.make_ctx().now_ns})
        ar.bb.set('threat_dist_m', 10.0)
        ar.bb.set('threat_dist_band', 'mid')
        self.assertTrue(ads_engage(_sg(ar), yaw_deg=2.0, aligned_ok=True))
        ar.observe(100, combat=True, enemy_seen=True, hp=160, weapon_class='pistol', reticle_state='cyan')
        ar.bb.set('view', {'t_ns': ar.make_ctx().now_ns})
        ads_guard(_sg(ar))
        self.assertTrue(ads_active(_sg(ar)))  # 1st cyan tick bridged!
        ar.observe(250, combat=True, enemy_seen=True, hp=160, weapon_class='pistol', reticle_state='cyan')
        ar.bb.set('view', {'t_ns': ar.make_ctx().now_ns})
        ads_guard(_sg(ar))
        self.assertFalse(ads_active(_sg(ar)))  # persisted >=220ms -> released
        # Re-entry within 750ms after cyan_cover blocked
        ar.observe(200, combat=True, enemy_seen=True, hp=160, weapon_class='pistol', reticle_state='red')
        ar.bb.set('view', {'t_ns': ar.make_ctx().now_ns})
        self.assertFalse(ads_engage(_sg(ar), yaw_deg=1.0, aligned_ok=True))
        ar.observe(600, combat=True, enemy_seen=True, hp=160, weapon_class='pistol', reticle_state='red')
        ar.bb.set('view', {'t_ns': ar.make_ctx().now_ns})
        self.assertTrue(ads_engage(_sg(ar), yaw_deg=1.0, aligned_ok=True))

        # 5) Reviewer P2: hud_fadein does NOT wait 1.2s if a directional hit arc is already visible
        bc = LCard()
        bc._mission['retreat'] = {
            'run_ms': 3500, 'settle_ms': 1000, 'max_retreats': 3, 'hold_max_ms': 45000,
            'breakaway': {'near_m': 80, 'run_ms': 8000, 'hp_hits': 4, 'deaths': 1, 'max_per_combat': 2, 'stall_max': 2},
        }
        br = Rig(bc)
        br.observe(100, combat=True, hp=None, reticle_state='cyan', route_visible=True, route_bearing=10.0, hit_direction_deg=120.0)
        tb = br.make_ctx().now_ns
        br.bb.set('combat_since_ns', tb)
        br.bb.set('objective_dist', {'stable_m': 45, 'stable_t_ns': tb})
        br.bb.set('breakaway', {'objective_deaths': 1})
        self.assertTrue(breakaway_ready(_sg(br)))

        # 6) Zero-shot aligned cyan bailout (2..5 deg drift) releases engage early before 6s budget
        cc = FakeCard()
        cc._mission['combat']['align_deg'] = 5.0
        cc._mission['combat']['survive'] = {'lost_ms': 1200, 'glitch_ms': 400, 'cyan_streak': 2}
        cr = Rig(cc)
        cr.observe(100, combat=True, enemy_seen=True, enemy_yaw=3.5, enemy_pitch=0.0, hp=160, reticle_state='cyan')
        ce = EngageEnemy()
        ce.start(_sg(cr))
        res = None
        for _ in range(7):
            res = ce.tick(_sg(cr))
            if res is Status.SUCCESS:
                break
            cr.observe(250, combat=True, enemy_seen=True, enemy_yaw=3.5, enemy_pitch=0.0, hp=160, reticle_state='cyan')
        self.assertIs(res, Status.SUCCESS)

    def test_v524_reviewer_p1_p2_and_pitch_restore_clamp(self) -> None:
        from agent.runtime.mission_ads import ads_active, ads_engage, ads_guard
        from agent.runtime.mission_combat import EngageEnemy, pitch_restore_pending, restore_pitch
        from agent.runtime.mission_weapon import switch_weapon, weapon_switch_ready
        from agent.tests.test_mission_relocate import LCard

        def _sg(rig):
            b = rig.make_ctx()
            return TickContext(b.bb, b.snap, b.now_ns, b.actuator, b.emit, {**b.services, 'subgoal_monitor': object()})

        # 1) P1: 1-frame heal/dodge flicker (weapon_drawn=None, weapon_class='unknown', partial OCR)
        #    MUST NOT drop confirmed melee slot '3' back onto empty pistol '1'!
        wc = FakeCard()
        wc._mission['weapon'] = {'switch': {'keys': ['1', '2', '3'], 'wait_ms': 1500, 'tap_ms': 80}}
        wr = Rig(wc)
        wr.observe(100, combat=True, hp=140, weapon_drawn=True, weapon_class='pistol', ammo_mag=0, ammo_reserve=0)
        ep = wr.make_ctx().now_ns
        wr.bb.set('combat_since_ns', ep)
        wr.bb.set('ammo_empty', True)
        wr.bb.set('ammo_confirmed', {'mag': 0, 'reserve': 0, 't_ns': ep})
        switch_weapon(_sg(wr))  # 1->2
        wr.observe(1600, combat=True, hp=135, weapon_drawn=True, weapon_class='pistol', ammo_mag=0, ammo_reserve=0)
        switch_weapon(_sg(wr))  # 2->3
        wr.observe(1600, combat=True, hp=130, weapon_drawn=True, weapon_class='melee', ammo_mag=None, ammo_reserve=None)
        self.assertFalse(weapon_switch_ready(_sg(wr)))  # locks slot '3' as confirmed melee
        # Flicker A: MaxDoc heal hides weapon_drawn -> MUST stay on '3'
        wr.observe(100, combat=True, hp=125, weapon_drawn=None, weapon_class=None, ammo_mag=None, ammo_reserve=None)
        self.assertFalse(weapon_switch_ready(_sg(wr)))
        # Flicker B: weapon_class='unknown' + partial OCR (None, 0) -> MUST stay on '3'
        wr.observe(100, combat=True, hp=125, weapon_drawn=True, weapon_class='unknown', ammo_mag=None, ammo_reserve=0)
        self.assertFalse(weapon_switch_ready(_sg(wr)))
        # Real swallowed tap (confirmed empty ranged (0, 0) on '3') -> DOES switch!
        wr.observe(100, combat=True, hp=120, weapon_drawn=True, weapon_class='pistol', ammo_mag=0, ammo_reserve=0)
        self.assertTrue(weapon_switch_ready(_sg(wr)))

        # 2) P2-1: swallowed return tap to saved_melee re-presses saved_melee immediately (15s, not 30s),
        #    and when saved_melee is None, full round-robin covers slot '3' too (1->2->3->1).
        wr2 = Rig(wc)
        wr2.observe(100, combat=True, hp=120, weapon_drawn=True, weapon_class='pistol', ammo_mag=0, ammo_reserve=0)
        ep2 = wr2.make_ctx().now_ns
        wr2.bb.set('combat_since_ns', ep2)
        wr2.bb.set('ammo_empty', True)
        wr2.bb.set('_weapon_empty_melee', {'episode': ep2, 'slot': '2', 'confirmed': True})
        wr2.bb.set('combat_weapon', {'episode': ep2, 'slot': '2', 'tries': 3, 'last_ns': ep2})
        wr2.observe(16000, combat=True, hp=110, weapon_drawn=True, weapon_class='pistol', ammo_mag=0, ammo_reserve=0)
        self.assertTrue(weapon_switch_ready(_sg(wr2)))
        switch_weapon(_sg(wr2))
        self.assertEqual(wr2.sent[-1].key, '2')

        wr3 = Rig(wc)
        wr3.observe(100, combat=True, hp=120, weapon_drawn=True, weapon_class='pistol', ammo_mag=0, ammo_reserve=0)
        ep3 = wr3.make_ctx().now_ns
        wr3.bb.set('combat_since_ns', ep3)
        wr3.bb.set('ammo_empty', True)
        wr3.bb.set('combat_weapon', {'episode': ep3, 'slot': '2', 'tries': 4, 'last_ns': ep3})
        wr3.observe(16000, combat=True, hp=110, weapon_drawn=True, weapon_class='pistol', ammo_mag=0, ammo_reserve=0)
        switch_weapon(_sg(wr3))
        self.assertEqual(wr3.sent[-1].key, '3')

        # 3) P2-2: ADS cyan<->unknown flicker does NOT reset the 220ms cyan_cover debounce timer
        ac = FakeCard(ads={'enabled': True, 'key': 'mouse_right', 'min_dist_m': 6.0, 'release_dist_m': 4.2, 'align_deg': 16.0})
        ar = Rig(ac)
        ar.observe(100, combat=True, enemy_seen=True, hp=160, weapon_class='pistol', reticle_state='red')
        ar.bb.set('view', {'t_ns': ar.make_ctx().now_ns})
        ar.bb.set('threat_dist_m', 10.0)
        ar.bb.set('threat_dist_band', 'mid')
        self.assertTrue(ads_engage(_sg(ar), yaw_deg=1.0, aligned_ok=True))
        ar.observe(100, combat=True, enemy_seen=True, hp=160, weapon_class='pistol', reticle_state='cyan')
        ar.bb.set('view', {'t_ns': ar.make_ctx().now_ns})
        ads_guard(_sg(ar))
        self.assertTrue(ads_active(_sg(ar)))
        ar.observe(120, combat=True, enemy_seen=True, hp=160, weapon_class='pistol', reticle_state='unknown')
        ar.bb.set('view', {'t_ns': ar.make_ctx().now_ns})
        ads_guard(_sg(ar))  # unknown must NOT reset cyan_since_ns!
        ar.observe(120, combat=True, enemy_seen=True, hp=160, weapon_class='pistol', reticle_state='cyan')
        ar.bb.set('view', {'t_ns': ar.make_ctx().now_ns})
        ads_guard(_sg(ar))  # elapsed 240ms >= 220ms -> releases!
        self.assertFalse(ads_active(_sg(ar)))

        # 4) P2-3: melee fallback stops slashing thin cover on cyan after 4 consecutive cyan swings
        mc = LCard()
        mc._controls['forward'] = {'key': 'w'}
        mc._controls['back'] = {'key': 's'}
        mc._mission['combat']['engage_ms'] = 8000
        mc._mission['combat']['fire_interval_ms'] = 250
        mr = Rig(mc)
        mr.observe(100, combat=True, enemy_seen=True, enemy_yaw=0.2, enemy_pitch=0.0, hp=150,
                   weapon_drawn=True, weapon_class='melee', ammo_mag=None, ammo_reserve=None, reticle_state='cyan')
        mr.bb.set('ammo_empty', True)
        mr.bb.set('view', {'t_ns': mr.make_ctx().now_ns})
        mr.bb.set('threat_dist_m', 2.4)
        mr.bb.set('threat_dist_band', 'near')
        eng = EngageEnemy()
        eng.start(_sg(mr))
        res = None
        for _ in range(8):
            res = eng.tick(_sg(mr))
            if res is Status.SUCCESS:
                break
            mr.observe(500, combat=True, enemy_seen=True, enemy_yaw=0.2, enemy_pitch=0.0, hp=150,
                       weapon_drawn=True, weapon_class='melee', ammo_mag=None, ammo_reserve=None, reticle_state='cyan')
            mr.bb.set('view', {'t_ns': mr.make_ctx().now_ns})
        self.assertIs(res, Status.SUCCESS)
        self.assertEqual(eng._melee_cyan_swings, 4)
        self.assertEqual([d['reason'] for _, k, d in mr.events if k == 'engage_end'][-1], 'cyan')

        # 5) Post-combat sky-fling clamp: +460 recoil counter-pitch units capped to <=60 upward undo in subgoal mode
        pr = Rig(FakeCard())
        pr.observe(100, combat=False, enemy_seen=False, hp=200)
        pr.bb.set('combat_engage', {'pitch_pending_units': 0, 'combat_pitch_units': 460})
        self.assertTrue(pitch_restore_pending(_sg(pr)))
        pr.sent.clear()
        self.assertIs(restore_pitch(_sg(pr)), Status.SUCCESS)
        total_dy = sum(i.dy for i in pr.sent if i.kind == 'move')
        self.assertEqual(total_dy, -60)  # NOT -460 sky-fling!
        self.assertFalse(pitch_restore_pending(_sg(pr)))
        # Opposite cancel case (pending=-60, raw_cp=+460 -> raw_total=+400 -> clamped to +60, sends -60)
        pr.bb.set('combat_engage', {'pitch_pending_units': -60, 'combat_pitch_units': 460})
        pr.sent.clear()
        self.assertIs(restore_pitch(_sg(pr)), Status.SUCCESS)
        self.assertEqual(sum(i.dy for i in pr.sent if i.kind == 'move'), -60)
        self.assertFalse(pitch_restore_pending(_sg(pr)))
        # P1 path: EngageEnemy._finish moved carried_combat (+460) into pitch_pending_units on combat_off
        pr.bb.set('combat_engage', {'pitch_pending_units': 460, 'combat_pitch_units': 0})
        pr.sent.clear()
        self.assertIs(restore_pitch(_sg(pr)), Status.SUCCESS)
        self.assertEqual(sum(i.dy for i in pr.sent if i.kind == 'move'), -60)
        self.assertFalse(pitch_restore_pending(_sg(pr)))
        # Legacy mode preserves exact raw_cp undo
        pr.bb.set('combat_engage', {'pitch_pending_units': 0, 'combat_pitch_units': 200})
        pr.sent.clear()
        self.assertIs(restore_pitch(pr.make_ctx()), Status.SUCCESS)
        self.assertEqual(sum(i.dy for i in pr.sent if i.kind == 'move'), -200)

    def test_v526_eye_level_direct_marker_skips_preemptive_elevation_hijack(self) -> None:
        clk = FakeClock()
        src = FakeFrameSource(clk, _img(30))
        mon = SubgoalMonitor(FakeCard(), advisor=FakeAdvisor(), frame_source=src)
        bb = Blackboard()
        bel = SimpleNamespace(state_class='gameplay', version=1)
        now = clk()
        mon._elev_up_until_ns = now + 10_000_000_000  # latched upward UI chevron
        # Eye-level in-frame marker (my=0.55) with visible walking route -> do NOT preemptively hijack!
        obs_eye = Observation(now, 1, 'gameplay', 0.95, {
            'combat': False, 'marker_seen': True, 'marker_edge': 'none', 'marker_x': 0.46, 'marker_y': 0.55,
            'route_visible': True, 'route_bearing': 8.0,
        })
        mon.update({'belief': bel, 'obs': obs_eye, 'objective_dist': {'stable_m': 10, 'stable_t_ns': now}}, now, bb)
        self.assertFalse(mon._last_trapped)
        self.assertFalse(mon._last_overhead_mode)
        # v5.49 Navigation-First: overhead marker (my=0.22) defers to follow_route while route_visible=True,
        # and hijacks promptly as elevation_chevron_up once route_visible drops to False.
        now2 = now + 200_000_000
        obs_hi = Observation(now2, 2, 'gameplay', 0.95, {
            'combat': False, 'marker_seen': True, 'marker_edge': 'none', 'marker_x': 0.46, 'marker_y': 0.22,
            'route_visible': True, 'route_bearing': 8.0,
        })
        mon.update({'belief': bel, 'obs': obs_hi, 'objective_dist': {'stable_m': 10, 'stable_t_ns': now2}}, now2, bb)
        self.assertFalse(mon._last_trapped)
        now3 = now2 + 200_000_000
        obs_hi_noroute = Observation(now3, 3, 'gameplay', 0.95, {
            'combat': False, 'marker_seen': True, 'marker_edge': 'none', 'marker_x': 0.46, 'marker_y': 0.22,
            'route_visible': False,
        })
        mon.update({'belief': bel, 'obs': obs_hi_noroute, 'objective_dist': {'stable_m': 10, 'stable_t_ns': now3}}, now3, bb)
        self.assertFalse(mon._last_trapped)  # v5.50: debounce brief (<2.5s) route_visible drop
        now4 = now3 + 2_600_000_000
        obs_hi_noroute2 = Observation(now4, 4, 'gameplay', 0.95, {
            'combat': False, 'marker_seen': True, 'marker_edge': 'none', 'marker_x': 0.46, 'marker_y': 0.22,
            'route_visible': False,
        })
        mon.update({'belief': bel, 'obs': obs_hi_noroute2, 'objective_dist': {'stable_m': 10, 'stable_t_ns': now4}}, now4, bb)
        self.assertTrue(mon._last_trapped)
        self.assertEqual(mon._last_trap_reason, 'elevation_chevron_up')
        self.assertTrue(mon._last_overhead_mode)

    def test_v527_combat_relocate_sharpness_wedge_and_front_alert(self) -> None:
        from agent.runtime.mission_relocate import CombatRelocate, relocate_ready
        from agent.tests.test_mission_combat import FakeCard, Rig

        class RCard(FakeCard):
            def __init__(self) -> None:
                super().__init__()
                self._controls = {
                    'forward': {'key': 'w'}, 'back': {'key': 's'},
                    'left': {'key': 'a'}, 'right': {'key': 'd'},
                    'look': {'units_per_degree': 18.95},
                }
                self._mission['retreat'] = {
                    'run_ms': 3500, 'settle_ms': 1000, 'max_retreats': 3, 'hold_max_ms': 45000,
                    'relocate': {'stall_ms': 3000, 'strafe_ms': 1000, 'advance_ms': 2000},
                }

        sg_mon = SimpleNamespace()

        def _sg(rig: Rig) -> TickContext:
            c = rig.make_ctx()
            return TickContext(c.bb, c.snap, c.now_ns, c.actuator, c.emit, {**c.services, 'subgoal_monitor': sg_mon})

        def _set_depth(rig: Rig, *, front_blocked: bool, sl: float, sr: float) -> None:
            now = rig.make_ctx().now_ns
            rig.bb.update({'view': {'t_ns': now}, 'front_blocked': front_blocked,
                           'side_open_left': sl, 'side_open_right': sr})

        # 1) NO_TARGET stall = 1300ms (subgoal) vs 3000ms (legacy)
        r = Rig(RCard())
        r.observe(100, combat=True, enemy_seen=False, hp=180, reticle_state='unknown')
        ep = r.make_ctx().now_ns
        r.bb.set('combat_since_ns', ep)
        r.bb.set('combat_seen_ns', ep)
        r.observe(1200, combat=True, enemy_seen=False, hp=180, reticle_state='unknown')
        self.assertFalse(relocate_ready(_sg(r)))
        r.observe(150, combat=True, enemy_seen=False, hp=180, reticle_state='unknown')
        self.assertTrue(relocate_ready(_sg(r)))
        self.assertFalse(relocate_ready(r.make_ctx()))

        # 2) CYAN stall = 1800ms (subgoal) vs 3000ms (legacy)
        rc = Rig(RCard())
        rc.observe(100, combat=True, enemy_seen=True, hp=180, reticle_state='cyan')
        ep_c = rc.make_ctx().now_ns
        rc.bb.set('combat_since_ns', ep_c)
        rc.bb.set('combat_seen_ns', ep_c)
        rc.observe(1700, combat=True, enemy_seen=True, hp=180, reticle_state='cyan')
        self.assertFalse(relocate_ready(_sg(rc)))
        rc.observe(150, combat=True, enemy_seen=True, hp=180, reticle_state='cyan')
        self.assertTrue(relocate_ready(_sg(rc)))
        self.assertFalse(relocate_ready(rc.make_ctx()))

        # 3) Wedged 3-side escape: wall_strafes=1 -> 1-shot back ('s', <=700ms) + watchdog-safe halt outside gameplay
        rw = Rig(RCard())
        rw.observe(100, combat=True, enemy_seen=False, hp=170)
        ep_w = rw.make_ctx().now_ns
        rw.bb.set('combat_since_ns', ep_w)
        rw.bb.set('combat_seen_ns', ep_w)
        rw.bb.set('_relocate_osc', {'episode': ep_w, 'last_key': 'd', 'osc': 0, 'wall_strafes': 1, 'backed': False, 'last_end_ns': ep_w})
        _set_depth(rw, front_blocked=True, sl=0.0, sr=0.0)
        rel = CombatRelocate()
        rel.start(_sg(rw))
        starts = [d for _, k, d in rw.events if k == 'relocate_start']
        self.assertEqual(starts[-1]['kind'], 'back')
        self.assertEqual(starts[-1]['key'], 's')
        rw.sent.clear()
        self.assertIs(rel.tick(_sg(rw)), Status.RUNNING)
        self.assertTrue(any(i.kind == 'hold' and i.key == 's' for i in rw.sent))
        # Flip bb.belief to pause before halt -> MUST NOT emit release('s')!
        rw.sent.clear()
        rw.bb.set('belief', SimpleNamespace(state_class='pause', version=9))
        rel.halt(_sg(rw))
        self.assertFalse(any(i.kind == 'release' and i.key == 's' for i in rw.sent))

        # Already backed=True & still wedged without route/retreat_open -> +-135 deg wall_escape_bearing
        rw.bb.set('belief', SimpleNamespace(state_class='gameplay', version=10))
        rw.bb.set('_relocate_osc', {'episode': ep_w, 'last_key': None, 'osc': 0, 'wall_strafes': 1, 'backed': True, 'last_end_ns': ep_w})
        rel2 = CombatRelocate()
        rel2.start(_sg(rw))
        st2 = [d for _, k, d in rw.events if k == 'relocate_start'][-1]
        self.assertEqual(st2['kind'], 'advance')
        self.assertAlmostEqual(abs(st2['bearing']), 135.0, places=1)

        # 4) Front-alert advance: NO_TARGET & unblocked & alert < 45 deg -> advances even with default idle cyan crosshair!
        rf = Rig(RCard())
        rf.observe(100, combat=True, enemy_seen=False, hp=190, reticle_state='cyan',
                   threat_alert_bearing_deg=28.0, threat_alert_dist=55.0)
        ep_f = rf.make_ctx().now_ns
        rf.bb.set('combat_since_ns', ep_f)
        rf.bb.set('combat_seen_ns', ep_f)
        _set_depth(rf, front_blocked=False, sl=0.5, sr=0.5)
        # Idle default cyan with NO target & NO recent cyan engage end uses NO_TARGET_STALL_MS (1300ms)
        rf.observe(1350, combat=True, enemy_seen=False, hp=190, reticle_state='cyan',
                   threat_alert_bearing_deg=28.0, threat_alert_dist=55.0)
        _set_depth(rf, front_blocked=False, sl=0.5, sr=0.5)
        self.assertTrue(relocate_ready(_sg(rf)))
        rel_f = CombatRelocate()
        rel_f.start(_sg(rf))
        st_f = [d for _, k, d in rf.events if k == 'relocate_start'][-1]
        self.assertEqual(st_f['kind'], 'advance')
        self.assertAlmostEqual(st_f['bearing'], 28.0, places=1)
        # Real cyan cover (recent combat_cyan_end_ns within cyan_grace_ms) uses 1800ms stall & keeps strafing!
        rf2 = Rig(RCard())
        rf2.observe(100, combat=True, enemy_seen=False, hp=190, reticle_state='cyan',
                    threat_alert_bearing_deg=28.0, threat_alert_dist=55.0)
        ep_f2 = rf2.make_ctx().now_ns
        rf2.bb.update({'combat_since_ns': ep_f2, 'combat_seen_ns': ep_f2, 'combat_cyan_end_ns': ep_f2})
        rf2.observe(1400, combat=True, enemy_seen=False, hp=190, reticle_state='cyan',
                    threat_alert_bearing_deg=28.0, threat_alert_dist=55.0)
        _set_depth(rf2, front_blocked=False, sl=0.5, sr=0.5)
        self.assertFalse(relocate_ready(_sg(rf2)))
        rel_f2 = CombatRelocate()
        rel_f2.start(_sg(rf2))
        self.assertEqual([d for _, k, d in rf2.events if k == 'relocate_start'][-1]['kind'], 'strafe')

    def test_v527_combat_proactive_chevron_bail4_gamecard_and_p2_fixes(self) -> None:
        import json
        from pathlib import Path
        from agent.runtime.mission_breakaway import breakaway_ready
        from agent.runtime.mission_combat import (
            CYAN_ALIGN_BAIL_N, EngageEnemy, chevron_engageable, pitch_restore_pending, restore_pitch,
        )
        from agent.runtime.mission_monitor import MissionMonitor
        from agent.tests.test_mission_combat import FakeCard, Rig

        # C2 gamecard verification
        gc_path = Path(__file__).resolve().parents[2] / 'games' / 'cyberpunk2077' / 'gamecard.json'
        gc = json.loads(gc_path.read_text(encoding='utf-8'))
        self.assertEqual(gc['mission']['combat']['reflex']['radar_max_dist'], 68)
        self.assertEqual(gc['perception']['concepts']['enemy']['detectors'][0]['lone_chevron']['region'], [0.06, 0.15, 0.9, 0.74])
        self.assertEqual(CYAN_ALIGN_BAIL_N, 4)

        sg_mon = SimpleNamespace()

        def _sg(rig: Rig) -> TickContext:
            c = rig.make_ctx()
            return TickContext(c.bb, c.snap, c.now_ns, c.actuator, c.emit, {**c.services, 'subgoal_monitor': sg_mon})

        # C3: proactive chevron engage in subgoal combat (10s hit, or threat_alert_dist)
        rc = Rig(FakeCard())
        rc.observe(100, combat=True, enemy_seen=False, enemy_chevron=True,
                   enemy_chevron_yaw=2.0, enemy_chevron_pitch=0.0, hp=180)
        rc.bb.set('hit_ns', rc.make_ctx().now_ns)
        rc.observe(10_000, combat=True, enemy_seen=False, enemy_chevron=True,
                   enemy_chevron_yaw=2.0, enemy_chevron_pitch=0.0, hp=180)
        rc.bb.set('chevron_track', {'frame_id': rc.make_ctx().snap['obs'].frame_id, 'n': 2})
        self.assertFalse(chevron_engageable(rc.make_ctx()))      # legacy: > 6000ms -> False
        self.assertTrue(chevron_engageable(_sg(rc)))              # subgoal: <= 18000ms -> True
        rc.observe(20_000, combat=True, enemy_seen=False, enemy_chevron=True,
                   enemy_chevron_yaw=2.0, enemy_chevron_pitch=0.0, hp=180)
        rc.bb.set('chevron_track', {'frame_id': rc.make_ctx().snap['obs'].frame_id, 'n': 2})
        self.assertFalse(chevron_engageable(_sg(rc)))             # > 18000ms and no alert/hit_dir -> False
        rc.observe(100, combat=True, enemy_seen=False, enemy_chevron=True,
                   enemy_chevron_yaw=2.0, enemy_chevron_pitch=0.0, hp=180, threat_alert_dist=52.0)
        rc.bb.set('chevron_track', {'frame_id': rc.make_ctx().snap['obs'].frame_id, 'n': 2})
        self.assertTrue(chevron_engageable(_sg(rc)))              # active minimap alert -> True
        self.assertFalse(chevron_engageable(rc.make_ctx()))       # legacy still False

        # C4a: CYAN_ALIGN_BAIL_N = 4 bails after 4 aligned off-fine cyan reads (head-peek on 3rd)
        bc = FakeCard()
        bc._mission['combat']['align_deg'] = 5.0
        bc._mission['combat']['engage_ms'] = 8000
        br = Rig(bc)
        br.observe(100, combat=True, enemy_seen=True, enemy_yaw=3.2, enemy_pitch=0.0, hp=180, reticle_state='cyan')
        eng_b = EngageEnemy()
        eng_b.start(_sg(br))
        res_b = None
        ticks_b = 0
        for _ in range(6):
            ticks_b += 1
            res_b = eng_b.tick(_sg(br))
            if res_b is Status.SUCCESS:
                break
            br.observe(300, combat=True, enemy_seen=True, enemy_yaw=3.2, enemy_pitch=0.0, hp=180, reticle_state='cyan')
        self.assertIs(res_b, Status.SUCCESS)
        self.assertEqual(ticks_b, 4)
        self.assertTrue(eng_b._head_peek_tried)
        self.assertEqual([d['reason'] for _, k, d in br.events if k == 'engage_end'][-1], 'cyan')

        # C5-A (P2-A): single-path post-combat pitch clamp (no -60 + -60 = -120 double undo)
        pc = FakeCard()
        pc._mission['combat']['keep_pitch_in_combat'] = True
        pr = Rig(pc)
        pr.observe(100, combat=True, enemy_seen=True, enemy_yaw=0.0, enemy_pitch=0.0, hp=190)
        eng_p = EngageEnemy()
        eng_p.start(_sg(pr))
        eng_p._pitch_units = 300
        pr.bb.set('combat_engage', dict(pr.bb.get('combat_engage') or {}, combat_pitch_units=160))
        pr.observe(100, combat=False, enemy_seen=False, hp=190)
        pr.sent.clear()
        self.assertIs(eng_p.tick(_sg(pr)), Status.FAILURE)
        self.assertEqual(sum(i.dy for i in pr.sent if i.kind == 'move'), 0)  # deferred to restore_pitch!
        self.assertTrue(pitch_restore_pending(_sg(pr)))
        self.assertIs(restore_pitch(_sg(pr)), Status.SUCCESS)
        self.assertEqual(sum(i.dy for i in pr.sent if i.kind == 'move'), -60)  # single clamp!
        self.assertFalse(pitch_restore_pending(_sg(pr)))

        # C5-B (P2-B): melee fallback cyan whiff swings do NOT bump bb.combat_fire_ns (hit_confirm=True does)
        mc = FakeCard()
        mc._controls = {'forward': {'key': 'w'}, 'back': {'key': 's'}, 'look': {'units_per_degree': 18.95}}
        mc._mission['combat']['engage_ms'] = 8000
        mc._mission['combat']['fire_interval_ms'] = 250
        mr = Rig(mc)
        mr.observe(100, combat=True, enemy_seen=True, enemy_yaw=0.2, enemy_pitch=0.0, hp=150,
                   weapon_drawn=True, weapon_class='melee', ammo_mag=None, ammo_reserve=None,
                   reticle_state='cyan', hit_confirm=False)
        mr.bb.set('ammo_empty', True)
        mr.bb.set('view', {'t_ns': mr.make_ctx().now_ns})
        mr.bb.set('threat_dist_m', 2.2)
        mr.bb.set('threat_dist_band', 'near')
        eng_m = EngageEnemy()
        eng_m.start(_sg(mr))
        for _ in range(5):
            if eng_m.tick(_sg(mr)) is Status.SUCCESS:
                break
            mr.observe(400, combat=True, enemy_seen=True, enemy_yaw=0.2, enemy_pitch=0.0, hp=150,
                       weapon_drawn=True, weapon_class='melee', ammo_mag=None, ammo_reserve=None,
                       reticle_state='cyan', hit_confirm=False)
            mr.bb.set('view', {'t_ns': mr.make_ctx().now_ns})
        self.assertEqual(eng_m._melee_cyan_swings, 4)
        self.assertIsNone(mr.bb.get('combat_fire_ns'))  # whiff swings did not reset relocate progress!
        # Confirmed hit DOES record combat_fire_ns
        mr.observe(400, combat=True, enemy_seen=True, enemy_yaw=0.2, enemy_pitch=0.0, hp=150,
                   weapon_drawn=True, weapon_class='melee', ammo_mag=None, ammo_reserve=None,
                   reticle_state='cyan', hit_confirm=True)
        mr.bb.set('view', {'t_ns': mr.make_ctx().now_ns})
        eng_m2 = EngageEnemy()
        eng_m2.start(_sg(mr))
        eng_m2.tick(_sg(mr))
        self.assertIsNotNone(mr.bb.get('combat_fire_ns'))

        # C4b + C5-C: 2-line clear-enemy latch across HUD swap + combat-flicker hud_fadein guard
        class BCard(FakeCard):
            def __init__(self) -> None:
                super().__init__()
                self._mission['retreat'] = {
                    'run_ms': 3500, 'settle_ms': 1000, 'max_retreats': 3, 'hold_max_ms': 45000,
                    'breakaway': {'near_m': 80, 'close_m': 15, 'close_deg': 60, 'min_deaths': 1},
                }

        bkr = Rig(BCard())
        bkr.observe(100, combat=True, enemy_seen=False, hp=200, route_visible=True, route_bearing=10.0)
        ep_b = bkr.make_ctx().now_ns
        bkr.bb.update({
            'combat_since_ns': ep_b, 'combat_seen_ns': ep_b,
            'objective_dist': {'stable_m': 10, 'stable_t_ns': ep_b},
            'objective': {'id': 1, 'text': 'Deal with the enemies near the van.'},
        })
        self.assertFalse(breakaway_ready(_sg(bkr)))
        self.assertEqual(bkr.bb.get('_clear_enemy_ep'), ep_b)
        # Swap to Line 1 'Reach the van.' or 'Take cover.' inside same combat episode -> 'close' still suppressed!
        bkr.bb.set('objective', {'id': 2, 'text': 'Reach the van.'})
        self.assertFalse(breakaway_ready(_sg(bkr)))
        bkr.bb.set('objective', {'id': 22, 'text': 'Take cover.'})
        self.assertFalse(breakaway_ready(_sg(bkr)))
        # Flicker carry requires _combat_end_ep == prev_clear (unrelated intermediate episode clears latch!)
        ep_b2 = ep_b + 5_000_000_000
        bkr.bb.update({
            'combat_since_ns': ep_b2, 'combat_seen_ns': ep_b2,
            '_combat_end_ns': ep_b2 - 1_000_000_000, '_combat_end_ep': ep_b + 1_000_000_000,
            'objective_dist': {'stable_m': 10, 'stable_t_ns': ep_b2},
        })
        bkr.observe(5000, combat=True, enemy_seen=False, hp=200, route_visible=True, route_bearing=10.0)
        self.assertTrue(breakaway_ready(_sg(bkr)))
        self.assertIsNone(bkr.bb.get('_clear_enemy_ep'))
        # Re-latch on ep_b2, then post-clear verb 'Connect to the van.' clears latch -> 'close' unlocked!
        bkr.bb.set('objective', {'id': 1, 'text': 'Deal with the enemies near the van.'})
        self.assertFalse(breakaway_ready(_sg(bkr)))
        bkr.bb.set('objective', {'id': 3, 'text': 'Connect to the van.'})
        self.assertTrue(breakaway_ready(_sg(bkr)))
        self.assertIsNone(bkr.bb.get('_clear_enemy_ep'))

        # C5-C: MissionMonitor sets _combat_end_ns and _combat_end_ep; flicker within 1.5s skips hud_fadein grace
        mm = MissionMonitor(BCard(), lambda *a: None)
        mbb = Blackboard({})
        bel_g = SimpleNamespace(state_class='gameplay', version=1)
        mm.update({'belief': bel_g, 'obs': Observation(1_000_000_000, 1, 'gameplay', 0.9, {'combat': True})}, 1_000_000_000, mbb)
        mm.update({'belief': bel_g, 'obs': Observation(2_000_000_000, 2, 'gameplay', 0.9, {'combat': False})}, 2_000_000_000, mbb)
        self.assertEqual(mbb.get('_combat_end_ns'), 2_000_000_000)
        self.assertEqual(mbb.get('_combat_end_ep'), 1_000_000_000)

        fr = Rig(BCard())
        fr.observe(500, combat=True, enemy_seen=False, hp=None, route_visible=True, route_bearing=10.0)
        ep_f = fr.make_ctx().now_ns
        fr.bb.update({
            'combat_since_ns': ep_f, 'combat_seen_ns': ep_f,
            'objective_dist': {'stable_m': 40, 'stable_t_ns': ep_f},
            'objective': {'id': 9, 'text': 'Reach the lobby.'},
            'breakaway': {'active': False, 'deaths': 1, 'objective': 'Reach the lobby.', 'objective_deaths': 1},
            '_combat_end_ns': ep_f - 5_000_000_000,  # 5s ago -> fresh combat -> hud_fadein active
        })
        self.assertFalse(breakaway_ready(_sg(fr)))
        fr.bb.set('_combat_end_ns', ep_f - 1_500_000_000)  # 1.5s ago -> flicker -> skip hud_fadein!
        self.assertTrue(breakaway_ready(_sg(fr)))

    def test_v527_nav_chevron_backfill_backstep_perimeter_and_prompt(self) -> None:
        from agent.perception.prompt_classifier import classify_prompt
        from agent.runtime.mission_leaves import _prompt_blocked_effective
        from agent.runtime.subgoal_leaves import detect_marker_up_chevron
        from agent.world.subgoal_memory import DepthSectors

        # N1: detect_marker_up_chevron rejects same-floor my>=0.48 even with yellow pixels in 3D & minimap
        class QCard(FakeCard):
            def quest_marker(self):
                return {'hsv_lo': [15, 120, 170], 'hsv_hi': [35, 255, 255], 'ref_width': 1280}

            def minimap_route(self):
                return {'roi': [0.85, 0.035, 0.969, 0.27]}

        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        # Yellow (RGB 250, 220, 20 -> HSV H~26) chevron above 3D marker at (640, 144) and (640, 403)
        for cy in (144, 403):
            img[cy - 14:cy - 11, 638:642] = (250, 220, 20)
        # Yellow isolated minimap up-chevron + circle below inside ROI [1088:1240, 25:194]
        img[80:83, 1150:1156] = (250, 220, 20)
        img[85:93, 1149:1157] = (250, 220, 20)
        self.assertTrue(detect_marker_up_chevron(img, QCard(), {'marker_seen': True, 'marker_edge': 'none', 'marker_x': 0.5, 'marker_y': 0.20}))
        self.assertFalse(detect_marker_up_chevron(img, QCard(), {'marker_seen': True, 'marker_edge': 'none', 'marker_x': 0.5, 'marker_y': 0.56}))
        # Minimap-only chevron: True when marker not in frame, False when same-floor my>=0.48
        img_mm = np.zeros((720, 1280, 3), dtype=np.uint8)
        img_mm[80:83, 1150:1156] = (250, 220, 20)
        img_mm[85:93, 1149:1157] = (250, 220, 20)
        self.assertTrue(detect_marker_up_chevron(img_mm, QCard(), {'marker_seen': False}))
        self.assertFalse(detect_marker_up_chevron(img_mm, QCard(), {'marker_seen': True, 'marker_edge': 'none', 'marker_x': 0.5, 'marker_y': 0.56}))

        # N2: start_dist_m=None backfill + <=18m tighter divergence leash (max_div=12)
        clk = FakeClock()
        src = FakeFrameSource(clk, _img(30))
        mon = SubgoalMonitor(FakeCard(), advisor=FakeAdvisor(), frame_source=src)
        bb = Blackboard({})
        bel = SimpleNamespace(state_class='gameplay', version=1)
        bb.set('belief', bel)
        obs0 = Observation(clk(), 1, 'gameplay', 0.95, {'marker_seen': False, 'route_visible': False})
        mon._activate_plan(
            goal_kind='walk_through_exit', target_world_yaw=0.0, commit_s=14,
            climb_taps=0, crouch=False, source='affordance', reason='test_nil',
            now_ns=clk(), snap={'belief': bel, 'obs': obs0}, stable_m=None, marker_y=None, overhead_mode=False,
        )
        self.assertIsNone(mon.plan.start_dist_m)
        clk.advance(1000)
        mon._check_active_plan({'belief': bel, 'obs': obs0}, clk(), 0.0, {}, None, stable_m=15, marker_y=None)
        self.assertEqual(mon.plan.start_dist_m, 15)
        clk.advance(1000)
        mon._check_active_plan({'belief': bel, 'obs': obs0}, clk(), 0.0, {}, None, stable_m=27, marker_y=None)
        self.assertIsNone(mon.plan)  # aborted at 15 + 12 = 27!
        self.assertEqual(mon.plans_diverged, 1)

        # N2 anti-runaway: close (15m) with marker behind rejects opposite affordance_open
        probs = np.zeros((16, 4), dtype=np.float32)
        probs[7:9, 0] = 0.95  # straight ahead (0 deg), opposite to behind (180 deg)
        amap = summarize_affordance(probs, t_ns=clk(), hfov_deg=80.0)
        obs_beh = Observation(clk(), 2, 'gameplay', 0.95, {'marker_seen': True, 'marker_edge': 'behind'})
        p_close = mon._start_fallback_plan(
            snap={'belief': bel, 'obs': obs_beh, 'affordance': amap}, now_ns=clk(), current_yaw=0.0,
            depth=None, stable_m=15, marker_y=None, overhead_mode=False, trap_reason='dist_stall',
        )
        self.assertNotEqual(p_close.source, 'affordance')

        # V1: close-range perimeter arc (<=12m, bump_loop) chooses +-55 deg tangent, commit_s=5, alternates on blacklist
        mon2 = SubgoalMonitor(FakeCard(), advisor=FakeAdvisor(), frame_source=src)
        d_right = DepthSectors(
            left_open=0.20, center_open=0.15, right_open=0.65,
            best_rel_deg=30.0, best_open=0.65, front_blocked=True,
            upper_climbable=False, hfov_deg=80.0, ceiling_close=0.2,
        )
        obs_van = Observation(clk(), 3, 'gameplay', 0.95, {'marker_seen': True, 'marker_edge': 'none', 'marker_bearing': 5.0})
        pa1 = mon2._start_fallback_plan(
            snap={'belief': bel, 'obs': obs_van, 'affordance': amap}, now_ns=clk(), current_yaw=0.0,
            depth=d_right, stable_m=8, marker_y=0.55, overhead_mode=False, trap_reason='bump_loop',
        )
        self.assertEqual(pa1.goal_kind, 'walk_through_exit')
        self.assertEqual(pa1.reason, 'bump_loop:perimeter_arc_+55')
        self.assertAlmostEqual(pa1.target_world_yaw, 60.0, places=1)
        self.assertEqual(round((pa1.commit_until_ns - pa1.created_ns) / 1e9), 5)
        mon2.memory.mark_failed(pa1.target_world_yaw, clk())
        pa2 = mon2._start_fallback_plan(
            snap={'belief': bel, 'obs': obs_van, 'affordance': amap}, now_ns=clk(), current_yaw=0.0,
            depth=d_right, stable_m=8, marker_y=0.55, overhead_mode=False, trap_reason='bump_loop',
        )
        self.assertEqual(pa2.reason, 'bump_loop:perimeter_arc_-55')
        self.assertAlmostEqual(pa2.target_world_yaw, 310.0, places=1)
        pa_beh = mon2._start_fallback_plan(
            snap={'belief': bel, 'obs': obs_beh}, now_ns=clk(), current_yaw=0.0,
            depth=d_right, stable_m=8, marker_y=None, overhead_mode=False, trap_reason='bump_loop',
        )
        self.assertEqual(pa_beh.goal_kind, 'turn_search')
        self.assertEqual(pa_beh.reason, 'bump_loop:close_face_target')

        # N3: turn_search nose-to-wall executes 1-shot 's' backstep (<=280ms lease) and is watchdog-safe on pause
        class WCard(FakeCard):
            def control(self, name: str):
                return {'forward': {'key': 'w'}, 'back': {'key': 's'}, 'look': {'units_per_degree': 18.95}}.get(name)

        # P2-6: marker_seen=True, edge='none', marker_bearing=None still falls back to route_bearing!
        obs_mb_none = Observation(clk(), 4, 'gameplay', 0.95, {
            'marker_seen': True, 'marker_edge': 'none', 'marker_bearing': None,
            'route_visible': True, 'route_bearing': 12.0,
        })
        mon3 = SubgoalMonitor(FakeCard(), advisor=FakeAdvisor(), frame_source=src)
        pa_rb = mon3._start_fallback_plan(
            snap={'belief': bel, 'obs': obs_mb_none}, now_ns=clk(), current_yaw=0.0,
            depth=d_right, stable_m=8, marker_y=0.55, overhead_mode=False, trap_reason='bump_loop',
        )
        self.assertEqual(pa_rb.reason, 'bump_loop:perimeter_arc_+55')
        self.assertAlmostEqual(pa_rb.target_world_yaw, 67.0, places=1)

        from agent.contracts import EVENT_DATA, EVENT_KINDS
        from agent.runtime.subgoal_leaves import _backstep_gameplay_ok
        from agent.timeline.schema import validate_event
        self.assertIn('turn_search_backstep', EVENT_KINDS)
        self.assertIn('turn_search_backstep', EVENT_DATA)

        wcard = WCard()
        sim = SimGame(clk)
        ev_ts: list[tuple[str, str, dict]] = []
        mon2._activate_plan(
            goal_kind='turn_search', target_world_yaw=90.0, commit_s=6,
            climb_taps=0, crouch=False, source='depth_fallback', reason='wall_spin',
            now_ns=clk(), snap={'belief': bel, 'obs': obs0}, stable_m=10, marker_y=0.5, overhead_mode=False,
        )
        act = ExecuteSubgoal()
        wall_grid = [[0.9] * 16 for _ in range(9)]
        snap_w = {'belief': bel, 'obs': obs0, 'view': {'grid': wall_grid, 'hfov_deg': 80.0}}
        ctx_w = TickContext(bb, snap_w, clk(), sim, lambda s, k, d: ev_ts.append((s, k, d)), {'card': wcard, 'subgoal_monitor': mon2})
        act.start(ctx_w)
        clk.advance(100)
        act.tick(TickContext(bb, snap_w, clk(), sim, lambda s, k, d: ev_ts.append((s, k, d)), {'card': wcard, 'subgoal_monitor': mon2}))
        s_holds = [i for i in sim.intents if i.kind == 'hold' and i.key == 's']
        self.assertTrue(s_holds)
        self.assertLessEqual(s_holds[0].ms, 280)
        ts_evs = [(s, k, d) for s, k, d in ev_ts if k == 'turn_search_backstep']
        self.assertTrue(ts_evs)
        s0, k0, d0 = ts_evs[0]
        self.assertIsNone(validate_event({'t_ns': clk(), 'src': s0, 'kind': k0, 'session': 's1', 'data': d0}))
        # P2-2: _backstep_gameplay_ok rejects missing .version and bool version=False
        for bad_bel in (SimpleNamespace(state_class='pause'), SimpleNamespace(state_class='unknown', version=False)):
            bad_bb = Blackboard({})
            bad_bb.set('belief', bad_bel)
            self.assertFalse(_backstep_gameplay_ok(TickContext(bad_bb, snap_w, clk(), sim, lambda *a: None, {})))
        # Flip bb.belief to pause before release -> must NOT emit release('s')!
        sim.intents.clear()
        bb.set('belief', SimpleNamespace(state_class='pause', version=2))
        clk.advance(400)
        act.halt(TickContext(bb, snap_w, clk(), sim, lambda *a: None, {'card': wcard, 'subgoal_monitor': mon2}))
        self.assertFalse(any(i.kind == 'release' and i.key == 's' for i in sim.intents))

        # V2: OCR typo aliases + threat safety gate for explicit mission_interact (non-combat)
        for raw, canon in (('Jackin', 'jack in'), ('Jock in', 'jack in'), ('Jack ln', 'jack in'),
                           ('Conneet', 'connect'), ('Connedt', 'connect'), ('Cornect', 'connect'),
                           ('Plug ln', 'plug in'), ('Plug 1n', 'plug in')):
            v = classify_prompt(raw)
            self.assertEqual((v.category, v.allow_press, v.matched_term), ('mission_interact', True, canon), raw)
        self.assertEqual(classify_prompt('Locked jackin').category, 'locked_or_blocked')
        self.assertEqual(classify_prompt('Get in jackin').category, 'vehicle_trap')
        self.assertEqual(classify_prompt('Plugin v2').category, 'unknown')
        self.assertEqual(classify_prompt('Disconnect personal link').category, 'unknown')

        from agent.runtime.mission_gate import prompt_block as _prompt_block

        class GCard(FakeCard):
            def mission(self):
                return {'safety_gate': {'after_combat_ms': 10000, 'threat_ms': 2000, 'confirm': 2, 'stale_ms': 5000, 'unknown_rest_ms': 3000}}

        now_p = 10_000_000_000
        cfg_p = {'roi': 'prompt', 'semantic': True, 'allow': ['talk'], 'deny': [], 'fresh_ms': 2000}

        def _pctx(text: str, *, combat: bool, use_sg: bool) -> TickContext:
            pbb = Blackboard({'safety_gate': {'threat_ns': now_p - 500_000_000}})
            psnap = {
                'belief': bel,
                'obs': Observation(now_p, 1, 'gameplay', 0.95, {'combat': combat, 'in_vehicle': False}),
                'text': {'prompt': {'text': text, 't_ns': now_p - 100_000_000}},
                'objective': {'id': 1, 'text': 'Connect to the van.'},
                'objective_dist': {'stable_m': 6, 'stable_t_ns': now_p - 200_000_000},
            }
            svcs = {'card': GCard(), 'subgoal_monitor': mon2} if use_sg else {'card': GCard()}
            return TickContext(pbb, psnap, now_p, sim, lambda *a: None, svcs)

        self.assertEqual(_prompt_block(_pctx('Jack in', combat=False, use_sg=True)), 'threat')
        self.assertFalse(_prompt_blocked_effective(_pctx('Jack in', combat=False, use_sg=True), cfg_p, {'combat': False}))
        self.assertFalse(_prompt_blocked_effective(_pctx('Conneet', combat=False, use_sg=True), cfg_p, {'combat': False}))
        self.assertTrue(_prompt_blocked_effective(_pctx('Take', combat=False, use_sg=True), cfg_p, {'combat': False}))
        self.assertTrue(_prompt_blocked_effective(_pctx('Jack in', combat=True, use_sg=True), cfg_p, {'combat': True}))
        self.assertTrue(_prompt_blocked_effective(_pctx('Jack in', combat=False, use_sg=False), cfg_p, {'combat': False}))

    def test_v529_fast_loop_tugofwar_shrunk_and_perimeter_protect(self) -> None:
        import json
        from pathlib import Path
        from agent.perception.fast import hsv_frame_scope, rgb_to_hsv_cached
        from agent.perception.marker_dist import DistParams, MarkerDistReader
        from agent.perception.quest_marker import MarkerParams
        from agent.perception.vision_bus import DEFAULT_VISION_HZ
        from agent.runtime.mission_combat import EngageEnemy
        from agent.runtime.mission_hitturn import _gain as ht_gain
        from agent.runtime.mission_relocate import CombatRelocate
        from agent.runtime.subgoal_leaves import detect_marker_up_chevron
        from agent.tests.test_mission_combat import FakeCard, Rig

        # 1) Shared thread-local HSV scope: reuses inside scope, never leaks after scope / in-place mutation
        arr = np.zeros((32, 32, 3), dtype=np.uint8)
        arr[:, :] = (255, 0, 0)
        with hsv_frame_scope(arr):
            h1 = rgb_to_hsv_cached(arr)
            h2 = rgb_to_hsv_cached(arr)
            self.assertIs(h1, h2)
            self.assertFalse(h1.flags.writeable)
        arr[:, :] = (0, 255, 0)
        h3 = rgb_to_hsv_cached(arr)
        self.assertIsNot(h1, h3)
        self.assertEqual(int(h3[0, 0, 0]), 60)

        # 2) VisionBus default Hz & gamecard hit_hold_ms
        self.assertEqual(DEFAULT_VISION_HZ, 12.0)
        gc_path = Path(__file__).resolve().parents[2] / 'games' / 'cyberpunk2077' / 'gamecard.json'
        gc = json.loads(gc_path.read_text(encoding='utf-8'))
        self.assertEqual(gc['mission']['combat']['reflex']['hit_hold_ms'], 950)

        # 3) SUBGOAL_LOOK_SETTLE_MS = 60ms (matches 30 FPS WGC capture) vs legacy 100ms
        sg_mon = SimpleNamespace()

        def _sg(rig: Rig) -> TickContext:
            c = rig.make_ctx()
            return TickContext(c.bb, c.snap, c.now_ns, c.actuator, c.emit, {**c.services, 'subgoal_monitor': sg_mon})

        r0 = Rig(FakeCard())
        r0.observe(100, combat=True, enemy_seen=True, hp=180)
        c0 = r0.make_ctx()
        c0.actuator.last_look_ns = c0.snap['obs'].t_ns - 50_000_000  # 50ms <= 60ms: still wait
        self.assertTrue(EngageEnemy._before_last_look(_sg(r0), c0.snap['obs']))
        c0.actuator.last_look_ns = c0.snap['obs'].t_ns - 70_000_000  # 70ms after look
        self.assertTrue(EngageEnemy._before_last_look(c0, c0.snap['obs']))         # legacy (<100ms): wait
        self.assertFalse(EngageEnemy._before_last_look(_sg(r0), c0.snap['obs']))   # subgoal (>60ms): ready!

        # 4) hit_turn rear-flank 115..145 deg gain=0.75 in subgoal mode, clamped to behind_gain
        r0.bb.set('hit_dir_streak', {'n': 2, 'sign': -1, 'deg': -134.7, 'behind_n': 0})
        ht_spec = {'streak': 2, 'gain': 0.5, 'behind_gain': 1.0}
        self.assertEqual(ht_gain(r0.make_ctx(), ht_spec), (False, 0.5))
        self.assertEqual(ht_gain(_sg(r0), ht_spec), (False, 0.75))
        self.assertEqual(ht_gain(_sg(r0), {'streak': 2, 'gain': 0.5, 'behind_gain': 0.65}), (False, 0.65))

        # 5) relocate(advance) suppresses >=40 deg route_bearing tug-of-war within 3.5s of hit_turn
        class RCard(FakeCard):
            def __init__(self) -> None:
                super().__init__()
                self._controls = {
                    'forward': {'key': 'w'}, 'back': {'key': 's'},
                    'left': {'key': 'a'}, 'right': {'key': 'd'},
                    'look': {'units_per_degree': 18.95},
                }
                self._mission['retreat'] = {
                    'run_ms': 3500, 'settle_ms': 1000, 'max_retreats': 3, 'hold_max_ms': 45000,
                    'relocate': {'stall_ms': 3000, 'strafe_ms': 1000, 'advance_ms': 2000},
                }

        rt = Rig(RCard())
        rt.observe(100, combat=True, enemy_seen=False, hp=150, route_visible=True, route_bearing=82.0)
        ep = rt.make_ctx().now_ns
        rt.bb.update({
            'combat_since_ns': ep, 'combat_seen_ns': ep,
            'combat_relocate': {'episode': ep, 'n': 1, 'strafes': 1, 'running': False, 'last_end_ns': ep},
            'combat_hit_turn': {'t_ns': ep - 700_000_000, 'deg': -134.7, 'frame_id': 1},
            'view': {'t_ns': ep}, 'front_blocked': False, 'side_open_left': 0.6, 'side_open_right': 0.6,
        })
        rel = CombatRelocate()
        rel.start(_sg(rt))
        st_rel = [d for _, k, d in rt.events if k == 'relocate_start'][-1]
        self.assertEqual(st_rel['kind'], 'strafe')
        self.assertEqual(st_rel['bearing'], 0.0)
        # Legacy mode still advances with +82 deg route turn
        rt_leg = Rig(RCard())
        rt_leg.observe(100, combat=True, enemy_seen=False, hp=150, route_visible=True, route_bearing=82.0)
        epl = rt_leg.make_ctx().now_ns
        rt_leg.bb.update({
            'combat_since_ns': epl, 'combat_seen_ns': epl,
            'combat_relocate': {'episode': epl, 'n': 1, 'strafes': 1, 'running': False, 'last_end_ns': epl},
            'combat_hit_turn': {'t_ns': epl - 700_000_000, 'deg': -134.7, 'frame_id': 1},
        })
        rel_l = CombatRelocate()
        rel_l.start(rt_leg.make_ctx())
        self.assertEqual([d for _, k, d in rt_leg.events if k == 'relocate_start'][-1]['kind'], 'advance')

        # 6) marker_dist edge sharp-drop filter blocks Round Q's 25m -> 10m (3.1s, behind edge) washout
        md = MarkerDistReader(SimpleNamespace(), MarkerParams((15, 120, 170), (35, 255, 255), (10, 20), 80.0),
                              DistParams(), SimpleNamespace(read=lambda im: ''), Blackboard({}))
        md._stable_m = 25
        md._stable_t_ns = None
        self.assertFalse(md._shrunk(10, 13_100_000_000, 'behind'))  # None _stable_t_ns guard (no TypeError)
        md._stable_t_ns = 10_000_000_000
        self.assertTrue(md._shrunk(10, 13_100_000_000, 'behind'))   # 15m drop in 3.1s on edge (>12.4m) -> blocked!
        self.assertFalse(md._shrunk(10, 13_100_000_000, 'none'))    # center marker allowed (31m walk budget)

        # 7) subgoal_leaves: EYE_LEVEL_CHEVRON_Y=0.41, distant curb guard, perimeter_arc 4s VLM protection, 'not above' clear
        class QCard(FakeCard):
            def quest_marker(self):
                return {'hsv_lo': [15, 120, 170], 'hsv_hi': [35, 255, 255], 'ref_width': 1280}

        img_q = np.zeros((720, 1280, 3), dtype=np.uint8)
        for cy in (144, 324):
            img_q[cy - 14:cy - 11, 638:642] = (250, 220, 20)
        self.assertTrue(detect_marker_up_chevron(img_q, QCard(), {'marker_seen': True, 'marker_edge': 'none', 'marker_x': 0.5, 'marker_y': 0.20}))
        self.assertFalse(detect_marker_up_chevron(img_q, QCard(), {'marker_seen': True, 'marker_edge': 'none', 'marker_x': 0.5, 'marker_y': 0.45}))

        clk = FakeClock()
        adv = FakeAdvisor()
        src = FakeFrameSource(clk, _img(30))
        mon = SubgoalMonitor(FakeCard(), advisor=adv, frame_source=src)
        bb = Blackboard({})
        bel = SimpleNamespace(state_class='gameplay', version=1)
        now = clk()
        mon._elev_up_until_ns = now + 10_000_000_000
        mon.elevation_up = True
        obs_curb = Observation(now, 1, 'gameplay', 0.95, {
            'combat': False, 'marker_seen': True, 'marker_edge': 'none', 'marker_x': 0.5, 'marker_y': 0.36,
            'route_visible': True, 'route_bearing': 2.0,
        })
        mon.update({'belief': bel, 'obs': obs_curb, 'objective_dist': {'stable_m': 35, 'stable_t_ns': now}}, now, bb)
        self.assertFalse(mon._last_trapped)  # distant 35m curb step with live route does NOT hijack!

        # Active perimeter_arc is protected from VLM request & overwrite during first 4s
        arc_p = mon._activate_plan(
            goal_kind='walk_through_exit', target_world_yaw=60.0, commit_s=5,
            climb_taps=0, crouch=False, source='depth_fallback', reason='bump_loop:perimeter_arc_+55',
            now_ns=now, snap={'belief': bel, 'obs': obs_curb}, stable_m=8, marker_y=0.5, overhead_mode=False,
        )
        clk.advance(1600)
        mon._maybe_request_vlm(
            snap={'belief': bel, 'obs': obs_curb}, now_ns=clk(), current_yaw=0.0, depth=None,
            stable_m=8, marker_y=0.5, overhead_mode=False, trap_reason='bump_loop',
        )
        self.assertEqual(len(adv.requests), 0)
        mon._pending_ticket = 77
        mon._pending_req_yaw = 0.0
        adv.push_result(
            {'goal_kind': 'walk_through_exit', 'target_x': 0.5, 'commit_s': 12, 'climb_taps': 0, 'crouch': False,
             'reason': 'Open entrance ahead; overhead goal is inside, not above.'},
            ticket=77,
        )
        mon._poll_vlm({'belief': bel, 'obs': obs_curb}, clk(), 0.0, None)
        self.assertEqual(mon.plan.subgoal_id, arc_p.subgoal_id)  # NOT overwritten at 1.6s!
        self.assertFalse(mon.elevation_up)                        # 'not above' cleared stale elevation_up!

        # P1a: VLM 'not above' without perimeter_arc MUST also clear req_overhead so plan gets overhead_mode=False
        # and is NOT converted into scan_toward_overhead_* when req_side is opposite target_x!
        mon.plan = None
        mon.elevation_up = True
        mon._elev_up_until_ns = clk() + 10_000_000_000
        mon._last_marker_y = 0.42
        mon._pending_ticket = 78
        mon._pending_req_yaw = 0.0
        mon._pending_req_overhead = True
        mon._pending_req_dist_m = 15
        mon._pending_req_side = 'right'
        mon._pending_req_depth = None
        adv.push_result(
            {'goal_kind': 'walk_through_exit', 'target_x': 0.25, 'commit_s': 8, 'climb_taps': 0, 'crouch': False,
             'reason': 'Open entrance left; goal is not above.'},
            ticket=78,
        )
        mon._poll_vlm({'belief': bel, 'obs': obs_curb}, clk(), 0.0, None)
        self.assertIsNotNone(mon.plan)
        self.assertEqual(mon.plan.goal_kind, 'walk_through_exit')
        self.assertFalse(mon.plan.overhead_mode)
        self.assertFalse(mon.elevation_up)

        # P1b: Negated 'not on the same floor' MUST preserve real elevation_up latch!
        mon.plan = None
        mon.elevation_up = True
        mon._elev_up_until_ns = clk() + 10_000_000_000
        mon._last_marker_y = None
        mon._pending_ticket = 79
        mon._pending_req_yaw = 0.0
        mon._pending_req_overhead = True
        mon._pending_req_dist_m = 15
        mon._pending_req_side = 'ahead'
        adv.push_result(
            {'goal_kind': 'walk_through_exit', 'target_x': 0.5, 'commit_s': 8, 'climb_taps': 0, 'crouch': False,
             'reason': 'Target is not on the same floor; head to stairwell.'},
            ticket=79,
        )
        mon._poll_vlm({'belief': bel, 'obs': obs_curb}, clk(), 0.0, None)
        self.assertTrue(mon.elevation_up)
        self.assertTrue(mon.plan.overhead_mode)

    def test_v531_combat_turret_skill_and_melee_fixes(self) -> None:
        import math
        from agent.perception.enemy_marker import EnemyParams, make_signals as make_enemy_signals
        from agent.perception.weapon_hud import RED_GB_MAX, _blur, match_weapon
        from agent.runtime.mission_combat import (
            EngageChevron, EngageEnemy, _at_cover, _config, _melee_fallback_active, cover_turn_ready,
            fire_reticle_red, turn_to_cover,
        )
        from agent.runtime.mission_crouch import _crouch_reason
        from agent.runtime.mission_gate import fire_block
        from agent.runtime.mission_monitor import MissionMonitor
        from agent.runtime.mission_relocate import _progress_ns, _target_ahead
        from agent.runtime.mission_skill import combat_skill
        from agent.tests.test_mission_combat import FakeCard, Rig

        sg_mon = SimpleNamespace()

        def _sg(rig: Rig) -> TickContext:
            c = rig.make_ctx()
            return TickContext(c.bb, c.snap, c.now_ns, c.actuator, c.emit, {**c.services, 'subgoal_monitor': sg_mon})

        # C1: weapon_hud RED_GB_MAX rejects sunlit forearm skin (199,119,78) while matching HUD red (230,45,50)
        self.assertAlmostEqual(RED_GB_MAX, 0.55, places=3)
        tmpl_raw = np.zeros((16, 32), dtype=np.float32)
        tmpl_raw[5:11, 4:28] = 1.0
        tmpls = [('satori', 'melee', _blur(tmpl_raw))]
        wspec = {'red': [120, 45, 45], 'min_pixels': 20, 'match_min': 0.55, 'margin': 0.05}
        crop_skin = np.full((24, 48, 3), (199, 119, 78), dtype=np.uint8)
        crop_skin[9:15, 12:36] = (230, 45, 50)
        self.assertEqual(match_weapon(crop_skin, tmpls, wspec), ('satori', 'melee'))

        # C2: stabilized _melee_fallback_active + safety_gate bypass on 1-frame weapon_class dropout
        mc = FakeCard()
        mc._mission['safety_gate'] = {'after_combat_ms': 10000, 'threat_ms': 2000, 'confirm': 2, 'stale_ms': 5000, 'unknown_rest_ms': 1000}
        mr = Rig(mc)
        mr.observe(100, combat=True, weapon_drawn=None, weapon_class=None, ammo_mag=None, ammo_reserve=None, reticle_state='unknown', hp=180)
        ep = mr.make_ctx().now_ns
        mr.bb.set('combat_since_ns', ep)
        mr.bb.set('ammo_empty', True)
        mr.bb.set('_weapon_empty_melee', {'episode': ep, 'slot': '3', 'confirmed': True})
        mr.bb.set('combat_weapon', {'episode': ep, 'slot': '3', 'tries': 3, 'last_ns': ep})
        mr.bb.set('safety_gate', {'unknown_since_ns': ep - 5_000_000_000})
        self.assertTrue(_melee_fallback_active(_sg(mr)))
        self.assertIsNone(fire_block(_sg(mr)))
        # Slot mismatch invalidates remembered melee
        mr.bb.set('combat_weapon', {'episode': ep, 'slot': '1', 'tries': 3, 'last_ns': ep})
        self.assertFalse(_melee_fallback_active(_sg(mr)))
        self.assertEqual(fire_block(_sg(mr)), 'reticle_unknown')
        # Confirmed ranged ammo invalidates remembered melee
        mr.bb.set('combat_weapon', {'episode': ep, 'slot': '3', 'tries': 3, 'last_ns': ep})
        mr.observe(100, combat=True, weapon_drawn=True, weapon_class='melee', ammo_mag=0, ammo_reserve=0, reticle_state='unknown', hp=180)
        self.assertFalse(_melee_fallback_active(_sg(mr)))

        # C3: _at_cover does not abort running engage on stale combat_cyan_end_ns, blocks relocate flicker, clears on red fire
        cc = FakeCard()
        cc._mission['combat']['survive'] = {'lost_ms': 800, 'glitch_ms': 300, 'cyan_streak': 2}
        cc._mission['combat']['reticle_red'] = {'streak': 1}
        cc._mission['combat']['cyan_unlock_streak'] = 2
        cr = Rig(cc)
        cr.observe(100, combat=True, enemy_seen=True, enemy_yaw=3.0, enemy_pitch=0.0, reticle_state='unknown', hp=180)
        t_ep = cr.make_ctx().now_ns
        cr.bb.set('combat_since_ns', t_ep)
        cr.bb.set('combat_cyan_end_ns', t_ep)
        cfg_c = _config(_sg(cr))
        self.assertTrue(_at_cover(_sg(cr), cfg_c, (3.0, 0.0), running=False))
        cr.observe(100, combat=True, enemy_seen=True, enemy_yaw=3.0, enemy_pitch=0.0, reticle_state='cyan', hp=180)
        self.assertFalse(_at_cover(_sg(cr), cfg_c, (3.0, 0.0), running=True))
        # While relocating, unknown/1-red stays blocked; 2-red unlocks
        cr.bb.set('combat_relocate', {'episode': t_ep, 'running': True})
        cr.observe(100, combat=True, enemy_seen=True, enemy_yaw=0.0, enemy_pitch=0.0, reticle_state='red', hp=180)
        fid_r = cr.make_ctx().snap['obs'].frame_id
        cr.bb.set('reticle_red_streak', {'frame_id': fid_r, 'n': 1, 't_ns': cr.make_ctx().now_ns})
        self.assertTrue(_at_cover(_sg(cr), cfg_c, (0.0, 0.0), running=False))
        cr.bb.set('reticle_red_streak', {'frame_id': fid_r, 'n': 2, 't_ns': cr.make_ctx().now_ns})
        self.assertFalse(_at_cover(_sg(cr), cfg_c, (0.0, 0.0), running=False))
        self.assertIs(fire_reticle_red(_sg(cr)), Status.SUCCESS)
        self.assertIsNone(cr.bb.get('combat_cyan_end_ns'))

        # C4: melee fallback suppresses crouch_reason and stands up inside _step_kite
        crc = FakeCard()
        crc._mission['crouch'] = {'key': 'c', 'tap_ms': 120, 'hp_below': 100, 'reload_ms': 2000, 'gap_ms': 2000,
                                  'settle_ms': 2500, 'end_min_ms': 500, 'end_max_ms': 2500, 'uncover_ms': 5000,
                                  'move_rest_ms': 5000, 'hold_move_ms': 5000, 'low_reads': 1}
        crr = Rig(crc)
        crr.observe(100, combat=True, weapon_drawn=True, weapon_class='melee', hp=50, hit_direction_deg=10.0)
        crr.bb.set('ammo_empty', True)
        crr.bb.set('crouched', True)
        crr.bb.set('combat_crouch', {'tap_ns': None, 'moved_ns': None, 'low_n': 3, 'by_us': True, 'on_ns': crr.make_ctx().now_ns,
                                     'uncover_ns': None, 'uncover_seen_ns': None, 'combat_ns': None, 'last_frame': None})
        self.assertIsNone(_crouch_reason(_sg(crr), crc._mission['crouch'], crr.bb.get('combat_crouch')))
        eng_k = EngageEnemy()
        eng_k._step_kite(_sg(crr), crr.make_ctx().snap['obs'].signals)
        self.assertTrue(any(i.kind == 'tap' and i.key == 'c' for i in crr.sent))
        self.assertFalse(crr.bb.get('crouched'))

        # C5: Q blocked on empty ammo / melee / unknown reticle; allowed on live red; gadget blocked on front_blocked
        sc = FakeCard()
        sc._mission['skill'] = {
            'special': {'key': 'q', 'tap_ms': 80, 'cooldown_ms': 21000, 'align_deg': 5, 'near_m': 10},
            'gadget': {'key': 'mouse_middle', 'tap_ms': 80, 'cooldown_ms': 31000, 'align_deg': 6, 'dist_m': [8, 25]},
        }
        sr = Rig(sc)
        sr.observe(100, combat=True, enemy_seen=True, enemy_yaw=1.0, enemy_pitch=0.0, reticle_state='unknown',
                   weapon_drawn=True, weapon_class='pistol', gadget_ready=True, hp=180)
        t_s = sr.make_ctx().now_ns
        sr.bb.update({'view': {'t_ns': t_s}, 'threat_dist_band': 'near', 'threat_dist_m': 5.0, 'front_blocked': False})
        sr.bb.set('combat_skill', {'last': {}, 'reads': [{'t_ns': t_s - 200_000_000, 'band': 'near', 'dist': 5.0},
                                                         {'t_ns': t_s, 'band': 'near', 'dist': 5.0}]})
        combat_skill(_sg(sr))
        self.assertFalse(any(i.key == 'q' for i in sr.sent))  # unknown reticle blocked!
        # Live red with melee weapon -> still blocked!
        sr.observe(100, combat=True, enemy_seen=True, enemy_yaw=1.0, enemy_pitch=0.0, reticle_state='red',
                   weapon_drawn=True, weapon_class='melee', hp=180)
        t_s2 = sr.make_ctx().now_ns
        sr.bb.update({'view': {'t_ns': t_s2}, 'threat_dist_band': 'near', 'threat_dist_m': 5.0, 'front_blocked': False})
        sr.bb.set('combat_skill', {'last': {}, 'reads': [{'t_ns': t_s2 - 200_000_000, 'band': 'near', 'dist': 5.0},
                                                         {'t_ns': t_s2, 'band': 'near', 'dist': 5.0}]})
        combat_skill(_sg(sr))
        self.assertFalse(any(i.key == 'q' for i in sr.sent))
        # Live red with pistol + ammo -> fires Q!
        sr.observe(100, combat=True, enemy_seen=True, enemy_yaw=1.0, enemy_pitch=0.0, reticle_state='red',
                   weapon_drawn=True, weapon_class='pistol', hp=180)
        t_s3 = sr.make_ctx().now_ns
        sr.bb.update({'view': {'t_ns': t_s3}, 'threat_dist_band': 'near', 'threat_dist_m': 5.0, 'front_blocked': False})
        sr.bb.set('combat_skill', {'last': {}, 'reads': [{'t_ns': t_s3 - 200_000_000, 'band': 'near', 'dist': 5.0},
                                                         {'t_ns': t_s3, 'band': 'near', 'dist': 5.0}]})
        combat_skill(_sg(sr))
        self.assertTrue(any(i.key == 'q' for i in sr.sent))
        # Gadget blocked when front_blocked is True, allowed when front_blocked is False
        sr.sent.clear()
        sr.observe(100, combat=True, enemy_seen=True, enemy_yaw=1.0, enemy_pitch=0.0, reticle_state='unknown',
                   weapon_drawn=True, weapon_class='pistol', gadget_ready=True, hp=180)
        t_s4 = sr.make_ctx().now_ns
        sr.bb.update({'view': {'t_ns': t_s4}, 'threat_dist_band': 'mid', 'threat_dist_m': 14.0, 'front_blocked': True})
        sr.bb.set('combat_skill', {'last': {}, 'reads': [{'t_ns': t_s4 - 200_000_000, 'band': 'mid', 'dist': 14.0},
                                                         {'t_ns': t_s4, 'band': 'mid', 'dist': 14.0}]})
        combat_skill(_sg(sr))
        self.assertFalse(any(i.key == 'mouse_middle' for i in sr.sent))
        sr.bb.update({'view': {'t_ns': t_s4}, 'threat_dist_band': 'mid', 'threat_dist_m': 14.0, 'front_blocked': False})
        combat_skill(_sg(sr))
        self.assertTrue(any(i.key == 'mouse_middle' for i in sr.sent))

        # C6: survive fire_reticle_red increments EngageEnemy._shots
        fc = FakeCard()
        fc._mission['combat']['survive'] = {'lost_ms': 1000, 'glitch_ms': 300, 'cyan_streak': 2}
        fc._mission['combat']['reticle_red'] = {'streak': 1}
        fr = Rig(fc)
        fr.observe(100, combat=True, enemy_seen=True, enemy_yaw=0.0, enemy_pitch=0.0, reticle_state='red', hp=180)
        eng_s = EngageEnemy()
        eng_s.start(_sg(fr))
        fr.observe(300, combat=True, enemy_seen=False, reticle_state='red', hp=180)
        fr.bb.set('reticle_red_streak', {'frame_id': fr.make_ctx().snap['obs'].frame_id, 'n': 2, 't_ns': fr.make_ctx().now_ns})
        self.assertIs(eng_s.tick(_sg(fr)), Status.RUNNING)
        self.assertEqual(eng_s._shots, 1)

        # C7: ego-motion-compensated chevron_track keeps n=2 across a 10 deg right camera turn
        class _MCard(FakeCard):
            def combat_hud(self):
                return {'checks': []}
            def enemy_marker(self):
                return {'hfov_deg': 80.0}
        mcard = _MCard()
        mcard._controls['look'] = {'units_per_degree': 18.95}
        mmon = MissionMonitor(mcard, lambda *a: None, subgoal=True)
        mbb = Blackboard()
        mbel = SimpleNamespace(state_class='gameplay')
        f_px = 640.0 / math.tan(math.radians(40.0))
        x1 = 0.60
        yaw1 = math.atan((x1 * 1280.0 - 640.0) / f_px)
        x2 = (640.0 + f_px * math.tan(yaw1 - math.radians(10.0))) / 1280.0
        o1 = Observation(1_000_000_000, 1, 'gameplay', 0.9, {'combat': True, 'enemy_chevron': True, 'enemy_chevron_x': x1, 'enemy_chevron_y': 0.45})
        o2 = Observation(1_060_000_000, 2, 'gameplay', 0.9, {'combat': True, 'enemy_chevron': True, 'enemy_chevron_x': x2, 'enemy_chevron_y': 0.45})
        mmon.update({'belief': mbel, 'obs': o1}, o1.t_ns, mbb, look_xy=(0, 0))
        mmon.update({'belief': mbel, 'obs': o2}, o2.t_ns, mbb, look_xy=(190, 0))
        self.assertEqual(mbb.get('chevron_track')['n'], 2)
        self.assertEqual(set(mbb.get('chevron_track').keys()), {'frame_id', 'n', 'x', 'y'})

        # C8: elevated turret diamond pitch servo + -5 deg probe + hpbar streak-2 (aim-only, zero fire)
        tc_card = FakeCard()
        tc_card._mission['combat']['keep_pitch_in_combat'] = True
        tr = Rig(tc_card)
        tr.observe(100, combat=True, enemy_seen=False, enemy_cover=True, enemy_cover_yaw=4.2, enemy_cover_pitch=-13.6, reticle_state='unknown', hp=180)
        self.assertFalse(cover_turn_ready(tr.make_ctx()))      # legacy: |4.2| <= 5.0 -> False
        self.assertTrue(cover_turn_ready(_sg(tr)))             # subgoal: |-13.6| > 5.0 -> True
        self.assertIs(turn_to_cover(_sg(tr)), Status.SUCCESS)
        moves_t = [i for i in tr.sent if i.kind == 'move']
        self.assertTrue(moves_t and moves_t[-1].dy < 0)
        self.assertFalse(any(i.kind == 'tap' for i in tr.sent))
        # Aligned diamond with non-red reticle issues ONE upward probe (-5 deg)
        tr.sent.clear()
        tr.observe(200, combat=True, enemy_seen=False, enemy_cover=True, enemy_cover_yaw=1.0, enemy_cover_pitch=0.5, reticle_state='unknown', hp=180)
        self.assertIs(turn_to_cover(_sg(tr)), Status.SUCCESS)
        self.assertTrue(any(i.kind == 'move' and i.dy < 0 for i in tr.sent))
        tr.observe(200, combat=True, enemy_seen=False, enemy_cover=True, enemy_cover_yaw=1.0, enemy_cover_pitch=0.5, reticle_state='unknown', hp=180)
        self.assertFalse(cover_turn_ready(_sg(tr)))  # probe cooldown active
        # enemy_marker emits cover pitch + hpbar on synthetic horizontal red bar
        em_fn = make_enemy_signals({
            'ranges': [[[0, 150, 150], [8, 255, 255]]], 'w_px': [12, 24], 'h_px': [12, 24], 'hfov_deg': 80.0,
            'cover': {'w_px': [12, 24], 'h_px': [12, 24], 'fill': [0.4, 1.0], 'aspect': [0.7, 1.4]},
        })
        bar_img = np.zeros((360, 640, 3), dtype=np.uint8)
        bar_img[110:112, 340:364] = (230, 30, 30)  # scaled 24x2 px bar (48x4 at 1280)
        em_out = em_fn(bar_img)
        self.assertIn('enemy_cover_pitch', em_out)
        self.assertTrue(em_out['enemy_hpbar'])

        # C9: melee skips _credit_recoil; ReactiveFallback live pitch handover preserves tick-1 pitch with zero double-count
        pc = FakeCard()
        pc._mission['combat']['keep_pitch_in_combat'] = True
        pr = Rig(pc)
        pr.observe(100, combat=True, enemy_seen=True, enemy_yaw=0.0, enemy_pitch=10.0, weapon_drawn=True, weapon_class='melee', hp=180)
        pr.bb.set('ammo_empty', True)
        em1 = EngageEnemy()
        em1.start(_sg(pr))
        em1._pitch_units = 50
        em1._pitch_deg = 2.5
        em1._prev_target_obs = (pr.make_ctx().now_ns - 100_000_000, 0.0, 2.0, 50, 0, 0)
        pr.bb.set('combat_fire_ns', pr.make_ctx().now_ns)
        em1._credit_recoil(_sg(pr), 0.0, 8.0)
        self.assertEqual(em1._pitch_units, 50)  # skipped!
        # Handover: e_old active with +120 units -> e_new starts BEFORE e_old.halt()
        pr.bb.set('ammo_empty', False)
        pr.observe(100, combat=True, enemy_seen=True, enemy_yaw=0.0, enemy_pitch=0.0, hp=180)
        e_old = EngageChevron()
        e_old.start(_sg(pr))
        e_old._pitch_units = 120
        e_old._sync_live_pitch(_sg(pr))
        e_new = EngageEnemy()
        e_new.start(_sg(pr))
        self.assertEqual(e_new._pitch_units, 120)  # claimed on tick 1!
        e_old.halt(_sg(pr))
        self.assertEqual(pr.bb.get('combat_engage').get('combat_pitch_units', 0), 0)  # zero double-count!

        # C10: relocate treats melee fallback as able to attack; fast 18Hz frames don't prematurely bail <700ms
        rc_c = FakeCard()
        rc_c._mission['combat']['hit_turn'] = {'min_deg': 60, 'target_ms': 1500}
        rr = Rig(rc_c)
        rr.observe(100, combat=True, weapon_drawn=True, weapon_class='melee', reticle_state='unknown', hp=180)
        t_r = rr.make_ctx().now_ns
        rr.bb.set('ammo_empty', True)
        rr.bb.set('combat_fire_ns', t_r)
        rr.bb.set('combat_target_ns', t_r)
        self.assertEqual(_progress_ns(_sg(rr), t_r - 1_000_000_000, {}), t_r)
        self.assertTrue(_target_ahead(_sg(rr), 500.0, 3000.0))

    def test_v531_nav_perf_scorecard_prompt_and_rl_fixes(self) -> None:
        from agent.metrics.naturalness_score import score_events
        from agent.perception.combat_policy_v5 import select_strafe_side
        from agent.runtime.mission_leaves import PressPrompt
        from agent.runtime.route_leaves import FollowMinimapRoute
        from agent.runtime.subgoal_leaves import ExecuteSubgoal, SubgoalMonitor, detect_marker_up_chevron
        from agent.tests.test_mission_leaves import Harness, ns
        from agent.world.subgoal_memory import SubgoalConfig, TrapDetector

        # N1 & N2: sentinel marker_y=-1.0 -> None, near_or_over=False on same-floor, clear_trap clears _over_last_ns
        td = TrapDetector(SubgoalConfig())
        bel = SimpleNamespace(state_class='gameplay', version=1)
        obs_unseen = Observation(1_000_000_000, 1, 'gameplay', 0.9, {'combat': False, 'marker_seen': False, 'marker_y': -1.0, 'route_visible': False})
        st1 = td.update({'belief': bel, 'obs': obs_unseen, 'objective_dist': {'stable_m': 15, 'stable_t_ns': 1_000_000_000}}, 1_000_000_000)
        self.assertIsNone(st1.marker_y)
        td._over_last_ns = 1_000_000_000
        td._no_route_ms = 5_000.0
        td.clear_trap()
        self.assertIsNone(td._over_last_ns)
        self.assertEqual(td._no_route_ms, 0.0)
        # Same-floor dist_stall at 15m without recent_overhead -> overhead_mode=False
        td._dist_stall_ms = td.cfg.dist_stall_ms + 100.0
        obs_eye = Observation(2_000_000_000, 2, 'gameplay', 0.9, {'combat': False, 'marker_seen': True, 'marker_edge': 'none', 'marker_y': 0.48, 'route_visible': True})
        st2 = td.update({'belief': bel, 'obs': obs_eye, 'objective_dist': {'stable_m': 15, 'stable_t_ns': 2_000_000_000}}, 2_000_000_000)
        self.assertTrue(st2.trapped)
        self.assertFalse(st2.overhead_mode)

        # N2: floor_changed requires plan_age >= 1200ms, distinct frame_id, and >= 350ms sustained drop
        clk = FakeClock()
        src = FakeFrameSource(clk, _img(40))
        adv = FakeAdvisor()
        mon = SubgoalMonitor(FakeCard(), advisor=adv, frame_source=src)
        bb = Blackboard()
        mon._activate_plan(
            goal_kind='walk_through_exit', target_world_yaw=0.0, commit_s=10,
            climb_taps=0, crouch=False, source='depth_fallback', reason='overhead_marker:open',
            now_ns=clk(), snap={}, stable_m=15, marker_y=0.18, overhead_mode=True,
        )
        obs_drop1 = Observation(clk(), 10, 'gameplay', 0.9, {'combat': False, 'marker_seen': True, 'marker_edge': 'none', 'marker_y': 0.45, 'route_visible': True})
        clk.advance(100)
        mon._check_active_plan({'belief': bel, 'obs': obs_drop1}, clk(), 0.0, obs_drop1.signals, None, 15, 0.45)
        self.assertIsNotNone(mon.plan)  # too young (<1200ms)
        clk.advance(1_200)
        mon._check_active_plan({'belief': bel, 'obs': obs_drop1}, clk(), 0.0, obs_drop1.signals, None, 15, 0.45)
        clk.advance(100)
        obs_drop2 = Observation(clk(), 11, 'gameplay', 0.9, {'combat': False, 'marker_seen': True, 'marker_edge': 'none', 'marker_y': 0.45, 'route_visible': True})
        mon._check_active_plan({'belief': bel, 'obs': obs_drop2}, clk(), 0.0, obs_drop2.signals, None, 15, 0.45)
        self.assertIsNotNone(mon.plan)  # < 350ms drop duration!
        clk.advance(300)
        obs_drop3 = Observation(clk(), 12, 'gameplay', 0.9, {'combat': False, 'marker_seen': True, 'marker_edge': 'none', 'marker_y': 0.45, 'route_visible': True})
        mon._check_active_plan({'belief': bel, 'obs': obs_drop3}, clk(), 0.0, obs_drop3.signals, None, 15, 0.45)
        self.assertIsNone(mon.plan)  # confirmed floor_changed!
        self.assertTrue(mon._last_plan_progressed)

        # N3: cold-start stable_m=None with route_visible=True does NOT hijack elevation_chevron_up
        mon3 = SubgoalMonitor(FakeCard(), advisor=adv, frame_source=src)
        mon3._elev_up_until_ns = clk() + 10_000_000_000
        obs_cold = Observation(clk(), 20, 'gameplay', 0.9, {'combat': False, 'marker_seen': True, 'marker_edge': 'left', 'marker_y': 0.735, 'route_visible': True})
        mon3.update({'belief': bel, 'obs': obs_cold}, clk(), bb)
        self.assertFalse(mon3._last_trapped)
        self.assertFalse(detect_marker_up_chevron(_img(40), FakeCard(), obs_cold.signals))

        # N4: close route_missing tries direct_push_probe (no sprint) first, then perimeter_arc once blacklisted
        mon4 = SubgoalMonitor(FakeCard(), advisor=adv, frame_source=src)
        obs_door = Observation(clk(), 30, 'gameplay', 0.9, {'combat': False, 'marker_seen': True, 'marker_edge': 'none', 'marker_bearing': 4.0, 'marker_y': 0.46, 'route_visible': False})
        p_dir = mon4._start_fallback_plan(
            snap={'belief': bel, 'obs': obs_door}, now_ns=clk(), current_yaw=0.0, depth=None,
            stable_m=10, marker_y=0.46, overhead_mode=False, trap_reason='route_missing',
        )
        self.assertEqual(p_dir.reason, 'route_missing:direct_push_probe')
        act_d = ExecuteSubgoal()
        game_d = SimGame(clk)
        ctx_d = TickContext(bb, {'belief': bel, 'obs': obs_door, 'blocked': False}, clk(), game_d, lambda *a: None, {'card': FakeCard(), 'subgoal_monitor': mon4})
        act_d.start(ctx_d)
        clk.advance(100)
        act_d.tick(TickContext(bb, {'belief': bel, 'obs': obs_door, 'blocked': False}, clk(), game_d, lambda *a: None, {'card': FakeCard(), 'subgoal_monitor': mon4}))
        self.assertFalse(any(i.kind == 'hold' and i.key == 'shift' for i in game_d.intents))
        mon4.memory.mark_failed(p_dir.target_world_yaw, clk())
        mon4.plan = None
        p_arc = mon4._start_fallback_plan(
            snap={'belief': bel, 'obs': obs_door}, now_ns=clk(), current_yaw=0.0, depth=None,
            stable_m=10, marker_y=0.46, overhead_mode=False, trap_reason='route_missing',
        )
        self.assertIn(':perimeter_arc_', p_arc.reason)

        # N5: universal behind guard (even when req_overhead=False) + orphaned VLM reply drop
        mon5 = SubgoalMonitor(FakeCard(), advisor=adv, frame_source=src)
        mon5._pending_ticket = 91
        mon5._pending_req_yaw = 0.0
        mon5._pending_req_overhead = False
        mon5._pending_req_dist_m = 20
        mon5._pending_req_side = 'behind'
        mon5._pending_req_had_plan = False
        mon5._pending_req_was_trapped = False
        adv.push_result({'goal_kind': 'walk_through_exit', 'target_x': 0.5, 'commit_s': 10, 'climb_taps': 0, 'crouch': False, 'reason': 'exit ahead'}, ticket=91)
        mon5._poll_vlm({'belief': bel, 'obs': obs_door}, clk(), 0.0, None, is_trapped=True)
        self.assertEqual(mon5.plan.goal_kind, 'turn_search')
        self.assertEqual(mon5.plan.reason, 'scan_toward_behind')
        mon5.plan = None
        mon5._pending_ticket = 92
        mon5._pending_req_had_plan = True
        adv.push_result({'goal_kind': 'walk_through_exit', 'target_x': 0.5, 'commit_s': 10, 'climb_taps': 0, 'crouch': False, 'reason': 'stale'}, ticket=92)
        mon5._poll_vlm({'belief': bel, 'obs': obs_eye}, clk(), 0.0, None, is_trapped=False)
        self.assertIsNone(mon5.plan)  # orphaned reply dropped!

        # M1: naturalness_score uses input_sent moves & excludes operator_pause window
        sc_m = score_events([
            {'t_ns': 0, 'kind': 'belief_change', 'data': {'from': 'unknown', 'to': 'gameplay'}},
            {'t_ns': 100_000_000, 'kind': 'input_sent', 'data': {'key': 'w', 'down': True}},
            {'t_ns': 200_000_000, 'kind': 'input_sent', 'data': {'key': None, 'down': None, 'dx': 50, 'dy': 0}},
            {'t_ns': 1_000_000_000, 'kind': 'input_rejected', 'data': {'reason': 'operator_pause'}},
            {'t_ns': 1_500_000_000, 'kind': 'intent', 'data': {'kind': 'move', 'dx': 900}},
        ])
        self.assertEqual(sc_m['raw']['turn_ticks'], 1)
        self.assertEqual(sc_m['raw']['snap_ge30_ratio'], 0.0)
        self.assertGreaterEqual(sc_m['raw']['paused_s'], 0.4)
        # FollowMinimapRoute pauses on input_rest=True
        rm_leaf = FollowMinimapRoute()
        rm_bb = Blackboard({'input_rest': True})
        rm_ctx = TickContext(rm_bb, {'input_rest': True, 'obs': obs_eye}, clk(), SimGame(clk), lambda *a: None, {'card': FakeCard()})
        self.assertIs(rm_leaf.tick(rm_ctx), Status.RUNNING)

        # I1: PressPrompt._wait_read reuses <=600ms fresh OCR entry after last_look_ns in subgoal mode
        h_p = Harness()
        h_p.services['subgoal_monitor'] = object()
        h_p.put_text('Press F to open', 900)
        h_p.act.last_look_ns = ns(700)
        p_leaf = PressPrompt()
        p_leaf.start(h_p.ctx(1000))
        self.assertIs(p_leaf.tick(h_p.ctx(1100)), Status.RUNNING)
        self.assertEqual(h_p.act.kinds(), [('tap', 'f')])

        # E1a (v5.39): FastPerception tracks hz up to 24 Hz in subgoal mode (caps hz > 24.0), and throttles _stuck_v5 to 100ms
        from agent.runtime.agent import Agent
        from agent.world.gamecard import GameCard
        ag_clk = FakeClock()
        ag_src = FakeFrameSource(ag_clk, _img(40))
        arena_card = GameCard.load(Path(__file__).resolve().parents[2] / 'games' / 'arena' / 'gamecard.json')
        ag = Agent(arena_card, ag_src, SimGame(ag_clk), clock=ag_clk, hz=18.0, world_model=False, subgoal=True, depth=False, vision_bus=False)
        self.assertEqual(ag.perception._period_ns, int(1e9 / 18.0))
        ag_hi = Agent(arena_card, ag_src, SimGame(ag_clk), clock=ag_clk, hz=30.0, world_model=False, subgoal=True, depth=False, vision_bus=False)
        self.assertEqual(ag_hi.perception._period_ns, int(1e9 / 30.0))
        ag_cap = Agent(arena_card, ag_src, SimGame(ag_clk), clock=ag_clk, hz=45.0, world_model=False, subgoal=True, depth=False, vision_bus=False)
        self.assertEqual(ag_cap.perception._period_ns, int(1e9 / 30.0))
        pushed: list[int] = []
        ag._stuck_v5 = SimpleNamespace(
            stuck_thresh=0.65, stuck_streak_ms=0.0,
            reset=lambda: None,
            push=lambda vec, t: (pushed.append(t) or None),
        )
        from agent.contracts import Belief
        bel_ag = Belief('gameplay', 'gameplay', 0, 1, 0.95)
        obs_ag = Observation(ag_clk(), 1, 'gameplay', 0.9, {'combat': False, 'self_motion': 0.0})
        ag.bb.update({'obs': obs_ag, 'belief': bel_ag})
        ag._monitors(ag.bb.snapshot(), bel_ag, 1_000_000_000)
        ag._monitors(ag.bb.snapshot(), bel_ag, 1_055_000_000)  # +55ms (<100ms): skipped!
        ag._monitors(ag.bb.snapshot(), bel_ag, 1_110_000_000)  # +110ms (>=100ms): pushed!
        self.assertEqual(pushed, [1_000_000_000, 1_110_000_000])

        # ML1: select_strafe_side conditional balance works under dominant hold_engage
        tac_bias = {'t_ns': 1_000_000_000, 'probs': {'hold_engage': 0.70, 'strafe_left': 0.04, 'strafe_right': 0.09}}
        tac_flat = {'t_ns': 1_000_000_000, 'probs': {'hold_engage': 0.70, 'strafe_left': 0.060, 'strafe_right': 0.061}}
        self.assertEqual(select_strafe_side(tac_bias, 1_100_000_000), 'right')
        self.assertIsNone(select_strafe_side(tac_flat, 1_100_000_000))

    def test_v532_dual_reviewer_p1_fixes(self) -> None:
        from agent.contracts import Intent
        from agent.metrics.naturalness_score import score_events
        from agent.perception.combat_policy_v5 import select_strafe_side
        from agent.perception.signals import _resize_gray_u8
        from agent.runtime.mission_combat import cover_turn_ready, turn_to_cover
        from agent.runtime.mission_leaves import PressPrompt
        from agent.runtime.monitors import TrackingActuator
        from agent.runtime.subgoal_leaves import SubgoalMonitor
        from agent.tests.test_mission_combat import FakeCard as CFakeCard, Rig
        from agent.tests.test_mission_leaves import Harness, ns

        # R1 P1-1: TrackingActuator accumulates look_dy_total alongside look_dx_total
        clk = FakeClock()
        ta = TrackingActuator(SimGame(clk), lambda *a: None, clk)
        ta.send(Intent('move', dx=40, dy=-25, tag='look'))
        ta.send(Intent('move', dx=-10, dy=15, tag='look'))
        self.assertEqual((ta.look_dx_total, ta.look_dy_total), (30, -10))

        # R1 P1-2 & P1-3: stuck HUD cooldown not erased by need_pitch; red reticle & probe hold suppress pullback
        sg_mon = SimpleNamespace()
        rc = CFakeCard()
        rc._mission['combat']['keep_pitch_in_combat'] = True
        r = Rig(rc)
        def _sg() -> TickContext:
            c = r.make_ctx()
            return TickContext(c.bb, c.snap, c.now_ns, c.actuator, c.emit, {**c.services, 'subgoal_monitor': sg_mon})
        r.observe(100, combat=True, enemy_seen=False, enemy_cover=True, enemy_cover_yaw=15.0, enemy_cover_pitch=-12.0,
                  route_visible=True, route_bearing=10.0, reticle_state='unknown', hp=180)
        r.bb.set('combat_cover_turn', {'frame_id': 0, 'yaw': 15.0, 't_ns': r.make_ctx().now_ns - 100_000_000, 'same_n': 2, 'rb': 0.0})
        self.assertFalse(cover_turn_ready(_sg()))
        self.assertIsNotNone(r.bb.get('combat_cover_turn').get('cool_until_ns'))
        # Live red reticle never pulled off by turn_to_cover
        r.bb.set('combat_cover_turn', None)
        r.observe(200, combat=True, enemy_seen=False, enemy_cover=True, enemy_cover_yaw=12.0, enemy_cover_pitch=-12.0,
                  reticle_state='red', hp=180)
        self.assertFalse(cover_turn_ready(_sg()))
        # Probe hold: after -5 deg probe, diamond shifted to pitch=+7.5 stays steady for COVER_PROBE_HOLD_MS
        r.observe(200, combat=True, enemy_seen=False, enemy_cover=True, enemy_cover_yaw=0.5, enemy_cover_pitch=2.5,
                  reticle_state='unknown', hp=180)
        self.assertIs(turn_to_cover(_sg()), Status.SUCCESS)
        r.observe(150, combat=True, enemy_seen=False, enemy_cover=True, enemy_cover_yaw=0.5, enemy_cover_pitch=7.5,
                  reticle_state='unknown', hp=180)
        self.assertFalse(cover_turn_ready(_sg()))

        # R2 P1-4: naturalness_score ignores key release (down=False) for clearing pause & handles 0 input_sent
        sc_rel = score_events([
            {'t_ns': 0, 'kind': 'belief_change', 'data': {'from': 'unknown', 'to': 'gameplay'}},
            {'t_ns': 100_000_000, 'kind': 'input_rejected', 'data': {'reason': 'operator_pause'}},
            {'t_ns': 150_000_000, 'kind': 'input_sent', 'data': {'key': 'w', 'down': False}},
            {'t_ns': 900_000_000, 'kind': 'observation', 'data': {}},
        ])
        self.assertGreaterEqual(sc_rel['raw']['paused_s'], 0.7)
        sc_zero = score_events([
            {'t_ns': 0, 'kind': 'belief_change', 'data': {'from': 'unknown', 'to': 'gameplay'}},
            {'t_ns': 100_000_000, 'kind': 'input_rejected', 'data': {'reason': 'not_foreground'}},
            {'t_ns': 900_000_000, 'kind': 'observation', 'data': {}},
        ])
        self.assertGreaterEqual(sc_zero['raw']['paused_s'], 0.7)

        # R2 P1-5, P1-6, P1-7 & P2-9: expired preserves prefetch ticket, reset sets -1, live behind uses current_yaw, stalled fid
        src = FakeFrameSource(clk, _img(40))
        adv = FakeAdvisor()
        mon = SubgoalMonitor(FakeCard(), advisor=adv, frame_source=src)
        bel = SimpleNamespace(state_class='gameplay', version=1)
        mon._activate_plan(
            goal_kind='walk_through_exit', target_world_yaw=0.0, commit_s=4,
            climb_taps=0, crouch=False, source='depth_fallback', reason='route_missing:direct_push_probe',
            now_ns=clk(), snap={}, stable_m=10, marker_y=0.45, overhead_mode=False,
        )
        mon._pending_ticket = 11
        mon._finish_plan('expired', clk())
        self.assertEqual(mon._pending_ticket, 11)
        mon.reset()
        self.assertEqual(mon._pending_ticket, -1)
        # Live behind after rotating from req_yaw=0 to current_yaw=180 -> flips to 0 deg (NOT 180!)
        mon._pending_ticket = 12
        mon._pending_req_yaw = 0.0
        mon._pending_req_side = 'ahead'
        mon._pending_req_overhead = False
        mon._pending_req_dist_m = 15
        mon._pending_req_had_plan = False
        mon._pending_req_was_trapped = False
        obs_b = Observation(clk(), 50, 'gameplay', 0.9, {'combat': False, 'marker_seen': True, 'marker_edge': 'behind', 'route_visible': False})
        adv.push_result({'goal_kind': 'walk_through_exit', 'target_x': 0.5, 'commit_s': 8, 'climb_taps': 0, 'crouch': False, 'reason': 'exit'}, ticket=12)
        mon._poll_vlm({'belief': bel, 'obs': obs_b}, clk(), 180.0, None, is_trapped=True)
        self.assertEqual(mon.plan.goal_kind, 'turn_search')
        self.assertAlmostEqual(mon.plan.target_world_yaw, 0.0, delta=0.5)
        # Stalled frame_id cannot trigger floor_changed on wall clock alone
        mon._activate_plan(
            goal_kind='walk_through_exit', target_world_yaw=0.0, commit_s=10,
            climb_taps=0, crouch=False, source='depth_fallback', reason='overhead_marker:open',
            now_ns=clk(), snap={}, stable_m=12, marker_y=0.18, overhead_mode=True,
        )
        clk.advance(1_300)
        o_f1 = Observation(clk(), 60, 'gameplay', 0.9, {'combat': False, 'marker_seen': True, 'marker_edge': 'none', 'marker_y': 0.45})
        mon._check_active_plan({'belief': bel, 'obs': o_f1}, clk(), 0.0, o_f1.signals, None, 12, 0.45)
        clk.advance(80)
        o_f2 = Observation(clk(), 61, 'gameplay', 0.9, {'combat': False, 'marker_seen': True, 'marker_edge': 'none', 'marker_y': 0.45})
        mon._check_active_plan({'belief': bel, 'obs': o_f2}, clk(), 0.0, o_f2.signals, None, 12, 0.45)
        clk.advance(400)
        mon._check_active_plan({'belief': bel, 'obs': o_f2}, clk(), 0.0, o_f2.signals, None, 12, 0.45)  # same fid=61!
        self.assertIsNotNone(mon.plan)

        # R2 P1-8: PressPrompt fast-path never double-taps identical OCR t_ns across halt->start
        h_p = Harness()
        h_p.services['subgoal_monitor'] = object()
        h_p.put_text('Press F to open', 900)
        h_p.act.last_look_ns = ns(700)
        pl = PressPrompt()
        pl.start(h_p.ctx(1000))
        pl.tick(h_p.ctx(1050))
        pl.halt(h_p.ctx(1100))
        pl.start(h_p.ctx(1150))
        pl.tick(h_p.ctx(1200))
        self.assertEqual(len([k for k in h_p.act.kinds() if k == ('tap', 'f')]), 1)

        # R2 P2-6 & P2-8: allow_back priority & _resize_gray_u8 1-ch/empty safety
        tac_bk = {'t_ns': 1_000_000_000, 'probs': {'hold_engage': 0.85, 'retreat_back': 0.10, 'strafe_left': 0.01, 'strafe_right': 0.04}}
        self.assertEqual(select_strafe_side(tac_bk, 1_100_000_000, allow_back=True), 'back')
        self.assertEqual(_resize_gray_u8(np.zeros((16, 16, 1), np.uint8), (8, 8)).shape, (8, 8))
        self.assertEqual(_resize_gray_u8(np.zeros((0, 0, 3), np.uint8), (8, 8)).shape, (8, 8))

    def test_v533_round_s_fixes(self):
        """Regression tests for arch-v5.33 (Round S live defects + dual-reviewer residual P2s)."""
        from pathlib import Path
        from types import SimpleNamespace
        from agent.bt import TickContext
        from agent.contracts import Blackboard, Observation, Status
        from agent.world.gamecard import GameCard
        from agent.perception.enemy_marker import EnemyParams, _find_hpbar
        from agent.runtime.mission_breakaway import _config_values as _ba_cfg, _state as _ba_state, _why as _ba_why
        from agent.runtime.mission_combat import EngageEnemy, _cover_target, turn_to_cover
        from agent.runtime.mission_leaves import PressPrompt
        from agent.runtime.mission_retreat import HEAL_RECHARGE_RETRY_MS, _hp_due
        from agent.runtime.route_leaves import FollowMinimapRoute, SUBGOAL_THREAT_HOLD_MAX_MS
        from agent.runtime.subgoal_leaves import TURN_SEARCH_MAX_STREAK, SubgoalMonitor
        from agent.tests.test_mission_combat import FakeCard, Rig
        from agent.tests.test_mission_leaves import Harness
        from agent.tests.test_v4_subgoal import FakeAdvisor, FakeClock, FakeFrameSource, _img

        # 1) _hp_due: breaks downward last_hp ratchet after HEAL_RECHARGE_RETRY_MS at <=45% HP in subgoal mode only
        hc = FakeCard(reflex={'heal_max_taps': 99, 'heal_hp_frac': 0.62, 'heal_min_gap_ms': 8500})
        hr = Rig(hc)
        hr.observe(100, combat=True, hp=22)
        t_h0 = hr.make_ctx().now_ns
        hspec = {'hp_frac': 0.62, 'min_gap_ms': 8500}
        hst = {'heal_last_ns': t_h0, 'heal_last_hp': 11, 'heal_armed': False}
        hr.advance(9_000)
        hb_early = hr.make_ctx()
        hctx_early = TickContext(hb_early.bb, hb_early.snap, hb_early.now_ns, hb_early.actuator, hb_early.emit,
                                 {**hb_early.services, 'subgoal_monitor': object()})
        self.assertFalse(_hp_due(hctx_early, hspec, dict(hst), 22, 200))  # <12s and 22 >= 11 -> still waits
        hr.advance(int(HEAL_RECHARGE_RETRY_MS) - 8_500)
        hb_late = hr.make_ctx()
        hctx_late = TickContext(hb_late.bb, hb_late.snap, hb_late.now_ns, hb_late.actuator, hb_late.emit,
                                {**hb_late.services, 'subgoal_monitor': object()})
        self.assertTrue(_hp_due(hctx_late, hspec, dict(hst), 22, 200))    # >=12s & 11% <= 45% -> retries recharged heal!
        self.assertFalse(_hp_due(hctx_late, hspec, dict(hst), 110, 200))  # 55% > 45% -> still waits
        self.assertFalse(_hp_due(hb_late, hspec, dict(hst), 22, 200))     # legacy mode untouched

        # 2) _find_hpbar: rejects horizontal crop-edge-clipped wide HUD bars & accepts cyberpunk holocall exclude
        cp_path = Path(__file__).resolve().parents[2] / 'games' / 'cyberpunk2077' / 'gamecard.json'
        cp_ep = EnemyParams.from_spec(GameCard.load(cp_path).enemy_marker())
        img_holo = np.zeros((720, 1280, 3), dtype=np.uint8)
        img_holo[252:256, 79:193] = (235, 30, 30)  # Placide bottom border crossing rx0=128
        self.assertIsNone(_find_hpbar(img_holo, cp_ep))
        # Unclipped interior holocall segment (x=145..195, sx>0) specifically proves gamecard exclude box works
        img_holo_in = np.zeros((720, 1280, 3), dtype=np.uint8)
        img_holo_in[252:256, 145:195] = (235, 30, 30)
        self.assertIsNone(_find_hpbar(img_holo_in, cp_ep))
        # Even without holocall exclude, ROI-edge clipping at rx0=128 must reject a wide bar straddling x=128
        bare_ep = EnemyParams.from_spec({
            'ranges': [[[0, 150, 190], [4, 255, 255]]],
            'w_px': [8, 22], 'h_px': [9, 22], 'aspect': [0.6, 1.05], 'fill': [0.55, 0.92],
            'aim_dy': 0.072, 'hfov_deg': 80, 'exclude': [],
        })
        self.assertIsNone(_find_hpbar(img_holo, bare_ep))
        self.assertIsNotNone(_find_hpbar(img_holo_in, bare_ep))  # unclipped bar IS seen without holocall exclude
        # Genuine isolated enemy HP bar with soft glow/chevron (~0.154 ring density, >0.14 and <=0.20) succeeds
        img_real = np.zeros((720, 1280, 3), dtype=np.uint8)
        img_real[300:303, 600:624] = (240, 20, 20)   # 24x3 crisp red bar
        img_real[304:307, 600:624] = (140, 20, 20)   # soft red glow directly below (72/468 = 0.154)
        self.assertIsNotNone(_find_hpbar(img_real, cp_ep))

        # 3) turn_to_cover: resets _hpbar_track after hpbar turn, preserves cool_yaw across other turns, suppresses stuck hpbar
        cc = FakeCard()
        cr = Rig(cc)
        cr.bb.set('combat_since_ns', 1)
        cr.observe(100, combat=True, enemy_seen=False, enemy_hpbar=True, enemy_hpbar_yaw=-30.0, enemy_hpbar_pitch=-4.0,
                   route_visible=True, route_bearing=10.0)
        cb1 = cr.make_ctx()
        cctx1 = TickContext(cb1.bb, cb1.snap, cb1.now_ns, cb1.actuator, cb1.emit, {**cb1.services, 'subgoal_monitor': object()})
        self.assertIsNone(_cover_target(cctx1))  # streak 1
        cr.advance(120)
        cr.observe(101, combat=True, enemy_seen=False, enemy_hpbar=True, enemy_hpbar_yaw=-30.0, enemy_hpbar_pitch=-4.0,
                   route_visible=True, route_bearing=10.0)
        cb2 = cr.make_ctx()
        cctx2 = TickContext(cb2.bb, cb2.snap, cb2.now_ns, cb2.actuator, cb2.emit, {**cb2.services, 'subgoal_monitor': object()})
        self.assertEqual(turn_to_cover(cctx2), Status.SUCCESS)
        self.assertEqual(cr.bb.get('_hpbar_track')['n'], 0)  # reset right after firing -> no back-to-back snap!
        # Next single frame after look settle must NOT fire immediately (needs streak 2 again)
        cr.advance(120)
        cr.observe(102, combat=True, enemy_seen=False, enemy_hpbar=True, enemy_hpbar_yaw=-30.0, enemy_hpbar_pitch=-4.0,
                   route_visible=True, route_bearing=35.0)
        cb3 = cr.make_ctx()
        cctx3 = TickContext(cb3.bb, cb3.snap, cb3.now_ns, cb3.actuator, cb3.emit, {**cb3.services, 'subgoal_monitor': object()})
        self.assertIsNone(_cover_target(cctx3))
        # Preserved cool_yaw stays pinned to the stuck yaw (-30.0) even after turning toward a different valid target (+25.0)
        cr.bb.set('combat_cover_turn', {
            'frame_id': 99, 'yaw': -30.0, 'src': 'diamond', 't_ns': cb3.now_ns,
            'same_n': 2, 'rb': 10.0, 'cool_until_ns': cb3.now_ns + 2_000_000_000, 'cool_yaw': -30.0,
        })
        cr.advance(120)
        cr.observe(103, combat=True, enemy_seen=False, enemy_cover=True, enemy_cover_yaw=25.0, enemy_cover_pitch=0.0,
                   route_visible=True, route_bearing=35.0)
        cb4 = cr.make_ctx()
        cctx4 = TickContext(cb4.bb, cb4.snap, cb4.now_ns, cb4.actuator, cb4.emit, {**cb4.services, 'subgoal_monitor': object()})
        self.assertEqual(turn_to_cover(cctx4), Status.SUCCESS)
        self.assertAlmostEqual(cr.bb.get('combat_cover_turn')['cool_yaw'], -30.0)
        cr.advance(120)
        cr.observe(104, combat=True, enemy_seen=False, enemy_cover=True, enemy_cover_yaw=-30.0, enemy_cover_pitch=0.0,
                   route_visible=True, route_bearing=55.0)
        cb5 = cr.make_ctx()
        cctx5 = TickContext(cb5.bb, cb5.snap, cb5.now_ns, cb5.actuator, cb5.emit, {**cb5.services, 'subgoal_monitor': object()})
        self.assertIsNone(_cover_target(cctx5))  # original stuck HUD yaw still blocked!
        # Stuck hpbar triggers cooldown after same_n >= COVER_STUCK_STREAK with verified rotation
        cr.bb.set('combat_cover_turn', {
            'frame_id': 104, 'yaw': -28.0, 'src': 'hpbar', 't_ns': cb5.now_ns, 'same_n': 2, 'rb': 55.0,
        })
        cr.bb.set('_hpbar_track', {'fid': 104, 'n': 1, 't_ns': cb5.now_ns, 'ep': 1})
        cr.advance(120)
        cr.observe(105, combat=True, enemy_seen=False, enemy_hpbar=True, enemy_hpbar_yaw=-28.0, enemy_hpbar_pitch=-2.0,
                   route_visible=True, route_bearing=80.0)
        cb6 = cr.make_ctx()
        cctx6 = TickContext(cb6.bb, cb6.snap, cb6.now_ns, cb6.actuator, cb6.emit, {**cb6.services, 'subgoal_monitor': object()})
        self.assertIsNone(_cover_target(cctx6))
        self.assertAlmostEqual(cr.bb.get('combat_cover_turn')['cool_yaw'], -28.0)

        # 4) EngageEnemy head_peek pitch hold: fine & outer yaw correction during cyan after _head_peek_tried sends dy == 0
        ec = FakeCard(align_deg=5.0)
        er = Rig(ec)
        er.observe(200, combat=True, hp=180, enemy_seen=True, enemy_yaw=2.2, enemy_pitch=2.1, reticle_state='cyan')
        eb = er.make_ctx()
        ectx = TickContext(eb.bb, eb.snap, eb.now_ns, eb.actuator, eb.emit, {**eb.services, 'subgoal_monitor': object()})
        eng = EngageEnemy()
        eng.start(ectx)
        eng._head_peek_tried = True
        eng._head_peek_active = True
        eb.actuator.sent.clear()
        self.assertTrue(eng._judge(ectx, eb.snap['obs'].signals))
        moves = [i for i in eb.actuator.sent if i.kind == 'move']
        self.assertTrue(moves and all(m.dy == 0 for m in moves), f'expected dy=0 pitch hold, got {moves}')
        # Outer slightly-unaligned yaw (6.0 > align_deg=5.0) also holds head_peek pitch
        er.advance(120)
        er.observe(201, combat=True, hp=180, enemy_seen=True, enemy_yaw=6.0, enemy_pitch=2.1, reticle_state='cyan')
        eb2 = er.make_ctx()
        ectx2 = TickContext(eb2.bb, eb2.snap, eb2.now_ns, eb2.actuator, eb2.emit, {**eb2.services, 'subgoal_monitor': object()})
        eb2.actuator.sent.clear()
        self.assertTrue(eng._judge(ectx2, eb2.snap['obs'].signals))
        moves2 = [i for i in eb2.actuator.sent if i.kind == 'move']
        self.assertTrue(moves2 and all(m.dy == 0 for m in moves2), f'expected outer dy=0 pitch hold, got {moves2}')

        # 5) Close breakaway yields while actively hitting on live red reticle in subgoal mode
        bc = FakeCard()
        bc._mission['retreat'] = {
            'run_ms': 3500, 'settle_ms': 1000, 'max_retreats': 3, 'hold_max_ms': 45000,
            'breakaway': {'near_m': 80, 'run_ms': 8000, 'max_per_combat': 2, 'close_m': 15, 'close_deg': 60, 'close_max': 3, 'close_gap_ms': 3000},
        }
        br = Rig(bc)
        br.observe(300, combat=True, hp=150, reticle_state='red', route_visible=True, route_bearing=5.0)
        bb_ctx = br.make_ctx()
        bb_ctx.snap['objective_dist'] = {'stable_m': 10, 'stable_t_ns': int(bb_ctx.now_ns)}
        bb_ctx.bb.set('combat_since_ns', bb_ctx.now_ns - 5_000_000_000)
        bb_ctx.bb.set('combat_fire_ns', bb_ctx.now_ns - 200_000_000)
        bctx_sg = TickContext(bb_ctx.bb, bb_ctx.snap, bb_ctx.now_ns, bb_ctx.actuator, bb_ctx.emit,
                              {**bb_ctx.services, 'subgoal_monitor': object()})
        bcfg = _ba_cfg(bctx_sg)
        bst = _ba_state(bctx_sg, bb_ctx.bb.get('combat_since_ns'))
        self.assertIsNone(_ba_why(bctx_sg, bst, bcfg))
        self.assertEqual(_ba_why(bb_ctx, _ba_state(bb_ctx, bb_ctx.bb.get('combat_since_ns')), _ba_cfg(bb_ctx)), 'close')
        # When NOT actively hitting (e.g. cyan reticle), close breakaway still triggers in subgoal mode
        br.advance(100)
        br.observe(301, combat=True, hp=150, reticle_state='cyan', route_visible=True, route_bearing=5.0)
        bb_ctx_c = br.make_ctx()
        bb_ctx_c.snap['objective_dist'] = {'stable_m': 10, 'stable_t_ns': int(bb_ctx_c.now_ns)}
        bctx_sg_c = TickContext(bb_ctx_c.bb, bb_ctx_c.snap, bb_ctx_c.now_ns, bb_ctx_c.actuator, bb_ctx_c.emit,
                                {**bb_ctx_c.services, 'subgoal_monitor': object()})
        self.assertEqual(_ba_why(bctx_sg_c, _ba_state(bctx_sg_c, bb_ctx_c.bb.get('combat_since_ns')), _ba_cfg(bctx_sg_c)), 'close')

        # 6) SubgoalMonitor: diverged cone blocks boundary neighbor, diverging room_shift keeps memory,
        #    behind turn_search tries +180 first, direct_push_probe expire marks failed, max streak == 2 (v5.49)
        self.assertEqual(TURN_SEARCH_MAX_STREAK, 2)
        clk = FakeClock()
        src = FakeFrameSource(clk, _img(40))
        adv = FakeAdvisor()
        mon = SubgoalMonitor(FakeCard(), advisor=adv, frame_source=src)
        bel = SimpleNamespace(state_class='gameplay', version=1)
        mon._activate_plan(
            goal_kind='walk_through_exit', target_world_yaw=201.0, commit_s=14,
            climb_taps=0, crouch=False, source='affordance', reason='bump_loop:open',
            now_ns=clk(), snap={}, stable_m=100, marker_y=0.5, overhead_mode=False,
        )
        clk.advance(2_000)
        o_div = Observation(clk(), 1, 'gameplay', 0.9, {'combat': False})
        mon._check_active_plan({'belief': bel, 'obs': o_div}, clk(), 201.0, o_div.signals, None, 150, 0.5)
        self.assertIsNone(mon.plan)
        self.assertTrue(mon.memory.is_blocked(201.0, clk()))
        self.assertTrue(mon.memory.is_blocked(204.2, clk()))  # crosses 202.5 deg sector boundary!
        self.assertFalse(mon.memory.is_blocked(130.0, clk()))  # perpendicular +-55..70 deg arc remains open!
        # room_shifted while diverging (stable_m > start_dist_m) preserves failed-heading memory;
        # room_shifted while non-diverging clears it.
        src_rs = FakeFrameSource(clk, _img(20))
        mon_rs = SubgoalMonitor(FakeCard(), advisor=adv, frame_source=src_rs)
        mon_rs.memory.mark_failed(201.0, clk())
        mon_rs._activate_plan(
            goal_kind='walk_through_exit', target_world_yaw=90.0, commit_s=14,
            climb_taps=0, crouch=False, source='affordance', reason='bump_loop:open',
            now_ns=clk(), snap={}, stable_m=150, marker_y=0.5, overhead_mode=False,
        )
        o_rs0 = Observation(clk(), 10, 'gameplay', 0.9, {'combat': False})
        mon_rs._check_active_plan({'belief': bel, 'obs': o_rs0}, clk(), 90.0, o_rs0.signals, None, 150, 0.5)
        clk.advance(3_200)
        img_hi = np.full((72, 128, 3), 230, dtype=np.uint8)
        img_hi[:, 64:] = 15
        src_rs.image = img_hi
        o_rs1 = Observation(clk(), 11, 'gameplay', 0.9, {'combat': False})
        mon_rs._check_active_plan({'belief': bel, 'obs': o_rs1}, clk(), 90.0, o_rs1.signals, None, 160, 0.5)
        self.assertTrue(mon_rs._plan_room_shifted)
        self.assertTrue(mon_rs.memory.is_blocked(201.0, clk()))  # preserved because 160 > 150!
        # Non-diverging room_shifted (150 <= 150) DOES clear failed-heading memory
        mon_rs._plan_room_shifted = False
        clk.advance(600)
        o_rs2 = Observation(clk(), 12, 'gameplay', 0.9, {'combat': False})
        mon_rs._check_active_plan({'belief': bel, 'obs': o_rs2}, clk(), 90.0, o_rs2.signals, None, 150, 0.5)
        self.assertTrue(mon_rs._plan_room_shifted)
        self.assertFalse(mon_rs.memory.is_blocked(201.0, clk()))
        # direct_push_probe timeout blacklists yaw even if desc shifted
        mon.memory.clear()
        mon._activate_plan(
            goal_kind='walk_through_exit', target_world_yaw=90.0, commit_s=4,
            climb_taps=0, crouch=False, source='depth_fallback', reason='route_missing:direct_push_probe',
            now_ns=clk(), snap={}, stable_m=10, marker_y=0.48, overhead_mode=False,
        )
        mon._plan_max_desc_shift = 0.5
        clk.advance(4_100)
        o_exp = Observation(clk(), 2, 'gameplay', 0.9, {'combat': False})
        mon._check_active_plan({'belief': bel, 'obs': o_exp}, clk(), 90.0, o_exp.signals, None, 10, 0.48)
        self.assertTrue(mon.memory.is_blocked(90.0, clk()))
        # turn_search with _pending_req_side=='behind' chooses +180 first
        mon.memory.clear()
        mon._pending_ticket = 21
        mon._pending_req_yaw = 100.0
        mon._pending_req_side = 'behind'
        mon._pending_req_overhead = False
        mon._pending_req_dist_m = 180
        mon._pending_req_had_plan = False
        mon._pending_req_was_trapped = False
        adv.push_result({'goal_kind': 'turn_search', 'target_x': 0.45, 'commit_s': 6, 'climb_taps': 0, 'crouch': False, 'reason': 'behind'}, ticket=21)
        o_bh = Observation(clk(), 3, 'gameplay', 0.9, {'combat': False, 'marker_seen': True, 'marker_edge': 'behind'})
        mon._poll_vlm({'belief': bel, 'obs': o_bh}, clk(), 100.0, None, is_trapped=True)
        self.assertEqual(mon.plan.goal_kind, 'turn_search')
        self.assertAlmostEqual(mon.plan.target_world_yaw, 280.0, delta=0.5)
        # Behavioral check: streak == 3 converts 4th turn_search into turn_search_streak_reposition walk_through_exit
        mon._turn_search_streak = 3
        mon._pending_ticket = 22
        mon._pending_req_yaw = 280.0
        mon._pending_req_side = 'ahead'
        adv.push_result({'goal_kind': 'turn_search', 'target_x': 0.5, 'commit_s': 6, 'climb_taps': 0, 'crouch': False, 'reason': 'blocked'}, ticket=22)
        o_st = Observation(clk(), 4, 'gameplay', 0.9, {'combat': False})
        mon._poll_vlm({'belief': bel, 'obs': o_st}, clk(), 280.0, None, is_trapped=True)
        self.assertEqual(mon.plan.goal_kind, 'walk_through_exit')
        self.assertIn('turn_search_streak_reposition', mon.plan.reason)

        # 7) FollowMinimapRoute._threat_gate caps hold_ms in subgoal mode
        fm = FollowMinimapRoute()
        fm._th = {'hold_ms': 8000.0, 'cooldown_ms': 5000.0, 'front_deg': 45.0, 'hold_px': 40.0, 'face_deadzone_deg': 8.0}
        t_r0 = 1_000_000_000
        fm._th_hold = {'t0_ns': t_r0}
        obs_r = Observation(t_r0 + int((SUBGOAL_THREAT_HOLD_MAX_MS + 100.0) * 1e6), 5, 'gameplay', 0.9, {'combat': False})
        emitted_r = []
        rctx_leg = TickContext(Blackboard(), {'obs': obs_r}, obs_r.t_ns, None, lambda s, k, d: emitted_r.append((k, d)), {})
        self.assertTrue(fm._threat_gate(rctx_leg, obs_r, obs_r.signals))  # legacy holds full 8s
        rctx_sg = TickContext(Blackboard(), {'obs': obs_r}, obs_r.t_ns, None, lambda s, k, d: emitted_r.append((k, d)), {'subgoal_monitor': object()})
        self.assertFalse(fm._threat_gate(rctx_sg, obs_r, obs_r.signals))  # subgoal ends at cap!

        # 8) PressPrompt: int _last_consumed_t_ns (>2^53 safe) and _wait_retry updates _last_consumed_t_ns
        h_p = Harness()
        h_p.services['subgoal_monitor'] = object()
        big_base = (1 << 54) + 123
        h_p.act.last_look_ns = big_base - 10_000
        pl = PressPrompt()
        h_p.put_text('Press F to open', 900)
        c0 = h_p.ctx(1000)
        snap_big = dict(c0.snap)
        snap_big['text'] = {'prompt': {'text': 'Press F to open', 't_ns': big_base}}
        c_big = TickContext(h_p.bb, snap_big, big_base + 1_000, h_p.act, c0.emit, h_p.services)
        pl.start(c_big)
        pl.tick(c_big)
        self.assertIsInstance(pl._last_consumed_t_ns, int)
        self.assertEqual(pl._last_consumed_t_ns, big_base)
        # Wait retry press also consumes retry OCR t_ns so halt->start cannot double-tap retry entry
        retry_t = big_base + 5_000_000_000
        snap_retry = dict(snap_big)
        snap_retry['text'] = {'prompt': {'text': 'Press F to open', 't_ns': retry_t}}
        pl.tick(TickContext(h_p.bb, snap_retry, retry_t + 1_000, h_p.act, c0.emit, h_p.services))
        self.assertEqual(pl._last_consumed_t_ns, retry_t)
        taps_before = len([k for k in h_p.act.kinds() if k == ('tap', 'f')])
        pl.halt(TickContext(h_p.bb, snap_retry, retry_t + 2_000, h_p.act, c0.emit, h_p.services))
        pl.start(TickContext(h_p.bb, snap_retry, retry_t + 3_000, h_p.act, c0.emit, h_p.services))
        pl.tick(TickContext(h_p.bb, snap_retry, retry_t + 4_000, h_p.act, c0.emit, h_p.services))
        self.assertEqual(len([k for k in h_p.act.kinds() if k == ('tap', 'f')]), taps_before)

        # 9) v5.34 reviewer P2 hardening checks:
        # 9a) _find_hpbar 1px full_hsv continuity rejects exclude-clipped & vertical-ROI-clipped wide bars,
        #     while preserving genuine isolated bars starting right at rx0=128
        img_ex_clip = np.zeros((720, 1280, 3), dtype=np.uint8)
        img_ex_clip[252:255, 79:248] = (235, 30, 30)  # spans across holocall exclude edge x=224 -> 24px stub
        self.assertIsNone(_find_hpbar(img_ex_clip, cp_ep))
        img_v_clip = np.zeros((720, 1280, 3), dtype=np.uint8)
        img_v_clip[82:89, 500:514] = (235, 30, 30)  # straddles ry0=86 (7px tall block clipped to 3px)
        self.assertIsNone(_find_hpbar(img_v_clip, cp_ep))
        img_touch_rx0 = np.zeros((720, 1280, 3), dtype=np.uint8)
        img_touch_rx0[400:403, 128:152] = (240, 20, 20)  # genuine 24x3 isolated bar flush with rx0=128
        self.assertIsNotNone(_find_hpbar(img_touch_rx0, bare_ep))
        # 9b) _head_peek_active clears on large target switch so new target tracks pitch normally
        er.advance(120)
        er.observe(202, combat=True, hp=180, enemy_seen=True, enemy_yaw=14.0, enemy_pitch=2.1, reticle_state='cyan')
        eb3 = er.make_ctx()
        ectx3 = TickContext(eb3.bb, eb3.snap, eb3.now_ns, eb3.actuator, eb3.emit, {**eb3.services, 'subgoal_monitor': object()})
        eb3.actuator.sent.clear()
        self.assertTrue(eng._judge(ectx3, eb3.snap['obs'].signals))
        self.assertFalse(eng._head_peek_active)
        self.assertTrue(any(m.dy > 0 for m in eb3.actuator.sent if m.kind == 'move'))
        # 9c) actively_hitting returns None early without falling through to 'death' breakaway
        br.observe(302, combat=True, hp=50, reticle_state='red', route_visible=True, route_bearing=5.0)
        bb_low = br.make_ctx()
        bb_low.snap['objective_dist'] = {'stable_m': 10, 'stable_t_ns': int(bb_low.now_ns)}
        bb_low.bb.set('combat_since_ns', bb_low.now_ns - 20_000_000_000)
        bb_low.bb.set('combat_fire_ns', bb_low.now_ns - 150_000_000)
        bb_low.bb.set('breakaway', {'active': False, 'deaths': 1, 'objective': 'Find', 'objective_deaths': 1})
        bctx_low = TickContext(bb_low.bb, bb_low.snap, bb_low.now_ns, bb_low.actuator, bb_low.emit,
                               {**bb_low.services, 'subgoal_monitor': object()})
        self.assertIsNone(_ba_why(bctx_low, _ba_state(bctx_low, bb_low.bb.get('combat_since_ns')), _ba_cfg(bctx_low)))
        # 9d) PressPrompt math.ceil prevents double-tap on positive fractional float timestamps
        h_pf = Harness()
        h_pf.services['subgoal_monitor'] = object()
        h_pf.put_text('Press F to open', 1)
        cf0 = h_pf.ctx(2)
        snap_f = dict(cf0.snap)
        snap_f['text'] = {'prompt': {'text': 'Press F to open', 't_ns': 10_000_000.5}}
        pl_f = PressPrompt()
        pl_f.start(TickContext(h_pf.bb, snap_f, 10_001_000, h_pf.act, cf0.emit, h_pf.services))
        pl_f.tick(TickContext(h_pf.bb, snap_f, 10_001_000, h_pf.act, cf0.emit, h_pf.services))
        self.assertEqual(pl_f._last_consumed_t_ns, 10_000_001)
        pl_f.halt(TickContext(h_pf.bb, snap_f, 10_002_000, h_pf.act, cf0.emit, h_pf.services))
        pl_f.start(TickContext(h_pf.bb, snap_f, 10_003_000, h_pf.act, cf0.emit, h_pf.services))
        pl_f.tick(TickContext(h_pf.bb, snap_f, 10_004_000, h_pf.act, cf0.emit, h_pf.services))
        self.assertEqual(len([k for k in h_pf.act.kinds() if k == ('tap', 'f')]), 1)

    def test_v535_low_headroom_and_unstuck(self) -> None:
        """v5.35: VLM headroom telemetry, severe low-headroom parkour rejection & proactive abort, unstuck 24-angle step."""
        import json as _json
        import math as _math
        from types import SimpleNamespace
        import numpy as np
        from agent.bt import TickContext
        from agent.contracts import Blackboard, Observation
        from agent.runtime.subgoal_leaves import (
            BACKSTEP_HOLD_MS,
            ExecuteSubgoal,
            LOW_HEADROOM_SEVERE_THRESH,
            SEVERE_BACKSTEP_HOLD_MS,
            SubgoalMonitor,
            TURN_SEARCH_MIN_STEP_DEG,
        )
        from agent.runtime.trees import _unstuck
        from agent.slm.subgoal_v4 import plan_visual_subgoal
        from agent.world.subgoal_memory import DepthSectors, angle_diff_deg
        from agent.tests.test_v4_subgoal import FakeAdvisor, FakeClock

        class _Act:
            def __init__(self):
                self.sent = []
                self.look_dx_total = 0
            def send(self, intent):
                self.sent.append(intent)
                return True

        class _Card:
            raw = {'controls': {'forward': {'key': 'w'}, 'back': {'key': 's'}, 'left': {'key': 'a'},
                                'right': {'key': 'd'}, 'jump': {'key': 'space'}, 'sprint': {'key': 'shift'},
                                'crouch': {'key': 'c'}, 'look': {'units_per_degree': 10.0}}}
            def control(self, name):
                return self.raw['controls'].get(name)
            def budget_ms(self, _):
                return 60_000
            def state_class(self, st):
                return 'gameplay' if st in ('gameplay', 'holocall') else st

        # 1) plan_visual_subgoal forwards ceiling_close + low_headroom and guides VLM
        sys_p, usr_p, _, _ = plan_visual_subgoal(
            objective='Find the van',
            depth_sectors={'left_open': 0.5, 'center_open': 0.6, 'right_open': 0.4,
                           'front_blocked': False, 'upper_climbable': True,
                           'ceiling_close': 1.44, 'low_headroom': True},
        )
        self.assertIn('depth.low_headroom', sys_p)
        payload = _json.loads(usr_p.split('Navigation context: ', 1)[1])
        self.assertEqual(payload['depth']['ceiling_close'], 1.44)
        self.assertTrue(payload['depth']['low_headroom'])

        # 2) SubgoalMonitor._poll_vlm converts parkour_climb under severe low headroom into turn_search
        #    and avoids blocked 195 deg without letting in-FOV best_rel_deg (-30) pollute _last_chosen_sector
        clk = FakeClock()
        adv = FakeAdvisor()
        card = _Card()
        evs: list[tuple[str, str, dict]] = []
        mon = SubgoalMonitor(card, emit=lambda s, k, d: evs.append((s, k, d)), advisor=adv)
        bel = SimpleNamespace(state='gameplay', state_class='gameplay', confidence=0.95, since_ns=clk(), version=1)
        obs = Observation(clk(), 1, 'gameplay', 0.9, {'combat': False})
        d_sev = DepthSectors(
            left_open=0.6, center_open=0.4, right_open=0.5,
            best_rel_deg=-30.0, best_open=0.6, front_blocked=False,
            upper_climbable=True, hfov_deg=80.0, ceiling_close=1.45,
        )
        mon.memory.mark_failed(195.0, clk())
        mon._pending_ticket = 101
        mon._pending_req_yaw = 90.0
        mon._pending_req_hfov = 80.0
        mon._pending_req_side = 'ahead'
        mon._pending_req_overhead = True
        mon._pending_req_dist_m = 10
        mon._pending_req_depth = d_sev
        mon._pending_req_hazard_front = False
        mon._pending_req_had_plan = False
        mon._pending_req_was_trapped = False
        adv.push_result({'goal_kind': 'parkour_climb', 'target_x': 0.5, 'commit_s': 8,
                         'climb_taps': 2, 'crouch': False, 'reason': 'climb crates'}, ticket=101)
        mon._poll_vlm({'belief': bel, 'obs': obs}, clk(), 90.0, d_sev, is_trapped=True)
        self.assertEqual(mon.plan.goal_kind, 'turn_search')
        self.assertEqual(mon.plan.reason, 'low_headroom_no_climb')
        self.assertEqual(mon.plan.source, 'vlm_shifted')
        self.assertGreaterEqual(angle_diff_deg(mon.plan.target_world_yaw, 90.0), TURN_SEARCH_MIN_STEP_DEG)
        self.assertFalse(mon.memory.is_blocked(mon.plan.target_world_yaw, clk()))
        self.assertTrue(mon.memory.is_blocked(90.0, clk()))

        # 2b) TURN_SEARCH_MAX_STREAK converts low_headroom_no_climb into walk_through_exit reposition
        mon.memory.clear()
        mon.plan = None
        mon._turn_search_streak = 3
        mon._pending_ticket = 103
        mon._pending_req_yaw = 90.0
        mon._pending_req_depth = d_sev
        adv.push_result({'goal_kind': 'parkour_climb', 'target_x': 0.5, 'commit_s': 8,
                         'climb_taps': 2, 'crouch': False, 'reason': 'climb crates'}, ticket=103)
        mon._poll_vlm({'belief': bel, 'obs': obs}, clk(), 90.0, d_sev, is_trapped=True)
        self.assertEqual(mon.plan.goal_kind, 'walk_through_exit')
        self.assertIn('turn_search_streak_reposition', mon.plan.reason)
        self.assertEqual(mon.plan.climb_taps, 0)
        self.assertFalse(mon.plan.crouch)

        # 2c) should_apply == False leaves memory._expiry (all 8 blocked) and _last_chosen_sector untouched
        mon.memory.clear()
        mon._turn_search_streak = 0
        for s_i in range(8):
            mon.memory.mark_failed(s_i * 45.0, clk())
        mon.memory._last_chosen_sector = 7
        mon._activate_plan(
            goal_kind='walk_through_exit', target_world_yaw=0.0, commit_s=12,
            climb_taps=0, crouch=False, source='vlm', reason='active_vlm_exit',
            now_ns=clk(), snap={}, stable_m=20, marker_y=0.5, overhead_mode=False,
        )
        keep_id = mon.plan.subgoal_id
        mon._pending_ticket = 104
        mon._pending_req_yaw = 0.0
        mon._pending_req_depth = d_sev
        adv.push_result({'goal_kind': 'parkour_climb', 'target_x': 0.5, 'commit_s': 8,
                         'climb_taps': 2, 'crouch': False, 'reason': 'climb'}, ticket=104)
        mon._poll_vlm({'belief': bel, 'obs': obs}, clk(), 0.0, d_sev, is_trapped=True)
        self.assertEqual(mon.plan.subgoal_id, keep_id)
        self.assertEqual(len(mon.memory._expiry), 8)
        self.assertEqual(mon.memory._last_chosen_sector, 7)

        # 2d) upgraded_close_right_ledge does NOT upgrade under severe ceiling_close or blacklist exit yaw
        mon.memory.clear()
        mon.plan = None
        d_sev_r = DepthSectors(
            left_open=0.5, center_open=0.4, right_open=0.2,
            best_rel_deg=-20.0, best_open=0.5, front_blocked=False,
            upper_climbable=True, climb_rel_deg=15.0, hfov_deg=80.0, ceiling_close=1.45,
        )
        mon._pending_ticket = 105
        mon._pending_req_yaw = 0.0
        mon._pending_req_side = 'left'
        mon._pending_req_overhead = True
        mon._pending_req_dist_m = 10
        mon._pending_req_depth = d_sev_r
        mon._pending_req_hazard_front = False
        adv.push_result({'goal_kind': 'walk_through_exit', 'target_x': 0.8, 'commit_s': 8,
                         'climb_taps': 0, 'crouch': False, 'reason': 'open right'}, ticket=105)
        mon._poll_vlm({'belief': bel, 'obs': obs}, clk(), 0.0, d_sev_r, is_trapped=True)
        self.assertEqual(mon.plan.reason, 'scan_toward_overhead_left')
        self.assertFalse(mon.memory.is_blocked(15.0, clk()))

        # 2e) _pending_req_hazard_front blocks parkour_climb even after live affordance expired
        mon.memory.clear()
        mon.plan = None
        mon._pending_ticket = 106
        mon._pending_req_yaw = 45.0
        mon._pending_req_side = 'ahead'
        mon._pending_req_depth = None
        mon._pending_req_hazard_front = True
        adv.push_result({'goal_kind': 'parkour_climb', 'target_x': 0.5, 'commit_s': 8,
                         'climb_taps': 2, 'crouch': False, 'reason': 'climb'}, ticket=106)
        mon._poll_vlm({'belief': bel, 'obs': obs}, clk(), 45.0, None, is_trapped=True)
        self.assertEqual(mon.plan.goal_kind, 'turn_search')
        self.assertEqual(mon.plan.reason, 'low_headroom_no_climb')
        mon._pending_req_hazard_front = False

        # Clear ceiling_close (0.72 < 0.88 v5.49 climb veto threshold) still permits parkour_climb when enclosed
        mon.memory.clear()
        mon.ceil_ring.clear()
        mon.plan = None
        d_mod = DepthSectors(
            left_open=0.4, center_open=0.4, right_open=0.4,
            best_rel_deg=0.0, best_open=0.4, front_blocked=False,
            upper_climbable=True, hfov_deg=80.0, ceiling_close=0.72,
        )
        self.assertLess(0.72, LOW_HEADROOM_SEVERE_THRESH)
        mon._pending_ticket = 102
        mon._pending_req_yaw = 45.0
        mon._pending_req_depth = d_mod
        adv.push_result({'goal_kind': 'parkour_climb', 'target_x': 0.5, 'commit_s': 8,
                         'climb_taps': 2, 'crouch': False, 'reason': 'climb crate'}, ticket=102)
        mon._poll_vlm({'belief': bel, 'obs': obs}, clk(), 45.0, d_mod, is_trapped=True)
        self.assertEqual(mon.plan.goal_kind, 'parkour_climb')

        # 3) ExecuteSubgoal: proactive backstep + abort on parkour_climb with sustained severe ceiling_close (v5.38 hysteresis)
        act = _Act()
        ex = ExecuteSubgoal()
        mon.memory.clear()
        mon._activate_plan(
            goal_kind='parkour_climb', target_world_yaw=0.0, commit_s=8,
            climb_taps=2, crouch=False, source='vlm', reason='climb shelf',
            now_ns=clk(), snap={}, stable_m=10, marker_y=0.45, overhead_mode=True,
        )
        orig_id = mon.plan.subgoal_id
        grid_sev = np.full((9, 16), 0.25, dtype=np.float32)
        grid_sev[:2, :] = 1.60
        view_sev = {'grid': grid_sev.tolist(), 't_ns': clk(), 'motion_stalled': False}
        snap_sev = {'belief': bel, 'obs': obs, 'view': view_sev, 'blocked': False}
        svcs = {'card': card, 'subgoal_monitor': mon}
        evs.clear()
        ctx0 = TickContext(Blackboard(), snap_sev, clk(), act, lambda s, k, d: evs.append((s, k, d)), svcs)
        ex.start(ctx0)
        # Early ticks (< 1400 ms plan age) must NOT abort a fresh parkour_climb on moderate-severe transient ceiling
        ex.tick(ctx0)
        self.assertEqual([d for _, k, d in evs if k == 'headroom_backstep'], [])
        act.sent.clear()
        for _ in range(3):
            clk.advance(350)
            view_sev['t_ns'] = clk()
            ex.tick(TickContext(Blackboard(), snap_sev, clk(), act, lambda s, k, d: evs.append((s, k, d)), svcs))
        self.assertEqual([d for _, k, d in evs if k == 'headroom_backstep'], [])
        act.sent.clear()
        clk.advance(400)  # plan_age = 1450 ms >= 1400 ms, sustained severe_lh_ms = 1450 ms >= 700 ms
        view_sev['t_ns'] = clk()
        ex.tick(TickContext(Blackboard(), snap_sev, clk(), act, lambda s, k, d: evs.append((s, k, d)), svcs))
        hb_evs = [d for _, k, d in evs if k == 'headroom_backstep']
        self.assertEqual(len(hb_evs), 1)
        self.assertEqual(set(hb_evs[0].keys()), {'ceil'})  # matches contracts.py:257
        self.assertTrue(ex._backstep_abort_after)
        self.assertAlmostEqual(ex._backstep_rem_ms, SEVERE_BACKSTEP_HOLD_MS, delta=1.0)
        clk.advance(260)
        view_sev['t_ns'] = clk()
        ex.tick(TickContext(Blackboard(), snap_sev, clk(), act, lambda s, k, d: evs.append((s, k, d)), svcs))
        self.assertEqual(mon.plan.subgoal_id, orig_id)
        clk.advance(300)
        view_sev['t_ns'] = clk()
        ex.tick(TickContext(Blackboard(), snap_sev, clk(), act, lambda s, k, d: evs.append((s, k, d)), svcs))
        s_holds = [i for i in act.sent if i.kind == 'hold' and i.key == 's']
        self.assertTrue(all(int(i.ms or 0) <= int(BACKSTEP_HOLD_MS) for i in s_holds))
        self.assertFalse(any(i.key == 'w' and i.kind == 'hold' for i in act.sent))
        self.assertTrue(mon.memory.is_blocked(0.0, clk()))
        self.assertNotEqual(mon.plan.subgoal_id if mon.plan else 0, orig_id)

        # Mid-backstep exit from gameplay emits ZERO stray 's' release, clears abort flag,
        # and restores _backstep_used = False so proactive abort re-arms on gameplay return
        act2 = _Act()
        ex2 = ExecuteSubgoal()
        mon.memory.clear()
        mon._activate_plan(
            goal_kind='parkour_climb', target_world_yaw=0.0, commit_s=8,
            climb_taps=2, crouch=False, source='vlm', reason='climb shelf',
            now_ns=clk(), snap={}, stable_m=10, marker_y=0.45, overhead_mode=True,
        )
        view_sev['t_ns'] = clk()
        c_g = TickContext(Blackboard(), snap_sev, clk(), act2, lambda s, k, d: None, svcs)
        ex2.start(c_g)
        for _ in range(4):
            clk.advance(400)
            view_sev['t_ns'] = clk()
            ex2.tick(TickContext(Blackboard(), snap_sev, clk(), act2, lambda s, k, d: None, svcs))
        self.assertTrue(ex2._backstep_abort_after)
        act2.sent.clear()
        clk.advance(600)
        bel_pause = SimpleNamespace(state='pause_menu', state_class='pause_menu', confidence=0.99, since_ns=clk(), version=2)
        snap_pause = {'belief': bel_pause, 'obs': Observation(clk(), 2, 'pause_menu', 0.99, {}), 'view': view_sev}
        ex2.tick(TickContext(Blackboard(), snap_pause, clk(), act2, lambda s, k, d: None, svcs))
        self.assertEqual(act2.sent, [])
        self.assertFalse(ex2._backstep_abort_after)
        self.assertFalse(ex2._backstep_used)
        # Re-entering gameplay on the same subgoal re-triggers proactive backstep instead of walking forward
        view_sev['t_ns'] = clk()
        ex2.tick(TickContext(Blackboard(), snap_sev, clk(), act2, lambda s, k, d: None, svcs))
        self.assertTrue(ex2._backstep_abort_after)
        self.assertFalse(any(i.key == 'w' and i.kind == 'hold' for i in act2.sent))

        # 4) _unstuck turns 75 + 180 = 255 deg (gcd=15 -> 24 distinct headings vs 3-cycle)
        ut = _unstuck(card)
        looks = [c['args']['dx'] for c in ut['child']['children'] if c.get('action') == 'look']
        self.assertEqual(looks, [750, 1800])
        self.assertEqual(_math.gcd(sum(looks) // 10, 360), 15)

    def test_v536_round_u_fixes(self) -> None:
        """v5.36: head_peek pitch hold up to 5.0 deg (no premature clear), streak preserved across placeholder exits, healthy death backwards_turn >= 95 deg."""
        from types import SimpleNamespace
        from agent.bt import TickContext
        from agent.contracts import Observation
        from agent.runtime.mission_breakaway import _config_values as _ba_cfg, _state as _ba_state, _why as _ba_why
        from agent.runtime.mission_combat import EngageEnemy, HEAD_PEEK_HOLD_MAX_DEG
        from agent.runtime.subgoal_leaves import SubgoalMonitor
        from agent.tests.test_mission_combat import FakeCard, Rig
        from agent.tests.test_v4_subgoal import FakeAdvisor, FakeClock

        # 1) head_peek stays active and holds dy=0 when lifted pitch reads +3.4 deg (<= 5.0),
        #    clears when pitch jumps past HEAD_PEEK_HOLD_MAX_DEG (5.6 > 5.0)
        ec = FakeCard(align_deg=5.0)
        er = Rig(ec)
        er.observe(10, combat=True, hp=180, enemy_seen=True, enemy_yaw=2.4, enemy_pitch=3.4, reticle_state='cyan')
        eb = er.make_ctx()
        ectx = TickContext(eb.bb, eb.snap, eb.now_ns, eb.actuator, eb.emit, {**eb.services, 'subgoal_monitor': object()})
        eng = EngageEnemy()
        eng.start(ectx)
        eng._head_peek_tried = True
        eng._head_peek_active = True
        eb.actuator.sent.clear()
        self.assertTrue(eng._judge(ectx, eb.snap['obs'].signals))
        self.assertTrue(eng._head_peek_active)
        moves = [i for i in eb.actuator.sent if i.kind == 'move']
        self.assertTrue(moves and all(m.dy == 0 for m in moves), f'expected dy=0 at pitch=3.4, got {moves}')

        # Tight align_deg (2.0 < 3.4 <= 5.0) stays aligned on cyan (anti-livelock) and does NOT fire unlocked on unknown
        ec_t = FakeCard(align_deg=2.0)
        er_t = Rig(ec_t)
        er_t.observe(11, combat=True, hp=180, enemy_seen=True, enemy_yaw=0.5, enemy_pitch=3.4, reticle_state='cyan')
        eb_t = er_t.make_ctx()
        ectx_t = TickContext(eb_t.bb, eb_t.snap, eb_t.now_ns, eb_t.actuator, eb_t.emit, {**eb_t.services, 'subgoal_monitor': object()})
        eng_t = EngageEnemy()
        eng_t.start(ectx_t)
        eng_t._head_peek_tried = True
        eng_t._head_peek_active = True
        eng_t._judge(ectx_t, eb_t.snap['obs'].signals)
        self.assertTrue(eng_t._last_aligned)
        self.assertGreaterEqual(eng_t._cyan_n, 1)

        er_u = Rig(ec_t)
        er_u.observe(12, combat=True, hp=180, enemy_seen=True, enemy_yaw=0.5, enemy_pitch=3.4, reticle_state='unknown')
        eb_u = er_u.make_ctx()
        ectx_u = TickContext(eb_u.bb, eb_u.snap, eb_u.now_ns, eb_u.actuator, eb_u.emit, {**eb_u.services, 'subgoal_monitor': object()})
        eng_u = EngageEnemy()
        eng_u.start(ectx_u)
        eng_u._head_peek_tried = True
        eng_u._head_peek_active = True
        eng_u._judge(ectx_u, eb_u.snap['obs'].signals)
        self.assertEqual(eng_u._shots, 0)

        # Freshly latched _cyan_held on unknown frame still blocks firing (re-reads self._cyan_lock after L1581)
        er_h = Rig(ec)
        er_h.observe(13, combat=True, hp=180, enemy_seen=True, enemy_yaw=0.5, enemy_pitch=1.0, reticle_state='unknown')
        eb_h = er_h.make_ctx()
        eb_h.bb.set('reticle_last', {'state': 'cyan', 't_ns': eb_h.now_ns})
        eb_h.actuator.last_look_ns = eb_h.now_ns - 50_000_000
        ectx_h = TickContext(eb_h.bb, eb_h.snap, eb_h.now_ns, eb_h.actuator, eb_h.emit, {**eb_h.services, 'subgoal_monitor': object()})
        eng_h = EngageEnemy()
        eng_h.start(ectx_h)
        eng_h._judge(ectx_h, eb_h.snap['obs'].signals)
        self.assertTrue(eng_h._cyan_lock)
        self.assertEqual(eng_h._shots, 0)

        # Large vertical jump (> HEAD_PEEK_HOLD_MAX_DEG) clears _head_peek_active and pitches toward new target
        er.advance(120)
        er.observe(14, combat=True, hp=180, enemy_seen=True, enemy_yaw=1.0, enemy_pitch=HEAD_PEEK_HOLD_MAX_DEG + 0.6, reticle_state='cyan')
        eb2 = er.make_ctx()
        ectx2 = TickContext(eb2.bb, eb2.snap, eb2.now_ns, eb2.actuator, eb2.emit, {**eb2.services, 'subgoal_monitor': object()})
        eb2.actuator.sent.clear()
        eng._judge(ectx2, eb2.snap['obs'].signals)
        self.assertFalse(eng._head_peek_active)
        self.assertTrue(any(m.dy > 0 for m in eb2.actuator.sent if m.kind == 'move'))

        # 2) SubgoalMonitor keeps _turn_search_streak across fleeting depth_fallback/affordance walk_through_exit
        #    and resets it once room_shifted/progressed or a VLM non-turn plan activates
        clk = FakeClock()
        adv = FakeAdvisor()
        mon = SubgoalMonitor(SimpleNamespace(raw={'controls': {}}), emit=lambda *a: None, advisor=adv)
        mon._turn_search_streak = 3
        mon._activate_plan(
            goal_kind='walk_through_exit', target_world_yaw=76.0, commit_s=8,
            climb_taps=0, crouch=False, source='depth_fallback', reason='bump_loop:depth_open_1.00',
            now_ns=clk(), snap={}, stable_m=100, marker_y=0.5, overhead_mode=False,
        )
        self.assertEqual(mon._turn_search_streak, 3)
        mon._activate_plan(
            goal_kind='walk_through_exit', target_world_yaw=104.0, commit_s=8,
            climb_taps=0, crouch=False, source='affordance', reason='bump_loop:affordance_open_0.67',
            now_ns=clk(), snap={}, stable_m=100, marker_y=0.5, overhead_mode=False,
        )
        self.assertEqual(mon._turn_search_streak, 3)
        # room_shifted on finish clears streak
        mon._plan_room_shifted = True
        mon._finish_plan('superseded', clk())
        self.assertEqual(mon._turn_search_streak, 0)
        # VLM non-turn plan activation also clears streak
        mon._turn_search_streak = 3
        mon._activate_plan(
            goal_kind='walk_through_exit', target_world_yaw=25.0, commit_s=8,
            climb_taps=0, crouch=False, source='vlm_shifted', reason='turn_search_streak_reposition',
            now_ns=clk(), snap={}, stable_m=100, marker_y=0.5, overhead_mode=False,
        )
        self.assertEqual(mon._turn_search_streak, 0)

        # 3) breakaway(why='death') suppressed when healthy (>=47.5%) and bearing is -112 deg (>= 95 deg),
        #    still allowed when hurt (<47.5%) or facing toward objective (40 deg)
        bc = FakeCard()
        bc._mission['retreat'] = {
            'run_ms': 3500, 'settle_ms': 1000, 'max_retreats': 3, 'hold_max_ms': 45000,
            'breakaway': {'near_m': 80, 'run_ms': 8000, 'max_per_combat': 2, 'min_deaths': 1,
                          'close_m': 15, 'close_deg': 60, 'close_max': 3, 'close_gap_ms': 3000},
        }
        def _eval_ba(hp_val, brg_val):
            rig_b = Rig(bc)
            rig_b.observe(20, combat=True, hp=hp_val, reticle_state='cyan', route_visible=True, route_bearing=brg_val)
            ctx_b = rig_b.make_ctx()
            ctx_b.bb.set('combat_since_ns', ctx_b.now_ns - 20_000_000_000)
            ctx_b.bb.set('breakaway', {'active': False, 'deaths': 1, 'objective': 'Find', 'objective_deaths': 1})
            sctx = TickContext(ctx_b.bb, ctx_b.snap, ctx_b.now_ns, ctx_b.actuator, ctx_b.emit,
                               {**ctx_b.services, 'subgoal_monitor': object()})
            return _ba_why(sctx, _ba_state(sctx, ctx_b.bb.get('combat_since_ns')), _ba_cfg(sctx))

        self.assertIsNone(_eval_ba(160, -112.0))       # healthy + wide backward turn suppressed
        self.assertEqual(_eval_ba(160, 40.0), 'death') # healthy + forward toward objective allowed
        self.assertEqual(_eval_ba(70, -112.0), 'death')# hurt (<47.5%) + backward escape allowed

    def test_v537_elevated_turn_and_fallback_climb(self) -> None:
        """v5.37: suppress premature floor_changed during elevated turn_search; block fallback parkour_climb under severe low headroom or blind affordance."""
        from types import SimpleNamespace
        from agent.runtime.subgoal_leaves import FLOOR_DROP_MIN_AGE_MS, FLOOR_DROP_MIN_MS, FLOOR_DROP_STREAK, FLOOR_DROP_Y, SubgoalMonitor
        from agent.world.subgoal_memory import DepthSectors
        from agent.tests.test_v4_subgoal import FakeClock

        clk = FakeClock()
        mon = SubgoalMonitor(SimpleNamespace(raw={'controls': {}}), emit=lambda *a: None)
        mon._last_climb_ns = clk()  # perched on intermediate crate (is_elevated_climb == True)
        mon._activate_plan(
            goal_kind='turn_search', target_world_yaw=130.0, commit_s=6,
            climb_taps=0, crouch=False, source='vlm', reason='inspect upper walkway',
            now_ns=clk(), snap={}, stable_m=10, marker_y=0.25, overhead_mode=True,
        )
        tid = mon.plan.subgoal_id
        clk.advance(int(FLOOR_DROP_MIN_AGE_MS) + 200)
        for i in range(FLOOR_DROP_STREAK + 2):
            clk.advance(int(FLOOR_DROP_MIN_MS))
            snap_i = {'obs': SimpleNamespace(frame_id=10 + i)}
            mon._check_active_plan(snap_i, clk(), 130.0, {'marker_seen': True, 'marker_edge': 'none', 'marker_y': FLOOR_DROP_Y + 0.08}, None, 10, FLOOR_DROP_Y + 0.08)
        self.assertIsNotNone(mon.plan)
        self.assertEqual(mon.plan.subgoal_id, tid)  # did NOT prematurely declare floor_changed mid-turn_search

        # Non-turn_search walk_through_exit still declares floor_changed normally even when recently elevated
        mon._last_climb_ns = clk()
        mon._activate_plan(
            goal_kind='walk_through_exit', target_world_yaw=130.0, commit_s=8,
            climb_taps=0, crouch=False, source='vlm', reason='walk onto floor',
            now_ns=clk(), snap={}, stable_m=10, marker_y=0.25, overhead_mode=True,
        )
        clk.advance(int(FLOOR_DROP_MIN_AGE_MS) + 200)
        for i in range(FLOOR_DROP_STREAK + 2):
            clk.advance(int(FLOOR_DROP_MIN_MS))
            snap_i = {'obs': SimpleNamespace(frame_id=50 + i)}
            if mon.plan is not None:
                mon._check_active_plan(snap_i, clk(), 130.0, {'marker_seen': True, 'marker_edge': 'none', 'marker_y': FLOOR_DROP_Y + 0.08}, None, 10, FLOOR_DROP_Y + 0.08)
        self.assertIsNone(mon.plan)

        # _start_fallback_plan: blocks both affordance_climb and depth_upper_ledge under severe ceiling_close
        d_cl_sev = DepthSectors(
            left_open=0.2, center_open=0.2, right_open=0.2,
            best_rel_deg=0.0, best_open=0.2, front_blocked=False,
            upper_climbable=True, climb_rel_deg=0.0, hfov_deg=80.0, ceiling_close=1.6,
        )
        aff_hi = SimpleNamespace(
            t_ns=clk(), confidence=0.85, best_climb_deg=0.0, best_climb_score=0.90,
            best_walk_deg=None, best_walk_score=0.1, hazard_front=False, trap_front=False,
        )
        mon.memory.clear()
        p_sev = mon._start_fallback_plan(
            snap={'affordance': aff_hi}, now_ns=clk(), current_yaw=0.0, depth=d_cl_sev,
            stable_m=10, marker_y=0.25, overhead_mode=True, trap_reason='elevation_chevron_up',
        )
        self.assertNotEqual(p_sev.goal_kind, 'parkour_climb')

        # _start_fallback_plan: blocks depth_upper_ledge when fresh affordance is blind (conf=0.052 < 0.25)
        d_cl_ok = DepthSectors(
            left_open=0.2, center_open=0.2, right_open=0.2,
            best_rel_deg=0.0, best_open=0.2, front_blocked=False,
            upper_climbable=True, climb_rel_deg=0.0, hfov_deg=80.0, ceiling_close=0.4,
        )
        aff_blind = SimpleNamespace(
            t_ns=clk(), confidence=0.052, best_climb_deg=None, best_climb_score=0.05,
            best_walk_deg=None, best_walk_score=0.1, hazard_front=False, trap_front=False,
        )
        mon.memory.clear()
        p_blind = mon._start_fallback_plan(
            snap={'affordance': aff_blind}, now_ns=clk(), current_yaw=0.0, depth=d_cl_ok,
            stable_m=10, marker_y=0.25, overhead_mode=True, trap_reason='elevation_chevron_up',
        )
        self.assertNotEqual(p_blind.goal_kind, 'parkour_climb')

    def test_v538_climb_proactive_lh_hysteresis(self) -> None:
        """v5.38 (E0): reset sustain counter on ceiling clear, and abort immediately on extreme ceil >= 2.20 when pre_blocked."""
        from types import SimpleNamespace
        import numpy as np
        from agent.bt import TickContext
        from agent.contracts import Blackboard, Observation
        from agent.runtime.subgoal_leaves import ExecuteSubgoal, SubgoalMonitor
        from agent.tests.test_v4_subgoal import FakeClock

        class _Card:
            raw = {'controls': {'forward': {'key': 'w'}, 'back': {'key': 's'}, 'left': {'key': 'a'},
                                'right': {'key': 'd'}, 'jump': {'key': 'space'}, 'sprint': {'key': 'shift'},
                                'crouch': {'key': 'c'}, 'look': {'units_per_degree': 10.0}}}
            def control(self, name):
                return self.raw['controls'].get(name)
            def budget_ms(self, _):
                return 60_000

        card = _Card()
        clk = FakeClock()
        bel = SimpleNamespace(state='gameplay', state_class='gameplay', confidence=0.99, since_ns=clk(), version=1)
        obs = Observation(clk(), 1, 'gameplay', 0.99, {'marker_edge': 'none'})

        class _Act:
            def __init__(self):
                self.sent = []
            def send(self, intent):
                self.sent.append(intent)
                return True

        mon = SubgoalMonitor(card, lambda s, k, d: None, advisor=None)
        svcs = {'card': card, 'subgoal_monitor': mon}

        # 1) Clear frame resets sustain timer even past plan_age >= 1400 ms
        mon._activate_plan(
            goal_kind='parkour_climb', target_world_yaw=0.0, commit_s=8,
            climb_taps=2, crouch=False, source='vlm', reason='garage ledge',
            now_ns=clk(), snap={}, stable_m=12, marker_y=0.35, overhead_mode=True,
        )
        grid_sev = np.full((9, 16), 0.25, dtype=np.float32)
        grid_sev[:2, :] = 1.60
        grid_clr = np.full((9, 16), 0.25, dtype=np.float32)
        ex = ExecuteSubgoal()
        act = _Act()
        ex.start(TickContext(Blackboard(), {'belief': bel, 'obs': obs}, clk(), act, lambda s, k, d: None, svcs))
        for _ in range(3):
            clk.advance(400)
            snap = {'belief': bel, 'obs': obs, 'view': {'grid': grid_sev.tolist(), 't_ns': clk()}, 'blocked': False}
            ex.tick(TickContext(Blackboard(), snap, clk(), act, lambda s, k, d: None, svcs))
        self.assertFalse(ex._backstep_abort_after)
        clk.advance(300)  # plan_age = 1500 ms, but ceiling clears -> resets sustain
        snap_clr = {'belief': bel, 'obs': obs, 'view': {'grid': grid_clr.tolist(), 't_ns': clk()}, 'blocked': False}
        ex.tick(TickContext(Blackboard(), snap_clr, clk(), act, lambda s, k, d: None, svcs))
        self.assertEqual(ex._severe_lh_ms, 0.0)
        clk.advance(400)  # only 400 ms sustained (< 700 ms) -> still no abort
        snap_s2 = {'belief': bel, 'obs': obs, 'view': {'grid': grid_sev.tolist(), 't_ns': clk()}, 'blocked': False}
        ex.tick(TickContext(Blackboard(), snap_s2, clk(), act, lambda s, k, d: None, svcs))
        self.assertFalse(ex._backstep_abort_after)
        clk.advance(350)  # 750 ms sustained (>= 700 ms) + plan_age = 2250 ms -> abort arms
        snap_s3 = {'belief': bel, 'obs': obs, 'view': {'grid': grid_sev.tolist(), 't_ns': clk()}, 'blocked': False}
        ex.tick(TickContext(Blackboard(), snap_s3, clk(), act, lambda s, k, d: None, svcs))
        self.assertTrue(ex._backstep_abort_after)

        # 2) Extreme ceiling (>= 2.20) + pre_blocked aborts immediately even at plan_age = 0
        mon.memory.clear()
        mon._activate_plan(
            goal_kind='parkour_climb', target_world_yaw=0.0, commit_s=8,
            climb_taps=2, crouch=False, source='vlm', reason='rack trap',
            now_ns=clk(), snap={}, stable_m=12, marker_y=0.35, overhead_mode=True,
        )
        grid_ext = np.full((9, 16), 0.25, dtype=np.float32)
        grid_ext[:2, :] = 2.50
        ex2 = ExecuteSubgoal()
        ctx_ext = TickContext(
            Blackboard(),
            {'belief': bel, 'obs': obs, 'view': {'grid': grid_ext.tolist(), 't_ns': clk()}, 'blocked': True},
            clk(), _Act(), lambda s, k, d: None, svcs,
        )
        ex2.start(ctx_ext)
        ex2.tick(ctx_ext)
        self.assertTrue(ex2._backstep_abort_after)

    def test_v539_track1_latency_pipeline(self) -> None:
        """v5.39 (E1a-E1d): stamped capture timestamp, combat gate on VisionBus & FastPerception, marker reuse, lazy advisor image, keep-alive client."""
        import http.server
        import json as _json
        import threading
        import numpy as np
        import torch
        from agent.contracts import Blackboard, Observation
        from agent.harness.capture import CaptureThread, _bgra_to_rgb
        from agent.perception.affordance_head import SpatialAffordanceHead, make_affordance_module
        from agent.perception.fast import FastPerception, frame_combat_active
        from agent.perception.marker_dist import DistParams, MarkerDistReader
        from agent.perception.quest_marker import MarkerParams
        from agent.perception.vision_bus import VisionBus
        from agent.perception.visual_enemy_aim import SpatialEnemyAimHead, _make_spatial_aim_module
        from agent.slm.advisor import Advisor
        from agent.slm.client import LmStudioClient
        from agent.tests.test_v4_subgoal import FakeClock

        # E1a: _bgra_to_rgb converts BGRA -> RGB and CaptureThread honors monotonic grab_stamped t_ns
        bgra = np.zeros((4, 4, 4), dtype=np.uint8)
        bgra[:, :, 0] = 10   # B
        bgra[:, :, 1] = 20   # G
        bgra[:, :, 2] = 30   # R
        rgb = _bgra_to_rgb(bgra)
        self.assertEqual(rgb.shape, (4, 4, 3))
        self.assertEqual(tuple(int(x) for x in rgb[0, 0]), (30, 20, 10))

        now_box = [1_000_000_000]
        stamps = [980_000_000, 975_000_000]  # second slightly older -> clamped monotonic
        class _StampedBackend:
            name = 'fake_wgc'
            def __init__(self):
                self.i = 0
            def grab_stamped(self):
                t = stamps[self.i]
                self.i += 1
                return rgb.copy(), t
            def grab(self):
                return self.grab_stamped()[0]
        cap = CaptureThread(_StampedBackend(), clock=lambda: now_box[0], fps=30)
        f1 = cap.step()
        self.assertEqual(f1.t_ns, 980_000_000)
        now_box[0] = 1_033_000_000
        f2 = cap.step()
        self.assertEqual(f2.t_ns, 980_000_000)
        self.assertEqual(cap.wait_next(f1.frame_id, 0.05).frame_id, f2.frame_id)

        class _StaticFrameSource:
            def __init__(self, img):
                self.fid = 1
                self.img = img
            def latest(self):
                from agent.contracts import Frame
                return Frame(self.fid, self.fid * 1_000_000, self.img)

        # E1b: FastPerception frame_combat_active reflects combat signal cleanly
        seen_flags: list[bool] = []
        combat_flag = [False]
        class _Cls:
            def predict(self, img, sig):
                return 'gameplay', 0.99
        fp_src = _StaticFrameSource(_img(40))
        fp = FastPerception(
            fp_src, _Cls(), lambda obs: None, clock=FakeClock(),
            extra_signals=[
                lambda im: {'combat': combat_flag[0]},
                lambda im: {'probe': seen_flags.append(frame_combat_active()) is None},
            ],
        )
        fp.step()
        fp_src.fid = 2
        fp.step()
        combat_flag[0] = True
        fp_src.fid = 3
        fp.step()
        self.assertEqual(seen_flags, [False, False, True])

        # E1b: VisionBus tensor-only path + combat gating on SpatialEnemyAimHead
        clk = FakeClock()
        vsrc = _StaticFrameSource(_img(40))
        vbb = Blackboard({
            'obs': Observation(clk(), 1, 'gameplay', 0.99, {'combat': False}),
            'view': {'t_ns': clk(), 'grid': [[0.4] * 16 for _ in range(9)], 'hfov_deg': 80.0},
        })
        pt = torch.zeros((1, 16, 16, 384), dtype=torch.float16)
        vbus = VisionBus(
            vsrc, vbb, clock=clk, adapter_tag='t_only', hfov_deg=80.0,
            encoder_fn=lambda crop: {'cls': np.ones((1, 384), dtype=np.float32), 'patches_t': pt},
        )
        vbus._aff_head = SpatialAffordanceHead(net=make_affordance_module(), device='cpu')
        vbus._aim_head = SpatialEnemyAimHead(net=_make_spatial_aim_module(), device='cpu', hfov_deg=80.0)
        self.assertTrue(vbus.step_once())
        self.assertIsNotNone(vbb.get('affordance'))
        self.assertIsNone(vbb.get('visual_aim'))  # skipped while combat=False
        vsrc.fid = 2
        vbb.set('obs', Observation(clk(), 2, 'gameplay', 0.99, {'combat': True}))
        self.assertTrue(vbus.step_once())
        self.assertIn('prob', vbb.get('visual_aim'))

        # E1c: MarkerDistReader reuses matching frame_id marker coordinates from bb['obs']
        msrc = _StaticFrameSource(_img(40))
        mbb = Blackboard({'obs': Observation(clk(), 1, 'gameplay', 0.99, {'marker_seen': False})})
        mp = MarkerParams(hsv_lo=(20, 100, 100), hsv_hi=(35, 255, 255), size_px=(6, 40), hfov_deg=80.0)
        dp = DistParams(box_px=(-20, 10, 20, 30), ref_width=1280, chars='0123456789M')
        class _DummyOcr:
            def read(self, im):
                raise AssertionError('OCR must not be called when cached marker_seen is False')
        reader = MarkerDistReader(msrc, mp, dp, _DummyOcr(), mbb, clock=clk)
        from unittest import mock as _mock
        with _mock.patch('agent.perception.marker_dist.detect_marker', side_effect=AssertionError('should reuse obs')):
            res_m = reader.step()
            self.assertIsNotNone(res_m)
            self.assertFalse(res_m['valid'])
            self.assertEqual(res_m['reads'], 0)

        # E1d: Advisor evaluates callable image on worker thread
        caller_tid = threading.get_ident()
        seen_tid = [None]
        class _EchoClient:
            def ask(self, sys_p, txt, schema, image=None, max_tokens=256):
                return {'ok': image is not None}
        adv = Advisor(_EchoClient(), deadline_ms=2000)
        try:
            def _lazy_img():
                seen_tid[0] = threading.get_ident()
                return _img(16)
            adv.request('k', 's', 't', {}, 1, image=_lazy_img)
            deadline = threading.Event()
            res = None
            for _ in range(50):
                res = adv.poll()
                if res is not None:
                    break
                deadline.wait(0.02)
            self.assertIsNotNone(res)
            self.assertTrue(res.ok)
            self.assertNotEqual(seen_tid[0], caller_tid)
        finally:
            adv.stop()

        # E1d: LmStudioClient reuses persistent HTTP/1.1 keep-alive connection on loopback
        conn_ids: list[int] = []
        class _Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'
            def do_POST(self):
                n = int(self.headers.get('Content-Length', '0'))
                _ = self.rfile.read(n)
                conn_ids.append(self.connection.fileno())
                body = _json.dumps({'choices': [{'message': {'content': '{"ok": true}'}}]}).encode('utf-8')
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(body)))
                self.send_header('Connection', 'keep-alive')
                self.end_headers()
                self.wfile.write(body)
            def log_message(self, *args):
                pass
        srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), _Handler)
        st = threading.Thread(target=srv.serve_forever, daemon=True)
        st.start()
        cli = LmStudioClient(base_url=f'http://127.0.0.1:{srv.server_address[1]}', timeout_s=2.0)
        try:
            self.assertEqual(cli.ask('s', 't', {}), {'ok': True})
            self.assertEqual(cli.ask('s', 't', {}), {'ok': True})
            self.assertEqual(len(conn_ids), 2)
            self.assertEqual(conn_ids[0], conn_ids[1])
        finally:
            cli.close()
            srv.shutdown()
            srv.server_close()

    def test_v540_track2_spatial_memory_and_pano3(self) -> None:
        """v5.40 (E2a/E2b/E2c-1): yaw-pooled panoramic place graph, 3-view stitched mapping, ceiling ring, topo cls_vec fallback."""
        from types import SimpleNamespace
        import numpy as np
        from agent.contracts import Observation
        from agent.runtime.subgoal_leaves import SubgoalMonitor
        from agent.runtime.topo_leaves import _extract_embedding
        from agent.tests.test_v4_subgoal import FakeAdvisor, FakeClock
        from agent.world.subgoal_memory import (
            EgoCeilingRing,
            PanoramicPlaceMemory,
            PanoramaViewBuffer,
            map_three_view_target_yaw,
            stitch_three_view,
        )

        # 1) PanoramicPlaceMemory: zero split during in-place 360 scan, distinct node after 3 confirmed moving obs,
        #    re-entry after cooldown bumps visits and retains per-node failed exit across blacklist resets.
        pm = PanoramicPlaceMemory(confirm_steps=3, min_step_ms=300.0, revisit_cooldown_ms=5_000.0)
        rng = np.random.RandomState(7)
        vecs_a = [rng.randn(16).astype(np.float32) for _ in range(8)]
        vec_b = np.zeros(16, dtype=np.float32)
        vec_b[0] = 1.0
        for v in vecs_a:
            v[0] = 0.0  # orthogonal to room B
        t = 0
        for i in range(8):
            nid, re = pm.observe(vecs_a[i], i * 45.0, t, in_place=(i > 0))
            self.assertEqual(nid, 0)
            self.assertFalse(re)
            t += 400_000_000
        self.assertEqual(pm.node_count, 1)
        pm.record_failed_exit(90.0, 'blocked', t)
        self.assertEqual(pm.failed_sector_yaws_here(t), [90.0])

        # Move to room B (needs 3 confirmed moving observations)
        for step_i in range(2):
            nid, _ = pm.observe(vec_b, 180.0, t, in_place=False)
            self.assertEqual(nid, 0)
            t += 400_000_000
        nid, re = pm.observe(vec_b, 180.0, t, in_place=False)
        self.assertEqual(nid, 1)
        self.assertFalse(re)
        self.assertEqual(pm.failed_sector_yaws_here(t), [])

        # Return to room A after cooldown -> visits=2 and failed sector 90.0 preserved
        t += 6_000_000_000
        for _ in range(3):
            nid, re = pm.observe(vecs_a[2], 90.0, t, in_place=False)
            t += 400_000_000
        self.assertEqual(nid, 0)
        self.assertTrue(re)
        self.assertEqual(pm.current_visits(), 2)
        self.assertEqual(pm.failed_sector_yaws_here(t), [90.0])
        summ = pm.context_summary(90.0, t)
        self.assertEqual(summ['place_id'], 0)
        self.assertEqual(summ['visits'], 2)
        self.assertEqual(summ['failed_here'][0]['deg'], 0)

        # 2) PanoramaViewBuffer + stitch_three_view + exact projective yaw wraparound
        pb = PanoramaViewBuffer(panel_size=(80, 45), max_age_ms=10_000.0, min_record_ms=100.0)
        f_l = np.full((90, 160, 3), 50, dtype=np.uint8)
        f_c = np.full((90, 160, 3), 120, dtype=np.uint8)
        f_r = np.full((90, 160, 3), 200, dtype=np.uint8)
        pb.record(f_l, 300.0, 1_000_000_000, node_id=0)
        self.assertIsNone(pb.select_side_views(0.0, 1_500_000_000, node_id=0))
        pb.record(f_r, 60.0, 1_200_000_000, node_id=0)
        sides = pb.select_side_views(0.0, 1_500_000_000, node_id=0)
        self.assertIsNotNone(sides)
        lt, lrel, lyaw, rt, rrel, ryaw = sides
        self.assertAlmostEqual(lrel, -60.0, places=3)
        self.assertAlmostEqual(rrel, 60.0, places=3)
        strip = stitch_three_view(lt, f_c, rt, ('L', 'C', 'R'), panel_size=(320, 180), banner_h=24)
        self.assertEqual(strip.shape, (204, 960, 3))
        self.assertAlmostEqual(map_three_view_target_yaw(1.0 / 6.0, (lyaw, 0.0, ryaw), 80.0), 300.0, places=3)
        self.assertAlmostEqual(map_three_view_target_yaw(0.5, (lyaw, 0.0, ryaw), 80.0), 0.0, places=3)
        self.assertAlmostEqual(map_three_view_target_yaw(5.0 / 6.0, (lyaw, 0.0, ryaw), 80.0), 60.0, places=3)

        # 3) EgoCeilingRing retains decayed peak and expires after max_age_ms
        cr = EgoCeilingRing(max_age_ms=4_000.0, decay_tau_s=3.5)
        cr.record(10.0, 2.0, 1_000_000_000)
        cr.record(10.0, 0.4, 1_500_000_000)
        self.assertGreater(cr.remembered(10.0, 2_000_000_000), 1.4)
        self.assertEqual(cr.remembered(10.0, 6_000_000_000), 0.0)

        # 4) topo_leaves._extract_embedding falls back to snap['vision'].cls_vec
        v_emb = np.arange(8, dtype=np.float32) + 1.0
        got_emb = _extract_embedding({'vision': SimpleNamespace(cls_vec=v_emb)})
        self.assertIsNotNone(got_emb)
        self.assertEqual(got_emb.shape, (8,))

        # 5) SubgoalMonitor sends 3-view composite + place_memory and maps LEFT panel target_x accurately
        class _Card:
            raw = {'controls': {'look': {'units_per_degree': 10.0}}}
            def control(self, name):
                return self.raw['controls'].get(name)
            def budget_ms(self, _):
                return 60_000
        adv = FakeAdvisor()
        clk = FakeClock()
        mon = SubgoalMonitor(_Card(), lambda s, k, d: None, advisor=adv, frame_source=SimpleNamespace(latest=lambda: f_c))
        mon.place_mem.observe(vecs_a[0], 0.0, clk())
        mon.place_mem.record_failed_exit(0.0, 'blocked', clk())
        mon.pano_buf.record(f_l, 300.0, clk(), node_id=0)
        mon.pano_buf.record(f_r, 60.0, clk(), node_id=0)
        mon._last_trapped = True
        bel = SimpleNamespace(state='gameplay', state_class='gameplay', confidence=0.99, version=1)
        obs = Observation(clk(), 1, 'gameplay', 0.99, {'marker_edge': 'none'})
        snap = {'belief': bel, 'obs': obs, 'frame': f_c}
        mon._maybe_request_vlm(
            snap=snap, now_ns=clk(), current_yaw=0.0, depth=None,
            stable_m=20, marker_y=0.4, overhead_mode=False, trap_reason='blocked',
        )
        self.assertEqual(mon.vlm_three_view_requests, 1)
        self.assertIn('place_memory', adv.requests[-1]['text'])
        self.assertIn('THREE-VIEW STRIP', adv.requests[-1]['system'])
        self.assertEqual(adv.requests[-1]['image'].shape, (204, 960, 3))
        adv.push_result({'goal_kind': 'walk_through_exit', 'target_x': 1.0 / 6.0, 'commit_s': 8,
                         'climb_taps': 0, 'crouch': False, 'reason': 'open left corridor'}, ticket=mon._pending_ticket)
        mon._poll_vlm(snap, clk(), 0.0, None, is_trapped=True)
        self.assertIsNotNone(mon.plan)
        self.assertAlmostEqual(mon.plan.target_world_yaw, 300.0, delta=0.5)

        # 6) Review fixes: LEFT-panel exit allowed even when objective_side=='behind'; EgoCeilingRing strict TTL;
        #    PanoramaViewBuffer isolates nid=None once node_id is non-None; Advisor/SlowPerception call close() on stop.
        mon._pending_ticket = 777
        mon._pending_req_yaw = 0.0
        mon._pending_req_hfov = 80.0
        mon._pending_req_dist_m = 15
        mon._pending_req_side = 'behind'
        mon._pending_req_pano_yaws = (300.0, 0.0, 60.0)
        adv.push_result({'goal_kind': 'walk_through_exit', 'target_x': 1.0 / 6.0, 'commit_s': 8,
                         'climb_taps': 0, 'crouch': False, 'reason': 'left hall'}, ticket=777)
        mon._poll_vlm(snap, clk(), 0.0, None, is_trapped=True)
        self.assertEqual(mon.plan.goal_kind, 'walk_through_exit')
        self.assertAlmostEqual(mon.plan.target_world_yaw, 300.0, delta=0.5)

        cr2 = EgoCeilingRing(max_age_ms=4_000.0, decay_tau_s=3.5)
        cr2.record(0.0, 3.0, 1_000_000_000)
        cr2.record(0.0, 0.2, 4_000_000_000)  # must NOT extend timestamp of prior 3.0 peak
        self.assertEqual(cr2.remembered(0.0, 5_100_000_000), 0.0)

        pb2 = PanoramaViewBuffer(panel_size=(80, 45), max_age_ms=10_000.0, min_record_ms=0.0)
        pb2.record(f_l, 300.0, 1_000_000_000, node_id=None)
        pb2.record(f_r, 60.0, 1_000_000_000, node_id=0)
        self.assertIsNone(pb2.select_side_views(0.0, 1_100_000_000, node_id=0))

        closed = []
        from agent.slm.advisor import Advisor
        adv_real = Advisor(SimpleNamespace(ask=lambda *a, **k: {}, close=lambda: closed.append('client')))
        adv_real.stop()
        self.assertEqual(closed, ['client'])

    def test_v544_block_blind_subgoal_vault(self) -> None:
        """v5.44: never fire unsolicited subgoal_vault on depth_fallback walks, low headroom (<0.72), trap_front, or climb <0.25."""
        from types import SimpleNamespace
        import numpy as np
        from agent.bt import TickContext
        from agent.contracts import Blackboard, Observation
        from agent.runtime.subgoal_leaves import ExecuteSubgoal, SubgoalMonitor
        from agent.tests.test_v4_subgoal import FakeClock

        class _Card:
            raw = {'controls': {'forward': {'key': 'w'}, 'back': {'key': 's'}, 'left': {'key': 'a'},
                                'right': {'key': 'd'}, 'jump': {'key': 'space'}, 'sprint': {'key': 'shift'},
                                'crouch': {'key': 'c'}, 'look': {'units_per_degree': 10.0}}}
            def control(self, name):
                return self.raw['controls'].get(name)
            def budget_ms(self, _):
                return 60_000

        class _Act:
            def __init__(self):
                self.sent = []
            def send(self, intent):
                self.sent.append(intent)
                return True

        def _make_grid(ceil_val: float):
            g = np.full((9, 16), 0.30, dtype=np.float32)
            g[:2, :] = ceil_val
            g[5, 6:10] = 0.72   # lower close
            g[2:4, 6:10] = 0.25  # upper open -> upper_climbable=True
            return g.tolist()

        clk = FakeClock()
        bel = SimpleNamespace(state='gameplay', state_class='gameplay', confidence=0.99, since_ns=clk(), version=1)
        obs = Observation(clk(), 1, 'gameplay', 0.99, {'marker_edge': 'none'})
        for label, src, ceil_v, climb_s, trap_f, want_vault in (
            ('depth_fallback_blocked', 'depth_fallback', 0.30, 0.60, False, False),
            ('low_ceil_blocked', 'vlm', 0.80, 0.60, False, False),
            ('low_climb_aff_blocked', 'vlm', 0.30, 0.04, False, False),
            ('trap_front_blocked', 'vlm', 0.30, 0.60, True, False),
            ('vlm_clear_allowed', 'vlm', 0.30, 0.50, False, True),
        ):
            with self.subTest(label):
                mon = SubgoalMonitor(_Card(), lambda s, k, d: None)
                mon._activate_plan(
                    goal_kind='walk_through_exit', target_world_yaw=0.0, commit_s=8,
                    climb_taps=0, crouch=False, source=src, reason='test',
                    now_ns=clk(), snap={}, stable_m=10, marker_y=0.45, overhead_mode=True,
                )
                aff = SimpleNamespace(
                    t_ns=clk(), confidence=0.5, best_climb_score=climb_s,
                    best_walk_score=0.7, best_walk_deg=0.0, trap_front=trap_f, hazard_front=False,
                )
                snap = {'belief': bel, 'obs': obs, 'view': {'grid': _make_grid(ceil_v), 't_ns': clk()}, 'affordance': aff}
                act = _Act()
                ex = ExecuteSubgoal()
                ctx = TickContext(Blackboard(), snap, clk(), act, lambda s, k, d: None, {'card': _Card(), 'subgoal_monitor': mon})
                ex.start(ctx)
                ex.tick(ctx)
                vaulted = any(i.tag == 'subgoal_vault' for i in act.sent)
                self.assertEqual(vaulted, want_vault)

    def test_v545_holstered_weapon_draw_recovery(self) -> None:
        """v5.45: in subgoal mode, holstered draw_weapon cycles 1/2/3/fire past DRAW_MAX=3, handles unconfirmed reticle_unknown, and skips input_rest."""
        from agent.contracts import Status
        from agent.runtime.mission_retreat import draw_weapon, weapon_draw_pending
        from agent.runtime.mission_weapon import weapon_switch_ready
        from agent.spikes.input_watchdog import Watch
        from agent.tests.test_mission_gate import HoldRig, gate_card

        card = gate_card(retreat=True)
        m_dict = dict(card.mission())
        m_dict['weapon'] = {'switch': {'keys': ['1', '2', '3'], 'wait_ms': 1500, 'tap_ms': 80}}
        card.mission = lambda: m_dict
        rig = HoldRig(card)
        rig.see(0, 'unknown', enemy_seen=False, weapon_drawn=False)
        rig.see(100, 'unknown', enemy_seen=False, weapon_drawn=False)
        rig.bb.set('combat_since_ns', int(rig.t_ms * 1_000_000))
        rig.sent.clear()

        def _ctx(input_rest: bool = False):
            rig.bb.set('input_rest', input_rest)
            ctx = rig.make_ctx()
            ctx.services['subgoal_monitor'] = object()
            return ctx

        # 1) Holstered past DRAW_MAX=3 continues cycling: mouse_left, '1', '2', '3', mouse_left, '1'
        emitted = []
        w = Watch()
        w.feed({'t_ns': 0, 'kind': 'belief_change', 'data': {'to': 'gameplay', 'class': 'gameplay'}})
        w.feed({'t_ns': 0, 'kind': 'combat_start', 'data': {}})
        viols = []
        for step_ms in (0, 2000, 2000, 2500, 2500, 2500):
            if step_ms > 0:
                rig.see(step_ms - 100, 'unknown', enemy_seen=False, weapon_drawn=False)
                rig.see(100, 'unknown', enemy_seen=False, weapon_drawn=False)
            rig.sent.clear()
            c = _ctx()
            self.assertTrue(weapon_draw_pending(c), f'expected pending at {rig.t_ms}ms')
            self.assertIs(draw_weapon(c), Status.SUCCESS)
            it = rig.sent[-1]
            emitted.append((it.key, it.tag))
            viols.extend(w.feed({'t_ns': int(rig.t_ms * 1_000_000), 'kind': 'intent',
                                 'data': {'kind': it.kind, 'key': it.key, 'ms': it.ms, 'tag': it.tag}}) or [])
        self.assertEqual(emitted, [
            ('mouse_left', 'draw'),
            ('1', 'weapon'),
            ('2', 'weapon'),
            ('3', 'weapon'),
            ('mouse_left', 'draw'),
            ('1', 'weapon'),
        ])
        draw_evs = [d for _, k, d in rig.events if k == 'weapon_draw']
        self.assertEqual(len(draw_evs), 6)
        self.assertTrue(all(set(d.keys()) == {'ms'} for d in draw_evs))

        # 2) Unconfirmed reticle_unknown (weapon_drawn=None, never seen drawn) triggers recovery after 3500 ms
        rig.see(3500, 'unknown', enemy_seen=False, weapon_drawn=None)
        rig.see(100, 'unknown', enemy_seen=False, weapon_drawn=None)
        rig.sent.clear()
        self.assertTrue(weapon_draw_pending(_ctx()))
        self.assertIs(draw_weapon(_ctx()), Status.SUCCESS)
        self.assertEqual((rig.sent[-1].key, rig.sent[-1].tag), ('2', 'weapon'))
        viols.extend(w.feed({'t_ns': int(rig.t_ms * 1_000_000), 'kind': 'intent',
                             'data': {'kind': 'tap', 'key': '2', 'ms': 80, 'tag': 'weapon'}}) or [])

        # 3) Skipped while input_rest=True (does not burn draw or switch tries during operator pause)
        rig.see(3500, 'unknown', enemy_seen=False, weapon_drawn=False)
        rig.see(100, 'unknown', enemy_seen=False, weapon_drawn=False)
        self.assertFalse(weapon_draw_pending(_ctx(input_rest=True)))
        rig.bb.set('ammo_empty', True)
        rig.see(100, 'red', enemy_seen=False, weapon_drawn=True, ammo_mag=0, ammo_reserve=0)
        self.assertFalse(weapon_switch_ready(_ctx(input_rest=True)))

        # 4) Once weapon_drawn=True is confirmed (2 frames), holstered & unconfirmed reticle_unknown stop firing redraws
        rig.see(100, 'red', enemy_seen=False, weapon_drawn=True, ammo_mag=0, ammo_reserve=0)
        self.assertFalse(weapon_draw_pending(_ctx(input_rest=False)))
        rig.see(3900, 'unknown', enemy_seen=False, weapon_drawn=None)
        rig.see(100, 'unknown', enemy_seen=False, weapon_drawn=None)
        self.assertFalse(weapon_draw_pending(_ctx(input_rest=False)))
        self.assertEqual(viols, [])

    def test_v546_standoff_chevron_push_and_skip_drawn_tap(self) -> None:
        """v5.46: skip redundant first draw fire_key tap when weapon HUD is already drawn, and push toward distant enemy_chevron during >=5s no-hit standoff."""
        from agent.contracts import Status
        from agent.runtime.mission_combat import _chevron_block, _chevron_hit_ok
        from agent.runtime.mission_relocate import CombatRelocate, relocate_ready
        from agent.runtime.mission_retreat import draw_weapon, weapon_draw_pending
        from agent.tests.test_mission_gate import HoldRig, gate_card

        card = gate_card(retreat=True)
        m_dict = dict(card.mission())
        m_dict['retreat'] = {
            **m_dict['retreat'],
            'hold_max_ms': 30000,
            'relocate': {'stall_ms': 1500, 'strafe_ms': 900, 'advance_ms': 1200},
        }
        card.mission = lambda: m_dict
        card.control = lambda name: {'forward': {'key': 'w'}, 'back': {'key': 's'}, 'left': {'key': 'a'},
                                     'right': {'key': 'd'}, 'look': {'units_per_degree': 10.0}}.get(name)
        rig = HoldRig(card)
        look_dx = [0]
        rig.see(0, 'cyan', enemy_seen=False, weapon_drawn=True, hp=200)
        rig.see(100, 'cyan', enemy_seen=False, weapon_drawn=True, hp=200)
        ep_ns = int(rig.t_ms * 1_000_000)
        rig.bb.set('combat_since_ns', ep_ns)
        rig.sent.clear()

        def _ctx():
            ctx = rig.make_ctx()
            ctx.actuator.look_dx_total = look_dx[0]
            ctx.services['subgoal_monitor'] = object()
            return ctx

        # 1) Already drawn at combat start -> no wasted mouse_left tap; later holstered still triggers draw immediately
        self.assertFalse(weapon_draw_pending(_ctx()))
        self.assertIs(draw_weapon(_ctx()), Status.FAILURE)
        self.assertEqual(rig.sent, [])
        rig.see(200, 'unknown', enemy_seen=False, weapon_drawn=False, hp=200)
        rig.see(100, 'unknown', enemy_seen=False, weapon_drawn=False, hp=200)
        self.assertTrue(weapon_draw_pending(_ctx()))
        self.assertIs(draw_weapon(_ctx()), Status.SUCCESS)
        self.assertEqual(rig.sent[-1].key, 'mouse_left')

        # 2) Long standoff (>=5s since combat_start, no fire/aim_good): CombatRelocate advances toward enemy_chevron instead of opposite marker
        rig.see(5200, 'cyan', enemy_seen=False, weapon_drawn=True, hp=200,
                enemy_chevron=True, enemy_chevron_yaw=-18.0, marker_seen=True, marker_bearing=160.0)
        rig.bb.set('combat_relocate', {'episode': ep_ns, 'n': 1, 'strafes': 1, 'running': False, 'last_end_ns': None})
        c = _ctx()
        self.assertTrue(relocate_ready(c))
        rel = CombatRelocate()
        rig.events.clear()
        rel.start(c)
        starts = [d for _, k, d in rig.events if k == 'relocate_start']
        self.assertEqual(len(starts), 1)
        self.assertEqual(starts[0]['kind'], 'advance')
        self.assertAlmostEqual(starts[0]['bearing'], -18.0, places=3)
        rel.halt(c)

        # 3) Memorized chevron world yaw persists after turning right by 50 deg (expected relative bearing -68 deg)
        look_dx[0] = 500  # +50 deg
        rig.see(400, 'cyan', enemy_seen=False, weapon_drawn=True, hp=200,
                enemy_chevron=False, marker_seen=True, marker_bearing=155.0)
        c2 = _ctx()
        rig.events.clear()
        rel.start(c2)
        starts2 = [d for _, k, d in rig.events if k == 'relocate_start']
        self.assertEqual(starts2[0]['kind'], 'advance')
        self.assertAlmostEqual(starts2[0]['bearing'], -68.0, places=3)
        rel.halt(c2)

        # 4) _chevron_hit_ok opens during >=5s standoff in subgoal mode, while confirmed cyan inside fine align remains blocked (U5)
        rig.bb.set('hit_ns', None)
        rig.bb.set('combat_fire_ns', None)
        rig.bb.set('combat_relocate', {'episode': ep_ns, 'n': 0, 'strafes': 0, 'running': False, 'last_end_ns': None})
        rig.see(100, 'cyan', enemy_seen=False, weapon_drawn=True, hp=200,
                enemy_chevron=True, enemy_chevron_yaw=0.2, enemy_chevron_pitch=0.1, enemy_chevron_x=0.5, enemy_chevron_y=0.5)
        rig.see(100, 'cyan', enemy_seen=False, weapon_drawn=True, hp=200,
                enemy_chevron=True, enemy_chevron_yaw=0.2, enemy_chevron_pitch=0.1, enemy_chevron_x=0.5, enemy_chevron_y=0.5)
        c3 = _ctx()
        self.assertTrue(_chevron_hit_ok(c3, None, False))
        self.assertEqual(_chevron_block(c3), 'at_cover')

    def test_v548_no_mid_firefight_redraw_after_recent_shot(self) -> None:
        """v5.48: recent combat_fire_ns/aim_good_ns marks ever_drawn and defers holstered/unknown redraws for 6s to prevent outdoor HUD flicker weapon swapping."""
        from agent.runtime.mission_retreat import weapon_draw_pending
        from agent.tests.test_mission_gate import HoldRig, gate_card

        card = gate_card(retreat=True)
        rig = HoldRig(card)
        rig.see(0, 'unknown', enemy_seen=False, weapon_drawn=False, hp=200)
        rig.see(100, 'unknown', enemy_seen=False, weapon_drawn=False, hp=200)
        ep_ns = int(rig.t_ms * 1_000_000)
        rig.bb.set('combat_since_ns', ep_ns)
        rig.bb.set('combat_retreat', {'episode': ep_ns, 'retreats': 0, 'drawn': True, 'draws': 1, 'draw_ns': ep_ns,
                                      'running': False, 'heals': 0, 'ever_drawn': False})
        rig.see(2500, 'unknown', enemy_seen=False, weapon_drawn=None, hp=173)
        rig.see(100, 'unknown', enemy_seen=False, weapon_drawn=None, hp=173)
        rig.bb.set('combat_fire_ns', int((rig.t_ms - 500) * 1_000_000))

        def _ctx():
            ctx = rig.make_ctx()
            ctx.services['subgoal_monitor'] = object()
            return ctx

        # Suppressed immediately after live fire even if HUD reads None or False, and marks ever_drawn=True
        self.assertFalse(weapon_draw_pending(_ctx()))
        self.assertTrue(rig.bb.get('combat_retreat')['ever_drawn'])
        # After >=6s with no shots: unconfirmed reticle_unknown stays suppressed (ever_drawn=True), confirmed holstered recovers
        rig.see(5600, 'unknown', enemy_seen=False, weapon_drawn=None, hp=173)
        rig.see(100, 'unknown', enemy_seen=False, weapon_drawn=None, hp=173)
        rig.bb.set('weapon_gate', None)
        self.assertFalse(weapon_draw_pending(_ctx()))
        rig.see(100, 'unknown', enemy_seen=False, weapon_drawn=False, hp=173)
        rig.see(100, 'unknown', enemy_seen=False, weapon_drawn=False, hp=173)
        self.assertTrue(weapon_draw_pending(_ctx()))
        # Confirmed holstered is still suppressed while within 6s of the latest shot
        rig.bb.set('combat_fire_ns', int((rig.t_ms - 1500) * 1_000_000))
        self.assertFalse(weapon_draw_pending(_ctx()))

    def test_v549_navigation_first_and_detour_loop(self) -> None:
        """v5.49: route_visible defers elevation_chevron_up, flat exit beats parkour_climb, headroom backstep persists, non-climb progress clears overhead, and detour loops escalate."""
        from agent.runtime.subgoal_leaves import (
            ROUTE_DETOUR_LOOP_COUNT,
            TURN_SEARCH_MAX_STREAK,
            DepthSectors,
            SubgoalMonitor,
        )

        clk = FakeClock()
        src = FakeFrameSource(clk, _img(50))
        adv = FakeAdvisor()
        mon = SubgoalMonitor(FakeCard(), advisor=adv, frame_source=src)
        bb = Blackboard()
        bel = SimpleNamespace(state_class='gameplay', version=1)
        now = clk()
        obs_route = Observation(now, 1, 'gameplay', 0.95, {
            'combat': False, 'route_visible': True, 'route_bearing': 5.0,
            'marker_seen': True, 'marker_edge': 'none', 'marker_x': 0.5, 'marker_y': 0.20,
        })

        # 1) Preemptive elevation_chevron_up yields to follow_route while route_visible=True
        mon._elev_up_until_ns = now + 20_000_000_000
        mon.update({'belief': bel, 'obs': obs_route, 'objective_dist': {'stable_m': 12, 'stable_t_ns': now}}, now, bb)
        self.assertFalse(mon._last_trapped)
        self.assertIsNone(mon.plan)

        # 2) _start_fallback_plan prefers affordance_open over affordance_climb and breaks turn_search streak
        aff = SimpleNamespace(
            t_ns=now, confidence=0.92, hazard_front=False, trap_front=False,
            best_walk_deg=18.0, best_walk_score=0.82,
            best_climb_deg=-10.0, best_climb_score=0.88,
        )
        d_closed = DepthSectors(0.3, 0.3, 0.3, 0.0, 0.3, True, True, 80.0, ceiling_close=0.4)
        mon._recent_blocked_streak = 1
        mon._start_fallback_plan(
            snap={'belief': bel, 'obs': obs_route, 'affordance': aff}, now_ns=now,
            current_yaw=0.0, depth=d_closed, stable_m=12, marker_y=0.2,
            overhead_mode=True, trap_reason='bump_loop',
        )
        self.assertEqual(mon.plan.goal_kind, 'walk_through_exit')
        self.assertIn('affordance_open', mon.plan.reason)

        mon._turn_search_streak = TURN_SEARCH_MAX_STREAK
        mon.plan = None
        d_open_right = DepthSectors(0.2, 0.2, 0.46, 32.0, 0.46, True, False, 80.0, ceiling_close=0.3)
        mon._start_fallback_plan(
            snap={'belief': bel, 'obs': obs_route}, now_ns=now,
            current_yaw=10.0, depth=d_open_right, stable_m=12, marker_y=0.2,
            overhead_mode=False, trap_reason='bump_loop',
        )
        self.assertEqual(mon.plan.goal_kind, 'walk_through_exit')
        self.assertIn('turn_search_streak_reposition', mon.plan.reason)

        # 3) VLM parkour_climb demoted to walk_through_exit when wide open flat exit exists (last-resort climb)
        mon.memory.clear()
        mon.ceil_ring.clear()
        mon.plan = None
        mon._recent_blocked_streak = 0
        mon._turn_search_streak = 0
        mon._pending_ticket = 201
        mon._pending_req_yaw = 40.0
        d_wide = DepthSectors(0.3, 0.4, 0.78, 35.0, 0.78, False, True, 80.0, ceiling_close=0.4)
        mon._pending_req_depth = d_wide
        adv.push_result({'goal_kind': 'parkour_climb', 'target_x': 0.5, 'commit_s': 8,
                         'climb_taps': 2, 'crouch': False, 'reason': 'climb rack'}, ticket=201)
        mon._poll_vlm({'belief': bel, 'obs': obs_route}, now, 40.0, d_wide, is_trapped=True)
        self.assertEqual(mon.plan.goal_kind, 'walk_through_exit')
        self.assertEqual(mon.plan.reason, 'prefer_flat_exit_over_climb')

        # 4) note_headroom_backstep rejects subsequent VLM parkour_climb on the same heading even with clear live ceiling
        mon.plan = None
        mon._turn_search_streak = 0
        mon.note_headroom_backstep(90.0, now, 0.96)
        mon._pending_ticket = 202
        mon._pending_req_yaw = 90.0
        d_tight = DepthSectors(0.3, 0.3, 0.3, 0.0, 0.3, False, True, 80.0, ceiling_close=0.45)
        mon._pending_req_depth = d_tight
        adv.push_result({'goal_kind': 'parkour_climb', 'target_x': 0.5, 'commit_s': 8,
                         'climb_taps': 2, 'crouch': False, 'reason': 'climb rack again'}, ticket=202)
        mon._poll_vlm({'belief': bel, 'obs': obs_route}, now + 500_000_000, 90.0, d_tight, is_trapped=True)
        self.assertNotEqual(mon.plan.goal_kind, 'parkour_climb')
        self.assertEqual(mon.plan.reason, 'low_headroom_no_climb')

        # 5) Non-climb dist_progressed clears overhead latch even under recent upward chevron
        t_prog = now + 5_000_000_000
        mon.elevation_up = True
        mon._elev_up_until_ns = t_prog + 20_000_000_000
        mon._last_chev_hit_ns = t_prog
        mon._last_overhead_mode = True
        mon._activate_plan(
            goal_kind='walk_through_exit', target_world_yaw=0.0, commit_s=10,
            climb_taps=0, crouch=False, source='vlm', reason='open corridor',
            now_ns=now + 1_000_000_000, snap={}, stable_m=20, marker_y=0.25, overhead_mode=True,
        )
        mon._check_active_plan({}, t_prog, 0.0, {'route_visible': True}, None, 10, 0.25)
        self.assertFalse(mon.elevation_up)
        self.assertFalse(mon._last_overhead_mode)

        # 6) Repeated route_detour_state steps inside window escalate to route_detour_loop and blacklist facing yaw
        mon.reset()
        base_ns = t_prog + 1_000_000_000
        for i in range(ROUTE_DETOUR_LOOP_COUNT):
            ti = base_ns + i * 2_000_000_000
            bb.set('route_detour_state', {'bout': 1, 'step': i, 't_ns': ti})
            obs_i = Observation(ti, 10 + i, 'gameplay', 0.95, {'combat': False, 'route_visible': True, 'route_bearing': 0.0})
            mon.update({'belief': bel, 'obs': obs_i}, ti, bb, look_total=0)
        self.assertTrue(mon._last_trapped)
        self.assertEqual(mon._last_trap_reason, 'route_detour_loop')
        self.assertTrue(mon.memory.is_blocked(0.0, base_ns + ROUTE_DETOUR_LOOP_COUNT * 2_000_000_000))

    def test_v550_route_restored_handback_and_low_ceiling_unstuck_jump_skip(self) -> None:
        """v5.50: sustained route_visible hands non-physical subgoal plans back to follow_route, and unstuck skips jump under low headroom."""
        from agent.contracts import Status
        from agent.runtime.leaves import control as tap_control
        from agent.runtime.subgoal_leaves import ROUTE_RETURN_STREAK, SubgoalMonitor

        clk = FakeClock()
        src = FakeFrameSource(clk, _img(50))
        mon = SubgoalMonitor(FakeCard(), advisor=FakeAdvisor(), frame_source=src)
        bb = Blackboard()
        bel = SimpleNamespace(state_class='gameplay', version=1)
        now = clk()
        mon._plan_root_trap = 'route_missing'
        mon.elevation_up = True
        mon._elev_up_until_ns = now + 20_000_000_000
        mon._last_overhead_mode = True
        mon._activate_plan(
            goal_kind='walk_through_exit', target_world_yaw=10.0, commit_s=14,
            climb_taps=0, crouch=False, source='vlm', reason='open exit ahead',
            now_ns=now, snap={}, stable_m=15, marker_y=0.25, overhead_mode=True,
        )
        for i in range(ROUTE_RETURN_STREAK):
            ti = now + (i + 1) * 400_000_000
            obs_i = Observation(ti, 100 + i, 'gameplay', 0.95, {'combat': False, 'route_visible': True, 'route_bearing': 0.0})
            mon.update({'belief': bel, 'obs': obs_i}, ti, bb)
            if i < ROUTE_RETURN_STREAK - 1:
                self.assertIsNotNone(mon.plan)
        self.assertIsNone(mon.plan)
        self.assertFalse(mon.elevation_up)
        self.assertFalse(mon._last_overhead_mode)

        # Low-headroom unstuck jump skip (subgoal mode only)
        sent = []
        act = SimpleNamespace(send=lambda it: sent.append(it) or True)
        grid = [[0.2] * 16 for _ in range(9)]
        grid[0] = [1.5] * 16
        grid[1] = [1.5] * 16
        view = {'t_ns': now, 'strips': [0.5] * 16, 'grid': grid}
        bb.set('stuck', True)
        jcard = SimpleNamespace(control=lambda n: {'key': 'space'} if n == 'jump' else None)
        ctx = TickContext(bb, {'view': view, 'stuck': True}, now, act, lambda *_: None,
                          {'card': jcard, 'subgoal_monitor': mon})
        self.assertIs(tap_control(ctx, 'jump'), Status.SUCCESS)
        self.assertEqual(sent, [])
        # Sanity: clear ceiling still dispatches space
        grid_clear = [[0.2] * 16 for _ in range(9)]
        ctx_clear = TickContext(bb, {'view': {'t_ns': now, 'strips': [0.5] * 16, 'grid': grid_clear}, 'stuck': True},
                                now, act, lambda *_: None, {'card': jcard, 'subgoal_monitor': mon})
        self.assertIs(tap_control(ctx_clear, 'jump'), Status.SUCCESS)
        self.assertEqual(len(sent), 1)

    def test_v551_minimap_corner_aim_corner_escape_and_rest_debounce(self) -> None:
        """v5.51: _aim stops at sharp 90-deg corner apex instead of cutting across walls, cramped reposition uses retreat_open_deg, operator_pause cools down 1.2s, and loop_heading yields to subgoal/stuck."""
        from agent.perception.minimap_route import _aim
        from agent.runtime.subgoal_leaves import DepthSectors, SubgoalMonitor

        # 1) Sharp L-shaped path: 12px up (-y), then 16px right (+x); old look_px=22 cut diagonally to (-12, +10)
        l_path = [(50 - i, 50) for i in range(13)] + [(38, 50 + j) for j in range(1, 17)]
        ay, ax = _aim(l_path, dstart=2.0, look_px=22)
        self.assertLessEqual(abs(ax - 50), 4)
        self.assertLessEqual(ay, 40)
        # Mask-aware RDP apex stops at exact corner even on slanted Z6_f24-like L-turn whose chord crosses void (>3 px)
        l_mask = np.zeros((80, 80), dtype=bool)
        slant_path = [(50 - i, 50 - i // 6) for i in range(13)] + [(38, 48 + j) for j in range(1, 15)]
        for py, px in slant_path:
            l_mask[py - 1:py + 2, px - 1:px + 2] = True
        self.assertEqual(_aim(slant_path, dstart=2.0, look_px=22, mask=l_mask), (38, 48))
        # Straight path still advances full look_px=22
        s_path = [(50 - i, 50) for i in range(30)]
        self.assertEqual(_aim(s_path, dstart=2.0, look_px=22), (28, 50))

        # 2) Cramped front-blocked narrow center slot redirects to retreat_open_deg instead of diving into wall corner
        clk = FakeClock()
        mon = SubgoalMonitor(FakeCard(), advisor=FakeAdvisor(), frame_source=FakeFrameSource(clk, _img(40)))
        now = clk()
        d_corner = DepthSectors(0.1, 0.2, 0.1, 5.0, 0.80, True, False, 80.0, ceiling_close=1.40)
        snap_ret = {'view': {'t_ns': now}, 'retreat_open': 0.85, 'retreat_open_deg': 160.0}
        ry = mon._open_reposition_yaw(20.0, d_corner, now, snap=snap_ret)
        self.assertAlmostEqual(ry, 180.0, delta=0.5)

        # 3) Under low-ceiling overhang during spin_loop, fallback escapes via top-level cover_cues retreat_open_deg
        bb = Blackboard()
        bel = SimpleNamespace(state_class='gameplay', version=1)
        obs_ov = Observation(now, 1, 'gameplay', 0.95, {'combat': False, 'marker_seen': True, 'marker_edge': 'right', 'route_visible': False})
        mon._start_fallback_plan(
            snap={'belief': bel, 'obs': obs_ov, 'view': {'t_ns': now}, 'retreat_open': 0.82, 'retreat_open_deg': 150.0},
            now_ns=now, current_yaw=10.0, depth=d_corner, stable_m=10, marker_y=0.25,
            overhead_mode=True, trap_reason='spin_loop',
        )
        self.assertAlmostEqual(mon.plan.target_world_yaw, 160.0, delta=25.0)

        # 4) Operator resume cooldown suppresses immediate throwaway subgoal re-creation for 1.2s
        bb.set('input_rest', True)
        res_pause = mon.update({'belief': bel, 'obs': obs_ov}, now + 100_000_000, bb)
        self.assertEqual(res_pause['trap_reason'], 'input_rest')
        bb.set('input_rest', False)
        res_cool = mon.update({'belief': bel, 'obs': obs_ov}, now + 150_000_000, bb)
        self.assertEqual(res_cool['trap_reason'], 'input_rest')
        self.assertIsNone(mon.plan)

    def test_v553_short_route_anchor_and_folded_overhead_escape(self) -> None:
        """v5.53: short curved minimap route trims lookahead using arrow anchor without collapsing side-offset straight stubs, and folded overhead route triggers non-climb escape until unfolded."""
        from agent.perception import vocab
        from agent.perception.minimap_route import _aim, make_signals
        from agent.runtime.subgoal_leaves import (
            FOLDED_OVERHEAD_HOLD_MS,
            ROUTE_RETURN_STREAK,
            SubgoalMonitor,
        )

        self.assertIn('route_reach_px', vocab.SIGNALS)
        blank = np.zeros((100, 100, 3), dtype=np.uint8)
        mspec = {
            'roi': [0.0, 0.0, 1.0, 1.0],
            'arrow': {'hsv_lo': [70, 130, 150], 'hsv_hi': [82, 255, 255], 'area_px': [10, 200]},
            'route': {'hsv_lo': [10, 100, 150], 'hsv_hi': [30, 255, 255], 'min_extent_px': 10, 'min_area_px': 15},
            'bottom_band': 0.0, 'look_px': 22, 'seed_slack_px': 10.0,
        }
        self.assertNotIn('route_reach_px', make_signals(mspec)(blank))
        self.assertEqual(make_signals(mspec, include_reach=True)(blank)['route_reach_px'], 0.0)
        # 1a) Short curved path bending sharply right from arrow anchor clamps near start/apex
        curved = [(76 - i, 70 + i // 2) for i in range(6)] + [(70, 73 + j) for j in range(1, 20)]
        ay, ax = _aim(curved, dstart=10.3, look_px=22, anchor=(85.8, 73.3), short_route=True)
        self.assertLessEqual(ax, 76)
        # 1b) Short straight side-offset stub keeps advancing along path (does not collapse onto path[0])
        straight_stub = [(78 + i, 64) for i in range(14)]
        sy, sx = _aim(straight_stub, dstart=9.0, look_px=22, anchor=(80.0, 73.0), short_route=True)
        self.assertEqual(sx, 64)
        self.assertGreaterEqual(sy, 84)

        # 2) Folded overhead route under low ceiling waits for hold debounce, escapes via retreat_open without climbing
        clk = FakeClock()
        src = FakeFrameSource(clk, _img(45))
        mon = SubgoalMonitor(FakeCard(), advisor=FakeAdvisor(), frame_source=src)
        bb = Blackboard()
        bel = SimpleNamespace(state_class='gameplay', version=1)
        t0 = clk()
        mon.elevation_up = True
        mon._elev_up_until_ns = t0 + 30_000_000_000
        grid_lh = [[0.2] * 16 for _ in range(9)]
        grid_lh[0] = [1.35] * 16
        grid_lh[1] = [1.35] * 16
        view_lh = {'t_ns': t0, 'strips': [0.5] * 16, 'grid': grid_lh}
        sig_folded = {'combat': False, 'route_visible': True, 'route_bearing': 40.0, 'route_reach_px': 24.0, 'marker_dist_m': 10}
        mon.update({'belief': bel, 'obs': Observation(t0, 1, 'gameplay', 0.95, sig_folded), 'view': view_lh, 'retreat_open': 0.85, 'retreat_open_deg': 155.0}, t0, bb)
        self.assertIsNone(mon.plan)
        t_trig = t0 + int((FOLDED_OVERHEAD_HOLD_MS + 100.0) * 1e6)
        view_t = dict(view_lh, t_ns=t_trig)
        mon.update({'belief': bel, 'obs': Observation(t_trig, 2, 'gameplay', 0.95, sig_folded), 'view': view_t, 'retreat_open': 0.85, 'retreat_open_deg': 155.0}, t_trig, bb)
        self.assertIsNotNone(mon.plan)
        self.assertEqual(mon._plan_root_trap, 'folded_overhead_route')
        self.assertNotEqual(mon.plan.goal_kind, 'parkour_climb')

        # 3) Plan stays active while route_reach_px remains folded, then hands back after ROUTE_RETURN_STREAK unfolded frames
        for i in range(ROUTE_RETURN_STREAK + 1):
            ti = t_trig + (i + 1) * 300_000_000
            mon.update({'belief': bel, 'obs': Observation(ti, 10 + i, 'gameplay', 0.95, sig_folded), 'view': dict(view_lh, t_ns=ti)}, ti, bb)
        self.assertIsNotNone(mon.plan)
        sig_open = {'combat': False, 'route_visible': True, 'route_bearing': 25.0, 'route_reach_px': 80.0, 'marker_dist_m': 90}
        view_open = {'t_ns': t_trig, 'strips': [0.8] * 16, 'grid': [[0.2] * 16 for _ in range(9)]}
        t_base = t_trig + (ROUTE_RETURN_STREAK + 2) * 300_000_000
        for i in range(ROUTE_RETURN_STREAK):
            ti = t_base + i * 300_000_000
            mon.update({'belief': bel, 'obs': Observation(ti, 30 + i, 'gameplay', 0.95, sig_open), 'view': dict(view_open, t_ns=ti)}, ti, bb)
        self.assertIsNone(mon.plan)

    def test_v554_minimap_max_radius_strips_thick_icon_blob(self) -> None:
        """v5.54: route.max_radius_px strips circular quest-icon blobs attached to thin GPS ribbon without dropping thin-only masks."""
        import cv2
        from agent.perception.minimap_route import RouteParams, detect_route

        img = np.zeros((120, 120, 3), dtype=np.uint8)
        # Cyan-green arrow (HSV ~76, 200, 220 -> RGB approx (48, 220, 120))
        cv2.circle(img, (60, 80), 4, (48, 220, 120), -1)
        # Thin yellow ribbon straight up from arrow (HSV ~22, 220, 230 -> RGB approx (230, 175, 31))
        cv2.line(img, (60, 72), (60, 42), (230, 175, 31), 3)
        # Thick round yellow quest-icon blob attached to the right near arrow (radius 6 px > 3.1)
        cv2.circle(img, (72, 74), 6, (230, 175, 31), -1)
        cv2.line(img, (60, 68), (68, 72), (230, 175, 31), 2)
        base = dict(
            arrow_lo=(70, 130, 150), arrow_hi=(82, 255, 255), arrow_area=(10, 200),
            route_lo=(10, 100, 150), route_hi=(30, 255, 255),
            route_min_extent=10, route_min_area=15, bottom_band=0.0, look_px=22, seed_slack_px=12.0,
        )
        obs_strip = detect_route(img, (0.0, 0.0, 1.0, 1.0), params=RouteParams(**base, route_max_radius_px=3.1))
        self.assertTrue(obs_strip.visible)
        self.assertLess(abs(obs_strip.angle_deg), 10.0)

    def test_v555_fast_perception_wakes_on_wait_next_after_obs(self) -> None:
        """v5.55: FastPerception._run invokes wait_next after emitting an observation without double-sleeping after timeout."""
        import threading
        from agent.perception.fast import FastPerception

        clk = FakeClock()
        src = FakeFrameSource(clk, _img(20))
        called = threading.Event()
        calls: list[Optional[int]] = []

        def wait_next(after_fid, timeout_s):
            calls.append(after_fid)
            clk.advance(0.040)
            called.set()
            fp._stop.set()
            return None

        src.wait_next = wait_next  # type: ignore[attr-defined]
        clf = SimpleNamespace(predict=lambda img, sig: ('gameplay', 0.9))
        fp = FastPerception(src, clf, lambda obs: None, clock=clk, hz=30.0)
        fp.start()
        self.assertTrue(called.wait(1.0))
        fp.stop(1.0)
        self.assertGreaterEqual(len(calls), 1)
        self.assertIsNotNone(calls[0])

    def test_v556_multi_enemy_flank_strafe_spacing_and_rear_hit_retreat(self) -> None:
        """v5.56: subgoal combat strafes away from lateral hits/radar flankers, widens close-range backpedal vs 2+ enemies, and deflects retreat away from rear gunfire."""
        from agent.runtime.mission_combat import EngageEnemy
        from agent.runtime.mission_retreat import _retreat_deg

        sent: list = []
        act = SimpleNamespace(send=lambda it: sent.append(it) or True, look_dx_total=0)
        bb = Blackboard()
        now = 10_000_000_000
        bb.set('belief', SimpleNamespace(state_class='gameplay'))
        ctrl = {'left': {'key': 'a'}, 'right': {'key': 'd'}, 'back': {'key': 's'}, 'forward': {'key': 'w'}}
        card = SimpleNamespace(
            control=lambda n: ctrl.get(n),
            hp_number=lambda: {'max_hp': 200},
            mission=lambda: {'combat': {}},
        )
        svcs = {'card': card, 'subgoal_monitor': object()}
        snap_base = {'view': {'t_ns': now}, 'belief': SimpleNamespace(state_class='gameplay', state='gameplay'),
                     'side_open_left': 0.65, 'side_open_right': 0.72, 'threat_dist_m': 8.0, 'threat_dist_band': 'mid'}
        eng = EngageEnemy()
        eng._cfg = {}
        # Right flank hit (+85 deg) with balanced side clearance -> strafe left ('a') even though right is slightly wider (+0.07)
        sig_flank = {'combat': True, 'enemy_seen': True, 'enemy_yaw': 2.0, 'hit_direction_deg': 85.0, 'hp': 150}
        ctx_flank = TickContext(bb, {**snap_base, 'obs': Observation(now, 1, 'gameplay', 0.95, sig_flank)}, now, act, lambda *_: None, svcs)
        eng._step_kite(ctx_flank, sig_flank)
        self.assertTrue(any(it.key == 'a' for it in sent))
        # Away side blocked (left=0.15, right=0.80) -> falls back to open side ('d')
        sent.clear()
        ctx_wall = TickContext(bb, {**snap_base, 'side_open_left': 0.15, 'side_open_right': 0.80, 'obs': Observation(now, 2, 'gameplay', 0.95, sig_flank)}, now, act, lambda *_: None, svcs)
        eng._step_kite(ctx_wall, sig_flank)
        self.assertTrue(any(it.key == 'd' for it in sent))
        # Multi-enemy (count=2) at 4.8 m (> 3.0 m 1v1 threshold, <= 5.5 m multi-enemy threshold) -> backpedal ('s')
        sent.clear()
        sig_multi = {'combat': True, 'enemy_seen': True, 'enemy_count': 2, 'enemy_yaw': 0.0, 'hp': 180}
        ctx_multi = TickContext(bb, {**snap_base, 'threat_dist_m': 4.8, 'obs': Observation(now, 3, 'gameplay', 0.95, sig_multi)}, now, act, lambda *_: None, svcs)
        eng._step_kite(ctx_multi, sig_multi)
        self.assertTrue(any(it.key == 's' for it in sent))
        # Rear retreat pointing into rear attacker (+145 deg) mirrors to -140 deg (keeping src='depth')
        sig_rear = {'combat': True, 'hit_direction_deg': 145.0}
        ctx_ret = TickContext(bb, {'view': {'t_ns': now}, 'retreat_open': 0.85, 'retreat_open_deg': 140.0, 'obs': Observation(now, 4, 'gameplay', 0.95, sig_rear)}, now, act, lambda *_: None, svcs)
        rdeg, rsrc = _retreat_deg(ctx_ret)
        self.assertEqual(rsrc, 'depth')
        self.assertAlmostEqual(rdeg, -140.0, delta=0.5)
        # Fixed 180 retreat with hit at +170 deflects to -125 deg while preserving contract src='fixed'
        sig_rear2 = {'combat': True, 'hit_direction_deg': 170.0}
        ctx_ret2 = TickContext(bb, {'view': {'t_ns': now}, 'obs': Observation(now, 5, 'gameplay', 0.95, sig_rear2)}, now, act, lambda *_: None, svcs)
        rdeg2, rsrc2 = _retreat_deg(ctx_ret2)
        self.assertEqual(rsrc2, 'fixed')
        self.assertAlmostEqual(rdeg2, -125.0, delta=0.5)

    def test_v557_reviewer_p1_p2_fixes(self) -> None:
        """v5.57: cover_cues yaw shift in _retreat_escape_yaw, folded_overhead_route chains across report_scanned, yaw-compensated hit arc invalidates on hit_turn, enemy_seen gate on radar flanker, rear-flank mirror angle guard."""
        from agent.runtime.mission_combat import EngageEnemy, recent_hit_arc_deg
        from agent.runtime.mission_retreat import _retreat_deg
        from agent.runtime.subgoal_leaves import SubgoalMonitor

        now = 20_000_000_000
        # 1) _retreat_escape_yaw uses top-level cover_cues with depth_yaw_deg drift compensation & rejects stale view
        clk = FakeClock()
        mon = SubgoalMonitor(FakeCard(), advisor=FakeAdvisor(), frame_source=FakeFrameSource(clk, _img(30)))
        snap_ok = {'view': {'t_ns': now}, 'retreat_open': 0.80, 'retreat_open_deg': 150.0, 'depth_yaw_deg': 10.0}
        # current_yaw=20 -> shift = 10-20 = -10 -> rel = 140 -> world = 160
        self.assertAlmostEqual(mon._retreat_escape_yaw(20.0, snap_ok, now), 160.0, delta=0.5)
        self.assertIsNone(mon._retreat_escape_yaw(20.0, {'view': {'t_ns': now, 'retreat_open': 0.9, 'retreat_open_deg': 150.0}}, now))

        # 2) folded_overhead_route chains fallback after report_scanned even when _last_trapped cleared mid-plan
        mon._plan_root_trap = 'folded_overhead_route'
        mon._last_trapped = False
        mon._last_trap_reason = ''
        mon._activate_plan(goal_kind='turn_search', target_world_yaw=180.0, commit_s=3, climb_taps=0, crouch=False,
                           source='depth_fallback', reason='scan', now_ns=now, snap=snap_ok, stable_m=10, marker_y=0.2, overhead_mode=True)
        mon.report_scanned(mon.plan.subgoal_id, now + 500_000_000, snap=snap_ok, current_yaw=180.0)
        self.assertIsNotNone(mon.plan)
        self.assertEqual(mon._plan_root_trap, 'folded_overhead_route')

        # 3) recent_hit_arc_deg persists across None frames with yaw rotation and invalidates on combat_hit_turn
        bb = Blackboard()
        act = SimpleNamespace(look_dx_total=0)
        card = SimpleNamespace(control=lambda n: {'units_per_degree': 10.0} if n == 'look' else None)
        svcs = {'card': card, 'subgoal_monitor': object()}
        c1 = TickContext(bb, {'obs': Observation(now, 1, 'gameplay', 0.95, {'hit_direction_deg': 90.0})}, now, act, lambda *_: None, svcs)
        self.assertAlmostEqual(recent_hit_arc_deg(c1), 90.0, delta=0.1)
        act.look_dx_total = 300  # turned +30 deg right -> attacker now at +60 deg
        c2 = TickContext(bb, {'obs': Observation(now + 400_000_000, 2, 'gameplay', 0.95, {'hit_direction_deg': None})}, now + 400_000_000, act, lambda *_: None, svcs)
        self.assertAlmostEqual(recent_hit_arc_deg(c2), 60.0, delta=0.1)
        bb.set('combat_hit_turn', {'t_ns': now + 500_000_000})
        self.assertIsNone(recent_hit_arc_deg(c2))

        # 4) Radar flanker ignored for single target when enemy_seen is False (default enemy_yaw=0.0)
        sig_unseen = {'enemy_seen': False, 'enemy_yaw': 0.0, 'threat_alert_bearing_deg': 90.0, 'threat_alert_dist': 20.0}
        self.assertIsNone(EngageEnemy._flank_threat_deg(c2, sig_unseen, multi_enemy=False))

        # 5) _retreat_deg avoids mirroring 155 -> -155 when rear_hit is -180 (only 25 deg apart)
        ctx_m = TickContext(Blackboard(), {'view': {'t_ns': now}, 'retreat_open': 0.85, 'retreat_open_deg': 155.0,
                                           'obs': Observation(now, 3, 'gameplay', 0.95, {'combat': True, 'hit_direction_deg': -180.0})},
                            now, SimpleNamespace(look_dx_total=0), lambda *_: None, svcs)
        md, ms = _retreat_deg(ctx_m)
        self.assertEqual(ms, 'depth')
        self.assertGreaterEqual(abs(((md - (-180.0) + 180.0) % 360.0) - 180.0), 45.0)

    def test_v558_combat_throttle_cyan_stall_and_hold_cap(self) -> None:
        """v5.58: _combat_throttle skips frames only inside combat hsv_frame_scope, recent cyan end trims relocate stall to 900ms, and subgoal combat_on caps idle hold to 22s without recent hits."""
        from agent.perception import fast, registry
        from agent.runtime.mission_relocate import CYAN_RECENT_END_STALL_MS, _effective_stall_ms
        from agent.runtime.mission_retreat import SUBGOAL_HOLD_MAX_MS, combat_on

        calls = 0
        def fake_det(img):
            nonlocal calls
            calls += 1
            return {'k': calls}

        th = registry._combat_throttle(fake_det, 3)
        img = np.zeros((16, 16, 3), dtype=np.uint8)
        # Outside scope -> unthrottled
        self.assertEqual((th(img)['k'], th(img)['k']), (1, 2))
        # Inside scope with combat=True -> stride 3 (computes on 1st, reuses on 2nd and 3rd, recomputes on 4th)
        with fast.hsv_frame_scope(img):
            fast._HSV_TLS.entry[2]['combat_active'] = True
            seq = [th(img)['k'] for _ in range(4)]
        self.assertEqual(seq, [3, 3, 3, 4])
        # Inside scope with combat=False -> full rate
        with fast.hsv_frame_scope(img):
            fast._HSV_TLS.entry[2]['combat_active'] = False
            self.assertEqual(th(img)['k'], 5)

        # Recent cyan engage end drops subgoal effective stall to CYAN_RECENT_END_STALL_MS
        now = 50_000_000_000
        bb = Blackboard()
        bb.set('combat_since_ns', now - 10_000_000_000)
        bb.set('combat_cyan_end_ns', now - 400_000_000)
        card = SimpleNamespace(
            mission=lambda: {'combat': {'align_deg': 5.0, 'fire_key': 'mouse_left', 'fire_ms': 50, 'cyan_grace_ms': 2500},
                             'retreat': {'hold_max_ms': 45000, 'max_retreats': 3, 'run_ms': 1000, 'settle_ms': 500}},
            enemy_marker=lambda: {'ranges': []},
            combat_hud=lambda: {'roi': [0, 0, 1, 1]},
        )
        svcs = {'card': card, 'subgoal_monitor': object()}
        sig = {'combat': True, 'enemy_chevron': True, 'reticle_state': 'cyan'}
        ctx = TickContext(bb, {'belief': SimpleNamespace(state_class='gameplay', state='gameplay'),
                               'obs': Observation(now, 1, 'gameplay', 0.95, sig)}, now, SimpleNamespace(), lambda *_: None, svcs)
        self.assertEqual(_effective_stall_ms(ctx, {'stall_ms': 3000}), CYAN_RECENT_END_STALL_MS)

        # Subgoal combat_on releases empty-alley hold at SUBGOAL_HOLD_MAX_MS unless hit within 10s
        bb.set('combat_seen_ns', now - int((SUBGOAL_HOLD_MAX_MS + 1000.0) * 1e6))
        self.assertFalse(combat_on(ctx))
        bb.set('hit_ns', now - 3_000_000_000)
        self.assertTrue(combat_on(ctx))


if __name__ == '__main__':
    unittest.main()
