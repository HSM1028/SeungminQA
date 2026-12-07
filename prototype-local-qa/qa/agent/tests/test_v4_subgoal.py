"""Unit and integration tests for arch-v4-subgoal (Hierarchical Visual Subgoal Commitment)."""
from __future__ import annotations

import math
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import numpy as np

from agent.bt import TickContext, default_registry, load_tree, validate_tree
from agent.contracts import Blackboard, Frame, Intent, Observation, Status
from agent.eval import c5_audit
from agent.runtime import trees
from agent.runtime.agent import Agent
from agent.runtime.mission_trees import mission_library
from agent.runtime.subgoal_leaves import (
    ExecuteSubgoal,
    SubgoalMonitor,
    detect_marker_up_chevron,
    enhance_low_light,
    register_subgoal_leaves,
    subgoal_active,
)
from agent.slm.advisor import AdviceResult
from agent.slm.subgoal_v4 import GOAL_KINDS, plan_visual_subgoal
from agent.tests.simgame import FakeClock, SimGame, sim_card
from agent.world.gamecard import GameCard
from agent.world.subgoal_memory import (
    FailedHeadingMemory,
    SubgoalConfig,
    TrapDetector,
    depth_open_sectors,
    descriptor_distance,
    fast_scene_descriptor,
)


def _img(seed: int = 0, bright: int = 80) -> np.ndarray:
    rng = np.random.default_rng(seed)
    arr = rng.integers(max(0, bright - 40), min(255, bright + 40), size=(72, 128, 3), dtype=np.uint8)
    return arr


def _make_grid(val: float = 0.85, open_cols: tuple[int, int] = (), open_val: float = 0.2) -> list[list[float]]:
    grid = [[val for _ in range(16)] for _ in range(9)]
    if open_cols:
        c0, c1 = open_cols
        for r in range(2, 7):
            for c in range(c0, c1):
                grid[r][c] = open_val
    return grid


class FakeAdvisor:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self._results: list[AdviceResult] = []
        self._busy = False
        self._next_ticket = 1

    def busy(self) -> bool:
        return self._busy

    def request(self, kind, system, text, schema, belief_version, image=None, validate=None) -> int:
        t = self._next_ticket
        self._next_ticket += 1
        self.requests.append({
            'ticket': t, 'kind': kind, 'system': system, 'text': text,
            'schema': schema, 'belief_version': belief_version, 'image': image, 'validate': validate,
        })
        self._busy = True
        return t

    def push_result(self, data: Optional[dict], *, ok: bool = True, ticket: Optional[int] = None,
                    ms: float = 1200.0, kind: str = 'subgoal_v4') -> None:
        self._busy = False
        t = ticket if ticket is not None else (self.requests[-1]['ticket'] if self.requests else 1)
        if ok and data is not None and self.requests:
            val = self.requests[-1]['validate']
            if val is not None and val(data) is not None:
                ok = False
        self._results.append(AdviceResult(t, kind, ok, data if ok else None, None if ok else 'bad', ms, 1))

    def poll(self) -> Optional[AdviceResult]:
        return self._results.popleft() if hasattr(self._results, 'popleft') else (
            self._results.pop(0) if self._results else None
        )

    def stop(self) -> None:
        pass


class FakeFrameSource:
    def __init__(self, clock: FakeClock, image: Optional[np.ndarray] = None) -> None:
        self.clock = clock
        self.image = image if image is not None else _img(1)
        self.fid = 0

    def latest(self) -> Frame:
        self.fid += 1
        return Frame(self.fid, self.clock(), self.image)


class FakeClassifier:
    def __init__(self, state: str = 'gameplay') -> None:
        self.state = state

    def predict(self, image, signals):
        return self.state, 0.95


class SubgoalV4RequestTest(unittest.TestCase):
    def test_valid_payloads_accepted(self) -> None:
        system, user, schema, validate = plan_visual_subgoal(
            objective='Reach upper platform',
            dist_m=12,
            overhead_goal=True,
            trap_reason='overhead_marker',
            avoid_relative_deg=[-90, 45],
            depth_sectors={'left_open': 0.8, 'center_open': 0.2, 'right_open': 0.3, 'front_blocked': True},
        )
        self.assertIn('untrusted game data', system)
        self.assertIn('"overhead_goal": true', user)
        self.assertEqual(schema['additionalProperties'], False)
        for kind in GOAL_KINDS:
            payload = {
                'goal_kind': kind,
                'target_x': 0.25,
                'commit_s': 12,
                'climb_taps': 1 if kind == 'parkour_climb' else 0,
                'crouch': kind == 'crouch_through',
                'reason': f'visible {kind} ahead',
            }
            self.assertIsNone(validate(payload), f'failed for {kind}')

    def test_invalid_payloads_rejected(self) -> None:
        _, _, _, validate = plan_visual_subgoal()
        base = {
            'goal_kind': 'walk_through_exit',
            'target_x': 0.5,
            'commit_s': 10,
            'climb_taps': 0,
            'crouch': False,
            'reason': 'open doorway',
        }
        bad_cases = [
            {**base, 'goal_kind': 'teleport'},
            {**base, 'target_x': -0.05},
            {**base, 'target_x': 1.05},
            {**base, 'target_x': float('nan')},
            {**base, 'target_x': True},
            {**base, 'commit_s': 3},
            {**base, 'commit_s': 25},
            {**base, 'commit_s': True},
            {**base, 'climb_taps': -1},
            {**base, 'climb_taps': 3},
            {**base, 'crouch': 'yes'},
            {**base, 'reason': '   '},
            {**base, 'extra': 1},
        ]
        for case in bad_cases:
            self.assertIsNotNone(validate(case), f'should reject {case}')


class SubgoalMemoryTest(unittest.TestCase):
    def test_depth_open_sectors_finds_left_doorway_and_upper_ledge(self) -> None:
        grid = _make_grid(val=0.88, open_cols=(1, 5), open_val=0.18)
        ds = depth_open_sectors({'t_ns': 1_000_000_000, 'grid': grid, 'hfov_deg': 80.0}, now_ns=1_100_000_000)
        self.assertIsNotNone(ds)
        assert ds is not None
        self.assertGreater(ds.left_open, ds.right_open + 0.3)
        self.assertLess(ds.best_rel_deg, -15.0)
        self.assertFalse(ds.upper_climbable)

        # Low crate/ledge in center: lower row close (0.85), upper rows far (0.20)
        ledge = [[0.85 for _ in range(16)] for _ in range(9)]
        for r in (2, 3):
            for c in range(5, 11):
                ledge[r][c] = 0.22
        ds2 = depth_open_sectors({'t_ns': 1_000_000_000, 'grid': ledge, 'hfov_deg': 80.0}, now_ns=1_100_000_000)
        self.assertIsNotNone(ds2)
        assert ds2 is not None
        self.assertTrue(ds2.upper_climbable)

        # Stale view returns None
        self.assertIsNone(depth_open_sectors({'t_ns': 0, 'grid': grid}, now_ns=5_000_000_000))

    def test_failed_heading_memory_avoids_blacklisted_and_never_deadlocks(self) -> None:
        mem = FailedHeadingMemory(sector_deg=45.0, ttl_ms=30_000.0)
        now = 1_000_000_000
        mem.mark_failed(0.0, now)
        self.assertTrue(mem.is_blocked(10.0, now))
        self.assertFalse(mem.is_blocked(90.0, now))

        # Blacklist all 8 sectors -> pick_next_heading must prune oldest half and still succeed
        for i in range(8):
            mem.mark_failed(i * 45.0, now + i * 1_000_000)
        yaw, kind, _ = mem.pick_next_heading(0.0, None, now + 10_000_000)
        self.assertTrue(0.0 <= yaw < 360.0)
        self.assertIn(kind, ('turn_search', 'walk_through_exit'))

        # TTL expiration
        self.assertFalse(mem.is_blocked(0.0, now + 35_000_000_000))

    def test_trap_detector_overhead_route_loop_and_progress_clear(self) -> None:
        td = TrapDetector(SubgoalConfig(overhead_trigger_ms=3_000.0, route_end_count=3))
        belief = SimpleNamespace(state_class='gameplay', version=1)

        # Normal street: distance drops -> never trapped
        for i in range(6):
            now = i * 1_000_000_000
            obs = Observation(now, i, 'gameplay', 0.9, {
                'route_visible': True, 'marker_seen': True, 'marker_edge': 'none', 'marker_y': 0.45,
            })
            snap = {'belief': belief, 'obs': obs, 'objective_dist': {'stable_m': 120 - i * 10, 'stable_t_ns': now}}
            st = td.update(snap, now)
            self.assertFalse(st.trapped)

        # Close overhead marker for 4s -> trapped with overhead_mode=True
        for i in range(6, 11):
            now = i * 1_000_000_000
            obs = Observation(now, i, 'gameplay', 0.9, {
                'route_visible': True, 'marker_seen': True, 'marker_edge': 'none', 'marker_y': 0.10,
            })
            snap = {'belief': belief, 'obs': obs, 'objective_dist': {'stable_m': 12, 'stable_t_ns': now}}
            st = td.update(snap, now)
        self.assertTrue(st.trapped)
        self.assertEqual(st.reason, 'overhead_marker')
        self.assertTrue(st.overhead_mode)

        # Combat pauses trap cleanly
        obs_c = Observation(12_000_000_000, 12, 'gameplay', 0.9, {'combat': True, 'route_visible': True})
        self.assertFalse(td.update({'belief': belief, 'obs': obs_c}, 12_000_000_000).trapped)

        # Distance progress clears trap
        td.reset()
        for n in range(1, 5):
            now = n * 1_000_000_000
            obs = Observation(now, n, 'gameplay', 0.9, {'route_visible': True})
            st = td.update({'belief': belief, 'obs': obs, 'route_end': {'n': n},
                            'objective_dist': {'stable_m': 20, 'stable_t_ns': now}}, now)
        self.assertTrue(st.trapped)
        self.assertEqual(st.reason, 'route_loop')
        now = 6_000_000_000
        obs = Observation(now, 6, 'gameplay', 0.9, {'route_visible': True})
        st = td.update({'belief': belief, 'obs': obs, 'route_end': {'n': 4},
                        'objective_dist': {'stable_m': 10, 'stable_t_ns': now}}, now)
        self.assertFalse(st.trapped)


class SubgoalRuntimeAndActionTest(unittest.TestCase):
    def _card(self) -> GameCard:
        raw = sim_card()
        raw['controls']['crouch'] = {'key': 'c'}
        raw['controls']['sprint'] = {'key': 'shift'}
        raw['controls']['look'] = {'units_per_degree': 10.0}
        return GameCard.from_dict(raw)

    def test_fallback_immediate_then_vlm_upgrade_and_blocked_blacklist(self) -> None:
        clock = FakeClock()
        card = self._card()
        src = FakeFrameSource(clock, _img(10))
        adv = FakeAdvisor()
        events: list[tuple[str, str, dict]] = []
        emit = lambda s, k, d: events.append((s, k, dict(d)))
        mon = SubgoalMonitor(
            card, emit, advisor=adv, frame_source=src,
            config=SubgoalConfig(no_route_trigger_ms=1_000.0, blocked_abort_ms=1_000.0),
        )
        bb = Blackboard({})
        belief = SimpleNamespace(state_class='gameplay', version=1)
        grid = _make_grid(val=0.88, open_cols=(11, 15), open_val=0.15)  # right open

        # Trigger route_missing after 1.5s
        for _ in range(4):
            clock.advance(500)
            now = clock()
            obs = Observation(now, 1, 'gameplay', 0.9, {'route_visible': False})
            mon.update({'belief': belief, 'obs': obs, 'view': {'t_ns': now, 'grid': grid, 'hfov_deg': 80.0}},
                       now, bb, look_total=0)

        self.assertIsNotNone(mon.plan)
        assert mon.plan is not None
        self.assertEqual(mon.plan.source, 'depth_fallback')
        self.assertEqual(len(adv.requests), 1)
        fallback_id = mon.plan.subgoal_id

        # Async VLM returns a concrete left exit -> immediately upgrades depth_fallback!
        adv.push_result({
            'goal_kind': 'walk_through_exit',
            'target_x': 0.25,  # -20 deg from request_yaw=0 -> 340 deg
            'commit_s': 14,
            'climb_taps': 0,
            'crouch': False,
            'reason': 'open doorway on the left',
        })
        clock.advance(200)
        now = clock()
        obs = Observation(now, 2, 'gameplay', 0.9, {'route_visible': False})
        mon.update({'belief': belief, 'obs': obs, 'view': {'t_ns': now, 'grid': grid, 'hfov_deg': 80.0}},
                   now, bb, look_total=0)

        self.assertIsNotNone(mon.plan)
        assert mon.plan is not None
        self.assertNotEqual(mon.plan.subgoal_id, fallback_id)
        self.assertEqual(mon.plan.source, 'vlm')
        self.assertAlmostEqual(mon.plan.target_world_yaw, 340.0, delta=0.5)
        self.assertIn('subgoal_vlm_plan', [k for _, k, _ in events])

        # Report blocked -> blacklists ~340 deg sector and clears plan
        mon.report_blocked(mon.plan.subgoal_id, now)
        self.assertIsNone(mon.plan)
        self.assertTrue(mon.memory.is_blocked(340.0, now))

    def test_execute_subgoal_crouch_cleanup_and_parkour_jump(self) -> None:
        clock = FakeClock()
        card = self._card()
        game = SimGame(clock)
        mon = SubgoalMonitor(card, config=SubgoalConfig(blocked_abort_ms=2_000.0))
        bb = Blackboard({})
        belief = SimpleNamespace(state_class='gameplay', version=1)
        now = clock()
        mon._activate_plan(
            goal_kind='crouch_through',
            target_world_yaw=0.0,
            commit_s=10,
            climb_taps=0,
            crouch=True,
            source='vlm',
            reason='low shutter',
            now_ns=now,
            snap={},
            stable_m=15,
            marker_y=0.4,
            overhead_mode=False,
        )
        act = ExecuteSubgoal()
        obs = Observation(now, 1, 'gameplay', 0.9, {'route_visible': True})
        ctx = TickContext(bb, {'belief': belief, 'obs': obs, 'blocked': False}, now, game, lambda *a: None,
                          {'card': card, 'subgoal_monitor': mon})
        act.start(ctx)
        self.assertEqual(act.tick(ctx), Status.RUNNING)
        c_taps = [i for i in game.intents if i.kind == 'tap' and i.key == 'c']
        self.assertEqual(len(c_taps), 1)
        self.assertTrue(any(i.kind == 'hold' and i.key == 'w' for i in game.intents))

        # Halt must untoggle crouch and release forward!
        act.halt(ctx)
        c_taps_after = [i for i in game.intents if i.kind == 'tap' and i.key == 'c']
        self.assertEqual(len(c_taps_after), 2)
        self.assertTrue(any(i.kind == 'release' and i.key == 'w' for i in game.intents))

        # If already crouched via stance signal, do NOT toggle c (avoid standing up!)
        game2 = SimGame(clock)
        act2 = ExecuteSubgoal()
        obs_crouched = Observation(now, 2, 'gameplay', 0.9, {'route_visible': True, 'stance': 'crouch'})
        ctx2 = TickContext(bb, {'belief': belief, 'obs': obs_crouched, 'blocked': False}, now, game2,
                           lambda *a: None, {'card': card, 'subgoal_monitor': mon})
        act2.start(ctx2)
        self.assertEqual(act2.tick(ctx2), Status.RUNNING)
        self.assertEqual([i for i in game2.intents if i.key == 'c'], [])

    def test_agent_integration_bt_priority_and_c5_clean(self) -> None:
        clock = FakeClock()
        raw = sim_card()
        raw['controls']['sprint'] = {'key': 'shift'}
        raw['controls']['crouch'] = {'key': 'c'}
        raw['controls']['advance'] = {'key': 'f'}
        raw['controls']['look'] = {'units_per_degree': 10.0}
        raw.setdefault('screen', {})['text_rois'] = {'prompt': [0.4, 0.75, 0.8, 0.85]}
        raw['mission'] = {
            'prompt': {'roi': 'prompt', 'control': 'advance', 'allow': ['talk']},
            'upper_escape': {'top_y': 0.15, 'stall_ms': 60000, 'escape_ms': 90000, 'segment_ms': 30000},
            'marker': {'align_deg': 30, 'turn_gain': 0.8, 'forward_ms': 700},
        }
        raw['perception'] = {
            'quest_marker': {
                'hsv_lo': [15, 120, 170], 'hsv_hi': [35, 255, 255],
                'size_px': [10, 20], 'aspect': [0.75, 1.33], 'min_fill': 0.6, 'min_hole': 0.12,
                'hfov_deg': 80, 'edge_margin': 0.035, 'behind_y': 0.9,
            },
        }
        card = GameCard.from_dict(raw)

        # Verify mission_subgoal sits BEFORE mission_upper and mission_marker when subgoal=True
        mlib = mission_library(card, subgoal=True)
        branch_names = [c['name'] for c in mlib['task_mission']['children']]
        self.assertIn('mission_subgoal', branch_names)
        self.assertLess(branch_names.index('mission_subgoal'), branch_names.index('mission_upper'))
        self.assertLess(branch_names.index('mission_subgoal'), branch_names.index('mission_marker'))
        self.assertLess(branch_names.index('mission_prompt'), branch_names.index('mission_subgoal'))

        # Verify full Agent ticks cleanly with subgoal=True and emits real locomotion intents
        src = FakeFrameSource(clock, _img(5))
        game = SimGame(clock)
        adv = FakeAdvisor()
        events: list[tuple[str, str, dict]] = []
        agent = Agent(
            card, src, game,
            clock=clock,
            emit=lambda s, k, d: events.append((s, k, dict(d))),
            classifier=FakeClassifier('gameplay'),
            probe=False,
            inline_perception=True,
            world_model=False,
            subgoal=True,
            subgoal_advisor=adv,
            extra_signals=[lambda _img: {'route_visible': False}],
            task_subtrees={'mission': 'task_mission'},
            goal={'type': 'mission'},
        )
        self.assertIsNotNone(agent.subgoal)
        self.assertIsNone(agent.topo)

        # Run 35 ticks (3.5s) -> route_missing triggers SubgoalMonitor + ExecuteSubgoal emits locomotion!
        for _ in range(35):
            clock.advance(100)
            agent.tick()

        self.assertEqual(agent.tree.error_count, 0)
        self.assertEqual(agent.monitor_errors, 0)
        self.assertGreater(agent.report()['subgoal']['plans_started'], 0)
        self.assertTrue(any(k == 'subgoal_start' for _, k, _ in events))
        self.assertTrue(any(i.tag == 'subgoal' or i.kind == 'move' for i in game.intents))
        agent.shutdown()

    def test_v4_modules_are_c5_clean(self) -> None:
        qa_dir = Path(__file__).resolve().parents[2]
        v4_files = [
            qa_dir / 'agent' / 'slm' / 'subgoal_v4.py',
            qa_dir / 'agent' / 'world' / 'subgoal_memory.py',
            qa_dir / 'agent' / 'runtime' / 'subgoal_leaves.py',
        ]
        for f in v4_files:
            self.assertTrue(f.exists(), f'missing {f}')
        hits = c5_audit.check_core_leakage(v4_files)
        self.assertEqual(hits, [], f'C5 core leakage found: {hits}')

    def test_superseded_no_progress_blacklists_and_shifts_vlm(self) -> None:
        clock = FakeClock()
        card = self._card()
        static_img = _img(42)
        src = FakeFrameSource(clock, static_img)
        adv = FakeAdvisor()
        mon = SubgoalMonitor(card, advisor=adv, frame_source=src, config=SubgoalConfig(no_route_trigger_ms=500.0))
        bb = Blackboard({})
        belief = SimpleNamespace(state_class='gameplay', version=1)

        # Activate a VLM plan at yaw=60 deg (commit_s=6)
        now = clock()
        mon._activate_plan(
            goal_kind='walk_through_exit', target_world_yaw=60.0, commit_s=6,
            climb_taps=0, crouch=False, source='vlm', reason='closed door',
            now_ns=now, snap={}, stable_m=10, marker_y=0.1, overhead_mode=True,
        )
        # Advance 4.5s while aligned at yaw=60 (look_total=600 at 10 units/deg) with static scene -> near expiry triggers VLM pre-fetch
        for _ in range(9):
            clock.advance(500)
            now = clock()
            obs = Observation(now, 1, 'gameplay', 0.9, {'route_visible': False})
            mon.update({'belief': belief, 'obs': obs}, now, bb, look_total=600)

        self.assertEqual(len(adv.requests), 1)
        # VLM stubbornly picks the exact same closed door straight ahead (target_x=0.5 -> yaw=60)
        adv.push_result({
            'goal_kind': 'walk_through_exit', 'target_x': 0.5, 'commit_s': 10,
            'climb_taps': 0, 'crouch': False, 'reason': 'same closed door',
        })
        clock.advance(200)
        now = clock()
        obs = Observation(now, 2, 'gameplay', 0.9, {'route_visible': False})
        mon.update({'belief': belief, 'obs': obs}, now, bb, look_total=600)

        # Old heading 60 deg MUST be blacklisted and new plan shifted away!
        self.assertTrue(mon.memory.is_blocked(60.0, now))
        self.assertIsNotNone(mon.plan)
        assert mon.plan is not None
        self.assertEqual(mon.plan.source, 'vlm_shifted')
        self.assertGreater(abs(((mon.plan.target_world_yaw - 60.0 + 180.0) % 360.0) - 180.0), 30.0)

    def test_visual_stagnation_aborts_crouched_and_transitions_atomically(self) -> None:
        clock = FakeClock()
        card = self._card()
        game = SimGame(clock)
        mon = SubgoalMonitor(card, config=SubgoalConfig(stagnation_abort_ms=1_500.0, blocked_abort_ms=10_000.0))
        mon._last_trapped = True
        mon._last_trap_reason = 'overhead_marker'
        bb = Blackboard({})
        belief = SimpleNamespace(state_class='gameplay', version=1)
        now = clock()
        mon._activate_plan(
            goal_kind='walk_through_exit', target_world_yaw=0.0, commit_s=14,
            climb_taps=0, crouch=False, source='vlm', reason='glass door',
            now_ns=now, snap={}, stable_m=10, marker_y=0.1, overhead_mode=True,
        )
        first_id = mon.plan.subgoal_id
        act = ExecuteSubgoal()
        static_thumb = '0' * 128 + '1' * 128
        obs = Observation(now, 1, 'gameplay', 0.9, {'route_visible': True, 'route_thumb': static_thumb})
        ctx = TickContext(bb, {'belief': belief, 'obs': obs, 'blocked': False}, now, game, lambda *a: None,
                          {'card': card, 'subgoal_monitor': mon})
        act.start(ctx)

        # Tick for 4.5s (45 ticks x 100ms) with blocked=False, front_blocked=False, static route_thumb
        for i in range(45):
            clock.advance(100)
            now = clock()
            obs = Observation(now, i + 2, 'gameplay', 0.9, {'route_visible': True, 'route_thumb': static_thumb})
            ctx = TickContext(bb, {'belief': belief, 'obs': obs, 'blocked': False}, now, game, lambda *a: None,
                              {'card': card, 'subgoal_monitor': mon})
            st = act.tick(ctx)
            self.assertEqual(st, Status.RUNNING)  # atomic transition: never drops to follow_route!
            if mon.plan is not None and mon.plan.subgoal_id != first_id:
                break

        self.assertTrue(mon.memory.is_blocked(0.0, now))
        self.assertIsNotNone(mon.plan)
        assert mon.plan is not None
        self.assertNotEqual(mon.plan.subgoal_id, first_id)

    def test_input_rest_freezes_monitor_and_prevents_vlm_spam(self) -> None:
        clock = FakeClock()
        card = self._card()
        src = FakeFrameSource(clock, _img(7))
        adv = FakeAdvisor()
        mon = SubgoalMonitor(card, advisor=adv, frame_source=src, config=SubgoalConfig(no_route_trigger_ms=500.0))
        bb = Blackboard({'input_rest': True})
        belief = SimpleNamespace(state_class='gameplay', version=1)
        now = clock()
        mon._activate_plan(
            goal_kind='walk_through_exit', target_world_yaw=45.0, commit_s=12,
            climb_taps=0, crouch=False, source='vlm', reason='exit',
            now_ns=now, snap={}, stable_m=15, marker_y=0.3, overhead_mode=False,
        )
        clock.advance(200)
        now = clock()
        obs = Observation(now, 1, 'gameplay', 0.9, {'route_visible': False})
        mon.update({'belief': belief, 'obs': obs, 'input_rest': True}, now, bb, look_total=0)

        self.assertIsNone(mon.plan)
        self.assertFalse(mon.memory.is_blocked(45.0, now))  # must NOT blacklist on operator_pause!
        self.assertEqual(len(adv.requests), 0)

    def test_yaw_hysteresis_prevents_w_chattering_and_motion_stall_traps(self) -> None:
        clock = FakeClock()
        card = self._card()
        game = SimGame(clock)
        mon = SubgoalMonitor(card)
        bb = Blackboard({})
        belief = SimpleNamespace(state_class='gameplay', version=1)
        now = clock()
        mon._activate_plan(
            goal_kind='walk_through_exit', target_world_yaw=0.0, commit_s=14,
            climb_taps=0, crouch=False, source='vlm', reason='corridor',
            now_ns=now, snap={}, stable_m=20, marker_y=0.4, overhead_mode=False,
        )
        act = ExecuteSubgoal()
        obs = Observation(now, 1, 'gameplay', 0.9, {'route_visible': True})
        ctx = TickContext(bb, {'belief': belief, 'obs': obs, 'blocked': False}, now, game, lambda *a: None,
                          {'card': card, 'subgoal_monitor': mon})
        act.start(ctx)
        act.tick(ctx)
        self.assertTrue(act._holding_fwd)

        # Small yaw drift to 24 deg (> ALIGN_START_DEG 18 but < ALIGN_STOP_DEG 34) MUST keep holding w!
        game.look_dx_total = 240  # 24 deg at 10 units/deg
        clock.advance(100)
        ctx2 = TickContext(bb, {'belief': belief, 'obs': obs, 'blocked': False}, clock(), game, lambda *a: None,
                           {'card': card, 'subgoal_monitor': mon})
        act.tick(ctx2)
        self.assertTrue(act._holding_fwd)
        self.assertEqual([i for i in game.intents if i.kind == 'release' and i.key == 'w'], [])

        # TrapDetector: motion_stalled for 4.5s triggers reason='motion_stall'
        td = TrapDetector(SubgoalConfig(motion_stall_trigger_ms=4_000.0))
        for i in range(6):
            t = i * 1_000_000_000
            o = Observation(t, i, 'gameplay', 0.9, {'route_visible': True})
            st = td.update({'belief': belief, 'obs': o, 'view': {'motion_stalled': True}}, t)
        self.assertTrue(st.trapped)
        self.assertEqual(st.reason, 'motion_stall')

    def test_v4_suppresses_zero_death_always_crouch_stealth(self) -> None:
        clock = FakeClock()
        raw = sim_card()
        raw['controls']['sprint'] = {'key': 'shift'}
        raw['controls']['crouch'] = {'key': 'c'}
        raw['controls']['look'] = {'units_per_degree': 10.0}
        raw.setdefault('screen', {})['text_rois'] = {'quest': [0.8, 0.3, 0.99, 0.38]}
        raw.setdefault('perception', {})['combat'] = {
            'checks': [{'rect': [0.85, 0.23, 0.96, 0.27], 'ranges': [[[0, 120, 150], [8, 255, 255]]], 'gt': 0.3}],
            'on_frames': 3, 'off_frames': 10,
        }
        raw['mission'] = {
            'quest': {'roi': 'quest'},
            'stealth': {'key': 'c', 'deaths': 0, 'tap_ms': 150, 'settle_ms': 1000, 'block': ['sprint']},
        }
        card = GameCard.from_dict(raw)
        src = FakeFrameSource(clock, _img(9))
        game = SimGame(clock)
        agent = Agent(
            card, src, game,
            clock=clock,
            classifier=FakeClassifier('gameplay'),
            probe=False,
            inline_perception=True,
            world_model=False,
            subgoal=True,
        )
        for _ in range(15):
            clock.advance(100)
            agent.tick()
        self.assertIsNotNone(agent.stealth)
        assert agent.stealth is not None
        self.assertFalse(agent.stealth.stats()['active'])
        self.assertEqual([i for i in game.intents if i.key == 'c'], [])
        # Sprint must NOT be dropped when stealth is inactive
        self.assertTrue(agent.tick_actuator.send(Intent('hold', key='shift', ms=300, tag='test')))
        self.assertEqual(agent.tick_actuator.dropped, 0)
        agent.shutdown()

    def test_v43_spin_loop_stationary_chevron_gamma_and_climb_protect(self) -> None:
        belief = SimpleNamespace(state_class='gameplay', version=1)

        # 1. Spin-in-place trap triggers even with bumps=0 and route_end=0
        td = TrapDetector(SubgoalConfig(spin_trigger_ms=4_000.0))
        for i in range(6):
            t = i * 1_000_000_000
            o = Observation(t, i, 'gameplay', 0.9, {'route_visible': True, 'route_bearing': -125.0})
            st = td.update({'belief': belief, 'obs': o}, t)
        self.assertTrue(st.trapped)
        self.assertEqual(st.reason, 'spin_loop')

        # 2. Low-light gamma boost brightens dark image without touching original or bright image
        dark = np.full((72, 128, 3), 20, dtype=np.uint8)
        lifted = enhance_low_light(dark)
        self.assertIsNot(lifted, dark)
        self.assertEqual(int(dark[0, 0, 0]), 20)
        self.assertGreater(int(lifted[0, 0, 0]), 60)
        bright = np.full((72, 128, 3), 140, dtype=np.uint8)
        self.assertIs(enhance_low_light(bright), bright)

        # 3. Synthetic 3D up-chevron detection (positive vs empty)
        raw = sim_card()
        raw['perception'] = {
            'quest_marker': {
                'hsv_lo': [15, 120, 170], 'hsv_hi': [35, 255, 255],
                'size_px': [10, 20], 'aspect': [0.75, 1.33], 'min_fill': 0.6, 'min_hole': 0.12,
                'hfov_deg': 80, 'edge_margin': 0.035, 'behind_y': 0.9,
            },
        }
        qcard = GameCard.from_dict(raw)
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        sig = {'marker_seen': True, 'marker_edge': 'none', 'marker_x': 0.5, 'marker_y': 0.1}
        self.assertFalse(detect_marker_up_chevron(frame, qcard, sig))
        # Draw a small yellow ^ chevron at (cx=640, cy-13=59) in RGB (255, 220, 0)
        frame[57:60, 637:643] = (255, 220, 0)
        self.assertTrue(detect_marker_up_chevron(frame, qcard, sig))

        # 4. Active parkour_climb is protected from horizontal VLM overwrite during first 5.5s
        clock = FakeClock()
        card = self._card()
        src = FakeFrameSource(clock, _img(11))
        adv = FakeAdvisor()
        mon = SubgoalMonitor(card, advisor=adv, frame_source=src)
        bb = Blackboard({})
        now = clock()
        mon._activate_plan(
            goal_kind='parkour_climb', target_world_yaw=0.0, commit_s=12,
            climb_taps=2, crouch=False, source='depth_fallback', reason='upper_ledge',
            now_ns=now, snap={}, stable_m=10, marker_y=0.08, overhead_mode=True,
        )
        climb_id = mon.plan.subgoal_id
        clock.advance(500)
        obs = Observation(clock(), 1, 'gameplay', 0.9, {'route_visible': True})
        mon.update({'belief': belief, 'obs': obs}, clock(), bb, look_total=0)
        self.assertEqual(len(adv.requests), 1)
        adv.push_result({
            'goal_kind': 'walk_through_exit', 'target_x': 0.8, 'commit_s': 12,
            'climb_taps': 0, 'crouch': False, 'reason': 'right door',
        })
        clock.advance(500)
        mon.update({'belief': belief, 'obs': obs}, clock(), bb, look_total=0)
        self.assertIsNotNone(mon.plan)
        assert mon.plan is not None
        self.assertEqual(mon.plan.subgoal_id, climb_id)  # NOT overwritten!

        # 5. ExecuteSubgoal emits tight 2-tap mantle burst (~320ms apart) on parkour_climb
        game = SimGame(clock)
        act = ExecuteSubgoal()
        ctx0 = TickContext(bb, {'belief': belief, 'obs': obs, 'blocked': False}, clock(), game,
                           lambda *a: None, {'card': card, 'subgoal_monitor': mon})
        act.start(ctx0)
        jump_times = []
        for _ in range(10):
            clock.advance(100)
            prev_n = len(game.intents)
            ctx = TickContext(bb, {'belief': belief, 'obs': obs, 'blocked': False}, clock(), game,
                              lambda *a: None, {'card': card, 'subgoal_monitor': mon})
            act.tick(ctx)
            for it in game.intents[prev_n:]:
                if it.kind == 'tap' and it.key == 'space':
                    jump_times.append(clock() / 1e6)
        self.assertEqual(len(jump_times), 2)
        self.assertLessEqual(jump_times[1] - jump_times[0], 450.0)


if __name__ == '__main__':
    unittest.main()
