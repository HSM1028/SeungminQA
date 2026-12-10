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

    def test_v44_melee_weapon_switch_settle_and_gate(self) -> None:
        from agent.runtime.mission_gate import fire_block
        from agent.runtime.mission_weapon import MELEE_BB_KEY, weapon_switch_settling
        from agent.tests.test_mission_weapon import WeaponRig, taps

        # 1. Explicit melee weapon in combat cycles 1 -> 2 -> 3 and stops when ranged weapon appears
        rig = WeaponRig()
        rig.observe(0, weapon_class='melee', weapon_drawn=True, ammo_mag=None, ammo_reserve=None)
        self.assertTrue(rig.sw_ready())
        status, sent = rig.switch()
        self.assertIs(status, Status.FAILURE)
        self.assertEqual(taps(sent), [('tap', '1', 'weapon')])
        self.assertEqual(rig.kinds('weapon_switch'), [{'from': '3', 'to': '1', 'mag': None, 'reserve': None}])
        self.assertIsNone(rig.bb.get('combat_weapon'))
        self.assertEqual(rig.bb.get(MELEE_BB_KEY)['tries'], 1)
        self.assertTrue(weapon_switch_settling(rig.make_ctx()))

        # Still settling inside wait_ms (1500ms) -> do not tap again
        rig.observe(700, weapon_class='melee', weapon_drawn=True, ammo_mag=None, ammo_reserve=None)
        self.assertFalse(weapon_switch_settling(rig.make_ctx()))
        self.assertFalse(rig.sw_ready())

        # After wait_ms, still melee -> try slot 2
        rig.observe(800, weapon_class='melee', weapon_drawn=True, ammo_mag=None, ammo_reserve=None)
        self.assertTrue(rig.sw_ready())
        self.assertEqual(taps(rig.switch()[1]), [('tap', '2', 'weapon')])

        # Slot 2 equips ranged weapon with ammo -> stops switching immediately
        rig.observe(1500, weapon_class='pistol', weapon_drawn=True, ammo_mag=32, ammo_reserve=179)
        self.assertFalse(rig.sw_ready())

        # Confirmed ranged weapon class also stops switching even during transient ammo OCR drop
        rig.observe(100, weapon_class='pistol', weapon_drawn=True, ammo_mag=None, ammo_reserve=None)
        self.assertFalse(rig.sw_ready())

        # Later in the SAME combat, if slot 2 runs dry (0, 0), empty-ammo switch starts from '2' -> taps '3'
        rig.ammo(0, 0, weapon_class='pistol', weapon_drawn=True)
        self.assertTrue(rig.sw_ready())
        self.assertEqual(taps(rig.switch()[1]), [('tap', '3', 'weapon')])

        # 2. Never switches outside combat or when dead
        for kw in ({'combat': False}, {'hp': 0}):
            r2 = WeaponRig()
            r2.observe(0, weapon_class='melee', weapon_drawn=True, **kw)
            self.assertFalse(r2.sw_ready())

        # 3. Persistent melee across all 3 slots runs Cycle 2 after MELEE_RETRY_GAP_MS (4000ms), then stops
        r3 = WeaponRig()
        r3.observe(0, weapon_class='melee', weapon_drawn=True)
        pressed = []
        for dt in (0, 1500, 1500):
            if dt:
                r3.observe(dt, weapon_class='melee', weapon_drawn=True)
            pressed.extend(i.key for i in r3.switch()[1])
        self.assertEqual(pressed, ['1', '2', '3'])
        r3.observe(3999, weapon_class='melee', weapon_drawn=True)
        self.assertFalse(r3.sw_ready())
        r3.observe(1, weapon_class='melee', weapon_drawn=True)
        self.assertTrue(r3.sw_ready())
        for dt in (0, 1500, 1500):
            if dt:
                r3.observe(dt, weapon_class='melee', weapon_drawn=True)
            pressed.extend(i.key for i in r3.switch()[1])
        self.assertEqual(pressed, ['1', '2', '3', '1', '2', '3'])
        r3.observe(20_000, weapon_class='melee', weapon_drawn=True)
        self.assertFalse(r3.sw_ready())

        # 4. Untemplated melee fallback (weapon_class=None, weapon_drawn=True, no ammo HUD) waits 2500ms
        r4 = WeaponRig()
        r4.observe(0, weapon_drawn=True, ammo_mag=None, ammo_reserve=None)
        self.assertFalse(r4.sw_ready())
        r4.observe(2499, weapon_drawn=True, ammo_mag=None, ammo_reserve=None)
        self.assertFalse(r4.sw_ready())
        r4.observe(1, weapon_drawn=True, ammo_mag=None, ammo_reserve=None)
        self.assertTrue(r4.sw_ready())
        # Recent ammo confirmation blocks untemplated fallback (prevents false switch during reload flicker)
        r4.confirm(12, 40, t_ms=r4.t_ms - 1000)
        self.assertFalse(r4.sw_ready())

        # 5. safety_gate does not falsely block a confirmed drawn melee weapon as reticle_unknown
        r5 = WeaponRig()
        r5.card._mission['safety_gate'] = {'unknown_rest_ms': 3000}
        r5.observe(5000, weapon_class='melee', weapon_drawn=True, reticle_state='unknown')
        r5.bb.set('safety_gate', {'unknown_since_ns': 0, 'in_vehicle': False, 'in_vehicle_until_ns': int(1e12),
                                  'weapon_drawn': True, 'weapon_drawn_until_ns': int(1e12)})
        self.assertIsNone(fire_block(r5.make_ctx()))
        # Still blocks if on a vehicle!
        r5.bb.set('safety_gate', {'unknown_since_ns': 0, 'in_vehicle': True, 'in_vehicle_until_ns': int(1e12)})
        self.assertEqual(fire_block(r5.make_ctx()), 'in_vehicle')

    def test_v44_elevated_climb_lateral_probe_no_sprint_and_no_false_room_shift(self) -> None:
        from agent.world.subgoal_memory import DepthSectors

        belief = SimpleNamespace(state_class='gameplay', version=1)
        clock = FakeClock()
        card = self._card()
        src = FakeFrameSource(clock, _img(15))
        adv = FakeAdvisor()
        mon = SubgoalMonitor(card, advisor=adv, frame_source=src)
        bb = Blackboard({})
        mon._last_trapped = True
        mon._last_overhead_mode = True
        mon._elev_up_until_ns = clock() + 60_000_000_000
        mon.elevation_up = True

        # 1. plan_visual_subgoal includes elevated_climb and objective_side
        _, user_text, _, _ = plan_visual_subgoal(
            objective='Reach upper platform', dist_m=10, overhead_goal=True,
            elevated_climb=True, objective_side='right', trap_reason='climb_probe:lateral_left',
        )
        self.assertIn('"elevated_climb": true', user_text)
        self.assertIn('"objective_side": "right"', user_text)

        # 2. parkour_climb must NOT mark room_shifted or clear FailedHeadingMemory when facing a wall
        mon.memory.mark_failed(90.0, clock())
        mon._activate_plan(
            goal_kind='parkour_climb', target_world_yaw=325.0, commit_s=10,
            climb_taps=2, crouch=False, source='vlm', reason='climb shelf',
            now_ns=clock(), snap={}, stable_m=10, marker_y=0.58, overhead_mode=True,
        )
        obs0 = Observation(clock(), 1, 'gameplay', 0.9, {'route_visible': True, 'marker_seen': True, 'marker_edge': 'right'})
        mon._check_active_plan({'belief': belief, 'obs': obs0}, clock(), 325.0, obs0.signals, None, 10, 0.58)
        src.image = _img(210)
        clock.advance(3_500)
        mon._check_active_plan({'belief': belief, 'obs': obs0}, clock(), 325.0, obs0.signals, None, 10, 0.58)
        self.assertFalse(mon._plan_room_shifted)
        self.assertTrue(mon.memory.is_blocked(90.0, clock()))

        # 3. ExecuteSubgoal must NOT sprint (shift) during parkour_climb
        game = SimGame(clock)
        upd = float(card.control('look')['units_per_degree'])
        game.look_dx_total = int(round(325.0 * upd))
        act = ExecuteSubgoal()
        ctx_c = TickContext(bb, {'belief': belief, 'obs': obs0, 'blocked': False}, clock(), game,
                            lambda *a: None, {'card': card, 'subgoal_monitor': mon})
        act.start(ctx_c)
        clock.advance(100)
        act.tick(TickContext(bb, {'belief': belief, 'obs': obs0, 'blocked': False}, clock(), game,
                             lambda *a: None, {'card': card, 'subgoal_monitor': mon}))
        self.assertFalse(any(i.kind == 'hold' and i.key == 'shift' for i in game.intents))

        # 4. Blocked parkour_climb enters lateral climb_probe (-68 deg left when left is closer) instead of 180 reversal
        depth_left_crate = DepthSectors(
            left_open=0.20, center_open=0.25, right_open=0.70,
            best_rel_deg=25.0, best_open=0.70, front_blocked=True, upper_climbable=False, hfov_deg=80.0,
        )
        mon.report_blocked(mon.plan.subgoal_id, clock(), snap={}, current_yaw=325.0, depth=depth_left_crate)
        assert mon.plan is not None
        self.assertEqual(mon.plan.goal_kind, 'turn_search')
        self.assertEqual(mon.plan.reason, 'climb_probe:lateral_left')
        self.assertAlmostEqual(mon.plan.target_world_yaw, (325.0 - 68.0) % 360.0, delta=0.5)

        # 5. Mid-rotation turn_search must NOT waste a VLM call before aligning on the new direction
        req_before = len(adv.requests)
        clock.advance(100)
        mon.update({'belief': belief, 'obs': obs0}, clock(), bb, look_total=int(round(325.0 * upd)))
        self.assertEqual(len(adv.requests), req_before)

        # 6. Once aligned & settled on climb_probe, ExecuteSubgoal requests VLM and holds still while busy
        game.look_dx_total = int(round(mon.plan.target_world_yaw * upd))
        probe_id = mon.plan.subgoal_id
        for _ in range(6):
            clock.advance(100)
            prev = len(game.intents)
            act.tick(TickContext(bb, {'belief': belief, 'obs': obs0, 'blocked': False}, clock(), game,
                                 lambda *a: None, {'card': card, 'subgoal_monitor': mon}))
            self.assertFalse(any(i.kind == 'hold' and i.key == 'w' for i in game.intents[prev:]))
        self.assertEqual(len(adv.requests), req_before + 1)
        self.assertEqual(mon.plan.subgoal_id, probe_id)  # Still waiting cleanly, did NOT sprint off shelf!

        # 7. Second blocked parkour_climb probes opposite lateral side (+78 deg right)
        mon._activate_plan(
            goal_kind='parkour_climb', target_world_yaw=257.0, commit_s=8,
            climb_taps=2, crouch=False, source='vlm', reason='climb left crate',
            now_ns=clock(), snap={}, stable_m=10, marker_y=0.58, overhead_mode=True,
        )
        mon.report_blocked(mon.plan.subgoal_id, clock(), snap={}, current_yaw=257.0, depth=depth_left_crate)
        assert mon.plan is not None
        self.assertEqual(mon.plan.goal_kind, 'turn_search')
        self.assertEqual(mon.plan.reason, 'climb_probe:lateral_right')
        self.assertAlmostEqual(mon.plan.target_world_yaw, (325.0 + 78.0) % 360.0, delta=0.5)

        # 8. Third blocked parkour_climb exits lateral probe loop to normal heading exploration
        mon._activate_plan(
            goal_kind='parkour_climb', target_world_yaw=43.0, commit_s=8,
            climb_taps=2, crouch=False, source='vlm', reason='climb right side',
            now_ns=clock(), snap={}, stable_m=10, marker_y=0.58, overhead_mode=True,
        )
        mon.report_blocked(mon.plan.subgoal_id, clock(), snap={}, current_yaw=43.0, depth=depth_left_crate)
        assert mon.plan is not None
        self.assertFalse(mon.plan.reason.startswith('climb_probe:'))

    def test_v45_weapon_flicker_360_scan_prefer_behind_and_unstuck_pause(self) -> None:
        from agent.runtime.agent import Agent
        from agent.tests.test_mission_weapon import WeaponRig, taps
        from agent.world.subgoal_memory import DepthSectors

        # 1. Weapon flicker long after equipping pistol must NOT switch off dual pistols
        rig = WeaponRig()
        rig.observe(0, weapon_class='melee', weapon_drawn=True)
        self.assertEqual(taps(rig.switch()[1]), [('tap', '1', 'weapon')])
        # Pistol confirmed for 25s
        rig.observe(1500, weapon_class='pistol', weapon_drawn=True, ammo_mag=None, ammo_reserve=None)
        self.assertFalse(rig.sw_ready())
        rig.observe(25_000, weapon_class=None, weapon_drawn=True, ammo_mag=None, ammo_reserve=None)
        self.assertFalse(rig.sw_ready())  # 1-frame None flicker ignored after verification window!
        # Explicit melee reading STILL triggers immediate switch even 26s later
        rig.observe(100, weapon_class='melee', weapon_drawn=True, ammo_mag=None, ammo_reserve=None)
        self.assertTrue(rig.sw_ready())
        self.assertEqual(taps(rig.switch()[1]), [('tap', '2', 'weapon')])
        # Untemplated empty slot (wcls=None) INSIDE post-switch grace window still cycles
        rig.observe(1500, weapon_class=None, weapon_drawn=True, ammo_mag=None, ammo_reserve=None)
        self.assertTrue(rig.sw_ready())

        # 2. FailedHeadingMemory sweeps distinct sectors instead of 0 <-> 90 ping-pong
        clock = FakeClock()
        mem = FailedHeadingMemory(sector_deg=45.0, ttl_ms=90_000.0, scan_ttl_ms=25_000.0)
        cur = 0.0
        seen_sectors = set()
        for _ in range(4):
            mem.mark_scanned(cur, clock())
            yaw, kind, _ = mem.pick_next_heading(cur, None, clock())
            seen_sectors.add(mem.sector_of(yaw))
            cur = yaw
            clock.advance(800)
        self.assertGreaterEqual(len(seen_sectors), 4)

        # 3. Close overhead target behind player scans 180 deg back inside FIRST
        mem2 = FailedHeadingMemory()
        yaw, kind, why = mem2.pick_next_heading(0.0, None, clock(), prefer_yaw_deg=180.0)
        self.assertEqual(kind, 'turn_search')
        self.assertAlmostEqual(yaw, 180.0, delta=0.5)
        self.assertIn('toward_overhead', why)

        # 4. SubgoalMonitor pauses cleanly (no VLM spam or plan expiry) while bb.stuck is True
        belief = SimpleNamespace(state_class='gameplay', version=1)
        card = self._card()
        src = FakeFrameSource(clock, _img(20))
        adv = FakeAdvisor()
        mon = SubgoalMonitor(card, advisor=adv, frame_source=src)
        bb = Blackboard({'stuck': True})
        mon._activate_plan(
            goal_kind='walk_through_exit', target_world_yaw=10.0, commit_s=6,
            climb_taps=0, crouch=False, source='depth_fallback', reason='test',
            now_ns=clock(), snap={}, stable_m=10, marker_y=0.1, overhead_mode=True,
        )
        pid = mon.plan.subgoal_id
        clock.advance(10_000)
        obs = Observation(clock(), 1, 'gameplay', 0.9, {'route_visible': True})
        res = mon.update({'belief': belief, 'obs': obs, 'stuck': True}, clock(), bb, look_total=0)
        self.assertEqual(res['trap_reason'], 'unstuck')
        self.assertEqual(len(adv.requests), 0)
        self.assertIsNotNone(mon.plan)
        assert mon.plan is not None
        self.assertEqual(mon.plan.subgoal_id, pid)

        # 5. ExecuteSubgoal holds calmly during regular turn_search while VLM is busy
        game = SimGame(clock)
        upd = float(card.control('look')['units_per_degree'])
        bb.set('stuck', False)
        mon._last_trapped = True
        mon._activate_plan(
            goal_kind='turn_search', target_world_yaw=90.0, commit_s=6,
            climb_taps=0, crouch=False, source='depth_fallback', reason='overhead:sector_2',
            now_ns=clock(), snap={}, stable_m=10, marker_y=0.1, overhead_mode=True,
        )
        ts_id = mon.plan.subgoal_id
        adv._busy = True
        game.look_dx_total = int(round(90.0 * upd))
        act = ExecuteSubgoal()
        ctx0 = TickContext(bb, {'belief': belief, 'obs': obs, 'blocked': False}, clock(), game,
                           lambda *a: None, {'card': card, 'subgoal_monitor': mon})
        act.start(ctx0)
        for _ in range(8):
            clock.advance(100)
            act.tick(TickContext(bb, {'belief': belief, 'obs': obs, 'blocked': False}, clock(), game,
                                 lambda *a: None, {'card': card, 'subgoal_monitor': mon}))
        self.assertEqual(mon.plan.subgoal_id, ts_id)

        # 6. ExecuteSubgoal emits one-shot sidestep when physically blocked >= 1.1s then releases
        mon._activate_plan(
            goal_kind='walk_through_exit', target_world_yaw=0.0, commit_s=10,
            climb_taps=0, crouch=False, source='vlm', reason='door',
            now_ns=clock(), snap={}, stable_m=10, marker_y=0.1, overhead_mode=True,
        )
        game.look_dx_total = 0
        game.intents.clear()
        view_left = {'t_ns': clock(), 'strips': [0.9, 0.2, 0.2], 'hfov_deg': 80.0}
        for _ in range(18):
            clock.advance(100)
            view_left['t_ns'] = clock()
            act.tick(TickContext(bb, {'belief': belief, 'obs': obs, 'blocked': True, 'view': view_left},
                                 clock(), game, lambda *a: None, {'card': card, 'subgoal_monitor': mon}))
        left_key = card.control('left')['key']
        self.assertTrue(any(i.kind == 'hold' and i.key == left_key for i in game.intents))
        self.assertTrue(any(i.kind == 'release' and i.key == left_key for i in game.intents))

        # 7. Agent under subgoal=True yields stuck back to subgoal_commit after 8.5s
        c2 = FakeClock()
        agent = Agent(card, FakeFrameSource(c2, _img(5)), SimGame(c2),
                      classifier=FakeClassifier(), clock=c2, subgoal=True, inline_perception=True)
        agent.stuck.stuck = True
        agent._subgoal_stuck_since_ns = c2()
        b_obj = SimpleNamespace(state='gameplay', state_class='gameplay', confidence=0.95, version=1)
        o2 = Observation(c2(), 1, 'gameplay', 0.95, {'motion': 0.0, 'route_visible': True})
        c2.advance(9_000)
        agent._monitors({'belief': b_obj, 'obs': o2}, b_obj, c2())
        self.assertFalse(agent.bb.get('stuck'))
        agent.shutdown()

    def test_v46_live_dist_no_zero_ms_abort_early_chevron_clear_and_cyan_hitturn(self) -> None:
        from agent.runtime.mission_hitturn import hit_turn_ready

        belief = SimpleNamespace(state_class='gameplay', version=1)
        clock = FakeClock()
        raw = sim_card()
        raw['perception'] = {
            'quest_marker': {
                'hsv_lo': [15, 120, 170], 'hsv_hi': [35, 255, 255],
                'size_px': [10, 20], 'aspect': [0.75, 1.33], 'min_fill': 0.6, 'min_hole': 0.12,
                'hfov_deg': 80, 'edge_margin': 0.035, 'behind_y': 0.9,
            },
        }
        qcard = GameCard.from_dict(raw)
        blank = np.zeros((720, 1280, 3), dtype=np.uint8)
        src = FakeFrameSource(clock, blank)
        adv = FakeAdvisor()
        mon = SubgoalMonitor(qcard, advisor=adv, frame_source=src)
        bb = Blackboard({})

        # 1. VLM requested at 20M; by response time live distance is 10M -> must NOT abort at 0ms!
        obs20 = Observation(clock(), 1, 'gameplay', 0.9, {'route_visible': True})
        snap20 = {'belief': belief, 'obs': obs20, 'objective_dist': {'stable_m': 20, 'stable_t_ns': clock()}}
        mon._maybe_request_vlm(
            snap=snap20, now_ns=clock(), current_yaw=0.0, depth=None,
            stable_m=20, marker_y=0.1, overhead_mode=True, trap_reason='dist_stall',
        )
        adv.push_result({
            'goal_kind': 'parkour_climb', 'target_x': 0.5, 'commit_s': 8,
            'climb_taps': 2, 'crouch': False, 'reason': 'climb central rack',
        })
        clock.advance(1_300)
        obs10 = Observation(clock(), 2, 'gameplay', 0.9, {'route_visible': True})
        snap10 = {'belief': belief, 'obs': obs10, 'objective_dist': {'stable_m': 10, 'stable_t_ns': clock()}}
        mon.update(snap10, clock(), bb, look_total=0)
        self.assertIsNotNone(mon.plan)
        assert mon.plan is not None
        self.assertEqual(mon.plan.goal_kind, 'parkour_climb')
        self.assertEqual(mon.plan.start_dist_m, 10)  # live distance, NOT stale 20M!

        # 2. Horizontal 20M -> 10M drop during active parkour_climb with recent ^ chevron must NOT cancel climb
        mon._last_chev_hit_ns = clock()
        mon._elev_up_until_ns = clock() + 12_000_000_000
        mon.elevation_up = True
        mon._activate_plan(
            goal_kind='parkour_climb', target_world_yaw=0.0, commit_s=10,
            climb_taps=2, crouch=False, source='vlm', reason='rack',
            now_ns=clock(), snap=snap20, stable_m=20, marker_y=0.1, overhead_mode=True,
        )
        cid = mon.plan.subgoal_id
        clock.advance(2_000)
        mon._check_active_plan(snap10, clock(), 0.0, obs10.signals, None, 10, 0.1)
        self.assertIsNotNone(mon.plan)
        assert mon.plan is not None
        self.assertEqual(mon.plan.subgoal_id, cid)
        self.assertTrue(mon.elevation_up)

        # 3. Early elevation_up clear after 3 eye-level in-frame misses once last chevron hit is >= 3.5s old
        # Edge marker ('right') must NOT clear elevation_up mid-climb!
        clock.advance(2_000)  # last hit now 4.0s old
        sig_edge = {'marker_seen': True, 'marker_edge': 'right', 'marker_x': 0.975, 'marker_y': 0.55}
        for _ in range(4):
            clock.advance(500)
            mon._update_chevron({'belief': belief}, clock(), sig_edge)
        self.assertTrue(mon.elevation_up)
        # In-frame eye-level marker with NO chevron clears after 3 samples (~1.2s)
        sig_eye = {'marker_seen': True, 'marker_edge': 'none', 'marker_x': 0.72, 'marker_y': 0.44}
        clock.advance(500)
        self.assertTrue(mon._update_chevron({'belief': belief}, clock(), sig_eye))   # miss 1
        clock.advance(500)
        self.assertTrue(mon._update_chevron({'belief': belief}, clock(), sig_eye))   # miss 2
        clock.advance(500)
        self.assertFalse(mon._update_chevron({'belief': belief}, clock(), sig_eye))  # miss 3 -> cleared!

        # 4. mission_hitturn bypasses U4c target hold ONLY when front target is cyan cover-blocked + fresh hit
        hcard = SimpleNamespace(
            mission=lambda: {'combat': {'hit_turn': {'min_deg': 60, 'streak': 2, 'gap_ms': 4000, 'hold_ms': 1500,
                                                     'gain': 0.5, 'target_ms': 1000, 'behind_deg': 145, 'behind_gain': 1.0}}},
            state_class=lambda s: 'gameplay',
            control=lambda name: {'units_per_degree': 10.0} if name == 'look' else None,
        )
        t_ns = 10_000_000_000
        hobs = Observation(t_ns, 5, 'gameplay', 0.9, {'combat': True, 'reticle_state': 'cyan', 'hp': 120})
        hbb = Blackboard({
            'frame_age_ms': 20.0,
            'combat_target_ns': t_ns - 100_000_000,  # front chevron seen 100ms ago (U4c normally blocks)
            'hit_dir_streak': {'frame_id': 5, 'n': 2, 'sign': 1, 'deg': 135.0,
                               'recent_ns': [t_ns - 400_000_000, t_ns], 'behind_n': 0},
        })
        act_stub = SimpleNamespace(last_look_ns=None)
        hsnap = {'belief': belief, 'obs': hobs, 'frame_age_ms': 20.0}
        hctx = TickContext(hbb, hsnap, t_ns, act_stub, lambda *a: None, {'card': hcard})
        self.assertFalse(hit_turn_ready(hctx))  # Normal U4c hold preserved
        hbb.set('combat_cyan_end_ns', t_ns - 500_000_000)
        hbb.set('hit_ns', t_ns - 300_000_000)
        self.assertTrue(hit_turn_ready(hctx))   # Front cover-blocked + fresh HP hit -> turn to flanker!
        hbb.set('combat_fire_ns', t_ns - 200_000_000)
        self.assertFalse(hit_turn_ready(hctx))  # Fired after cyan_end -> stay on front target

    def test_v47_live_side_turn_search_vlm_opposite_exit_and_climb_overshoot(self) -> None:
        from agent.runtime.subgoal_leaves import CLIMB_COMMIT_MAX_S
        from agent.world.subgoal_memory import DepthSectors

        belief = SimpleNamespace(state_class='gameplay', version=1)
        clock = FakeClock()
        card = self._card()
        upd = float(card.control('look')['units_per_degree'])
        src = FakeFrameSource(clock, _img(18))
        adv = FakeAdvisor()
        mon = SubgoalMonitor(card, advisor=adv, frame_source=src)
        bb = Blackboard({})

        # 1. Live objective_side uses route_bearing when marker_seen=False and expires stale side after large turn
        obs_r = Observation(clock(), 1, 'gameplay', 0.9, {'marker_seen': True, 'marker_edge': 'right', 'route_visible': False})
        mon.update({'belief': belief, 'obs': obs_r}, clock(), bb, look_total=int(round(60.0 * upd)))
        self.assertEqual(mon._live_objective_side({'marker_seen': False, 'route_visible': True, 'route_bearing': -110.0}, 320.0, clock()), 'left')
        self.assertEqual(mon._live_objective_side({'marker_seen': False, 'route_visible': True, 'route_bearing': 42.0}, 45.0, clock()), 'right')
        self.assertIsNone(mon._live_objective_side({'marker_seen': False, 'route_visible': False}, 320.0, clock()))  # 100 deg turn invalidated cache!
        clock.advance(3_000)
        self.assertIsNone(mon._live_objective_side({'marker_seen': False, 'route_visible': False}, 60.0, clock()))  # TTL expired!

        # 2. Opposite-side walk_through_exit under close overhead redirects to turn_search toward unscanned objective side
        obs_rb_right = Observation(clock(), 2, 'gameplay', 0.9, {'marker_seen': False, 'route_visible': True, 'route_bearing': 48.0})
        snap_r = {'belief': belief, 'obs': obs_rb_right, 'objective_dist': {'stable_m': 10, 'stable_t_ns': clock()}}
        mon._maybe_request_vlm(
            snap=snap_r, now_ns=clock(), current_yaw=45.0, depth=None,
            stable_m=10, marker_y=0.2, overhead_mode=True, trap_reason='elevation_chevron_up',
        )
        self.assertIn('"objective_side": "right"', adv.requests[-1]['text'])
        adv.push_result({
            'goal_kind': 'walk_through_exit', 'target_x': 0.15, 'commit_s': 8,
            'climb_taps': 0, 'crouch': False, 'reason': 'bright doorway on left',
        })
        clock.advance(500)
        mon.update(snap_r, clock(), bb, look_total=int(round(45.0 * upd)))
        assert mon.plan is not None
        self.assertEqual(mon.plan.goal_kind, 'turn_search')
        self.assertEqual(mon.plan.source, 'vlm_shifted')
        self.assertAlmostEqual(mon.plan.target_world_yaw, 105.0, delta=0.5)
        self.assertTrue(mon.memory.was_scanned_recently(45.0, clock()))

        # Once right side IS already scanned, allow walk_through_exit (far-side staircase detours stay reachable)
        mon.memory.mark_scanned(105.0, clock())
        mon.plan = None
        clock.advance(6_000)
        snap_r2 = {'belief': belief, 'obs': obs_rb_right, 'objective_dist': {'stable_m': 10, 'stable_t_ns': clock()}}
        mon._maybe_request_vlm(
            snap=snap_r2, now_ns=clock(), current_yaw=45.0, depth=None,
            stable_m=10, marker_y=0.2, overhead_mode=True, trap_reason='elevation_chevron_up',
        )
        adv.push_result({
            'goal_kind': 'walk_through_exit', 'target_x': 0.15, 'commit_s': 8,
            'climb_taps': 0, 'crouch': False, 'reason': 'far-side stairs exit',
        })
        clock.advance(500)
        mon.update(snap_r2, clock(), bb, look_total=int(round(45.0 * upd)))
        assert mon.plan is not None
        self.assertEqual(mon.plan.goal_kind, 'walk_through_exit')

        # 3. VLM-issued turn_search requests fresh VLM after aligning & applies it immediately even with >3.5s remaining
        mon.memory.clear()
        mon._last_trapped = True
        mon._activate_plan(
            goal_kind='turn_search', target_world_yaw=180.0, commit_s=6,
            climb_taps=0, crouch=False, source='vlm', reason='look back inside',
            now_ns=clock(), snap=snap_r2, stable_m=10, marker_y=0.2, overhead_mode=True,
        )
        ts_id = mon.plan.subgoal_id
        game = SimGame(clock)
        game.look_dx_total = int(round(180.0 * upd))
        act = ExecuteSubgoal()
        obs_c = Observation(clock(), 3, 'gameplay', 0.9, {'marker_seen': True, 'marker_edge': 'none', 'marker_x': 0.5, 'marker_y': 0.2})
        ctx0 = TickContext(bb, {'belief': belief, 'obs': obs_c, 'blocked': False}, clock(), game,
                           lambda *a: None, {'card': card, 'subgoal_monitor': mon})
        act.start(ctx0)
        reqs_before = len(adv.requests)
        for _ in range(6):
            clock.advance(100)
            act.tick(TickContext(bb, {'belief': belief, 'obs': obs_c, 'blocked': False}, clock(), game,
                                 lambda *a: None, {'card': card, 'subgoal_monitor': mon}))
        self.assertEqual(len(adv.requests), reqs_before + 1)
        self.assertEqual(mon.plan.subgoal_id, ts_id)  # Calmly waiting for VLM instead of instant report_scanned!
        # VLM replies parkour_climb with commit_s=14 -> applied right away AND capped to CLIMB_COMMIT_MAX_S (8s)!
        adv.push_result({
            'goal_kind': 'parkour_climb', 'target_x': 0.42, 'commit_s': 14,
            'climb_taps': 2, 'crouch': False, 'reason': 'climb cabinet step',
        })
        clock.advance(300)
        mon.update({'belief': belief, 'obs': obs_c}, clock(), bb, look_total=int(round(180.0 * upd)))
        assert mon.plan is not None
        self.assertEqual(mon.plan.goal_kind, 'parkour_climb')
        self.assertAlmostEqual((mon.plan.commit_until_ns - mon.plan.created_ns) / 1e9, CLIMB_COMMIT_MAX_S, delta=0.1)

        # 4. report_scanned must NOT fire VLM mid-rotation when fallback plan is another turn_search
        mon._last_trapped = True
        mon._last_vlm_req_ns = None
        mon._activate_plan(
            goal_kind='turn_search', target_world_yaw=180.0, commit_s=6,
            climb_taps=0, crouch=False, source='depth_fallback', reason='scan',
            now_ns=clock(), snap={}, stable_m=10, marker_y=0.2, overhead_mode=True,
        )
        reqs_before = len(adv.requests)
        mon.report_scanned(mon.plan.subgoal_id, clock(), snap={'belief': belief, 'obs': obs_c}, current_yaw=180.0, depth=None)
        assert mon.plan is not None
        self.assertEqual(mon.plan.goal_kind, 'turn_search')
        self.assertEqual(len(adv.requests), reqs_before)

        # 5. parkour_climb aborts early as overshot_away when wide-open ahead + close overhead goal is behind
        mon._activate_plan(
            goal_kind='parkour_climb', target_world_yaw=345.0, commit_s=8,
            climb_taps=2, crouch=False, source='vlm', reason='climb rack',
            now_ns=clock(), snap={}, stable_m=10, marker_y=0.2, overhead_mode=True,
        )
        open_depth = DepthSectors(
            left_open=0.85, center_open=0.90, right_open=0.85,
            best_rel_deg=0.0, best_open=0.90, front_blocked=False, upper_climbable=False, hfov_deg=80.0,
        )
        sig_behind = {'marker_seen': True, 'marker_edge': 'behind', 'route_visible': True, 'route_bearing': -150.0}
        clock.advance(4_000)
        mon._check_active_plan({'belief': belief}, clock(), 345.0, sig_behind, open_depth, 15, 0.95)
        self.assertIsNone(mon.plan)
        self.assertTrue(mon.memory.is_blocked(345.0, clock()))

        # 6. Very dark image (luma < 35) receives stronger gamma lift than medium-dark (luma ~50)
        very_dark = np.full((72, 128, 3), 20, dtype=np.uint8)
        lifted_vd = enhance_low_light(very_dark)
        self.assertGreater(int(lifted_vd[0, 0, 0]), 90)

    def test_v48_combat_recoil_keep_pitch_chevron_sustain_and_cover_stuck(self) -> None:
        from agent.runtime.mission_combat import (
            EngageChevron, EngageEnemy, chevron_engageable, cover_turn_ready,
            pitch_restore_pending, restore_pitch, turn_to_cover,
        )
        from agent.runtime.mission_firehold import fire_hold_clause, fire_hold_guard, recoil_deg_per_s
        from agent.tests.test_mission_combat import FakeCard, MS, Rig
        from agent.tests.test_mission_firehold import HoldRig, hold_card
        from agent.world.gamecard import GameCard, validate_card

        # 1. fire_hold_clause keeps exact 2-key schema; recoil_deg_per_s parses opt-in rate
        sec = {'fire_hold': {'ms': 270, 'gap_ms': 150, 'recoil_deg_per_s': 9.0}}
        self.assertEqual(fire_hold_clause(sec), {'ms': 270, 'gap_ms': 150})
        self.assertEqual(recoil_deg_per_s(sec), 9.0)
        self.assertEqual(recoil_deg_per_s({'fire_hold': {'ms': 270, 'gap_ms': 150}}), 0.0)
        self.assertEqual(recoil_deg_per_s({'fire_hold': {'recoil_deg_per_s': 99.0}}), 0.0)

        # 2. fire_hold_guard applies smooth downward counter-pitch (dy > 0) during active red hold
        hr = HoldRig(hold_card({'ms': 270, 'gap_ms': 150, 'recoil_deg_per_s': 10.0}, pitch_scale=1.5))
        hr.start_reticle()
        hr.advance(100)
        hr.see(0, enemy_seen=False)
        hr.sent.clear()
        fire_hold_guard(hr.make_ctx())
        dy_moves = [i.dy for i in hr.sent if i.kind == 'move']
        self.assertEqual(len(dy_moves), 1)
        self.assertGreater(dy_moves[0], 0)  # strictly downward!
        self.assertEqual(hr.bb.get('combat_engage'), None)  # never added to pitch_pending_units!
        hr._feed('session_end', {})
        self.assertEqual(hr.violations, [])

        # 3. keep_pitch_in_combat suppresses mid-combat sky-fling _undo_pitch, restores only on combat_off
        rig = Rig(FakeCard(align_deg=5, turn_gain=1.0, pitch_scale=1.0, engage_ms=1000,
                           yield_ms=50, keep_pitch_in_combat=True))
        rig.observe(0, enemy_yaw=0.0, enemy_pitch=8.0, reticle_state='red')
        rig.begin()
        _, sent1 = rig.tick()
        down_dy = sum(i.dy for i in sent1 if i.kind == 'move')
        self.assertGreater(down_dy, 0)
        # End on budget while still in combat -> MUST NOT undo pitch mid-combat!
        rig.advance(1100)
        rig.observe(0, enemy_yaw=0.0, enemy_pitch=0.0, reticle_state='red')
        _, sent_end = rig.tick()
        self.assertEqual([i for i in sent_end if i.kind == 'move' and i.dy != 0], [])
        self.assertFalse(pitch_restore_pending(rig.make_ctx()))
        self.assertEqual(rig.bb.get('combat_engage')['combat_pitch_units'], down_dy)
        # Once combat ends (combat=False), pitch_restore_pending opens and restores exact -down_dy
        rig.observe(100, combat=False, enemy_seen=False)
        self.assertTrue(pitch_restore_pending(rig.make_ctx()))
        rig.sent.clear()
        self.assertIs(restore_pitch(rig.make_ctx()), Status.SUCCESS)
        self.assertEqual(sum(i.dy for i in rig.sent if i.kind == 'move'), -down_dy)
        self.assertEqual(rig.bb.get('combat_engage')['combat_pitch_units'], 0)

        # 4. Empirical _credit_recoil cancels residual upward gun kick so post-combat restore stays level
        rig2 = Rig(FakeCard(align_deg=5, turn_gain=1.0, pitch_scale=1.0, engage_ms=6000,
                            yield_ms=50, keep_pitch_in_combat=True))
        rig2.observe(0, enemy_yaw=0.0, enemy_pitch=0.0, reticle_state='red')
        rig2.begin()
        rig2.tick()  # fires tap -> sets combat_fire_ns
        # Simulated recoil kicks camera UP 6 deg -> same enemy now appears at pitch=+6.0
        rig2.observe(300, enemy_yaw=0.5, enemy_pitch=6.0, reticle_state='red')
        _, sent_rec = rig2.tick()
        pull_dy = sum(i.dy for i in sent_rec if i.kind == 'move')
        self.assertGreater(pull_dy, 0)
        # Because +6 deg kick shifted baseline to -6 deg and _turn pulled +6 deg back, net _pitch_units == 0!
        self.assertEqual(rig2.leaf._pitch_units, 0)
        rig2.observe(300, combat=False, enemy_seen=False)
        _, sent_off = rig2.tick()
        self.assertEqual([i for i in sent_off if i.kind == 'move' and i.dy != 0], [])  # no sky-fling!

        # 5. chevron_hit_ms extends start window & running survive engage stays armed while recently firing
        crig = Rig(FakeCard(align_deg=5, chevron_hit_ms=6000, survive={'lost_ms': 1200, 'glitch_ms': 400, 'cyan_streak': 2}))
        crig.leaf = EngageChevron()
        crig.bb.set('hit_ns', 0)
        crig.observe(4500, enemy_seen=False, enemy_chevron=True, enemy_chevron_yaw=0.0, enemy_chevron_pitch=0.0, hp=150)
        crig.bb.set('chevron_track', {'frame_id': crig.frame, 'n': 2, 'x': 0.5, 'y': 0.5})
        self.assertTrue(chevron_engageable(crig.make_ctx()))  # 4.5s <= 6.0s chevron_hit_ms
        crig.begin()
        crig.tick()  # fires -> combat_fire_ns = 4500ms
        # At 6500ms: hit is 6.5s old (> 6.0s) BUT last shot was 2.0s ago -> running engage stays armed!
        crig.observe(2000, enemy_seen=False, enemy_chevron=True, enemy_chevron_yaw=0.0, enemy_chevron_pitch=0.0, hp=150)
        crig.bb.set('chevron_track', {'frame_id': crig.frame, 'n': 3, 'x': 0.5, 'y': 0.5})
        self.assertTrue(chevron_engageable(crig.make_ctx()))

        # 6. turn_to_cover suppresses spinning on a screen-locked stationary HUD diamond when compass rotates (034813)
        cov = Rig(FakeCard(align_deg=5, turn_gain=0.7))
        for rb in (87.5, 117.2):
            cov.observe(250, enemy_seen=False, enemy_cover=True, enemy_cover_yaw=-22.7,
                        route_visible=True, route_bearing=rb, hp=150)
            self.assertTrue(cover_turn_ready(cov.make_ctx()))
            self.assertIs(turn_to_cover(cov.make_ctx()), Status.SUCCESS)
        cov.observe(250, enemy_seen=False, enemy_cover=True, enemy_cover_yaw=-22.65,
                    route_visible=True, route_bearing=148.2, hp=150)
        self.assertFalse(cover_turn_ready(cov.make_ctx()))  # 3rd identical yaw after +60 deg compass turn suppressed!
        # Genuine moving world marker (yaw changed significantly) immediately turns again
        cov.observe(250, enemy_seen=False, enemy_cover=True, enemy_cover_yaw=31.0,
                    route_visible=True, route_bearing=148.2, hp=150)
        self.assertTrue(cover_turn_ready(cov.make_ctx()))

        # 7. Real cyberpunk2077/gamecard.json validates cleanly with calibrated v4.8 parameters
        import json as _json
        cp_path = Path(__file__).resolve().parents[2] / 'games' / 'cyberpunk2077' / 'gamecard.json'
        cp_raw = _json.loads(cp_path.read_text(encoding='utf-8'))
        self.assertEqual(validate_card(cp_raw), [])
        cp = GameCard.from_dict(cp_raw)
        csec = cp.mission()['combat']
        self.assertEqual(csec['pitch_scale'], 1.35)
        self.assertEqual(csec['turn_gain'], 0.85)
        self.assertTrue(csec['keep_pitch_in_combat'])
        self.assertEqual(csec['chevron_hit_ms'], 6000)
        self.assertEqual(csec['fire_hold']['recoil_deg_per_s'], 9.0)

    def test_v49_model_autodetect_stale_probe_guard_close_ledge_upgrade_and_combat_polish(self) -> None:
        import base64
        import io
        import json as _json
        import urllib.error
        from unittest import mock
        from PIL import Image
        from agent.slm import client as slm_client
        from agent.runtime.mission_combat import EngageChevron, chevron_engageable
        from agent.runtime.mission_retreat import retreat_ready
        from agent.tests.test_mission_combat import FakeCard, Rig
        from agent.tests.test_mission_retreat import RCard, RetreatRig
        from agent.world.gamecard import GameCard, validate_card
        from agent.world.subgoal_memory import DepthSectors

        # 1. resolve_loaded_model prefers /api/v0/models state=='loaded' over unloaded default on disk
        class _FakeResp:
            def __init__(self, payload: dict) -> None:
                self._b = _json.dumps(payload).encode('utf-8')
            def read(self, n: int = -1) -> bytes:
                return self._b if n < 0 else self._b[:n]
            def __enter__(self):
                return self
            def __exit__(self, *a):
                return False

        v0_payload = {'data': [
            {'id': 'qwen3.5-4b', 'type': 'vlm', 'state': 'not-loaded'},
            {'id': 'text-embedding-nomic', 'type': 'embeddings', 'state': 'loaded'},
            {'id': 'qwen3.5-9b', 'type': 'vlm', 'state': 'loaded'},
        ]}
        class _FakeOpenerV0:
            def open(self, req, timeout=None):
                if req.full_url.endswith('/api/v0/models'):
                    return _FakeResp(v0_payload)
                return _FakeResp({'data': [{'id': 'qwen3.5-4b'}, {'id': 'qwen3.5-9b'}]})

        with mock.patch.object(slm_client, '_opener', return_value=_FakeOpenerV0()):
            self.assertEqual(slm_client.resolve_loaded_model(default='qwen3.5-4b'), 'qwen3.5-9b')

        class _FakeOpenerV1Only:
            def open(self, req, timeout=None):
                if req.full_url.endswith('/api/v0/models'):
                    raise urllib.error.URLError('not found')
                return _FakeResp({'data': [{'id': 'embed-x'}, {'id': 'custom-vlm'}]})

        with mock.patch.object(slm_client, '_opener', return_value=_FakeOpenerV1Only()):
            self.assertEqual(slm_client.resolve_loaded_model(default='qwen3.5-4b'), 'custom-vlm')

        # max_image_size resizes JPEG payload cleanly while keeping default (1280, 720)
        big = np.zeros((1080, 1920, 3), dtype=np.uint8)
        body = slm_client.build_body('qwen3.5-9b', 'sys', 'txt', {'type': 'object'},
                                     image=big, max_image_size=(960, 540))
        b64 = body['messages'][1]['content'][1]['image_url']['url'].split(',', 1)[1]
        im = Image.open(io.BytesIO(base64.b64decode(b64)))
        self.assertEqual(im.size, (960, 540))

        # 2. report_blocked / report_scanned invalidate in-flight VLM ticket & mid-rotation responses are ignored
        belief = SimpleNamespace(state_class='gameplay', version=1)
        clock = FakeClock()
        card = self._card()
        upd = float(card.control('look')['units_per_degree'])
        src = FakeFrameSource(clock, _img(25))
        adv = FakeAdvisor()
        mon = SubgoalMonitor(card, advisor=adv, frame_source=src)
        bb = Blackboard({})
        obs_r = Observation(clock(), 1, 'gameplay', 0.9, {'marker_seen': False, 'route_visible': True, 'route_bearing': 48.0})
        snap_r = {'belief': belief, 'obs': obs_r, 'objective_dist': {'stable_m': 12, 'stable_t_ns': clock()}}
        mon._last_trapped = True
        mon._activate_plan(
            goal_kind='parkour_climb', target_world_yaw=45.0, commit_s=8,
            climb_taps=2, crouch=False, source='vlm', reason='climb rack',
            now_ns=clock(), snap=snap_r, stable_m=12, marker_y=0.2, overhead_mode=True,
        )
        mon._maybe_request_vlm(
            snap=snap_r, now_ns=clock(), current_yaw=45.0, depth=None,
            stable_m=12, marker_y=0.2, overhead_mode=True, trap_reason='elevation_chevron_up',
        )
        self.assertIsNotNone(mon._pending_ticket)
        self.assertGreaterEqual(mon._pending_ticket, 0)
        mon.report_blocked(mon.plan.subgoal_id, clock(), snap=snap_r, current_yaw=45.0)
        self.assertEqual(mon._pending_ticket, -1)
        probe_id = mon.plan.subgoal_id if mon.plan else None
        # Stale in-flight reply from the old blocked heading arrives -> MUST be ignored!
        adv.push_result({
            'goal_kind': 'walk_through_exit', 'target_x': 0.50, 'commit_s': 10,
            'climb_taps': 0, 'crouch': False, 'reason': 'stale blocked frame',
        })
        clock.advance(200)
        mon.update(snap_r, clock(), bb, look_total=int(round(45.0 * upd)))
        if probe_id is not None:
            self.assertEqual(mon.plan.subgoal_id, probe_id)

        # Mid-rotation turn_search ignores incoming response until near target_world_yaw
        mon.memory.clear()
        mon._activate_plan(
            goal_kind='turn_search', target_world_yaw=160.0, commit_s=6,
            climb_taps=0, crouch=False, source='vlm', reason='rotate right',
            now_ns=clock(), snap=snap_r, stable_m=12, marker_y=0.2, overhead_mode=True,
        )
        ts_id = mon.plan.subgoal_id
        mon._last_vlm_req_ns = None
        mon._maybe_request_vlm(
            snap=snap_r, now_ns=clock(), current_yaw=90.0, depth=None,
            stable_m=12, marker_y=0.2, overhead_mode=True, trap_reason='elevation_chevron_up',
        )
        adv.push_result({
            'goal_kind': 'walk_through_exit', 'target_x': 0.50, 'commit_s': 10,
            'climb_taps': 0, 'crouch': False, 'reason': 'mid rotation reply',
        })
        clock.advance(200)
        mon.update(snap_r, clock(), bb, look_total=int(round(95.0 * upd)))  # 65 deg away from 160!
        self.assertEqual(mon.plan.subgoal_id, ts_id)

        # 3. Close opposite-side walk_through_exit: close climbable left ledge upgrades to parkour_climb;
        #    non-climbable wall or open doorway still redirects to turn_search toward right.
        d_climb = DepthSectors(
            left_open=0.30, center_open=0.45, right_open=0.40,
            best_rel_deg=0.0, best_open=0.45, front_blocked=False,
            upper_climbable=True, hfov_deg=80.0, climb_rel_deg=-18.0,
        )
        mon.memory.clear()
        mon.plan = None
        mon._turn_search_streak = 0
        mon._last_vlm_req_ns = None
        mon._maybe_request_vlm(
            snap=snap_r, now_ns=clock(), current_yaw=45.0, depth=d_climb,
            stable_m=10, marker_y=0.2, overhead_mode=True, trap_reason='elevation_chevron_up',
        )
        adv.push_result({
            'goal_kind': 'walk_through_exit', 'target_x': 0.12, 'commit_s': 10,
            'climb_taps': 0, 'crouch': False, 'reason': 'mislabeled left rack',
        })
        clock.advance(300)
        mon.update(snap_r, clock(), bb, look_total=int(round(45.0 * upd)))
        assert mon.plan is not None
        self.assertEqual(mon.plan.goal_kind, 'parkour_climb')
        self.assertEqual(mon.plan.reason, 'upgraded_close_left_ledge')
        self.assertAlmostEqual(mon.plan.target_world_yaw, 27.0, delta=0.5)

        for label, d_case in (
            ('dead_end_wall', DepthSectors(0.25, 0.45, 0.60, 20.0, 0.60, False, False, 80.0, 0.0)),
            ('open_doorway',  DepthSectors(0.80, 0.50, 0.40, -25.0, 0.80, False, True, 80.0, -20.0)),
        ):
            with self.subTest(case=label):
                mon.memory.clear()
                mon.plan = None
                mon._last_vlm_req_ns = None
                mon._maybe_request_vlm(
                    snap=snap_r, now_ns=clock(), current_yaw=45.0, depth=d_case,
                    stable_m=10, marker_y=0.2, overhead_mode=True, trap_reason='elevation_chevron_up',
                )
                adv.push_result({
                    'goal_kind': 'walk_through_exit', 'target_x': 0.12, 'commit_s': 10,
                    'climb_taps': 0, 'crouch': False, 'reason': 'opposite side exit',
                })
                clock.advance(300)
                mon.update(snap_r, clock(), bb, look_total=int(round(45.0 * upd)))
                assert mon.plan is not None
                self.assertEqual(mon.plan.goal_kind, 'turn_search')
                self.assertEqual(mon.plan.reason, 'scan_toward_overhead_right')

        # 4. Ambiguous near-center turn_search (tx=0.40) biases toward live objective_side ('right' -> +105 deg)
        mon.memory.clear()
        mon.plan = None
        mon._turn_search_streak = 0
        mon._last_vlm_req_ns = None
        mon._maybe_request_vlm(
            snap=snap_r, now_ns=clock(), current_yaw=45.0, depth=None,
            stable_m=10, marker_y=0.2, overhead_mode=True, trap_reason='elevation_chevron_up',
        )
        adv.push_result({
            'goal_kind': 'turn_search', 'target_x': 0.40, 'commit_s': 6,
            'climb_taps': 0, 'crouch': False, 'reason': 'objective on right, inspect',
        })
        clock.advance(300)
        mon.update(snap_r, clock(), bb, look_total=int(round(45.0 * upd)))
        assert mon.plan is not None
        self.assertEqual(mon.plan.goal_kind, 'turn_search')
        self.assertAlmostEqual(mon.plan.target_world_yaw, 150.0, delta=0.5)

        # 5. Close overhead (start_dist_m=15) aborts diverged at +25m (40m) instead of +60m (75m)
        mon.memory.clear()
        mon.plans_diverged = 0
        mon._last_trapped = False
        mon._activate_plan(
            goal_kind='walk_through_exit', target_world_yaw=10.0, commit_s=14,
            climb_taps=0, crouch=False, source='vlm', reason='leave room',
            now_ns=clock(), snap=snap_r, stable_m=15, marker_y=0.2, overhead_mode=True,
        )
        clock.advance(2_000)
        snap_div = {'belief': belief, 'obs': obs_r, 'objective_dist': {'stable_m': 41, 'stable_t_ns': clock()}}
        mon.update(snap_div, clock(), bb, look_total=int(round(10.0 * upd)))
        self.assertEqual(mon.plans_diverged, 1)

        # 6. EngageChevron survives transient 1-frame hp_unread within glitch_ms without firing, drops after glitch_ms
        crig = Rig(FakeCard(align_deg=5, chevron_hit_ms=6000,
                            survive={'lost_ms': 1200, 'glitch_ms': 400, 'cyan_streak': 2}))
        crig.leaf = EngageChevron()
        crig.bb.set('hit_ns', 0)
        crig.observe(100, enemy_seen=False, enemy_chevron=True, enemy_chevron_yaw=0.0,
                     enemy_chevron_pitch=0.0, hp=150)
        crig.bb.set('chevron_track', {'frame_id': crig.frame, 'n': 2, 'x': 0.5, 'y': 0.5})
        self.assertTrue(chevron_engageable(crig.make_ctx()))
        crig.begin()
        crig.tick()  # sets hp_ok_ns
        crig.observe(200, enemy_seen=False, enemy_chevron=True, enemy_chevron_yaw=0.0,
                     enemy_chevron_pitch=0.0, hp=None)
        crig.bb.set('chevron_track', {'frame_id': crig.frame, 'n': 3, 'x': 0.5, 'y': 0.5})
        self.assertTrue(chevron_engageable(crig.make_ctx()))  # bridged 200ms <= 400ms!
        crig.observe(300, enemy_seen=False, enemy_chevron=True, enemy_chevron_yaw=0.0,
                     enemy_chevron_pitch=0.0, hp=None)
        crig.bb.set('chevron_track', {'frame_id': crig.frame, 'n': 4, 'x': 0.5, 'y': 0.5})
        self.assertFalse(chevron_engageable(crig.make_ctx()))  # 500ms > 400ms -> drops!

        # 7. retreat_ready honors mission.combat.retreat_delay_ms and weapon_switch_settling
        rr = RetreatRig(RCard(retreat_delay_ms=1500))
        rr.observe(500, enemy_seen=False, hp=150)
        self.assertFalse(retreat_ready(rr.make_ctx()))  # 500ms < 1500ms delay!
        rr.observe(1200, enemy_seen=False, hp=150)  # total 1700ms >= 1500ms
        self.assertTrue(retreat_ready(rr.make_ctx()))
        rr.bb.set('combat_weapon', {'episode': 0, 'slot': '2', 'tries': 1, 'last_ns': rr.make_ctx().now_ns - 100_000_000})
        self.assertFalse(retreat_ready(rr.make_ctx()))  # settling after weapon switch!

        cp_path = Path(__file__).resolve().parents[2] / 'games' / 'cyberpunk2077' / 'gamecard.json'
        cp_raw = _json.loads(cp_path.read_text(encoding='utf-8'))
        self.assertEqual(validate_card(cp_raw), [])
        self.assertEqual(GameCard.from_dict(cp_raw).mission()['combat']['retreat_delay_ms'], 1000)

    def test_v410_turn_search_no_microstep_no_pingpong_and_streak_reposition(self) -> None:
        from agent.world.subgoal_memory import DepthSectors, angle_diff_deg

        belief = SimpleNamespace(state_class='gameplay', version=1)
        clock = FakeClock()
        card = self._card()
        upd = float(card.control('look')['units_per_degree'])
        src = FakeFrameSource(clock, _img(20))
        adv = FakeAdvisor()
        mon = SubgoalMonitor(card, advisor=adv, frame_source=src)
        bb = Blackboard({})
        obs = Observation(clock(), 1, 'gameplay', 0.9, {'marker_seen': False, 'route_visible': False})
        snap = {'belief': belief, 'obs': obs, 'objective_dist': {'stable_m': 10, 'stable_t_ns': clock()}}

        # 1. Anti-ping-pong: if preferred -105 deg was just scanned, pick +105 deg instead of oscillating back
        mon.memory.mark_scanned(85.0, clock())
        mon._maybe_request_vlm(
            snap=snap, now_ns=clock(), current_yaw=190.0, depth=None,
            stable_m=10, marker_y=0.2, overhead_mode=True, trap_reason='elevation_chevron_up',
        )
        adv.push_result({
            'goal_kind': 'turn_search', 'target_x': 0.25, 'commit_s': 6,
            'climb_taps': 0, 'crouch': False, 'reason': 'blocked wall, turn left',
        })
        clock.advance(200)
        mon.update(snap, clock(), bb, look_total=int(round(190.0 * upd)))
        assert mon.plan is not None
        self.assertEqual(mon.plan.goal_kind, 'turn_search')
        self.assertAlmostEqual(mon.plan.target_world_yaw, 295.0, delta=0.5)  # +105 instead of scanned 85!

        # 2. Anti-micro-step: even when -105 is blocked and depth.best_rel_deg is -7 deg, turn >= 55 deg!
        mon.memory.clear()
        mon.plan = None
        mon._turn_search_streak = 0
        mon._last_vlm_req_ns = None
        mon.memory.mark_failed(165.0, clock())
        d_narrow = DepthSectors(0.55, 0.30, 0.25, -7.0, 0.55, True, False, 80.0, 0.0)
        mon._maybe_request_vlm(
            snap=snap, now_ns=clock(), current_yaw=270.0, depth=d_narrow,
            stable_m=10, marker_y=0.2, overhead_mode=True, trap_reason='elevation_chevron_up',
        )
        adv.push_result({
            'goal_kind': 'turn_search', 'target_x': 0.25, 'commit_s': 6,
            'climb_taps': 0, 'crouch': False, 'reason': 'blocked wall',
        })
        clock.advance(200)
        mon.update(snap, clock(), bb, look_total=int(round(270.0 * upd)))
        assert mon.plan is not None
        self.assertEqual(mon.plan.goal_kind, 'turn_search')
        self.assertGreaterEqual(angle_diff_deg(mon.plan.target_world_yaw, 270.0), 55.0)

        # 3. Streak cap: after 4 consecutive turn_search plans, force walk_through_exit reposition
        mon._turn_search_streak = 4
        mon.plan = None
        mon._last_vlm_req_ns = None
        mon._maybe_request_vlm(
            snap=snap, now_ns=clock(), current_yaw=270.0, depth=d_narrow,
            stable_m=10, marker_y=0.2, overhead_mode=True, trap_reason='elevation_chevron_up',
        )
        adv.push_result({
            'goal_kind': 'turn_search', 'target_x': 0.25, 'commit_s': 6,
            'climb_taps': 0, 'crouch': False, 'reason': 'still blocked wall',
        })
        clock.advance(200)
        mon.update(snap, clock(), bb, look_total=int(round(270.0 * upd)))
        assert mon.plan is not None
        self.assertEqual(mon.plan.goal_kind, 'walk_through_exit')
        self.assertEqual(mon.plan.source, 'vlm_shifted')
        self.assertEqual(mon.plan.reason, 'turn_search_streak_reposition')
        self.assertEqual(mon._turn_search_streak, 0)


if __name__ == '__main__':
    unittest.main()
