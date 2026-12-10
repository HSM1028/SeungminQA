"""Unit tests for Pillar 3: ThreatServoCore, AsyncServoLoop, and servo_leaves BT integration.

Run:
  python -m unittest agent.tests.test_servo -v
"""
from __future__ import annotations

import ast
import math
import pathlib
import threading
import time
import unittest
from typing import Any, Optional

from agent.bt import TickContext, load_tree
from agent.bt.registry import Registry
from agent.contracts import Belief, Blackboard, Intent, Observation, Status
from agent.control.servo import (
    AsyncServoLoop,
    ServoCommand,
    ServoConfig,
    ServoObservation,
    TargetBox,
    ThreatServoCore,
)
from agent.runtime.servo_leaves import (
    RunThreatServo,
    build_observation,
    register_servo_leaves,
    servo_active,
    servo_branch,
)

MS = 1_000_000
S = Status.SUCCESS
F = Status.FAILURE
R = Status.RUNNING


class FakeActuator:
    """Deterministic test double implementing the Actuator protocol."""

    def __init__(self) -> None:
        self.intents: list[Intent] = []
        self.held: set[str] = set()
        self.release_all_calls: int = 0
        self._stopped: bool = False

    def send(self, intent: Intent) -> bool:
        if self._stopped:
            return False
        problem = intent.problem()
        if problem is not None:
            raise AssertionError(f'Invalid Intent emitted: {intent!r} ({problem})')
        self.intents.append(intent)
        if intent.kind == 'hold' and intent.key:
            self.held.add(intent.key)
        elif intent.kind == 'release' and intent.key:
            self.held.discard(intent.key)
        elif intent.kind == 'release_all':
            self.held.clear()
        return True

    def release_all(self) -> None:
        self.release_all_calls += 1
        self.held.clear()

    def stopped(self) -> bool:
        return self._stopped

    def set_stopped(self, value: bool) -> None:
        self._stopped = value


class FakeCard:
    """Minimal game-agnostic card stub with control.servo and standard controls."""

    def __init__(self, servo_spec: Optional[dict[str, Any]] = None) -> None:
        self.data: dict[str, Any] = {}
        if servo_spec is not None:
            self.data['control'] = {'servo': dict(servo_spec)}
        self._controls: dict[str, dict[str, Any]] = {
            'look': {'units_per_degree': 10.0},
            'forward': {'key': 'w'},
            'back': {'key': 's'},
            'left': {'key': 'a'},
            'right': {'key': 'd'},
            'sprint': {'key': 'shift'},
            'fire': {'key': 'mouse_left'},
        }

    def control(self, name: str) -> Optional[dict[str, Any]]:
        return self._controls.get(name)


def _center_target(
    yaw: float = 0.0,
    pitch: float = 0.0,
    hostile: bool = True,
    ally: bool = False,
    score: float = 0.99,
    box: tuple[float, float, float, float] = (0.45, 0.35, 0.55, 0.65),
) -> TargetBox:
    return TargetBox(
        x0=box[0], y0=box[1], x1=box[2], y1=box[3],
        yaw_deg=yaw, pitch_deg=pitch, score=score, hostile=hostile, ally=ally,
    )


class TestServoConfig(unittest.TestCase):
    def test_defaults_and_valid_specs(self) -> None:
        cfg = ServoConfig.from_spec({'policy': 'fight', 'hz': 60, 'enabled': True})
        self.assertEqual(cfg.policy, 'fight')
        self.assertEqual(cfg.hz, 60.0)
        self.assertEqual(ServoConfig.check({'policy': 'evade', 'hz': 30, 'evade_min_clear_deg': 110}), [])

    def test_invalid_specs_rejected(self) -> None:
        self.assertTrue(ServoConfig.check('not-a-dict'))
        self.assertTrue(ServoConfig.check({'policy': 'rush'}))
        self.assertTrue(ServoConfig.check({'hz': 5}))
        self.assertTrue(ServoConfig.check({'hz': 120}))
        self.assertTrue(ServoConfig.check({'hz': True}))
        self.assertTrue(ServoConfig.check({'strafe_min_ms': 1500, 'strafe_max_ms': 800}))
        self.assertTrue(ServoConfig.check({'unknown_field': 123}))
        with self.assertRaises(ValueError):
            ServoConfig.from_spec({'policy': 'invalid'})


class TestSafetyInvariants(unittest.TestCase):
    def test_invariant1_hostile_gate_false_never_fires(self) -> None:
        """hostile_gate=False -> 0 fire commands even with high-confidence dead-center box."""
        core = ThreatServoCore(ServoConfig(policy='fight', hz=30.0))
        t_ns = 10_000 * MS
        for i in range(40):
            obs = ServoObservation(
                now_ns=t_ns + i * int(33.333 * MS),
                targets=(_center_target(yaw=0.0, pitch=0.0, hostile=True, score=0.99),),
                hostile_gate=False,
                safe_to_fire=True,
            )
            cmd = core.step(obs)
            self.assertNotEqual(cmd.fire, 'hold', f'Fired at step {i} despite hostile_gate=False')
            self.assertEqual(cmd.suppressed_by, 'hostile_gate')
        self.assertEqual(core.stats()['fire_holds'], 0)

    def test_invariant1_safe_to_fire_false_never_fires(self) -> None:
        core = ThreatServoCore(ServoConfig(policy='fight', hz=30.0))
        obs = ServoObservation(
            now_ns=10_000 * MS,
            targets=(_center_target(yaw=0.0, pitch=0.0, hostile=True),),
            hostile_gate=True,
            safe_to_fire=False,
        )
        cmd = core.step(obs)
        self.assertEqual(cmd.fire, 'none')
        self.assertEqual(cmd.suppressed_by, 'hostile_gate')

    def test_invariant1_hostile_gate_drop_immediately_releases(self) -> None:
        core = ThreatServoCore(ServoConfig(policy='fight', hz=30.0))
        t0 = 10_000 * MS
        cmd1 = core.step(ServoObservation(
            now_ns=t0,
            targets=(_center_target(yaw=0.0, pitch=0.0, hostile=True),),
            hostile_gate=True,
            safe_to_fire=True,
        ))
        self.assertEqual(cmd1.fire, 'hold')

        cmd2 = core.step(ServoObservation(
            now_ns=t0 + 33 * MS,
            targets=(_center_target(yaw=0.0, pitch=0.0, hostile=True),),
            hostile_gate=False,
            safe_to_fire=True,
        ))
        self.assertEqual(cmd2.fire, 'release')
        self.assertEqual(cmd2.suppressed_by, 'hostile_gate')

    def test_invariant2_ally_in_line_suppresses_fire_even_with_hostile_gate(self) -> None:
        """ally=True overlapping crosshair (directly or within ally_margin) suppresses fire."""
        core = ThreatServoCore(ServoConfig(policy='fight', hz=30.0, ally_margin=0.04))
        t0 = 10_000 * MS

        # Direct crosshair overlap
        hostile = _center_target(yaw=0.0, pitch=0.0, hostile=True, ally=False)
        ally_overlap = _center_target(yaw=0.5, pitch=0.0, hostile=False, ally=True, box=(0.46, 0.40, 0.54, 0.60))
        cmd = core.step(ServoObservation(
            now_ns=t0,
            targets=(hostile, ally_overlap),
            hostile_gate=True,
            safe_to_fire=True,
        ))
        self.assertEqual(cmd.fire, 'none')
        self.assertEqual(cmd.suppressed_by, 'ally_in_line')

        # Edge within ally_margin (box x1=0.47, distance to 0.5 is 0.03 <= 0.04)
        ally_margin = _center_target(yaw=-5.0, pitch=0.0, hostile=False, ally=True, box=(0.35, 0.40, 0.47, 0.60))
        cmd2 = core.step(ServoObservation(
            now_ns=t0 + 33 * MS,
            targets=(hostile, ally_margin),
            hostile_gate=True,
            safe_to_fire=True,
        ))
        self.assertEqual(cmd2.fire, 'none')
        self.assertEqual(cmd2.suppressed_by, 'ally_in_line')

        # Ally far from crosshair -> fire permitted
        ally_far = _center_target(yaw=-25.0, pitch=0.0, hostile=False, ally=True, box=(0.10, 0.35, 0.20, 0.65))
        cmd3 = core.step(ServoObservation(
            now_ns=t0 + 66 * MS,
            targets=(hostile, ally_far),
            hostile_gate=True,
            safe_to_fire=True,
        ))
        self.assertEqual(cmd3.fire, 'hold')
        self.assertIsNone(cmd3.suppressed_by)

        # Ally steps back into line mid-burst -> immediate release
        cmd4 = core.step(ServoObservation(
            now_ns=t0 + 99 * MS,
            targets=(hostile, ally_overlap),
            hostile_gate=True,
            safe_to_fire=True,
        ))
        self.assertEqual(cmd4.fire, 'release')
        self.assertEqual(cmd4.suppressed_by, 'ally_in_line')

    def test_invariant2_ally_only_never_targeted(self) -> None:
        core = ThreatServoCore(ServoConfig(policy='fight', hz=30.0))
        ally_only = _center_target(yaw=15.0, pitch=5.0, hostile=False, ally=True, box=(0.65, 0.40, 0.75, 0.65))
        cmd = core.step(ServoObservation(
            now_ns=10_000 * MS,
            targets=(ally_only,),
            hostile_gate=True,
            safe_to_fire=True,
        ))
        self.assertEqual(cmd.dyaw_deg, 0.0)
        self.assertEqual(cmd.dpitch_deg, 0.0)
        self.assertEqual(cmd.fire, 'none')
        self.assertEqual(cmd.mode, 'idle')

    def test_invariant3_evade_policy_turns_toward_open_side_and_never_fires(self) -> None:
        """evade policy turns away from threat toward open depth side, moves forward, 0 fires."""
        # Case A: left side open (0.9 vs 0.1) -> turn left (dyaw < 0)
        core_left = ThreatServoCore(ServoConfig(policy='evade', hz=30.0, evade_min_clear_deg=90.0))
        t0 = 10_000 * MS
        for i in range(15):
            cmd = core_left.step(ServoObservation(
                now_ns=t0 + i * 33 * MS,
                targets=(_center_target(yaw=0.0, pitch=0.0, hostile=True),),
                hostile_gate=True,
                safe_to_fire=True,
                side_open=(0.9, 0.1),
            ))
            self.assertEqual(cmd.mode, 'evade')
            self.assertNotEqual(cmd.fire, 'hold')
            self.assertEqual(cmd.suppressed_by, 'policy_evade')
            self.assertLess(cmd.dyaw_deg, 0.0)
            self.assertIn('forward', cmd.move_keys)
        self.assertEqual(core_left.stats()['fire_holds'], 0)

        # Case B: right side open (0.1 vs 0.85) -> turn right (dyaw > 0)
        core_right = ThreatServoCore(ServoConfig(policy='evade', hz=30.0, evade_min_clear_deg=90.0))
        cmd_r = core_right.step(ServoObservation(
            now_ns=t0,
            targets=(_center_target(yaw=5.0, pitch=0.0, hostile=True),),
            hostile_gate=True,
            safe_to_fire=True,
            side_open=(0.1, 0.85),
            front_blocked=True,
        ))
        self.assertEqual(cmd_r.mode, 'evade')
        self.assertGreater(cmd_r.dyaw_deg, 0.0)
        self.assertIn('forward', cmd_r.move_keys)
        self.assertEqual(cmd_r.fire, 'none')
        self.assertEqual(cmd_r.suppressed_by, 'policy_evade')


class TestPDTrackingAndDropout(unittest.TestCase):
    def test_pd_convergence_30hz_moving_target_zero_yaw_flip_and_simultaneous_actions(self) -> None:
        """Moving target at 30 Hz converges smoothly with zero yaw-flip oscillation and simultaneous aim+strafe+fire."""
        cfg = ServoConfig(policy='fight', hz=30.0, deadzone_deg=1.0, fire_align_deg=3.5, strafe_enabled=True)
        core = ThreatServoCore(cfg)

        dt_s = 1.0 / 30.0
        dt_ns = int(round(dt_s * 1e9))
        t_ns = 10_000 * MS

        # Simulated world angle of moving target and camera
        cam_yaw = 0.0
        cam_pitch = 0.0
        tgt_yaw = 22.0
        tgt_pitch = -8.0
        tgt_vyaw = 24.0   # deg/s (+0.8 deg per tick -> keeps micro-aim active while aligned!)
        tgt_vpitch = 3.0

        simultaneous_seen = False
        sign_flips_against_err = 0
        min_yaw_err = float('inf')
        errors: list[float] = []

        for step in range(45):
            err_yaw = tgt_yaw - cam_yaw
            err_pitch = tgt_pitch - cam_pitch
            errors.append(abs(err_yaw))
            min_yaw_err = min(min_yaw_err, abs(err_yaw))

            obs = ServoObservation(
                now_ns=t_ns + step * dt_ns,
                targets=(_center_target(yaw=err_yaw, pitch=err_pitch, hostile=True),),
                hostile_gate=True,
                safe_to_fire=True,
                side_open=(0.8, 0.3),
            )
            cmd = core.step(obs)

            # Never flip turn opposite to error sign
            if abs(err_yaw) > cfg.deadzone_deg and cmd.dyaw_deg != 0.0:
                if cmd.dyaw_deg * err_yaw < 0.0:
                    sign_flips_against_err += 1

            # Check simultaneous aim + strafe + fire in a single step
            if abs(cmd.dyaw_deg) > 0.0 and len(cmd.move_keys) > 0 and cmd.fire == 'hold':
                simultaneous_seen = True

            # Apply camera command & advance moving target
            cam_yaw += cmd.dyaw_deg
            cam_pitch += cmd.dpitch_deg
            tgt_yaw += tgt_vyaw * dt_s
            tgt_pitch += tgt_vpitch * dt_s

        self.assertEqual(sign_flips_against_err, 0, 'PD controller produced a yaw-flip against error sign')
        self.assertLess(min_yaw_err, cfg.fire_align_deg, f'Failed to converge within align threshold: {min_yaw_err}')
        self.assertLess(errors[-1], cfg.fire_align_deg, f'Did not maintain lock on moving target: {errors[-1]}')
        self.assertTrue(simultaneous_seen, 'Expected simultaneous aim + strafe + fire in at least one step')
        self.assertGreater(core.stats()['fire_holds'], 0)

    def test_strafe_prefers_open_side_and_flips_on_blocked(self) -> None:
        core = ThreatServoCore(ServoConfig(policy='fight', hz=30.0, strafe_enabled=True))
        t0 = 10_000 * MS
        cmd1 = core.step(ServoObservation(
            now_ns=t0,
            targets=(_center_target(yaw=0.0, pitch=0.0, hostile=True),),
            hostile_gate=True,
            side_open=(0.2, 0.9),
            blocked=False,
        ))
        self.assertEqual(cmd1.move_keys, ('right',))

        # Rising blocked edge flips strafe immediately to left
        cmd2 = core.step(ServoObservation(
            now_ns=t0 + 33 * MS,
            targets=(_center_target(yaw=0.0, pitch=0.0, hostile=True),),
            hostile_gate=True,
            side_open=(0.2, 0.9),
            blocked=True,
        ))
        self.assertEqual(cmd2.move_keys, ('left',))

    def test_brief_target_dropout_does_not_reset_pitch_to_zero(self) -> None:
        """Brief dropout (< track_memory_ms) holds pitch (dpitch_deg == 0) and does NOT reset to 0."""
        core = ThreatServoCore(ServoConfig(policy='fight', hz=30.0, track_memory_ms=1500.0))
        t0 = 10_000 * MS
        # Track target at pitch=+12 deg for several ticks so cum_pitch_deg builds up
        for i in range(10):
            core.step(ServoObservation(
                now_ns=t0 + i * 33 * MS,
                targets=(_center_target(yaw=0.0, pitch=12.0 - core.state.cum_pitch_deg, hostile=True),),
                hostile_gate=True,
                safe_to_fire=True,
            ))
        pitch_before_loss = core.state.cum_pitch_deg
        self.assertGreater(pitch_before_loss, 8.0)

        # Dropout for 600 ms (< track_memory_ms=1500 ms)
        for j in range(18):
            cmd = core.step(ServoObservation(
                now_ns=t0 + (10 + j) * 33 * MS,
                targets=(),
                hostile_gate=True,
                safe_to_fire=True,
            ))
            self.assertEqual(cmd.dpitch_deg, 0.0, 'Must NOT reset pitch on brief target loss')
            self.assertEqual(cmd.mode, 'acquire')
            self.assertNotEqual(cmd.fire, 'hold')
        self.assertAlmostEqual(core.state.cum_pitch_deg, pitch_before_loss, places=6)

        # Even beyond track_memory_ms, pitch is not forcibly snapped back to 0
        cmd_late = core.step(ServoObservation(
            now_ns=t0 + 3000 * MS,
            targets=(),
            hostile_gate=False,
        ))
        self.assertEqual(cmd_late.dpitch_deg, 0.0)
        self.assertEqual(cmd_late.mode, 'idle')
        self.assertAlmostEqual(core.state.cum_pitch_deg, pitch_before_loss, places=6)


class TestAsyncServoLoopAndBT(unittest.TestCase):
    def test_async_servo_loop_run_once_and_stop_releases_all_keys(self) -> None:
        """Deterministic run_once() holds fire+strafe keys; stop() cleanly releases all keys."""
        now = [10_000 * MS]
        act = FakeActuator()
        core = ThreatServoCore(ServoConfig(policy='fight', hz=30.0, strafe_enabled=True))
        key_map = {'fire': 'mouse_left', 'left': 'a', 'right': 'd', 'forward': 'w'}

        def obs_fn() -> ServoObservation:
            return ServoObservation(
                now_ns=now[0],
                targets=(_center_target(yaw=2.0, pitch=0.0, hostile=True),),
                hostile_gate=True,
                safe_to_fire=True,
                side_open=(0.9, 0.2),
            )

        loop = AsyncServoLoop(
            core=core,
            obs_fn=obs_fn,
            actuator=act,
            units_per_degree=10.0,
            key_map=key_map,
            clock=lambda: now[0],
        )

        cmd = loop.run_once()
        self.assertIsNotNone(cmd)
        self.assertEqual(cmd.fire, 'hold')
        self.assertIn('mouse_left', act.held)
        self.assertIn('a', act.held)
        self.assertTrue(any(i.kind == 'move' and i.dx > 0 for i in act.intents))

        # stop() must release both fire and strafe keys + call release_all()
        loop.stop()
        self.assertEqual(act.held, set())
        self.assertEqual(loop.held_keys, frozenset())
        self.assertGreaterEqual(act.release_all_calls, 1)
        released_keys = {i.key for i in act.intents if i.kind == 'release'}
        self.assertIn('mouse_left', released_keys)
        self.assertIn('a', released_keys)

    def test_async_servo_loop_estop_releases_keys(self) -> None:
        """When actuator.stopped() flips True, run_once() releases all keys and returns None."""
        now = [10_000 * MS]
        act = FakeActuator()
        core = ThreatServoCore(ServoConfig(policy='fight', hz=30.0))
        loop = AsyncServoLoop(
            core=core,
            obs_fn=lambda: ServoObservation(
                now_ns=now[0],
                targets=(_center_target(yaw=0.0, pitch=0.0, hostile=True),),
                hostile_gate=True,
                safe_to_fire=True,
            ),
            actuator=act,
            units_per_degree=10.0,
            key_map={'fire': 'mouse_left', 'left': 'a', 'right': 'd'},
            clock=lambda: now[0],
        )

        loop.run_once()
        self.assertIn('mouse_left', act.held)

        act.set_stopped(True)
        res = loop.run_once()
        self.assertIsNone(res)
        self.assertEqual(act.held, set())
        self.assertEqual(loop.held_keys, frozenset())
        self.assertGreaterEqual(act.release_all_calls, 1)

    def test_async_servo_loop_background_thread_start_and_stop(self) -> None:
        """Background thread ticks cleanly at high frequency and releases all keys on stop()."""
        act = FakeActuator()
        core = ThreatServoCore(ServoConfig(policy='fight', hz=60.0))
        stepped = threading.Event()

        def on_cmd(_cmd: ServoCommand) -> None:
            stepped.set()

        loop = AsyncServoLoop(
            core=core,
            obs_fn=lambda: ServoObservation(
                now_ns=time.perf_counter_ns(),
                targets=(_center_target(yaw=0.0, pitch=0.0, hostile=True),),
                hostile_gate=True,
                safe_to_fire=True,
                side_open=(0.9, 0.1),
            ),
            actuator=act,
            units_per_degree=10.0,
            key_map={'fire': 'mouse_left', 'left': 'a', 'right': 'd'},
            on_command=on_cmd,
        )
        loop.start()
        try:
            self.assertTrue(stepped.wait(timeout=1.0), 'Background servo thread did not tick')
        finally:
            loop.stop()

        self.assertFalse(loop.running)
        self.assertEqual(act.held, set())
        self.assertEqual(loop.held_keys, frozenset())
        self.assertGreaterEqual(act.release_all_calls, 1)

    def test_run_threat_servo_bt_single_ownership_and_halt_release(self) -> None:
        """BT integration: servo_branch loads cleanly, tracks+fires in gameplay, releases on halt."""
        card = FakeCard({'enabled': True, 'policy': 'fight', 'hz': 30.0, 'inline': True})
        spec = servo_branch(card)
        self.assertIsNotNone(spec)

        reg = Registry()
        register_servo_leaves(reg)
        tree = load_tree(spec, reg)

        bb = Blackboard()
        act = FakeActuator()
        events: list[tuple[str, str, dict]] = []

        def emit(src: str, kind: str, data: Any) -> None:
            events.append((src, kind, dict(data)))

        t0 = 10_000 * MS
        bb.update({
            'belief': Belief(state='play', state_class='gameplay', since_ns=t0, version=1, confidence=0.95),
            'obs': Observation(frame_id=1, t_ns=t0, state='play', confidence=0.95, signals={
                'combat': True,
                'reticle_state': 'red',
            }),
            'targets': {
                't_ns': t0,
                'items': [{
                    'box': [0.45, 0.35, 0.55, 0.65],
                    'score': 0.95,
                    'yaw_deg': 1.5,
                    'pitch_deg': 0.0,
                    'label': 'person',
                    'hostile': True,
                }],
            },
            'view': {'t_ns': t0, 'frame_id': 1, 'grid': [[0.2] * 16 for _ in range(9)]},
            'front_blocked': False,
            'side_open_left': 0.85,
            'side_open_right': 0.20,
        })

        ctx1 = TickContext(bb=bb, snap=bb.snapshot(), now_ns=t0, actuator=act, emit=emit, services={'card': card})
        self.assertTrue(servo_active(ctx1))
        status = tree.tick(ctx1)
        self.assertEqual(status, R)
        self.assertIn('mouse_left', act.held)
        self.assertIn('a', act.held)
        self.assertTrue(any(k == 'servo_start' for _, k, _ in events))

        # Preempt via condition going False (combat ends -> ReactiveSequence halts RunThreatServo)
        t1 = t0 + 50 * MS
        bb.update({
            'obs': Observation(frame_id=2, t_ns=t1, state='play', confidence=0.95, signals={'combat': False}),
            'targets': {'t_ns': t1, 'items': []},
        })
        ctx2 = TickContext(bb=bb, snap=bb.snapshot(), now_ns=t1, actuator=act, emit=emit, services={'card': card})
        self.assertFalse(servo_active(ctx2))
        status2 = tree.tick(ctx2)
        self.assertEqual(status2, F)
        # Preemption releases all servo-owned keys without globally clobbering the preempting branch.
        self.assertEqual(act.held, set())
        self.assertTrue(any(k == 'servo_end' and d.get('reason') == 'halted' for _, k, d in events))

    def test_build_observation_generic_signals_and_ally_boxes(self) -> None:
        """Generic reticle_state='cyan' closes hostile_gate; ally_boxes converted to ally TargetBox."""
        t0 = 10_000 * MS
        bb = Blackboard()
        bb.update({
            'belief': Belief(state='play', state_class='gameplay', since_ns=t0, version=1, confidence=0.9),
            'obs': Observation(frame_id=1, t_ns=t0, state='play', confidence=0.9, signals={
                'combat': True,
                'reticle_state': 'cyan',
                'ally_boxes': [[0.46, 0.40, 0.54, 0.60]],
                'hit_direction_deg': -45.0,
            }),
            'targets': {
                't_ns': t0,
                'items': [{
                    'box': [0.45, 0.35, 0.55, 0.65],
                    'score': 0.9,
                    'yaw_deg': 0.0,
                    'pitch_deg': 0.0,
                    'label': 'person',
                    'hostile': True,
                }],
            },
        })
        obs = build_observation(bb.snapshot(), t0)
        self.assertFalse(obs.hostile_gate)
        self.assertEqual(obs.damage_bearing_deg, -45.0)
        self.assertTrue(any(t.ally for t in obs.targets))

    def test_zero_game_specific_imports(self) -> None:
        """Neither servo.py nor servo_leaves.py may import mission_* or game-specific modules."""
        qa_root = pathlib.Path(__file__).resolve().parents[1]
        for rel in ('control/servo.py', 'runtime/servo_leaves.py'):
            src = (qa_root / rel).read_text(encoding='utf-8')
            tree = ast.parse(src)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn('mission_', alias.name, f'{rel} imported {alias.name}')
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotIn('mission_', node.module, f'{rel} imported {node.module}')


if __name__ == '__main__':
    unittest.main()
