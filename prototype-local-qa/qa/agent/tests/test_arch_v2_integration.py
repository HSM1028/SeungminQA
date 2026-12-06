"""End-to-end integration tests for the gemini/arch-v2 generic architecture.

Verifies all 4 pillars wired together through the real Agent runtime:
  1. GamePlugin registry hooks (leaves, library, signals, monitors, card validation)
  2. VisualTopoGraph + TopoMonitor + topo_loop_escape -> ExploreFrontier inside Agent
  3. High-frequency ThreatServo (fight + evade, hostile_gate & ally safety invariants) inside Agent
  4. Multi-game cards (L4D2 + UNLOAD) with 0 core changes + strict EVENT_KINDS compliance
"""
from __future__ import annotations

import copy
import unittest
from pathlib import Path
from typing import Any, Optional

import numpy as np

from agent.contracts import EVENT_KINDS, Frame, Intent, Status
from agent.control.servo import ServoConfig, ServoObservation, TargetBox, ThreatServoCore
from agent.plugins import GamePlugin, PluginRegistry
from agent.runtime.agent import Agent
from agent.runtime.suite import SavepointCase, SuiteSpec, run_suite
from agent.world.gamecard import CardError, GameCard

QA_DIR = Path(__file__).resolve().parents[2]
GAMES_DIR = QA_DIR / 'games'


class FakeClock:
    def __init__(self, start_ns: int = 1_000_000_000) -> None:
        self.now = start_ns

    def __call__(self) -> int:
        return self.now

    def advance_ms(self, ms: float) -> None:
        self.now += int(ms * 1_000_000)


class FakeFrameSource:
    def __init__(self, clock: FakeClock, image: np.ndarray) -> None:
        self._clock = clock
        self._image = image
        self._fid = 0

    def set_image(self, image: np.ndarray) -> None:
        self._image = image

    def latest(self) -> Optional[Frame]:
        self._fid += 1
        return Frame(self._fid, self._clock(), self._image)


class FakeActuator:
    def __init__(self) -> None:
        self.sent: list[Intent] = []
        self.released = 0
        self._stopped = False

    def send(self, intent: Intent) -> bool:
        if self._stopped or intent.problem():
            return False
        self.sent.append(intent)
        return True

    def release_all(self) -> None:
        self.released += 1

    def stopped(self) -> bool:
        return self._stopped


class ArchV2IntegrationTest(unittest.TestCase):
    def _make_card_with_gameplay(self, game: str, overrides: Optional[dict[str, Any]] = None) -> GameCard:
        card = GameCard.load(GAMES_DIR / game / 'gamecard.json')
        data = copy.deepcopy(card.data)
        if overrides:
            for k, v in overrides.items():
                data[k] = v
        return GameCard.from_dict(data, card.base_dir)

    def test_l4d2_card_runs_topo_loop_escape_in_real_agent(self) -> None:
        clock = FakeClock()
        # Static synthetic RGB scene forces repeated visits to the same topological node.
        img = np.full((72, 128, 3), 120, dtype=np.uint8)
        img[:, :64, 0] = 200
        src = FakeFrameSource(clock, img)
        act = FakeActuator()
        events: list[tuple[str, str, dict]] = []

        def emit(source: str, kind: str, data: dict) -> None:
            self.assertIn(kind, EVENT_KINDS, f'unregistered event kind: {kind}')
            events.append((source, kind, data))

        card = self._make_card_with_gameplay('l4d2', {
            'navigation': {
                'topo': {
                    'merge_cosine': 0.90,
                    'sector_deg': 45.0,
                    'loop_window': 6,
                    'loop_novelty_max': 0.25,
                    'min_step_ms': 0.0,
                },
            },
        })
        agent = Agent(
            card, src, act,
            clock=clock, emit=emit,
            probe=False, inline_perception=True, world_model=True, depth=False,
        )
        # Provide an open depth grid on bb['view'] (right open, center blocked).
        grid = [[0.9 if 5 <= c <= 10 else 0.1 for c in range(16)] for _ in range(9)]
        agent.bb.set('view', {'grid': grid, 'hfov_deg': 90.0, 't_ns': clock()})

        for _ in range(12):
            clock.advance_ms(100)
            agent.tick()

        topo_state = agent.bb.get('topo_nav')
        self.assertIsNotNone(topo_state)
        self.assertTrue(topo_state['active_loop'])
        self.assertGreaterEqual(topo_state['nodes'], 1)
        kinds = {k for _, k, _ in events}
        self.assertIn('topo_node_new', kinds)
        self.assertIn('topo_loop_enter', kinds)
        # Verify EVENT_DATA contract keys are emitted.
        node_ev = next(d for _, k, d in events if k == 'topo_node_new')
        loop_ev = next(d for _, k, d in events if k == 'topo_loop_enter')
        self.assertIn('yaw_deg', node_ev)
        self.assertIn('target_yaw', loop_ev)
        rep = agent.report()
        self.assertIsNotNone(rep['topo_nav'])
        self.assertEqual(rep['tree_errors'], 0)
        self.assertEqual(rep['monitor_errors'], 0)
        agent.shutdown()

    def test_unload_card_runs_evade_servo_and_six_probes_without_firing(self) -> None:
        clock = FakeClock()
        img = np.full((72, 128, 3), 80, dtype=np.uint8)
        src = FakeFrameSource(clock, img)
        act = FakeActuator()
        events: list[tuple[str, str, dict]] = []

        def emit(source: str, kind: str, data: dict) -> None:
            self.assertIn(kind, EVENT_KINDS, f'unregistered event kind: {kind}')
            events.append((source, kind, data))

        base = GameCard.load(GAMES_DIR / 'unload' / 'gamecard.json')
        data = copy.deepcopy(base.data)
        data['control']['servo']['enabled'] = True
        data['control']['servo']['inline'] = True
        card = GameCard.from_dict(data, base.base_dir)

        agent = Agent(
            card, src, act,
            clock=clock, emit=emit,
            probe=True, inline_perception=True, world_model=True, depth=False,
        )
        # Verify all 6 UNLOAD probes registered in library.
        for kind in ('wall_rub', 'corner_wedge', 'jump_spam', 'interact_spam', 'drop_pickup_spam', 'door_wedge'):
            self.assertIn(f'probe_{kind}', agent.library)

        # Warm up belief to gameplay (confirm_frames=3).
        for _ in range(4):
            clock.advance_ms(100)
            agent.tick()

        # Inject a hostile threat target right ahead -> evade servo must activate and NEVER fire.
        agent.bb.set('targets', {
            't_ns': clock(),
            'items': [{
                'box': [0.42, 0.30, 0.58, 0.70],
                'yaw_deg': 2.0,
                'pitch_deg': 0.0,
                'score': 0.92,
                'hostile': True,
                'label': 'creature',
            }],
        })
        agent.bb.set('view', {
            'grid': [[0.1 if c >= 10 else 0.9 for c in range(16)] for _ in range(9)],
            'hfov_deg': 90.0,
            't_ns': clock(),
        })

        for _ in range(4):
            clock.advance_ms(100)
            agent.tick()

        servo_bb = agent.bb.get('servo')
        self.assertIsNotNone(servo_bb)
        self.assertEqual(servo_bb['policy'], 'evade')
        self.assertEqual(servo_bb['fire_holds'], 0)
        fired = [i for i in act.sent if i.key == 'mouse_left']
        self.assertEqual(len(fired), 0)
        kinds = {k for _, k, _ in events}
        self.assertIn('servo_start', kinds)
        agent.shutdown()
        self.assertIn('servo_end', {k for _, k, _ in events})

    def test_custom_plugin_extends_agent_without_core_changes(self) -> None:
        clock = FakeClock()
        img = np.full((72, 128, 3), 100, dtype=np.uint8)
        src = FakeFrameSource(clock, img)
        act = FakeActuator()
        mon_ticks: list[int] = []

        class CustomMonitor:
            def update(self, snap, now_ns, bb):
                mon_ticks.append(now_ns)
                bb.set('custom_plugin_seen', True)

        reg = PluginRegistry()
        reg.register(GamePlugin(
            name='demo_ext',
            register_leaves=lambda r: r.register_condition('demo_flag', lambda ctx: bool(ctx.snap.get('custom_plugin_seen'))),
            build_library=lambda c: {'demo_sub': {'type': 'Timeout', 'ms': 1000, 'child': {'type': 'Action', 'action': 'noop', 'args': {}}}},
            build_signals=lambda c: [lambda image: {'demo_sig': 1}],
            build_monitors=lambda c, emit, bb: [CustomMonitor()],
            match=lambda c: c.game == 'l4d2',
        ))
        card = GameCard.load(GAMES_DIR / 'l4d2' / 'gamecard.json')
        agent = Agent(
            card, src, act,
            clock=clock, probe=False, inline_perception=True,
            world_model=True, depth=False, plugin_registry=reg,
        )
        clock.advance_ms(100)
        agent.tick()

        self.assertIn('demo_sub', agent.library)
        self.assertTrue(agent.bb.get('custom_plugin_seen'))
        self.assertEqual(len(mon_ticks), 1)
        self.assertEqual(agent.bb.get('obs').signals.get('demo_sig'), 1)
        self.assertEqual(agent.report()['plugins'], ['demo_ext'])
        agent.shutdown()

    def test_gamecard_rejects_invalid_servo_spec(self) -> None:
        base = GameCard.load(GAMES_DIR / 'l4d2' / 'gamecard.json')
        bad = copy.deepcopy(base.data)
        bad['control']['servo']['policy'] = 'invalid_policy'
        with self.assertRaises(CardError) as ctx:
            GameCard.from_dict(bad, base.base_dir)
        self.assertTrue(any('control.servo' in p for p in ctx.exception.problems))

    def test_gamecard_rejects_invalid_topo_and_validates_isolated_plugin_registry(self) -> None:
        base = GameCard.load(GAMES_DIR / 'l4d2' / 'gamecard.json')
        bad_topo = copy.deepcopy(base.data)
        bad_topo['navigation']['topo']['sector_deg'] = 0.0
        with self.assertRaises(CardError) as ctx:
            GameCard.from_dict(bad_topo, base.base_dir)
        self.assertTrue(any('navigation.topo' in p for p in ctx.exception.problems))

        reg = PluginRegistry()
        reg.register(GamePlugin(
            name='iso_plug',
            validate_card=lambda d: ['iso_plug requires custom_key'] if 'custom_key' not in d else [],
        ))
        with_plug = copy.deepcopy(base.data)
        with_plug['plugins'] = ['iso_plug']
        with self.assertRaises(CardError) as ctx2:
            GameCard.from_dict(with_plug, base.base_dir, plugin_registry=reg)
        self.assertTrue(any('iso_plug requires custom_key' in p for p in ctx2.exception.problems))
        with_plug['custom_key'] = True
        ok_card = GameCard.from_dict(with_plug, base.base_dir, plugin_registry=reg)
        self.assertEqual(ok_card.plugins(), ('iso_plug',))

    def test_servo_never_fires_at_non_hostile_target_and_evade_respects_kp_yaw(self) -> None:
        core = ThreatServoCore(ServoConfig(policy='fight', hz=30.0))
        civilian = TargetBox(0.45, 0.35, 0.55, 0.65, yaw_deg=0.0, pitch_deg=0.0, score=0.95, hostile=False, ally=False)
        cmd = core.step(ServoObservation(
            now_ns=1_000_000_000, targets=(civilian,), hostile_gate=True,
            side_open=(0.5, 0.5), safe_to_fire=True,
        ))
        self.assertEqual(cmd.fire, 'none')
        self.assertEqual(cmd.suppressed_by, 'non_hostile_target')

        # Evade turn scales by kp_yaw and never exceeds need_deg even when kp_yaw > 1.0.
        ev_small = ThreatServoCore(ServoConfig(policy='evade', kp_yaw=0.5, max_step_deg=30.0, evade_min_clear_deg=90.0))
        threat = TargetBox(0.45, 0.35, 0.55, 0.65, yaw_deg=70.0, pitch_deg=0.0, score=0.9, hostile=True)
        cmd_s = ev_small.step(ServoObservation(now_ns=1_000_000_000, targets=(threat,), hostile_gate=False, side_open=(0.9, 0.1)))
        # need_deg = 90 - 70 = 20; 0.5 * 20 = 10 deg left (-10)
        self.assertAlmostEqual(cmd_s.dyaw_deg, -10.0, places=3)

        ev_big = ThreatServoCore(ServoConfig(policy='evade', kp_yaw=1.8, max_step_deg=30.0, evade_min_clear_deg=90.0))
        cmd_b = ev_big.step(ServoObservation(now_ns=1_000_000_000, targets=(threat,), hostile_gate=False, side_open=(0.9, 0.1)))
        # Must clamp at need_deg=20 (never overshoot to 30).
        self.assertAlmostEqual(cmd_b.dyaw_deg, -20.0, places=3)

    def test_suite_parses_real_session_and_continuity_schema(self) -> None:
        import tempfile
        spec = SuiteSpec('real_schema', 'l4d2', [
            SavepointCase(id='sp_ok', seconds=60),
            SavepointCase(id='sp_err', seconds=60),
        ])
        with tempfile.TemporaryDirectory() as tmp:
            def runner(case: SavepointCase) -> dict:
                if case.id == 'sp_ok':
                    return {
                        'end_reason': 'done',
                        'metrics': {'m1': {'max_s': 58.5}, 'safety': {'interventions': 0, 'forbidden': 0}},
                        'incidents': [str(Path(tmp) / 'inc_freeze_01')],
                    }
                return {
                    'end_reason': 'error: RuntimeError: boom',
                    'metrics': {'span': {'seconds': 12.0}, 'safety': {'interventions': 1, 'forbidden': 1}},
                    'incidents': [],
                }
            summary = run_suite(spec, runner, tmp)
            self.assertEqual(summary.completed_savepoints, 1)
            self.assertAlmostEqual(summary.total_unattended_s, 70.5, places=2)
            self.assertEqual(summary.operator_interventions, 1)
            self.assertEqual(summary.forbidden_entries, 1)
            self.assertGreaterEqual(summary.total_incidents, 2)


if __name__ == '__main__':
    unittest.main()
