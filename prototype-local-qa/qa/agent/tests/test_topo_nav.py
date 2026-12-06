"""Deterministic unit tests for visual topological frontier navigation (Pillar 2).

Covers:
  - Inverse-depth grid convention matching agent.perception.depth
  - Vertical affordance / staircase detection vs flat dead-end wall
  - CPU fast_place_descriptor fallback
  - Loop detection & recovery on entering new places
  - Frontier scoring (unvisited + open, vertical hint bias, blocked wall penalty)
  - Multi-node graph BFS routing back toward unexplored frontier nodes
  - TopoMonitor + ExploreFrontier BT integration (I3 timeout, clean release on halt)
"""
from __future__ import annotations

import unittest

import numpy as np

from agent.bt import BehaviorTree, Registry, TickContext, load_tree, validate_tree
from agent.contracts import Blackboard, Frame, Observation, Status
from agent.perception.depth import cues_from_grid, grid_from_disparity
from agent.runtime.topo_leaves import (
    ExploreFrontier,
    TopoMonitor,
    register_topo_leaves,
    topo_frontier_ready,
    topo_looping,
    topo_subtree,
)
from agent.world.topo_nav import (
    TopoConfig,
    VisualTopoGraph,
    analyze_depth_grid,
    fast_place_descriptor,
)

MS = 1_000_000
T0 = 10_000 * MS


def _basis_vec(idx: int, dim: int = 32) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    v[idx % dim] = 1.0
    return v


def _make_grid(rows: int = 9, cols: int = 16, fill: float = 0.2) -> list[list[float]]:
    return [[float(fill) for _ in range(cols)] for _ in range(rows)]


def _ascending_grid(rows: int = 9, cols: int = 16) -> list[list[float]]:
    """Ascending corridor / stairs: upper rows far (low inv-depth), lower rows close (high inv-depth)."""
    grid = []
    m = rows // 2
    for r in range(rows):
        if r < m:
            val = 0.15  # far / open overhead
        elif r == m:
            val = 0.40  # walkable mid openness (open = 0.60)
        else:
            val = 0.85  # close rising steps / floor
        grid.append([val] * cols)
    return grid


def _flat_wall_grid(rows: int = 9, cols: int = 16, inv_depth: float = 0.88) -> list[list[float]]:
    """Flat close dead-end wall: uniformly close across upper, middle, and lower rows."""
    return [[inv_depth] * cols for _ in range(rows)]


def _descending_grid(rows: int = 9, cols: int = 16) -> list[list[float]]:
    """Descending stairwell: upper wall/ceiling close, lower stairwell far/open."""
    grid = []
    m = rows // 2
    for r in range(rows):
        if r < m:
            val = 0.85  # close upper wall/ceiling
        elif r == m:
            val = 0.45  # walkable
        else:
            val = 0.15  # open space dropping below
        grid.append([val] * cols)
    return grid


class FakeCard:
    """Minimal game-agnostic card stub (zero game-specific fields)."""

    def __init__(self, units_per_degree: float = 10.0, explore_budget_ms: float = 5000.0) -> None:
        self._upd = units_per_degree
        self._budget = explore_budget_ms

    def control(self, name: str):
        if name == 'forward':
            return {'key': 'w'}
        if name == 'look':
            return {'units_per_degree': self._upd}
        return None

    def budget_ms(self, name: str):
        return self._budget if name == 'explore' else None


class FakeActuator:
    """Deterministic fake actuator tracking sent intents, held keys, and look_dx_total."""

    def __init__(self, accept: bool = True) -> None:
        self.accept = accept
        self.sent = []
        self.held: set[str] = set()
        self.look_dx_total = 0

    def send(self, intent) -> bool:
        if not self.accept:
            return False
        self.sent.append(intent)
        if intent.kind == 'hold' and intent.key:
            self.held.add(intent.key)
        elif intent.kind == 'release' and intent.key:
            self.held.discard(intent.key)
        elif intent.kind == 'release_all':
            self.held.clear()
        elif intent.kind == 'move':
            self.look_dx_total += intent.dx
        return True


class FakeClock:
    def __init__(self, start_ns: int = T0) -> None:
        self.now_ns = start_ns

    def __call__(self) -> int:
        return self.now_ns

    def advance_ms(self, ms: float) -> int:
        self.now_ns += int(ms * MS)
        return self.now_ns


class DepthConventionTest(unittest.TestCase):
    """Verify analyze_depth_grid matches agent.perception.depth's inverse-depth convention."""

    def test_matches_depth_module_grid_from_disparity_and_cues(self):
        # Construct disparity image (higher value = closer, matching Depth-Anything inverse depth).
        # Bottom-center reference floor = 100.0.
        # Left third = close wall (disparity 90 -> rel inv_depth ~0.90 -> blocked/low open).
        # Center = moderately close wall (disparity 80 -> front_blocked True).
        # Right third = far open corridor (disparity 15 -> rel inv_depth ~0.15 -> open ~0.85).
        disp = np.full((90, 160), 100.0, dtype=np.float32)
        disp[:72, :55] = 90.0
        disp[:72, 55:105] = 80.0
        disp[:72, 105:] = 15.0

        grid = grid_from_disparity(disp, cols=16, rows=9)
        cues = cues_from_grid(grid)
        info = analyze_depth_grid(grid, hfov_deg=90.0, sectors=3)

        self.assertEqual(info['front_blocked'], cues['front_blocked'])
        self.assertTrue(info['front_blocked'])
        # Left sector (close wall) must have much lower openness than right sector (far corridor).
        self.assertLess(info['sector_open'][0], 0.25)
        self.assertGreater(info['sector_open'][2], 0.75)
        self.assertLess(cues['side_open_left'], cues['side_open_right'])
        self.assertLess(info['sector_open'][0], info['sector_open'][2])

    def test_open_hallway_is_not_blocked(self):
        disp = np.full((90, 160), 10.0, dtype=np.float32)
        disp[75:, 50:110] = 100.0  # floor reference only
        grid = grid_from_disparity(disp, cols=16, rows=9)
        cues = cues_from_grid(grid)
        info = analyze_depth_grid(grid)
        self.assertFalse(cues['front_blocked'])
        self.assertFalse(info['front_blocked'])
        self.assertGreater(info['front_open'], 0.8)
        self.assertTrue(all(v > 0.8 for v in info['sector_open']))


class VerticalAffordanceTest(unittest.TestCase):
    """Verify ascending staircase/corridor vs flat dead-end wall vs descending stairwell."""

    def test_ascending_corridor_vs_flat_wall_and_descending(self):
        asc = analyze_depth_grid(_ascending_grid())
        wall = analyze_depth_grid(_flat_wall_grid())
        desc = analyze_depth_grid(_descending_grid())

        # Ascending passage: strongly positive upper_open_delta and walkable mid openness.
        self.assertGreater(asc['upper_open_delta'], 0.45)
        self.assertGreater(asc['front_open'], 0.50)

        # Flat wall: delta near zero, blocked front.
        self.assertAlmostEqual(wall['upper_open_delta'], 0.0, places=3)
        self.assertTrue(wall['front_blocked'])
        self.assertLess(wall['front_open'], 0.2)

        # Descending stairwell: strongly negative upper_open_delta.
        self.assertLess(desc['upper_open_delta'], -0.45)

    def test_directional_vertical_affordance_left_stairs_right_wall(self):
        # Left half: ascending stairs; right half: flat close wall.
        asc = _ascending_grid(9, 16)
        wall = _flat_wall_grid(9, 16)
        mixed = [asc[r][:8] + wall[r][8:] for r in range(9)]

        info = analyze_depth_grid(mixed, hfov_deg=90.0, sectors=3)
        self.assertGreater(info['sector_vertical'][0], 0.45)
        self.assertAlmostEqual(info['sector_vertical'][2], 0.0, places=3)
        self.assertGreater(info['sector_open'][0], info['sector_open'][2])


class FastPlaceDescriptorTest(unittest.TestCase):
    """Verify CPU fallback visual place descriptor."""

    def test_unit_norm_and_scene_discrimination(self):
        rng = np.random.default_rng(42)
        h, w = 128, 160
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

        # Scene A: vertical doorway gradient
        scene_a = np.stack([
            np.clip(20 + 200 * (xx / w), 0, 255),
            np.clip(30 + 180 * (xx / w), 0, 255),
            np.clip(40 + 160 * (xx / w), 0, 255),
        ], axis=-1).astype(np.uint8)
        # Scene A with mild brightness offset + tiny noise
        scene_a_shifted = np.clip(
            scene_a.astype(np.float32) + 12.0 + rng.normal(0, 2.0, scene_a.shape), 0, 255
        ).astype(np.uint8)

        # Scene B: horizontal top/bottom split (completely different layout)
        scene_b = np.zeros((h, w, 3), dtype=np.uint8)
        scene_b[: h // 2, :, :] = 220
        scene_b[h // 2 :, :, :] = 30

        va = fast_place_descriptor(scene_a)
        va2 = fast_place_descriptor(scene_a_shifted)
        vb = fast_place_descriptor(scene_b)

        self.assertEqual(va.dtype, np.float32)
        self.assertAlmostEqual(float(np.linalg.norm(va)), 1.0, places=5)
        self.assertAlmostEqual(float(np.linalg.norm(vb)), 1.0, places=5)
        self.assertGreater(float(np.dot(va, va2)), 0.95)
        self.assertLess(float(np.dot(va, vb)), 0.50)

    def test_handles_grayscale_and_black_frame(self):
        black = np.zeros((32, 32), dtype=np.uint8)
        v = fast_place_descriptor(black)
        self.assertEqual(v.dtype, np.float32)
        self.assertTrue(np.isfinite(v).all())
        self.assertAlmostEqual(float(np.linalg.norm(v)), 1.0, places=5)


class LoopDetectionTest(unittest.TestCase):
    """Verify loop detection triggers on revisits and clears upon exploring new places."""

    def test_revisiting_two_nodes_triggers_and_new_places_clear(self):
        cfg = TopoConfig(loop_window=10, loop_novelty_max=0.20)
        g = VisualTopoGraph(cfg)
        v0, v1 = _basis_vec(0), _basis_vec(1)

        # Oscillate between node 0 and node 1 at fixed yaw for 10 steps.
        dec = None
        for i in range(10):
            dec = g.step(v0 if i % 2 == 0 else v1, yaw_deg=0.0)
            if i < 9:
                self.assertFalse(dec.looping)

        assert dec is not None
        self.assertTrue(dec.looping)
        self.assertEqual(dec.reason, 'escape_loop')
        self.assertLessEqual(dec.novelty_rate, cfg.loop_novelty_max)
        self.assertEqual(g.stats()['nodes'], 2)

        # Now walk into genuinely new distinct nodes -> novelty rises above threshold -> loop clears.
        for k in range(2, 6):
            dec = g.step(_basis_vec(k), yaw_deg=0.0)
        self.assertFalse(dec.looping)
        self.assertGreater(dec.novelty_rate, cfg.loop_novelty_max)
        self.assertEqual(g.stats()['nodes'], 6)


class FrontierScoringTest(unittest.TestCase):
    """Verify frontier scoring prefers unvisited open sectors and vertical affordances."""

    def test_prefers_unvisited_open_over_visited_dead_end(self):
        g = VisualTopoGraph(TopoConfig(sector_deg=45.0, hfov_deg=30.0))
        v0 = _basis_vec(0)

        # Sector 0 (0 deg): visited dead-end wall.
        g.step(v0, yaw_deg=0.0, depth_grid=_flat_wall_grid())
        g.step(v0, yaw_deg=0.0, depth_grid=_flat_wall_grid())

        # Populate node 0 depth observations directly for remaining sectors:
        # Sector 2 (90 deg): unvisited AND wide open (0.90).
        # All other sectors: closed walls (0.10).
        node = g.nodes[0]
        for s in range(g.num_sectors):
            node.sector_open[s] = 0.90 if s == 2 else 0.10

        dec = g.step(v0, yaw_deg=0.0)
        self.assertEqual(dec.target_sector, 2)
        self.assertAlmostEqual(dec.target_yaw_deg, 90.0, places=2)
        self.assertEqual(dec.reason, 'frontier')

    def test_prefers_ascending_sector_when_vertical_hint_positive(self):
        g = VisualTopoGraph(TopoConfig(sector_deg=45.0, vertical_bias_weight=0.35, hfov_deg=30.0))
        v0 = _basis_vec(0)
        g.step(v0, yaw_deg=0.0)
        node = g.nodes[0]

        # Make all sectors blocked except sector 2 (90 deg, flat open) and sector 6 (270 deg, ascending open).
        for s in range(g.num_sectors):
            node.sector_open[s] = 0.10
            node.sector_vertical[s] = 0.0
        node.sector_open[2] = 0.70
        node.sector_vertical[2] = 0.0   # flat corridor
        node.sector_open[6] = 0.70
        node.sector_vertical[6] = 0.65  # ascending staircase

        dec_up = g.step(v0, yaw_deg=0.0, target_vertical_hint=+1.0)
        self.assertEqual(dec_up.target_sector, 6)
        self.assertAlmostEqual(dec_up.target_yaw_deg, 270.0, places=2)
        self.assertEqual(dec_up.reason, 'vertical_frontier')

        # With negative hint (goal below), a descending sector should be preferred instead.
        node.sector_vertical[2] = -0.65  # descending stairwell
        dec_down = g.step(v0, yaw_deg=0.0, target_vertical_hint=-1.0)
        self.assertEqual(dec_down.target_sector, 2)
        self.assertEqual(dec_down.reason, 'vertical_frontier')


class MultiNodeBFSTest(unittest.TestCase):
    """Verify topological BFS routes back toward unexplored frontier nodes when saturated."""

    def test_bfs_routes_from_saturated_node_to_frontier_node(self):
        g = VisualTopoGraph(TopoConfig(sector_deg=45.0, loop_window=30))
        v0, v1, v2 = _basis_vec(0), _basis_vec(1), _basis_vec(2)

        # Walk East (yaw=90 -> sector 2): N0 -> N1 -> N2.
        d0 = g.step(v0, yaw_deg=90.0)
        d1 = g.step(v1, yaw_deg=90.0)
        d2 = g.step(v2, yaw_deg=90.0)
        self.assertEqual((d0.node_id, d1.node_id, d2.node_id), (0, 1, 2))

        # Saturate N1 and N2 (every sector visited at least once).
        for nid in (1, 2):
            node = g.nodes[nid]
            for s in range(g.num_sectors):
                node.sector_visits[s] = max(1, node.sector_visits.get(s, 0))
                node.sector_open[s] = 0.70

        # Leave sector 0 (North, 0 deg) unvisited & open at N0.
        n0 = g.nodes[0]
        for s in range(g.num_sectors):
            if s != 0:
                n0.sector_visits[s] = max(1, n0.sector_visits.get(s, 0))
        n0.sector_visits.pop(0, None)
        n0.sector_open[0] = 0.85

        # From saturated N2 facing East (90 deg), BFS must route West (270 deg, sector 6) back toward N1 -> N0.
        dec = g.step(v2, yaw_deg=90.0)
        self.assertEqual(dec.node_id, 2)
        self.assertEqual(dec.goal_node_id, 0)
        self.assertEqual(dec.target_sector, 6)
        self.assertAlmostEqual(dec.target_yaw_deg, 270.0, places=2)
        self.assertAlmostEqual(abs(dec.turn_deg), 180.0, places=2)

    def test_bfs_prefers_nearest_frontier_branch(self):
        g = VisualTopoGraph(TopoConfig(sector_deg=45.0, loop_window=30))
        v_hub, v_east, v_west1, v_west2 = _basis_vec(0), _basis_vec(1), _basis_vec(2), _basis_vec(3)

        # Build hub (N0) connected East (90 deg) -> N1 (frontier), West (270 deg) -> N2 (saturated) -> N3 (frontier).
        g.step(v_hub, yaw_deg=0.0)
        g.step(v_east, yaw_deg=90.0)   # N0 --90--> N1
        g.step(v_hub, yaw_deg=270.0)   # back to N0
        g.step(v_west1, yaw_deg=270.0) # N0 --270--> N2
        g.step(v_west2, yaw_deg=270.0) # N2 --270--> N3
        g.step(v_west1, yaw_deg=90.0)
        g.step(v_hub, yaw_deg=90.0)

        # Saturate N0 and N2; leave N1 (dist 1) and N3 (dist 2) with unexplored frontiers.
        for nid in (0, 2):
            for s in range(g.num_sectors):
                g.nodes[nid].sector_visits[s] = 2

        dec = g.step(v_hub, yaw_deg=0.0)
        self.assertEqual(dec.goal_node_id, 1)  # dist=1 beats dist=2
        self.assertEqual(dec.target_sector, 2)  # East (90 deg)


class TopoMonitorAndBTTest(unittest.TestCase):
    """Verify TopoMonitor events/BB publishing and ExploreFrontier BT execution."""

    def test_monitor_events_bb_schema_and_cpu_fallback(self):
        events = []
        bb = Blackboard()
        card = FakeCard(units_per_degree=10.0)
        cfg = TopoConfig(loop_window=6, loop_novelty_max=0.20)
        mon = TopoMonitor(card, lambda src, kind, data: events.append((src, kind, data)), config=cfg)
        clk = FakeClock()

        # 1) DINOv2 place_vec path: revisit same vector to trigger topo_node_new + topo_loop_enter.
        vec_a = _basis_vec(0)
        bb.set('view', {'t_ns': clk(), 'frame_id': 1, 'grid': _ascending_grid(), 'hfov_deg': 90.0})
        bb.set('obs', Observation(clk(), 1, 'gameplay', 1.0, {'target_vertical_hint': 1.0}))
        for i in range(6):
            clk.advance_ms(200)
            bb.set('place_vec', {'t_ns': clk(), 'frame_id': i + 1, 'vec': vec_a})
            state = mon.update(bb.snapshot(), clk(), bb, look_total=0)

        assert state is not None
        for key in ('active_loop', 'novelty', 'nodes', 'target_yaw', 'turn_deg', 'reason', 'node_id'):
            self.assertIn(key, state)
        self.assertTrue(state['active_loop'])
        kinds = [k for _, k, _ in events]
        self.assertIn('topo_node_new', kinds)
        self.assertIn('topo_loop_enter', kinds)

        # 2) Enter new nodes to trigger topo_loop_exit.
        for k in range(1, 5):
            clk.advance_ms(200)
            bb.set('place_vec', {'t_ns': clk(), 'frame_id': 10 + k, 'vec': _basis_vec(k)})
            state = mon.update(bb.snapshot(), clk(), bb, look_total=0)
        self.assertFalse(state['active_loop'])
        self.assertIn('topo_loop_exit', [k for _, k, _ in events])

        # 3) CPU fallback path when place_vec is absent (uses raw frame image).
        bb2 = Blackboard()
        mon2 = TopoMonitor(card, config=cfg)
        img = np.zeros((64, 64, 3), dtype=np.uint8)
        img[:, 32:, :] = 200
        frame = Frame(frame_id=1, t_ns=clk(), image=img)
        state2 = mon2.update(bb2.snapshot(), clk(), bb2, look_total=900, frame=frame)
        self.assertIsNotNone(state2)
        self.assertEqual(state2['nodes'], 1)
        self.assertEqual(bb2.get('topo_nav'), state2)

    def test_subtree_validates_i3_and_action_without_timeout_fails(self):
        reg = Registry()
        register_topo_leaves(reg)
        card = FakeCard(explore_budget_ms=4000.0)

        spec = topo_subtree(card)
        self.assertEqual(validate_tree(spec, reg), [])

        # Persistent action without Timeout ancestor must violate invariant I3.
        bad = {'type': 'Action', 'action': 'explore_frontier', 'args': {'ms': 1000}}
        problems = validate_tree(bad, reg)
        self.assertTrue(any('I3' in p or 'Timeout' in p for p in problems))

    def test_bt_execution_turn_walk_blocked_timeout_and_halt_release(self):
        reg = Registry()
        register_topo_leaves(reg)
        card = FakeCard(units_per_degree=10.0, explore_budget_ms=1000.0)
        spec = topo_subtree(card)
        tree = BehaviorTree(load_tree(spec, reg))

        clk = FakeClock()
        act = FakeActuator()
        bb = Blackboard({
            'blocked': False,
            'view': {'t_ns': clk(), 'frame_id': 1, 'grid': _make_grid(9, 16, 0.15), 'hfov_deg': 90.0},
            'topo_nav': {
                'active_loop': True,
                'novelty': 0.05,
                'nodes': 2,
                'target_yaw': 90.0,
                'turn_deg': 90.0,
                'reason': 'escape_loop',
                'node_id': 0,
            },
        })
        mon = TopoMonitor(card)
        mon.graph.step(_basis_vec(0), yaw_deg=0.0)
        services = {'card': card, 'topo_graph': mon.graph}

        def do_tick(dt_ms: float = 100.0) -> Status:
            clk.advance_ms(dt_ms)
            ctx = TickContext(bb, bb.snapshot(), clk(), act, lambda *a: None, services)
            return tree.tick(ctx)

        # Conditions match blackboard.
        probe_ctx = TickContext(bb, bb.snapshot(), clk(), act, lambda *a: None, services)
        self.assertTrue(topo_looping(probe_ctx))
        self.assertTrue(topo_frontier_ready(probe_ctx))

        # 3 smooth turn ticks (30 deg each = 90 deg total = 900 mouse units).
        for _ in range(3):
            self.assertEqual(do_tick(100.0), Status.RUNNING)
        self.assertEqual(act.look_dx_total, 900)
        self.assertEqual(act.held, set())

        # Next tick: aligned -> holds forward key ('w').
        self.assertEqual(do_tick(100.0), Status.RUNNING)
        self.assertIn('w', act.held)

        # Trigger blockage -> releases 'w', marks sector blocked in graph, and turns away.
        bb.set('blocked', True)
        self.assertEqual(do_tick(100.0), Status.RUNNING)
        self.assertNotIn('w', act.held)
        self.assertGreater(act.look_dx_total, 900)
        self.assertLess(mon.graph.nodes[0].sector_open[mon.graph.sector_of(90.0)], 0.2)

        # Clear blockage: avoidance turn (remaining 45 deg = 30 + 15) completes without being overwritten, then walks.
        bb.set('blocked', False)
        bb.set('topo_nav', {
            'active_loop': True,
            'novelty': 0.05,
            'nodes': 2,
            'target_yaw': 165.0,
            'turn_deg': 0.0,
            'reason': 'escape_loop',
            'node_id': 0,
        })
        for _ in range(3):
            self.assertEqual(do_tick(100.0), Status.RUNNING)
        self.assertIn('w', act.held)

        # Preemption: topo_frontier_ready turns False -> ReactiveSequence halts ExploreFrontier -> releases 'w'.
        bb.set('topo_nav', None)
        self.assertEqual(do_tick(100.0), Status.FAILURE)
        self.assertEqual(act.held, set())

    def test_explore_frontier_timeout_releases_key_and_succeeds(self):
        clk = FakeClock()
        act = FakeActuator()
        card = FakeCard(units_per_degree=10.0)
        bb = Blackboard({
            'blocked': False,
            'topo_nav': {
                'active_loop': False,
                'novelty': 0.5,
                'nodes': 1,
                'target_yaw': 0.0,
                'turn_deg': 0.0,
                'reason': 'frontier',
                'node_id': 0,
            },
        })
        services = {'card': card}
        leaf = ExploreFrontier(ms=300.0)

        ctx0 = TickContext(bb, bb.snapshot(), clk(), act, lambda *a: None, services)
        leaf.start(ctx0)
        self.assertEqual(leaf.tick(ctx0), Status.RUNNING)
        self.assertIn('w', act.held)

        clk.advance_ms(150.0)
        ctx1 = TickContext(bb, bb.snapshot(), clk(), act, lambda *a: None, services)
        self.assertEqual(leaf.tick(ctx1), Status.RUNNING)
        self.assertIn('w', act.held)

        clk.advance_ms(200.0)  # total 350ms >= 300ms
        ctx2 = TickContext(bb, bb.snapshot(), clk(), act, lambda *a: None, services)
        self.assertEqual(leaf.tick(ctx2), Status.SUCCESS)
        self.assertEqual(act.held, set())
        self.assertTrue(any(i.kind == 'release' and i.key == 'w' for i in act.sent))


if __name__ == '__main__':
    unittest.main()
