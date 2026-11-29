"""화면 탐색 연결 시험. 카드의 map.explorer가 visual일 때만 새 지각(신호·깊이)과 새 탐색 잎이 조립되는지 본다.
가상 게임과 가짜 깊이 지각만 쓴다(torch 없이 돈다)."""
import json
import threading
import unittest

from agent.bt import validate_tree
from agent.contracts import EVENT_DATA
from agent.perception.depth import DepthPerception
from agent.runtime import trees
from agent.runtime.agent import Agent
from agent.tests.simgame import FakeClock, SimGame, sim_card
from agent.timeline.bus import TimelineBus
from agent.world.gamecard import GameCard
from agent.world.spatial import OPEN_MIN


class NoText:
    def read(self, image) -> str:
        return ''


class FakeDepth:
    """깊이 지각 대역. step()이 블랙보드 view를 쓰고 start·stop 부른 횟수를 센다."""

    def __init__(self, clock: FakeClock, strips=None) -> None:
        self.clock = clock
        self.strips = strips if strips is not None else [0.9] * 16
        self.bb = None
        self.available = True
        self.started = 0
        self.stopped = 0
        self.frame_id = 0

    def step(self) -> None:
        self.frame_id += 1
        self.bb.set('view', {'t_ns': self.clock(), 'frame_id': self.frame_id,
                             'strips': list(self.strips), 'hfov_deg': 107.5})

    def start(self) -> None:
        self.started += 1

    def stop(self) -> None:
        self.stopped += 1

    def stats(self) -> dict:
        return {'processed': self.frame_id, 'errors': 0}


def card_with(explorer=None, open_min=None) -> GameCard:
    card = sim_card()
    card['controls']['look'] = {'units_per_degree': 200 / 45}
    card['map'] = {'pose_source': 'odometry', 'walk_mps': 10.0}
    if explorer is not None:
        card['map']['explorer'] = explorer
    if open_min is not None:
        card['perception'] = {'depth': {'open_min': open_min}}
    card['default_actions']['gameplay'] = 'explore_map'
    return GameCard.from_dict(card)


class Rig:
    def __init__(self, card, depth='fake', inline=True, **kw) -> None:
        self.clock = FakeClock()
        self.game = SimGame(self.clock, x=10.0)
        self.bus = TimelineBus('test', self.clock)
        self.sub = self.bus.subscribe('test', maxsize=200_000)
        self.fake = FakeDepth(self.clock) if depth == 'fake' else None
        self.agent = Agent(card, self.game, self.game, clock=self.clock, emit=self.bus.emit,
                           inline_perception=inline, probe=False, ocr=NoText(),
                           depth=self.fake if self.fake is not None else depth, **kw)
        if self.fake is not None:
            self.fake.bb = self.agent.bb
        self.events: list = []

    def run(self, ticks: int) -> None:
        for _ in range(ticks):
            self.clock.advance(100)
            self.game.step()
            if self.fake is not None:
                self.fake.step()
            self.agent.tick()
        self.events += self.sub.drain()

    def kinds(self, kind: str) -> list:
        return [e['data'] for e in self.events if e['kind'] == kind]


def explore_map_spec(agent: Agent) -> str:
    return json.dumps(agent.library['explore_map'])


class SectorsCardTest(unittest.TestCase):
    def test_default_and_explicit_sectors_cards_wire_nothing_visual(self):
        for explorer in (None, 'sectors'):
            with self.subTest(explorer=explorer):
                rig = Rig(card_with(explorer))                   # 가짜 깊이를 넘겨도 쓰지 않는다
                self.assertIn('explore_unvisited', explore_map_spec(rig.agent))
                self.assertNotIn('explore_visual', explore_map_spec(rig.agent))
                self.assertIsNone(rig.agent.depth)
                rig.run(40)
                signals = rig.agent.bb.get('obs').signals
                for name in ('near_wall', 'prompt_on', 'door_seen'):
                    self.assertNotIn(name, signals)
                self.assertTrue(rig.kinds('explore_target'))
                self.assertEqual(rig.kinds('scan'), [])
                report = rig.agent.report()
                self.assertIsNone(report['depth_perception'])
                self.assertEqual(report['tree_errors'], 0)

    def test_sectors_agent_never_touches_depth_on_run(self):
        rig = Rig(card_with('sectors'), inline=False)
        stop = threading.Event()
        stop.set()
        rig.agent.run(stop)
        self.assertEqual((rig.fake.started, rig.fake.stopped), (0, 0))

    def test_sectors_spatial_map_keeps_its_default_open_min(self):
        rig = Rig(card_with('sectors', open_min=0.62))
        self.assertEqual(rig.agent.space._open_min, OPEN_MIN)


class VisualCardTest(unittest.TestCase):
    def test_root_tree_is_valid_and_uses_the_visual_leaf(self):
        rig = Rig(card_with('visual'))
        agent = rig.agent
        self.assertIn('explore_visual', explore_map_spec(agent))
        self.assertNotIn('explore_unvisited', explore_map_spec(agent))
        spec = trees.build_root(agent.card, agent.library)
        self.assertEqual(validate_tree(spec, agent.registry, agent.library), [])

    def test_observation_carries_the_freespace_signals(self):
        rig = Rig(card_with('visual'))
        rig.run(10)
        signals = rig.agent.bb.get('obs').signals
        for name in ('near_wall', 'prompt_on', 'door_seen'):
            self.assertIn(name, signals)
        self.assertEqual(rig.agent.report()['perception']['errors'], 0)

    def test_extra_signals_given_by_the_caller_stay(self):
        rig = Rig(card_with('visual'), extra_signals=[lambda image: {'mine': 1.0}])
        rig.run(5)
        signals = rig.agent.bb.get('obs').signals
        self.assertIn('mine', signals)
        self.assertIn('near_wall', signals)

    def test_view_written_by_the_depth_perception_reaches_the_leaf(self):
        rig = Rig(card_with('visual'))
        rig.run(30)
        scans = rig.kinds('scan')
        self.assertTrue(scans)
        self.assertEqual(set(scans[0]), {k.strip() for k in EVENT_DATA['scan'].split(',')})
        self.assertTrue(rig.kinds('explore_target'))
        report = rig.agent.report()
        self.assertEqual((report['tree_errors'], report['monitor_errors']), (0, 0))
        self.assertEqual(report['depth_perception'], rig.fake.stats())
        json.dumps(report['depth_perception'])

    def test_agent_runs_and_explores_without_a_depth_perception(self):
        rig = Rig(card_with('visual'), depth=False)
        self.assertIsNone(rig.agent.depth)
        rig.run(40)
        self.assertTrue(rig.kinds('explore_target'))
        self.assertEqual(rig.kinds('scan'), [])
        self.assertGreater(rig.game.x, 20.0)
        report = rig.agent.report()
        self.assertIsNone(report['depth_perception'])
        self.assertEqual((report['tree_errors'], report['monitor_errors']), (0, 0))

    def test_default_builds_a_depth_perception_from_the_card(self):
        rig = Rig(card_with('visual'), depth=None)
        self.assertIsInstance(rig.agent.depth, DepthPerception)
        self.assertTrue(rig.agent.depth.available)
        self.assertIsNotNone(rig.agent.report()['depth_perception'])

    def test_stopping_the_agent_stops_the_depth_perception(self):
        rig = Rig(card_with('visual'), inline=False)
        stop = threading.Event()
        stop.set()
        rig.agent.run(stop)
        self.assertEqual((rig.fake.started, rig.fake.stopped), (1, 1))

    def test_spatial_map_takes_open_min_from_the_card(self):
        self.assertEqual(Rig(card_with('visual', open_min=0.62)).agent.space._open_min, 0.62)
        self.assertEqual(Rig(card_with('visual')).agent.space._open_min, 0.5)


class WorldModelOffTest(unittest.TestCase):
    def test_visual_card_without_world_model_builds_neither_map_nor_depth(self):
        rig = Rig(card_with('visual'), world_model=False)
        self.assertIsNone(rig.agent.depth)
        self.assertIsNone(rig.agent.space)
        rig.run(20)
        self.assertNotIn('near_wall', rig.agent.bb.get('obs').signals)
        self.assertIsNone(rig.agent.report()['depth_perception'])

    def test_card_without_map_section_builds_no_depth(self):
        card = sim_card()
        card['default_actions']['gameplay'] = 'explore_map'
        rig = Rig(GameCard.from_dict(card))
        self.assertIsNone(rig.agent.depth)
        self.assertIsNone(rig.agent.space)


if __name__ == '__main__':
    unittest.main()
