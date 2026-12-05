"""화면 탐색 연결 시험. 카드의 map.explorer가 visual일 때만 새 지각(신호·깊이)과 새 탐색 잎이 조립되는지 본다
(깊이 지각만은 perception.depth 절이 있으면 지도 없이도 켜진다. DepthWithoutMapTest).
가상 게임과 가짜 깊이 지각만 쓴다(torch 없이 돈다)."""
import copy
import json
import threading
import unittest
from pathlib import Path

from agent.bt import validate_tree
from agent.contracts import EVENT_DATA
from agent.perception.depth import DepthPerception
from agent.perception.motion import MotionTracker
from agent.runtime import trees
from agent.runtime.agent import Agent
from agent.tests.simgame import FakeClock, SimGame, sim_card
from agent.tests.test_minimap_route import SPEC as MINIMAP_SPEC
from agent.timeline.bus import TimelineBus
from agent.world.gamecard import GameCard, validate_card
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
                             'strips': list(self.strips), 'grid': [[1.0] * 16 for _ in range(9)], 'hfov_deg': 107.5})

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


def depth_only_card(**depth) -> GameCard:
    """지도(map)도 화면 탐색도 없이 perception.depth 절만 있는 카드(12-05 T1-1 사이버펑크 모양)."""
    card = sim_card()
    card['perception'] = {'depth': dict(depth)}
    return GameCard.from_dict(card)


class DepthWithoutMapTest(unittest.TestCase):
    def test_depth_section_alone_builds_a_depth_perception_from_the_card(self):
        rig = Rig(depth_only_card(hz=5, fp16=False, short_side=252, grid=[8, 4], hfov_deg=80), depth=None)
        dp = rig.agent.depth
        self.assertIsInstance(dp, DepthPerception)
        self.assertIsNone(rig.agent.space)                       # 지도는 여전히 안 만든다
        self.assertEqual((dp._grid, dp._hfov_deg, dp._period_ns), ((8, 4), 80.0, int(1e9 / 5)))
        self.assertEqual((dp._model._fp16, dp._model._short_side), (False, 252))
        self.assertIsNotNone(rig.agent.report()['depth_perception'])

    def test_card_defaults_fill_the_rest(self):
        dp = Rig(depth_only_card(), depth=None).agent.depth
        self.assertEqual((dp._grid, dp._strips, dp._hfov_deg), ((16, 9), 16, 107.5))   # hfov는 카메라 기본값
        self.assertTrue(dp._model._fp16)

    def test_yaw_provider_follows_the_card_look_units_and_held_move_keys(self):
        rig = Rig(depth_only_card(), depth=None)
        act = rig.agent.actuator
        yaw = rig.agent.depth._yaw
        self.assertEqual(yaw(), (0.0, act.last_look_ns, False, (None, False)))
        act._held['w'] = rig.clock() + 10 ** 9                       # forward 키를 누르고 있다
        act._look_dx_total = 200
        got = yaw()
        self.assertAlmostEqual(got[0], 200 / (200 / 45))              # 마우스 합 / 도당 단위
        self.assertTrue(got[2])
        act._held.clear()
        act._held['e'] = rig.clock() + 10 ** 9                       # 이동 키가 아니다
        self.assertFalse(yaw()[2])

    def test_yaw_provider_retries_once_when_held_raises_runtime_error(self):
        rig = Rig(depth_only_card(), depth=None)
        act = rig.agent.actuator
        yaw = rig.agent.depth._yaw
        real_held = act.held
        calls = []

        def flaky(now_ns):                                           # 틱 스레드가 dict를 바꾼 순간을 흉내낸다
            calls.append(now_ns)
            if len(calls) == 1:
                raise RuntimeError('dictionary changed size during iteration')
            return real_held(now_ns)

        act._held['w'] = rig.clock() + 10 ** 9
        act.held = flaky
        got = yaw()
        self.assertIs(got[2], True)                                  # 한 번 실패해도 다시 읽어 bool을 준다
        self.assertEqual(len(calls), 2)

        def always_fails(now_ns):
            raise RuntimeError('dictionary changed size during iteration')

        act.held = always_fails
        self.assertIs(yaw()[2], False)                               # 다시 읽어도 실패하면 안 움직인다고 본다

    def test_yaw_provider_maps_held_keys_to_the_move_direction(self):
        card = sim_card()
        card['perception'] = {'depth': {}}
        card['controls']['sprint'] = {'key': 'shift'}
        rig = Rig(GameCard.from_dict(card), depth=None)
        act = rig.agent.actuator
        yaw = rig.agent.depth._yaw
        table = ((('d',), (90.0, False)), (('a',), (-90.0, False)), (('s',), (180.0, False)),
                 (('w', 'd'), (45.0, False)), (('w', 's'), (None, False)), (('shift',), (None, True)),
                 (('w', 'shift'), (0.0, True)))
        for keys, want in table:
            with self.subTest(keys=keys):
                act._held.clear()
                for key in keys:
                    act._held[key] = rig.clock() + 10 ** 9
                self.assertEqual(yaw()[3], want)

    def test_a_minimap_route_section_adds_a_motion_tracker_with_its_roi(self):
        card = sim_card()
        card['perception'] = {'depth': {}, 'minimap_route': copy.deepcopy(MINIMAP_SPEC)}
        motion = Rig(GameCard.from_dict(card), depth=None).agent.depth._motion
        self.assertIsInstance(motion, MotionTracker)
        self.assertEqual(motion._roi, tuple(MINIMAP_SPEC['roi']))
        self.assertIsNone(Rig(depth_only_card(), depth=None).agent.depth._motion)

    def test_no_look_units_means_no_yaw_provider(self):
        card = sim_card()
        card['perception'] = {'depth': {}}
        card['controls']['look'] = {'units_per_degree': None}
        self.assertIsNone(Rig(GameCard.from_dict(card), depth=None).agent.depth._yaw)

    def test_given_depth_is_used_and_started_on_run(self):
        rig = Rig(depth_only_card(), inline=False)
        self.assertIs(rig.agent.depth, rig.fake)
        stop = threading.Event()
        stop.set()
        rig.agent.run(stop)
        self.assertEqual((rig.fake.started, rig.fake.stopped), (1, 1))

    def test_sectors_map_with_a_depth_section_turns_depth_on_without_visual_parts(self):
        card = card_with('sectors', open_min=0.62)                     # 지도는 있고 explorer는 sectors
        rig = Rig(card, depth=None)
        self.assertIsInstance(rig.agent.depth, DepthPerception)
        self.assertIn('explore_unvisited', explore_map_spec(rig.agent))
        self.assertNotIn('explore_visual', explore_map_spec(rig.agent))

    def test_bad_card_values_fail_at_assembly(self):
        for bad in ({'fp16': 'false'}, {'grid': 16}, {'grid': [16.7, 9]}, {'hfov_deg': -5}):
            with self.subTest(**bad), self.assertRaises(ValueError):
                Rig(depth_only_card(**bad), depth=None)

    def test_false_or_world_model_off_builds_none(self):
        self.assertIsNone(Rig(depth_only_card(), depth=False).agent.depth)
        self.assertIsNone(Rig(depth_only_card(), depth=None, world_model=False).agent.depth)

    def test_tree_and_signals_do_not_change_with_depth_on(self):
        rig = Rig(depth_only_card())
        off = Rig(GameCard.from_dict(sim_card())).agent
        self.assertEqual(json.dumps(rig.agent.library, sort_keys=True), json.dumps(off.library, sort_keys=True))
        rig.run(20)
        signals = rig.agent.bb.get('obs').signals
        for name in ('near_wall', 'prompt_on', 'door_seen'):         # 화면 탐색 신호는 visual에서만 붙는다
            self.assertNotIn(name, signals)
        self.assertEqual(rig.agent.bb.get('view')['frame_id'], 20)   # 깊이는 bb.view까지 온다

    def test_cyberpunk_card_turns_depth_on(self):
        card = GameCard.load(str(Path(__file__).resolve().parents[2] / 'games' / 'cyberpunk2077' / 'gamecard.json'))
        cfg = card.depth()
        self.assertIsNone(card.map_config())
        self.assertEqual((cfg['hz'], cfg['fp16'], cfg['short_side'], cfg['strips'], cfg['grid'], cfg['hfov_deg']),
                         (3, True, 308, 16, [16, 9], 80))
        self.assertIn('depth', card.data['perception'])          # 절이 있어야 켜진다(기본값만으로는 켜지지 않는다)
        self.assertEqual(validate_card(card.data), [])


if __name__ == '__main__':
    unittest.main()
