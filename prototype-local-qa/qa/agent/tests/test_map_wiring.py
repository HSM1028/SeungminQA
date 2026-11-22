"""지도 연결 시험. 게임 카드의 map 섹션 → 자세 추정 → 공간 그래프 → 탐색 잎이 에이전트의 틱 안에서 이어지는지 본다."""
import json
import unittest
from pathlib import Path

from agent.contracts import EVENT_DATA, Pose
from agent.runtime.agent import Agent
from agent.tests.simgame import WALL, FakeClock, SimGame, sim_card
from agent.timeline.bus import TimelineBus
from agent.world.gamecard import GameCard

QA_DIR = Path(__file__).resolve().parents[2]
ARENA_CARD = QA_DIR / 'games' / 'arena' / 'gamecard.json'


class NoText:
    def read(self, image) -> str:
        return ''


def keys_of(kind: str) -> set:
    return {k.strip() for k in EVENT_DATA[kind].split(',')}


class Rig:
    def __init__(self, card, x=10.0, **kw) -> None:
        self.clock = FakeClock()
        self.game = SimGame(self.clock, x=x)
        self.bus = TimelineBus('test', self.clock)
        self.sub = self.bus.subscribe('test', maxsize=200_000)
        self.agent = Agent(card, self.game, self.game, clock=self.clock, emit=self.bus.emit,
                           inline_perception=True, probe=False, ocr=NoText(), **kw)
        self.events: list = []
        self.xs: list = []

    def run(self, ticks: int) -> None:
        for _ in range(ticks):
            self.clock.advance(100)
            self.game.step()
            self.agent.tick()
            self.xs.append(self.game.x)
        self.events += self.sub.drain()

    def kinds(self, kind: str) -> list:
        return [e['data'] for e in self.events if e['kind'] == kind]


def map_card() -> GameCard:
    card = sim_card()
    card['controls']['look'] = {'units_per_degree': 200 / 45}        # 가상 게임의 실제 값
    card['map'] = {'pose_source': 'odometry', 'walk_mps': 10.0}       # 가상 게임은 초당 10칸을 걷는다
    card['default_actions']['gameplay'] = 'explore_map'
    return GameCard.from_dict(card)


class MapWiringTest(unittest.TestCase):
    def test_arena_card_builds_a_map_while_walking(self):
        rig = Rig(GameCard.load(ARENA_CARD))
        rig.run(50)
        pose = rig.agent.bb.get('pose')
        self.assertIsInstance(pose, Pose)
        self.assertGreater(abs(pose.x) + abs(pose.z), 4.0)              # 걸은 만큼 추정 위치가 움직였다
        self.assertIn('w', [i.key for i in rig.game.intents if i.kind == 'hold'])
        self.assertTrue(rig.kinds('pose_est'))
        self.assertTrue(rig.kinds('map_node'))
        self.assertEqual(set(rig.kinds('pose_est')[0]), keys_of('pose_est'))
        self.assertEqual(set(rig.kinds('map_node')[0]), keys_of('map_node'))
        self.assertTrue(rig.kinds('explore_target'))
        self.assertEqual(set(rig.kinds('explore_target')[0]), keys_of('explore_target'))
        report = rig.agent.report()
        self.assertEqual((report['tree_errors'], report['monitor_errors']), (0, 0))
        self.assertGreaterEqual(report['map']['nodes'], 2)
        self.assertEqual(report['map']['hook_errors'], 0)
        json.dumps(report['map'])

    def test_estimated_position_follows_the_game(self):
        rig = Rig(map_card(), x=10.0)
        rig.run(40)
        pose = rig.agent.bb.get('pose')
        moved = rig.game.x - 10.0
        self.assertGreater(moved, 20.0)
        self.assertAlmostEqual(pose.z, moved, delta=3.0)                # 직진만 했다: 추정과 실제가 같은 거리

    def test_card_without_map_section_runs_as_before(self):
        rig = Rig(GameCard.from_dict(sim_card()))
        rig.run(40)
        self.assertIsNone(rig.agent.bb.get('pose'))
        self.assertEqual(rig.kinds('pose_est') + rig.kinds('map_node') + rig.kinds('explore_target'), [])
        self.assertIsNone(rig.agent.report()['map'])
        self.assertIsNone(rig.agent.services['map'])
        self.assertGreater(rig.game.x, 30.0)

    def test_explore_map_falls_back_to_roaming_without_a_map(self):
        card = sim_card()
        card['default_actions']['gameplay'] = 'explore_map'             # 탐색은 지도용인데 카드에 map이 없다
        rig = Rig(GameCard.from_dict(card))
        rig.run(60)
        self.assertGreater(rig.game.x, 40.0)                            # explore_roam으로 내려가 걷는다
        self.assertEqual(rig.agent.report()['tree_errors'], 0)

    def test_world_model_off_turns_the_map_off(self):
        rig = Rig(GameCard.load(ARENA_CARD), world_model=False)
        rig.run(30)
        self.assertIsNone(rig.agent.bb.get('pose'))
        self.assertEqual(rig.kinds('pose_est'), [])
        self.assertIsNone(rig.agent.report()['map'])

    def test_blocked_direction_is_marked_and_another_one_is_tried(self):
        rig = Rig(map_card(), x=WALL - 8)
        rig.run(250)
        self.assertEqual(max(rig.xs), WALL)                             # 벽까지 갔다
        dirs = [d['dirs'] for d in rig.kinds('map_node') if d['cause'] == 'dir']
        self.assertTrue(any('x' in d for d in dirs))                    # 막힌 방향을 지도에 적었다
        self.assertLess(min(rig.xs[rig.xs.index(WALL):]), WALL - 20)    # 다른 방향을 골라 벽에서 멀어졌다
        self.assertEqual(rig.agent.report()['monitor_errors'], 0)

    def test_shutdown_tells_the_odometry_that_keys_are_released(self):
        rig = Rig(map_card())
        rig.run(20)
        seen: list = []
        inner = rig.agent.actuator.on_intent
        rig.agent.actuator.on_intent = lambda t, data: (seen.append(data.get('kind')), inner(t, data))
        rig.agent.shutdown()
        self.assertIn('release_all', seen)                              # 뗀 것을 모르면 추정 위치가 혼자 계속 간다


if __name__ == '__main__':
    unittest.main()
