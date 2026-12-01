"""지도 연결 시험. 게임 카드의 map 섹션 → 자세 추정 → 공간 그래프 → 탐색 잎이 에이전트의 틱 안에서 이어지는지 본다."""
import copy
import json
import sys
import threading
import unittest
from pathlib import Path

import numpy as np

from agent.contracts import EVENT_DATA, Pose
from agent.perception.place import PlacePerception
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
    def __init__(self, card, x=10.0, inline=True, **kw) -> None:
        self.clock = FakeClock()
        self.game = SimGame(self.clock, x=x)
        self.bus = TimelineBus('test', self.clock)
        self.sub = self.bus.subscribe('test', maxsize=200_000)
        self.agent = Agent(card, self.game, self.game, clock=self.clock, emit=self.bus.emit,
                           inline_perception=inline, probe=False, ocr=NoText(), **kw)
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


def loop_card(**loop) -> GameCard:
    """map_card에 돌아온 곳 확인(map.loop)을 더한 카드. 문턱은 loop 인자로 덮는다."""
    card = sim_card()
    card['controls']['look'] = {'units_per_degree': 200 / 45}
    card['map'] = {'pose_source': 'odometry', 'walk_mps': 10.0,
                   'loop': {'encoder': 'fake', 'hz': 2.0, 'accept_dist': 0.5, **loop}}
    card['default_actions']['gameplay'] = 'explore_map'
    return GameCard.from_dict(card)


def arena_card_without_loop() -> GameCard:
    data = copy.deepcopy(GameCard.load(ARENA_CARD).data)
    del data['map']['loop']
    return GameCard.from_dict(data)


class FakePlace:
    """장소 지각 대역. step()은 아무것도 쓰지 않고(시험이 블랙보드 place_vec를 직접 쓴다) 부른 횟수만 센다."""

    def __init__(self) -> None:
        self.available = True
        self.started = 0
        self.stopped = 0
        self.stepped = 0

    def step(self) -> None:
        self.stepped += 1

    def start(self) -> None:
        self.started += 1

    def stop(self) -> None:
        self.stopped += 1

    def stats(self) -> dict:
        return {'processed': 0, 'errors': 0}


class FakeOdo:
    """오도메트리 대역. 시험이 정한 (x, z)를 지금 시각의 자세로 돌려준다."""

    def __init__(self, clock) -> None:
        self.clock = clock
        self.x = 0.0
        self.z = 0.0

    def set_active(self, active, now_ns) -> None:
        pass

    def on_frame(self, t_ns, still) -> None:
        pass

    def pose(self) -> Pose:
        return Pose(self.clock(), self.x, self.z, 0.0)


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


class LoopWiringTest(unittest.TestCase):
    """map.loop(돌아온 곳 확인)가 에이전트에 조립되는지 본다. 보정 계산 자체는 test_loop_runtime·test_loop_eval이 덮는다."""

    def test_arena_card_builds_a_place_perception_without_loading_torch(self):
        had_torch = 'torch' in sys.modules
        rig = Rig(GameCard.load(ARENA_CARD), place=None)
        agent = rig.agent
        self.assertIsInstance(agent.place, PlacePerception)
        self.assertIsNone(agent.place._thread)                           # 스레드를 시작하지 않았다
        if not had_torch:
            self.assertNotIn('torch', sys.modules)                       # 생성만으로는 인코더를 올리지 않는다
        report = agent.report()
        self.assertIn('place_perception', report)
        self.assertIsInstance(report['map']['loop'], dict)
        json.dumps(report['place_perception'])
        json.dumps(report['map'])

    def test_card_without_loop_section_builds_neither_closer_nor_place(self):
        for place in (None, FakePlace()):                               # 객체를 넘겨도 쓰지 않는다
            with self.subTest(place=place):
                rig = Rig(arena_card_without_loop(), place=place, depth=False)
                self.assertIsNone(rig.agent.place)
                rig.run(30)
                report = rig.agent.report()
                self.assertIsNone(report['place_perception'])
                self.assertIsNone(report['map']['loop'])
                est = rig.kinds('pose_est')
                self.assertTrue(est)
                self.assertTrue(all(e['ox'] == 0.0 for e in est))
                if place is not None:
                    self.assertEqual(place.stepped, 0)

    def test_place_false_keeps_the_closer_but_builds_no_place_perception(self):
        rig = Rig(GameCard.load(ARENA_CARD), place=False, depth=False)
        self.assertIsNone(rig.agent.place)
        report = rig.agent.report()
        self.assertIsNone(report['place_perception'])
        self.assertIsInstance(report['map']['loop'], dict)

    def test_world_model_off_builds_no_place_perception(self):
        rig = Rig(GameCard.load(ARENA_CARD), place=FakePlace(), world_model=False)
        self.assertIsNone(rig.agent.place)
        self.assertIsNone(rig.agent.report()['place_perception'])

    def test_descriptor_on_the_blackboard_corrects_the_pose_through_the_agent(self):
        fake = FakePlace()
        rig = Rig(loop_card(), place=fake)
        self.assertIs(rig.agent.place, fake)
        rig.run(10)                                                      # 믿음이 gameplay가 되게 한다
        odo = FakeOdo(rig.clock)
        rig.agent.mapper._odo = odo                                      # 자세를 시험이 정한다(걷기와 상관없이)
        vec = np.eye(4, dtype=np.float32)[0]
        frame_id = [0]

        def step(x, z, descriptor=False):
            rig.clock.advance(100)
            rig.game.step()
            odo.x, odo.z = x, z
            if descriptor:
                frame_id[0] += 1
                rig.agent.bb.set('place_vec', {'t_ns': rig.clock(), 'frame_id': frame_id[0], 'vec': vec})
            rig.agent.tick()

        step(0.0, 0.0, descriptor=True)                                  # 기억 하나
        for _ in range(250):                                             # 25초(min_age_ns는 20초)
            step(0.0, 0.0)
        self.assertEqual(rig.agent.report()['map']['loop']['closures'], 0)
        step(3.0, 1.0, descriptor=True)                                  # 같은 장면인데 오도메트리가 (3, 1)만큼 틀어졌다
        pose = rig.agent.bb.get('pose')
        ox, oz = rig.agent.mapper._closer.offset
        self.assertEqual((ox, oz), (-3.0, -1.0))
        self.assertEqual((pose.x, pose.z), (3.0 + ox, 1.0 + oz))         # 오도메트리 값에서 보정량만큼 옮겨졌다
        self.assertGreater(pose.fix_ns, 0)
        for _ in range(5):                                               # pose_est는 0.5초마다 나온다
            step(3.0, 1.0)
        rig.events += rig.sub.drain()
        closed = rig.kinds('loop_closed')
        self.assertEqual(len(closed), 1)
        self.assertEqual((closed[0]['dx'], closed[0]['dz']), (-3.0, -1.0))
        last = rig.kinds('pose_est')[-1]
        self.assertEqual((last['ox'], last['oz']), (-3.0, -1.0))
        report = rig.agent.report()
        self.assertEqual((report['map']['loop']['observed'], report['map']['loop']['closures']), (2, 1))
        self.assertEqual((report['tree_errors'], report['monitor_errors']), (0, 0))
        self.assertEqual(fake.stepped, 0)                                # 틱은 장소 지각을 돌리지 않는다(깊이 지각과 같다)

    def test_a_bad_loop_value_fails_the_assembly(self):
        with self.assertRaises(ValueError):
            Rig(loop_card(confirm=0))

    def test_run_starts_and_stops_the_place_perception(self):
        fake = FakePlace()
        rig = Rig(loop_card(), place=fake, inline=False)
        stop = threading.Event()
        stop.set()
        rig.agent.run(stop)
        self.assertEqual((fake.started, fake.stopped), (1, 1))
        self.assertEqual(fake.stepped, 0)                                # 스레드가 돌리는 것이라 틱은 부르지 않는다


if __name__ == '__main__':
    unittest.main()
