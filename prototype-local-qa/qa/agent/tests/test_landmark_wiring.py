"""표지 기억 연결 시험. 카드의 perception.landmarks → 표지 감시자·표지 기억 → 블랙보드 cues → 아레나 트리가
에이전트의 틱 안에서 이어지는지 본다. 감시자와 잎의 규칙 자체는 test_landmark_monitor·test_landmark_leaves가 덮는다."""
import copy
import json
import unittest
from pathlib import Path

from agent.bt import validate_tree
from agent.contracts import EVENT_DATA, Observation
from agent.runtime import trees as runtime_trees
from agent.runtime.agent import Agent
from agent.runtime.monitors import LandmarkMonitor
from agent.tests.simgame import FakeClock, SimGame
from agent.timeline.bus import TimelineBus
from agent.world.gamecard import GameCard
from agent.world.landmarks import LandmarkMemory

QA_DIR = Path(__file__).resolve().parents[2]
ARENA_CARD = QA_DIR / 'games' / 'arena' / 'gamecard.json'
ARENA_TREES = QA_DIR / 'games' / 'arena' / 'trees.json'
BLOB = {'u': 0.0, 'v': 0.25, 'area': 0.01, 'width': 0.1}       # 수평선 아래(바닥)에 보이는 단서


class NoText:
    def read(self, image) -> str:
        return ''


class Rig:
    """에이전트를 직접 한 틱씩 돌린다. 지각은 틱 밖에서 한 걸음씩 돌리고, blob이 있으면 관측의 landmarks 신호를 그것으로 바꾼다."""

    def __init__(self, card, **kw) -> None:
        self.clock = FakeClock()
        self.game = SimGame(self.clock, x=10.0)
        self.bus = TimelineBus('test', self.clock)
        self.sub = self.bus.subscribe('test', maxsize=200_000)
        self.agent = Agent(card, self.game, self.game, clock=self.clock, emit=self.bus.emit,
                           inline_perception=False, probe=False, ocr=NoText(), place=False, depth=False, **kw)
        self.blob = None
        self.events: list = []

    def run(self, ticks: int) -> None:
        for _ in range(ticks):
            self.clock.advance(100)
            self.game.step()
            self.agent.perception.step()
            obs = self.agent.bb.get('obs')
            if self.blob is not None and obs is not None:
                self.agent.bb.set('obs', Observation(obs.t_ns, obs.frame_id, obs.state, obs.confidence,
                                                     {**obs.signals, 'landmarks': {'exit': dict(self.blob)}}))
            self.agent.tick()
        self.events += self.sub.drain()

    def kinds(self, kind: str) -> list:
        return [e['data'] for e in self.events if e['kind'] == kind]


def arena_data() -> dict:
    return copy.deepcopy(GameCard.load(ARENA_CARD).data)


def arena_card_without_landmarks() -> GameCard:
    data = arena_data()
    del data['perception']['landmarks']
    return GameCard.from_dict(data)


class AssemblyTest(unittest.TestCase):
    def test_arena_card_builds_the_memory_and_the_monitor(self):
        rig = Rig(GameCard.load(ARENA_CARD))
        agent = rig.agent
        self.assertIsInstance(agent.landmarks, LandmarkMemory)
        self.assertIsInstance(agent.landmark_monitor, LandmarkMonitor)
        self.assertIs(agent.services['landmarks'], agent.landmarks)
        report = agent.report()
        self.assertIsInstance(report['landmarks'], dict)
        self.assertEqual(report['landmarks']['memory'], {})
        json.dumps(report['landmarks'])

    def test_card_without_landmarks_builds_nothing_and_writes_no_cues(self):
        rig = Rig(arena_card_without_landmarks())
        agent = rig.agent
        self.assertIsNone(agent.landmarks)
        self.assertIsNone(agent.landmark_monitor)
        self.assertIsNone(agent.services['landmarks'])
        rig.run(20)
        self.assertIsNone(agent.report()['landmarks'])
        self.assertNotIn('cues', agent.bb.snapshot())

    def test_landmarks_without_a_map_section_build_nothing(self):
        data = arena_data()
        del data['map']
        rig = Rig(GameCard.from_dict(data))
        self.assertIsNone(rig.agent.landmarks)
        self.assertIsNone(rig.agent.landmark_monitor)
        self.assertIsNone(rig.agent.services['landmarks'])
        rig.run(10)
        self.assertNotIn('cues', rig.agent.bb.snapshot())

    def test_world_model_off_builds_nothing(self):
        rig = Rig(GameCard.load(ARENA_CARD), world_model=False)
        self.assertIsNone(rig.agent.landmarks)
        self.assertIsNone(rig.agent.landmark_monitor)
        self.assertIsNone(rig.agent.services['landmarks'])
        rig.run(10)
        self.assertIsNone(rig.agent.report()['landmarks'])
        self.assertNotIn('cues', rig.agent.bb.snapshot())


class TickTest(unittest.TestCase):
    def test_two_consecutive_cue_frames_write_cues_memory_and_the_event(self):
        rig = Rig(GameCard.load(ARENA_CARD))
        rig.run(10)                                             # 믿음이 gameplay가 되고 자세가 잡히게 한다
        self.assertEqual(rig.agent.bb.get('cues'), {})
        self.assertIsNone(rig.agent.landmarks.get('exit'))
        rig.blob = BLOB
        rig.run(15)
        cues = rig.agent.bb.get('cues')
        self.assertIn('exit', cues)
        self.assertEqual(set(cues['exit']), {'t_ns', 'x', 'z', 'dist', 'heading', 'u', 'v', 'area'})
        self.assertIsNotNone(rig.agent.landmarks.get('exit'))
        seen = rig.kinds('landmark_seen')
        self.assertTrue(seen)
        self.assertEqual(seen[0]['kind'], 'exit')
        self.assertEqual(set(seen[0]), {k.strip() for k in EVENT_DATA['landmark_seen'].split(',')})
        report = rig.agent.report()
        self.assertGreaterEqual(report['landmarks']['observed']['exit'], 1)
        self.assertIn('exit', report['landmarks']['memory'])
        self.assertEqual((report['tree_errors'], report['monitor_errors']), (0, 0))
        json.dumps(report['landmarks'])

    def test_a_single_cue_frame_is_not_enough(self):
        rig = Rig(GameCard.load(ARENA_CARD))
        rig.run(10)
        rig.blob = BLOB
        rig.run(1)
        rig.blob = None
        rig.run(10)
        self.assertIsNone(rig.agent.landmarks.get('exit'))
        self.assertEqual(rig.agent.bb.get('cues'), {})

    def test_a_monitor_error_does_not_kill_the_tick(self):
        rig = Rig(GameCard.load(ARENA_CARD))
        rig.run(10)

        def boom(snap, pose, last_look_ns, now_ns):
            raise RuntimeError('boom')
        rig.agent.landmark_monitor.update = boom
        before = rig.agent.report()['monitor_errors']
        ticks = rig.agent.ticks
        rig.run(5)
        report = rig.agent.report()
        self.assertEqual(report['ticks'], ticks + 5)
        self.assertGreater(report['monitor_errors'], before)
        self.assertTrue(report['last_monitor_error'].startswith('RuntimeError'))
        self.assertEqual(report['tree_errors'], 0)


def prior_doc(**marks) -> dict:
    return {'version': 1, 'game': 'arena', 'map_key': 'arena-seed3', 'source': 'run-1', 'frame': 'start_pose',
            'landmarks': marks}


class PriorTest(unittest.TestCase):
    def test_prior_seeds_the_memory_and_the_service(self):
        doc = prior_doc(terminal={'x': 4.0, 'z': -2.0, 'frames': 5}, exit={'x': 1.5, 'z': 9.0, 'frames': 3})
        agent = Rig(GameCard.load(ARENA_CARD), prior=doc).agent
        for kind, (x, z, frames) in {'exit': (1.5, 9.0, 3), 'terminal': (4.0, -2.0, 5)}.items():
            mark = agent.landmarks.get(kind)
            self.assertEqual((mark.x, mark.z, mark.frames, mark.src), (x, z, frames, 'prior'), kind)
        expected = {'map_key': 'arena-seed3', 'source': 'run-1', 'seeded': ['exit', 'terminal']}
        self.assertEqual(agent.prior, expected)
        self.assertEqual(agent.services['prior'], expected)
        report = agent.report()
        self.assertEqual(report['prior'], expected)
        self.assertEqual(report['landmarks']['memory']['exit']['episodes'], 0)
        json.dumps(report['prior'])

    def test_no_prior_leaves_the_memory_empty_and_the_service_none(self):
        agent = Rig(GameCard.load(ARENA_CARD)).agent
        self.assertIsNone(agent.prior)
        self.assertIsNone(agent.services['prior'])
        self.assertIsNone(agent.report()['prior'])
        self.assertEqual(agent.report()['landmarks']['memory'], {})
        self.assertIsNone(agent.landmarks.get('exit'))

    def test_prior_kind_not_on_the_card_is_ignored(self):
        doc = prior_doc(vault={'x': 1.0, 'z': 2.0, 'frames': 4})
        agent = Rig(GameCard.load(ARENA_CARD), prior=doc).agent
        self.assertIsNone(agent.prior)
        self.assertIsNone(agent.services['prior'])
        self.assertEqual(agent.report()['landmarks']['memory'], {})
        mixed = Rig(GameCard.load(ARENA_CARD), prior=prior_doc(
            vault={'x': 1.0, 'z': 2.0, 'frames': 4}, exit={'x': 1.5, 'z': 9.0, 'frames': 3})).agent
        self.assertEqual(mixed.prior['seeded'], ['exit'])
        self.assertIsNone(mixed.landmarks.get('vault'))

    def test_world_model_off_ignores_the_prior(self):
        doc = prior_doc(exit={'x': 1.5, 'z': 9.0, 'frames': 3})
        agent = Rig(GameCard.load(ARENA_CARD), world_model=False, prior=doc).agent
        self.assertIsNone(agent.landmarks)
        self.assertIsNone(agent.prior)
        self.assertIsNone(agent.services['prior'])
        self.assertIsNone(agent.report()['prior'])


class ArenaTreeLoadTest(unittest.TestCase):
    def library(self) -> dict:
        return json.loads(ARENA_TREES.read_text(encoding='utf-8'))

    def check(self, card) -> None:
        arena = self.library()
        agent = Rig(card, extra_library=arena['library'], task_subtrees=arena['tasks'],
                    goal=arena['default_goal']).agent
        for name in ('cue_seen', 'landmark_known'):
            self.assertIsNotNone(agent.registry.get_condition(name), name)
        for name in ('approach_cue', 'go_to_landmark'):
            self.assertIsNotNone(agent.registry.get_action(name), name)
        root = runtime_trees.build_root(agent.card, agent.library, None, arena['tasks'])
        self.assertEqual(validate_tree(root, agent.registry, agent.library), [])
        self.assertEqual(agent.missing_defaults, [])
        for name in ('task_arena_run', 'reach_exit', 'seek_exit_once', 'seek_terminal_once'):
            self.assertTrue(agent.subtrees.ok(name), name)

    def test_arena_trees_load_and_validate_with_the_arena_card(self):
        self.check(GameCard.load(ARENA_CARD))

    def test_arena_trees_load_on_a_card_without_landmarks(self):
        self.check(arena_card_without_landmarks())               # 표지를 쓰지 않는 구성에서도 잎이 등록돼 있어야 한다


if __name__ == '__main__':
    unittest.main()
