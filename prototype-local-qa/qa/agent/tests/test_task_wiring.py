"""과제 서브트리 연결 시험. 글자 읽기 → 과제 가지 → 입력, 표지 단서·기억을 따르는 가지, SLM 위치 답(SlmBridge), 성능 사건의 발생별 보고를 본다.

게임 화면의 글자는 가짜 OCR이 대본대로 돌려준다. 아레나의 과제 트리(games/arena/trees.json)를
가상 게임 위에서 그대로 돌려, 트리 정의가 실제 등록된 잎과 맞는지도 함께 확인한다.
"""
import json
import unittest
from pathlib import Path

from agent.bt.loader import TreeError, load_tree, validate_tree
from agent.bt.nodes import TickContext
from agent.bt.registry import default_registry
from agent.contracts import Belief, Blackboard, Intent, Status
from agent.incidents.pipeline import IncidentPipeline
from agent.perception.ocr import normalize
from agent.runtime.agent import Agent
from agent.runtime.monitors import SlmBridge
from agent.tests.simgame import FakeClock, SimGame, sim_card
from agent.timeline.bus import TimelineBus
from agent.world.gamecard import GameCard

QA_DIR = Path(__file__).resolve().parents[2]
TICK_MS = 100
MS = 1_000_000


class ScriptedOcr:
    """영역 순서(task, prompt)대로 불리는 가짜 OCR. 시험이 screen을 바꿔 화면 글자를 바꾼다."""

    def __init__(self) -> None:
        self.screen = {'task': 'Find the terminal', 'prompt': ''}
        self._order = ('task', 'prompt')
        self._i = 0

    def read(self, image) -> str:
        name = self._order[self._i % len(self._order)]
        self._i += 1
        return self.screen[name]


def task_card() -> dict:
    card = sim_card()
    card['controls']['interact'] = {'key': 'e', 'ms': 1200}
    card['screen'] = {'text_rois': {'task': [0.0, 0.0, 0.3, 0.1], 'prompt': [0.4, 0.5, 0.6, 0.6]}}
    return card


class TaskRig:
    def __init__(self, goal='default', card=None) -> None:
        trees = json.loads((QA_DIR / 'games' / 'arena' / 'trees.json').read_text(encoding='utf-8'))
        self.clock = FakeClock()
        self.game = SimGame(self.clock)
        self.ocr = ScriptedOcr()
        self.bus = TimelineBus('test', self.clock)
        self.sub = self.bus.subscribe('test', maxsize=200_000)
        self.agent = Agent(GameCard.from_dict(card or task_card()), self.game, self.game, clock=self.clock,
                           emit=self.bus.emit, inline_perception=True, probe=False,
                           extra_library=trees['library'], task_subtrees=trees['tasks'],
                           goal=trees['default_goal'] if goal == 'default' else goal, ocr=self.ocr)
        self.events: list = []
        self.e_held_ticks = 0

    def run(self, ticks: int, each=None) -> None:
        for _ in range(ticks):
            self.clock.advance(TICK_MS)
            self.game.step()
            self.e_held_ticks = self.e_held_ticks + 1 if 'e' in self.game.held() else 0
            if each is not None:
                each()
            self.agent.tick()
        self.events += self.sub.drain()

    def kinds(self, kind: str) -> list:
        return [e['data'] for e in self.events if e['kind'] == kind]


class ArenaTaskTreeTest(unittest.TestCase):
    def test_reads_the_screen_and_finishes_terminal_then_exit(self):
        rig = TaskRig()
        rig.run(15)
        self.assertEqual(rig.agent.bb.get('text')['task']['text'], 'find the terminal')
        self.assertEqual([d['id'] for d in rig.kinds('objective_start')], ['terminal'])
        x_before = rig.game.x
        self.assertGreater(x_before, 10.0)                      # 안내가 없으면 돌아다닌다

        rig.ocr.screen['prompt'] = 'Hold E'                     # 단말기 앞에 섰다

        def game_reacts():
            if rig.e_held_ticks >= 10:                          # 1초 눌렀다 → 단말기가 켜진다
                rig.ocr.screen.update({'task': 'Go to the exit', 'prompt': 'Terminal ON'})
        rig.run(40, each=game_reacts)
        self.assertEqual(rig.ocr.screen['task'], 'Go to the exit', '상호작용 키를 1초 누르지 않았다')
        self.assertEqual([(d['id'], d['ok']) for d in rig.kinds('objective_done')], [('terminal', True)])
        self.assertEqual([d['id'] for d in rig.kinds('objective_start')], ['terminal', 'exit'])
        self.assertNotIn('e', rig.game.held())                  # 끝난 뒤에는 키를 놓는다

        rig.ocr.screen.update({'task': 'Complete', 'prompt': ''})
        rig.run(20)
        self.assertEqual([(d['id'], d['ok']) for d in rig.kinds('objective_done')],
                         [('terminal', True), ('exit', True)])
        self.assertIsNone(rig.agent.bb.get('goal'))
        self.assertEqual(rig.agent.bb.get('goal_done')['type'], 'arena_run')

        starts = len(rig.kinds('objective_start'))
        rig.run(30)                                             # 목표를 끝낸 뒤에는 과제를 다시 시작하지 않는다
        self.assertEqual(len(rig.kinds('objective_start')), starts)

    def test_without_a_goal_the_task_branch_is_skipped(self):
        rig = TaskRig(goal=None)
        rig.run(20)
        self.assertEqual(rig.kinds('objective_start'), [])
        self.assertGreater(rig.game.x, 10.0)                    # 기본 행동(전진 탐색)은 한다

    def test_press_e_prompt_is_tapped_not_held(self):
        rig = TaskRig()
        rig.ocr.screen['prompt'] = 'Press E'                    # 문 앞
        rig.run(20)
        taps = [i for i in rig.game.intents if i.key == 'e']
        self.assertTrue(taps)
        self.assertTrue(all(i.ms <= 200 for i in taps))

    def test_pitch_is_set_once_per_phase_and_restored_at_the_end(self):
        rig = TaskRig()
        dys = lambda: [i.dy for i in rig.game.intents if i.kind == 'move' and i.dy]
        rig.run(15)
        rig.game.state = 'paused'                               # 과제가 끊겼다 다시 돌아도 또 내리지 않는다
        rig.run(30)
        rig.run(20)
        self.assertEqual(len(dys()), 1)
        self.assertGreater(dys()[0], 0)                         # 단말기 단계: 아래로
        rig.ocr.screen.update({'task': 'Go to the exit'})
        rig.run(20)
        rig.ocr.screen.update({'task': 'Complete'})
        rig.run(20)
        self.assertEqual(len(dys()), 3)
        self.assertEqual(sum(dys()), 0)                         # 끝나면 수평으로 돌아온다
        self.assertEqual(rig.agent.bb.get('pitch_units'), 0)

    def test_press_e_is_tapped_at_most_every_1500ms(self):
        rig = TaskRig()
        rig.ocr.screen['prompt'] = 'Press E'                    # 문이 안 열려 안내가 계속 떠 있다
        rig.run(40)                                             # 4초
        taps = [i for i in rig.game.intents if i.key == 'e']
        self.assertTrue(1 <= len(taps) <= 3, len(taps))         # 매 틱 누르면 40번이다

    def test_recovery_in_the_exit_phase_does_not_reopen_the_terminal_objective(self):
        rig = TaskRig()
        rig.run(10)
        rig.ocr.screen.update({'task': 'Go to the exit', 'prompt': 'Terminal ON'})
        rig.run(20)
        before = ([d['id'] for d in rig.kinds('objective_start')],
                  [(d['id'], d['ok']) for d in rig.kinds('objective_done')])
        self.assertEqual(before, (['terminal', 'exit'], [('terminal', True)]))

        rig.game.state = 'paused'                               # 메뉴가 떠서 복귀가 과제를 끊는다
        rig.run(30)
        self.assertEqual(rig.game.state, 'gameplay')
        self.assertTrue(any(d['class'] == 'menu' for d in rig.kinds('recovery_start')))
        rig.run(20)
        after = ([d['id'] for d in rig.kinds('objective_start')],
                 [(d['id'], d['ok']) for d in rig.kinds('objective_done')])
        self.assertEqual(after, before)                         # 과제가 처음부터 다시 돌아도 사건은 늘지 않는다

        rig.ocr.screen.update({'task': 'Complete', 'prompt': ''})
        rig.run(20)
        self.assertEqual([(d['id'], d['ok']) for d in rig.kinds('objective_done')],
                         [('terminal', True), ('exit', True)])
        self.assertEqual(rig.agent.bb.get('goal_done')['type'], 'arena_run')

    def test_recovery_right_after_completion_still_closes_the_exit_objective(self):
        rig = TaskRig()
        rig.run(10)
        rig.ocr.screen.update({'task': 'Go to the exit', 'prompt': ''})
        rig.run(20)
        rig.game.state = 'paused'                               # 출구에 닿는 순간 메뉴가 뜬다
        rig.ocr.screen.update({'task': 'Complete'})
        rig.run(50)
        self.assertEqual([(d['id'], d['ok']) for d in rig.kinds('objective_done')],
                         [('terminal', True), ('exit', True)])
        self.assertIsNone(rig.agent.bb.get('goal'))


class CountingSlm:
    """services['slm'] 자리에 끼우는 가짜. 어떤 요청이든 부른 것을 적고 거절한다(아레나 트리는 SLM에 묻지 않아야 한다)."""

    def __init__(self) -> None:
        self.asks: list = []

    def ask(self, kind, ctx, **kw) -> bool:
        self.asks.append((kind, kw))
        return False


def landmark_task_card() -> dict:
    """task_card에 지도와 출구·단말기 색 단서를 더한 카드. 단서 접근과 표지 가기는 자세를 읽으므로 지도가 있어야 한다."""
    card = task_card()
    card['map'] = {'pose_source': 'odometry', 'walk_mps': 10.0}       # 가상 게임은 초당 10칸을 걷는다
    card['perception'] = {'landmarks': {'exit': {'hsv_lo': [50, 120, 60], 'hsv_hi': [80, 255, 255],
                                                 'min_area': 0.0003, 'height_m': 0.0},
                                        'terminal': {'hsv_lo': [85, 150, 80], 'hsv_hi': [100, 255, 255],
                                                     'min_area': 0.0003, 'height_m': 1.0}}}
    return card


class ArenaTreeReactionsTest(unittest.TestCase):
    """실제 아레나 과제 트리 위에서 단서 접근 → 표지로 가기 → 탐색, 그리고 문 앞의 E를 본다. SLM에는 묻지 않는다."""

    def make(self, task='Find the terminal', landmarks=False) -> TaskRig:
        rig = TaskRig(card=landmark_task_card() if landmarks else None)
        rig.ocr.screen['task'] = task
        rig.game.x = 0.0                                        # 몇 초를 걸어도 벽(100)에 닿지 않게 한다
        self.slm = CountingSlm()
        rig.agent.services['slm'] = self.slm
        return rig

    def run_until(self, rig, done, limit=80) -> None:
        for _ in range(limit):
            rig.run(1)
            if done():
                return
        self.fail(f'{limit}틱 안에 일어나지 않았다')

    @staticmethod
    def entered(events) -> list:
        return [e['data']['name'] for e in events if e['kind'] == 'subtree_enter']

    @staticmethod
    def taps(rig) -> list:
        return [i for i in rig.game.intents if i.kind == 'tap' and i.key == 'e']

    @staticmethod
    def path(rig) -> list:
        return rig.agent.tree.running_path()

    def to_exit_phase(self, rig) -> None:
        self.run_until(rig, lambda: [d for d in rig.kinds('objective_start') if d['id'] == 'exit'])
        rig.run(5)                                              # 자세가 잡히게 한다

    def to_terminal_phase(self, rig) -> None:
        self.run_until(rig, lambda: [d for d in rig.kinds('objective_start') if d['id'] == 'terminal'])
        rig.run(5)                                              # 자세가 잡히게 한다

    @staticmethod
    def install_cue(rig, kind='exit') -> dict:
        """표지 감시자가 블랙보드 cues에 넣을 값을 시험이 정한다. on이 참이면 지금 막 본(진행 방향 그대로의) kind 단서를 낸다."""
        state = {'on': False}

        def update(snap, pose, last_look_ns, now_ns):
            if not state['on']:
                return {}
            return {kind: {'t_ns': now_ns, 'x': 0.0, 'z': 20.0, 'dist': 5.0, 'heading': pose.yaw,
                           'u': 0.0, 'v': 0.0, 'area': 0.01}}
        rig.agent.landmark_monitor.update = update
        return state

    def test_arena_trees_have_no_slm_leaves(self):
        trees = json.loads((QA_DIR / 'games' / 'arena' / 'trees.json').read_text(encoding='utf-8'))
        text = json.dumps(trees['library'])
        for leaf in ('"locate"', '"target_seen"', '"turn_to_target"', '"doubt_target"'):
            self.assertNotIn(leaf, text)

    def test_the_arena_tree_never_asks_the_slm(self):
        for task in ('Find the terminal', 'Go to the exit'):
            with self.subTest(task=task):
                rig = self.make(task, landmarks=True)
                rig.run(80)
                self.assertEqual(self.slm.asks, [])
                self.assertEqual(rig.agent.report()['slm']['asked'], 0)
                self.assertEqual(rig.agent.report()['tree_errors'], 0)

    def test_terminal_without_a_prompt_is_found_by_exploring(self):
        rig = self.make('Find the terminal')
        rig.run(40)
        self.assertIn('explore_map', self.entered(rig.events))
        self.assertGreater(rig.game.x, 10.0)                    # 안내가 없으면 돌아다닌다
        self.assertEqual(self.taps(rig), [])

    def test_visible_exit_cue_runs_the_approach_leaf(self):
        rig = self.make('Go to the exit', landmarks=True)
        cue = self.install_cue(rig)
        self.to_exit_phase(rig)
        self.assertNotIn('approach_cue', self.path(rig))        # 단서가 없으면 접근하지 않는다
        cue['on'] = True
        self.run_until(rig, lambda: 'approach_cue' in self.path(rig), limit=20)
        self.assertIn('approach_exit', self.path(rig))
        self.assertNotIn('go_to_exit', self.path(rig))
        rig.run(5)
        self.assertIn('w', rig.game.held())                     # 단서 쪽으로 걷는다
        self.assertEqual(rig.agent.report()['tree_errors'], 0)

    def test_known_landmark_without_a_cue_runs_go_to(self):
        rig = self.make('Go to the exit', landmarks=True)
        self.to_exit_phase(rig)
        self.assertEqual(rig.kinds('goto_start'), [])           # 표지를 모르면 가지 않는다
        for _ in range(3):                                      # 3장을 봐야 확정된다(LandmarkConfig.confirm_frames)
            rig.agent.landmarks.observe('exit', rig.clock(), 0.0, 40.0, 5.0)
        self.run_until(rig, lambda: rig.kinds('goto_start'), limit=20)
        self.assertEqual(rig.kinds('goto_start')[0]['kind'], 'exit')
        self.assertNotIn('approach_cue', self.path(rig))

    def test_neither_cue_nor_landmark_explores_the_map(self):
        rig = self.make('Go to the exit', landmarks=True)
        self.install_cue(rig)
        self.to_exit_phase(rig)
        rig.run(10)
        self.assertIn('explore_map', self.path(rig))
        self.assertNotIn('approach_exit', self.path(rig))
        self.assertNotIn('go_to_exit', self.path(rig))
        self.assertEqual(rig.kinds('goto_start'), [])

    def test_cooldown_after_the_approach_lets_the_next_branch_run(self):
        rig = self.make('Go to the exit', landmarks=True)       # 표지는 모르는 채로 단서만 계속 보인다
        cue = self.install_cue(rig)
        self.to_exit_phase(rig)
        cue['on'] = True
        self.run_until(rig, lambda: 'approach_cue' in self.path(rig), limit=20)
        mark = len(rig.events)
        rig.run(70)                                             # approach_cue의 ms(6초)가 차서 FAILURE, 그 뒤 3초는 쉰다
        self.assertNotIn('approach_cue', self.path(rig))
        self.assertIn('explore_map', self.entered(rig.events[mark:]))   # 쉬는 동안(FAILURE) 탐색으로 넘어갔다

    def test_hold_e_read_while_exploring_activates(self):
        rig = self.make('Find the terminal')
        rig.run(10)
        self.assertIn('w', rig.game.held())                     # 탐색으로 걷는 중이다
        rig.ocr.screen['prompt'] = 'Hold E'
        self.run_until(rig, lambda: 'e' in rig.game.held(), limit=10)
        rig.run(10)
        self.assertGreaterEqual(rig.e_held_ticks, 5)            # 단말기를 누르고 있다

    def test_press_e_comes_before_the_cue_approach(self):
        rig = self.make('Go to the exit', landmarks=True)
        cue = self.install_cue(rig)
        self.to_exit_phase(rig)
        cue['on'] = True
        self.run_until(rig, lambda: 'approach_cue' in self.path(rig), limit=20)
        rig.ocr.screen['prompt'] = 'Press E'                    # 접근하는 중에 문 앞 안내가 읽힌다
        self.run_until(rig, lambda: self.taps(rig), limit=20)
        self.assertNotIn('approach_cue', self.path(rig))        # E를 누른 틱에는 접근이 끊긴다

    def test_visible_terminal_cue_runs_the_approach_leaf(self):
        rig = self.make('Find the terminal', landmarks=True)
        cue = self.install_cue(rig, 'terminal')
        self.to_terminal_phase(rig)
        self.assertNotIn('approach_cue', self.path(rig))        # 단서가 없으면 접근하지 않는다
        cue['on'] = True
        self.run_until(rig, lambda: 'approach_cue' in self.path(rig), limit=20)
        self.assertIn('approach_terminal', self.path(rig))
        rig.run(5)
        self.assertIn('w', rig.game.held())                     # 단서 쪽으로 걷는다
        self.assertEqual(rig.agent.report()['tree_errors'], 0)

    def test_terminal_without_a_cue_explores_the_map(self):
        rig = self.make('Find the terminal', landmarks=True)
        self.install_cue(rig, 'terminal')
        self.to_terminal_phase(rig)
        rig.run(10)
        self.assertIn('explore_map', self.path(rig))
        self.assertNotIn('approach_terminal', self.path(rig))
        self.assertNotIn('go_to_terminal', self.path(rig))      # 표지를 모르면 가지 않는다
        self.assertEqual(rig.kinds('goto_start'), [])

    def observe_terminal(self, rig) -> None:
        for _ in range(3):                                      # 3장을 봐야 확정된다(LandmarkConfig.confirm_frames)
            rig.agent.landmarks.observe('terminal', rig.clock(), 0.0, 40.0, 5.0)

    def test_known_terminal_without_a_cue_runs_go_to(self):
        rig = self.make('Find the terminal', landmarks=True)
        self.install_cue(rig, 'terminal')
        self.to_terminal_phase(rig)
        self.assertEqual(rig.kinds('goto_start'), [])           # 표지를 모르면 가지 않는다
        self.observe_terminal(rig)
        self.run_until(rig, lambda: rig.kinds('goto_start'), limit=20)
        self.assertEqual(rig.kinds('goto_start')[0]['kind'], 'terminal')
        self.assertIn('go_to_terminal', self.path(rig))
        self.assertNotIn('explore_map', self.path(rig))         # 탐색 가지는 돌지 않는다
        self.assertNotIn('approach_cue', self.path(rig))
        self.assertEqual(rig.agent.report()['tree_errors'], 0)

    def test_terminal_cue_beats_go_to(self):
        rig = self.make('Find the terminal', landmarks=True)
        cue = self.install_cue(rig, 'terminal')
        self.to_terminal_phase(rig)
        self.observe_terminal(rig)
        cue['on'] = True                                        # 표지를 알아도 단서가 보이면 접근이 먼저다
        self.run_until(rig, lambda: 'approach_cue' in self.path(rig), limit=20)
        self.assertIn('approach_terminal', self.path(rig))
        self.assertNotIn('go_to_terminal', self.path(rig))
        self.assertEqual(rig.kinds('goto_start'), [])

    def test_hold_e_beats_go_to_terminal(self):
        rig = self.make('Find the terminal', landmarks=True)
        self.install_cue(rig, 'terminal')
        self.to_terminal_phase(rig)
        self.observe_terminal(rig)
        self.run_until(rig, lambda: 'go_to_terminal' in self.path(rig), limit=20)
        rig.ocr.screen['prompt'] = 'Hold E'                     # 가는 중에 단말기 안내가 읽힌다
        self.run_until(rig, lambda: 'e' in rig.game.held(), limit=10)
        self.assertNotIn('go_to_terminal', self.path(rig))      # 맨 앞의 켜기 가지가 가기를 끊었다
        self.assertIn('activate', self.path(rig))
        rig.run(10)
        self.assertGreaterEqual(rig.e_held_ticks, 5)            # 단말기를 누르고 있다

    def test_seeded_terminal_runs_go_to_from_the_first_tick(self):
        rig = self.make('Find the terminal', landmarks=True)
        self.install_cue(rig, 'terminal')
        rig.agent.landmarks.seed('terminal', 0.0, 40.0, 3)      # 지난 실행의 표지(frames가 확정 장수 이상)
        self.run_until(rig, lambda: rig.kinds('goto_start'), limit=30)
        self.assertEqual(rig.kinds('goto_start')[0]['kind'], 'terminal')
        self.assertNotIn('explore_map', self.path(rig))
        self.assertEqual(rig.agent.report()['tree_errors'], 0)

    def test_exit_branch_is_unchanged(self):
        trees = json.loads((QA_DIR / 'games' / 'arena' / 'trees.json').read_text(encoding='utf-8'))
        children = trees['library']['seek_exit_once']['children']
        self.assertEqual([c.get('name') or c.get('ref') for c in children],
                         ['open_what_is_in_front', 'approach_exit', 'go_to_exit', 'explore_map'])
        self.assertEqual(children[2]['children'][0]['args'], {'kind': 'exit'})
        self.assertEqual(children[2]['children'][2]['child']['args'], {'kind': 'exit', 'ms': 90000})

    def test_hold_e_read_while_approaching_the_terminal_cuts_the_approach(self):
        rig = self.make('Find the terminal', landmarks=True)
        cue = self.install_cue(rig, 'terminal')
        self.to_terminal_phase(rig)
        cue['on'] = True
        self.run_until(rig, lambda: 'approach_cue' in self.path(rig), limit=20)
        rig.ocr.screen['prompt'] = 'Hold E'                     # 접근하는 중에 단말기 안내가 읽힌다
        self.run_until(rig, lambda: 'e' in rig.game.held(), limit=10)
        self.assertNotIn('approach_cue', self.path(rig))        # 맨 앞의 켜기 가지가 접근을 끊었다
        self.assertIn('activate', self.path(rig))
        # 접근 잎의 halt가 같은 틱에 전진 키 떼기('release')를 보내고 SimGame.held()는 그것을 바로 반영한다(틱이 끝난 뒤에 읽는다)
        self.assertNotIn('w', rig.game.held())
        rig.run(10)
        self.assertGreaterEqual(rig.e_held_ticks, 5)            # 단말기를 누르고 있다

    def test_press_e_comes_before_the_terminal_cue_approach(self):
        rig = self.make('Find the terminal', landmarks=True)
        cue = self.install_cue(rig, 'terminal')
        self.to_terminal_phase(rig)
        cue['on'] = True
        self.run_until(rig, lambda: 'approach_cue' in self.path(rig), limit=20)
        rig.ocr.screen['prompt'] = 'Press E'                    # 단말기를 향해 걷는 중에 문 앞 안내가 읽힌다
        self.run_until(rig, lambda: self.taps(rig), limit=20)
        self.assertNotIn('approach_cue', self.path(rig))        # E를 누른 틱에는 접근이 끊긴다

    def test_cooldown_after_the_terminal_approach_lets_exploring_run(self):
        rig = self.make('Find the terminal', landmarks=True)    # 단서는 계속 보이지만 안내는 끝내 뜨지 않는다
        cue = self.install_cue(rig, 'terminal')
        self.to_terminal_phase(rig)
        cue['on'] = True
        self.run_until(rig, lambda: 'approach_cue' in self.path(rig), limit=20)
        mark = len(rig.events)
        rig.run(70)                                             # approach_cue의 ms(6초)가 차서 FAILURE, 그 뒤 3초는 쉰다
        self.assertNotIn('approach_cue', self.path(rig))
        self.assertIn('explore_map', self.entered(rig.events[mark:]))   # 쉬는 동안(FAILURE) 탐색으로 넘어갔다

    def test_terminal_approach_restarts_after_the_cooldown_while_the_cue_stays(self):
        rig = self.make('Find the terminal', landmarks=True)    # 단서는 계속 보이지만 안내는 끝내 뜨지 않는다
        cue = self.install_cue(rig, 'terminal')
        self.to_terminal_phase(rig)
        cue['on'] = True
        self.run_until(rig, lambda: 'approach_cue' in self.path(rig), limit=20)
        rig.run(70)                                             # 60틱(ms 6초)째에 FAILURE, 쉬는 3초(30틱)는 90틱째까지
        self.assertNotIn('approach_cue', self.path(rig))
        self.run_until(rig, lambda: 'approach_cue' in self.path(rig), limit=30)   # 90틱째(여유 포함 100틱까지)에 다시 시작한다
        self.assertIn('approach_terminal', self.path(rig))
        self.assertEqual(rig.agent.report()['tree_errors'], 0)

    def test_cue_kinds_do_not_mix(self):
        for task, seen in (('Find the terminal', 'exit'), ('Go to the exit', 'terminal')):
            with self.subTest(task=task, seen=seen):
                rig = self.make(task, landmarks=True)
                cue = self.install_cue(rig, seen)
                if task == 'Go to the exit':
                    self.to_exit_phase(rig)
                else:
                    self.to_terminal_phase(rig)
                cue['on'] = True
                for _ in range(30):                             # 다른 종류의 단서만 보이면 한 틱도 접근하지 않는다
                    rig.run(1)
                    self.assertNotIn('approach_cue', self.path(rig))

    def test_arena_terminal_branch_order_and_the_card_cue(self):
        trees = json.loads((QA_DIR / 'games' / 'arena' / 'trees.json').read_text(encoding='utf-8'))
        children = trees['library']['seek_terminal_once']['children']
        self.assertEqual([c.get('name') or c.get('ref') for c in children],
                         ['activate', 'open_what_is_in_front', 'approach_terminal', 'go_to_terminal', 'explore_map'])
        cue, cooldown = children[2]['children']
        self.assertEqual(cue['args'], {'kind': 'terminal', 'max_age_ms': 1000})
        self.assertEqual(cooldown['ms'], 3000)
        self.assertEqual(cooldown['child']['ms'], 8000)
        self.assertEqual(cooldown['child']['child']['args'], {'kind': 'terminal', 'ms': 6000})
        known, unseen, go = children[3]['children']
        self.assertEqual((known['condition'], known['args']), ('landmark_known', {'kind': 'terminal'}))
        self.assertEqual((unseen['type'], unseen['child']['condition'], unseen['child']['args']),
                         ('Inverter', 'cue_seen', {'kind': 'terminal', 'max_age_ms': 1000}))
        self.assertEqual(go['ms'], 95000)
        self.assertEqual((go['child']['action'], go['child']['args']), ('go_to_landmark', {'kind': 'terminal', 'ms': 90000}))
        card = json.loads((QA_DIR / 'games' / 'arena' / 'gamecard.json').read_text(encoding='utf-8'))
        self.assertEqual(card['perception']['landmarks']['terminal'],
                         {'hsv_lo': [85, 150, 80], 'hsv_hi': [100, 255, 255], 'min_area': 0.0003, 'height_m': 1.0})

    def test_press_e_read_before_a_turn_is_not_tapped(self):
        rig = self.make()
        self.run_until(rig, lambda: rig.kinds('objective_start'))
        rig.run(2)
        rig.agent.slow = None                                   # 글자를 읽은 프레임의 시각을 직접 정하려고 대본으로 쓴다

        def script_prompt(t_ns):
            rig.agent.bb.set('text', {
                'task': {'text': 'find the terminal', 'raw': 'Find the terminal', 't_ns': t_ns},
                'prompt': {'text': normalize('Press E'), 'raw': 'Press E', 't_ns': t_ns}})

        def read_then_turn():
            script_prompt(rig.clock() - 100 * MS)               # 100 ms 전 프레임에서 안내를 읽고
            rig.agent.actuator.send(Intent('move', dx=300, dy=0, tag='look'))   # 그 뒤에 돌아섰다
        rig.run(1, each=read_then_turn)
        self.assertEqual(self.taps(rig), [])                    # 돌아선 뒤의 E는 쓸모없다

        rig.run(1, each=lambda: script_prompt(rig.clock()))     # 돈 뒤의 프레임에서 읽은 안내
        self.assertEqual(len(self.taps(rig)), 1)


class FakeAdvisor:
    def __init__(self) -> None:
        self.requests: list = []
        self.result = None
        self.is_busy = False

    def busy(self) -> bool:
        return self.is_busy

    def request(self, kind, system, text, schema, belief_version, image=None, validate=None):
        self.requests.append({'kind': kind, 'text': text, 'belief_version': belief_version, 'image': image})

    def poll(self):
        r, self.result = self.result, None
        return r


class Result:
    def __init__(self, kind, data, belief_version=0, ok=True) -> None:
        self.kind, self.data, self.belief_version, self.ok = kind, data, belief_version, ok


class Looker:
    """TrackingActuator 가운데 다리가 보는 부분(마지막으로 시점을 돌린 시각)만."""

    def __init__(self) -> None:
        self.last_look_ns = -10**18


class Ctx:
    def __init__(self, bb, source, now_ns=0, actuator=None) -> None:
        self.bb = bb
        self.snap = bb.snapshot() if hasattr(bb, 'snapshot') else bb
        self.services = {'frame_source': source}
        self.now_ns = now_ns
        self.actuator = actuator


class LocateBridgeTest(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.game = SimGame(self.clock)
        self.advisor = FakeAdvisor()
        self.events: list = []
        self.looker = Looker()
        self.bridge = SlmBridge(self.advisor, GameCard.from_dict(sim_card()),
                                lambda src, kind, data: self.events.append((kind, data)))
        self.bb = Blackboard({'belief': Belief(state='gameplay', state_class='gameplay', confidence=1.0,
                                               since_ns=0, version=3), 'target': None})

    def ctx(self, now_ms=0):
        return Ctx(self.bb, self.game, now_ns=now_ms * MS, actuator=self.looker)

    def answer(self, where, now_ms, ok=True):
        self.advisor.result = Result('locate_target', {'where': where, 'confidence': 0.9} if ok else None, ok=ok)
        self.bridge.poll(self.bb, now_ms * MS)

    def test_ask_sends_the_frame_and_the_target(self):
        self.assertTrue(self.bridge.ask('locate_target', self.ctx(), target='a green pad'))
        req = self.advisor.requests[0]
        self.assertEqual(req['kind'], 'locate_target')
        self.assertIn('a green pad', req['text'])
        self.assertIsNotNone(req['image'])

    def test_hud_text_is_masked_before_asking(self):
        card = sim_card()
        card['screen'] = {'text_rois': {'task': [0.0, 0.0, 0.5, 0.5]}}
        bridge = SlmBridge(self.advisor, GameCard.from_dict(card), lambda *a: None)
        frame = self.game.latest().image
        before = frame.copy()
        bridge.ask('locate_target', self.ctx(), target='terminal')
        sent = self.advisor.requests[0]['image']
        h, w = sent.shape[:2]
        corner = sent[:h // 2, :w // 2].reshape(-1, 3)
        self.assertTrue((corner == corner[0]).all())                      # 글자 영역은 한 색으로 덮였다
        self.assertTrue((sent[h // 2:, w // 2:] == before[h // 2:, w // 2:]).all())
        self.assertTrue((self.game.latest().image == before).all())        # 원본 프레임은 그대로다

    def test_ask_without_target_or_while_busy_is_refused(self):
        self.assertFalse(self.bridge.ask('locate_target', self.ctx()))
        self.advisor.is_busy = True
        self.assertFalse(self.bridge.ask('locate_target', self.ctx(), target='x'))
        self.assertEqual(self.advisor.requests, [])

    def test_answer_carries_the_time_of_the_question_and_ignores_belief_changes(self):
        self.bridge.ask('locate_target', self.ctx(now_ms=1000), target='a green pad')
        self.advisor.result = Result('locate_target', {'where': 'left', 'confidence': 0.8}, belief_version=1)
        self.bridge.poll(self.bb, 1400 * MS)
        # 답의 시각은 물은 때(그 화면의 시각)다. 답이 늦게 와도 신선도는 화면 기준으로 센다
        self.assertEqual(self.bb.get('target'), {'target': 'a green pad', 'where': 'left', 't_ns': 1000 * MS})
        self.assertEqual(self.events, [('target_located', {'target': 'a green pad', 'where': 'left'})])

    def test_answer_outside_the_vocabulary_is_discarded(self):
        self.bridge.ask('locate_target', self.ctx(), target='a green pad')
        self.answer('behind', 400)
        self.assertIsNone(self.bb.get('target'))
        self.assertEqual(self.bridge.discarded, 1)

    def test_answer_from_before_a_turn_is_discarded(self):
        self.bridge.ask('locate_target', self.ctx(now_ms=1000), target='terminal')
        self.looker.last_look_ns = 1200 * MS                    # 물은 뒤에 시점을 돌렸다
        self.answer('left', 1400)
        self.assertIsNone(self.bb.get('target'))                # 돌기 전 화면의 '왼쪽'으로 또 돌지 않는다
        self.assertEqual((self.bridge.applied, self.bridge.discarded), (0, 1))
        self.bridge.ask('locate_target', self.ctx(now_ms=2000), target='terminal')
        self.answer('center', 2400)                             # 돈 뒤에 새로 물은 답은 쓴다
        self.assertEqual(self.bb.get('target')['where'], 'center')

    def test_a_second_question_waits_for_the_first_answer(self):
        self.assertTrue(self.bridge.ask('locate_target', self.ctx(now_ms=0), target='terminal'))
        # 조언자는 결과가 큐에 있으면 바쁘지 않다고 답한다. 그 틈에 다른 대상을 물으면 답이 뒤바뀐다
        self.assertFalse(self.bridge.ask('locate_target', self.ctx(now_ms=500), target='exit'))
        self.answer('right', 600)
        self.assertEqual(self.bb.get('target')['target'], 'terminal')
        self.assertTrue(self.bridge.ask('locate_target', self.ctx(now_ms=700), target='exit'))

    def test_a_failed_or_lost_answer_does_not_block_later_questions(self):
        self.bridge.ask('locate_target', self.ctx(now_ms=0), target='terminal')
        self.answer(None, 5000, ok=False)                       # 시간 초과 같은 실패
        self.assertTrue(self.bridge.ask('locate_target', self.ctx(now_ms=5100), target='terminal'))
        # 답이 아예 오지 않아도 6초 뒤에는 다시 물을 수 있다
        self.assertFalse(self.bridge.ask('locate_target', self.ctx(now_ms=9000), target='terminal'))
        self.assertTrue(self.bridge.ask('locate_target', self.ctx(now_ms=11200), target='terminal'))

    def test_asking_about_another_target_drops_the_old_answer(self):
        self.bridge.ask('locate_target', self.ctx(), target='terminal')
        self.answer('right', 100)
        self.bridge.ask('locate_target', self.ctx(now_ms=200), target='terminal')
        self.assertIsNotNone(self.bb.get('target'))             # 같은 대상이면 지난 답을 둔다
        self.answer('right', 300)
        self.bridge.ask('locate_target', self.ctx(now_ms=400), target='exit')
        self.assertIsNone(self.bb.get('target'))


def candidate(kind, t0_s, t1_s, state='gameplay'):
    return {'kind': kind, 'severity': 'S2', 't0_ns': int(t0_s * 1e9), 't1_ns': int(t1_s * 1e9),
            'detail': {'state': state}}


class OneShot:
    """정해진 사건에서 후보를 내는 가짜 탐지기."""

    def __init__(self, cands) -> None:
        self._cands = list(cands)

    def feed(self, event):
        if event.get('kind') == 'tick' and self._cands:
            return [self._cands.pop(0)]
        return []


class PerfIncidentDedupeTest(unittest.TestCase):
    def run_pipeline(self, cands, **kw):
        out: list = []
        self.pipe = IncidentPipeline(lambda src, kind, data: out.append((kind, data)),
                                     detectors=[OneShot(cands)], **kw)
        for i in range(len(cands)):
            self.pipe.feed({'t_ns': i, 'src': 't', 'kind': 'tick', 'session': 's', 'data': {}})
        return [d for k, d in out if k == 'incident_candidate']

    def test_two_freezes_ten_seconds_apart_are_two_incidents(self):
        got = self.run_pipeline([candidate('frame_hitch', 15.3, 15.8), candidate('frame_hitch', 26.1, 26.6)])
        self.assertEqual(len(got), 2)

    def test_freezes_within_five_seconds_are_one_incident(self):
        got = self.run_pipeline([candidate('frame_hitch', t, t + 0.5) for t in (0, 2, 4, 6)])
        self.assertEqual([round(d['t0_ns'] / 1e9) for d in got], [0, 6])
        self.assertEqual(self.pipe.stats()['suppressed'], 2)

    def test_a_game_that_freezes_every_second_does_not_flood(self):
        # 30분 동안 1초마다 멎는다. 예전 설정(발생마다)이면 1800건이다
        got = self.run_pipeline([candidate('frame_hitch', t, t + 0.5) for t in range(1800)])
        self.assertEqual(len(got), 50)
        self.assertEqual(self.pipe.stats()['suppressed'], 1750)

    def test_the_cap_is_per_kind(self):
        cands = [candidate('frame_hitch', t * 10, t * 10 + 0.5) for t in range(60)] + [candidate('stutter', 700, 730)]
        got = self.run_pipeline(cands, max_per_kind=3)
        self.assertEqual([d['kind'] for d in got], ['frame_hitch'] * 3 + ['stutter'])

    def test_other_kinds_keep_the_sixty_second_window(self):
        got = self.run_pipeline([candidate('stutter', 0, 30), candidate('stutter', 31, 61)])
        self.assertEqual(len(got), 1)
        got = self.run_pipeline([candidate('stutter', 0, 30), candidate('stutter', 31, 61)],
                                dedupe_s_by_kind={'stutter': 1.0})
        self.assertEqual(len(got), 2)


REG = default_registry()


def spec_tap():
    return {'type': 'Action', 'action': 'tap', 'args': {'key': 'e', 'ms': 80}}


class RepeatNodeTest(unittest.TestCase):
    def tree(self, cooldown_ms):
        spec = {'type': 'Timeout', 'ms': 60000, 'child': {'type': 'Repeat', 'child': {
            'type': 'Cooldown', 'ms': cooldown_ms, 'child': spec_tap()}}}
        return load_tree(spec, REG, {})

    def run_ticks(self, node, ticks):
        sent: list = []

        class Act:
            def send(self, intent):
                sent.append(intent)
                return True
        statuses = []
        for i in range(ticks):
            ctx = TickContext(Blackboard({}), {}, i * 100 * MS, Act())
            statuses.append(node.tick(ctx))
        return statuses, sent

    def test_never_finishes_and_keeps_the_cooldown_between_rounds(self):
        statuses, sent = self.run_ticks(self.tree(1500), 31)    # 3초
        self.assertEqual(set(statuses), {Status.RUNNING})
        self.assertEqual(len(sent), 3)                          # 0초, 1.5초, 3.0초. Retry였다면 16번이다

    def test_needs_a_timeout_ancestor(self):
        problems = validate_tree({'type': 'Repeat', 'child': spec_tap()}, REG, {})
        self.assertTrue(any('Repeat' in p and 'Timeout' in p for p in problems), problems)
        with self.assertRaises(TreeError):
            load_tree({'type': 'Repeat', 'child': spec_tap()}, REG, {})


if __name__ == '__main__':
    unittest.main()
