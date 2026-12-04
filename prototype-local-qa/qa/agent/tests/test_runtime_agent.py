"""런타임 통합 시험. 가상 게임(simgame)으로 지각 → 믿음 → BT → 입력의 한 바퀴와 불변식을 본다."""
import threading
import time
import unittest

import numpy as np

from agent.contracts import Status, UNKNOWN_STATE
from agent.incidents.pipeline import IncidentPipeline
from agent.metrics import continuity
from agent.perception.classifier import RuleClassifier
from agent.runtime.agent import Agent
from agent.slm.advisor import Advisor
from agent.tests.simgame import FakeClock, SimGame, sim_card
from agent.timeline.bus import TimelineBus
from agent.world.gamecard import GameCard

TICK_MS = 100


class WeirdAwareClassifier:
    """가상 게임의 '카드에 없는 화면'을 unknown으로 돌려주는 분류기."""

    def __init__(self, states) -> None:
        self._rules = RuleClassifier(states)

    def predict(self, image, signals=None):
        if int(np.abs(image[:, :, 1].astype(int) - 40).max()) == 0:
            return UNKNOWN_STATE, 0.0
        return self._rules.predict(image, signals)


class BlockingClient:
    """release가 설 때까지 답하지 않는 가짜 SLM."""

    def __init__(self, answer: dict) -> None:
        self.answer = answer
        self.release = threading.Event()
        self.called = threading.Event()

    def ask(self, system, text, schema, image=None, max_tokens=256):
        self.called.set()
        self.release.wait(10)
        return self.answer


class Rig:
    """가상 게임 + 에이전트 + 타임라인."""

    def __init__(self, card=None, **kw) -> None:
        self.clock = FakeClock()
        game_kw = {k: kw.pop(k) for k in ('x', 'trap') if k in kw}
        self.game = SimGame(self.clock, **game_kw)
        self.bus = TimelineBus('test', self.clock)
        self.sub = self.bus.subscribe('test', maxsize=200_000)
        self.card = GameCard.from_dict(card or sim_card())
        kw.setdefault('probe', False)
        self.agent = Agent(self.card, self.game, self.game, clock=self.clock, emit=self.bus.emit,
                           inline_perception=True, **kw)
        self.bus.emit('runtime', 'session_start', {'game': 'sim', 'started_utc': ''})
        self.events: list[dict] = []

    def run(self, ticks: int, before_tick=None) -> None:
        for i in range(ticks):
            self.clock.advance(TICK_MS)
            self.game.step()
            if before_tick is not None:
                before_tick(i)
            self.agent.tick()
        self.events += self.sub.drain()

    def kinds(self, kind: str) -> list[dict]:
        return [e for e in self.events if e['kind'] == kind]

    def keys_sent(self) -> list[str]:
        return [i.key for i in self.game.intents if i.kind in ('tap', 'hold')]


class WalkTest(unittest.TestCase):
    def test_walks_forward_and_reports_progress(self):
        rig = Rig()
        rig.run(60)
        self.assertGreater(rig.game.x, 30)
        self.assertEqual(rig.agent.tree.error_count, 0)
        self.assertTrue(rig.kinds('progress'))
        self.assertEqual(len(rig.kinds('tick_stats')), 60)
        self.assertEqual(rig.agent.report()['missing_defaults'], [])

    def test_root_tree_is_valid_for_the_arena_card(self):
        from pathlib import Path
        card = GameCard.load(Path(__file__).resolve().parents[2] / 'games' / 'arena' / 'gamecard.json')
        clock = FakeClock()
        game = SimGame(clock)
        no_text = type('NoText', (), {'read': lambda self, image: ''})()
        agent = Agent(card, game, game, clock=clock, inline_perception=True, probe=False, ocr=no_text)
        self.assertEqual(agent.missing_defaults, [])
        for _ in range(20):
            clock.advance(TICK_MS)
            game.step()
            agent.tick()
        self.assertEqual(agent.tree.error_count, 0)
        self.assertIn('w', {i.key for i in game.intents})


class RecoveryTest(unittest.TestCase):
    def test_pause_preempts_walking_and_is_recovered(self):
        rig = Rig()
        rig.run(20)
        self.assertIn('w', rig.game.held())
        rig.game.state = 'paused'                       # 교란: 일시정지가 끼어든다
        rig.run(5)                                      # 믿음이 바뀌는 데 3프레임
        self.assertNotIn('w', rig.game.held())          # 과제가 선점돼 키가 떼어졌다(I4)
        rig.run(15)
        self.assertEqual(rig.game.state, 'gameplay')
        starts, ends = rig.kinds('recovery_start'), rig.kinds('recovery_end')
        self.assertEqual([e['data']['class'] for e in starts], ['menu'])
        self.assertTrue(ends[0]['data']['ok'])
        self.assertLess(ends[0]['data']['ms'], 3000)
        self.assertTrue(any(e['data']['expected'] for e in rig.kinds('transition')))
        rig.run(30)
        self.assertIn('w', rig.keys_sent()[-5:])        # 다시 걷는다

    def test_loading_is_waited_out_without_input(self):
        rig = Rig()
        rig.run(10)
        rig.game.start_loading(2000)
        rig.run(5)
        n = len(rig.game.intents)
        rig.run(10)                                     # 로딩 중에는 아무것도 누르지 않는다
        self.assertEqual([i for i in rig.game.intents[n:] if i.kind in ('tap', 'hold')], [])
        rig.run(20)
        self.assertEqual(rig.game.state, 'gameplay')
        self.assertTrue(rig.kinds('recovery_end')[0]['data']['ok'])

    def test_death_is_recovered_by_the_respawn_macro(self):
        rig = Rig()
        rig.run(10)
        rig.game.state = 'dead'
        rig.run(20)
        self.assertEqual(rig.game.state, 'gameplay')
        self.assertIn('enter', rig.keys_sent())

    def test_pause_that_never_resumes_is_reported_as_failed_recovery_and_softlock(self):
        rig = Rig()
        pipeline = IncidentPipeline(rig.bus.emit)
        rig.run(10)
        rig.game.state = 'paused'
        rig.game.accept_escape = False                  # 주입 버그: 메뉴가 닫히지 않는다
        rig.run(130)                                    # 메뉴 예산 10초를 넘긴다
        for ev in rig.events:
            pipeline.feed(ev)
        ends = [e for e in rig.kinds('recovery_end') if e['data']['class'] == 'menu']
        self.assertEqual(len(ends), 1)
        self.assertFalse(ends[0]['data']['ok'])
        self.assertGreaterEqual(len(rig.kinds('expectation_violation')), 3)
        self.assertEqual(rig.agent.tree.error_count, 0)
        candidates = [e for e in rig.sub.drain() if e['kind'] == 'incident_candidate']
        self.assertIn('softlock', [c['data']['kind'] for c in candidates])


class FixedConfidenceClassifier:
    """규칙 분류기의 답 중 state의 신뢰도만 conf로 바꾼다(kNN이 0.5대로 맞힌 메뉴를 흉내)."""

    def __init__(self, states, state, conf) -> None:
        self._rules, self._state, self._conf = RuleClassifier(states), state, conf

    def predict(self, image, signals=None):
        s, c = self._rules.predict(image, signals)
        return (s, self._conf) if s == self._state else (s, c)


class MenuBackConfidenceTest(unittest.TestCase):
    """menu_back(Esc)은 믿음 신뢰도 0.6 이상일 때만. 전이 매크로(여기서도 Esc)는 신뢰도와 상관없이 그대로 돈다."""

    def taps(self, conf):
        card = sim_card()
        rig = Rig(card, classifier=FixedConfidenceClassifier(card['states'], 'paused', conf))
        rig.run(10)
        rig.game.state = 'paused'
        rig.game.accept_escape = False                  # 메뉴가 닫히지 않는다
        rig.run(175)                                    # 메뉴 예산 10초를 넘긴다
        self.assertEqual(rig.agent.beliefs.current().state, 'paused')
        self.assertEqual(rig.agent.tree.error_count, 0)
        escapes = [i for i in rig.game.intents if i.kind == 'tap' and i.key == 'escape']
        return sum(1 for i in escapes if i.tag == 'menu_back'), sum(1 for i in escapes if i.tag != 'menu_back')

    def test_confident_menu_still_gets_menu_back(self):
        for conf in (0.9, 0.6):
            with self.subTest(conf=conf):
                back, macro = self.taps(conf)
                self.assertGreater(back, 0)
                self.assertGreater(macro, 0)

    def test_low_confidence_menu_gets_no_menu_back(self):
        # 16차 20261205-054241: kNN intro_splash 0.52 믿음에서 menu_back이 진짜 일시정지 메뉴를 열었다
        back, macro = self.taps(0.52)
        self.assertEqual(back, 0)
        self.assertGreater(macro, 0)                    # 전이 매크로는 그대로


def cutscene_card():
    """가상 게임 카드에 cutscene 상태(규칙 없음, 분류기가 정한다)와 skip 조작(k)을 더한다."""
    card = sim_card()
    gameplay = card['states'].pop('gameplay')
    card['states']['cutscene'] = {'class': 'cutscene', 'detect': []}
    card['states']['gameplay'] = gameplay
    card['controls']['skip'] = {'key': 'k'}
    card['default_actions']['cutscene'] = 'recover_cutscene'
    return card


class CutsceneWhile:
    """when()이 참인 동안 화면을 cutscene(0.9)으로 읽는 분류기. 아니면 카드 규칙대로."""

    def __init__(self, states, when) -> None:
        self._rules, self.when = RuleClassifier(states), when

    def predict(self, image, signals=None):
        return ('cutscene', 0.9) if self.when() else self._rules.predict(image, signals)


class CutsceneSkipSafetyNetTest(unittest.TestCase):
    """skip을 10번(3초 간격) 눌러도 믿음이 cutscene이면 사건 하나를 내고 60초 동안 gameplay 가지를 돈 뒤 다시 건너뛴다."""

    def test_cutscene_that_skip_does_not_end_hands_control_to_gameplay(self):
        # 19차 20261205-063440: 게임 화면을 809초 동안 cutscene으로 읽어 Space를 266번 눌렀다
        card = cutscene_card()
        forced = {'on': False}
        rig = Rig(card, classifier=CutsceneWhile(card['states'], lambda: forced['on']))
        rig.run(10)
        forced['on'] = True
        start = rig.clock()
        rig.run(1000)                                   # 100초
        self.assertEqual(rig.agent.tree.error_count, 0)
        sec = lambda e: (e['t_ns'] - start) / 1e9
        skips = [sec(e) for e in rig.kinds('intent') if e['data'].get('tag') == 'skip']
        gave_up = rig.kinds('cutscene_skip_ineffective')
        self.assertEqual(len(gave_up), 1)
        self.assertEqual(gave_up[0]['src'], 'bt')
        self.assertEqual(gave_up[0]['data'], {'skips': 10, 'handover_ms': 60_000})
        t_give = sec(gave_up[0])
        self.assertTrue(30 <= t_give <= 33, t_give)
        self.assertEqual(len([t for t in skips if t < t_give]), 10)
        handover = [e for e in rig.kinds('intent') if t_give < sec(e) < t_give + 60]
        self.assertFalse([e for e in handover if e['data'].get('tag') == 'skip'])
        self.assertIn('w', {e['data'].get('key') for e in handover})   # 앞으로 걷는다
        # 시간 기반 회전: explore_forward의 시점 돌리기와 unstuck의 뒤로·회전(벽 앞에서 앞만 밀지 않는다)
        self.assertGreaterEqual(sum(1 for e in handover if e['data'].get('kind') == 'move' and e['data'].get('dx')), 4)
        self.assertIn('s', {e['data'].get('key') for e in handover})
        self.assertTrue([t for t in skips if t > t_give + 60], '넘긴 시간이 끝나면 다시 건너뛴다')
        self.assertEqual(rig.agent.beliefs.current().state, 'cutscene')

    def test_cutscene_that_skip_ends_is_skipped_as_before(self):
        card = cutscene_card()
        skipped = lambda: any(i.key == 'k' for i in rig.game.intents)
        rig = Rig(card, classifier=CutsceneWhile(card['states'], lambda: not skipped()))
        rig.run(60)
        self.assertEqual(rig.agent.tree.error_count, 0)
        self.assertEqual(sum(1 for i in rig.game.intents if i.key == 'k'), 1)
        self.assertEqual(rig.kinds('cutscene_skip_ineffective'), [])
        self.assertEqual(rig.agent.beliefs.current().state, 'gameplay')

    def test_card_without_skip_keeps_the_plain_cutscene_branch(self):
        from agent.runtime.trees import build_root, core_library
        for skip, body in ((None, 'Subtree'), ({'note': '키 없음'}, 'Subtree'), ({'key': 'k'}, 'Sequence')):
            card = cutscene_card()
            if skip is None:
                del card['controls']['skip']
            else:
                card['controls']['skip'] = skip
            gc = GameCard.from_dict(card)
            root = build_root(gc, core_library(gc))
            branch = next(c for c in root['children'] if c.get('name') == 'recover_cutscene_branch')
            self.assertEqual(branch['children'][1]['type'], body)
            others = [c['children'][1] for c in root['children'] if str(c.get('name', '')).startswith('recover_')
                      and c['name'] != 'recover_cutscene_branch']
            self.assertTrue(all(b['type'] == 'Subtree' for b in others))   # 메뉴·금지·다른 부류는 그대로


class CutsceneHandoverEdgesTest(unittest.TestCase):
    def forced_rig(self, card):
        forced = {'on': False}
        rig = Rig(card, classifier=CutsceneWhile(card['states'], lambda: forced['on']))
        rig.run(10)
        return rig, forced

    def test_menu_or_forbidden_belief_preempts_the_handover_and_releases_keys(self):
        for forbidden in (False, True):
            with self.subTest(forbidden=forbidden):
                card = cutscene_card()
                if forbidden:
                    card['rules']['forbidden_states'] = ['paused']
                rig, forced = self.forced_rig(card)
                forced['on'] = True
                rig.run(450)                                # 넘김(31~91초) 안
                self.assertEqual(len(rig.kinds('cutscene_skip_ineffective')), 1)
                t_give = rig.kinds('cutscene_skip_ineffective')[0]['t_ns']
                holds = [e for e in rig.kinds('intent') if e['t_ns'] > t_give and e['data'].get('kind') == 'hold']
                self.assertTrue(holds, '넘김 동안 걷는다')
                forced['on'] = False
                rig.game.state = 'paused'
                rig.game.accept_escape = False
                rig.run(5)                                  # 믿음이 바뀌는 데 3프레임
                self.assertEqual(rig.agent.beliefs.current().state, 'paused')
                self.assertFalse(rig.game.held() & {'w', 's', 'a', 'd'}, '선점되어 이동 키가 떼어졌다')
                switched = rig.clock()
                rig.run(100)
                later = [e for e in rig.kinds('intent') if e['t_ns'] > switched]
                self.assertFalse([e for e in later if e['data'].get('kind') == 'hold'], '메뉴·금지에서 걷지 않는다')
                self.assertFalse([e for e in later if e['data'].get('tag') == 'skip'])
                self.assertEqual(rig.agent.tree.error_count, 0)
                if forbidden:
                    self.assertTrue(rig.agent.forbidden_entered)
                else:
                    self.assertIn('menu', [e['data']['class'] for e in rig.kinds('recovery_start')])

    def test_skip_count_restarts_after_a_gameplay_belief(self):
        rig, forced = self.forced_rig(cutscene_card())
        forced['on'] = True
        rig.run(150)                                        # 15초: skip 5번
        forced['on'] = False
        rig.run(30)                                         # gameplay 믿음
        self.assertEqual(rig.agent.beliefs.current().state, 'gameplay')
        forced['on'] = True
        second = rig.clock()
        rig.run(400)
        gave_up = rig.kinds('cutscene_skip_ineffective')
        self.assertEqual(len(gave_up), 1)
        t_give = gave_up[0]['t_ns']
        self.assertTrue(30 <= (t_give - second) / 1e9 <= 33, (t_give - second) / 1e9)
        skips = [e['t_ns'] for e in rig.kinds('intent') if e['data'].get('tag') == 'skip']
        self.assertEqual(len([t for t in skips if t < second]), 5)
        self.assertEqual(len([t for t in skips if second <= t < t_give]), 10)   # 처음부터 다시 센다

    def test_root_children_order_is_unchanged(self):
        from agent.runtime.trees import build_root, core_library
        guard_probe = {'type': 'Action', 'action': 'noop', 'args': {}, 'name': 'probe'}
        expected = ['safety_stop', 'blind', 'forbidden', 'recover_loading_branch', 'recover_cutscene_branch',
                    'recover_dialog_branch', 'recover_menu_branch', 'recover_dead_branch', 'recover_unknown_branch',
                    'stuck', 'probe', 'plan', 'task_reach_end', 'explore_forward']
        for skip in (None, {'key': 'k'}):
            card = cutscene_card()
            if skip is None:
                del card['controls']['skip']
            gc = GameCard.from_dict(card)
            root = build_root(gc, core_library(gc), probe_branch=guard_probe, task_subtrees={'reach_end': 'explore_roam'})
            names = [c.get('name') or c.get('ref') for c in root['children']]
            self.assertEqual(names, expected, skip)


class StuckTest(unittest.TestCase):
    def test_wall_is_detected_as_stuck_and_the_ladder_gets_out(self):
        rig = Rig(x=96.0)
        rig.run(120)
        starts = [e for e in rig.kinds('recovery_start') if e['data']['class'] == 'stuck']
        ends = [e for e in rig.kinds('recovery_end') if e['data']['class'] == 'stuck']
        self.assertTrue(starts)
        self.assertTrue(ends and ends[0]['data']['ok'])
        self.assertIn('s', rig.keys_sent())             # 사다리의 첫 칸: 뒤로

    def test_trap_exhausts_the_ladder_and_becomes_a_terrain_stuck_candidate(self):
        rig = Rig(x=96.0, trap=True)
        pipeline = IncidentPipeline(rig.bus.emit)
        rig.run(160)
        ends = [e for e in rig.kinds('recovery_end') if e['data']['class'] == 'stuck']
        self.assertTrue(ends)
        self.assertFalse(ends[0]['data']['ok'])
        for ev in rig.events:
            pipeline.feed(ev)
        candidates = [e for e in rig.sub.drain() if e['kind'] == 'incident_candidate']
        self.assertIn('terrain_stuck', [c['data']['kind'] for c in candidates])
        self.assertEqual(rig.agent.tree.error_count, 0)


class SafetyTest(unittest.TestCase):
    def test_stale_frames_release_keys_and_stop_moving(self):
        rig = Rig()
        rig.run(20)
        self.assertIn('w', rig.game.held())
        rig.game.freeze_capture()                       # 캡처가 멎는다(I7)
        rig.run(5)
        self.assertEqual(rig.game.held(), set())
        n = len(rig.game.intents)
        rig.run(10)
        self.assertEqual([i for i in rig.game.intents[n:] if i.kind in ('tap', 'hold')], [])

    def test_stopped_actuator_gets_no_input_and_ticks_survive(self):
        rig = Rig()
        rig.run(10)
        rig.game.is_stopped = True
        n = len(rig.game.intents)
        rig.run(20)
        self.assertEqual(len(rig.game.intents), n)
        self.assertEqual(rig.agent.tree.error_count, 0)

    def test_every_card_state_has_an_action(self):
        expected = {'gameplay': 'gameplay', 'paused': 'menu', 'loading': 'loading', 'dead': 'dead',
                    'weird': 'unknown'}
        for state, cls in expected.items():
            with self.subTest(state=state):
                card = sim_card()
                rig = Rig(card=card, classifier=WeirdAwareClassifier(card['states']))
                rig.run(5)
                rig.game.state = state
                rig.game.accept_escape = False                # 그 상태에 머물게 한다
                if state == 'loading':
                    rig.game.start_loading(60_000)
                seen = set()
                statuses = set()

                def note(_i):
                    seen.add(rig.agent.bb.get('belief').state_class)
                    statuses.add(rig.agent._last_status)

                rig.run(15, before_tick=note)
                self.assertIn(cls, seen)                      # 그 부류로 실제로 들어갔다
                self.assertEqual(rig.agent.tree.error_count, 0)
                self.assertNotIn(Status.FAILURE, statuses)    # 어떤 부류에서도 루트가 행동을 고른다(I2)


class SlmTest(unittest.TestCase):
    def test_slow_slm_never_blocks_ticks_and_its_answer_is_applied(self):
        clock_card = sim_card()
        client = BlockingClient({'state': 'paused', 'confidence': 0.9})
        rig = Rig(card=clock_card, classifier=WeirdAwareClassifier(clock_card['states']))
        advisor = Advisor(client, clock=rig.clock, emit=rig.bus.emit, deadline_ms=600_000)
        rig.agent.slm._advisor = advisor
        try:
            rig.run(10)
            rig.game.state = 'weird'                     # 카드에 없는 화면
            rig.run(20)                                  # 1초 넘게 모르는 화면이면 묻는다
            self.assertTrue(client.called.wait(2))       # SLM에 물었다
            t0 = time.perf_counter()
            rig.run(50)                                  # SLM이 답을 붙잡고 있는 동안에도 틱은 돈다(I1)
            self.assertLess(time.perf_counter() - t0, 5.0)
            self.assertEqual(rig.game.state, 'weird')
            client.release.set()
            deadline = time.perf_counter() + 3
            while advisor.busy() and time.perf_counter() < deadline:
                time.sleep(0.01)
            rig.run(30)                                  # 답(일시정지 화면)을 받아 메뉴 복귀를 실행한다
            self.assertEqual(rig.game.state, 'gameplay')
            self.assertEqual(rig.agent.slm.applied, 1)
        finally:
            client.release.set()
            advisor.stop()

    def test_slm_answer_for_an_old_situation_is_discarded(self):
        card = sim_card()
        client = BlockingClient({'state': 'dead', 'confidence': 0.9})
        rig = Rig(card=card, classifier=WeirdAwareClassifier(card['states']))
        advisor = Advisor(client, clock=rig.clock, emit=rig.bus.emit, deadline_ms=600_000)
        rig.agent.slm._advisor = advisor
        try:
            rig.run(10)
            rig.game.state = 'weird'
            rig.run(20)
            self.assertTrue(client.called.wait(2))
            rig.game.state = 'gameplay'                  # 답이 오기 전에 상황이 바뀐다
            rig.run(10)
            client.release.set()
            deadline = time.perf_counter() + 3
            while advisor.busy() and time.perf_counter() < deadline:
                time.sleep(0.01)
            rig.run(10)
            self.assertEqual(rig.agent.slm.applied, 0)   # 낡은 답은 쓰지 않는다(I5)
            self.assertEqual(rig.agent.slm.discarded, 1)
            self.assertNotIn('enter', rig.keys_sent())
        finally:
            client.release.set()
            advisor.stop()


class ProbeTest(unittest.TestCase):
    def test_probe_runs_between_progress_and_returns(self):
        card = sim_card(allowed=['wall_rub', 'jump_spam', 'interact_spam'], max_ms=4000)
        rig = Rig(card=card, probe=True)
        rig.run(150)
        starts, ends = rig.kinds('probe_start'), rig.kinds('probe_end')
        self.assertTrue(starts)
        self.assertTrue(rig.kinds('probe_action'))
        self.assertTrue(ends)
        self.assertTrue(ends[0]['data']['returned'])     # 탐침 뒤 진행으로 돌아왔다(B3)
        self.assertEqual(rig.agent.bb.get('mode'), 'progress')
        self.assertEqual(rig.agent.tree.error_count, 0)
        self.assertGreater(ends[0]['t_ns'], starts[0]['t_ns'])
        after = [e for e in rig.kinds('progress') if e['t_ns'] > starts[0]['t_ns']]
        self.assertTrue(after)                           # 돌아왔다는 판정은 진행 사건에 근거한다
        kind = starts[0]['data']['kind']
        if kind == 'jump_spam':
            self.assertGreater(rig.game.jumps, 0)
        elif kind == 'interact_spam':
            self.assertGreater(rig.game.interacts, 0)
        else:
            self.assertTrue([i for i in rig.game.intents if i.kind == 'move'])

    def test_pause_during_probe_preempts_it_and_recovery_wins(self):
        card = sim_card(allowed=['wall_rub'], max_ms=5000)
        rig = Rig(card=card, probe=True)
        rig.run(8)
        self.assertTrue(rig.kinds('probe_start'))
        rig.game.state = 'paused'                        # 탐침 도중 일시정지
        rig.run(25)
        self.assertEqual(rig.game.state, 'gameplay')
        self.assertEqual(rig.agent.bb.get('mode'), 'progress')
        rig.run(120)
        ends = rig.kinds('probe_end')
        self.assertEqual(ends[0]['data']['reason'], 'preempted')
        self.assertEqual(rig.agent.tree.error_count, 0)

    def test_stuck_is_not_declared_while_probing_a_wall(self):
        card = sim_card(allowed=['wall_rub'], max_ms=5000)
        rig = Rig(card=card, probe=True, x=99.0)
        rig.run(45)                                      # 벽에 대고 비비는 동안
        probing = [e for e in rig.events if e['kind'] in ('probe_start', 'probe_end')]
        self.assertTrue(probing)
        t_end = next((e['t_ns'] for e in rig.events if e['kind'] == 'probe_action'), None)
        stuck = [e for e in rig.kinds('recovery_start') if e['data']['class'] == 'stuck'
                 and t_end is not None and e['t_ns'] < t_end + int(4e9)]
        self.assertEqual(stuck, [])


class ReviewFixTest(unittest.TestCase):
    def test_menu_then_loading_is_two_recoveries_with_their_own_budgets(self):
        rig = Rig()
        rig.run(10)
        rig.game.state = 'paused'
        rig.game.accept_escape = False
        rig.run(8)
        rig.game.start_loading(3000)                     # 메뉴에서 불러오기 → 로딩
        rig.run(50)
        ends = rig.kinds('recovery_end')
        self.assertEqual([e['data']['class'] for e in ends], ['menu', 'loading'])
        self.assertTrue(all(e['data']['ok'] for e in ends))

    def test_perception_that_stops_producing_observations_makes_the_agent_blind(self):
        class Broken:
            def __init__(self, inner):
                self.inner = inner
                self.broken = False

            def predict(self, image, signals=None):
                if self.broken:
                    raise RuntimeError('classifier down')
                return self.inner.predict(image, signals)

        card = sim_card()
        broken = Broken(RuleClassifier(card['states']))
        rig = Rig(card=card, classifier=broken)
        rig.run(20)
        self.assertIn('w', rig.game.held())
        broken.broken = True                             # 캡처는 살아 있지만 관측이 더 나오지 않는다
        rig.run(6)
        self.assertEqual(rig.game.held(), set())         # 낡은 믿음으로 계속 걷지 않는다(I7)

    def test_state_listed_as_forbidden_stops_play_even_if_its_class_is_gameplay(self):
        card = sim_card(allowed=['interact_spam'])
        card['states']['paused']['class'] = 'gameplay'   # 온라인 자유 이동처럼, 겉보기에는 게임플레이
        card['rules']['forbidden_states'] = ['paused']
        del card['default_actions']['menu']
        card['transitions'] = [t for t in card['transitions'] if t['from'] != 'paused']
        rig = Rig(card=card, probe=True)
        rig.run(60)                                      # 첫 탐침과 복귀 확인이 끝나기를 기다린다
        rig.game.state = 'paused'
        rig.game.accept_escape = False
        rig.run(5)
        n = len(rig.kinds('probe_start'))
        rig.run(400)
        self.assertTrue(rig.agent.forbidden_entered)
        self.assertEqual(len(rig.kinds('probe_start')), n)    # 금지 상태에서는 탐침하지 않는다
        self.assertNotIn('w', rig.game.held())

    def test_a_failing_monitor_does_not_end_the_run(self):
        rig = Rig()
        rig.run(10)

        def boom(*a, **k):
            raise RuntimeError('monitor bug')

        rig.agent.progress.update = boom
        rig.run(20)
        self.assertEqual(rig.agent.ticks, 30)
        self.assertEqual(rig.agent.monitor_errors, 20)
        self.assertIn('w', rig.game.held())              # 게임 진행은 이어진다

    def test_slow_route_progress_is_still_progress(self):
        from agent.contracts import INITIAL_BELIEF, Belief, Observation
        from agent.runtime.monitors import ProgressMonitor
        events = []
        card = GameCard.from_dict(sim_card())
        monitor = ProgressMonitor(card, lambda *a: events.append(a))
        belief = Belief('gameplay', 'gameplay', 0, 1, 1.0)
        route = 1.0
        for tick in range(300):                          # 틱마다 0.05 %씩 줄어드는 느린 진행
            route -= 0.0005
            obs = Observation(tick, tick, 'gameplay', 1.0, {'route_remaining': route})
            monitor.update({'belief': belief, 'obs': obs, 'mode': 'progress'}, None, tick * 100_000_000)
        self.assertGreaterEqual(len(events), 20)


class MetricsTest(unittest.TestCase):
    def test_timeline_of_a_run_feeds_the_continuity_metrics(self):
        rig = Rig()
        rig.run(30)
        rig.game.state = 'paused'
        rig.run(40)
        rig.bus.emit('runtime', 'session_end', {'reason': 'done'})
        rig.events += rig.sub.drain()
        recovery = continuity.recovery_stats(rig.events)
        self.assertIn('menu', repr(recovery))            # 복귀 통계에 메뉴가 잡힌다
        health = continuity.control_health(rig.events)
        self.assertEqual(health['ticks'], 70)
        segments = continuity.uninterrupted_segments(rig.events)
        self.assertEqual(len(segments), 1)               # 개입 없이 한 구간으로 끝났다
        self.assertEqual(segments[0]['reason'], 'session_end')


if __name__ == '__main__':
    unittest.main()
