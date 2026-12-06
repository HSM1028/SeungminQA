"""Navigator 배선(Agent 조립) 시험. 꺼짐(QA_NAV 없음 또는 카드에 mission.nav 없음)이면 입력 열(행동)이 nav 절 없는 카드와 같고,
켜지면 nav 가지·사건·summary가 생긴다. 시험: python -m unittest agent.tests.test_nav_agent"""
import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from agent.contracts import Status
from agent.runtime.agent import Agent
from agent.runtime.navigator import NavCommand
from agent.runtime.mission_dist import dist_bias_enabled
from agent.runtime.mission_heading import loop_heading_enabled
from agent.runtime.mission_trees import NAV_BRANCH
from agent.runtime.nav_wiring import nav_enabled
from agent.tests.simgame import FakeClock, SimGame
from agent.tests.test_nav_trees import NoText, game_files
from agent.timeline.bus import TimelineBus
from agent.timeline.store import JsonlWriter, read_events
from agent.world.gamecard import GameCard

TICK_MS = 100


def card_without_nav(card):
    d = copy.deepcopy(json.loads(Path(card.base_dir, 'gamecard.json').read_text(encoding='utf-8')))
    d['mission'].pop('nav')
    return GameCard.from_dict(d, base_dir=card.base_dir)


def make(card, gt, env, memory=None, emit_to=None):
    clock = FakeClock()
    game = SimGame(clock)
    bus = TimelineBus('t', clock)
    sub = bus.subscribe('t', maxsize=200_000)
    with mock.patch.dict(os.environ, env, clear=False):
        os.environ.pop('QA_NAV', None) if 'QA_NAV' not in env else None
        agent = Agent(card, game, game, clock=clock, emit=bus.emit, inline_perception=True, probe=False, ocr=NoText(),
                      marker_ocr=NoText(), depth=False, place=False, extra_library=gt.get('library'),
                      task_subtrees=gt.get('tasks'), goal=gt.get('default_goal'), nav_memory=memory)
    return agent, clock, game, bus, sub


def run(agent, clock, game, sub, ticks):
    for _ in range(ticks):
        clock.advance(TICK_MS)
        game.step()
        agent.tick()
    return sub.drain()


def inputs(events):
    return [(e['kind'], json.dumps(e['data'], sort_keys=True, default=str)) for e in events if e['kind'] in ('intent', 'input_sent', 'input_released')]


class NavAgentOffTest(unittest.TestCase):
    def setUp(self):
        self.card, self.gt = game_files('cyberpunk2077')

    def test_off_flag_unset(self):
        agent, *_ = make(self.card, self.gt, {})
        self.assertFalse(agent.nav_on)
        self.assertIsNone(agent.nav)
        self.assertNotIn('nav', agent.report())
        self.assertEqual(agent.dist_bias is not None, dist_bias_enabled(self.card))
        self.assertEqual(agent.loop_heading is not None, loop_heading_enabled(self.card))

    def test_flag_on_but_card_has_no_nav_clause(self):
        card = card_without_nav(self.card)
        self.assertFalse(nav_enabled(card, {'QA_NAV': '1'}))
        agent, *_ = make(card, self.gt, {'QA_NAV': '1'})
        self.assertIsNone(agent.nav)
        self.assertNotIn('nav', agent.report())

    def test_off_inputs_equal_card_without_nav_clause(self):
        a1, c1, g1, _, s1 = make(self.card, self.gt, {})
        card2 = card_without_nav(self.card)
        a2, c2, g2, _, s2 = make(card2, self.gt, {'QA_NAV': '1'})
        e1, e2 = run(a1, c1, g1, s1, 250), run(a2, c2, g2, s2, 250)
        self.assertTrue(inputs(e1))
        self.assertEqual(inputs(e1), inputs(e2))
        self.assertNotIn('nav_start', {e['kind'] for e in e1})


class NavAgentOnTest(unittest.TestCase):
    def setUp(self):
        self.card, self.gt = game_files('cyberpunk2077')

    def test_on_wires_branch_and_disables_bias_monitors(self):
        agent, *_ = make(self.card, self.gt, {'QA_NAV': '1'})
        self.assertTrue(agent.nav_on)
        self.assertIsNone(agent.dist_bias)
        self.assertIsNone(agent.loop_heading)
        names = [c.name for c in agent.tree.root.children]
        self.assertIn(NAV_BRANCH, names)
        self.assertLess(names.index('task_mission'), names.index(NAV_BRANCH))
        self.assertLess(names.index(NAV_BRANCH), names.index('route'))

    def test_nav_runs_after_upper_escape_and_before_strategy(self):
        agent, *_ = make(self.card, self.gt, {'QA_NAV': '1'})
        order = []

        class Rec:
            def __init__(self, name, real=None):
                self.name, self.real = name, real

            def update(self, *a, **k):
                order.append(self.name)

        agent.upper_escape = Rec('upper_escape')
        agent.strategy = Rec('strategy')
        agent._nav_tick = lambda now: order.append('nav')
        agent._monitors(agent.bb.snapshot(), agent.bb.snapshot().get('belief'), 0)
        self.assertEqual(order, ['upper_escape', 'nav', 'strategy'])

    def test_events_reach_timeline_and_summary_has_nav(self):
        agent, clock, game, bus, sub = make(self.card, self.gt, {'QA_NAV': '1'})
        events = run(agent, clock, game, sub, 300)
        kinds = [e['kind'] for e in events]
        self.assertIn('nav_start', kinds)
        self.assertIn('nav_end', kinds)
        self.assertEqual(agent.monitor_errors, 0, agent.last_monitor_error)
        nav = agent.report()['nav']
        for key in ('per_choice', 'breaks', 'commit_kept_ratio', 'unknown_ratio', 'owner_ms', 'nav_own_ratio',
                    'safety_net_ratio', 'switch_latency_ms', 'refail_picks'):
            self.assertIn(key, nav)
        agent.shutdown()
        self.assertEqual(agent.monitor_errors, 0)

    def test_timeline_file_roundtrip(self):
        agent, clock, game, bus, sub = make(self.card, self.gt, {'QA_NAV': '1'})
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'timeline.jsonl'
            writer = JsonlWriter(str(path), bus.subscribe('w', maxsize=200_000))
            writer.start()
            run(agent, clock, game, sub, 300)
            agent.shutdown()
            bus.close()
            writer.stop(5)
            kinds = {e['kind'] for e in read_events(str(path))}
        self.assertIn('nav_start', kinds)
        self.assertIn('nav_end', kinds)

    def test_shutdown_halts_with_nav_end(self):
        agent, clock, game, bus, sub = make(self.card, self.gt, {'QA_NAV': '1'})
        run(agent, clock, game, sub, 30)
        agent.shutdown()
        ends = [e for e in sub.drain() if e['kind'] == 'nav_end']
        self.assertTrue(ends)
        self.assertEqual(ends[-1]['data']['reason'], 'halt')


class _FailLeaf:
    """steer_to_marker 대역: 시작하자마자 FAILURE(구조적 몸통 실패)."""

    def start(self, ctx):
        pass

    def tick(self, ctx):
        return Status.FAILURE

    def halt(self, ctx):
        pass


class NavBodyFailureIntegrationTest(unittest.TestCase):
    """실제 BT·Agent로: 몸통 FAILURE → set_bb 표지 → 다음 틱 감시자가 body_failed=True를 그 틱에만 넘긴다."""

    def build(self, choice):
        card, gt = game_files('cyberpunk2077')

        def swap(registry):
            registry._actions.pop('steer_to_marker')
            registry.register_action('steer_to_marker', _FailLeaf)

        clock = FakeClock()
        game = SimGame(clock)
        with mock.patch.dict(os.environ, {'QA_NAV': '1'}):
            agent = Agent(card, game, game, clock=clock, inline_perception=True, probe=False, ocr=NoText(), marker_ocr=NoText(),
                          depth=False, place=False, extra_library=gt.get('library'), task_subtrees=gt.get('tasks'),
                          goal=gt.get('default_goal'), register=swap)
        calls = []

        def update(inp, owner, body_failed=False):
            calls.append((owner, body_failed))
            bb = {'choice': choice, 'seq': 1, 'since_ns': 0, 'until_ns': 10**15, 'key': 'k', 'last': None, 'last_ok': None,
                  'last_goal_delta': None}
            return NavCommand(choice, 1, False, bb, ())

        agent.nav.navigator.update = update
        return agent, clock, game, calls

    def test_structural_failure_sets_flag_once_and_owner_becomes_nav(self):
        agent, clock, game, calls = self.build('go_to_marker')
        for _ in range(6):
            clock.advance(TICK_MS)
            game.step()
            agent.tick()
        self.assertEqual(agent.monitor_errors, 0, agent.last_monitor_error)
        self.assertFalse(calls[0][1])
        self.assertTrue(any(failed for _, failed in calls[1:]))
        self.assertIn('nav', [owner for owner, _ in calls[1:]])    # 실패한 틱에도 nav 가지가 SUCCESS(Fallback)로 끝나 owner가 nav
        agent.shutdown()

    def test_other_choice_never_gets_the_marker_flag(self):
        agent, clock, game, calls = self.build('wait')
        for _ in range(10):
            clock.advance(TICK_MS)
            game.step()
            agent.tick()
        self.assertFalse(any(failed for _, failed in calls))     # wait 몸통(noop)은 실패하지 않고, 표지는 다른 선택지에 새지 않는다
        agent.shutdown()


class NavMonitorExceptionTest(unittest.TestCase):
    def test_stale_choice_cleared_when_earlier_monitor_raises(self):
        card, gt = game_files('cyberpunk2077')
        agent, clock, game, bus, sub = make(card, gt, {'QA_NAV': '1'})
        run(agent, clock, game, sub, 20)
        agent.bb.set('nav', {'choice': 'wait', 'seq': 9})
        agent.progress.update = lambda *a, **k: (_ for _ in ()).throw(RuntimeError('boom'))
        clock.advance(TICK_MS)
        game.step()
        agent.tick()
        self.assertGreater(agent.monitor_errors, 0)
        self.assertIsNone(agent.bb.get('nav'))


if __name__ == '__main__':
    unittest.main()
