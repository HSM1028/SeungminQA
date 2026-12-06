"""전략 전환 배선: 카드 절은 기본 꺼짐, 감시자 호출과 보고, 사건 등록, 세션의 실행기 만들기.
시험: python -m unittest agent.tests.test_strategy_wiring"""
import copy
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

from agent.contracts import EVENT_DATA, EVENT_KINDS, Belief
from agent.runtime import mission_retreat
from agent.runtime.mission_strategy import strategy_clause
from agent.runtime.mission_trees import mission_library
from agent.runtime.session import _strategy_runner
from agent.tests.test_mission_wiring import GAMES, build_agent, names
from agent.timeline.bus import TimelineBus
from agent.world.gamecard import CardError, GameCard

CARD = GAMES / 'cyberpunk2077' / 'gamecard.json'


def card_with(**strategy) -> GameCard:
    base = GameCard.load(CARD)
    data = copy.deepcopy(base.data)
    data['mission']['strategy'].update(strategy)
    return GameCard.from_dict(data, base.base_dir)


class Runner:
    def __init__(self) -> None:
        self.calls = []

    def update(self, snap, now_ns, bb, services) -> None:
        self.calls.append(services['card'])

    def stats(self) -> dict:
        return {'current': 'keep', 'choices': 0, 'by_model': 0}


class StrategyWiringTest(unittest.TestCase):
    def test_card_clause_is_off_by_default_and_changes_nothing(self):
        card = GameCard.load(CARD)
        self.assertIs(card.data['mission']['strategy']['enabled'], False)
        self.assertIsNone(strategy_clause(card))
        self.assertIsNone(_strategy_runner(card, SimpleNamespace(slm=True, model='m'), TimelineBus('t'), lambda *a: None, []))
        without = copy.deepcopy(card.data)
        del without['mission']['strategy']
        branches = lambda c: names(mission_library(c)['task_mission']['children'])
        self.assertEqual(branches(card), branches(GameCard.from_dict(without, card.base_dir)))

    def test_env_switch_enables_a_checked_clause_for_live_trials(self):
        card = GameCard.load(CARD)
        with mock.patch.dict('os.environ', {'QA_STRATEGY': '1'}):
            self.assertIsNotNone(strategy_clause(card))
            with mock.patch('agent.runtime.mission_strategy.strategy.check', return_value=['x']):
                self.assertIsNone(strategy_clause(card))
        with mock.patch.dict('os.environ', {'QA_STRATEGY': '0'}):
            self.assertIsNone(strategy_clause(card))

    def test_enabled_card_builds_a_runner_with_and_without_a_model(self):
        card = card_with(enabled=True)
        for slm in (False, True):
            runner = _strategy_runner(card, SimpleNamespace(slm=slm, model='m'), TimelineBus('t'), lambda *a: None, [])
            self.addCleanup(runner.stop)
            self.assertEqual(runner.stats()['current'], 'keep')
            self.assertEqual(runner._advisor is not None, slm)

    def test_agent_calls_the_runner_and_reports_it(self):
        runner = Runner()
        agent = build_agent('cyberpunk2077', strategy=runner)
        try:
            agent.tick()
            agent.tick()
        finally:
            agent.shutdown()
        self.assertEqual(len(runner.calls), 2)
        self.assertEqual(agent.report()['strategy'], runner.stats())
        self.assertEqual(agent.monitor_errors, 0)

    def test_real_runner_swaps_the_card_the_leaves_read(self):
        card = card_with(enabled=True)
        bus = TimelineBus('t')
        runner = _strategy_runner(card, SimpleNamespace(slm=False, model='m'), bus, bus.emit, [])
        agent = build_agent('cyberpunk2077', strategy=runner)
        try:
            agent.tick()
            bus.emit('mission', 'objective_start', {'id': 'quest:1', 'type': 'quest', 'text': 'q'})
            read = lambda: mission_retreat._spec(SimpleNamespace(services=agent.services))['max_retreats']
            before = read()
            for cls in ('gameplay', 'dead', 'gameplay', 'dead', 'gameplay'):
                bus.emit('world', 'belief_change', {'state_class': cls})
                runner.update({'belief': Belief(cls, cls, 0, 1, 1.0)}, 0, None, agent.services)
            self.assertEqual((before, read()), (3, 1))
            agent.tick()
            self.assertEqual(agent.monitor_errors, 0)
        finally:
            agent.shutdown()
            runner.stop()

    def test_card_loader_rejects_bad_clauses(self):
        for bad in ({'enabled': 1}, {'options': {'a': {'describe': 'x', 'overlay': {'stealth': {'deaths': 0}}},
                                               'b': {'describe': 'x', 'overlay': {}}}}):
            with self.subTest(bad=bad), self.assertRaises(CardError):
                card_with(**bad)

    def test_without_the_module_only_an_enabled_clause_is_refused(self):
        with mock.patch.dict(sys.modules, {'agent.slm.strategy': None}):
            card_with(enabled=False)
            with self.assertRaises(CardError):
                card_with(enabled=True)

    def test_agent_without_a_runner_reports_none(self):
        agent = build_agent('cyberpunk2077')
        self.assertIsNone(agent.strategy)
        self.assertIsNone(agent.report()['strategy'])

    def test_events_are_registered(self):
        for kind in ('strategy_choice', 'strategy_reset'):
            self.assertIn(kind, EVENT_KINDS)
            self.assertIn(kind, EVENT_DATA)


if __name__ == '__main__':
    unittest.main()
