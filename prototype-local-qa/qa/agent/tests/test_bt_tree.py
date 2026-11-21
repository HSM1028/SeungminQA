"""BehaviorTree 시험: 예외 격리, 선점, Timeout 정리, Subtree 사건."""
import unittest

from agent.bt.loader import load_tree
from agent.bt.registry import default_registry
from agent.bt.tree import BehaviorTree
from agent.contracts import Belief, Status
from agent.tests.test_bt_nodes import FakeActuator, Harness

S, F, R = Status.SUCCESS, Status.FAILURE, Status.RUNNING


def make_registry():
    reg = default_registry()

    @reg.action('boom', instant=True, params=())
    def boom(ctx):
        raise RuntimeError('leaf exploded')

    @reg.condition('explode_flag', params=())
    def explode_flag(ctx):
        if ctx.snap.get('explode'):
            raise RuntimeError('condition exploded')
        return True

    return reg


REG = make_registry()


def hold(key='w', ms=5000):
    return {'type': 'Action', 'action': 'hold', 'args': {'key': key, 'ms': ms}}


def timeout(child, ms):
    return {'type': 'Timeout', 'ms': ms, 'child': child}


def menu(h, version=2):
    h.bb.set('belief', Belief('pause', 'menu', 0, version, 1.0))


def gameplay(h, version=1):
    h.bb.set('belief', Belief('play', 'gameplay', 0, version, 1.0))


class TestTick(unittest.TestCase):
    def test_tick_returns_root_status_and_running_path(self):
        h = Harness()
        tree = BehaviorTree(load_tree(timeout(hold(), 1000) | {'name': 'limit'}, REG))
        self.assertIs(tree.tick(h.ctx(0)), R)
        self.assertEqual(tree.running_path(), ['limit', 'hold'])
        self.assertIsNone(tree.last_error)

    def test_timeout_halts_hold_and_releases_key(self):
        h = Harness()
        tree = BehaviorTree(load_tree(timeout(hold(), 1000), REG))
        for t in range(0, 1001, 100):
            self.assertIs(tree.tick(h.ctx(t)), R)
        self.assertIs(tree.tick(h.ctx(1100)), F)
        self.assertEqual(h.act.intents[-1].kind, 'release')
        self.assertEqual(h.act.intents[-1].key, 'w')
        self.assertEqual(tree.running_path(), [])

    def test_halt_releases_everything(self):
        h = Harness()
        tree = BehaviorTree(load_tree(timeout(hold(), 1000), REG))
        tree.tick(h.ctx(0))
        tree.halt(h.ctx(50))
        self.assertEqual(h.act.kinds(), ['hold', 'release'])
        self.assertEqual(h.act.release_all_calls, 1)
        self.assertEqual(tree.running_path(), [])


class TestExceptionIsolation(unittest.TestCase):
    def test_leaf_exception_does_not_kill_tick(self):
        h = Harness()
        spec = {'type': 'Parallel', 'children': [timeout(hold(), 1000),
                                                 {'type': 'Action', 'action': 'boom'}]}
        tree = BehaviorTree(load_tree(spec, REG))
        self.assertIs(tree.tick(h.ctx(0)), F)
        self.assertEqual(h.act.release_all_calls, 1)
        self.assertEqual(tree.error_count, 1)
        self.assertEqual(tree.last_error['type'], 'RuntimeError')
        self.assertIn('leaf exploded', tree.last_error['message'])
        self.assertEqual(tree.last_error['phase'], 'tick')
        self.assertEqual(tree.running_path(), [])

    def test_exception_while_running_halts_held_key_and_recovers(self):
        h = Harness(explode=False)
        spec = {'type': 'ReactiveSequence', 'children': [
            {'type': 'Condition', 'condition': 'explode_flag'}, timeout(hold(), 5000)]}
        tree = BehaviorTree(load_tree(spec, REG))
        self.assertIs(tree.tick(h.ctx(0)), R)
        h.bb.set('explode', True)
        self.assertIs(tree.tick(h.ctx(100)), F)
        self.assertEqual(h.act.kinds(), ['hold', 'release'])  # 실행 중이던 hold가 halt로 떼어짐
        self.assertEqual(h.act.release_all_calls, 1)
        self.assertEqual(tree.last_error['message'], 'condition exploded')
        self.assertEqual(tree.last_error['path'], ['ReactiveSequence', 'Timeout', 'hold'])
        h.bb.set('explode', False)
        self.assertIs(tree.tick(h.ctx(200)), R)  # 다음 틱부터 정상 동작
        self.assertEqual(tree.running_path(), ['ReactiveSequence', 'Timeout', 'hold'])

    def test_release_all_failure_is_contained(self):
        class BadActuator(FakeActuator):
            def release_all(self):
                raise OSError('pipe closed')

        h = Harness()
        h.act = BadActuator()
        tree = BehaviorTree(load_tree({'type': 'Action', 'action': 'boom'}, REG))
        self.assertIs(tree.tick(h.ctx(0)), F)
        self.assertEqual(tree.last_error['phase'], 'release_all')
        self.assertEqual(tree.error_count, 2)


class TestPreemptionThroughTree(unittest.TestCase):
    def spec(self):
        return {'type': 'ReactiveFallback', 'name': 'root', 'children': [
            {'type': 'ReactiveSequence', 'name': 'recover', 'children': [
                {'type': 'Condition', 'condition': 'state_class_is', 'args': {'cls': 'menu'}},
                {'type': 'Subtree', 'ref': 'recover_menu'}]},
            {'type': 'Subtree', 'ref': 'walk'}]}

    LIB = {
        'recover_menu': timeout({'type': 'Action', 'action': 'wait', 'args': {'ms': 300}}, 5000),
        'walk': timeout(hold(), 10000),
    }

    def test_menu_preempts_walk_and_subtree_events_follow(self):
        h = Harness()
        gameplay(h)
        tree = BehaviorTree(load_tree(self.spec(), REG, self.LIB))
        self.assertIs(tree.tick(h.ctx(0)), R)
        self.assertIs(tree.tick(h.ctx(100)), R)
        menu(h)
        self.assertIs(tree.tick(h.ctx(200)), R)
        self.assertEqual(h.act.intents[-1].kind, 'release')  # 같은 틱에 걷기 hold가 떼어짐
        self.assertEqual(tree.running_path(), ['root', 'recover', 'recover_menu', 'Timeout', 'wait'])
        self.assertIs(tree.tick(h.ctx(300)), R)
        self.assertIs(tree.tick(h.ctx(500)), S)
        trace = [(kind, d['name'], d.get('status')) for _, kind, d in h.events]
        self.assertEqual(trace, [
            ('subtree_enter', 'walk', None),
            ('subtree_enter', 'recover_menu', None),
            ('subtree_exit', 'walk', 'halted'),
            ('subtree_exit', 'recover_menu', 'success'),
        ])
        self.assertTrue(all(src == 'bt' for src, _, _ in h.events))

    def test_walk_resumes_after_menu_closes(self):
        h = Harness()
        gameplay(h)
        tree = BehaviorTree(load_tree(self.spec(), REG, self.LIB))
        tree.tick(h.ctx(0))
        menu(h)
        tree.tick(h.ctx(100))
        gameplay(h, version=3)
        self.assertIs(tree.tick(h.ctx(200)), R)
        self.assertEqual(tree.running_path(), ['root', 'walk', 'Timeout', 'hold'])
        self.assertEqual(h.act.intents[-1].kind, 'hold')


if __name__ == '__main__':
    unittest.main()
