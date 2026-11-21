"""BT 로더 시험: 적재와 각 검증 오류."""
import unittest

from agent.bt.loader import TreeError, load_tree, validate_tree
from agent.bt.nodes import (
    Action, Condition, Cooldown, Fallback, Parallel, ReactiveFallback, Retry, Sequence,
    Subtree, Timeout,
)
from agent.bt.registry import default_registry

REG = default_registry()


def tap(key='escape', ms=80):
    return {'type': 'Action', 'action': 'tap', 'args': {'key': key, 'ms': ms}}


def hold(key='w', ms=1000):
    return {'type': 'Action', 'action': 'hold', 'args': {'key': key, 'ms': ms}}


def timeout(child, ms=5000):
    return {'type': 'Timeout', 'ms': ms, 'child': child}


def cond(cls='menu'):
    return {'type': 'Condition', 'condition': 'state_class_is', 'args': {'cls': cls}}


def problems(spec, library=None, **kw):
    return validate_tree(spec, REG, library, **kw)


def has(ps, text):
    return any(text in p for p in ps)


class TestLoad(unittest.TestCase):
    def test_load_full_example(self):
        spec = {'type': 'ReactiveFallback', 'name': 'root', 'children': [
            {'type': 'ReactiveSequence', 'name': 'recover', 'children': [cond(), tap()]},
            timeout(hold(), 10000),
            {'type': 'Subtree', 'ref': 'idle'},
        ]}
        lib = {'idle': {'type': 'Sequence', 'children': [
            {'type': 'Cooldown', 'ms': 1000, 'child': tap('e', 50)},
        ]}}
        self.assertEqual(problems(spec, lib), [])
        root = load_tree(spec, REG, lib)
        self.assertIsInstance(root, ReactiveFallback)
        self.assertEqual(root.name, 'root')
        recover, task, sub = root.children
        self.assertIsInstance(recover.children[0], Condition)
        self.assertIsInstance(recover.children[1], Action)
        self.assertIsInstance(task, Timeout)
        self.assertEqual(task.ms, 10000)
        self.assertIsInstance(task.child, Action)
        self.assertFalse(task.child.instant)
        self.assertIsInstance(sub, Subtree)
        self.assertIsInstance(sub.child, Sequence)
        self.assertIsInstance(sub.child.children[0], Cooldown)

    def test_all_node_types_load(self):
        spec = {'type': 'Fallback', 'children': [
            {'type': 'Parallel', 'success_threshold': 1, 'children': [tap(), cond()]},
            {'type': 'Retry', 'times': 3, 'child': tap()},
            {'type': 'Inverter', 'child': cond()},
            {'type': 'Succeeder', 'child': cond()},
        ]}
        root = load_tree(spec, REG)
        self.assertIsInstance(root, Fallback)
        self.assertIsInstance(root.children[0], Parallel)
        self.assertEqual(root.children[0].success_threshold, 1)
        self.assertIsInstance(root.children[1], Retry)
        self.assertEqual(root.children[1].times, 3)

    def test_parallel_default_threshold_is_all(self):
        root = load_tree({'type': 'Parallel', 'children': [tap(), cond()]}, REG)
        self.assertEqual(root.success_threshold, 2)

    def test_decorator_accepts_single_item_children_list(self):
        spec = {'type': 'Retry', 'times': 2, 'children': [tap()]}
        self.assertEqual(problems(spec), [])

    def test_subtrees_are_separate_instances(self):
        lib = {'s': timeout(hold())}
        root = load_tree({'type': 'Sequence', 'children': [
            {'type': 'Subtree', 'ref': 's'}, {'type': 'Subtree', 'ref': 's'}]}, REG, lib)
        a, b = root.children
        self.assertIsNot(a.child.child, b.child.child)
        self.assertIsNot(a.child.child._inst, b.child.child._inst)

    def test_load_failure_raises_tree_error_with_problems(self):
        with self.assertRaises(TreeError) as cm:
            load_tree({'type': 'Nope'}, REG)
        self.assertTrue(cm.exception.problems)
        self.assertIn('unknown type', cm.exception.problems[0])


class TestValidation(unittest.TestCase):
    def test_persistent_action_without_timeout_rejected(self):
        ps = problems(hold())
        self.assertTrue(has(ps, 'Timeout'), ps)
        self.assertTrue(has(problems({'type': 'Sequence', 'children': [tap(), hold()]}), 'Timeout'))

    def test_persistent_action_under_timeout_ok_even_when_deep(self):
        spec = timeout({'type': 'Sequence', 'children': [
            {'type': 'Inverter', 'child': {'type': 'Fallback', 'children': [hold()]}}]})
        self.assertEqual(problems(spec), [])

    def test_timeout_sibling_does_not_cover(self):
        spec = {'type': 'Sequence', 'children': [timeout(tap()), hold()]}
        self.assertTrue(has(problems(spec), 'Timeout'))

    def test_all_persistent_actions_need_timeout(self):
        for spec in (
            {'type': 'Action', 'action': 'wait', 'args': {'ms': 100}},
            {'type': 'Action', 'action': 'hold_until',
             'args': {'key': 'w', 'path': 'a', 'value': 1, 'ms': 100}},
        ):
            self.assertTrue(has(problems(spec), 'Timeout'), spec)
            self.assertEqual(problems(timeout(spec)), [])

    def test_persistent_action_inside_subtree_uses_caller_timeout(self):
        lib = {'walk': hold()}
        ref = {'type': 'Subtree', 'ref': 'walk'}
        self.assertEqual(problems(timeout(ref), lib), [])
        self.assertTrue(has(problems(ref, lib), 'Timeout'))

    def test_unknown_type_action_condition(self):
        self.assertTrue(has(problems({'type': 'Bogus'}), 'unknown type'))
        self.assertTrue(has(problems({'type': 'Action', 'action': 'fly', 'args': {}}), "unknown action 'fly'"))
        self.assertTrue(has(problems({'type': 'Condition', 'condition': 'nope'}), "unknown condition 'nope'"))
        self.assertTrue(has(problems({'type': 'Action'}), 'unknown action'))
        self.assertTrue(has(problems({'name': 'x'}), "'type'"))
        self.assertTrue(has(problems({'type': ['Sequence']}), "'type'"))

    def test_missing_and_unknown_args(self):
        ps = problems({'type': 'Action', 'action': 'tap', 'args': {'key': 'a'}})
        self.assertTrue(has(ps, 'missing args'), ps)
        ps = problems({'type': 'Action', 'action': 'tap', 'args': {'key': 'a', 'ms': 50, 'zzz': 1}})
        self.assertTrue(has(ps, 'unknown args'), ps)
        self.assertEqual(problems({'type': 'Action', 'action': 'release_all'}), [])
        self.assertTrue(has(problems({'type': 'Action', 'action': 'tap'}), 'missing args'))
        self.assertTrue(has(problems({'type': 'Condition', 'condition': 'bb_true', 'args': []}), "'args'"))
        self.assertTrue(has(problems({'type': 'Condition', 'condition': 'state_class_is', 'args': {}}), 'missing'))

    def test_child_counts(self):
        self.assertTrue(has(problems({'type': 'Sequence', 'children': []}), 'non-empty'))
        self.assertTrue(has(problems({'type': 'Sequence'}), 'non-empty'))
        self.assertTrue(has(problems({'type': 'Fallback', 'children': 'x'}), 'non-empty'))
        self.assertTrue(has(problems({'type': 'Inverter'}), "'child'"))
        self.assertTrue(has(problems({'type': 'Inverter', 'children': [cond(), cond()]}), 'exactly 1'))
        self.assertTrue(has(problems({'type': 'Inverter', 'child': cond(), 'children': [cond()]}), 'not both'))

    def test_decorator_parameters(self):
        self.assertTrue(has(problems({'type': 'Timeout', 'child': tap()}), "'ms'"))
        self.assertTrue(has(problems(timeout(tap(), 0)), "'ms'"))
        self.assertTrue(has(problems(timeout(tap(), True)), "'ms'"))
        self.assertTrue(has(problems(timeout(tap(), 'x')), "'ms'"))
        self.assertTrue(has(problems({'type': 'Cooldown', 'ms': -1, 'child': tap()}), "'ms'"))
        self.assertTrue(has(problems({'type': 'Retry', 'times': 0, 'child': tap()}), "'times'"))
        self.assertTrue(has(problems({'type': 'Retry', 'times': 1.5, 'child': tap()}), "'times'"))
        self.assertTrue(has(problems({'type': 'Parallel', 'success_threshold': 3,
                                      'children': [tap(), tap()]}), 'success_threshold'))

    def test_subtree_reference_missing(self):
        ref = {'type': 'Subtree', 'ref': 'ghost'}
        self.assertTrue(has(problems(ref), 'not in library'))
        self.assertTrue(has(problems(ref, {'other': tap()}), 'not in library'))
        self.assertTrue(has(problems({'type': 'Subtree'}), "'ref'"))
        self.assertTrue(has(problems({'type': 'Subtree', 'ref': 3}), "'ref'"))

    def test_subtree_cycle(self):
        lib = {
            'a': {'type': 'Sequence', 'children': [{'type': 'Subtree', 'ref': 'b'}]},
            'b': {'type': 'Sequence', 'children': [{'type': 'Subtree', 'ref': 'a'}]},
        }
        ps = problems({'type': 'Subtree', 'ref': 'a'}, lib)
        self.assertTrue(has(ps, 'cycle'), ps)
        self.assertTrue(has(problems({'type': 'Subtree', 'ref': 'a'},
                                     {'a': {'type': 'Subtree', 'ref': 'a'}}), 'cycle'))

    def test_repeated_non_cyclic_subtree_is_fine(self):
        lib = {'leafy': tap()}
        spec = {'type': 'Sequence', 'children': [{'type': 'Subtree', 'ref': 'leafy'}] * 2}
        self.assertEqual(problems(spec, lib), [])

    def test_max_depth(self):
        spec = tap()
        for _ in range(40):
            spec = {'type': 'Inverter', 'child': spec}
        self.assertTrue(has(problems(spec), 'depth'))
        self.assertEqual(problems(spec, max_depth=100), [])

    def test_max_nodes(self):
        spec = {'type': 'Sequence', 'children': [tap() for _ in range(2100)]}
        self.assertTrue(has(problems(spec), 'node count'))
        self.assertEqual(problems(spec, max_nodes=5000), [])

    def test_exponential_subtree_expansion_is_bounded(self):
        lib = {f's{i}': {'type': 'Sequence', 'children': [
            {'type': 'Subtree', 'ref': f's{i + 1}'}, {'type': 'Subtree', 'ref': f's{i + 1}'}]}
            for i in range(25)}
        lib['s25'] = tap()
        ps = problems({'type': 'Subtree', 'ref': 's0'}, lib, max_depth=1000)
        self.assertTrue(has(ps, 'node count'))

    def test_many_problems_are_capped(self):
        spec = {'type': 'Sequence', 'children': [{'type': 'Bogus'} for _ in range(500)]}
        ps = problems(spec)
        self.assertLessEqual(len(ps), 101)

    def test_non_dict_specs_never_raise(self):
        for bad in (None, 5, 'Sequence', [], [{'type': 'Sequence'}], 3.5, True, object(), (1,)):
            ps = problems(bad)
            self.assertTrue(ps, repr(bad))
            self.assertIsInstance(ps[0], str)
        self.assertTrue(has(problems(None), 'object'))

    def test_garbage_inside_never_raises(self):
        garbage = [
            {'type': 'Sequence', 'children': [None, 3, 'x', [], {}]},
            {'type': 'Timeout', 'ms': 10, 'child': None},
            {'type': 'Action', 'action': {'a': 1}, 'args': {}},
            {'type': 'Action', 'action': 'tap', 'args': {1: 2}},
            {'type': 'Action', 'action': 'tap', 'args': None},
            {'type': 'Condition', 'condition': ['x']},
            {'type': 'Subtree', 'ref': ['x']},
            {'type': 'Sequence', 'name': 5, 'children': [tap()]},
            {'type': 'Parallel', 'success_threshold': 'a', 'children': [tap()]},
            {'type': 'Retry', 'times': None, 'child': tap()},
            {'type': 'Timeout', 'ms': float('nan'), 'child': tap()},
        ]
        for spec in garbage:
            self.assertIsInstance(problems(spec), list)
            self.assertTrue(problems(spec), repr(spec))

    def test_bad_library_value_never_raises(self):
        self.assertIsInstance(problems({'type': 'Subtree', 'ref': 'a'}, 'not a mapping'), list)
        self.assertTrue(problems({'type': 'Subtree', 'ref': 'a'}, {'a': 5}))

    def test_load_tree_rejects_non_dict(self):
        with self.assertRaises(TreeError):
            load_tree([], REG)

    def test_load_tree_wraps_constructor_errors(self):
        # 인자 이름은 맞지만 잎 생성자가 실패해도 TreeError로 나온다
        reg = default_registry()

        @reg.action('boom', params=())
        class Boom:
            def __init__(self):
                raise ValueError('bad')

        spec = timeout({'type': 'Action', 'action': 'boom'})
        with self.assertRaises(TreeError) as cm:
            load_tree(spec, reg)
        self.assertIn('build failed', cm.exception.problems[0])


if __name__ == '__main__':
    unittest.main()
