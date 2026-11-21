"""BT 노드·레지스트리 시험. 가짜 Actuator와 가짜 시계(now_ns를 직접 넣음)를 쓴다."""
import unittest

from agent.bt.nodes import (
    Action, Condition, Cooldown, Fallback, Inverter, Node, Parallel, ReactiveFallback,
    ReactiveSequence, Retry, Sequence, Subtree, Succeeder, TickContext, Timeout,
)
from agent.bt.registry import Registry, default_registry
from agent.contracts import Belief, Blackboard, Status

S, F, R = Status.SUCCESS, Status.FAILURE, Status.RUNNING


class FakeActuator:
    def __init__(self):
        self.intents = []
        self.accept = True
        self.release_all_calls = 0
        self.is_stopped = False

    def send(self, intent):
        self.intents.append(intent)
        return self.accept

    def release_all(self):
        self.release_all_calls += 1

    def stopped(self):
        return self.is_stopped

    def kinds(self):
        return [i.kind for i in self.intents]


class Harness:
    """가짜 시계와 가짜 Actuator를 묶는다. ctx()는 현재 시각으로 새 TickContext를 만든다."""

    def __init__(self, **bb_values):
        self.act = FakeActuator()
        self.bb = Blackboard(bb_values)
        self.now_ms = 0
        self.events = []

    def ctx(self, now_ms=None):
        if now_ms is not None:
            self.now_ms = now_ms
        return TickContext(
            bb=self.bb, snap=self.bb.snapshot(), now_ns=int(self.now_ms * 1_000_000),
            actuator=self.act, emit=lambda src, kind, data: self.events.append((src, kind, dict(data))),
        )


class Probe(Node):
    """지정한 결과를 틱마다 차례로 내고, 마지막 값을 반복한다. 틱·halt 횟수를 센다."""

    def __init__(self, name, results):
        super().__init__(name)
        self.results = list(results)
        self.ticks = 0
        self.halts = 0

    def _tick(self, ctx):
        r = self.results[min(self.ticks, len(self.results) - 1)]
        self.ticks += 1
        return r

    def _halt(self, ctx):
        self.halts += 1


REG = default_registry()


def leaf_action(name, **args):
    spec = REG.get_action(name)
    return Action(spec.name, spec.impl, spec.instant, args)


def leaf_condition(name, **args):
    spec = REG.get_condition(name)
    return Condition(spec.name, spec.impl, args)


class TestSequenceFallback(unittest.TestCase):
    def test_sequence_success_and_failure(self):
        h = Harness()
        a, b, c = Probe('a', [S]), Probe('b', [F]), Probe('c', [S])
        self.assertIs(Sequence([a, b, c]).tick(h.ctx()), F)
        self.assertEqual(c.ticks, 0)
        self.assertIs(Sequence([Probe('x', [S]), Probe('y', [S])]).tick(h.ctx()), S)

    def test_sequence_memory_resumes_running_child(self):
        h = Harness()
        a, b = Probe('a', [S]), Probe('b', [R, R, S])
        seq = Sequence([a, b])
        self.assertIs(seq.tick(h.ctx()), R)
        self.assertIs(seq.tick(h.ctx()), R)
        self.assertEqual(a.ticks, 1)
        self.assertIs(seq.tick(h.ctx()), S)
        self.assertEqual(a.ticks, 1)
        seq.tick(h.ctx())
        self.assertEqual(a.ticks, 2)

    def test_fallback_semantics_and_memory(self):
        h = Harness()
        a, b = Probe('a', [F]), Probe('b', [R, S])
        fb = Fallback([a, b])
        self.assertIs(fb.tick(h.ctx()), R)
        self.assertIs(fb.tick(h.ctx()), S)
        self.assertEqual(a.ticks, 1)
        self.assertIs(Fallback([Probe('x', [F]), Probe('y', [F])]).tick(h.ctx()), F)

    def test_memory_sequence_halt_resets_index(self):
        h = Harness()
        a, b = Probe('a', [S]), Probe('b', [R])
        seq = Sequence([a, b])
        seq.tick(h.ctx())
        seq.halt(h.ctx())
        self.assertEqual(b.halts, 1)
        self.assertIsNone(seq.status)
        seq.tick(h.ctx())
        self.assertEqual(a.ticks, 2)


class TestReactive(unittest.TestCase):
    def test_reactive_sequence_reevaluates_first_child_every_tick(self):
        h = Harness()
        a, b = Probe('a', [S]), Probe('b', [R])
        seq = ReactiveSequence([a, b])
        for _ in range(3):
            self.assertIs(seq.tick(h.ctx()), R)
        self.assertEqual(a.ticks, 3)

    def test_reactive_sequence_halts_running_later_child_on_failure(self):
        h = Harness()
        cond, task = Probe('cond', [S, F]), Probe('task', [R])
        seq = ReactiveSequence([cond, task])
        self.assertIs(seq.tick(h.ctx()), R)
        self.assertIs(seq.tick(h.ctx()), F)
        self.assertEqual(task.halts, 1)
        self.assertIsNone(task.status)

    def test_reactive_fallback_halts_later_child_when_earlier_runs(self):
        h = Harness()
        first, second = Probe('first', [F, R]), Probe('second', [R])
        fb = ReactiveFallback([first, second])
        self.assertIs(fb.tick(h.ctx()), R)
        self.assertEqual(second.halts, 0)
        self.assertIs(fb.tick(h.ctx()), R)
        self.assertEqual(second.halts, 1)

    def test_reactive_fallback_halts_later_child_on_success(self):
        h = Harness()
        first, second = Probe('first', [F, S]), Probe('second', [R])
        fb = ReactiveFallback([first, second])
        fb.tick(h.ctx())
        self.assertIs(fb.tick(h.ctx()), S)
        self.assertEqual(second.halts, 1)

    def test_reactive_fallback_all_failure(self):
        h = Harness()
        self.assertIs(ReactiveFallback([Probe('a', [F]), Probe('b', [F])]).tick(h.ctx()), F)


class TestParallel(unittest.TestCase):
    def test_threshold_success_halts_remaining(self):
        h = Harness()
        a, b, c = Probe('a', [S]), Probe('b', [R, S]), Probe('c', [R])
        par = Parallel([a, b, c], 2)
        self.assertIs(par.tick(h.ctx()), R)
        self.assertIs(par.tick(h.ctx()), S)
        self.assertEqual(a.ticks, 1)  # 끝난 자식은 다시 틱하지 않는다
        self.assertEqual(c.halts, 1)

    def test_failure_when_threshold_unreachable(self):
        h = Harness()
        par = Parallel([Probe('a', [F]), Probe('b', [F]), Probe('c', [R])], 2)
        self.assertIs(par.tick(h.ctx()), F)

    def test_halt_halts_running_children(self):
        h = Harness()
        a = Probe('a', [R])
        par = Parallel([a, Probe('b', [R])], 2)
        par.tick(h.ctx())
        par.halt(h.ctx())
        self.assertEqual(a.halts, 1)


class TestDecorators(unittest.TestCase):
    def test_timeout_halts_child_and_fails(self):
        h = Harness()
        child = Probe('c', [R])
        t = Timeout(child, 1000)
        self.assertIs(t.tick(h.ctx(0)), R)
        self.assertIs(t.tick(h.ctx(1000)), R)
        self.assertIs(t.tick(h.ctx(1001)), F)
        self.assertEqual(child.halts, 1)
        # 타이머가 새로 시작한다
        self.assertIs(t.tick(h.ctx(1100)), R)
        self.assertIs(t.tick(h.ctx(2000)), R)

    def test_timeout_passes_finished_result_and_resets_timer(self):
        h = Harness()
        child = Probe('c', [R, S, R])
        t = Timeout(child, 1000)
        t.tick(h.ctx(0))
        self.assertIs(t.tick(h.ctx(900)), S)
        self.assertIs(t.tick(h.ctx(5000)), R)  # 새 실행이므로 5000이 시작점

    def test_timeout_halt_forwards_to_child(self):
        h = Harness()
        child = Probe('c', [R])
        t = Timeout(child, 1000)
        t.tick(h.ctx(0))
        t.halt(h.ctx(10))
        self.assertEqual(child.halts, 1)

    def test_retry_failure_then_exhausted(self):
        h = Harness()
        child = Probe('c', [F])
        r = Retry(child, 3)
        self.assertIs(r.tick(h.ctx()), R)
        self.assertIs(r.tick(h.ctx()), R)
        self.assertIs(r.tick(h.ctx()), F)
        self.assertEqual(child.ticks, 3)

    def test_retry_success_on_second_attempt(self):
        h = Harness()
        r = Retry(Probe('c', [F, S]), 3)
        self.assertIs(r.tick(h.ctx()), R)
        self.assertIs(r.tick(h.ctx()), S)

    def test_cooldown_blocks_after_child_finishes(self):
        h = Harness()
        child = Probe('c', [S])
        cd = Cooldown(child, 1000)
        self.assertIs(cd.tick(h.ctx(0)), S)
        self.assertIs(cd.tick(h.ctx(500)), F)
        self.assertEqual(child.ticks, 1)
        self.assertIs(cd.tick(h.ctx(1000)), S)
        self.assertEqual(child.ticks, 2)

    def test_cooldown_passes_running_without_cooling(self):
        h = Harness()
        child = Probe('c', [R, R, S])
        cd = Cooldown(child, 1000)
        self.assertIs(cd.tick(h.ctx(0)), R)
        self.assertIs(cd.tick(h.ctx(100)), R)
        self.assertIs(cd.tick(h.ctx(200)), S)
        self.assertIs(cd.tick(h.ctx(300)), F)

    def test_inverter_and_succeeder(self):
        h = Harness()
        self.assertIs(Inverter(Probe('a', [S])).tick(h.ctx()), F)
        self.assertIs(Inverter(Probe('a', [F])).tick(h.ctx()), S)
        self.assertIs(Inverter(Probe('a', [R])).tick(h.ctx()), R)
        self.assertIs(Succeeder(Probe('a', [F])).tick(h.ctx()), S)
        self.assertIs(Succeeder(Probe('a', [S])).tick(h.ctx()), S)
        self.assertIs(Succeeder(Probe('a', [R])).tick(h.ctx()), R)


class TestActions(unittest.TestCase):
    def test_instant_tap_sends_intent(self):
        h = Harness()
        a = leaf_action('tap', key='escape', ms=80)
        self.assertIs(a.tick(h.ctx()), S)
        i = h.act.intents[0]
        self.assertEqual((i.kind, i.key, i.ms), ('tap', 'escape', 80))

    def test_instant_failure_when_send_rejected(self):
        h = Harness()
        h.act.accept = False
        for a in (leaf_action('tap', key='e', ms=80), leaf_action('release', key='e'),
                  leaf_action('release_all'), leaf_action('move', dx=1, dy=2),
                  leaf_action('point', x=0.5, y=0.5)):
            self.assertIs(a.tick(h.ctx()), F)

    def test_move_point_release_all_intents(self):
        h = Harness()
        leaf_action('move', dx=5, dy=-3).tick(h.ctx())
        leaf_action('point', x=0.25, y=0.75).tick(h.ctx())
        leaf_action('release_all').tick(h.ctx())
        self.assertEqual(h.act.kinds(), ['move', 'point', 'release_all'])
        self.assertEqual((h.act.intents[0].dx, h.act.intents[0].dy), (5, -3))

    def test_set_bb_and_emit(self):
        h = Harness()
        self.assertIs(leaf_action('set_bb', key='mode', value='probe').tick(h.ctx()), S)
        self.assertEqual(h.bb.get('mode'), 'probe')
        self.assertIs(leaf_action('emit', kind='progress', data={'signal': 'x', 'value': 1}).tick(h.ctx()), S)
        self.assertEqual(h.events, [('bt', 'progress', {'signal': 'x', 'value': 1})])

    def test_instant_action_must_not_return_running(self):
        node = Action('bad', lambda ctx: R, True)
        with self.assertRaises(ValueError):
            node.tick(Harness().ctx())

    def test_hold_sends_every_tick_then_releases(self):
        h = Harness()
        a = leaf_action('hold', key='w', ms=1000)
        for t in range(0, 1000, 100):
            self.assertIs(a.tick(h.ctx(t)), R)
        self.assertIs(a.tick(h.ctx(1000)), S)
        self.assertEqual(h.act.kinds(), ['hold'] * 10 + ['release'])
        self.assertTrue(all(i.key == 'w' for i in h.act.intents))
        self.assertEqual(h.act.intents[0].ms, 500)

    def test_hold_lease_shrinks_near_end(self):
        h = Harness()
        a = leaf_action('hold', key='w', ms=300)
        a.tick(h.ctx(0))
        a.tick(h.ctx(250))
        self.assertEqual([i.ms for i in h.act.intents], [300, 50])

    def test_hold_halt_releases(self):
        h = Harness()
        a = leaf_action('hold', key='w', ms=1000)
        a.tick(h.ctx(0))
        a.halt(h.ctx(100))
        self.assertEqual(h.act.kinds(), ['hold', 'release'])
        self.assertIsNone(a.status)
        a.halt(h.ctx(200))  # 이미 쉬는 노드는 다시 떼지 않는다
        self.assertEqual(h.act.kinds(), ['hold', 'release'])

    def test_hold_failure_when_send_rejected(self):
        h = Harness()
        h.act.accept = False
        a = leaf_action('hold', key='w', ms=1000)
        self.assertIs(a.tick(h.ctx(0)), F)
        self.assertEqual(h.act.kinds(), ['hold', 'release'])

    def test_hold_restarts_after_finish(self):
        h = Harness()
        a = leaf_action('hold', key='w', ms=200)
        a.tick(h.ctx(0))
        self.assertIs(a.tick(h.ctx(200)), S)
        self.assertIs(a.tick(h.ctx(5000)), R)

    def test_wait(self):
        h = Harness()
        a = leaf_action('wait', ms=300)
        self.assertIs(a.tick(h.ctx(0)), R)
        self.assertIs(a.tick(h.ctx(299)), R)
        self.assertIs(a.tick(h.ctx(300)), S)
        self.assertEqual(h.act.intents, [])

    def test_hold_until_success_releases(self):
        h = Harness()
        a = leaf_action('hold_until', key='w', path='door', value='open', ms=1000)
        self.assertIs(a.tick(h.ctx(0)), R)
        h.bb.set('door', 'open')
        self.assertIs(a.tick(h.ctx(100)), S)
        self.assertEqual(h.act.kinds(), ['hold', 'release'])

    def test_hold_until_timeout_releases_and_fails(self):
        h = Harness()
        a = leaf_action('hold_until', key='w', path='door', value='open', ms=300)
        self.assertIs(a.tick(h.ctx(0)), R)
        self.assertIs(a.tick(h.ctx(300)), F)
        self.assertEqual(h.act.kinds(), ['hold', 'release'])

    def test_hold_until_halt_releases(self):
        h = Harness()
        a = leaf_action('hold_until', key='w', path='door', value='open', ms=300)
        a.tick(h.ctx(0))
        a.halt(h.ctx(50))
        self.assertEqual(h.act.kinds(), ['hold', 'release'])


class TestConditions(unittest.TestCase):
    def check(self, h, name, expected, **args):
        got = leaf_condition(name, **args).tick(h.ctx())
        self.assertIs(got, S if expected else F, f'{name} {args}')

    def test_bb_conditions(self):
        h = Harness(score=5, mode='probe', obs={'signals': {'motion': 0.4}}, flag=True, none=None)
        self.check(h, 'bb_equals', True, path='mode', value='probe')
        self.check(h, 'bb_equals', False, path='mode', value='progress')
        self.check(h, 'bb_in', True, path='mode', values=['a', 'probe'])
        self.check(h, 'bb_in', False, path='mode', values=['a'])
        self.check(h, 'bb_gt', True, path='score', value=4)
        self.check(h, 'bb_gt', False, path='score', value=5)
        self.check(h, 'bb_lt', True, path='obs.signals.motion', value=0.5)
        self.check(h, 'bb_lt', False, path='score', value=5)
        self.check(h, 'bb_gt', False, path='missing', value=0)
        self.check(h, 'bb_gt', False, path='mode', value=1)
        self.check(h, 'bb_true', True, path='flag')
        self.check(h, 'bb_true', False, path='none')
        self.check(h, 'bb_true', False, path='missing')

    def test_belief_conditions(self):
        h = Harness(belief=Belief('pause', 'menu', 1_000_000_000, 3, 0.9))
        self.check(h, 'state_class_is', True, cls='menu')
        self.check(h, 'state_class_is', False, cls='gameplay')
        h.now_ms = 3000  # 믿음을 갖고 2000 ms
        self.check(h, 'belief_held_longer_than', True, ms=1500)
        self.check(h, 'belief_held_longer_than', False, ms=2000)

    def test_frame_stale(self):
        h = Harness(frame_age_ms=250.0)
        self.check(h, 'frame_stale', True, ms=200)
        self.check(h, 'frame_stale', False, ms=300)
        self.check(Harness(), 'frame_stale', True, ms=200)  # 나이를 모르면 눈먼 상태

    def test_actuator_stopped(self):
        h = Harness()
        self.check(h, 'actuator_stopped', False)
        h.act.is_stopped = True
        self.check(h, 'actuator_stopped', True)


class TestPreemption(unittest.TestCase):
    def build(self):
        recover = ReactiveSequence([
            leaf_condition('state_class_is', cls='menu'),
            leaf_action('tap', key='escape', ms=80),
        ], name='recover')
        task = Timeout(leaf_action('hold', key='w', ms=5000), 10000, name='task')
        return ReactiveFallback([recover, task], name='root')

    def test_recovery_preempts_running_task_in_same_tick(self):
        h = Harness(belief=Belief('play', 'gameplay', 0, 1, 1.0))
        root = self.build()
        self.assertIs(root.tick(h.ctx(0)), R)
        self.assertIs(root.tick(h.ctx(100)), R)
        self.assertEqual(root.running_path(), ['root', 'task', 'hold'])
        n_before = len(h.act.intents)
        h.bb.set('belief', Belief('pause', 'menu', 150_000_000, 2, 1.0))
        self.assertIs(root.tick(h.ctx(200)), S)  # 같은 틱에 복귀 가지 실행
        new = h.act.intents[n_before:]
        # 복귀 가지가 먼저 평가되므로 tap 뒤에 선점당한 과제의 release가 나온다
        self.assertEqual([(i.kind, i.key) for i in new], [('tap', 'escape'), ('release', 'w')])
        self.assertEqual(root.running_path(), [])

    def test_task_resumes_after_recovery_ends(self):
        h = Harness(belief=Belief('play', 'gameplay', 0, 1, 1.0))
        root = self.build()
        root.tick(h.ctx(0))
        h.bb.set('belief', Belief('pause', 'menu', 0, 2, 1.0))
        root.tick(h.ctx(100))
        h.bb.set('belief', Belief('play', 'gameplay', 0, 3, 1.0))
        self.assertIs(root.tick(h.ctx(200)), R)
        self.assertEqual(root.running_path(), ['root', 'task', 'hold'])


class TestRunningPathAndSubtree(unittest.TestCase):
    def test_running_path_names(self):
        h = Harness()
        root = Sequence([Probe('a', [S]), Timeout(Probe('leaf', [R]), 1000, name='limit')], name='root')
        root.tick(h.ctx())
        self.assertEqual(root.running_path(), ['root', 'limit', 'leaf'])

    def test_subtree_enter_exit_events(self):
        h = Harness()
        sub = Subtree('recover_menu', Sequence([Probe('a', [R, S])]))
        sub.tick(h.ctx())
        self.assertEqual(h.events, [('bt', 'subtree_enter', {'name': 'recover_menu'})])
        sub.tick(h.ctx())
        self.assertEqual(h.events[1:], [('bt', 'subtree_exit', {'name': 'recover_menu', 'status': 'success'})])

    def test_subtree_exit_on_halt(self):
        h = Harness()
        sub = Subtree('s', Probe('a', [R]))
        sub.tick(h.ctx())
        sub.halt(h.ctx())
        self.assertEqual(h.events[-1], ('bt', 'subtree_exit', {'name': 's', 'status': 'halted'}))


class TestRegistry(unittest.TestCase):
    def test_decorators_register_and_return_original(self):
        reg = Registry()

        @reg.condition('c')
        def c(ctx, a, b=1):
            return True

        @reg.action('act', instant=True, params=('x',))
        def act(ctx, x):
            return S

        spec = reg.get_condition('c')
        self.assertEqual(spec.params, ('a', 'b'))
        self.assertEqual(spec.required, frozenset({'a'}))
        self.assertTrue(callable(c))
        self.assertEqual(reg.get_action('act').params, ('x',))
        self.assertTrue(reg.get_action('act').instant)
        self.assertIsNone(reg.get_action('nope'))
        self.assertIsNone(reg.get_action(['unhashable']))

    def test_persistent_class_params_inferred(self):
        reg = Registry()

        @reg.action('p')
        class P:
            def __init__(self, key, ms=10):
                pass

        spec = reg.get_action('p')
        self.assertFalse(spec.instant)
        self.assertEqual(spec.params, ('key', 'ms'))
        self.assertEqual(spec.required, frozenset({'key'}))

    def test_duplicate_name_rejected(self):
        reg = Registry()
        reg.register_condition('c', lambda ctx: True, params=())
        with self.assertRaises(ValueError):
            reg.register_condition('c', lambda ctx: True, params=())

    def test_default_registry_has_documented_leaves(self):
        reg = default_registry()
        for name in ('bb_equals', 'bb_in', 'bb_gt', 'bb_lt', 'bb_true', 'state_class_is',
                     'belief_held_longer_than', 'frame_stale', 'actuator_stopped'):
            self.assertIsNotNone(reg.get_condition(name), name)
        for name in ('tap', 'release', 'release_all', 'move', 'point', 'set_bb', 'emit'):
            self.assertTrue(reg.get_action(name).instant, name)
        for name in ('hold', 'wait', 'hold_until'):
            self.assertFalse(reg.get_action(name).instant, name)
        self.assertIsNot(default_registry(), reg)


if __name__ == '__main__':
    unittest.main()
