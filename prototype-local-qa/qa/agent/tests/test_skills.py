"""runtime.skills 시험. 가짜 OCR·가짜 Actuator·가짜 시계만 쓴다(실제 Tesseract 없음)."""
import json
import unittest

import numpy as np

from agent.bt import TickContext, default_registry, load_tree, validate_tree
from agent.bt.nodes import Action
from agent.contracts import EVENT_DATA, Blackboard, Frame, Status
from agent.perception.ocr import normalize
from agent.perception.slow import SlowPerception
from agent.runtime.skills import register_skill_leaves
from agent.slm.locate import locate_target
from agent.slm.requests import TARGET_MAX

S, F, R = Status.SUCCESS, Status.FAILURE, Status.RUNNING

REG = default_registry()
register_skill_leaves(REG)


class FakeActuator:
    """hold의 기한을 기억한다. is_held(key, now_ms)로 지금 눌려 있는지 본다."""

    def __init__(self):
        self.intents = []
        self.accept = True
        self.expires = {}
        self.max_lease = 0
        self.now_ms = 0

    def send(self, intent):
        self.intents.append(intent)
        if not self.accept:
            return False
        if intent.kind == 'hold':
            self.max_lease = max(self.max_lease, intent.ms)
            self.expires[intent.key] = self.now_ms + intent.ms
        elif intent.kind == 'release':
            self.expires.pop(intent.key, None)
        return True

    def release_all(self):
        self.expires.clear()

    def stopped(self):
        return False

    def is_held(self, key, now_ms):
        return self.expires.get(key, -1) > now_ms

    def kinds(self):
        return [(i.kind, i.key) for i in self.intents]


class FakeCard:
    def __init__(self, controls=None):
        self.controls = controls or {'forward': {'key': 'w'}, 'interact': {'key': 'e'}}

    def control(self, name):
        return self.controls.get(name)


class FakeSlm:
    def __init__(self, result=True):
        self.result = result
        self.calls = []

    def ask(self, kind, ctx, **kw):
        self.calls.append((kind, ctx, kw))
        return self.result


class Harness:
    def __init__(self, services=None):
        self.act = FakeActuator()
        self.bb = Blackboard()
        self.events = []
        self.now_ms = 0
        self.services = {'card': FakeCard(), **(services or {})}

    def ctx(self, now_ms=None):
        if now_ms is not None:
            self.now_ms = now_ms
        self.act.now_ms = self.now_ms
        return TickContext(
            bb=self.bb, snap=self.bb.snapshot(), now_ns=int(self.now_ms * 1_000_000), actuator=self.act,
            emit=lambda src, kind, data: self.events.append((src, kind, dict(data))),
            services=self.services)

    def put_text(self, roi, raw, t_ms):
        table = dict(self.bb.get('text') or {})
        table[roi] = {'text': normalize(raw), 'raw': raw, 't_ns': int(t_ms * 1_000_000)}
        self.bb.set('text', table)

    def put_target(self, where, t_ms, target='exit'):
        self.bb.set('target', {'target': target, 'where': where, 't_ns': int(t_ms * 1_000_000)})


def cond(h, name, now_ms=None, **args):
    return REG.get_condition(name).impl(h.ctx(now_ms), **args)


def act(h, name, now_ms=None, **args):
    return REG.get_action(name).impl(h.ctx(now_ms), **args)


def node(name, **args):
    spec = REG.get_action(name)
    return Action(spec.name, spec.impl, spec.instant, args)


class TestRegistration(unittest.TestCase):
    def test_all_leaves_are_registered(self):
        conds = {'text_seen', 'text_any', 'target_seen', 'objective_text_is', 'prompt_now'}
        insts = {'locate', 'turn_to_target', 'mark_objective', 'complete_objective'}
        persistent = {'walk_until_text', 'hold_until_text', 'wait_for_text'}
        self.assertTrue(conds <= set(REG.condition_names()))
        self.assertTrue((insts | persistent) <= set(REG.action_names()))
        for n in insts:
            self.assertTrue(REG.get_action(n).instant, n)
        for n in persistent:
            self.assertFalse(REG.get_action(n).instant, n)

    def test_param_names_and_optional(self):
        w = REG.get_action('walk_until_text')
        self.assertEqual(w.params, ('roi', 'pattern', 'control', 'ms'))
        self.assertEqual(w.required, {'roi', 'pattern'})
        hd = REG.get_action('hold_until_text')
        self.assertEqual(hd.params, ('control', 'roi', 'pattern', 'ms', 'gone'))
        self.assertEqual(hd.required, {'control', 'roi', 'pattern'})
        self.assertEqual(REG.get_action('wait_for_text').required, {'roi', 'pattern'})
        self.assertEqual(REG.get_action('mark_objective').required, {'id', 'type'})
        self.assertEqual(REG.get_action('complete_objective').required, set())
        self.assertEqual(REG.get_condition('text_seen').required, {'roi', 'pattern'})
        self.assertEqual(REG.get_condition('prompt_now').required, {'roi', 'pattern'})
        self.assertEqual(REG.get_condition('target_seen').required, set())

    def test_double_registration_is_an_error(self):
        with self.assertRaises(ValueError):
            register_skill_leaves(REG)


class TestConditions(unittest.TestCase):
    def test_text_seen_matches_and_fuzzy(self):
        h = Harness()
        h.put_text('prompt', 'Press HOLD E to open', 1000)
        self.assertTrue(cond(h, 'text_seen', 1000, roi='prompt', pattern='hold e'))
        self.assertFalse(cond(h, 'text_seen', 1000, roi='prompt', pattern='terminal on'))
        self.assertFalse(cond(h, 'text_seen', 1000, roi='hud', pattern='hold e'))       # 다른 영역
        h.put_text('prompt', 'hoid e', 1000)
        self.assertTrue(cond(h, 'text_seen', 1000, roi='prompt', pattern='Hold E'))      # 오독 한 글자
        h.put_text('hud', 'terminal off', 1000)
        self.assertFalse(cond(h, 'text_seen', 1000, roi='hud', pattern='terminal on'))

    def test_text_seen_age_limit(self):
        h = Harness()
        h.put_text('prompt', 'hold e', 1000)
        self.assertTrue(cond(h, 'text_seen', 2500, roi='prompt', pattern='hold e'))     # 1500 ms: 경계 포함
        self.assertFalse(cond(h, 'text_seen', 2501, roi='prompt', pattern='hold e'))
        self.assertTrue(cond(h, 'text_seen', 4000, roi='prompt', pattern='hold e', max_age_ms=3000))
        self.assertFalse(cond(h, 'text_seen', 4001, roi='prompt', pattern='hold e', max_age_ms=3000))

    def test_text_seen_without_or_with_bad_text_table(self):
        h = Harness()
        self.assertFalse(cond(h, 'text_seen', 0, roi='prompt', pattern='hold e'))
        h.bb.set('text', 'not a dict')
        self.assertFalse(cond(h, 'text_seen', 0, roi='prompt', pattern='hold e'))
        h.bb.set('text', {'prompt': 'not a dict'})
        self.assertFalse(cond(h, 'text_seen', 0, roi='prompt', pattern='hold e'))
        h.bb.set('text', {'prompt': {'text': 'hold e'}})                                  # t_ns 없음
        self.assertFalse(cond(h, 'text_seen', 0, roi='prompt', pattern='hold e'))

    def test_prompt_now_ignores_a_prompt_read_before_the_last_turn(self):
        h = Harness()
        h.put_text('prompt', 'Press E', 1000)
        h.act.last_look_ns = 1200 * 1_000_000                   # 읽은 뒤에 시점을 돌렸다
        self.assertFalse(cond(h, 'prompt_now', 1300, roi='prompt', pattern='press e'))
        self.assertTrue(cond(h, 'text_seen', 1300, roi='prompt', pattern='press e'))   # 낡은 안내도 text_seen은 참이다
        h.act.last_look_ns = 1000 * 1_000_000                   # 읽은 프레임과 같은 시각이면 돌기 전의 프레임이다
        self.assertFalse(cond(h, 'prompt_now', 1300, roi='prompt', pattern='press e'))

    def test_prompt_now_accepts_a_prompt_read_after_the_last_turn(self):
        h = Harness()
        h.act.last_look_ns = 1000 * 1_000_000
        h.put_text('prompt', 'Press E', 1200)
        self.assertTrue(cond(h, 'prompt_now', 1300, roi='prompt', pattern='press e'))
        h.put_text('prompt', 'prass E', 1250)                    # 오독 한 글자는 text_seen처럼 받는다
        self.assertTrue(cond(h, 'prompt_now', 1300, roi='prompt', pattern='press e'))

    def test_prompt_now_age_limit(self):
        h = Harness()
        h.act.last_look_ns = 0
        h.put_text('prompt', 'press e', 1000)
        self.assertTrue(cond(h, 'prompt_now', 1700, roi='prompt', pattern='press e'))    # 700 ms: 경계 포함
        self.assertFalse(cond(h, 'prompt_now', 1701, roi='prompt', pattern='press e'))
        self.assertTrue(cond(h, 'prompt_now', 2500, roi='prompt', pattern='press e', max_age_ms=1500))
        self.assertFalse(cond(h, 'prompt_now', 2501, roi='prompt', pattern='press e', max_age_ms=1500))

    def test_prompt_now_needs_the_pattern(self):
        h = Harness()
        h.act.last_look_ns = 0
        h.put_text('prompt', 'Hold E', 1000)
        self.assertFalse(cond(h, 'prompt_now', 1000, roi='prompt', pattern='press e'))
        self.assertFalse(cond(h, 'prompt_now', 1000, roi='hud', pattern='hold e'))       # 다른 영역
        self.assertFalse(cond(Harness(), 'prompt_now', 0, roi='prompt', pattern='press e'))   # 읽은 적 없음

    def test_prompt_now_checks_only_freshness_when_the_turn_time_is_unknown(self):
        h = Harness()
        h.put_text('prompt', 'Press E', 1000)
        self.assertFalse(hasattr(h.act, 'last_look_ns'))         # FakeActuator에는 그 속성이 없다
        self.assertTrue(cond(h, 'prompt_now', 1300, roi='prompt', pattern='press e'))
        self.assertFalse(cond(h, 'prompt_now', 1701, roi='prompt', pattern='press e'))
        h.act.last_look_ns = None
        self.assertTrue(cond(h, 'prompt_now', 1300, roi='prompt', pattern='press e'))

    def test_text_any(self):
        h = Harness()
        h.put_text('prompt', 'x', 1000)
        h.put_text('hud', '', 1000)
        self.assertTrue(cond(h, 'text_any', 1000, roi='prompt'))
        self.assertFalse(cond(h, 'text_any', 1000, roi='hud'))
        self.assertFalse(cond(h, 'text_any', 1000, roi='none'))
        self.assertFalse(cond(h, 'text_any', 2501, roi='prompt'))
        self.assertTrue(cond(h, 'text_any', 2501, roi='prompt', max_age_ms=2000))

    def test_target_seen(self):
        h = Harness()
        self.assertFalse(cond(h, 'target_seen', 0))
        h.put_target('left', 0)
        self.assertTrue(cond(h, 'target_seen', 0))
        self.assertTrue(cond(h, 'target_seen', 0, where='left'))
        self.assertFalse(cond(h, 'target_seen', 0, where='right'))
        h.put_target('none', 0)
        self.assertFalse(cond(h, 'target_seen', 0))
        self.assertTrue(cond(h, 'target_seen', 0, where='none'))

    def test_target_seen_age_limit(self):
        h = Harness()
        h.put_target('center', 0)
        self.assertTrue(cond(h, 'target_seen', 2500))
        self.assertFalse(cond(h, 'target_seen', 2501))
        self.assertTrue(cond(h, 'target_seen', 5000, max_age_ms=5000))

    def test_target_seen_ignores_malformed(self):
        h = Harness()
        h.bb.set('target', {'target': 'x', 'where': 'up', 't_ns': 0})
        self.assertFalse(cond(h, 'target_seen', 0))
        h.bb.set('target', 'left')
        self.assertFalse(cond(h, 'target_seen', 0))

    def test_objective_text_is_uses_task_region(self):
        h = Harness()
        h.put_text('task', 'Objective: Activate the Terminal', 1000)
        self.assertTrue(cond(h, 'objective_text_is', 1000, pattern='activate the terminal'))
        self.assertFalse(cond(h, 'objective_text_is', 1000, pattern='reach the exit'))
        self.assertFalse(cond(h, 'objective_text_is', 2501, pattern='activate the terminal'))
        h2 = Harness()
        h2.put_text('prompt', 'activate the terminal', 1000)
        self.assertFalse(cond(h2, 'objective_text_is', 1000, pattern='activate the terminal'))


class TestWalkUntilText(unittest.TestCase):
    def test_holds_then_releases_when_text_appears(self):
        h = Harness()
        n = node('walk_until_text', roi='prompt', pattern='hold e')
        self.assertIs(n.tick(h.ctx(0)), R)
        self.assertIs(n.tick(h.ctx(100)), R)
        first = h.act.intents[0]
        self.assertEqual((first.kind, first.key, first.tag), ('hold', 'w', 'forward'))
        self.assertTrue(0 < first.ms <= 500)
        self.assertEqual(h.act.kinds(), [('hold', 'w'), ('hold', 'w')])
        h.put_text('prompt', 'Hold E', 150)
        self.assertIs(n.tick(h.ctx(200)), S)
        self.assertEqual(h.act.kinds()[-1], ('release', 'w'))
        self.assertFalse(h.act.is_held('w', 200))

    def test_text_already_visible_succeeds_without_pressing(self):
        h = Harness()
        h.put_text('prompt', 'hold e', 0)
        self.assertIs(node('walk_until_text', roi='prompt', pattern='hold e').tick(h.ctx(0)), S)
        self.assertEqual(h.act.intents, [])

    def test_stale_text_does_not_count(self):
        h = Harness()
        h.put_text('prompt', 'hold e', 0)
        n = node('walk_until_text', roi='prompt', pattern='hold e')
        self.assertIs(n.tick(h.ctx(2000)), R)

    def test_timeout_releases_and_fails(self):
        h = Harness()
        n = node('walk_until_text', roi='prompt', pattern='hold e', ms=300)
        for t in (0, 100, 200):
            self.assertIs(n.tick(h.ctx(t)), R)
        self.assertEqual(h.act.intents[-1].ms, 100)             # 남은 시간 이하의 기한
        self.assertIs(n.tick(h.ctx(300)), F)
        self.assertEqual(h.act.kinds()[-1], ('release', 'w'))
        self.assertLessEqual(h.act.max_lease, 500)

    def test_lease_never_exceeds_500(self):
        h = Harness()
        n = node('walk_until_text', roi='prompt', pattern='hold e', ms=4000)
        for t in range(0, 4000, 100):
            n.tick(h.ctx(t))
        self.assertLessEqual(h.act.max_lease, 500)

    def test_halt_releases(self):
        h = Harness()
        n = node('walk_until_text', roi='prompt', pattern='hold e')
        n.tick(h.ctx(0))
        self.assertTrue(h.act.is_held('w', 0))
        n.halt(h.ctx(100))
        self.assertEqual(h.act.kinds()[-1], ('release', 'w'))
        self.assertFalse(h.act.is_held('w', 100))

    def test_restart_after_halt_works(self):
        h = Harness()
        n = node('walk_until_text', roi='prompt', pattern='hold e', ms=300)
        n.tick(h.ctx(0))
        n.halt(h.ctx(100))
        self.assertIs(n.tick(h.ctx(1000)), R)                    # 시계를 다시 시작한다
        self.assertIs(n.tick(h.ctx(1300)), F)

    def test_custom_control(self):
        h = Harness()
        h.services['card'] = FakeCard({'back': {'key': 's'}})
        n = node('walk_until_text', roi='prompt', pattern='x', control='back')
        n.tick(h.ctx(0))
        self.assertEqual(h.act.intents[0].key, 's')

    def test_unknown_control_fails_without_input(self):
        h = Harness()
        n = node('walk_until_text', roi='prompt', pattern='x', control='fly')
        self.assertIs(n.tick(h.ctx(0)), F)
        self.assertEqual(h.act.intents, [])

    def test_no_card_fails(self):
        h = Harness()
        h.services.pop('card')
        self.assertIs(node('walk_until_text', roi='prompt', pattern='x').tick(h.ctx(0)), F)

    def test_rejected_hold_releases_and_fails(self):
        h = Harness()
        h.act.accept = False
        n = node('walk_until_text', roi='prompt', pattern='x')
        self.assertIs(n.tick(h.ctx(0)), F)
        self.assertEqual(h.act.kinds(), [('hold', 'w'), ('release', 'w')])


class TestHoldUntilText(unittest.TestCase):
    def test_holds_until_text_then_releases(self):
        h = Harness()
        n = node('hold_until_text', control='interact', roi='hud', pattern='terminal on')
        self.assertIs(n.tick(h.ctx(0)), R)
        self.assertEqual((h.act.intents[0].key, h.act.intents[0].tag), ('e', 'interact'))
        h.put_text('hud', 'Terminal OFF', 50)
        self.assertIs(n.tick(h.ctx(100)), R)
        h.put_text('hud', 'Terminal ON', 150)
        self.assertIs(n.tick(h.ctx(200)), S)
        self.assertEqual(h.act.kinds()[-1], ('release', 'e'))

    def test_timeout(self):
        h = Harness()
        n = node('hold_until_text', control='interact', roi='hud', pattern='terminal on', ms=250)
        self.assertIs(n.tick(h.ctx(0)), R)
        self.assertIs(n.tick(h.ctx(200)), R)
        self.assertIs(n.tick(h.ctx(250)), F)
        self.assertEqual(h.act.kinds()[-1], ('release', 'e'))

    def test_gone_waits_for_text_to_disappear(self):
        h = Harness()
        h.put_text('prompt', 'Hold E', 0)
        n = node('hold_until_text', control='interact', roi='prompt', pattern='hold e', gone=True)
        self.assertIs(n.tick(h.ctx(0)), R)
        h.put_text('prompt', 'Hold E', 100)
        self.assertIs(n.tick(h.ctx(100)), R)
        h.put_text('prompt', '', 200)                            # 읽었더니 글자가 없다
        self.assertIs(n.tick(h.ctx(200)), S)
        self.assertEqual(h.act.kinds()[-1], ('release', 'e'))

    def test_gone_does_not_trust_stale_or_missing_reading(self):
        h = Harness()
        n = node('hold_until_text', control='interact', roi='prompt', pattern='hold e', gone=True)
        self.assertIs(n.tick(h.ctx(0)), R)                       # 아직 읽은 적 없음
        h.put_text('prompt', 'hold e', 0)
        self.assertIs(n.tick(h.ctx(3000 - 1)), R)                # 읽기가 낡았다(OCR이 멎음)
        self.assertEqual(h.act.kinds()[-1], ('hold', 'e'))

    def test_halt_releases(self):
        h = Harness()
        n = node('hold_until_text', control='interact', roi='hud', pattern='x')
        n.tick(h.ctx(0))
        n.halt(h.ctx(50))
        self.assertEqual(h.act.kinds()[-1], ('release', 'e'))

    def test_unknown_control_fails(self):
        h = Harness()
        n = node('hold_until_text', control='fly', roi='hud', pattern='x')
        self.assertIs(n.tick(h.ctx(0)), F)
        self.assertEqual(h.act.intents, [])


class TestWaitForText(unittest.TestCase):
    def test_presses_nothing(self):
        h = Harness()
        n = node('wait_for_text', roi='prompt', pattern='hold e')
        self.assertIs(n.tick(h.ctx(0)), R)
        self.assertIs(n.tick(h.ctx(100)), R)
        h.put_text('prompt', 'hold e', 150)
        self.assertIs(n.tick(h.ctx(200)), S)
        self.assertEqual(h.act.intents, [])

    def test_timeout_fails(self):
        h = Harness()
        n = node('wait_for_text', roi='prompt', pattern='hold e', ms=500)
        self.assertIs(n.tick(h.ctx(0)), R)
        self.assertIs(n.tick(h.ctx(499)), R)
        self.assertIs(n.tick(h.ctx(500)), F)
        self.assertEqual(h.act.intents, [])

    def test_gone(self):
        h = Harness()
        h.put_text('prompt', 'hold e', 0)
        n = node('wait_for_text', roi='prompt', pattern='hold e', gone=True)
        self.assertIs(n.tick(h.ctx(0)), R)
        h.put_text('prompt', 'terminal on', 100)
        self.assertIs(n.tick(h.ctx(100)), S)

    def test_halt_sends_nothing(self):
        h = Harness()
        n = node('wait_for_text', roi='prompt', pattern='hold e')
        n.tick(h.ctx(0))
        n.halt(h.ctx(10))
        self.assertEqual(h.act.intents, [])


class TestTurnToTarget(unittest.TestCase):
    def test_left_and_right(self):
        h = Harness()
        h.put_target('left', 0)
        self.assertIs(act(h, 'turn_to_target', 0), S)
        i = h.act.intents[-1]
        self.assertEqual((i.kind, i.dx, i.dy, i.tag), ('move', -120, 0, 'look'))
        h.put_target('right', 0)
        self.assertIs(act(h, 'turn_to_target', 0), S)
        self.assertEqual(h.act.intents[-1].dx, 120)
        self.assertIsNone(h.act.intents[-1].problem())

    def test_turning_drops_the_answer_but_center_keeps_it(self):
        h = Harness()
        h.put_target('left', 0)
        act(h, 'turn_to_target', 0)
        self.assertIsNone(h.bb.get('target'))                   # 돌기 전의 답으로 또 돌지 않는다
        h.put_target('center', 0)
        act(h, 'turn_to_target', 0)
        self.assertEqual(h.bb.get('target')['where'], 'center')

    def test_units(self):
        h = Harness()
        h.put_target('right', 0)
        act(h, 'turn_to_target', 0, units=45)
        self.assertEqual(h.act.intents[-1].dx, 45)

    def test_center_sends_nothing(self):
        h = Harness()
        h.put_target('center', 0)
        self.assertIs(act(h, 'turn_to_target', 0), S)
        self.assertEqual(h.act.intents, [])

    def test_none_missing_or_stale_fails(self):
        h = Harness()
        self.assertIs(act(h, 'turn_to_target', 0), F)
        h.put_target('none', 0)
        self.assertIs(act(h, 'turn_to_target', 0), F)
        h.put_target('left', 0)
        self.assertIs(act(h, 'turn_to_target', 2501), F)
        self.assertEqual(h.act.intents, [])

    def test_rejected_move_fails(self):
        h = Harness()
        h.act.accept = False
        h.put_target('left', 0)
        self.assertIs(act(h, 'turn_to_target', 0), F)


class TestObjectives(unittest.TestCase):
    def test_mark_emits_and_sets_blackboard(self):
        h = Harness()
        self.assertIs(act(h, 'mark_objective', 1000, id='o1', type='find_and_activate', text='Find it'), S)
        self.assertEqual(h.events, [('bt', 'objective_start',
                                     {'id': 'o1', 'type': 'find_and_activate', 'text': 'Find it'})])
        self.assertEqual(h.bb.get('objective'),
                         {'id': 'o1', 'type': 'find_and_activate', 'text': 'Find it', 't_ns': 1_000_000_000})

    def test_mark_same_id_is_not_repeated(self):
        h = Harness()
        act(h, 'mark_objective', 1000, id='o1', type='t')
        act(h, 'mark_objective', 1100, id='o1', type='t')
        self.assertEqual(len(h.events), 1)
        self.assertEqual(h.bb.get('objective')['t_ns'], 1_000_000_000)     # 시작 시각을 덮지 않는다

    def test_mark_other_id_starts_new(self):
        h = Harness()
        act(h, 'mark_objective', 1000, id='o1', type='t')
        act(h, 'mark_objective', 1100, id='o2', type='t')
        self.assertEqual([e[2]['id'] for e in h.events], ['o1', 'o2'])
        self.assertEqual(h.bb.get('objective')['id'], 'o2')

    def test_complete_emits_done_and_clears(self):
        h = Harness()
        act(h, 'mark_objective', 1000, id='o1', type='t')
        self.assertIs(act(h, 'complete_objective', 3500), S)
        self.assertEqual(h.events[-1], ('bt', 'objective_done', {'id': 'o1', 'ok': True, 'ms': 2500.0}))
        self.assertIsNone(h.bb.get('objective'))

    def test_complete_failed(self):
        h = Harness()
        act(h, 'mark_objective', 0, id='o1', type='t')
        act(h, 'complete_objective', 10, ok=False)
        self.assertIs(h.events[-1][2]['ok'], False)

    def test_complete_without_objective_does_nothing(self):
        h = Harness()
        self.assertIs(act(h, 'complete_objective', 0), S)
        self.assertEqual(h.events, [])

    def test_complete_twice_emits_once(self):
        h = Harness()
        act(h, 'mark_objective', 0, id='o1', type='t')
        act(h, 'complete_objective', 10)
        act(h, 'complete_objective', 20)
        self.assertEqual([e[1] for e in h.events], ['objective_start', 'objective_done'])

    def test_marked_again_after_completion(self):
        h = Harness()
        act(h, 'mark_objective', 0, id='o1', type='t')
        act(h, 'complete_objective', 10)
        act(h, 'mark_objective', 20, id='o1', type='t')
        self.assertEqual([e[1] for e in h.events], ['objective_start', 'objective_done', 'objective_start'])

    def test_events_match_contract(self):
        h = Harness()
        act(h, 'mark_objective', 0, id='o1', type='t', text='x')
        act(h, 'complete_objective', 10)
        for _, kind, data in h.events:
            self.assertEqual(set(data), {k.strip() for k in EVENT_DATA[kind].split(',')})


class TestLocate(unittest.TestCase):
    def test_calls_service_with_contract(self):
        slm = FakeSlm(True)
        h = Harness({'slm': slm})
        self.assertIs(act(h, 'locate', 0, target='the exit sign'), S)
        self.assertEqual(len(slm.calls), 1)
        kind, ctx, kw = slm.calls[0]
        self.assertEqual(kind, 'locate_target')
        self.assertIsInstance(ctx, TickContext)
        self.assertEqual(kw, {'target': 'the exit sign'})

    def test_refused_request_fails(self):
        h = Harness({'slm': FakeSlm(False)})
        self.assertIs(act(h, 'locate', 0, target='exit'), F)

    def test_no_service_fails(self):
        h = Harness()
        self.assertIs(act(h, 'locate', 0, target='exit'), F)

    def test_empty_target_fails_without_asking(self):
        slm = FakeSlm(True)
        h = Harness({'slm': slm})
        self.assertIs(act(h, 'locate', 0, target='  '), F)
        self.assertEqual(slm.calls, [])


class TestDoubtTarget(unittest.TestCase):
    def harness(self, objective='terminal', slm=None):
        h = Harness({'slm': slm} if slm is not None else None)
        h.bb.set('objective', {'id': objective, 'type': 't', 'text': '', 't_ns': 0})
        return h

    def test_registered_as_instant_with_no_required_args(self):
        spec = REG.get_action('doubt_target')
        self.assertTrue(spec.instant)
        self.assertEqual(spec.required, set())

    def test_first_call_clears_target_and_records_doubt(self):
        h = self.harness()
        h.put_target('left', 1000)
        self.assertIs(act(h, 'doubt_target', 1000), S)
        self.assertIsNone(h.bb.get('target'))
        self.assertEqual(h.bb.get('target_doubt'),
                         {'objective': 'terminal', 'fails': 1, 'until_ns': 6_000_000_000})
        self.assertEqual(h.events, [('bt', 'target_doubt', {'objective': 'terminal', 'fails': 1, 'block_ms': 5000})])

    def test_consecutive_failures_back_off_exponentially_to_the_cap(self):
        h = self.harness()
        blocks = []
        for i in range(6):
            act(h, 'doubt_target', 1000 * i)
            blocks.append(h.events[-1][2]['block_ms'])
        self.assertEqual(blocks, [5000, 10000, 20000, 40000, 60000, 60000])
        self.assertEqual([e[2]['fails'] for e in h.events], [1, 2, 3, 4, 5, 6])
        self.assertEqual(h.bb.get('target_doubt')['until_ns'], 5_000_000_000 + 60_000_000_000)

    def test_custom_base_and_max(self):
        h = self.harness()
        for _ in range(3):
            act(h, 'doubt_target', 0, base_ms=1000, max_ms=3000)
        self.assertEqual([e[2]['block_ms'] for e in h.events], [1000, 2000, 3000])

    def test_doubt_hides_a_fresh_answer_until_it_expires(self):
        h = self.harness()
        act(h, 'doubt_target', 1000)                              # until 6000 ms
        h.put_target('left', 5000)
        self.assertFalse(cond(h, 'target_seen', 5500))
        self.assertFalse(cond(h, 'target_seen', 5999, max_age_ms=5000))
        self.assertTrue(cond(h, 'target_seen', 6000, max_age_ms=5000))

    def test_doubt_does_not_change_calls_with_where(self):
        h = self.harness()
        act(h, 'doubt_target', 1000)
        h.put_target('left', 2000)
        self.assertTrue(cond(h, 'target_seen', 2500, where='left'))
        self.assertFalse(cond(h, 'target_seen', 2500, where='right'))
        h.put_target('none', 2000)
        self.assertTrue(cond(h, 'target_seen', 2500, where='none'))

    def test_locate_does_not_ask_while_doubted(self):
        slm = FakeSlm(True)
        h = self.harness(slm=slm)
        act(h, 'doubt_target', 1000)                              # until 6000 ms
        self.assertIs(act(h, 'locate', 2000, target='terminal'), F)
        self.assertIs(act(h, 'locate', 5999, target='terminal'), F)
        self.assertEqual(slm.calls, [])
        self.assertIs(act(h, 'locate', 6000, target='terminal'), S)
        self.assertEqual(len(slm.calls), 1)

    def test_changed_objective_ignores_and_restarts_the_doubt(self):
        h = self.harness('terminal')
        act(h, 'doubt_target', 1000)
        act(h, 'doubt_target', 1100)                              # fails=2
        h.put_target('left', 1200)
        self.assertFalse(cond(h, 'target_seen', 1200))
        h.bb.set('objective', {'id': 'exit', 'type': 'reach', 'text': '', 't_ns': 0})
        self.assertTrue(cond(h, 'target_seen', 1200))
        slm = FakeSlm(True)
        h.services['slm'] = slm
        self.assertIs(act(h, 'locate', 1200, target='exit'), S)
        act(h, 'doubt_target', 1300)
        self.assertEqual(h.events[-1][2], {'objective': 'exit', 'fails': 1, 'block_ms': 5000})
        self.assertEqual(h.bb.get('target_doubt')['objective'], 'exit')

    def test_no_objective_is_a_valid_scope(self):
        h = Harness()
        act(h, 'doubt_target', 0)
        h.put_target('center', 100)
        self.assertFalse(cond(h, 'target_seen', 100))
        self.assertEqual(h.events[-1][2]['objective'], None)

    def test_malformed_doubt_is_ignored(self):
        h = self.harness()
        h.bb.set('target_doubt', 'x')
        h.put_target('left', 0)
        self.assertTrue(cond(h, 'target_seen', 0))
        act(h, 'doubt_target', 0)
        self.assertEqual(h.events[-1][2]['fails'], 1)


class TestLocateTargetRequest(unittest.TestCase):
    def test_schema_is_closed_and_strict_shaped(self):
        system, text, schema, validate = locate_target('exit door')
        self.assertEqual(schema, {
            'type': 'object', 'additionalProperties': False, 'required': ['where', 'confidence'],
            'properties': {'where': {'type': 'string', 'enum': ['left', 'center', 'right', 'none']},
                           'confidence': {'type': 'number'}}})
        self.assertIn('JSON only', system)
        self.assertIn('three', system)
        self.assertEqual(text, 'Target: "exit door"')

    def test_validate_accepts_good_answers(self):
        validate = locate_target('x')[3]
        for where in ('left', 'center', 'right', 'none'):
            self.assertIsNone(validate({'where': where, 'confidence': 0.5}), where)
        self.assertIsNone(validate({'where': 'left', 'confidence': 1}))
        self.assertIsNone(validate({'where': 'left', 'confidence': 0}))

    def test_validate_rejects_bad_answers(self):
        validate = locate_target('x')[3]
        bad = [
            'left', None, [],
            {'where': 'up', 'confidence': 0.5},
            {'where': 3, 'confidence': 0.5},
            {'where': 'left'},
            {'confidence': 0.5},
            {'where': 'left', 'confidence': 0.5, 'extra': 1},
            {'where': 'left', 'confidence': 1.5},
            {'where': 'left', 'confidence': -0.1},
            {'where': 'left', 'confidence': float('nan')},
            {'where': 'left', 'confidence': True},
            {'where': 'left', 'confidence': '0.5'},
        ]
        for data in bad:
            self.assertIsInstance(validate(data), str, data)

    def test_target_is_quoted_and_truncated(self):
        text = locate_target('a "quoted"\nname')[1]
        self.assertEqual(text, 'Target: ' + json.dumps('a "quoted"\nname'))
        long_text = locate_target('x' * 1000)[1]
        self.assertEqual(long_text, 'Target: "' + 'x' * TARGET_MAX + '"')

    def test_empty_target_is_an_error(self):
        with self.assertRaises(ValueError):
            locate_target('   ')


# ---------------------------------------------------------------- 통합

H, W = 100, 200
ROIS = {'prompt': [0.25, 0.5, 0.75, 0.75], 'hud': [0.0, 0.0, 0.25, 0.5]}   # 잘린 크기 (25, 100), (50, 50)


class Sim:
    """걸어서 프롬프트에 닿고, 상호작용을 오래 누르면 단말기가 켜지는 가짜 세계."""

    def __init__(self, need=3):
        self.need = need            # 프롬프트가 뜨는 데 필요한 걸음 수
        self.pos = 0
        self.e_ticks = 0

    @property
    def prompt(self):
        return 'Hold E' if self.pos >= self.need else ''

    @property
    def hud(self):
        return 'Terminal ON' if self.e_ticks >= 4 else ('Terminal OFF' if self.pos >= self.need else '')


class SimOcr:
    def __init__(self, sim):
        self.sim = sim
        self.errors = 0

    def read(self, image):
        return {(25, 100): self.sim.prompt, (50, 50): self.sim.hud}[image.shape[:2]]


class FakeClock:
    def __init__(self):
        self.now_ms = 0

    def __call__(self):
        return int(self.now_ms * 1_000_000)


class FakeSource:
    def __init__(self):
        self.frame = None

    def latest(self):
        return self.frame


SPEC = {
    'type': 'Sequence', 'name': 'find_and_activate', 'children': [
        {'type': 'Action', 'action': 'mark_objective',
         'args': {'id': 'o1', 'type': 'find_and_activate', 'text': 'Activate the terminal'}},
        {'type': 'Timeout', 'ms': 5000, 'child': {
            'type': 'Action', 'action': 'walk_until_text', 'args': {'roi': 'prompt', 'pattern': 'hold e'}}},
        {'type': 'Timeout', 'ms': 4000, 'child': {
            'type': 'Action', 'action': 'hold_until_text',
            'args': {'control': 'interact', 'roi': 'hud', 'pattern': 'terminal on', 'ms': 3000}}},
        {'type': 'Action', 'action': 'complete_objective', 'args': {}},
    ]}


class TestIntegration(unittest.TestCase):
    def test_spec_validates_and_persistent_needs_timeout(self):
        self.assertEqual(validate_tree(SPEC, REG), [])
        bare = {'type': 'Action', 'action': 'walk_until_text', 'args': {'roi': 'a', 'pattern': 'b'}}
        self.assertTrue(any('Timeout' in p for p in validate_tree(bare, REG)))
        wrong = {'type': 'Action', 'action': 'mark_objective', 'args': {'id': 'o1'}}
        self.assertTrue(validate_tree(wrong, REG))

    def run_tree(self, sim, max_ticks=60):
        """느린 지각(가짜 OCR)과 트리를 100 ms 틱으로 돌린다. (마지막 상태, 틱 번호, Harness, 지각 사건)."""
        clock, source, h, seen = FakeClock(), FakeSource(), Harness(), []
        sp = SlowPerception(source, ROIS, SimOcr(sim), h.bb, clock=clock,
                            emit=lambda s, k, d: seen.append((s, k, dict(d))))
        root = load_tree(SPEC, REG)
        status, i = None, 0
        for i in range(max_ticks):
            now = i * 100
            clock.now_ms = now
            if h.act.is_held('w', now):
                sim.pos += 1
            if h.act.is_held('e', now):
                sim.e_ticks += 1
            source.frame = Frame(i + 1, int(now * 1_000_000), np.zeros((H, W, 3), dtype=np.uint8))
            sp.step()
            status = root.tick(h.ctx(now))
            if status is not R:
                break
        return status, i, h, seen

    def test_walk_to_prompt_then_hold_until_terminal_on(self):
        status, i, h, seen = self.run_tree(Sim())
        self.assertIs(status, S)
        self.assertEqual(i, 7)
        kinds = h.act.kinds()
        self.assertLess(kinds.index(('release', 'w')), kinds.index(('hold', 'e')))   # 프롬프트가 뜬 뒤에야 누른다
        self.assertEqual(kinds[-1], ('release', 'e'))
        self.assertEqual(h.act.expires, {})
        self.assertLessEqual(h.act.max_lease, 500)
        self.assertEqual([e[1] for e in h.events], ['objective_start', 'objective_done'])
        self.assertEqual(h.events[-1][2]['ok'], True)
        self.assertIsNone(h.bb.get('objective'))
        self.assertEqual([(d['roi'], d['text']) for _, k, d in seen if k == 'text_read'],
                         [('prompt', 'hold e'), ('hud', 'terminal off'), ('hud', 'terminal on')])

    def test_prompt_never_appears_times_out_without_pressing_interact(self):
        status, i, h, _ = self.run_tree(Sim(need=999))
        self.assertIs(status, F)
        self.assertEqual(i, 40)                                  # walk_until_text의 ms=4000
        kinds = h.act.kinds()
        self.assertEqual(kinds[-1], ('release', 'w'))
        self.assertNotIn(('hold', 'e'), kinds)
        self.assertEqual(h.act.expires, {})
        self.assertEqual([e[1] for e in h.events], ['objective_start'])


if __name__ == '__main__':
    unittest.main()
