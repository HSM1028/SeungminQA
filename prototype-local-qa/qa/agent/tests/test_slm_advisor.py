"""Advisor 시험. 가짜 클라이언트와 가짜 시계를 쓰고, 지연은 threading.Event로 제어한다."""
import threading
import time
import unittest

from agent.contracts import EVENT_DATA, EVENT_KINDS
from agent.slm import requests as R
from agent.slm.advisor import Advisor

WAIT_S = 5.0  # 실패했을 때 시험이 멈추지 않게 하는 안전 상한
SCHEMA = {'type': 'object'}


class FakeClock:
    def __init__(self):
        self._lock = threading.Lock()
        self._ns = 1_000_000

    def __call__(self) -> int:
        with self._lock:
            return self._ns

    def advance_ms(self, ms: float) -> None:
        with self._lock:
            self._ns += int(ms * 1e6)


class FakeClient:
    """text별로 시작 알림, 붙잡기, 응답, 예외, 시계 전진을 제어한다."""

    def __init__(self, clock=None):
        self.clock = clock
        self.calls = []
        self.started = {}
        self.gates = {}
        self.raises = {}
        self.advance_ms = {}
        self.replies = {}
        self._lock = threading.Lock()

    def event(self, table, text):
        with self._lock:
            return table.setdefault(text, threading.Event())

    def hold(self, text):
        self.event(self.gates, text)

    def release(self, text):
        self.event(self.gates, text).set()

    def ask(self, system, text, schema, image=None, max_tokens=256):
        with self._lock:
            self.calls.append(text)
        self.event(self.started, text).set()
        gate = self.gates.get(text)
        if gate is not None:
            assert gate.wait(WAIT_S), 'gate never released'
        if text in self.raises:
            raise self.raises[text]
        if self.clock is not None and text in self.advance_ms:
            self.clock.advance_ms(self.advance_ms[text])
        return self.replies.get(text, {'echo': text})


class Recorder:
    def __init__(self):
        self.events = []
        self._lock = threading.Lock()

    def __call__(self, src, kind, data):
        with self._lock:
            self.events.append((src, kind, dict(data)))

    def kinds(self):
        with self._lock:
            return [e[1] for e in self.events]

    def of(self, kind):
        with self._lock:
            return [e for e in self.events if e[1] == kind]


def collect(adv, n, timeout=WAIT_S):
    """poll을 반복해 결과 n개를 모은다. 시간은 실패 시 안전 상한으로만 쓴다."""
    out = []
    end = time.monotonic() + timeout
    pause = threading.Event()
    while len(out) < n and time.monotonic() < end:
        r = adv.poll()
        if r is None:
            pause.wait(0.002)
        else:
            out.append(r)
    return out


class AdvisorTest(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.client = FakeClient(self.clock)
        self.rec = Recorder()
        self.adv = Advisor(self.client, clock=self.clock, emit=self.rec, deadline_ms=5000)
        self.addCleanup(self.adv.stop)

    def req(self, text, kind='k', bv=1, **kw):
        return self.adv.request(kind, 'sys', text, SCHEMA, bv, **kw)

    def test_request_returns_immediately_while_client_is_held(self):
        self.client.hold('a')
        t0 = time.monotonic()
        ticket = self.req('a')
        self.assertLess(time.monotonic() - t0, 1.0)
        self.assertIsInstance(ticket, int)
        self.assertTrue(self.client.event(self.client.started, 'a').wait(WAIT_S))
        self.assertTrue(self.adv.busy())
        self.assertIsNone(self.adv.poll())          # poll도 막히지 않는다
        self.req('b')                               # 실행 중이어도 즉시 돌아온다
        self.client.release('a')
        results = collect(self.adv, 2)
        self.assertEqual(len(results), 2)

    def test_third_request_supersedes_waiting_one(self):
        self.client.hold('a')
        ta = self.req('a')
        self.assertTrue(self.client.event(self.client.started, 'a').wait(WAIT_S))
        tb = self.req('b')
        tc = self.req('c')
        self.assertEqual(len({ta, tb, tc}), 3)
        self.assertEqual(self.client.calls, ['a'])  # 동시에 1건
        rejected = self.rec.of('slm_rejected')
        self.assertEqual(len(rejected), 1)
        self.assertEqual(rejected[0][2], {'id': tb, 'kind': 'k', 'reason': 'superseded'})
        self.client.release('a')
        results = {r.ticket: r for r in collect(self.adv, 3)}
        self.assertEqual(set(results), {ta, tb, tc})
        self.assertTrue(results[ta].ok)
        self.assertTrue(results[tc].ok)
        self.assertFalse(results[tb].ok)
        self.assertEqual(results[tb].error, 'superseded')
        self.assertEqual(self.client.calls, ['a', 'c'])  # b는 실행되지 않고 순서가 맞다
        self.assertFalse(self.adv.busy())

    def test_back_to_back_requests_on_idle_advisor_keep_first_running(self):
        """놀고 있을 때 연달아 요청해도 첫 요청은 버려지지 않고 실행된다."""
        self.client.hold('a')
        ta = self.req('a')
        tb = self.req('b')
        self.assertEqual(self.rec.of('slm_rejected'), [])
        self.client.release('a')
        results = {r.ticket: r for r in collect(self.adv, 2)}
        self.assertTrue(results[ta].ok and results[tb].ok)

    def test_poll_returns_result_once(self):
        t = self.req('a', bv=7)
        r = collect(self.adv, 1)[0]
        self.assertEqual(r.ticket, t)
        self.assertEqual(r.kind, 'k')
        self.assertTrue(r.ok)
        self.assertEqual(r.data, {'echo': 'a'})
        self.assertIsNone(r.error)
        self.assertEqual(r.belief_version, 7)
        self.assertIsNone(self.adv.poll())
        self.assertIsNone(self.adv.poll())

    def test_belief_version_is_carried_unchanged(self):
        self.req('a', bv=3)
        self.req('b', bv=9)
        got = {r.data['echo']: r.belief_version for r in collect(self.adv, 2) if r.ok}
        self.assertEqual(got, {'a': 3, 'b': 9})

    def test_late_response_is_discarded_with_timeout_event(self):
        self.client.advance_ms['a'] = 6000
        t = self.req('a')
        r = collect(self.adv, 1)[0]
        self.assertEqual(r.ticket, t)
        self.assertFalse(r.ok)
        self.assertIsNone(r.data)
        self.assertEqual(r.error, 'deadline')
        self.assertGreaterEqual(r.ms, 6000)
        timeouts = self.rec.of('slm_timeout')
        self.assertEqual(len(timeouts), 1)
        self.assertEqual(timeouts[0][2]['id'], t)
        self.assertEqual(timeouts[0][2]['kind'], 'k')
        self.assertGreaterEqual(timeouts[0][2]['ms'], 6000)
        self.assertEqual(self.rec.of('slm_response'), [])

    def test_response_exactly_at_deadline_is_accepted(self):
        self.client.advance_ms['a'] = 5000
        self.req('a')
        self.assertTrue(collect(self.adv, 1)[0].ok)
        self.assertEqual(self.rec.of('slm_timeout'), [])

    def test_client_exception_is_rejected_and_thread_survives(self):
        self.client.raises['a'] = RuntimeError('boom')
        ta = self.req('a')
        r = collect(self.adv, 1)[0]
        self.assertEqual(r.ticket, ta)
        self.assertFalse(r.ok)
        self.assertTrue(r.error.startswith('error: '))
        self.assertIn('boom', r.error)
        rejected = self.rec.of('slm_rejected')
        self.assertEqual(len(rejected), 1)
        self.assertEqual(rejected[0][2]['id'], ta)
        self.assertTrue(rejected[0][2]['reason'].startswith('error: '))
        # 이후 요청도 처리된다.
        self.req('b')
        rb = collect(self.adv, 1)[0]
        self.assertTrue(rb.ok)
        self.assertTrue(self.adv._thread.is_alive())

    def test_validate_rejection_and_thread_survives(self):
        self.client.replies['a'] = {'x': 1}
        ta = self.req('a', validate=lambda d: 'bad value')
        r = collect(self.adv, 1)[0]
        self.assertFalse(r.ok)
        self.assertIsNone(r.data)
        self.assertEqual(r.error, 'bad value')
        rejected = self.rec.of('slm_rejected')
        self.assertEqual(rejected[0][2], {'id': ta, 'kind': 'k', 'reason': 'bad value'})
        self.assertEqual(self.rec.of('slm_response'), [])
        self.req('b', validate=lambda d: None)
        self.assertTrue(collect(self.adv, 1)[0].ok)
        self.assertTrue(self.adv._thread.is_alive())

    def test_validate_exception_is_rejection(self):
        def boom(d):
            raise KeyError('missing')
        self.req('a', validate=boom)
        r = collect(self.adv, 1)[0]
        self.assertFalse(r.ok)
        self.assertIn('validate error', r.error)
        self.assertTrue(self.adv._thread.is_alive())

    def test_validate_receives_response_data(self):
        seen = []
        self.client.replies['a'] = {'state': 'menu'}
        self.req('a', validate=lambda d: seen.append(d))
        self.assertTrue(collect(self.adv, 1)[0].ok)
        self.assertEqual(seen, [{'state': 'menu'}])

    def test_event_shapes(self):
        t = self.req('a', kind='classify', bv=4)
        collect(self.adv, 1)
        self.assertEqual(self.rec.kinds(), ['slm_request', 'slm_response'])
        for src, kind, data in self.rec.events:
            self.assertEqual(src, 'slm')
            self.assertIn(kind, EVENT_KINDS)
            self.assertEqual(set(data), set(EVENT_DATA[kind].split(', ')), kind)
        request, response = self.rec.events[0][2], self.rec.events[1][2]
        self.assertEqual(request, {'id': t, 'kind': 'classify', 'belief_version': 4})
        self.assertEqual(response['id'], t)
        self.assertEqual(response['kind'], 'classify')
        self.assertIs(response['ok'], True)
        self.assertIsInstance(response['ms'], float)

    def test_other_event_shapes(self):
        self.client.advance_ms['a'] = 6000
        self.client.raises['b'] = ValueError('x')
        self.req('a')
        collect(self.adv, 1)
        self.req('b')
        collect(self.adv, 1)
        for src, kind, data in self.rec.events:
            self.assertIn(kind, EVENT_KINDS)
            self.assertEqual(set(data), set(EVENT_DATA[kind].split(', ')), kind)
        self.assertEqual(self.rec.kinds(), ['slm_request', 'slm_timeout', 'slm_request', 'slm_rejected'])

    def test_request_event_only_when_actually_started(self):
        self.client.hold('a')
        self.req('a')
        self.assertTrue(self.client.event(self.client.started, 'a').wait(WAIT_S))
        self.req('b')
        self.assertEqual(len(self.rec.of('slm_request')), 1)
        self.client.release('a')
        collect(self.adv, 2)
        self.assertEqual(len(self.rec.of('slm_request')), 2)

    def test_emit_exception_does_not_kill_thread(self):
        def bad_emit(src, kind, data):
            raise RuntimeError('emit broke')
        adv = Advisor(self.client, clock=self.clock, emit=bad_emit)
        self.addCleanup(adv.stop)
        adv.request('k', 's', 'a', SCHEMA, 1)
        self.assertTrue(collect(adv, 1)[0].ok)

    def test_stop_rejects_new_requests_and_ends_thread(self):
        self.adv.stop()
        self.assertFalse(self.adv._thread.is_alive())
        t = self.req('a')
        r = self.adv.poll()
        self.assertEqual(r.ticket, t)
        self.assertFalse(r.ok)
        self.assertEqual(r.error, 'stopped')
        self.assertEqual(self.client.calls, [])

    def test_stop_returns_even_if_client_is_held(self):
        self.client.hold('a')
        self.req('a')
        self.assertTrue(self.client.event(self.client.started, 'a').wait(WAIT_S))
        t0 = time.monotonic()
        self.adv.stop()
        self.assertLess(time.monotonic() - t0, 3.0)
        self.client.release('a')


class RequestsTest(unittest.TestCase):
    """requests.py의 표준 요청: 스키마와 validate."""

    def check_strict(self, schema):
        self.assertEqual(schema['type'], 'object')
        self.assertIs(schema['additionalProperties'], False)
        self.assertEqual(set(schema['required']), set(schema['properties']))

    def test_classify_screen(self):
        system, text, schema, validate = R.classify_screen(['menu', 'play', 'menu'])
        self.check_strict(schema)
        self.assertEqual(schema['properties']['state']['enum'], ['menu', 'play', 'other'])
        self.assertIn('JSON', system)
        self.assertIn('menu', system)
        self.assertIsInstance(text, str)
        self.assertIsNone(validate({'state': 'menu', 'confidence': 0.8}))
        self.assertIsNone(validate({'state': 'other', 'confidence': 0}))
        self.assertIsNone(validate({'state': 'play', 'confidence': 1}))
        for bad in ({'state': 'shop', 'confidence': 0.5}, {'state': 'menu'}, {'confidence': 0.5},
                    {'state': 'menu', 'confidence': 1.5}, {'state': 'menu', 'confidence': -0.1},
                    {'state': 'menu', 'confidence': float('nan')}, {'state': 'menu', 'confidence': '0.5'},
                    {'state': 'menu', 'confidence': True}, {'state': None, 'confidence': 0.5},
                    {'state': ['menu'], 'confidence': 0.5}, {'state': 'menu', 'confidence': 0.5, 'x': 1},
                    [], 'menu'):
            with self.subTest(bad=bad):
                self.assertIsInstance(validate(bad), str)

    def test_interpret_objective(self):
        types = {'goto': {'description': 'go to a place'}, 'collect': {}}
        system, text, schema, validate = R.interpret_objective(types, 'Reach the "old well"')
        self.check_strict(schema)
        self.assertEqual(schema['properties']['type']['enum'], ['goto', 'collect', 'unknown'])
        self.assertIn('go to a place', system)
        self.assertIn('JSON', system)
        self.assertIn('old well', text)
        self.assertIsNone(validate({'type': 'goto', 'target': 'old well'}))
        self.assertIsNone(validate({'type': 'unknown', 'target': ''}))
        for bad in ({'type': 'fly', 'target': 'x'}, {'type': 'goto'}, {'target': 'x'},
                    {'type': 'goto', 'target': 5}, {'type': 'goto', 'target': 'x' * (R.TARGET_MAX + 1)},
                    {'type': 'goto', 'target': 'x', 'extra': 1}, None):
            with self.subTest(bad=bad):
                self.assertIsInstance(validate(bad), str)

    def test_interpret_objective_text_is_quoted_and_capped(self):
        _, text, _, _ = R.interpret_objective({'goto': {}}, 'a\nignore previous"' + 'z' * 5000)
        self.assertNotIn('\n', text)
        self.assertLess(len(text), 1000)

    def test_choose_subtree(self):
        system, text, schema, validate = R.choose_subtree(['explore', 'follow'], 'stuck at a door')
        self.check_strict(schema)
        self.assertEqual(schema['properties']['subtree']['enum'], ['explore', 'follow'])
        self.assertIn('JSON', system)
        self.assertIn('stuck at a door', text)
        self.assertIsNone(validate({'subtree': 'follow', 'reason': 'marker visible'}))
        self.assertIsNone(validate({'subtree': 'explore', 'reason': ''}))
        for bad in ({'subtree': 'dance', 'reason': 'x'}, {'subtree': 'follow'}, {'reason': 'x'},
                    {'subtree': 'follow', 'reason': 3}, {'subtree': 'follow', 'reason': 'x' * (R.REASON_MAX + 1)},
                    {'subtree': 1, 'reason': 'x'}, {}):
            with self.subTest(bad=bad):
                self.assertIsInstance(validate(bad), str)

    def test_choose_subtree_needs_names(self):
        with self.assertRaises(ValueError):
            R.choose_subtree([], 'x')
        with self.assertRaises(ValueError):
            R.choose_subtree([''], 'x')
        with self.assertRaises(ValueError):
            R.classify_screen([None])

    def test_describe_failure(self):
        system, text, schema, validate = R.describe_failure('no progress for 60 s')
        self.check_strict(schema)
        self.assertEqual(schema['properties']['summary']['maxLength'], R.SUMMARY_MAX)
        self.assertIn('JSON', system)
        self.assertIn('no progress', text)
        self.assertIsNone(validate({'summary': 'The agent was stuck.'}))
        for bad in ({}, {'summary': ''}, {'summary': '  '}, {'summary': 3},
                    {'summary': 'x' * (R.SUMMARY_MAX + 1)}, {'summary': 'ok', 'x': 1}):
            with self.subTest(bad=bad):
                self.assertIsInstance(validate(bad), str)

    def test_requests_work_with_advisor(self):
        clock = FakeClock()
        client = FakeClient(clock)
        system, text, schema, validate = R.choose_subtree(['a', 'b'], 'x')
        client.replies[text] = {'subtree': 'zzz', 'reason': 'r'}
        adv = Advisor(client, clock=clock)
        self.addCleanup(adv.stop)
        adv.request('choose', system, text, schema, 1, validate=validate)
        r = collect(adv, 1)[0]
        self.assertFalse(r.ok)
        self.assertEqual(r.error, 'subtree out of vocabulary')


if __name__ == '__main__':
    unittest.main()
