"""월드모델 시험: 믿음 히스테리시스, 경로 탐색, 기대 추적, 통계 왕복."""
import json
import tempfile
import unittest
from pathlib import Path

from agent.contracts import EVENT_DATA, INITIAL_BELIEF, Belief, Observation
from agent.tests.test_gamecard import VIRTUAL_CARD
from agent.world.gamecard import GameCard
from agent.world.model import (BeliefUpdater, Expectation, ExpectationTracker, Predictor,
                               WorldModel)

MS = 1_000_000


class FakeClock:
    def __init__(self, t=0):
        self.t = t

    def __call__(self):
        return self.t


class Events:
    """emit 대용. 사건을 모아 둔다."""

    def __init__(self):
        self.items = []

    def __call__(self, src, kind, data):
        self.items.append((src, kind, dict(data)))

    def of(self, kind):
        return [d for _, k, d in self.items if k == kind]


def obs(state, conf=0.9, frame_id=0, t_ns=0):
    return Observation(t_ns, frame_id, state, conf)


class BeliefUpdaterTest(unittest.TestCase):
    def setUp(self):
        self.card = GameCard.from_dict(VIRTUAL_CARD)
        self.clock = FakeClock(5 * MS)
        self.ev = Events()
        self.up = BeliefUpdater(self.card, self.clock, self.ev)

    def feed(self, *pairs):
        for state, conf in pairs:
            self.up.update(obs(state, conf))

    def test_initial_belief(self):
        self.assertEqual(self.up.current(), INITIAL_BELIEF)

    def test_switch_after_k_consecutive(self):
        self.feed(('gameplay', 0.9), ('gameplay', 0.9))
        self.assertEqual(self.up.current().state, 'unknown')
        self.assertEqual(self.ev.of('belief_change'), [])
        b = self.up.update(obs('gameplay', 0.9))
        self.assertEqual(b.state, 'gameplay')
        self.assertEqual(b.state_class, 'gameplay')
        self.assertEqual(b.version, 1)
        self.assertEqual(b.since_ns, 5 * MS)
        self.assertAlmostEqual(b.confidence, 0.9)
        self.assertIs(self.up.current(), b)

    def test_flicker_is_ignored(self):
        self.feed(('gameplay', 0.9), ('gameplay', 0.9), ('gameplay', 0.9))
        version = self.up.current().version
        # 한 번 또는 두 번씩 끼어드는 다른 상태는 믿음을 바꾸지 않는다
        self.feed(('paused', 0.9), ('gameplay', 0.9), ('paused', 0.9), ('paused', 0.9),
                  ('gameplay', 0.9), ('dead', 0.9), ('gameplay', 0.9))
        self.assertEqual(self.up.current().state, 'gameplay')
        self.assertEqual(self.up.current().version, version)
        self.assertEqual(len(self.ev.of('belief_change')), 1)

    def test_candidate_must_be_consecutive(self):
        self.feed(('gameplay', 0.9), ('gameplay', 0.9), ('gameplay', 0.9))
        # paused 2번 - gameplay 1번 - paused 2번: 어디서도 3연속이 아니다
        self.feed(('paused', 0.9), ('paused', 0.9), ('gameplay', 0.9), ('paused', 0.9), ('paused', 0.9))
        self.assertEqual(self.up.current().state, 'gameplay')

    def test_alternating_new_states_never_switch(self):
        self.feed(('gameplay', 0.9), ('gameplay', 0.9), ('gameplay', 0.9))
        self.feed(('paused', 0.9), ('menu', 0.9), ('paused', 0.9), ('menu', 0.9), ('paused', 0.9))
        self.assertEqual(self.up.current().state, 'gameplay')

    def test_second_switch_and_version_increments(self):
        self.feed(('gameplay', 0.9))
        self.feed(('gameplay', 0.9), ('gameplay', 0.9))
        self.clock.t = 9 * MS
        self.feed(('paused', 0.8), ('paused', 0.8), ('paused', 0.8))
        b = self.up.current()
        self.assertEqual((b.state, b.state_class, b.version, b.since_ns), ('paused', 'menu', 2, 9 * MS))
        self.feed(('gameplay', 0.9), ('gameplay', 0.9), ('gameplay', 0.9))
        self.assertEqual(self.up.current().version, 3)

    def test_belief_change_events(self):
        self.feed(*[('gameplay', 0.9)] * 1)
        self.feed(('gameplay', 0.9), ('gameplay', 0.9))
        self.feed(('dead', 0.7), ('dead', 0.8), ('dead', 0.9))
        evs = self.ev.of('belief_change')
        self.assertEqual(len(evs), 2)
        self.assertEqual(evs[0]['from'], 'unknown')
        self.assertEqual(evs[0]['to'], 'gameplay')
        self.assertEqual(evs[0]['version'], 1)
        self.assertEqual(evs[1]['from'], 'gameplay')
        self.assertEqual(evs[1]['to'], 'dead')
        self.assertEqual(evs[1]['state_class'], 'dead')
        self.assertEqual(evs[1]['version'], 2)
        self.assertAlmostEqual(evs[1]['confidence'], 0.8)
        for src, kind, data in self.ev.items:
            self.assertEqual(src, 'world')
            self.assertEqual(set(data), set(EVENT_DATA[kind].replace(' ', '').split(',')))

    def test_low_confidence_state_not_adopted(self):
        self.feed(*[('gameplay', 0.59)] * 5)
        self.assertEqual(self.up.current().state, 'unknown')
        self.assertEqual(self.up.current().version, 0)

    def test_low_confidence_run_goes_to_unknown(self):
        self.feed(*[('gameplay', 0.9)] * 3)
        self.feed(('gameplay', 0.3), ('gameplay', 0.2))
        self.assertEqual(self.up.current().state, 'gameplay')
        self.feed(('gameplay', 0.4))
        b = self.up.current()
        self.assertEqual((b.state, b.state_class, b.version), ('unknown', 'unknown', 2))
        self.assertEqual(self.ev.of('belief_change')[-1]['to'], 'unknown')

    def test_mixed_low_confidence_states_count_as_unknown(self):
        self.feed(*[('gameplay', 0.9)] * 3)
        self.feed(('paused', 0.3), ('dead', 0.2), ('menu', 0.1))
        self.assertEqual(self.up.current().state, 'unknown')

    def test_low_confidence_interrupted_by_good_frame(self):
        self.feed(*[('gameplay', 0.9)] * 3)
        self.feed(('gameplay', 0.3), ('gameplay', 0.3), ('gameplay', 0.9), ('gameplay', 0.3), ('gameplay', 0.3))
        self.assertEqual(self.up.current().state, 'gameplay')

    def test_unknown_state_in_observation_counts_as_unknown(self):
        self.feed(*[('gameplay', 0.9)] * 3)
        self.feed(*[('unknown', 0.9)] * 3)
        self.assertEqual(self.up.current().state, 'unknown')

    def test_state_not_in_card_counts_as_unknown(self):
        self.feed(*[('gameplay', 0.9)] * 3)
        self.feed(*[('mystery', 0.99)] * 3)
        self.assertEqual(self.up.current().state, 'unknown')

    def test_recover_from_unknown(self):
        self.feed(*[('gameplay', 0.9)] * 3)
        self.feed(*[('gameplay', 0.1)] * 3)
        self.feed(*[('gameplay', 0.9)] * 3)
        b = self.up.current()
        self.assertEqual((b.state, b.version), ('gameplay', 3))

    def test_custom_confirm_frames_and_confidence(self):
        up = BeliefUpdater(self.card, self.clock, self.ev, confirm_frames=1, min_confidence=0.8)
        self.assertEqual(up.update(obs('gameplay', 0.7)).state, 'unknown')
        self.assertEqual(up.update(obs('gameplay', 0.8)).state, 'gameplay')
        up = BeliefUpdater(self.card, self.clock, self.ev, confirm_frames=5)
        for _ in range(4):
            up.update(obs('gameplay'))
        self.assertEqual(up.current().state, 'unknown')
        up.update(obs('gameplay'))
        self.assertEqual(up.current().state, 'gameplay')

    def test_confirm_frames_must_be_positive(self):
        with self.assertRaises(ValueError):
            BeliefUpdater(self.card, self.clock, self.ev, confirm_frames=0)


class WorldModelTest(unittest.TestCase):
    def setUp(self):
        self.card = GameCard.from_dict(VIRTUAL_CARD)
        self.ev = Events()
        self.model = WorldModel(self.card, self.ev)

    def test_transitions_from(self):
        acts = {t['action'] for t in self.model.transitions_from('paused')}
        self.assertEqual(acts, {'resume', 'open_menu'})
        self.assertEqual(self.model.transitions_from('cutscene'), [])
        self.assertEqual(self.model.transitions_from('nowhere'), [])
        self.model.transitions_from('paused')[0]['action'] = 'x'
        self.assertEqual({t['action'] for t in self.model.transitions_from('paused')}, acts)

    def test_path_same_state_is_empty(self):
        self.assertEqual(self.model.path('gameplay', 'gameplay'), [])

    def test_path_direct_and_multi_step(self):
        p = self.model.path('gameplay', 'paused')
        self.assertEqual([t['action'] for t in p], ['pause'])
        p = self.model.path('gameplay', 'loading')
        self.assertEqual([(t['from'], t['to']) for t in p],
                         [('gameplay', 'paused'), ('paused', 'menu'), ('menu', 'loading')])

    def test_path_shortest(self):
        p = self.model.path('menu', 'gameplay')
        self.assertEqual([t['to'] for t in p], ['paused', 'gameplay'])   # loading 경유(2단계)와 같은 길이

    def test_path_unreachable_is_none(self):
        self.assertIsNone(self.model.path('gameplay', 'cutscene'))
        self.assertIsNone(self.model.path('gameplay', 'online'))
        self.assertIsNone(self.model.path('gameplay', 'dead'))
        self.assertIsNone(self.model.path('nowhere', 'gameplay'))
        self.assertIsNone(self.model.path('gameplay', 'nowhere'))

    def test_path_with_cycle_terminates(self):
        # paused <-> menu 순환이 있어도 끝난다
        self.assertIsNone(self.model.path('paused', 'dead'))

    def test_path_to_class(self):
        p = self.model.path_to_class('menu', 'gameplay')
        self.assertEqual(p[-1]['to'], 'gameplay')
        p = self.model.path_to_class('gameplay', 'menu')
        self.assertEqual([t['to'] for t in p], ['paused'])
        self.assertEqual(self.model.path_to_class('paused', 'menu'), [])
        self.assertIsNone(self.model.path_to_class('gameplay', 'dead'))
        self.assertIsNone(self.model.path_to_class('gameplay', 'forbidden'))
        self.assertIsNone(self.model.path_to_class('gameplay', 'dialog'))

    def test_expect(self):
        e = self.model.expect('gameplay', 'pause')
        self.assertEqual(e, Expectation(('paused',), 1500))
        self.assertIsNone(self.model.expect('gameplay', 'resume'))
        self.assertIsNone(self.model.expect('nowhere', 'pause'))

    def test_expect_merges_same_action(self):
        e = self.model.expect('dead', 'respawn')
        self.assertEqual(e.next_states, ('gameplay', 'loading'))
        self.assertEqual(e.within_ms, 20000)

    def test_satisfies_predictor_protocol(self):
        self.assertIsInstance(self.model, Predictor)
        self.assertNotIsInstance(object(), Predictor)

    def test_stats_empty(self):
        self.assertEqual(self.model.stats(), {})

    def test_record_and_stats(self):
        self.model.record('gameplay', 'paused', 'pause', 100.0, True)
        self.model.record('gameplay', 'paused', 'pause', 300.0, True)
        self.model.record('gameplay', 'menu', 'pause', 50.0, False)
        s = self.model.stats()
        e = s['gameplay']['pause']['paused']
        self.assertEqual((e['count'], e['expected']), (2, 2))
        self.assertEqual((e['total_ms'], e['max_ms'], e['mean_ms']), (400.0, 300.0, 200.0))
        e = s['gameplay']['pause']['menu']
        self.assertEqual((e['count'], e['expected']), (1, 0))

    def test_stats_returns_copy(self):
        self.model.record('a', 'b', 'x', 1.0, True)
        self.model.stats()['a']['x']['b']['count'] = 99
        self.assertEqual(self.model.stats()['a']['x']['b']['count'], 1)

    def test_save_load_roundtrip(self):
        self.model.record('gameplay', 'paused', 'pause', 100.0, True)
        self.model.record('gameplay', 'paused', 'pause', 300.5, True)
        self.model.record('paused', 'dead', 'resume', 40.0, False)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'stats.json'
            self.model.save(p)
            self.assertEqual(list(Path(tmp).iterdir()), [p])      # 임시 파일이 남지 않는다
            json.loads(p.read_text(encoding='utf-8'))
            other = WorldModel(self.card, self.ev)
            other.load(p)
        self.assertEqual(other.stats(), self.model.stats())
        other.record('gameplay', 'paused', 'pause', 10.0, True)    # 읽은 뒤에도 이어서 쌓인다
        self.assertEqual(other.stats()['gameplay']['pause']['paused']['count'], 3)

    def test_load_replaces_existing_stats(self):
        self.model.record('a', 'b', 'x', 1.0, True)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'stats.json'
            WorldModel(self.card, self.ev).save(p)
            self.model.load(p)
        self.assertEqual(self.model.stats(), {})

    def test_load_rejects_bad_files_and_keeps_stats(self):
        self.model.record('a', 'b', 'x', 1.0, True)
        before = self.model.stats()
        bad_docs = [
            '[]',
            json.dumps({'version': 99, 'game': 'virtual', 'stats': {}}),
            json.dumps({'version': 1, 'game': 'other', 'stats': {}}),
            json.dumps({'version': 1, 'game': 'virtual', 'stats': {'a': {'x': {'b': {'count': 1}}}}}),
            json.dumps({'version': 1, 'game': 'virtual', 'stats': []}),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'stats.json'
            for doc in bad_docs:
                p.write_text(doc, encoding='utf-8')
                with self.assertRaises(ValueError, msg=doc):
                    self.model.load(p)
            self.assertEqual(self.model.stats(), before)


class ExpectationTrackerTest(unittest.TestCase):
    def setUp(self):
        self.card = GameCard.from_dict(VIRTUAL_CARD)
        self.ev = Events()
        self.model = WorldModel(self.card, self.ev)
        self.tr = ExpectationTracker(self.model, self.ev)

    @staticmethod
    def belief(state, version=1):
        return Belief(state, 'x', 0, version, 0.9)

    def test_arm_returns_whether_expectation_exists(self):
        self.assertTrue(self.tr.arm('gameplay', 'pause', 0))
        self.assertTrue(self.tr.pending())
        self.assertFalse(self.tr.arm('gameplay', 'resume', 0))
        self.assertFalse(self.tr.pending())

    def test_observe_without_arm_does_nothing(self):
        self.tr.observe(self.belief('paused'), 10 * MS)
        self.assertEqual(self.ev.items, [])

    def test_expected_transition_within_deadline(self):
        self.tr.arm('gameplay', 'pause', 1000 * MS)
        self.tr.observe(self.belief('gameplay'), 1500 * MS)          # 아직 그대로: 기한 안
        self.assertEqual(self.ev.items, [])
        self.tr.observe(self.belief('paused'), 1700 * MS)
        (e,) = self.ev.of('transition')
        self.assertEqual((e['from'], e['to'], e['action'], e['expected']),
                         ('gameplay', 'paused', 'pause', True))
        self.assertAlmostEqual(e['ms'], 700.0)
        self.assertEqual(self.ev.of('expectation_violation'), [])
        s = self.model.stats()['gameplay']['pause']['paused']
        self.assertEqual((s['count'], s['expected'], s['total_ms']), (1, 1, 700.0))
        self.assertFalse(self.tr.pending())
        self.assertEqual(self.tr.violations(), 0)

    def test_transition_at_exactly_deadline_is_not_violation(self):
        self.tr.arm('gameplay', 'pause', 0)
        self.tr.observe(self.belief('gameplay'), 1500 * MS)          # 기한 경계: 위반 아님
        self.assertEqual(self.ev.of('expectation_violation'), [])
        self.tr.observe(self.belief('paused'), 1500 * MS)
        self.assertTrue(self.ev.of('transition')[0]['expected'])

    def test_violation_after_deadline_emitted_once(self):
        self.tr.arm('gameplay', 'pause', 0)
        self.tr.observe(self.belief('gameplay'), 1501 * MS)
        (v,) = self.ev.of('expectation_violation')
        self.assertEqual((v['state'], v['action'], v['expected'], v['observed']),
                         ('gameplay', 'pause', ['paused'], 'gameplay'))
        self.assertAlmostEqual(v['waited_ms'], 1501.0)
        self.assertEqual(self.tr.violations(), 1)
        self.assertFalse(self.tr.pending())
        self.tr.observe(self.belief('gameplay'), 3000 * MS)          # 해제됐으니 다시 내지 않는다
        self.assertEqual(len(self.ev.of('expectation_violation')), 1)
        self.assertEqual(self.ev.of('transition'), [])
        self.assertEqual(self.model.stats(), {})

    def test_unexpected_transition(self):
        self.tr.arm('paused', 'resume', 0)
        self.tr.observe(self.belief('menu'), 400 * MS)
        (e,) = self.ev.of('transition')
        self.assertEqual((e['from'], e['to'], e['action'], e['expected']),
                         ('paused', 'menu', 'resume', False))
        self.assertEqual(self.ev.of('expectation_violation'), [])
        s = self.model.stats()['paused']['resume']['menu']
        self.assertEqual((s['count'], s['expected']), (1, 0))
        self.assertFalse(self.tr.pending())

    def test_unexpected_transition_to_unknown(self):
        self.tr.arm('paused', 'resume', 0)
        self.tr.observe(self.belief('unknown'), 100 * MS)
        self.assertEqual(self.ev.of('transition')[0]['expected'], False)

    def test_consecutive_violations_count(self):
        t = 0
        for n in range(1, 4):
            self.assertTrue(self.tr.arm('gameplay', 'pause', t))
            t += 2000 * MS
            self.tr.observe(self.belief('gameplay'), t)
            self.assertEqual(self.tr.violations(), n)
        self.assertEqual(len(self.ev.of('expectation_violation')), 3)

    def test_success_resets_violation_count(self):
        self.tr.arm('gameplay', 'pause', 0)
        self.tr.observe(self.belief('gameplay'), 2000 * MS)
        self.assertEqual(self.tr.violations(), 1)
        self.tr.arm('gameplay', 'pause', 3000 * MS)
        self.tr.observe(self.belief('paused'), 3100 * MS)
        self.assertEqual(self.tr.violations(), 0)

    def test_unexpected_transition_resets_violation_count(self):
        self.tr.arm('paused', 'resume', 0)
        self.tr.observe(self.belief('paused'), 2000 * MS)
        self.assertEqual(self.tr.violations(), 1)
        self.tr.arm('paused', 'resume', 3000 * MS)
        self.tr.observe(self.belief('menu'), 3100 * MS)
        self.assertEqual(self.tr.violations(), 0)

    def test_violations_count_per_state_action(self):
        self.tr.arm('gameplay', 'pause', 0)
        self.tr.observe(self.belief('gameplay'), 2000 * MS)
        self.tr.observe(self.belief('gameplay'), 2100 * MS)
        self.assertEqual(self.tr.violations(), 1)
        self.tr.arm('paused', 'resume', 3000 * MS)                  # 다른 (state, action)
        self.tr.observe(self.belief('paused'), 5000 * MS)
        self.assertEqual(self.tr.violations(), 1)                   # 이어진 위반이 아니라 새로 센다
        self.tr.arm('paused', 'resume', 6000 * MS)
        self.tr.observe(self.belief('paused'), 8000 * MS)
        self.assertEqual(self.tr.violations(), 2)

    def test_rearm_replaces_pending(self):
        self.tr.arm('gameplay', 'pause', 0)
        self.tr.arm('paused', 'resume', 100 * MS)
        self.tr.observe(self.belief('gameplay'), 300 * MS)
        (e,) = self.ev.of('transition')
        self.assertEqual((e['from'], e['to'], e['expected']), ('paused', 'gameplay', True))

    def test_arm_without_expectation_drops_pending(self):
        self.tr.arm('gameplay', 'pause', 0)
        self.tr.arm('gameplay', 'jump', 10 * MS)
        self.tr.observe(self.belief('paused'), 100 * MS)
        self.assertEqual(self.ev.items, [])

    def test_merged_expectation_accepts_any_listed_state(self):
        self.tr.arm('dead', 'respawn', 0)
        self.tr.observe(self.belief('loading'), 500 * MS)
        self.assertTrue(self.ev.of('transition')[0]['expected'])

    def test_reset(self):
        self.tr.arm('gameplay', 'pause', 0)
        self.tr.observe(self.belief('gameplay'), 2000 * MS)
        self.tr.arm('gameplay', 'pause', 3000 * MS)
        self.tr.reset()
        self.assertEqual((self.tr.violations(), self.tr.pending()), (0, False))

    def test_event_fields_match_contract(self):
        self.tr.arm('gameplay', 'pause', 0)
        self.tr.observe(self.belief('gameplay'), 2000 * MS)
        self.tr.arm('gameplay', 'pause', 0)
        self.tr.observe(self.belief('paused'), 10 * MS)
        for src, kind, data in self.ev.items:
            self.assertEqual(src, 'world')
            self.assertEqual(set(data), set(EVENT_DATA[kind].replace(' ', '').split(',')))

    def test_works_with_any_predictor_model(self):
        class Fixed(WorldModel):
            def expect(self, state, action):
                return Expectation(('gameplay',), 100)
        tr = ExpectationTracker(Fixed(self.card, self.ev), self.ev)
        self.assertTrue(tr.arm('anything', 'any', 0))


if __name__ == '__main__':
    unittest.main()
