import unittest

from agent.slm import strategy as st
from agent.slm.advisor import Advisor

S = 1_000_000_000
OPTIONS = {'stealth': 'crouch and avoid fights', 'rush': 'sprint along the route', 'cover': 'fight from cover'}


def ev(kind, t, **data):
    return {'t_ns': int(t * S), 'kind': kind, 'data': data}


def life(log, t0, t1, *events):
    log.feed(ev('belief_change', t0, state_class='gameplay'))
    for e in events:
        log.feed(e)
    return log.feed(ev('belief_change', t1, state_class='dead'))


class LifeLogTests(unittest.TestCase):
    def test_summary_counts_one_life(self):
        log = st.LifeLog()
        log.feed(ev('objective_start', 0, id='quest:1', text='Enter the mall.'))
        out = life(log, 1, 49.2, ev('combat_start', 5), ev('fire_chevron', 6), ev('fire_reticle_red', 7),
                   ev('objective_dist', 8, m=60), ev('objective_dist', 9, m=10))
        self.assertEqual(out, {'objective_id': 'quest:1', 'objective': 'Enter the mall.', 'alive_s': 48.2, 'combats': 1, 'shots': 2,
                               'dist_first_m': 60, 'dist_last_m': 10})

    def test_done_objective_is_forgotten(self):
        log = st.LifeLog()
        log.feed(ev('objective_start', 0, id='quest:1', text='a'))
        log.feed(ev('objective_done', 1, id='quest:1'))
        self.assertIsNone(life(log, 2, 5)['objective_id'])

    def test_repeated_dead_belief_is_one_death(self):
        log = st.LifeLog()
        life(log, 0, 10)
        log.feed(ev('belief_change', 11, state_class='loading'))
        self.assertIsNone(log.feed(ev('belief_change', 12, state_class='dead')))
        self.assertEqual(len(log.lives), 1)

    def test_menu_in_the_middle_keeps_the_life(self):
        log = st.LifeLog()
        log.feed(ev('belief_change', 0, state_class='gameplay'))
        log.feed(ev('belief_change', 5, state_class='menu'))
        log.feed(ev('belief_change', 6, state_class='gameplay'))
        self.assertEqual(log.feed(ev('belief_change', 20, state_class='dead'))['alive_s'], 20.0)

    def test_keeps_last_three(self):
        log = st.LifeLog()
        for i in range(5):
            life(log, i * 100, i * 100 + i + 1)
        self.assertEqual([x['alive_s'] for x in log.lives], [3.0, 4.0, 5.0])


class GateTests(unittest.TestCase):
    def test_due_after_two_deaths_only_on_dead_or_menu_once(self):
        gate = st.StrategyGate(OPTIONS)
        gate.death('a')
        self.assertFalse(gate.due('dead'))
        gate.death('a')
        self.assertFalse(gate.due('gameplay'))
        self.assertFalse(gate.due('loading'))
        self.assertTrue(gate.due('menu'))
        gate.asked()
        self.assertFalse(gate.due('dead'))

    def test_new_objective_resets(self):
        gate = st.StrategyGate(OPTIONS)
        gate.death('a')
        gate.death('a')
        gate.apply('rush')
        gate.death('b')
        self.assertEqual(gate.current, st.KEEP)
        self.assertFalse(gate.due('dead'))

    def test_unknown_objective_deaths_are_not_counted(self):
        gate = st.StrategyGate(OPTIONS)
        gate.death(None)
        gate.death(None)
        self.assertFalse(gate.due('dead'))

    def test_failed_strategies_leave_candidates_until_all_failed(self):
        gate = st.StrategyGate(OPTIONS)
        gate.death('a')
        gate.apply('stealth')
        gate.apply('rush')
        self.assertEqual(gate.candidates(), ['cover'])
        gate.apply('cover')
        self.assertEqual(gate.candidates(), ['stealth', 'rush'])
        self.assertEqual(gate.candidates(), ['stealth', 'rush'])
        gate.apply('stealth')
        self.assertEqual(gate.candidates(), ['rush'])

    def test_needs_two_more_deaths_after_switch(self):
        gate = st.StrategyGate(OPTIONS)
        gate.death('a')
        gate.death('a')
        gate.apply('rush')
        gate.death('a')
        self.assertFalse(gate.due('dead'))
        gate.death('a')
        self.assertTrue(gate.due('dead'))

    def test_rejects_bad_options(self):
        with self.assertRaises(ValueError):
            st.StrategyGate({})
        with self.assertRaises(ValueError):
            st.StrategyGate({st.KEEP: 'x'})
        with self.assertRaises(ValueError):
            st.StrategyGate(OPTIONS).apply('fly')


class _FakeModel:
    def __init__(self, answer):
        self.answer = answer
        self.asked = []

    def ask(self, system, text, schema, image=None):
        self.asked.append((system, text, schema, image))
        return self.answer


def _ask(answer, candidates=('rush', 'cover')):
    model = _FakeModel(answer)
    advisor = Advisor(model, deadline_ms=60000)
    try:
        system, text, schema, validate = st.choose_strategy(OPTIONS, candidates, [{'alive_s': 48.2}])
        advisor.request('strategy', system, text, schema, 1, image=b'frame', validate=validate)
        for _ in range(2000):
            result = advisor.poll()
            if result is not None:
                return model, result
            advisor._thread.join(timeout=0.005)
        raise AssertionError('no result')
    finally:
        advisor.stop()


class RequestTests(unittest.TestCase):
    def test_closed_vocabulary_through_advisor(self):
        model, result = _ask({'strategy': 'cover', 'reason': 'died in the open'})
        self.assertTrue(result.ok)
        system, text, schema, image = model.asked[0]
        self.assertEqual(schema['properties']['strategy']['enum'], ['rush', 'cover'])
        self.assertNotIn('stealth', system)
        self.assertIn('48.2', text)
        self.assertEqual(image, b'frame')

    def test_out_of_vocabulary_is_rejected_and_fallback_picks_first(self):
        _, result = _ask({'strategy': 'stealth', 'reason': ''})
        self.assertFalse(result.ok)
        self.assertEqual(st.fallback(['rush', 'cover']), 'rush')

    def test_no_candidate_raises(self):
        with self.assertRaises(ValueError):
            st.choose_strategy(OPTIONS, ['fly'], [])


if __name__ == '__main__':
    unittest.main()
