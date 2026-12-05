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


MISSION = {'retreat': {'max_retreats': 3, 'run_ms': 3500, 'breakaway': {'near_m': 80}}, 'crouch': {'key': 'c', 'hp_below': 100},
           'stealth': {'key': 'c', 'deaths': 0}, 'threat': {'enabled': False}}


def clause(overlay=None, **extra):
    """옵션 둘짜리 올바른 절. overlay는 첫 옵션의 것."""
    first = {'retreat': {'max_retreats': 1}} if overlay is None else overlay
    return {'enabled': True, 'options': {'rush': {'describe': 'sprint', 'overlay': first},
                                         'cover': {'describe': 'cover', 'overlay': {}}}, **extra}


class CheckTests(unittest.TestCase):
    def test_valid_clauses_have_no_problem(self):
        full = clause({'retreat': {'max_retreats': 1, 'breakaway': {'near_m': 150, 'gap_ms': 10000, 'max_per_combat': 3,
                                                                    'hp_hits': 1, 'min_deaths': 1}}}, need=2, deadline_ms=15000)
        for good in (None, {}, full, clause({'retreat': {'breakaway': None}}), {'enabled': False}):
            self.assertEqual(st.check(good, MISSION), [], good)

    def test_overlay_outside_the_allow_list(self):
        for overlay, where in (
                ({'stealth': {'deaths': 0}}, 'stealth'),
                ({'threat': {'enabled': True}}, 'threat'),
                ({'retreat': {'run_ms': 100}}, 'retreat.run_ms'),
                ({'retreat': {'breakaway': {'run_ms': 100}}}, 'retreat.breakaway.run_ms'),
                ({'retreat': None}, 'retreat'),
                ({'retreat': {'max_retreats': None}}, 'retreat.max_retreats'),
                ({'crouch': {'hp_below': 150}}, 'crouch'),
                ({'retreat': {'breakaway': {'near_m': None}}}, 'retreat.breakaway.near_m'),
                ({'retreat': {'max_retreats': 0}}, 'retreat.max_retreats'),
                ({'retreat': {'max_retreats': 1.5}}, 'retreat.max_retreats'),
                ({'retreat': {'max_retreats': True}}, 'retreat.max_retreats'),
                ({'retreat': {'breakaway': 3}}, 'retreat.breakaway'),
                ({'retreat': {'breakaway': {'gap_ms': 0}}}, 'retreat.breakaway.gap_ms'),
                ({'retreat': {'breakaway': {'hp_hits': 1.5}}}, 'retreat.breakaway.hp_hits')):
            problems = st.check(clause(overlay), MISSION)
            self.assertEqual(len(problems), 1, (overlay, problems))
            self.assertTrue(problems[0].startswith(f'.options.rush.overlay.{where}: '), (overlay, problems))

    def test_missing_target_sections(self):
        for overlay, mission in (({'retreat': {'max_retreats': 1}}, {}),
                                 ({'retreat': {'max_retreats': 1}}, {'retreat': None}),
                                 ({'retreat': {'breakaway': None}}, {'retreat': {}}),
                                 ({'retreat': {'breakaway': {'near_m': 1}}}, {'retreat': {'breakaway': None}})):
            self.assertEqual(len(st.check(clause(overlay), mission)), 1, (overlay, mission))

    def test_clause_shape(self):
        option = {'describe': 'x', 'overlay': {}}
        for bad in (clause(extra=1), clause(need=0), clause(need=True), clause(need=1.5), clause(deadline_ms=0),
                    clause(deadline_ms=True), clause(deadline_ms=float('nan')), {**clause(), 'enabled': 1},
                    {'enabled': True}, {'options': {'rush': option}},
                    {'options': {f'a{"b" * i}': option for i in range(7)}},
                    {'options': {'keep': option, 'rush': option}}, {'options': {'Rush': option, 'cover': option}},
                    {'options': {'rush\n': option, 'cover': option}}, {'options': {'a' * 25: option, 'cover': option}},
                    {'options': {'rush': {'describe': '', 'overlay': {}}, 'cover': option}},
                    {'options': {'rush': {'describe': 'x' * 121, 'overlay': {}}, 'cover': option}},
                    {'options': {'rush': {'describe': 'x'}, 'cover': option}},
                    {'options': {'rush': {**option, 'weight': 1}, 'cover': option}}):
            self.assertEqual(len(st.check(bad, MISSION)), 1, bad)

    def test_garbage_never_raises(self):
        for junk in (0, 1.5, True, 'x', '', [], [1], (), {1}, {None: None}, {'options': None}, {'options': 1},
                     {'options': {1: 2, None: []}}, {'enabled': 'yes', 'options': []}, {'need': float('inf')},
                     {'options': {'a': {'describe': 5, 'overlay': []}, 'b': {'overlay': {'retreat': 3, 5: {}}}}},
                     {'options': {'a': {'describe': 'x', 'overlay': {'crouch': {1: 2}}}, 'b': None}}):
            for mission in (MISSION, None, 'x', {'retreat': 1}):
                problems = st.check(junk, mission)
                self.assertTrue(problems, junk)
                self.assertTrue(all(p.startswith(('.', ':')) for p in problems), problems)


class ApplyOverlayTests(unittest.TestCase):
    def test_merges_deletes_and_keeps_input(self):
        mission = {'retreat': {'max_retreats': 3, 'run_ms': 1, 'breakaway': {'near_m': 80, 'gap_ms': 5}},
                   'crouch': {'hp_below': 100}}
        overlay = {'retreat': {'max_retreats': 1, 'breakaway': {'near_m': 150}}}
        out = st.apply_overlay(mission, overlay)
        self.assertEqual(out['retreat'], {'max_retreats': 1, 'run_ms': 1, 'breakaway': {'near_m': 150, 'gap_ms': 5}})
        gone = st.apply_overlay(mission, {'retreat': {'breakaway': None}})
        self.assertEqual(gone['retreat'], {'max_retreats': 3, 'run_ms': 1})
        gone['crouch']['hp_below'] = 1
        self.assertEqual(mission, {'retreat': {'max_retreats': 3, 'run_ms': 1, 'breakaway': {'near_m': 80, 'gap_ms': 5}},
                                   'crouch': {'hp_below': 100}})
        self.assertEqual(overlay, {'retreat': {'max_retreats': 1, 'breakaway': {'near_m': 150}}})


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
