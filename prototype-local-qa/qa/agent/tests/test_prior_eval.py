"""eval.prior_eval 시험. score_live 결과와 summary.json 내용을 dict로 만들어 순수 함수만 부른다(게임·세션 파일 없이)."""
import contextlib
import io
import os
import unittest
from pathlib import Path

from agent.eval import prior_eval


def run(name='a/s', valid=True, t_on=100.0, done=None, reasons=None):
    """score_live 결과 흉내. done이 None이면 완주하지 못한 실행이다."""
    return {'name': name, 'valid': valid, 'reasons': reasons or [],
            'task': {'terminal_on_s': t_on, 'complete_s': done, 'completed': done is not None}}


def prior(key='map1', loaded=False, saved=True):
    return {'prior': {'key': key, 'in': None, 'out': None, 'loaded': loaded, 'saved': saved}}


def pair(t1=400.0, t2=200.0, first=None, second=None, sum1=None, sum2=None, limit_s=600.0):
    first = run('a/first', done=t1) if first is None else first
    second = run('a/second', done=t2) if second is None else second
    sum1 = prior(loaded=False, saved=True) if sum1 is None else sum1
    sum2 = prior(loaded=True, saved=True) if sum2 is None else sum2
    return prior_eval.score_pair(first, second, sum1, sum2, limit_s)


class ScorePairTest(unittest.TestCase):
    def test_ratio_and_pass_at_half(self):
        p = pair(400.0, 200.0)
        self.assertEqual((p['t1_s'], p['t2_s'], p['ratio'], p['pass'], p['valid']), (400.0, 200.0, 0.5, True, True))
        p = pair(400.0, 201.0)
        self.assertFalse(p['pass'])
        self.assertTrue(p['valid'])

    def test_incomplete_second_run_fails_the_pair(self):
        p = pair(400.0, None)
        self.assertIsNone(p['t2_s'])
        self.assertIsNone(p['ratio'])
        self.assertFalse(p['pass'])
        self.assertTrue(p['valid'])

    def test_incomplete_first_run_is_censored_at_the_limit(self):
        p = pair(None, 300.0)
        self.assertEqual(p['t1_s'], 600.0)
        self.assertTrue(p['t1_censored'])
        self.assertEqual((p['ratio'], p['pass']), (0.5, True))
        self.assertFalse(pair(400.0, 300.0)['t1_censored'])

    def test_invalid_run_makes_the_pair_invalid_with_prefixed_reasons(self):
        p = pair(first=run('a/first', valid=False, done=400.0, reasons=['x', 'y']),
                 second=run('a/second', valid=False, done=200.0, reasons=['z']))
        self.assertFalse(p['valid'])
        self.assertEqual(p['reasons'], ['first: x', 'first: y', 'second: z'])

    def test_invalid_run_without_reasons_still_invalidates_the_pair(self):
        p = pair(first=run('a/first', valid=False, done=400.0))
        self.assertFalse(p['valid'])
        self.assertEqual(p['reasons'], ['first: 무효'])
        p = pair(second=run('a/second', valid=False, done=200.0))
        self.assertFalse(p['valid'])
        self.assertEqual(p['reasons'], ['second: 무효'])

    def test_second_run_without_a_loaded_prior_is_invalid(self):
        no_summary = prior_eval.score_pair(run(done=400.0), run(done=200.0), prior(), None)
        not_loaded = pair(sum2=prior(loaded=False))
        for p in (no_summary, not_loaded):
            self.assertFalse(p['valid'])
            self.assertEqual(p['reasons'], ['second: 표지를 불러오지 않았다'])

    def test_first_run_must_save_and_must_not_load(self):
        p = prior_eval.score_pair(run(done=400.0), run(done=200.0), None, prior(loaded=True))
        self.assertFalse(p['valid'])
        self.assertIn('first: 표지를 저장하지 않았다', p['reasons'])
        p = pair(sum1=prior(loaded=False, saved=False))
        self.assertEqual(p['reasons'], ['first: 표지를 저장하지 않았다'])
        p = pair(sum1=prior(loaded=True, saved=True))
        self.assertFalse(p['valid'])
        self.assertEqual(p['reasons'], ['first: 지도 없이 돈 실행이 아니다'])

    def test_second_run_must_load_the_file_the_first_run_wrote(self):
        def files(saved, loaded):
            s1, s2 = prior(loaded=False), prior(loaded=True)
            s1['prior']['out'], s2['prior']['in'] = saved, loaded
            return pair(sum1=s1, sum2=s2)
        p = files('a/prior1.json', 'a/prior2.json')
        self.assertFalse(p['valid'])
        self.assertEqual(p['reasons'], ['second: 첫 실행이 쓴 표지 파일을 불러오지 않았다'])
        self.assertTrue(files('a/prior1.json', 'a/./prior1.json')['valid'])
        if os.name == 'nt':                                    # 슬래시 방향과 대소문자는 윈도에서만 같은 파일이다
            self.assertTrue(files('C:\\Runs\\Prior1.json', 'c:/runs/prior1.JSON')['valid'])

    def test_different_map_keys_are_invalid(self):
        p = pair(sum1=prior(key='map1'), sum2=prior(key='map2', loaded=True))
        self.assertFalse(p['valid'])
        self.assertEqual(p['reasons'], ['맵 키가 다르다'])
        self.assertTrue(pair(sum1=prior(key='map1'), sum2=prior(key='map1', loaded=True))['valid'])

    def test_stages_split_terminal_and_after(self):
        p = pair(first=run('a/first', t_on=100.0, done=400.0), second=run('a/second', t_on=60.0, done=200.0))
        self.assertEqual(p['stages'], {'terminal_on_s': [100.0, 60.0], 'after_terminal_s': [300.0, 140.0]})
        p = pair(first=run('a/first', t_on=None, done=400.0), second=run('a/second', t_on=60.0, done=None))
        self.assertEqual(p['stages'], {'terminal_on_s': [None, 60.0], 'after_terminal_s': [None, None]})


def many(valid_passes, valid_fails=0, invalid=0):
    pairs = [pair(400.0, 100.0) for _ in range(valid_passes)] + [pair(400.0, 300.0) for _ in range(valid_fails)]
    pairs += [pair(sum2=prior(loaded=False)) for _ in range(invalid)]
    return pairs


class EvaluatePairsTest(unittest.TestCase):
    def test_gate_needs_five_valid_pairs_and_three_passes(self):
        self.assertTrue(prior_eval.evaluate_pairs(many(3, 2))['gate_pass'])
        self.assertFalse(prior_eval.evaluate_pairs(many(2, 3))['gate_pass'])
        self.assertFalse(prior_eval.evaluate_pairs(many(4))['gate_pass'])

    def test_invalid_pairs_are_left_out_of_the_counts_and_listed(self):
        res = prior_eval.evaluate_pairs(many(3, 1, invalid=2))
        self.assertEqual((res['pairs'], res['valid_pairs'], res['passed']), (6, 4, 3))
        self.assertFalse(res['gate_pass'])
        self.assertEqual(len(res['t1_s']), 4)
        self.assertEqual(res['invalid'], [{'name': 'a/first=a/second', 'reasons': ['second: 표지를 불러오지 않았다']}] * 2)
        self.assertEqual(len(res['results']), 6)
        lo, hi = res['passed_wilson']
        self.assertTrue(0.0 < lo < 0.75 < hi < 1.0)
        self.assertIsNone(prior_eval.evaluate_pairs(many(0, 0, invalid=1))['passed_wilson'])

    def test_ratio_median_treats_incomplete_as_infinite(self):
        def with_none(n_none):
            return [pair(400.0, None) for _ in range(n_none)] + [pair(400.0, 100.0 * (i + 1)) for i in range(5 - n_none)]
        self.assertIsNone(prior_eval.evaluate_pairs(with_none(3))['ratio_median'])
        # 2쌍이 None이면 비 [0.25, 0.5, 0.75, inf, inf]의 중앙값은 0.75
        self.assertEqual(prior_eval.evaluate_pairs(with_none(2))['ratio_median'], 0.75)
        self.assertIsNone(prior_eval.evaluate_pairs([])['ratio_median'])

    def test_cross_fraction_counts_all_pairings(self):
        # t1 [400, 200], t2 [100, 150]: 짝 (400,100) (400,150) (200,100)은 절반 이하, (200,150)은 아니다
        res = prior_eval.evaluate_pairs([pair(400.0, 100.0), pair(200.0, 150.0)])
        self.assertEqual(res['cross'], {'n': 4, 'passed': 3, 'fraction': 0.75})
        res = prior_eval.evaluate_pairs([pair(400.0, 100.0), pair(200.0, None)])
        self.assertEqual(res['t2_s'], [100.0, None])
        self.assertEqual(res['cross'], {'n': 4, 'passed': 2, 'fraction': 0.5})
        self.assertEqual(prior_eval.evaluate_pairs([])['cross'], {'n': 0, 'passed': 0, 'fraction': None})

    def test_stage_medians_skip_missing_values(self):
        pairs = [pair(first=run('a/f', t_on=100.0, done=400.0), second=run('a/s', t_on=40.0, done=200.0)),
                 pair(first=run('a/f', t_on=300.0, done=500.0), second=run('a/s', t_on=None, done=250.0)),
                 pair(first=run('a/f', t_on=None, done=300.0), second=run('a/s', t_on=60.0, done=None))]
        st = prior_eval.evaluate_pairs(pairs)['stages']
        self.assertEqual(st['terminal_on_median_s'], [200.0, 50.0])
        self.assertEqual(st['after_terminal_median_s'], [250.0, 160.0])
        self.assertEqual(prior_eval.evaluate_pairs([])['stages'],
                         {'terminal_on_median_s': [None, None], 'after_terminal_median_s': [None, None]})


class CliTest(unittest.TestCase):
    def test_cli_rejects_a_malformed_pair(self):
        for bad in ('nowhere:nothing', 'nowhere:nothing=nowhere:nothing', 'abc'):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
                prior_eval.main(['pairs', bad, '--card', 'no_such_game'])
            self.assertEqual(cm.exception.code, 2)


class BoundaryTest(unittest.TestCase):
    def test_no_runtime_import(self):
        src = Path(prior_eval.__file__).read_text(encoding='utf-8')
        self.assertNotIn('agent.runtime', src)


if __name__ == '__main__':
    unittest.main()
