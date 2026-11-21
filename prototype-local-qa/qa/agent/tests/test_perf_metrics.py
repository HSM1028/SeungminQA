"""metrics.perf 시험. 합성 사건 목록으로 요약·구간 나누기·기준선 비교를 본다."""
import json
import unittest

from agent.metrics import perf

NS = 1_000_000_000


def E(t, kind, data=None):
    return {'t_ns': round(t * NS), 'src': 'test', 'kind': kind, 'session': 's', 'data': data or {}}


def belief(t, state_class, to):
    return E(t, 'belief_change', {'from': 'y', 'to': to, 'state_class': state_class})


def pf(t, p50=16.0, p95=20.0, p99=24.0, mx=30.0, n=30):
    return E(t, 'perf_frame', {'n': n, 'ft_p50': p50, 'ft_p95': p95, 'ft_p99': p99, 'ft_max': mx,
                               'cpu_busy_ms': None, 'gpu_busy_ms': None, 'window_ms': 500})


def place(t, name):
    return E(t, 'observation', {'frame_id': 1, 'state': 's', 'confidence': 1.0, 'signals': {'place': name}})


def ps(t, private=None, rss=None):
    return E(t, 'perf_sys', {'cpu_percent': None, 'rss_mb': rss, 'private_mb': private, 'handles': None,
                             'gpu_percent': None, 'vram_mb': None})


def run(*parts):
    """parts: (상태 이름, 부류, 창 수, p95). 상태마다 belief_change를 낸 뒤 0.5초 간격으로 창을 낸다."""
    evs, t = [], 0.0
    for state, cls, count, p95 in parts:
        evs.append(belief(t, cls, state))
        for _ in range(count):
            t += 0.5
            evs.append(pf(t, p95=p95))
    return evs


class FrameSummaryTest(unittest.TestCase):
    def test_gameplay_only(self):
        evs = [belief(0, 'loading', 'load'), pf(1, mx=900.0), belief(2, 'gameplay', 'play'),
               pf(3, p50=10.0, p95=20.0, p99=30.0, mx=40.0), pf(3.5, p50=20.0, p95=30.0, p99=40.0, mx=50.0),
               pf(4, p50=30.0, p95=40.0, p99=50.0, mx=60.0, n=0),
               E(5, 'perf_missing', {'metric': 'frame_time', 'reason': 'x'})]
        s = perf.frame_summary(evs)
        self.assertEqual(s['windows'], 3)
        self.assertEqual(s['ft_p50_median'], 20.0)
        self.assertEqual(s['ft_p95_median'], 30.0)
        self.assertEqual(s['ft_p99_median'], 40.0)
        self.assertEqual(s['ft_max'], 60.0)
        self.assertAlmostEqual(s['fps_avg'], 60 / 1.0)           # 두 창(1초)에 60장, n=0 창은 시간에도 안 센다
        self.assertEqual(s['missing_count'], 1)

    def test_fps_uses_real_window_length_when_present(self):
        wins = []
        for i in range(2):
            e = pf(10 + i, n=30)                                   # window_ms는 500이지만 실제 창은 250 ms
            e['data'].update({'t0_ns': i * 250_000_000, 't1_ns': (i + 1) * 250_000_000})
            wins.append(e)
        s = perf.frame_summary([belief(0, 'gameplay', 'p')] + wins)
        self.assertAlmostEqual(s['fps_avg'], 120.0)
        self.assertAlmostEqual(perf.frame_summary([belief(0, 'gameplay', 'p'), pf(1, n=30)])['fps_avg'], 60.0)

    def test_empty(self):
        s = perf.frame_summary([])
        self.assertEqual(s['windows'], 0)
        self.assertEqual(s['missing_count'], 0)
        for k in ('fps_avg', 'ft_p50_median', 'ft_p95_median', 'ft_p99_median', 'ft_max'):
            self.assertIsNone(s[k], k)

    def test_frames_before_any_belief_are_not_counted(self):
        self.assertEqual(perf.frame_summary([pf(1)])['windows'], 0)

    def test_bad_values_are_skipped(self):
        evs = [belief(0, 'gameplay', 'p'), E(1, 'perf_frame', {'n': 'x', 'ft_p50': None, 'window_ms': 0}),
               E(2, 'perf_frame', None)]
        s = perf.frame_summary(evs)
        self.assertEqual(s['windows'], 2)
        self.assertIsNone(s['fps_avg'])
        self.assertIsNone(s['ft_p50_median'])


class MemorySummaryTest(unittest.TestCase):
    def test_private_and_slope(self):
        s = perf.memory_summary([ps(0, private=100.0), ps(60, private=110.0), ps(120, private=105.0)])
        self.assertEqual((s['start_mb'], s['end_mb'], s['max_mb'], s['samples']), (100.0, 105.0, 110.0, 3))
        self.assertAlmostEqual(s['slope_mb_per_min'], 2.5)

    def test_rss_fallback(self):
        s = perf.memory_summary([ps(0, rss=100.0), ps(60, rss=110.0), E(61, 'perf_sys', {'private_mb': None})])
        self.assertEqual((s['start_mb'], s['end_mb']), (100.0, 110.0))
        self.assertAlmostEqual(s['slope_mb_per_min'], 10.0)

    def test_empty_and_single(self):
        s = perf.memory_summary([])
        self.assertEqual(s, {'samples': 0, 'start_mb': None, 'end_mb': None, 'max_mb': None,
                             'slope_mb_per_min': None})
        self.assertIsNone(perf.memory_summary([ps(0, private=1.0)])['slope_mb_per_min'])


class SegmentsTest(unittest.TestCase):
    def test_by_state(self):
        evs = run(('explore', 'gameplay', 4, 20.0), ('load', 'loading', 3, 99.0), ('combat', 'gameplay', 2, 30.0),
                  ('explore', 'gameplay', 2, 22.0))
        segs = perf.segments(evs)
        self.assertEqual(set(segs), {'explore', 'combat'})
        self.assertEqual(segs['explore']['windows'], 6)
        self.assertEqual(segs['explore']['ft_p95_median'], 20.0)
        self.assertEqual(segs['combat'], {'windows': 2, 'ft_p50_median': 16.0, 'ft_p95_median': 30.0,
                                          'ft_max': 30.0})

    def test_by_place(self):
        evs = [belief(0, 'gameplay', 'play'), pf(1), place(2, 'town'), pf(3, p95=20.0), pf(4, p95=40.0),
               place(5, 'cave'), pf(6, p95=50.0)]
        segs = perf.segments(evs, 'place')
        self.assertEqual(set(segs), {'unknown', 'town', 'cave'})
        self.assertEqual(segs['town']['windows'], 2)
        self.assertEqual(segs['town']['ft_p95_median'], 30.0)
        self.assertEqual(segs['cave']['ft_p95_median'], 50.0)

    def test_observation_without_place_is_unknown(self):
        evs = [belief(0, 'gameplay', 'play'), place(1, 'town'),
               E(2, 'observation', {'signals': {}}), pf(3)]
        self.assertEqual(set(perf.segments(evs, 'place')), {'unknown'})

    def test_bad_key_and_empty(self):
        self.assertEqual(perf.segments([]), {})
        with self.assertRaises(ValueError):
            perf.segments([], 'nope')


class LoadingTimesTest(unittest.TestCase):
    def test_durations(self):
        evs = [belief(0, 'gameplay', 'p'), belief(10, 'loading', 'l1'), belief(15, 'gameplay', 'p'),
               belief(20, 'loading', 'l2'), belief(21, 'loading', 'l3'), belief(23, 'menu', 'm'),
               belief(30, 'loading', 'l4')]
        self.assertEqual(perf.loading_times(evs), [5000.0, 3000.0])      # 끝나지 않은 l4는 뺀다
        self.assertEqual(perf.loading_times([]), [])


class BaselineTest(unittest.TestCase):
    def test_make_baseline(self):
        runs = [run(('explore', 'gameplay', 10, p)) for p in (20.0, 24.0, 22.0)]
        b = perf.make_baseline(runs)
        self.assertEqual((b['key'], b['runs']), ('state', 3))
        self.assertEqual(b['segments']['explore']['runs'], 3)
        self.assertEqual(b['segments']['explore']['ft_p95_median'], 22.0)
        self.assertEqual(sorted(b['segments']['explore']['ft_p95_values']), [20.0, 22.0, 24.0])
        self.assertIsNone(b['loading_ms_median'])
        json.dumps(b)

    def test_baseline_loading_median_and_empty(self):
        r1 = [belief(0, 'loading', 'l'), belief(4, 'gameplay', 'p')]
        r2 = [belief(0, 'loading', 'l'), belief(6, 'gameplay', 'p')]
        r3 = [belief(0, 'loading', 'l'), belief(8, 'gameplay', 'p')]
        self.assertEqual(perf.make_baseline([r1, r2, r3])['loading_ms_median'], 6000.0)
        empty = perf.make_baseline([])
        self.assertEqual((empty['runs'], empty['segments'], empty['loading_ms_median']), (0, {}, None))


def baseline_of(p95_by_state, runs=3):
    return {'key': 'state', 'runs': runs, 'loading_ms_median': None,
            'segments': {s: {'runs': runs, 'ft_p95_median': v, 'ft_p95_values': [v] * runs}
                         for s, v in p95_by_state.items()}}


class CompareTest(unittest.TestCase):
    def verdicts(self, events, baseline, **kw):
        return {r['segment']: r for r in perf.compare_to_baseline(events, baseline, **kw)}

    def test_four_verdicts(self):
        evs = run(('slow', 'gameplay', 10, 28.0), ('fine', 'gameplay', 10, 22.0), ('few', 'gameplay', 3, 40.0),
                  ('new', 'gameplay', 10, 30.0))
        base = baseline_of({'slow': 20.0, 'fine': 20.0, 'few': 20.0})
        v = self.verdicts(evs, base)
        self.assertEqual(v['slow']['verdict'], 'regressed')
        self.assertAlmostEqual(v['slow']['delta_ms'], 8.0)
        self.assertAlmostEqual(v['slow']['delta_rel'], 0.4)
        self.assertEqual(v['slow']['baseline_ft_p95'], 20.0)
        self.assertEqual(v['slow']['ft_p95'], 28.0)
        self.assertEqual(v['slow']['windows'], 10)
        self.assertEqual(v['fine']['verdict'], 'ok')
        self.assertEqual(v['few']['verdict'], 'undecided')
        self.assertEqual(v['new']['verdict'], 'no_baseline')
        self.assertIsNone(v['new']['baseline_ft_p95'])
        self.assertIsNone(v['new']['delta_ms'])

    def test_needs_both_relative_and_absolute(self):
        evs = run(('a', 'gameplay', 10, 8.0), ('b', 'gameplay', 10, 100.0))
        v = self.verdicts(evs, baseline_of({'a': 5.0, 'b': 95.0}))
        self.assertEqual(v['a']['verdict'], 'ok')                # +60 %지만 3 ms
        self.assertEqual(v['b']['verdict'], 'ok')                # +5 ms지만 5 %

    def test_too_few_baseline_runs_is_undecided(self):
        evs = run(('a', 'gameplay', 10, 40.0))
        self.assertEqual(self.verdicts(evs, baseline_of({'a': 20.0}, runs=2))['a']['verdict'], 'undecided')
        self.assertEqual(self.verdicts(evs, baseline_of({'a': 20.0}, runs=2), min_runs=2)['a']['verdict'],
                         'regressed')

    def test_thresholds_are_parameters(self):
        evs = run(('a', 'gameplay', 10, 22.0))
        base = baseline_of({'a': 20.0})
        self.assertEqual(self.verdicts(evs, base)['a']['verdict'], 'ok')
        self.assertEqual(self.verdicts(evs, base, rel=0.05, abs_ms=1.0)['a']['verdict'], 'regressed')

    def test_empty_inputs(self):
        self.assertEqual(perf.compare_to_baseline([], baseline_of({'a': 20.0})), [])
        evs = run(('a', 'gameplay', 10, 22.0))
        for empty in ({}, None, perf.make_baseline([])):
            self.assertEqual(self.verdicts(evs, empty)['a']['verdict'], 'no_baseline')

    def test_key_mismatch_is_no_baseline(self):
        evs = run(('a', 'gameplay', 10, 22.0))
        self.assertEqual(self.verdicts(evs, baseline_of({'a': 20.0}), key='place')['unknown']['verdict'],
                         'no_baseline')

    def test_baseline_roundtrip(self):
        runs = [run(('a', 'gameplay', 10, p)) for p in (20.0, 21.0, 22.0)]
        base = perf.make_baseline(runs)
        v = self.verdicts(run(('a', 'gameplay', 10, 30.0)), base)
        self.assertEqual(v['a']['verdict'], 'regressed')


class ReportTest(unittest.TestCase):
    def test_empty_report(self):
        r = perf.perf_report([])
        self.assertEqual(r['frames']['windows'], 0)
        self.assertEqual(r['segments_state'], {})
        self.assertEqual(r['segments_place'], {})
        self.assertEqual(r['loading'], {'count': 0, 'median_ms': None, 'max_ms': None, 'times_ms': []})
        self.assertIsNone(r['memory']['slope_mb_per_min'])
        json.dumps(r)

    def test_full_report_is_json(self):
        evs = run(('explore', 'gameplay', 4, 20.0)) + [
            ps(3, private=100.0), belief(10, 'loading', 'l'), belief(14, 'gameplay', 'e'),
            place(15, 'town'), pf(16), ps(63, private=110.0)]
        r = perf.perf_report(evs)
        json.dumps(r)
        self.assertEqual(r['frames']['windows'], 5)
        self.assertEqual(r['loading']['times_ms'], [4000.0])
        self.assertIn('town', r['segments_place'])
        self.assertAlmostEqual(r['memory']['slope_mb_per_min'], 10.0)


if __name__ == '__main__':
    unittest.main()
