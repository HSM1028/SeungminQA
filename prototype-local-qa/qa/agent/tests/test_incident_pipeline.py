"""incidents.pipeline 시험: 탐지기별 집계(stats()['detectors'])와 기존 stats 키 유지, 탐지기 종류 표."""
import threading
import unittest

from agent.incidents import detectors as d
from agent.incidents import perf_detectors as pd
from agent.incidents.pipeline import IncidentPipeline

NS = 1_000_000_000
OLD_KEYS = {'events', 'candidates', 'suppressed', 'errors', 'repeats'}


def E(t, kind, data=None):
    return {'t_ns': round(t * NS), 'src': 'test', 'kind': kind, 'session': 's', 'data': data or {}}


def make(detectors, **kw):
    out = []
    return IncidentPipeline(lambda src, kind, data: out.append((src, kind, data)), detectors=detectors, **kw), out


class FakeDetector(d.Detector):
    """kind가 'ping'인 사건마다 후보 하나를 낸다(시각은 사건 시각)."""
    INPUT_KINDS = ('ping',)
    CANDIDATE_KINDS = ('fake',)

    def feed(self, event):
        if event.get('kind') != 'ping':
            return []
        t = event['t_ns']
        return [{'kind': 'fake', 'severity': 'S3', 't0_ns': t, 't1_ns': t, 'detail': {}}]


class RaisingDetector(d.Detector):
    INPUT_KINDS = ('boom',)
    CANDIDATE_KINDS = ('never',)

    def feed(self, event):
        if event.get('kind') == 'boom':
            raise RuntimeError('boom')
        return []


class AllEventsDetector(d.Detector):
    """INPUT_KINDS가 비어 있다: 모든 사건을 센다."""

    def feed(self, event):
        return []


class DetectorStatsTest(unittest.TestCase):
    def test_existing_stats_keys_are_unchanged(self):
        pipe, _ = make([FakeDetector()])
        pipe.feed(E(1, 'ping'))
        pipe.feed(E(2, 'ping'))   # 60초 안의 반복: 억제
        s = pipe.stats()
        self.assertEqual(set(s), OLD_KEYS | {'detectors'})
        self.assertEqual((s['events'], s['candidates'], s['suppressed'], s['errors']), (2, 1, 1, 0))
        self.assertEqual(s['repeats'], {'fake': 1})

    def test_events_count_only_input_kinds(self):
        dets = d.default_detectors()
        pipe, _ = make(dets)
        for e in [E(1, 'observation'), E(2, 'belief_change', {'state_class': 'gameplay'}),
                  E(3, 'input_sent'), E(4, 'session_end', {'reason': 'ok'}), E(5, 'tick')]:
            pipe.feed(e)
        got = {name: st['events'] for name, st in pipe.stats()['detectors'].items()}
        self.assertEqual(got, {
            'TerrainStuckDetector': 0, 'SoftlockDetector': 0, 'FreezeDetector': 3,
            'BlackScreenDetector': 2, 'CrashDetector': 1, 'ForbiddenDetector': 1,
            'ObjectiveBlockedDetector': 0, 'DeathLoopDetector': 2, 'PositionStuckDetector': 3})

    def test_empty_input_kinds_counts_all_events(self):
        pipe, _ = make([AllEventsDetector()])
        for k in ('a', 'b', 'c'):
            pipe.feed(E(1, k))
        self.assertEqual(pipe.stats()['detectors']['AllEventsDetector']['events'], 3)

    def test_self_kinds_are_not_counted(self):
        pipe, _ = make([AllEventsDetector()])
        pipe.feed(E(1, 'incident_candidate'))
        pipe.feed(E(2, 'bundle_written'))
        pipe.feed(E(3, 'x'))
        s = pipe.stats()
        self.assertEqual(s['events'], 1)
        self.assertEqual(s['detectors']['AllEventsDetector']['events'], 1)

    def test_candidates_and_suppressed_by_dedupe(self):
        fake, other = FakeDetector(), d.CrashDetector()
        pipe, out = make([fake, other])
        pipe.feed(E(1, 'ping'))
        pipe.feed(E(10, 'ping'))       # 60초 안: 억제
        pipe.feed(E(100, 'ping'))      # 60초 밖: 다시 낸다
        pipe.feed(E(101, 'session_end', {'reason': 'crash'}))
        st = pipe.stats()['detectors']
        self.assertEqual(st['FakeDetector'], {'events': 3, 'judged': 0, 'candidates': 2, 'suppressed': 1, 'errors': 0})
        self.assertEqual(st['CrashDetector'], {'events': 1, 'judged': 1, 'candidates': 1, 'suppressed': 0, 'errors': 0})
        self.assertEqual(len(out), 3)
        self.assertEqual(pipe.stats()['candidates'], 3)

    def test_suppressed_by_max_per_kind(self):
        pipe, out = make([FakeDetector()], max_per_kind=2, dedupe_s=0)
        for i in range(5):
            pipe.feed(E(i, 'ping'))
        st = pipe.stats()
        self.assertEqual(st['detectors']['FakeDetector'],
                         {'events': 5, 'judged': 0, 'candidates': 2, 'suppressed': 3, 'errors': 0})
        self.assertEqual((st['candidates'], st['suppressed']), (2, 3))

    def test_detector_own_suppressed_is_added(self):
        pipe, out = make([d.BlackScreenDetector()])
        pipe.feed(E(0, 'belief_change', {'to': 'free_roam', 'state_class': 'gameplay'}))
        for t in range(1, 6):
            pipe.feed(E(t, 'observation', {'state': 'free_roam', 'signals': {'dark': 0.975, 'route_visible': True}}))
        st = pipe.stats()['detectors']['BlackScreenDetector']
        self.assertEqual((st['candidates'], st['suppressed']), (0, 1))
        self.assertEqual(out, [])

    def test_errors_from_raising_detector(self):
        pipe, out = make([RaisingDetector(), FakeDetector()])
        pipe.feed(E(1, 'boom'))
        pipe.feed(E(2, 'boom'))
        pipe.feed(E(3, 'ping'))
        s = pipe.stats()
        self.assertEqual(s['detectors']['RaisingDetector'],
                         {'events': 2, 'judged': 0, 'candidates': 0, 'suppressed': 0, 'errors': 2})
        self.assertEqual(s['detectors']['FakeDetector']['candidates'], 1)   # 한 탐지기의 예외가 다른 탐지기를 막지 않는다
        self.assertEqual(s['errors'], 2)
        self.assertEqual(len(out), 1)

    def test_duplicate_class_names_get_suffix(self):
        pipe, _ = make([FakeDetector(), FakeDetector(), FakeDetector()], dedupe_s=0)
        pipe.feed(E(1, 'ping'))
        det = pipe.stats()['detectors']
        self.assertEqual(list(det), ['FakeDetector', 'FakeDetector#2', 'FakeDetector#3'])
        self.assertTrue(all(v['events'] == 1 and v['candidates'] == 1 for v in det.values()))

    def test_stats_is_a_snapshot(self):
        pipe, _ = make([FakeDetector()])
        s = pipe.stats()
        pipe.feed(E(1, 'ping'))
        self.assertEqual(s['detectors']['FakeDetector']['events'], 0)

    def test_concurrent_feeds_keep_counts(self):
        pipe, _ = make([AllEventsDetector(), FakeDetector()], dedupe_s=0, max_per_kind=10 ** 6)

        def work(base):
            for i in range(200):
                pipe.feed(E(base + i, 'ping'))

        threads = [threading.Thread(target=work, args=(k * 1000,)) for k in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        s = pipe.stats()
        self.assertEqual(s['events'], 800)
        self.assertEqual(s['detectors']['AllEventsDetector']['events'], 800)
        self.assertEqual(s['detectors']['FakeDetector'],
                         {'events': 800, 'judged': 0, 'candidates': 800, 'suppressed': 0, 'errors': 0})

    def test_judged_is_reported_per_detector(self):
        fake, crash = FakeDetector(), d.CrashDetector()
        pipe, _ = make([fake, crash])
        pipe.feed(E(1, 'ping'))
        pipe.feed(E(2, 'session_end', {'reason': 'ok'}))   # 후보는 없어도 평가했으면 센다
        st = pipe.stats()['detectors']
        self.assertEqual(st['FakeDetector']['judged'], 0)
        self.assertEqual(st['CrashDetector']['judged'], 1)
        self.assertEqual(st['CrashDetector']['candidates'], 0)

    def test_judged_is_none_for_detector_without_the_attribute(self):
        class Bare:   # 시험용 외부 탐지기: judged 속성이 없다
            INPUT_KINDS = ('ping',)

            def feed(self, event):
                return []

        pipe, _ = make([Bare()])
        pipe.feed(E(1, 'ping'))
        st = pipe.stats()['detectors']['Bare']
        self.assertIsNone(st['judged'])
        self.assertEqual(st['events'], 1)

    def test_judged_survives_a_raising_detector(self):
        class Raises(d.Detector):
            INPUT_KINDS = ('boom',)

            def feed(self, event):
                self.judged += 1
                raise RuntimeError('boom')

        pipe, _ = make([Raises()])
        pipe.feed(E(1, 'boom'))
        st = pipe.stats()['detectors']['Raises']
        self.assertEqual((st['judged'], st['errors']), (1, 1))


class DetectorKindsTableTest(unittest.TestCase):
    def test_every_default_detector_declares_kinds(self):
        for det in d.default_detectors() + pd.default_perf_detectors():
            name = type(det).__name__
            for attr in ('INPUT_KINDS', 'CANDIDATE_KINDS'):
                kinds = getattr(det, attr)
                self.assertIsInstance(kinds, tuple, f'{name}.{attr}')
                self.assertTrue(kinds, f'{name}.{attr} is empty')
                self.assertTrue(all(isinstance(k, str) for k in kinds), f'{name}.{attr}')

    def test_base_detector_has_empty_tuples(self):
        self.assertEqual((d.Detector.INPUT_KINDS, d.Detector.CANDIDATE_KINDS), ((), ()))

    def test_table_matches_design(self):
        table = {
            'CrashDetector': (('session_end',), ('crash',)),
            'TerrainStuckDetector': (('recovery_start', 'recovery_end'), ('terrain_stuck',)),
            'FreezeDetector': (('belief_change', 'input_sent', 'input_released', 'observation',
                               'perf_frame', 'perf_missing'), ('freeze',)),
            'BlackScreenDetector': (('belief_change', 'observation'), ('black_screen',)),
            'SoftlockDetector': (('transition', 'expectation_violation'), ('softlock',)),
            'ForbiddenDetector': (('belief_change',), ('forbidden_state',)),
            'ObjectiveBlockedDetector': (('objective_start', 'objective_blocked'), ('objective_blocked',)),
            'DeathLoopDetector': (('belief_change', 'objective_start', 'objective_done', 'observation'), ('death_loop',)),
            'PositionStuckDetector': (('belief_change', 'objective_start', 'objective_done', 'observation',
                                       'input_sent', 'input_released', 'recovery_start'), ('position_stuck',)),
            'FrameHitchDetector': (('session_start', 'belief_change', 'perf_frame'), ('frame_hitch',)),
            'StutterDetector': (('session_start', 'belief_change', 'perf_frame'), ('stutter',)),
            'MemoryGrowthDetector': (('belief_change', 'perf_sys'), ('memory_growth',)),
            'HandleGrowthDetector': (('belief_change', 'perf_sys'), ('handle_growth',)),
            'LongLoadingDetector': (('belief_change',), ('long_loading',)),
        }
        got = {type(x).__name__: (x.INPUT_KINDS, x.CANDIDATE_KINDS)
               for x in d.default_detectors() + pd.default_perf_detectors()}
        self.assertEqual(got, table)


if __name__ == '__main__':
    unittest.main()
