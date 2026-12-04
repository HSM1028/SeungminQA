"""incidents.replay 시험. 살아 있는 실행을 흉내 낸 타임라인(사건 + 그 사이에 끼는 incident_candidate)을 만들고,
재생이 같은 후보를 다시 만드는지, 비교·세션 폴더 읽기·명령줄 종료 코드가 맞는지 본다."""
import contextlib
import io
import json
import os
import tempfile
import unittest

from agent.incidents import detectors as d
from agent.incidents import perf_detectors as pd
from agent.incidents import replay as rp
from agent.incidents.pipeline import IncidentPipeline
from agent.report.render import _detector_state

NS = 1_000_000_000


def E(t, kind, data=None):
    return {'t_ns': round(t * NS), 'src': 'test', 'kind': kind, 'session': 's', 'data': data or {}}


def obs(t, motion=None, dark=None):
    sig = {}
    if motion is not None:
        sig['motion'] = motion
    if dark is not None:
        sig['dark'] = dark
    return E(t, 'observation', {'frame_id': 1, 'state': 's', 'confidence': 1.0, 'signals': sig})


def pf(t, mx=20.0, p50=16.0):
    return E(t, 'perf_frame', {'n': 30, 'ft_p50': p50, 'ft_p95': p50 + 2, 'ft_p99': mx, 'ft_max': mx,
                               'cpu_busy_ms': None, 'gpu_busy_ms': None, 'window_ms': 500})


def raw_events():
    """freeze, black_screen, terrain_stuck, frame_hitch(+억제되는 반복), crash를 차례로 일으키는 사건들."""
    return [
        E(0, 'session_start', {'game': 'g', 'input': 'os', 'started_utc': 'x'}),
        E(1, 'belief_change', {'from': 'a', 'to': 'play', 'state_class': 'gameplay'}),
        obs(2, dark=0.99),
        obs(6, dark=0.99),                     # 4초 어두움: black_screen
        obs(7, dark=0.1),
        obs(8, motion=0.0),
        E(9, 'input_sent', {'key': 'w', 'down': True, 'dx': 0, 'dy': 0, 'tag': ''}),
        obs(14, motion=0.0),                   # 6초 정지: freeze
        E(15, 'recovery_start', {'class': 'stuck', 'cause': 'x'}),
        E(20, 'recovery_end', {'class': 'stuck', 'ok': False, 'ms': 5000}),   # terrain_stuck
        E(20.5, 'tick'),
        pf(21, mx=150.0),                      # frame_hitch
        pf(22, mx=20.0),
        pf(23, mx=150.0),                      # 5초 안의 반복: 억제
        E(30, 'session_end', {'reason': 'crash'}),                            # crash
    ]


def live_run(events, perf=True):
    """살아 있는 실행을 흉내 낸다: 사건 하나를 타임라인에 쓰고 파이프라인에 먹이고,
    파이프라인이 낸 incident_candidate는 그 사건 바로 뒤에 끼워 넣는다(버스의 섞임)."""
    timeline = []
    cur = {'t': 0}

    def emit(src, kind, data):
        timeline.append({'t_ns': cur['t'], 'src': src, 'kind': kind, 'session': 's', 'data': data})

    detectors = d.default_detectors() + (pd.default_perf_detectors() if perf else [])
    pipe = IncidentPipeline(emit, detectors=detectors)
    for e in events:
        timeline.append(e)
        cur['t'] = e['t_ns']
        pipe.feed(e)
    return timeline, pipe


def cand(kind='freeze', t0=1, t1=2, severity='S2', ident='inc-0001'):
    return {'id': ident, 'kind': kind, 'severity': severity, 't0_ns': t0, 't1_ns': t1,
            'during_probe': False, 'detail': {}}


class ReplayMatchesLiveRunTest(unittest.TestCase):
    def setUp(self):
        self.timeline, self.live = live_run(raw_events())
        self.recorded = rp.recorded_candidates(self.timeline)

    def test_live_run_triggers_expected_candidates(self):
        self.assertEqual([c['kind'] for c in self.recorded],
                         ['black_screen', 'freeze', 'terrain_stuck', 'frame_hitch', 'crash'])
        self.assertEqual(self.live.stats()['suppressed'], 1)      # 반복된 frame_hitch

    def test_replay_gives_same_candidates(self):
        result = rp.replay(self.timeline)
        self.assertEqual(result['candidates'], self.recorded)
        cmp = rp.compare(self.recorded, result['candidates'])
        self.assertTrue(cmp['same'])
        self.assertEqual(cmp['matched'], 5)
        self.assertEqual((cmp['missing'], cmp['extra']), ([], []))

    def test_replay_stats_match_live_stats(self):
        self.assertEqual(rp.replay(self.timeline)['stats'], self.live.stats())

    def test_replay_stats_carry_judged(self):
        dets = rp.replay(self.timeline)['stats']['detectors']
        live = self.live.stats()['detectors']
        self.assertEqual(dets['CrashDetector']['judged'], 1)
        self.assertGreater(dets['FreezeDetector']['judged'], 0)
        self.assertEqual({k: v['judged'] for k, v in dets.items()}, {k: v['judged'] for k, v in live.items()})

    def test_replay_ignores_recorded_candidates(self):
        fake = E(12, 'incident_candidate', cand(kind='softlock', t0=5 * NS, t1=6 * NS, ident='inc-9999'))
        with_fake = list(self.timeline)
        with_fake.insert(8, fake)
        result = rp.replay(with_fake)
        self.assertEqual(result['candidates'], self.recorded)
        self.assertNotIn('softlock', [c['kind'] for c in result['candidates']])
        cmp = rp.compare(rp.recorded_candidates(with_fake), result['candidates'])
        self.assertFalse(cmp['same'])
        self.assertEqual([c['kind'] for c in cmp['missing']], ['softlock'])

    def test_replay_does_not_mutate_events(self):
        before = json.dumps(self.timeline, sort_keys=True)
        rp.replay(self.timeline)
        self.assertEqual(json.dumps(self.timeline, sort_keys=True), before)

    def test_replay_accepts_iterator(self):
        self.assertEqual(rp.replay(iter(self.timeline))['candidates'], self.recorded)

    def test_replay_twice_is_independent(self):
        self.assertEqual(rp.replay(self.timeline)['candidates'], rp.replay(self.timeline)['candidates'])


class PerfSelectionTest(unittest.TestCase):
    def setUp(self):
        self.events = raw_events()

    def test_auto_detects_perf_from_perf_frame(self):
        kinds = [c['kind'] for c in rp.replay(self.events)['candidates']]
        self.assertIn('frame_hitch', kinds)
        self.assertIn('FrameHitchDetector', rp.replay(self.events)['stats']['detectors'])

    def test_auto_detects_perf_from_perf_sys(self):
        events = [e for e in self.events if e['kind'] != 'perf_frame'] + [E(31, 'perf_sys', {'private_mb': 100.0})]
        self.assertIn('MemoryGrowthDetector', rp.replay(events)['stats']['detectors'])

    def test_auto_off_without_perf_events(self):
        events = [e for e in self.events if e['kind'] != 'perf_frame']
        result = rp.replay(events)
        self.assertEqual(set(result['stats']['detectors']), {type(x).__name__ for x in d.default_detectors()})
        self.assertNotIn('frame_hitch', [c['kind'] for c in result['candidates']])

    def test_explicit_perf_false_overrides_events(self):
        result = rp.replay(self.events, perf=False)
        self.assertNotIn('frame_hitch', [c['kind'] for c in result['candidates']])
        self.assertNotIn('FrameHitchDetector', result['stats']['detectors'])

    def test_explicit_perf_true_without_events(self):
        events = [e for e in self.events if e['kind'] != 'perf_frame']
        self.assertIn('FrameHitchDetector', rp.replay(events, perf=True)['stats']['detectors'])

    def test_given_detectors_are_used_as_is(self):
        result = rp.replay(self.events, detectors=[d.CrashDetector()])
        self.assertEqual([c['kind'] for c in result['candidates']], ['crash'])
        self.assertEqual(list(result['stats']['detectors']), ['CrashDetector'])

    def test_tuned_detector_changes_candidates(self):
        timeline, _ = live_run(self.events)
        recorded = rp.recorded_candidates(timeline)
        loose = rp.replay(timeline, detectors=[d.FreezeDetector(seconds=100)] + [
            x for x in d.default_detectors() if not isinstance(x, d.FreezeDetector)] + pd.default_perf_detectors())
        cmp = rp.compare(recorded, loose['candidates'])
        self.assertFalse(cmp['same'])
        self.assertEqual([c['kind'] for c in cmp['missing']], ['freeze'])
        self.assertEqual(cmp['extra'], [])


class CompareTest(unittest.TestCase):
    def test_same_ignores_ids(self):
        a = [cand(ident='inc-0001'), cand(kind='crash', t0=5, t1=5, severity='S1', ident='inc-0002')]
        b = [cand(kind='crash', t0=5, t1=5, severity='S1', ident='inc-0007'), cand(ident='inc-0009')]
        cmp = rp.compare(a, b)
        self.assertTrue(cmp['same'])
        self.assertEqual(cmp['matched'], 2)
        self.assertEqual(cmp['by_kind'], {'freeze': {'recorded': 1, 'replayed': 1},
                                          'crash': {'recorded': 1, 'replayed': 1}})

    def test_missing_and_extra(self):
        rec = [cand(), cand(kind='crash', t0=5, t1=5, severity='S1')]
        rep = [cand(), cand(kind='softlock', t0=7, t1=8)]
        cmp = rp.compare(rec, rep)
        self.assertFalse(cmp['same'])
        self.assertEqual(cmp['matched'], 1)
        self.assertEqual([c['kind'] for c in cmp['missing']], ['crash'])
        self.assertEqual([c['kind'] for c in cmp['extra']], ['softlock'])
        self.assertEqual(cmp['by_kind'], {'freeze': {'recorded': 1, 'replayed': 1},
                                          'crash': {'recorded': 1, 'replayed': 0},
                                          'softlock': {'recorded': 0, 'replayed': 1}})

    def test_each_key_field_matters(self):
        base = cand()
        for change in ({'t0_ns': 99}, {'t1_ns': 99}, {'severity': 'S1'}, {'kind': 'crash'}):
            other = dict(base, **change)
            cmp = rp.compare([base], [other])
            self.assertFalse(cmp['same'], change)
            self.assertEqual((len(cmp['missing']), len(cmp['extra'])), (1, 1), change)

    def test_duplicate_keys_are_counted(self):
        cmp = rp.compare([cand(ident='a'), cand(ident='b')], [cand(ident='c')])
        self.assertFalse(cmp['same'])
        self.assertEqual((cmp['matched'], len(cmp['missing']), len(cmp['extra'])), (1, 1, 0))

    def test_empty_is_same(self):
        self.assertEqual(rp.compare([], []), {'same': True, 'matched': 0, 'missing': [], 'extra': [], 'by_kind': {}})

    def test_recorded_candidates_takes_only_incident_candidates(self):
        events = [E(1, 'tick'), E(2, 'incident_candidate', cand()), E(3, 'bundle_written', {'id': 'x'}),
                  E(4, 'incident_candidate', cand(kind='crash'))]
        self.assertEqual([c['kind'] for c in rp.recorded_candidates(events)], ['freeze', 'crash'])


class SessionDirTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = self._tmp.name
        self.timeline, _ = live_run(raw_events())

    def write_timeline(self, extra_tail=''):
        with open(os.path.join(self.dir, 'timeline.jsonl'), 'w', encoding='utf-8', newline='\n') as f:
            for e in self.timeline:
                f.write(json.dumps(e, ensure_ascii=False) + '\n')
            f.write(extra_tail)

    def write_summary(self, summary):
        with open(os.path.join(self.dir, 'summary.json'), 'w', encoding='utf-8', newline='\n') as f:
            json.dump(summary, f)

    def snapshot(self):
        out = {}
        for name in sorted(os.listdir(self.dir)):
            with open(os.path.join(self.dir, name), 'rb') as f:
                out[name] = f.read()
        return out

    def test_replay_session_with_perf_config_true(self):
        self.write_timeline()
        self.write_summary({'config': {'perf': True}})
        res = rp.replay_session(self.dir)
        self.assertTrue(res['perf'])
        self.assertTrue(res['compare']['same'])
        self.assertEqual(len(res['recorded']), 5)
        self.assertEqual(res['replayed'], res['recorded'])
        self.assertIn('detectors', res['stats'])

    def test_config_perf_false_turns_perf_detectors_off(self):
        self.write_timeline()
        self.write_summary({'config': {'perf': False}})
        res = rp.replay_session(self.dir)
        self.assertFalse(res['perf'])
        self.assertNotIn('FrameHitchDetector', res['stats']['detectors'])
        self.assertFalse(res['compare']['same'])
        self.assertEqual([c['kind'] for c in res['compare']['missing']], ['frame_hitch'])

    def test_without_summary_perf_is_auto(self):
        self.write_timeline()
        res = rp.replay_session(self.dir)
        self.assertTrue(res['perf'])
        self.assertTrue(res['compare']['same'])

    def test_broken_summary_or_config_without_perf_falls_back_to_auto(self):
        self.write_timeline()
        for body in ('{not json', json.dumps([1, 2]), json.dumps({'config': {}}), json.dumps({'config': {'perf': None}})):
            with open(os.path.join(self.dir, 'summary.json'), 'w', encoding='utf-8') as f:
                f.write(body)
            self.assertTrue(rp.replay_session(self.dir)['perf'], body)

    def test_truncated_tail_is_skipped(self):
        self.write_timeline(extra_tail='{"t_ns": 1, "kind": "obs')
        self.assertTrue(rp.replay_session(self.dir)['compare']['same'])

    def test_detectors_argument_is_passed_through(self):
        self.write_timeline()
        res = rp.replay_session(self.dir, detectors=[d.CrashDetector()])
        self.assertEqual([c['kind'] for c in res['replayed']], ['crash'])
        self.assertFalse(res['compare']['same'])

    def test_does_not_write_into_session_folder(self):
        self.write_timeline()
        self.write_summary({'config': {'perf': True}})
        before = self.snapshot()
        rp.replay_session(self.dir)
        main_out = io.StringIO()
        with contextlib.redirect_stdout(main_out):
            rp.main([self.dir])
            rp.main([self.dir, '--json'])
        self.assertEqual(self.snapshot(), before)


class MainTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = self._tmp.name
        timeline, _ = live_run(raw_events())
        with open(os.path.join(self.dir, 'timeline.jsonl'), 'w', encoding='utf-8', newline='\n') as f:
            for e in timeline:
                f.write(json.dumps(e, ensure_ascii=False) + '\n')

    def run_main(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = rp.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_exit_zero_and_korean_summary_when_same(self):
        code, out, _ = self.run_main(self.dir)
        self.assertEqual(code, 0)
        self.assertIn('같음: 예', out)
        self.assertIn('frame_hitch: 기록 1 / 재생 1', out)
        self.assertNotIn('빠짐', out)
        self.assertNotIn('더함', out)

    def test_summary_lists_each_detector_with_state(self):
        code, out, _ = self.run_main(self.dir)
        self.assertIn('탐지기별(받은 사건 / 판정 / 후보 / 억제 / 오류):', out)
        result = rp.replay_session(self.dir)
        for name, st in result['stats']['detectors'].items():
            state = _detector_state(st['events'], st['judged'])   # R0 가동 표와 같은 규칙
            self.assertIn(f"  {name}: {st['events']} / {st['judged']} / {st['candidates']} / "
                          f"{st['suppressed']} / {st['errors']} {state}", out)
        self.assertIn('  CrashDetector: 1 / 1 / 1 / 0 / 0 가동', out)

    def test_summary_state_words(self):
        # 입력 없음(받은 사건 0)과 판정 없음(받고도 판정 0)을 실제 문자열로 고정한다
        result = {'perf': False, 'recorded': [], 'replayed': [],
                  'compare': {'same': True, 'matched': 0, 'missing': [], 'extra': [], 'by_kind': {}},
                  'stats': {'detectors': {
                      'A': {'events': 0, 'judged': 0, 'candidates': 0, 'suppressed': 0, 'errors': 0},
                      'B': {'events': 3, 'judged': 0, 'candidates': 0, 'suppressed': 0, 'errors': 0},
                      'C': {'events': 3, 'judged': None, 'candidates': 0, 'suppressed': 0, 'errors': 0}}}}
        out = rp._format('x', result)
        self.assertIn('  A: 0 / 0 / 0 / 0 / 0 입력 없음', out)
        self.assertIn('  B: 3 / 0 / 0 / 0 / 0 판정 없음', out)
        self.assertIn('  C: 3 / None / 0 / 0 / 0 가동', out)

    def test_exit_two_and_missing_lines_when_different(self):
        with open(os.path.join(self.dir, 'summary.json'), 'w', encoding='utf-8') as f:
            json.dump({'config': {'perf': False}}, f)
        code, out, _ = self.run_main(self.dir)
        self.assertEqual(code, 2)
        self.assertIn('같음: 아니오', out)
        self.assertIn('빠짐(기록에만 있음): frame_hitch', out)
        self.assertIn('frame_hitch: 기록 1 / 재생 0', out)

    def test_extra_line_when_replay_has_more(self):
        # 기록에서 후보 사건을 지우면 재생의 후보가 모두 "더함"이 된다.
        path = os.path.join(self.dir, 'timeline.jsonl')
        with open(path, encoding='utf-8') as f:
            lines = [ln for ln in f if '"incident_candidate"' not in ln]
        with open(path, 'w', encoding='utf-8', newline='\n') as f:
            f.writelines(lines)
        code, out, _ = self.run_main(self.dir)
        self.assertEqual(code, 2)
        self.assertIn('더함(재생에만 있음): crash', out)

    def test_json_output(self):
        code, out, _ = self.run_main(self.dir, '--json')
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertEqual(set(data), {'recorded', 'replayed', 'compare', 'stats', 'perf'})
        self.assertTrue(data['compare']['same'])

    def test_missing_timeline_returns_one(self):
        with tempfile.TemporaryDirectory() as empty:
            code, out, err = self.run_main(empty)
        self.assertEqual(code, 1)
        self.assertEqual(out, '')
        self.assertIn('timeline.jsonl', err)


if __name__ == '__main__':
    unittest.main()
