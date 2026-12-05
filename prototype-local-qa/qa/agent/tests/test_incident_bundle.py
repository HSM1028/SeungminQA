"""incidents.pipeline과 incidents.bundle 시험. 합성 사건, 합성 프레임, 임시 폴더."""
import json
import tempfile
import threading
import unittest
from pathlib import Path

import numpy as np

from agent.contracts import EVENT_DATA, EVENT_KINDS, Frame
from agent.harness.recorder import FrameRecorder
from agent.incidents import detectors as d
from agent.incidents.bundle import write_bundle
from agent.incidents.pipeline import IncidentPipeline

NS = 1_000_000_000


def E(t, kind, data=None):
    return {'t_ns': round(t * NS), 'src': 'test', 'kind': kind, 'session': 's', 'data': data or {}}


def crash(t):
    return E(t, 'session_end', {'reason': 'crash'})


def violation(t, state='s', action='a'):
    return E(t, 'expectation_violation', {'state': state, 'action': action, 'expected': 'e', 'observed': 'o',
                                          'waited_ms': 100})


class Sink:
    def __init__(self):
        self.events = []

    def __call__(self, src, kind, data):
        self.events.append((src, kind, dict(data)))

    def of(self, kind):
        return [e for e in self.events if e[1] == kind]


# ---------------------------------------------------------------- 파이프라인

class PipelineTest(unittest.TestCase):
    def setUp(self):
        self.sink = Sink()

    def pipe(self, **kw):
        return IncidentPipeline(self.sink, **kw)

    def test_candidate_event_format(self):
        p = self.pipe()
        out = p.feed(E(10, 'belief_change', {'from': 'a', 'to': 'play', 'state_class': 'gameplay'}))
        self.assertEqual(out, [])
        out = p.feed(crash(12))
        self.assertEqual(len(out), 1)
        src, kind, data = self.sink.events[0]
        self.assertEqual(kind, 'incident_candidate')
        self.assertIn(kind, EVENT_KINDS)
        self.assertEqual(set(data), {k.strip() for k in EVENT_DATA['incident_candidate'].split(',')})
        self.assertEqual(data['id'], 'inc-0001')
        self.assertEqual((data['kind'], data['severity']), ('crash', 'S1'))
        self.assertEqual((data['t0_ns'], data['t1_ns']), (12 * NS, 12 * NS))
        self.assertIs(data['during_probe'], False)
        self.assertEqual(data['detail']['state'], 'play')
        self.assertEqual(out[0], data)
        json.dumps(data)  # 타임라인에 쓸 수 있어야 한다

    def test_ids_increase(self):
        p = self.pipe(dedupe_s=0.0)
        p.feed(crash(1))
        p.feed(crash(2))
        self.assertEqual([e[2]['id'] for e in self.sink.of('incident_candidate')], ['inc-0001', 'inc-0002'])

    def test_during_probe_marked_with_kind_and_place(self):
        p = self.pipe()
        p.feed(E(1, 'probe_start', {'id': 'p1', 'kind': 'jump_wall', 'place': 'gate', 'budget_ms': 5000}))
        p.feed(crash(3))
        data = self.sink.of('incident_candidate')[0][2]
        self.assertIs(data['during_probe'], True)
        self.assertEqual((data['detail']['probe_kind'], data['detail']['probe_place']), ('jump_wall', 'gate'))

    def test_candidate_interval_overlapping_closed_probe(self):
        p = self.pipe()
        p.feed(E(1, 'probe_start', {'id': 'p1', 'kind': 'k', 'place': 'x', 'budget_ms': 1}))
        p.feed(E(4, 'probe_end', {'id': 'p1', 'kind': 'k', 'ms': 3000, 'returned': True, 'reason': ''}))
        p.feed(E(5, 'recovery_start', {'class': 'stuck'}))  # 탐침이 끝난 뒤에 시작
        p.feed(E(8, 'recovery_end', {'class': 'stuck', 'ok': False, 'ms': 3000}))
        self.assertIs(self.sink.of('incident_candidate')[0][2]['during_probe'], False)

        sink2 = Sink()
        p2 = IncidentPipeline(sink2)
        p2.feed(E(1, 'probe_start', {'id': 'p1', 'kind': 'k', 'place': 'x', 'budget_ms': 1}))
        p2.feed(E(2, 'recovery_start', {'class': 'stuck'}))
        p2.feed(E(4, 'probe_end', {'id': 'p1', 'kind': 'k', 'ms': 3000, 'returned': False, 'reason': ''}))
        p2.feed(E(8, 'recovery_end', {'class': 'stuck', 'ok': False, 'ms': 6000}))  # 구간이 겹친다
        self.assertIs(sink2.of('incident_candidate')[0][2]['during_probe'], True)

    def test_during_slm_marked_for_all_closers(self):
        for closer in ('slm_response', 'slm_timeout', 'slm_rejected'):
            sink = Sink()
            p = IncidentPipeline(sink)
            p.feed(E(1, 'slm_request', {'id': 'r1', 'kind': 'classify', 'belief_version': 1}))
            p.feed(E(3, closer, {'id': 'r1', 'kind': 'classify'}))
            p.feed(crash(2))  # 구간 안
            p.feed(crash(70))  # 구간 밖(중복 제거 시간도 지남)
            data = [e[2] for e in sink.of('incident_candidate')]
            self.assertIs(data[0]['detail'].get('during_slm'), True, closer)
            self.assertNotIn('during_slm', data[1]['detail'], closer)

    def test_open_slm_request_overlaps_later_candidate(self):
        p = self.pipe()
        p.feed(E(1, 'slm_request', {'id': 'r1', 'kind': 'k', 'belief_version': 1}))
        p.feed(crash(2))
        self.assertIs(self.sink.of('incident_candidate')[0][2]['detail']['during_slm'], True)

    def test_dedupe_within_window_counts_repeats(self):
        p = self.pipe(dedupe_s=60.0)
        self.assertEqual(len(p.feed(crash(1))), 1)
        self.assertEqual(p.feed(crash(30)), [])
        self.assertEqual(p.feed(crash(50)), [])
        self.assertEqual(len(p.feed(crash(62))), 1)
        self.assertEqual(len(self.sink.of('incident_candidate')), 2)
        st = p.stats()
        self.assertEqual((st['candidates'], st['suppressed']), (2, 2))
        self.assertEqual(list(st['repeats'].values()), [2])

    def test_signature_uses_state_action_place(self):
        p = self.pipe()
        for i, st in enumerate(('s1', 's2')):
            for t in (i * 10 + 1, i * 10 + 2, i * 10 + 3):
                p.feed(violation(t, state=st))
        kinds = [e[2]['detail']['state'] for e in self.sink.of('incident_candidate')]
        self.assertEqual(kinds, ['s1', 's2'])  # 상태가 다르면 서로 다른 서명

    def test_same_kind_different_probe_place_not_deduped(self):
        p = self.pipe()
        p.feed(E(1, 'probe_start', {'id': 'a', 'kind': 'k', 'place': 'p1', 'budget_ms': 1}))
        p.feed(crash(2))
        p.feed(E(3, 'probe_end', {'id': 'a', 'kind': 'k', 'ms': 1, 'returned': True, 'reason': ''}))
        p.feed(E(4, 'probe_start', {'id': 'b', 'kind': 'k', 'place': 'p2', 'budget_ms': 1}))
        p.feed(crash(5))
        self.assertEqual(len(self.sink.of('incident_candidate')), 2)

    def test_no_feedback_from_own_events(self):
        seen = []

        class Spy(d.Detector):
            def feed(self, event):
                seen.append(event['kind'])
                return []
        p = IncidentPipeline(self.sink, detectors=[Spy()])
        p.feed(E(1, 'incident_candidate', {'id': 'x'}))
        p.feed(E(2, 'bundle_written', {'id': 'x', 'path': 'p'}))
        p.feed(E(3, 'tick_stats'))
        self.assertEqual(seen, ['tick_stats'])
        self.assertEqual(self.sink.events, [])

    def test_detector_exception_does_not_break_others(self):
        class Bad(d.Detector):
            def feed(self, event):
                raise RuntimeError('x')
        p = IncidentPipeline(self.sink, detectors=[Bad(), d.CrashDetector()])
        self.assertEqual(len(p.feed(crash(1))), 1)
        self.assertEqual(p.stats()['errors'], 1)

    def test_custom_detectors_and_stats(self):
        p = IncidentPipeline(self.sink, detectors=[d.CrashDetector()])
        p.feed(E(1, 'belief_change', {'from': 'a', 'to': 'b', 'state_class': 'forbidden'}))
        self.assertEqual(self.sink.events, [])
        self.assertEqual(p.stats()['events'], 1)

    def test_run_loop_consumes_subscription(self):
        stop = threading.Event()
        events = [crash(1), E(2, 'tick_stats')]

        class Sub:
            def get(self, timeout=None):
                if events:
                    return events.pop(0)
                stop.set()
                return None
        p = self.pipe()
        p.run(Sub(), stop)
        self.assertEqual(len(self.sink.of('incident_candidate')), 1)
        self.assertEqual(p.stats()['events'], 2)

    def test_end_to_end_with_default_detectors(self):
        p = self.pipe()
        p.feed(E(0, 'belief_change', {'from': 'a', 'to': 'play', 'state_class': 'gameplay'}))
        for t in (1, 2, 3):
            p.feed(violation(t))
        cands = self.sink.of('incident_candidate')
        self.assertEqual([c[2]['kind'] for c in cands], ['softlock'])
        self.assertEqual(cands[0][2]['detail']['state'], 's')  # 탐지기가 준 상태를 덮어쓰지 않는다


# ---------------------------------------------------------------- 묶음

def make_frames(root, times_s):
    """합성 프레임을 기록기로 저장하고 frames 폴더를 준다."""
    class Src:
        frame = None

        def latest(self):
            return self.frame
    src = Src()
    clock = {'now': 0}
    rec = FrameRecorder(src, root, clock=lambda: clock['now'], hz=10)
    img = np.zeros((16, 16, 3), dtype=np.uint8)
    for i, t in enumerate(times_s):
        clock['now'] = round(t * NS)
        src.frame = Frame(i + 1, round(t * NS), img)
        rec.step()
    return rec.frames_dir


class BundleTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.out = self.root / 'bundles'
        self.sink = Sink()
        self.cand = {'id': 'inc-0001', 'kind': 'freeze', 'severity': 'S2', 't0_ns': 100 * NS,
                     't1_ns': 106 * NS, 'during_probe': True,
                     'detail': {'probe_kind': 'jump', 'probe_place': 'gate', 'state': 'play'}}
        self.events = [
            E(80, 'tick_stats', {'dt_ms': 1}),                       # 창 밖(85 앞)
            E(85, 'intent', {'kind': 'hold', 'key': 'w', 'ms': 2000, 'dx': 0, 'dy': 0, 'x': None, 'y': None,
                             'tag': ''}),
            E(85.1, 'input_sent', {'key': 'w', 'down': True, 'dx': 0, 'dy': 0, 'tag': ''}),
            E(95, 'probe_start', {'id': 'p1', 'kind': 'jump', 'place': 'gate', 'budget_ms': 5000}),
            E(98, 'input_sent', {'key': 'space', 'down': True, 'dx': 0, 'dy': 0, 'tag': ''}),
            E(98.05, 'input_sent', {'key': 'space', 'down': False, 'dx': 0, 'dy': 0, 'tag': ''}),
            E(105, 'input_released', {'keys': ['w'], 'reason': 'release_all'}),
            E(111, 'tick_stats', {'dt_ms': 2}),                      # 창 끝 경계(111 = 106 + 5)
            E(111.1, 'intent', {'kind': 'tap', 'key': 'e', 'ms': 50}),  # 창 밖
        ]
        self.frames_dir = make_frames(self.root / 'rec',
                                      [83.0, 85.0, 90.0, 100.0, 111.0, 112.0])

    def bundle(self, **kw):
        return write_bundle(self.cand, self.events, self.frames_dir, self.out, emit=self.sink, **kw)

    def test_files_and_names(self):
        path = self.bundle()
        self.assertEqual(path, self.out / 'inc-0001_freeze')
        self.assertEqual(sorted(p.name for p in path.iterdir()),
                         ['events.jsonl', 'frames', 'incident.json', 'inputs.jsonl', 'repro.md'])

    def test_incident_json_has_candidate_and_window(self):
        path = self.bundle()
        j = json.loads((path / 'incident.json').read_text(encoding='utf-8'))
        for k, v in self.cand.items():
            self.assertEqual(j[k], v)
        self.assertEqual(j['window_t0_ns'], 85 * NS)
        self.assertEqual(j['window_t1_ns'], 111 * NS)

    def test_event_window_boundaries_inclusive(self):
        path = self.bundle()
        rows = [json.loads(l) for l in (path / 'events.jsonl').read_text(encoding='utf-8').splitlines()]
        ts = [r['t_ns'] for r in rows]
        self.assertEqual(ts, sorted(ts))
        self.assertEqual(ts[0], 85 * NS)
        self.assertEqual(ts[-1], 111 * NS)
        self.assertEqual(len(rows), 7)

    def test_inputs_only_input_kinds(self):
        path = self.bundle()
        rows = [json.loads(l) for l in (path / 'inputs.jsonl').read_text(encoding='utf-8').splitlines()]
        self.assertEqual([r['kind'] for r in rows],
                         ['intent', 'input_sent', 'input_sent', 'input_sent', 'input_released'])

    def test_frames_in_window_copied(self):
        path = self.bundle()
        names = sorted(p.name for p in (path / 'frames').iterdir())
        self.assertEqual([int(n[:19]) for n in names], [85 * NS, 90 * NS, 100 * NS, 111 * NS])
        self.assertTrue(all(p.stat().st_size > 0 for p in (path / 'frames').iterdir()))

    def test_frame_marks_copy_last_frame_before_each_mark(self):
        # 사망 반복처럼 창 밖 시각(사망마다 직전 관측)의 프레임도 묶음에 넣는다
        self.cand['detail']['frame_marks_ns'] = [50 * NS, 84 * NS, 100 * NS, True, 'x']
        path = self.bundle()
        names = sorted(p.name for p in (path / 'frames').iterdir())
        self.assertEqual([int(n[:19]) for n in names], [83 * NS, 85 * NS, 90 * NS, 100 * NS, 111 * NS])
        j = json.loads((path / 'incident.json').read_text(encoding='utf-8'))
        frames = {int(n[:19]): n for n in names}
        self.assertEqual(j['frame_marks'], [{'t_ns': 50 * NS, 'frame': None},              # 48~50초에 프레임 없음
                                            {'t_ns': 84 * NS, 'frame': f'frames/{frames[83 * NS]}'},
                                            {'t_ns': 100 * NS, 'frame': f'frames/{frames[100 * NS]}'}])

    def test_no_frame_marks_key_without_marks(self):
        j = json.loads((self.bundle() / 'incident.json').read_text(encoding='utf-8'))
        self.assertNotIn('frame_marks', j)

    def test_custom_window(self):
        path = self.bundle(before_s=1.0, after_s=0.0)
        names = [p.name for p in (path / 'frames').iterdir()]
        self.assertEqual([int(n[:19]) for n in names], [100 * NS])  # 99~106초에는 100초 프레임만 있다
        j = json.loads((path / 'incident.json').read_text(encoding='utf-8'))
        self.assertEqual((j['window_t0_ns'], j['window_t1_ns']), (99 * NS, 106 * NS))

    def test_no_frames_gives_empty_dir(self):
        path = write_bundle(self.cand, self.events, self.root / 'missing', self.out)
        self.assertTrue((path / 'frames').is_dir())
        self.assertEqual(list((path / 'frames').iterdir()), [])

    def test_name_collision_gets_suffix_and_keeps_old(self):
        first = self.bundle()
        (first / 'marker.txt').write_text('old')
        second = self.bundle()
        third = self.bundle()
        self.assertEqual(second.name, 'inc-0001_freeze_2')
        self.assertEqual(third.name, 'inc-0001_freeze_3')
        self.assertEqual((first / 'marker.txt').read_text(), 'old')
        self.assertTrue((second / 'repro.md').is_file())

    def test_bundle_written_event(self):
        path = self.bundle()
        ev = self.sink.of('bundle_written')
        self.assertEqual(len(ev), 1)
        self.assertEqual(ev[0][2], {'id': 'inc-0001', 'path': str(path)})
        self.assertEqual(set(ev[0][2]), {k.strip() for k in EVENT_DATA['bundle_written'].split(',')})

    def test_repro_md_summarizes_inputs(self):
        path = self.bundle()
        md = (path / 'repro.md').read_text(encoding='utf-8')
        for needle in ('freeze', 'inc-0001', '탐침 중이었는가: 예', 'space', '입력 순서', '| w |', '의도 hold'):
            self.assertIn(needle, md)
        # 상대 시각: 창 시작 기준 13.00초(98), 후보 t0 기준 -2.00초
        self.assertIn('| 13.00 | -2.00 | 누름 | space |', md)
        self.assertIn('| 13.05 | -1.95 | 뗌 | space |', md)

    def test_repro_md_without_inputs_or_probe(self):
        cand = dict(self.cand, during_probe=False)
        path = write_bundle(cand, [E(100, 'tick_stats')], self.frames_dir, self.out)
        md = (path / 'repro.md').read_text(encoding='utf-8')
        self.assertIn('탐침 중이었는가: 아니오', md)
        self.assertIn('입력 기록이 없다', md)

    def test_candidate_without_id_still_written(self):
        cand = {k: v for k, v in self.cand.items() if k != 'id'}
        path = write_bundle(cand, self.events, self.frames_dir, self.out)
        self.assertEqual(path.name, 'inc-0000_freeze')


if __name__ == '__main__':
    unittest.main()
