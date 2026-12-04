"""report.render 시험. 합성 세션 폴더(지도 있음 / 지도 없음 / 3줄 오류 / summary 없음)를 임시 폴더에 만든다."""
import ast
import html
import io
import json
import os
import re
import shutil
import tempfile
import time
import unittest
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from agent.report import __main__ as report_main
from agent.report import render
from agent.report.doc import fmt

NS = 1_000_000_000
BASE = 100 * NS          # 세션 원점(perf_ns)
UTC0 = '2026-12-02T04:00:00+00:00'


def T(sec):
    return BASE + round(sec * NS)


def E(sec, kind, data=None, src='test'):
    return {'t_ns': T(sec), 'src': src, 'kind': kind, 'session': 's-map', 'data': data or {}}


def write_jsonl(path, rows):
    Path(path).write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


def frame_name(sec, fid):
    return f'{T(sec):019d}_{fid}.jpg'


# ---------------------------------------------------------------- 합성 세션

def freeze_candidate():
    return {'id': 'inc-0001', 'kind': 'freeze', 'severity': 'S2', 't0_ns': T(28), 't1_ns': T(30),
            'during_probe': False,
            'detail': {'motion': 0.0, 'still_s': 2.0, 'inputs': 3, 'state': 'gameplay', 'during_slm': True}}


def hitch_candidate():
    return {'id': 'inc-0002', 'kind': 'frame_hitch', 'severity': 'S2', 't0_ns': T(50), 't1_ns': T(50.5),
            'during_probe': True,
            'detail': {'ft_max': 300.0, 'baseline_p50': 16.6, 'limit_ms': 100, 'state': 'gameplay',
                       'probe_kind': 'wall', 'probe_place': 'abc123'}}


MAPPED_SUMMARY = {
    'session': 's-map', 'game': 'arena', 'label': 'exp',
    'config': {'driver': 'bt', 'slm': True, 'world_model': True, 'probe': True, 'dry_input': False,
               'backend': 'wgc', 'input': 'virtual', 'task': True, 'perf': True},
    'input_mode': 'virtual',
    'input_stats': {'sent': 11, 'nacks': 1, 'latency_p95_ms': 33.0152, 'lost': False},
    'end_reason': 'done', 'notes': ['input ok'],
    'agent': {'ticks': 600, 'tree_errors': 0, 'monitor_errors': 0, 'last_error': None, 'last_monitor_error': None,
              'intents_sent': 40, 'intents_refused': 0, 'goal': None, 'goal_done': {'type': 'x', 'ok': True},
              'map': {'nodes': 12, 'trusted': 5, 'edges': 20, 'visits': 33}, 'perception': {'errors': 0}},
    'capture': {'frames': 1800, 'grabbed': 1790, 'unchanged': 10, 'errors': 0, 'fps': 29.9904},
    'recorder': {'saved': 500, 'errors': 0},
    'metrics': {
        'span': {'events': 100, 'seconds': 60.0},
        'm1': {'segments': 2, 'longest_s': 41.2345, 'median_s': 20.5, 'total_s': 58.0, 'terminations': 1,
               'mtbi_s': None},
        'm2': {'stall_ratio': 0.125},
        'recovery': {'by_class': {'stuck': {'n': 3, 'ok': 2, 'rate': 0.6667, 'wilson': [0.2, 0.9],
                                            'ms_p50': 1234.5678}},
                     'total': {'n': 3, 'ok': 2, 'rate': 0.6667, 'wilson': [0.2, 0.9], 'ms_p50': 1234.5678},
                     'unclosed': 1},
        'objective': {'n': 1, 'ok': 1, 'rate': 1.0, 'wilson': [0.2, 1.0], 'started': 2, 'done': 1,
                      'ms_p50': 5000.0},
        'control': {'ticks': 600, 'tick_ms_p99': 1.2345, 'dt_over_150_ratio': 0.0123, 'dt_over_500_count': 2,
                    'dt_max_ms': 210.5, 'frame_age_ms_p99': 99.99},
        'slm': {'requests': 1, 'per_min': 1.0, 'rejected': 0, 'rejected_rate': 0.0, 'timeouts': 0,
                'responses': 1, 'ms_p50': 800.0, 'ms_p95': 800.0},
        'safety': {'forbidden_entries': 0, 'stops': 0, 'stop_release_max_ms': None, 'stop_unreleased': 0,
                   'keys_down_after_stop': 0},
        'probe': {'probes': 2, 'per_hour': 120.0, 'probe_s': 6.0, 'time_ratio': 0.1, 'combos': 4, 'unfinished': 0,
                  'returns': {'n': 2, 'ok': 1, 'rate': 0.5, 'wilson': [0.1, 0.9]}},
    },
    'perf': {
        'frames': {'fps_avg': 61.2345, 'ft_p50_median': 16.6, 'ft_p95_median': 17.1234, 'ft_p99_median': 18.0,
                   'ft_max': 417.5057, 'windows': 12, 'missing_count': 1},
        'memory': {'samples': 3, 'start_mb': 600.5, 'end_mb': 650.25, 'max_mb': 651.0, 'slope_mb_per_min': 1.3304},
        'segments_state': {'gameplay': {'windows': 12, 'ft_p50_median': 16.6, 'ft_p95_median': 17.1, 'ft_max': 417.5},
                           'loading': {'windows': 3, 'ft_p50_median': 20.0, 'ft_p95_median': 25.0, 'ft_max': 40.0}},
        'segments_place': {f'p{i:02d}': {'windows': 25 - i, 'ft_p50_median': 16.6, 'ft_p95_median': 17.0,
                                         'ft_max': 30.0} for i in range(25)},
        'loading': {'count': 0, 'median_ms': None, 'max_ms': None},
    },
}


def mapped_events():
    ev = [
        E(0, 'session_start', {'game': 'arena', 'input': 'virtual', 'started_utc': UTC0}),
        {**E(0.001, 'clock_pair', {'perf_ns': BASE, 'utc': UTC0}), 'src': 'session'},
        E(1, 'belief_change', {'from': 'unknown', 'to': 'gameplay', 'state_class': 'gameplay'}),
        E(1.5, 'observation', {'frame_id': 1, 'state': 'gameplay', 'signals': {'motion': 0.5, 'place': 'abc123'}}),
        E(2, 'pose_est', {'x': 1.5, 'z': 2.5, 'yaw': 30.0, 'node': 7}),
        E(3, 'subtree_enter', {'name': 'explore'}),
        E(4, 'objective_start', {'id': 'terminal', 'type': 'activate', 'text': 'Find the terminal'}),
        E(5, 'probe_start', {'id': 'p1', 'kind': 'wall', 'place': 'abc123', 'budget_ms': 3000}),
        E(6, 'subtree_enter', {'name': 'recover'}),
        E(7, 'subtree_exit', {'name': 'recover', 'status': 'success'}),
        E(8, 'probe_end', {'id': 'p1', 'kind': 'wall', 'ms': 3000, 'returned': True, 'reason': 'done'}),
        E(10, 'intent', {'kind': 'move', 'key': None, 'ms': 0, 'dx': 100, 'dy': 0}),
        E(10.1, 'input_sent', {'key': None, 'down': None, 'dx': 100, 'dy': 0}),
        E(12, 'slm_request', {'id': 's1', 'kind': 'ask', 'belief_version': 1}),
        E(13, 'slm_response', {'id': 's1', 'kind': 'ask', 'ms': 800, 'ok': True}),
        E(20, 'objective_done', {'id': 'terminal', 'ok': True, 'ms': 16000}),
        E(25, 'objective_start', {'id': 'exit', 'type': 'goto', 'text': 'Go to exit'}),
        E(29, 'perf_missing', {'metric': 'frame_time', 'reason': 'no frames for 5016 ms'}),
        E(29.5, 'pose_est', {'x': 99.0, 'z': 98.0, 'yaw': 0.0, 'node': 8}),   # t0(28) 뒤라서 쓰면 안 된다
        E(30, 'incident_candidate', freeze_candidate(), src='qa'),
        E(45.0, 'belief_change', {'from': 'gameplay', 'to': 'loading', 'state_class': 'loading'}),
        E(46.0, 'belief_change', {'from': 'loading', 'to': 'gameplay', 'state_class': 'gameplay'}),
        E(50.6, 'incident_candidate', hitch_candidate(), src='qa'),
        E(60, 'session_end', {'reason': 'done'}),
    ]
    for i in range(70):                                  # 사건 보고의 60건 제한 시험
        ev.append(E(45 + i * 0.05, 'input_sent', {'key': None, 'down': None, 'dx': i, 'dy': 0}))
    for i in range(6):
        t = i * 10 + 5
        ev.append(E(t, 'perf_frame', {'n': 30, 'ft_p50': 16.6, 'ft_p95': 17.0 + i, 'ft_p99': 18.0,
                                      'ft_max': 20.0 + i * 50, 'spikes': 0, 'window_ms': 500,
                                      't0_ns': T(t - 0.5), 't1_ns': T(t)}))
    for i in range(3):
        ev.append(E(i * 20 + 2, 'perf_sys', {'rss_mb': 250.0, 'private_mb': 600.0 + i * 25, 'handles': 10}))
    return ev


def make_mapped(root, summary=None):
    """지도 있는 세션: 증거 묶음 3개(타임라인 후보 2 + 타임라인에 없는 묶음 1)."""
    root = Path(root)
    summary = dict(MAPPED_SUMMARY if summary is None else summary)
    events = mapped_events()
    summary['events'] = len(events)
    write_json(root / 'summary.json', summary)
    write_jsonl(root / 'timeline.jsonl', events)
    b1 = root / 'incidents' / 'inc-0001_freeze'
    write_json(b1 / 'incident.json', {**freeze_candidate(), 'severity': 'S1'})   # incident.json이 우선
    write_jsonl(b1 / 'inputs.jsonl', [
        E(27.0, 'input_sent', {'key': 'w', 'down': True}),
        E(28.5, 'input_released', {'keys': ['w'], 'reason': 'release'}),
    ])
    (b1 / 'repro.md').write_text('# 재현\n', encoding='utf-8')
    (b1 / 'frames').mkdir()
    for sec, fid in ((27.03, 1), (28.4, 2), (10.0, 3)):
        (b1 / 'frames' / frame_name(sec, fid)).write_bytes(b'')
    write_json(root / 'incidents' / 'inc-0001_freeze_2' / 'incident.json',
               {**freeze_candidate(), 'severity': 'S3'})                           # 긴 이름은 뒤로 간다
    write_json(root / 'incidents' / 'inc-0002_frame_hitch' / 'incident.json', hitch_candidate())
    write_json(root / 'incidents' / 'inc-0009_crash' / 'incident.json',
               {'id': 'inc-0009', 'kind': 'crash', 'severity': 'S1', 't0_ns': T(59), 't1_ns': T(59),
                'during_probe': False, 'detail': {'reason': 'crash'}})
    return events, summary


def make_nomap(root):
    """상용 게임 같은 세션: 지도 없음, 목표 0, 탐침 꺼짐, perf 꺼짐, 후보 없음."""
    root = Path(root)
    summary = {
        'session': 's-nomap', 'game': 'shop', 'label': '',
        'config': {'driver': 'bt', 'slm': False, 'world_model': True, 'probe': False, 'dry_input': True,
                   'backend': 'wgc', 'input': None, 'perf': False},
        'input_mode': None, 'input_stats': None, 'end_reason': 'done', 'notes': [], 'events': 4,
        'agent': {'ticks': 10, 'tree_errors': 0, 'monitor_errors': 0, 'last_error': None,
                  'last_monitor_error': None, 'intents_sent': 0, 'intents_refused': 0, 'map': None,
                  'goal': None, 'goal_done': None, 'perception': {'errors': 0}},
        'capture': None, 'recorder': None, 'incidents': [],
        'metrics': {
            'span': {'events': 4, 'seconds': 12.5},
            'm1': {'segments': 1, 'longest_s': 12.5, 'median_s': 12.5, 'total_s': 12.5, 'terminations': 0,
                   'mtbi_s': None},
            'm2': {'stall_ratio': None},
            'recovery': {'by_class': {}, 'total': {'n': 0, 'ok': 0, 'rate': None, 'wilson': None, 'ms_p50': None},
                         'unclosed': 0},
            'objective': {'n': 0, 'ok': 0, 'rate': None, 'wilson': None, 'started': 0, 'done': 0, 'ms_p50': None},
            'control': {'ticks': 10, 'tick_ms_p99': None, 'dt_over_150_ratio': None, 'dt_over_500_count': 0,
                        'dt_max_ms': None, 'frame_age_ms_p99': None},
            'slm': None, 'safety': None,
            'probe': {'probes': 0, 'per_hour': 0.0, 'probe_s': 0.0, 'time_ratio': 0.0, 'combos': 0,
                      'unfinished': 0, 'returns': {'n': 0, 'ok': 0, 'rate': None, 'wilson': None}},
        },
    }
    write_json(root / 'summary.json', summary)
    write_jsonl(root / 'timeline.jsonl', [
        E(0, 'session_start', {'game': 'shop', 'started_utc': UTC0}),
        E(0.001, 'clock_pair', {'perf_ns': BASE, 'utc': UTC0}),
        E(5, 'observation', {'frame_id': 1, 'state': 'gameplay', 'signals': {}}),
        E(12.5, 'session_end', {'reason': 'done'}),
    ])
    return summary


def make_error(root):
    """stardew 오류 세션과 같은 모양: 사건 3개, agent·capture 없음, perf 키 없음."""
    root = Path(root)
    zero = {'n': 0, 'ok': 0, 'rate': None, 'wilson': None, 'ms_p50': None}
    summary = {
        'session': 's-err', 'game': 'stardew', 'label': '',
        'config': {'driver': 'bt', 'slm': True, 'world_model': True, 'probe': True, 'dry_input': True,
                   'backend': 'wgc', 'input': None},
        'input_mode': None, 'input_stats': None,
        'end_reason': 'error: ValueError: stardew은(는) 입력 모드 virtual를 지원하지 않습니다 (지원: os)',
        'notes': [], 'events': 3, 'agent': None, 'capture': None, 'recorder': None, 'incidents': [],
        'metrics': {
            'span': {'events': 3, 'seconds': 6.77e-05},
            'm1': {'segments': 1, 'longest_s': 6.77e-05, 'median_s': 6.77e-05, 'total_s': 6.77e-05,
                   'terminations': 0, 'mtbi_s': None},
            'm2': {'stall_ratio': None},
            'recovery': {'by_class': {}, 'total': dict(zero), 'unclosed': 0},
            'objective': {**zero, 'started': 0, 'done': 0},
            'control': {'ticks': 0, 'tick_ms_p99': None, 'dt_over_150_ratio': None, 'dt_over_500_count': 0,
                        'dt_max_ms': None, 'frame_age_ms_p99': None},
            'slm': {'requests': 0, 'per_min': 0.0, 'rejected': 0, 'rejected_rate': None, 'timeouts': 0,
                    'responses': 0, 'ms_p50': None, 'ms_p95': None},
            'safety': {'forbidden_entries': 0, 'stops': 0, 'stop_release_max_ms': None, 'stop_unreleased': 0,
                       'keys_down_after_stop': 0},
            'probe': {'probes': 0, 'per_hour': 0.0, 'probe_s': 0.0, 'time_ratio': 0.0, 'combos': 0,
                      'unfinished': 0, 'returns': {'n': 0, 'ok': 0, 'rate': None, 'wilson': None}},
        },
    }
    write_json(root / 'summary.json', summary)
    write_jsonl(root / 'timeline.jsonl', [
        {'t_ns': 171091710761100, 'src': 'session', 'kind': 'session_start', 'session': 's-err',
         'data': {'game': 'stardew', 'input': None, 'started_utc': '2026-11-21T02:55:04.545326+00:00'}},
        {'t_ns': 171091710805800, 'src': 'session', 'kind': 'clock_pair', 'session': 's-err',
         'data': {'perf_ns': 171091710770400, 'utc': '2026-11-21T02:55:04.545326+00:00'}},
        {'t_ns': 171091710828800, 'src': 'session', 'kind': 'session_end', 'session': 's-err',
         'data': {'reason': summary['end_reason']}},
    ])
    return summary


def make_timeline_only(root):
    """summary.json 없이 타임라인만. 후보 하나, 증거 묶음 없음."""
    write_jsonl(Path(root) / 'timeline.jsonl', [
        E(0, 'session_start', {'game': 'arena', 'started_utc': UTC0}),
        E(1, 'incident_candidate', {'id': 'inc-0001', 'kind': 'frame_hitch', 'severity': 'S3', 't0_ns': T(1),
                                    't1_ns': T(1.5), 'during_probe': False, 'detail': {'ft_max': 150.0}}),
    ])


# ---------------------------------------------------------------- 읽기 도우미

def read(path):
    """보고서를 읽는다. MD가 '<'에 붙이는 역슬래시는 떼어 본문 그대로 비교한다."""
    return Path(path).read_text(encoding='utf-8').replace('\\<', '<')


def table_row(md, first_cell):
    """MD 표에서 첫 칸이 first_cell인 행의 칸 목록."""
    for line in md.splitlines():
        if line.startswith('| '):
            cells = [c.strip() for c in line.strip().strip('|').split('|')]
            if cells and cells[0] == first_cell:
                return cells
    raise AssertionError(f'표 행 없음: {first_cell}')


class RenderCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def render(self):
        result = render.render_session(self.root)
        self.assertEqual(result['errors'], [], result['errors'])
        return result

    def report(self, name):
        return read(self.root / 'report' / name)

    def assertAll(self, text, needles):
        for n in needles:
            self.assertIn(n, text)


SESSION_HEADINGS = ['개요', '목표와 결과', '연속성', '범위', '탐지기 가동 표', '후보 목록', '성능 요약', '에이전트 자신']
PERF_HEADINGS = ['요약', '측정 조건', '구간 표', '사건', '그래프', '수집하지 못한 것']
INCIDENT_HEADINGS = ['요약', '위치', '하던 일', '판정 근거', '주의 표시', '재현 입력 15초', '프레임 3장', '영상', '원본']


def assertHeadings(case, md_text, html_text, names):
    for n in names:
        case.assertIn(f'\n## {n}\n', md_text)
        case.assertIn(f'<h2>{html.escape(n)}</h2>', html_text)


class MappedSessionTest(RenderCase):
    def setUp(self):
        super().setUp()
        self.events, self.summary = make_mapped(self.root)
        self.result = self.render()

    def test_files_and_return_shape(self):
        rep = self.root / 'report'
        for name in ('session.md', 'session.html', 'perf.md', 'perf.html', 'perf_frametime.svg', 'perf_memory.svg'):
            self.assertTrue((rep / name).is_file(), name)
        self.assertEqual(self.result['session'], [str(rep / 'session.md'), str(rep / 'session.html')])
        self.assertEqual([os.path.basename(p) for p in self.result['perf']],
                         ['perf.md', 'perf.html', 'perf_frametime.svg', 'perf_memory.svg'])
        self.assertEqual(sorted(self.result['incidents']), ['inc-0001', 'inc-0002', 'inc-0009'])
        for pair in self.result['incidents'].values():
            for p in pair:
                self.assertTrue(os.path.isabs(p) and os.path.isfile(p))
        self.assertTrue((rep / 'session.html').read_text(encoding='utf-8').startswith('<!doctype html>'))

    def test_required_headings(self):
        assertHeadings(self, self.report('session.md'), self.report('session.html'), SESSION_HEADINGS)
        assertHeadings(self, self.report('perf.md'), self.report('perf.html'), PERF_HEADINGS)
        for cid in ('inc-0001', 'inc-0002', 'inc-0009'):
            assertHeadings(self, self.report(f'incidents/{cid}.md'), self.report(f'incidents/{cid}.html'),
                           INCIDENT_HEADINGS)

    def test_numbers_match_summary(self):
        m, p, a = self.summary['metrics'], self.summary['perf'], self.summary['agent']
        values = [m['span']['seconds'], m['m1']['longest_s'], m['m1']['median_s'], m['m2']['stall_ratio'],
                  m['recovery']['by_class']['stuck']['ms_p50'], m['objective']['ms_p50'],
                  m['control']['ticks'], m['control']['tick_ms_p99'], m['control']['dt_over_150_ratio'],
                  m['control']['frame_age_ms_p99'], m['probe']['per_hour'], m['probe']['combos'],
                  m['probe']['time_ratio'], p['frames']['fps_avg'], p['frames']['ft_max'],
                  p['frames']['ft_p95_median'], p['memory']['end_mb'], p['memory']['slope_mb_per_min'],
                  a['map']['nodes'], a['intents_sent'], self.summary['capture']['fps'],
                  self.summary['input_stats']['latency_p95_ms']]
        for ext in ('md', 'html'):
            text = self.report(f'session.{ext}')
            for v in values:
                self.assertIn(html.escape(fmt(v)), text, (ext, v))
        perf = self.report('perf.md')
        for v in (p['frames']['fps_avg'], p['frames']['ft_max'], p['memory']['max_mb'],
                  self.summary['capture']['fps']):
            self.assertIn(fmt(v), perf)

    def test_missing_values_and_off_features(self):
        md = self.report('session.md')
        self.assertIn('| 끊김 사이 평균 시간 MTBI(초) | 판정 불가 |', md)       # 키는 있고 값이 None
        self.assertIn('| 현재 목표(agent.goal) | 판정 불가 |', md)
        self.assertIn('| 에이전트 마지막 오류 | 없음 |', md)
        self.assertIn('| 안전 정지 해제 최대(ms) | 판정 불가 |', md)
        self.assertNotIn('지도 없음', md)
        self.assertNotIn('탐침 꺼짐', md)
        self.assertNotIn('받은 목표 없음', md)                                  # started == 2
        self.assertIn('| 억제 수', md)
        self.assertIn('B3 복귀율 Wilson 구간 | [0.1, 0.9]', md)
        self.assertIn('시간 초과로 끝난 목표는 objective 기록에 남지 않는다.', md)

    def test_cutscene_skip_ineffective_is_counted_as_suspected_misclassification(self):
        self.assertIn('분류 의심(컷신 건너뛰기 효과 없음, cutscene_skip_ineffective): 0번', self.report('session.md'))
        with open(self.root / 'timeline.jsonl', 'a', encoding='utf-8') as f:
            for sec in (3.0, 7.0):
                f.write(json.dumps(E(sec, 'cutscene_skip_ineffective', {'skips': 10, 'handover_ms': 60000}, src='bt'),
                                   ensure_ascii=False) + '\n')
        self.render()
        for ext in ('md', 'html'):
            self.assertIn('cutscene_skip_ineffective): 2번', self.report(f'session.{ext}'))

    def test_detector_table_counts_from_timeline(self):
        md = self.report('session.md')
        kinds = Counter(e['kind'] for e in self.events)
        cands = Counter(e['data']['kind'] for e in self.events if e['kind'] == 'incident_candidate')
        for name, label, group, ins, outs in render.DETECTORS:
            cells = table_row(md, label)
            self.assertEqual(cells[2], str(sum(kinds[k] for k in ins)), label)
            self.assertEqual(cells[3], '모름', label)                       # 타임라인으로는 판정 수를 모른다
            self.assertEqual(cells[4], str(sum(cands[k] for k in outs)), label)
            self.assertEqual(cells[5], '판정 불가', label)
            self.assertEqual(cells[6], '타임라인', label)
        self.assertEqual(table_row(md, '정지')[4], '1')
        self.assertEqual(table_row(md, '프레임 정지')[4], '1')
        self.assertEqual(table_row(md, '크래시·멈춤')[4], '0')                  # 타임라인에 없는 묶음은 세지 않는다
        self.assertEqual(table_row(md, '메모리 증가')[1:3], ['가동', '6'])   # perf_sys 3 + belief_change 3
        self.assertEqual(table_row(md, '소프트락')[1:3], ['입력 없음', '0'])
        self.assertNotIn('출처: ', md)                                           # 출처는 표의 열이다
        self.assertIn('정지·검은 화면·프레임 정지·스터터는 믿음 부류가 gameplay일 때만 판정한다.', md)
        self.assertIn('받은 사건 = 탐지기가 반응하는 종류의 사건 수', md)
        self.assertIn('HUD는 보이는데 월드만 검게 그려지는 결함은 후보로 나오지 않고 이 억제 수로만 보인다.', md)

    def test_incident_stats_override(self):
        self.summary['incident_stats'] = {'detectors': {
            'FreezeDetector': {'events': 777, 'candidates': 5, 'suppressed': 4, 'errors': 0}}}
        write_json(self.root / 'summary.json', self.summary)
        self.render()
        md = self.report('session.md')
        self.assertEqual(table_row(md, '정지')[1:], ['가동', '777', '모름', '5', '4', '파이프라인'])   # 옛 집계: judged 없음
        self.assertEqual(table_row(md, '끼임')[5:], ['판정 불가', '타임라인'])    # 집계에 없는 탐지기는 타임라인으로

    def judged_rows(self, stats):
        self.summary['incident_stats'] = {'detectors': stats}
        write_json(self.root / 'summary.json', self.summary)
        self.render()
        return self.report('session.md')

    def test_detector_state_follows_judged(self):
        md = self.judged_rows({
            'FreezeDetector': {'events': 5477, 'judged': 0, 'candidates': 0, 'suppressed': 0, 'errors': 0},
            'SoftlockDetector': {'events': 0, 'judged': 0, 'candidates': 0, 'suppressed': 0, 'errors': 0},
            'CrashDetector': {'events': 2, 'judged': 2, 'candidates': 1, 'suppressed': 0, 'errors': 0},
            'ForbiddenDetector': {'events': 3, 'candidates': 0, 'suppressed': 0, 'errors': 0}})   # 옛 summary
        self.assertEqual(table_row(md, '정지')[1:4], ['판정 없음', '5477', '0'])
        self.assertEqual(table_row(md, '소프트락')[1:4], ['입력 없음', '0', '0'])
        self.assertEqual(table_row(md, '크래시·멈춤')[1:4], ['가동', '2', '2'])
        row = [r for r in render.DETECTORS if r[0] == 'ForbiddenDetector'][0]
        self.assertEqual(table_row(md, row[1])[1:4], ['가동', '3', '모름'])   # judged 없음: 사건 수로만 가른다

    def test_detector_state_header_has_judged_column_after_events(self):
        md = self.judged_rows({})
        header = [c.strip() for c in next(l for l in md.splitlines() if l.startswith('| 탐지기 ')).strip().strip('|').split('|')]
        self.assertEqual(header[:5], ['탐지기', '상태', '받은 사건 수', '판정', '후보 수'])
        self.assertRegex(self.report('session.html'), r'<th[^>]*>판정</th>')

    def test_candidate_list_from_timeline_and_bundles(self):
        md = self.report('session.md')
        row = table_row(md, '[inc-0001](incidents/inc-0001.md)')
        self.assertEqual(row[1:], ['freeze', 'S1', '28', '2', 'gameplay', '아니오', '새 후보'])   # S1은 incident.json
        self.assertEqual(table_row(md, '[inc-0002](incidents/inc-0002.md)')[6], '예')
        self.assertEqual(table_row(md, '[inc-0009](incidents/inc-0009.md)')[1], 'crash')
        self.assertIn('(incidents/inc-0001.html)', self.report('session.html').replace('href="', '(').replace('">', ')'))

    def test_incident_report_context(self):
        md = self.report('incidents/inc-0001.md')
        self.assertTrue(md.startswith('# inc-0001 정지 · gameplay · explore\n'), md[:80])
        self.assertAll(md, ['2026-12-02 04:00:28.000 UTC', '2026-12-02 04:00:30.000 UTC',
                            '| x | 1.5 |', '| z | 2.5 |', '| node | 7 |', '| 장소 지문 | abc123 |',
                            '| 서브트리 | explore |', '| 목표 | exit Go to exit |', '| 탐침 | 모름 |',
                            '입력 3회에도 화면 움직임 0 < 0.001이 2초',
                            '- SLM 추론 구간과 겹침', '- 성능 수집 공백', '영상 없음(W11 미룸)'])
        self.assertNotIn('99', md.split('## 위치')[1].split('## 하던 일')[0])    # t0 뒤의 pose_est는 쓰지 않는다
        self.assertNotIn('- 탐침 중', md)
        self.assertAll(md, ['| -1.00 | 누름 | w |', "| +0.50 | 일괄 해제 | ['w'] (release) |"])
        self.assertAll(md, ['(../../incidents/inc-0001_freeze/repro.md)', '(../../incidents/inc-0001_freeze/)'])

    def test_incident_probe_and_input_limit(self):
        md = self.report('incidents/inc-0002.md')
        self.assertTrue(md.startswith('# inc-0002 프레임 정지 · gameplay · explore\n'))
        self.assertAll(md, ['| 탐침 | wall @ abc123 |', '- 탐침 중', 'ft_max 300 ms > 문턱 100 ms',
                            '(앞 60건, 전체는 inputs.jsonl)', '증거 묶음 inc-0002_frame_hitch'])
        self.assertNotIn('성능 수집 공백', md)
        self.assertEqual(md.count('마우스 이동'), 60)
        self.assertNotIn('repro.md', md)                                        # 이 묶음에는 repro.md가 없다

    def test_frame_pick_nearest_and_gap(self):
        md = self.report('incidents/inc-0001.md')
        rel = '../../incidents/inc-0001_freeze/frames/'
        self.assertIn(f'({rel}{frame_name(27.03, 1)})', md)                    # t0-1초 목표(27.0)에 가장 가깝다
        self.assertIn(f'({rel}{frame_name(28.4, 2)})', md)                     # t0(28.0)에 가장 가깝다(27.03보다)
        self.assertIn('t0−1초 (실제 -0.97초)', md)
        self.assertIn('t0 (실제 +0.40초)', md)
        self.assertIn('t1+1초: 프레임 없음', md)                                # 31.0에서 1초 안에 프레임이 없다
        self.assertNotIn(frame_name(10.0, 3), md)
        none_md = self.report('incidents/inc-0002.md')
        self.assertEqual(none_md.count('프레임 없음'), 3)
        self.assertIn('프레임 없음', self.report('incidents/inc-0001.html'))

    def test_image_paths_resolve(self):
        for ext in ('md', 'html'):
            text = self.report(f'incidents/inc-0001.{ext}')
            paths = (re.findall(r'\(([^()]+\.jpg)\)', text) if ext == 'md'
                     else re.findall(r'<img src="([^"]+)"', text))
            self.assertEqual(len(paths), 2)
            for rel in paths:
                self.assertNotIn('\\', rel)
                self.assertTrue(os.path.exists(os.path.normpath(os.path.join(self.root, 'report', 'incidents', rel))), rel)

    def test_perf_report(self):
        md = self.report('perf.md')
        self.assertAll(md, ['![프레임 시간 그래프](perf_frametime.svg)', '![메모리 그래프](perf_memory.svg)',
                            '기준선 없음 — 절대값만 낸다.', '에이전트 간섭: NOT_RUN',
                            '[inc-0002](incidents/inc-0002.md)', 'ft_max 300 ms > 문턱 100 ms',
                            '| 29 | frame_time | no frames for 5016 ms |', '그 밖 5개 구간'])
        self.assertIn('판정 불가(창 3개 < 10)', md)
        self.assertNotIn('inc-0001', md)                                         # freeze는 성능 사건이 아니다
        self.assertIn('| gameplay | 12 |', md)
        self.assertEqual(table_row(md, 'gameplay')[-1], '판정')
        self.assertEqual(table_row(md, 'loading')[-1], '판정 불가(창 3개 < 10)')
        self.assertIn('<svg', self.report('perf.html'))
        svg = self.report('perf_frametime.svg')
        self.assertTrue(svg.lstrip().startswith('<svg') or svg.lstrip().startswith('<?xml'))
        for label in ('ft_p95', 'ft_max', '탐침', 'SLM', '로딩'):
            self.assertIn(label, svg)
        self.assertIn('private_mb', self.report('perf_memory.svg'))

    def test_idempotent(self):
        first = {p: read(p) for p in [*self.result['session'], *self.result['perf'],
                                      *[q for pair in self.result['incidents'].values() for q in pair]]}
        self.render()
        for p, text in first.items():
            self.assertEqual(read(p), text, p)

    def test_main_entry_point(self):
        for sub in (self.root / 'report',):
            for p in sub.rglob('*'):
                if p.is_file():
                    p.unlink()
        out = io.StringIO()
        with redirect_stdout(out):
            code = report_main.main([str(self.root)])
        self.assertEqual(code, 0)
        self.assertTrue((self.root / 'report' / 'session.md').is_file())
        self.assertIn('session.md', out.getvalue())
        self.assertIn('inc-0001.html', out.getvalue())

    def test_one_failing_incident_does_not_stop_others(self):
        original = render._incident_doc

        def flaky(ctx, cand, ext):
            if cand['id'] == 'inc-0001':
                raise RuntimeError('boom')
            return original(ctx, cand, ext)

        for p in (self.root / 'report').rglob('*'):
            if p.is_file():
                p.unlink()
        with mock.patch.object(render, '_incident_doc', flaky):
            result = render.render_session(self.root)
        self.assertEqual(result['errors'], ['inc-0001: RuntimeError: boom'])
        self.assertNotIn('inc-0001', result['incidents'])
        self.assertTrue((self.root / 'report' / 'incidents' / 'inc-0002.md').is_file())
        self.assertTrue((self.root / 'report' / 'session.md').is_file())
        self.assertTrue((self.root / 'report' / 'perf.md').is_file())


class NoMapSessionTest(RenderCase):
    def setUp(self):
        super().setUp()
        self.summary = make_nomap(self.root)
        (self.root / 'report').mkdir()
        (self.root / 'report' / 'perf_memory.svg').write_text('stale', encoding='utf-8')   # 이전 실행의 낡은 그래프
        self.result = self.render()

    def test_three_reports_without_map_perf_probe(self):
        md = self.report('session.md')
        assertHeadings(self, md, self.report('session.html'), SESSION_HEADINGS)
        assertHeadings(self, self.report('perf.md'), self.report('perf.html'), PERF_HEADINGS)
        self.assertEqual(self.result['incidents'], {})
        self.assertAll(md, ['지도 없음(배회 탐색) — NOT_RUN', '탐침 꺼짐 — NOT_RUN', '받은 목표 없음(자유 탐색)',
                            '후보 없음', '성능 수집 NOT_RUN', '| 캡처 | NOT_RUN |', '| 기록기 | NOT_RUN |',
                            '| SLM | NOT_RUN |', '| 안전 | NOT_RUN |', '| 입력 | NOT_RUN |',
                            '| 라벨 | (없음) |', '| 정지 비율(stall_ratio) | 판정 불가 |',
                            '2026-12-02 04:00:00.000 UTC', fmt(12.5)])
        for label in ('프레임 정지', '스터터', '메모리 증가', '긴 로딩'):
            self.assertEqual(table_row(md, label)[1:], ['꺼짐(NOT_RUN)'] + ['NOT_RUN'] * 4 + ['—'])
        self.assertEqual(table_row(md, '정지')[1], '가동')

    def test_perf_report_is_not_run(self):
        md = self.report('perf.md')
        self.assertAll(md, ['성능 수집 NOT_RUN', 'NOT_RUN: perf_frame 없음', 'NOT_RUN: perf_sys 없음',
                            '성능 수집 NOT_RUN — 정상으로 치지 않는다'])
        self.assertEqual(sorted(p.name for p in (self.root / 'report').iterdir()),
                         ['perf.html', 'perf.md', 'session.html', 'session.md'])   # 낡은 svg도 지워진다
        self.assertEqual([os.path.basename(p) for p in self.result['perf']], ['perf.md', 'perf.html'])
        self.assertFalse((self.root / 'report' / 'incidents').exists())


class ErrorSessionTest(RenderCase):
    def test_three_line_error_session(self):
        summary = make_error(self.root)
        self.render()
        md = self.report('session.md')
        assertHeadings(self, md, self.report('session.html'), SESSION_HEADINGS)
        assertHeadings(self, self.report('perf.md'), self.report('perf.html'), PERF_HEADINGS)
        self.assertAll(md, ['실행이 오류로 끝났다', '| 에이전트 | NOT_RUN |', '| 캡처 | NOT_RUN |',
                            '탐침 꺼짐 — NOT_RUN', '지도 없음(배회 탐색) — NOT_RUN', '성능 수집 NOT_RUN',
                            fmt(summary['metrics']['m1']['longest_s']), '| 입력 모드 | 판정 불가 |'])
        self.assertEqual(table_row(md, '프레임 정지')[1:], ['NOT_RUN'] * 5 + ['—'])
        self.assertEqual(table_row(md, '크래시·멈춤')[1:3], ['가동', '1'])
        self.assertIn('<div class="note">', self.report('session.html'))


class NoSummaryTest(RenderCase):
    def test_timeline_only(self):
        make_timeline_only(self.root)
        result = self.render()
        md = self.report('session.md')
        self.assertAll(md, ['summary 없음', '세션 보고: arena s-map', '| 게임 | NOT_RUN |', '| 사건 수 | NOT_RUN |',
                            '[inc-0001](incidents/inc-0001.md)'])
        assertHeadings(self, md, self.report('session.html'), SESSION_HEADINGS)
        assertHeadings(self, self.report('perf.md'), self.report('perf.html'), PERF_HEADINGS)
        inc = self.report('incidents/inc-0001.md')
        self.assertTrue(inc.startswith('# inc-0001 프레임 정지 · 상태 모름 · 하던 일 모름\n'), inc[:80])
        self.assertAll(inc, ['판정 불가(지도·자세 추정 없음)', '증거 묶음 없음', '영상 없음(W11 미룸)',
                             '창 안에 입력 기록이 없다.'])
        self.assertEqual(inc.count('프레임 없음'), 3)
        self.assertEqual(sorted(result['incidents']), ['inc-0001'])

    def test_empty_folder_and_broken_summary(self):
        self.render()                                                           # summary == {}, events == []
        assertHeadings(self, self.report('session.md'), self.report('session.html'), SESSION_HEADINGS)
        (self.root / 'summary.json').write_text('{깨진', encoding='utf-8')
        (self.root / 'timeline.jsonl').write_text('깨진 줄\n{"t_ns": 1, "kind": "x"', encoding='utf-8')
        self.render()
        self.assertIn('summary 없음', self.report('session.md'))

    def test_main_rejects_folder_without_inputs(self):
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(report_main.main([str(self.root)]), 1)
        self.assertFalse((self.root / 'report').exists())
        make_timeline_only(self.root)
        with redirect_stdout(io.StringIO()):
            self.assertEqual(report_main.main([str(self.root), str(self.root / 'nope')]), 1)   # 하나라도 틀리면 1
        self.assertTrue((self.root / 'report' / 'session.md').is_file())


EMPTY_PERF = {   # 런타임이 --perf를 꺼도 쓰는 perf_report([])의 모양
    'frames': {'fps_avg': None, 'ft_p50_median': None, 'ft_p95_median': None, 'ft_p99_median': None,
               'ft_max': None, 'windows': 0, 'missing_count': 0},
    'memory': {'samples': 0, 'start_mb': None, 'end_mb': None, 'max_mb': None, 'slope_mb_per_min': None},
    'segments_state': {}, 'segments_place': {},
    'loading': {'count': 0, 'median_ms': None, 'max_ms': None, 'times_ms': []},
}


class EmptyPerfReportTest(RenderCase):
    """summary에 perf_report([])가 있어도 성능 수집은 NOT_RUN이다."""

    def prepare(self, perf_flag):
        summary = make_nomap(self.root)
        summary['perf'] = json.loads(json.dumps(EMPTY_PERF))
        summary['config']['perf'] = perf_flag
        write_json(self.root / 'summary.json', summary)
        self.render()

    def check(self, reason):
        text = '성능 수집 NOT_RUN — 정상으로 치지 않는다' + reason
        session, perf = self.report('session.md'), self.report('perf.md')
        session_part = session.split('## 성능 요약')[1].split('## 에이전트 자신')[0]
        perf_part = perf.split('## 요약')[1].split('## 측정 조건')[0]
        for part in (session_part, perf_part):
            self.assertIn(text, part)
            self.assertNotIn('창 수', part)
        missing = perf.split('## 수집하지 못한 것')[1]
        self.assertIn(text, missing)
        self.assertNotIn('없음', missing.replace(text, ''))                   # '없음'으로 정상처럼 보이지 않는다
        self.assertNotIn('판정 불가(창', perf)
        self.assertIn('NOT_RUN: perf_frame 없음', perf)

    def test_config_perf_off(self):
        self.prepare(False)
        self.check('(config.perf 꺼짐)')
        self.assertEqual(table_row(self.report('session.md'), '프레임 정지')[1], '꺼짐(NOT_RUN)')

    def test_perf_on_but_nothing_collected(self):
        self.prepare(True)
        self.check('(수집된 자료 없음)')
        self.assertEqual(table_row(self.report('session.md'), '프레임 정지')[1:4], ['NOT_RUN'] * 3)


class FailureIsolationTest(RenderCase):
    def test_render_session_never_raises(self):
        for bad in (None, 3.5):
            result = render.render_session(bad)
            self.assertEqual(result['session'], [])
            self.assertEqual(len(result['errors']), 1)
            self.assertTrue(result['errors'][0].startswith('load: TypeError'), result['errors'])

    def test_locked_stale_svg_is_reported_and_results_stay_accurate(self):
        make_nomap(self.root)
        stale = self.root / 'report' / 'perf_memory.svg'
        stale.parent.mkdir()
        stale.write_text('stale', encoding='utf-8')
        with mock.patch.object(render.os, 'remove', side_effect=PermissionError('locked')):
            result = render.render_session(self.root)
        self.assertEqual(len(result['errors']), 1)
        self.assertTrue(result['errors'][0].startswith('remove perf_memory.svg: PermissionError'), result['errors'])
        self.assertEqual([os.path.basename(p) for p in result['perf']], ['perf.md', 'perf.html'])
        self.assertEqual([os.path.basename(p) for p in result['session']], ['session.md', 'session.html'])

    def test_stale_incident_reports_are_removed(self):
        make_mapped(self.root)
        self.render()
        inc = self.root / 'report' / 'incidents'
        for name in ('old.md', 'old.html', 'keep.txt'):
            (inc / name).write_text('x', encoding='utf-8')
        (inc / 'dir.md').mkdir()
        self.render()
        self.assertFalse((inc / 'old.md').exists() or (inc / 'old.html').exists())
        self.assertTrue((inc / 'keep.txt').exists())
        self.assertTrue((inc / 'dir.md').is_dir())
        self.assertTrue((inc / 'inc-0001.md').exists())


class BundleMatchingTest(RenderCase):
    def make(self):
        make_timeline_only(self.root)       # 타임라인 후보: inc-0001 frame_hitch, t0 = T(1)
        stale = {'id': 'inc-0001', 'kind': 'freeze', 'severity': 'S1', 't0_ns': T(1), 't1_ns': T(2), 'detail': {}}
        current = {'id': 'inc-0001', 'kind': 'frame_hitch', 'severity': 'S1', 't0_ns': T(1), 't1_ns': T(1.5),
                   'detail': {'ft_max': 150.0}}
        write_json(self.root / 'incidents' / 'inc-0001_freeze' / 'incident.json', stale)
        write_json(self.root / 'incidents' / 'inc-0001_frame_hitch' / 'incident.json', current)

    def test_exact_kind_folder_wins_over_stale_prefix_folder(self):
        self.make()
        self.render()
        md = self.report('incidents/inc-0001.md')
        self.assertIn('(../../incidents/inc-0001_frame_hitch/)', md)
        self.assertNotIn('증거 묶음 내용이 후보와 다르다', md)
        self.assertIn('| 심각도 | S1 |', md)                                      # 맞는 묶음의 incident.json이 우선

    def test_stale_bundle_alone_is_ignored_with_note(self):
        self.make()
        shutil.rmtree(self.root / 'incidents' / 'inc-0001_frame_hitch')
        self.render()
        md = self.report('incidents/inc-0001.md')
        self.assertIn('증거 묶음 내용이 후보와 다르다: 무시함', md)
        self.assertIn('증거 묶음 없음', md)
        self.assertIn('| 심각도 | S3 |', md)                                      # 타임라인 값 그대로
        self.assertIn('증거 묶음 내용이 후보와 다르다: 무시함', self.report('incidents/inc-0001.html'))
        self.assertEqual(self.report('session.md').count('[inc-0001]'), 1)

    def test_same_kind_but_other_start_is_stale(self):
        make_timeline_only(self.root)
        write_json(self.root / 'incidents' / 'inc-0001_frame_hitch' / 'incident.json',
                   {'id': 'inc-0001', 'kind': 'frame_hitch', 'severity': 'S1', 't0_ns': T(99), 't1_ns': T(100)})
        self.render()
        self.assertIn('무시함', self.report('incidents/inc-0001.md'))


class EvidenceTest(unittest.TestCase):
    def test_freeze_evidence_by_kind(self):
        ev = render._evidence
        self.assertEqual(
            ev('freeze', {'evidence': 'look_no_effect', 'looks': 4, 'look_wait_s': 1.5, 'signal': 'self_motion',
                          'motion': 0.0, 'still_s': 3.2}),
            '시점 입력 4회 뒤 1.5초 지나도 화면 변화(self_motion) 0 < 0.001, 정지 3.2초')
        self.assertEqual(ev('freeze', {'evidence': 'frames_stalled', 'keys': 6, 'still_s': 2.0}),
                         '키 입력 6회, 프레임 멎음(성능 수집), 정지 2초')
        self.assertEqual(ev('freeze', {'evidence': 'keys_no_effect', 'keys': 6, 'still_s': 2.5}),
                         '키 입력 6회에도 화면 변화 없음, 성능 수집 없음, 정지 2.5초')
        self.assertEqual(ev('freeze', {'inputs': 3, 'motion': 0.0, 'still_s': 2.0}),
                         '입력 3회에도 화면 움직임 0 < 0.001이 2초')                  # 옛 기록
        self.assertIsNone(ev('unknown_kind', {}))
        self.assertIsNone(ev(['x'], {}))


class ScaleTest(RenderCase):
    def test_100k_events_100_candidates(self):
        lines = [json.dumps(E(0, 'session_start', {'game': 'g', 'started_utc': UTC0})),
                 json.dumps(E(0.001, 'clock_pair', {'perf_ns': BASE, 'utc': UTC0}))]
        names = ('perf_frame', 'perf_sys', 'observation', 'input_sent', 'pose_est', 'subtree_enter', 'subtree_exit')
        datas = ({'n': 30, 'ft_p50': 16.6, 'ft_p95': 17.0, 'ft_max': 20.0},
                 {'private_mb': 600.0, 'rss_mb': 250.0},
                 {'signals': {'place': 'abc'}},
                 {'key': 'w', 'down': True},
                 {'x': 1.0, 'z': 2.0, 'yaw': 0.0, 'node': 1},
                 {'name': 'explore'},
                 {'name': 'explore'})
        step = 18_000_000                                                       # 30분에 10만 건
        for i in range(100_000):
            k = i % len(names)
            lines.append(json.dumps({'t_ns': BASE + i * step, 'src': 't', 'kind': names[k], 'session': 's',
                                     'data': datas[k]}))
            if i % 1000 == 500:
                t0 = BASE + i * step
                kind = 'frame_hitch' if (i // 1000) % 2 else 'freeze'
                lines.append(json.dumps({'t_ns': t0 + 1, 'src': 'qa', 'kind': 'incident_candidate', 'session': 's',
                                         'data': {'id': f'inc-{i // 1000 + 1:04d}', 'kind': kind, 'severity': 'S2',
                                                  't0_ns': t0, 't1_ns': t0 + NS // 2, 'during_probe': False,
                                                  'detail': {'ft_max': 300.0, 'state': 'gameplay'}}}))
        (self.root / 'timeline.jsonl').write_text('\n'.join(lines) + '\n', encoding='utf-8')
        started = time.perf_counter()
        result = render.render_session(self.root)
        elapsed = time.perf_counter() - started
        self.assertEqual(result['errors'], [])
        self.assertEqual(len(result['incidents']), 100)
        self.assertLess(elapsed, 10.0, f'{elapsed:.1f}초')


class StructureTest(unittest.TestCase):
    def test_detectors_match_incidents_attributes(self):
        from agent.incidents import detectors, perf_detectors
        classes = {type(d).__name__: type(d) for d in
                   detectors.default_detectors() + perf_detectors.default_perf_detectors()}
        self.assertEqual({row[0] for row in render.DETECTORS}, set(classes))
        for name, _label, group, ins, outs in render.DETECTORS:
            cls = classes[name]
            self.assertEqual(tuple(ins), tuple(getattr(cls, 'INPUT_KINDS')), name)
            self.assertEqual(tuple(outs), tuple(getattr(cls, 'CANDIDATE_KINDS')), name)
            self.assertEqual(group, 'perf' if cls.__module__.endswith('perf_detectors') else 'bug', name)

    def test_import_direction(self):
        folder = Path(render.__file__).parent
        files = sorted(folder.glob('*.py'))
        self.assertTrue({'__init__.py', '__main__.py', 'doc.py', 'render.py', 'svg.py'} <= {f.name for f in files})
        allowed = ('agent.report', 'agent.timeline.store')
        for path in files:
            for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
                names = []
                if isinstance(node, ast.Import):
                    names = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom):
                    self.assertEqual(node.level, 0, f'{path.name}: 상대 가져오기 금지')
                    names = [node.module or '']
                for name in names:
                    if name == 'agent' or name.startswith('agent.'):
                        self.assertTrue(any(name == a or name.startswith(a + '.') for a in allowed),
                                        f'{path.name}: {name}')


if __name__ == '__main__':
    unittest.main()
