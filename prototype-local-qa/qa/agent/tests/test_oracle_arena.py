"""oracle_arena 단위 시험. 합성 로그를 임시 파일로 만들어 채점기를 검증한다."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from agent.eval import oracle_arena as oa

QA_DIR = Path(__file__).resolve().parents[2]

def header(**kw):
    h = {'type': 'header', 'version': 1, 'seed': 7, 'bugs': ['B04'], 'map_hash': 'abc',
         'start': 0, 'terminal': {'room': 5, 'pos': [0, 0, 0]}, 'exit': {'room': 3, 'pos': [0, 0, 0]},
         'rooms': [{'id': i} for i in range(4)], 'doors': [], 'optimal_path': [], 'optimal_length': 10.0,
         'build': 'test', 'qpc_freq': 10000000, 'utc_start': '2026-11-03T01:02:03.456Z'}
    h.update(kw)
    return h

def pose(i, x, z=0.0, room=0, **task):
    """0.2초 간격 i번째 pose. y는 일부러 흔들어 XZ만 쓰는지 확인한다."""
    return {'type': 'pose', 'qpc': i * 2000000, 't': round(i * 0.2, 1), 'frame': i * 12,
            'pos': [x, 5.0 * (i % 2), z], 'yaw': 0.0, 'room': room, 'task': {'terminal_on': False, 'complete': False, **task}}

def event(t, name, **detail):
    return {'type': 'event', 'qpc': int(t * 1e7), 't': t, 'name': name, 'detail': detail}

def walk(n, step=2.0, **kw):
    """x축으로 step씩 걷는 pose n개."""
    return [pose(i, i * step, **kw) for i in range(n)]

class OracleTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)

    def write(self, rows, tail='', name='truth.jsonl'):
        p = Path(self._tmp.name) / name
        p.write_text('\n'.join(json.dumps(r) for r in rows) + '\n' + tail, encoding='utf-8')
        return p

    def run_score(self, h, poses, events, **kw):
        return oa.score(*oa.load(self.write([h, *poses, *events])), **kw)

    # ---------- 정상 흐름 ----------
    def test_completed_run_times_and_path(self):
        poses = walk(6, step=2.0)  # 10 m 걷기, 마지막 pose에서 완료
        poses[-1]['task']['complete'] = True
        evs = [event(0.6, 'terminal_on'), event(1.0, 'task_complete'), event(1.1, 'session_end')]
        r = self.run_score(header(optimal_length=8.0), poses, evs)
        self.assertTrue(r['completed']); self.assertEqual(r['time_to_complete_s'], 1.0)
        self.assertTrue(r['terminal_on']); self.assertEqual(r['time_to_terminal_s'], 0.6)
        self.assertAlmostEqual(r['path_length_m'], 10.0)  # y 무시
        self.assertAlmostEqual(r['spl'], 0.8)
        self.assertAlmostEqual(r['duration_s'], 1.0)
        self.assertFalse(r['truncated'])

    def test_path_after_completion_not_counted(self):
        poses = walk(9, step=2.0)  # 1.0초에 완료, 그 뒤로 6 m 더 걷는다
        r = self.run_score(header(optimal_length=10.0), poses, [event(1.0, 'task_complete'), event(1.7, 'session_end')])
        self.assertAlmostEqual(r['path_length_m'], 10.0)
        self.assertAlmostEqual(r['spl'], 1.0)

    def test_spl_one_when_path_equals_optimal(self):
        poses = walk(6, step=2.0)
        r = self.run_score(header(optimal_length=10.0), poses, [event(1.0, 'task_complete'), event(1.1, 'session_end')])
        self.assertAlmostEqual(r['spl'], 1.0)

    def test_spl_one_when_path_shorter_than_optimal(self):
        r = self.run_score(header(optimal_length=50.0), walk(6), [event(1.0, 'task_complete'), event(1.1, 'session_end')])
        self.assertEqual(r['spl'], 1.0)

    def test_spl_one_when_optimal_zero_and_completed(self):
        r = self.run_score(header(optimal_length=0), walk(3), [event(0.4, 'task_complete'), event(0.5, 'session_end')])
        self.assertEqual(r['spl'], 1.0)

    def test_not_completed(self):
        r = self.run_score(header(), walk(6), [event(1.1, 'session_end')])
        self.assertFalse(r['completed']); self.assertIsNone(r['time_to_complete_s'])
        self.assertEqual(r['spl'], 0.0)
        self.assertFalse(r['terminal_on']); self.assertIsNone(r['time_to_terminal_s'])

    def test_times_fall_back_to_pose_flags(self):
        poses = walk(6)
        poses[2]['task']['terminal_on'] = True
        poses[4]['task']['complete'] = True
        r = self.run_score(header(), poses, [event(1.1, 'session_end')])
        self.assertEqual(r['time_to_terminal_s'], 0.4)
        self.assertEqual(r['time_to_complete_s'], 0.8)
        self.assertTrue(r['completed'])

    def test_short_log_duration_zero(self):
        r = self.run_score(header(), walk(1), [event(0.1, 'session_end')])
        self.assertEqual(r['duration_s'], 0); self.assertEqual(r['path_length_m'], 0)

    # ---------- 버그 ----------
    def test_bug_trigger_aggregation(self):
        evs = [event(3.0, 'bug_trigger', bug='B07', ms=100), event(1.5, 'bug_trigger', bug='B04', ms=800),
               event(2.5, 'bug_trigger', bug='B04', ms=800), event(4.0, 'session_end')]
        r = self.run_score(header(bugs=['B04', 'B07', 'B09']), walk(3), evs)
        self.assertEqual(r['bug_triggers'], [{'bug': 'B04', 'count': 2, 'first_t': 1.5}, {'bug': 'B07', 'count': 1, 'first_t': 3.0}])
        self.assertEqual(r['bugs_triggered'], ['B04', 'B07'])
        self.assertEqual(r['bugs_enabled'], ['B04', 'B07', 'B09'])
        self.assertEqual(r['bugs_not_encountered'], ['B09'])

    # ---------- 정체 ----------
    def test_stuck_span_merged(self):
        # t=2.0(i=10)부터 t=6.0(i=30)까지 제자리, 이후 다시 이동
        poses = [pose(i, i * 2.0 if i <= 10 else 20.0 if i <= 30 else 20.0 + (i - 30) * 2.0, room=2) for i in range(41)]
        r = self.run_score(header(), poses, [event(8.2, 'session_end')])
        self.assertEqual(len(r['stuck_spans']), 1)
        s = r['stuck_spans'][0]
        self.assertEqual(s['start_t'], 2.0); self.assertEqual(s['end_t'], 6.0)
        self.assertEqual(s['room'], 2); self.assertGreaterEqual(s['end_t'] - s['start_t'], 2.0)

    def test_no_stuck_when_moving(self):
        r = self.run_score(header(), walk(30), [event(6.0, 'session_end')])
        self.assertEqual(r['stuck_spans'], [])

    def test_stuck_ignored_after_completion(self):
        poses = [pose(i, i * 2.0 if i <= 5 else 10.0) for i in range(40)]
        evs = [event(1.0, 'task_complete'), event(8.0, 'session_end')]
        r = self.run_score(header(), poses, evs)
        self.assertEqual(r['stuck_spans'], [])

    # ---------- 방 ----------
    def test_room_null_and_coverage(self):
        poses = [pose(0, 0, room=0), pose(1, 2, room=None), pose(2, 4, room=2), pose(3, 6, room=None), pose(4, 8, room=0)]
        r = self.run_score(header(), poses, [event(1.0, 'session_end')])
        self.assertEqual(r['rooms_visited'], [0, 2])
        self.assertAlmostEqual(r['coverage'], 0.5)

    # ---------- 잘림 ----------
    def test_truncated_last_line_ignored(self):
        p = self.write([header(), *walk(5), event(1.0, 'session_end')], tail='{"type":"pose","qpc":99999999,"t":9')
        h, poses, evs = oa.load(p)
        self.assertEqual(len(poses), 5)
        self.assertTrue(oa.score(h, poses, evs)['truncated'])

    def test_missing_session_end_is_truncated(self):
        r = self.run_score(header(), walk(5), [])
        self.assertTrue(r['truncated'])

    # ---------- 오류 ----------
    def test_empty_file(self):
        p = Path(self._tmp.name) / 'e.jsonl'; p.write_text('', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, '비어'): oa.load(p)

    def test_first_line_not_header(self):
        with self.assertRaisesRegex(ValueError, 'header'): oa.load(self.write([walk(1)[0]]))

    def test_header_missing_key(self):
        h = header(); del h['map_hash']
        with self.assertRaisesRegex(ValueError, 'map_hash'): oa.load(self.write([h]))

    def test_bad_json_in_middle_reports_line(self):
        p = Path(self._tmp.name) / 'b.jsonl'
        p.write_text(json.dumps(header()) + '\n' + json.dumps(walk(1)[0]) + '\n{broken\n' + json.dumps(event(1.0, 'session_end')) + '\n', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, '3번째 줄'): oa.load(p)

    def test_qpc_backwards(self):
        poses = walk(3); poses[2]['qpc'] = 1
        with self.assertRaisesRegex(ValueError, 'qpc'): oa.load(self.write([header(), *poses]))

    # ---------- 시계 ----------
    def test_clock_from_header(self):
        evs = [event(0.5, 'terminal_on'), event(1.0, 'session_end')]
        r = self.run_score(header(clock='qpc_raw', qpc_freq=10000000), walk(3), evs)
        self.assertEqual(r['clock'], 'qpc_raw')
        self.assertEqual(r['first_event_qpc'], 5000000); self.assertEqual(r['last_event_qpc'], 10000000)

    def test_old_header_without_clock_is_stopwatch(self):
        h = header(); self.assertNotIn('clock', h)
        r = self.run_score(h, walk(3), [event(0.5, 'session_end')])
        self.assertEqual(r['clock'], 'stopwatch')
        self.assertEqual(r['inputs'], 0); self.assertEqual(r['bugs_unplaced'], [])

    def test_no_events_qpc_none(self):
        r = self.run_score(header(), walk(3), [])
        self.assertIsNone(r['first_event_qpc']); self.assertIsNone(r['last_event_qpc'])

    def test_qpc_to_ns(self):
        h = header(qpc_freq=10000000)
        self.assertEqual(oa.qpc_to_ns(33641667, h), 3364166700)
        self.assertEqual(oa.qpc_to_ns(0, h), 0)
        # 큰 원시 값도 정수로 정확히 변환한다
        self.assertEqual(oa.qpc_to_ns(123456789012345, h), 12345678901234500)
        self.assertEqual(oa.qpc_to_ns(3, header(qpc_freq=3)), 1000000000)
        with self.assertRaises(ValueError): oa.qpc_to_ns(1, header(qpc_freq=0))

    # ---------- 입력 ----------
    def input_events(self):
        return [event(0.30, 'input', key='w', down=True), event(0.40, 'input', mouse=[12, -3]),
                event(0.90, 'input', key='w', down=False), event(1.0, 'session_end')]

    def test_inputs_counted_by_default(self):
        r = self.run_score(header(clock='qpc_raw'), walk(3), self.input_events())
        self.assertEqual(r['inputs'], 3)
        self.assertNotIn('input_events', r)

    def test_inputs_listed_on_request(self):
        r = self.run_score(header(clock='qpc_raw'), walk(3), self.input_events(), include_inputs=True)
        lst = r['input_events']
        self.assertEqual(len(lst), 3)
        self.assertEqual(lst[0], {'t': 0.3, 'qpc': int(0.3 * 1e7), 'key': 'w', 'down': True})
        self.assertEqual(lst[1], {'t': 0.4, 'qpc': int(0.4 * 1e7), 'mouse': [12, -3]})
        self.assertEqual(lst[2]['down'], False)

    def test_input_does_not_affect_other_metrics(self):
        base = self.run_score(header(), walk(6), [event(1.0, 'task_complete'), event(1.1, 'session_end')])
        with_in = self.run_score(header(), walk(6), [event(0.2, 'input', key='e', down=True), event(1.0, 'task_complete'), event(1.1, 'session_end')])
        for k in ('completed', 'time_to_complete_s', 'path_length_m', 'spl', 'bug_triggers', 'bugs_not_encountered'):
            self.assertEqual(base[k], with_in[k])

    # ---------- 배치되지 않은 버그 ----------
    def test_bug_unplaced_separated(self):
        evs = [event(0.0, 'bug_unplaced', bug='B07'), event(1.5, 'bug_trigger', bug='B04', ms=800), event(4.0, 'session_end')]
        r = self.run_score(header(bugs=['B04', 'B07', 'B09']), walk(3), evs)
        self.assertEqual(r['bugs_unplaced'], ['B07'])
        self.assertEqual(r['bugs_not_encountered'], ['B09'])
        self.assertEqual(r['bugs_enabled'], ['B04', 'B07', 'B09'])
        self.assertEqual(r['bugs_triggered'], ['B04'])

    def test_bug_trigger_without_t(self):
        evs = [{'type': 'event', 'qpc': 5, 'name': 'bug_trigger', 'detail': {'bug': 'B04'}},
               event(2.0, 'bug_trigger', bug='B04'), event(3.0, 'session_end')]
        r = self.run_score(header(), walk(3), evs)
        self.assertEqual(r['bug_triggers'], [{'bug': 'B04', 'count': 2, 'first_t': 2.0}])
        r = self.run_score(header(), walk(3), [evs[0], event(3.0, 'session_end')])
        self.assertEqual(r['bug_triggers'], [{'bug': 'B04', 'count': 1, 'first_t': None}])

    # ---------- CLI ----------
    def cli(self, *args):
        return subprocess.run([sys.executable, '-m', 'agent.eval.oracle_arena', *args], cwd=QA_DIR, capture_output=True, text=True, encoding='utf-8')

    def test_cli_exit_2_on_malformed(self):
        p = Path(self._tmp.name) / 'e.jsonl'; p.write_text('', encoding='utf-8')
        res = self.cli(str(p))
        self.assertEqual(res.returncode, 2); self.assertIn('비어', res.stderr)

    def test_cli_prints_and_writes(self):
        p = self.write([header(), *walk(5), event(1.0, 'session_end')])
        out = Path(self._tmp.name) / 'result.json'
        res = self.cli(str(p), '--out', str(out))
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(json.loads(res.stdout)['seed'], 7)
        self.assertEqual(json.loads(out.read_text(encoding='utf-8'))['map_hash'], 'abc')

    def test_cli_inputs_flag(self):
        p = self.write([header(), *walk(3), *self.input_events()])
        plain = json.loads(self.cli(str(p)).stdout)
        self.assertEqual(plain['inputs'], 3); self.assertNotIn('input_events', plain)
        listed = json.loads(self.cli(str(p), '--inputs').stdout)
        self.assertEqual(len(listed['input_events']), 3)

if __name__ == '__main__':
    unittest.main()
