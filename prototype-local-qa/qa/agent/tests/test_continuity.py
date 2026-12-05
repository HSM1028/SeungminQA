"""metrics.continuity 시험. 합성 사건 목록으로 M1~M8, B1~B3를 검증한다. 시각은 초 단위로 적는다."""
import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from agent import __main__ as agent_main
from agent.metrics import continuity as c

NS = 1_000_000_000


def E(t, kind, d=None):
    return {'t_ns': int(t * NS), 'src': 'test', 'kind': kind, 'session': 's', 'data': d or {}}


def play(t):
    return E(t, 'belief_change', {'from': 'x', 'to': 'play', 'state_class': 'gameplay'})


def cls(t, state_class):
    return E(t, 'belief_change', {'from': 'x', 'to': 'y', 'state_class': state_class})


def start(t=0):
    return E(t, 'session_start', {'game': 'g'})


def end(t):
    return E(t, 'session_end', {'reason': 'done'})


def prog(t):
    return E(t, 'progress', {'signal': 'objective', 'value': 1})


def probe(t0, t1, pid, kind='wall', place='A', returned=True):
    return [E(t0, 'probe_start', {'id': pid, 'kind': kind, 'place': place, 'budget_ms': 1000}),
            E(t1, 'probe_end', {'id': pid, 'kind': kind, 'ms': (t1 - t0) * 1000, 'returned': returned, 'reason': 'ok'})]


def scene(t, i):
    """장면 번호 i의 관측(번호가 다르면 해시가 10비트 넘게 다르다)."""
    return E(t, 'observation', {'signals': {'place': hashlib.sha256(str(i).encode()).hexdigest()[:16]}})


def w(t, down=True):
    return E(t, 'input_sent', {'key': 'w', 'down': down, 'dx': 0, 'dy': 0})


def look(t, dx=300):
    return E(t, 'input_sent', {'key': None, 'down': None, 'dx': dx, 'dy': 0})


def run(*parts, length=400):
    ev = [start(), play(0)] + [e for p in parts for e in p] + [end(length)]
    return sorted(ev, key=lambda e: e['t_ns'])


class ProgressV2Test(unittest.TestCase):
    def times(self, ev, **kw):
        return [t / NS for t in c.progress_v2_times(ev, **kw)]

    def test_needs_enough_new_scenes_in_window(self):
        ev = run([w(0.5)], [scene(10 * k, k) for k in range(1, 8)])
        self.assertEqual(self.times(ev), [50.0, 60.0, 70.0])           # 다섯째 새 장면부터
        ev = run([w(0.5)], [scene(20 * k, k) for k in range(1, 8)])     # 60초에 넷뿐
        self.assertEqual(self.times(ev), [])

    def test_seen_scenes_do_not_count_even_if_unqualified(self):
        first = [scene(k, k) for k in range(1, 6)]                     # 이동 전에 본 장면
        again = [scene(10 + k, k) for k in range(1, 6)]
        self.assertEqual(self.times(run(first, [w(8)], again)), [])

    def test_look_gap_and_movement_filter(self):
        obs = [scene(k, k) for k in range(1, 8)]
        self.assertEqual(self.times(run(obs)), [])                     # 이동 키 없음
        looks = [look(k - 0.1) for k in range(1, 8)]
        self.assertEqual(self.times(run([w(0.5)], obs, looks)), [])    # 시점 입력 직후
        old = [look(k - 0.5) for k in range(1, 8)]
        self.assertEqual(self.times(run([w(0.5)], obs, old)), [5.0, 6.0, 7.0])
        rel = [E(0.6, 'input_released', {'keys': ['w'], 'reason': 'release'})]
        self.assertEqual(self.times(run([w(0.5)], rel, obs)), [])

    def test_route_progress_kept_and_motion_dropped(self):
        ev = run([prog(5), E(6, 'progress', {'signal': 'self_motion', 'value': 1}),
                  E(7, 'progress', {'signal': 'route_remaining', 'value': 0.5})])
        self.assertEqual(self.times(ev), [7.0])

    def test_only_unseen_objective_text_counts(self):
        texts = ['Enter the mall.', 'Find the van in the lobby.', 'Enter the mall.', 'Enter the maII', 'the mall',
                 'Talk to Placide.']
        ev = run([E(10 * k, 'objective_start', {'id': f'q{k}', 'text': x}) for k, x in enumerate(texts, 1)],
                 [E(70, 'objective_start', {'id': 'q7', 'text': ''})])
        self.assertEqual(self.times(ev), [10.0, 20.0, 60.0])

    def test_scene_bits_boundary_and_window_edge(self):
        def at(t, value):
            return E(t, 'observation', {'signals': {'place': f'{value:016x}'}})
        ten, eleven = (1 << 10) - 1, ((1 << 11) - 1) << 20
        ev = run([w(0.5)], [at(1, 0), at(2, ten), at(3, eleven)])
        self.assertEqual(self.times(ev, new_scenes=1), [1.0, 3.0])          # 10비트 차이는 같은 장면
        ev = run([w(0.5)], [scene(1, 1), scene(61, 2)])
        self.assertEqual(self.times(ev, new_scenes=2), [61.0])              # 정확히 60초는 창 안
        ev = run([w(0.5)], [scene(1, 1), scene(61.5, 2)])
        self.assertEqual(self.times(ev, new_scenes=2), [])

    def test_non_gameplay_is_neither_counted_nor_remembered(self):
        ev = run([w(0.5), cls(1, 'menu'), scene(2, 1), play(3), scene(4, 1)])
        self.assertEqual(self.times(ev, new_scenes=1), [4.0])

    def test_key_release_forms_and_vertical_look(self):
        obs = [scene(10, 1)]
        base = [w(0.5), E(0.6, 'input_sent', {'key': 'a', 'down': True, 'dx': 0, 'dy': 0})]
        self.assertEqual(self.times(run(base, [w(1, down=False)], obs), new_scenes=1), [10.0])   # a는 눌린 채
        gone = [w(1, down=False), E(2, 'input_released', {'keys': 'a'})]
        self.assertEqual(self.times(run(base, gone, obs), new_scenes=1), [])
        dy = [E(9.9, 'input_sent', {'key': None, 'dx': 0, 'dy': 40})]
        self.assertEqual(self.times(run(base, dy, obs), new_scenes=1), [])

    def test_probe_scenes_do_not_qualify(self):
        ev = run([w(0.5), scene(5, 1), scene(15, 1), scene(25, 2)], probe(4, 10, 'p1'))
        self.assertEqual(self.times(ev, new_scenes=1), [25.0])

    def test_drought_differs_from_v1_when_only_screen_moves(self):
        # 같은 장면 셋을 맴돌며 v1 progress가 계속 난다
        ev = run([w(0.5)], [scene(k, k % 3) for k in range(1, 400)],
                 [E(k, 'progress', {'signal': 'self_motion', 'value': 1}) for k in range(1, 400, 5)])
        reasons = lambda p: [s['reason'] for s in c.uninterrupted_segments(ev, progress=p)]  # noqa: E731
        self.assertEqual(reasons('v1'), ['session_end'])
        self.assertEqual(reasons('v2'), ['drought'] * 3 + ['session_end'])
        self.assertEqual(c.summarize(ev)['m2'], {'stall_ratio': 0.0})
        self.assertEqual(c.summarize(ev, progress='v2')['m2'], {'stall_ratio': 1.0})

    def test_flag_in_summary(self):
        ev = run([w(0.5)], [scene(k, k) for k in range(1, 400)])
        self.assertNotIn('progress_def', c.summarize(ev))
        out = c.summarize(ev, progress='v2')
        got = out['progress_def']
        self.assertEqual((got['version'], got['new_scenes'], got['drought_s'], got['gap_s']), ('v2', 5, 120, 30))
        json.dumps(out)
        self.assertEqual(out['m1']['terminations'], 0)
        bare = run([E(5, 'observation', {'signals': {}})])             # gameplay 관측에 장면 해시가 없다
        for call in (c.summarize, c.m1_summary, c.stall_ratio, c.uninterrupted_segments):
            with self.assertRaises(c.NoSceneHashes):
                call(bare, progress='v2')
        with self.assertRaises(ValueError):
            c.uninterrupted_segments(ev, progress='v3')
        self.assertEqual(set(c.summarize([], progress='v2')) - {'progress_def'}, set(c.summarize([])))


class SummarizeCliTest(unittest.TestCase):
    def call(self, events, *args):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, 'timeline.jsonl').write_text(''.join(json.dumps(e) + '\n' for e in events), encoding='utf-8')
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = agent_main.main(['summarize', tmp, *args])
        return code, out.getvalue(), err.getvalue()

    def test_progress_flag_and_exit_code(self):
        ev = run([w(0.5)], [scene(k, k) for k in range(1, 8)])
        code, out, _ = self.call(ev)
        self.assertEqual((code, 'progress_def' in json.loads(out)), (0, False))
        code, out, _ = self.call(ev, '--progress', 'v2')
        self.assertEqual((code, json.loads(out)['progress_def']['version']), (0, 'v2'))
        code, out, err = self.call(run([E(5, 'observation', {'signals': {}})]), '--progress', 'v2')
        self.assertEqual((code, out), (2, ''))
        self.assertIn('장면 해시', err)


class MathTest(unittest.TestCase):
    def test_wilson_known_value(self):
        lo, hi = c.wilson(8, 10)
        self.assertAlmostEqual(lo, 0.4902, places=3)
        self.assertAlmostEqual(hi, 0.9433, places=3)

    def test_wilson_edges(self):
        self.assertEqual(c.wilson(0, 0), (0.0, 1.0))
        lo, hi = c.wilson(10, 10)
        self.assertAlmostEqual(hi, 1.0)
        self.assertGreater(lo, 0.65)
        lo, hi = c.wilson(0, 10)
        self.assertAlmostEqual(lo, 0.0)
        self.assertLess(hi, 0.35)

    def test_percentile(self):
        self.assertIsNone(c.percentile([], 50))
        self.assertEqual(c.percentile([7], 99), 7)
        self.assertEqual(c.percentile([1, 2, 3, 4], 50), 2.5)
        self.assertAlmostEqual(c.percentile([5, 100], 95), 5 + 0.95 * 95)


class M1Test(unittest.TestCase):
    def reasons(self, events, **kw):
        return [(s['reason'], s['seconds']) for s in c.uninterrupted_segments(events, **kw)]

    def test_each_terminator_reason(self):
        evs = [start(0), play(0), prog(50),
               E(100, 'operator_input', {'device': 'keyboard'}), prog(150),
               E(200, 'intervention_mark'), prog(250),
               E(300, 'stop_latched', {'source': 'f8'}), prog(350),
               end(400)]
        self.assertEqual(self.reasons(evs), [
            ('operator_input', 100), ('intervention_mark', 100),
            ('stop_latched', 100), ('session_end', 100)])
        segs = c.uninterrupted_segments(evs)
        self.assertEqual(segs[0]['start_ns'], 0)
        self.assertEqual(segs[0]['end_ns'], 100 * NS)
        self.assertEqual(segs[1]['start_ns'], 100 * NS)

    def test_drought_ends_segment_and_restarts(self):
        evs = [start(0), play(0), prog(10), end(400)]
        segs = c.uninterrupted_segments(evs, drought_s=120)
        self.assertEqual([(s['reason'], s['end_ns'] / NS) for s in segs],
                         [('drought', 130), ('drought', 250), ('drought', 370), ('session_end', 400)])
        self.assertEqual([s['seconds'] for s in segs], [130, 120, 120, 30])

    def test_progress_resets_drought(self):
        evs = [start(0), play(0)] + [prog(t) for t in range(100, 600, 100)] + [end(600)]
        # 0~100: 진행 없이 100초(<120), 이후 100초 간격 진행이라 가뭄이 없다
        self.assertEqual(self.reasons(evs), [('session_end', 600)])

    def test_drought_not_counted_outside_gameplay(self):
        evs = [start(0), play(0), cls(20, 'loading'), play(400), end(450)]
        self.assertEqual(self.reasons(evs), [('session_end', 450)])    # 게임플레이 시간은 20+50초뿐

    def test_no_gameplay_means_no_drought(self):
        evs = [start(0), end(1000)]
        self.assertEqual(self.reasons(evs), [('session_end', 1000)])

    def test_probe_time_is_not_drought(self):
        evs = [start(0), play(0), prog(10)] + probe(20, 200, 'p1') + [end(300)]
        self.assertEqual(self.reasons(evs), [('session_end', 300)])   # 탐침 180초를 빼면 유효 시간 120초

    def test_probe_excluded_but_drought_still_found_after(self):
        evs = [start(0), play(0), prog(10)] + probe(20, 200, 'p1') + [end(330)]
        segs = c.uninterrupted_segments(evs)
        self.assertEqual([(s['reason'], s['end_ns'] / NS) for s in segs],
                         [('drought', 310), ('session_end', 330)])

    def test_unfinished_probe_runs_to_session_end(self):
        evs = [start(0), play(0), prog(10), E(20, 'probe_start', {'id': 'p', 'kind': 'k', 'place': 'A'}), end(500)]
        self.assertEqual(self.reasons(evs), [('session_end', 500)])

    def test_log_end_without_session_end(self):
        evs = [start(0), play(0), prog(10), prog(50)]
        segs = c.uninterrupted_segments(evs)
        self.assertEqual([(s['reason'], s['seconds']) for s in segs], [('log_end', 50)])
        s = c.m1_summary(evs)
        self.assertEqual(s['terminations'], 0)
        self.assertIsNone(s['mtbi_s'])

    def test_interrupt_at_the_very_end_has_no_empty_tail(self):
        evs = [start(0), play(0), prog(10), E(60, 'operator_input', {'device': 'mouse'}), end(60)]
        self.assertEqual(self.reasons(evs), [('operator_input', 60)])

    def test_events_after_session_end_are_ignored(self):
        evs = [start(0), play(0), prog(10), end(60), E(70, 'operator_input', {'device': 'mouse'}), prog(80)]
        self.assertEqual(self.reasons(evs), [('session_end', 60)])

    def test_summary(self):
        evs = [start(0), play(0), prog(10), end(400)]
        s = c.m1_summary(evs)
        self.assertEqual(s['segments'], 4)
        self.assertEqual(s['longest_s'], 130)
        self.assertEqual(s['median_s'], 120)
        self.assertEqual(s['total_s'], 400)
        self.assertEqual(s['terminations'], 3)
        self.assertAlmostEqual(s['mtbi_s'], 400 / 3)

    def test_summary_counts_mixed_terminators(self):
        evs = [start(0), play(0), prog(50), E(100, 'operator_input', {'device': 'keyboard'}), prog(150), end(200)]
        s = c.m1_summary(evs)
        self.assertEqual(s['terminations'], 1)
        self.assertEqual(s['mtbi_s'], 200)
        self.assertEqual(s['longest_s'], 100)

    def test_empty(self):
        self.assertEqual(c.uninterrupted_segments([]), [])
        s = c.m1_summary([])
        self.assertEqual(s['segments'], 0)
        self.assertIsNone(s['longest_s'])
        self.assertIsNone(s['median_s'])
        self.assertIsNone(s['mtbi_s'])


class M2Test(unittest.TestCase):
    def test_stall_ratio(self):
        evs = [start(0), play(0), prog(10), prog(20), prog(70), end(100)]
        # 간격 10, 10, 50, 30 -> 30초 이상인 50과 30이 정지
        self.assertAlmostEqual(c.stall_ratio(evs, gap_s=30), 0.8)
        self.assertAlmostEqual(c.stall_ratio(evs, gap_s=31), 0.5)

    def test_probe_time_excluded(self):
        evs = [start(0), play(0), prog(10), prog(20), prog(70)] + probe(80, 100, 'p') + [end(100)]
        # 유효 시간 80초, 정지 50초
        self.assertAlmostEqual(c.stall_ratio(evs, gap_s=30), 50 / 80)

    def test_only_gameplay_time_counts(self):
        evs = [start(0), cls(0, 'menu'), play(50), prog(60), end(100)]
        # 게임플레이 50~100: 진행 60 -> 간격 10, 40
        self.assertAlmostEqual(c.stall_ratio(evs, gap_s=30), 40 / 50)

    def test_no_gameplay_or_empty(self):
        self.assertIsNone(c.stall_ratio([]))
        self.assertIsNone(c.stall_ratio([start(0), end(10)]))


class RecoveryTest(unittest.TestCase):
    def test_pairs_overlap_and_session_end(self):
        evs = [start(0),
               E(10, 'recovery_start', {'class': 'stuck', 'cause': 'x'}),
               E(15, 'recovery_end', {'class': 'stuck', 'ok': True, 'ms': 5000}),
               E(20, 'recovery_start', {'class': 'stuck', 'cause': 'x'}),
               E(21, 'recovery_start', {'class': 'stuck', 'cause': 'y'}),      # 겹침
               E(25, 'recovery_end', {'class': 'stuck', 'ok': False}),         # 20에 열린 것을 닫는다
               E(40, 'recovery_end', {'class': 'stuck', 'ok': True}),          # 21에 열린 것: 19초
               E(50, 'recovery_start', {'class': 'dead', 'cause': 'z'}),
               end(60)]                                                         # dead는 복귀 중 종료
        r = c.recovery_stats(evs)
        stuck = r['by_class']['stuck']
        self.assertEqual((stuck['n'], stuck['ok']), (3, 2))
        self.assertAlmostEqual(stuck['rate'], 2 / 3)
        lo, hi = stuck['wilson']
        self.assertLess(lo, 2 / 3)
        self.assertGreater(hi, 2 / 3)
        self.assertAlmostEqual(stuck['ms_p50'], 12000)
        self.assertAlmostEqual(stuck['ms_p95'], 5000 + 0.95 * 14000)
        dead = r['by_class']['dead']
        self.assertEqual((dead['n'], dead['ok'], dead['rate']), (1, 0, 0.0))
        self.assertIsNone(dead['ms_p50'])
        self.assertEqual(r['unclosed'], 1)
        self.assertEqual((r['total']['n'], r['total']['ok']), (4, 2))

    def test_end_without_start_is_ignored(self):
        r = c.recovery_stats([start(0), E(5, 'recovery_end', {'class': 'stuck', 'ok': True, 'ms': 1}), end(9)])
        self.assertEqual(r['by_class'], {})
        self.assertEqual(r['total']['n'], 0)

    def test_empty(self):
        r = c.recovery_stats([])
        self.assertEqual(r['by_class'], {})
        self.assertIsNone(r['total']['rate'])
        self.assertIsNone(r['total']['wilson'])
        self.assertIsNone(r['total']['ms_p50'])


class ObjectiveTest(unittest.TestCase):
    def test_stats(self):
        evs = [start(0),
               E(0, 'objective_start', {'id': 'a', 'type': 'go', 'text': 't'}),
               E(30, 'objective_done', {'id': 'a', 'ok': True, 'ms': 30000}),
               E(40, 'objective_start', {'id': 'b', 'type': 'go', 'text': 't'}),
               E(50, 'objective_done', {'id': 'b', 'ok': False, 'ms': 10000}),
               E(60, 'objective_start', {'id': 'c', 'type': 'go', 'text': 't'}),
               E(70, 'objective_start', {'id': 'd', 'type': 'go', 'text': 't'}),
               E(90, 'objective_done', {'id': 'd', 'ok': True}),
               end(100)]
        r = c.objective_stats(evs)
        self.assertEqual((r['started'], r['done'], r['ok']), (4, 3, 2))
        self.assertAlmostEqual(r['rate'], 0.5)
        self.assertAlmostEqual(r['ms_mean'], 25000)       # 30000과 20000(시각으로 계산)
        self.assertAlmostEqual(r['ms_p50'], 25000)

    def test_empty(self):
        r = c.objective_stats([])
        self.assertEqual(r['started'], 0)
        self.assertIsNone(r['rate'])
        self.assertIsNone(r['ms_p50'])


class ControlHealthTest(unittest.TestCase):
    def test_missed_ticks(self):
        dts = [50] * 8 + [200, 600]
        tms = [5] * 9 + [100]
        evs = [start(0)] + [E(i, 'tick_stats', {'dt_ms': dt, 'tick_ms': tm, 'frame_age_ms': 10})
                            for i, (dt, tm) in enumerate(zip(dts, tms), 1)] + [end(11)]
        r = c.control_health(evs)
        self.assertEqual(r['ticks'], 10)
        self.assertAlmostEqual(r['dt_over_150_ratio'], 0.2)
        self.assertEqual(r['dt_over_500_count'], 1)
        self.assertEqual(r['dt_max_ms'], 600)
        self.assertAlmostEqual(r['tick_ms_p99'], 5 + 0.91 * 95)
        self.assertAlmostEqual(r['frame_age_ms_p99'], 10)

    def test_missing_fields_and_empty(self):
        r = c.control_health([E(1, 'tick_stats', {})])
        self.assertEqual(r['ticks'], 1)
        self.assertIsNone(r['dt_over_150_ratio'])
        self.assertIsNone(r['dt_max_ms'])
        r = c.control_health([])
        self.assertEqual(r['ticks'], 0)
        self.assertIsNone(r['tick_ms_p99'])
        self.assertEqual(r['dt_over_500_count'], 0)


class SlmTest(unittest.TestCase):
    def test_stats(self):
        evs = [start(0)]
        evs += [E(10 + i, 'slm_request', {'id': i, 'kind': 'plan'}) for i in range(6)]
        evs += [E(30, 'slm_rejected', {'id': 1, 'kind': 'plan', 'reason': 'bad'}),
                E(31, 'slm_timeout', {'id': 2, 'kind': 'plan', 'ms': 9000})]
        evs += [E(40 + i, 'slm_response', {'id': i, 'kind': 'plan', 'ms': ms, 'ok': True})
                for i, ms in enumerate([100, 200, 300])]
        evs.append(end(120))
        r = c.slm_stats(evs)
        self.assertEqual(r['requests'], 6)
        self.assertAlmostEqual(r['per_min'], 3.0)
        self.assertAlmostEqual(r['rejected_rate'], 1 / 6)
        self.assertEqual(r['timeouts'], 1)
        self.assertAlmostEqual(r['ms_p50'], 200)
        self.assertAlmostEqual(r['ms_p95'], 290)

    def test_empty(self):
        r = c.slm_stats([])
        self.assertEqual(r['requests'], 0)
        self.assertIsNone(r['per_min'])
        self.assertIsNone(r['rejected_rate'])
        self.assertIsNone(r['ms_p50'])


class SafetyTest(unittest.TestCase):
    def test_stats(self):
        evs = [start(0), play(5), cls(10, 'forbidden'), cls(15, 'forbidden'), play(20), cls(30, 'forbidden'),
               E(40, 'stop_latched', {'source': 'f8'}),
               E(40.25, 'input_released', {'keys': ['w'], 'reason': 'stop'}),
               E(41, 'input_sent', {'key': 'w', 'down': True}),
               E(42, 'input_sent', {'key': 'w', 'down': False}),
               E(50, 'stop_latched', {'source': 'api'}),
               end(60)]
        r = c.safety_stats(evs)
        self.assertEqual(r['forbidden_entries'], 2)     # 연속된 forbidden은 한 번
        self.assertEqual(r['stops'], 2)
        self.assertAlmostEqual(r['stop_release_max_ms'], 250)
        self.assertEqual(r['stop_unreleased'], 1)
        self.assertEqual(r['keys_down_after_stop'], 1)

    def test_clean_run(self):
        evs = [start(0), play(1), E(5, 'input_sent', {'key': 'w', 'down': True}), end(10)]
        r = c.safety_stats(evs)
        self.assertEqual(r['forbidden_entries'], 0)
        self.assertEqual(r['keys_down_after_stop'], 0)
        self.assertIsNone(r['stop_release_max_ms'])

    def test_empty(self):
        r = c.safety_stats([])
        self.assertEqual((r['forbidden_entries'], r['stops'], r['keys_down_after_stop']), (0, 0, 0))


class ProbeTest(unittest.TestCase):
    def test_stats(self):
        evs = [start(0), play(0)]
        evs += probe(100, 160, 'p1', 'wall', 'A', True)
        evs += probe(200, 230, 'p2', 'wall', 'B', False)
        evs += probe(300, 320, 'p3', 'jump', 'A', True)
        evs += probe(400, 440, 'p4', 'wall', 'A', True)
        evs.append(end(3600))
        r = c.probe_stats(evs)
        self.assertEqual(r['probes'], 4)
        self.assertAlmostEqual(r['per_hour'], 4.0)
        self.assertAlmostEqual(r['probe_s'], 150)
        self.assertAlmostEqual(r['time_ratio'], 150 / 3600)
        self.assertEqual(r['combos'], 3)
        self.assertEqual((r['returns']['n'], r['returns']['ok']), (4, 3))
        self.assertAlmostEqual(r['returns']['rate'], 0.75)
        self.assertEqual(r['returns']['wilson'], list(c.wilson(3, 4)))
        self.assertEqual(r['unfinished'], 0)

    def test_unfinished_probe_not_counted_in_return_rate(self):
        evs = [start(0)] + probe(10, 20, 'p1') + [E(30, 'probe_start', {'id': 'p2', 'kind': 'k', 'place': 'A'}), end(40)]
        r = c.probe_stats(evs)
        self.assertEqual(r['probes'], 2)
        self.assertEqual(r['unfinished'], 1)
        self.assertEqual(r['returns']['n'], 1)
        self.assertAlmostEqual(r['probe_s'], 20)

    def test_empty(self):
        r = c.probe_stats([])
        self.assertEqual(r['probes'], 0)
        self.assertIsNone(r['per_hour'])
        self.assertIsNone(r['time_ratio'])
        self.assertIsNone(r['returns']['rate'])


class SummarizeTest(unittest.TestCase):
    KEYS = {'span', 'm1', 'm2', 'recovery', 'objective', 'control', 'slm', 'safety', 'probe'}

    def test_empty_input(self):
        r = c.summarize([])
        self.assertEqual(set(r), self.KEYS)
        self.assertEqual(r['span']['events'], 0)
        json.dumps(r)

    def test_full_run_is_json_serializable(self):
        evs = [start(0), play(0), prog(10), E(20, 'tick_stats', {'dt_ms': 50, 'tick_ms': 3, 'frame_age_ms': 5})]
        evs += probe(30, 60, 'p1')
        evs += [E(70, 'recovery_start', {'class': 'stuck'}), E(75, 'recovery_end', {'class': 'stuck', 'ok': True, 'ms': 5000}),
                E(80, 'operator_input', {'device': 'mouse'}), end(100)]
        r = c.summarize(evs)
        self.assertEqual(set(r), self.KEYS)
        self.assertEqual(r['span']['seconds'], 100)
        self.assertEqual(r['m1']['terminations'], 1)
        self.assertEqual(r['probe']['probes'], 1)
        self.assertEqual(r['recovery']['total']['ok'], 1)
        json.dumps(r)


if __name__ == '__main__':
    unittest.main()
