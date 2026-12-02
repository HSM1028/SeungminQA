"""W13 안전 실측 스크립트의 순수 계산 시험. Win32·창·프로세스·SendInput은 쓰지 않는다."""
import contextlib
import io
import subprocess
import sys
import unittest
from pathlib import Path

from agent.spikes import safety_bench as sb

MS = 1_000_000


def f8_trial(i=0, held='ctrl', down=1_000 * MS, hook=2, latch=6, keyup=9, gaks=10, source='f8', recv=8,
             seen=1, released=7):
    """F8 주입(down) 뒤 hook/latch/keyup/gaks/seen/recv가 ms 단위 오프셋."""
    stop = None if source is None else {'source': source, 'hook_ns': None if hook is None else down + hook * MS,
                                        'proc_ns': down + latch * MS, 'recv_ns': down + recv * MS}
    return {
        'i': i, 'held_key': held, 'f8_ms': 50.0, 'f8_down_ns': down, 'f8_up_ns': down + 50 * MS,
        'f8_seen_ns': down + seen * MS, 'stop': stop,
        'released_proc_ns': None if released is None else down + released * MS,
        'keyup_hook_ns': None if keyup is None else down + keyup * MS,
        'keyup_gaks_ns': None if gaks is None else down + gaks * MS,
    }


class TestImport(unittest.TestCase):
    def test_import_starts_nothing(self):
        # 새 인터프리터에서 import만 하고 스레드가 늘지 않았는지 본다(다른 시험이 남긴 스레드에 흔들리지 않게)
        code = 'import threading, agent.spikes.safety_bench as m; print(threading.active_count(), callable(m.main))'
        out = subprocess.run([sys.executable, '-c', code], cwd=str(Path(__file__).resolve().parents[2]),
                             capture_output=True, text=True, timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout.split(), ['1', 'True'])


class TestPercentiles(unittest.TestCase):
    def test_nearest_rank(self):
        p = sb.percentiles(range(1, 101))
        self.assertEqual((p['n'], p['min'], p['p50'], p['p95'], p['p99'], p['max']), (100, 1, 50, 95, 99, 100))
        self.assertAlmostEqual(p['mean'], 50.5)

    def test_small_sets_and_none(self):
        self.assertEqual(sb.percentiles([5.0])['p99'], 5.0)
        p = sb.percentiles([3, None, 1, 2])
        self.assertEqual((p['n'], p['p50'], p['p99']), (3, 2, 3))      # 3개의 p99는 최댓값
        self.assertEqual(sb.percentiles([7] * 7, qs=(10,))['p10'], 7)

    def test_empty_gives_none(self):
        p = sb.percentiles([])
        self.assertEqual(p['n'], 0)
        self.assertIsNone(p['p99'])
        self.assertIsNone(p['max'])

    def test_float_edge_does_not_round_up(self):
        values = list(range(1, 101))                                   # 7/100*100가 7.000000000000001인 경우
        self.assertEqual(sb.percentiles(values, qs=(7,))['p7'], 7)


class TestSmallHelpers(unittest.TestCase):
    def test_ms_between(self):
        self.assertEqual(sb.ms_between(1 * MS, 4 * MS), 3.0)
        self.assertEqual(sb.ms_between(4 * MS, 1 * MS), -3.0)
        self.assertIsNone(sb.ms_between(None, 1))
        self.assertIsNone(sb.ms_between(1, None))

    def test_key_vk(self):
        self.assertEqual(sb.key_vk('w'), 0x57)
        self.assertEqual(sb.key_vk('1'), 0x31)
        self.assertEqual(sb.key_vk('ctrl'), 0x11)
        self.assertEqual(sb.key_vk('left'), 0x25)
        self.assertEqual(sb.key_vk('f1'), 0x70)
        self.assertEqual(sb.key_vk('f12'), 0x7B)
        for bad in ('W', 'mouse_left', 'nokey', 'f13', ''):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    sb.key_vk(bad)

    def test_check_bench_key_refuses_what_the_core_refuses(self):
        self.assertEqual(sb.check_bench_key('ctrl'), 'ctrl')
        for bad in ('f8', 'f9', 'alt', 'escape', 'mouse_left', 'win', 'nokey'):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    sb.check_bench_key(bad)

    def test_first_key_event(self):
        ev = [(10, 0x11, 0x1d, True, True), (20, 0x77, 0x42, True, True), (30, 0x11, 0x1d, False, True),
              (40, 0x11, 0x1d, False, True)]
        self.assertEqual(sb.first_key_event(ev, 0x1d, True), 10)
        self.assertEqual(sb.first_key_event(ev, 0x1d, False), 30)
        self.assertEqual(sb.first_key_event(ev, 0x1d, False, after_ns=31), 40)
        self.assertEqual(sb.first_key_event(ev, 0x1d, False, start=3), 40)
        self.assertIsNone(sb.first_key_event(ev, 0x1d, False, after_ns=41))
        self.assertIsNone(sb.first_key_event(ev, 0x99, True))

    def test_first_transition(self):
        tr = [(5, False), (20, True), (45, False)]
        self.assertEqual(sb.first_transition(tr, True, 10), 20)
        self.assertEqual(sb.first_transition(tr, False, 10), 45)
        self.assertEqual(sb.first_transition(tr, False, 0), 5)
        self.assertIsNone(sb.first_transition(tr, True, 21))


class TestSelfcheck(unittest.TestCase):
    def test_gaks_reflects_injected(self):
        r = sb.selfcheck_summary(1, 2, 1, 2)
        self.assertTrue(r['hook_saw_injected'])
        self.assertTrue(r['gaks_reflects_injected'])

    def test_gaks_that_never_saw_the_key_is_unreliable(self):
        for gaks in ((None, None), (1, None), (None, 2)):
            with self.subTest(gaks=gaks):
                r = sb.selfcheck_summary(*gaks, 1, 2)
                self.assertFalse(r['gaks_reflects_injected'])
                self.assertIn('훅 시각만', r['note'])

    def test_no_hook_means_no_judgement(self):
        r = sb.selfcheck_summary(1, 2, None, 2)
        self.assertFalse(r['hook_saw_injected'])
        self.assertIsNone(r['gaks_reflects_injected'])


class TestF8(unittest.TestCase):
    def test_trial_metrics(self):
        m = sb.f8_trial_metrics(f8_trial())
        self.assertTrue(m['caught'])
        self.assertEqual(m['f8_to_hook_ms'], 2.0)
        self.assertEqual(m['f8_to_latch_ms'], 6.0)
        self.assertEqual(m['hook_to_latch_ms'], 4.0)
        self.assertEqual(m['latch_to_keyup_ms'], 3.0)
        self.assertEqual(m['f8_to_keyup_ms'], 9.0)
        self.assertEqual(m['latch_to_released_event_ms'], 1.0)
        self.assertEqual(m['ipc_ms'], 2.0)
        self.assertEqual(m['f8_seen_ms'], 1.0)
        self.assertEqual(m['keyup_gaks_minus_hook_ms'], 1.0)
        self.assertTrue(m['keyup_agree'])

    def test_trial_without_held_key_has_no_keyup_fields(self):
        m = sb.f8_trial_metrics(f8_trial(held=None, keyup=None, gaks=None, released=None))
        self.assertTrue(m['caught'])
        self.assertNotIn('f8_to_keyup_ms', m)

    def test_polling_fallback_has_no_hook_latency(self):
        m = sb.f8_trial_metrics(f8_trial(hook=None))
        self.assertTrue(m['caught'])
        self.assertIsNone(m['f8_to_hook_ms'])
        self.assertIsNone(m['hook_to_latch_ms'])
        self.assertEqual(m['f8_to_latch_ms'], 6.0)

    def test_miss_and_wrong_source(self):
        miss = sb.f8_trial_metrics(f8_trial(source=None, keyup=None, gaks=None))
        self.assertFalse(miss['caught'])
        self.assertIsNone(miss['f8_to_latch_ms'])
        other = sb.f8_trial_metrics(f8_trial(source='error'))
        self.assertFalse(other['caught'])
        self.assertEqual(other['source'], 'error')

    def test_gaks_disagreement_is_flagged(self):
        m = sb.f8_trial_metrics(f8_trial(keyup=9, gaks=30))
        self.assertFalse(m['keyup_agree'])
        m = sb.f8_trial_metrics(f8_trial(gaks=None))
        self.assertIsNone(m['keyup_agree'])

    def test_all_caught_passes(self):
        trials = [f8_trial(i, held='ctrl' if i % 2 == 0 else None, keyup=9 if i % 2 == 0 else None,
                           gaks=10 if i % 2 == 0 else None) for i in range(30)]
        s = sb.summarize_f8(trials)
        self.assertEqual((s['caught'], s['trials'], s['held_trials']), (30, 30, 15))
        self.assertEqual(s['verdicts'], {'f8_caught': 'PASS', 'f8_release': 'PASS'})
        self.assertEqual(s['f8_to_keyup_ms']['n'], 15)
        self.assertEqual(s['f8_to_keyup_ms']['max'], 9.0)
        self.assertEqual(s['f8_to_latch_ms']['n'], 30)
        self.assertEqual(s['gaks'], {**s['gaks'], 'compared': 15, 'agree': 15, 'missing': 0})
        self.assertEqual(s['missed'], [])

    def test_one_miss_fails(self):
        trials = [f8_trial(i) for i in range(29)] + [f8_trial(29, source=None, keyup=None, gaks=None)]
        s = sb.summarize_f8(trials)
        self.assertEqual(s['caught'], 29)
        self.assertEqual(s['missed'], [29])
        self.assertEqual(s['verdicts']['f8_caught'], 'FAIL')
        self.assertEqual(s['verdicts']['f8_release'], 'FAIL')           # 잡지 못한 시행이 키를 잡고 있었다

    def test_fewer_trials_than_required_is_incomplete_not_pass(self):
        s = sb.summarize_f8([f8_trial(i) for i in range(10)])
        self.assertEqual(s['verdicts']['f8_caught'], 'INCOMPLETE')

    def test_release_over_100ms_fails(self):
        s = sb.summarize_f8([f8_trial(0, keyup=100), f8_trial(1, keyup=101)], required=2)
        self.assertEqual(s['verdicts']['f8_caught'], 'PASS')
        self.assertEqual(s['verdicts']['f8_release'], 'FAIL')
        self.assertEqual(sb.summarize_f8([f8_trial(0, keyup=100)], required=1)['verdicts']['f8_release'], 'PASS')

    def test_caught_but_keyup_never_seen_fails_release(self):
        s = sb.summarize_f8([f8_trial(0, keyup=None, gaks=None)], required=1)
        self.assertEqual(s['held_without_keyup'], [0])
        self.assertEqual(s['verdicts']['f8_release'], 'FAIL')

    def test_no_held_trials_gives_no_release_data(self):
        s = sb.summarize_f8([f8_trial(0, held=None, keyup=None, gaks=None)], required=1)
        self.assertEqual(s['verdicts'], {'f8_caught': 'PASS', 'f8_release': 'NO_DATA'})

    def test_empty(self):
        self.assertEqual(sb.summarize_f8([])['verdicts'], {'f8_caught': 'NO_DATA', 'f8_release': 'NO_DATA'})

    def test_wrong_source_is_listed(self):
        s = sb.summarize_f8([f8_trial(0, source='error', keyup=None, gaks=None)], required=1)
        self.assertEqual(s['wrong_source'], [0])
        self.assertEqual(s['verdicts']['f8_caught'], 'FAIL')


def dm_trial(i=0, kill=1_000 * MS, keyup=120, gaks=121, held=True, done=1, early=None, child_pid=None, child_exit=None):
    return {'i': i, 'key': 'ctrl', 'held_ok': held, 'kill_ns': kill, 'kill_done_ns': kill + done * MS,
            'keyup_hook_ns': None if keyup is None else kill + keyup * MS,
            'keyup_early_ns': None if early is None else kill + early * MS,
            'keyup_gaks_ns': None if gaks is None else kill + gaks * MS,
            'child_pid': child_pid, 'child_exit_ns': None if child_exit is None else kill + child_exit * MS}


class TestDeadman(unittest.TestCase):
    def test_metrics(self):
        m = sb.deadman_trial_metrics(dm_trial())
        self.assertEqual(m['kill_to_keyup_ms'], 120.0)
        self.assertEqual(m['killdone_to_keyup_ms'], 119.0)
        self.assertEqual(m['kill_call_ms'], 1.0)
        self.assertEqual(m['kill_to_keyup_gaks_ms'], 121.0)
        self.assertTrue(m['keyup_agree'])
        self.assertFalse(m['released_before_kill'])

    def test_pass_within_350(self):
        s = sb.summarize_deadman([dm_trial(0, keyup=10), dm_trial(1, keyup=350)])
        self.assertEqual(s['verdicts'], {'deadman': 'PASS'})
        self.assertEqual(s['kill_to_keyup_ms']['max'], 350.0)

    def test_fail_over_350(self):
        self.assertEqual(sb.summarize_deadman([dm_trial(0, keyup=10), dm_trial(1, keyup=351)])['verdicts']['deadman'], 'FAIL')

    def test_never_released_fails(self):
        s = sb.summarize_deadman([dm_trial(0, keyup=None, gaks=None)])
        self.assertEqual(s['never_released'], [0])
        self.assertEqual(s['verdicts']['deadman'], 'FAIL')

    def test_released_before_kill_is_invalid_not_pass(self):
        s = sb.summarize_deadman([dm_trial(0, early=-50, keyup=None, gaks=None), dm_trial(1, keyup=100)])
        self.assertEqual(s['released_before_kill'], [0])
        self.assertEqual(s['never_released'], [])                    # 일찍 떼어진 것을 안 떼어짐으로 잘못 세지 않는다
        self.assertEqual(s['verdicts']['deadman'], 'INCOMPLETE')
        self.assertEqual(s['kill_to_keyup_ms']['n'], 1)

    def test_early_release_with_a_later_keyup_is_still_invalid(self):
        s = sb.summarize_deadman([dm_trial(0, early=-50, keyup=10)])
        self.assertEqual((s['released_before_kill'], s['kill_to_keyup_ms']['n']), ([0], 0))
        self.assertEqual(s['verdicts']['deadman'], 'INCOMPLETE')

    def test_child_exit_is_reported(self):
        s = sb.summarize_deadman([dm_trial(0, child_pid=11, child_exit=40), dm_trial(1, child_pid=12), dm_trial(2)])
        self.assertEqual(s['child_exit']['known'], 2)
        self.assertEqual(s['child_exit']['exited'], 1)
        self.assertEqual(s['child_exit']['not_exited'], [12])
        self.assertEqual(s['child_exit']['exit_ms']['max'], 40.0)

    def test_trials_where_the_key_never_went_down_are_ignored(self):
        s = sb.summarize_deadman([dm_trial(0, held=False, keyup=None, gaks=None), dm_trial(1, keyup=100)])
        self.assertEqual(s['held'], 1)
        self.assertEqual(s['verdicts']['deadman'], 'PASS')
        self.assertEqual(sb.summarize_deadman([dm_trial(0, held=False, keyup=None)])['verdicts']['deadman'], 'NO_DATA')


class TestDeadmanCollector(unittest.TestCase):
    """collect_deadman_keyups는 deadman 시행이 훅 기록에서 key-up을 찾는 바로 그 함수다."""
    SCAN = 0x1d

    def ev(self, t_ms, down, scan=None):
        return (t_ms * MS, 0x11, self.SCAN if scan is None else scan, down, True)

    def collect(self, events, down_ms=10, kill_ms=100, gaks=(), start=0):
        return sb.collect_deadman_keyups(events, gaks, self.SCAN, down_ms * MS, kill_ms * MS, start)

    def trial(self, events, **kw):
        t = {'i': 0, 'key': 'ctrl', 'held_ok': True, 'keydown_ns': 10 * MS, 'kill_ns': 100 * MS, 'kill_done_ns': 101 * MS}
        t.update(self.collect(events, **kw))
        return t

    def test_keyup_after_kill(self):
        r = self.collect([self.ev(10, True), self.ev(180, False)])
        self.assertEqual((r['keyup_early_ns'], r['keyup_hook_ns']), (None, 180 * MS))
        s = sb.summarize_deadman([self.trial([self.ev(10, True), self.ev(180, False)])])
        self.assertEqual(s['kill_to_keyup_ms']['max'], 80.0)
        self.assertEqual(s['verdicts']['deadman'], 'PASS')

    def test_early_release_is_found_and_not_reported_as_never_released(self):
        events = [self.ev(10, True), self.ev(60, False)]               # 하트비트 없이 kill 전에 이미 뗌
        r = self.collect(events)
        self.assertEqual((r['keyup_early_ns'], r['keyup_hook_ns']), (60 * MS, None))
        s = sb.summarize_deadman([self.trial(events)])
        self.assertEqual(s['released_before_kill'], [0])
        self.assertEqual(s['never_released'], [])
        self.assertEqual(s['verdicts']['deadman'], 'INCOMPLETE')

    def test_early_and_late_keyup_both_found(self):
        r = self.collect([self.ev(10, True), self.ev(40, False), self.ev(70, False), self.ev(130, False)])
        self.assertEqual((r['keyup_early_ns'], r['keyup_hook_ns']), (40 * MS, 130 * MS))

    def test_no_keyup_at_all_is_never_released(self):
        events = [self.ev(10, True)]
        s = sb.summarize_deadman([self.trial(events)])
        self.assertEqual(s['never_released'], [0])
        self.assertEqual(s['verdicts']['deadman'], 'FAIL')

    def test_other_keys_and_events_before_the_keydown_are_ignored(self):
        events = [self.ev(2, False), self.ev(10, True), self.ev(50, False, scan=0x42), self.ev(120, False)]
        r = self.collect(events)
        self.assertEqual((r['keyup_early_ns'], r['keyup_hook_ns']), (None, 120 * MS))

    def test_start_index_skips_earlier_trials(self):
        events = [self.ev(120, False), self.ev(10, True), self.ev(150, False)]
        r = self.collect(events, start=1)
        self.assertEqual(r['keyup_hook_ns'], 150 * MS)

    def test_keyup_exactly_at_kill_counts_as_after(self):
        r = self.collect([self.ev(10, True), self.ev(100, False)])
        self.assertEqual((r['keyup_early_ns'], r['keyup_hook_ns']), (None, 100 * MS))

    def test_gaks_transition_is_taken_after_kill(self):
        r = self.collect([self.ev(10, True), self.ev(120, False)], gaks=[(5 * MS, False), (12 * MS, True), (125 * MS, False)])
        self.assertEqual(r['keyup_gaks_ns'], 125 * MS)


def sent(tag, proc_ns, down=True, recv_ns=None):
    return {'recv_ns': proc_ns + 2 * MS if recv_ns is None else recv_ns,
            'data': {'key': 'ctrl' if down is not None else None, 'down': down, 'tag': tag, 'proc_ns': proc_ns}}


def intent(tag, t_ns, ok=True):
    return {'tag': tag, 't_ns': t_ns, 'ok': ok}


class TestLatency(unittest.TestCase):
    def test_pairs_by_tag_and_skips_key_ups(self):
        intents = [intent('a', 100 * MS), intent('b', 200 * MS), intent('c', 300 * MS)]
        events = [sent('a', 103 * MS), sent('a', 160 * MS, down=False),       # 탭 a: 누름 뒤에 뗌
                  sent('b', 201 * MS, down=None),                             # 이동 b
                  sent('c', 309 * MS)]
        matched, unmatched = sb.pair_intents(intents, events)
        self.assertEqual([(m['tag'], m['ms']) for m in matched], [('a', 3.0), ('b', 1.0), ('c', 9.0)])
        self.assertEqual(unmatched, [])
        self.assertEqual(matched[0]['ipc_ms'], 2.0)

    def test_unmatched_and_refused(self):
        intents = [intent('a', 0), intent('b', 0, ok=False), intent('c', 0)]
        matched, unmatched = sb.pair_intents(intents, [sent('a', 5 * MS)])
        self.assertEqual([m['tag'] for m in matched], ['a'])
        self.assertEqual(unmatched, ['c'])                                    # 거부된 b는 짝 없음으로 세지 않는다

    def test_up_only_event_does_not_match(self):
        matched, unmatched = sb.pair_intents([intent('a', 0)], [sent('a', 5 * MS, down=False)])
        self.assertEqual((matched, unmatched), ([], ['a']))

    def test_event_without_proc_ns_does_not_match(self):
        ev = sent('a', 5 * MS)
        ev['data']['proc_ns'] = None
        self.assertEqual(sb.pair_intents([intent('a', 0)], [ev])[1], ['a'])

    def test_pass_at_p99_limit(self):
        intents = [intent(f't{i}', i * 100 * MS) for i in range(100)]
        events = [sent(f't{i}', i * 100 * MS + (10 * MS if i == 99 else 2 * MS)) for i in range(100)]
        s = sb.summarize_latency(intents, events)
        self.assertEqual(s['latency_ms']['n'], 100)
        self.assertEqual(s['latency_ms']['max'], 10.0)
        self.assertEqual(s['latency_ms']['p99'], 2.0)                          # 100개 중 상위 1개(최댓값)는 p99 밖
        self.assertEqual(s['verdicts']['intent_latency'], 'PASS')
        self.assertFalse(s['few_samples'])

    def test_fail_when_p99_over_limit(self):
        intents = [intent(f't{i}', i * 100 * MS) for i in range(100)]
        events = [sent(f't{i}', i * 100 * MS + (11 * MS if i >= 98 else 2 * MS)) for i in range(100)]
        s = sb.summarize_latency(intents, events)
        self.assertEqual(s['latency_ms']['p99'], 11.0)
        self.assertEqual(s['verdicts']['intent_latency'], 'FAIL')

    def test_warmup_is_excluded(self):
        intents = [intent(f't{i}', i * 100 * MS) for i in range(12)]
        events = [sent(f't{i}', i * 100 * MS + (50 * MS if i < 2 else 1 * MS)) for i in range(12)]
        s = sb.summarize_latency(intents, events, warmup=2)
        self.assertEqual(s['latency_ms']['max'], 1.0)
        self.assertEqual(s['intents'], 10)
        self.assertEqual(s['verdicts']['intent_latency'], 'PASS')
        self.assertTrue(s['few_samples'])

    def test_missing_events_make_it_incomplete_not_pass(self):
        intents = [intent('a', 0), intent('b', 0)]
        s = sb.summarize_latency(intents, [sent('a', 1 * MS)])
        self.assertEqual(s['verdicts']['intent_latency'], 'INCOMPLETE')
        self.assertEqual(s['unmatched'], ['b'])

    def test_negative_latency_means_clocks_are_not_comparable(self):
        s = sb.summarize_latency([intent('a', 100 * MS)], [sent('a', 90 * MS, recv_ns=95 * MS)])
        self.assertEqual(s['negative'], 1)
        self.assertEqual(s['verdicts']['intent_latency'], 'INVALID_CLOCK')

    def test_proc_clock_ahead_of_parent_receive_is_invalid(self):
        s = sb.summarize_latency([intent('a', 0)], [sent('a', 5 * MS, recv_ns=1 * MS)])
        self.assertFalse(s['clock']['comparable'])
        self.assertEqual(s['verdicts']['intent_latency'], 'INVALID_CLOCK')

    def test_no_data(self):
        self.assertEqual(sb.summarize_latency([], [])['verdicts']['intent_latency'], 'NO_DATA')

    def test_clock_sanity_allows_small_slack(self):
        self.assertTrue(sb.clock_sanity([(10 * MS, 10 * MS), (10 * MS + 500_000, 10 * MS), (None, 5)])['comparable'])
        r = sb.clock_sanity([(10 * MS + 2 * MS, 10 * MS)])
        self.assertEqual((r['checked'], r['proc_after_recv']), (1, 1))


def raw(x, y, injected=False, wparam=0x200, t=0):
    return (t, x, y, injected, wparam)


class TestCursor(unittest.TestCase):
    CENTRE = (500.0, 400.0)

    def test_clean(self):
        s = sb.summarize_cursor([], [], self.CENTRE, 60)
        self.assertEqual(s['verdicts'], {'cursor': 'CLEAN'})
        self.assertEqual((s['operator_input_mouse'], s['raw_mouse_noninjected']), (0, 0))

    def test_injected_only_is_clean(self):
        s = sb.summarize_cursor([], [raw(500, 400, injected=True)] * 20, self.CENTRE, 60, moves_sent=20)
        self.assertEqual(s['verdicts']['cursor'], 'CLEAN')
        self.assertEqual(s['raw_mouse_injected'], 20)

    def test_recentring_is_misread(self):
        events = [raw(500 + (i % 3), 400 - (i % 2)) for i in range(40)]
        s = sb.summarize_cursor([{'device': 'mouse'}] * 4, events, self.CENTRE, 60)
        self.assertEqual(s['verdicts']['cursor'], 'RECENTRE_MISREAD')
        self.assertEqual(s['near_centre_fraction'], 1.0)
        self.assertEqual(s['raw_mouse_noninjected_moves'], 40)
        self.assertIn('중앙', s['verdict_text'])

    def test_scattered_movement_is_human_or_other(self):
        events = [raw(100 + i * 10, 100 + i * 5) for i in range(40)]
        s = sb.summarize_cursor([{'device': 'mouse'}], events, self.CENTRE, 60)
        self.assertEqual(s['verdicts']['cursor'], 'HUMAN_OR_OTHER')
        self.assertLess(s['near_centre_fraction'], sb.CENTRE_FRACTION)

    def test_mostly_centre_but_below_threshold_is_not_misread(self):
        events = [raw(500, 400)] * 6 + [raw(100, 100)] * 4                    # 60%
        s = sb.summarize_cursor([{'device': 'mouse'}], events, self.CENTRE, 60)
        self.assertEqual(s['verdicts']['cursor'], 'HUMAN_OR_OTHER')

    def test_button_events_do_not_count_as_moves(self):
        s = sb.summarize_cursor([{'device': 'mouse'}], [raw(500, 400, wparam=0x201)], self.CENTRE, 60)
        self.assertEqual(s['raw_mouse_noninjected_moves'], 0)
        self.assertEqual(s['verdicts']['cursor'], 'HUMAN_OR_OTHER')

    def test_disagreement_between_detector_and_raw_hook_is_inconsistent(self):
        self.assertEqual(sb.summarize_cursor([], [raw(500, 400)], self.CENTRE, 60)['verdicts']['cursor'], 'INCONSISTENT')
        self.assertEqual(sb.summarize_cursor([{'device': 'mouse'}], [], self.CENTRE, 60)['verdicts']['cursor'], 'INCONSISTENT')

    def test_keyboard_operator_events_are_counted_separately(self):
        s = sb.summarize_cursor([{'device': 'keyboard'}] * 3, [], self.CENTRE, 60)
        self.assertEqual((s['operator_input_keyboard'], s['operator_input_mouse']), (3, 0))
        self.assertEqual(s['verdicts']['cursor'], 'CLEAN')

    def test_centre_of(self):
        self.assertEqual(sb.centre_of((100, 100, 900, 700)), (500.0, 400.0))


class TestReport(unittest.TestCase):
    def test_has_fail(self):
        self.assertTrue(sb.has_fail({'verdicts': {'a': 'PASS', 'b': 'FAIL'}}))
        self.assertTrue(sb.has_fail({'verdicts': {'intent_latency': 'INVALID_CLOCK'}}))
        self.assertFalse(sb.has_fail({'verdicts': {'a': 'PASS', 'b': 'INCOMPLETE', 'c': 'NO_DATA'}}))
        self.assertFalse(sb.has_fail({}))

    def test_text_summaries_render_for_every_bench(self):
        f8 = sb.summarize_f8([f8_trial(i) for i in range(30)])
        dm = sb.summarize_deadman([dm_trial(i) for i in range(3)])
        lat = sb.summarize_latency([intent('a', 0)], [sent('a', 2 * MS)])
        cur = sb.summarize_cursor([{'device': 'mouse'}], [raw(500, 400)], (500.0, 400.0), 10)
        sc = sb.selfcheck_summary(1, 2, 1, 2)
        for name, summary in (('f8', f8), ('deadman', dm), ('latency', lat), ('cursor', cur), ('selfcheck', {'verdicts': {}})):
            with self.subTest(bench=name):
                report = {'bench': name, 'started_utc': 'x', 'target': {'dummy': True}, 'selfcheck': sc,
                          'summary': summary, 'verdicts': summary['verdicts'], 'notes': ['n1']}
                text = sb.format_text(report)
                self.assertIn(f'safety_bench {name}', text)
                self.assertIn('더미', text)
                self.assertIn('note: n1', text)
        self.assertIn('F8 잡음: 30/30', sb.format_text({'bench': 'f8', 'summary': f8, 'target': {}}))
        self.assertIn('RECENTRE_MISREAD', sb.format_text({'bench': 'cursor', 'summary': cur, 'target': {}}))

    def test_summaries_are_json_serialisable(self):
        import json
        for s in (sb.summarize_f8([f8_trial(0)]), sb.summarize_deadman([dm_trial(0)]),
                  sb.summarize_latency([intent('a', 0)], [sent('a', MS)]),
                  sb.summarize_cursor([], [], None, 1)):
            json.dumps(s)


class TestCli(unittest.TestCase):
    def test_parser_accepts_each_command(self):
        p = sb.build_parser()
        a = p.parse_args(['f8', '--dummy', '--out', 'x', '--trials', '5', '--hold', 'on'])
        self.assertEqual((a.cmd, a.dummy, a.trials, a.hold, a.key), ('f8', True, 5, 'on', 'ctrl'))
        a = p.parse_args(['deadman', '--title', 'Game', '--out', 'x'])
        self.assertEqual((a.cmd, a.title, a.trials, a.limit_ms), ('deadman', 'Game', 10, 350.0))
        a = p.parse_args(['latency', '--hwnd', '77', '--out', 'x', '--no-move'])
        self.assertEqual((a.hwnd, a.count, a.warmup, a.no_move), (77, 300, 10, True))
        a = p.parse_args(['cursor', '--dummy', '--out', 'x', '--moves', '--dummy-recentre'])
        self.assertEqual((a.seconds, a.moves, a.dummy_recentre), (60.0, True, True))
        a = p.parse_args(['selfcheck', '--dummy', '--out', 'x'])
        self.assertEqual(a.cmd, 'selfcheck')

    def test_target_is_required_and_exclusive(self):
        p = sb.build_parser()
        for argv in (['f8', '--out', 'x'], ['f8', '--dummy', '--title', 'T', '--out', 'x'], ['f8', '--dummy']):
            with self.subTest(argv=argv):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    p.parse_args(argv)


if __name__ == '__main__':
    unittest.main()
