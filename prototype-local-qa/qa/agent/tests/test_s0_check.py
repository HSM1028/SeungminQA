"""spikes/s0_check.py의 판정 함수 시험(L3). 게임·창·입력 없이 돈다."""
import unittest

import numpy as np

from agent.spikes import s0_check as s0


class ProcessMatchTest(unittest.TestCase):
    def test_basename_case_insensitive(self):
        self.assertTrue(s0.process_matches(r'c:\program files\rockstar\gta5_enhanced.exe', 'GTA5_Enhanced.exe'))

    def test_battleye_executable_is_different_process(self):
        self.assertFalse(s0.process_matches(r'c:\x\GTA5_Enhanced_BE.exe', 'GTA5_Enhanced.exe'))

    def test_missing(self):
        self.assertFalse(s0.process_matches(None, 'a.exe'))
        self.assertFalse(s0.process_matches('a.exe', ''))


class WindowVerdictTest(unittest.TestCase):
    def test_not_found(self):
        r = s0.verdict_window(False, None, 'g.exe', '', None, candidates=['A', 'B'])
        self.assertEqual(r.status, s0.FAIL)
        self.assertIn('A', r.detail)

    def test_wrong_process_fails(self):
        r = s0.verdict_window(True, r'c:\g_BE.exe', 'g.exe', 'Game', (1280, 720))
        self.assertEqual(r.status, s0.FAIL)

    def test_pass_and_size_note(self):
        r = s0.verdict_window(True, r'c:\g.exe', 'g.exe', 'Game', (1920, 1080))
        self.assertEqual(r.status, s0.PASS)
        self.assertIn('1920x1080', r.detail)

    def test_found_by_process_fails_with_real_title(self):
        r = s0.verdict_window(True, r'c:\g.exe', 'g.exe', 'Real Title', (1280, 720), by_title=False)
        self.assertEqual(r.status, s0.FAIL)
        self.assertIn('Real Title', r.detail)
        self.assertEqual(r.data['found_by'], 'process')

    def test_pick_by_process_needs_exactly_one(self):
        wins = [(1, 'Game', r'c:\g.exe'), (2, 'Other', r'c:\o.exe'), (3, '', r'c:\g.exe')]
        self.assertEqual(s0.pick_by_process(wins, 'g.exe'), (1, ['Game']))
        wins.append((4, 'Game 2', r'c:\g.exe'))
        self.assertEqual(s0.pick_by_process(wins, 'g.exe')[0], 0)


class IntegrityTest(unittest.TestCase):
    def test_higher_game_fails(self):
        self.assertEqual(s0.verdict_integrity(0x3000, 0x2000).status, s0.FAIL)

    def test_same_or_lower_passes(self):
        self.assertEqual(s0.verdict_integrity(0x2000, 0x2000).status, s0.PASS)
        self.assertEqual(s0.verdict_integrity(0x2000, 0x3000).status, s0.PASS)

    def test_unreadable_fails(self):
        r = s0.verdict_integrity(None, 0x2000, 'OpenProcessToken 실패(5)')
        self.assertEqual(r.status, s0.FAIL)
        self.assertIn('OpenProcessToken', r.detail)


class CaptureVerdictTest(unittest.TestCase):
    def test_pass(self):
        r = s0.verdict_capture({'grabbed': 3600, 'grab_ms_p95': 4.0, 'errors': 0}, 60.0)
        self.assertEqual(r.status, s0.PASS)
        self.assertEqual(r.data['new_fps'], 60.0)

    def test_low_fps_fails(self):
        self.assertEqual(s0.verdict_capture({'grabbed': 1500, 'grab_ms_p95': 4.0}, 60.0).status, s0.FAIL)

    def test_slow_grab_fails(self):
        self.assertEqual(s0.verdict_capture({'grabbed': 3600, 'grab_ms_p95': 20.0}, 60.0).status, s0.FAIL)

    def test_no_samples_fails(self):
        self.assertEqual(s0.verdict_capture({'grabbed': 0, 'grab_ms_p95': None}, 60.0).status, s0.FAIL)


class PresentMonVerdictTest(unittest.TestCase):
    def test_frames_pass(self):
        self.assertEqual(s0.verdict_presentmon(True, {'frames': 600}, 60.0, []).status, s0.PASS)

    def test_missing_fails_with_reason(self):
        r = s0.verdict_presentmon(False, {'frames': 0}, 60.0, ['presentmon exited without frames'])
        self.assertEqual(r.status, s0.FAIL)
        self.assertIn('exited', r.detail)


class VramTest(unittest.TestCase):
    def test_parse(self):
        gpus = s0.parse_nvidia_smi('NVIDIA GeForce RTX 5080, 16303, 4048\n\ngarbage\n')
        self.assertEqual(gpus, [{'name': 'NVIDIA GeForce RTX 5080', 'total_mb': 16303.0, 'used_mb': 4048.0}])

    def test_verdicts(self):
        self.assertEqual(s0.verdict_vram([{'name': 'g', 'total_mb': 100, 'used_mb': 50}]).status, s0.PASS)
        self.assertEqual(s0.verdict_vram([{'name': 'g', 'total_mb': 100, 'used_mb': 95}]).status, s0.FAIL)
        self.assertEqual(s0.verdict_vram([], 'not found').status, s0.FAIL)


class ChangeVerdictTest(unittest.TestCase):
    def test_nothing_sent_fails(self):
        r = s0.verdict_change('input_walk', 0.2, 0.01, 0, ['not_foreground'], 'w')
        self.assertEqual(r.status, s0.FAIL)
        self.assertIn('not_foreground', r.detail)

    def test_change_must_beat_floor_and_baseline(self):
        self.assertEqual(s0.verdict_change('x', 0.05, 0.01, 2, [], 'w').status, s0.PASS)
        self.assertEqual(s0.verdict_change('x', 0.05, 0.03, 2, [], 'w').status, s0.FAIL)   # 0.05 < 2 x 0.03
        self.assertEqual(s0.verdict_change('x', 0.01, 0.0, 2, [], 'w').status, s0.FAIL)    # 바닥값 미만

    def test_no_frames_fails(self):
        self.assertEqual(s0.verdict_change('x', None, None, 2, [], 'w').status, s0.FAIL)

    def test_thumb_diff(self):
        a = np.zeros((72, 128, 3), dtype=np.uint8)
        b = np.full((72, 128, 3), 255, dtype=np.uint8)
        self.assertIsNone(s0.thumb_diff(None, a))
        self.assertAlmostEqual(s0.thumb_diff(a, a), 0.0)
        self.assertAlmostEqual(s0.thumb_diff(a, b), 1.0, places=3)


class FalseHumanTest(unittest.TestCase):
    def test_not_run(self):
        self.assertEqual(s0.verdict_false_human([], False).status, s0.NOT_RUN)

    def test_zero_passes(self):
        self.assertEqual(s0.verdict_false_human([], True).status, s0.PASS)

    def test_any_fails(self):
        r = s0.verdict_false_human([{'device': 'mouse'}, {'device': 'mouse'}], True)
        self.assertEqual(r.status, s0.FAIL)
        self.assertEqual(r.data['devices'], ['mouse'])


class DryRunVerdictTest(unittest.TestCase):
    def test_done_passes(self):
        self.assertEqual(s0.verdict_dry_run({'end_reason': 'done', 'notes': ['dry-input: x']}).status, s0.PASS)

    def test_invalid_capture_fails(self):
        r = s0.verdict_dry_run({'end_reason': 'done', 'notes': ['캡처가 ... 이 실행은 무효입니다']})
        self.assertEqual(r.status, s0.FAIL)

    def test_error_fails(self):
        self.assertEqual(s0.verdict_dry_run({'end_reason': 'error: RuntimeError: x', 'notes': []}).status, s0.FAIL)
        self.assertEqual(s0.verdict_dry_run(None, 'boom').status, s0.FAIL)


class MarkdownTest(unittest.TestCase):
    def test_table(self):
        md = s0.render_markdown('gta5', [s0.Result('window', s0.PASS, 'a|b'), s0.Result('vram', s0.NOT_RUN, 'x')],
                                '20261203-180000')
        self.assertIn('| window | PASS | a/b |', md)
        self.assertIn('PASS 1, FAIL 0, NOT_RUN 1', md)

    def test_items_cover_s0_table(self):
        for item in ('window', 'anticheat', 'uipi', 'capture', 'presentmon', 'vram', 'input_walk', 'input_look',
                     'input_esc', 'false_human', 'agent_dry_run', 'waypoint', 'slm_latency'):
            self.assertIn(item, s0.ITEMS)


class SafeKeyTest(unittest.TestCase):
    def test_default_and_lower(self):
        self.assertEqual(s0.safe_key(None, 'w'), 'w')
        self.assertEqual(s0.safe_key('Escape', 'w'), 'escape')

    def test_unsafe_keys_raise(self):
        for key in ('enter', 'return', 'alt', 'f8', 'f9'):
            with self.assertRaises(ValueError):
                s0.safe_key(key, 'w')


class AnticheatTest(unittest.TestCase):
    def test_parse_tasklist(self):
        text = '"System Idle Process","0","Services","0","8 K"\r\n"GTA5_Enhanced.exe","123","Console","1","9 K"\r\n'
        self.assertEqual(s0.parse_tasklist(text), {'system idle process', 'gta5_enhanced.exe'})

    def test_verdicts(self):
        names = ['GTA5_Enhanced_BE.exe', 'BEService_x64.exe']
        self.assertEqual(s0.verdict_anticheat([], set()).status, s0.NOT_RUN)
        self.assertEqual(s0.verdict_anticheat(names, {'gta5_enhanced.exe'}).status, s0.PASS)
        r = s0.verdict_anticheat(names, {'beservice_x64.exe', 'gta5_enhanced.exe'})
        self.assertEqual(r.status, s0.FAIL)
        self.assertEqual(r.data['running'], ['beservice_x64.exe'])
        self.assertEqual(s0.verdict_anticheat(names, None, 'boom').status, s0.FAIL)


# ---------------------------------------------------------------- S0Runner 흐름(가짜 입력·캡처)

class _Card:
    def __init__(self, forward='w', menu_back='escape', anticheat=None):
        self.data = {'build': {'process': 'g.exe', 'window_title': 'G', 'anticheat_processes': anticheat or []}}
        self._controls = {'forward': {'key': forward}, 'menu_back': {'key': menu_back}}

    def control(self, name):
        return self._controls.get(name)


class _Frame:
    def __init__(self, image):
        self.image = image


class _FakeCapture:
    """입력이 나갈 때마다 화면 밝기를 바꾼다(게임이 입력을 받은 것처럼)."""

    def __init__(self, state):
        self.state = state
        self.stopped = False

    def start(self):
        pass

    def stop(self):
        self.stopped = True

    def latest(self):
        level = (self.state['sent'] * 60) % 256
        return _Frame(np.full((72, 128, 3), level, dtype=np.uint8))


class _FakeBackend:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


class _FakeClient:
    def __init__(self, events, state, hook='ok', focus=True):
        self.events, self.state, self.hook, self._focus = events, state, hook, focus
        self.sent = []
        self.closed = False

    def start(self):
        pass

    def wait_ready(self, timeout):
        return True

    @property
    def hook_status(self):
        return self.hook

    def focus(self):
        return self._focus

    def stopped(self):
        return False

    def send(self, intent):
        self.sent.append(intent)
        self.state['sent'] += 1
        self.events('input', 'input_sent', {'key': intent.key})
        return True

    def close(self):
        self.closed = True


def _runner(card=None, **flags):
    import argparse
    import tempfile
    args = argparse.Namespace(no_input=False, countdown=0, backend='wgc', title=None, game='g',
                              dry_run_seconds=0, capture_seconds=0)
    for k, v in flags.items():
        setattr(args, k, v)
    out = s0.Path(tempfile.mkdtemp())
    r = s0.S0Runner(args, card or _Card(), out, say=lambda _: None)
    r.window_ok = True
    r.anticheat_ok = True
    r.hwnd = 1
    return r


class RunnerInputTest(unittest.TestCase):
    def setUp(self):
        from unittest import mock
        self.state = {'sent': 0}
        self.clients = []
        self.backend = _FakeBackend()
        self.capture = _FakeCapture(self.state)
        patcher = mock.patch.object(s0.time, 'sleep', lambda _s: None)
        patcher.start()
        self.addCleanup(patcher.stop)

    def wire(self, runner, **client_kw):
        def make_client(events):
            c = _FakeClient(events, self.state, **client_kw)
            self.clients.append(c)
            return c
        runner.make_input_client = make_client
        runner.make_capture = lambda events: (self.backend, self.capture)
        return runner

    def test_blocked_paths_never_make_client(self):
        cases = [dict(flags={'no_input': True}), dict(window_ok=False), dict(anticheat_ok=False)]
        for case in cases:
            with self.subTest(case=case):
                r = self.wire(_runner(**case.get('flags', {})))
                if 'window_ok' in case:
                    r.window_ok = False
                if 'anticheat_ok' in case:
                    r.anticheat_ok = False
                r.check_input()
                self.assertEqual(self.clients, [])
                for item in r.INPUT_ITEMS:
                    self.assertEqual(r.results[item].status, s0.NOT_RUN)
                self.assertEqual(r.results['false_human'].status, s0.NOT_RUN)

    def test_unsafe_card_key_is_not_sent(self):
        r = self.wire(_runner(_Card(menu_back='enter')))
        r.check_input()
        self.assertEqual(self.clients, [])
        self.assertEqual(r.results['input_esc'].status, s0.FAIL)

    def test_full_flow_sends_only_card_keys_and_closes(self):
        r = self.wire(_runner())
        r.check_input()
        client = self.clients[0]
        keys = {i.key for i in client.sent if i.kind in ('tap', 'hold')}
        self.assertEqual(keys, {'w', 'escape'})
        self.assertEqual(sum(1 for i in client.sent if i.key == 'escape'), 2)   # 열고 닫기
        moves = [i.dx for i in client.sent if i.kind == 'move']
        self.assertEqual(sum(moves), 0, '시점을 되돌린다')
        self.assertTrue(client.closed and self.capture.stopped and self.backend.closed)
        for item in r.INPUT_ITEMS:
            self.assertEqual(r.results[item].status, s0.PASS, r.results[item].detail)
        self.assertEqual(r.results['false_human'].status, s0.PASS)

    def test_focus_failure_closes_and_records_once(self):
        r = self.wire(_runner(), focus=False)
        r.check_input()
        self.assertTrue(self.clients[0].closed)
        self.assertEqual(self.clients[0].sent, [])
        self.assertEqual(r.results['input_walk'].status, s0.FAIL)
        self.assertEqual(r.results['false_human'].status, s0.NOT_RUN)

    def test_exception_mid_flow_releases_and_records(self):
        r = self.wire(_runner())
        def boom(events):
            raise ValueError('cannot read identity')
        r.make_input_client = boom
        with self.assertRaises(ValueError):
            r.check_input()
        self.assertTrue(self.capture.stopped and self.backend.closed)
        self.assertEqual(r.results['input_walk'].status, s0.FAIL)


    def test_exception_after_walk_pass_keeps_pass(self):
        r = self.wire(_runner())
        real_save = s0.save_png
        def save(image, path):
            if 'input_look' in str(path):
                raise OSError('disk full')
            real_save(image, path)
        from unittest import mock
        for name in ('check_window', 'check_anticheat', 'check_affinity', 'check_uipi', 'check_vram',
                     'check_capture_and_presentmon', 'check_memory', 'check_dry_run'):
            setattr(r, name, lambda: None)         # 실제 창·프로세스를 건드리지 않는다
        with mock.patch.object(s0, 'save_png', save):
            results = {x.item: x for x in r.run()}
        self.assertEqual(results['input_walk'].status, s0.PASS)
        self.assertEqual(results['input_look'].status, s0.FAIL)
        self.assertIn('disk full', results['input_look'].detail)
        self.assertTrue(any('disk full' in e for e in r.errors))
        self.assertTrue(self.clients[0].closed)


class RunnerRunTest(unittest.TestCase):
    def test_step_error_becomes_fail_and_report_keeps_going(self):
        written = []
        r = _runner()
        r.on_result = lambda rs: written.append(len(rs))
        def fail_window():
            raise OSError('EnumWindows failed')
        r.check_window = fail_window
        r.check_anticheat = lambda: r.put(s0.Result('anticheat', s0.NOT_RUN, 'x'))
        r.check_uipi = lambda: r.put(s0.Result('uipi', s0.NOT_RUN, 'x'))
        r.check_vram = lambda: r.put(s0.Result('vram', s0.PASS, 'x'))
        r.check_affinity = lambda: None
        r.check_memory = lambda: None
        r.check_capture_and_presentmon = lambda: None
        r.check_input = lambda: None
        r.check_dry_run = lambda: None
        results = {x.item: x for x in r.run()}
        self.assertEqual(results['window'].status, s0.FAIL)
        self.assertIn('EnumWindows', results['window'].detail)
        self.assertEqual(results['vram'].status, s0.PASS)
        self.assertIn('slm_latency', results)
        self.assertTrue(written and written[-1] == len(results))


class AffinityMemoryTest(unittest.TestCase):
    def test_parse_cpu_set(self):
        self.assertEqual(s0.parse_cpu_set('16-31', 32), 0xFFFF0000)
        self.assertEqual(s0.parse_cpu_set('0,2, 4-5', 32), 0b110101)
        for bad in ('16-32', '5-3', '', '-1', '16-'):
            with self.assertRaises(ValueError):
                s0.parse_cpu_set(bad, 32)

    def test_verdict_affinity(self):
        self.assertEqual(s0.verdict_affinity(None, None, None).status, s0.NOT_RUN)
        m = 0xFFFF0000
        self.assertEqual(s0.verdict_affinity(m, m, m).status, s0.PASS)
        r = s0.verdict_affinity(m, None, m, 'OpenProcess 실패(5)')
        self.assertEqual(r.status, s0.FAIL)
        self.assertIn('OpenProcess', r.detail)

    def test_verdict_memory(self):
        self.assertEqual(s0.verdict_memory(65536, 30000, 9000).status, s0.PASS)
        self.assertEqual(s0.verdict_memory(65536, 3000, 9000).status, s0.FAIL)     # 남은 메모리 < 4 GB
        self.assertEqual(s0.verdict_memory(None, None, None, 'x').status, s0.FAIL)

    def test_memory_used_fraction_branch(self):
        self.assertEqual(s0.verdict_memory(65536, 5000, None).status, s0.FAIL)        # 남은 5 GB지만 92 % 사용
        r = s0.verdict_memory(65536, 30000, None, '게임 작업 집합: OpenProcess 실패(5)')
        self.assertEqual(r.status, s0.PASS)
        self.assertIn('OpenProcess', r.detail)

    def test_affinity_runs_before_capture(self):
        names = [name for _, name in s0.S0Runner.STEPS]
        self.assertLess(names.index('check_affinity'), names.index('check_capture_and_presentmon'))
        self.assertLess(names.index('check_anticheat'), names.index('check_affinity'))

    def test_parser_rejects_bad_cpu_set(self):
        import contextlib
        import io
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            s0.build_parser().parse_args(['--game', 'g', '--affinity', '16-99'])

    def _affinity_runner(self, window_ok=True, anticheat_ok=True, pid=4242):
        r = _runner(affinity='16-31')
        r.window_ok, r.anticheat_ok, r.pid = window_ok, anticheat_ok, pid
        return r

    def test_check_affinity_pins_game_only_when_safe(self):
        from unittest import mock
        calls = []
        def fake_set(pid, mask):
            calls.append(pid)
            return mask, ''
        with mock.patch.object(s0, 'set_affinity', fake_set), mock.patch.object(s0.os, 'cpu_count', lambda: 32):
            r = self._affinity_runner()
            r.check_affinity()
            self.assertEqual(calls, [None, 4242])
            self.assertEqual(r.results['affinity'].status, s0.PASS)
            for kw in (dict(window_ok=False), dict(anticheat_ok=False), dict(pid=None)):
                calls.clear()
                r = self._affinity_runner(**kw)
                r.check_affinity()
                self.assertEqual(calls, [None], f'{kw}: 에이전트만 묶어야 함')
                self.assertEqual(r.results['affinity'].status, s0.FAIL)

    def test_query_memory_reads_this_machine(self):
        total, avail, game, err = s0.query_memory(None)
        self.assertEqual(err, '')
        self.assertGreater(total, avail)
        self.assertIsNone(game)


if __name__ == '__main__':
    unittest.main()
