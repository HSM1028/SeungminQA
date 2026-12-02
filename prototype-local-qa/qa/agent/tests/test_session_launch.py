"""세션의 게임 띄우기(build.launch), 붙기 모드 비정상 종료 판정, 세션 끝 R0 훅 시험(K3). 게임은 띄우지 않는다."""
import contextlib
import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from agent.__main__ import main
from agent.runtime import session as sess
from agent.runtime.session import (STILL_ACTIVE, GameProcess, SessionOptions, _render_r0, end_reason_for_exit,
                                   run_session)


class FakeProcApi:
    """GameProcess에 넣는 가짜 커널 호출. code는 종료 코드, after_wait는 기다린 뒤의 종료 코드."""

    def __init__(self, handle=7, code=STILL_ACTIVE, after_wait=None):
        self.handle = handle
        self.code = code
        self.after_wait = after_wait
        self.calls = []

    def open(self, pid):
        self.calls.append(('open', pid))
        return self.handle

    def wait(self, handle, ms):
        self.calls.append(('wait', handle, ms))
        if self.after_wait is not None:
            self.code = self.after_wait

    def exit_code(self, handle):
        self.calls.append(('exit_code', handle))
        return self.code

    def close(self, handle):
        self.calls.append(('close', handle))


class EndReasonTest(unittest.TestCase):
    def test_nonzero_exit_is_crash(self):
        for code in (1, 0xC0000005, 0xC0000409, 3):
            with self.subTest(code=code):
                self.assertEqual(end_reason_for_exit(code), 'crash')

    def test_zero_unknown_or_alive_is_game_exit(self):
        for code in (0, None, STILL_ACTIVE):
            with self.subTest(code=code):
                self.assertEqual(end_reason_for_exit(code), 'game_exit')


class GameProcessTest(unittest.TestCase):
    def test_reads_exit_code_after_waiting(self):
        api = FakeProcApi(code=STILL_ACTIVE, after_wait=0xC0000005)
        proc = GameProcess(1234, api)
        self.assertTrue(proc.opened)
        self.assertEqual(proc.exit_code(5.0), 0xC0000005)
        self.assertIn(('wait', 7, 5000), api.calls)
        self.assertEqual(api.calls[0], ('open', 1234))

    def test_no_wait_when_zero(self):
        api = FakeProcApi(code=0)
        self.assertEqual(GameProcess(1, api).exit_code(), 0)
        self.assertFalse(any(c[0] == 'wait' for c in api.calls))

    def test_unopened_handle_gives_none(self):
        proc = GameProcess(1, FakeProcApi(handle=None))
        self.assertFalse(proc.opened)
        self.assertIsNone(proc.exit_code(1.0))
        proc.close()                              # 열지 못한 핸들은 닫지 않는다

    def test_close_once(self):
        api = FakeProcApi()
        proc = GameProcess(1, api)
        proc.close()
        proc.close()
        self.assertEqual([c for c in api.calls if c[0] == 'close'], [('close', 7)])
        self.assertIsNone(proc.exit_code())


class RenderR0Test(unittest.TestCase):
    def fake_report(self, fn):
        module = types.ModuleType('agent.report')
        module.render_session = fn
        return mock.patch.dict(sys.modules, {'agent.report': module})

    def test_missing_module_is_a_note(self):
        notes = []
        with mock.patch.dict(sys.modules, {'agent.report': None}):   # None이면 import가 ImportError
            self.assertIsNone(_render_r0(Path('.'), notes))
        self.assertEqual(len(notes), 1)
        self.assertIn('r0: 보고서 모듈을 불러오지 못했습니다', notes[0])

    def test_failure_is_a_note(self):
        def boom(out):
            raise RuntimeError('깨짐')
        notes = []
        with self.fake_report(boom):
            self.assertIsNone(_render_r0(Path('.'), notes))
        self.assertIn('RuntimeError: 깨짐', notes[0])

    def test_success_returns_result_and_reports_errors(self):
        seen = []

        def ok(out):
            seen.append(out)
            return {'session': ['a.md', 'a.html'], 'errors': ['perf: 판정 불가']}
        notes = []
        with self.fake_report(ok):
            result = _render_r0(Path('x'), notes)
        self.assertEqual(seen, [Path('x')])
        self.assertEqual(result['session'], ['a.md', 'a.html'])
        self.assertEqual(notes, ['r0: 보고서 오류 1건: perf: 판정 불가'])

    def test_clean_success_leaves_no_note(self):
        notes = []
        with self.fake_report(lambda out: {'errors': []}):
            self.assertEqual(_render_r0(Path('x'), notes), {'errors': []})
        self.assertEqual(notes, [])


class RunSessionLaunchTest(unittest.TestCase):
    """창에 닿기 전에 끝나는 경로만 실제 run_session으로 돈다(입력·캡처를 만들지 않는다)."""

    def run_quick(self, **kw):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(sess, '_launch', side_effect=AssertionError('띄우면 안 된다')) as launch, \
                mock.patch.object(sess, '_wait_window', side_effect=AssertionError('창을 기다리면 안 된다')), \
                mock.patch.dict(sys.modules, {'agent.report': None}):
            summary = run_session(SessionOptions(game='arena', out=tmp, slm=False, perf=False, **kw))
            on_disk = json.loads((Path(tmp) / 'summary.json').read_text(encoding='utf-8'))
        return summary, on_disk, launch

    def test_launch_without_card_value_is_an_error_and_launches_nothing(self):
        summary, on_disk, launch = self.run_quick(launch=True)
        self.assertIn('build.launch', summary['end_reason'])
        self.assertTrue(summary['end_reason'].startswith('error:'))
        launch.assert_not_called()
        self.assertEqual(on_disk['end_reason'], summary['end_reason'])
        self.assertTrue(on_disk['config']['launch'])
        self.assertIsNone(on_disk['game_exit_code'])

    def test_exe_and_launch_together_is_an_error(self):
        summary, _, launch = self.run_quick(launch=True, exe='nothing.exe')
        self.assertIn('--exe와 --launch', summary['end_reason'])
        launch.assert_not_called()

    def test_r0_failure_keeps_reason_and_is_only_a_note(self):
        summary, on_disk, _ = self.run_quick(launch=True)
        self.assertIsNone(on_disk['r0'])
        self.assertTrue(any(n.startswith('r0: ') for n in on_disk['notes']))
        self.assertTrue(on_disk['end_reason'].startswith('error:'))


class CliLaunchTest(unittest.TestCase):
    def test_launch_flag_reaches_the_options(self):
        seen = {}

        def fake(opt):
            seen['opt'] = opt
            return {'session': 's', 'out': 'o', 'end_reason': 'done', 'notes': [], 'events': 0, 'incidents': []}

        with mock.patch('agent.runtime.session.run_session', side_effect=fake), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(['run', '--game', 'arena', '--launch']), 0)
        self.assertTrue(seen['opt'].launch)
        with mock.patch('agent.runtime.session.run_session', side_effect=fake), \
                contextlib.redirect_stdout(io.StringIO()):
            main(['run', '--game', 'arena'])
        self.assertFalse(seen['opt'].launch)

    def test_exe_with_launch_is_rejected(self):
        with mock.patch('agent.runtime.session.run_session', side_effect=AssertionError('돌면 안 된다')), \
                contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as caught:
                main(['run', '--game', 'arena', '--launch', '--exe', 'x.exe'])
        self.assertEqual(caught.exception.code, 2)


if __name__ == '__main__':
    unittest.main()
