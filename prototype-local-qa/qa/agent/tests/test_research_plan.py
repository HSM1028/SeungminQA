"""research.plan과 research.cli(list, show, run, status) 단위 시험. 게임·LM Studio를 부르지 않는다."""
import argparse
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from agent.research import cases as rc
from agent.research import cli, plan


def parse(*argv):
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='command', required=True)
    cli.add_parser(sub)
    return parser.parse_args(['research', *argv])


def run_cli(*argv, **kwargs):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = cli.handle(parse(*argv), **kwargs)
    return code, buf.getvalue()


class MatrixTest(unittest.TestCase):
    def test_shape(self):
        rows = plan.matrix()
        self.assertEqual(len(rows), 48)
        self.assertEqual(len({(r['case'], r['tc'], r['group']) for r in rows}), 48)
        for r in rows:
            for key in ('case', 'tc', 'group', 'role', 'mode', 'subject', 'runnable', 'blocked_by'):
                self.assertIn(key, r)
            self.assertEqual(r['runnable'], r['blocked_by'] is None)
        self.assertEqual(sum(r['role'] == 'experimental' for r in rows), 12)

    def test_pending_subject_blocked(self):
        for r in plan.matrix():
            if r['case'] in ('action', 'strategy'):
                self.assertFalse(r['runnable'])
                self.assertEqual(r['blocked_by'], '대상 미정')

    def test_missing_gamecard_blocked(self):
        case = rc.load_case('3d')
        case = dict(case, subject=dict(case['subject'], game='no_such_game'))
        tc = dict(case['testcases'][2], status='ready')
        self.assertEqual(plan.blocked_by(case, tc), '게임 카드 없음: qa/games/no_such_game/gamecard.json')

    def test_status_reason_and_live_input_allowed(self):
        by = {(r['tc'], r['group']): r for r in plan.matrix() if r['case'] == '3d'}
        self.assertEqual(by[('3D-TC1', 'E')]['blocked_by'], 'needs_labels')   # status가 그대로 이유가 된다
        self.assertTrue(by[('3D-TC3', 'E')]['runnable'])      # needs_live_input은 실행 허용
        self.assertEqual(by[('3D-TC1', 'E')]['subject'], 'arena')

    def test_status_string_is_reason(self):
        case = rc.load_case('3d')
        tc = dict(case['testcases'][0], status='needs_labels')
        self.assertEqual(plan.blocked_by(case, tc), 'needs_labels')


class SessionOptionsTest(unittest.TestCase):
    def setUp(self):
        self.groups = rc.load_groups()
        self.case = rc.load_case('3d')
        self.tc3 = rc.find_testcase(self.case, '3D-TC3')

    def opts(self, group, **kw):
        return plan.session_options(self.case, self.tc3, group, self.groups, **kw)

    def test_group_mapping(self):
        expected = {'E': ('bt', True, True), 'C1': ('bt', False, True),
                    'C2': ('bt', True, False), 'C3': ('slm_only', True, False)}
        for g, (driver, slm, wm) in expected.items():
            with self.subTest(group=g):
                o = self.opts(g)
                self.assertEqual((o.driver, o.slm, o.world_model), (driver, slm, wm))
                self.assertEqual(o.game, 'arena')
                self.assertFalse(o.probe)
                self.assertEqual(o.label, f'3d/3D-TC3/{g}')

    def test_seconds_default_and_override(self):
        self.assertEqual(self.opts('E').seconds, 600.0)
        self.assertEqual(self.opts('E', seconds=12).seconds, 12.0)

    def test_pass_through(self):
        o = self.opts('E', exe='a.exe', exe_args='-x', dry_input=True, backend='gdi')
        self.assertEqual((o.exe, o.exe_args, o.dry_input, o.backend), ('a.exe', '-x', True, 'gdi'))

    def test_out_path_shape(self):
        with tempfile.TemporaryDirectory() as d:
            o = self.opts('C1', out_root=d)
            rel = Path(o.out).relative_to(d)
            self.assertEqual(rel.parts[:3], ('3d', '3D-TC3', 'C1'))
            self.assertRegex(rel.parts[3], r'^\d{8}-\d{6}$')
            self.assertEqual(len(rel.parts), 4)

    def test_default_out_root(self):
        o = self.opts('E')
        self.assertEqual(Path(o.out).parents[3], plan.ARTIFACTS_DIR)
        self.assertEqual(plan.ARTIFACTS_DIR.parts[-2:], ('artifacts', 'research'))

    def test_pending_subject_raises(self):
        action = rc.load_case('action')
        with self.assertRaises(ValueError):
            plan.session_options(action, rc.find_testcase(action, 'ACT-TC2'), 'E', self.groups)

    def test_offline_testcase_raises(self):
        with self.assertRaises(ValueError):
            plan.session_options(self.case, rc.find_testcase(self.case, '3D-TC1'), 'E', self.groups)

    def test_unknown_group_raises(self):
        with self.assertRaises(ValueError):
            self.opts('Z')


class SummarizeRunsTest(unittest.TestCase):
    def test_missing_dir(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(plan.summarize_runs(Path(d) / 'none'), [])
            self.assertEqual(plan.summarize_runs(d), [])

    def test_counts_and_last_reason(self):
        with tempfile.TemporaryDirectory() as d:
            g = Path(d) / '3d' / '3D-TC3' / 'E'
            for stamp, reason in (('20260101-000000', 'crash'), ('20260102-000000', 'done')):
                (g / stamp).mkdir(parents=True)
                (g / stamp / 'summary.json').write_text(json.dumps({'end_reason': reason}), encoding='utf-8')
            (g / '20260103-000000').mkdir()                       # 요약 없는 실행
            (g / 'eval-20260101-000000.json').write_text('{}', encoding='utf-8')
            h = Path(d) / '3d' / '3D-TC3' / 'C1' / '20260101-000000'
            h.mkdir(parents=True)
            (h / 'summary.json').write_text('깨짐', encoding='utf-8')
            rows = {(r['case'], r['tc'], r['group']): r for r in plan.summarize_runs(d)}
            e = rows[('3d', '3D-TC3', 'E')]
            self.assertEqual((e['runs'], e['end_reason'], e['last_run'], e['evals']),
                             (3, 'done', '20260102-000000', 1))
            self.assertIsNone(rows[('3d', '3D-TC3', 'C1')]['end_reason'])


class CliTest(unittest.TestCase):
    def test_list(self):
        code, text = run_cli('list')
        self.assertEqual(code, 0)
        self.assertIn('3D-TC3', text)
        self.assertIn('대상 미정', text)
        self.assertIn('전체 48행', text)

    def test_show_each_case(self):
        for name in rc.list_cases():
            code, text = run_cli('show', '--case', name)
            self.assertEqual(code, 0)
            self.assertIn(rc.load_case(name)['question'], text)
            self.assertIn('절차', text)
            self.assertIn('지표', text)

    def test_show_unknown_case(self):
        code, text = run_cli('show', '--case', 'nope')
        self.assertEqual(code, 2)

    def test_status(self):
        with tempfile.TemporaryDirectory() as d:
            code, text = run_cli('status', out_root=d)
            self.assertEqual(code, 0)
            g = Path(d) / '3d' / '3D-TC3' / 'E' / '20260101-000000'
            g.mkdir(parents=True)
            (g / 'summary.json').write_text(json.dumps({'end_reason': 'stopped'}), encoding='utf-8')
            code, text = run_cli('status', out_root=d)
            self.assertEqual(code, 0)
            self.assertIn('stopped', text)
            self.assertIn('3D-TC3', text)

    def test_status_default_root_does_not_raise(self):
        code, _ = run_cli('status')
        self.assertEqual(code, 0)

    def test_run_blocked_returns_2(self):
        called = []
        for argv in (('--case', 'action', '--tc', 'ACT-TC2', '--group', 'E'),      # 대상 미정
                     ('--case', '2d', '--tc', '2D-TC3', '--group', 'C1'),          # 게임 카드의 상태 규칙이 없음
                     ('--case', '3d', '--tc', '3D-TC1', '--group', 'E'),           # offline
                     ('--case', '3d', '--tc', 'nope', '--group', 'E'),
                     ('--case', '3d', '--tc', '3D-TC3', '--group', 'Z'),
                     ('--case', 'nope', '--tc', '3D-TC3', '--group', 'E')):
            with self.subTest(argv=argv):
                code, text = run_cli('run', *argv, run_session=lambda o: called.append(o))
                self.assertEqual(code, 2)
                self.assertTrue(text.strip())
        self.assertEqual(called, [])

    def test_run_passes_options(self):
        seen = []

        def fake(opt):
            seen.append(opt)
            return {'session': 's', 'label': opt.label, 'out': opt.out, 'end_reason': 'done',
                    'notes': [], 'events': 3, 'incidents': []}

        with tempfile.TemporaryDirectory() as d:
            code, text = run_cli('run', '--case', '3d', '--tc', '3D-TC3', '--group', 'C3',
                                 '--seconds', '5', '--dry-input', '--backend', 'gdi',
                                 run_session=fake, out_root=d)
            self.assertEqual(code, 0)
            self.assertEqual(len(seen), 1)
            o = seen[0]
            self.assertEqual((o.driver, o.slm, o.world_model, o.seconds, o.dry_input, o.backend),
                             ('slm_only', True, False, 5.0, True, 'gdi'))
            self.assertEqual(o.label, '3d/3D-TC3/C3')
            self.assertTrue(o.out.startswith(d))
            self.assertIn('"end_reason": "done"', text)

    def test_run_needs_live_input_allowed_and_failure_code(self):
        def fake(opt):
            return {'end_reason': 'crash'}

        code, _ = run_cli('run', '--case', '3d', '--tc', '3D-TC2', '--group', 'E', run_session=fake)
        self.assertEqual(code, 1)

    def test_run_default_seconds(self):
        seen = []
        run_cli('run', '--case', '3d', '--tc', '3D-TC3', '--group', 'E',
                run_session=lambda o: seen.append(o) or {'end_reason': 'done'})
        self.assertEqual(seen[0].seconds, 600.0)


if __name__ == '__main__':
    unittest.main()
