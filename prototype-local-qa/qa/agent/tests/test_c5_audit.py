"""Unit tests for agent.eval.c5_audit (C5 core-diff & coupling auditor)."""
from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from agent.eval import c5_audit


class CountSlocTest(unittest.TestCase):
    def test_python_sloc_handles_comments_docstrings_and_strings(self) -> None:
        src = (
            '"""Module docstring\n'
            'spanning two lines.\n'
            '"""\n'
            '\n'
            '# Leading comment\n'
            'import os  # inline comment\n'
            '\n'
            'def fn():\n'
            '    """Function docstring."""\n'
            '    text = "# hash inside string"\n'
            '    multi = """line1\n'
            '# still inside string\n'
            'line3"""\n'
            '    return os.name, text, multi\n'
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'sample.py'
            p.write_text(src, encoding='utf-8')
            # Code lines:
            # import os (1) + def fn(): (1) + text = ... (1) + multi = 3 lines (3) + return (1) = 7
            self.assertEqual(c5_audit.count_sloc(p), 7)

    def test_empty_and_comment_only_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            empty = Path(tmp) / 'empty.py'
            empty.write_text('', encoding='utf-8')
            self.assertEqual(c5_audit.count_sloc(empty), 0)

            comments = Path(tmp) / 'comments.py'
            comments.write_text('# only\n\n   # comments\n"""doc"""\n', encoding='utf-8')
            self.assertEqual(c5_audit.count_sloc(comments), 0)

    def test_json_and_syntax_error_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            j = Path(tmp) / 'card.json'
            j.write_text('{\n  "game": "demo"\n\n}\n', encoding='utf-8')
            self.assertEqual(c5_audit.count_sloc(j), 3)

            broken = Path(tmp) / 'broken.py'
            broken.write_text('# comment\nx = (\n', encoding='utf-8')
            self.assertEqual(c5_audit.count_sloc(broken), 1)


class CheckCoreLeakageTest(unittest.TestCase):
    def test_detects_case_insensitive_hits_and_passes_clean_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clean = root / 'clean.py'
            clean.write_text('def register(plugin):\n    return plugin\n', encoding='utf-8')
            dirty = root / 'dirty.py'
            dirty.write_text(
                'TITLE = "Welcome to Night City"\n'
                'WEAPON = "weapon_dying_night"\n'
                '# reference to FLATLINED screen\n',
                encoding='utf-8',
            )
            missing = root / 'does_not_exist.py'

            self.assertEqual(c5_audit.check_core_leakage([clean, missing]), [])

            hits = c5_audit.check_core_leakage([clean, dirty])
            terms = {(h['line'], h['term']) for h in hits}
            self.assertEqual(terms, {(1, 'night city'), (2, 'dying_night'), (3, 'flatlined')})


class AuditFixtureAndCliTest(unittest.TestCase):
    def _build_fixture(self, root: Path, *, inject_leak: bool = False) -> None:
        agent = root / 'agent'
        (agent / 'world').mkdir(parents=True)
        (agent / 'runtime').mkdir(parents=True)
        (agent / 'tests').mkdir(parents=True)
        (agent / '__pycache__').mkdir(parents=True)

        # v2_generic
        leak_line = 'GAME = "Cyberpunk2077"\n' if inject_leak else 'VALUE = 1\n'
        (agent / 'plugins.py').write_text(f'# header\n{leak_line}def ok():\n    return True\n', encoding='utf-8')
        (agent / 'world' / 'topo_nav.py').write_text('class Topo:\n    pass\n', encoding='utf-8')

        # legacy_mission_bloat
        (agent / 'runtime' / 'mission_alpha.py').write_text('a = 1\nb = 2\n', encoding='utf-8')
        (agent / 'runtime' / 'route_beta.py').write_text('c = 3\n', encoding='utf-8')
        (agent / 'runtime' / 'threat_gamma.py').write_text('d = 4\n', encoding='utf-8')

        # core
        (agent / 'contracts.py').write_text('X = 10\nY = 20\n', encoding='utf-8')

        # tests & ignored pycache
        (agent / 'tests' / 'test_dummy.py').write_text('assert True\n', encoding='utf-8')
        (agent / '__pycache__' / 'ignored.py').write_text('SHOULD_NOT_COUNT = 1\n', encoding='utf-8')

        # games
        ga = root / 'games' / 'game_a'
        (ga / 'templates').mkdir(parents=True)
        (ga / 'templates' / 't1.png').write_bytes(b'png1')
        (ga / 'templates' / 't2.png').write_bytes(b'png2')
        (ga / 'gamecard.json').write_text(
            json.dumps({
                'game': 'game_a',
                'verified': True,
                'plugins': ['topo_v2', 'custom_a'],
                'rules': {'probe': {'allowed': ['wall_rub']}},
            }, indent=2),
            encoding='utf-8',
        )

        gb = root / 'games' / 'game_b'
        gb.mkdir(parents=True)
        (gb / 'gamecard.json').write_text(
            json.dumps({
                'game': 'game_b',
                'verified': False,
                'rules': {'probe': {'allowed': []}},
            }, indent=2),
            encoding='utf-8',
        )

    def test_audit_agent_tree_counts_games_and_clean_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._build_fixture(root, inject_leak=False)
            report = c5_audit.audit_agent_tree(root)

            buckets = report['buckets']
            self.assertEqual(buckets['v2_generic']['files'], 2)
            self.assertEqual(buckets['v2_generic']['sloc'], 5)
            self.assertEqual(buckets['legacy_mission_bloat']['files'], 3)
            self.assertEqual(buckets['legacy_mission_bloat']['sloc'], 4)
            self.assertEqual(buckets['core']['files'], 1)
            self.assertEqual(buckets['core']['sloc'], 2)
            self.assertEqual(buckets['tests']['files'], 1)
            self.assertEqual(buckets['tests']['sloc'], 1)

            self.assertEqual(report['summary']['production_files'], 6)
            self.assertEqual(report['summary']['production_sloc'], 11)
            self.assertTrue(report['leakage']['clean'])
            self.assertEqual(report['leakage']['hit_count'], 0)
            self.assertEqual(report['leakage']['checked_files'], ['plugins.py', 'world/topo_nav.py'])

            games = {g['game']: g for g in report['games']}
            self.assertEqual(set(games.keys()), {'game_a', 'game_b'})
            self.assertTrue(games['game_a']['verified'])
            self.assertTrue(games['game_a']['probe_enabled'])
            self.assertEqual(games['game_a']['template_files'], 2)
            self.assertEqual(games['game_a']['plugins'], ['topo_v2', 'custom_a'])
            self.assertFalse(games['game_b']['verified'])
            self.assertFalse(games['game_b']['probe_enabled'])
            self.assertEqual(games['game_b']['template_files'], 0)
            self.assertEqual(games['game_b']['plugins'], [])

            md = c5_audit.format_markdown(report)
            self.assertIn('# C5 Core-Diff & Coupling Audit', md)
            self.assertIn('CLEAN (0 hits)', md)
            self.assertIn('`game_a`', md)
            self.assertIn('topo_v2, custom_a', md)

    def test_cli_json_out_and_fail_on_leak(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._build_fixture(root, inject_leak=True)
            out_json = root / 'out' / 'c5.json'

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = c5_audit.main([
                    '--qa-dir', str(root),
                    '--json',
                    '--out', str(out_json),
                    '--fail-on-leak',
                ])
            self.assertEqual(rc, 1)
            parsed = json.loads(buf.getvalue())
            self.assertFalse(parsed['leakage']['clean'])
            self.assertEqual(parsed['leakage']['hit_count'], 1)
            self.assertEqual(parsed['leakage']['hits'][0]['file'], 'plugins.py')
            self.assertEqual(parsed['leakage']['hits'][0]['term'], 'cyberpunk')
            self.assertTrue(out_json.is_file())

            # Markdown output also lists the leak hit table
            md = c5_audit.format_markdown(parsed)
            self.assertIn('LEAKAGE DETECTED (1 hits)', md)
            self.assertIn('`cyberpunk`', md)


class RealRepoAuditTest(unittest.TestCase):
    def test_real_repo_plugins_has_zero_leakage(self) -> None:
        qa_dir = Path(__file__).resolve().parents[2]
        report = c5_audit.audit_agent_tree(qa_dir)

        self.assertIn('plugins.py', report['buckets']['v2_generic']['paths'])
        self.assertIn('plugins.py', report['leakage']['checked_files'])
        self.assertTrue(
            report['leakage']['clean'],
            f"Unexpected core leakage in v2_generic files: {report['leakage']['hits']}",
        )
        self.assertEqual(report['leakage']['hit_count'], 0)
        self.assertGreater(report['buckets']['core']['files'], 0)
        self.assertGreater(report['buckets']['legacy_mission_bloat']['files'], 0)

        game_names = {g['game'] for g in report['games']}
        self.assertIn('arena', game_names)
        self.assertIn('cyberpunk2077', game_names)

        md = c5_audit.format_markdown(report)
        self.assertIn('CLEAN (0 hits)', md)


if __name__ == '__main__':
    unittest.main()
