"""세션의 표지 사전 지식 입출력(M5 W2). 세션 실행기의 도우미(_load_prior, _save_prior)와 명령줄 검사를 본다.
게임 창은 띄우지 않는다. 표지 문서의 형식 자체는 test_prior가, 에이전트가 미리 채우는 일은 test_landmark_wiring이 덮는다."""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from agent.__main__ import main
from agent.eval.prior_eval import score_pair
from agent.runtime.session import (SessionOptions, _load_prior, _note_unused_prior, _prior_summary,
                                   _save_prior)
from agent.world import prior

GAME = 'arena'
KEY = 'arena-seed3'
MARKS = {'exit': {'x': 1.5, 'z': -2.0, 'frames': 7, 'episodes': 2, 'refutes': 0, 'x0': 1.5, 'z0': -2.0},
         'terminal': {'x': 4.0, 'z': 9.25, 'frames': 5, 'episodes': 0, 'refutes': 0,
                      'x0': 4.0, 'z0': 9.25}}   # terminal은 미리 채운 채 못 봤다
OK_CAPTURE = {'frames': 100, 'grabbed': 95}


def report(memory=MARKS) -> dict:
    return {'landmarks': {'observed': {}, 'memory': memory}}


class TempDirTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)


class LoadTest(TempDirTest):
    def write(self, name='prior.json', key=KEY) -> Path:
        path = self.dir / name
        prior.save(prior.snapshot(GAME, key, MARKS, 'run-1'), path)
        return path

    def test_load_returns_the_document(self):
        notes: list = []
        doc = _load_prior(str(self.write()), KEY, GAME, notes)
        self.assertEqual(doc['map_key'], KEY)
        self.assertEqual(doc['source'], 'run-1')
        self.assertEqual(doc['landmarks']['exit'], {'x': 1.5, 'z': -2.0, 'frames': 7})
        self.assertEqual(notes, [])

    def test_load_without_map_in_is_none_and_silent(self):
        notes: list = []
        self.assertIsNone(_load_prior(None, KEY, GAME, notes))
        self.assertIsNone(_load_prior(None, None, GAME, notes))
        self.assertEqual(notes, [])

    def test_load_without_key_is_none_with_a_note(self):
        notes: list = []
        self.assertIsNone(_load_prior(str(self.write()), None, GAME, notes))
        self.assertEqual(len(notes), 1)
        self.assertTrue(notes[0].startswith('prior:'))

    def test_load_failure_is_none_with_a_note(self):
        other = self.write(key='arena-seed4')
        missing = self.dir / 'missing.json'
        for path in (other, missing):
            notes: list = []
            self.assertIsNone(_load_prior(str(path), KEY, GAME, notes), path.name)
            self.assertEqual(len(notes), 1, path.name)
            self.assertTrue(notes[0].startswith('prior: 불러오지 못해 지도 없이 돕니다: '), path.name)


class SaveTest(TempDirTest):
    def save(self, out, **over) -> tuple:
        args = {'map_out': str(out), 'map_key': KEY, 'game': GAME, 'source': 'run-2',
                'agent_report': report(), 'capture_stats': OK_CAPTURE}
        args.update(over)
        notes: list = []
        return _save_prior(notes=notes, **args), notes

    def test_save_writes_only_landmarks_seen_in_this_run(self):
        out = self.dir / 'prior.json'
        saved, notes = self.save(out)
        self.assertTrue(saved)
        self.assertEqual(notes, [])
        doc = prior.load(out, GAME, KEY)
        self.assertEqual(set(doc['landmarks']), {'exit'})
        self.assertEqual(doc['landmarks']['exit'], {'x': 1.5, 'z': -2.0, 'frames': 7})
        self.assertEqual(doc['source'], 'run-2')

    def test_save_writes_the_first_episode_position(self):
        out = self.dir / 'prior.json'
        memory = {'exit': {**MARKS['exit'], 'x': 9.0, 'z': 8.0, 'x0': 1.25, 'z0': -2.5}}   # 마지막 위치와 다르다
        saved, notes = self.save(out, agent_report=report(memory))
        self.assertTrue(saved)
        self.assertEqual(notes, [])
        self.assertEqual(prior.load(out, GAME, KEY)['landmarks']['exit'], {'x': 1.25, 'z': -2.5, 'frames': 7})

    def test_save_skips_a_landmark_without_a_finite_first_episode_position(self):
        out = self.dir / 'prior.json'
        exit_ = MARKS['exit']
        no_x0 = {k: v for k, v in exit_.items() if k != 'x0'}
        bad = {'a': no_x0, 'b': {**exit_, 'z0': float('nan')}, 'c': {**exit_, 'x0': float('inf')}}
        saved, notes = self.save(out, agent_report=report({**bad, 'exit': exit_}))
        self.assertTrue(saved)
        self.assertEqual(set(prior.load(out, GAME, KEY)['landmarks']), {'exit'})
        out.unlink()
        saved, notes = self.save(out, agent_report=report(bad))       # 남길 것이 없으면 저장하지 않는다
        self.assertFalse(saved)
        self.assertFalse(out.exists())
        self.assertEqual(len(notes), 1)

    def test_save_skipped_without_map_out_is_silent(self):
        saved, notes = self.save(None, map_out=None)
        self.assertFalse(saved)
        self.assertEqual(notes, [])
        self.assertEqual(list(self.dir.iterdir()), [])

    def test_save_skipped_without_key_has_a_note(self):
        out = self.dir / 'prior.json'
        saved, notes = self.save(out, map_key=None)
        self.assertFalse(saved)
        self.assertEqual(len(notes), 1)
        self.assertFalse(out.exists())

    def test_save_skipped_when_capture_is_invalid(self):
        out = self.dir / 'prior.json'
        saved, notes = self.save(out, capture_stats={'frames': 100, 'grabbed': 80})
        self.assertFalse(saved)
        self.assertFalse(out.exists())
        self.assertEqual(len(notes), 1)
        self.assertTrue(notes[0].startswith('prior:'))
        saved, notes = self.save(out, capture_stats={})              # 캡처 통계가 없으면 무효로 보지 않는다
        self.assertTrue(saved)

    def test_save_skipped_when_nothing_was_seen(self):
        out = self.dir / 'prior.json'
        unseen = {k: {**v, 'episodes': 0} for k, v in MARKS.items()}
        for memory in (unseen, {}):
            saved, notes = self.save(out, agent_report=report(memory))
            self.assertFalse(saved)
            self.assertFalse(out.exists())
            self.assertEqual(len(notes), 1)

    def test_save_skipped_without_landmark_memory(self):
        out = self.dir / 'prior.json'
        for agent_report in (None, {'landmarks': None}, {}):
            saved, notes = self.save(out, agent_report=agent_report)
            self.assertFalse(saved)
            self.assertFalse(out.exists())
            self.assertEqual(len(notes), 1)

    def test_save_creates_the_parent_folder(self):
        out = self.dir / 'a' / 'b' / 'prior.json'
        saved, notes = self.save(out)
        self.assertTrue(saved)
        self.assertEqual(notes, [])
        self.assertIn('exit', prior.load(out, GAME, KEY)['landmarks'])

    def test_save_failure_is_false_with_a_note(self):
        blocker = self.dir / 'blocker'
        blocker.write_text('파일', encoding='utf-8')
        saved, notes = self.save(blocker / 'prior.json')              # 부모가 파일이라 폴더를 만들 수 없다
        self.assertFalse(saved)
        self.assertEqual(len(notes), 1)


class UnusedPriorTest(unittest.TestCase):
    DOC = {'map_key': KEY, 'landmarks': {}}

    def test_unused_prior_leaves_a_note(self):
        notes: list = []
        _note_unused_prior(self.DOC, None, notes)
        self.assertEqual(len(notes), 1)
        self.assertTrue(notes[0].startswith('prior: 표지 파일을 읽었지만 채운 표지가 없습니다'))

    def test_used_or_absent_prior_leaves_no_note(self):
        notes: list = []
        _note_unused_prior(None, None, notes)
        _note_unused_prior(self.DOC, {'map_key': KEY, 'source': 'run-1', 'seeded': ['exit']}, notes)
        self.assertEqual(notes, [])


class SummaryTest(unittest.TestCase):
    class FakeAgent:
        def __init__(self, prior):
            self.prior = prior

    def opt(self, **over) -> SessionOptions:
        args = {'game': GAME, 'map_in': 'in.json', 'map_out': 'out.json', 'map_key': KEY}
        args.update(over)
        return SessionOptions(**args)

    def test_prior_summary_has_the_keys_the_scorer_reads(self):
        loaded = {'map_key': KEY, 'source': 'run-1', 'seeded': ['exit']}
        got = _prior_summary(self.opt(), self.FakeAgent(loaded), True)
        self.assertEqual(set(got), {'key', 'in', 'out', 'loaded', 'saved'})
        self.assertEqual(got, {'key': KEY, 'in': 'in.json', 'out': 'out.json', 'loaded': True, 'saved': True})
        self.assertFalse(_prior_summary(self.opt(), self.FakeAgent(None), False)['loaded'])
        self.assertFalse(_prior_summary(self.opt(), None, False)['loaded'])

    def test_prior_summaries_make_a_valid_pair_for_the_scorer(self):
        path = str(Path(tempfile.gettempdir()) / 'prior.json')
        first = _prior_summary(self.opt(map_in=None, map_out=path), self.FakeAgent(None), True)
        run1 = {'name': 'a', 'valid': True, 'reasons': [],
                'task': {'terminal_on_s': 50.0, 'complete_s': 400.0, 'completed': True}}
        run2 = {'name': 'a', 'valid': True, 'reasons': [],
                'task': {'terminal_on_s': 50.0, 'complete_s': 150.0, 'completed': True}}

        def pair(map_in):
            second = _prior_summary(self.opt(map_in=map_in, map_out=None),
                                    self.FakeAgent({'map_key': KEY, 'source': 'run-1', 'seeded': ['exit']}), False)
            return score_pair(run1, run2, {'prior': first}, {'prior': second})

        self.assertTrue(pair(path)['valid'], pair(path)['reasons'])
        self.assertFalse(pair(str(Path(tempfile.gettempdir()) / 'other.json'))['valid'])


class CliTest(unittest.TestCase):
    def exit_code(self, *flags) -> int:
        with mock.patch('agent.runtime.session.run_session', side_effect=AssertionError('게임을 띄우면 안 된다')), \
                contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as caught:
                main(['run', '--game', GAME, *flags])
        return caught.exception.code

    def test_cli_requires_the_key_with_map_flags(self):
        self.assertEqual(self.exit_code('--map-in', 'in.json'), 2)
        self.assertEqual(self.exit_code('--map-out', 'out.json'), 2)
        self.assertEqual(self.exit_code('--map-in', 'in.json', '--map-out', 'out.json'), 2)

    def test_cli_passes_the_map_flags_to_the_options(self):
        seen = {}

        def fake(opt):
            seen['opt'] = opt
            return {'session': 's', 'out': 'o', 'end_reason': 'done', 'notes': [], 'events': 0, 'incidents': []}

        with mock.patch('agent.runtime.session.run_session', side_effect=fake), \
                contextlib.redirect_stdout(io.StringIO()):
            code = main(['run', '--game', GAME, '--map-in', 'in.json', '--map-out', 'out.json', '--map-key', KEY])
        self.assertEqual(code, 0)
        self.assertEqual((seen['opt'].map_in, seen['opt'].map_out, seen['opt'].map_key), ('in.json', 'out.json', KEY))

    def test_session_options_default_to_no_map(self):
        opt = SessionOptions(game=GAME)
        self.assertEqual((opt.map_in, opt.map_out, opt.map_key), (None, None, None))


if __name__ == '__main__':
    unittest.main()
