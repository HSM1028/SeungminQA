import json
import tempfile
import unittest
from pathlib import Path

from agent.world import prior
from agent.world.prior import PRIOR_VERSION, load, save, snapshot

GAME = 'maze'
KEY = 'map-a'
STATS = {'exit': {'x': 1.5, 'z': -2.0, 'frames': 7, 'episodes': 3, 'refutes': 1},
         'terminal': {'x': 4.0, 'z': 9.25, 'frames': 3, 'episodes': 1, 'refutes': 0}}


def _doc(**over):
    doc = snapshot(GAME, KEY, STATS, 'run-1')
    doc.update(over)
    return doc


class PriorTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.path = Path(self._tmp.name) / 'prior.json'

    def _write(self, doc):
        self.path.write_text(json.dumps(doc), encoding='utf-8')

    def test_round_trip_keeps_landmarks(self):
        doc = snapshot(GAME, KEY, STATS, '지난 실행 EXP-009 한글 출처')
        save(doc, self.path)
        got = load(self.path, GAME, KEY)
        self.assertEqual(got, doc)
        self.assertEqual(got['landmarks']['exit'], {'x': 1.5, 'z': -2.0, 'frames': 7})
        self.assertEqual(got['source'], '지난 실행 EXP-009 한글 출처')
        self.assertEqual((got['version'], got['frame']), (PRIOR_VERSION, 'start_pose'))

    def test_snapshot_copies_only_x_z_frames(self):
        doc = snapshot(GAME, KEY, STATS, 's')
        for v in doc['landmarks'].values():
            self.assertEqual(set(v), {'x', 'z', 'frames'})
        self.assertEqual(doc['landmarks']['terminal'], {'x': 4.0, 'z': 9.25, 'frames': 3})

    def test_snapshot_rejects_empty_game_or_key(self):
        with self.assertRaises(ValueError):
            snapshot('', KEY, STATS, 's')
        with self.assertRaises(ValueError):
            snapshot(GAME, '', STATS, 's')

    def test_wrong_game_raises(self):
        save(_doc(), self.path)
        with self.assertRaises(ValueError):
            load(self.path, 'other', KEY)

    def test_wrong_map_key_raises(self):
        save(_doc(), self.path)
        with self.assertRaises(ValueError):
            load(self.path, GAME, 'map-b')

    def test_wrong_version_raises(self):
        save(_doc(version=PRIOR_VERSION + 1), self.path)
        with self.assertRaises(ValueError):
            load(self.path, GAME, KEY)

    def test_wrong_frame_raises(self):
        save(_doc(frame='world'), self.path)
        with self.assertRaises(ValueError):
            load(self.path, GAME, KEY)

    def test_non_dict_document_raises(self):
        self._write([1, 2])
        with self.assertRaises(ValueError):
            load(self.path, GAME, KEY)

    def test_bad_landmarks_shape_raises(self):
        for lms in ([], {'exit': 3}, {'exit': {'x': 1.0, 'z': 1.0}}, {'exit': {'x': 1.0, 'frames': 2}}):
            with self.subTest(lms=lms):
                self._write(_doc(landmarks=lms))
                with self.assertRaises(ValueError):
                    load(self.path, GAME, KEY)

    def test_non_finite_or_non_number_coordinate_raises(self):
        for bad in (float('nan'), float('inf'), True, '1.0'):
            for field in ('x', 'z'):
                with self.subTest(bad=bad, field=field):
                    entry = {'x': 1.0, 'z': 1.0, 'frames': 3}
                    entry[field] = bad
                    self._write(_doc(landmarks={'exit': entry}))
                    with self.assertRaises(ValueError):
                        load(self.path, GAME, KEY)

    def test_bad_frames_raises(self):
        for bad in (0, -1, 1.5, True):
            with self.subTest(bad=bad):
                self._write(_doc(landmarks={'exit': {'x': 1.0, 'z': 1.0, 'frames': bad}}))
                with self.assertRaises(ValueError):
                    load(self.path, GAME, KEY)

    def test_missing_file_and_broken_json_raise_value_error(self):
        with self.assertRaises(ValueError):
            load(self.path, GAME, KEY)
        self.path.write_text('{"version": 1,', encoding='utf-8')
        with self.assertRaises(ValueError):
            load(self.path, GAME, KEY)

    def test_save_is_atomic_and_leaves_no_tmp(self):
        save(snapshot(GAME, KEY, {'exit': {'x': 1.0, 'z': 2.0, 'frames': 3}}, 'first'), self.path)
        save(snapshot(GAME, KEY, {'exit': {'x': 5.0, 'z': 6.0, 'frames': 4}}, 'second'), self.path)
        self.assertEqual([p.name for p in self.path.parent.iterdir()], ['prior.json'])
        got = load(self.path, GAME, KEY)
        self.assertEqual(got['source'], 'second')
        self.assertEqual(got['landmarks']['exit'], {'x': 5.0, 'z': 6.0, 'frames': 4})


class NoForbiddenImportTest(unittest.TestCase):
    def test_module_imports(self):
        import ast
        import inspect
        tree = ast.parse(inspect.getsource(prior))
        names = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names += [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names.append(node.module or '')
        for name in names:
            self.assertNotIn(name.split('.')[0], ('agent', 'numpy'), name)


if __name__ == '__main__':
    unittest.main()
