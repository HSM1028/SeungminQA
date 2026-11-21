"""research.cases 단위 시험. 실제 정의 파일과 시험 안의 dict를 쓴다."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

from agent.research import cases as rc

REAL = ['2d', '3d', 'action', 'strategy']


def good_groups():
    return rc.load_groups()


def good_case():
    return rc.load_case('2d')


class RealDefinitionsTest(unittest.TestCase):
    def test_groups_valid(self):
        groups = good_groups()
        self.assertEqual(rc.validate_groups(groups), [])
        self.assertEqual(sorted(groups), ['C1', 'C2', 'C3', 'E'])

    def test_list_cases(self):
        self.assertEqual(rc.list_cases(), sorted(REAL))

    def test_every_case_valid(self):
        groups = good_groups()
        for name in REAL:
            with self.subTest(case=name):
                case = rc.load_case(name)
                self.assertEqual(rc.validate_case(case, groups), [])
                self.assertEqual(case['case'], name)

    def test_find_testcase(self):
        case = good_case()
        self.assertEqual(rc.find_testcase(case, '2D-TC2')['level'], 'prediction')
        self.assertIsNone(rc.find_testcase(case, 'nope'))
        self.assertIsNone(rc.find_testcase('x', '2D-TC2'))

    def test_load_case_errors(self):
        with self.assertRaises(FileNotFoundError):
            rc.load_case('nope')
        with self.assertRaises(ValueError):
            rc.load_case('../groups')

    def test_load_case_bad_json(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / 'cases').mkdir()
            (Path(d) / 'cases' / 'bad.json').write_text('{', encoding='utf-8')
            with self.assertRaises(ValueError):
                rc.load_case('bad', d)
            self.assertEqual(rc.list_cases(d), ['bad'])
        self.assertEqual(rc.list_cases(Path(d) / 'missing'), [])


class ValidateGroupsTest(unittest.TestCase):
    def test_not_dict(self):
        for bad in (None, [], 'x', 3):
            self.assertTrue(rc.validate_groups(bad))

    def test_zero_experimental(self):
        g = good_groups()
        g['E']['role'] = 'comparison'
        self.assertTrue(any('실험군' in p for p in rc.validate_groups(g)))

    def test_two_experimental(self):
        g = good_groups()
        g['C1']['role'] = 'experimental'
        self.assertTrue(any('실험군' in p for p in rc.validate_groups(g)))

    def test_bad_fields(self):
        g = good_groups()
        g['C1']['driver'] = 'x'
        g['C2']['slm'] = 'yes'
        del g['C3']['title']
        g['E'] = 5
        problems = rc.validate_groups(g)
        self.assertTrue(any('C1.driver' in p for p in problems))
        self.assertTrue(any('C2.slm' in p for p in problems))
        self.assertTrue(any('C3.title' in p for p in problems))
        self.assertTrue(any('군 E' in p for p in problems))

    def test_empty(self):
        self.assertTrue(rc.validate_groups({}))


class ValidateCaseTest(unittest.TestCase):
    def setUp(self):
        self.groups = good_groups()
        self.case = copy.deepcopy(good_case())

    def check(self, needle):
        problems = rc.validate_case(self.case, self.groups)
        self.assertTrue(any(needle in p for p in problems), problems)

    def test_not_dict(self):
        for bad in (None, [], 'x', 3):
            self.assertTrue(rc.validate_case(bad, self.groups))

    def test_groups_not_dict_does_not_raise(self):
        self.assertTrue(rc.validate_case(self.case, None))
        self.assertTrue(rc.validate_case({}, {}))

    def test_missing_group_definition(self):
        del self.groups['C2']
        self.check("'C2'")

    def test_no_experimental_in_case(self):
        self.case['groups'] = ['C1', 'C2']
        self.check('실험군')

    def test_two_testcases(self):
        self.case['testcases'].pop()
        self.check('정확히 3개')

    def test_four_testcases(self):
        self.case['testcases'].append(copy.deepcopy(self.case['testcases'][0]))
        self.check('정확히 3개')

    def test_duplicate_level(self):
        self.case['testcases'][1]['level'] = 'recognition'
        self.check('level recognition')

    def test_duplicate_id(self):
        self.case['testcases'][1]['id'] = self.case['testcases'][0]['id']
        self.check('중복')

    def test_connected_without_game(self):
        self.case['subject']['game'] = None
        self.check('game이 null')

    def test_bad_subject_status(self):
        self.case['subject']['status'] = 'maybe'
        self.check('subject.status')

    def test_bad_testcase_fields(self):
        tc = self.case['testcases'][0]
        tc['mode'] = 'x'
        tc['procedure'] = []
        tc['measures'] = [1]
        tc['task'] = 'x'
        del tc['status']
        for needle in ('.mode', '.procedure', '.measures', '.task', '.status'):
            self.check(needle)

    def test_testcase_not_dict(self):
        self.case['testcases'][0] = 'x'
        self.check('객체가 아님')

    def test_pending_with_null_game_is_valid(self):
        case = rc.load_case('action')
        self.assertEqual(rc.validate_case(case, self.groups), [])

    def test_survives_garbage(self):
        garbage = {'case': 1, 'title': [], 'question': None, 'subject': 3, 'groups': {'a': 1},
                   'testcases': [None, 1, {'id': [], 'level': {}, 'mode': [], 'task': None}]}
        self.assertTrue(rc.validate_case(garbage, self.groups))
        self.assertTrue(rc.validate_case({'testcases': 'x', 'groups': [[]]}, self.groups))


if __name__ == '__main__':
    unittest.main()
