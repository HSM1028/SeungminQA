"""Navigator 실행 사이 기억(세션 시작 불러오기·끝 저장) 시험. 시험: python -m unittest agent.tests.test_nav_session"""
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from agent.runtime.navigator import NavParams
from agent.runtime.session import SessionOptions, _load_nav_memory, _save_nav
from agent.tests.test_nav_trees import game_files
from agent.world.place_memory import Outcome, PlaceStore


def opts(tmp, **kw):
    base = dict(game='cyberpunk2077', map_key='cp-test', nav_in=str(Path(tmp) / 'in.json'), nav_out=str(Path(tmp) / 'out.json'))
    base.update(kw)
    return SessionOptions(**base)


class NavSessionTest(unittest.TestCase):
    def setUp(self):
        self.card, _ = game_files('cyberpunk2077')
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.env = mock.patch.dict(os.environ, {'QA_NAV': '1'})
        self.env.start()
        self.addCleanup(self.env.stop)

    def report(self):
        return {'nav': {'per_choice': {}}}

    def store(self, memory):
        pid = memory.locate_key('r1|vhi')
        memory.record(pid, 'follow_route', Outcome(goal_delta=-0.5, floor_delta=0, new_place=False, stuck=False))
        return memory

    def test_flag_off_means_no_memory(self):
        with mock.patch.dict(os.environ, {'QA_NAV': '0'}):
            self.assertIsNone(_load_nav_memory(opts(self.tmp.name), self.card, []))

    def test_no_map_key_means_in_run_only(self):
        notes = []
        self.assertIsNone(_load_nav_memory(opts(self.tmp.name, map_key=None), self.card, notes))
        self.assertTrue(any('map_key' in n for n in notes))

    def test_missing_file_starts_fresh_with_card_weights(self):
        notes = []
        mem = _load_nav_memory(opts(self.tmp.name), self.card, notes)
        self.assertIsInstance(mem, PlaceStore)
        self.assertEqual(mem.weights, NavParams.from_spec(self.card.mission()['nav']).weights)
        self.assertTrue(any('없어 새 기억' in n for n in notes))

    def test_broken_file_raises_value_error(self):
        Path(self.tmp.name, 'in.json').write_text('{ not json', encoding='utf-8')
        with self.assertRaises(ValueError):
            _load_nav_memory(opts(self.tmp.name), self.card, [])

    def test_other_map_key_raises(self):
        o = opts(self.tmp.name)
        mem = self.store(_load_nav_memory(o, self.card, []))
        mem.save(o.nav_in)
        with self.assertRaises(ValueError):
            _load_nav_memory(opts(self.tmp.name, map_key='other'), self.card, [])

    def test_clean_run_saves_and_next_session_loads(self):
        o = opts(self.tmp.name)
        mem = self.store(_load_nav_memory(o, self.card, []))
        rep, notes = self.report(), []
        _save_nav(o, mem, 'done', [{'kind': 'tick_stats'}], {'frames': 10, 'grabbed': 10}, notes, rep)
        self.assertTrue(rep['nav']['store']['saved'])
        self.assertTrue(Path(o.nav_out).exists())
        again = _load_nav_memory(opts(self.tmp.name, nav_in=o.nav_out), self.card, [])
        stats = again.choice_stats(again.locate_key('r1|vhi'))
        self.assertTrue(stats)                      # 왕복 뒤에도 쌓은 결과가 있다

    def test_not_saved_when_contaminated_or_abnormal(self):
        o = opts(self.tmp.name)
        cases = [
            ('stopped', [], {}, 'end_reason'),                          # 계획된 종료만 저장한다
            ('interrupted', [], {}, 'end_reason'),
            ('game_exit', [], {}, 'end_reason'),
            ('done', [{'kind': 'stop_latched', 'data': {'source': 'f8'}}], {}, 'stop_latched'),
            ('done', [{'kind': 'stop_latched', 'data': {'source': 'error'}}], {}, 'stop_latched'),
            ('done', [{'kind': 'operator_input'}], {}, 'operator_input'),
            ('done', [{'kind': 'intervention_mark'}], {}, 'operator_input'),
            ('error: ValueError: x', [], {}, 'end_reason'),
            ('crash', [], {}, 'end_reason'),
            ('done', [], {'frames': 10, 'grabbed': 5}, 'capture_invalid'),
        ]
        for reason, events, stats, why in cases:
            mem = self.store(_load_nav_memory(o, self.card, []))
            rep, notes = self.report(), []
            _save_nav(o, mem, reason, events, stats, notes, rep)
            self.assertFalse(rep['nav']['store']['saved'], reason)
            self.assertIn(why, rep['nav']['store']['why_not_saved'])
            self.assertFalse(Path(o.nav_out).exists())
            self.assertTrue(notes)

    def test_no_nav_out_or_no_nav_report(self):
        o = opts(self.tmp.name, nav_out=None)
        rep = self.report()
        _save_nav(o, _load_nav_memory(o, self.card, []), 'done', [], {}, [], rep)
        self.assertEqual(rep['nav']['store']['why_not_saved'], 'no_nav_out')
        _save_nav(o, None, 'done', [], {}, [], None)        # 보고서가 없어도 예외 없음
        rep2 = {'ticks': 1}
        _save_nav(o, None, 'done', [], {}, [], rep2)
        self.assertNotIn('nav', rep2)



class NavCliTest(unittest.TestCase):
    def run_main(self, *argv):
        """run_session을 막아 둔다: 검사가 깨져도 실게임 세션이 시작되지 않는다."""
        from agent.__main__ import main
        brief = {'session': 's', 'out': 'o', 'end_reason': 'done', 'notes': [], 'events': 0, 'incidents': []}
        with mock.patch('agent.runtime.session.run_session', return_value=brief) as session, mock.patch('sys.stderr'),                 mock.patch('builtins.print'):
            try:
                return main(['run', '--game', 'cyberpunk2077', *argv]), session
            except SystemExit as exc:
                return exc.code, session

    def test_same_in_out_path_is_rejected_after_resolve(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / 'sub').mkdir()
            code, session = self.run_main('--map-key', 'k', '--nav-in', str(Path(d) / 'a.json'),
                                          '--nav-out', str(Path(d) / 'sub' / '..' / 'a.json'))
        self.assertEqual(code, 2)
        session.assert_not_called()

    def test_different_files_pass_the_check(self):
        with tempfile.TemporaryDirectory() as d:
            code, session = self.run_main('--map-key', 'k', '--nav-in', str(Path(d) / 'a.json'),
                                          '--nav-out', str(Path(d) / 'b.json'))
        session.assert_called_once()

    def test_nav_files_need_map_key(self):
        code, session = self.run_main('--nav-out', 'x.json')
        self.assertEqual(code, 2)
        session.assert_not_called()


if __name__ == '__main__':
    unittest.main()
