"""탐색 기억 저장 형식(agent.world.explore_memory) 시험: 저장·읽기 왕복, 게임·맵 키가 다르면 ValueError, frontier 집계.
시험: python -m unittest agent.tests.test_explore_memory"""
import json
import tempfile
import unittest
from pathlib import Path

from agent.world import explore_memory as em

CELLS = {
    '0,0': {'visits': 5, 'vertical': {'tried': 2, 'moved': 1, 'floor_changed': 0}},
    '1,0': {'visits': 2},
    '0,1': {'visits': 1},
}


def doc():
    return em.snapshot('cyberpunk2077', 'lobby', CELLS, 4.0, 'run-1')


class RoundTripTest(unittest.TestCase):
    def test_snapshot_fills_missing_vertical_with_zeros(self):
        self.assertEqual(doc()['cells']['1,0'], {'visits': 2, 'vertical': {'tried': 0, 'moved': 0, 'floor_changed': 0}})

    def test_save_then_load_round_trips_and_leaves_no_tmp_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'mem.json'
            em.save(doc(), p)
            self.assertEqual(em.load(p, 'cyberpunk2077', 'lobby'), doc())
            self.assertEqual([f.name for f in Path(d).iterdir()], ['mem.json'])

    def test_empty_game_map_or_bad_cell_size_is_rejected(self):
        for args in (('', 'lobby', 4.0), ('g', '', 4.0), ('g', 'm', 0), ('g', 'm', float('nan')), ('g', 'm', True)):
            with self.assertRaises(ValueError, msg=args):
                em.snapshot(args[0], args[1], {}, args[2], 's')


class KeyAndFormatTest(unittest.TestCase):
    def write(self, d, data):
        p = Path(d) / 'm.json'
        p.write_text(json.dumps(data), encoding='utf-8')
        return p

    def test_other_game_or_map_key_raises(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'm.json'
            em.save(doc(), p)
            with self.assertRaisesRegex(ValueError, '다른 게임'):
                em.load(p, 'gta5', 'lobby')
            with self.assertRaisesRegex(ValueError, '다른 맵'):
                em.load(p, 'cyberpunk2077', 'service-floor')

    def test_missing_file_bad_json_version_and_frame_raise(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                em.load(Path(d) / 'none.json', 'g', 'm')
            bad = Path(d) / 'bad.json'
            bad.write_text('{', encoding='utf-8')
            with self.assertRaises(ValueError):
                em.load(bad, 'g', 'm')
            for patch in ({'version': 2}, {'frame': 'world'}, {'cell_size': 0}, {'cells': []}):
                p = self.write(d, {**doc(), **patch, 'game': 'cyberpunk2077', 'map_key': 'lobby'})
                with self.assertRaises(ValueError, msg=patch):
                    em.load(p, 'cyberpunk2077', 'lobby')

    def test_bad_cells_raise(self):
        bad_cells = [
            {'x,y': {'visits': 1}},
            {'0,0': {}},
            {'0,0': {'visits': -1}},
            {'0,0': {'visits': 1.5}},
            {'0,0': {'visits': True}},
            {'0,0': {'visits': 1, 'vertical': {'tried': 1, 'moved': 2, 'floor_changed': 0}}},
            {'0,0': {'visits': 1, 'vertical': {'tried': 2, 'moved': 1, 'floor_changed': 2}}},
            {'0,0': {'visits': 1, 'vertical': {'tried': 1, 'moved': 1}}},
        ]
        with tempfile.TemporaryDirectory() as d:
            for cells in bad_cells:
                p = self.write(d, {**doc(), 'cells': cells})
                with self.assertRaises(ValueError, msg=cells):
                    em.load(p, 'cyberpunk2077', 'lobby')
                with self.assertRaises(ValueError, msg=cells):
                    em.snapshot('g', 'm', cells, 4.0, 's')


class FrontierTest(unittest.TestCase):
    def test_single_cell_has_four_open_sides(self):
        d = em.snapshot('g', 'm', {'0,0': {'visits': 1}}, 1.0, 's')
        self.assertEqual(em.frontier(d), [(0, 0, 4)])

    def test_frontier_counts_unvisited_neighbors_and_skips_enclosed_cells(self):
        cells = {em.cell_key(x, y): {'visits': 1} for x in (-1, 0, 1) for y in (-1, 0, 1)}      # 3x3 덩어리
        d = em.snapshot('g', 'm', cells, 1.0, 's')
        got = {(x, y): n for x, y, n in em.frontier(d)}
        self.assertNotIn((0, 0), got)                                # 가운데는 사방이 가 본 칸
        self.assertEqual(got[(1, 1)], 2)                             # 모서리: 바깥 이웃 둘
        self.assertEqual(got[(1, 0)], 1)                             # 변 가운데: 바깥 이웃 하나
        self.assertEqual(len(got), 8)

    def test_zero_visit_cells_do_not_count_as_visited(self):
        d = em.snapshot('g', 'm', {'0,0': {'visits': 1}, '1,0': {'visits': 0}}, 1.0, 's')
        self.assertEqual(em.frontier(d), [(0, 0, 4)])                # 1,0은 방문 0이라 열린 이웃이다

    def test_summary_totals(self):
        s = em.summary(doc())
        self.assertEqual(s, {'visited': 3, 'visits': 8, 'frontier': 3, 'tried': 2, 'moved': 1, 'floor_changed': 0})

    def test_cells_of_bins_points_with_floor_division_and_counts_visits(self):
        got = em.cells_of([(0.5, 0.5), (3.9, 0.1), (4.0, 0.0), (-0.1, -0.1)], 4.0)
        self.assertEqual({k: v['visits'] for k, v in got.items()}, {'0,0': 2, '1,0': 1, '-1,-1': 1})
        with self.assertRaises(ValueError):
            em.cells_of([(float('inf'), 0.0)], 4.0)
        with self.assertRaises(ValueError):
            em.cells_of([], 0)


if __name__ == '__main__':
    unittest.main()
