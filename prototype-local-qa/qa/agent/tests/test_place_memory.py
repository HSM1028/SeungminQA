"""장소 기억 저장소(agent.world.place_memory) 시험: 같은 벡터는 같은 id, 저장·읽기 왕복, 이어 쌓기, 깨진 파일 ValueError.
시험: python -m unittest agent.tests.test_place_memory"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from agent.world.place_memory import CosineKeyer, Outcome, PlaceStore, RewardWeights

W = RewardWeights(goal=1.0, floor=10.0, new_place=2.0, stuck=3.0)


def unit(*xs):
    v = np.array(xs, dtype=float)
    return v / np.linalg.norm(v)


A, B = unit(1, 0, 0), unit(0, 1, 0)


def store(tau=0.9):
    return PlaceStore('cyberpunk2077', 'lobby', CosineKeyer(tau), W)


class KeyTest(unittest.TestCase):
    def test_same_vector_same_id_and_far_vector_new_id(self):
        s = store()
        a = s.locate(A)
        self.assertEqual(s.locate(A), a)
        self.assertNotEqual(s.locate(B), a)
        self.assertEqual(s.place_count(), 2)

    def test_create_false_does_not_make_place(self):
        s = store()
        self.assertIsNone(s.locate(A, create=False))
        self.assertEqual(s.place_count(), 0)

    def test_bad_vectors_raise(self):
        s = store()
        s.locate(A)
        for bad in ([1.0, 0.0], [float('nan'), 0.0, 0.0], []):
            with self.assertRaises(ValueError):
                s.locate(bad)


class KeyDetailTest(unittest.TestCase):
    def test_create_false_does_not_move_centroid(self):
        s = store(0.5)
        s.locate(A)
        before = s.keyer.export()
        self.assertEqual(s.locate(unit(1, 0.5, 0), create=False), 'p0')
        self.assertEqual(s.keyer.export(), before)

    def test_zero_vector_raises(self):
        with self.assertRaises(ValueError):
            store().locate([0.0, 0.0, 0.0])

    def test_same_ids_as_eval_clustering(self):
        from agent.eval import place_key_eval as pk
        rng = np.random.default_rng(0)
        vecs = rng.normal(size=(60, 16))
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        for tau in (-0.2, 0.2, 0.4):
            k = CosineKeyer(tau)
            self.assertEqual([int(k.locate(v)[1:]) for v in vecs], pk.cluster_online(vecs, tau))

    def test_round_trip_768_dim_keeps_clustering(self):
        rng = np.random.default_rng(1)
        vecs = rng.normal(size=(30, 768))
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        s = store(0.1)
        for v in vecs[:20]:
            s.locate(v)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'm.json'
            s.save(p)
            t = PlaceStore.load(p, 'cyberpunk2077', 'lobby', W)
        self.assertEqual([s.locate(v) for v in vecs[20:]], [t.locate(v) for v in vecs[20:]])

    def test_opaque_key(self):
        s = store()
        a = s.locate_key('sig-1')
        self.assertEqual(a, 'k:sig-1')
        self.assertEqual(s.locate_key('sig-1'), a)
        s.locate(A)
        s.record(a, 'x', Outcome())
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'm.json'
            s.save(p)
            t = PlaceStore.load(p, 'cyberpunk2077', 'lobby', W)
        self.assertEqual(t.choice_stats('k:sig-1')['x'].tried, 1)
        self.assertEqual(t.locate(unit(0, 0, 1)), 'p1')
        with self.assertRaises(ValueError):
            s.locate_key('')


class OpaqueOnlyTest(unittest.TestCase):
    def test_no_keyer_round_trip(self):
        s = PlaceStore('cyberpunk2077', 'lobby', None, W)
        k = s.locate_key('sig')
        s.visit(k)
        s.record(k, 'x', Outcome(floor_delta=1))
        with self.assertRaises(ValueError):
            s.locate(A)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'm.json'
            s.save(p)
            t = PlaceStore.load(p, 'cyberpunk2077', 'lobby', W)
            self.assertEqual(t.to_doc(), s.to_doc())
            self.assertEqual((t.visits(k), t.choice_stats(k)['x'].floor_changed), (1, 1))
            doc = json.loads(p.read_text(encoding='utf-8'))
            doc['places']['p0'] = {'visits': 0, 'choices': {}}
            p.write_text(json.dumps(doc), encoding='utf-8')
            with self.assertRaises(ValueError):
                PlaceStore.load(p, 'cyberpunk2077', 'lobby', W)


class RewardTest(unittest.TestCase):
    def test_mean_reward_equals_reward_function(self):
        s = store()
        p = s.locate(A)
        outs = [Outcome(goal_delta=-4.0, floor_delta=1, new_place=True, extra=0.5), Outcome(stuck=True, extra=-1.0),
                Outcome(goal_delta=2.0, floor_delta=-1)]
        for o in outs:
            s.record(p, 'c', o)
        self.assertAlmostEqual(s.choice_stats(p)['c'].mean_reward, sum(W.reward(o) for o in outs) / 3)
        self.assertAlmostEqual(W.reward(outs[0]), 4 + 10 + 2 + 0.5)

    def test_extra_round_trips_and_old_docs_load(self):
        s = store()
        p = s.locate(A)
        s.record(p, 'c', Outcome(extra=1.5))
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / 'm.json'
            s.save(f)
            self.assertEqual(PlaceStore.load(f, 'cyberpunk2077', 'lobby', W).choice_stats(p)['c'].mean_reward, 1.5)
            doc = json.loads(f.read_text(encoding='utf-8'))
            del doc['places'][p]['choices']['c']['extra_sum']  # 옛 형식
            f.write_text(json.dumps(doc), encoding='utf-8')
            self.assertEqual(PlaceStore.load(f, 'cyberpunk2077', 'lobby', W).choice_stats(p)['c'].mean_reward, 0.0)
            doc['places'][p]['choices']['c']['extra_sum'] = 'x'
            f.write_text(json.dumps(doc), encoding='utf-8')
            with self.assertRaises(ValueError):
                PlaceStore.load(f, 'cyberpunk2077', 'lobby', W)

    def test_bad_extra_raises(self):
        s = store()
        p = s.locate(A)
        with self.assertRaises(ValueError):
            s.record(p, 'c', Outcome(extra=float('nan')))
        for bad in (Outcome(extra=float('nan')), Outcome(goal_delta=float('inf')), Outcome(extra='x')):
            with self.assertRaises(ValueError):
                W.reward(bad)
            with self.assertRaises(ValueError):
                s.record(p, 'c', bad)
        self.assertEqual(dict(s.choice_stats(p)), {})  # 실패한 기록이 선택지를 만들지 않는다

    def test_store_fits_protocol(self):
        from agent.world.place_memory import PlaceMemory
        names = [n for n in dir(PlaceMemory) if not n.startswith('_')]
        self.assertIn('locate_key', names)
        for n in names:
            self.assertTrue(callable(getattr(PlaceStore, n)), n)


class RecordTest(unittest.TestCase):
    def test_stats_accumulate(self):
        s = store()
        p = s.locate(A)
        s.visit(p)
        s.visit(p)
        s.record(p, 'up', Outcome(goal_delta=-4.0, floor_delta=1, new_place=True))
        s.record(p, 'up', Outcome(goal_delta=0.0, stuck=True))
        st = s.choice_stats(p)['up']
        self.assertEqual((st.tried, st.floor_changed, st.new_place, st.stuck), (2, 1, 1, 1))
        # (4 + 10 + 2) + (-3) = 13 / 2
        self.assertAlmostEqual(st.mean_reward, 6.5)
        self.assertAlmostEqual(st.mean_goal_delta, -2.0)
        self.assertEqual(s.visits(p), 2)

    def test_unknown_place_and_empty_choice_raise(self):
        s = store()
        p = s.locate(A)
        with self.assertRaises(ValueError):
            s.visit('nope')
        with self.assertRaises(ValueError):
            s.record(p, '', Outcome())
        self.assertEqual(dict(s.choice_stats(p)), {})


class PersistTest(unittest.TestCase):
    def filled(self):
        s = store()
        a, b = s.locate(A), s.locate(B)
        s.visit(a)
        s.record(a, 'left', Outcome(goal_delta=-1.0))
        s.record(b, 'right', Outcome(floor_delta=-1, stuck=True))
        return s, a, b

    def test_round_trip_and_continue(self):
        s, a, b = self.filled()
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'm.json'
            s.save(p)
            self.assertEqual([f.name for f in Path(d).iterdir()], ['m.json'])
            t = PlaceStore.load(p, 'cyberpunk2077', 'lobby', W)
            self.assertEqual(t.to_doc(), s.to_doc())
            self.assertEqual(t.locate(A), a)  # 다음 실행이 같은 벡터를 같은 id로 본다
            self.assertEqual(t.place_count(), 2)
            t.record(a, 'left', Outcome(goal_delta=-3.0))
            self.assertEqual(t.choice_stats(a)['left'].tried, 2)
            c = t.locate(unit(0, 0, 1))
            self.assertEqual(c, 'p2')  # id가 이어진다

    def bad(self, mutate=None, text=None, game='cyberpunk2077', map_key='lobby'):
        s, _, _ = self.filled()
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'm.json'
            s.save(p)
            if text is not None:
                p.write_text(text, encoding='utf-8')
            elif mutate:
                doc = json.loads(p.read_text(encoding='utf-8'))
                mutate(doc)
                p.write_text(json.dumps(doc), encoding='utf-8')
            with self.assertRaises(ValueError):
                PlaceStore.load(p, game, map_key, W)

    def test_broken_files_raise_value_error(self):
        self.bad(text='{not json')
        self.bad(text='[]')
        self.bad(lambda d: d.update(version=99))
        self.bad(game='other')
        self.bad(map_key='other')
        self.bad(lambda d: d['keyer'].update(name='x'))
        self.bad(lambda d: d['keyer']['params'].update(tau='high'))
        self.bad(lambda d: d['keyer']['centroids']['p0'].update(sum=[]))
        self.bad(lambda d: d['keyer']['centroids']['p0'].update(n=0))
        self.bad(lambda d: d['keyer']['centroids']['p0'].update(sum=[0.0, 0.0, 0.0]))
        self.bad(lambda d: d['places'].pop('p1'))  # 중심은 있는데 장소가 없다
        self.bad(lambda d: d['places'].update(p7={'visits': 0, 'choices': {}}))  # 중심 없는 장소
        self.bad(lambda d: d['keyer']['centroids'].update(p5=d['keyer']['centroids']['p1']))  # id 건너뜀
        self.bad(lambda d: d['places']['p0'].update(visits=-1))
        self.bad(lambda d: d['places']['p1']['choices']['right'].update(tried=0))
        self.bad(lambda d: d['places']['p1']['choices']['right'].update(stuck='x'))

    def test_missing_file_raises(self):
        with self.assertRaises(ValueError):
            PlaceStore.load('/no/such/file.json', 'g', 'm', W)


if __name__ == '__main__':
    unittest.main()
