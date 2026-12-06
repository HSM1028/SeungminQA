"""장소 키 평가 도구(agent.eval.place_key_eval) 시험. 시험: python -m unittest agent.tests.test_place_key_eval"""
import unittest

import numpy as np

from agent.eval import place_key_eval as pk


def unit(*xs):
    v = np.array(xs, dtype=float)
    return v / np.linalg.norm(v)


class ClusterTest(unittest.TestCase):
    def test_ids_follow_similarity(self):
        v = np.array([unit(1, 0), unit(1, 0.05), unit(0, 1), unit(0.02, 1)])
        self.assertEqual(pk.cluster_online(v, 0.9), [0, 0, 1, 1])
        self.assertEqual(pk.cluster_online(v, 0.9999999), [0, 1, 2, 3])

    def test_bad_shape(self):
        with self.assertRaises(ValueError):
            pk.cluster_online(np.zeros(3), 0.5)


class ScoreTest(unittest.TestCase):
    def test_revisit_and_merge(self):
        ids = [0, 0, 1, 1, 0]
        times = [0, 100, 0, 10, 200]
        labels = [(0, 'a'), (1, 'a'), (2, 'b'), (3, 'b'), (4, 'b')]
        r = pk.score(ids, times, labels, 60)
        # 같은 라벨 쌍 중 간격 >= 60: (0,1) 같음, (2,4) 다름, (3,4) 다름
        self.assertEqual(r['revisit_pairs'], 3)
        self.assertAlmostEqual(r['revisit_rate'], 1 / 3)
        # 라벨 다른 쌍: a-b 6쌍 중 같은 id: (0,4) (1,4) (2,3)은 같은 라벨이라 제외 -> (0,4),(1,4)
        self.assertEqual(r['merge_pairs'], 6)
        self.assertAlmostEqual(r['merge_rate'], 2 / 6)
        ex = pk.score(ids, times, labels, 60, [('b', 'a')])
        self.assertEqual(ex['merge_pairs_excl'], 0)
        self.assertIsNone(ex['merge_rate_excl'])

    def test_no_pairs_is_none(self):
        r = pk.score([0], [0], [(0, 'a')])
        self.assertIsNone(r['revisit_rate'])


class PickTauTest(unittest.TestCase):
    def res(self, rv, mg):
        return {'revisit_rate': rv, 'merge_rate': mg}

    def test_prefers_passing_with_lowest_merge(self):
        taus = [0.7, 0.8, 0.9]
        rs = [self.res(0.9, 0.08), self.res(0.85, 0.02), self.res(0.5, 0.0)]
        self.assertEqual(pk.pick_tau(taus, rs), 0.8)

    def test_fallback_max_gap(self):
        taus = [0.7, 0.8]
        rs = [self.res(0.6, 0.4), self.res(0.5, 0.1)]
        self.assertEqual(pk.pick_tau(taus, rs), 0.8)

    def test_none_when_all_none(self):
        self.assertIsNone(pk.pick_tau([0.7], [self.res(None, None)]))


if __name__ == '__main__':
    unittest.main()
