"""eval.cue_eval 시험. 손으로 만든 거리·점수 열과 합성 header를 쓴다(녹화·깊이 모델·torch에 의존하지 않는다)."""
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from agent.eval import cue_eval
from agent.eval.arena_geom import ArenaGeometry
from agent.eval.cue_eval import RunCues
from agent.world.gamecard import GameCard

CARD_PATH = Path(__file__).resolve().parents[2] / 'games' / 'arena' / 'gamecard.json'


def make_cues(n, t=None, near=None, d_front=None, fwd=None, **kw):
    """n개 프레임의 RunCues. 지정하지 않은 열은 '아무것도 없음'으로 채운다."""
    base = dict(
        name='t/s0', t=np.arange(n) * 0.1 if t is None else np.asarray(t, dtype=float),
        turning=np.zeros(n, dtype=bool), near=np.zeros(n) if near is None else np.asarray(near, dtype=float),
        d_front=np.full(n, 6.0) if d_front is None else np.asarray(d_front, dtype=float),
        fwd=np.ones(n, dtype=bool) if fwd is None else np.asarray(fwd, dtype=bool),
        door_pred=np.zeros(n, dtype=bool), door_bearing=np.zeros(n), door_ids=[()] * n,
        door_primary_bearing=np.full(n, np.nan), prompt_pred=np.zeros(n, dtype=bool),
        prompt_label=np.full(n, -1, dtype=np.int8), prompt_near_term=np.zeros(n, dtype=bool),
        strip_truth=np.zeros((0, 16)), strip_cheap=np.zeros((0, 16)), strip_depth=None)
    base.update(kw)
    return RunCues(**base)


# 접근 구간 둘과 잘못 멈춤 하나가 든 손 대본(프레임 간격 0.1 s).
#  A: 6 5 3 2 1.2 0.7  점수 0 0 0 .8 .9 .9  -> 구간은 (5 m 프레임 ~ 0.7 m 프레임). 1.2 m에서 멈춤이 선다(.8 .9가 두 번 이어짐).
#  B: 6 3.5 1.5 0.6    점수 0 0 0 0         -> 멈춤 없음.
#  F: 6 6 6            점수 .9 .9 0         -> 정면 6 m에서 멈춤 조건이 선다(잘못 멈춤 1회).
D = [6, 5, 3, 2, 1.2, 0.7, 6, 3.5, 1.5, 0.6, 6, 6, 6]
S = [0, 0, 0, .8, .9, .9, 0, 0, 0, 0, .9, .9, 0]


class SequenceTest(unittest.TestCase):
    def test_seq_gap와_frame_dt(self):
        t = np.arange(5) * 0.1
        self.assertAlmostEqual(cue_eval.seq_gap(t), 0.35)
        self.assertEqual(cue_eval.seq_gap([0.0]), 0.35)
        dt = cue_eval.frame_dt([0.0, 0.1, 0.2, 5.0], 0.35)
        np.testing.assert_allclose(dt, [0.1, 0.1, 0.35, 0.1])

    def test_streak는_시간이_벌어지면_다시_센다(self):
        t = [0.0, 0.1, 0.2, 1.0, 1.1]
        got = cue_eval.streak_lengths([1, 1, 1, 1, 0], t, 0.7, 0.35)
        self.assertEqual(list(got), [1, 2, 3, 1, 0])

    def test_접근_구간_나누기(self):
        t = np.arange(len(D)) * 0.1
        segs = cue_eval.approach_segments(D, [True] * len(D), t, 0.35)
        self.assertEqual(segs, [(1, 5), (6, 9)])

    def test_전진이_끊기거나_정답이_없으면_구간을_버린다(self):
        t = np.arange(len(D)) * 0.1
        fwd = [True] * len(D)
        fwd[3] = False
        self.assertEqual(cue_eval.approach_segments(D, fwd, t, 0.35), [(6, 9)])
        d = list(D)
        d[2] = float('nan')
        self.assertEqual(cue_eval.approach_segments(d, [True] * len(D), t, 0.35), [(6, 9)])

    def test_시간이_끊기면_구간을_버린다(self):
        t = np.arange(len(D)) * 0.1
        t[3:] += 2.0
        self.assertEqual(cue_eval.approach_segments(D, [True] * len(D), t, 0.35), [(6, 9)])

    def test_4m_넘는_데서_시작하지_않은_구간은_세지_않는다(self):
        d = [3.0, 2.0, 1.0, 0.5]
        self.assertEqual(cue_eval.approach_segments(d, [True] * 4, np.arange(4) * 0.1, 0.35), [])

    def test_멈춤률과_잘못_멈춤_기대값(self):
        t = np.arange(len(D)) * 0.1
        ty = cue_eval.stop_tally(S, D, [True] * len(D), t, stop=0.7, frames=2)
        self.assertEqual(ty['segments'], [(True, 1.2), (False, None)])
        self.assertEqual(ty['false_stops'], 1)
        # 정면 3 m 넘는 프레임: 6 5 | 6 3.5 | 6 6 6 = 7장 x 0.1 s
        self.assertAlmostEqual(ty['free_s'], 0.7)
        st = cue_eval.tally_stats(ty)
        self.assertEqual(st['segments'], 2)
        self.assertAlmostEqual(st['stop_rate'], 0.5)
        self.assertAlmostEqual(st['stop_dist_median_m'], 1.2)
        self.assertAlmostEqual(st['stop_dist_p10_m'], 1.2)
        self.assertAlmostEqual(st['false_per_30s'], 30.0 / 0.7)
        self.assertEqual(st['stopped_beyond_3m'], 0)

    def test_frames가_크면_멈춤이_서지_않는다(self):
        t = np.arange(len(D)) * 0.1
        ty = cue_eval.stop_tally(S, D, [True] * len(D), t, stop=0.7, frames=4)
        self.assertEqual(ty['segments'], [(False, None), (False, None)])
        self.assertEqual(ty['false_stops'], 0)

    def test_구간이_없으면_멈춤률은_None(self):
        st = cue_eval.tally_stats(cue_eval.stop_tally([0, 0], [6, 6], [True, True], [0.0, 0.1], 0.7, 2))
        self.assertIsNone(st['stop_rate'])
        self.assertEqual(st['false_stops'], 0)

    def test_합치기(self):
        t = np.arange(len(D)) * 0.1
        one = cue_eval.stop_tally(S, D, [True] * len(D), t, 0.7, 2)
        both = cue_eval.tally_stats(cue_eval.merge_tallies([one, one]))
        self.assertEqual(both['segments'], 4)
        self.assertEqual(both['false_stops'], 2)
        self.assertAlmostEqual(both['free_s'], 1.4)


class SweepTest(unittest.TestCase):
    def _saw(self, seed, n_saws=40):
        rng = np.random.default_rng(seed)
        d, s = [], []
        for _ in range(n_saws):
            ds = np.concatenate([np.linspace(6.0, 0.5, 20), np.full(5, 6.0)]) + rng.normal(0, 0.1, 25)
            d += list(ds)
            s += list(np.clip(1.0 - ds / 6.0 + rng.normal(0, 0.2, 25), 0.0, 1.0))
        return np.array(d), np.array(s)

    def test_stop이_높을수록_멈춤률은_줄어든다(self):
        for seed in (3, 4, 5):
            d, s = self._saw(seed)
            run = make_cues(len(d), near=s, d_front=d)
            sweep = cue_eval.near_wall_metrics([run], 0.7, 2)['sweep']
            rates = [r['stop_rate'] for r in sweep]
            self.assertEqual([r['stop'] for r in sweep], list(cue_eval.STOP_GRID))
            self.assertTrue(all(a >= b for a, b in zip(rates, rates[1:])), rates)
            self.assertGreater(rates[0], rates[-1])

    def test_같은_구간에서_stop이_높을수록_멈춘_거리는_가깝다(self):
        d, s = self._saw(5)
        t = np.arange(len(d)) * 0.1
        segs = [cue_eval.stop_tally(s, d, np.ones(len(d), bool), t, stop, 2)['segments']
                for stop in cue_eval.STOP_GRID]
        for lo, hi in zip(segs, segs[1:]):
            for (ok_lo, d_lo), (ok_hi, d_hi) in zip(lo, hi):
                if ok_hi:
                    self.assertTrue(ok_lo)
                    self.assertGreaterEqual(d_lo, d_hi)

    def test_제안은_멈춤률_조건을_만족하는_것_중_잘못_멈춤이_가장_적다(self):
        rows = [{'stop': 0.5, 'stop_rate': 1.0, 'false_per_30s': 3.0},
                {'stop': 0.6, 'stop_rate': 0.95, 'false_per_30s': 0.5},
                {'stop': 0.7, 'stop_rate': 0.90, 'false_per_30s': 0.5},
                {'stop': 0.8, 'stop_rate': 0.80, 'false_per_30s': 0.0}]
        self.assertEqual(cue_eval.suggest_stop(rows), 0.6)        # 0.7과 같은 값이면 낮은 stop
        self.assertIsNone(cue_eval.suggest_stop(rows[3:]))
        self.assertIsNone(cue_eval.suggest_stop([{'stop': 0.5, 'stop_rate': None, 'false_per_30s': None}]))


class DoorTruthTest(unittest.TestCase):
    ROOMS = [{'id': 0, 'module': 'room', 'cell': [0, 0]}, {'id': 1, 'module': 'room', 'cell': [0, 1]}]
    DOORS = [{'id': 0, 'a': 0, 'b': 1, 'pos': [0, 0, 6], 'door': True, 'bug': None}]
    HEADER = {'rooms': ROOMS, 'doors': DOORS}
    HFOV = 107.5

    def _truth(self, x, z, yaw, t_ns, open_ns=None):
        geo = ArenaGeometry(self.HEADER, open_ns)
        return cue_eval.door_truth(geo, cue_eval.door_boxes(self.HEADER), open_ns or {}, x, z, yaw, t_ns,
                                   self.HFOV, 0.04)

    def test_문_상자는_칸_경계에_선다(self):
        self.assertEqual(cue_eval.door_boxes(self.HEADER), {0: (-1.2, 1.2, 5.9, 6.1)})
        self.assertEqual(cue_eval.door_boxes({'rooms': self.ROOMS, 'doors': [dict(self.DOORS[0], door=False)]}), {})

    def test_닫힌_문이_정면에_보인다(self):
        seen = self._truth(0.0, 0.0, 0.0, 100)
        self.assertEqual(list(seen), [0])
        width, bearing, dist = seen[0]
        self.assertAlmostEqual(dist, 5.9, delta=0.05)             # 가장 가까운 광선은 정면에서 약간 비껴 있다
        self.assertAlmostEqual(bearing, 0.0, places=6)
        self.assertGreater(width, 0.1)                            # 5.9 m 앞의 2.4 m 폭: 화면 폭의 약 15 %

    def test_왼쪽으로_치우치면_방위가_음수(self):
        bearing = self._truth(3.0, 0.0, 0.0, 100)[0][1]
        self.assertLess(bearing, -10.0)

    def test_열린_뒤에는_보이지_않는다(self):
        open_ns = {0: 500}
        self.assertEqual(list(self._truth(0.0, 0.0, 0.0, 499, open_ns)), [0])
        self.assertEqual(self._truth(0.0, 0.0, 0.0, 500, open_ns), {})

    def test_등지고_있거나_10m_넘게_멀면_보이지_않는다(self):
        self.assertEqual(self._truth(0.0, 0.0, 180.0, 100), {})
        self.assertEqual(self._truth(0.0, -5.0, 0.0, 100), {})    # 문까지 10.9 m

    def test_max_m을_풀면_먼_문도_거리와_함께_돌려준다(self):
        geo = ArenaGeometry(self.HEADER)
        seen = cue_eval.door_truth(geo, cue_eval.door_boxes(self.HEADER), {}, 0.0, -5.0, 0.0, 100, self.HFOV, 0.04,
                                   max_m=math.inf)
        self.assertAlmostEqual(seen[0][2], 10.9, delta=0.1)

    def test_다른_벽에_가려지면_보이지_않는다(self):
        # 0번 칸 안에서 서쪽 벽(x=-5.7)을 보고 있으면 문은 시야 밖이다.
        self.assertEqual(self._truth(0.0, 0.0, -90.0, 100), {})


class PromptLabelTest(unittest.TestCase):
    def test_읽기_나누기(self):
        reads = [(10.0, 'press e'), (20.0, 'Hold E 28%'), (30.0, 'Terminal ON'), (40.0, 'a'), (41.0, 'presse')]
        press, term = cue_eval.split_prompt_reads(reads)
        self.assertEqual(press, [10.0, 20.0, 41.0])
        self.assertEqual(term, [30.0])

    def test_press와_hold_읽기를_나눈다(self):
        reads = [(10.0, 'press e'), (20.0, 'Hold E 28%'), (30.0, 'Terminal ON'), (41.0, 'presse')]
        self.assertEqual(cue_eval.split_prompt_kinds(reads), ([10.0, 41.0], [20.0]))

    def test_press와_hold_재현율을_따로_낸다(self):
        run = make_cues(5, prompt_pred=[True, True, True, False, False],
                        prompt_label=np.array([1, 1, 1, 1, 0], dtype=np.int8),
                        prompt_hold=np.array([False, False, True, True, False]))
        m = cue_eval.prompt_metrics([run])
        self.assertEqual((m['positive_frames_press'], m['recall_press']), (2, 1.0))
        self.assertEqual((m['positive_frames_hold'], m['recall_hold']), (2, 0.5))
        self.assertAlmostEqual(m['recall'], 0.75)

    def test_hold_구분이_없으면_따로_내지_않는다(self):
        m = cue_eval.prompt_metrics([make_cues(2, prompt_pred=[True, False],
                                               prompt_label=np.array([1, 1], dtype=np.int8))])
        self.assertIsNone(m['recall_press'])
        self.assertIsNone(m['recall_hold'])

    def test_양성_음성_나누기(self):
        t = [9.6, 9.8, 9.95, 10.0, 10.1, 12.0, 13.5, 14.0, 20.0, 29.0, 30.5, 50.0]
        label, near_term = cue_eval.label_prompt_frames(t, [10.0, 20.0], [30.0])
        self.assertEqual(list(label), [-1, 1, 1, 1, -1, -1, 0, 0, 1, 0, 0, 0])
        self.assertEqual([bool(v) for v in near_term],
                         [False] * 9 + [True, True, False])

    def test_안내_읽기가_없으면_모두_음성(self):
        label, near_term = cue_eval.label_prompt_frames([1.0, 2.0], [], [])
        self.assertEqual(list(label), [0, 0])
        self.assertFalse(near_term.any())

    def test_안내_지표(self):
        t = np.arange(6) * 0.1
        run = make_cues(6, t=t, prompt_pred=[True, False, True, False, True, False],
                        prompt_label=np.array([1, 1, 0, 0, 0, -1], dtype=np.int8),
                        prompt_near_term=[False, False, False, False, True, False])
        m = cue_eval.prompt_metrics([run])
        self.assertEqual(m['positive_frames'], 2)
        self.assertAlmostEqual(m['recall'], 0.5)
        self.assertEqual(m['negative_frames'], 3)
        self.assertAlmostEqual(m['false_rate'], 2 / 3)
        self.assertEqual(m['negative_frames_excl_terminal_on'], 2)
        self.assertAlmostEqual(m['false_rate_excl_terminal_on'], 0.5)


class DoorMetricsTest(unittest.TestCase):
    def test_재현율_오탐_방위_오차(self):
        run = make_cues(
            6, door_pred=[True, False, True, False, False, True],
            door_ids=[(1,), (1,), (), (), (), ()], door_bearing=[10.0, 0, 3.0, 0, 0, 5.0],
            door_primary_bearing=[8.0, 6.0, np.nan, np.nan, np.nan, np.nan])
        m = cue_eval.door_metrics([run], 0.04)
        self.assertEqual(m['positive_frames'], 2)
        self.assertAlmostEqual(m['recall'], 0.5)
        self.assertAlmostEqual(m['per_door']['1']['recall'], 0.5)
        self.assertEqual(m['negative_frames'], 4)
        self.assertAlmostEqual(m['false_ratio'], 0.5)
        self.assertEqual(m['false_events'], 2)                    # 프레임 2의 참과 프레임 5의 참은 따로 센 사건
        self.assertAlmostEqual(m['negative_min'], 0.4 / 60.0)
        self.assertAlmostEqual(m['false_per_min'], 2 / (0.4 / 60.0))
        self.assertAlmostEqual(m['bearing_error_deg_median'], 2.0)

    def test_이어진_오탐은_한_사건(self):
        run = make_cues(4, door_pred=[True, True, False, True])
        self.assertEqual(cue_eval.door_metrics([run], 0.04)['false_events'], 2)

    def test_10m_너머에_보이는_문_프레임은_따로_센다(self):
        run = make_cues(5, door_pred=[True, True, False, True, False], door_far=np.array([True, True, True, False, False]))
        m = cue_eval.door_metrics([run], 0.04)
        self.assertEqual(m['negative_frames'], 5)
        self.assertEqual(m['false_events'], 2)                    # [0,1]과 [3]
        self.assertEqual(m['far_door_frames'], 3)
        self.assertAlmostEqual(m['far_door_seen_ratio'], 2 / 3)
        self.assertEqual(m['false_events_excl_far_door'], 1)      # 먼 문 프레임을 뺀 [3]
        self.assertAlmostEqual(m['false_per_min_excl_far_door'], 1 / (0.2 / 60.0))

    def test_회전_중_프레임은_뺀다(self):
        run = make_cues(3, door_pred=[True, True, True], turning=[True, False, False])
        m = cue_eval.door_metrics([run], 0.04)
        self.assertEqual(m['negative_frames'], 2)


class StripMetricsTest(unittest.TestCase):
    def test_점수가_정답_순서와_같으면_AUROC_1(self):
        truth = np.array([[1.0, 5.0, 9.0, 2.0], [8.5, 3.0, 6.0, 1.0]])
        score = np.array([[0.1, 0.6, 0.9, 0.2], [0.9, 0.2, 0.7, 0.1]])
        m = cue_eval.strip_metrics(score, truth)
        self.assertEqual(m['auroc_open_4m'], 1.0)
        self.assertEqual(m['auroc_beyond_8m_vs_4to8'], 1.0)
        self.assertEqual(m['best_is_farthest_within_1m'], 1.0)
        self.assertAlmostEqual(m['best_true_median_m'], 8.75)
        self.assertAlmostEqual(m['all_strips_true_median_m'], 4.0)

    def test_가장_높은_띠가_먼_띠가_아니면_센다(self):
        truth = np.array([[9.0, 2.0]])
        m = cue_eval.strip_metrics(np.array([[0.1, 0.9]]), truth)
        self.assertEqual(m['best_is_farthest_within_1m'], 0.0)
        self.assertEqual(m['auroc_open_4m'], 0.0)

    def test_open_min_표(self):
        truth = np.array([[1.0, 5.0, 9.0, 2.0]])
        score = np.array([[0.1, 0.6, 0.9, 0.55]])
        r = cue_eval.open_min_sweep(score, truth, grid=(0.2, 0.5, 0.8))
        rows = {x['open_min']: x for x in r['rows']}
        self.assertAlmostEqual(rows[0.2]['precision'], 2 / 3)      # 세 띠가 열려 보임, 둘이 진짜
        self.assertAlmostEqual(rows[0.2]['recall'], 1.0)
        self.assertAlmostEqual(rows[0.5]['precision'], 2 / 3)
        self.assertAlmostEqual(rows[0.8]['precision'], 1.0)
        self.assertAlmostEqual(rows[0.8]['recall'], 0.5)
        self.assertEqual(r['suggested'], 0.2)                      # F1 0.8 대 0.8 대 0.667 -> 같으면 낮은 값

    def test_열린_띠가_하나도_없으면_정밀도는_None(self):
        r = cue_eval.open_min_sweep(np.array([[0.1, 0.2]]), np.array([[9.0, 9.0]]), grid=(0.5,))
        self.assertIsNone(r['rows'][0]['precision'])
        self.assertIsNone(r['suggested'])

    def test_값싼_띠_단서는_무늬가_많은_쪽이_크다(self):
        rng = np.random.default_rng(0)
        img = np.full((720, 1280, 3), 128, dtype=np.uint8)
        img[:, 640:] = rng.integers(0, 256, size=(720, 640, 3), dtype=np.uint8)
        edges = cue_eval.cheap_strip_edges(img, rois=[(0.0, 0.0, 0.2, 0.1)])
        self.assertEqual(len(edges), 16)
        # 무늬 없는 쪽(가림 영역 포함)의 가장 큰 값보다 무늬 있는 쪽의 가장 작은 값이 몇 배 크다(절대 문턱은 쓰지 않는다)
        flat, busy = edges[:7].max(), edges[9:].min()
        self.assertLess(flat, 0.01)
        self.assertGreater(busy, 5 * max(flat, 0.005))


class DepthStopTest(unittest.TestCase):
    def test_깊이_근접은_정면_띠의_먼_정도를_뒤집은_값(self):
        strips = np.zeros((2, 16))
        strips[0, 7], strips[0, 8], strips[0, 6] = 0.2, 0.4, 0.9
        strips[1, :] = 1.0
        np.testing.assert_allclose(cue_eval.depth_near(strips, 2), [0.6, 0.0])
        np.testing.assert_allclose(cue_eval.depth_near(strips, 4), [0.1, 0.0])     # 가운데 4개는 6번 띠(0.9)를 포함

    def test_깊이_멈춤_조건은_10Hz와_5Hz가_다르다(self):
        score, t = [0, 1, 1, 1, 0, 0], np.arange(6) * 0.1
        self.assertEqual(list(cue_eval.depth_fire(score, t, 0.5, 2, 1)), [False, False, True, True, False, False])
        # 5 Hz 위상 0: 관측 0, 2, 4번 프레임의 값 0 1 0. 직전 관측 값을 다음 프레임까지 둔다.
        self.assertEqual(list(cue_eval.depth_fire(score, t, 0.5, 1, 2, 0)), [False, False, True, True, False, False])
        self.assertEqual(list(cue_eval.depth_fire(score, t, 0.5, 2, 2, 0)), [False] * 6)
        # 위상 1: 관측 1, 3, 5번 프레임의 값 1 1 0이라 두 번 연속이 3번에서 선다.
        self.assertEqual(list(cue_eval.depth_fire(score, t, 0.5, 2, 2, 1)), [False, False, False, True, True, False])

    def test_fire_tally는_stop_tally와_같다(self):
        t = np.arange(len(D)) * 0.1
        fire = cue_eval.fire_from_scores(S, t, 0.7, 2, 0.35)
        self.assertEqual(cue_eval.fire_tally(fire, D, [True] * len(D), t, 0.35),
                         cue_eval.stop_tally(S, D, [True] * len(D), t, 0.7, 2))
        self.assertEqual(cue_eval.approach_outcomes(fire, D, [True] * len(D), t, 0.35), [(1, 5, 4), (6, 9, None)])

    def test_결합_규칙은_또는이다(self):
        n = 8
        near = np.array([0, 0, 0.9, 0.9, 0, 0, 0, 0])
        strips = np.ones((n, 16))                                   # 깊이 근접 0
        strips[5:7, 7:9] = 0.0                                      # 5, 6번 프레임만 깊이 근접 1
        run = make_cues(n, near=near, depth_seq=strips)
        cheap = {'a': 0.8, 'cheap_frames': 2}
        depth = {'b': 0.9, 'center': 2, 'n': 2, 'div': 1}
        self.assertEqual(list(cue_eval.rule_fire(run, cheap)), [False, False, False, True, False, False, False, False])
        self.assertEqual(list(cue_eval.rule_fire(run, depth)), [False] * 6 + [True, False])
        self.assertEqual(list(cue_eval.rule_fire(run, {**cheap, **depth})),
                         [False, False, False, True, False, False, True, False])

    def test_5Hz_통계는_두_위상을_합친다(self):
        n = len(D)
        run = make_cues(n, near=S, d_front=D, depth_seq=np.ones((n, 16)))       # 깊이는 아무것도 못 본다
        st10 = cue_eval.rule_stats([run], {'b': 0.5, 'center': 2, 'n': 1, 'div': 1})
        st5 = cue_eval.rule_stats([run], {'b': 0.5, 'center': 2, 'n': 1, 'div': 2})
        self.assertEqual((st10['segments'], st10['stopped']), (2, 0))
        self.assertEqual((st5['segments'], st5['stopped']), (4, 0))
        only_cheap = cue_eval.rule_stats([run], {'a': 0.7, 'cheap_frames': 2})
        self.assertAlmostEqual(only_cheap['stop_rate'], 0.5)

    def test_제안_규칙(self):
        def row(rate, false, p10, tag):
            return {'stop_rate': rate, 'false_per_30s': false, 'stop_dist_p10_m': p10, 'tag': tag}
        a, b, c = row(0.95, 0.5, 1.2, 'a'), row(0.92, 0.2, 0.6, 'b'), row(0.95, 0.3, 1.0, 'c')
        found = cue_eval.propose_rule([a, b, c])
        self.assertEqual((found['status'], found['rule']['tag']), ('found', 'c'))
        self.assertEqual((found['meet_rate_and_false'], found['meet_all']), (3, 2))
        far = row(0.5, 3.0, 1.0, 'd')
        closest = cue_eval.propose_rule([b, far])
        self.assertEqual((closest['status'], closest['rule']['tag']), ('closest', 'b'))
        self.assertAlmostEqual(closest['gap']['stop_dist_p10_m'], 0.2)
        self.assertEqual(closest['gap']['stop_rate'], 0.0)
        self.assertEqual(closest['meet_rate_and_false'], 1)
        self.assertEqual(cue_eval.propose_rule([row(None, None, None, 'x')])['status'], 'none')

    def test_못_멈춘_구간의_프레임_경로(self):
        n = len(D)
        run = make_cues(n, near=S, d_front=D, paths=[f'f{i}.jpg' for i in range(n)], depth_seq=np.zeros((n, 16)))
        miss = cue_eval.missed_segments([run], {'a': 0.7, 'cheap_frames': 2})
        self.assertEqual(len(miss), 1)
        self.assertEqual((miss[0]['start_path'], miss[0]['last_path'], miss[0]['end_path']),
                         ('f6.jpg', 'f8.jpg', 'f9.jpg'))
        self.assertAlmostEqual(miss[0]['d_end_m'], 0.6)
        self.assertEqual(miss[0]['peak_cheap_near'], 0.0)
        self.assertEqual(miss[0]['peak_depth_near_c2'], 1.0)
        # 개수 제한: 같은 구간이 여러 번이면 고르게 줄인다
        t = np.arange(40 * 4) * 0.1
        run4 = make_cues(40 * 4, t=t, near=np.zeros(160), d_front=np.tile([6, 3, 1.5, 0.6], 40),
                         paths=[f'g{i}' for i in range(160)])
        self.assertEqual(len(cue_eval.missed_segments([run4], {'a': 0.7, 'cheap_frames': 2}, limit=5)), 5)

    def test_잘못_멈춤_진단은_정면_거리와_가운데_띠_정답을_본다(self):
        n = 6
        d = np.array([6.0, 6.0, 6.0, 6.0, 6.0, 6.0])
        near = np.array([0, 0.9, 0.9, 0, 0, 0])                    # 1번 프레임에서 멈춤 조건(2번 연속은 2번 프레임)이 선다
        truth = np.full((n, 16), 9.0)
        truth[2, 7] = 2.0                                           # 2번 프레임: 가운데 두 띠(7, 8번)의 정답이 모두 가깝다
        truth[2, 8] = 2.5
        run = make_cues(n, near=near, d_front=d, strip_truth=truth)
        diag = cue_eval.false_stop_diag([run], {'a': 0.7, 'cheap_frames': 2})
        self.assertEqual(diag['count'], 1)
        self.assertEqual(diag['d_front_median_m'], 6.0)
        self.assertEqual(diag['center_strips_truth_median_m'], 2.5)
        self.assertEqual(diag['center_strips_truth_le_3m_ratio'], 1.0)
        self.assertEqual(cue_eval.false_stop_diag([run], {'a': 0.99, 'cheap_frames': 2}), {'count': 0})

    def test_깊이_멈춤_채점_종단(self):
        rng = np.random.default_rng(1)
        d, s = [], []
        for _ in range(30):
            ds = np.concatenate([np.linspace(6.0, 0.5, 20), np.full(5, 6.0)]) + rng.normal(0, 0.1, 25)
            d += list(ds)
            s += list(np.clip(1.0 - ds / 6.0 + rng.normal(0, 0.2, 25), 0.0, 1.0))
        d, s = np.array(d), np.array(s)
        n = len(d)
        far = np.clip(d / 6.0 + rng.normal(0, 0.05, n), 0.0, 1.0)
        run = make_cues(n, near=s, d_front=d, paths=[f'f{i}' for i in range(n)],
                        depth_seq=np.repeat(far[:, None], 16, axis=1))
        res = cue_eval.depth_stop_eval([run])
        self.assertEqual(len(res['cheap_baseline']), 27)
        self.assertEqual(len(res['depth_only']), 2 * (3 + 2) * len(cue_eval.DEPTH_GRID))
        self.assertEqual(len(res['combo']), 2 * 4 * len(cue_eval.COMBO_A) * len(cue_eval.COMBO_B))
        self.assertGreater(res['auroc_d_lt']['depth_near_c2']['lt_1p5'], 0.9)
        self.assertIn(res['proposal']['status'], ('found', 'closest'))
        self.assertIn('chosen_rule', res['missed_segments'])
        # 문턱이 높을수록 멈춤률은 줄어든다(10 Hz, 한 번)
        rows = [r for r in res['depth_only'] if r['center'] == 2 and r['hz'] == 10 and r['n'] == 1]
        rates = [r['stop_rate'] for r in rows]
        self.assertTrue(all(x >= y for x, y in zip(rates, rates[1:])), rates)
        import json
        json.dumps(cue_eval._round(res))


class JudgeTest(unittest.TestCase):
    def test_통과선_경계(self):
        self.assertEqual(cue_eval.judge(0.90, 'ge', 0.90), 'pass')
        self.assertEqual(cue_eval.judge(0.899, 'ge', 0.90), 'fail')
        self.assertEqual(cue_eval.judge(1.0, 'le', 1.0), 'pass')
        self.assertEqual(cue_eval.judge(1.01, 'le', 1.0), 'fail')

    def test_값이_없으면_NOT_RUN(self):
        self.assertEqual(cue_eval.judge(None, 'ge', 0.9), 'NOT_RUN')
        self.assertEqual(cue_eval.judge(float('nan'), 'le', 1.0), 'NOT_RUN')
        with self.assertRaises(ValueError):
            cue_eval.judge(1.0, 'eq', 1.0)

    def test_항목별_판정과_범위(self):
        v = cue_eval.verdicts({'near_wall_auroc_lt_1p5': 0.93, 'false_stop_per_30s': 2.0,
                               'prompt_false_rate': 0.01},
                              {'near_wall_auroc_lt_1p5': [0.91, 0.95]})
        self.assertEqual(v['near_wall_auroc_lt_1p5']['verdict'], 'pass')
        self.assertEqual(v['near_wall_auroc_lt_1p5']['run_range'], [0.91, 0.95])
        self.assertEqual(v['false_stop_per_30s']['verdict'], 'fail')
        self.assertEqual(v['prompt_false_rate']['verdict'], 'pass')
        self.assertEqual(v['strip_open_auroc_depth']['verdict'], 'NOT_RUN')
        self.assertEqual(set(v), set(cue_eval.PASS_LINES))


class EvaluateTest(unittest.TestCase):
    def test_깊이_없이_합성_실행을_채점한다(self):
        card = GameCard.load(CARD_PATH)
        run = make_cues(len(D), near=S, d_front=D)
        m = cue_eval.evaluate([run], card)
        self.assertNotIn('depth', m['strips'])
        self.assertEqual(m['near_wall']['card_frames'], card.near_wall()['frames'])
        vals = cue_eval.verdict_values(m)
        self.assertIsNone(vals['strip_open_auroc_depth'])
        self.assertIsNone(vals['door_recall_door1'])
        v = cue_eval.verdicts(vals, cue_eval.run_ranges({run.name: m}))
        self.assertEqual(v['strip_open_auroc_depth']['verdict'], 'NOT_RUN')
        self.assertEqual(v['approach_stop_rate']['verdict'], 'fail')     # 0.5 < 0.90
        self.assertIsNotNone(m['near_wall']['auroc']['lt_1p5'])

    def test_결과는_JSON으로_쓸_수_있다(self):
        import json
        card = GameCard.load(CARD_PATH)
        m = cue_eval.evaluate([make_cues(len(D), near=S, d_front=D)], card)
        json.dumps(cue_eval._round(m))


class RunArgTest(unittest.TestCase):
    def test_폴더와_truth를_나눈다(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / 's0'
            d.mkdir()
            f = Path(tmp) / 's0-truth.jsonl'
            f.write_text('{}', encoding='utf-8')
            self.assertEqual(cue_eval.split_run_arg(f'{d}:{f}'), (str(d), str(f)))
            with self.assertRaises(ValueError):
                cue_eval.split_run_arg(f'{d}:{Path(tmp) / "none.jsonl"}')
            with self.assertRaises(ValueError):
                cue_eval.split_run_arg(str(d))

    def test_타임라인에서_전진_구간과_안내_읽기를_뽑는다(self):
        import json
        with tempfile.TemporaryDirectory() as tmp:
            rows = [
                {'t_ns': 1_000, 'kind': 'input_sent', 'data': {'key': 'w', 'down': True}},
                {'t_ns': 2_000, 'kind': 'input_sent', 'data': {'key': 'w', 'down': False}},
                {'t_ns': 3_000, 'kind': 'input_sent', 'data': {'key': 'd', 'down': True}},
                {'t_ns': 4_000, 'kind': 'input_sent', 'data': {'key': 'w', 'down': True}},
                {'t_ns': 5_000, 'kind': 'intent', 'data': {'kind': 'release_all'}},
                {'t_ns': 6_000, 'kind': 'input_sent', 'data': {'key': 'w', 'down': True}},
                {'t_ns': 7_000_000_000, 'kind': 'text_read', 'data': {'roi': 'prompt', 'text': 'press e'}},
                {'t_ns': 8_000_000_000, 'kind': 'text_read', 'data': {'roi': 'task', 'text': 'press e'}}]
            (Path(tmp) / 'timeline.jsonl').write_text(
                '\n'.join(json.dumps(r) for r in rows) + '\n깨진 줄\n', encoding='utf-8')
            spans, reads = cue_eval.read_timeline(tmp)
            self.assertEqual(spans, [(1_000, 2_000), (4_000, 5_000), (6_000, 8_000_000_000)])
            self.assertEqual(reads, [(7.0, 'press e')])
            flags = cue_eval.forward_flags([500, 1_500, 3_000, 4_500, 5_500, 7_000], spans)
            self.assertEqual([bool(f) for f in flags], [False, True, False, True, False, True])


if __name__ == '__main__':
    unittest.main()
