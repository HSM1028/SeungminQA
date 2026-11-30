"""돌아온 곳 확인 시험. 서술자가 맞는 옛 장면으로 위치를 고치는 LoopCloser(agent.world.loopclose)."""
import math
import unittest

import numpy as np

from agent.world.loopclose import Closure, LoopCloser, LoopConfig

S = 1_000_000_000
E0 = [1.0, 0.0, 0.0, 0.0]
E1 = [0.0, 1.0, 0.0, 0.0]
E01 = [1 / math.sqrt(2), 1 / math.sqrt(2), 0.0, 0.0]    # E0와 제곱 L2 거리 약 0.586
NEAR = [math.cos(0.3), math.sin(0.3), 0.0, 0.0]          # E0와 제곱 L2 거리 약 0.089


def cfg(**kw):
    args = dict(accept_dist=0.5, min_age_ns=10 * S)
    args.update(kw)
    return LoopConfig(**args)


def closer(**kw):
    """(0, 0)에서 방향 0, E0를 본 기억 하나(시각 0)를 가진 LoopCloser."""
    c = LoopCloser(cfg(**kw))
    assert c.observe(0, 0.0, 0.0, 0.0, E0) is None
    return c


class MatchTest(unittest.TestCase):
    def test_first_visit_has_no_correction(self):
        c = LoopCloser(cfg())
        self.assertIsNone(c.observe(0, 3.0, 4.0, 0.0, E0))
        self.assertEqual(c.offset, (0.0, 0.0))
        self.assertEqual(c.keyframes, 1)
        self.assertEqual(c.correct(3.0, 4.0), (3.0, 4.0))

    def test_return_corrects_to_remembered_place(self):
        c = closer()
        r = c.observe(10 * S, 3.0, -1.0, 0.0, E0)
        self.assertIsInstance(r, Closure)
        self.assertEqual((r.t_ns, r.keyframe, r.keyframe_t_ns), (10 * S, 0, 0))
        self.assertAlmostEqual(r.dist, 0.0)
        self.assertAlmostEqual(r.dx, -3.0)
        self.assertAlmostEqual(r.dz, 1.0)
        self.assertAlmostEqual(r.radius_m, 5.5)
        self.assertAlmostEqual(c.offset[0], -3.0)
        self.assertAlmostEqual(c.offset[1], 1.0)
        x, z = c.correct(3.0, -1.0)
        self.assertAlmostEqual(x, 0.0)
        self.assertAlmostEqual(z, 0.0)
        self.assertEqual(c.keyframes, 2)

    def test_too_recent_memory_is_skipped(self):
        c = closer()
        self.assertIsNone(c.observe(10 * S - 1, 0.0, 0.0, 0.0, E0))
        c = closer()
        self.assertIsNotNone(c.observe(10 * S, 0.0, 0.0, 0.0, E0))      # 정확히 min_age_ns면 후보다

    def test_yaw_difference_over_limit_is_skipped(self):
        c = closer(yaw_deg=22.5)
        self.assertIsNone(c.observe(10 * S, 0.0, 0.0, 30.0, E0))
        c = closer(yaw_deg=22.5)
        self.assertIsNotNone(c.observe(10 * S, 0.0, 0.0, 22.5, E0))

    def test_yaw_wraps_around_360(self):
        c = LoopCloser(cfg(yaw_deg=2.0))
        c.observe(0, 0.0, 0.0, 359.0, E0)
        self.assertIsNotNone(c.observe(10 * S, 0.0, 0.0, 1.0, E0))      # 2도 차이
        c = LoopCloser(cfg(yaw_deg=2.0))
        c.observe(0, 0.0, 0.0, 359.0, E0)
        self.assertIsNone(c.observe(10 * S, 0.0, 0.0, 3.0, E0))         # 4도 차이
        c = LoopCloser(cfg(yaw_deg=22.5))
        c.observe(0, 0.0, 0.0, 350.0, E0)
        self.assertIsNotNone(c.observe(10 * S, 0.0, 0.0, 10.0, E0))     # 20도 차이
        c = LoopCloser(cfg(yaw_deg=22.5))
        c.observe(0, 0.0, 0.0, 340.0, E0)
        self.assertIsNone(c.observe(10 * S, 0.0, 0.0, 10.0, E0))        # 30도 차이
        c = LoopCloser(cfg(yaw_deg=22.5))
        c.observe(0, 0.0, 0.0, -170.0, E0)
        self.assertIsNotNone(c.observe(10 * S, 0.0, 0.0, 180.0, E0))    # -180~180 표기와 섞여도 10도 차이

    def test_outside_radius_is_skipped(self):
        c = closer()
        self.assertIsNone(c.observe(10 * S, 5.6, 0.0, 0.0, E0))         # 반경 5.5
        c = closer()
        self.assertIsNotNone(c.observe(10 * S, 5.4, 0.0, 0.0, E0))

    def test_descriptor_over_threshold_is_skipped(self):
        c = closer(accept_dist=0.5)
        self.assertIsNone(c.observe(10 * S, 0.0, 0.0, 0.0, E1))         # 거리 2
        c = closer(accept_dist=0.5)
        self.assertIsNone(c.observe(10 * S, 0.0, 0.0, 0.0, E01))        # 거리 0.586
        c = closer(accept_dist=0.6)
        self.assertIsNotNone(c.observe(10 * S, 0.0, 0.0, 0.0, E01))

    def test_negative_accept_dist_accepts_nothing(self):
        c = closer(accept_dist=-1.0)
        self.assertIsNone(c.observe(10 * S, 0.0, 0.0, 0.0, E0))
        self.assertEqual(c.offset, (0.0, 0.0))
        self.assertEqual(c.keyframes, 2)

    def test_best_descriptor_wins_and_tie_takes_lower_index(self):
        c = LoopCloser(cfg())
        c.observe(0, 0.0, 0.0, 0.0, NEAR)       # 0번: E0와 거리 0.089
        c.observe(1 * S, 1.0, 0.0, 0.0, E0)     # 1번: 거리 0
        r = c.observe(20 * S, 2.0, 0.0, 0.0, E0)
        self.assertEqual(r.keyframe, 1)
        c = LoopCloser(cfg())
        c.observe(0, 0.0, 0.0, 0.0, E0)
        c.observe(1 * S, 1.0, 0.0, 0.0, E0)
        r = c.observe(20 * S, 2.0, 0.0, 0.0, E0)
        self.assertEqual(r.keyframe, 0)


class RadiusTest(unittest.TestCase):
    def test_radius_grows_with_time(self):
        c = closer()
        self.assertIsNone(c.observe(10 * S, 5.6, 0.0, 0.0, E0))         # 4 + 0.15 * 10 = 5.5
        c = closer()
        r = c.observe(20 * S, 6.9, 0.0, 0.0, E0)                         # 4 + 0.15 * 20 = 7.0
        self.assertAlmostEqual(r.radius_m, 7.0)

    def test_radius_stops_at_max(self):
        c = closer()
        self.assertIsNone(c.observe(1000 * S, 24.5, 0.0, 0.0, E0))
        c = closer()
        r = c.observe(1000 * S, 23.9, 0.0, 0.0, E0)
        self.assertEqual(r.radius_m, 24.0)

    def test_radius_returns_to_base_after_correction(self):
        c = closer()
        c.observe(10 * S, 5.0, 0.0, 0.0, E0)                             # 보정, offset (-5, 0)
        self.assertEqual(c.offset, (-5.0, 0.0))
        # 1초 뒤: 반경은 4.15다. 보정이 없었다면 5.65라 받았을 거리(4.5)다.
        self.assertIsNone(c.observe(11 * S, 9.5, 0.0, 0.0, E0))
        # 보정 30초 뒤(4 + 0.15 * 30 = 8.5)의 반경은 보정 시각부터 센 값이다.
        r = c.observe(40 * S, 3.0, 0.0, 0.0, E0)
        self.assertAlmostEqual(r.radius_m, 8.5)


class GainTest(unittest.TestCase):
    def test_half_gain_halves_correction(self):
        c = closer(gain=0.5)
        r = c.observe(10 * S, 3.0, -2.0, 0.0, E0)
        self.assertAlmostEqual(r.dx, -1.5)
        self.assertAlmostEqual(r.dz, 1.0)
        self.assertAlmostEqual(c.offset[0], -1.5)
        self.assertAlmostEqual(c.offset[1], 1.0)

    def test_half_gain_stores_partially_corrected_place(self):
        c = closer(gain=0.5)
        c.observe(10 * S, 3.0, 0.0, 0.0, NEAR)
        # 새 기억은 (1.5, 0)에 있다. 거리가 0인 그 기억에 맞춘다(0번은 0.089).
        r = c.observe(20 * S, 3.5, 0.0, 0.0, NEAR)
        self.assertEqual(r.keyframe, 1)
        self.assertAlmostEqual(r.dx, 0.5 * (1.5 - 2.0))


class ConfirmTest(unittest.TestCase):
    def test_second_similar_proposal_is_accepted(self):
        c = closer(confirm=2, confirm_m=1.0)
        self.assertIsNone(c.observe(10 * S, 3.0, 0.0, 0.0, E0))
        self.assertEqual(c.offset, (0.0, 0.0))
        r = c.observe(20 * S, 3.5, 0.0, 0.0, E0)                         # 제안 (-3.5, 0), 앞의 것과 0.5 차이
        self.assertIsNotNone(r)
        self.assertAlmostEqual(r.dx, -3.5)
        self.assertAlmostEqual(c.offset[0], -3.5)

    def test_count_restarts_after_gap(self):
        c = closer(confirm=2, confirm_m=1.0)
        self.assertIsNone(c.observe(10 * S, 3.0, 0.0, 0.0, E0))          # 1번째
        self.assertIsNone(c.observe(15 * S, 3.0, 0.0, 0.0, E1))          # 제안이 끊긴다
        self.assertIsNone(c.observe(20 * S, 3.0, 0.0, 0.0, E0))          # 다시 1번째
        self.assertIsNotNone(c.observe(30 * S, 3.0, 0.0, 0.0, E0))       # 2번째

    def test_count_restarts_when_correction_differs(self):
        c = closer(confirm=2, confirm_m=1.0)
        self.assertIsNone(c.observe(10 * S, 3.0, 0.0, 0.0, E0))          # 제안 (-3, 0)
        self.assertIsNone(c.observe(20 * S, 5.0, 0.0, 0.0, E0))          # 제안 (-5, 0): 2m 차이라 다시 1번째
        r = c.observe(30 * S, 5.5, 0.0, 0.0, E0)                         # 제안 (-5.5, 0): 0.5 차이
        self.assertIsNotNone(r)
        self.assertAlmostEqual(r.dx, -5.5)

    def test_difference_exactly_confirm_m_counts_as_same(self):
        c = closer(confirm=2, confirm_m=1.0)
        c.observe(10 * S, 3.0, 0.0, 0.0, E0)
        self.assertIsNotNone(c.observe(20 * S, 4.0, 0.0, 0.0, E0))

    def test_count_resets_after_accept(self):
        c = closer(confirm=2, confirm_m=1.0)
        c.observe(10 * S, 3.0, 0.0, 0.0, E0)
        self.assertIsNotNone(c.observe(20 * S, 3.0, 0.0, 0.0, E0))
        # 받은 직후 다음 제안은 다시 1번째다. 보정 뒤 위치 (0, 0)이 기억들과 같은 곳이라 제안은 (0, 0)이다.
        self.assertIsNone(c.observe(40 * S, 3.0, 0.0, 0.0, E0))


class UncertaintyTest(unittest.TestCase):
    """불확실도 u와 fix_noise_m(더 확실한 기억으로만 고친다). gate_rate_mps=0.5로 u를 정확한 값으로 만든다."""

    def test_uncertainty_grows_and_resets_without_noise_mode(self):
        c = LoopCloser(cfg(gate_rate_mps=0.5, gain=0.5))
        self.assertEqual(c.uncertainty, 0.0)
        c.observe(0, 0.0, 0.0, 0.0, E0)
        self.assertEqual(c.uncertainty, 0.0)
        self.assertIsNone(c.observe(4 * S, 0.0, 0.0, 0.0, E0))
        self.assertEqual(c.uncertainty, 2.0)
        self.assertIsNotNone(c.observe(10 * S, 0.0, 0.0, 0.0, E0))
        self.assertEqual(c.uncertainty, 0.0)                             # gain과 상관없이 0

    def test_noise_mode_accepts_less_uncertain_memory(self):
        c = closer(gate_rate_mps=0.5, fix_noise_m=1.0)
        r = c.observe(10 * S, 3.0, 0.0, 0.0, E0)                         # u = 5, 기억의 u = 0
        self.assertIsNotNone(r)
        self.assertAlmostEqual(r.dx, -3.0)
        self.assertEqual(c.uncertainty, 1.0)                             # 0 + fix_noise_m

    def test_noise_mode_skips_more_uncertain_memory(self):
        def run(**kw):
            c = closer(gate_rate_mps=0.5, **kw)
            c.observe(20 * S, 0.0, 0.0, 0.0, E1)                         # u = 10인 기억 1번(E1)
            c.observe(30 * S, 0.0, 0.0, 0.0, E0)                         # 0번에 받아 u가 내려간다
            return c.observe(40 * S, 0.0, 0.0, 0.0, E1)                  # u = 6 < 1번의 u + 1
        self.assertIsNone(run(fix_noise_m=1.0))
        r = run()                                                        # 아무 기억 방식은 1번에 받는다
        self.assertEqual(r.keyframe, 1)

    def test_noise_mode_boundary_is_candidate(self):
        c = closer(gate_rate_mps=0.5, fix_noise_m=5.0)
        self.assertIsNotNone(c.observe(10 * S, 0.0, 0.0, 0.0, E0))       # 0 + 5 == u(5)
        c = closer(gate_rate_mps=0.5, fix_noise_m=5.5)
        self.assertIsNone(c.observe(10 * S, 0.0, 0.0, 0.0, E0))

    def test_noise_mode_with_half_gain(self):
        c = closer(gate_rate_mps=0.5, fix_noise_m=1.0, gain=0.5)
        c.observe(10 * S, 3.0, 0.0, 0.0, E0)                             # u = 0.5 * 5 + 0.5 * (0 + 1)
        self.assertEqual(c.uncertainty, 3.0)

    def test_memory_after_accept_keeps_uncertainty_after_accept(self):
        c = closer(gate_rate_mps=0.5, fix_noise_m=1.0, min_age_ns=2 * S)
        c.observe(10 * S, 3.0, 0.0, 0.0, NEAR)                           # 받는다. 1번 기억은 u = 1(받기 전에는 5)
        self.assertEqual(c.uncertainty, 1.0)
        r = c.observe(12 * S, 3.0, 0.0, 0.0, NEAR)                       # u = 2 = 1번의 u + 1: 1번이 후보다
        self.assertEqual(r.keyframe, 1)
        self.assertEqual(c.uncertainty, 2.0)

    def test_radius_follows_base_plus_uncertainty(self):
        c = closer(gate_rate_mps=0.5, fix_noise_m=1.0, min_age_ns=2 * S)
        r = c.observe(10 * S, 8.5, 0.0, 0.0, E0)                         # 4 + u(5)
        self.assertEqual(r.radius_m, 9.0)
        r = c.observe(12 * S, 8.5, 0.0, 0.0, E0)                         # 받은 뒤 u = 1, 2초 뒤 u = 2(보정 뒤 위치 (0, 0))
        self.assertEqual(r.radius_m, 6.0)
        c = closer(gate_rate_mps=0.5, fix_noise_m=1.0)
        self.assertIsNone(c.observe(10 * S, 9.5, 0.0, 0.0, E0))

    def test_negative_fix_noise_is_invalid(self):
        with self.assertRaises(ValueError):
            LoopConfig(accept_dist=0.5, fix_noise_m=-0.1)
        LoopConfig(accept_dist=0.5, fix_noise_m=0.0)


def unit(i, dim=6):
    return [1.0 if j == i else 0.0 for j in range(dim)]


def drift_run(**kw):
    """기억 0~3(x = 0~3, 시각 0~3초, 서술자가 모두 다르다)을 쌓고 6초에 2번과 맞춰 보정(-2)을 받는다."""
    c = LoopCloser(cfg(min_age_ns=2 * S, **kw))
    for i in range(4):
        assert c.observe(i * S, float(i), 0.0, 0.0, unit(i)) is None
    r = c.observe(6 * S, 4.0, 0.0, 0.0, unit(2))
    assert r is not None and r.keyframe == 2
    return c, r


class RefitTest(unittest.TestCase):
    def assertPositions(self, c, expected):
        np.testing.assert_allclose(c.positions(), np.array(expected, dtype=np.float64), atol=1e-12)

    def test_refit_off_keeps_remembered_places(self):
        c, r = drift_run()
        self.assertAlmostEqual(r.dx, -2.0)
        self.assertPositions(c, [[0, 0], [1, 0], [2, 0], [3, 0], [2, 0]])
        self.assertEqual(c.positions().shape, (5, 2))
        self.assertEqual(c.positions().dtype, np.float64)

    def test_refit_moves_memories_by_time_ratio(self):
        c = LoopCloser(cfg(refit=True))
        c.observe(0, 0.0, 0.0, 0.0, unit(0))
        c.observe(2 * S, 1.0, 0.0, 0.0, unit(1))
        c.observe(5 * S, 2.0, 0.0, 0.0, unit(2))
        r = c.observe(10 * S, 4.0, 0.0, 0.0, unit(0))                    # 0번에 받는다. 보정 -4, t_s = 0
        self.assertAlmostEqual(r.dx, -4.0)
        # 2초 기억은 20 %, 5초 기억은 50 %. 맞은 기억(0번)은 그대로, 이번 장면은 보정된 위치 (0, 0).
        self.assertPositions(c, [[0, 0], [0.2, 0], [0, 0], [0, 0]])

    def test_matched_memory_later_than_last_fix_sets_start(self):
        c, r = drift_run(refit=True)
        self.assertAlmostEqual(r.dx, -2.0)
        # t_s = 2번 기억의 시각(2초). 3초 기억만 (3 - 2)/(6 - 2) = 25 %: 3 - 0.5.
        self.assertPositions(c, [[0, 0], [1, 0], [2, 0], [2.5, 0], [2, 0]])

    def test_second_fix_moves_only_memories_after_first_fix(self):
        c, _ = drift_run(refit=True)                                     # 첫 보정 6초
        self.assertIsNone(c.observe(7 * S, 5.0, 0.0, 0.0, unit(4)))      # 위치 (3, 0)
        r = c.observe(8 * S, 6.0, 0.0, 0.0, unit(1))                     # 1번(x = 1)에 받는다. 보정 -3
        self.assertEqual(r.keyframe, 1)
        self.assertAlmostEqual(r.dx, -3.0)
        # t_s = 6초(지난 보정). 7초 기억만 50 %. 3초 기억은 두 번째 보정에서 다시 옮겨지지 않는다.
        self.assertPositions(c, [[0, 0], [1, 0], [2, 0], [2.5, 0], [2, 0], [1.5, 0], [1, 0]])

    def test_refit_uses_actual_gain_applied_correction(self):
        c = LoopCloser(cfg(refit=True, gain=0.5))
        c.observe(0, 0.0, 0.0, 0.0, unit(0))
        c.observe(5 * S, 1.0, 0.0, 0.0, unit(1))
        r = c.observe(10 * S, 4.0, 0.0, 0.0, unit(0))
        self.assertAlmostEqual(r.dx, -2.0)                               # 제안 -4의 절반
        self.assertPositions(c, [[0, 0], [0, 0], [2, 0]])                # 5초 기억: 1 + 0.5 * (-2)

    def test_refit_lowers_uncertainty_with_min_rule(self):
        def run(**kw):
            c = LoopCloser(cfg(gate_rate_mps=0.5, refit=True, **kw))
            c.observe(0, 0.0, 0.0, 0.0, unit(0))
            c.observe(4 * S, 1.0, 0.0, 0.0, unit(1))                     # u = 2
            c.observe(9 * S, 2.0, 0.0, 0.0, unit(2))                     # u = 4.5
            self.assertIsNotNone(c.observe(10 * S, 3.0, 0.0, 0.0, unit(0)))
            return c.uncertainties()
        # u_new = 0: 4초 기억은 min(2, 0 + 3) = 2(이미 더 작다), 9초 기억은 min(4.5, 0 + 0.5) = 0.5.
        np.testing.assert_allclose(run(), [0.0, 2.0, 0.5, 0.0])
        # u_new = 1: 4초 기억은 min(2, 1 + 3) = 2, 9초 기억은 min(4.5, 1 + 0.5) = 1.5.
        np.testing.assert_allclose(run(fix_noise_m=1.0), [0.0, 2.0, 1.5, 1.0])

    def test_refit_off_keeps_uncertainty(self):
        c = LoopCloser(cfg(gate_rate_mps=0.5))
        c.observe(0, 0.0, 0.0, 0.0, unit(0))
        c.observe(9 * S, 2.0, 0.0, 0.0, unit(2))
        c.observe(10 * S, 3.0, 0.0, 0.0, unit(0))
        np.testing.assert_allclose(c.uncertainties(), [0.0, 4.5, 0.0])

    def test_refitted_memory_is_used_by_next_observe(self):
        # 3번 기억(x = 3)이 (2.5, 0)으로 옮겨졌다. 지금 위치 (4, 0)에서 그 기억에 맞추면 제안이 -1.5다.
        c, _ = drift_run(refit=True)
        r = c.observe(10 * S, 6.0, 0.0, 0.0, unit(3))
        self.assertEqual(r.keyframe, 3)
        self.assertAlmostEqual(r.dx, -1.5)
        c, _ = drift_run()
        r = c.observe(10 * S, 6.0, 0.0, 0.0, unit(3))
        self.assertAlmostEqual(r.dx, -1.0)

    def test_refitted_uncertainty_makes_memory_a_candidate(self):
        def run(**kw):
            c = LoopCloser(cfg(gate_rate_mps=0.5, fix_noise_m=1.0, min_age_ns=1 * S, **kw))
            c.observe(0, 0.0, 0.0, 0.0, unit(0))
            c.observe(4 * S, 1.0, 0.0, 0.0, unit(1))
            c.observe(9 * S, 2.0, 0.0, 0.0, unit(2))                     # u = 4.5, 위치 (2, 0)
            c.observe(10 * S, 3.0, 0.0, 0.0, unit(0))                    # 0번에 받는다. 보정 -3, u = 1
            # 13초: u = 2.5. 2번 기억이 refit으로 u = 1.5, 위치 -0.7이 되면 1.5 + 1 <= 2.5라 후보다.
            return c.observe(13 * S, 2.0, 0.0, 0.0, unit(2))             # 지금 위치 (-1, 0)
        r = run(refit=True)
        self.assertEqual(r.keyframe, 2)
        self.assertAlmostEqual(r.dx, 0.3)
        self.assertIsNone(run())                                         # 고치지 않으면 u = 4.5라 후보가 아니다

    def test_refit_moves_both_axes_with_own_component(self):
        # 틀리게 구현하면(z에 dx를 더하거나 z를 빼면) 2초·5초 기억의 z가 어긋나 실패한다.
        c = LoopCloser(cfg(refit=True))
        c.observe(0, 0.0, 0.0, 0.0, unit(0))
        c.observe(2 * S, 1.0, 2.0, 0.0, unit(2))
        c.observe(5 * S, 4.0, -2.0, 0.0, unit(1))
        r = c.observe(10 * S, 2.0, -3.0, 0.0, unit(0))                   # 0번 (0, 0)에 맞춘다. 제안 (-2, +3)
        self.assertAlmostEqual(r.dx, -2.0)
        self.assertAlmostEqual(r.dz, 3.0)
        # 2초(20 %): (1, 2) + (-0.4, 0.6). 5초(50 %): (4, -2) + (-1, 1.5). 이번 장면: (2 - 2, -3 + 3).
        self.assertPositions(c, [[0, 0], [0.6, 2.6], [3, -0.5], [0, 0]])

    def _late_match_run(self):
        """gate_rate_mps=1이라 u = 시각(초). 6초 기억(2번)에 8초에 맞춘다. 지난 보정이 없어 t_f = 0, 맞은 기억이 더 늦어 t_s = 6초."""
        c = LoopCloser(cfg(min_age_ns=2 * S, gate_rate_mps=1.0, refit=True))
        for t, x, i in ((0, 0.0, 0), (5, 5.0, 3), (6, 1.0, 1), (7, 2.0, 2)):
            self.assertIsNone(c.observe(t * S, x, 0.0, 0.0, unit(i)))
        r = c.observe(8 * S, 3.0, 0.0, 0.0, unit(1))
        self.assertEqual(r.keyframe, 2)
        return c

    def test_uncertainty_before_start_time_is_untouched_when_match_is_later_than_last_fix(self):
        # t_s를 0(지난 보정)으로 잡거나 t_k <= t_s까지 고치면 5초 기억(u 5 -> 3)과 맞은 6초 기억(u 6 -> 2)이 줄어 실패한다.
        c = self._late_match_run()
        # 7초 기억만 min(7, 0 + (8 - 7)) = 1로 줄고(위치는 50 %: 2 - 1 = 1), 5초·6초 기억은 u 5, 6 그대로다.
        np.testing.assert_allclose(c.uncertainties(), [0.0, 5.0, 6.0, 1.0, 0.0])
        self.assertPositions(c, [[0, 0], [5, 0], [1, 0], [1, 0], [1, 0]])

    def test_uncertainty_before_start_time_is_untouched_in_second_fix(self):
        # 두 번째 보정에서 t_s를 맞은 기억(0초)의 시각으로 잡으면 6초 기억의 u가 min(6, 0 + (10 - 6)) = 4로 줄어 실패한다.
        c = self._late_match_run()                                       # 첫 보정 8초, 이후 u는 0에서 다시 자란다
        self.assertIsNone(c.observe(9 * S, 4.0, 0.0, 0.0, unit(4)))      # u = 1, 위치 (2, 0)
        r = c.observe(10 * S, 5.0, 0.0, 0.0, unit(0))                    # 0번 (0, 0)에 맞춘다. 제안 (-3, 0), t_s = 8초
        self.assertAlmostEqual(r.dx, -3.0)
        # 9초 기억만 50 %(2 - 1.5 = 0.5)이고 u는 min(1, 0 + 1) = 1이다. 8초 이전 기억은 위치와 u가 그대로다.
        np.testing.assert_allclose(c.uncertainties(), [0.0, 5.0, 6.0, 1.0, 0.0, 1.0, 0.0])
        self.assertPositions(c, [[0, 0], [5, 0], [1, 0], [1, 0], [1, 0], [0.5, 0], [0, 0]])

    def test_nothing_moves_when_now_equals_start_time(self):
        # t_i <= t_s 검사를 빼고 t_k >= t_s로 쓰면 같은 시각 기억이 0/0(NaN)으로 옮겨지거나 u가 줄어 실패한다.
        c = LoopCloser(cfg(min_age_ns=0, gate_rate_mps=1.0, refit=True))
        self.assertIsNone(c.observe(0, 0.0, 0.0, 0.0, unit(0)))
        self.assertIsNone(c.observe(5 * S, 2.0, 0.0, 0.0, unit(2)))      # 5초 기억 둘(u = 5)
        self.assertIsNone(c.observe(5 * S, 1.0, 0.0, 0.0, unit(1)))
        # 같은 5초에 방금 적은 2번 기억에 맞춘다. t_s = max(0, 5초) = t_i. 제안 (-2, 0).
        r = c.observe(5 * S, 3.0, 0.0, 0.0, unit(1))
        self.assertEqual(r.keyframe, 2)
        self.assertAlmostEqual(r.dx, -2.0)
        # 보정을 받은 같은 시각에 또 0번 기억에 맞춘다. t_s = max(t_f = 5초, 0) = t_i. 제안 (-1, 0).
        r = c.observe(5 * S, 3.0, 0.0, 0.0, unit(0))
        self.assertEqual(r.keyframe, 0)
        self.assertAlmostEqual(r.dx, -1.0)
        self.assertTrue(np.all(np.isfinite(c.positions())))
        self.assertPositions(c, [[0, 0], [2, 0], [1, 0], [1, 0], [0, 0]])
        np.testing.assert_allclose(c.uncertainties(), [0.0, 5.0, 5.0, 0.0, 0.0])

    def test_positions_and_uncertainties_are_copies(self):
        c = LoopCloser(cfg())
        self.assertEqual(c.positions().shape, (0, 2))
        self.assertEqual(c.uncertainties().shape, (0,))
        c.observe(0, 1.0, 2.0, 0.0, unit(0))
        c.positions()[0, 0] = 99.0
        c.uncertainties()[0] = 99.0
        self.assertPositions(c, [[1.0, 2.0]])
        np.testing.assert_allclose(c.uncertainties(), [0.0])


class MemoryTest(unittest.TestCase):
    def test_memory_after_accept_uses_corrected_place(self):
        c = LoopCloser(cfg())
        c.observe(0, 0.0, 0.0, 0.0, E0)
        r = c.observe(10 * S, 3.0, 0.0, 0.0, NEAR)                       # 보정 (-3, 0), 새 기억은 (0, 0)
        self.assertAlmostEqual(r.dx, -3.0)
        # 보정 전 위치(3, 0)에 두었다면 dx = +2가 된다.
        r = c.observe(20 * S, 4.0, 0.0, 0.0, NEAR)                       # 지금 위치 (1, 0)
        self.assertEqual((r.keyframe, r.keyframe_t_ns), (1, 10 * S))
        self.assertAlmostEqual(r.dx, -1.0)
        self.assertAlmostEqual(c.offset[0], -4.0)

    def test_memory_is_kept_without_accept(self):
        c = LoopCloser(cfg())
        for i in range(5):
            c.observe(i * S, 0.0, 0.0, 0.0, E0)
        self.assertEqual(c.keyframes, 5)

    def test_many_memories_grow_the_arrays(self):
        c = LoopCloser(cfg())
        for i in range(600):                                             # 서로 1000 m씩 떨어진 기억(반경 밖)
            self.assertIsNone(c.observe(i * S, 1000.0 * i, 0.0, 0.0, E1))
        self.assertEqual(c.keyframes, 600)
        r = c.observe(700 * S, 1000.0 * 599, 0.0, 0.0, E1)               # 늘어난 배열 뒤쪽의 기억도 찾는다
        self.assertEqual(r.keyframe, 599)
        self.assertEqual(c.keyframes, 601)


class ValidationTest(unittest.TestCase):
    def test_time_going_backwards(self):
        c = LoopCloser(cfg())
        c.observe(5 * S, 0.0, 0.0, 0.0, E0)
        c.observe(5 * S, 0.0, 0.0, 0.0, E0)                              # 같은 시각은 된다
        with self.assertRaises(ValueError):
            c.observe(5 * S - 1, 0.0, 0.0, 0.0, E0)
        self.assertEqual(c.keyframes, 2)

    def test_bad_vec(self):
        c = LoopCloser(cfg())
        c.observe(0, 0.0, 0.0, 0.0, E0)
        for bad in ([[1.0, 0.0, 0.0, 0.0]], 1.0, [1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0, 0.0],
                    [float('nan'), 0.0, 0.0, 0.0], [float('inf'), 0.0, 0.0, 0.0]):
            with self.assertRaises(ValueError):
                c.observe(S, 0.0, 0.0, 0.0, bad)
        self.assertEqual(c.keyframes, 1)

    def test_bad_first_vec(self):
        c = LoopCloser(cfg())
        with self.assertRaises(ValueError):
            c.observe(0, 0.0, 0.0, 0.0, [[1.0, 0.0]])
        with self.assertRaises(ValueError):
            c.observe(0, 0.0, 0.0, 0.0, [float('nan'), 0.0])
        self.assertEqual(c.keyframes, 0)

    def test_bad_config(self):
        for kw in (dict(gain=0.0), dict(gain=1.5), dict(gain=-0.5), dict(confirm=0),
                   dict(yaw_deg=-1.0), dict(gate_base_m=-1.0), dict(gate_rate_mps=-0.1),
                   dict(gate_max_m=-1.0), dict(confirm_m=-1.0), dict(min_age_ns=-1)):
            with self.subTest(**kw):
                with self.assertRaises(ValueError):
                    LoopConfig(accept_dist=0.5, **kw)

    def test_config_edges_are_valid(self):
        LoopConfig(accept_dist=0.5, gain=1.0, confirm=1, yaw_deg=0.0, gate_base_m=0.0,
                   gate_rate_mps=0.0, gate_max_m=0.0, confirm_m=0.0, min_age_ns=0)
        LoopConfig(accept_dist=-1.0)


if __name__ == '__main__':
    unittest.main()
