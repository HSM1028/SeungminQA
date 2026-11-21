"""timeline.clock 시험. 시계와 QPC는 가짜로 바꿔 끼운다."""
import unittest
from datetime import datetime
from unittest import mock

from agent.timeline import clock as clk


class RawQpcTest(unittest.TestCase):
    def test_raw_qpc_is_monotonic_and_freq_positive(self):
        a = clk.raw_qpc()
        b = clk.raw_qpc()
        self.assertIsInstance(a, int)
        self.assertGreaterEqual(b, a)
        self.assertGreater(clk.qpc_frequency(), 0)


class ClockPairTest(unittest.TestCase):
    def pair(self, perf_ns=1_000_000_000, qpc=5_000_000, freq=10_000_000):
        with mock.patch.object(clk, 'raw_qpc', return_value=qpc), \
                mock.patch.object(clk, 'qpc_frequency', return_value=freq):
            return clk.clock_pair(lambda: perf_ns)

    def test_pair_fields(self):
        p = self.pair()
        self.assertEqual(set(p), {'perf_ns', 'qpc', 'qpc_freq', 'utc'})
        self.assertEqual(p['perf_ns'], 1_000_000_000)
        self.assertEqual(p['qpc'], 5_000_000)
        self.assertEqual(p['qpc_freq'], 10_000_000)
        self.assertIsNotNone(datetime.fromisoformat(p['utc']).tzinfo)

    def test_real_pair_uses_injected_clock(self):
        p = clk.clock_pair(lambda: 123)
        self.assertEqual(p['perf_ns'], 123)
        self.assertGreater(p['qpc_freq'], 0)

    def test_anchor_maps_to_itself(self):
        p = self.pair()
        self.assertEqual(clk.qpc_to_perf_ns(p['qpc'], p), p['perf_ns'])

    def test_forward_and_backward(self):
        p = self.pair()   # 10 MHz: 1초 = 10_000_000 틱
        self.assertEqual(clk.qpc_to_perf_ns(5_000_000 + 10_000_000, p), 2_000_000_000)
        self.assertEqual(clk.qpc_to_perf_ns(5_000_000 - 2_500_000, p), 750_000_000)

    def test_round_trip(self):
        """에이전트 시계의 한 순간을 QPC로 옮겼다가 되돌려도 같다."""
        p = self.pair(freq=10_000_000)
        for perf in (1_000_000_000, 1_000_000_100, 4_321_000_000, 500_000_000):
            qpc = p['qpc'] + (perf - p['perf_ns']) * p['qpc_freq'] // 1_000_000_000
            self.assertEqual(clk.qpc_to_perf_ns(qpc, p), perf)

    def test_non_integer_frequency_rounds_to_nearest_ns(self):
        p = self.pair(perf_ns=0, qpc=0, freq=3)   # 1틱 = 333333333.33 ns
        self.assertEqual(clk.qpc_to_perf_ns(1, p), 333_333_333)
        self.assertEqual(clk.qpc_to_perf_ns(2, p), 666_666_667)


if __name__ == '__main__':
    unittest.main()
