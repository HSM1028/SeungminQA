"""시계 도구. 에이전트 시계와 원시 QPC를 같은 순간에 찍어 둘을 이어 준다.

아레나 정답 로그는 원시 QPC로 기록한다. clock_pair로 찍은 쌍을 기준점 삼아
qpc_to_perf_ns로 에이전트 시계(perf_ns) 축으로 옮긴다.
"""
from __future__ import annotations

import sys
import time
from datetime import datetime, timezone

from agent.contracts import Clock, default_clock

_NS = 1_000_000_000

if sys.platform == 'win32':
    import ctypes

    _kernel32 = ctypes.WinDLL('kernel32')

    def raw_qpc() -> int:
        """kernel32 QueryPerformanceCounter 원시 값."""
        value = ctypes.c_longlong(0)
        _kernel32.QueryPerformanceCounter(ctypes.byref(value))
        return int(value.value)

    def qpc_frequency() -> int:
        """kernel32 QueryPerformanceFrequency (틱/초)."""
        value = ctypes.c_longlong(0)
        _kernel32.QueryPerformanceFrequency(ctypes.byref(value))
        return int(value.value)
else:
    def raw_qpc() -> int:
        """Windows가 아니면 perf_counter_ns로 대체한다."""
        return time.perf_counter_ns()

    def qpc_frequency() -> int:
        return _NS


def clock_pair(clock: Clock = default_clock) -> dict:
    """에이전트 시계와 원시 QPC를 연달아 찍은 쌍: {perf_ns, qpc, qpc_freq, utc}."""
    perf_ns = clock()
    qpc = raw_qpc()
    utc = datetime.now(timezone.utc).isoformat()
    return {'perf_ns': int(perf_ns), 'qpc': qpc, 'qpc_freq': qpc_frequency(), 'utc': utc}


def qpc_to_perf_ns(qpc: int, pair: dict) -> int:
    """원시 QPC 값을 쌍을 기준점으로 에이전트 시계(ns)로 바꾼다. 가장 가까운 ns로 반올림."""
    freq = pair['qpc_freq']
    delta = (qpc - pair['qpc']) * _NS
    return pair['perf_ns'] + (2 * delta + freq) // (2 * freq)
