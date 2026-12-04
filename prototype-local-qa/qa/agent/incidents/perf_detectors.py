"""성능 탐지기. 사건 흐름(perf_frame, perf_sys, belief_change)을 받아 후보를 낸다.

기존 탐지기와 같은 방식이다: feed(event) -> 후보 목록, 후보는 {'kind','severity','t0_ns','t1_ns','detail'},
같은 상황에서는 한 번만 내고 풀리면 다시 낸다. 문턱값은 생성자 인자이며 기본값은
plans/2026-11-21_QA머신_계획/70_성능_계측과_탐지.md §4의 시작값이다(실측 뒤 고친다).
지속 저하(기준선 대비)는 여기 없고 metrics/perf.py의 compare_to_baseline이 맡는다.
프레임 판정은 loading·menu·cutscene이거나 부류를 아직 모를 때의 perf_frame을 뺀다.
창의 시각은 perf_frame data의 t0_ns·t1_ns(프레임 시계)를 쓰고, 없으면 사건의 t_ns를 쓴다
(수집이 늦게 도착해도 후보의 시각은 실제 프레임 시각이다).
FrameHitch와 StutterDetector는 시작 직후 warmup_ms 동안의 창을 판정하지 않는다(게임이 뜨는 중).
"""
from __future__ import annotations

import math
import statistics
from collections import deque
from typing import Any, Optional

from agent.incidents.detectors import Detector, _BeliefClass, _cand

_NS = 1_000_000_000
_NOT_JUDGED = (None, 'unknown', 'loading', 'menu', 'cutscene')   # 프레임 판정에서 빼는 부류


def _num(x: Any) -> Optional[float]:
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        return None
    return float(x)


def _data(event: dict) -> dict:
    d = event.get('data')
    return d if isinstance(d, dict) else {}


def _window_span(event: dict) -> tuple:
    """perf_frame 한 창의 (시작, 끝) t_ns. data의 t0_ns·t1_ns가 있으면 그것을, 없으면 사건 시각을 끝으로 본다."""
    data = _data(event)
    t1 = _num(data.get('t1_ns'))
    t1 = int(t1) if t1 is not None else event['t_ns']
    t0 = _num(data.get('t0_ns'))
    if t0 is not None:
        return int(t0), t1
    w = _num(data.get('window_ms')) or 0.0
    return t1 - int(w * 1e6), t1


class _Warmup:
    """시작 시각부터 warmup_ms 동안의 창을 건너뛴다. 시작은 session_start 사건, 없으면 첫 perf_frame의 창 끝."""

    def __init__(self, warmup_ms: float) -> None:
        self._ns = int(warmup_ms * 1e6)
        self._start: Optional[int] = None

    def note(self, event: dict) -> None:
        kind = event.get('kind')
        if kind == 'session_start':
            self._start = event['t_ns']
        elif kind == 'perf_frame' and self._start is None:
            self._start = _window_span(event)[1]

    def skip(self, event: dict) -> bool:
        return _window_span(event)[1] - self._start < self._ns


class FrameHitchDetector(Detector):
    """프레임 정지. 창의 ft_max가 max(min_ms, ratio x 최근 중앙값)을 넘으면 낸다.

    최근 중앙값은 직전 60개 창의 ft_p50의 중앙값이다(표본이 10개 미만이면 min_ms만 쓴다).
    ft_max >= s2_ms면 S2, 아니면 S3. 연속한 창에서 계속 걸리면 하나로 묶고, 안 걸린 창이 오면 다시 낼 수 있다.
    """

    INPUT_KINDS: tuple[str, ...] = ('session_start', 'belief_change', 'perf_frame')
    CANDIDATE_KINDS: tuple[str, ...] = ('frame_hitch',)

    def __init__(self, min_ms: float = 100, ratio: float = 4.0, s2_ms: float = 250,
                 warmup_ms: float = 5000) -> None:
        self._warmup = _Warmup(warmup_ms)
        self._min_ms = min_ms
        self._ratio = ratio
        self._s2_ms = s2_ms
        self._belief = _BeliefClass()
        self._p50s: deque = deque(maxlen=60)
        self._active = False

    def feed(self, event: dict) -> list[dict]:
        self._warmup.note(event)
        if self._belief.update(event):
            if self._belief.state_class in _NOT_JUDGED:
                self._active = False
            return []
        if event.get('kind') != 'perf_frame':
            return []
        if self._belief.state_class in _NOT_JUDGED:
            self._active = False
            return []
        if self._warmup.skip(event):
            return []
        data = _data(event)
        ft_max = _num(data.get('ft_max'))
        p50 = _num(data.get('ft_p50'))
        if ft_max is None:
            return []
        self.judged += 1
        baseline = statistics.median(self._p50s) if len(self._p50s) >= 10 else None
        limit = self._min_ms if baseline is None else max(self._min_ms, self._ratio * baseline)
        if p50 is not None:
            self._p50s.append(p50)
        if ft_max <= limit:
            self._active = False
            return []
        if self._active:
            return []
        self._active = True
        t0, t1 = _window_span(event)
        return [_cand('frame_hitch', 'S2' if ft_max >= self._s2_ms else 'S3', t0, t1,
                      ft_max=ft_max, baseline_p50=baseline, limit_ms=limit)]


class StutterDetector(Detector):
    """끊김. 평균은 괜찮아도 자주 튀는 상태.

    window_s 동안 중앙값의 2배를 넘은 프레임(perf_frame의 spikes)이 전체 프레임의 share 이상이면 낸다.
    이 경로는 긴 정지 창의 프레임도 센다(정지 한 번은 프레임 한 장이라 비율에 거의 영향이 없다).
    spikes가 없는 창만 있으면 창 단위로 근사한다: ft_p99가 그 구간 ft_p50 중앙값의 ratio배를 넘는
    창의 비율이 share 이상이면 낸다. 이 근사는 튄 프레임 한 장을 창 하나로 세므로 훨씬 쉽게 걸린다
    (실측: 30초에 45 ms 프레임 두 장으로 걸렸다).
    구간은 겹치지 않게 이어 붙이고(window_s마다 판정), 창이 min_windows개 미만이면 판정하지 않는다.
    연속 구간에서 계속 걸리면 한 번만 내고, 안 걸린 구간이 오면 다시 낼 수 있다.
    ft_max가 hitch_ms 이상인 창은 세지 않는다. 그것은 frame_hitch가 따로 내는 한 번의 긴 정지이고,
    드문 정지 몇 번을 끊김으로 또 내면 같은 일이 두 사건이 된다.
    """

    INPUT_KINDS: tuple[str, ...] = ('session_start', 'belief_change', 'perf_frame')
    CANDIDATE_KINDS: tuple[str, ...] = ('stutter',)

    def __init__(self, window_s: float = 30, ratio: float = 2.0, share: float = 0.02,
                 min_windows: int = 10, warmup_ms: float = 5000, hitch_ms: float = 100) -> None:
        self._hitch_ms = hitch_ms
        self._warmup = _Warmup(warmup_ms)
        self._span_ns = int(window_s * _NS)
        self._ratio = ratio
        self._share = share
        self._min_windows = min_windows
        self._belief = _BeliefClass()
        self._buf: list = []      # (t_ns, ft_p50, ft_p99, 긴 정지 창인가, 프레임 수, 튄 프레임 수 또는 None)
        self._active = False

    def _reset(self) -> None:
        self._buf = []
        self._active = False

    def feed(self, event: dict) -> list[dict]:
        self._warmup.note(event)
        if self._belief.update(event):
            if self._belief.state_class in _NOT_JUDGED:
                self._reset()
            return []
        if event.get('kind') != 'perf_frame':
            return []
        if self._belief.state_class in _NOT_JUDGED:
            self._reset()
            return []
        if self._warmup.skip(event):
            return []
        data = _data(event)
        p50, p99 = _num(data.get('ft_p50')), _num(data.get('ft_p99'))
        if p50 is None or p99 is None:
            return []
        t = _window_span(event)[1]
        ft_max = _num(data.get('ft_max'))
        self._buf.append((t, p50, p99, ft_max is not None and ft_max >= self._hitch_ms,
                          _num(data.get('n')) or 0, _num(data.get('spikes'))))
        if t - self._buf[0][0] < self._span_ns:
            return []
        buf, self._buf = self._buf, []
        if len(buf) < self._min_windows:
            return []
        self.judged += 1
        median = statistics.median(b[1] for b in buf)
        spiky = sum(1 for b in buf if not b[3] and b[2] > self._ratio * median)
        frames = sum(b[4] for b in buf)
        by_frame = frames > 0 and all(b[5] is not None for b in buf)
        # spikes는 그 창 자신의 중앙값 기준이다. 느린 프레임이 창의 절반을 넘으면 창의 중앙값이 올라가
        # 0으로 세어지므로, 그런 창(중앙값이 구간 중앙값의 ratio배 초과)은 프레임 전부를 튄 것으로 센다
        spiky_frames = int(sum(b[4] if b[1] > self._ratio * median else b[5] for b in buf)) if by_frame else None
        share = spiky_frames / frames if by_frame else spiky / len(buf)
        if share < self._share:
            self._active = False
            return []
        if self._active:
            return []
        self._active = True
        return [_cand('stutter', 'S3', buf[0][0], t, share=round(share, 4), spiky_windows=spiky,
                      windows=len(buf), median_p50=median, spiky_frames=spiky_frames,
                      frames=int(frames) if by_frame else None)]


def _slope_per_min(points: list) -> float:
    """(t_ns, 값) 목록의 최소제곱 기울기(값/분). 점이 2개 미만이거나 시간이 같으면 0."""
    n = len(points)
    if n < 2:
        return 0.0
    xs = [(t - points[0][0]) / _NS / 60.0 for t, _ in points]
    ys = [v for _, v in points]
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx


class MemoryGrowthDetector(Detector):
    """메모리 증가. perf_sys의 private_mb(없으면 rss_mb)가 window_s 동안 분당 slope_mb_per_min을 넘게 계속 는다.

    창 안에 표본이 min_samples개 이상이고 시간 폭이 min_span_s(기본 window_s의 0.9배) 이상일 때만 판정한다
    (짧은 구간의 기울기는 로딩 같은 일시 상승에 속는다). 0.9배는 계획 문서 70 §4의 "10분 창"에 맞춘 값이다.
    창을 정확히 window_s로 두면 표본이 popleft 뒤 늘 window_s보다 짧아(1 Hz 표본 간격이 1초보다 조금 길다)
    한 번도 판정하지 못한다.
    후보는 창 전체의 기울기와 창의 앞 절반·뒤 절반의 기울기가 모두 문턱을 넘을 때만 낸다
    (절반은 창의 첫 표본 시각과 지금 시각의 가운데로 나눈다). 한 번 오르고 멈춘 계단(게임 진입 로딩·스트리밍)은
    한쪽 절반에만 기울기가 있어 내지 않고, 계속 느는 누수는 두 절반 모두 는다.
    계획 70 §4의 "같은 장소로 돌아와도 내려가지 않는다"의 근사다.
    한 번 내고 창 전체 기울기가 문턱 아래로 내려가면 다시 낼 수 있다. 절반 조건만 못 넘은 경우에는
    후보를 내지 않되 풀지도 않는다(문턱 근처 잡음 누수에서 같은 누수를 두 번 내지 않는다).
    """

    INPUT_KINDS: tuple[str, ...] = ('perf_sys',)
    CANDIDATE_KINDS: tuple[str, ...] = ('memory_growth',)

    def __init__(self, window_s: float = 600, slope_mb_per_min: float = 10, min_samples: int = 120,
                 min_span_s: Optional[float] = None) -> None:
        self._window_ns = int(window_s * _NS)
        self._slope = slope_mb_per_min
        self._min_samples = min_samples
        self._min_span_ns = int((window_s * 0.9 if min_span_s is None else min_span_s) * _NS)
        self._pts: deque = deque()
        self._active = False

    def feed(self, event: dict) -> list[dict]:
        if event.get('kind') != 'perf_sys':
            return []
        data = _data(event)
        mb = _num(data.get('private_mb'))
        if mb is None:
            mb = _num(data.get('rss_mb'))
        if mb is None:
            return []
        t = event['t_ns']
        self._pts.append((t, mb))
        while self._pts and t - self._pts[0][0] > self._window_ns:
            self._pts.popleft()
        if len(self._pts) < self._min_samples or t - self._pts[0][0] < self._min_span_ns:
            return []
        self.judged += 1
        pts = list(self._pts)
        slope = _slope_per_min(pts)
        if slope <= self._slope:
            self._active = False
            return []
        if self._active:
            return []
        mid = (pts[0][0] + t) / 2
        first = _slope_per_min([p for p in pts if p[0] <= mid])
        second = _slope_per_min([p for p in pts if p[0] > mid])
        if first <= self._slope or second <= self._slope:
            return []
        self._active = True
        return [_cand('memory_growth', 'S2', pts[0][0], t, slope_mb_per_min=round(slope, 3),
                      start_mb=pts[0][1], end_mb=pts[-1][1], samples=len(pts),
                      slope_first_half=round(first, 3), slope_second_half=round(second, 3))]


class LongLoadingDetector(Detector):
    """긴 로딩. belief_change로 loading 부류 구간의 길이를 재서 구간이 끝날 때 판정한다.

    baseline_ms가 있으면 그 factor배, 없으면 budget_ms(없으면 60000)를 넘을 때 낸다.
    """

    INPUT_KINDS: tuple[str, ...] = ('belief_change',)
    CANDIDATE_KINDS: tuple[str, ...] = ('long_loading',)

    def __init__(self, budget_ms: Optional[float] = None, factor: float = 1.5,
                 baseline_ms: Optional[float] = None) -> None:
        self._baseline_ms = baseline_ms
        if baseline_ms is not None:
            self._limit_ms = baseline_ms * factor
        else:
            self._limit_ms = budget_ms if budget_ms is not None else 60000.0
        self._start_ns: Optional[int] = None

    def feed(self, event: dict) -> list[dict]:
        if event.get('kind') != 'belief_change':
            return []
        t = event['t_ns']
        if _data(event).get('state_class') == 'loading':
            if self._start_ns is None:
                self._start_ns = t
            return []
        if self._start_ns is None:
            return []
        t0, self._start_ns = self._start_ns, None
        self.judged += 1
        ms = (t - t0) / 1e6
        if ms <= self._limit_ms:
            return []
        return [_cand('long_loading', 'S3', t0, t, loading_ms=ms, limit_ms=self._limit_ms,
                      baseline_ms=self._baseline_ms)]


def default_perf_detectors() -> list:
    return [FrameHitchDetector(), StutterDetector(), MemoryGrowthDetector(), LongLoadingDetector()]
