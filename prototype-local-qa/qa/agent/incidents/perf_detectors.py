"""성능 탐지기. 사건 흐름(perf_frame, perf_sys, belief_change)을 받아 후보를 낸다.

기존 탐지기와 같은 방식이다: feed(event) -> 후보 목록, 후보는 {'kind','severity','t0_ns','t1_ns','detail'},
같은 상황에서는 한 번만 내고 풀리면 다시 낸다. 문턱값은 생성자 인자이며 기본값은
plans/2026-11-21_QA머신_계획/70_성능_계측과_탐지.md §4의 시작값이다(실측 뒤 고친다).
지속 저하(기준선 대비)는 여기 없고 metrics/perf.py의 compare_to_baseline이 맡는다.
프레임 판정은 loading·menu·cutscene이거나 부류를 아직 모를 때의 perf_frame을 뺀다.
창의 시각은 perf_frame data의 t0_ns·t1_ns(프레임 시계)를 쓰고, 없으면 사건의 t_ns를 쓴다
(수집이 늦게 도착해도 후보의 시각은 실제 프레임 시각이다).
FrameHitch와 StutterDetector는 시작 직후 warmup_ms 동안의 창을 판정하지 않는다(게임이 뜨는 중).
FrameHitch와 StutterDetector는 판정 부류에 들어오기 전에 시작한 창(늦게 도착한 로딩 끝 창)도 판정하지 않는다.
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
    창의 시작이 믿음이 판정 부류(_NOT_JUDGED 밖: 믿음 없음·unknown·loading·menu·cutscene이 아님)에 들어온 시각보다 앞이면
    판정하지 않는다(짧은 unknown·menu 깜박임 앞에서 시작한 창도 같다). perf_frame은
    창이 끝난 뒤 0.4~2초 늦게 도착해 믿음이 이미 gameplay일 때 로딩 끝 창이 판정됐다. 사이버펑크 32~37차
    (20261205-103036·110337·113256·114609·155347·160311)의 frame_hitch 48건이 모두 로딩 -> gameplay 바뀜 121~665 ms 앞에서
    시작한 창(ft_max 120~137 ms, 리스폰 로딩 끝)이었다. 그 52번의 복귀에서 바뀜 뒤 3초 안에 시작한 창 312개의 ft_max는 29 ms
    이하였다.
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
        self._since: Optional[int] = None    # 믿음이 판정 부류에 들어온 시각

    def feed(self, event: dict) -> list[dict]:
        self._warmup.note(event)
        before = self._belief.state_class
        if self._belief.update(event):
            if self._belief.state_class in _NOT_JUDGED:
                self._active = False
            elif before in _NOT_JUDGED:
                self._since = event['t_ns']
            return []
        if event.get('kind') != 'perf_frame':
            return []
        if self._belief.state_class in _NOT_JUDGED:
            self._active = False
            return []
        if self._warmup.skip(event) or _window_span(event)[0] < self._since:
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
    믿음이 판정 부류에 들어오기 전에 시작한 창은 구간에 넣지 않는다. perf_frame은 창 끝 뒤 0.4~2초에
    도착하므로 리스폰 로딩 끝 창이 gameplay 믿음 아래 들어오고, 프레임 비율 경로는 hitch 창도 세므로
    그 창의 느린 프레임이 끊김으로 잡힐 수 있다(FrameHitch와 같은 근거).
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
        self._since: Optional[int] = None    # 믿음이 판정 부류에 들어온 시각

    def _reset(self) -> None:
        self._buf = []
        self._active = False

    def feed(self, event: dict) -> list[dict]:
        self._warmup.note(event)
        before = self._belief.state_class
        if self._belief.update(event):
            if self._belief.state_class in _NOT_JUDGED:
                self._reset()
            elif before in _NOT_JUDGED:
                self._since = event['t_ns']
            return []
        if event.get('kind') != 'perf_frame':
            return []
        if self._belief.state_class in _NOT_JUDGED:
            self._reset()
            return []
        if self._warmup.skip(event) or _window_span(event)[0] < self._since:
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


def _theil_sen_per_min(points: list, max_points: int = 100) -> float:
    """(t_ns, 값) 목록의 Theil–Sen 기울기(값/분): 모든 점 쌍 기울기의 중앙값. 계단 하나에 끌려가지 않는다.

    점이 max_points개보다 많으면 시간 순으로 max_points 덩어리로 나눠 덩어리마다 (시각 중앙값, 값 중앙값)
    한 점으로 솎는다(쌍 수를 n²/2에서 약 5000개로 줄인다. 600점에서 평가 한 번 약 1 ms).
    쌍이 없으면(점 2개 미만, 시각이 모두 같음) 0.
    """
    n = len(points)
    if n > max_points:
        points = [(statistics.median(t for t, _ in c), statistics.median(v for _, v in c))
                  for c in (points[k * n // max_points:(k + 1) * n // max_points] for k in range(max_points))]
    slopes = [(b[1] - a[1]) * 60.0 * _NS / (b[0] - a[0])
              for i, a in enumerate(points) for b in points[i + 1:] if b[0] > a[0]]
    return statistics.median(slopes) if slopes else 0.0


class MemoryGrowthDetector(Detector):
    """메모리 증가. perf_sys의 private_mb(없으면 rss_mb)가 window_s 동안 분당 slope_mb_per_min을 넘게 계속 는다.

    기울기는 Theil–Sen(쌍별 기울기의 중앙값, _theil_sen_per_min)이다. 최소제곱은 게임 진입 로딩 같은 큰 계단
    하나에 끌려가 평탄한 뒤쪽까지 누수로 읽었다(실측: 사이버펑크 7차 20261205-031031).
    게임 진입 직후의 스트리밍 증가를 누수로 보지 않게, 처음 gameplay 믿음(belief_change) 뒤 warmup_s 동안의
    표본은 쓰지 않는다(실측: 7차는 로딩 뒤 약 7분 동안 분당 14~17 MB로 오르다 멈췄다). belief_change가 오기 전의
    perf_sys는 첫 표본을 임시 기준으로 삼고, 처음 gameplay 믿음이 오면 그 시각으로 다시 잡고 앞 표본을 버린다.
    창 안에 표본이 min_samples개 이상이고 시간 폭이 min_span_s(기본 window_s의 0.9배) 이상일 때만 판정한다
    (짧은 구간의 기울기는 로딩 같은 일시 상승에 속는다). 0.9배는 계획 문서 70 §4의 "10분 창"에 맞춘 값이다.
    창을 정확히 window_s로 두면 표본이 popleft 뒤 늘 window_s보다 짧아(1 Hz 표본 간격이 1초보다 조금 길다)
    한 번도 판정하지 못한다. 그래서 기본값으로는 처음 gameplay 뒤 약 11분(warmup_s + 0.9 x window_s)부터 판정하고,
    10분 실행에서는 판정 없음이다.
    후보는 창 전체의 기울기와 창의 앞 절반·뒤 절반의 기울기가 모두 문턱을 넘을 때만 낸다
    (절반은 창의 첫 표본 시각과 지금 시각의 가운데로 나눈다). 한 번 오르고 멈춘 계단(게임 진입 로딩·스트리밍)은
    한쪽 절반에만 기울기가 있어 내지 않고, 계속 느는 누수는 두 절반 모두 는다.
    계획 70 §4의 "같은 장소로 돌아와도 내려가지 않는다"의 근사다.
    한 번 내고 창 전체 기울기가 문턱의 절반 아래로 내려가야 다시 낼 수 있다. 문턱과 그 절반 사이, 또는 절반 조건만
    못 넘은 경우에는 후보를 내지 않되 풀지도 않는다. Theil–Sen은 잡음에 최소제곱보다 흔들려, 문턱에서 바로 풀면
    분당 11 MB ± 40 MB 잡음 누수 하나를 30분에 최대 16번 냈다(절반에서 풀면 시드 8개 모두 1번).
    """

    INPUT_KINDS: tuple[str, ...] = ('belief_change', 'perf_sys')
    CANDIDATE_KINDS: tuple[str, ...] = ('memory_growth',)

    def __init__(self, window_s: float = 600, slope_mb_per_min: float = 10, min_samples: int = 120,
                 min_span_s: Optional[float] = None, warmup_s: float = 120) -> None:
        self._window_ns = int(window_s * _NS)
        self._slope = slope_mb_per_min
        self._min_samples = min_samples
        self._min_span_ns = int((window_s * 0.9 if min_span_s is None else min_span_s) * _NS)
        self._warmup_ns = int(warmup_s * _NS)
        self._anchor: Optional[int] = None   # 이 시각 + warmup_s부터 표본을 쓴다
        self._anchored_on_gameplay = False
        self._seen_belief = False
        self._pts: deque = deque()
        self._active = False

    def _note_belief(self, event: dict) -> None:
        self._seen_belief = True
        if self._anchored_on_gameplay or _data(event).get('state_class') != 'gameplay':
            return
        self._anchor, self._anchored_on_gameplay = event['t_ns'], True
        self._active = False                     # 임시 기준으로 낸 후보는 새 기준의 창과 상관없다
        start = self._anchor + self._warmup_ns
        while self._pts and self._pts[0][0] < start:
            self._pts.popleft()

    def _value(self, data: dict) -> Optional[float]:
        mb = _num(data.get('private_mb'))
        return _num(data.get('rss_mb')) if mb is None else mb

    def _candidate(self, pts: list, t: int, slope: float, first: float, second: float) -> dict:
        return _cand('memory_growth', 'S2', pts[0][0], t, slope_mb_per_min=round(slope, 3),
                     start_mb=pts[0][1], end_mb=pts[-1][1], samples=len(pts),
                     slope_first_half=round(first, 3), slope_second_half=round(second, 3))

    def feed(self, event: dict) -> list[dict]:
        if event.get('kind') == 'belief_change':
            self._note_belief(event)
            return []
        if event.get('kind') != 'perf_sys':
            return []
        mb = self._value(_data(event))
        if mb is None:
            return []
        t = event['t_ns']
        if self._anchor is None and not self._seen_belief:
            self._anchor = t                     # 믿음이 아직 없다: 첫 표본을 임시 기준으로
        if self._anchor is None or t < self._anchor + self._warmup_ns:
            return []
        self._pts.append((t, mb))
        while self._pts and t - self._pts[0][0] > self._window_ns:
            self._pts.popleft()
        if len(self._pts) < self._min_samples or t - self._pts[0][0] < self._min_span_ns:
            return []
        self.judged += 1
        pts = list(self._pts)
        slope = _theil_sen_per_min(pts)
        if slope <= self._slope / 2:
            self._active = False
            return []
        if slope <= self._slope or self._active:
            return []
        mid = (pts[0][0] + t) / 2
        first = _theil_sen_per_min([p for p in pts if p[0] <= mid])
        second = _theil_sen_per_min([p for p in pts if p[0] > mid])
        if first <= self._slope or second <= self._slope:
            return []
        self._active = True
        return [self._candidate(pts, t, slope, first, second)]


class HandleGrowthDetector(MemoryGrowthDetector):
    """핸들 증가. perf_sys의 handles(게임 프로세스의 핸들 수)가 window_s 동안 분당 slope_per_min개를 넘게 계속 는다.

    판정은 MemoryGrowthDetector와 같다(Theil–Sen 기울기, 처음 gameplay 뒤 warmup_s 유예, 창 전체와 앞·뒤 절반이
    모두 문턱을 넘어야 내고 창 기울기가 문턱의 절반 아래로 내려가야 다시 낸다). 값과 기본값만 다르다.
    핸들 수는 정수이고 메모리처럼 수백 MB 단위로 흔들리지 않아(10초 안 계단은 게임 종료 때를 빼면 ±70개 안)
    창을 300초로 줄였다. 그래서 처음 gameplay 뒤 약 6.5분(120 + 0.9 x 300초)부터 판정하고, 5분 실행은 판정 없음이다.
    문턱 분당 5개 근거(사이버펑크 perf 세션 46개, 12-03~12-05): 판정한 세션 28개는 모두 세션 전체 기울기가
    분당 11~18개로 거의 단조 증가했고(같은 게임 프로세스에서 세션을 넘어 이어진다: 12-05 1305 → 10678개),
    첫 판정 창의 기울기는 분당 10.6~15.2개였다. 평탄한 기준선 세션이 아직 없어 0과 관측값 사이로 잡았다.
    """

    CANDIDATE_KINDS: tuple[str, ...] = ('handle_growth',)

    def __init__(self, window_s: float = 300, slope_per_min: float = 5, min_samples: int = 120,
                 min_span_s: Optional[float] = None, warmup_s: float = 120) -> None:
        super().__init__(window_s, slope_per_min, min_samples, min_span_s, warmup_s)

    def _value(self, data: dict) -> Optional[float]:
        return _num(data.get('handles'))

    def _candidate(self, pts: list, t: int, slope: float, first: float, second: float) -> dict:
        return _cand('handle_growth', 'S3', pts[0][0], t, slope_per_min=round(slope, 3),
                     start_handles=int(pts[0][1]), end_handles=int(pts[-1][1]), samples=len(pts),
                     slope_first_half=round(first, 3), slope_second_half=round(second, 3))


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
    return [FrameHitchDetector(), StutterDetector(), MemoryGrowthDetector(), HandleGrowthDetector(),
            LongLoadingDetector()]
