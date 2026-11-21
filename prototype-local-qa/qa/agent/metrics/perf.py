"""성능 지표. 사건 목록(list[dict], t_ns 오름차순)을 받는 순수 함수들.

사건 data의 키는 agent.contracts.EVENT_DATA를 따른다(perf_frame, perf_sys, perf_missing, belief_change, observation).
구간별 분포(segments)와 기준선 비교는 믿음 부류가 gameplay인 구간의 perf_frame만 쓴다.
계산할 수 없는 값은 None이고 0 나누기를 하지 않는다. 결과는 JSON으로 직렬화된다.
"""
from __future__ import annotations

import math
import statistics
from typing import Any, Iterable, Optional

_NS = 1_000_000_000


def _num(x: Any) -> Optional[float]:
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        return None
    return float(x)


def _data(ev: dict) -> dict:
    d = ev.get('data')
    return d if isinstance(d, dict) else {}


def _median(values: Iterable[float]) -> Optional[float]:
    xs = list(values)
    return statistics.median(xs) if xs else None


def _max(values: Iterable[float]) -> Optional[float]:
    xs = list(values)
    return max(xs) if xs else None


def _slope_per_min(points: list) -> Optional[float]:
    """(t_ns, 값) 목록의 최소제곱 기울기(값/분). 점이 2개 미만이거나 시간 폭이 0이면 None."""
    n = len(points)
    if n < 2:
        return None
    xs = [(t - points[0][0]) / _NS / 60.0 for t, _ in points]
    ys = [v for _, v in points]
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx


def _frame_windows(events: list, key: str = 'state') -> list:
    """게임플레이 부류 구간의 perf_frame을 [(구간 이름, data)]로. key는 'state' 또는 'place'."""
    if key not in ('state', 'place'):
        raise ValueError(f"key must be 'state' or 'place': {key!r}")
    state_class: Optional[str] = None
    state: Optional[str] = None
    place = 'unknown'
    out = []
    for e in events:
        kind = e.get('kind')
        d = _data(e)
        if kind == 'belief_change':
            state_class = d.get('state_class')
            state = d.get('to')
        elif kind == 'observation':
            sig = d.get('signals')
            p = sig.get('place') if isinstance(sig, dict) else None
            place = str(p) if p not in (None, '') else 'unknown'
        elif kind == 'perf_frame' and state_class == 'gameplay':
            name = (str(state) if state not in (None, '') else 'unknown') if key == 'state' else place
            out.append((name, d))
    return out


def frame_summary(events: list) -> dict:
    """게임플레이 구간의 프레임 요약. 평균 fps는 sum(n) / sum(창 길이) x 1000(창 길이는 t0_ns·t1_ns, 없으면
    window_ms). 창이 없으면 값은 None."""
    wins = [d for _, d in _frame_windows(events)]
    frames = span_ms = 0.0
    for d in wins:
        n, w = _num(d.get('n')), _num(d.get('window_ms'))
        t0, t1 = _num(d.get('t0_ns')), _num(d.get('t1_ns'))
        if t0 is not None and t1 is not None and t1 > t0:
            w = (t1 - t0) / 1e6      # 실제 창 길이
        if n and w:
            frames += n
            span_ms += w
    col = lambda k: [v for v in (_num(d.get(k)) for d in wins) if v is not None]  # noqa: E731
    return {
        'fps_avg': frames / span_ms * 1000.0 if span_ms > 0 else None,
        'ft_p50_median': _median(col('ft_p50')),
        'ft_p95_median': _median(col('ft_p95')),
        'ft_p99_median': _median(col('ft_p99')),
        'ft_max': _max(col('ft_max')),
        'windows': len(wins),
        'missing_count': sum(1 for e in events if e.get('kind') == 'perf_missing'),
    }


def memory_summary(events: list) -> dict:
    """perf_sys의 private_mb(없으면 rss_mb)의 시작·끝·최대와 분당 기울기."""
    pts = []
    for e in events:
        if e.get('kind') != 'perf_sys':
            continue
        d = _data(e)
        mb = _num(d.get('private_mb'))
        if mb is None:
            mb = _num(d.get('rss_mb'))
        if mb is not None:
            pts.append((e['t_ns'], mb))
    return {
        'samples': len(pts),
        'start_mb': pts[0][1] if pts else None,
        'end_mb': pts[-1][1] if pts else None,
        'max_mb': max(v for _, v in pts) if pts else None,
        'slope_mb_per_min': _slope_per_min(pts),
    }


def segments(events: list, key: str = 'state') -> dict[str, dict]:
    """구간 열쇠별 {windows, ft_p50_median, ft_p95_median, ft_max}.
    key='state'는 믿음 상태(belief_change의 to), 'place'는 가장 최근 observation의 signals.place(없으면 'unknown')."""
    groups: dict[str, list] = {}
    for name, d in _frame_windows(events, key):
        groups.setdefault(name, []).append(d)
    out = {}
    for name, wins in groups.items():
        col = lambda k: [v for v in (_num(d.get(k)) for d in wins) if v is not None]  # noqa: E731
        out[name] = {'windows': len(wins), 'ft_p50_median': _median(col('ft_p50')),
                     'ft_p95_median': _median(col('ft_p95')), 'ft_max': _max(col('ft_max'))}
    return out


def loading_times(events: list) -> list[float]:
    """loading 부류 구간의 길이(ms). 끝나지 않은 구간은 뺀다."""
    out = []
    start: Optional[int] = None
    for e in events:
        if e.get('kind') != 'belief_change':
            continue
        t = e['t_ns']
        if _data(e).get('state_class') == 'loading':
            if start is None:
                start = t
        elif start is not None:
            out.append((t - start) / 1e6)
            start = None
    return out


def make_baseline(runs: list, key: str = 'state') -> dict:
    """여러 실행의 구간별 ft_p95 중앙값을 모아 기준선을 만든다.
    {'key', 'runs', 'segments': {구간: {runs, ft_p95_median, ft_p95_values}}, 'loading_ms_median', 'loading_ms_values'}."""
    values: dict[str, list] = {}
    loads: list = []
    for run in runs:
        for name, seg in segments(run, key).items():
            v = seg['ft_p95_median']
            if v is not None:
                values.setdefault(name, []).append(v)
        loads.extend(loading_times(run))
    return {
        'key': key,
        'runs': len(runs),
        'segments': {name: {'runs': len(vs), 'ft_p95_median': statistics.median(vs), 'ft_p95_values': vs}
                     for name, vs in values.items()},
        'loading_ms_median': _median(loads),
        'loading_ms_values': loads,
    }


def compare_to_baseline(events: list, baseline: dict, key: str = 'state', rel: float = 0.25,
                        abs_ms: float = 4.0, min_windows: int = 10, min_runs: int = 3) -> list[dict]:
    """구간마다 ft_p95를 기준선과 견준다. 구간 순서는 이름순.
    verdict: 'regressed'(상대 rel 초과 그리고 절대 abs_ms 초과), 'ok',
    'undecided'(창 수 또는 기준선 실행 수가 모자람), 'no_baseline'(기준선에 없거나 열쇠가 다름)."""
    base_segments = (baseline or {}).get('segments') or {}
    base_key = (baseline or {}).get('key')
    out = []
    for name, seg in sorted(segments(events, key).items()):
        base = base_segments.get(name) if base_key in (None, key) else None
        row = {'segment': name, 'verdict': 'no_baseline', 'ft_p95': seg['ft_p95_median'],
               'baseline_ft_p95': None, 'delta_ms': None, 'delta_rel': None, 'windows': seg['windows']}
        out.append(row)
        if not base:
            continue
        b = _num(base.get('ft_p95_median'))
        row['baseline_ft_p95'] = b
        cur = seg['ft_p95_median']
        if cur is None or b is None or b <= 0 or seg['windows'] < min_windows or (base.get('runs') or 0) < min_runs:
            row['verdict'] = 'undecided'
            continue
        row['delta_ms'] = cur - b
        row['delta_rel'] = (cur - b) / b
        row['verdict'] = 'regressed' if row['delta_rel'] > rel and row['delta_ms'] > abs_ms else 'ok'
    return out


def perf_report(events: list) -> dict:
    """위 요약을 한 번에. 빈 입력이어도 같은 키를 준다."""
    loads = loading_times(events)
    return {
        'frames': frame_summary(events),
        'memory': memory_summary(events),
        'segments_state': segments(events, 'state'),
        'segments_place': segments(events, 'place'),
        'loading': {'count': len(loads), 'median_ms': _median(loads), 'max_ms': _max(loads), 'times_ms': loads},
    }
