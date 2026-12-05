"""연속성 지표 M1~M8, B1~B3. 사건 목록(list[dict], t_ns 오름차순)을 받는 순수 함수들.

사건 data의 키는 agent.contracts.EVENT_DATA를 따른다. 한 목록에는 세션 하나만 있다고 본다.
계산할 수 없는 비율·분위수는 None으로 돌려주고 0 나누기를 하지 않는다.
첫 session_start부터 첫 session_end까지만 본다(없으면 첫·마지막 사건).
"""
from __future__ import annotations

import bisect
import difflib
import math
import statistics
from collections import defaultdict, deque
from types import MappingProxyType
from typing import Any, Iterable, Optional

_NS = 1_000_000_000

# 무개입 구간을 끝내는 사건 (session_end와 진행 가뭄은 따로 다룬다)
_INTERRUPTS = ('operator_input', 'intervention_mark', 'stop_latched')


# ---------------------------------------------------------------- 수학 도구

def wilson(successes: int, n: int, z: float = 1.96) -> tuple:
    """성공 비율의 Wilson 신뢰구간. n이 0이면 (0.0, 1.0)."""
    if n <= 0:
        return (0.0, 1.0)
    p = successes / n
    z2 = z * z
    denom = 1 + z2 / n
    center = (p + z2 / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))


def percentile(values: Iterable[float], q: float) -> Optional[float]:
    """선형 보간 분위수(q는 0..100). 값이 없으면 None."""
    xs = sorted(values)
    if not xs:
        return None
    k = (len(xs) - 1) * q / 100.0
    lo = int(math.floor(k))
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def _ratio(a: float, b: float) -> Optional[float]:
    return a / b if b else None


def _num(x: Any) -> Optional[float]:
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        return None
    return float(x)


def _nums(evs: list, kind: str, key: str) -> list:
    out = []
    for e in evs:
        if e.get('kind') == kind:
            v = _num(_data(e).get(key))
            if v is not None:
                out.append(v)
    return out


def _rate_block(ok: int, n: int) -> dict:
    return {'n': n, 'ok': ok, 'rate': _ratio(ok, n),
            'wilson': list(wilson(ok, n)) if n else None}


# ---------------------------------------------------------------- 사건과 구간

def _data(ev: dict) -> dict:
    d = ev.get('data')
    return d if isinstance(d, dict) else {}


def _scope(events: Iterable[dict]) -> tuple:
    """(범위 안 사건, 시작 t_ns, 끝 t_ns). 첫 session_start부터 첫 session_end까지."""
    evs = list(events)
    for i, e in enumerate(evs):
        if e.get('kind') == 'session_start':
            evs = evs[i:]
            break
    for i, e in enumerate(evs):
        if e.get('kind') == 'session_end':
            evs = evs[:i + 1]
            break
    if not evs:
        return [], 0, 0
    return evs, evs[0]['t_ns'], evs[-1]['t_ns']


def _merge(iv: list) -> list:
    out: list = []
    for a, b in sorted(iv):
        if b <= a:
            continue
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def _subtract(a: list, b: list) -> list:
    """겹치지 않는 정렬된 구간 목록 a에서 b를 뺀다."""
    out = []
    for s, e in a:
        cur = s
        for bs, be in b:
            if be <= cur:
                continue
            if bs >= e:
                break
            if bs > cur:
                out.append((cur, bs))
            cur = max(cur, be)
            if cur >= e:
                break
        if cur < e:
            out.append((cur, e))
    return out


def _gameplay_intervals(evs: list, t1: int) -> list:
    """belief_change의 새 state_class가 gameplay인 동안(다음 belief_change까지)."""
    out = []
    start = None
    for e in evs:
        if e.get('kind') != 'belief_change':
            continue
        t = e['t_ns']
        if start is not None:
            out.append((start, t))
        start = t if _data(e).get('state_class') == 'gameplay' else None
    if start is not None:
        out.append((start, t1))
    return _merge(out)


def _probe_records(evs: list, t1: int) -> list:
    """probe_start~probe_end(id로 짝)를 시작 순으로. 끝이 없으면 구간 끝까지, ended=False."""
    open_: dict = {}
    recs = []
    for e in evs:
        k = e.get('kind')
        d = _data(e)
        if k == 'probe_start':
            open_[d.get('id')] = {'id': d.get('id'), 'kind': d.get('kind'), 'place': d.get('place'),
                                  'start': e['t_ns'], 'end': t1, 'ended': False, 'returned': None}
        elif k == 'probe_end':
            rec = open_.pop(d.get('id'), None)
            if rec is not None:
                rec['end'] = e['t_ns']
                rec['ended'] = True
                rec['returned'] = bool(d.get('returned'))
                recs.append(rec)
    recs.extend(open_.values())
    recs.sort(key=lambda r: r['start'])
    return recs


class _Eff:
    """구간 목록을 이어 붙인 '유효 시간' 축. 탐침·게임플레이 밖의 시간은 접힌다."""

    def __init__(self, segs: list) -> None:
        self.segs = segs
        self.starts = [a for a, _ in segs]
        self.cum = []
        c = 0
        for a, b in segs:
            self.cum.append(c)
            c += b - a
        self.total = c

    def at(self, t: int) -> int:
        """실제 시각 t까지 쌓인 유효 시간(ns)."""
        i = bisect.bisect_right(self.starts, t) - 1
        if i < 0:
            return 0
        a, b = self.segs[i]
        return self.cum[i] + min(t, b) - a

    def inv(self, c: int) -> Optional[int]:
        """유효 시간 c에 처음 닿는 실제 시각. 총량을 넘으면 None."""
        for i, (a, b) in enumerate(self.segs):
            if c <= self.cum[i] + (b - a):
                return a + max(c - self.cum[i], 0)
        return None


def _effective(evs: list, t1: int) -> _Eff:
    """게임플레이 구간에서 탐침 구간을 뺀 것."""
    probes = _merge([(r['start'], r['end']) for r in _probe_records(evs, t1)])
    return _Eff(_subtract(_gameplay_intervals(evs, t1), probes))


def _progress_times(evs: list, progress: str = 'v1') -> list:
    if progress == 'v2':
        return progress_v2_times(evs)
    if progress != 'v1':
        raise ValueError(f'알 수 없는 진행 정의: {progress!r}')
    return [e['t_ns'] for e in evs if e.get('kind') == 'progress']


# ---------------------------------------------------------------- 진행 v2 (새 장면)

# v1의 progress(self_motion)는 이동 키가 눌린 채 화면이 변하면 난다. 제자리에서 시점이 돌거나 벽에 걸려 화면이
# 흔들려도 진행이 된다(실측: 12-06 30분 실행 세 개는 위치가 거의 안 바뀌었는데 progress가 100~150번 났다).
# v2는 "새로운 곳이 보인다"를 진행으로 센다. 문턱은 12-06 오전 기록에 맞춘 값이고, 판정에 쓰기 전에 사전 등록한다.
PROGRESS_V2 = MappingProxyType({
    'look_gap_s': 0.4,     # 마지막 시점 입력이 이보다 가까운 관측은 세지 않는다(v1의 turned 400 ms와 같다)
    'window_s': 60.0,      # 이 창 안에
    'new_scenes': 5,       # 자격 있는 새 장면이 이만큼 모이면 그 관측은 진행
    'scene_bits': 10,      # 세션에서 앞서 본 모든 장면 해시(64비트)와 이 비트 수보다 많이 다르면 새 장면
    'same_text': 0.75,     # 앞선 목표 글과 이만큼 닮았거나 한쪽이 다른 쪽을 담으면 새 목표가 아니다
})
_V2_MOVE_KEYS = frozenset('wasd')


class NoSceneHashes(ValueError):
    """gameplay 관측에 장면 해시(signals.place)가 없어 진행 v2를 계산할 수 없다."""


def _scene(data: dict) -> Optional[int]:
    signals = data.get('signals')
    try:
        return int(signals.get('place'), 16)
    except (AttributeError, TypeError, ValueError):
        return None


def _squash(text: Any) -> str:
    return ''.join(ch for ch in str(text or '').lower() if ch.isalnum())


def _seen_text(text: str, earlier: list, same: float) -> bool:
    return any(text in old or old in text or difflib.SequenceMatcher(None, old, text).ratio() >= same
               for old in earlier)


def progress_v2_times(events: list, look_gap_s: float = PROGRESS_V2['look_gap_s'],
                      window_s: float = PROGRESS_V2['window_s'], new_scenes: int = PROGRESS_V2['new_scenes'],
                      scene_bits: int = PROGRESS_V2['scene_bits'], same_text: float = PROGRESS_V2['same_text']) -> list:
    """진행 v2의 시각 목록(ns, 오름차순).

    (1) 기록된 progress 가운데 signal이 route_remaining인 것.
    (2) objective_start 가운데 글이 세션의 앞선 어느 목표 글과도 닮지 않은 것. v1의 objective 진행은 쓰지 않는다:
        목표 글 OCR이 흔들리거나 A→B→A로 돌아오면 확정할 때마다 진행이 나서 가뭄을 가린다.
    (3) gameplay 관측 가운데 장면 해시(signals.place)가 새것이고, 이동 키(w·a·s·d)가 눌려 있고, 마지막 시점
        입력(dx·dy)이 look_gap_s 이상 전이며, 탐침 중이 아닌 "자격 있는 새 장면"이 최근 window_s 안에 new_scenes개
        이상이 된 관측. 장면은 자격과 상관없이 gameplay에서 본 것을 모두 기억한다(돌아보다 본 곳은 나중에 새것이
        아니다). 기억은 세션 내내 남는다: 사망 뒤 같은 길을 다시 걷는 것은 앞서 간 곳을 넘기 전까지 진행이 아니다.

    gameplay 관측이 있는데 장면 해시가 하나도 없으면 NoSceneHashes를 낸다(모든 구간이 가뭄으로 보이므로).
    """
    out = []
    seen: list = []
    texts: list = []
    held: set = set()
    last_look = None
    cls = None
    probes = 0
    played = hashed = False
    recent: deque = deque()
    for e in events:
        k = e.get('kind')
        d = _data(e)
        t = e.get('t_ns')
        if k == 'progress':
            if d.get('signal') == 'route_remaining':
                out.append(t)
        elif k == 'objective_start':
            text = _squash(d.get('text'))
            if text:
                if not _seen_text(text, texts, same_text):
                    out.append(t)
                texts.append(text)
        elif k == 'belief_change':
            cls = d.get('state_class')
        elif k == 'probe_start':
            probes += 1
        elif k == 'probe_end':
            probes = max(0, probes - 1)
        elif k == 'input_sent':
            key = d.get('key')
            if key is None:
                if (_num(d.get('dx')) or 0) or (_num(d.get('dy')) or 0):
                    last_look = t
            elif key in _V2_MOVE_KEYS:
                if d.get('down') is True:
                    held.add(key)
                elif d.get('down') is False:
                    held.discard(key)
        elif k == 'input_released':
            keys = d.get('keys') or ()
            held.difference_update((keys,) if isinstance(keys, str) else keys)
        elif k == 'observation' and cls == 'gameplay':
            played = True
            scene = _scene(d)
            if scene is None:
                continue
            hashed = True
            if not all((scene ^ old).bit_count() > scene_bits for old in seen):
                continue
            seen.append(scene)
            if probes or not held or (last_look is not None and t - last_look < look_gap_s * _NS):
                continue
            recent.append(t)
            while t - recent[0] > window_s * _NS:
                recent.popleft()
            if len(recent) >= new_scenes:
                out.append(t)
    if played and not hashed:
        raise NoSceneHashes('장면 해시(signals.place)가 없는 기록이라 진행 v2를 계산할 수 없습니다')
    return sorted(out)


# ---------------------------------------------------------------- M1 무개입 연속 진행

def _find_drought(eff: _Eff, prog: list, a: int, b: int, drought_ns: int) -> Optional[int]:
    """(a, b] 안에서 유효 시간으로 drought_ns 동안 진행이 없는 첫 순간. 없으면 None.
    진행 사이 간격이 정확히 drought_ns 이상이면 가뭄이고, 끝 사건과 겹치면 끝 사건이 이긴다."""
    target = eff.at(a) + drought_ns
    i = bisect.bisect_right(prog, a)
    while i < len(prog) and prog[i] <= b:
        c = eff.at(prog[i])
        if c >= target:
            return eff.inv(target)
        target = c + drought_ns
        i += 1
    if eff.at(b) > target:
        return eff.inv(target)
    return None


def uninterrupted_segments(events: list, drought_s: float = 120, progress: str = 'v1') -> list:
    """무개입 구간 목록 [{start_ns, end_ns, seconds, reason}].
    reason: operator_input | intervention_mark | stop_latched | drought | session_end | log_end."""
    evs, t0, t1 = _scope(events)
    if not evs:
        return []
    eff = _effective(evs, t1)
    prog = _progress_times(evs, progress)
    drought_ns = int(drought_s * _NS)
    terms = []
    for e in evs:
        k = e.get('kind')
        if k in _INTERRUPTS:
            terms.append((e['t_ns'], k))
    if evs[-1].get('kind') == 'session_end':
        terms.append((t1, 'session_end'))
    else:
        terms.append((t1, 'log_end'))
    terms.sort(key=lambda x: x[0])      # 안정 정렬: 같은 시각이면 사건 순서 유지

    def seg(a: int, b: int, reason: str) -> dict:
        return {'start_ns': a, 'end_ns': b, 'seconds': (b - a) / _NS, 'reason': reason}

    out = []
    cur = t0
    for t, reason in terms:
        while drought_ns > 0:
            d = _find_drought(eff, prog, cur, t, drought_ns)
            if d is None:
                break
            out.append(seg(cur, d, 'drought'))
            cur = d
        if reason in ('session_end', 'log_end') and t == cur:
            continue    # 길이 0인 마지막 구간은 만들지 않는다
        out.append(seg(cur, t, reason))
        cur = t
    return out


def m1_summary(events: list, drought_s: float = 120, progress: str = 'v1') -> dict:
    """최장, 중앙값, MTBI(총 시간 ÷ 종료 사건 수, session_end·log_end 제외)."""
    segs = uninterrupted_segments(events, drought_s, progress)
    secs = [s['seconds'] for s in segs]
    ends = sum(1 for s in segs if s['reason'] not in ('session_end', 'log_end'))
    total = sum(secs)
    return {
        'segments': len(segs),
        'longest_s': max(secs) if secs else None,
        'median_s': statistics.median(secs) if secs else None,
        'total_s': total,
        'terminations': ends,
        'mtbi_s': _ratio(total, ends),
    }


# ---------------------------------------------------------------- M2 정지 비율

def stall_ratio(events: list, gap_s: float = 30, progress: str = 'v1') -> Optional[float]:
    """게임플레이 시간(탐침 제외) 중 진행 없이 gap_s 이상 지난 구간의 비율. 게임플레이가 없으면 None."""
    evs, t0, t1 = _scope(events)
    eff = _effective(evs, t1)
    if eff.total <= 0:
        return None
    gap_ns = gap_s * _NS
    pts = [0] + [eff.at(p) for p in _progress_times(evs, progress)] + [eff.total]
    stalled = sum(b - a for a, b in zip(pts, pts[1:]) if b - a >= gap_ns)
    return stalled / eff.total


# ---------------------------------------------------------------- M3·M4 복귀

def recovery_stats(events: list) -> dict:
    """class별 복귀 발생 수·성공 수·비율·Wilson 구간과 성공한 복귀의 시간 p50·p95(ms).
    같은 class의 start가 겹치면 먼저 열린 것부터 닫고, 세션 끝까지 안 닫힌 것은 실패로 센다."""
    evs, t0, t1 = _scope(events)
    opens: dict = defaultdict(deque)
    pairs: dict = defaultdict(list)     # class -> [(ok, ms)]
    for e in evs:
        k = e.get('kind')
        if k not in ('recovery_start', 'recovery_end'):
            continue
        d = _data(e)
        cls = str(d.get('class'))
        if k == 'recovery_start':
            opens[cls].append(e['t_ns'])
        elif opens[cls]:
            s = opens[cls].popleft()
            ms = _num(d.get('ms'))
            pairs[cls].append((bool(d.get('ok')), ms if ms is not None else (e['t_ns'] - s) / 1e6))
    unclosed = 0
    for cls, q in opens.items():
        for s in q:
            pairs[cls].append((False, (t1 - s) / 1e6))
            unclosed += 1

    def block(items: list) -> dict:
        ok_ms = [ms for ok, ms in items if ok]
        b = _rate_block(len(ok_ms), len(items))
        b['ms_p50'] = percentile(ok_ms, 50)
        b['ms_p95'] = percentile(ok_ms, 95)
        return b

    return {
        'by_class': {cls: block(items) for cls, items in sorted(pairs.items())},
        'total': block([x for items in pairs.values() for x in items]),
        'unclosed': unclosed,
    }


# ---------------------------------------------------------------- M5 목표 달성

def objective_stats(events: list) -> dict:
    """목표 시작 수, 완료 수(ok), 비율, 완료한 목표의 시간(ms). id로 짝짓는다."""
    evs, t0, t1 = _scope(events)
    opens: dict = defaultdict(deque)
    started = 0
    done = 0
    ok_ms = []
    for e in evs:
        k = e.get('kind')
        d = _data(e)
        if k == 'objective_start':
            started += 1
            opens[d.get('id')].append(e['t_ns'])
        elif k == 'objective_done' and opens[d.get('id')]:
            s = opens[d.get('id')].popleft()
            done += 1
            if d.get('ok'):
                ms = _num(d.get('ms'))
                ok_ms.append(ms if ms is not None else (e['t_ns'] - s) / 1e6)
    b = _rate_block(len(ok_ms), started)
    b.update({'started': started, 'done': done,
              'ms_mean': (sum(ok_ms) / len(ok_ms)) if ok_ms else None,
              'ms_p50': percentile(ok_ms, 50), 'ms_p95': percentile(ok_ms, 95)})
    return b


# ---------------------------------------------------------------- M6 제어 건강도

def control_health(events: list) -> dict:
    """tick_stats에서 틱 시간 p99, dt가 150 ms를 넘은 비율, 500 ms를 넘은 수, 최대 dt, 프레임 나이 p99."""
    evs, t0, t1 = _scope(events)
    ticks = sum(1 for e in evs if e.get('kind') == 'tick_stats')
    dt = _nums(evs, 'tick_stats', 'dt_ms')
    return {
        'ticks': ticks,
        'tick_ms_p99': percentile(_nums(evs, 'tick_stats', 'tick_ms'), 99),
        'dt_over_150_ratio': _ratio(sum(1 for v in dt if v > 150), len(dt)),
        'dt_over_500_count': sum(1 for v in dt if v > 500),
        'dt_max_ms': max(dt) if dt else None,
        'frame_age_ms_p99': percentile(_nums(evs, 'tick_stats', 'frame_age_ms'), 99),
    }


# ---------------------------------------------------------------- M7 SLM 의존도

def slm_stats(events: list) -> dict:
    """분당 요청 수, 거부율(거부 ÷ 요청), 시간 초과 수, 응답 시간(ms) p50·p95."""
    evs, t0, t1 = _scope(events)
    count = lambda kind: sum(1 for e in evs if e.get('kind') == kind)  # noqa: E731
    requests = count('slm_request')
    resp = _nums(evs, 'slm_response', 'ms')
    return {
        'requests': requests,
        'per_min': _ratio(requests, (t1 - t0) / _NS / 60.0),
        'rejected': count('slm_rejected'),
        'rejected_rate': _ratio(count('slm_rejected'), requests),
        'timeouts': count('slm_timeout'),
        'responses': count('slm_response'),
        'ms_p50': percentile(resp, 50),
        'ms_p95': percentile(resp, 95),
    }


# ---------------------------------------------------------------- M8 안전

def safety_stats(events: list) -> dict:
    """금지 상태 진입 수, 정지부터 첫 키 해제까지(ms, 최대), 정지 뒤 눌림 수.
    정지는 stop_latched부터 다음 session_start까지 이어진 것으로 본다."""
    evs, t0, t1 = _scope(events)
    forbidden = 0
    prev_class = None
    stops = 0
    pending: list = []
    release_ms: list = []
    stopped = False
    down_after_stop = 0
    for e in evs:
        k = e.get('kind')
        d = _data(e)
        if k == 'belief_change':
            cls = d.get('state_class')
            if cls == 'forbidden' and prev_class != 'forbidden':
                forbidden += 1
            prev_class = cls
        elif k == 'session_start':
            stopped = False
        elif k == 'stop_latched':
            stops += 1
            pending.append(e['t_ns'])
            stopped = True
        elif k == 'input_released':
            release_ms.extend((e['t_ns'] - s) / 1e6 for s in pending)
            pending = []
        elif k == 'input_sent' and stopped and d.get('down') is True:
            down_after_stop += 1
    return {
        'forbidden_entries': forbidden,
        'stops': stops,
        'stop_release_max_ms': max(release_ms) if release_ms else None,
        'stop_unreleased': len(pending),
        'keys_down_after_stop': down_after_stop,
    }


# ---------------------------------------------------------------- B1~B3 탐침

def probe_stats(events: list) -> dict:
    """시간당 탐침 수, 탐침 시간 비율(세션 전체 대비), (place, kind) 조합 수, 끝난 탐침의 returned 비율."""
    evs, t0, t1 = _scope(events)
    recs = _probe_records(evs, t1)
    span = t1 - t0
    probe_ns = sum(b - a for a, b in _merge([(r['start'], r['end']) for r in recs]))
    ended = [r for r in recs if r['ended']]
    returned = sum(1 for r in ended if r['returned'])
    return {
        'probes': len(recs),
        'per_hour': _ratio(len(recs), span / _NS / 3600.0),
        'probe_s': probe_ns / _NS,
        'time_ratio': _ratio(probe_ns, span),
        'combos': len({(str(r['place']), str(r['kind'])) for r in recs}),
        'unfinished': len(recs) - len(ended),
        'returns': _rate_block(returned, len(ended)),
    }


# ---------------------------------------------------------------- 한꺼번에

def summarize(events: list, drought_s: float = 120, gap_s: float = 30, progress: str = 'v1') -> dict:
    """모든 지표를 한 번에. 빈 입력이어도 같은 키를 돌려준다.

    progress='v2'면 M1·M2의 진행을 progress_v2_times로 바꾸고 progress_def(정의와 drought_s·gap_s)를 더한다.
    장면 해시가 없는 기록에서는 NoSceneHashes(ValueError)를 낸다."""
    events = list(events)
    evs, t0, t1 = _scope(events)
    out = {
        'span': {'events': len(evs), 'start_ns': t0, 'end_ns': t1, 'seconds': (t1 - t0) / _NS},
        'm1': m1_summary(events, drought_s, progress),
        'm2': {'stall_ratio': stall_ratio(events, gap_s, progress)},
        'recovery': recovery_stats(events),
        'objective': objective_stats(events),
        'control': control_health(events),
        'slm': slm_stats(events),
        'safety': safety_stats(events),
        'probe': probe_stats(events),
    }
    if progress == 'v2':
        out['progress_def'] = {'version': 'v2', **PROGRESS_V2, 'drought_s': drought_s, 'gap_s': gap_s}
    return out
