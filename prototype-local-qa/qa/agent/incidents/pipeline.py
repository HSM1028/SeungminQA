"""탐지기에 사건을 먹이고, 나온 후보에 문맥을 붙여 incident_candidate 사건으로 낸다."""
from __future__ import annotations

import threading
from typing import Mapping, Optional

from agent.contracts import Emit
from agent.incidents.detectors import default_detectors

_SELF_KINDS = frozenset({'incident_candidate', 'bundle_written'})  # 되먹임 방지
_SLM_OPEN = 'slm_request'
_SLM_CLOSE = frozenset({'slm_response', 'slm_timeout', 'slm_rejected'})
_KEEP_CLOSED = 256  # 닫힌 구간은 최근 것만 기억한다


def _overlap(a0: int, a1: Optional[int], b0: int, b1: int) -> bool:
    """[a0, a1](a1이 None이면 아직 열림)과 [b0, b1]이 겹치는가."""
    return a0 <= b1 and b0 <= (a1 if a1 is not None else b1)


class IncidentPipeline:
    def __init__(self, emit: Emit, detectors: Optional[list] = None, dedupe_s: float = 60.0,
                 dedupe_s_by_kind: Optional[Mapping[str, float]] = None, max_per_kind: int = 50) -> None:
        # 정지(frame_hitch)는 10초 간격의 두 번도 두 번의 발생이라 짧게(5초)만 묶는다. 대신 1초마다 멎는
        # 게임에서 사건이 수천 건 나오지 않게, 종류마다 세션에서 낼 수 있는 수(max_per_kind)를 둔다.
        # 넘은 것은 내지 않고 suppressed로 센다.
        by_kind = {'frame_hitch': 5.0, 'long_loading': 5.0} if dedupe_s_by_kind is None else dict(dedupe_s_by_kind)
        self._dedupe_by_kind = {k: int(v * 1e9) for k, v in by_kind.items()}
        self._max_per_kind = max_per_kind
        self._emitted: dict[str, int] = {}
        self._emit = emit
        self._detectors = list(detectors) if detectors is not None else default_detectors()
        # 탐지기별 집계. 같은 클래스 이름이 또 나오면 Name#2, Name#3으로 구분한다.
        self._det_stats: list[tuple[str, tuple, dict]] = []
        seen: dict[str, int] = {}
        for det in self._detectors:
            name = type(det).__name__
            seen[name] = seen.get(name, 0) + 1
            key = name if seen[name] == 1 else f'{name}#{seen[name]}'
            self._det_stats.append((key, tuple(getattr(det, 'INPUT_KINDS', ()) or ()),
                                    {'events': 0, 'judged': getattr(det, 'judged', None),
                                     'candidates': 0, 'suppressed': 0, 'errors': 0}))
        self._dedupe_ns = int(dedupe_s * 1e9)
        self._lock = threading.Lock()
        self._seq = 0
        self._events = 0
        self._errors = 0
        self._suppressed = 0
        self._probes: list[dict] = []   # {'id','t0','t1','kind','place'}
        self._slm: list[dict] = []      # {'id','t0','t1'}
        self._state: Optional[str] = None
        self._last_emit: dict[tuple, int] = {}
        self._repeats: dict[tuple, int] = {}

    # ------------------------------------------------------------ 입력

    def feed(self, event: dict) -> list[dict]:
        """사건을 받아 새로 낸 후보(incident_candidate의 data) 목록을 준다."""
        kind = event.get('kind')
        if kind in _SELF_KINDS:
            return []
        with self._lock:
            self._events += 1
            self._track(event)
            out = []
            for det, (_, input_kinds, st) in zip(self._detectors, self._det_stats):
                if not input_kinds or kind in input_kinds:
                    st['events'] += 1
                own = getattr(det, 'suppressed', 0) or 0
                try:
                    found = det.feed(event)
                except Exception:
                    self._errors += 1
                    st['errors'] += 1
                    st['judged'] = getattr(det, 'judged', None)
                    continue
                st['judged'] = getattr(det, 'judged', None)
                # 탐지기가 스스로 걸러 낸 후보(Detector.suppressed)도 그 탐지기의 억제로 센다
                st['suppressed'] += (getattr(det, 'suppressed', 0) or 0) - own
                for cand in found:
                    data = self._publish(cand)
                    if data is None:
                        st['suppressed'] += 1
                    else:
                        st['candidates'] += 1
                        out.append(data)
            return out

    def run(self, subscription, stop_event: threading.Event) -> None:
        """구독에서 사건을 꺼내 feed한다. stop_event가 서면 끝난다."""
        while not stop_event.is_set():
            event = subscription.get(0.1)
            if event is None:
                continue
            try:
                self.feed(event)
            except Exception:
                with self._lock:
                    self._errors += 1

    def stats(self) -> dict:
        with self._lock:
            return {'events': self._events, 'candidates': self._seq,
                    'suppressed': self._suppressed, 'errors': self._errors,
                    'repeats': {'|'.join(str(p) for p in sig): n
                                for sig, n in self._repeats.items()},
                    'detectors': {key: dict(st) for key, _, st in self._det_stats}}

    # ------------------------------------------------------------ 문맥

    def _track(self, event: dict) -> None:
        kind = event.get('kind')
        data = event.get('data') or {}
        t = event.get('t_ns')
        if t is None:
            return
        if kind == 'belief_change':
            self._state = data.get('to')
        elif kind == 'probe_start':
            self._probes.append({'id': data.get('id'), 't0': t, 't1': None,
                                 'kind': data.get('kind'), 'place': data.get('place')})
        elif kind == 'probe_end':
            self._close(self._probes, data.get('id'), t)
        elif kind == _SLM_OPEN:
            self._slm.append({'id': data.get('id'), 't0': t, 't1': None})
        elif kind in _SLM_CLOSE:
            self._close(self._slm, data.get('id'), t)

    @staticmethod
    def _close(items: list[dict], ident, t: int) -> None:
        for it in reversed(items):
            if it['id'] == ident and it['t1'] is None:
                it['t1'] = t
                break
        closed = [i for i in items if i['t1'] is not None]
        if len(closed) > _KEEP_CLOSED:
            drop = set(map(id, closed[:len(closed) - _KEEP_CLOSED]))
            items[:] = [i for i in items if id(i) not in drop]

    def _publish(self, cand: dict) -> Optional[dict]:
        detail = dict(cand.get('detail') or {})
        t0, t1 = cand['t0_ns'], cand['t1_ns']
        probe = None
        for p in self._probes:
            if _overlap(p['t0'], p['t1'], t0, t1) and (probe is None or p['t0'] >= probe['t0']):
                probe = p
        if probe is not None:
            detail['probe_kind'] = probe['kind']
            detail['probe_place'] = probe['place']
        if any(_overlap(s['t0'], s['t1'], t0, t1) for s in self._slm):
            detail['during_slm'] = True
        if self._state is not None:
            detail.setdefault('state', self._state)
        sig = (cand['kind'],) + tuple(detail[k] for k in ('state', 'action', 'probe_place') if k in detail)
        last = self._last_emit.get(sig)
        window = self._dedupe_by_kind.get(cand['kind'], self._dedupe_ns)
        if (last is not None and t1 - last < window) or self._emitted.get(cand['kind'], 0) >= self._max_per_kind:
            self._repeats[sig] = self._repeats.get(sig, 0) + 1
            self._suppressed += 1
            return None
        self._last_emit[sig] = t1
        self._emitted[cand['kind']] = self._emitted.get(cand['kind'], 0) + 1
        self._seq += 1
        data = {'id': f'inc-{self._seq:04d}', 'kind': cand['kind'], 'severity': cand['severity'],
                't0_ns': t0, 't1_ns': t1, 'during_probe': probe is not None, 'detail': detail}
        self._emit('qa', 'incident_candidate', data)
        return data
