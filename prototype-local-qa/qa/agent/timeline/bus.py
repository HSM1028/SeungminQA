"""타임라인 버스. 여러 스레드가 사건을 내고, 구독자가 각자 큐로 받는다.

emit은 막히지 않고 예외를 던지지 않는다. 구독 큐가 차면 가장 오래된 사건을 버리고
버린 수를 drop 사건으로 주기적으로 알린다. 사건 dict는 구독자끼리 공유하니 고치지 않는다.
"""
from __future__ import annotations

import threading
from collections import deque
from typing import Any, Mapping, Optional

from agent.contracts import Clock, default_clock
from agent.timeline.schema import make_event, validate_event

_NS = 1_000_000_000


class Subscription:
    """버스에서 사건을 받는 큐 한 개."""

    def __init__(self, name: str, maxsize: int, kinds: Optional[set]) -> None:
        self.name = name
        self.maxsize = max(1, int(maxsize))
        self.kinds = None if kinds is None else frozenset(kinds)
        self.dropped = 0            # 넘쳐서 버린 누계
        self._pending = 0           # 아직 drop 사건으로 알리지 않은 수
        self._pending_since = 0
        self._q: deque = deque()
        self._cv = threading.Condition()
        self._closed = False
        self._woken = False

    @property
    def closed(self) -> bool:
        return self._closed

    def _put(self, ev: dict, count_pending: bool, t_ns: int) -> None:
        with self._cv:
            if self._closed:
                return
            if len(self._q) >= self.maxsize:
                self._q.popleft()
                self.dropped += 1
                if count_pending:
                    if self._pending == 0:
                        self._pending_since = t_ns
                    self._pending += 1
            self._q.append(ev)
            self._cv.notify()

    def _collect(self, t_ns: int, interval_ns: int) -> int:
        """알릴 때가 됐으면 알리지 않은 수를 가져가며 0으로 되돌린다."""
        with self._cv:
            if self._pending and t_ns - self._pending_since >= interval_ns:
                n, self._pending = self._pending, 0
                return n
            return 0

    def _close(self) -> None:
        with self._cv:
            self._closed = True
            self._cv.notify_all()

    def wake(self) -> None:
        """대기 중인 get을 한 번 깨워 None을 돌려주게 한다."""
        with self._cv:
            self._woken = True
            self._cv.notify_all()

    def get(self, timeout: Optional[float] = None) -> Optional[dict]:
        """사건 하나. timeout 초 안에 없거나 깨우기·닫힘이면 None. timeout=None은 무한 대기."""
        with self._cv:
            self._cv.wait_for(lambda: self._q or self._closed or self._woken, timeout)
            if self._q:
                return self._q.popleft()
            self._woken = False
            return None

    def poll(self) -> Optional[dict]:
        """기다리지 않고 사건 하나. 없으면 None."""
        with self._cv:
            return self._q.popleft() if self._q else None

    def drain(self) -> list:
        """지금 쌓인 사건을 모두 꺼낸다."""
        with self._cv:
            out = list(self._q)
            self._q.clear()
            return out

    def __len__(self) -> int:
        with self._cv:
            return len(self._q)


class TimelineBus:
    """session 이름과 시계를 가진 사건 버스."""

    def __init__(self, session: str, clock: Clock = default_clock, drop_report_s: float = 1.0) -> None:
        self.session = session
        self._clock = clock
        self._drop_ns = int(drop_report_s * _NS)
        self._lock = threading.Lock()
        self._subs: list = []
        self._closed = False
        self.emitted = 0    # 전달한 사건 수
        self.invalid = 0    # 형식이 틀려 버린 사건 수
        self.errors = 0     # emit 안에서 예기치 않게 난 예외 수

    def subscribe(self, name: str, maxsize: int = 10000, kinds: Optional[set] = None) -> Subscription:
        sub = Subscription(name, maxsize, kinds)
        with self._lock:
            if self._closed:
                sub._close()
            else:
                self._subs.append(sub)
        return sub

    def emit(self, src: str, kind: str, data: Mapping[str, Any]) -> None:
        """사건을 낸다. 막히지 않고 예외를 던지지 않는다."""
        try:
            ev = make_event(0, src, kind, self.session, dict(data) if isinstance(data, Mapping) else data)
            if validate_event(ev) is not None:
                with self._lock:
                    self.invalid += 1
                return
            with self._lock:
                if self._closed:
                    return
                t = self._clock()
                if type(t) is not int:
                    self.invalid += 1
                    return
                ev['t_ns'] = t      # 시계 읽기와 전달을 한 자물쇠 안에서 해 t_ns 순서를 지킨다
                self.emitted += 1
                self._deliver(ev, True)
                self._report_drops(t, self._drop_ns)
        except Exception:
            try:
                self.errors += 1
            except Exception:
                pass

    def _deliver(self, ev: dict, count_pending: bool) -> None:
        kind = ev['kind']
        for sub in self._subs:
            if sub.kinds is None or kind in sub.kinds:
                sub._put(ev, count_pending, ev['t_ns'])

    def _report_drops(self, t: int, interval_ns: int) -> None:
        """버린 수를 drop 사건으로 낸다. drop 사건이 넘쳐도 다시 알리지 않는다(재귀 방지)."""
        for sub in self._subs:
            n = sub._collect(t, interval_ns)
            if n:
                ev = make_event(t, 'bus', 'drop', self.session, {'subscriber': sub.name, 'count': n})
                self._deliver(ev, False)

    def close(self) -> None:
        """남은 drop 알림을 내고 모든 구독을 닫는다. 구독 큐에 남은 사건은 읽을 수 있다."""
        try:
            with self._lock:
                if self._closed:
                    return
                try:
                    self._report_drops(self._clock(), 0)
                except Exception:
                    self.errors += 1
                self._closed = True
                subs = list(self._subs)
            for sub in subs:
                sub._close()
        except Exception:
            pass
