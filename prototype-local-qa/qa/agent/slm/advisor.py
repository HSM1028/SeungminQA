"""SLM 비동기 조언자. 요청은 막히지 않고, 결과는 poll()로 가져간다.

실행 1건 + 대기 1건. 새 요청이 오면 대기 중이던 것은 버려진다.
믿음 버전이 달라졌는지는 호출자가 판단한다(결과에 요청 당시 버전을 실어 준다).
"""
from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Optional

from agent.contracts import Clock, Emit, default_clock, null_emit

SRC = 'slm'
MAX_RESULTS = 16
"""poll되지 않은 결과를 쌓아 두는 상한. 넘으면 가장 오래된 것을 버린다."""

Validate = Callable[[dict], Optional[str]]


@dataclass(frozen=True)
class AdviceResult:
    ticket: int
    kind: str
    ok: bool
    data: Optional[dict]
    error: Optional[str]
    ms: float
    belief_version: int


@dataclass
class _Job:
    ticket: int
    kind: str
    system: str
    text: str
    schema: dict
    belief_version: int
    image: Any
    validate: Optional[Validate]


class Advisor:
    def __init__(self, client: Any, clock: Clock = default_clock, emit: Emit = null_emit,
                 deadline_ms: float = 5000) -> None:
        self._client = client
        self._clock = clock
        self._emit_fn = emit
        self._deadline_ms = deadline_ms
        self._cv = threading.Condition()
        self._current: Optional[_Job] = None   # 실행 중(또는 곧 시작할) 요청
        self._pending: Optional[_Job] = None   # 대기 1건
        self._results: deque[AdviceResult] = deque(maxlen=MAX_RESULTS)
        self._next_ticket = 1
        self._stopped = False
        self._thread = threading.Thread(target=self._loop, name='slm-advisor', daemon=True)
        self._thread.start()

    # ------------------------------------------------------------ 호출자 쪽(막히지 않는다)

    def request(self, kind: str, system: str, text: str, schema: dict, belief_version: int,
                image: Any = None, validate: Optional[Validate] = None) -> int:
        """요청을 넣고 표를 돌려준다. 실행 중이면 대기 자리로 가고, 있던 대기 요청은 버려진다."""
        dropped: Optional[_Job] = None
        reason = 'superseded'
        with self._cv:
            job = _Job(self._next_ticket, kind, system, text, schema, belief_version, image, validate)
            self._next_ticket += 1
            if self._stopped:
                dropped, reason = job, 'stopped'
            elif self._current is None:
                self._current = job
                self._cv.notify()
            else:
                dropped, self._pending = self._pending, job
        if dropped is not None:
            self._reject(dropped, reason)
        return job.ticket

    def poll(self) -> Optional[AdviceResult]:
        """끝난 결과를 하나씩, 한 번만 돌려준다. 없으면 None."""
        with self._cv:
            return self._results.popleft() if self._results else None

    def busy(self) -> bool:
        with self._cv:
            return self._current is not None or self._pending is not None

    def stop(self) -> None:
        """대기 요청을 버리고 작업 스레드를 멈춘다. 클라이언트가 붙잡혀 있어도 오래 기다리지 않는다."""
        with self._cv:
            self._stopped = True
            dropped, self._pending = self._pending, None
            self._cv.notify_all()
        if dropped is not None:
            self._reject(dropped, 'stopped')
        self._thread.join(timeout=1.0)
        if not self._thread.is_alive():
            close_fn = getattr(self._client, 'close', None)
            if callable(close_fn):
                close_fn()

    # ------------------------------------------------------------ 작업 스레드

    def _loop(self) -> None:
        while True:
            with self._cv:
                while self._current is None and not self._stopped:
                    self._cv.wait()
                if self._stopped:
                    return
                job = self._current
            try:
                self._run(job)
            except Exception as ex:  # 어떤 일이 있어도 스레드는 계속 돈다
                self._finish(job, False, None, f'error: internal {type(ex).__name__}', 0.0)
            with self._cv:
                self._current, self._pending = self._pending, None

    def _run(self, job: _Job) -> None:
        self._emit('slm_request', {'id': job.ticket, 'kind': job.kind, 'belief_version': job.belief_version})
        t0 = self._clock()
        try:
            img_arg = job.image() if callable(job.image) else job.image
            data = self._client.ask(job.system, job.text, job.schema, image=img_arg)
        except Exception as ex:
            ms = (self._clock() - t0) / 1e6
            self._fail(job, f'error: {type(ex).__name__}: {ex}'[:200], ms)
            return
        ms = (self._clock() - t0) / 1e6
        if ms > self._deadline_ms:
            self._emit('slm_timeout', {'id': job.ticket, 'kind': job.kind, 'ms': ms})
            self._finish(job, False, None, 'deadline', ms)
            return
        if job.validate is not None:
            try:
                problem = job.validate(data)
            except Exception as ex:
                problem = f'validate error: {type(ex).__name__}: {ex}'[:200]
            if problem:
                self._fail(job, problem, ms)
                return
        self._emit('slm_response', {'id': job.ticket, 'kind': job.kind, 'ms': ms, 'ok': True})
        self._finish(job, True, data, None, ms)

    def _fail(self, job: _Job, reason: str, ms: float) -> None:
        self._emit('slm_rejected', {'id': job.ticket, 'kind': job.kind, 'reason': reason})
        self._finish(job, False, None, reason, ms)

    def _reject(self, job: _Job, reason: str) -> None:
        """시작하지 못한 요청을 버린다. 호출자가 표로 알 수 있게 실패 결과도 남긴다."""
        self._fail(job, reason, 0.0)

    def _finish(self, job: _Job, ok: bool, data: Optional[dict], error: Optional[str], ms: float) -> None:
        result = AdviceResult(job.ticket, job.kind, ok, data, error, ms, job.belief_version)
        with self._cv:
            self._results.append(result)

    def _emit(self, kind: str, data: dict) -> None:
        try:
            self._emit_fn(SRC, kind, data)
        except Exception:
            pass
