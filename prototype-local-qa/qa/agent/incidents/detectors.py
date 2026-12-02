"""버그 후보 탐지기. 사건 흐름을 받기만 하고 행동을 바꾸지 않는다.

각 탐지기는 feed(event) -> 후보 목록. 후보는
{'kind', 'severity', 't0_ns', 't1_ns', 'detail'} 이다.
같은 상황에서는 한 번만 내고, 상황이 풀리면 다시 낼 수 있다.
"""
from __future__ import annotations

from typing import Any, Optional

Candidate = dict

_NOT_COUNTED = ('loading', 'cutscene', 'menu')  # 화면이 멈춰 있어도 정상인 부류
_MOTION_STILL = 0.001
_DARK_LIMIT = 0.97


def _cand(kind: str, severity: str, t0_ns: int, t1_ns: int, **detail: Any) -> Candidate:
    return {'kind': kind, 'severity': severity, 't0_ns': t0_ns, 't1_ns': t1_ns, 'detail': detail}


class Detector:
    INPUT_KINDS: tuple[str, ...] = ()
    CANDIDATE_KINDS: tuple[str, ...] = ()

    def feed(self, event: dict) -> list[Candidate]:
        raise NotImplementedError


class TerrainStuckDetector(Detector):
    """복귀 사다리를 다 쓰고도 못 빠져나온 막힘."""

    INPUT_KINDS: tuple[str, ...] = ('recovery_start', 'recovery_end')
    CANDIDATE_KINDS: tuple[str, ...] = ('terrain_stuck',)

    def __init__(self) -> None:
        self._start_ns: Optional[int] = None

    def feed(self, event: dict) -> list[Candidate]:
        data = event.get('data') or {}
        if data.get('class') != 'stuck':
            return []
        kind = event.get('kind')
        if kind == 'recovery_start':
            self._start_ns = event['t_ns']
            return []
        if kind != 'recovery_end':
            return []
        t0 = self._start_ns if self._start_ns is not None else event['t_ns']
        self._start_ns = None
        if data.get('ok') is not False:
            return []
        return [_cand('terrain_stuck', 'S2', t0, event['t_ns'], ms=data.get('ms'))]


class SoftlockDetector(Detector):
    """같은 (상태, 행동)의 기대 위반이 연속으로 이어지는 소프트락."""

    INPUT_KINDS: tuple[str, ...] = ('transition', 'expectation_violation')
    CANDIDATE_KINDS: tuple[str, ...] = ('softlock',)

    def __init__(self, threshold: int = 3) -> None:
        self._threshold = threshold
        self._runs: dict[tuple, dict] = {}  # key -> {'n', 't0', 'fired'}

    def feed(self, event: dict) -> list[Candidate]:
        kind = event.get('kind')
        data = event.get('data') or {}
        if kind == 'transition':
            if data.get('expected'):
                self._runs.pop((data.get('from'), data.get('action')), None)
            return []
        if kind != 'expectation_violation':
            return []
        key = (data.get('state'), data.get('action'))
        run = self._runs.setdefault(key, {'n': 0, 't0': event['t_ns'], 'fired': False})
        run['n'] += 1
        if run['fired'] or run['n'] < self._threshold:
            return []
        run['fired'] = True
        return [_cand('softlock', 'S2', run['t0'], event['t_ns'],
                      state=key[0], action=key[1], count=run['n'],
                      expected=data.get('expected'), observed=data.get('observed'))]


class _BeliefClass:
    """belief_change로 현재 믿음의 부류를 따라간다."""

    def __init__(self) -> None:
        self.state_class: Optional[str] = None

    def update(self, event: dict) -> bool:
        if event.get('kind') != 'belief_change':
            return False
        self.state_class = (event.get('data') or {}).get('state_class')
        return True


class FreezeDetector(Detector):
    """입력을 보냈는데도 화면이 멈춰 있는 상태가 seconds 넘게 이어지는 정지."""

    INPUT_KINDS: tuple[str, ...] = ('belief_change', 'input_sent', 'observation')
    CANDIDATE_KINDS: tuple[str, ...] = ('freeze',)

    def __init__(self, seconds: float = 5.0) -> None:
        self._limit_ns = int(seconds * 1e9)
        self._belief = _BeliefClass()
        self._reset()

    def _reset(self) -> None:
        self._still_ns: Optional[int] = None
        self._inputs = 0
        self._fired = False

    def feed(self, event: dict) -> list[Candidate]:
        kind = event.get('kind')
        data = event.get('data') or {}
        if self._belief.update(event):
            if self._belief.state_class in _NOT_COUNTED:
                self._reset()
            return []
        if kind == 'input_sent':
            if self._still_ns is not None and data.get('down') is True:
                self._inputs += 1
            return []
        if kind != 'observation':
            return []
        motion = (data.get('signals') or {}).get('motion')
        if motion is None:
            return []
        if motion >= _MOTION_STILL or self._belief.state_class in _NOT_COUNTED:
            self._reset()
            return []
        t = event['t_ns']
        if self._still_ns is None:
            self._still_ns = t
        if self._fired or self._inputs == 0 or t - self._still_ns <= self._limit_ns:
            return []
        self._fired = True
        return [_cand('freeze', 'S2', self._still_ns, t, motion=motion,
                      still_s=round((t - self._still_ns) / 1e9, 3), inputs=self._inputs,
                      state=data.get('state'))]


class BlackScreenDetector(Detector):
    """게임플레이 중 화면이 seconds 넘게 검은 상태."""

    INPUT_KINDS: tuple[str, ...] = ('belief_change', 'observation')
    CANDIDATE_KINDS: tuple[str, ...] = ('black_screen',)

    def __init__(self, seconds: float = 3.0) -> None:
        self._limit_ns = int(seconds * 1e9)
        self._belief = _BeliefClass()
        self._dark_ns: Optional[int] = None
        self._fired = False

    def feed(self, event: dict) -> list[Candidate]:
        if self._belief.update(event):
            if self._belief.state_class != 'gameplay':
                self._dark_ns, self._fired = None, False
            return []
        if event.get('kind') != 'observation':
            return []
        dark = ((event.get('data') or {}).get('signals') or {}).get('dark')
        if dark is None:
            return []
        if dark <= _DARK_LIMIT or self._belief.state_class != 'gameplay':
            self._dark_ns, self._fired = None, False
            return []
        t = event['t_ns']
        if self._dark_ns is None:
            self._dark_ns = t
        if self._fired or t - self._dark_ns <= self._limit_ns:
            return []
        self._fired = True
        return [_cand('black_screen', 'S3', self._dark_ns, t, dark=dark,
                      dark_s=round((t - self._dark_ns) / 1e9, 3))]


class CrashDetector(Detector):
    """세션이 크래시나 멈춤으로 끝났다."""

    INPUT_KINDS: tuple[str, ...] = ('session_end',)
    CANDIDATE_KINDS: tuple[str, ...] = ('crash',)

    def feed(self, event: dict) -> list[Candidate]:
        if event.get('kind') != 'session_end':
            return []
        reason = (event.get('data') or {}).get('reason')
        if reason not in ('crash', 'hang'):
            return []
        return [_cand('crash', 'S1', event['t_ns'], event['t_ns'], reason=reason)]


class ForbiddenDetector(Detector):
    """금지 상태에 들어갔다. 금지 상태에 머무는 동안은 다시 내지 않는다."""

    INPUT_KINDS: tuple[str, ...] = ('belief_change',)
    CANDIDATE_KINDS: tuple[str, ...] = ('forbidden_state',)

    def __init__(self) -> None:
        self._inside = False

    def feed(self, event: dict) -> list[Candidate]:
        if event.get('kind') != 'belief_change':
            return []
        data = event.get('data') or {}
        if data.get('state_class') != 'forbidden':
            self._inside = False
            return []
        if self._inside:
            return []
        self._inside = True
        return [_cand('forbidden_state', 'S1', event['t_ns'], event['t_ns'],
                      state=data.get('to'), previous=data.get('from'))]


class ObjectiveBlockedDetector(Detector):
    """목표 진행 불가. 같은 목표는 다시 시작하기 전까지 한 번만 낸다."""

    INPUT_KINDS: tuple[str, ...] = ('objective_start', 'objective_blocked')
    CANDIDATE_KINDS: tuple[str, ...] = ('objective_blocked',)

    def __init__(self) -> None:
        self._blocked: set = set()

    def feed(self, event: dict) -> list[Candidate]:
        kind = event.get('kind')
        data = event.get('data') or {}
        if kind == 'objective_start':
            self._blocked.discard(data.get('id'))
            return []
        if kind != 'objective_blocked':
            return []
        oid = data.get('id')
        if oid in self._blocked:
            return []
        self._blocked.add(oid)
        return [_cand('objective_blocked', 'S3', event['t_ns'], event['t_ns'],
                      objective=oid, reason=data.get('reason'))]


def default_detectors() -> list:
    return [TerrainStuckDetector(), SoftlockDetector(), FreezeDetector(),
            BlackScreenDetector(), CrashDetector(), ForbiddenDetector(),
            ObjectiveBlockedDetector()]
