"""탐침 감독: 언제 어디서 무엇을 탐침할지 정하고, 탐침 사건과 복귀 확인을 맡는다.

상태: IDLE -> SELECTED(due가 고름) -> ACTIVE(begin) -> RETURNING(finish) -> IDLE(probe_end).
매 틱 update가 먼저 불리고, 그다음 BT가 due·begin·mark·finish를 부른다.
시간은 인자로 받은 now_ns만 쓴다.
"""
from __future__ import annotations

import random
from typing import Any, Mapping, Optional

from agent.contracts import Blackboard, Emit, resolve
from agent.probe.library import PROBE_KINDS, probe_library
from agent.world.gamecard import GameCard

_NS_PER_MS = 1_000_000

STILL_MOTION = 0.01
"""이보다 화면 변화가 작으면 정지로 본다."""
STILL_NS = 1_000_000_000
"""정지가 이 시간을 넘으면 벽에 막혔을 가능성으로 본다."""
RETURN_MOTION = 0.02
"""복귀 확인: 이보다 화면 변화가 커야 진행으로 돌아왔다고 본다."""

_IDLE, _SELECTED, _ACTIVE, _RETURNING = 'idle', 'selected', 'active', 'returning'


def hamming(a: str, b: str) -> Optional[int]:
    """16진 문자열 지문 둘의 해밍 거리. 해석할 수 없으면 None."""
    try:
        return (int(a, 16) ^ int(b, 16)).bit_count()
    except (TypeError, ValueError):
        return None


def _num(v: Any) -> Optional[float]:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    return float(v)


class ProbeDirector:
    def __init__(self, card: GameCard, emit: Emit, seed: int = 0, min_interval_ms: float = 30000,
                 return_budget_ms: float = 10000, place_distance: int = 10) -> None:
        self._emit = emit
        self._rng = random.Random(seed)
        self.min_interval_ms = min_interval_ms
        self.return_budget_ms = return_budget_ms
        self.place_distance = place_distance
        rules = card.probe_rules()
        self._ratio = float(rules['session_ratio'])
        self._max_ms = rules['max_ms']
        self._cooldown_ms = float(rules['cooldown_ms'])
        lib = probe_library(card)
        self._kinds = tuple(k for k in PROBE_KINDS if f'probe_{k}' in lib)

        self._state = _IDLE
        self._session_ns: Optional[int] = None
        self._still_since: Optional[int] = None
        self._due_seen = False
        self._last_due_ns = 0
        self._selected: Optional[dict] = None
        self._bb: Optional[Blackboard] = None
        self._start_ns = 0
        self._end_ns = 0
        self._end_info: dict = {}
        self._last_end_ns: Optional[int] = None  # 지난 탐침 행동이 끝난 시각
        self._places: list[str] = []  # 탐침한 장소들(대표 지문)
        self._combos: dict[tuple[Optional[str], str], int] = {}  # (장소, 종류) -> 마지막 시작 시각
        self._count = 0
        self._spent_ns = 0
        self._ended = 0
        self._returned = 0

    # ------------------------------------------------------------ 공개 조회

    def selected(self) -> Optional[dict]:
        """고른 탐침 {'id', 'kind', 'place', 'budget_ms'}. 없으면 None."""
        return dict(self._selected) if self._selected else None

    def stats(self) -> dict:
        return {'probes': self._count, 'ended': self._ended, 'spent_ms': self._spent_ns / _NS_PER_MS,
                'combos': len(self._combos), 'returned': self._returned}

    # ------------------------------------------------------------ 틱

    def update(self, snap: Mapping[str, Any], now_ns: int) -> None:
        """매 틱 BT보다 먼저. 선점 처리와 복귀 확인."""
        self._observe(snap, now_ns)
        if self._state in (_SELECTED, _ACTIVE) and not self._due_seen:
            if self._state == _ACTIVE:
                self._end_action(self._last_due_ns, 'preempted')
            else:
                self._selected = None
                self._state = _IDLE
        if self._state == _RETURNING:
            self._check_return(snap, now_ns)
        self._due_seen = False

    def due(self, snap: Mapping[str, Any], now_ns: int) -> bool:
        """탐침 가지를 선택할지. 진행 중이면 True, 아니면 시작 조건을 본다."""
        self._observe(snap, now_ns)
        self._due_seen = True
        self._last_due_ns = now_ns
        if self._state in (_SELECTED, _ACTIVE):
            return True
        if self._state == _RETURNING:
            return False
        if resolve(snap, 'belief.state_class') != 'gameplay' or not self._kinds:
            return False
        if self._last_end_ns is not None and now_ns - self._last_end_ns < self.min_interval_ms * _NS_PER_MS:
            return False
        if not self._budget_ok(now_ns):
            return False
        fp = resolve(snap, 'obs.signals.place')
        if not (isinstance(fp, str) and hamming(fp, fp) is not None):
            fp = None  # 지문이 없거나 해석할 수 없음
        known = self._known_place(fp)
        new_place = fp is not None and known is None
        stuck = self._still_since is not None and now_ns - self._still_since > STILL_NS
        if not (new_place or stuck):
            return False
        place = known if known is not None else fp
        kind = self._pick_kind(place, now_ns)
        if kind is None:
            return False
        self._count += 1
        self._selected = {'id': f'probe-{self._count}', 'kind': kind, 'place': place,
                          'budget_ms': self._max_ms}
        self._state = _SELECTED
        return True

    # ------------------------------------------------------------ BT 잎이 부르는 쪽

    def begin(self, bb: Blackboard, now_ns: int) -> bool:
        """탐침 시작. probe_start는 탐침마다 한 번. 진행할 탐침이 없으면 False."""
        if self._state not in (_SELECTED, _ACTIVE) or self._selected is None:
            return False
        sel = self._selected
        if self._state == _SELECTED:
            self._state = _ACTIVE
            self._start_ns = now_ns
            self._bb = bb
            if sel['place'] is not None and sel['place'] not in self._places:
                self._places.append(sel['place'])
            self._combos[(sel['place'], sel['kind'])] = now_ns
            self._emit('probe', 'probe_start', {'id': sel['id'], 'kind': sel['kind'],
                                                'place': sel['place'], 'budget_ms': sel['budget_ms']})
        bb.set('probe', dict(sel))
        bb.set('mode', 'probe')
        return True

    def mark(self, step: str, kind: str, key: Optional[str], now_ns: int) -> None:
        """탐침 행동 한 단계를 기록한다."""
        if self._state != _ACTIVE or self._selected is None:
            return
        self._emit('probe', 'probe_action', {'id': self._selected['id'], 'step': step,
                                             'kind': kind, 'key': key})

    def finish(self, bb: Blackboard, now_ns: int, reason: str = 'done') -> None:
        """탐침 행동이 끝남. 진행 모드로 돌리고 복귀 확인을 시작한다."""
        if self._state == _ACTIVE:
            self._end_action(now_ns, reason)
        bb.set('mode', 'progress')
        bb.set('probe', None)

    # ------------------------------------------------------------ 안쪽

    def _observe(self, snap: Mapping[str, Any], now_ns: int) -> None:
        if self._session_ns is None:
            self._session_ns = now_ns
        motion = _num(resolve(snap, 'obs.signals.motion'))
        if motion is not None and motion < STILL_MOTION:
            if self._still_since is None:
                self._still_since = now_ns
        else:
            self._still_since = None

    def _budget_ok(self, now_ns: int) -> bool:
        if self._ratio <= 0:
            return False
        elapsed = now_ns - (self._session_ns if self._session_ns is not None else now_ns)
        return self._spent_ns <= self._ratio * elapsed

    def _known_place(self, fp: Any) -> Optional[str]:
        """fp가 place_distance 안인 탐침한 장소의 대표 지문. 없으면 None."""
        if not isinstance(fp, str):
            return None
        for p in self._places:
            d = hamming(fp, p)
            if d is not None and d <= self.place_distance:
                return p
        return None

    def _pick_kind(self, place: Optional[str], now_ns: int) -> Optional[str]:
        """안 해 본 (장소, 종류)를 먼저, 없으면 쿨다운이 끝난 것 중에서 시드 무작위로."""
        fresh = [k for k in self._kinds if (place, k) not in self._combos]
        if fresh:
            return self._rng.choice(fresh)
        cd_ns = self._cooldown_ms * _NS_PER_MS
        ready = [k for k in self._kinds if now_ns - self._combos[(place, k)] >= cd_ns]
        return self._rng.choice(ready) if ready else None

    def _end_action(self, end_ns: int, reason: str) -> None:
        """탐침 행동 종료 처리 후 복귀 확인 상태로."""
        sel = self._selected or {}
        ms = max(0, end_ns - self._start_ns) / _NS_PER_MS
        self._spent_ns += max(0, end_ns - self._start_ns)
        self._end_ns = end_ns
        self._last_end_ns = end_ns
        self._end_info = {'id': sel.get('id'), 'kind': sel.get('kind'), 'ms': ms, 'reason': reason}
        self._state = _RETURNING
        self._selected = None
        self._still_since = None
        if reason == 'preempted' and self._bb is not None:
            self._bb.set('mode', 'progress')
            self._bb.set('probe', None)

    def _check_return(self, snap: Mapping[str, Any], now_ns: int) -> None:
        waited = now_ns - self._end_ns
        budget = self.return_budget_ms * _NS_PER_MS
        progress_ns = snap.get('last_progress_ns')
        if isinstance(progress_ns, int):
            # 런타임이 진행 사건의 시각을 알려 준다. 탐침이 끝난 뒤에 진행이 있었어야 돌아온 것이다
            moved = progress_ns > self._end_ns
        else:
            motion = _num(resolve(snap, 'obs.signals.motion'))
            moved = motion is not None and motion > RETURN_MOTION
        back = resolve(snap, 'belief.state_class') == 'gameplay' and moved
        if waited <= budget and back:
            self._finish_return(True)
        elif waited >= budget:
            self._finish_return(False)

    def _finish_return(self, returned: bool) -> None:
        self._state = _IDLE
        self._ended += 1
        self._returned += 1 if returned else 0
        self._emit('probe', 'probe_end', dict(self._end_info, returned=returned))
