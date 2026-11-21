"""구조형 월드모델: 상태 믿음 갱신, 상태 그래프, 기대 전이 추적.

"지금 어떤 화면 상태인가"(BeliefUpdater)와 "이 행동을 하면 무엇이 일어나야 하는가"
(WorldModel.expect, ExpectationTracker)를 안다. 기대와 다른 일이 일어나면
expectation_violation 사건이 QA의 이상 후보가 된다.
10_아키텍처.md §4(I8)·§6을 따른다. 표준 라이브러리와 agent.contracts만 쓴다.
"""
from __future__ import annotations

import json
import os
import threading
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Protocol, runtime_checkable

from agent.contracts import (INITIAL_BELIEF, UNKNOWN_STATE, Belief, Clock, Emit,
                             Observation)
from agent.world.gamecard import GameCard

SRC = 'world'
"""타임라인 사건의 src."""

STATS_VERSION = 1


# ---------------------------------------------------------------- 믿음 갱신

class BeliefUpdater:
    """관측을 모아 믿음을 갱신한다. 깜빡임에 흔들리지 않는다(I8).

    같은 새 상태가 confirm_frames번 연속, min_confidence 이상으로 관측돼야 바뀐다.
    신뢰도가 낮거나 카드에 없는 상태의 관측은 모두 'unknown' 관측으로 센다.
    믿음이 바뀌면 version을 1 올리고 belief_change를 낸다. since_ns는 바뀐 시각의 clock()이다.
    """

    def __init__(self, card: GameCard, clock: Clock, emit: Emit,
                 confirm_frames: int = 3, min_confidence: float = 0.6) -> None:
        if confirm_frames < 1:
            raise ValueError('confirm_frames must be >= 1')
        self._card = card
        self._names = frozenset(card.states())
        self._clock = clock
        self._emit = emit
        self._confirm = confirm_frames
        self._min_conf = min_confidence
        self._belief = INITIAL_BELIEF
        self._cand: Optional[str] = None   # 연속으로 관측되는 후보 상태
        self._cand_n = 0
        self._cand_conf = 0.0              # 후보 관측 신뢰도의 합

    def current(self) -> Belief:
        return self._belief

    def _target(self, obs: Observation) -> str:
        """관측이 가리키는 상태. 신뢰도가 낮거나 카드에 없으면 unknown."""
        if obs.state != UNKNOWN_STATE and obs.state in self._names \
                and obs.confidence >= self._min_conf:
            return obs.state
        return UNKNOWN_STATE

    def update(self, obs: Observation) -> Belief:
        target = self._target(obs)
        if target == self._belief.state:
            self._cand = None   # 믿는 상태로 돌아왔으니 후보는 깜빡임이었다
            self._cand_n = 0
            return self._belief
        if target == self._cand:
            self._cand_n += 1
            self._cand_conf += obs.confidence
        else:
            self._cand = target
            self._cand_n = 1
            self._cand_conf = obs.confidence
        if self._cand_n < self._confirm:
            return self._belief
        old = self._belief
        conf = self._cand_conf / self._cand_n
        self._belief = Belief(target, self._card.state_class(target), self._clock(),
                              old.version + 1, conf)
        self._cand = None
        self._cand_n = 0
        self._emit(SRC, 'belief_change', {
            'from': old.state, 'to': target, 'state_class': self._belief.state_class,
            'version': self._belief.version, 'confidence': conf})
        return self._belief


# ---------------------------------------------------------------- 기대와 월드모델

@dataclass(frozen=True)
class Expectation:
    """행동 뒤에 기대하는 것: 가야 할 상태들과 그 기한."""
    next_states: tuple[str, ...]
    within_ms: int


@runtime_checkable
class Predictor(Protocol):
    """기대 예측기. 구조형(WorldModel)과 나중의 학습형이 같은 인터페이스를 쓴다."""

    def expect(self, state: str, action: str) -> Optional[Expectation]:
        """(상태, 행동)에 대한 기대. 모르면 None."""


class WorldModel:
    """게임 카드의 전이로 만든 상태 그래프와 전이 통계."""

    def __init__(self, card: GameCard, emit: Emit) -> None:
        self._card = card
        self._emit = emit
        self._edges: dict[str, list[dict]] = {}
        for t in card.transitions():
            self._edges.setdefault(t['from'], []).append(t)
        self._lock = threading.Lock()
        # (src, action, dst) -> [count, expected, total_ms, max_ms]
        self._stats: dict[tuple[str, str, str], list] = {}

    @property
    def card(self) -> GameCard:
        return self._card

    def transitions_from(self, state: str) -> list[dict]:
        return [dict(t) for t in self._edges.get(state, [])]

    def path(self, src: str, dst: str) -> Optional[list[dict]]:
        """src에서 dst까지 가는 전이 목록(최소 단계). 같으면 []. 갈 수 없으면 None."""
        if src == dst:
            return []
        return self._bfs(src, lambda s: s == dst)

    def path_to_class(self, src: str, cls: str) -> Optional[list[dict]]:
        """src에서 부류 cls의 가장 가까운 상태로 가는 전이 목록. 이미 거기면 []."""
        return self._bfs(src, lambda s: self._card.state_class(s) == cls)

    def _bfs(self, src: str, goal) -> Optional[list[dict]]:
        if goal(src):
            return []
        seen = {src}
        queue: deque[tuple[str, list[dict]]] = deque([(src, [])])
        while queue:
            cur, steps = queue.popleft()
            for t in self._edges.get(cur, []):
                nxt = t['to']
                if nxt in seen:
                    continue
                route = steps + [dict(t)]
                if goal(nxt):
                    return route
                seen.add(nxt)
                queue.append((nxt, route))
        return None

    def expect(self, state: str, action: str) -> Optional[Expectation]:
        """카드의 전이에서 (상태, 행동)의 기대를 찾는다. 같은 행동의 전이가 여럿이면 합친다."""
        hits = [t for t in self._edges.get(state, []) if t['action'] == action]
        if not hits:
            return None
        nxt = tuple(dict.fromkeys(t['to'] for t in hits))
        return Expectation(nxt, int(max(t['expect_ms'] for t in hits)))

    # -------- 통계

    def record(self, src: str, dst: str, action: str, ms: float, expected: bool) -> None:
        """실제로 일어난 전이를 통계에 더한다."""
        with self._lock:
            e = self._stats.setdefault((src, action, dst), [0, 0, 0.0, 0.0])
            e[0] += 1
            e[1] += 1 if expected else 0
            e[2] += ms
            e[3] = max(e[3], ms)

    def stats(self) -> dict:
        """{src: {action: {dst: {count, expected, total_ms, max_ms, mean_ms}}}}"""
        out: dict[str, dict] = {}
        with self._lock:
            for (src, action, dst), (n, ok, total, mx) in sorted(self._stats.items()):
                out.setdefault(src, {}).setdefault(action, {})[dst] = {
                    'count': n, 'expected': ok, 'total_ms': total, 'max_ms': mx,
                    'mean_ms': total / n}
        return out

    def save(self, path: Any) -> None:
        """통계를 JSON으로 쓴다(임시 파일에 쓰고 바꿔 넣는다)."""
        doc = {'version': STATS_VERSION, 'game': self._card.game, 'stats': self.stats()}
        p = Path(path)
        tmp = p.with_name(p.name + '.tmp')
        tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding='utf-8')
        os.replace(tmp, p)

    def load(self, path: Any) -> None:
        """save로 쓴 통계를 읽어 현재 통계를 바꾼다. 형식이 틀리면 ValueError(통계는 그대로)."""
        doc = json.loads(Path(path).read_text(encoding='utf-8'))
        if not isinstance(doc, dict) or doc.get('version') != STATS_VERSION:
            raise ValueError('stats: 지원하지 않는 형식')
        if doc.get('game') != self._card.game:
            raise ValueError(f"stats: 다른 게임의 통계({doc.get('game')!r})")
        loaded: dict[tuple[str, str, str], list] = {}
        try:
            for src, acts in doc['stats'].items():
                for action, dsts in acts.items():
                    for dst, v in dsts.items():
                        loaded[(src, action, dst)] = [
                            int(v['count']), int(v['expected']),
                            float(v['total_ms']), float(v['max_ms'])]
        except (KeyError, TypeError, ValueError, AttributeError) as e:
            raise ValueError(f'stats: 형식 오류: {e}') from e
        with self._lock:
            self._stats = loaded


# ---------------------------------------------------------------- 기대 추적

class ExpectationTracker:
    """행동을 한 뒤 기대한 전이가 일어나는지 본다. 한 번에 하나만 추적한다.

    arm으로 행동을 알리고, 틱마다 observe로 믿음을 넘긴다.
      - 기대한 상태로 가면 transition(expected=true), 통계에 기록, 연속 위반 수 0.
      - 기한이 지나도 상태가 그대로면 expectation_violation 한 번, 연속 위반 수 +1.
      - 기대 밖 상태로 가면 transition(expected=false), 통계에 기록, 연속 위반 수 0
        (반응은 있었으니 '무반응'의 연속이 아니다).
    """

    def __init__(self, model: WorldModel, emit: Emit) -> None:
        self._model = model
        self._emit = emit
        self._armed: Optional[tuple[str, str, int, Expectation]] = None
        self._key: Optional[tuple[str, str]] = None   # 마지막 위반의 (state, action)
        self._violations = 0

    def arm(self, state: str, action: str, now_ns: int) -> bool:
        """행동을 알린다. 기대가 정의돼 있으면 True. 없으면 추적하지 않는다(이전 추적도 버린다)."""
        exp = self._model.expect(state, action)
        if exp is None:
            self._armed = None
            return False
        self._armed = (state, action, now_ns, exp)
        return True

    def pending(self) -> bool:
        """기대를 기다리는 중인가."""
        return self._armed is not None

    def violations(self) -> int:
        """같은 (state, action)에서 이어진 위반 수."""
        return self._violations

    def reset(self) -> None:
        """추적과 연속 위반 수를 지운다."""
        self._armed = None
        self._key = None
        self._violations = 0

    def observe(self, belief: Belief, now_ns: int) -> None:
        if self._armed is None:
            return
        state, action, t0, exp = self._armed
        waited = (now_ns - t0) / 1e6
        if belief.state in exp.next_states:
            self._finish(state, belief.state, action, waited, True)
        elif belief.state != state:
            self._finish(state, belief.state, action, waited, False)
        elif waited > exp.within_ms:
            self._armed = None
            key = (state, action)
            self._violations = self._violations + 1 if key == self._key else 1
            self._key = key
            self._emit(SRC, 'expectation_violation', {
                'state': state, 'action': action, 'expected': list(exp.next_states),
                'observed': belief.state, 'waited_ms': waited})

    def _finish(self, src: str, dst: str, action: str, ms: float, expected: bool) -> None:
        self._armed = None
        self._key = None
        self._violations = 0
        self._model.record(src, dst, action, ms, expected)
        self._emit(SRC, 'transition', {
            'from': src, 'to': dst, 'action': action, 'ms': ms, 'expected': expected})
