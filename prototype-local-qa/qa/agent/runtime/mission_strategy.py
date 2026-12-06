"""사망 2번 뒤 전략 전환의 런타임 부품(D60 §3·7-5). 어휘와 판단 조각은 agent.slm.strategy에 있다.

카드 절 mission.strategy(enabled가 true이고 strategy.check를 통과할 때만)의 옵션마다 overlay를 덮은 카드를 시작 때
만들어 두고, 고른 옵션의 카드를 services['card']에 넣는다. 모델은 사망·메뉴 화면에서만 묻고 답은 기다리지 않는다:
물은 뒤 첫 gameplay 틱에 답이 있으면 그것을, 없으면 규칙 대안(카드에 적은 순서)을 쓴다. 입력은 보내지 않는다.
한계: 조언자에는 취소가 없어, 답이 늦으면 그 추론은 gameplay에 돌아온 뒤에도 기한(deadline_ms)까지 게임과 GPU를 나눠 쓴다.
부활에 걸리는 시간과 답 시간은 아직 재지 않았다.

사건(src strategy): strategy_choice {objective, candidates, chosen, by: model|fallback,
why: ok|rejected|deadline|not_ready|no_model, ms: 답이 있으면 모델 시간, 없으면 물은 뒤 지난 시간},
strategy_reset {objective: 새 목표, from: 풀린 전략}.
"""
from __future__ import annotations

import copy
import os
from collections import deque
from typing import Any, Callable, Mapping, Optional

from agent.contracts import Emit
from agent.slm import strategy
from agent.slm.advisor import Advisor
from agent.world.gamecard import CardError, GameCard

SRC = 'strategy'
ENV_ENABLE = 'QA_STRATEGY'
NEED = 2
DEADLINE_MS = 15_000
FRAME_EVERY_NS = 1_000_000_000
FRAMES_KEPT = 4                     # 모델에게는 가장 오래된 것을 보낸다(사망 화면이 뜨는 중이 아닌 앞 화면)
FEED_SIZE = 2000


def strategy_clause(card) -> Optional[dict]:
    """켜져 있고 검사를 통과한 mission.strategy 절의 사본. 아니면 None. QA_STRATEGY=1이면 카드가 꺼져 있어도 검사를 통과한 절을 켠다(실게임 시험용, QA_THREAT와 같은 방식)."""
    clause = (card.mission() or {}).get('strategy')
    if not isinstance(clause, dict) or not clause:
        return None
    forced = os.environ.get(ENV_ENABLE) == '1'
    if (clause.get('enabled') is not True and not forced) or strategy.check(clause, card.data['mission']):
        return None
    return copy.deepcopy(clause)


def _option_cards(card, clause: dict) -> dict:
    """옵션 이름 -> overlay를 덮은 카드(카드에 적은 순서). 카드 검증을 통과하지 못한 옵션은 뺀다."""
    out = {}
    for name, option in clause['options'].items():
        mission = strategy.apply_overlay(card.data['mission'], option['overlay'])
        mission.pop('strategy', None)       # 다른 옵션이 덮을 절을 지웠을 수 있어 덮은 카드에는 전략 절을 두지 않는다
        try:
            out[name] = GameCard.from_dict({**card.data, 'mission': mission}, card.base_dir)
        except CardError:
            continue
    return out


class StrategyRunner:
    """틱 스레드에서만 부른다. events는 strategy.LIFE_KINDS를 받는 타임라인 구독(drain), advisor는 이 객체 전용이다."""

    def __init__(self, card, clause: dict, advisor: Optional[Advisor], events: Any, emit: Emit) -> None:
        self._base = card
        self._cards = _option_cards(card, clause)
        self._describe = {name: clause['options'][name]['describe'] for name in self._cards}
        self._gate = strategy.StrategyGate(self._describe, clause.get('need', NEED))
        self._advisor = advisor
        self._events = events
        self._emit = emit
        self._log = strategy.LifeLog()
        self._frames: deque = deque(maxlen=FRAMES_KEPT)
        self._frame_ns: Optional[int] = None
        self._frames_old = False                    # 사망 뒤의 첫 gameplay 틱에 앞 목숨의 프레임을 버린다
        self._objective: Optional[str] = None       # 마지막으로 센 사망의 목표 id
        self._pending: Optional[dict] = None        # 물었고 아직 적용하지 않은 것
        self._choices = 0
        self._by_model = 0

    def update(self, snap: Mapping[str, Any], now_ns: int, bb, services: dict) -> None:
        for event in self._events.drain():
            if self._log.feed(event) is not None:
                self._death(services)
        belief = snap.get('belief')
        cls = getattr(belief, 'state_class', None)
        if cls == 'gameplay':
            self._keep_frame(now_ns, services)
            if self._pending is not None:
                self._choose(now_ns, services)
        elif self._gate.due(cls):
            self._ask(now_ns, belief)

    def _death(self, services: dict) -> None:
        objective, before = self._log.objective_id, self._gate.current
        self._gate.death(objective)
        self._frames_old = True
        if objective is not None:
            self._objective = objective
        if before != strategy.KEEP and self._gate.current == strategy.KEEP:
            services['card'] = self._base
            self._emit(SRC, 'strategy_reset', {'objective': objective, 'from': before})

    def _keep_frame(self, now_ns: int, services: dict) -> None:
        if self._frames_old:
            self._frames.clear()
            self._frames_old, self._frame_ns = False, None
        if self._frame_ns is not None and now_ns - self._frame_ns < FRAME_EVERY_NS:
            return
        source = services.get('frame_source')
        frame = source.latest() if source is not None else None
        if frame is not None:
            self._frame_ns = now_ns
            self._frames.append(frame.image)

    def _ask(self, now_ns: int, belief) -> None:
        candidates = self._gate.candidates()
        ticket = None
        if self._advisor is not None:
            system, text, schema, validate = strategy.choose_strategy(self._describe, candidates, self._log.lives)
            image = self._frames[0] if self._frames else None
            ticket = self._advisor.request(SRC, system, text, schema, belief.version, image=image, validate=validate)
        self._gate.asked()
        self._pending = {'ticket': ticket, 'candidates': candidates, 'objective': self._objective, 'asked_ns': now_ns}

    def _answer(self, ticket: Optional[int]):
        """이번 요청의 결과. 앞 요청의 늦은 결과는 버린다."""
        if self._advisor is None:
            return None
        while (result := self._advisor.poll()) is not None:
            if result.ticket == ticket:
                return result
        return None

    def _choose(self, now_ns: int, services: dict) -> None:
        pending, self._pending = self._pending, None
        result = self._answer(pending['ticket'])
        candidates = pending['candidates']
        if result is not None and result.ok:
            name, by, why = result.data['strategy'], 'model', 'ok'
        else:
            name, by = strategy.fallback(candidates), 'fallback'
            if self._advisor is None:
                why = 'no_model'
            elif result is None:
                why = 'not_ready'
            else:
                why = 'deadline' if result.error == 'deadline' else 'rejected'
        ms = result.ms if result is not None else (now_ns - pending['asked_ns']) / 1e6
        self._gate.apply(name)
        services['card'] = self._cards[name]
        self._choices += 1
        self._by_model += by == 'model'
        self._emit(SRC, 'strategy_choice', {'objective': pending['objective'], 'candidates': list(candidates),
                                            'chosen': name, 'by': by, 'why': why, 'ms': round(ms, 1)})

    def stats(self) -> dict:
        return {'current': self._gate.current, 'choices': self._choices, 'by_model': self._by_model,
                'options': list(self._cards)}              # 덮은 카드가 검증을 통과한 옵션만

    def stop(self) -> None:
        if self._advisor is not None:
            self._advisor.stop()


def build_strategy(card, subscribe: Callable[..., Any], model_client: Any, emit: Emit) -> Optional[StrategyRunner]:
    """카드에 쓸 수 있는 전략 절이 없으면 None. subscribe는 TimelineBus.subscribe. model_client가 None이면 규칙 대안만 쓴다.
    조언자는 SlmBridge와 결과를 나눠 갖지 않게 따로 만든다.
    그 조언자의 slm_* 사건은 내지 않는다: 요청 번호가 SlmBridge 조언자와 겹쳐 사건 탐지(id로 짝)가 어긋난다. 결과는 strategy_choice에 남는다."""
    clause = strategy_clause(card)
    if clause is None or not _option_cards(card, clause):
        return None
    events = subscribe(SRC, maxsize=FEED_SIZE, kinds=strategy.LIFE_KINDS)
    advisor = None
    if model_client is not None:
        advisor = Advisor(model_client, deadline_ms=clause.get('deadline_ms', DEADLINE_MS))
    return StrategyRunner(card, clause, advisor, events, emit)
