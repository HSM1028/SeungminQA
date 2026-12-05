"""피해 반사(damage reflex): 전투가 아닌 게임 중에 피해를 입으면 잠깐 bb.damage_reflex.active를 켜는 틱 감시자.

  DamageReflex

왜 있나: 사이버펑크 NPC 옆에 불타는 밴이 있고, 에이전트가 25차 끝과 26차 20261205-085507 282~289초에 그 안으로 걸어 들어가
불이 붙었으며 실행 사이 방치 중 죽었다(26차가 FLATLINED로 시작). 화상 아이콘은 24차 20261205-080558 577~676초(약 100초),
25차 20261205-082910에 630장 넘게 떴다. 그래서 피해를 입으면 task_mission의 반사 가지가 뒤로 물러나고(back), 돌아서서
(turn_away 150~180도) 온 쪽으로 몇 초 걷는다(forward).

전투와의 경계: 전투 신호(obs.signals.combat)가 켜져 있으면 반사를 시작하지 않고, 하던 반사도 푼다. 전투 중 피해는
기존 전투 가지(mission_combat)가 맡는다. 반사 가지는 전투 가지 뒤에 있지만 둘의 조건이 겹치지 않는다.

읽는 것(틱 스레드):
  snap['belief'].state_class  gameplay일 때만 시작하고, 다른 부류가 되면 푼다.
  snap['obs'].signals         combat, burn_cue(화상 아이콘: 카드 perception.burn_cue), hp_bar(체력 막대: 카드 perception.hp_bar)
쓰는 것:
  bb['damage_reflex'] {'active': bool, 'cause': 'burn'|'hp_bar'|None, 'since_ns': int|None}

규칙:
- 피해 근거: burn_cue가 참이거나(타는 중), hp_bar가 거짓에서 참으로 바뀌었다(가득 찬 체력에서 피해를 입어 막대가 떴다).
  막대는 체력이 차오르는 동안 계속 떠 있어서(26차 298초에도 190) 떠 있는 것만으로는 근거가 아니다.
- 시작: 반사 중이 아니고 gameplay이고 전투 신호가 꺼져 있고 쉼(quiet_until) 뒤에 근거가 있으면 window_ms 동안 켠다
  (damage_reflex_start{cause}). window_ms = back_ms + TURN_MS + forward_ms. 반사 중의 근거는 창을 늘리지 않는다.
- 풀림(damage_reflex_end{reason, ms}): 창이 끝남(done), 전투 신호(combat), gameplay가 아님(left). 끝나면 refractory_ms 동안
  다시 시작하지 않는다: 불을 벗어난 뒤에도 화상 아이콘이 몇 초 남는데, 그때 다시 뒤로 물러나면(back) 돌아선 뒤라 불 쪽이다.
카드 mission.damage {back_ms 기본 1500, forward_ms 기본 2500, refractory_ms 기본 6000}.

시험: python -m unittest agent.tests.test_mission_damage
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Mapping, Optional

from agent.contracts import Emit

SRC = 'mission'
TURN_MS = 1000
"""turn_away(150~180도)에 주는 시간. 시점 회전은 한두 틱이면 끝나고 남는 시간은 wait가 채운다."""


def damage_reflex_enabled(card) -> bool:
    """카드에 mission.damage가 있다."""
    mission = card.mission() if hasattr(card, 'mission') else None
    return isinstance(mission, dict) and mission.get('damage') is not None


def window_ms(spec: Mapping) -> float:
    """반사 한 번의 길이: 뒤로 물러나기 + 돌아서기 + 걷기."""
    return spec['back_ms'] + TURN_MS + spec['forward_ms']


class DamageReflex:
    def __init__(self, card, emit: Emit) -> None:
        self._p = dict(card.mission()['damage'])
        self._window_ns = int(window_ms(self._p) * 1e6)
        self._emit = emit
        self._active = False
        self._since_ns = 0
        self._cause: Optional[str] = None
        self._quiet_until = 0
        self._prev_bar: Optional[bool] = None
        self._starts: Counter = Counter()
        self._ends: Counter = Counter()

    def update(self, snap: Mapping[str, Any], now_ns: int, bb) -> None:
        cls = getattr(snap.get('belief'), 'state_class', None)
        signals = getattr(snap.get('obs'), 'signals', None) or {}
        combat = bool(signals.get('combat'))
        bar = signals.get('hp_bar')
        appeared = bar is True and self._prev_bar is False
        if isinstance(bar, bool):
            self._prev_bar = bar
        ended = False
        if self._active:
            reason = 'combat' if combat else 'left' if cls != 'gameplay' else \
                'done' if now_ns - self._since_ns >= self._window_ns else None
            if reason is not None:
                self._active = False
                self._quiet_until = now_ns + int(self._p['refractory_ms'] * 1e6)
                self._ends[reason] += 1
                self._emit(SRC, 'damage_reflex_end', {'reason': reason, 'ms': round((now_ns - self._since_ns) / 1e6)})
                ended = True
        cause = 'burn' if signals.get('burn_cue') is True else 'hp_bar' if appeared else None
        if (not self._active and not ended and cause is not None and cls == 'gameplay' and not combat
                and now_ns >= self._quiet_until):
            self._active = True
            self._since_ns = now_ns
            self._cause = cause
            self._starts[cause] += 1
            self._emit(SRC, 'damage_reflex_start', {'cause': cause})
        bb.set('damage_reflex', {'active': self._active, 'cause': self._cause if self._active else None,
                                 'since_ns': self._since_ns if self._active else None})

    def stats(self) -> dict:
        return {'starts': dict(self._starts), 'ends': dict(self._ends), 'active': self._active}
