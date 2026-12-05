"""대화 유지(talk hold): 대화를 시작한 뒤 끝날 때까지 bb.talk_hold.active를 켜 두는 틱 감시자.

  TalkHold

왜 있나: 사이버펑크 대화는 선택한 뒤에도 NPC가 말을 이어 가고(아래 가운데 자막, 오른쪽 아래 'Skip Ahead [Y]') 다음 선택지가
또 나온다. 그사이 에이전트가 탐색·마커 가지로 돌아가 걸어 나가면 대화가 끊긴다(26차 20261205-085507: 65.3초 안내 F,
73.2초 선택지 F 뒤 73.6초부터 걸어 나가 94.3초에 30 M쯤 멀어지자 자막이 끊기고 96초 NPC 머리 위에 '...discussion later.',
목표 'Talk to Placide's people.'은 끝까지 그대로). 그래서 대화를 시작하면 task_mission의 유지 가지가 제자리에 세운다.

읽는 것(틱 스레드):
  snap['belief'].state_class  'dialog'(선택지 화면)이면 대화 중이다.
  snap['obs'].signals         combat(참이면 유지를 푼다), talk_cue(참이면 대사가 이어지는 중: 카드 perception.talk_cue 'Skip Ahead'),
                              talk_sub(참이면 대사 자막이 떠 있다: 카드 perception.talk_sub)
  bb['talk_pressed_ns']       안내·선택 키를 보낸 시각(mission_leaves._tap이 쓴다). 값이 바뀌면 새로 누른 것이다.
  bb['objective']             MissionMonitor가 쓴다. id가 유지 시작 때와 다르면 목표가 바뀐 것이다.
쓰는 것:
  bb['talk_hold'] {'active': bool, 'since_ns': int|None, 'cause': 'press'|'dialog'|None, 'idle_ms': float}

규칙:
- 시작: 유지 중이 아니고 전투 신호가 꺼져 있을 때 새로 누름이 있거나 dialog 부류면 시작한다(talk_hold_start{cause, objective}).
  talk_cue·talk_sub만으로는 시작하지 않는다: 'Skip Ahead'는 따라 걷는 대화('Follow Placide.' 동안 걸으며 말한다, 사람 녹화
  20261204-000857 435~571초)에도 떠서 그때 서면 NPC를 놓친다.
- 유지 중 새로 누름·dialog 부류·talk_cue·talk_sub가 보이면 idle 시계를 0으로 되돌린다(26차 247~249초 다시 시작한 대사는
  'Skip Ahead' 없이 자막만 떴다). 그 밖의 gameplay 틱마다 지난 틱부터의 시간을
  더한다(dialog가 아닌 다른 부류: cutscene·loading 등은 시계를 멈춘다).
- 풀림(talk_hold_end{reason, ms}): bb.objective.id가 바뀜(objective), 전투 신호(combat), idle 시계가 idle_ms 이상(idle),
  시작부터 max_ms 이상(max, 대화 표시를 잘못 읽어 영영 서 있지 않게 하는 상한). 푼 틱에는 다시 시작하지 않는다.
카드 mission.talk_hold {idle_ms 기본 20000, max_ms 기본 180000}. 근거는 카드 note.

시험: python -m unittest agent.tests.test_mission_talk
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Mapping, Optional

from agent.contracts import Emit

SRC = 'mission'


def talk_hold_enabled(card) -> bool:
    """카드에 mission.talk_hold가 있다."""
    mission = card.mission() if hasattr(card, 'mission') else None
    return isinstance(mission, dict) and mission.get('talk_hold') is not None


def _int_ns(value: Any) -> Optional[int]:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


class TalkHold:
    def __init__(self, card, emit: Emit) -> None:
        self._p = dict(card.mission()['talk_hold'])
        self._emit = emit
        self._active = False
        self._since_ns = 0
        self._cause: Optional[str] = None
        self._objective: Any = None
        self._idle_ms = 0.0
        self._tick_ns: Optional[int] = None
        self._pressed_seen: Optional[int] = None
        self._starts = 0
        self._ends: Counter = Counter()

    def update(self, snap: Mapping[str, Any], now_ns: int, bb) -> None:
        belief = snap.get('belief')
        cls = getattr(belief, 'state_class', None)
        signals = getattr(snap.get('obs'), 'signals', None) or {}
        combat = bool(signals.get('combat'))
        pressed = _int_ns(bb.get('talk_pressed_ns'))
        new_press = pressed is not None and pressed != self._pressed_seen
        if new_press:
            self._pressed_seen = pressed
        objective = bb.get('objective')
        oid = objective.get('id') if isinstance(objective, dict) else None
        dialog = cls == 'dialog'
        ended = False
        if self._active:
            reason = None
            if oid != self._objective:
                reason = 'objective'
            elif combat:
                reason = 'combat'
            elif (now_ns - self._since_ns) / 1e6 >= self._p['max_ms']:
                reason = 'max'
            else:
                if new_press or dialog or signals.get('talk_cue') is True or signals.get('talk_sub') is True:
                    self._idle_ms = 0.0
                elif cls == 'gameplay' and self._tick_ns is not None:
                    self._idle_ms += (now_ns - self._tick_ns) / 1e6
                if self._idle_ms >= self._p['idle_ms']:
                    reason = 'idle'
            self._tick_ns = now_ns
            if reason is not None:
                self._end(reason, now_ns)
                ended = True
        if not self._active and not ended and not combat and (new_press or dialog):
            self._active = True
            self._since_ns = now_ns
            self._cause = 'press' if new_press else 'dialog'
            self._objective = oid
            self._idle_ms = 0.0
            self._tick_ns = now_ns
            self._starts += 1
            self._emit(SRC, 'talk_hold_start', {'cause': self._cause, 'objective': oid})
        bb.set('talk_hold', {'active': self._active, 'since_ns': self._since_ns if self._active else None,
                             'cause': self._cause if self._active else None, 'idle_ms': round(self._idle_ms)})

    def _end(self, reason: str, now_ns: int) -> None:
        self._active = False
        self._ends[reason] += 1
        self._emit(SRC, 'talk_hold_end', {'reason': reason, 'ms': round((now_ns - self._since_ns) / 1e6)})

    def stats(self) -> dict:
        return {'starts': self._starts, 'ends': dict(self._ends), 'active': self._active}
