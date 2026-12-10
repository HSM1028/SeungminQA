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
  bb['mission_prompt'].text   마지막으로 누른 안내('(cue)' 또는 정규화 글자, mission_leaves가 쓴다). 누름으로 시작한 유지가 대화 없이
                              끝나면 그 안내를 막는다.
  bb['objective']             MissionMonitor가 쓴다. id가 유지 시작 때와 다르면 목표가 바뀐 것이다.
쓰는 것:
  bb['talk_hold'] {'active': bool, 'since_ns': int|None, 'cause': 'press'|'dialog'|None, 'idle_ms': float,
                   'block': {'text': 막은 안내, 'until_ns': int}|None}  block은 mission_leaves의 누름 조건이 읽는다

규칙:
- 시작: 유지 중이 아니고 전투 신호가 꺼져 있을 때 새로 누름이 있거나 dialog 부류면 시작한다(talk_hold_start{cause, objective}).
  talk_cue·talk_sub만으로는 시작하지 않는다: 'Skip Ahead'는 따라 걷는 대화('Follow Placide.' 동안 걸으며 말한다, 사람 녹화
  20261204-000857 435~571초)에도 떠서 그때 서면 NPC를 놓친다.
- 대화 확인: 누름으로 시작한 유지는 dialog·cutscene 부류, talk_cue, talk_sub 중 하나가 보여야 대화로 확인된다(dialog로 시작하면
  처음부터 확인). 확인 전 gameplay 시간이 confirm_ms를 넘으면 푼다(no_talk) 그리고 시작한 누름의 안내(bb.mission_prompt.text)를
  막는다(prompt_blocked{text, tries: 그 유지 동안 누른 수, block_ms}). 막는 시간은 같은 안내가 같은 목표에서 n번째로 대화 없이
  끝나면 block_ms[n-1](끝 값에서 멈춤, 기본 60·120·300초)이다: 30분 실행에서 같은 bark를 60초마다 다시 누르지 않게. 대화가
  확인되거나 목표(bb.objective.id)가 바뀌면 센 수를 지운다. 막힌 동안 이 유지는 꺼져 있으니 마커·경로 가지가 돈다.
  반복 차단(press_prompt_cue의 tries)이 안 걸린 까닭: bark가 뜨는 동안 안내 상자가 사라져 retry_ms(1.5초) 뒤 확인에서 SUCCESS가
  되고, 안내가 다시 뜨면 새 잎이 tries 1부터 시작한다. 그래서 잎 밖(이 감시자)에서 '대화가 됐는가'로 막는다. 29차 20261205-095131: 서 있는 NPC의 '[F] Talk'은
  위 가운데 한 줄 대사(bark)만 내고 자막·Skip Ahead·선택지가 없어 '(cue)'를 5.4초마다 49번 눌렀고, 누를 때마다 유지가 이어져
  4분을 그 자리에 섰다. 값 근거: 실제 대화는 27차 123.9초 '(cue)' 뒤 0.4초에 talk_sub(지금 검출기로 다시 잼), 26차 65.3초 F 뒤에는
  자막 없이 8.0초 만에 선택지(dialog)가 떴다. 29차 300초 동안 talk_sub·talk_cue·dialog는 한 번도 없었다.
- 유지 중 dialog 부류·talk_cue·talk_sub가 보이거나, 확인된 뒤 새로 누르면 idle 시계를 0으로 되돌린다(26차 247~249초 다시 시작한
  대사는 'Skip Ahead' 없이 자막만 떴다). 확인 전 누름은 시계를 되돌리지 않는다(bark를 누를 때마다 유지가 이어지지 않게).
  그 밖의 gameplay 틱마다 지난 틱부터의 시간을 더한다(dialog가 아닌 다른 부류: cutscene·loading 등은 시계를 멈춘다).
- 풀림(talk_hold_end{reason, ms}): bb.objective.id가 바뀜(objective), 전투 신호(combat), 시작부터 max_ms 이상(max, 대화 표시를
  잘못 읽어 영영 서 있지 않게 하는 상한), 대화 확인 없이 confirm_ms(no_talk), idle 시계가 idle_ms 이상(idle). 푼 틱에는 다시
  시작하지 않는다.
카드 mission.talk_hold {idle_ms 기본 20000, max_ms 기본 180000, confirm_ms 기본 10000, block_ms 기본 [60000, 120000, 300000]}.
근거는 카드 note.

시험: python -m unittest agent.tests.test_mission_talk
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Any, Mapping, Optional

from agent.contracts import Emit

SRC = 'mission'
AWAY_ROUTE_MIN_DEG = 95.0       # v6.8 (subgoal): active minimap route pointing behind the player indicates optional NPC chatter
AWAY_ROUTE_DIALOG_TURNS = 2     # rising dialog edges on the same objective with an away route before disengaging
AWAY_ROUTE_WINDOW_MS = 60_000.0
AWAY_ROUTE_DISENGAGE_MS = 15_000.0


def _away_route_dialog(signals: Mapping[str, Any]) -> bool:
    if signals.get('route_visible') is not True:
        return False
    brg = signals.get('route_bearing')
    if not isinstance(brg, (int, float)) or isinstance(brg, bool) or not math.isfinite(brg):
        return False
    wrapped = ((float(brg) + 180.0) % 360.0) - 180.0
    return abs(wrapped) >= AWAY_ROUTE_MIN_DEG


def talk_hold_enabled(card) -> bool:
    """카드에 mission.talk_hold가 있다."""
    mission = card.mission() if hasattr(card, 'mission') else None
    return isinstance(mission, dict) and mission.get('talk_hold') is not None


def _int_ns(value: Any) -> Optional[int]:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


class TalkHold:
    def __init__(self, card, emit: Emit, *, subgoal: bool = False) -> None:
        self._p = dict(card.mission()['talk_hold'])
        self._emit = emit
        self._subgoal = bool(subgoal)
        self._active = False
        self._since_ns = 0
        self._cause: Optional[str] = None
        self._objective: Any = None
        self._idle_ms = 0.0
        self._tick_ns: Optional[int] = None
        self._pressed_seen: Optional[int] = None
        self._confirmed = False
        self._unconfirmed_ms = 0.0
        self._presses = 0
        self._press_text: Optional[str] = None
        self._block: Optional[dict] = None
        self._fails: Counter = Counter()            # 같은 목표에서 안내별 대화 없이 끝난 수
        self._fail_objective: Any = None
        self._starts = 0
        self._ends: Counter = Counter()
        self._prev_dialog = False
        self._away_turns = 0
        self._away_last_ns: Optional[int] = None
        self._disengage_until_ns: Optional[int] = None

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
        if oid != self._fail_objective:
            self._fails.clear()
            self._fail_objective = oid
            self._away_turns = 0
            self._away_last_ns = None
            self._disengage_until_ns = None
        dialog = cls == 'dialog'
        dialog_rise = dialog and not self._prev_dialog
        self._prev_dialog = dialog
        if self._disengage_until_ns is not None and now_ns >= self._disengage_until_ns:
            self._disengage_until_ns = None
        if self._subgoal and dialog_rise:
            if not combat and _away_route_dialog(signals):
                if (self._away_last_ns is not None
                        and 0.0 <= (now_ns - self._away_last_ns) / 1e6 <= AWAY_ROUTE_WINDOW_MS):
                    self._away_turns += 1
                else:
                    self._away_turns = 1
                self._away_last_ns = now_ns
                if self._away_turns >= AWAY_ROUTE_DIALOG_TURNS:
                    self._disengage_until_ns = now_ns + int(AWAY_ROUTE_DISENGAGE_MS * 1e6)
                    self._away_turns = 0
            else:
                self._away_turns = 0
                self._away_last_ns = None
        disengaging = self._subgoal and self._disengage_until_ns is not None and now_ns < self._disengage_until_ns
        talk = dialog or signals.get('talk_cue') is True or signals.get('talk_sub') is True
        confirm = talk or cls == 'cutscene'          # 컷신은 대화 확인만 한다(idle 시계는 멈출 뿐 되돌리지 않는다)
        ended = False
        if self._active:
            reason = None
            if oid != self._objective:
                reason = 'objective'
            elif combat:
                reason = 'combat'
            elif disengaging:
                reason = 'away_route'
            elif (now_ns - self._since_ns) / 1e6 >= self._p['max_ms']:
                reason = 'max'
            else:
                if confirm:
                    self._confirmed = True
                    self._fails.clear()
                if new_press:
                    self._presses += 1
                gameplay_ms = (now_ns - self._tick_ns) / 1e6 if cls == 'gameplay' and self._tick_ns is not None else 0.0
                if not self._confirmed:
                    self._unconfirmed_ms += gameplay_ms
                if talk or (new_press and self._confirmed):
                    self._idle_ms = 0.0
                else:
                    self._idle_ms += gameplay_ms
                if not self._confirmed and self._unconfirmed_ms >= self._p['confirm_ms']:
                    reason = 'no_talk'
                elif self._idle_ms >= self._p['idle_ms']:
                    reason = 'idle'
            self._tick_ns = now_ns
            if reason is not None:
                self._end(reason, now_ns)
                ended = True
                if reason == 'max' and self._subgoal:
                    self._disengage_until_ns = now_ns + int(AWAY_ROUTE_DISENGAGE_MS * 1e6)
                    disengaging = True
                if reason == 'no_talk' and self._press_text:
                    self._fails[self._press_text] += 1
                    steps = self._p['block_ms']
                    block_ms = steps[min(self._fails[self._press_text], len(steps)) - 1]
                    self._block = {'text': self._press_text, 'until_ns': now_ns + int(block_ms * 1e6)}
                    self._emit(SRC, 'prompt_blocked', {'text': self._press_text, 'tries': self._presses,
                                                       'block_ms': block_ms})
        if not self._active and not ended and not combat and not disengaging and (new_press or dialog):
            self._active = True
            self._since_ns = now_ns
            self._cause = 'press' if new_press else 'dialog'
            self._objective = oid
            self._idle_ms = 0.0
            self._tick_ns = now_ns
            self._confirmed = not new_press or confirm
            if self._confirmed:
                self._fails.clear()
            self._unconfirmed_ms = 0.0
            self._presses = 1 if new_press else 0
            state = bb.get('mission_prompt')
            text = state.get('text') if isinstance(state, dict) else None
            self._press_text = text if new_press and isinstance(text, str) and text else None
            self._starts += 1
            self._emit(SRC, 'talk_hold_start', {'cause': self._cause, 'objective': oid})
        if self._block is not None and now_ns >= self._block['until_ns']:
            self._block = None
        payload = {'active': self._active, 'since_ns': self._since_ns if self._active else None,
                   'cause': self._cause if self._active else None, 'idle_ms': round(self._idle_ms),
                   'block': dict(self._block) if self._block is not None else None}
        if disengaging:
            payload['disengage'] = True
        bb.set('talk_hold', payload)

    def _end(self, reason: str, now_ns: int) -> None:
        self._active = False
        self._ends[reason] += 1
        self._emit(SRC, 'talk_hold_end', {'reason': reason, 'ms': round((now_ns - self._since_ns) / 1e6)})

    def stats(self) -> dict:
        return {'starts': self._starts, 'ends': dict(self._ends), 'active': self._active}
