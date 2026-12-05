"""입력 거절 되먹임(12-06 U8c). 입력 프로세스의 거절을 블랙보드로 넘겨 전투 세로 회전 셈·웅크리기 믿음을 고친다.

  함수  input_feed(emit): agent.py가 부른다. emit이 버스의 emit이면 입력 사건 구독의 drain, 아니면 None(되먹임 없음, 이전 동작).
  클래스 InputLedger: MissionMonitor.update가 웅크리기 감시보다 먼저 update(bb, now_ns)를 부른다.

왜 있나: 63차 20261206-003127에서 입력 프로세스가 전투 세로 조준을 not_foreground로 거절했는데 교전 끝의 되돌리기는 받아들여져 시점이
약 48도 위에 남았고, c 탭 약 30번 가운데 10번쯤이 거절돼 자세 믿음이 어긋났다.

짝짓기: actuator.send의 True는 큐에 넣었다는 뜻이고 거절은 나중에 input_rejected{reason, kind, key}로 온다(dx·dy·tag·번호 없음).
입력 프로세스는 받은 차례대로 처리해 이동 의도마다 input_sent(key None) 하나나 input_rejected(kind move) 하나를, 새로 누른 키에는
input_sent(down True)를 낸다. 그래서 보낸 의도(TrackingActuator의 bt intent)를 보낸 차례로 줄 세우고
- 이동 input_sent는 dx·dy·tag가 같은 첫 의도를 받아들인 것으로 지운다(그보다 앞의 이동은 이미 답이 왔어야 하므로 함께 버린다).
- 이동 거절은 가장 앞의 답 없는 이동이다. 전투가 보낸 세로 이동(bb.combat_pitch_sent에 적힌 dy, tag look)이면 mission_combat.refund_pitch(-dy).
- c 탭 거절은 가장 앞의 답 없는 c 탭이다. tag를 bb.input_rejected_c에 적는다(mission_crouch.watch_crouch가 믿음을 되돌리고 비운다).
한 번에 꺼낸 사건은 intent를 모두 줄 세운 뒤 답을 맞춘다(빠른 거절이 intent보다 먼저 버스에 오를 수 있다. intent는 틱 스레드가 send 직후에
내므로 다음 틱의 꺼내기에는 늘 들어 있다). 답이 PENDING_MS 넘게 없으면(release_all이 큐에서 버린 의도) 잊고, 그 이동은 받아들인 것으로 남는다.
큐에서 바로 거절된 것(queue_full, bad_intent: send가 False)과 의도 없는 거절(kind None)은 세지 않는다.

쉼: 거절이 REST_WINDOW_MS 안에 REST_OVER번을 넘으면 bb.input_rest True: 웅크리기와 전투 세로 조준·되돌리기를 쉰다.

블랙보드: input_events(agent.py가 쓰고 여기서 비운다), input_rest, input_rejected_c, combat_pitch_sent(전투가 쓰고 여기서 줄인다).
"""
from __future__ import annotations

from collections import deque
from typing import Any, Callable, Mapping, Optional

from agent.runtime.mission_combat import refund_pitch

FEED_KINDS = frozenset({'intent', 'input_sent', 'input_rejected'})
FEED_SIZE = 2000
PENDING_MS = 2000
REST_WINDOW_MS = 1000
REST_OVER = 3
CROUCH_TAGS = ('combat_crouch', 'crouch')             # 우리 c 탭, 은신(mission_stealth) c 탭
CROUCH_KEY = 'c'


def input_feed(emit: Any) -> Optional[Callable[[], list]]:
    """emit이 TimelineBus.emit이면 입력 사건 구독을 만들어 그 drain을 준다. 구독할 곳이 없으면 None."""
    subscribe = getattr(getattr(emit, '__self__', None), 'subscribe', None)
    if not callable(subscribe):
        return None
    return subscribe('input-feedback', maxsize=FEED_SIZE, kinds=FEED_KINDS).drain


class InputLedger:
    """보낸 입력과 입력 프로세스의 답을 맞춘다(모듈 설명)."""

    def __init__(self) -> None:
        self._moves: deque = deque()                  # 답 없는 이동 의도(보낸 차례)
        self._taps: deque = deque()                   # 답 없는 c 탭
        self._rejects: deque = deque()                # 거절을 안 시각(ns)

    def update(self, bb, now_ns: int) -> None:
        """bb.input_events를 꺼내 맞추고 bb.input_rest를 쓴다. 되먹임이 없으면(키가 없으면) 아무것도 하지 않는다."""
        events = bb.get('input_events')
        if events is None:
            return
        bb.set('input_events', [])
        for ev in events:
            if ev['kind'] == 'intent':
                self._queued(bb, ev['data'], now_ns)
        for ev in events:
            if ev['kind'] == 'input_sent':
                self._sent(ev['data'])
            elif ev['kind'] == 'input_rejected':
                self._rejected(bb, ev['data'], now_ns)
        for queue in (self._moves, self._taps):
            while queue and now_ns - queue[0]['t_ns'] > PENDING_MS * 1_000_000:
                queue.popleft()
        while self._rejects and now_ns - self._rejects[0] > REST_WINDOW_MS * 1_000_000:
            self._rejects.popleft()
        bb.set('input_rest', len(self._rejects) > REST_OVER)

    def _queued(self, bb, data: Mapping[str, Any], now_ns: int) -> None:
        kind, tag = data.get('kind'), data.get('tag')
        if kind == 'move':
            dy, combat = data.get('dy'), False
            if dy and tag == 'look':
                sent = list(bb.get('combat_pitch_sent') or [])
                if dy in sent:
                    sent.remove(dy)
                    bb.set('combat_pitch_sent', sent)
                    combat = True
            self._moves.append({'dx': data.get('dx'), 'dy': dy, 'tag': tag, 'combat': combat, 't_ns': now_ns})
        elif kind == 'tap' and data.get('key') == CROUCH_KEY and tag in CROUCH_TAGS:
            self._taps.append({'tag': tag, 't_ns': now_ns})

    def _sent(self, data: Mapping[str, Any]) -> None:
        if data.get('key') is None and data.get('down') is None and 'x' not in data:
            wanted = (data.get('dx'), data.get('dy'), data.get('tag'))
            for i, move in enumerate(self._moves):
                if (move['dx'], move['dy'], move['tag']) == wanted:
                    for _ in range(i + 1):
                        self._moves.popleft()
                    return
        elif data.get('key') == CROUCH_KEY and data.get('down') is True:
            for i, tap in enumerate(self._taps):
                if tap['tag'] == data.get('tag'):
                    del self._taps[i]
                    return

    def _rejected(self, bb, data: Mapping[str, Any], now_ns: int) -> None:
        reason, kind = str(data.get('reason') or ''), data.get('kind')
        if kind is None or reason == 'queue_full' or reason.startswith('bad_intent'):
            return
        self._rejects.append(now_ns)
        if kind == 'move' and self._moves:
            move = self._moves.popleft()
            if move['combat']:
                refund_pitch(bb, -move['dy'])
        elif kind == 'tap' and data.get('key') == CROUCH_KEY and self._taps:
            tap = self._taps.popleft()
            bb.set('input_rejected_c', [*(bb.get('input_rejected_c') or []), tap['tag']])
