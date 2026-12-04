"""미션 감시자. 퀘스트 추적 문구의 변화를 목표 사건으로, 전투 표시의 가장자리를 전투 사건으로 낸다.

카드에 mission.quest도 perception.combat도 없으면 update는 아무것도 하지 않는다. 틱 스레드에서만 부른다.
입력 형식이 이상하면(snap·글자 기록·신호 값) 그 부분을 무시하고 예외를 던지지 않는다.

퀘스트: snap['text'][roi] = {'text', 'raw', 't_ns'}(느린 지각이 쓴다). t_ns가 바뀐 기록만 '새 읽기'로 센다.
- 정규화: 소문자, 글자·숫자·공백만 남기고 공백은 하나로(str.isalnum이라 한글도 남는다). 정규화한 글자 수 < min_chars면
  무시한다(ignored_reads). 후보와 확정 상태는 건드리지 않는다.
- 편집거리 비율 = 레벤슈타인 거리 / 두 글자 중 긴 쪽 길이 (0이면 같음, 1이면 완전히 다름).
- 직전 후보와 비율 <= STABLE_JITTER(와 min_change 중 작은 값)면 연속 수 +1, 아니면 1로 새 후보. 연속 수가 stable_reads에
  닿고, 확정 글자가 없거나 확정 글자와의 비율 > min_change면 목표가 바뀐 것이다(한 번 튄 오독은 연속 수가 닿기 전에 끊긴다).
  연속 판정을 min_change보다 좁히는 이유: 밝은 배경에서 깨진 읽기들('meet wit i', 'meet wi a')은 서로 0.2쯤 달라
  0.25 문턱이면 같은 새 문구로 이어져 목표가 바뀐 것으로 잡혔다(main-live 11차 20261205-040056 382.8초).
- 바뀌면 이전 목표가 있을 때 objective_done(id, ok=True, ms) -> objective_start(id='quest:<n>', type='quest', text)
  -> progress(signal='objective', value=n) 순으로 src 'mission' 사건을 내고 bb.objective를 쓴다.
  사건 data 키는 agent.contracts.EVENT_DATA를 따른다(progress는 signal, value라 id는 value 자리의 n으로 대신한다).

전투: 카드에 perception.combat가 있으면 obs.signals['combat']의 상승에서 combat_start(frac=combat_frac), 하강에서
combat_end(ms=지속 ms)를 낸다.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional

from agent.contracts import Emit

SRC = 'mission'

_DEFAULT_STABLE_READS = 2
_DEFAULT_MIN_CHANGE = 0.25
_DEFAULT_MIN_CHARS = 6
STABLE_JITTER = 0.1
"""연달은 두 읽기를 같은 글자로 보는 편집거리 비율 상한. 같은 문구를 다시 읽은 OCR 흔들림은 이 안이다."""


def _normalize(text: Any) -> str:
    """소문자, 글자·숫자·공백만, 연속 공백은 하나로."""
    s = ''.join(c if c.isalnum() else ' ' for c in str(text).lower())
    return ' '.join(s.split())


def edit_ratio(a: str, b: str) -> float:
    """레벤슈타인 편집거리 / 긴 쪽 길이. 둘 다 비면 0.0."""
    n = max(len(a), len(b))
    if n == 0:
        return 0.0
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1] / n


def _num(value: Any, default: float, low: float) -> float:
    ok = isinstance(value, (int, float)) and not isinstance(value, bool) and value >= low
    return float(value) if ok else default


class MissionMonitor:
    """퀘스트 문구 변화와 전투 가장자리를 사건으로 낸다."""

    def __init__(self, card, emit: Emit) -> None:
        self._emit = emit
        mission = self._section(card, 'mission')
        quest = mission.get('quest') if isinstance(mission, Mapping) else None
        self._quest: Optional[dict] = None
        if isinstance(quest, Mapping) and quest.get('roi'):
            self._quest = {
                'roi': quest['roi'],
                'stable': max(1, int(_num(quest.get('stable_reads'), _DEFAULT_STABLE_READS, 1))),
                'change': _num(quest.get('min_change'), _DEFAULT_MIN_CHANGE, 0.0),
                'min_chars': int(_num(quest.get('min_chars'), _DEFAULT_MIN_CHARS, 0)),
            }
        self._combat = self._section(card, 'combat_hud') is not None
        self._last_t: Optional[int] = None          # 마지막으로 센 글자 기록의 t_ns
        self._cand = ''                             # 후보 글자(정규화)
        self._run = 0
        self._confirmed: Optional[str] = None       # 확정 글자(정규화)
        self._n = 0                                 # 확정한 목표 수(id 번호)
        self._cur: Optional[dict] = None            # 현재 목표 {'id', 't_ns'}
        self._last_text = ''
        self._quest_reads = 0
        self._ignored = 0
        self._in_combat = False
        self._combat_t_ns = 0
        self._combat_episodes = 0
        self._combat_ms = 0.0

    @staticmethod
    def _section(card, name: str):
        fn = getattr(card, name, None)
        try:
            return fn() if callable(fn) else None
        except Exception:
            return None

    @property
    def enabled(self) -> bool:
        return self._quest is not None or self._combat

    def update(self, snap: Mapping[str, Any], now_ns: int, bb) -> None:
        if not self.enabled or not isinstance(snap, Mapping):
            return
        if self._quest is not None:
            self._update_quest(snap, now_ns, bb)
        if self._combat:
            self._update_combat(snap, now_ns)

    # ------------------------------------------------------------ 퀘스트

    def _update_quest(self, snap: Mapping[str, Any], now_ns: int, bb) -> None:
        q = self._quest
        texts = snap.get('text')
        entry = texts.get(q['roi']) if isinstance(texts, Mapping) else None
        if not isinstance(entry, Mapping):
            return
        t_ns = entry.get('t_ns')
        if not isinstance(t_ns, int) or isinstance(t_ns, bool) or t_ns == self._last_t:
            return
        raw = entry.get('raw')
        raw = entry.get('text') if not isinstance(raw, str) else raw
        if not isinstance(raw, str):
            return
        self._last_t = t_ns
        self._quest_reads += 1
        norm = _normalize(raw)
        if len(norm) < q['min_chars'] or not norm:
            self._ignored += 1
            return
        if self._run > 0 and edit_ratio(norm, self._cand) <= min(q['change'], STABLE_JITTER):
            self._run += 1
        else:
            self._run = 1
        self._cand = norm
        if self._run < q['stable']:
            return
        if self._confirmed is not None and edit_ratio(norm, self._confirmed) <= q['change']:
            return
        self._confirm(norm, ' '.join(raw.split()), now_ns, bb)

    def _confirm(self, norm: str, text: str, now_ns: int, bb) -> None:
        if self._cur is not None:
            self._emit(SRC, 'objective_done', {'id': self._cur['id'], 'ok': True,
                                               'ms': (now_ns - self._cur['t_ns']) / 1e6})
        self._n += 1
        oid = f'quest:{self._n}'
        self._confirmed = norm
        self._cur = {'id': oid, 't_ns': now_ns}
        self._last_text = text
        self._emit(SRC, 'objective_start', {'id': oid, 'type': 'quest', 'text': text})
        self._emit(SRC, 'progress', {'signal': 'objective', 'value': self._n})
        bb.set('objective', {'id': oid, 'type': 'quest', 'text': text, 't_ns': now_ns})

    # ------------------------------------------------------------ 전투

    def _update_combat(self, snap: Mapping[str, Any], now_ns: int) -> None:
        obs = snap.get('obs')
        signals = getattr(obs, 'signals', None)
        if not isinstance(signals, Mapping) or not isinstance(signals.get('combat'), bool):
            return
        on = signals['combat']
        if on and not self._in_combat:
            self._in_combat = True
            self._combat_t_ns = now_ns
            self._combat_episodes += 1
            self._emit(SRC, 'combat_start', {'frac': _num(signals.get('combat_frac'), 0.0, 0.0)})
        elif not on and self._in_combat:
            self._in_combat = False
            ms = (now_ns - self._combat_t_ns) / 1e6
            self._combat_ms += ms
            self._emit(SRC, 'combat_end', {'ms': ms})

    def stats(self) -> dict:
        return {'objectives': self._n, 'last_objective': self._last_text,
                'combat_episodes': self._combat_episodes, 'combat_ms': self._combat_ms,
                'quest_reads': self._quest_reads, 'ignored_reads': self._ignored}
