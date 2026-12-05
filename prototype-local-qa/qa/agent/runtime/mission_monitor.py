"""미션 감시자. 퀘스트 추적 문구의 변화를 목표 사건으로, 전투 표시의 가장자리를 전투 사건으로 낸다.

카드에 mission.quest도 perception.combat도 없으면 update는 아무것도 하지 않는다. 틱 스레드에서만 부른다.
입력 형식이 이상하면(snap·글자 기록·신호 값) 그 부분을 무시하고 예외를 던지지 않는다.

퀘스트: snap['text'][roi] = {'text', 'raw', 't_ns'}(느린 지각이 쓴다). t_ns가 바뀐 기록만 '새 읽기'로 센다.
- 믿음 부류(snap['belief'].state_class)가 gameplay가 아니거나, 읽은 프레임이 지금 gameplay 믿음이 시작되기 전
  것이면(belief.since_ns > 읽기 t_ns) 그 읽기는 버리고(not_gameplay_reads) 연속 수를 끊는다. 메뉴·스플래시로 믿는
  동안의 글자 영역은 퀘스트 문구로 쓰지 않는다(main-live 16차 20261205-054241 258~487초에 분류기가 intro_splash로
  믿는 동안 'BL Withiblocide's pEOpIE ay' 같은 읽기가 목표 바뀜 여러 번으로 잡혔다). dialog·cutscene 동안의 바뀜은
  gameplay로 돌아온 뒤 잡힌다(늦어질 뿐 놓치지 않는다).
- 정규화: 소문자, 글자·숫자·공백만 남기고 공백은 하나로(str.isalnum이라 한글도 남는다). 정규화한 글자 수 < min_chars면
  무시한다(ignored_reads). 후보와 확정 상태는 건드리지 않는다.
- 편집거리 비율 = 레벤슈타인 거리 / 두 글자 중 긴 쪽 길이 (0이면 같음, 1이면 완전히 다름).
- 직전 후보와 비율 <= STABLE_JITTER(와 min_change 중 작은 값)면 연속 수 +1, 아니면 1로 새 후보. 연속 수가 stable_reads에
  닿고, 확정 글자가 없거나 확정 글자와 글자 묶음 어느 것과도 가깝지 않으면(_close: 공백을 센 비율과 공백을 뺀 비율 중 작은 쪽
  > min_change) 목표가 바뀐 것이다(한 번 튄 오독은 연속 수가 닿기 전에 끊긴다). 글자 묶음은 확정 뒤 연속 수가 닿았는데 같은
  목표로 본 글자 가운데 확정 글자와도 2 * min_change 안인 것(최근 FAMILY_KEEP개)이다. 확정 글자가 기준이라 묶음이 연쇄로
  멀리 번지지 않는다. 묶음을 두는 이유: 확정 글자 자체가 오독일 수 있다(39차 20261205-165235: 'griter the mall.'이 네 번 읽혀
  확정된 뒤 'enterthe mall.'은 확정 글자와 공백을 센 비율 0.27이라 7.5초에 목표가 바뀐 것으로 잡혔다. 공백을 빼면 0.23이다.
  'enterithe mall.'은 확정 글자와 0.27(공백을 빼면 0.31)이지만 먼저 묶음에 든 'enter the mall.'(0.20)과 0.07이다). 공백을 뺀 비율도 보는 이유:
  OCR이 'enterthe'·'enter the'처럼 띄어쓰기를 흔든다. 공백을 센 비율도 남기는 이유: 띄어쓰기는 맞고 글자만 틀린 오독은 공백을
  빼면 짧아져 비율이 커진다('mcet wlth plaeibe’s pcopie' 0.23 -> 0.27).
  연속 판정을 min_change보다 좁히는 이유: 밝은 배경에서 깨진 읽기들('meet wit i', 'meet wi a')은 서로 0.2쯤 달라
  0.25 문턱이면 같은 새 문구로 이어져 목표가 바뀐 것으로 잡혔다(main-live 11차 20261205-040056 382.8초).
- 잘린 문구: 연속 수가 닿은 글자가 확정 글자보다 짧고 확정 글자 안에 들어 있으면(부분 비율 <= STABLE_JITTER) 같은
  목표다(partial_reads). 퀘스트 칸의 앞이나 뒤가 빠진 읽기다(16차 528·675·700초 'placide’s people.'·'with placide’s
  people.'이, 12차 20261205-041231 474초 'meet with plac'이 'meet with placide’s people.'을 두 번씩 바꿨다).
  대가: 새 목표가 이전 목표의 부분 문자열이면('talk to jackie' <- 'talk to jackie optional') 바뀜을 놓친다.
  거꾸로 확정 글자가 새 글자 안에 들어 있고 확정 뒤 받아들인 읽기가 GROW_READS 안이면(확정 때
  잘려 읽혔다) 사건 없이 확정 글자만 긴 쪽으로 바꾼다(id·t_ns는 그대로). 이 검사는 같은 글자 판정(min_change)보다
  먼저 한다: 조금 잘린 확정('with placide’s people.')도 고쳐 두어야 반대쪽이 잘린 읽기('meet with plac')가 걸린다.
  GROW_READS가 지난 뒤면 바뀜으로 센다: 잘린 확정 뒤 그 글자를 품은 다음 목표('placide’s people.' -> 'follow
  placide’s people.', 'get in the car' -> 'get in the car with jackie')를 놓치지 않게.
- 부분 비율 = 짧은 글자와 긴 글자의 어느 연속 부분 사이 편집거리의 최솟값 / 짧은 글자 길이.
- 바뀌면 이전 목표가 있을 때 objective_done(id, ok=True, ms) -> objective_start(id='quest:<n>', type='quest', text)
  -> progress(signal='objective', value=n) 순으로 src 'mission' 사건을 내고 bb.objective를 쓴다.
  사건 data 키는 agent.contracts.EVENT_DATA를 따른다(progress는 signal, value라 id는 value 자리의 n으로 대신한다).

전투: 카드에 perception.combat가 있으면 obs.signals['combat']의 상승에서 combat_start(frac=combat_frac), 하강에서
combat_end(ms=지속 ms)를 낸다. 전투 중에는 bb.combat_since_ns에 시작 시각을, 끝나면 None을 쓴다(전투 한 번을 가르는 값:
mission_retreat가 전투마다 무기 꺼내기·물러나기 수를 센다). 전투 중 bb.combat_seen_ns에는 해골(enemy_seen)을 마지막으로 본
시각(전투 시작 때는 시작 시각)을 쓴다. 카드에 mission.retreat이 있고 해골을 못 본 채 hold_max_ms가 지나면 combat_hold_timeout(ms)을
한 번 낸다(해골을 다시 보면 다시 셀 수 있다). mission_retreat의 combat_on이 같은 값으로 전투 유지를 푼다.
전투 중 bb.combat_cover_ns에는 갈매기표 없는 마름모(enemy_cover, 엄폐물 뒤 적)를 마지막으로 본 시각을 쓴다(본 적 없으면 None,
전투가 끝나면 None). mission_retreat가 그 뒤 RETREAT_SEEN_MS 안에는 물러나지 않는다. 전투 유지 상한(hold_max_ms)에는 쓰지 않는다.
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
FAMILY_KEEP = 8
"""지금 목표의 글자 묶음에 남기는 글자 수(최근 것부터, 확정 글자는 따로 늘 본다). 새 목표가 확정되면 비운다."""
GROW_READS = 10
"""잘려 확정된 글자를 사건 없이 긴 글자로 바꿀 수 있는, 확정 뒤 받아들인 읽기 수(2 Hz에서 5초쯤). 시간이 아니라 읽기로 재야
gameplay가 아니어서 버린 동안 창이 닳지 않는다. 16차에서 잘린 읽기는 1~2초 안에 온전한 읽기로 돌아왔다."""


def _normalize(text: Any) -> str:
    """소문자, 글자·숫자·공백만, 연속 공백은 하나로."""
    s = ''.join(c if c.isalnum() else ' ' for c in str(text).lower())
    return ' '.join(s.split())


def _squash(norm: str) -> str:
    """정규화한 글자에서 공백을 뺀다(목표가 같은지 볼 때 띄어쓰기 흔들림을 무시한다)."""
    return norm.replace(' ', '')


def _close(a: str, b: str, limit: float) -> bool:
    """정규화한 두 글자가 limit 안인가: 공백을 센 편집거리 비율과 공백을 뺀 비율 중 작은 쪽으로 본다."""
    return min(edit_ratio(a, b), edit_ratio(_squash(a), _squash(b))) <= limit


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


def partial_ratio(short: str, long: str) -> float:
    """short와 long의 어느 연속 부분 사이 편집거리의 최솟값 / short 길이. short가 비면 0.0."""
    if not short:
        return 0.0
    prev = [0] * (len(long) + 1)                 # long의 어디서 시작해도 비용 0
    for i, cs in enumerate(short, 1):
        cur = [i]
        for j, cl in enumerate(long, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (cs != cl)))
        prev = cur
    return min(prev) / len(short)                # long의 어디서 끝나도 된다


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
        retreat = mission.get('retreat') if isinstance(mission, Mapping) else None
        self._hold_max_ms = _num(retreat.get('hold_max_ms'), 0.0, 0.0) if isinstance(retreat, Mapping) else 0.0
        self._seen_ns = 0
        self._hold_out = False
        self._last_t: Optional[int] = None          # 마지막으로 센 글자 기록의 t_ns
        self._cand = ''                             # 후보 글자(정규화)
        self._run = 0
        self._confirmed: Optional[str] = None       # 확정 글자(정규화)
        self._family: list[str] = []               # 확정 뒤 같은 목표로 본 글자들(정규화, 최근 FAMILY_KEEP개)
        self._n = 0                                 # 확정한 목표 수(id 번호)
        self._cur: Optional[dict] = None            # 현재 목표 {'id', 't_ns'}
        self._last_text = ''
        self._quest_reads = 0
        self._ignored = 0
        self._not_gameplay = 0
        self._partial = 0
        self._reads_since_confirm = 0              # 확정 뒤 받아들인(gameplay, min_chars 넘는) 읽기 수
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
            self._update_combat(snap, now_ns, bb)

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
        belief = snap.get('belief')
        since = getattr(belief, 'since_ns', None)
        if getattr(belief, 'state_class', None) != 'gameplay' or (isinstance(since, int) and since > t_ns):
            self._not_gameplay += 1
            self._run = 0
            return
        norm = _normalize(raw)
        if len(norm) < q['min_chars'] or not norm:
            self._ignored += 1
            return
        self._reads_since_confirm += 1
        if self._run > 0 and edit_ratio(norm, self._cand) <= min(q['change'], STABLE_JITTER):
            self._run += 1
        else:
            self._run = 1
        self._cand = norm
        if self._run < q['stable']:
            return
        text = ' '.join(raw.split())
        confirmed = self._confirmed
        if confirmed is not None:
            # 늘리기를 같은 글자 판정보다 먼저 본다: 조금 잘린 확정 글자(비율 <= min_change)도 온전한 글자로 고쳐야
            # 반대쪽이 잘린 다음 읽기가 부분 문자열로 걸린다
            if len(confirmed) < len(norm) and self._reads_since_confirm <= GROW_READS \
                    and partial_ratio(confirmed, norm) <= STABLE_JITTER:
                self._partial += 1
                self._confirmed, self._last_text = norm, text
                bb.set('objective', {'id': self._cur['id'], 'type': 'quest', 'text': text, 't_ns': self._cur['t_ns']})
                return
            if any(_close(norm, f, q['change']) for f in (confirmed, *self._family)):
                if _close(norm, confirmed, 2 * q['change']):
                    self._remember(norm)
                return
            if len(norm) < len(confirmed) and partial_ratio(norm, confirmed) <= STABLE_JITTER:
                self._partial += 1
                return
        self._confirm(norm, text, now_ns, bb)

    def _remember(self, norm: str) -> None:
        """같은 목표로 본 글자를 묶음에 더한다(이미 있으면 맨 뒤로 옮긴다)."""
        if norm in self._family:
            self._family.remove(norm)
        self._family.append(norm)
        del self._family[:-FAMILY_KEEP]

    def _confirm(self, norm: str, text: str, now_ns: int, bb) -> None:
        if self._cur is not None:
            self._emit(SRC, 'objective_done', {'id': self._cur['id'], 'ok': True,
                                               'ms': (now_ns - self._cur['t_ns']) / 1e6})
        self._n += 1
        oid = f'quest:{self._n}'
        self._reads_since_confirm = 0
        self._confirmed = norm
        self._family = []
        self._cur = {'id': oid, 't_ns': now_ns}
        self._last_text = text
        self._emit(SRC, 'objective_start', {'id': oid, 'type': 'quest', 'text': text})
        self._emit(SRC, 'progress', {'signal': 'objective', 'value': self._n})
        bb.set('objective', {'id': oid, 'type': 'quest', 'text': text, 't_ns': now_ns})

    # ------------------------------------------------------------ 전투

    def _update_combat(self, snap: Mapping[str, Any], now_ns: int, bb=None) -> None:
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
            self._seen_ns = now_ns
            self._hold_out = False
            if bb is not None:
                bb.set('combat_since_ns', now_ns)
                bb.set('combat_cover_ns', None)
        elif not on and self._in_combat:
            self._in_combat = False
            ms = (now_ns - self._combat_t_ns) / 1e6
            self._combat_ms += ms
            self._emit(SRC, 'combat_end', {'ms': ms})
            if bb is not None:
                bb.set('combat_since_ns', None)
                bb.set('combat_seen_ns', None)
                bb.set('combat_cover_ns', None)
            return
        if not self._in_combat:
            return
        if signals.get('enemy_seen') is True:
            self._seen_ns = now_ns
            self._hold_out = False
        elif self._hold_max_ms > 0 and not self._hold_out and (now_ns - self._seen_ns) / 1e6 >= self._hold_max_ms:
            self._hold_out = True
            self._emit(SRC, 'combat_hold_timeout', {'ms': round((now_ns - self._seen_ns) / 1e6)})
        if bb is not None:
            bb.set('combat_seen_ns', self._seen_ns)
            if signals.get('enemy_cover') is True:
                bb.set('combat_cover_ns', now_ns)

    def stats(self) -> dict:
        return {'objectives': self._n, 'last_objective': self._last_text,
                'combat_episodes': self._combat_episodes, 'combat_ms': self._combat_ms,
                'quest_reads': self._quest_reads, 'ignored_reads': self._ignored,
                'not_gameplay_reads': self._not_gameplay, 'partial_reads': self._partial}
