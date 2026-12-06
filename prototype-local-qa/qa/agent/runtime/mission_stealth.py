"""은신 모드: 같은 목표에서 전투 뒤 사망이 이어지면 다음 목숨부터 웅크린 채 경로를 따른다(카드 mission.stealth).

  감시자  StealthMode(틱 스레드, bb['stealth']를 쓴다. DeathStreak 뒤에 돈다)
  조건    crouch_due
  행동    tap_crouch(곁가지, 늘 FAILURE)
  입력    StealthFilter(틱 문맥의 actuator 감싸개: 은신 중 전투 밖이면 block 조작의 누름을 버린다)

왜 있나(12-05 Head H, 사용자 승인 '웅크리기 시도'): 'Enter the mall.' 하역장 전투로 32~35차 목숨 40개가 같은 자리에서 죽었다.
노트 main-route-mall-avoid-1205.md: 경로는 한 갈래이고 갱 무리의 시야를 지나며, 탐지 표시가 눈 → 'Weird…' → 주황 → 노란 '!'로
약 7초에 걸쳐 차오른 뒤 전투가 켜진다. 웅크리면 탐지가 느려지는지는 이 게임에서 잰 적이 없다(미시도 후보).
키 근거: 32~35차 화면 오른쪽 아래 HUD 안내 'Crouch [C]'(34차 c34m3.jpg 네 장 모두). 사람 녹화의 operator_input은 키 이름을
남기지 않아 근거가 못 된다. 36·37차(main-live): 토글이다. 오른쪽 아래 자세 아이콘이 탭 뒤 웅크림으로 바뀌어 유지되고, 점프 때
약 0.6초 서기로 바뀌었다가 저절로 돌아온다. 그래서 자세 아이콘 읽기(perception.stance, 신호 stance)로 탭을 가른다.
36차 결과: 은신 목숨이 전투 없이 148초(최소 거리 약 30 m, 고가 아래로 안 감), 37차: 전투 없이 204초, 고가 아래(앞 목숨들의 전투
시작 지점)까지 웅크린 채 갔다. 그래서 12-05 Head가 deaths 0(첫 목숨부터)과 웅크림 유지(복구 탭)를 더했다.

StealthMode 규칙(읽는 것: snap['belief'].state_class, bb.breakaway.deaths(DeathStreak의 같은 목표 연속 진 전투 수), bb.objective):
- 켜짐: 은신이 꺼져 있고 연속 수가 deaths 이상이면 켠다(stealth_on{deaths, objective}). 켜진 틱은 사망 틱이라 다음 목숨부터다.
  deaths 0이면 첫 틱에 켜고 실행 내내 둔다(목표가 바뀌어도 풀지 않는다: 풀었다 다시 켜면 목숨 가운데 새 목숨으로 세어 웅크린 채 또 누른다).
- 풀림(stealth_off{reason, lives}): 목표가 바뀜(objective: bb.objective.id가 바뀜, objective_done은 늘 목표 바뀜과 함께 온다, deaths 0이면 없음).
  이긴 전투·전투 없는 시간으로는 풀지 않는다(DeathStreak 연속 수가 0이 돼도 그대로).
- 목숨: 은신 중 belief가 dead인 틱이 목숨을 끝내고, 그 뒤 처음 gameplay가 된 틱이 새 목숨(life += 1)을 연다.
  gameplay가 settle_ms 이어지면 ready(사망 뒤 화면이 막 돌아온 첫 프레임에는 누르지 않는다).
- 서 있는 시간: 전투 밖 gameplay에서 확정 자세(신호 stance)가 'stand'로 이어진 시작(stand_since_ns). 그 밖이면 지운다.
쓰는 것: bb['stealth'] {'active': bool, 'episode': 몇 번째 켜짐, 'life': int, 'ready': bool, 'objective': str|None, 'life_since_ns',
                        'stance': 확정 자세|None, 'stand_since_ns': int|None}

웅크리기(crouch_due → tap_crouch): 늘 은신 중이고 ready이고 전투 밖(combat 신호 True 아님, bb.combat_since_ns 없음)이고
게임 화면이고 프레임이 신선할 때만이다.
- 첫 탭(reason first): 그 목숨에서 처음. 확정 자세가 'crouch'면 누르지 않고 crouch_skip{life, stance}만 낸다(이미 웅크림: 37차는
  36차가 끝날 때의 웅크림으로 시작했다). 'stand'이거나 못 읽으면(None) 누른다.
- 복구 탭(reason restore): 첫 탭(또는 건너뜀) 뒤, 확정 자세 'stand'가 restore_ms 이어지고, 앞 탭에서 cooldown_ms가 지났고, 그 목숨의
  탭이 max_taps보다 적을 때. 못 읽으면(None) 복구하지 않는다(추측으로 누르지 않는다). 점프의 약 0.6초 서기는 restore_ms에 못 미친다.
- 누를 때는 block 조작을 먼저 떼고(release) stealth.key를 tap_ms 탭한다. 거절돼도 그 차례는 쓴 것으로 친다.
  사건 crouch_tap{life, ms(그 목숨 gameplay 시작부터), objective, reason, stance}. 늘 FAILURE라 뒤 가지(경로 따라가기)를 끊지 않는다.
블랙보드(이 잎만 쓴다): bb['stealth_crouch'] {'episode', 'life', 'taps': 그 목숨 탭 수, 'last_ns': 앞 탭 시각|None,
'sent_ns': 그 목숨에서 마지막으로 받아들여진 탭 시각(없으면 키 없음, mission_crouch가 자세 믿음에 읽는다)}
(다시 켜지면 목숨 번호가 1부터라 회차로 가른다).

입력 막기(StealthFilter): 은신 중이고 전투 밖(bb.combat_since_ns 없음)이면 block 조작 키(기본 sprint)의 hold·tap을 보내지 않고
받아들인 것으로 돌려준다(route 잎은 거절되면 실패해 경로 따라가기가 끊긴다). release는 그대로 보낸다. 전투가 켜지면 막지 않는다
(기존 교전·물러나기 동작으로 넘어간다). route_slm 전용 실행기(자기 TrackingActuator)는 이 감싸개를 지나지 않는다.

한계: 사망·리스폰 뒤 자세가 초기화되는지는 재지 않았다(36·37차 은신 목숨은 죽지 않았다). 자세를 읽으면 웅크림 그대로일 때
첫 탭을 건너뛰고, 못 읽으면 서기로 돌아온다고 가정하고 누른다. 사망 화면(dead) 없이 다시 불러오면 새 목숨으로 보지 않는다.
점프(route 우회 첫 걸음, 막힘 사다리)는 막지 않는다(36·37차: 점프 뒤에도 웅크림이 돌아온다). 웅크린 걸음은 느려
self_motion이 막힘 문턱 아래로 자주 내려가지만, 은신 중 전투 밖에서는 막힘 감시(BumpMonitor blocked, StuckMonitor 화면 변화)가
서지 않고 place 12초 뒷받침만 쓴다(main-route 0c, 60e6e80). 진짜 벽은 미니맵 막힘(route_stall)이나 place로만 잡힌다.
"""
from __future__ import annotations

from typing import Any, Iterable, Mapping, Optional

from agent.contracts import Emit, Intent, Status
from agent.runtime.mission_combat import _finite, _frame_fresh, _in_gameplay, _signals

FAILURE = Status.FAILURE

SRC = 'mission'
STEALTH_DEATHS = 2
STEALTH_TAP_MS = 150
STEALTH_SETTLE_MS = 1000
STEALTH_RESTORE_MS = 3000
STEALTH_COOLDOWN_MS = 10_000
STEALTH_MAX_TAPS = 5


def _card_spec(card) -> Optional[dict]:
    mission = card.mission() if hasattr(card, 'mission') else None
    spec = mission.get('stealth') if isinstance(mission, dict) else None
    return spec if isinstance(spec, dict) and spec.get('key') else None


def stealth_enabled(card) -> bool:
    """카드에 mission.stealth(key 있음)가 있다."""
    return _card_spec(card) is not None


def blocked_keys(card) -> list[str]:
    """stealth.block 조작 이름(기본 ['sprint'])의 키. 카드에 없는 조작은 건너뛴다."""
    spec = _card_spec(card)
    if spec is None:
        return []
    keys = []
    for name in spec.get('block', ['sprint']):
        control = card.control(name)
        if control and control.get('key'):
            keys.append(control['key'])
    return keys


class StealthMode:
    def __init__(self, card, emit: Emit) -> None:
        p = _card_spec(card) or {}
        self._need = int(p.get('deaths', STEALTH_DEATHS))
        self._settle_ns = int(p.get('settle_ms', STEALTH_SETTLE_MS) * 1e6)
        self._emit = emit
        self._active = False
        self._key: Optional[str] = None
        self._objective: Optional[str] = None
        self._life = 0
        self._in_life = False                       # 은신 중 사망 뒤 아직 gameplay로 돌아오지 않았으면 False
        self._gameplay_since: Optional[int] = None  # 이어진 gameplay의 시작
        self._life_since: Optional[int] = None      # 이 목숨의 첫 gameplay
        self._stand_since: Optional[int] = None     # 전투 밖 gameplay에서 확정 자세 'stand'가 이어진 시작
        self._combat_seen = False                   # 이어진 gameplay 안에서 전투가 있었다(서기 탭 대상이 아니다: 전투 자세 잎이 서게 한다)
        self._ons = 0
        self._offs: dict = {}

    def _off(self, reason: str) -> None:
        if self._active:
            self._offs[reason] = self._offs.get(reason, 0) + 1
            self._emit(SRC, 'stealth_off', {'reason': reason, 'lives': self._life})
        self._active = False
        self._life = 0
        self._in_life = False
        self._life_since = None

    def update(self, snap: Mapping[str, Any], now_ns: int, bb) -> None:
        cls = getattr(snap.get('belief'), 'state_class', None)
        obj = bb.get('objective')
        text = obj.get('text') if isinstance(obj, dict) else None
        key = obj.get('id') or text if isinstance(obj, dict) else None
        if isinstance(text, str) and text.strip():
            if self._key is not None and key != self._key and self._need > 0:   # deaths 0: 실행 내내 은신
                self._off('objective')
            self._key = key
            self._objective = text
        streak = bb.get('breakaway')
        deaths = streak.get('deaths', 0) if isinstance(streak, dict) else 0
        if not self._active and isinstance(deaths, int) and deaths >= self._need:
            self._active = True
            self._ons += 1
            self._in_life = cls == 'gameplay'           # 사망 틱이 아니면(드묾) 지금 목숨을 첫 목숨으로 센다
            self._life = 1 if self._in_life else 0
            self._life_since = now_ns if self._in_life else None
            self._emit(SRC, 'stealth_on', {'deaths': deaths, 'objective': self._objective})
        if cls == 'gameplay':
            if self._gameplay_since is None:
                self._gameplay_since = now_ns
        else:
            self._gameplay_since = None
            self._combat_seen = False
        if self._active:
            if cls == 'dead':
                self._in_life = False
                self._life_since = None
            elif cls == 'gameplay' and not self._in_life:
                self._in_life = True
                self._life += 1
                self._life_since = now_ns
        ready = (self._active and self._in_life and self._gameplay_since is not None
                 and now_ns - self._gameplay_since >= self._settle_ns)
        sig = getattr(snap.get('obs'), 'signals', None)
        stance = sig.get('stance') if isinstance(sig, dict) else None
        combat = (isinstance(sig, dict) and sig.get('combat') is True) or _finite(bb.get('combat_since_ns'))
        if cls == 'gameplay' and stance == 'stand' and not combat:
            if self._stand_since is None:
                self._stand_since = now_ns
        else:
            self._stand_since = None
        if combat and cls == 'gameplay':
            self._combat_seen = True
        # 서기 탭(reason stand): 은신이 꺼진 채 앞 실행이 남긴 웅크림으로 시작했다(C는 토글이라 저절로 서지 않는다).
        # 이어진 gameplay마다 한 번, settle_ms 뒤, 그 안에 전투가 없었고 확정 자세가 crouch일 때만(못 읽으면 None이라 안 한다)
        tried = bb.get('stealth_stand')
        tried_ns = tried.get('ns') if isinstance(tried, dict) else None
        stand_due = (not self._active and cls == 'gameplay' and self._gameplay_since is not None
                     and now_ns - self._gameplay_since >= self._settle_ns and stance == 'crouch'
                     and not combat and not self._combat_seen
                     and not (_finite(tried_ns) and tried_ns >= self._gameplay_since))
        bb.set('stealth', {'active': self._active, 'episode': self._ons, 'life': self._life, 'ready': ready, 'objective': self._objective,
                           'life_since_ns': self._life_since, 'stance': stance, 'stand_since_ns': self._stand_since,
                           'stand_due': stand_due})

    def stats(self) -> dict:
        return {'ons': self._ons, 'offs': dict(self._offs), 'active': self._active, 'lives': self._life}


def _stealth(ctx) -> Optional[dict]:
    flag = ctx.bb.get('stealth')
    return flag if isinstance(flag, dict) and flag.get('active') is True else None


def _combat(ctx) -> bool:
    return _signals(ctx).get('combat') is True or _finite(ctx.bb.get('combat_since_ns'))


def _record(ctx, flag: dict) -> Optional[dict]:
    """이 목숨의 탭 기록. 다른 회차·목숨의 기록이면 None(아직 첫 탭 전)."""
    rec = ctx.bb.get('stealth_crouch')
    if isinstance(rec, dict) and (rec.get('episode'), rec.get('life')) == (flag.get('episode'), flag.get('life')):
        return rec
    return None


def _due(ctx) -> Optional[str]:
    """지금 할 일: 'first'(첫 탭 또는 건너뜀), 'restore'(복구 탭), 없으면 None(모듈 설명)."""
    card = ctx.services.get('card')
    spec = _card_spec(card) if card is not None else None
    raw = ctx.bb.get('stealth')
    if spec is not None and isinstance(raw, dict) and raw.get('active') is not True and raw.get('stand_due') is True:
        if _combat(ctx) or not _in_gameplay(ctx) or not _frame_fresh(ctx):
            return None
        return 'stand'
    flag = _stealth(ctx)
    if spec is None or flag is None or not flag.get('ready'):
        return None
    if _combat(ctx) or not _in_gameplay(ctx) or not _frame_fresh(ctx):
        return None
    rec = _record(ctx, flag)
    if rec is None:
        return 'first'
    since = flag.get('stand_since_ns')
    if flag.get('stance') != 'stand' or not _finite(since):
        return None
    if (ctx.now_ns - since) / 1e6 < spec.get('restore_ms', STEALTH_RESTORE_MS):
        return None
    last = rec.get('last_ns')
    if _finite(last) and (ctx.now_ns - last) / 1e6 < spec.get('cooldown_ms', STEALTH_COOLDOWN_MS):
        return None
    if rec.get('taps', 0) >= spec.get('max_taps', STEALTH_MAX_TAPS):
        return None
    return 'restore'


def crouch_due(ctx) -> bool:
    """은신 중이고 ready이고 전투 밖 게임 화면·프레임 신선이고, 이 목숨의 첫 탭 전이거나 복구 탭 때다."""
    return _due(ctx) is not None


def tap_crouch(ctx) -> Status:
    """첫 탭·복구 탭(모듈 설명). block 조작을 떼고 stealth.key를 tap_ms 탭한다. 거절돼도 그 차례는 쓴다. 늘 FAILURE."""
    reason = _due(ctx)
    if reason is None:
        return FAILURE
    card = ctx.services['card']
    spec = _card_spec(card)
    if reason == 'stand':                                    # 은신이 꺼진 채 웅크림으로 시작: 이어진 gameplay에 한 번만 누른다(거절돼도 그 차례는 쓴다)
        raw = ctx.bb.get('stealth')
        ctx.bb.set('stealth_stand', {'ns': ctx.now_ns})
        if ctx.actuator.send(Intent('tap', key=spec['key'], ms=spec.get('tap_ms', STEALTH_TAP_MS), tag='crouch')):
            ctx.emit('bt', 'crouch_tap', {'life': raw.get('life', 0), 'ms': None, 'objective': raw.get('objective'),
                                          'reason': 'stand', 'stance': raw.get('stance')})
        return FAILURE
    flag = _stealth(ctx)
    stance = flag.get('stance')
    rec = dict(_record(ctx, flag) or {'episode': flag.get('episode'), 'life': flag['life'], 'taps': 0, 'last_ns': None})
    if reason == 'first' and stance == 'crouch':             # 이미 웅크림: 누르면 일어선다
        ctx.bb.set('stealth_crouch', rec)
        ctx.emit('bt', 'crouch_skip', {'life': flag['life'], 'stance': stance})
        return FAILURE
    rec['taps'] = rec.get('taps', 0) + 1
    rec['last_ns'] = ctx.now_ns
    ctx.bb.set('stealth_crouch', rec)
    for key in blocked_keys(card):
        ctx.actuator.send(Intent('release', key=key, tag='stealth'))
    if not ctx.actuator.send(Intent('tap', key=spec['key'], ms=spec.get('tap_ms', STEALTH_TAP_MS), tag='crouch')):
        return FAILURE
    ctx.bb.set('stealth_crouch', dict(rec, sent_ns=ctx.now_ns))       # 받아들여진 탭만(mission_crouch가 읽는다)
    since = flag.get('life_since_ns')
    ms = int((ctx.now_ns - since) / 1e6) if _finite(since) else None
    ctx.emit('bt', 'crouch_tap', {'life': flag['life'], 'ms': ms, 'objective': flag.get('objective'), 'reason': reason,
                                  'stance': stance})
    return FAILURE


class StealthFilter:
    """틱 문맥에 넘기는 actuator 감싸개. 은신 중 전투 밖이면 keys의 hold·tap을 보내지 않고 True를 돌려준다(모듈 설명).
    나머지 속성(held, last_look_ns, release_all …)은 안쪽 것을 그대로 쓴다."""

    def __init__(self, inner: Any, bb, keys: Iterable[str]) -> None:
        self._inner = inner
        self._bb = bb
        self._keys = frozenset(keys)
        self.dropped = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def _blocking(self) -> bool:
        flag = self._bb.get('stealth')
        return (isinstance(flag, dict) and flag.get('active') is True
                and not _finite(self._bb.get('combat_since_ns')))

    def send(self, intent: Intent) -> bool:
        if intent.kind in ('hold', 'tap') and intent.key in self._keys and self._blocking():
            self.dropped += 1
            return True
        return self._inner.send(intent)


def register_stealth_leaves(registry: Any) -> None:
    registry.register_condition('crouch_due', crouch_due)
    registry.register_action('tap_crouch', tap_crouch, instant=True)
