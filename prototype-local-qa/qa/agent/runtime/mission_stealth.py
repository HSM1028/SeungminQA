"""은신 모드: 같은 목표에서 전투 뒤 사망이 이어지면 다음 목숨부터 웅크린 채 경로를 따른다(카드 mission.stealth).

  감시자  StealthMode(틱 스레드, bb['stealth']를 쓴다. DeathStreak 뒤에 돈다)
  조건    crouch_due
  행동    tap_crouch(곁가지, 늘 FAILURE)
  입력    StealthFilter(틱 문맥의 actuator 감싸개: 은신 중 전투 밖이면 block 조작의 누름을 버린다)

왜 있나(12-05 Head H, 사용자 승인 '웅크리기 시도'): 'Enter the mall.' 하역장 전투로 32~35차 목숨 40개가 같은 자리에서 죽었다.
노트 main-route-mall-avoid-1205.md: 경로는 한 갈래이고 갱 무리의 시야를 지나며, 탐지 표시가 눈 → 'Weird…' → 주황 → 노란 '!'로
약 7초에 걸쳐 차오른 뒤 전투가 켜진다. 웅크리면 탐지가 느려지는지는 이 게임에서 잰 적이 없다(미시도 후보).
키 근거: 32~35차 화면 오른쪽 아래 HUD 안내 'Crouch [C]'(34차 c34m3.jpg 네 장 모두). 사람 녹화의 operator_input은 키 이름을
남기지 않아 근거가 못 된다. 토글인지 누름 유지인지는 재지 않았다(카드 controls.crouch note도 '추정: 토글').

StealthMode 규칙(읽는 것: snap['belief'].state_class, bb.breakaway.deaths(DeathStreak의 같은 목표 연속 진 전투 수), bb.objective):
- 켜짐: 은신이 꺼져 있고 연속 수가 deaths 이상이면 켠다(stealth_on{deaths, objective}). 켜진 틱은 사망 틱이라 다음 목숨부터다.
- 풀림(stealth_off{reason, lives}): 목표가 바뀜(objective: bb.objective.id가 바뀜, objective_done은 늘 목표 바뀜과 함께 온다).
  이긴 전투·전투 없는 시간으로는 풀지 않는다(DeathStreak 연속 수가 0이 돼도 그대로).
- 목숨: 은신 중 belief가 dead인 틱이 목숨을 끝내고, 그 뒤 처음 gameplay가 된 틱이 새 목숨(life += 1)을 연다.
  gameplay가 settle_ms 이어지면 ready(사망 뒤 화면이 막 돌아온 첫 프레임에는 누르지 않는다).
쓰는 것: bb['stealth'] {'active': bool, 'episode': 몇 번째 켜짐, 'life': int, 'ready': bool, 'objective': str|None, 'life_since_ns'}

웅크리기(crouch_due → tap_crouch):
- 조건: 은신 중이고 ready이고 이 목숨에서 아직 안 눌렀고, 전투 신호가 꺼져 있고(combat 신호 True 아님, bb.combat_since_ns 없음),
  게임 화면이고 프레임이 신선하다.
- 행동: block 조작을 먼저 떼고(release) stealth.key를 tap_ms 탭한다. 목숨당 한 번이다. 거절돼도 되풀이하지 않는다(추측으로 두 번
  누르지 않는다). 사건 crouch_tap{life, ms(그 목숨 gameplay 시작부터), objective}. 늘 FAILURE라 뒤 가지(경로 따라가기)를 끊지 않는다.
블랙보드(이 잎만 쓴다): bb['stealth_crouch'] {'episode': 누른 은신 회차, 'life': 누른 목숨 번호}(다시 켜지면 목숨 번호가 1부터라 회차로 가른다).

입력 막기(StealthFilter): 은신 중이고 전투 밖(bb.combat_since_ns 없음)이면 block 조작 키(기본 sprint)의 hold·tap을 보내지 않고
받아들인 것으로 돌려준다(route 잎은 거절되면 실패해 경로 따라가기가 끊긴다). release는 그대로 보낸다. 전투가 켜지면 막지 않는다
(기존 교전·물러나기 동작으로 넘어간다). route_slm 전용 실행기(자기 TrackingActuator)는 이 감싸개를 지나지 않는다.

한계: 웅크렸는지 화면으로 확인하지 못한다(웅크린 프레임 라벨이 없다: 카메라 높이·HUD 표시 변화를 재지 않았다). 사망·불러오기 뒤
자세가 서기로 돌아온다고 가정한다(돌아오지 않으면 이 탭이 웅크림을 푼다). 사망 화면(dead) 없이 다시 불러오면 새 목숨으로 보지 않아 누르지 않는다. 점프(route 우회 첫 걸음, 막힘 사다리)는 막지 않는다
(웅크림을 푸는지 재지 않았다). 웅크린 걸음이 느려 막힘 감시(self_motion)가 더 자주 켜질 수 있다. 전투 뒤 같은 목숨에서는 다시 누르지 않는다.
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
            if self._key is not None and key != self._key:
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
        bb.set('stealth', {'active': self._active, 'episode': self._ons, 'life': self._life, 'ready': ready, 'objective': self._objective,
                           'life_since_ns': self._life_since})

    def stats(self) -> dict:
        return {'ons': self._ons, 'offs': dict(self._offs), 'active': self._active, 'lives': self._life}


def _stealth(ctx) -> Optional[dict]:
    flag = ctx.bb.get('stealth')
    return flag if isinstance(flag, dict) and flag.get('active') is True else None


def _combat(ctx) -> bool:
    return _signals(ctx).get('combat') is True or _finite(ctx.bb.get('combat_since_ns'))


def crouch_due(ctx) -> bool:
    """은신 중이고 ready이고 이 목숨에서 아직 안 눌렀고 전투 밖이고 게임 화면·프레임 신선이다."""
    card = ctx.services.get('card')
    flag = _stealth(ctx)
    if card is None or _card_spec(card) is None or flag is None or not flag.get('ready'):
        return False
    done = ctx.bb.get('stealth_crouch')
    if isinstance(done, dict) and (done.get('episode'), done.get('life')) == (flag.get('episode'), flag.get('life')):
        return False
    return not _combat(ctx) and _in_gameplay(ctx) and _frame_fresh(ctx)


def tap_crouch(ctx) -> Status:
    """block 조작을 떼고 stealth.key를 tap_ms 한 번 탭한다. 목숨당 한 번, 거절돼도 되풀이하지 않는다. 늘 FAILURE(모듈 설명)."""
    if not crouch_due(ctx):
        return FAILURE
    card = ctx.services['card']
    spec = _card_spec(card)
    flag = _stealth(ctx)
    ctx.bb.set('stealth_crouch', {'episode': flag.get('episode'), 'life': flag['life']})
    for key in blocked_keys(card):
        ctx.actuator.send(Intent('release', key=key, tag='stealth'))
    if not ctx.actuator.send(Intent('tap', key=spec['key'], ms=spec.get('tap_ms', STEALTH_TAP_MS), tag='crouch')):
        return FAILURE
    since = flag.get('life_since_ns')
    ms = int((ctx.now_ns - since) / 1e6) if _finite(since) else None
    ctx.emit('bt', 'crouch_tap', {'life': flag['life'], 'ms': ms, 'objective': flag.get('objective')})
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
