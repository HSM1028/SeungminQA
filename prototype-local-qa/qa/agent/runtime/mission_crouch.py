"""전투 중 웅크리기(c) BT 잎과 자세 믿음(카드 mission.crouch, 12-05 Head U8a. 사용자가 허용한 입력).

  감시    watch_crouch(MissionMonitor.update가 매 틱 부른다. bb['crouched']·bb['combat_crouch']를 쓴다)
  조건    combat_posture_enabled(카드 절만 본다)
  행동    combat_posture(즉시형 곁가지, 늘 FAILURE)
  도우미  stand_before_move(자리 옮기기·물러나기·빠져나가기가 이동을 시작할 때 부른다), holds_move(relocate_ready가 본다)

c는 토글이다(36·37차 main-live). 은신(mission_stealth)도 같은 키를 쓰지만 이 단위의 탭 tag는 'combat_crouch'다(감시기는 tag 'crouch'를
은신으로 보고 전투 밖에도 허용한다). 실게임에서 전투 중 웅크리기의 효과는 재지 않았다.

블랙보드:
  bb['crouched'] bool: 지금 웅크렸다고 보는 값(처음 False).
  bb['combat_crouch'] {'tap_ns': 마지막 우리 탭 시각|None, 'refused': 그 탭이 거절됐나, 'by_us': 이번 웅크림을 이 단위가 만들었나,
    'combat_ns': 마지막으로 gameplay에서 combat 신호 True를 본 시각|None, 'stealth_ns': 마지막으로 반영한 은신 탭 시각|None,
    'uncover_ns': 근처 엄폐물 없음(at_cover False)이 이어지기 시작한 시각|None, 'uncover_seen_ns': 그 False를 마지막으로 본 시각|None,
    'parity': 받아들여진 c 탭 수의 홀짝(처음 False), 'rejected_odd': 되돌린 거절 탭 수의 홀짝, 'prior_by_us': 마지막 우리 탭 앞의 by_us,
    'on_ns': 우리 웅크리기 탭 시각|None, 'moved_ns': 이동 전 일어서기 탭 시각|None, 'low_n': 낮은 체력 읽기가 이어진 새 관측 수,
    'low_frame': 마지막으로 센 frame_id}
parity는 입력에 먹은 c 탭의 셈이다: 큐에 들어간 c 탭(우리 것, 은신 것)마다 뒤집고, 입력 프로세스가 거절하면(아래) 다시 뒤집고, 믿음 부류가
dead·loading일 때 False로 되돌린다. 자세 아이콘·sprint·관측 상태로는 바꾸지 않는다. crouched(화면까지 본 믿음)와 어긋날 수 있어 전투 밖 c의
문에 쓴다. 감시기 input_watchdog.Watch.crouched는 bt intent를 세어 거절된 탭도 센다: rejected_odd가 참이면 두 셈이 어긋난 것이라 전투 밖
c를 보내지 않는다.

감시(watch_crouch):
- 죽음·로딩(믿음 부류 dead·loading): 웅크렸다고 보던 중이면 crouched=False(crouch_off{reason dead}), parity=False, combat_ns를 비운다.
  키는 보내지 않는다. 관측 한 장의 dying·death로는 바꾸지 않는다(그 틱의 탭은 발사 조건의 관측 부류가 막는다).
- 그 밖의 화면: 새 은신 탭(bb.stealth_crouch.sent_ns: 받아들여진 탭만, 읽기만)이 있으면 crouched와 parity를 뒤집는다(by_us False).
- gameplay에서만: 신호 stance가 'crouch'·'stand'이고 마지막 c 탭(우리 것·은신 것) 뒤 settle_ms가 지났으면 crouched를 거기에 맞춘다
  ('stand'면 by_us False). None이면 그대로(전투 중 아이콘은 못 읽는 일이 흔하다). combat 신호 True면 combat_ns=지금.
  새 관측(frame_id)의 확정 hp가 0 < hp <= hp_below면 low_n을 하나 올리고, 다른 유한한 값이면 0, 못 읽으면 그대로, gameplay 밖이면 0이다.
- 거절된 c 탭(bb.input_rejected_c, mission_input): 탭마다 crouched·parity를 되돌리고 rejected_odd를 뒤집는다. 우리 탭이면 by_us도 탭 앞
  값으로 두고, 거절된 것이 웅크리기였으면 on_ns를 비운다. 은신 탭이면 by_us False. 죽음·로딩이면 버린다.

combat_posture는 틱마다 위에서 아래로 하나만 한다:
 0. sprint 키를 누르고 있으면 crouched=False(달리면 선다). 탭 없음.
 1. 전투 끝 일어서기(reason combat_end): 우리가 만든 웅크림, 신선한 게임 화면, 체력 0 아님, combat 신호가 True가 아님, combat_ns 뒤
    end_min_ms 이상 end_max_ms 이하, 은신 중(bb.stealth.active True)이 아님, parity True, 이 실행에서 은신이 탭한 적이 없음.
    전투 밖 c는 이 한 번뿐이다(거절돼도 combat_ns를 비운다).
 2. 경로 걷기 전 일어서기(reason route): 우리가 만든 웅크림, 전투 중(발사 조건)·신선·체력 0 아님, 카드에 retreat이 있는데 combat_on이 거짓.
 3. 엄폐물을 벗어난 일어서기(uncovered): 우리가 만든 웅크림, 전투 중·신선·체력 0 아님, 자리 옮기기·물러나기·빠져나가기가 도는 중이 아님,
    근처 엄폐물 신호(_near_cover)가 False 그 자체로 uncover_ms 이상 이어짐. True·None이 한 번이라도 보이거나 위 문이 닫히거나 이 잎이
    UNCOVER_GAP_MS 넘게 돌지 않았으면 다시 센다(웅크리면 at_cover가 False로 바뀔 수 있어 False 한 번으로 일어서지 않는다). 탭을 보내면
    거절돼도 다시 센다. 다시 웅크리기는 gap_ms를 따른다.
 4. 웅크리기(crouch_on{reason, hp}): 전투 중·신선·체력 0 아님·서 있음, (retreat 카드면) combat_on, 자리 옮기기·물러나기·빠져나가기가 돌지도
    지금 시작할 수 있지도 않음, 마지막 우리 탭 뒤 gap_ms, 이동 전 일어서기 뒤 move_rest_ms, 막힘(_blocked), 그리고 재장전 중(reload) /
    0 < hp <= hp_below이고 low_n >= low_reads(low_hp) / 피격 방향 hit_direction_deg(hit) 가운데 하나.
U8c(12-06 Head): 63차 20261206-003127 122.8~189.2초에 c를 30번 눌렀다(피격·낮은 체력에 웅크리고 2초 뒤 자리 옮기기가 일으켜 세우기를 되풀이,
체력 읽기는 1->131, 16->160처럼 튀었다). 그래서 이동이 일으켜 세운 뒤에는 쉬고(move_rest_ms), 낮은 체력은 이어진 읽기로 보고(low_reads),
우리가 웅크린 뒤 hold_move_ms 동안은 자리 옮기기가 시작하지 않는다(holds_move). 입력 거절이 이어지면(bb.input_rest) c를 보내지 않는다.
막힘(_blocked): 정면 가까이에 표적이 있으면(_target_in_front: 해골 enemy_seen 또는 갈매기표 enemy_chevron의 yaw·pitch가 모두
mission.combat의 align_deg 안) 막힌 것으로 보지 않는다(앞의 것은 엄폐물이 아니라 적이다). 그 밖에는 근처 엄폐물 신호(_near_cover:
depth.cover_cues의 'at_cover', R10)가 True이거나 depth_cues의 front_blocked가 True일 때다. at_cover False는 막지 않는다: R10 True는 전투
화면 2080장 중 11장뿐이라(12-05 Head) False를 막힘 아님으로 쓰면 웅크릴 일이 없다.
mission_combat의 _at_cover(청록 조준선 판정)와는 다른 것이다.
이동 전 일어서기(stand_before_move, reason move): 웅크렸다고 보면(누가 만들었든) 전투 중·신선·체력 0 아닐 때 c를 탭한다.

탭이 거절되면 crouched는 바꾸지 않고 시각만 남긴다. 앞 c 탭이 아직 눌려 있으면(actuator.held) 보내지 않는다: 구동기는 눌린 키를 다시
누르지 않고 기한만 늘려 토글이 되지 않는다.

카드 mission.crouch {"key": "c", "tap_ms": 120, "hp_below": 100, "reload_ms": 2000, "gap_ms": 2000, "settle_ms": 2500, "end_min_ms": 500,
"end_max_ms": 2500, "uncover_ms": 5000, "move_rest_ms": 5000, "hold_move_ms": 5000, "low_reads": 2, "note"}. key가 'c'가 아니거나 절이 없으면
모두 꺼진다. 수치가 없거나 틀리면 위 값. controls에 새 조작을 더하지 않는다.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional

from agent.contracts import Emit, Intent, Status
from agent.perception.depth import cover_cues, depth_cues
from agent.runtime.mission_combat import (MAX_TAP_MS, MIN_TAP_MS, _ammo_reloading, _can_fire, _config, _finite,
                                          _frame_fresh, _hp_dead, _in_gameplay, _input_rest, _melee_fallback_active,
                                          _pos, _signals, _skull_target, breaking_through)

FAILURE = Status.FAILURE

SRC = 'mission'
KEY = 'c'
TAG = 'combat_crouch'
DEFAULTS = {'tap_ms': 120, 'hp_below': 100, 'reload_ms': 2000, 'gap_ms': 2000, 'settle_ms': 2500, 'end_min_ms': 500,
            'end_max_ms': 2500, 'uncover_ms': 5000, 'move_rest_ms': 5000, 'hold_move_ms': 5000, 'low_reads': 2}
UNCOVER_GAP_MS = 1000                                 # 이 잎이 이보다 오래 돌지 않았으면 at_cover False의 이어짐을 알 수 없어 다시 센다
MOVE_STATES = ('combat_relocate', 'combat_retreat', 'combat_breakaway')
STAND_CLASSES = ('dead', 'loading')                   # 자세를 서기로 되돌리는 믿음 부류(input_watchdog.STAND_BELIEFS와 같은 뜻)


def crouch_clause(mission: Any) -> Optional[dict]:
    """mission 사전의 crouch 절(빠지거나 틀린 수치는 DEFAULTS). 절이 없거나 key가 'c'가 아니면 None."""
    clause = mission.get('crouch') if isinstance(mission, Mapping) else None
    if not isinstance(clause, dict) or clause.get('key') != KEY:
        return None
    out: dict = {name: _pos(clause, name, default) for name, default in DEFAULTS.items()}
    if not MIN_TAP_MS <= out['tap_ms'] <= MAX_TAP_MS:
        out['tap_ms'] = DEFAULTS['tap_ms']
    out['tap_ms'] = int(out['tap_ms'])
    if out['low_reads'] < 1 or out['low_reads'] != int(out['low_reads']):
        out['low_reads'] = DEFAULTS['low_reads']
    out['low_reads'] = int(out['low_reads'])
    if out['end_max_ms'] < out['end_min_ms']:
        out.update(end_min_ms=DEFAULTS['end_min_ms'], end_max_ms=DEFAULTS['end_max_ms'])
    out['key'] = KEY
    return out


def _mission(ctx) -> Optional[dict]:
    card = ctx.services.get('card')
    mission_fn = getattr(card, 'mission', None)
    mission = mission_fn() if callable(mission_fn) else None
    return mission if isinstance(mission, dict) else None


def _record(bb) -> dict:
    state = bb.get('combat_crouch')
    out = {'tap_ns': None, 'refused': False, 'by_us': False, 'combat_ns': None, 'stealth_ns': None, 'uncover_ns': None,
           'uncover_seen_ns': None, 'parity': False, 'rejected_odd': False, 'prior_by_us': False, 'on_ns': None,
           'moved_ns': None, 'low_n': 0, 'low_frame': None}
    if isinstance(state, dict):
        out.update(state)
    return out


def _since_ms(now_ns: int, t_ns: Any) -> Optional[float]:
    return (now_ns - t_ns) / 1e6 if _finite(t_ns) else None


# ---------------------------------------------------------------- 감시

def watch_crouch(spec: dict, snap: Mapping[str, Any], now_ns: int, bb, emit: Emit) -> None:
    """자세 믿음을 갱신한다(모듈 설명). 키는 보내지 않는다. spec은 crouch_clause의 결과다."""
    state = _record(bb)
    crouched = bb.get('crouched') is True
    belief, obs = snap.get('belief'), snap.get('obs')
    cls = getattr(belief, 'state_class', None)
    stealth = bb.get('stealth_crouch')                   # mission_stealth의 탭 기록(읽기만)
    stealth_ns = stealth.get('sent_ns') if isinstance(stealth, dict) else None   # 받아들여진 은신 탭만
    rejected = bb.get('input_rejected_c') or []          # 입력 프로세스가 거절한 c 탭의 tag(mission_input)
    if rejected:
        bb.set('input_rejected_c', [])
    if cls in STAND_CLASSES:
        if crouched:
            emit(SRC, 'crouch_off', {'reason': 'dead'})
        crouched = False
        state.update(by_us=False, combat_ns=None, parity=False, rejected_odd=False, on_ns=None, moved_ns=None)
        if _finite(stealth_ns):                          # 죽기 전 은신 탭은 리스폰 뒤에 반영하지 않는다
            state['stealth_ns'] = stealth_ns
    else:
        if _finite(stealth_ns) and stealth_ns != state['stealth_ns']:      # 보낸 탭은 어느 화면에서 보든 한 번 센다
            crouched = not crouched
            state.update(by_us=False, stealth_ns=stealth_ns, parity=not state['parity'])
        for tag in rejected:                             # 거절된 탭은 자세를 바꾸지 않았다(U8c)
            ours = tag == TAG
            crouched = not crouched
            state.update(by_us=ours and crouched and state['prior_by_us'], parity=not state['parity'],
                         rejected_odd=not state['rejected_odd'])
            if ours:
                state['refused'] = True
                if not crouched:
                    state['on_ns'] = None
    if cls != 'gameplay':
        state['low_n'] = 0
    else:
        signals = getattr(obs, 'signals', None)
        signals = signals if isinstance(signals, dict) else {}
        stance = signals.get('stance')
        ages = [_since_ms(now_ns, t) for t in (state['tap_ns'], state['stealth_ns']) if _finite(t)]
        if stance in ('crouch', 'stand') and all(age >= spec['settle_ms'] for age in ages):
            crouched = stance == 'crouch'
            if not crouched:
                state['by_us'] = False
        if signals.get('combat') is True:
            state['combat_ns'] = now_ns
        frame, hp = getattr(obs, 'frame_id', None), signals.get('hp')
        if _finite(hp) and (frame is None or frame != state['low_frame']):
            state.update(low_frame=frame, low_n=state['low_n'] + 1 if 0 < hp <= spec['hp_below'] else 0)
    bb.set('crouched', crouched)
    bb.set('combat_crouch', state)


# ---------------------------------------------------------------- 도우미

def _held(ctx) -> set:
    held = getattr(ctx.actuator, 'held', None)
    return set(held(ctx.now_ns)) if callable(held) else set()


def _sprinting(ctx) -> bool:
    card = ctx.services.get('card')
    control = card.control('sprint') if card is not None else None
    key = control.get('key') if control else None
    return key is not None and key in _held(ctx)


def _tap(ctx, spec: dict, state: dict) -> Optional[bool]:
    """c를 한 번 탭한다. 앞 c 탭이 아직 눌려 있거나 입력 거절 쉼(bb.input_rest)이면 보내지 않고 None(state 그대로). 보냈으면 받아들였는지를
    주고 시각을 state에 쓴다. 큐에 들어간 뒤 입력 프로세스가 거절하면 watch_crouch가 되돌린다."""
    if spec['key'] in _held(ctx) or _input_rest(ctx):
        return None
    ok = bool(ctx.actuator.send(Intent('tap', key=spec['key'], ms=spec['tap_ms'], tag=TAG)))
    state.update(tap_ns=ctx.now_ns, refused=not ok, prior_by_us=state['by_us'])
    if ok:
        state['parity'] = not state['parity']
    return ok


def _running(ctx) -> bool:
    """자리 옮기기·물러나기·빠져나가기가 도는 중이다."""
    states = (ctx.bb.get(name) for name in MOVE_STATES)
    return any(isinstance(state, dict) and state.get('running') is True for state in states)


def _moving(ctx) -> bool:
    """자리 옮기기·물러나기·빠져나가기가 도는 중이거나 지금 시작할 수 있다(같은 틱에 웅크리고 바로 일어서지 않게)."""
    if _running(ctx):
        return True
    from agent.runtime.mission_breakaway import breakaway_ready   # 이 셋은 stand_before_move를 가져오므로 늦게 가져온다
    from agent.runtime.mission_relocate import relocate_ready
    from agent.runtime.mission_retreat import retreat_ready
    return relocate_ready(ctx) or retreat_ready(ctx) or breakaway_ready(ctx)


def _near_cover(ctx) -> Optional[bool]:
    """근처에 엄폐물이 있나: depth.cover_cues의 'at_cover'(몸 yaw는 mission_retreat._body_yaw_deg). bool이 아니거나 키가 없으면 None."""
    from agent.runtime.mission_retreat import _body_yaw_deg      # mission_retreat이 이 모듈을 가져오므로 늦게 가져온다
    value = cover_cues(ctx.snap, ctx.now_ns, _body_yaw_deg(ctx)).get('at_cover')
    return value if isinstance(value, bool) else None


def _target_in_front(ctx) -> bool:
    """정면 가까이에 표적이 있다: 해골(enemy_seen) 또는 갈매기표(enemy_chevron)의 yaw·pitch가 모두 mission.combat의 align_deg 안."""
    cfg = _config(ctx)
    if cfg is None:
        return False
    signals = _signals(ctx)
    chevron = (signals.get('enemy_chevron_yaw'), signals.get('enemy_chevron_pitch'))
    targets = (_skull_target(ctx), chevron if signals.get('enemy_chevron') is True else None)
    return any(target is not None and all(_finite(v) and abs(v) <= cfg['align_deg'] for v in target) for target in targets)


def _blocked(ctx) -> bool:
    """막혔다: 정면 표적이 없고, _near_cover가 True이거나 depth_cues의 front_blocked가 True다(at_cover False는 막지 않는다)."""
    if _target_in_front(ctx):
        return False
    if _near_cover(ctx) is True:
        return True
    return depth_cues(ctx.snap, ctx.now_ns)['front_blocked'] is True


def _combat_held(ctx) -> Optional[bool]:
    """카드에 mission.retreat이 있으면 combat_on, 없으면 None."""
    mission = _mission(ctx)
    if mission is None or 'retreat' not in mission:
        return None
    from agent.runtime.mission_retreat import combat_on           # mission_retreat이 이 모듈을 가져오므로 늦게 가져온다
    return combat_on(ctx)


def _stealth_tapped(ctx, state: dict) -> bool:
    """이 실행에서 은신이 c를 탭한 적이 있다: 반영한 은신 탭(state)이나 지금 bb.stealth_crouch에 유한한 탭 시각이 있다."""
    record = ctx.bb.get('stealth_crouch')
    times = [state['stealth_ns']]
    if isinstance(record, dict):
        times += [record.get('sent_ns'), record.get('last_ns')]
    return any(_finite(t) for t in times)


def _combat_over(ctx, spec: dict, state: dict) -> bool:
    """전투 끝 일어서기 창 안이다(모듈 설명 1)."""
    if not _in_gameplay(ctx) or not _frame_fresh(ctx) or _hp_dead(ctx) or _signals(ctx).get('combat') is True:
        return False
    if state['parity'] is not True or state['rejected_odd'] or _stealth_tapped(ctx, state):   # 감시기가 서 있다고 셀 때의 전투 밖 c는 위반이다
        return False
    age = _since_ms(ctx.now_ns, state['combat_ns'])
    if age is None or not spec['end_min_ms'] <= age <= spec['end_max_ms']:
        return False
    stealth = ctx.bb.get('stealth')                               # 은신 중이면 전투 밖 자세는 웅크림이 목표다
    return not (isinstance(stealth, dict) and stealth.get('active') is True)


def _route_walks(ctx, spec: dict, state: dict) -> bool:
    """전투 중인데 전투 유지가 풀려 경로 가지가 걷는다(모듈 설명 2). 앞 탭이 거절됐으면 gap_ms 동안 되풀이하지 않는다."""
    if not _can_fire(ctx) or not _frame_fresh(ctx) or _hp_dead(ctx) or _combat_held(ctx) is not False:
        return False
    return not (state['refused'] and _since_ms(ctx.now_ns, state['tap_ns']) < spec['gap_ms'])


def _count_uncovered(ctx, state: dict) -> None:
    """우리가 만든 웅크림에서 근처 엄폐물 없음(_near_cover False)이 이어진 시작 시각을 state에 갱신한다. 끊기면 비운다(모듈 설명 3)."""
    counting = (ctx.bb.get('crouched') is True and state['by_us'] is True and _can_fire(ctx) and _frame_fresh(ctx)
                and not _hp_dead(ctx) and not _running(ctx) and _near_cover(ctx) is False)
    if not counting:
        state.update(uncover_ns=None, uncover_seen_ns=None)
        return
    gap = _since_ms(ctx.now_ns, state['uncover_seen_ns'])
    if not _finite(state['uncover_ns']) or gap is None or gap > UNCOVER_GAP_MS:
        state['uncover_ns'] = ctx.now_ns
    state['uncover_seen_ns'] = ctx.now_ns


def _crouch_reason(ctx, spec: dict, state: dict) -> Optional[str]:
    """지금 웅크릴 이유('reload'|'low_hp'|'hit'). 문이 하나라도 닫혀 있으면 None(모듈 설명 4)."""
    if not _can_fire(ctx) or not _frame_fresh(ctx) or _hp_dead(ctx) or _combat_held(ctx) is False:
        return None
    if breaking_through(ctx) or _melee_fallback_active(ctx):  # 돌파 중(R17)·근접 폴백 중(v5.31 C4)에는 앉지 않는다
        return None
    age =_since_ms(ctx.now_ns, state['tap_ns'])
    if age is not None and age < spec['gap_ms']:
        return None
    moved = _since_ms(ctx.now_ns, state['moved_ns'])
    if moved is not None and moved < spec['move_rest_ms']:   # 이동이 일으켜 세운 뒤 바로 다시 앉지 않는다(U8c)
        return None
    if not _blocked(ctx) or _moving(ctx):
        return None
    signals = _signals(ctx)
    reload_ = ctx.bb.get('ammo_reload')
    since = _since_ms(ctx.now_ns, reload_.get('last_ns')) if isinstance(reload_, dict) else None
    if _ammo_reloading(ctx) or (since is not None and 0 <= since < spec['reload_ms']):
        return 'reload'
    hp = signals.get('hp')
    if _finite(hp) and 0 < hp <= spec['hp_below'] and state['low_n'] >= spec['low_reads']:   # 튄 한 번 읽기로 앉지 않는다(U8c)
        return 'low_hp'
    if _finite(signals.get('hit_direction_deg')):
        return 'hit'
    return None


def _plan(ctx, spec: dict, state: dict) -> Optional[tuple]:
    """지금 할 일: (종류 'sprint'|'on'|'off', 이유). 없으면 None. state는 _count_uncovered를 지난 기록이다."""
    crouched = ctx.bb.get('crouched') is True
    if _sprinting(ctx):
        return ('sprint', None) if crouched else None
    if not crouched:
        reason = _crouch_reason(ctx, spec, state)
        return ('on', reason) if reason is not None else None
    if not state['by_us']:
        return None
    if _combat_over(ctx, spec, state):
        return 'off', 'combat_end'
    if _route_walks(ctx, spec, state):
        return 'off', 'route'
    uncovered = _since_ms(ctx.now_ns, state['uncover_ns'])
    if uncovered is not None and uncovered >= spec['uncover_ms']:
        return 'off', 'uncovered'
    return None


# ---------------------------------------------------------------- 잎

def combat_posture_enabled(ctx) -> bool:
    """카드에 mission.crouch(key 'c')가 있다."""
    return crouch_clause(_mission(ctx)) is not None


def combat_posture(ctx) -> Status:
    """모듈 설명 0~4 가운데 하나를 한다. 늘 FAILURE(곁가지: task_mission의 뒤 가지를 끊지 않는다)."""
    spec = crouch_clause(_mission(ctx))
    if spec is None:
        return FAILURE
    state = _record(ctx.bb)
    _count_uncovered(ctx, state)
    plan = _plan(ctx, spec, state)
    ok = None
    if plan is not None and plan[0] == 'sprint':
        state['by_us'] = False
        ctx.bb.set('crouched', False)
    elif plan is not None:
        ok = _tap(ctx, spec, state)
    if ok is not None:
        kind, reason = plan
        state.update(uncover_ns=None, uncover_seen_ns=None)
        if reason == 'combat_end':
            state['combat_ns'] = None                     # 전투 밖 c는 이 한 번뿐이다(거절돼도)
        if ok:
            state['by_us'] = kind == 'on'
            state['on_ns'] = ctx.now_ns if kind == 'on' else None
            ctx.bb.set('crouched', kind == 'on')
    ctx.bb.set('combat_crouch', state)
    if ok and plan[0] == 'on':
        hp = _signals(ctx).get('hp')
        ctx.emit('bt', 'crouch_on', {'reason': plan[1], 'hp': hp if _finite(hp) else None})
    elif ok:
        ctx.emit('bt', 'crouch_off', {'reason': plan[1]})
    return FAILURE


def stand_before_move(ctx) -> None:
    """이동을 시작하기 전에 웅크렸으면 일어선다(모듈 설명). 조건이 안 맞으면 아무 일도 없다."""
    spec = crouch_clause(_mission(ctx))
    if spec is None or ctx.bb.get('crouched') is not True:
        return
    if not _can_fire(ctx) or _hp_dead(ctx) or not _frame_fresh(ctx):
        return
    state = _record(ctx.bb)
    ok = _tap(ctx, spec, state)
    if ok is None:
        return
    if ok:
        state.update(by_us=False, moved_ns=ctx.now_ns)
        ctx.bb.set('crouched', False)
    ctx.bb.set('combat_crouch', state)
    if ok:
        ctx.emit('bt', 'crouch_off', {'reason': 'move'})


def holds_move(ctx) -> bool:
    """우리가 웅크린 지 hold_move_ms 안이라 자리 옮기기를 새로 시작하지 않는다(U8c: 시작하면 바로 일으켜 세운다). 상한이 지나면 옮긴다."""
    spec = crouch_clause(_mission(ctx))
    if spec is None or ctx.bb.get('crouched') is not True or _melee_fallback_active(ctx):
        return False
    state = _record(ctx.bb)
    since = _since_ms(ctx.now_ns, state['on_ns'])
    return state['by_us'] is True and since is not None and since < spec['hold_move_ms']


def register_crouch_leaves(registry: Any) -> None:
    registry.register_condition('combat_posture_enabled', combat_posture_enabled)
    registry.register_action('combat_posture', combat_posture, instant=True)
