"""전투 스킬(마우스 휠 가젯 던지기, ctrl 회피, q 특수 동작) BT 잎(카드 mission.skill, A3. 사용자가 전투 gameplay에서 허용한 입력).

  조건  combat_skill_enabled(카드 절만 본다)
  행동  combat_skill(즉시형 곁가지, 늘 FAILURE)

실게임에서 재지 않았다.

공통 문(모두): 설정이 다 있고(mission_combat._config), 발사 조건(combat is True, 게임 화면), 프레임 신선, 체력으로 죽지 않음(_hp_dead),
신호 in_vehicle이 True가 아님(탈것에서 q는 시점 전환), 신호 weapon_drawn이 False가 아님.

거리(perception.depth.threat_cues, 낡았거나 없으면 값 None): 서로 다른 깊이 읽기(bb.view의 t_ns) 두 번이 이어서 조건을 채워야 한다. 같은 읽기를
두 틱 본 것은 한 번이다. 읽기의 거리 대역이 없거나(함수·view가 없거나 낡음 포함) 두 읽기의 t_ns가 depth.CUE_MAX_AGE_MS 넘게 벌어지면 다시 센다.
읽기는 문이 닫혀 있어도 센다. 대역 far는 어느 스킬의 근거도 아니다.

한 틱에 하나만, 우선순위 dodge > special > gadget:
- dodge(ctrl): hit_ms 안의 피격(bb.hit_ns, MissionMonitor)이 있고 near 두 번이고, 자리 옮기기·물러나기·돌파가 도는 중도 지금 시작할 수 있지도
  않음(mission_crouch._moving. 이것으로 막힌 동안 대기 시간은 쓰지 않는다). 방향은 depth_cues의 side_open_left·side_open_right가 둘 다 있고 차가
  mission_relocate.SIDE_MARGIN 이상이면 트인 쪽의 controls left·right, 그 밖(한쪽만 알거나 차가 작거나 둘 다 모름)은 back. 방향 키는 hold
  한 번(move_ms)이고 이 잎은 release를 보내지 않는다. 이미 눌린 같은 키면 입력 프로세스는 다시 누르지 않고 기한을 더 늦은 쪽으로 둔다
  (harness/input_proc: 입력 프로세스 기준으로는 줄지 않는다. 런타임의 actuator.held(TrackingActuator)는 마지막 의도의 기한으로 덮어써 더
  일찍 놓인 것으로 볼 수 있다). 같은 틱에 ctrl을 탭한다. 방향 키가 거절되면 ctrl을 보내지 않는다.
  웅크렸으면(bb.crouched가 True 그 자체이거나 지금 신호 stance가 'crouch') 회피하지 않는다. 이때도 대기 시간은 쓰지 않는다.
- special(q): (near이거나 threat_dist_m <= near_m)가 두 번, 표적(해골, 해골이 없으면 갈매기표)의 yaw·pitch가 align_deg 안, 조준선
  reticle_state가 cyan이 아님.
- gadget(mouse_middle): 신호 gadget_ready True, 대역 mid이고 threat_dist_m이 dist_m 안인 읽기 두 번, 표적·조준선 조건은 special과 같다.
  near이거나 거리(m)를 모르면 던지지 않는다.
대기 시간(cooldown_ms)은 스킬마다 실행 전체에 걸리고 보내기 전에 기록한다(거절돼도 대기). 그 스킬 키가 눌려 있으면(actuator.held) 보내지 않는다.
감시기(spikes/input_watchdog)는 전투 gameplay 밖의 스킬 키와 30·3·20초(mouse_middle·ctrl·q)보다 빠른 재누름을 끊는다. 대기 값은 그보다 길고
카드가 더 짧게 적어도 기본값 아래로 내리지 않는다.

카드 mission.skill {"gadget"?, "dodge"?, "special"?, "note"}(필드와 기본값은 world/gamecard.SKILL_DEFAULTS). 하위 절이 없거나 key가 정해진 값이
아니면 그 스킬만, mission.skill이나 mission.combat이 없으면 모두 꺼진다. 키는 controls에 두지 않는다.

블랙보드(이 잎만 쓴다): bb['combat_skill'] {'last': {스킬 이름: 마지막 시도 시각}, 'reads': [{'t_ns', 'band', 'dist'} 최대 둘, 마지막이 지금 읽기]}.
사건(src bt, 보내기가 받아들여졌을 때): gadget_throw{dist_m, yaw, pitch}, dodge{dir, hit_ms, side_l, side_r, dist_m}, special_q{band, dist_m, yaw, pitch}.
"""
from __future__ import annotations

from typing import Any, Callable, Mapping, Optional

from agent.contracts import Intent, Status
from agent.perception import depth
from agent.perception.combat_policy_v5 import select_strafe_side
from agent.runtime.leaves import _key
from agent.runtime.mission_combat import (MAX_TAP_MS, MIN_TAP_MS, _ammo_empty, _can_fire, _chevron_target, _config,
                                          _cyan_blocked, _cyan_locked, _finite, _frame_fresh, _hp_dead,
                                          _melee_fallback_active, _pos, _red_unlocks, _signals, _skull_target)
from agent.runtime.mission_crouch import _held, _mission, _moving
from agent.runtime.mission_gate import fire_block
from agent.runtime.mission_relocate import _open_side
from agent.world.gamecard import SKILL_DEFAULTS, SKILL_KEYS

_NON_RANGED_CLASSES = frozenset({'melee', 'knife', 'blade', 'blunt', 'fists', 'unarmed'})


def _subgoal_mode(ctx) -> bool:
    svcs = getattr(ctx, 'services', None)
    return isinstance(svcs, Mapping) and svcs.get('subgoal_monitor') is not None

FAILURE = Status.FAILURE

TAG = 'combat_skill'
PRIORITY = ('dodge', 'special', 'gadget')
EVENTS = {'gadget': 'gadget_throw', 'dodge': 'dodge', 'special': 'special_q'}


def _sub_clause(name: str, sub: Mapping) -> dict:
    """하위 절 하나(빠지거나 틀린 수치는 SKILL_DEFAULTS, 대기 시간은 기본값 아래로 내리지 않는다)."""
    defaults = SKILL_DEFAULTS[name]
    out: dict = {'key': SKILL_KEYS[name]}
    for field, default in defaults.items():
        if field == 'dist_m':
            pair = sub.get(field)
            ok = (isinstance(pair, (list, tuple)) and len(pair) == 2 and all(_finite(v) and v > 0 for v in pair)
                  and pair[0] <= pair[1])
            out[field] = list(pair) if ok else list(default)
            continue
        value = _pos(sub, field, default)
        if field in ('tap_ms', 'move_ms'):
            value = int(value) if MIN_TAP_MS <= value <= MAX_TAP_MS else default
        out[field] = value
    out['cooldown_ms'] = max(out['cooldown_ms'], defaults['cooldown_ms'])
    return out


def skill_clause(mission: Any) -> Optional[dict]:
    """mission 사전에서 켜진 스킬 {이름: 설정}. mission.combat이나 mission.skill이 없거나 켜진 스킬이 없으면 None."""
    if not isinstance(mission, Mapping) or not isinstance(mission.get('combat'), Mapping):
        return None
    clause = mission.get('skill')
    if not isinstance(clause, Mapping):
        return None
    out = {}
    for name, key in SKILL_KEYS.items():
        sub = clause.get(name)
        if isinstance(sub, Mapping) and sub.get('key') == key:
            out[name] = _sub_clause(name, sub)
    return out or None


def _record(bb) -> dict:
    state = bb.get('combat_skill')
    state = state if isinstance(state, dict) else {}
    return {'last': dict(state.get('last') or {}), 'reads': list(state.get('reads') or ())}


# ---------------------------------------------------------------- 거리

def _read_depth(ctx, reads: list) -> list:
    """이번 틱의 깊이 읽기를 반영한 마지막 두 읽기(모듈 설명). 지금 거리를 모르면 빈 목록."""
    cues_fn = getattr(depth, 'threat_cues', None)
    if cues_fn is None:
        return []
    cues = cues_fn(ctx.snap, ctx.now_ns)
    view = ctx.snap.get('view')
    t_ns = view.get('t_ns') if isinstance(view, dict) else None
    band = cues.get('threat_dist_band')
    if band is None or not _finite(t_ns):
        return []
    if reads and reads[-1]['t_ns'] == t_ns:
        return reads
    now = {'t_ns': t_ns, 'band': band, 'dist': cues.get('threat_dist_m')}
    if reads and 0 < (t_ns - reads[-1]['t_ns']) / 1e6 <= depth.CUE_MAX_AGE_MS:
        return [reads[-1], now]
    return [now]


def _twice(reads: list, ok: Callable[[dict], bool]) -> bool:
    return len(reads) == 2 and all(ok(read) for read in reads)


def _near(read: dict) -> bool:
    return read['band'] == 'near'


# ---------------------------------------------------------------- 스킬별 문

def _aim(ctx, align_deg: float) -> Optional[tuple]:
    """겨눈 표적의 (yaw, pitch): 해골, 해골이 없으면 갈매기표. 둘 다 align_deg 안이고 조준선이 청록이 아닐 때만, 아니면 None."""
    signals = _signals(ctx)
    use_sg = _subgoal_mode(ctx)
    target = _skull_target(ctx)
    if target is None:
        if use_sg:
            target = _chevron_target(ctx)
        elif signals.get('enemy_chevron') is True:
            target = (signals.get('enemy_chevron_yaw'), signals.get('enemy_chevron_pitch'))
    if target is None or not all(_finite(v) and abs(v) <= align_deg for v in target):
        return None
    if signals.get('reticle_state') == 'cyan':
        return None
    if use_sg:
        cfg = _config(ctx)
        if cfg is not None and (_cyan_blocked(ctx, cfg) or _cyan_locked(ctx, cfg)):
            return None
    return target


def _dodge(ctx, spec: dict, reads: list) -> Optional[tuple]:
    """(먼저 누를 방향 키, 사건 data). 문이 닫혔거나 방향 조작이 카드에 없으면 None."""
    hit = ctx.bb.get('hit_ns')
    if not _finite(hit):
        return None
    hit_age_ms = (ctx.now_ns - hit) / 1e6
    if not 0 <= hit_age_ms <= spec['hit_ms']:
        return None
    near_ok = _twice(reads, _near)
    # v5.9: Forward depth cannot see a rear/flank melee attacker — also allow dodge on fresh
    # side/rear hit arc (|hit_direction_deg| >= 75) while respecting the same 3.5s cooldown.
    hd = _signals(ctx).get('hit_direction_deg')
    flank_hit = _finite(hd) and abs(float(hd)) >= 75.0 and hit_age_ms <= min(spec['hit_ms'], 1200.0)
    if not (near_ok or flank_hit):
        return None
    if ctx.bb.get('crouched') is True or _signals(ctx).get('stance') == 'crouch':   # 웅크린 채로는 ctrl을 누르지 않는다
        return None
    if _moving(ctx):                                  # 자리 옮기기·물러나기·돌파의 이동과 섞지 않는다
        return None
    cues = depth.depth_cues(ctx.snap, ctx.now_ns)
    if not near_ok and cues['front_blocked'] is True:
        return None
    left, right = cues['side_open_left'], cues['side_open_right']
    name = _open_side(left, right)
    if name is None and flank_hit:
        name = 'left' if float(hd) > 0.0 else 'right'
    if name is None:
        name = select_strafe_side(ctx.bb.get('combat_tactics'), ctx.now_ns, min_margin=0.12, allow_back=True)
    name = name or 'back'
    key = _key(ctx, name)
    if key is None:
        return None
    dist_val = reads[-1]['dist'] if reads else None
    return key, {'dir': name, 'hit_ms': int(hit_age_ms), 'side_l': left, 'side_r': right,
                 'dist_m': dist_val}


def _special(ctx, spec: dict, reads: list) -> Optional[tuple]:
    def close(read: dict) -> bool:
        return _near(read) or (read['band'] != 'far' and read['dist'] is not None and read['dist'] <= spec['near_m'])

    if not _twice(reads, close):
        return None
    if _subgoal_mode(ctx):
        # v5.31 C5: never fire empty-air Q (require ranged weapon with ammo, no safety_gate block, live red reticle)
        if _ammo_empty(ctx) or _melee_fallback_active(ctx):
            return None
        sigs = _signals(ctx)
        wcls = sigs.get('weapon_class')
        if isinstance(wcls, str) and wcls.strip().lower() in _NON_RANGED_CLASSES:
            return None
        if fire_block(ctx) is not None or sigs.get('reticle_state') != 'red':
            return None
        cfg = _config(ctx)
        skull = _skull_target(ctx)
        skull_aligned = skull is not None and all(_finite(v) and abs(v) <= spec['align_deg'] for v in skull)
        if not ((cfg is not None and _red_unlocks(ctx, cfg)) or skull_aligned):
            return None
    target = _aim(ctx, spec['align_deg'])
    if target is None:
        return None
    return None, {'band': reads[-1]['band'], 'dist_m': reads[-1]['dist'], 'yaw': target[0], 'pitch': target[1]}


def _gadget(ctx, spec: dict, reads: list) -> Optional[tuple]:
    lo, hi = spec['dist_m']

    def throwable(read: dict) -> bool:
        return read['band'] == 'mid' and read['dist'] is not None and lo <= read['dist'] <= hi

    if _signals(ctx).get('gadget_ready') is not True or not _twice(reads, throwable):
        return None
    if _subgoal_mode(ctx):
        if depth.depth_cues(ctx.snap, ctx.now_ns).get('front_blocked') is True:
            return None
        if not _melee_fallback_active(ctx) and fire_block(ctx) is not None:
            return None
    target = _aim(ctx, spec['align_deg'])
    if target is None:
        return None
    return None, {'dist_m': reads[-1]['dist'], 'yaw': target[0], 'pitch': target[1]}


CHECKS = {'dodge': _dodge, 'special': _special, 'gadget': _gadget}


def _gate_open(ctx) -> bool:
    """공통 문(모듈 설명)."""
    if _config(ctx) is None or not _can_fire(ctx) or not _frame_fresh(ctx) or _hp_dead(ctx):
        return False
    bb = getattr(ctx, 'bb', None)
    bel = bb.get('belief') if bb is not None else None
    if bel is not None and getattr(bel, 'state_class', None) != 'gameplay':
        return False
    from agent.runtime.mission_weapon import weapon_switch_settling
    if weapon_switch_settling(ctx):
        return False
    signals = _signals(ctx)
    return signals.get('in_vehicle') is not True and signals.get('weapon_drawn') is not False


def _plan(ctx, clause: dict, state: dict) -> Optional[tuple]:
    """지금 쓸 스킬 (이름, 설정, 방향 키|None, 사건 data). 없으면 None."""
    if not _gate_open(ctx):
        return None
    held = _held(ctx)
    for name in PRIORITY:
        spec = clause.get(name)
        if spec is None or spec['key'] in held:
            continue
        last = state['last'].get(name)
        if _finite(last) and (ctx.now_ns - last) / 1e6 < spec['cooldown_ms']:
            continue
        found = CHECKS[name](ctx, spec, state['reads'])
        if found is not None:
            return (name, spec, *found)
    return None


# ---------------------------------------------------------------- 잎

def combat_skill_enabled(ctx) -> bool:
    """카드에 mission.combat과, 켜진 스킬이 하나 이상 있는 mission.skill이 있다."""
    return skill_clause(_mission(ctx)) is not None


def combat_skill(ctx) -> Status:
    """깊이 읽기를 갱신하고 스킬을 많아야 하나 쓴다. 늘 FAILURE(곁가지: task_mission의 뒤 가지를 끊지 않는다)."""
    clause = skill_clause(_mission(ctx))
    if clause is None:
        return FAILURE
    state = _record(ctx.bb)
    state['reads'] = _read_depth(ctx, state['reads'])
    plan = _plan(ctx, clause, state)
    if plan is not None:
        state['last'][plan[0]] = ctx.now_ns                   # 보내기 전에 기록: 거절돼도 대기한다
    ctx.bb.set('combat_skill', state)
    if plan is None:
        return FAILURE
    name, spec, move_key, data = plan
    if move_key is not None and not ctx.actuator.send(Intent('hold', key=move_key, ms=spec['move_ms'], tag=TAG)):
        return FAILURE
    if ctx.actuator.send(Intent('tap', key=spec['key'], ms=spec['tap_ms'], tag=TAG)):
        ctx.emit('bt', EVENTS[name], data)
    return FAILURE


def register_combat_skill_leaves(registry: Any) -> None:
    registry.register_condition('combat_skill_enabled', combat_skill_enabled)
    registry.register_action('combat_skill', combat_skill, instant=True)
