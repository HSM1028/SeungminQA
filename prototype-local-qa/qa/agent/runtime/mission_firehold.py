"""전투 연사: 발사 키를 짧게 누르고 있기(카드 mission.combat.fire_hold, 12-06 Head U10. 사용자가 허용한 입력).

  조건    fire_hold_enabled(카드 절만 본다)
  행동    fire_hold_guard(즉시형 곁가지, 늘 FAILURE: task_mission 맨 앞, 전투 가지들보다 앞)
  도우미  fire_hold_clause, pressing, since_end_ms, note_tap, start_hold, release_hold

누름 시작은 mission_combat(교전 잎의 _fire와 fire_reticle_red)이 한다: 시작 문은 그쪽 _hold_red·_hold_open이다. 누름은
Intent('hold', key=fire_key, ms=ms, tag='fire') 한 번이고 다시 보내지 않는다(같은 키의 hold는 기한을 늘린다). 구동기는 ms 뒤에 스스로 놓는다.

fire_hold_guard는 누르는 중이면 매 틱 확인해 다음 순서로 처음 걸리는 이유가 있으면 release를 보내고 사건 fire_hold{ms, reason}를 낸다:
combat_off(신호 combat이 True 아님), not_gameplay, dead(체력 죽음), ammo_empty(탄약 없음이나 재장전 대기), in_vehicle·holstered(입력 안전 문
mission_gate.trigger_block, U12), cyan, unknown(조준선이 red 아님),
lost(교전 잎이 시작한 누름인데 지금 관측에 해골도 갈매기표도 없음), max(ms 경과: 구동기가 이미 놓았지만 release를 보낸다).
교전 잎의 끝·halt는 engage_end로 놓는다(다른 교전 잎이 넘겨받은 경우는 건드리지 않는다). ms는 실제 누른 시간(절의 ms를 넘지 않는다).
누르는 동안 bb.combat_fire_ns를 지금으로 갱신한다(자리 옮기기의 진척 시각, 단발 탭의 간격도 놓은 때부터 센다).

task_mission이 돌지 않는 틱(루트의 blind·복귀 가지 등)에는 이 잎이 놓지 못한다: blind는 release_all을 보내고, 그 밖에는 구동기의 기한(ms)이 놓는다.
그래서 ms 상한은 280이다: 감시기는 전투 gameplay를 벗어난 뒤 0.3초 안에 놓이기를 요구하고, 이 상한이면 기한만으로도 지킨다.

블랙보드 bb['fire_hold'] {'active': 누르는 중, 'key': 키, 't0_ns': 누름 시작, 'ms': 누름 기한, 'owner': 시작한 교전 잎의 id(빨강 발사면 None),
'end_ns': 마지막 누름(누름 또는 단발 탭)이 끝난 시각(gap_ms를 여기서 센다)}. 카드에 절이 없으면 쓰지 않는다.
카드 mission.combat.fire_hold {"ms": 270(100..280, 틀리면 270), "gap_ms": 150(양수), "note"}. 절을 지우면 단발 탭 동작 그대로다.
"""
from __future__ import annotations

import math
from numbers import Real
from typing import Any, Optional

from agent.contracts import MAX_MOVE, Intent, Status
from agent.runtime.leaves import _send_look, look_units
from agent.runtime.mission_gate import trigger_block

FAILURE = Status.FAILURE

DEFAULT_HOLD_MS = 270
MIN_HOLD_MS, MAX_FIRE_HOLD_MS = 100, 280              # 감시기(input_watchdog)의 이탈 뒤 0.3초 놓기 아래(한 번 한도 500 ms)
DEFAULT_GAP_MS = 150
MAX_RECOIL_DEG_PER_S = 40.0
RECOIL_STEP_MIN_S = 0.05
RECOIL_STEP_MAX_S = 0.15


def recoil_deg_per_s(section: Any) -> float:
    """Optional downward recoil counter-pitch rate (deg/s) during active fire_hold. 0.0 when absent."""
    clause = section.get('fire_hold') if isinstance(section, dict) else None
    if not isinstance(clause, dict):
        return 0.0
    val = clause.get('recoil_deg_per_s')
    if not _finite(val) or val <= 0 or val > MAX_RECOIL_DEG_PER_S:
        return 0.0
    return float(val)


def _finite(v: Any) -> bool:
    return isinstance(v, Real) and not isinstance(v, bool) and math.isfinite(v)


def fire_hold_clause(section: Any) -> Optional[dict]:
    """mission.combat 절의 fire_hold {'ms', 'gap_ms'}(빠지거나 틀린 수치는 기본값). 절이 없거나 객체가 아니면 None."""
    clause = section.get('fire_hold') if isinstance(section, dict) else None
    if not isinstance(clause, dict):
        return None
    ms = clause.get('ms', DEFAULT_HOLD_MS)
    if not _finite(ms) or not MIN_HOLD_MS <= ms <= MAX_FIRE_HOLD_MS:
        ms = DEFAULT_HOLD_MS
    gap = clause.get('gap_ms', DEFAULT_GAP_MS)
    if not _finite(gap) or gap <= 0:
        gap = DEFAULT_GAP_MS
    return {'ms': int(ms), 'gap_ms': float(gap)}


# ---------------------------------------------------------------- 상태

def _state(ctx) -> dict:
    bb = getattr(ctx, 'bb', None)
    state = bb.get('fire_hold') if bb is not None else None
    return state if isinstance(state, dict) else {}


def pressing(ctx) -> bool:
    """우리 누름이 아직 끝나지 않았다(놓았다고 기록하기 전)."""
    return _state(ctx).get('active') is True


def since_end_ms(ctx) -> Optional[float]:
    """마지막 누름이 끝난 뒤 지난 ms(아직 안 끝났을 탭이면 음수). 누른 적이 없으면 None."""
    end = _state(ctx).get('end_ns')
    return (ctx.now_ns - end) / 1e6 if _finite(end) else None


def note_tap(ctx, ms: int) -> None:
    """단발 탭도 누름이다: 끝나는 시각을 적어 gap_ms를 그 뒤부터 센다."""
    ctx.bb.set('fire_hold', dict(_state(ctx), active=False, end_ns=ctx.now_ns + int(ms * 1_000_000)))


def start_hold(ctx, key: str, ms: int, owner: Optional[int]) -> bool:
    """발사 키 누름을 한 번 보낸다. 거절되면 False(상태 그대로)."""
    if not ctx.actuator.send(Intent('hold', key=key, ms=ms, tag='fire')):
        return False
    ctx.bb.set('fire_hold', {'active': True, 'key': key, 't0_ns': ctx.now_ns, 'ms': ms, 'owner': owner, 'end_ns': None})
    return True


def release_hold(ctx, reason: str) -> bool:
    """누르는 중이면 놓고 사건 fire_hold{ms, reason}를 낸다. 누르는 중이 아니면 False."""
    if not pressing(ctx):
        return False
    state = _state(ctx)
    ctx.actuator.send(Intent('release', key=state['key'], tag='fire'))
    end = min(ctx.now_ns, state['t0_ns'] + state['ms'] * 1_000_000)   # 기한이 지났으면 구동기가 그때 놓았다
    ctx.bb.set('fire_hold', dict(state, active=False, end_ns=end))
    last = ctx.bb.get('combat_fire_ns')
    ctx.bb.set('combat_fire_ns', max(last, end) if _finite(last) else end)
    ctx.emit('bt', 'fire_hold', {'ms': int((end - state['t0_ns']) / 1e6), 'reason': reason})
    return True


def _stop_reason(ctx, state: dict) -> Optional[str]:
    """지금 놓아야 하는 이유(모듈 설명의 순서). 계속 눌러도 되면 None."""
    from agent.runtime.mission_combat import _ammo_empty, _ammo_reloading, _hp_dead, _in_gameplay, _signals   # mission_combat이 이 모듈을 가져온다
    signals = _signals(ctx)
    if signals.get('combat') is not True:
        return 'combat_off'
    if not _in_gameplay(ctx):
        return 'not_gameplay'
    if _hp_dead(ctx):
        return 'dead'
    if _ammo_empty(ctx) or _ammo_reloading(ctx):
        return 'ammo_empty'
    blocked = trigger_block(ctx)
    if blocked is not None:
        return blocked
    reticle = signals.get('reticle_state')
    if reticle == 'cyan':
        return 'cyan'
    if reticle != 'red':
        return 'unknown'
    if state['owner'] is not None and signals.get('enemy_seen') is not True and signals.get('enemy_chevron') is not True:
        return 'lost'
    if (ctx.now_ns - state['t0_ns']) / 1e6 >= state['ms']:
        return 'max'
    return None


# ---------------------------------------------------------------- 잎

def fire_hold_enabled(ctx) -> bool:
    """카드에 mission.combat.fire_hold 절이 있다."""
    card = ctx.services.get('card')
    mission_fn = getattr(card, 'mission', None)
    mission = mission_fn() if callable(mission_fn) else None
    return isinstance(mission, dict) and fire_hold_clause(mission.get('combat')) is not None


def _apply_hold_recoil(ctx, state: dict) -> None:
    """Apply smooth downward counter-pitch during an active red-reticle fire_hold burst.

    Intentionally NOT added to pitch_pending_units because it cancels upward weapon kick.
    """
    from agent.runtime.mission_combat import DEFAULT_PITCH_SCALE, _frame_fresh, _input_rest
    card = ctx.services.get('card')
    mission_fn = getattr(card, 'mission', None)
    mission = mission_fn() if callable(mission_fn) else None
    combat = mission.get('combat') if isinstance(mission, dict) else None
    rate = recoil_deg_per_s(combat)
    if rate <= 0.0 or _input_rest(ctx) or not _frame_fresh(ctx):
        return
    # v5.5: Apply online per-slot recoil EMA learned from residual _credit_recoil observations when present.
    bb = getattr(ctx, 'bb', None)
    if bb is not None:
        ema_map = bb.get('combat_recoil_ema')
        if isinstance(ema_map, dict):
            wstate = bb.get('combat_weapon')
            mstate = bb.get('combat_weapon_melee')
            slot_src = wstate if isinstance(wstate, dict) else (mstate if isinstance(mstate, dict) else {})
            if isinstance(wstate, dict) and isinstance(mstate, dict):
                wl = wstate.get('last_ns') or -1
                ml = mstate.get('last_ns') or -1
                slot_src = mstate if ml > wl else wstate
            slot = str(slot_src.get('slot', '1'))
            ema_val = ema_map.get(slot)
            if _finite(ema_val) and 2.5 <= float(ema_val) <= 20.0:
                rate = float(ema_val)
    last_ns = state.get('recoil_ns', state.get('t0_ns'))
    if not _finite(last_ns):
        return
    dt_s = (ctx.now_ns - last_ns) / 1e9
    if dt_s < RECOIL_STEP_MIN_S:
        return
    ps = combat.get('pitch_scale', DEFAULT_PITCH_SCALE) if isinstance(combat, dict) else DEFAULT_PITCH_SCALE
    pitch_scale = float(ps) if _finite(ps) and ps != 0 else DEFAULT_PITCH_SCALE
    dy = int(round(look_units(card, min(dt_s, RECOIL_STEP_MAX_S) * rate) * pitch_scale))
    dy = max(-MAX_MOVE, min(MAX_MOVE, dy))
    if dy == 0:
        return
    if _send_look(ctx, 0, dy):
        ctx.bb.set('fire_hold', dict(state, recoil_ns=ctx.now_ns))


def fire_hold_guard(ctx) -> Status:
    """누르는 중이면 놓을 이유를 보고 놓거나, 아니면 bb.combat_fire_ns를 지금으로 둔다. 늘 FAILURE(곁가지).
    opt-in ADS(mouse_right)가 켜져 있으면 매 틱 해제 가드도 함께 실행해 BT 가지 순서를 보존한다."""
    from agent.runtime.mission_ads import ads_active, ads_guard
    if ads_active(ctx):
        ads_guard(ctx)
    if not pressing(ctx):
        return FAILURE
    state = _state(ctx)
    reason = _stop_reason(ctx, state)
    if reason is None:
        ctx.bb.set('combat_fire_ns', ctx.now_ns)
        _apply_hold_recoil(ctx, state)
    else:
        release_hold(ctx, reason)
    return FAILURE


def register_firehold_leaves(registry: Any) -> None:
    registry.register_condition('fire_hold_enabled', fire_hold_enabled)
    registry.register_action('fire_hold_guard', fire_hold_guard, instant=True)
