"""입력 안전 문(카드 mission.safety_gate, 12-06 Head U12): 상호작용 안내 F와 발사를 위험한 때에 보내지 않는다.

62차 217.6초: 글자 없는 F 안내(press_prompt_cue)가 청록 F를 눌러 오토바이에 탔고, 219.9초부터 무기 없는 오토바이 위에서 조준선
'unknown'인 채 갈매기표 발사가 117발 나갔다.

  prompt_block(ctx)   안내 F를 막는 이유(mission_leaves의 두 안내 조건과 누를 때마다) 또는 None:
                      in_vehicle(확정 True) | combat(전투 신호) | after_combat(전투가 꺼진 뒤 after_combat_ms 안)
                      | threat(해골 enemy_seen·갈매기표 enemy_chevron을 지금 보거나 threat_ms 안에 봤다, 마름모 enemy_cover는 크기만
                      보는 신호라 새 관측 confirm번 잇따라야 본 것으로 친다)
  cue_block(ctx)      글자 없는 F 안내(press_prompt_cue)만 더 막는다(U12b): prompt_block의 이유, 아니면 area_hostile(적대 구역 띠,
                      신호 area_hostile True 그 자체. None·False는 막지 않는다). 글자를 확인한 안내(press_prompt)는 그대로다.
  trigger_block(ctx)  방아쇠를 막는 이유 in_vehicle(확정 True) | holstered(weapon_drawn 확정 False) 또는 None(mission_firehold가
                      누름을 놓는다, 무기 꺼내기 탭은 in_vehicle만 막는다: 넣은 무기는 그 탭으로 꺼낸다)
  fire_block(ctx)     trigger_block 또는 reticle_unknown(전투 중 조준선이 'unknown'인 채 unknown_rest_ms를 넘었다. 'red'·'cyan'을
                      다시 읽거나 전투 신호가 True가 아니면 풀린다. 신호 reticle_state가 없는 카드는 걸리지 않는다).
                      mission_combat의 교전 잎 _fire(겨누기는 계속한다)와 조준선 빨강 발사가 본다.

신호 in_vehicle·weapon_drawn(bool|None)은 관측마다의 읽기라 여기서 확정한다: 새 관측(frame_id) confirm번 잇따라 같은 bool이면 확정하고,
다른 bool이 confirm번 잇따를 때까지 유지한다. None(키 없음 포함)·bool 아닌 값은 아무것도 확정하지 않고 연속을 끊는다. 확정값과 같은
읽기가 stale_ms 동안 하나도 없으면 확정을 버린다(낡은 True가 영영 막지 않게). 확정값이 없으면 F는 전투·위협 조건만 보고 발사는 막지 않는다.

MissionMonitor.update가 MissionGate.update를 불러 bb['safety_gate']를 쓴다(BT 틱보다 앞). 막는 이유(F, 발사, 글자 없는 F)가 바뀔 때만 사건
safety_gate를 낸다(src mission, cue는 글자 없는 안내를 막는 이유). 카드에 절이 없으면 bb 키도 사건도 없고 네 함수는 늘 None이다.
카드 mission.safety_gate {"after_combat_ms": 10000, "threat_ms": 2000, "confirm": 2, "stale_ms": 5000, "unknown_rest_ms": 3000, "note"}.
"""
from __future__ import annotations

import math
from numbers import Real
from typing import Any, Mapping, Optional

from agent.contracts import Emit

DEFAULTS = {'after_combat_ms': 10000, 'threat_ms': 2000, 'confirm': 2, 'stale_ms': 5000, 'unknown_rest_ms': 3000}
THREAT_SIGNALS = ('enemy_seen', 'enemy_chevron')                   # 해골, 고립 갈매기표: 한 관측으로 친다
COVER_SIGNAL = 'enemy_cover'                                       # 마름모: confirm번 잇따라야 친다
CONFIRMED = ('in_vehicle', 'weapon_drawn')
BB_KEY = 'safety_gate'


def _finite(v: Any) -> bool:
    return isinstance(v, Real) and not isinstance(v, bool) and math.isfinite(v)


def gate_clause(mission: Any) -> Optional[dict]:
    """mission.safety_gate 절(빠지거나 틀린 수치는 기본값). 절이 없거나 객체가 아니면 None."""
    clause = mission.get('safety_gate') if isinstance(mission, Mapping) else None
    if not isinstance(clause, Mapping):
        return None
    out = {}
    for name, default in DEFAULTS.items():
        v = clause.get(name, default)
        out[name] = v if _finite(v) and v > 0 else default
    return out


def _signals(snap: Any) -> Mapping:
    signals = getattr(snap.get('obs'), 'signals', None)
    return signals if isinstance(signals, Mapping) else {}


def _within(t_ns: Any, now_ns: int, ms: float) -> bool:
    return _finite(t_ns) and (now_ns - t_ns) / 1e6 <= ms


def _confirmed(state: Mapping, name: str, now_ns: int) -> Optional[bool]:
    """확정값. 없거나 기한(until)이 지났으면 None."""
    until = state.get(f'{name}_until_ns')
    return state.get(name) if _finite(until) and now_ns <= until else None


def _prompt_reason(spec: dict, state: Mapping, signals: Mapping, now_ns: int) -> Optional[str]:
    if _confirmed(state, 'in_vehicle', now_ns) is True:
        return 'in_vehicle'
    if signals.get('combat') or state.get('combat'):
        return 'combat'
    if _within(state.get('combat_end_ns'), now_ns, spec['after_combat_ms']):
        return 'after_combat'
    if (any(signals.get(k) is True for k in THREAT_SIGNALS)
            or _within(state.get('threat_ns'), now_ns, spec['threat_ms'])):
        return 'threat'
    return None


def _cue_reason(spec: dict, state: Mapping, signals: Mapping, now_ns: int) -> Optional[str]:
    reason = _prompt_reason(spec, state, signals, now_ns)
    if reason is None and signals.get('area_hostile') is True:
        return 'area_hostile'
    return reason


def _trigger_reason(state: Mapping, now_ns: int) -> Optional[str]:
    if _confirmed(state, 'in_vehicle', now_ns) is True:
        return 'in_vehicle'
    if _confirmed(state, 'weapon_drawn', now_ns) is False:
        return 'holstered'
    return None


_NON_RANGED_CLASSES = frozenset({'melee', 'knife', 'blade', 'blunt', 'fists', 'unarmed'})


def _confirmed_empty_melee(ctx, signals: Mapping) -> bool:
    """v5.31 C2: True in subgoal mode when ammo is empty and this combat episode confirmed a melee fallback slot."""
    svcs = getattr(ctx, 'services', None)
    if not (isinstance(svcs, Mapping) and svcs.get('subgoal_monitor') is not None):
        return False
    bb = getattr(ctx, 'bb', None)
    if bb is None or bb.get('ammo_empty') is not True:
        return False
    if signals.get('ammo_mag') is not None or signals.get('ammo_reserve') is not None:
        return False
    wcls = signals.get('weapon_class')
    if isinstance(wcls, str):
        wl = wcls.strip().lower()
        if wl and wl != 'unknown' and wl not in _NON_RANGED_CLASSES:
            return False
    since = bb.get('combat_since_ns')
    mem = bb.get('_weapon_empty_melee')
    if not (isinstance(mem, Mapping) and mem.get('confirmed') is True and _finite(since) and mem.get('episode') == int(since)):
        return False
    cw = bb.get('combat_weapon')
    if isinstance(cw, Mapping) and cw.get('episode') == int(since) and cw.get('slot') is not None:
        if cw.get('slot') != mem.get('slot'):
            return False
    return True


def _fire_reason(spec: dict, state: Mapping, signals: Mapping, now_ns: int, *, melee_remembered: bool = False) -> Optional[str]:
    reason = _trigger_reason(state, now_ns)
    if reason is not None:
        return reason
    wcls = signals.get('weapon_class')
    if (isinstance(wcls, str) and wcls.strip().lower() in _NON_RANGED_CLASSES
            and signals.get('weapon_drawn') is True):
        return None
    if melee_remembered:
        return None
    since = state.get('unknown_since_ns')
    if (_finite(since) and (now_ns - since) / 1e6 > spec['unknown_rest_ms']
            and signals.get('reticle_state') not in ('red', 'cyan')):
        return 'reticle_unknown'
    return None


# ---------------------------------------------------------------- 잎이 부르는 문

def _context(ctx) -> Optional[tuple[dict, Mapping]]:
    """(카드 절, bb 상태). 카드에 절이 없으면 None."""
    getter = getattr(ctx.services.get('card'), 'mission', None)
    spec = gate_clause(getter() if callable(getter) else None)
    if spec is None:
        return None
    state = ctx.bb.get(BB_KEY)
    return spec, state if isinstance(state, Mapping) else {}


def prompt_block(ctx) -> Optional[str]:
    """안내 F를 지금 보내면 안 되는 이유(모듈 설명). 보내도 되면 None."""
    found = _context(ctx)
    return None if found is None else _prompt_reason(found[0], found[1], _signals(ctx.snap), ctx.now_ns)


def cue_block(ctx) -> Optional[str]:
    """글자 없는 F 안내를 지금 보내면 안 되는 이유(prompt_block의 이유 또는 area_hostile). 보내도 되면 None."""
    found = _context(ctx)
    return None if found is None else _cue_reason(found[0], found[1], _signals(ctx.snap), ctx.now_ns)


def trigger_block(ctx) -> Optional[str]:
    """차에 탔거나(in_vehicle) 무기를 넣어(holstered) 방아쇠를 당기면 안 되는 이유. 아니면 None."""
    found = _context(ctx)
    return None if found is None else _trigger_reason(found[1], ctx.now_ns)


def fire_block(ctx) -> Optional[str]:
    """발사를 쉬어야 하는 이유: trigger_block 또는 reticle_unknown. 아니면 None."""
    found = _context(ctx)
    if found is None:
        return None
    sigs = _signals(ctx.snap)
    return _fire_reason(found[0], found[1], sigs, ctx.now_ns, melee_remembered=_confirmed_empty_melee(ctx, sigs))


# ---------------------------------------------------------------- 상태(틱 스레드)

class MissionGate:
    """관측에서 전투·위협·조준선·차량·무기 상태를 모아 bb['safety_gate']에 쓴다."""

    def __init__(self, spec: dict) -> None:
        self._spec = spec
        self._combat = False
        self._combat_end_ns: Optional[int] = None
        self._threat_ns: Optional[int] = None
        self._unknown_since_ns: Optional[int] = None
        self._frame: Any = None                                # 차량·무기·마름모 읽기를 마지막으로 센 frame_id
        self._cover_run = 0                                    # 마름모를 잇따라 본 새 관측 수
        self._tracks = {name: {'value': None, 'cand': None, 'run': 0, 'seen_ns': 0} for name in CONFIRMED}
        self._blocks = ('', '', '')                            # 앞에 낸 (F, 발사, 글자 없는 F) 막는 이유

    def update(self, snap: Mapping[str, Any], now_ns: int, bb, emit: Emit) -> None:
        signals = _signals(snap)
        combat = signals.get('combat')
        if combat is True:
            self._combat = True
        elif combat is False and self._combat:
            self._combat = False
            self._combat_end_ns = now_ns
        if any(signals.get(k) is True for k in THREAT_SIGNALS):
            self._threat_ns = now_ns
        reticle = signals.get('reticle_state')
        if combat is not True or reticle in ('red', 'cyan'):
            self._unknown_since_ns = None
        elif reticle == 'unknown' and self._unknown_since_ns is None:
            self._unknown_since_ns = now_ns
        self._update_confirmed(snap.get('obs'), signals, now_ns)
        if self._cover_run >= self._spec['confirm'] and signals.get(COVER_SIGNAL) is True:
            self._threat_ns = now_ns
        state = {'combat': self._combat, 'combat_end_ns': self._combat_end_ns, 'threat_ns': self._threat_ns,
                 'unknown_since_ns': self._unknown_since_ns}
        for name, track in self._tracks.items():
            state[name] = track['value']
            state[f'{name}_until_ns'] = (None if track['value'] is None
                                         else track['seen_ns'] + int(self._spec['stale_ms'] * 1_000_000))
        bb.set(BB_KEY, state)
        blocks = (_prompt_reason(self._spec, state, signals, now_ns) or '',
                  _fire_reason(self._spec, state, signals, now_ns) or '',
                  _cue_reason(self._spec, state, signals, now_ns) or '')
        if blocks != self._blocks:
            self._blocks = blocks
            emit('mission', 'safety_gate', {'prompt': blocks[0], 'fire': blocks[1], 'cue': blocks[2],
                                            'in_vehicle': state['in_vehicle'], 'weapon_drawn': state['weapon_drawn']})

    def _update_confirmed(self, obs, signals: Mapping, now_ns: int) -> None:
        for track in self._tracks.values():                   # 확정값을 받쳐 주는 읽기가 오래 없으면 버린다
            if track['value'] is not None and (now_ns - track['seen_ns']) / 1e6 > self._spec['stale_ms']:
                track.update(value=None, cand=None, run=0)
        frame_id = getattr(obs, 'frame_id', None)
        if not isinstance(frame_id, int) or isinstance(frame_id, bool) or frame_id == self._frame:
            return
        self._frame = frame_id
        self._cover_run = self._cover_run + 1 if signals.get(COVER_SIGNAL) is True else 0
        for name, track in self._tracks.items():
            read = signals.get(name)
            if not isinstance(read, bool):
                track.update(cand=None, run=0)
                continue
            track['run'] = track['run'] + 1 if read is track['cand'] else 1
            track['cand'] = read
            if track['run'] >= self._spec['confirm']:
                track['value'] = read
            if read is track['value']:
                track['seen_ns'] = now_ns
