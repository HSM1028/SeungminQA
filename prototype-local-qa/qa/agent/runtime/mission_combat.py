"""전투 중 화면의 적(해골 표시)을 겨눠 쏘는 BT 잎.

  조건  enemy_engageable
  행동  engage_enemy(지속형)

지각이 내는 신호(snap['obs'].signals의 combat, enemy_seen, enemy_yaw, enemy_pitch, enemy_count)를 읽는다.
설정은 카드의 mission.combat 절에서만 읽고, 카드에 mission.combat·perception.enemy_marker·perception.combat 가운데 하나라도
없으면(또는 fire_key가 마우스 버튼이 아니면) 조건은 거짓, 행동은 FAILURE이며 아무 입력도 보내지 않는다.

안전 규칙: 발사(fire_key)는 obs.signals.combat이 **True 그 자체**이고 게임 화면(믿음 부류와 관측 부류가 gameplay,
bb.forbidden 아님)일 때만 보낸다. 그 밖에는 어떤 경우에도 쏘지 않는다. 이동 키는 누르지 않는다(걷기는 다른 잎이 한다).
같은 관측에서 돌기와 발사를 함께 하지 않는다.

블랙보드(engage_enemy만 쓴다):
  bb['combat_engage'] {'last_seen_ns': int|None, 'yield_until_ns': int|None, 'shots': int, 'reason': str}
사건: engage_start{yaw, pitch, count}, engage_end{ms, shots, reason}(reason: budget|lost|combat_off|refused|halted).
"""
from __future__ import annotations

import math
from numbers import Real
from typing import Any, Optional

from agent.bt.registry import Registry
from agent.contracts import MAX_MOVE, MOUSE_KEYS, Intent, Status, resolve
from agent.runtime.leaves import _send_look, look_units
from agent.runtime.mission_steer import LOOK_SETTLE_MS

SUCCESS, FAILURE, RUNNING = Status.SUCCESS, Status.FAILURE, Status.RUNNING

DEFAULT_FIRE_MS = 80
DEFAULT_FIRE_INTERVAL_MS = 250
DEFAULT_ALIGN_DEG = 2.0
DEFAULT_TURN_GAIN = 0.7
DEFAULT_PITCH_SCALE = 1.0
DEFAULT_MAX_PITCH_DEG = 20.0
DEFAULT_ENGAGE_MS = 1500
DEFAULT_YIELD_MS = 2500
DEFAULT_LOST_MS = 500
MIN_TAP_MS, MAX_TAP_MS = 20, 6000


# ---------------------------------------------------------------- 도우미

def _finite(v: Any) -> bool:
    return isinstance(v, Real) and not isinstance(v, bool) and math.isfinite(v)


def _pos(section: dict, name: str, default: float) -> float:
    """양수만 받는다. 없거나 양수가 아니면 기본값."""
    v = section.get(name, default)
    return float(v) if _finite(v) and v > 0 else float(default)


def _signals(ctx) -> dict:
    sig = getattr(ctx.snap.get('obs'), 'signals', None)
    return sig if isinstance(sig, dict) else {}


def _config(ctx) -> Optional[dict]:
    """전투 설정. 카드의 mission.combat·perception.enemy_marker·perception.combat이 모두 있고 fire_key가 마우스 버튼일 때만."""
    card = ctx.services.get('card')
    mission_fn = getattr(card, 'mission', None)
    mission = mission_fn() if callable(mission_fn) else None
    section = mission.get('combat') if isinstance(mission, dict) else None
    if not isinstance(section, dict):
        return None
    for getter in ('enemy_marker', 'combat_hud'):
        fn = getattr(card, getter, None)
        if not callable(fn) or fn() is None:
            return None
    fire_key = section.get('fire_key')
    if not isinstance(fire_key, str) or fire_key not in MOUSE_KEYS:
        return None
    fire_ms = section.get('fire_ms', DEFAULT_FIRE_MS)
    if not _finite(fire_ms) or not MIN_TAP_MS <= fire_ms <= MAX_TAP_MS:
        fire_ms = DEFAULT_FIRE_MS
    pitch_scale = section.get('pitch_scale', DEFAULT_PITCH_SCALE)
    if not _finite(pitch_scale) or pitch_scale == 0:
        pitch_scale = DEFAULT_PITCH_SCALE
    return {
        'fire_key': fire_key,
        'fire_ms': int(fire_ms),
        'fire_interval_ms': _pos(section, 'fire_interval_ms', DEFAULT_FIRE_INTERVAL_MS),
        'align_deg': _pos(section, 'align_deg', DEFAULT_ALIGN_DEG),
        'turn_gain': _pos(section, 'turn_gain', DEFAULT_TURN_GAIN),
        'pitch_scale': float(pitch_scale),
        'max_pitch_deg': _pos(section, 'max_pitch_deg', DEFAULT_MAX_PITCH_DEG),
        'engage_ms': _pos(section, 'engage_ms', DEFAULT_ENGAGE_MS),
        'yield_ms': _pos(section, 'yield_ms', DEFAULT_YIELD_MS),
        'lost_ms': _pos(section, 'lost_ms', DEFAULT_LOST_MS),
    }


def _in_gameplay(ctx) -> bool:
    """게임 화면이다: 믿음 부류와 관측 부류가 gameplay이고 bb.forbidden이 아니다. 하나라도 모르면 거짓."""
    if resolve(ctx.snap, 'belief.state_class') != 'gameplay':
        return False
    bb = getattr(ctx, 'bb', None)
    if (bb is not None and bb.get('forbidden')) or ctx.snap.get('forbidden'):
        return False
    obs = ctx.snap.get('obs')
    if obs is None:
        return False
    card = ctx.services.get('card')
    state_class = getattr(card, 'state_class', None)
    observed = state_class(obs.state) if callable(state_class) else obs.state
    return observed == 'gameplay'


def _can_fire(ctx) -> bool:
    """발사해도 되는 상황: 신호 combat이 True 그 자체이고 게임 화면이다."""
    return _signals(ctx).get('combat') is True and _in_gameplay(ctx)


def _state(ctx) -> dict:
    state = getattr(ctx, 'bb', None) and ctx.bb.get('combat_engage')
    return state if isinstance(state, dict) else {}


def _deg(v: Any) -> float:
    return float(v) if _finite(v) else 0.0


# ---------------------------------------------------------------- 조건

def enemy_engageable(ctx) -> bool:
    """지금 적을 겨누고 쏠 만하다: 설정이 다 있고, 전투 중이고(combat is True), 게임 화면이고, 양보 시간이 지났고,
    적이 보이거나 lost_ms 안에 보았다."""
    cfg = _config(ctx)
    if cfg is None or not _can_fire(ctx):
        return False
    state = _state(ctx)
    until = state.get('yield_until_ns')
    if _finite(until) and ctx.now_ns < until:
        return False
    if _signals(ctx).get('enemy_seen') is True:
        return True
    seen = state.get('last_seen_ns')
    return _finite(seen) and (ctx.now_ns - seen) / 1e6 <= cfg['lost_ms']


# ---------------------------------------------------------------- 지속형 행동

class EngageEnemy:
    """전투 중 적을 겨눠 쏜다. 지속형이다.

    tick마다 1. 발사 조건(combat is True, 게임 화면)이 아니면 끝(combat_off, FAILURE).
    2. 시작한 지 engage_ms 이상이면 끝(budget, SUCCESS).
    3. 새 관측(frame_id가 바뀜)이고 t_ns > last_look_ns + LOOK_SETTLE_MS(모르면 지난 것으로 본다)일 때만 판단한다.
       적이 보이면 last_seen을 갱신하고, |yaw|·|pitch|가 모두 align_deg 이내면 간격이 지났을 때 fire_key를 fire_ms 탭한다
       (간격 전이면 기다린다). 아니면 시점을 한 번 돌린다(세로 누적은 ±max_pitch_deg로 자른다). 한 관측에 하나만 한다.
    4. 적이 lost_ms 넘게 안 보이면 끝(lost, SUCCESS). 입력 보내기가 거절되면 끝(refused, FAILURE).
    끝·halt 때 쏜 적이 있으면 fire_key를 떼고, 게임 화면이면 누적 세로 회전을 되돌리고, now + yield_ms까지 양보 시간을 두고,
    engage_end를 낸다. 한 번 끝난 인스턴스는 더 보내지 않는다.
    """

    def __init__(self) -> None:
        self._reset()

    def _reset(self) -> None:
        self._cfg: Optional[dict] = None
        self._active = False                          # 시작했고 아직 끝나지 않았다
        self._result = FAILURE
        self._t0 = 0
        self._last_frame_id: Optional[int] = None
        self._last_seen: Optional[int] = None
        self._last_fire_ns: Optional[int] = None
        self._shots = 0
        self._pressed = False                         # 발사 키를 보냈다(release할 때만 지운다)
        self._pitch_deg = 0.0                         # 이 교전이 누적한 세로 회전(각도, 자르기용)
        self._pitch_units = 0                         # 이 교전이 보낸 세로 이동의 합(단위, 되돌리기용)

    def start(self, ctx) -> None:
        self._reset()
        cfg = _config(ctx)
        if cfg is None:
            return
        self._cfg = cfg
        self._active = True
        self._t0 = ctx.now_ns
        signals = _signals(ctx)
        prior = _state(ctx).get('last_seen_ns')
        self._last_seen = ctx.now_ns if signals.get('enemy_seen') is True else (prior if _finite(prior) else ctx.now_ns)
        self._publish(ctx, '')
        count = signals.get('enemy_count')
        ctx.emit('bt', 'engage_start', {'yaw': _deg(signals.get('enemy_yaw')), 'pitch': _deg(signals.get('enemy_pitch')),
                                        'count': int(count) if _finite(count) else 0})

    def tick(self, ctx) -> Status:
        if not self._active:
            return self._result
        if not _can_fire(ctx):
            return self._finish(ctx, 'combat_off', FAILURE)
        cfg = self._cfg
        if (ctx.now_ns - self._t0) / 1e6 >= cfg['engage_ms']:
            return self._finish(ctx, 'budget', SUCCESS)
        obs = ctx.snap.get('obs')
        if obs is not None and obs.frame_id != self._last_frame_id:
            self._last_frame_id = obs.frame_id
            if not self._before_last_look(ctx, obs):
                if not self._judge(ctx, _signals(ctx)):
                    return self._finish(ctx, 'refused', FAILURE)
        if (ctx.now_ns - self._last_seen) / 1e6 > cfg['lost_ms']:
            return self._finish(ctx, 'lost', SUCCESS)
        return RUNNING

    def halt(self, ctx) -> None:
        if self._active:
            self._finish(ctx, 'halted', FAILURE)

    @staticmethod
    def _before_last_look(ctx, obs) -> bool:
        """관측 프레임이 마지막 시점 이동 + LOOK_SETTLE_MS보다 앞이다. 마지막 시점 이동 시각을 모르면 거짓."""
        looked = getattr(ctx.actuator, 'last_look_ns', None)
        t_ns = getattr(obs, 't_ns', None)
        if not isinstance(looked, (int, float)) or not isinstance(t_ns, (int, float)):
            return False
        return t_ns <= looked + LOOK_SETTLE_MS * 1_000_000

    def _judge(self, ctx, signals) -> bool:
        """새로 가라앉은 관측 하나로 쏘거나 돈다(둘 중 하나만). 입력이 거절되면 False."""
        yaw, pitch = signals.get('enemy_yaw'), signals.get('enemy_pitch')
        if signals.get('enemy_seen') is not True or not _finite(yaw) or not _finite(pitch):
            return True
        cfg = self._cfg
        self._last_seen = ctx.now_ns
        self._publish(ctx, '')
        if abs(yaw) <= cfg['align_deg'] and abs(pitch) <= cfg['align_deg']:
            return self._fire(ctx)
        return self._turn(ctx, yaw, pitch)

    def _fire(self, ctx) -> bool:
        cfg = self._cfg
        if (self._last_fire_ns is not None
                and (ctx.now_ns - self._last_fire_ns) / 1e6 < cfg['fire_interval_ms']):
            return True
        self._pressed = True
        if not ctx.actuator.send(Intent('tap', key=cfg['fire_key'], ms=cfg['fire_ms'], tag='fire')):
            return False
        self._last_fire_ns = ctx.now_ns
        self._shots += 1
        self._publish(ctx, '')
        return True

    def _turn(self, ctx, yaw: float, pitch: float) -> bool:
        cfg, card = self._cfg, ctx.services['card']
        limit = cfg['max_pitch_deg']
        target = max(-limit, min(limit, self._pitch_deg + pitch * cfg['turn_gain']))
        dx = look_units(card, yaw * cfg['turn_gain'])
        dy = int(round(look_units(card, target - self._pitch_deg) * cfg['pitch_scale']))
        dy = max(-MAX_MOVE, min(MAX_MOVE, dy))
        if dx == 0 and dy == 0:
            return True
        if not _send_look(ctx, dx, dy):
            return False
        self._pitch_deg = target
        self._pitch_units += dy
        return True

    def _undo_pitch(self, ctx) -> None:
        """누적한 세로 회전을 되돌린다. 게임 화면이 아니면 보내지 않는다."""
        left = self._pitch_units
        if left == 0 or not _in_gameplay(ctx):
            return
        while left != 0:
            step = max(-MAX_MOVE, min(MAX_MOVE, -left))
            if not ctx.actuator.send(Intent('move', dx=0, dy=step, tag='look')):
                return
            left += step

    def _finish(self, ctx, reason: str, status: Status) -> Status:
        cfg = self._cfg
        self._active = False
        self._result = status
        if self._pressed:
            ctx.actuator.send(Intent('release', key=cfg['fire_key'], tag='fire'))
            self._pressed = False
        self._undo_pitch(ctx)
        self._publish(ctx, reason, yield_until_ns=ctx.now_ns + int(cfg['yield_ms'] * 1_000_000))
        ctx.emit('bt', 'engage_end', {'ms': int((ctx.now_ns - self._t0) / 1e6), 'shots': self._shots, 'reason': reason})
        return status

    def _publish(self, ctx, reason: str, yield_until_ns: Optional[int] = None) -> None:
        bb = getattr(ctx, 'bb', None)
        if bb is None:
            return
        if yield_until_ns is None:
            prior = _state(ctx).get('yield_until_ns')
            yield_until_ns = prior if _finite(prior) else None
        bb.set('combat_engage', {'last_seen_ns': self._last_seen, 'yield_until_ns': yield_until_ns,
                                 'shots': self._shots, 'reason': reason})


def register_combat_leaves(registry: Registry) -> None:
    registry.register_condition('enemy_engageable', enemy_engageable)
    registry.register_action('engage_enemy', EngageEnemy)
