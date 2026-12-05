"""위협 대응 제어기 BT 어댑터(카드 mission.threat, 12-06 설계 control_design_1206 §3).

  조건  threat_active
  행동  threat_control(지속형)
  훅    threat_branches(card, branches): task_mission의 시점·이동·발사 전투 가지(REPLACED)를 mission_threat 하나로 바꾼다

판단(트랙·중재기·발사 규칙)은 순수 코어 agent.control.threat가 하고, 이 모듈은 카드·블랙보드·입력과의 계약만 맡는다.

켜짐: 카드 mission.threat가 비어 있지 않은 객체이고, threat.check가 문제를 내지 않고, policy 'fight'이고, enabled가 True 그 자체. 환경 변수
QA_THREAT=1은 check를 통과한 절의 enabled를 True로 덮어쓴다. 그 밖에는 가지 목록이 같은 객체 그대로이고 조건은 거짓이다.

발사 근거는 조준선 빨강 2연속(누르고 있기)과 정렬된 게임 적 표시 enemy_seen 해골(탭)뿐이다. 갈매기표·엄폐 표시·탐지기 박스는 hostile=False로
조준·찾기에만 쓴다. 발사 문(§3.7 1~11)은 mission_combat·mission_gate·mission_firehold의 도우미를 다시 불러 Inputs.hold_ok·tap_ok로 주고,
코어가 달라고 해도 그 값이 거짓이면 보내지 않는다. 탭 간격(10)은 탭에만, 누름 간격(9)은 누름에만 건다(기존 동작).
누름은 owner=None이라 mission_fire_hold(fire_hold_guard)가 놓기 안전망이다.

블랙보드:
  bb['threat_ctrl'] {'running', 'episode', 'mode', 'track_id', 'strafe', 'shots', 'pitch_units', 'ok_ns'(마지막 gameplay 틱)}
  기존 계약: combat_pitch_owner·combat_pitch_refund(거절 환불), combat_pitch_sent, combat_engage.pitch_pending_units(못 되돌린 세로),
  combat_hit_turn(맞은 쪽 찾기 돌기), combat_fire_ns, combat_cyan_lock, fire_hold.
입력이 거절돼도 FAILURE를 내지 않는다(뒤의 마커·경로 가지가 전투 중에 걷지 않게): REJECT_BACKOFF_MS 동안 쉰다.
사건: ctrl_start{policy}, ctrl_end{ms, reason, shots, tracks, drops}, ctrl_fire{mode, why, streak, yaw, pitch}, 그 밖의 ctrl_*는 코어가 준다.
"""
from __future__ import annotations

import math
import os
import sys
from collections import deque
from typing import Any, Mapping, Optional

from agent.contracts import MAX_MOVE, Intent, Status, resolve
from agent.control import threat
from agent.perception.depth import depth_cues
from agent.perception.vocab import read as _read
from agent.runtime.leaves import DEFAULT_LOOK, _key, _send_look, look_units
from agent.runtime.mission_combat import (CYAN_HOLD_MS, GLITCH_CLASSES, _ammo_empty, _ammo_reloading, _can_fire, _can_steer,
                                          _chevron_armed, _chevron_target, _config, _cyan_blocked, _cyan_held, _cyan_locked, _finite, _frame_fresh,
                                          _hold_open, _hold_red, _hp_dead, _input_rest, _note_pitch, _pending, _red_unlocks,
                                          _reticle_red_n, _set_cyan_lock, _set_pending, _signals, _skull_target)
from agent.runtime.mission_crouch import stand_before_move
from agent.runtime.mission_firehold import note_tap, pressing, release_hold, start_hold
from agent.runtime.mission_gate import fire_block
from agent.runtime.mission_hitturn import DEFAULT_TARGET_MS, _gain as _hit_gain, _spec as _hit_spec, _turn_deg as _hit_turn_deg
from agent.runtime.mission_retreat import _body_yaw_deg, _episode, _spec as _retreat_spec, combat_on
from agent.runtime.trees import act, cond, guard, timeout

SUCCESS, FAILURE, RUNNING = Status.SUCCESS, Status.FAILURE, Status.RUNNING

ENV_ENABLE = 'QA_THREAT'
BB_KEY = 'threat_ctrl'
TAG = 'ctrl'
REPLACED = frozenset({'mission_combat_posture', 'mission_skill', 'mission_combat', 'mission_chevron', 'mission_reticle_red',
                      'mission_hit_turn', 'mission_hit_hold', 'mission_cover', 'mission_retreat', 'mission_relocate',
                      'mission_combat_hold'})
REJECT_BACKOFF_MS = 500                               # 보내기가 거절되면 이만큼 시점·이동·발사를 쉰다
THREAT_MS = 60_000                                    # 지속형 행동의 상한(BT I3). retreat.hold_max_ms 45초보다 길다. 지나면 다음 틱에 새로 시작한다
POSE_KEEP = 64                                         # (시각, 몸 yaw, 세로) 고리 버퍼: 10 Hz에서 3초쯤
FUSE_SIDE = 0.2                                        # 표시 점이 박스에 붙는 범위: 가로 ±0.2w,
FUSE_ABOVE, FUSE_BELOW = 0.6, 0.25                     # 세로는 박스 위 0.6h부터 박스 위쪽에서 0.25h까지(NOT_VERIFIED, 재생 V2)


# ---------------------------------------------------------------- 카드

def _mission(card) -> dict:
    fn = getattr(card, 'mission', None)
    mission = fn() if callable(fn) else None
    return mission if isinstance(mission, dict) else {}


def threat_clause(card) -> Optional[dict]:
    """mission.threat 절의 사본. card.mission()에 비어 있지 않은 절이 있으면 그것, 아니면(없거나 {}) card.data['mission']['threat'].
    둘 다 없으면 None. QA_THREAT=1이면 check를 통과한 절의 enabled를 True로 덮어쓴다."""
    spec = _mission(card).get('threat')
    if not isinstance(spec, dict) or not spec:
        data = getattr(card, 'data', None)
        raw = data.get('mission') if isinstance(data, dict) else None
        spec = raw.get('threat') if isinstance(raw, dict) else None
    if not isinstance(spec, dict) or not spec:
        return None
    spec = dict(spec)
    if os.environ.get(ENV_ENABLE) == '1' and not threat.check(spec):
        spec['enabled'] = True
    return spec


def _enabled(card) -> Optional[dict]:
    """켜진 절(enabled True, policy fight, check 문제 없음). 아니면 None."""
    spec = threat_clause(card)
    if spec is None or spec.get('enabled') is not True or spec.get('policy') != 'fight' or threat.check(spec):
        return None
    return spec


def _params(ctx, spec: dict, cfg: dict):
    """코어 값: mission.threat 절에 카드의 다른 절(조준 한도·화각·맞은 쪽 돌기)을 더한다."""
    values = {'align_deg': cfg['align_deg'], 'max_pitch_deg': cfg['max_pitch_deg']}
    if cfg['reticle_streak'] is not None:
        values['red_streak'] = cfg['reticle_streak']
    hfov = (ctx.services.get('card').enemy_marker() or {}).get('hfov_deg')
    if _finite(hfov) and hfov > 0:
        values['hfov_deg'] = float(hfov)
    hit = _hit_spec(ctx)
    if hit is not None:
        values.update(hit_min_deg=hit['min_deg'], hit_gain=hit['gain'], hit_behind_gain=hit['behind_gain'],
                      hit_gap_ms=hit['gap_ms'], seek_hold_ms=hit['hold_ms'], target_ms=hit['target_ms'])
    return threat.Params.from_spec(spec, **values)


def _per_degree(card) -> float:
    """1도당 마우스 단위. 카드 보정값이 없으면 look_units의 기본값과 같다."""
    look = (card.control('look') if card is not None else None) or {}
    v = look.get('units_per_degree')
    return float(v) if _finite(v) and v > 0 else DEFAULT_LOOK / 45


# ---------------------------------------------------------------- 진입 조건

def _glitch(ctx, cfg: dict) -> bool:
    """도는 제어기의 관측 부류 튐(mission_combat._glitch와 같은 규칙, ok_ns는 bb.threat_ctrl의 것)."""
    survive = cfg['survive']
    if survive is None or resolve(ctx.snap, 'belief.state_class') != 'gameplay':
        return False
    obs = ctx.snap.get('obs')
    if obs is None or ctx.bb.get('forbidden') or ctx.snap.get('forbidden'):
        return False
    state = ctx.bb.get(BB_KEY)
    if not isinstance(state, dict) or state.get('running') is not True:
        return False
    state_class = getattr(ctx.services.get('card'), 'state_class', None)
    observed = state_class(obs.state) if callable(state_class) else obs.state
    ok = state.get('ok_ns')
    return observed in GLITCH_CLASSES and _finite(ok) and 0 <= (ctx.now_ns - ok) / 1e6 <= survive['glitch_ms']


def _within_hold(ctx) -> bool:
    """카드에 mission.retreat이 있으면 combat_on(전투 유지, hold_max_ms). 튄 관측에서는 combat_on의 시각 문만 본다."""
    if 'retreat' not in _mission(ctx.services.get('card')):
        return True
    if _can_fire(ctx):
        return combat_on(ctx)
    spec = _retreat_spec(ctx)
    seen = ctx.bb.get('combat_seen_ns')
    return spec is not None and (not _finite(seen) or (ctx.now_ns - seen) / 1e6 < spec['hold_max_ms'])


def _block(ctx) -> Optional[str]:
    """threat_active가 거짓인 절 이름(위에서부터 처음 걸리는 것). 참이면 None. ctrl_end의 reason도 이 값이다."""
    if _enabled(ctx.services.get('card')) is None:
        return 'policy'
    cfg = _config(ctx)
    if cfg is None:
        return 'config'
    if _signals(ctx).get('combat') is not True:
        return 'combat_off'
    if _hp_dead(ctx):
        return 'dead'
    if not _can_fire(ctx) and not _glitch(ctx, cfg):
        return 'not_gameplay'
    return None if _within_hold(ctx) else 'hold_max'


def threat_active(ctx) -> bool:
    """제어기가 켜진 카드이고 전투 gameplay(튄 관측은 glitch_ms까지)이고 살아 있고 전투 유지 중이다."""
    return _block(ctx) is None


# ---------------------------------------------------------------- 관측 모으기

def _box(v: Any) -> Optional[tuple]:
    if not isinstance(v, (list, tuple)) or len(v) != 4 or not all(_finite(x) for x in v):
        return None
    return tuple(float(x) for x in v) if v[2] > v[0] and v[3] > v[1] else None


def _shift_box(box: Optional[tuple], dyaw: float, dpitch: float, hfov_deg: float) -> Optional[tuple]:
    """탐지 박스(화면 비율)를 몸이 돈 만큼 옮겨 지금 프레임의 화면 좌표로. 화면 밖 90도에 닿으면 박스를 버린다."""
    if box is None or (not dyaw and not dpitch):
        return box
    half = math.tan(math.radians(hfov_deg) / 2.0)
    out = []
    for i, v in enumerate(box):
        k = half if i % 2 == 0 else half * threat.ASPECT
        deg = math.degrees(math.atan((2.0 * v - 1.0) * k)) + (dyaw if i % 2 == 0 else dpitch)
        if abs(deg) >= 85.0:
            return None
        out.append((math.tan(math.radians(deg)) / k + 1.0) / 2.0)
    return tuple(out)


def _detections(signals: Mapping, obs, max_age_ms: float) -> tuple:
    """(탐지 시각, [(yaw, pitch, score, box)]). 신호 targets가 없거나 관측보다 max_age_ms 넘게 낡았으면 (None, [])."""
    targets = signals.get('targets')
    if not isinstance(targets, Mapping):
        return None, []
    t_ns, items = targets.get('t_ns'), targets.get('items')
    if not _finite(t_ns) or not isinstance(items, (list, tuple)) or (obs.t_ns - t_ns) / 1e6 > max_age_ms:
        return None, []
    out = []
    for item in items:
        if not isinstance(item, Mapping) or ('link' in item and not item['link']):   # 연관 안 된(민간인일 수 있는) 박스
            continue
        yaw, pitch, score = item.get('yaw_deg'), item.get('pitch_deg'), item.get('score')
        if _finite(yaw) and _finite(pitch):
            out.append((float(yaw), float(pitch), float(score) if _finite(score) else 0.0, _box(item.get('box'))))
    return t_ns, out


def _attach(signals: Mapping, x_name: str, y_name: str, dets: list, used: set) -> Optional[int]:
    """표시 점(화면 비율)이 붙는 탐지 박스의 번호. 여럿이면 가로 중심이 가장 가까운 것."""
    x, y = signals.get(x_name), signals.get(y_name)
    if not _finite(x) or not _finite(y) or x < 0 or y < 0:
        return None
    found = []
    for i, (_, _, _, box) in enumerate(dets):
        if i in used or box is None:
            continue
        x0, y0, x1, y1 = box
        w, h = x1 - x0, y1 - y0
        if x0 - FUSE_SIDE * w <= x <= x1 + FUSE_SIDE * w and y0 - FUSE_ABOVE * h <= y <= y0 + FUSE_BELOW * h:
            found.append((abs(x - (x0 + x1) / 2), i))
    return min(found)[1] if found else None


def _gather(ctx, dets: list) -> tuple:
    """(Seen 목록, 해골 Seen|None, HUD 표시 Seen 목록). hostile은 게임 적 표시 enemy_seen 해골만 True다.
    박스에 붙은 표시는 그 박스의 조준점(가슴)을 쓴다. 표시는 옛 키를 직접 읽는다(탐지기의 표준 target_*가 섞이지 않게)."""
    signals = _signals(ctx)
    seen, markers, used, skull = [], [], set(), None
    for target, src, x_name, y_name in ((_skull_target(ctx), 'marker', 'enemy_x', 'enemy_y'),
                                        (_chevron_target(ctx), 'weak', 'enemy_chevron_x', 'enemy_chevron_y')):
        if target is None:
            continue
        yaw, pitch, score, box = target[0], target[1], 1.0, None
        i = _attach(signals, x_name, y_name, dets, used)
        if i is not None:
            used.add(i)
            own = (yaw, pitch)
            yaw, pitch, score, box = dets[i]
            if src == 'weak' and _chevron_armed(ctx):
                yaw, pitch = own                       # 쏠 수 있는 갈매기표는 기존 U3처럼 표시의 조준점을 겨눈다
        hostile = src == 'marker' or _chevron_armed(ctx)   # 갈매기표는 기존 U3 문(체력·피격·해골 없음·연속 2)을 채울 때만
        mark = threat.Seen(yaw=yaw, pitch=pitch, src=src, hostile=hostile, score=score, box=box)
        skull = mark if src == 'marker' else skull
        markers.append(mark)
        seen.append(mark)
    seen += [threat.Seen(yaw=yaw, pitch=pitch, src='det', hostile=False, score=score, box=box)
             for i, (yaw, pitch, score, box) in enumerate(dets) if i not in used]
    occluded_yaw = _read(signals, 'target_occluded_yaw')
    if _read(signals, 'target_occluded') is True and _finite(occluded_yaw):
        seen.append(threat.Seen(yaw=float(occluded_yaw), pitch=None, src='occluded', hostile=False))
    return seen, skull, markers


def _red_streak(ctx, obs) -> int:
    streak = ctx.bb.get('reticle_red_streak')
    if (_signals(ctx).get('reticle_state') != 'red' or not isinstance(streak, dict) or streak.get('frame_id') != obs.frame_id
            or not _finite(streak.get('n'))):
        return 0
    return int(streak['n'])


def _hit(ctx) -> tuple:
    """(맞은 쪽 호 각|None, 바로 뒤인지). 문은 기존 맞은 쪽 돌기(mission_hitturn: 연속·간격·시점 안정·목표 문)를 그대로 쓴다."""
    spec = _hit_spec(ctx)
    deg = _hit_turn_deg(ctx, spec)
    return (None, False) if deg is None else (deg, bool(_hit_gain(ctx, spec)[0]))


def _target_recent(ctx) -> bool:
    """정면 대상(bb.combat_target_ns)을 hit_turn.target_ms 안에 봤다."""
    spec = _hit_spec(ctx)
    t_ns = ctx.bb.get('combat_target_ns')
    limit = spec['target_ms'] if spec is not None else DEFAULT_TARGET_MS
    return _finite(t_ns) and (ctx.now_ns - t_ns) / 1e6 < limit


def _may_fire(ctx) -> bool:
    """누름과 탭이 같이 보는 몸 쪽 문(§3.7 1~5)."""
    return (_can_fire(ctx) and _frame_fresh(ctx) and not _hp_dead(ctx) and not _ammo_empty(ctx) and not _ammo_reloading(ctx)
            and fire_block(ctx) is None)


# ---------------------------------------------------------------- 행동

class ThreatControl:
    """전투 중 시점·옆걸음·발사의 단일 주인. 지속형이고 도는 동안 늘 RUNNING이다.

    tick: 몸 자세를 고리 버퍼에 적고, 거절 환불을 흡수하고, 튄 관측이면 아무것도 보내지 않는다. 그 밖에는 Inputs를 만들어 코어를 한 번 돌리고
    Command를 시점(_send_look) → 옆걸음(hold 임대) → 발사 → 사건 순서로 옮긴다.
    halt: 옆걸음 키와 누름을 놓고, 세로 회전을 되돌리고(못 되돌리면 pitch_pending_units), ctrl_end를 낸다.
    """

    def __init__(self) -> None:
        self._reset()

    def _reset(self) -> None:
        self._active = False
        self._cfg: Optional[dict] = None
        self._params: Any = None                       # 코어 값(lag_ms·max_age_ms·strafe·lease_ms는 어댑터도 쓴다)
        self._core: Any = None
        self._t0 = 0
        self._ok_ns: Optional[int] = None
        self._upd = 1.0
        self._pitch_deg = 0.0                          # 수평에서 누적한 세로 회전(도, 아래 +)
        self._pitch_units = 0                          # 그 이동의 합(단위, 되돌리기용)
        self._poses: deque = deque(maxlen=POSE_KEEP)
        self._frame_id: Optional[int] = None
        self._rest_until: Optional[int] = None
        self._strafe: Optional[str] = None
        self._strafe_key: Optional[str] = None
        self._stood = False
        self._shots = 0
        self._last_fire_ns: Optional[int] = None
        self._cyan_lock = False                        # EngageEnemy의 청록 잠금(U5d·U5e)과 같다
        self._cyan_seen_ns: Optional[int] = None
        self._mode = 'idle'
        self._track_id: Optional[int] = None

    def start(self, ctx) -> None:
        self._reset()
        cfg, spec = _config(ctx), _enabled(ctx.services.get('card'))
        if cfg is None or spec is None:
            return
        self._cfg, self._params = cfg, _params(ctx, spec, cfg)
        self._core = threat.ThreatCore(self._params)
        self._active = True
        self._t0 = ctx.now_ns
        self._upd = _per_degree(ctx.services.get('card'))
        carried = _pending(ctx)                        # 앞에서 못 되돌린 세로 회전을 이어받는다
        if carried:
            self._pitch_units = carried
            self._pitch_deg = carried / (self._upd * cfg['pitch_scale'])
            _set_pending(ctx, 0)
        ctx.bb.set('combat_pitch_owner', id(self))
        self._mark(ctx)
        self._publish(ctx)
        ctx.emit('bt', 'ctrl_start', {'policy': spec['policy']})

    def tick(self, ctx) -> Status:
        if not self._active:
            return FAILURE
        self._absorb_refund(ctx)
        self._mark(ctx)
        obs = ctx.snap.get('obs')
        if obs is None or not _can_fire(ctx):          # 튄 관측: 아무것도 보내지 않고 기다린다
            return RUNNING
        self._ok_ns = ctx.now_ns
        inp = self._inputs(ctx, obs)
        self._frame_id = obs.frame_id
        cmd = self._core.step(inp)
        self._mode, self._track_id = cmd.mode, cmd.track_id
        self._apply(ctx, cmd, inp)
        self._publish(ctx)
        return RUNNING

    def halt(self, ctx) -> None:
        if not self._active:
            return
        reason = _block(ctx) or 'preempted'            # 상태를 바꾸기 전에 닫힌 절을 본다
        self._absorb_refund(ctx)
        self._active = False
        if ctx.bb.get('combat_pitch_owner') == id(self):
            ctx.bb.set('combat_pitch_owner', None)
        self._stop_strafe(ctx)
        release_hold(ctx, TAG)
        left = self._undo_pitch(ctx)
        if left:
            _set_pending(ctx, _pending(ctx) + left)
        self._pitch_units, self._pitch_deg = 0, 0.0
        self._mode, self._track_id = 'idle', None
        self._publish(ctx)
        stats = self._core.stats()
        ctx.emit('bt', 'ctrl_end', {'ms': int((ctx.now_ns - self._t0) / 1e6), 'reason': reason, 'shots': self._shots,
                                    'tracks': stats.get('tracks', 0), 'drops': stats.get('drops', 0)})

    # ------------------------------------------------------------ 상태

    def _publish(self, ctx) -> None:
        ctx.bb.set(BB_KEY, {'running': self._active, 'episode': _episode(ctx), 'mode': self._mode, 'track_id': self._track_id,
                            'strafe': self._strafe, 'shots': self._shots, 'pitch_units': self._pitch_units, 'ok_ns': self._ok_ns})

    def _mark(self, ctx) -> None:
        """(지금, 몸 yaw, 세로)를 고리 버퍼에 적는다. 틱마다, 그리고 시점을 보낸 뒤에."""
        self._poses.append((ctx.now_ns, _body_yaw_deg(ctx) or 0.0, self._pitch_deg))

    def _pose_at(self, t_ns) -> tuple:
        """시각 t_ns의 (몸 yaw, 세로). 버퍼보다 앞이면 가장 오래된 것."""
        for t, yaw, pitch in reversed(self._poses):
            if t <= t_ns:
                return yaw, pitch
        return self._poses[0][1], self._poses[0][2]

    def _resting(self, ctx) -> bool:
        return self._rest_until is not None and ctx.now_ns < self._rest_until

    def _reject(self, ctx) -> None:
        self._rest_until = ctx.now_ns + REJECT_BACKOFF_MS * 1_000_000

    def _absorb_refund(self, ctx) -> None:
        """입력 프로세스가 거절한 세로 이동(bb.combat_pitch_refund)을 자기 누적에서 뺀다."""
        units = ctx.bb.get('combat_pitch_refund')
        if not _finite(units) or not units:
            return
        ctx.bb.set('combat_pitch_refund', 0)
        self._pitch_units += int(units)
        self._pitch_deg += units / (self._upd * self._cfg['pitch_scale'])

    # ------------------------------------------------------------ 입력

    def _inputs(self, ctx, obs):
        signals = _signals(ctx)
        lag_ns = int(self._params.lag_ms * 1_000_000)
        yaw_now = _body_yaw_deg(ctx) or 0.0
        yaw_frame, pitch_frame = self._pose_at(obs.t_ns - lag_ns)
        t_det, dets = _detections(signals, obs, self._params.max_age_ms)
        if dets:                                       # 탐지는 더 앞 프레임의 각이다: 이 관측 프레임의 각으로 옮긴다
            yaw_det, pitch_det = self._pose_at(t_det - lag_ns)
            dyaw, dpitch = yaw_det - yaw_frame, pitch_det - pitch_frame
            hfov = self._params.hfov_deg
            dets = [(yaw + dyaw, pitch + dpitch, score, _shift_box(box, dyaw, dpitch, hfov)) for yaw, pitch, score, box in dets]
        seen, skull, markers = _gather(ctx, dets)
        new_frame = obs.frame_id != self._frame_id
        moved = (yaw_now - yaw_frame, self._pitch_deg - pitch_frame)
        blocked_by_cyan = self._cyan_gate(ctx, markers, moved, new_frame)
        may = _may_fire(ctx) and not blocked_by_cyan
        cfg = self._cfg
        # 빨강 누름은 카드에 fire_hold·reticle_red 절이 있을 때만(U5c: reticle_red 절이 없으면 빨강만으로 쏘지 않는다)
        red_holds = cfg['fire_hold'] is not None and cfg['reticle_streak'] is not None and _hold_red(ctx)
        hold_ok = may and red_holds and _reticle_red_n(ctx, cfg) > 0 and _hold_open(ctx, cfg)
        tap_ok = (may and skull is not None and self._aligned(skull, moved)
                  and not red_holds                                  # 연속 빨강이면 누름의 몫이다(간격을 탭으로 메우지 않는다)
                  and self._tap_open(ctx))
        chevron = next((m for m in markers if m.src == 'weak' and m.hostile), None)
        chevron_ok = (may and chevron is not None and self._aligned(chevron, moved, threat.CHEVRON_ALIGN_DEG)
                      and not red_holds and self._tap_open(ctx))
        hit_deg, hit_behind = _hit(ctx)
        cues = depth_cues(ctx.snap, ctx.now_ns)
        reticle = signals.get('reticle_state')
        return threat.Inputs(
            now_ns=ctx.now_ns, frame_t_ns=obs.t_ns, frame_id=obs.frame_id, new_frame=new_frame,
            yaw_now=yaw_now, yaw_at_frame=yaw_frame, pitch_now=self._pitch_deg, pitch_at_frame=pitch_frame,
            seen=tuple(seen), reticle=reticle if isinstance(reticle, str) else None, red_streak=_red_streak(ctx, obs),
            hit_deg=hit_deg, hit_behind=hit_behind, target_recent=_target_recent(ctx), hold_ok=bool(hold_ok), tap_ok=bool(tap_ok),
            side_open=(cues['side_open_left'], cues['side_open_right']), blocked=ctx.bb.get('blocked') is True,
            rest=_input_rest(ctx) or self._resting(ctx), chevron_ok=bool(chevron_ok))

    def _aligned(self, mark, moved: tuple, within: Optional[float] = None) -> bool:
        """프레임 뒤에 돈 만큼(moved = yaw, pitch) 보상한 표시가 align_deg(within이 더 좁으면 within) 안이다."""
        limit = self._cfg['align_deg'] if within is None else min(within, self._cfg['align_deg'])
        return abs(mark.yaw - moved[0]) <= limit and abs(mark.pitch - moved[1]) <= limit

    def _cyan_gate(self, ctx, markers: list, moved: tuple, new_frame: bool) -> bool:
        """청록 잠금을 갱신하고(정렬된 HUD 표시에서 청록을 보면 켜고, 이어진 빨강만 푼다) 청록이 지금 발사를 막는지 준다(§3.7 6·7)."""
        cfg = self._cfg
        reticle = _signals(ctx).get('reticle_state')
        unlocks = _red_unlocks(ctx, cfg) or (
            reticle == 'red' and self._cyan_lock and self._cyan_seen_ns is not None
            and (ctx.now_ns - self._cyan_seen_ns) / 1e6 > CYAN_HOLD_MS)
        if unlocks:
            self._cyan_lock = False
            _set_cyan_lock(ctx, False)
        if (new_frame and (reticle == 'cyan' or (reticle != 'red' and _cyan_held(ctx)))
                and any(self._aligned(m, moved) for m in markers)):
            self._cyan_lock = True
            self._cyan_seen_ns = ctx.now_ns
            _set_cyan_lock(ctx, True)
        return _cyan_blocked(ctx, cfg) or (not unlocks and (self._cyan_lock or _cyan_locked(ctx, cfg)))

    def _tap_open(self, ctx) -> bool:
        """누름 중이 아니고 마지막 발사(자기 것과 공유 bb.combat_fire_ns 중 늦은 것) 뒤 fire_interval_ms가 지났다(§3.7 10)."""
        held = getattr(ctx.actuator, 'held', None)
        if pressing(ctx) or (callable(held) and self._cfg['fire_key'] in held(ctx.now_ns)):
            return False
        times = [t for t in (self._last_fire_ns, ctx.bb.get('combat_fire_ns')) if _finite(t)]
        return not times or (ctx.now_ns - max(times)) / 1e6 >= self._cfg['fire_interval_ms']

    # ------------------------------------------------------------ 출력

    def _apply(self, ctx, cmd, inp) -> None:
        looked = not self._resting(ctx) and self._look(ctx, cmd)
        if looked and inp.hit_deg is not None and any(k == 'ctrl_seek' and d.get('to') == 'hit' for k, d in cmd.events):
            ctx.bb.set('combat_hit_turn', {'t_ns': ctx.now_ns, 'deg': inp.hit_deg, 'frame_id': inp.frame_id})
        self._drive_strafe(ctx, None if self._resting(ctx) else cmd.strafe)
        if cmd.trigger == 'release':
            release_hold(ctx, TAG)
        elif not self._resting(ctx):
            self._fire(ctx, cmd, inp)
        for kind, data in cmd.events:
            ctx.emit('bt', kind, data)

    def _look(self, ctx, cmd) -> bool:
        """시점을 한 번 돌린다. 세로 누적은 ±max_pitch_deg로 자르고 입력 거절 쉼(bb.input_rest)이면 세로는 쉰다. 보냈으면 True."""
        cfg, card = self._cfg, ctx.services.get('card')
        target = self._pitch_deg
        if cmd.dpitch_deg and not _input_rest(ctx):
            limit = cfg['max_pitch_deg']
            target = max(-limit, min(limit, self._pitch_deg + cmd.dpitch_deg))
        dx = look_units(card, cmd.dyaw_deg)
        dy = int(round(look_units(card, target - self._pitch_deg) * cfg['pitch_scale']))
        dy = max(-MAX_MOVE, min(MAX_MOVE, dy))
        if dx == 0 and dy == 0:
            return False
        if not _send_look(ctx, dx, dy):
            self._reject(ctx)
            return False
        if dy:
            _note_pitch(ctx, dy)
            self._pitch_deg = target
            self._pitch_units += dy
        self._mark(ctx)
        return True

    def _drive_strafe(self, ctx, want: Optional[str]) -> None:
        """옆걸음 hold 임대를 틱마다 다시 보낸다. 바꿀 때는 놓은 뒤 누른다. 카드에 strafe 절이 없으면 누르지 않는다."""
        key = None
        if want in ('left', 'right') and self._params.strafe and _frame_fresh(ctx):
            key = _key(ctx, want)
        if self._strafe_key is not None and self._strafe_key != key:
            self._stop_strafe(ctx)
        if key is None:
            return
        if not self._stood:                            # 웅크렸으면 첫 이동 키보다 먼저 일어선다
            self._stood = True
            stand_before_move(ctx)
        self._strafe, self._strafe_key = want, key
        if not ctx.actuator.send(Intent('hold', key=key, ms=int(self._params.lease_ms), tag=TAG)):
            self._stop_strafe(ctx)
            self._reject(ctx)

    def _stop_strafe(self, ctx) -> None:
        if self._strafe_key is not None:
            ctx.actuator.send(Intent('release', key=self._strafe_key, tag=TAG))
        self._strafe, self._strafe_key = None, None

    def _fire(self, ctx, cmd, inp) -> None:
        """코어가 낸 방아쇠를 문(hold_ok·tap_ok)이 열렸을 때만 보낸다."""
        cfg = self._cfg
        if cmd.trigger == 'hold' and inp.hold_ok and not pressing(ctx):
            if not start_hold(ctx, cfg['fire_key'], cfg['fire_hold']['ms'], None):
                self._reject(ctx)
                return
            why = 'red'
        elif cmd.trigger == 'tap' and (inp.chevron_ok if cmd.why == 'chevron' else inp.tap_ok):
            if not ctx.actuator.send(Intent('tap', key=cfg['fire_key'], ms=cfg['fire_ms'], tag='fire')):
                self._reject(ctx)
                return
            if cfg['fire_hold'] is not None:
                note_tap(ctx, cfg['fire_ms'])
            why = cmd.why or 'marker'
        else:
            return
        self._shots += 1
        self._last_fire_ns = ctx.now_ns
        ctx.bb.set('combat_fire_ns', ctx.now_ns)
        yaw, pitch = cmd.aim_err or (None, None)       # 겨누는 트랙의 보상 오차. 없으면(빨강만) None
        ctx.emit('bt', 'ctrl_fire', {'mode': cmd.trigger, 'why': why, 'streak': inp.red_streak, 'yaw': yaw, 'pitch': pitch})

    def _undo_pitch(self, ctx) -> int:
        """누적한 세로 회전을 되돌리고 못 되돌린 남은 단위를 준다. 게임 화면이 아니거나 프레임이 낡았거나 입력 거절 쉼이면 보내지 않는다."""
        left = self._pitch_units
        if left == 0 or not _can_steer(ctx) or _input_rest(ctx):
            return left
        while left != 0:
            step = max(-MAX_MOVE, min(MAX_MOVE, -left))
            if not _send_look(ctx, 0, step):
                return left
            _note_pitch(ctx, step)
            left += step
        return 0


# ---------------------------------------------------------------- 훅·등록

def threat_branches(card, branches: list) -> list:
    """제어기가 켜진 카드면 REPLACED 가지를 빼고 mission_combat 자리에 mission_threat을 넣은 새 목록. 아니면 같은 목록 객체."""
    if _enabled(card) is None or not any(b.get('name') == 'mission_combat' for b in branches):
        if os.environ.get(ENV_ENABLE) == '1':             # 켜라고 했는데 못 켜면 조용히 옛 전투로 돌지 않게 알린다
            spec = threat_clause(card)
            why = ['mission.threat 절이 없다'] if spec is None else (threat.check(spec) or ['mission_combat 가지가 없다'])
            print(f'QA_THREAT=1이지만 위협 대응 제어기를 켜지 못함: {why}', file=sys.stderr)
        return branches
    out = []
    for branch in branches:
        if branch.get('name') == 'mission_combat':
            out.append(guard('mission_threat', cond('threat_active'), timeout(THREAT_MS, act('threat_control'))))
        elif branch.get('name') not in REPLACED:
            out.append(branch)
    return out


def register_threat_leaves(registry: Any) -> None:
    registry.register_condition('threat_active', threat_active)
    registry.register_action('threat_control', ThreatControl)
