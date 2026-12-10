"""전투 중 자리 옮기기 BT 잎(카드 mission.retreat.relocate, 12-05 Head U5).

  조건  relocate_ready
  행동  combat_relocate(지속형)

왜 있나: 42차 20261205-184418 86~266초 약 3분을 같은 승용차 앞에 서 있었다. 고립 갈매기표는 관측 285/285 보였고(차 창 너머 적 2)
34발이 모두 조준선 청록(차체)이었다. U4a로 전투 중 경로 걷기가 막혔고 갈매기표 발사는 '최근 피격' 문으로 막혀, 남은 가지가 제자리
서기(combat_on → noop)뿐이었다. U5의 청록 문(mission_combat._cyan_blocked)이 엄폐물 발사를 막으면 더 오래 서게 된다. 그래서
- 전투 유지 중(combat_on) 진척이 stall_ms 동안 없으면 자리를 옮긴다. 진척 시각은 이 전투 시작(bb.combat_since_ns), 조준선 빨강·명중
  표시(bb.aim_good_ns, MissionMonitor), 발사(bb.combat_fire_ns, 교전 잎), 앞 자리 옮기기가 끝난 시각 중 늦은 것이다.
  발사가 진척인 까닭: 발사는 조준선이 청록이 아닐 때만 나온다(청록이면 교전이 쏘지 않고 끝낸다) - 곧 정당한 교전이다.
  탄약이 없으면(bb.ammo_empty가 True, U5 탄약: 43차는 탄약이 빈 뒤에도 163발을 눌렀다) 빨강·발사는 진척이 아니다(맞힐 수도 쏠 수도 없다).
- 옮기기는 옆걸음과 전진을 번갈아 한다(한 전투 안에서 n번째가 짝수면 옆걸음, 홀수면 전진). 옆걸음은 카드 controls의 left·right를
  strafe_ms 누르고 방향을 옆걸음마다 바꾼다(번갈아). 누르는 중 막히면(bb.blocked, BLOCKED_FLIP_MS 뒤) 한 번 반대쪽으로 바꾸고 반대쪽을
  다시 strafe_ms 누른다(BumpMonitor는 이동 키를 약 0.7초 누른 뒤에야 막힘을 낸다). 전진은
  화면에 퀘스트 마커가 보이면(marker_seen, |marker_bearing| > MARKER_ALIGN_DEG) 먼저 그쪽으로 한 번 돌고(bearing x 전투 turn_gain)
  forward를 advance_ms 누른다. 마커가 없으면 경로(minimap_route의 신호 route_visible·route_bearing)가 보일 때 |route_bearing| >
MARKER_ALIGN_DEG이면 그쪽으로 먼저 돈다(리뷰 P2: 마커도 경로도 없을 때만 지금 보는 쪽, 곧 엄폐물 쪽으로 걷는다). 아무것도 없으면
지금 보는 쪽(겨누던 표시 쪽)으로 누른다. 옆걸음 뒤 stall_ms가 다시 지나도 진척이 없으면
  전진이 온다(옆걸음 시작부터 strafe_ms + stall_ms, 카드 값으로 약 4초).
- 트리에서 교전·갈매기표·마름모 돌기·물러나기 뒤, 제자리 서기 앞이다: 겨눌 표적이 있고 엄폐물이 아니면 교전이 이기고(조준선이
  빨강이 되면 옮기는 중에도 교전이 끊고 쏜다), 표시가 안 보이면 물러나기가 먼저다. 옮기는 중 조준선이 청록이면 교전·마름모 돌기가
  끊지 않는다(mission_combat._relocating). 다른 가지가 끊으면(halted) 끝난 시각을 진척으로 치지 않는다(끊긴 옮기기는 바로 다시 온다).
끊긴 옮기기는 수·옆걸음 수도 올리지 않는다: 다음 시작이 같은 종류·같은 방향으로 다시 한다(독립 리뷰 P2. 올리면 다른 가지가 끊을 때마다
종류·방향이 바뀌었다). 수는 끝날 때(halted가 아닌 끝) 올리고, relocate_start의 n은 시작할 때 '몇 번째'(지금 수 + 1)로 낸다.
새 키는 없다(controls의 left·right·forward, 마우스 시점). 발사하지 않는다. 안전: 전투 신호 combat이 True 그 자체이고 게임 화면이고
(카드 dying·death는 게임 화면이 아니다) 체력으로 죽지 않았을 때(_hp_dead)만 누르고, 아니면 끝내며 누른 키를 뗀다.
블랙보드(이 잎만 쓴다): bb['combat_relocate'] {'episode': int, 'n': int(끝난 옮기기 수), 'strafes': int, 'running': bool, 'last_end_ns': int|None}.
episode가 지금 전투와 다르면 0부터 센다. running인 동안 relocate_ready는 진척·프레임 신선도를 다시 보지 않는다.
U8c(12-06 Head): 우리가 웅크린 지 mission.crouch.hold_move_ms 안이면 새로 시작하지 않는다(mission_crouch.holds_move: 63차에 웅크리고 2초 뒤
옮기기가 일으켜 세우기를 되풀이했다). 돌파(bb['breakthrough'], mission_combat.breaking_through, R17) 중에는 시작하지도 잇지도 않는다.
R9(12-05 Head, 54차): route 벽 훑기 중(bb.route_scan_active True, bb.route_scan_until_ns가 정수면 now 이하)이고 마지막 hit_turn 돌기(bb.combat_hit_turn.t_ns) 뒤 카드 hit_turn.hold_ms 안이면
relocate_ready는 시작하지 않는다(거짓, mission_hitturn.scan_hold. 훑기 중 판정은 until도 본다(_route_scanning). 절이 없으면 이 문은 없다). 이미 running이면 그대로다.
U7(12-05 Head, 깊이 신호: perception.depth.depth_cues. 낡았거나 없으면 값이 None이고 아래는 하나도 일어나지 않아 동작이 그대로다):
(1) 옆걸음 방향: side_open_right - side_open_left(둘 다 있을 때, round 3)가 SIDE_MARGIN(0.2) 이상이면 오른쪽, -SIDE_MARGIN 이하면 왼쪽(트인 쪽)을 먼저 누른다
(반대쪽은 막혀 바꿀 때 쓴다). 차이가 작거나 신호가 없으면 지금처럼 번갈아(strafes 짝홀). 옆걸음 수(strafes)는 방향과 상관없이 센다.
(2) 앞이 막혔으면(front_blocked가 True 그 자체) 전진 차례를 옆걸음으로 대신한다(막힌 벽에 w를 advance_ms 누르지 않는다). 그 차례도 한 번으로 세어 n이 올라가므로
다음은 옆걸음 차례(짝수)다: 옆걸음이 연달아 두 번 나오고 그 다음 차례가 전진이다(가장 작은 변경: 차례 구조·카드 키를 건드리지 않는다).
사건: relocate_start{n, kind, key, bearing, src, side_l, side_r, front_blocked}(kind strafe|advance, bearing은 돈 각, 안 돌았으면 0.0,
src는 깊이가 결정(옆걸음 방향 또는 전진 대신 옆걸음)을 바꿨으면 'depth', 아니면 'alt'. side_l·side_r·front_blocked는 그때 읽은 깊이 신호(없으면 None)),
relocate_end{reason, ms, flipped}(reason done|combat_off|refused|halted). last_end_ns는 halted가 아닐 때만 쓴다.
(3) 정면에 쏠 대상이 있으면 시작을 미룬다(_target_ahead: bb.combat_target_ns가 hit_turn.target_ms 안이고 지금 조준선이 청록이 아니고 탄약이 있고,
진척 없이 stall_ms + TARGET_DEFER_MAX_MS(2초) 안). 청록·탄약 없음이면 쏠 수 없어 U5대로 옮기고, 상한 뒤에도 옮긴다(쏘지 못하는 대상에 영영 서지 않게).
이미 running이면 끊지 않는다. hit_turn 절이 없으면 문이 없다. 깊이와 상관없는 문이라 depth가 꺼진 실행에서도 돈다(동치는 (1)(2)에만 해당).
앞이 계속 막혀 있으면 모든 차례가 옆걸음이 된다. 끊긴(halted) 옮기기를 다시 시작할 때 종류(전진 대신 옆걸음)·방향은 그때 깊이를 다시 읽어 정한다
(의도: 막힘은 몸이 움직이면 바뀐다. 깊이 신호가 없으면 기존처럼 같은 종류·방향으로 다시 한다).
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Optional

from agent.contracts import Intent, Status
from agent.perception.combat_policy_v5 import select_strafe_side
from agent.perception.depth import cover_cues, depth_cues
from agent.runtime.leaves import _key, _send_look, look_units
from agent.runtime.mission_combat import (CYAN_ALT_MIN_SEP_DEG, LOOK_SETTLE_MS, _ammo_empty, _can_fire, _config,
                                          _current_body_yaw, _cyan_ended_recently, _finite, _frame_fresh, _hp_dead,
                                          _in_gameplay, _in_recorded_cyan_yaws, _melee_fallback_active, _rb_diff_deg,
                                          _signals, breaking_through, recent_hit_arc_deg)
from agent.runtime.mission_crouch import holds_move, stand_before_move
from agent.runtime.mission_goal import turn_allowed
from agent.runtime.mission_hitturn import _send_turn, _spec as _hit_spec, scan_hold
from agent.runtime.mission_retreat import LEASE_MS, RETREAT_OPEN_MIN, _body_yaw_deg, _episode, _spec, combat_on

SUCCESS, FAILURE, RUNNING = Status.SUCCESS, Status.FAILURE, Status.RUNNING

MARKER_ALIGN_DEG = 10.0                               # 마커가 이 안이면 돌지 않고 바로 전진
BLOCKED_FLIP_MS = 300                                 # 옆걸음을 누른 뒤 이만큼 지나서도 막혔으면 반대쪽으로
TARGET_DEFER_MAX_MS = 2000                            # 대상 문이 stall_ms 뒤로 relocate를 미룰 수 있는 최대 시간(U7 3, 리뷰 P1: 쏘지 못하는 대상에 영영 서지 않게)
SIDE_MARGIN = 0.2                                     # 좌우 트임 차이가 이 이상일 때만 깊이로 방향을 고른다(route_leaves.SIDE_MARGIN과 같다)
DOOR_CAPTURE_MIN_MS = 180.0                           # 옆걸음 시작 후 최소 이 시간 뒤부터 중앙 출입구 열림 감지(v5.9)
DOOR_CENTER_OPEN_MIN = 0.50                           # view.strips 중앙 구간 평균이 이 이상이면 문/틈 진입으로 본다
OSC_HALF_STEP_FRAC = 0.42                             # a<->d 핑퐁 시 문 중앙에 멈추기 위한 반걸음 비율
CHAIN_BLOCKED_STOP_MS = 600.0                         # 연쇄 전진 중 막힘이 이만큼 이어지면 조기 종료
NO_TARGET_STALL_MS = 1300.0                           # v5.27 (subgoal): 표적 미검출 시 자리 옮기기 대기 단축(3000→1300ms)
CYAN_STALL_MS = 1800.0                                # v5.27 (subgoal): 엄폐물(cyan) 대치 시 자리 옮기기 대기 단축(3000→1800ms)
CYAN_RECENT_END_STALL_MS = 900.0                      # v5.58 (subgoal): 교전이 cyan으로 방금 끝난 직후 추가 공백 대기 단축(1800→900ms)
WEDGE_BACK_MS = 700                                   # v5.27 (subgoal): 3면 끼임(front+L+R) 1회 후진 탈출 시간
FRONT_ALERT_MAX_DEG = 45.0                            # v5.27 (subgoal): radar_turn 미만 정면 미니맵 경보 전진 각도 상한
FRONT_ALERT_MAX_DIST = 68.0                           # v5.27 (subgoal): 정면 미니맵 경보 전진 거리 상한(px)
THREAT_TURN_GUARD_MS = 3500.0                         # v5.29 (subgoal): hit_turn/radar_turn 직후 원거리 GPS 역회전 억제 창
THREAT_TURN_MAX_DEV_DEG = 40.0                        # v5.29 (subgoal): 최근 위협 회전 뒤 이 각도 이상 벗어난 advance 회전은 strafe로 전환
CHEVRON_PUSH_STALL_MS = 2800.0                        # v5.46/v5.58 (subgoal): 사격·빨강 진척 없는 대치 시 적 표지 전진 시작(5000→2800ms)
CHEVRON_PUSH_MAX_DEG = 55.0                           # v5.46 (subgoal): 실시간 적 표지 전진 허용 정면 각도 상한
CHEVRON_MEM_MS = 12_000.0                             # v5.46 (subgoal): 옆걸음·회피 중 최근 적 표지 월드 방위 기억 시간
CHEVRON_MEM_MAX_DEG = 120.0                           # v5.46 (subgoal): 기억된 적 표지 방위로 재정렬할 최대 상대 회전각
CHEVRON_FLANK_OFFSET_DEG = 14.0                       # v5.46 (subgoal): 반복 직진 시 낮은 엄폐물을 비켜 가기 위한 소폭 측면 편차
RELOCATE_LOOK_INTERVAL_MS = 260.0                     # v5.60 (subgoal): 이동 중 시선 분리 주기(LOOK_SETTLE_MS 100ms + hit_turn streak 창 보존)
RELOCATE_LOOK_DEADZONE_DEG = 7.0
RELOCATE_LOOK_GAIN = 0.65
RELOCATE_LOOK_MAX_STEP_DEG = 26.0
RELOCATE_ADVANCE_MAX_YAW_DEG = 28.0
RELOCATE_ADVANCE_MAX_STEP_DEG = 14.0
RELOCATE_ALERT_LOOK_MAX_DIST = 36.0
RELOCATE_BLOCKED_ALERT_DIST = 24.0
RELOCATE_VISUAL_AIM_MAX_AGE_MS = 500.0
RELOCATE_VISUAL_AIM_MIN_PROB = 0.55
RELOCATE_HIT_ARC_MAX_AGE_MS = 1500.0
_OSC_BB_KEY = '_relocate_osc'


def _relocate_spec(ctx) -> Optional[dict]:
    """mission.retreat.relocate 절. mission.retreat·mission_combat 설정도 다 있을 때만."""
    spec = _spec(ctx)
    relocate = spec.get('relocate') if spec is not None else None
    return relocate if isinstance(relocate, dict) else None


def _state(ctx, episode: int) -> dict:
    """지금 전투의 기록. 다른 전투의 기록이면 새로 시작한다."""
    state = ctx.bb.get('combat_relocate')
    if not isinstance(state, dict) or state.get('episode') != episode:
        state = {'episode': episode, 'n': 0, 'strafes': 0, 'running': False, 'last_end_ns': None}
    return dict(state)


def _progress_ns(ctx, episode: int, state: dict) -> float:
    """진척 시각: 전투 시작, 조준선 빨강·명중, 발사, 앞 자리 옮기기 끝 가운데 늦은 것(이 전투 안의 것만).
    탄약이 없으면(_ammo_empty) 빨강·명중·발사는 진척이 아니다."""
    times = [episode]
    cant_attack = _ammo_empty(ctx) and not _melee_fallback_active(ctx)
    shooting = () if cant_attack else (ctx.bb.get('aim_good_ns'), ctx.bb.get('combat_fire_ns'))
    for t in (*shooting, state.get('last_end_ns')):
        if _finite(t) and t >= episode:
            times.append(t)
    return max(times)


def _depth_signals(ctx) -> tuple:
    """(front_blocked, side_open_left, side_open_right). 깊이 신호가 없거나 낡았으면 (None, None, None)."""
    cues = depth_cues(ctx.snap, ctx.now_ns)
    return cues['front_blocked'], cues['side_open_left'], cues['side_open_right']


def _view_t_ns(ctx) -> Optional[float]:
    v = ctx.snap.get('view')
    t = v.get('t_ns') if isinstance(v, dict) else None
    return float(t) if _finite(t) else None


def _center_opening_deg(ctx) -> Optional[float]:
    """Return gentle horizontal centering angle (deg) when ``view.strips`` shows a genuinely open center doorway."""
    v = ctx.snap.get('view')
    strips = v.get('strips') if isinstance(v, dict) else None
    if not isinstance(strips, (list, tuple)) or len(strips) < 6:
        return None
    vals = [float(x) for x in strips if _finite(x)]
    if len(vals) != len(strips):
        return None
    n = len(vals)
    lo, hi = n // 3, max(n // 3 + 1, (2 * n + 2) // 3)
    center_mean = sum(vals[lo:hi]) / max(1, hi - lo)
    if center_mean < DOOR_CENTER_OPEN_MIN:
        return None
    # Smooth 3-tap peak index centered inside the open doorway band (P2-3: avoid extreme edge outliers)
    search_lo, search_hi = max(0, lo - 1), min(n, hi + 1)
    best_i, best_s = n // 2, -1.0
    for i in range(search_lo, search_hi):
        l_v = vals[max(0, i - 1)]
        r_v = vals[min(n - 1, i + 1)]
        sc = 0.25 * l_v + 0.50 * vals[i] + 0.25 * r_v
        if sc > best_s:
            best_s, best_i = sc, i
    svcs = getattr(ctx, 'services', None)
    card = svcs.get('card') if isinstance(svcs, Mapping) else None
    hfov = 80.0
    if card is not None and callable(getattr(card, 'camera', None)):
        hv = (card.camera() or {}).get('hfov_deg')
        if _finite(hv) and 20.0 <= float(hv) <= 140.0:
            hfov = float(hv)
    rel = ((best_i + 0.5) / n - 0.5) * hfov
    return max(-25.0, min(25.0, rel))


def _osc_state(ctx, episode: int) -> dict:
    raw = ctx.bb.get(_OSC_BB_KEY)
    if not isinstance(raw, dict) or raw.get('episode') != episode:
        return {'episode': episode, 'last_key': None, 'osc': 0, 'wall_strafes': 0, 'backed': False, 'last_end_ns': None}
    out = {'wall_strafes': 0, 'backed': False, **raw}
    last_end = out.get('last_end_ns')
    if _finite(last_end):
        for k in ('combat_fire_ns', 'aim_good_ns'):
            ts = ctx.bb.get(k)
            if _finite(ts) and float(ts) > float(last_end):
                out.update(last_key=None, osc=0, wall_strafes=0, backed=False)
                break
    return out


def _subgoal_mode(ctx) -> bool:
    svcs = getattr(ctx, 'services', None)
    return isinstance(svcs, Mapping) and svcs.get('subgoal_monitor') is not None


def _restricted_key_ok(ctx) -> bool:
    """Strictly require live gameplay on both snap and bb.belief for watchdog-restricted keys ('s', 'r')."""
    if not _in_gameplay(ctx):
        return False
    bb = getattr(ctx, 'bb', None)
    bel = bb.get('belief') if bb is not None else None
    if bel is not None and getattr(bel, 'state_class', None) != 'gameplay':
        return False
    return True


def _cyan_cover_active(ctx, sigs: Mapping[str, Any], has_target: bool) -> bool:
    """True when cyan reticle reflects real cover blocking (visible target or recent cyan engage end),
    NOT a default idle cyan crosshair looking down an empty corridor."""
    if sigs.get('reticle_state') != 'cyan':
        return False
    if has_target:
        return True
    cfg = _config(ctx)
    return cfg is not None and _cyan_ended_recently(ctx, cfg)


def _effective_stall_ms(ctx, relocate: dict) -> float:
    """In subgoal mode, cut dead idle waits when no target is visible (1.3s) or blocked by cyan cover (1.8s)."""
    base = float(relocate['stall_ms'])
    if not _subgoal_mode(ctx):
        return base
    sigs = _signals(ctx)
    has_target = (
        sigs.get('enemy_seen') is True
        or sigs.get('enemy_chevron') is True
        or sigs.get('enemy_cover') is True
        or sigs.get('reticle_state') == 'red'
    )
    if _cyan_cover_active(ctx, sigs, has_target):
        cfg = _config(ctx)
        if has_target and cfg is not None and _cyan_ended_recently(ctx, cfg):
            return min(base, CYAN_RECENT_END_STALL_MS)
        return min(base, CYAN_STALL_MS)
    if not has_target:
        return min(base, NO_TARGET_STALL_MS)
    return base


def _front_alert_bearing(ctx) -> Optional[float]:
    """Return front minimap alert bearing (<45 deg) when NO_TARGET and not stuck on recent cyan cover."""
    sigs = _signals(ctx)
    if (sigs.get('enemy_seen') is True or sigs.get('enemy_chevron') is True
            or sigs.get('enemy_cover') is True or sigs.get('reticle_state') == 'red'):
        return None
    if _cyan_cover_active(ctx, sigs, has_target=False):
        return None
    ab = sigs.get('threat_alert_bearing_deg')
    if not _finite(ab) or abs(float(ab)) >= FRONT_ALERT_MAX_DEG:
        return None
    ad = sigs.get('threat_alert_dist')
    if _finite(ad) and float(ad) > FRONT_ALERT_MAX_DIST:
        return None
    return float(ab)


def _recent_threat_turn(ctx) -> Optional[float]:
    """Return bearing of most recent hit_turn/radar_turn within THREAT_TURN_GUARD_MS, else None."""
    bb = getattr(ctx, 'bb', None)
    if bb is None:
        return None
    best_t: Optional[float] = None
    best_deg: Optional[float] = None
    for key in ('combat_hit_turn', 'combat_radar_turn'):
        rec = bb.get(key)
        if not isinstance(rec, Mapping):
            continue
        ts, deg = rec.get('t_ns'), rec.get('deg')
        if _finite(ts) and _finite(deg) and 0.0 <= (ctx.now_ns - float(ts)) / 1e6 <= THREAT_TURN_GUARD_MS:
            if best_t is None or float(ts) > best_t:
                best_t, best_deg = float(ts), float(deg)
    return best_deg


def _last_attack_ns(ctx, episode: int) -> float:
    """Latest fire or red/hit aim progress timestamp within the current combat episode."""
    times = [float(episode)]
    bb = getattr(ctx, 'bb', None)
    if bb is not None:
        for key in ('aim_good_ns', 'combat_fire_ns'):
            ts = bb.get(key)
            if _finite(ts) and float(ts) >= episode:
                times.append(float(ts))
    return max(times)


def _live_cue_yaw(sigs: Mapping[str, Any]) -> Optional[float]:
    if sigs.get('enemy_chevron') is True and _finite(sigs.get('enemy_chevron_yaw')):
        return float(sigs['enemy_chevron_yaw'])
    if sigs.get('enemy_cover') is True and _finite(sigs.get('enemy_cover_yaw')):
        return float(sigs['enemy_cover_yaw'])
    return None


def _servo_yaw_cyan_blocked(ctx, rel_yaw: float, byaw: Optional[float], local_cyan_yaws: list[float]) -> bool:
    if _in_recorded_cyan_yaws(ctx, rel_yaw):
        return True
    if byaw is not None and local_cyan_yaws:
        wy = byaw + float(rel_yaw)
        return any(_rb_diff_deg(wy, cy) < CYAN_ALT_MIN_SEP_DEG for cy in local_cyan_yaws)
    return False


def _pick_servo_alt(ctx, sigs: Mapping[str, Any], primary_yaw: float, byaw: Optional[float],
                    local_cyan_yaws: list[float]) -> Optional[float]:
    alts = sigs.get('enemy_chevron_alts')
    if not isinstance(alts, (list, tuple)):
        return None
    for item in alts:
        if isinstance(item, (list, tuple)) and len(item) >= 2 and _finite(item[0]):
            ay = float(item[0])
            if abs(ay - primary_yaw) >= 10.0 and not _servo_yaw_cyan_blocked(ctx, ay, byaw, local_cyan_yaws):
                return ay
    return None


def _relocate_look_yaw(
    ctx,
    kind: str,
    started_blocked: bool,
    last_act: Any = None,
    last_va_fid: Any = None,
    local_cyan_yaws: Optional[list[float]] = None,
) -> tuple[Optional[float], Any, Optional[float]]:
    """Return ``(yaw_deg, va_frame_id, pivot_cyan_world_yaw)`` for passive look tracking during CombatRelocate (aim-only)."""
    sigs = _signals(ctx)
    if sigs.get('reticle_state') == 'red':
        return None, None, None
    cyaws = local_cyan_yaws or []
    byaw = _current_body_yaw(ctx)
    if sigs.get('enemy_seen') is True and _finite(sigs.get('enemy_yaw')):
        eyaw = float(sigs['enemy_yaw'])
        if sigs.get('reticle_state') == 'cyan' and abs(eyaw) <= 10.0:
            alt = _pick_servo_alt(ctx, sigs, eyaw, byaw, cyaws)
            if alt is not None:
                return alt, None, (byaw + eyaw) if byaw is not None else None
        return eyaw, None, None
    if sigs.get('enemy_chevron') is True and _finite(sigs.get('enemy_chevron_yaw')):
        pyaw = float(sigs['enemy_chevron_yaw'])
        live_center_cyan = sigs.get('reticle_state') == 'cyan' and abs(pyaw) <= 10.0
        blocked_primary = _servo_yaw_cyan_blocked(ctx, pyaw, byaw, cyaws)
        if live_center_cyan or blocked_primary:
            alt = _pick_servo_alt(ctx, sigs, pyaw, byaw, cyaws)
            if alt is not None:
                pivot_wy = (byaw + pyaw) if (live_center_cyan and byaw is not None) else None
                return alt, None, pivot_wy
            if blocked_primary:
                return None, None, None
        return pyaw, None, None
    if sigs.get('enemy_cover') is True and _finite(sigs.get('enemy_cover_yaw')):
        return float(sigs['enemy_cover_yaw']), None, None
    if sigs.get('enemy_hpbar') is True and _finite(sigs.get('enemy_hpbar_yaw')):
        return float(sigs['enemy_hpbar_yaw']), None, None
    if kind == 'advance':
        return None, None, None
    bb = getattr(ctx, 'bb', None)
    va = ctx.snap.get('visual_aim') if isinstance(ctx.snap, Mapping) else None
    if not isinstance(va, Mapping) and bb is not None:
        va = bb.get('visual_aim')
    if isinstance(va, Mapping):
        vt, prob, vyaw = va.get('t_ns'), va.get('prob'), va.get('yaw_deg')
        vfid = va.get('frame_id')
        settled = not (_finite(last_act) and _finite(vt) and float(vt) <= float(last_act) + LOOK_SETTLE_MS * 1_000_000)
        fresh_fid = vfid is None or vfid != last_va_fid
        if (settled and fresh_fid and _finite(vt) and _finite(prob) and _finite(vyaw)
                and 0.0 <= (ctx.now_ns - float(vt)) / 1e6 <= RELOCATE_VISUAL_AIM_MAX_AGE_MS
                and float(prob) >= RELOCATE_VISUAL_AIM_MIN_PROB):
            return float(vyaw), vfid, None
    ab, ad = sigs.get('threat_alert_bearing_deg'), sigs.get('threat_alert_dist')
    max_d = RELOCATE_BLOCKED_ALERT_DIST if started_blocked else RELOCATE_ALERT_LOOK_MAX_DIST
    if _finite(ab) and _finite(ad) and 0.0 <= float(ad) <= max_d:
        return ((float(ab) + 180.0) % 360.0) - 180.0, None, None
    if not started_blocked:
        return recent_hit_arc_deg(ctx, sigs, max_age_ms=RELOCATE_HIT_ARC_MAX_AGE_MS), None, None
    return None, None, None


def _refresh_chevron_mem(ctx, episode: int, state: dict) -> bool:
    """Record visible non-skull enemy cue world yaw inside combat_relocate state; drop stale entries after attack progress."""
    changed = False
    last_atk = _last_attack_ns(ctx, episode)
    prev_t = state.get('chev_t_ns')
    if _finite(prev_t) and last_atk > float(prev_t):
        for k in ('chev_t_ns', 'chev_world_yaw', 'chev_pushes'):
            if k in state:
                state.pop(k, None)
                changed = True
        prev_t = None
    cyaw = _live_cue_yaw(_signals(ctx))
    if cyaw is not None:
        byaw = _body_yaw_deg(ctx)
        if byaw is not None:
            wy = (float(byaw) + cyaw) % 360.0
            if not _finite(prev_t) or (ctx.now_ns - float(prev_t)) / 1e6 >= 200.0:
                state['chev_t_ns'] = ctx.now_ns
                state['chev_world_yaw'] = wy
                changed = True
    return changed


def _distant_chevron_push_bearing(ctx, episode: int, state: dict, side_l: Any, side_r: Any) -> Optional[float]:
    """Return bearing to close range on a distant enemy cue during a prolonged no-hit standoff (subgoal mode)."""
    if (ctx.now_ns - _last_attack_ns(ctx, episode)) / 1e6 < CHEVRON_PUSH_STALL_MS:
        return None
    if _ammo_empty(ctx) and not _melee_fallback_active(ctx):
        return None
    sigs = _signals(ctx)
    if sigs.get('enemy_seen') is True or sigs.get('reticle_state') == 'red':
        return None
    bearing: Optional[float] = None
    live_yaw = _live_cue_yaw(sigs)
    if live_yaw is not None and abs(live_yaw) <= CHEVRON_PUSH_MAX_DEG:
        bearing = live_yaw
    else:
        ct = state.get('chev_t_ns')
        wy = state.get('chev_world_yaw')
        byaw = _body_yaw_deg(ctx)
        if (_finite(ct) and _finite(wy) and byaw is not None
                and 0.0 <= (ctx.now_ns - float(ct)) / 1e6 <= CHEVRON_MEM_MS):
            delta = ((float(wy) - float(byaw) + 180.0) % 360.0) - 180.0
            if abs(delta) <= CHEVRON_MEM_MAX_DEG:
                bearing = delta
    if bearing is None:
        return None
    pushes = int(state.get('chev_pushes', 0))
    if pushes >= 2:
        side = _open_side(side_l, side_r)
        sign = 1.0 if side == 'right' else (-1.0 if side == 'left' else (1.0 if pushes % 2 == 0 else -1.0))
        bearing = max(-CHEVRON_MEM_MAX_DEG, min(CHEVRON_MEM_MAX_DEG, bearing + sign * CHEVRON_FLANK_OFFSET_DEG))
    return float(bearing)


def _open_side(left, right) -> Optional[str]:
    """트인 쪽 'left'|'right'. 오른쪽 - 왼쪽이 SIDE_MARGIN 이상이면 오른쪽, 반대면 왼쪽, 그 밖(신호 없음·차이 작음)은 None."""
    if left is None or right is None:
        return None
    diff = round(right - left, 3)                         # 0.7 - 0.5 같은 부동소수점 오차가 경계를 넘지 않게
    if diff >= SIDE_MARGIN:
        return 'right'
    return 'left' if -diff >= SIDE_MARGIN else None


def _target_ahead(ctx, idle_ms: float, stall_ms: float) -> bool:
    """정면에 쏠 대상이 있다(U7 3): bb.combat_target_ns(MissionMonitor, 조준선 빨강·갈매기표·enemy_seen)가 카드 hit_turn.target_ms 안이고
    지금 조준선이 청록이 아니고 탄약이 있고, 진척 없는 시간(idle_ms)이 stall_ms + TARGET_DEFER_MAX_MS 안이다.
    - 청록이면 대상이 엄폐물 뒤라 쏠 수 없다: U5대로 옮긴다(42차, 시험 test_cyan_crosshair_blocks_fire_and_relocates_instead_of_standing).
    - 탄약이 없으면(_ammo_empty) 쏠 수 없다: U5대로 옮긴다(리뷰 P1-2, 43차).
    - 상한(리뷰 P1-1): 갈매기표가 계속 보이는데 무장되지 않았고 조준선이 unknown이면 대상 시각이 늘 새롭다. 미룸은 대상이 한두 관측 깜빡일
      때 교전이 다시 서게 하려는 것이라, 진척 없이 stall_ms를 TARGET_DEFER_MAX_MS 넘기면 미루지 않는다.
    hit_turn 절이 없으면(대상 시각을 안 쓴다) 늘 거짓이다. 깊이와 상관없는 문이라 depth가 꺼진 실행에서도 돈다."""
    spec = _hit_spec(ctx)
    target = ctx.bb.get('combat_target_ns')
    if (spec is None or not _finite(target) or _signals(ctx).get('reticle_state') == 'cyan'
            or (_ammo_empty(ctx) and not _melee_fallback_active(ctx))):
        return False
    if idle_ms >= stall_ms + TARGET_DEFER_MAX_MS:
        return False
    return ctx.now_ns - target < spec['target_ms'] * 1_000_000


def relocate_ready(ctx) -> bool:
    """전투 유지 중이고(combat_on) 체력으로 죽지 않았고 돌파 중이 아니고, 옮기는 중이거나 프레임이 신선하고 진척이 stall_ms 동안 없었고
    방금 웅크린 것(holds_move)이 아니다."""
    relocate, episode = _relocate_spec(ctx), _episode(ctx)
    if relocate is None or episode is None or not combat_on(ctx) or _hp_dead(ctx) or breaking_through(ctx):
        return False
    state = _state(ctx, episode)
    if _subgoal_mode(ctx) and _refresh_chevron_mem(ctx, episode, state):
        ctx.bb.set('combat_relocate', state)
    if state.get('running'):
        return True
    if scan_hold(ctx) or holds_move(ctx):                 # route 훑기 중 마지막 hit_turn 돌기 뒤 hold_ms 안(R9), 방금 웅크림(U8c)
        return False
    if not _frame_fresh(ctx):
        return False
    idle_ms = (ctx.now_ns - _progress_ns(ctx, episode, state)) / 1e6
    stall_ms = _effective_stall_ms(ctx, relocate)
    if _target_ahead(ctx, idle_ms, stall_ms):              # 정면에 쏠 대상이 있으면 사격이 먼저(U7 3, U4c와 같은 원칙)
        return False
    return idle_ms >= stall_ms


class CombatRelocate:
    """옆걸음(strafe_ms) 또는 전진(advance_ms, 마커가 보이면 먼저 그쪽으로 돈다). 지속형이다.

    시작할 때 relocate_start를 낸다(n은 이 전투의 몇 번째인지). 옮기기 수는 halted가 아니게 끝날 때 올린다. 전투 신호가 꺼지거나 게임 화면이 아니거나 체력으로 죽으면
    끝(combat_off, FAILURE), 다 하면 끝(done, SUCCESS), 입력이 거절되면 끝(refused, FAILURE). halt돼도 relocate_end{halted}를 낸다.
    끝·halt 때 누른 이동 키를 떼고 끝난 시각을 last_end_ns에 쓴다.
    """

    def __init__(self) -> None:
        self._active = False
        self._result = FAILURE
        self._key: Optional[str] = None
        self._chev_push = False
        self._servo_look_ns: Optional[int] = None
        self._servo_look_fid: Any = None
        self._servo_va_fid: Any = None
        self._servo_cyan_yaws: list[float] = []

    def start(self, ctx) -> None:
        self._active = False
        self._result = FAILURE
        self._key = None
        relocate, episode = _relocate_spec(ctx), _episode(ctx)
        if relocate is None or episode is None:
            return
        state = _state(ctx, episode)
        kind = 'strafe' if state['n'] % 2 == 0 else 'advance'
        blocked, side_l, side_r = _depth_signals(ctx)
        src = 'alt'
        use_sg = _subgoal_mode(ctx)
        if use_sg:
            _refresh_chevron_mem(ctx, episode, state)
        osc = _osc_state(ctx, episode)
        wall_escape_bearing: Optional[float] = None
        front_alert_deg: Optional[float] = None
        chev_push_deg: Optional[float] = None
        wedged_3side = (
            blocked is True
            and _finite(side_l) and _finite(side_r)
            and float(side_l) < SIDE_MARGIN and float(side_r) < SIDE_MARGIN
        )
        if kind == 'advance' and blocked is True:         # 앞이 막혔으면 벽에 w를 누르지 않고 옆걸음으로 대신한다(U7)
            kind, src = 'strafe', 'depth'
        # v5.11/v5.27: Anti-wall-stare & 3-side wedge escape — break dead-end wall/pillar-vehicle
        # traps promptly with route/open-sector turn, safe 1-shot 's' backstep, or ±135° turn fallback.
        ws_cnt = int(osc.get('wall_strafes', 0))
        if use_sg and blocked is True and ws_cnt >= 2:
            sigs_w = _signals(ctx)
            rb_w = sigs_w.get('route_bearing') if sigs_w.get('route_visible') is True else None
            # P1-4 fix: retreat_open(_deg) lives in cover_cues() and retreat_open is a 0..1 float, not bool
            cc_w = cover_cues(ctx.snap, ctx.now_ns, _body_yaw_deg(ctx))
            ro_score = cc_w.get('retreat_open')
            ro_deg = cc_w.get('retreat_open_deg')
            ro_w = (float(ro_deg) if (_finite(ro_deg) and _finite(ro_score) and float(ro_score) > RETREAT_OPEN_MIN
                                      and abs(float(ro_deg)) >= 45.0 and turn_allowed(ctx, float(ro_deg) * 0.85))
                    else None)
            cand_w = rb_w if (_finite(rb_w) and abs(float(rb_w)) >= 40.0) else ro_w
            if cand_w is not None:
                kind = 'advance'
                src = 'depth'
                wall_escape_bearing = ((float(cand_w) + 180.0) % 360.0) - 180.0
        if use_sg and wedged_3side and wall_escape_bearing is None and ws_cnt >= 1:
            bk_key = _key(ctx, 'back')
            if (not bool(osc.get('backed', False)) and bk_key is not None
                    and (bk_key.lower() not in ('s', 'r') or _restricted_key_ok(ctx))):
                kind = 'back'
                src = 'depth'
            else:
                first_deg = 135.0 if state['n'] % 2 == 0 else -135.0
                for cand_deg in (first_deg, -first_deg):
                    if turn_allowed(ctx, cand_deg * 0.85):
                        kind = 'advance'
                        src = 'depth'
                        wall_escape_bearing = cand_deg
                        break
        # v5.27: When NO_TARGET and unblocked with a front (<45 deg) minimap alert, advance toward it.
        if use_sg and kind == 'strafe' and blocked is not True and wall_escape_bearing is None:
            fa = _front_alert_bearing(ctx)
            if fa is not None and _key(ctx, 'forward') is not None:
                kind = 'advance'
                front_alert_deg = fa
        # v5.46: During prolonged no-fire/no-red standoffs against a distant non-skull cue, push toward the cue
        # instead of turning back toward the objective marker or oscillating sideways in place.
        if use_sg and blocked is not True and wall_escape_bearing is None and front_alert_deg is None:
            cp = _distant_chevron_push_bearing(ctx, episode, state, side_l, side_r)
            if cp is not None and _key(ctx, 'forward') is not None:
                sigs_cp = _signals(ctx)
                has_cue_cp = sigs_cp.get('enemy_chevron') is True or sigs_cp.get('enemy_cover') is True
                cyan_promote = _cyan_cover_active(ctx, sigs_cp, has_target=has_cue_cp)
                if kind == 'advance' or (kind == 'strafe' and abs(cp) <= FRONT_ALERT_MAX_DEG and (int(osc.get('osc', 0)) >= 1 or cyan_promote)):
                    if kind == 'strafe' and cyan_promote and int(state.get('chev_pushes', 0)) < 2:
                        oside = _open_side(side_l, side_r)
                        fsign = 1.0 if oside == 'right' else (-1.0 if oside == 'left' else (1.0 if state['n'] % 2 == 0 else -1.0))
                        cp = max(-CHEVRON_MEM_MAX_DEG, min(CHEVRON_MEM_MAX_DEG, cp + fsign * CHEVRON_FLANK_OFFSET_DEG))
                    kind = 'advance'
                    chev_push_deg = cp
        # v5.29: Stop hit_turn/radar_turn <-> relocate(advance) tug-of-war (12/31 in Round Q):
        # within 3.5s of snapping toward an attacker, never whip >=40 deg away toward a distant GPS route.
        if use_sg and kind == 'advance' and wall_escape_bearing is None and front_alert_deg is None and chev_push_deg is None:
            if _recent_threat_turn(ctx) is not None:
                sigs_t = _signals(ctx)
                cand_t = sigs_t.get('route_bearing') if sigs_t.get('route_visible') is True else None
                if not _finite(cand_t):
                    cand_t = sigs_t.get('marker_bearing') if sigs_t.get('marker_seen') is True else None
                if _finite(cand_t) and abs(float(cand_t)) >= THREAT_TURN_MAX_DEV_DEG:
                    kind = 'strafe'
                    src = 'alt'
        self._chain_advance = False
        self._in_chained_advance = False
        self._chain_blocked_ms = 0.0
        self._last_tick_ns = ctx.now_ns
        self._started_blocked = (blocked is True)
        self._wall_escape = (wall_escape_bearing is not None)
        self._chev_push = (chev_push_deg is not None)
        self._start_view_t = _view_t_ns(ctx)
        self._advance_ms = float(relocate['advance_ms'])
        self._budget_ms = float(relocate_ms(relocate)) - 250.0
        self._orig_kind = kind
        self._orig_key: Optional[str] = None
        self._open_hint_side: Optional[str] = None
        if kind == 'back':
            key = _key(ctx, 'back')
            self._orig_key = key
            self._ms = min(WEDGE_BACK_MS, int(relocate['strafe_ms']))
        elif kind == 'strafe':
            self._names = ('left', 'right') if state['strafes'] % 2 == 0 else ('right', 'left')
            side = _open_side(side_l, side_r)
            if side is not None:                          # 트인 쪽 먼저(U7), 반대쪽은 막혀 바꿀 때
                self._names = (side, 'left' if side == 'right' else 'right')
                self._open_hint_side = side
                src = 'depth'
            else:
                rl_side = select_strafe_side(ctx.bb.get('combat_tactics'), ctx.now_ns, min_margin=0.12)
                if rl_side in ('left', 'right'):
                    self._names = (rl_side, 'left' if rl_side == 'right' else 'right')
                elif use_sg and int(osc.get('osc', 0)) == 0:
                    sigs_s = _signals(ctx)
                    rb_s = sigs_s.get('route_bearing') if sigs_s.get('route_visible') is True else None
                    if _finite(rb_s) and 20.0 <= abs(float(rb_s)) <= 115.0:
                        cand_s = 'right' if float(rb_s) > 0.0 else 'left'
                        open_s = side_r if cand_s == 'right' else side_l
                        if not _finite(open_s) or float(open_s) >= 0.25:
                            self._names = (cand_s, 'left' if cand_s == 'right' else 'right')
            key = _key(ctx, self._names[0])
            self._orig_key = key
            self._ms = relocate['strafe_ms']
            # v5.9: Break left<->right doorway jamb ping-pong (a->d->a while front_blocked):
            # take a centered half-step into the opening, then chain straight into forward advance!
            if (blocked is True and key is not None and osc['last_key'] is not None
                    and key != osc['last_key'] and osc['osc'] >= 1):
                self._ms = max(220, int(round(relocate['strafe_ms'] * OSC_HALF_STEP_FRAC)))
                self._chain_advance = True
        else:
            key = _key(ctx, 'forward')
            self._orig_key = key
            self._ms = relocate['advance_ms']
            if self._wall_escape or front_alert_deg is not None or chev_push_deg is not None:
                self._in_chained_advance = True           # abort early on CHAIN_BLOCKED_STOP_MS if still blocked
        if key is None:
            return
        self._bearing = 0.0
        if kind == 'advance':
            if wall_escape_bearing is not None:
                self._bearing = wall_escape_bearing
            elif front_alert_deg is not None:
                if abs(front_alert_deg) > MARKER_ALIGN_DEG:
                    self._bearing = front_alert_deg
            elif chev_push_deg is not None:
                if abs(chev_push_deg) > MARKER_ALIGN_DEG:
                    self._bearing = chev_push_deg
            else:
                signals = _signals(ctx)
                if use_sg:
                    # v5.11: Prefer walkable minimap route_bearing over wall-piercing 3D quest marker_bearing!
                    bearing = signals.get('route_bearing') if signals.get('route_visible') is True else None
                    if not _finite(bearing):
                        bearing = signals.get('marker_bearing') if signals.get('marker_seen') is True else None
                else:
                    bearing = signals.get('marker_bearing')
                    if not (signals.get('marker_seen') is True and _finite(bearing)):   # 마커가 없으면 경로 방향을 본다
                        bearing = signals.get('route_bearing') if signals.get('route_visible') is True else None
                if _finite(bearing) and abs(bearing) > MARKER_ALIGN_DEG:
                    self._bearing = float(bearing)
        state['running'] = True
        state['wall_escape'] = self._wall_escape
        ctx.bb.set('combat_relocate', state)
        self._episode = episode
        self._kind = kind
        self._n = state['n'] + 1
        self._key = key
        self._flipped = False
        self._t0 = ctx.now_ns
        self._phase = 'turn' if self._bearing else 'move'
        self._move_t0 = ctx.now_ns
        self._servo_look_ns = None
        self._servo_look_fid = None
        self._servo_va_fid = None
        self._servo_cyan_yaws = []
        self._active = True
        ctx.emit('bt', 'relocate_start', {'n': self._n, 'kind': kind, 'key': key, 'bearing': self._bearing, 'src': src,
                                          'side_l': side_l, 'side_r': side_r, 'front_blocked': blocked})
        stand_before_move(ctx)                             # 웅크렸으면 첫 이동 키보다 먼저 일어선다(U8a)

    def _enter_chained_advance(self, ctx, align_deg: Optional[float] = None) -> bool:
        """Stop peeking strafe once inside an opening (or after half-step) and push forward through it."""
        fwd = _key(ctx, 'forward')
        if fwd is None:
            return False
        total_ms = (ctx.now_ns - self._t0) / 1e6
        rem_budget = max(0.0, self._budget_ms - total_ms)
        adv_ms = min(self._advance_ms, rem_budget)
        if adv_ms < 250.0:
            return False
        if self._key is not None and (self._key.lower() not in ('s', 'r') or _restricted_key_ok(ctx)):
            ctx.actuator.send(Intent('release', key=self._key, tag='relocate'))
        svcs_rel = getattr(ctx, 'services', None)
        chan_rel = svcs_rel.get('channel_controller') if isinstance(svcs_rel, Mapping) else None
        if chan_rel is not None:
            chan_rel.combat_move.release_all(ctx)
            chan_rel.look.reset('combat_reloc')
        self._kind = 'advance'
        self._key = fwd
        self._ms = adv_ms
        self._move_t0 = ctx.now_ns
        self._chain_advance = False
        self._in_chained_advance = True
        self._chain_blocked_ms = 0.0
        turn_deg = 0.0
        if align_deg is not None and abs(align_deg) >= 6.0:
            turn_deg = max(-25.0, min(25.0, float(align_deg)))
        else:
            sigs = _signals(ctx)
            rb = sigs.get('route_bearing') if sigs.get('route_visible') is True else None
            mb = sigs.get('marker_bearing') if sigs.get('marker_seen') is True else None
            if _subgoal_mode(ctx):
                cand = rb if (_finite(rb) and abs(float(rb)) <= 55.0) else (mb if (_finite(mb) and abs(float(mb)) <= 45.0) else None)
            else:
                cand = mb if (_finite(mb) and abs(float(mb)) <= 45.0) else (rb if (_finite(rb) and abs(float(rb)) <= 55.0) else None)
            if cand is not None and abs(float(cand)) > MARKER_ALIGN_DEG:
                turn_deg = max(-35.0, min(35.0, float(cand) * 0.7))
        if abs(turn_deg) >= 6.0:
            units = look_units(ctx.services.get('card'), turn_deg * _config(ctx)['turn_gain'])
            if units != 0:
                _send_look(ctx, units)
        return True

    def _tick_look_servo(self, ctx) -> None:
        """Decouple horizontal head aim from WASD body travel in subgoal mode so exposed/flanking threats stay centered."""
        if (not _subgoal_mode(ctx) or self._wall_escape or self._kind == 'back'
                or (self._orig_kind == 'strafe' and self._in_chained_advance) or not _frame_fresh(ctx)):
            return
        obs = ctx.snap.get('obs')
        fid = getattr(obs, 'frame_id', None)
        obs_t = getattr(obs, 't_ns', None)
        if fid is not None and fid == self._servo_look_fid:
            return
        if self._servo_look_ns is not None and 0.0 <= (ctx.now_ns - self._servo_look_ns) / 1e6 < RELOCATE_LOOK_INTERVAL_MS:
            return
        last_act = getattr(ctx.actuator, 'last_look_ns', None)
        if _finite(last_act) and _finite(obs_t) and float(obs_t) <= float(last_act) + LOOK_SETTLE_MS * 1_000_000:
            return
        if self._kind == 'advance' and _depth_signals(ctx)[0] is True:
            return
        svcs = ctx.services
        tracker = svcs.get('threat_tracker')
        dec = tracker.last_decision if tracker is not None else None
        sigs_lk = _signals(ctx)
        target_yaw: Optional[float] = None
        va_fid: Any = None
        pivot_wy: Optional[float] = None
        if dec is not None and not dec.occluded and sigs_lk.get('reticle_state') != 'red':
            byaw = _current_body_yaw(ctx)
            cand_yaw = float(dec.rel_yaw_deg)
            live_cyan_hit = sigs_lk.get('reticle_state') == 'cyan' and abs(cand_yaw) <= 10.0
            if not live_cyan_hit and not _servo_yaw_cyan_blocked(ctx, cand_yaw, byaw, self._servo_cyan_yaws):
                if self._kind == 'advance':
                    if dec.on_screen and dec.confirmed_visual and abs(cand_yaw) <= RELOCATE_ADVANCE_MAX_YAW_DEG:
                        target_yaw = cand_yaw
                elif dec.kind == 'hit':
                    if not self._started_blocked:
                        target_yaw = cand_yaw
                elif dec.kind == 'radar':
                    max_d = RELOCATE_BLOCKED_ALERT_DIST if self._started_blocked else RELOCATE_ALERT_LOOK_MAX_DIST
                    if dec.has_radar_dist and _finite(dec.radar_dist_px) and 0.0 <= float(dec.radar_dist_px) <= max_d:
                        target_yaw = cand_yaw
                else:
                    target_yaw = cand_yaw
        if target_yaw is None and (dec is None or not dec.occluded):
            target_yaw, va_fid, pivot_wy = _relocate_look_yaw(
                ctx, self._kind, self._started_blocked, last_act, self._servo_va_fid, self._servo_cyan_yaws,
            )
        if target_yaw is None:
            return
        target_yaw = ((target_yaw + 180.0) % 360.0) - 180.0
        if abs(target_yaw) < RELOCATE_LOOK_DEADZONE_DEG:
            return
        if self._kind == 'advance' and abs(target_yaw) > RELOCATE_ADVANCE_MAX_YAW_DEG:
            return
        max_step = RELOCATE_ADVANCE_MAX_STEP_DEG if self._kind == 'advance' else RELOCATE_LOOK_MAX_STEP_DEG
        chan = svcs.get('channel_controller')
        if chan is not None:
            sent_ok = chan.look.send_track(
                ctx, 'combat_reloc', target_yaw,
                max_vel_deg=max_step, max_accel_deg=18.0,
                gain=RELOCATE_LOOK_GAIN, deadband_deg=RELOCATE_LOOK_DEADZONE_DEG,
            )
        else:
            step_deg = max(-max_step, min(max_step, target_yaw * RELOCATE_LOOK_GAIN))
            if not turn_allowed(ctx, step_deg):
                return
            units = look_units(svcs.get('card'), step_deg)
            sent_ok = units != 0 and bool(_send_look(ctx, units))
        if sent_ok:
            self._servo_look_ns = ctx.now_ns
            self._servo_look_fid = fid
            if va_fid is not None:
                self._servo_va_fid = va_fid
            if pivot_wy is not None:
                kept = [cy for cy in self._servo_cyan_yaws if _rb_diff_deg(pivot_wy, cy) >= CYAN_ALT_MIN_SEP_DEG * 0.6]
                kept.append(pivot_wy)
                self._servo_cyan_yaws = kept[-3:]

    def _tick_aux_move(self, ctx, lease: int) -> None:
        """Apply collision-aware orthogonal axis hold via MoveChannel (never shares a key with ``self._key``)."""
        if (not _subgoal_mode(ctx) or self._wall_escape or self._kind not in ('strafe', 'advance')
                or (self._orig_kind == 'strafe' and self._in_chained_advance)):
            return
        svcs = ctx.services
        costmap = svcs.get('local_costmap')
        chan = svcs.get('channel_controller')
        byaw = _current_body_yaw(ctx)
        if costmap is None or chan is None or byaw is None:
            return
        tracker = svcs.get('threat_tracker')
        dec = tracker.last_decision if tracker is not None else None
        tgt_yaw = float(dec.rel_yaw_deg) if dec is not None else 0.0
        tgt_dist = dec.dist_px if dec is not None else None
        flanks = dec.flank_bearings_deg if dec is not None else ()
        right_k = _key(ctx, 'right')
        s_sign = 1 if (self._key == right_k or self._open_hint_side == 'right') else -1
        blk_now = ctx.bb.get('blocked') is True
        if self._kind == 'strafe':
            allow_back = _restricted_key_ok(ctx)
            fwd_v, _ = costmap.best_combat_move_vec(
                tgt_yaw, byaw, preferred_strafe_sign=s_sign,
                want_advance=False, target_dist_px=tgt_dist, flank_bearings_deg=flanks,
                lock_side=float(s_sign), allow_back=allow_back,
            )
            chan.combat_move.apply_fwd(ctx, fwd_v, lease_ms=lease, force_change=blk_now, allow_back=allow_back)
        else:
            _, side_v = costmap.best_combat_move_vec(
                tgt_yaw, byaw, preferred_strafe_sign=s_sign,
                want_advance=True, target_dist_px=tgt_dist, flank_bearings_deg=flanks,
                lock_fwd=1.0,
            )
            chan.combat_move.apply_side(ctx, side_v, lease_ms=lease, force_change=blk_now)

    def tick(self, ctx) -> Status:
        if not self._active:
            return self._result
        if not _can_fire(ctx) or _hp_dead(ctx):
            return self._finish(ctx, 'combat_off', FAILURE)
        dt_ms = min(500.0, max(0.0, (ctx.now_ns - self._last_tick_ns) / 1e6))
        self._last_tick_ns = ctx.now_ns
        if self._phase == 'turn':
            gain_t = 0.85 if self._wall_escape else _config(ctx)['turn_gain']
            turn_u = look_units(ctx.services.get('card'), self._bearing * gain_t)
            ok_turn = _send_turn(ctx, turn_u) if self._wall_escape else _send_look(ctx, turn_u)
            if not ok_turn:
                return self._finish(ctx, 'refused', FAILURE)
            self._phase = 'move'
            self._move_t0 = ctx.now_ns
            return RUNNING
        elapsed = (ctx.now_ns - self._move_t0) / 1e6
        # v5.9 Layer 1: Mid-strafe doorway capture — stop immediately when peeking out reveals
        # an open center doorway (instead of overshooting straight behind the opposite doorjamb!).
        if self._kind == 'strafe' and self._started_blocked and elapsed >= DOOR_CAPTURE_MIN_MS:
            vt = _view_t_ns(ctx)
            if vt is not None and vt != self._start_view_t:
                cur_blk, _, _ = _depth_signals(ctx)
                open_deg = _center_opening_deg(ctx) if cur_blk is False else None
                if cur_blk is False and open_deg is not None:
                    if self._enter_chained_advance(ctx, align_deg=open_deg):
                        elapsed = 0.0
        if self._in_chained_advance:
            if ctx.bb.get('blocked') is True:
                self._chain_blocked_ms += dt_ms
                if self._chain_blocked_ms >= CHAIN_BLOCKED_STOP_MS:
                    return self._finish(ctx, 'done', SUCCESS)
            else:
                self._chain_blocked_ms = max(0.0, self._chain_blocked_ms - dt_ms)
        if elapsed >= self._ms:
            # v5.9 Layer 2: After an oscillation-breaker half-step, push forward through the gap!
            if self._kind == 'strafe' and self._chain_advance:
                if self._enter_chained_advance(ctx, align_deg=_center_opening_deg(ctx)):
                    elapsed = 0.0
                else:
                    return self._finish(ctx, 'done', SUCCESS)
            else:
                return self._finish(ctx, 'done', SUCCESS)
        if (self._kind == 'strafe' and not self._flipped and elapsed >= BLOCKED_FLIP_MS
                and ctx.bb.get('blocked') is True):
            other = _key(ctx, self._names[1])
            if other is not None:
                ctx.actuator.send(Intent('release', key=self._key, tag='relocate'))
                self._key = other
                self._flipped = True
                self._move_t0 = ctx.now_ns                # 반대쪽도 strafe_ms
                elapsed = 0.0
        if self._key is not None and self._key.lower() in ('s', 'r') and not _restricted_key_ok(ctx):
            return self._finish(ctx, 'combat_off', FAILURE)
        lease = max(1, min(LEASE_MS, int(self._ms - elapsed)))
        if not ctx.actuator.send(Intent('hold', key=self._key, ms=lease, tag='relocate')):
            return self._finish(ctx, 'refused', FAILURE)
        self._tick_aux_move(ctx, lease)
        self._tick_look_servo(ctx)
        return RUNNING

    def halt(self, ctx) -> None:
        if self._active:
            self._finish(ctx, 'halted', FAILURE)

    def _finish(self, ctx, reason: str, status: Status) -> Status:
        self._active = False
        self._result = status
        if self._key is not None and (self._key.lower() not in ('s', 'r') or _restricted_key_ok(ctx)):
            ctx.actuator.send(Intent('release', key=self._key, tag='relocate'))
        svcs_rel = getattr(ctx, 'services', None)
        chan_rel = svcs_rel.get('channel_controller') if isinstance(svcs_rel, Mapping) else None
        if chan_rel is not None:
            chan_rel.combat_move.release_all(ctx)
            chan_rel.look.reset('combat_reloc')
        state = _state(ctx, self._episode)
        state['running'] = False
        state['wall_escape'] = False
        if reason != 'halted':                        # 다른 가지가 끊은 옮기기는 진척이 아니고, 수도 올리지 않는다(다시 같은 것을 한다)
            state['last_end_ns'] = ctx.now_ns
            state['n'] += 1
            state['strafes'] += self._orig_kind == 'strafe'
            if getattr(self, '_chev_push', False):
                state['chev_pushes'] = int(state.get('chev_pushes', 0)) + 1
            elif _last_attack_ns(ctx, self._episode) > float(state.get('chev_t_ns') or 0.0):
                state['chev_pushes'] = 0
            osc = _osc_state(ctx, self._episode)
            if self._orig_kind == 'back':
                osc['last_key'] = None
                osc['osc'] = 0
                osc['backed'] = True
            elif self._orig_kind == 'strafe' and not self._in_chained_advance and self._orig_key is not None:
                if osc['last_key'] is not None and self._orig_key != osc['last_key']:
                    osc['osc'] = int(osc.get('osc', 0)) + 1
                else:
                    osc['osc'] = 0
                osc['last_key'] = self._orig_key
                osc['wall_strafes'] = (int(osc.get('wall_strafes', 0)) + 1) if self._started_blocked else 0
                if not self._started_blocked:
                    osc['backed'] = False
            else:
                osc['last_key'] = None
                osc['osc'] = 0
                osc['wall_strafes'] = 0
                osc['backed'] = False
            osc['last_end_ns'] = ctx.now_ns
            ctx.bb.set(_OSC_BB_KEY, osc)
        ctx.bb.set('combat_relocate', state)
        ctx.emit('bt', 'relocate_end', {'reason': reason, 'ms': int((ctx.now_ns - self._t0) / 1e6),
                                        'flipped': self._flipped})
        return status


def relocate_ms(relocate: dict) -> float:
    """옮기기 한 번을 감싸는 Timeout. 옆걸음은 막혀 바꾸면 두 번 누르고, 돌기 한 틱과 단계 넘김이 있어 1초를 둔다."""
    return max(2 * relocate['strafe_ms'], relocate['advance_ms']) + 1000


def register_relocate_leaves(registry: Any) -> None:
    registry.register_condition('relocate_ready', relocate_ready)
    registry.register_action('combat_relocate', CombatRelocate)
