"""맞은 쪽으로 돌기 BT 잎(카드 mission.combat.hit_turn, 12-05 Head U4b).

  조건  hit_turn_ready, hit_turn_holding
  행동  turn_to_hit(즉시형)

왜 있나: 45차 20261205-201459는 발사가 0이었다. HP 14~36으로 벽에 붙어 벽만 보고 있었고 피격 방향 호는 등 뒤에 계속 떴다. 전투
관측 318개 가운데 hit_direction_deg가 읽힌 것이 220개, 교전 5번은 모두 halted에 발사 0이었고 자리 옮기기(relocate) 28번이 벽 앞에서
맴돌았다. 해골·갈매기표·마름모는 화면 안의 표적이라 등 뒤에서 맞으면 하나도 보이지 않는다. 그래서
- 전투 신호 combat이 True 그 자체인 게임 화면에서 |hit_direction_deg| > min_deg(60)가 같은 부호로 연속 streak(2)관측(서로 다른
  frame_id)이면 그 방향으로 마우스로 가로만 돈다(deg x gain, look_units, _send_look이 MAX_MOVE 넘는 각을 나눠 보낸다). 세로 없음, 발사 없음.
  이 연속 수는 MissionMonitor가 센다(bb.hit_dir_streak). 돌고 나면 앞이 적 쪽이라 교전·갈매기표·조준선 빨강 발사 가지가 쏠 수 있다.
- 돈 뒤 hold_ms(1200) 동안은 자리 옮기기·물러나기·제자리 서기·route로 돌아가지 않고 제자리에 선다(hit_turn_holding → noop). 그 사이
  교전·갈매기표·빨강 발사 가지는 이 가지보다 앞이라 여전히 이긴다.
- 돌기는 gap_ms(2000)에 한 번까지(부호와 상관없이: 빙빙 돌기 방지). 연속을 이루는 관측은 모두 마지막 돌기 + LOOK_SETTLE_MS 뒤의
  것이어야 한다(돌기 전 낡은 호로 또 돌지 않게. 잎은 bb.hit_dir_streak.recent_ns의 최근 streak번째 시각으로 본다). MissionMonitor가 돌기 + 안정 시간 이전에 찍은 관측은 건너뛰고
  돌기 전에 시작한 연속은 돌기 뒤 첫 유효 관측에서 새로 시작한다. 그래서 호가 같은 부호로 끊기지 않고 이어져도(첫 돌기가 덜 돌았거나 공격자가
  계속 등 뒤일 때) 돌기 뒤 streak관측이 다시 모이고 gap_ms가 지나면 다시 돈다. 공격자가 바로 뒤라 각의 부호가 ±180 근처에서 뒤집혀도
  MissionMonitor가 |각| >= 150인 연속은 이어 센다(sign은 마지막 값이고 돌기는 마지막 각으로 한다).
  다시 돌기(마지막 돌기 뒤 두 번째부터)는 돌기 뒤 새 피격(bb.hit_ns > 마지막 돌기 + LOOK_SETTLE_MS, MissionMonitor가 체력 감소로 쓴다)이 있거나 지금 각이
  마지막 돌기 각과 원형 차이로 RETURN_DEG(30도) 이상 다를 때만 한다(호가 화면에 고정돼 돌아도 같은 각으로 남는 경우나 낡은 호로 2초마다
  또 도는 것을 막는다). 연속 시작 시각은 마지막 돌기만이 아니라 마지막 시점 이동(ctx.actuator.last_look_ns: 교전 조준·엄폐물 돌기·옮기기 돌기
  포함) + LOOK_SETTLE_MS보다도 뒤여야 한다(MissionMonitor는 이 시점 이동을 몰라도 된다: 잎이 연속의 최근 streak번째 관측 시각이 경계 뒤인지 보니, 다른 잎의 돌기가 끼어도 그 뒤 streak관측이 쌓이면 돈다).
- 안전: dying 믿음·게임 화면 밖·전투 꺼짐·체력 0(_hp_dead)이면 돌지도 서지도 않는다. 돌려면 프레임이 신선해야 한다(_frame_fresh).
  물러나기(bb.combat_retreat.running)나 빠져나가기(bb.combat_breakaway.running)가 도는 중이면 끊지 않는다(돌지 않는다).
  자리 옮기기는 끊어도 된다(halted 뒤 같은 종류로 다시 시작한다, mission_relocate).
- 목표 바로 앞·돌파 중에는 실제로 돌 각(deg x gain)이 경로 방위에서 크게 벗어나면 돌지 않는다(U14, mission_goal.turn_allowed,
  카드 mission.combat.goal_guard).
새 키는 없다(마우스 시점만).

U4c(12-05 Head, 53차 20261205-214350: 38번 돌아 발사가 7발로 줄고 자리 옮기기 51번이 사격 시간을 먹었다):
- 정면에 쏠 대상이 있으면 돌지 않는다: bb.combat_target_ns(MissionMonitor가 전투 신호 True인 gameplay 유효 프레임에서 조준선 빨강·갈매기표·enemy_seen 중
  하나가 보인 관측 시각)가 target_ms(1000) 안이면 hit_turn_ready는 거짓이다(그 사이 교전·갈매기표·빨강 발사 가지가 쏜다).
- 돌기 간격 gap_ms 4000, 돈 뒤 서기 hold_ms 1500(hit_hold 가지가 cover·retreat·relocate보다 앞이라 그 사이 그들도 못 돈다).
- 바로 뒤: 연속 관측이 모두 |각| > behind_deg(145)(MissionMonitor가 bb.hit_dir_streak.behind_n으로 센다)이고 behind_n이 streak 이상이면 gain 대신
  behind_gain(1.0)으로 한 번 크게 돈다(70~140도에서는 호 각 변화가 실제 회전의 약 2배라 gain 0.5지만 140도를 넘는 큰 각에서는 약 1.3배로 줄어
  0.5로 돌면 최소 |각| 중앙값이 96도였다). 그 뒤 gap_ms 동안은 다시 돌지 않는다(gap이 덮는다).

R9 2안의 mission 몫(12-05 Head, 54차 20261205-215246: 처음 마커 10 m까지 갔는데 마지막 41.6초 동안 hit_turn 13번이 경로 돌아가기를 깼고 사격은 0발):
전투 유지 상한 뒤에는 task_mission이 실패해 route 가지가 도는데 hit_turn 가지는 combat_on에 걸려 있지 않아 route를 끊는다. route 벽 훑기 중에는
bb.route_scan_active가 True 그 자체이다(다른 브랜치의 route가 쓴다, 여기서는 키 이름만 읽는다). bb.route_scan_until_ns가 정수이면
now_ns <= until일 때만 훑기 중이다(지났으면 active여도 훑기가 아니다). until이 None·없으면 active만 본다(_route_scanning). 훑기 중에는
- 돌기 최소 간격은 gap_ms 대신 scan_gap_ms(6000)다.
- 돈 뒤 서기(hit_turn_holding)를 하지 않는다: 돌기를 마치면 트리가 원래 동작(route 훑기)으로 돌아간다.
- 마지막 돌기 뒤 hold_ms 안에는 relocate가 시작하지 않는다(scan_hold, mission_relocate.relocate_ready가 쓴다).
정면에 쏠 대상이 있으면 사격이 먼저인 것(target_ms)은 그대로다.

카드 mission.combat.hit_turn {min_deg 기본 60, streak 기본 2, gap_ms 기본 2000, hold_ms 기본 1200, gain 기본 1.0, target_ms 기본 1000,
behind_deg 기본 145(MissionMonitor가 읽는다), behind_gain 기본 1.0, scan_gap_ms 기본 6000}. 절이 없으면 조건은
거짓이고 행동은 FAILURE다(트리에도 가지가 없다). 피격 방향 지각(perception.hit_direction)이 있어야 신호가 온다(카드 검증).

블랙보드: MissionMonitor가 bb.hit_dir_streak {'n', 'sign', 'deg'(마지막 값), 'frame_id', 't0_ns'(연속을 시작한 관측 시각), 'recent_ns'(현재 연속의 최근 유효 관측 시각 최대 8개, 오래된 것부터), 't_ns', 'behind_n'(바로 뒤 연속 수)}를 쓰고
bb.combat_target_ns(정면 대상을 마지막으로 본 관측 시각, 죽으면 None)를 쓴다.
이 잎이 bb.combat_hit_turn {'t_ns'(돈 시각), 'deg', 'frame_id'}를 쓴다(돈 뒤에만).
사건: hit_turn{deg, units, behind, gain}(src bt, units는 보낸 가로 단위 합, behind는 바로 뒤 큰 돌기였는지, gain은 쓴 배율).
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Optional
import math

from agent.contracts import Status
from agent.control.smooth_motor import plan_scurve_units
from agent.runtime.leaves import _send_look, look_units
from agent.runtime.mission_combat import (LOOK_SETTLE_MS, _finite, _frame_fresh, _hp_dead, _in_gameplay, _pos, _signals,
                                          breaking_through)
from agent.runtime.mission_goal import turn_allowed

SUCCESS, FAILURE = Status.SUCCESS, Status.FAILURE

DEFAULT_MIN_DEG = 60.0
DEFAULT_STREAK = 2
DEFAULT_GAP_MS = 2000.0
DEFAULT_HOLD_MS = 1200.0
DEFAULT_GAIN = 1.0
DEFAULT_TARGET_MS = 1000.0
DEFAULT_BEHIND_GAIN = 1.0
DEFAULT_SCAN_GAP_MS = 6000.0
BEHIND_REPEAT_GAP_MS = 3200.0                        # v5.15: prevent 180<->180 sandwich whip every 1.6s when flanked both sides
RETURN_DEG = 30.0                                    # 새 피격 없이 다시 돌려면 마지막 돌기 각과 이만큼(원형 차이) 달라야 한다
SMOOTH_CHUNK_UNITS = 280
DEFAULT_RADAR_MIN_DEG = 45.0
DEFAULT_RADAR_MAX_DIST = 48.0
DEFAULT_RADAR_GAP_MS = 2200.0
DEFAULT_RADAR_GAIN = 0.85
DEFAULT_RADAR_TARGET_MS = 1100.0
RADAR_FIRE_QUIET_MS = 1000.0
RADAR_REPEAT_WINDOW_MS = 4500.0
RADAR_REPEAT_DEG = 25.0
RADAR_AFTER_HIT_TURN_MS = 1800.0                     # v5.23: let player acquire attacker hit_turn just faced
RADAR_FLIP_WINDOW_MS = 5000.0                        # v5.23: block +-110 deg alternating radar ping-pong without fresh hit
RADAR_FLIP_MIN_DEG = 60.0
SUBGOAL_FLANK_DEG = 115.0                            # v5.29: 115..145 deg rear-flank hit arc snaps ~0.75x in 1 turn
SUBGOAL_FLANK_GAIN = 0.75
CLOSE_RADAR_DIST_PX = 24.0                           # v5.59 (subgoal): alerted close flanker overrides relocate/stalled chevron
POINT_BLANK_RADAR_DIST_PX = 16.0                     # v5.59 (subgoal): immediate threat touching player bypasses quiet grace
CLOSE_RADAR_MIN_DEG = 30.0
POINT_BLANK_RADAR_GAP_MS = 900.0
CLOSE_RADAR_GAP_MS = 1600.0                          # v6.6: avoid 0.9s back-to-back spin on 16..24px contacts while settling
CLOSE_RADAR_ACTIVE_MS = 850.0                        # protect live fire / red reticle lock from close radar preemption
CLOSE_RADAR_CUE_STALL_MS = 1500.0                    # let an unblocked on-screen chevron fire before close radar pulls away
CLOSE_RADAR_AFTER_HIT_MS = 700.0
CLOSE_RADAR_REPEAT_WINDOW_MS = 2000.0
CLOSE_RADAR_FLIP_WINDOW_MS = 2200.0
SUBGOAL_FLANK_OVERRIDE_DEG = 65.0                    # v5.59 (subgoal): fresh flank/rear hit overrides unshootable target_ns
SUBGOAL_FLANK_OVERRIDE_HIT_MS = 1200.0
SUBGOAL_FLANK_OVERRIDE_FIRE_MS = 800.0


def _subgoal_mode(ctx) -> bool:
    svcs = getattr(ctx, 'services', None)
    return isinstance(svcs, Mapping) and svcs.get('subgoal_monitor') is not None


def _within_ms(now_ns: int, ts: Any, window_ms: float) -> bool:
    return _finite(ts) and 0.0 <= (now_ns - float(ts)) / 1e6 <= window_ms


def _close_alert(sigs: Mapping[str, Any], max_dist: float) -> Optional[tuple[float, float]]:
    """Return ``(bearing_deg, dist_px)`` for a live alerted red minimap enemy inside the close off-axis zone."""
    b_raw, d_raw = sigs.get('threat_alert_bearing_deg'), sigs.get('threat_alert_dist')
    if not (_finite(b_raw) and _finite(d_raw)):
        return None
    df = float(d_raw)
    bf = ((float(b_raw) + 180.0) % 360.0) - 180.0
    if 0.0 <= df <= min(CLOSE_RADAR_DIST_PX, max_dist) and abs(bf) >= CLOSE_RADAR_MIN_DEG:
        return bf, df
    return None


def _actively_engaging_live(ctx, sigs: Mapping[str, Any], window_ms: float) -> bool:
    """True when actively locked on a confirmed skull/red reticle or shooting/hitting within ``window_ms``."""
    if sigs.get('enemy_seen') is True or sigs.get('reticle_state') == 'red':
        return True
    bb = getattr(ctx, 'bb', None)
    if bb is None:
        return False
    return _within_ms(ctx.now_ns, bb.get('combat_fire_ns'), window_ms) or _within_ms(ctx.now_ns, bb.get('aim_good_ns'), window_ms)


def _send_turn(ctx, units: int) -> bool:
    """Send horizontal turn units with exact-sum S-curve splitting for large (>280) rear/flank turns."""
    tot = int(units)
    if abs(tot) <= SMOOTH_CHUNK_UNITS:
        return bool(_send_look(ctx, tot))
    # Sine-bell peak weight is ~pi/2 (1.57x) the mean chunk, so scale part count to keep peak <= SMOOTH_CHUNK_UNITS
    parts = max(3, int(math.ceil(abs(tot) * 1.65 / float(SMOOTH_CHUNK_UNITS))))
    for step in plan_scurve_units(tot, max_chunk=max(16, int(SMOOTH_CHUNK_UNITS // 1.65)), max_parts=parts):
        if not _send_look(ctx, int(step)):
            return False
    return True


def _radar_spec(ctx) -> Optional[dict]:
    """Optional mission.combat.reflex minimap radar pre-turn spec (enabled only when radar_turn is True)."""
    card = ctx.services.get('card') if isinstance(getattr(ctx, 'services', None), Mapping) else None
    mission_fn = getattr(card, 'mission', None)
    mission = mission_fn() if callable(mission_fn) else None
    combat = mission.get('combat') if isinstance(mission, dict) else None
    rfx = combat.get('reflex') if isinstance(combat, dict) and isinstance(combat.get('reflex'), dict) else None
    if rfx is None or rfx.get('radar_turn') is not True:
        return None
    ht = combat.get('hit_turn') if isinstance(combat.get('hit_turn'), dict) else {}
    return {
        'min_deg': _pos(rfx, 'radar_min_deg', DEFAULT_RADAR_MIN_DEG),
        'max_dist': _pos(rfx, 'radar_max_dist', DEFAULT_RADAR_MAX_DIST),
        'gap_ms': _pos(rfx, 'radar_gap_ms', DEFAULT_RADAR_GAP_MS),
        'gain': _pos(rfx, 'radar_gain', DEFAULT_RADAR_GAIN),
        'target_ms': _pos(rfx, 'radar_target_ms', DEFAULT_RADAR_TARGET_MS),
        'scan_gap_ms': _pos(ht, 'scan_gap_ms', DEFAULT_SCAN_GAP_MS),
    }


def _spec(ctx) -> Optional[dict]:
    """mission.combat.hit_turn 절(빠진 값은 기본값). 절이 없으면 None."""
    card = ctx.services.get('card')
    mission_fn = getattr(card, 'mission', None)
    mission = mission_fn() if callable(mission_fn) else None
    combat = mission.get('combat') if isinstance(mission, dict) else None
    clause = combat.get('hit_turn') if isinstance(combat, dict) else None
    if not isinstance(clause, dict):
        return None
    streak = clause.get('streak', DEFAULT_STREAK)
    svcs = getattr(ctx, 'services', None)
    use_rfx = isinstance(svcs, Mapping) and svcs.get('subgoal_monitor') is not None
    rfx = combat.get('reflex') if (use_rfx and isinstance(combat.get('reflex'), dict)) else {}
    return {
        'min_deg': _pos(rfx, 'hit_min_deg', _pos(clause, 'min_deg', DEFAULT_MIN_DEG)),
        'streak': int(streak) if _finite(streak) and streak >= 1 and streak == int(streak) else DEFAULT_STREAK,
        'gap_ms': _pos(rfx, 'hit_gap_ms', _pos(clause, 'gap_ms', DEFAULT_GAP_MS)),
        'hold_ms': _pos(rfx, 'hit_hold_ms', _pos(clause, 'hold_ms', DEFAULT_HOLD_MS)),
        'gain': _pos(clause, 'gain', DEFAULT_GAIN),
        'target_ms': _pos(rfx, 'hit_target_ms', _pos(clause, 'target_ms', DEFAULT_TARGET_MS)),
        'behind_gain': _pos(clause, 'behind_gain', DEFAULT_BEHIND_GAIN),
        'scan_gap_ms': _pos(clause, 'scan_gap_ms', DEFAULT_SCAN_GAP_MS),
    }


def _route_scanning(ctx) -> bool:
    """route 벽 훑기 중(R9): bb.route_scan_active가 True 그 자체이고, bb.route_scan_until_ns가 정수이면 now_ns <= until일 때만이다
    (now가 지났으면 active여도 무시). until이 None·없음(정수가 아님)이면 active만 본다."""
    bb = getattr(ctx, 'bb', None)
    if bb is None or bb.get('route_scan_active') is not True:
        return False
    until = bb.get('route_scan_until_ns')
    if isinstance(until, int) and not isinstance(until, bool):
        return ctx.now_ns <= until
    return True


def _alive_in_combat(ctx) -> bool:
    """전투 신호가 True 그 자체이고 게임 화면이고(dying은 게임 화면이 아니다) 체력으로 죽지 않았다."""
    return _signals(ctx).get('combat') is True and _in_gameplay(ctx) and not _hp_dead(ctx)


def _last_turn(ctx) -> Optional[dict]:
    last = ctx.bb.get('combat_hit_turn') if getattr(ctx, 'bb', None) is not None else None
    return last if isinstance(last, dict) and _finite(last.get('t_ns')) else None


def _angle_diff(a: float, b: Any) -> float:
    """두 각(도)의 원형 차이 0..180. b가 숫자가 아니면 180(비교할 수 없으면 다르다고 본다)."""
    if not _finite(b):
        return 180.0
    return abs((a - b + 180.0) % 360.0 - 180.0)


def _running(ctx, name: str) -> bool:
    state = ctx.bb.get(name)
    return isinstance(state, dict) and state.get('running') is True


def _gain(ctx, spec: dict) -> tuple[bool, float]:
    """(바로 뒤 큰 돌기인지, 호 각에 곱할 배율). 바로 뒤 연속 수는 MissionMonitor가 센다(bb.hit_dir_streak.behind_n, 카드 behind_deg)."""
    streak = ctx.bb.get('hit_dir_streak')
    behind_n = streak.get('behind_n')
    behind = _finite(behind_n) and behind_n >= spec['streak']
    if behind:
        return True, spec['behind_gain']
    svcs = getattr(ctx, 'services', None)
    if isinstance(svcs, Mapping) and svcs.get('subgoal_monitor') is not None:
        deg = streak.get('deg')
        if _finite(deg) and abs(float(deg)) >= SUBGOAL_FLANK_DEG:
            return False, min(spec['behind_gain'], max(spec['gain'], SUBGOAL_FLANK_GAIN))
    return False, spec['gain']


CYAN_COVER_BYPASS_MS = 3000.0
CYAN_HIT_FRESH_MS = 2500.0


def _front_cover_blocked(ctx) -> bool:
    """True when the front view is cover-blocked (cyan reticle) or an unshootable subgoal flank hit lands,
    no recent shot landed, and the player took fresh HP damage (lets hit_turn snap to a flanker/rear attacker)."""
    sigs = _signals(ctx)
    hit_ns = ctx.bb.get('hit_ns')
    if not _within_ms(ctx.now_ns, hit_ns, CYAN_HIT_FRESH_MS):
        return False
    fire_ns = ctx.bb.get('combat_fire_ns')
    streak = ctx.bb.get('hit_dir_streak')
    deg = streak.get('deg') if isinstance(streak, dict) else None
    if sigs.get('reticle_state') == 'cyan':
        cyan_end = ctx.bb.get('combat_cyan_end_ns')
        if _within_ms(ctx.now_ns, cyan_end, CYAN_COVER_BYPASS_MS):
            if not (_finite(fire_ns) and float(fire_ns) >= float(cyan_end)):
                return True
        # v5.9: Strong rear/flank hit (|deg| >= 100) while reticle is stuck cyan and no shot in 1s
        if (_finite(deg) and abs(float(deg)) >= 100.0
                and _within_ms(ctx.now_ns, hit_ns, 1200.0)
                and not _within_ms(ctx.now_ns, fire_ns, 1000.0)):
            return True
    # v5.59 (subgoal): Fresh strong flank/rear hit overrides an unshootable non-skull/non-red target window
    # even when reticle_state flickers 'unknown' between cover cyan samples.
    if (_subgoal_mode(ctx) and not _actively_engaging_live(ctx, sigs, SUBGOAL_FLANK_OVERRIDE_FIRE_MS)
            and _finite(deg) and abs(float(deg)) >= SUBGOAL_FLANK_OVERRIDE_DEG
            and _within_ms(ctx.now_ns, hit_ns, SUBGOAL_FLANK_OVERRIDE_HIT_MS)):
        return True
    return False


def _turn_deg(ctx, spec: Optional[dict]) -> Optional[float]:
    """지금 돌 호 각(도, 부호 있음. 실제로 돌 각은 여기에 _gain 배율). 문 하나라도 어긋나면 None."""
    if spec is None or not _alive_in_combat(ctx) or not _frame_fresh(ctx):
        return None
    if _running(ctx, 'combat_retreat') or _running(ctx, 'combat_breakaway'):
        return None
    target = ctx.bb.get('combat_target_ns')
    if _finite(target) and ctx.now_ns - target < spec['target_ms'] * 1_000_000 and not _front_cover_blocked(ctx):
        return None                                                  # 정면에 쏠 대상이 최근에 보였다: 돌지 않고 쏜다(U4c)
    obs = ctx.snap.get('obs')
    streak = ctx.bb.get('hit_dir_streak')
    if obs is None or not isinstance(streak, dict) or streak.get('frame_id') != obs.frame_id:
        return None
    n, deg, recent = streak.get('n'), streak.get('deg'), streak.get('recent_ns')
    if not (_finite(n) and n >= spec['streak'] and _finite(deg) and abs(deg) > spec['min_deg']
            and isinstance(recent, list) and recent and all(_finite(t) for t in recent)):
        return None
    oldest = recent[-min(spec['streak'], len(recent))]                # 연속의 최근 streak관측 가운데 가장 오래된 것
    last = _last_turn(ctx)
    looked = getattr(ctx.actuator, 'last_look_ns', None)             # 교전 조준 등 다른 시점 이동도 호의 기준 화면을 바꾼다
    edges = [t for t in (last['t_ns'] if last is not None else None, looked) if _finite(t)]
    if edges and oldest <= max(edges) + LOOK_SETTLE_MS * 1_000_000:   # 최근 streak관측에 시점 이동 전(또는 직후 안정 전) 관측이 낀다
        return None
    if last is not None:
        base_gap = spec['scan_gap_ms'] if _route_scanning(ctx) else spec['gap_ms']
        svcs = getattr(ctx, 'services', None)
        if (isinstance(svcs, Mapping) and svcs.get('subgoal_monitor') is not None
                and _finite(last.get('deg')) and abs(float(last['deg'])) >= 145.0 and _gain(ctx, spec)[0]):
            base_gap = max(base_gap, BEHIND_REPEAT_GAP_MS)
        if (ctx.now_ns - last['t_ns']) / 1e6 < base_gap:
            return None                                              # 훑기 중에는 간격이 더 길다(R9: 돌기가 훑기를 끊는다)
        hit = ctx.bb.get('hit_ns')
        if not (_finite(hit) and hit > last['t_ns'] + LOOK_SETTLE_MS * 1_000_000) and _angle_diff(deg, last.get('deg')) < RETURN_DEG:
            return None                                              # 새 피격도 없고 각도 그대로: 같은 호로 또 돌지 않는다
    if not turn_allowed(ctx, deg * _gain(ctx, spec)[1]):             # 목표 앞·돌파 중에는 경로 반대로 돌려세우지 않는다(U14)
        return None
    return float(deg)


def hit_turn_ready(ctx) -> bool:
    """맞은 쪽으로 돌 때다(_turn_deg, 모듈 설명의 문 전부)."""
    return _turn_deg(ctx, _spec(ctx)) is not None


def turn_to_hit(ctx) -> Status:
    """호 쪽으로 deg x gain만큼 가로로 돈다(move만, 발사 없음). 문을 다시 확인해 어긋나면 FAILURE, 입력이 거절되면 FAILURE.
    돈 뒤 bb.combat_hit_turn을 쓰고 사건 hit_turn{deg, units}을 낸다."""
    spec = _spec(ctx)
    deg = _turn_deg(ctx, spec)
    if deg is None:
        return FAILURE
    behind, gain = _gain(ctx, spec)
    units = look_units(ctx.services.get('card'), deg * gain)
    if not _send_turn(ctx, units):
        return FAILURE
    ctx.bb.set('combat_hit_turn', {'t_ns': ctx.now_ns, 'deg': deg, 'frame_id': ctx.snap.get('obs').frame_id})
    ctx.emit('bt', 'hit_turn', {'deg': deg, 'units': units, 'behind': behind, 'gain': gain})
    return SUCCESS


def _radar_target(ctx, spec: Optional[dict]) -> Optional[tuple[float, float]]:
    """Return ``(bearing_deg, dist_px)`` for a close flank/rear minimap threat icon when no front target exists.

    In subgoal mode, a close alerted red minimap enemy (``dist <= CLOSE_RADAR_DIST_PX``, ``|bearing| >= CLOSE_RADAR_MIN_DEG``)
    may also interrupt ``combat_relocate`` or a stalled/cover-blocked non-skull cue whenever the player is not actively
    locked onto a skull/red reticle or landing shots.
    """
    if spec is None or not _alive_in_combat(ctx) or not _frame_fresh(ctx):
        return None
    if _running(ctx, 'combat_retreat') or _running(ctx, 'combat_breakaway'):
        return None
    rel_state = ctx.bb.get('combat_relocate')
    relocating = isinstance(rel_state, dict) and rel_state.get('running') is True
    if relocating and rel_state.get('wall_escape') is True:
        return None
    sigs = _signals(ctx)
    has_weak_cue = sigs.get('enemy_chevron') is True or sigs.get('enemy_cover') is True
    close_alert = _close_alert(sigs, spec['max_dist']) if _subgoal_mode(ctx) else None
    if _subgoal_mode(ctx):
        svcs_r = getattr(ctx, 'services', None)
        tracker_r = svcs_r.get('threat_tracker') if isinstance(svcs_r, Mapping) else None
        dec_r = tracker_r.last_decision if tracker_r is not None else None
        if (dec_r is not None and not dec_r.occluded and dec_r.has_radar_dist
                and dec_r.last_radar_ns is not None and 0.0 <= (ctx.now_ns - dec_r.last_radar_ns) / 1e6 <= 250.0
                and _finite(dec_r.radar_dist_px)
                and 0.0 <= float(dec_r.radar_dist_px) <= min(CLOSE_RADAR_DIST_PX, spec['max_dist'])
                and abs(float(dec_r.rel_yaw_deg)) >= CLOSE_RADAR_MIN_DEG):
            close_alert = (float(dec_r.rel_yaw_deg), float(dec_r.radar_dist_px))
    close_override = False
    hit_deg = sigs.get('hit_direction_deg')
    front_hit = _finite(hit_deg) and abs(((float(hit_deg) + 180.0) % 360.0) - 180.0) < CLOSE_RADAR_MIN_DEG
    if close_alert is not None and not _actively_engaging_live(ctx, sigs, CLOSE_RADAR_ACTIVE_MS):
        point_blank = close_alert[1] <= POINT_BLANK_RADAR_DIST_PX
        if point_blank or not (has_weak_cue and front_hit):
            cue_blocked = (not has_weak_cue) or point_blank or relocating or sigs.get('reticle_state') == 'cyan' or not _actively_engaging_live(ctx, sigs, CLOSE_RADAR_CUE_STALL_MS)
            if cue_blocked:
                close_override = True
    if not close_override:
        if relocating:
            return None
        if sigs.get('enemy_seen') is True or has_weak_cue or sigs.get('reticle_state') == 'red':
            return None
        target_ns = ctx.bb.get('combat_target_ns')
        if _finite(target_ns) and (ctx.now_ns - float(target_ns)) < spec['target_ms'] * 1_000_000:
            return None
        fire_ns = ctx.bb.get('combat_fire_ns')
        if _finite(fire_ns) and (ctx.now_ns - float(fire_ns)) < RADAR_FIRE_QUIET_MS * 1_000_000:
            return None
    # v5.11: Check BOTH live red alerted hostiles (threat_alert) and beige icons (threat_icon).
    # In active combat most hostiles render as red threat_alert markers; prefer alert within 8 px tie.
    cands: list[tuple[float, int, float, float]] = []
    if close_override and close_alert is not None:
        cands.append((close_alert[1] - 8.0, 0, close_alert[0], close_alert[1]))
    else:
        for prio, (bk, dk) in enumerate((('threat_alert_bearing_deg', 'threat_alert_dist'),
                                         ('threat_icon_bearing_deg', 'threat_icon_dist'))):
            b_raw, d_raw = sigs.get(bk), sigs.get(dk)
            if _finite(b_raw) and _finite(d_raw):
                df = float(d_raw)
                bf = ((float(b_raw) + 180.0) % 360.0) - 180.0
                if 0.0 <= df <= spec['max_dist'] and abs(bf) >= spec['min_deg']:
                    cands.append((df - (8.0 if prio == 0 else 0.0), prio, bf, df))
    if not cands:
        return None
    cands.sort(key=lambda item: (item[0], item[1]))
    _, _, deg_f, dist_f = cands[0]
    obs = ctx.snap.get('obs')
    obs_t = getattr(obs, 't_ns', None)
    last_r = ctx.bb.get('combat_radar_turn')
    last_r_ns = last_r.get('t_ns') if isinstance(last_r, dict) and _finite(last_r.get('t_ns')) else None
    last_h = _last_turn(ctx)
    last_h_ns = last_h['t_ns'] if last_h is not None else None
    looked = getattr(ctx.actuator, 'last_look_ns', None)
    edges = [float(t) for t in (last_r_ns, last_h_ns, looked) if _finite(t)]
    if edges and _finite(obs_t) and float(obs_t) <= max(edges) + LOOK_SETTLE_MS * 1_000_000:
        return None
    # v5.23: Yield to a recent hit_turn so radar_turn never immediately whips away from the attacker
    after_hit_ms = CLOSE_RADAR_AFTER_HIT_MS if close_override else RADAR_AFTER_HIT_TURN_MS
    if last_h_ns is not None and 0.0 <= (ctx.now_ns - float(last_h_ns)) / 1e6 < after_hit_ms:
        return None
    if last_r_ns is not None:
        since_r_ms = (ctx.now_ns - float(last_r_ns)) / 1e6
        point_blank = close_override and dist_f <= POINT_BLANK_RADAR_DIST_PX
        close_gap = POINT_BLANK_RADAR_GAP_MS if point_blank else CLOSE_RADAR_GAP_MS
        base_gap = min(spec['gap_ms'], close_gap) if close_override else spec['gap_ms']
        gap = spec['scan_gap_ms'] if _route_scanning(ctx) else base_gap
        if since_r_ms < gap:
            return None
        # Anti-spin: avoid repeatedly turning toward the exact same wall-occluded minimap bearing
        # or ping-ponging opposite +-90..140 deg bearings between flanking markers without a fresh hit.
        hit = ctx.bb.get('hit_ns')
        fresh_hit = _finite(hit) and float(hit) > float(last_r_ns) + LOOK_SETTLE_MS * 1_000_000
        rep_win = CLOSE_RADAR_REPEAT_WINDOW_MS if point_blank else RADAR_REPEAT_WINDOW_MS
        flip_win = CLOSE_RADAR_FLIP_WINDOW_MS if point_blank else RADAR_FLIP_WINDOW_MS
        prev_deg = last_r.get('deg')
        if not fresh_hit and since_r_ms < rep_win and _angle_diff(deg_f, prev_deg) < RADAR_REPEAT_DEG:
            return None
        if (not fresh_hit and since_r_ms < flip_win and _finite(prev_deg)
                and abs(deg_f) >= RADAR_FLIP_MIN_DEG and abs(float(prev_deg)) >= RADAR_FLIP_MIN_DEG
                and deg_f * float(prev_deg) < 0.0):
            return None
    if not turn_allowed(ctx, deg_f * spec['gain']):
        return None
    return deg_f, dist_f


def radar_turn_ready(ctx) -> bool:
    """True when a close minimap threat flanks/trails the player with no visible front target."""
    return _radar_target(ctx, _radar_spec(ctx)) is not None


def turn_to_radar(ctx) -> Status:
    """Proactively turn smoothly toward a close flanking/rear minimap threat icon (aim-only, never fires)."""
    spec = _radar_spec(ctx)
    found = _radar_target(ctx, spec)
    if found is None or spec is None:
        return FAILURE
    deg, dist = found
    units = look_units(ctx.services.get('card'), deg * spec['gain'])
    if units == 0 or not _send_turn(ctx, units):
        return FAILURE
    obs = ctx.snap.get('obs')
    fid = getattr(obs, 'frame_id', None)
    ctx.bb.set('combat_radar_turn', {'t_ns': ctx.now_ns, 'deg': round(deg, 2), 'dist': round(dist, 2), 'frame_id': fid})
    ctx.emit('bt', 'radar_turn', {'deg': round(deg, 2), 'dist': round(dist, 2), 'units': units})
    return SUCCESS


def hit_turn_holding(ctx) -> bool:
    """마지막 돌기 뒤 hold_ms 안이고 전투 신호가 True인 게임 화면이고 체력 0이 아니고 route 훑기 중이 아니다(제자리에 서서 앞쪽 교전을 기다린다).
    돌파 중(R17, mission_combat.breaking_through)에는 서지 않는다."""
    spec = _spec(ctx)
    last = _last_turn(ctx)
    if spec is None or last is None or not _alive_in_combat(ctx) or _route_scanning(ctx) or breaking_through(ctx):
        return False
    return 0 <= (ctx.now_ns - last['t_ns']) / 1e6 < spec['hold_ms']


def scan_hold(ctx) -> bool:
    """route 훑기 중이고 마지막 돌기 뒤 hold_ms 안이다(mission_relocate의 relocate_ready가 이때 시작하지 않는다). 절이 없으면 거짓."""
    spec = _spec(ctx)
    last = _last_turn(ctx)
    if spec is None or last is None or not _route_scanning(ctx):
        return False
    return 0 <= (ctx.now_ns - last['t_ns']) / 1e6 < spec['hold_ms']


def register_hit_turn_leaves(registry: Any) -> None:
    registry.register_condition('hit_turn_ready', hit_turn_ready)
    registry.register_condition('hit_turn_holding', hit_turn_holding)
    registry.register_action('turn_to_hit', turn_to_hit, instant=True)
    registry.register_condition('radar_turn_ready', radar_turn_ready)
    registry.register_action('turn_to_radar', turn_to_radar, instant=True)
