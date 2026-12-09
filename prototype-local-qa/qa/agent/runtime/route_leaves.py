"""미니맵 경로를 따라가는 BT 잎 follow_minimap_route.

지각이 내는 신호(snap['obs'].signals의 route_visible, route_bearing)를 읽어 시점을 돌리고 앞으로 걷는다.
조향 규칙은 RouteSteer에 있고(입력을 보내지 않는다), 잎은 그 결과를 입력으로 바꾼다.
갈래 신호 route_branches(후보 각도 목록)가 오면 두 관측 사이 지도 회전을 갈래 묶음 전체로 추정해 따르던 갈래를 계속 따른다
(미니맵은 시점과 함께 돌아 탐지기의 주 갈래가 회전마다 바뀌어도 좌우로 떨지 않는다. 자기 회전량은 쓰지 않는다).
관측 한 장에 한 번만 움직인다(같은 frame_id로는 다시 돌지 않는다). 막힘은 이 잎이 다루지 않고 BT의 stuck 가지가 맡는다
(카드에 perception.minimap_route.detour가 있으면 bb.blocked 돌아가기만 이 잎이 한다. RouteDetour).
서비스(ctx.services): card, route_stats(dict, 없으면 통계를 적지 않는다).
"""
from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping, Sequence
from numbers import Real
from typing import NamedTuple, Optional

from agent.bt.registry import HOLD_LEASE_MS, Registry
from agent.contracts import MAX_MOVE, Intent, Status
from agent.perception.depth import CUE_MAX_AGE_MS, FRONT_OPEN, _fresh_view, depth_cues
from agent.runtime.leaves import DEFAULT_LOOK, DEFAULT_TAP_MS, _key, look_units

SUCCESS, FAILURE, RUNNING = Status.SUCCESS, Status.FAILURE, Status.RUNNING

TURN_DEADZONE_DEG = 4.0
"""이보다 작은 각도는 돌지 않는다. 카드 perception.minimap_route.turn_deadzone_deg가 있으면 그 값을 쓴다(게임마다 겨눌 각도의
흔들림이 다르다. 사이버펑크는 8)."""
TURN_GAIN = 0.5
"""남은 각도의 몇 할을 한 틱에 돌리는가. 캡처 지연 동안 같은 보정을 겹쳐 보내 지나치는 것을 줄인다."""
MAX_TURN_DEG = 30.0
WATCH_TURN_GAIN = 1.0
"""지켜보기(R7b)에서 남은 방위의 몇 할을 한 틱에 돌리는가. 경로 조향의 TURN_GAIN 0.5·MAX_TURN_DEG 30은 느려 위협을 정면에 못 둔 채 전투가 났다
(39–51차 재생, 전투로 끝난 지켜보기 28번 가운데 전투 때 위협이 정면인 것: 0.5/30도 17번, 1.0/60도 26번. 정면 ±30도 안에 있던 시간 75.6% → 79.9%)."""
WATCH_MAX_TURN_DEG = 60.0
"""지켜보기에서 한 틱에 돌리는 최대 각도(WATCH_TURN_GAIN 참고)."""
WATCH_GONE_MS = 1500.0
"""지켜보는 중 대상(베이지 아이콘·빨간 경보)이 처음 안 보인 때부터 이보다 오래 안 보이면 사라진 것으로 보고 끝낸다(reason gone)."""
SUBGOAL_THREAT_HOLD_MAX_MS = 2200.0
"""v5.33 (subgoal): unalerted guard threat-hold cap (prevents 8s statue freeze & false S2 freeze incidents)."""
WATCH_STALL_MAX = 3
"""지켜보는 중 막힘(썸네일 StallWatch)이 이 횟수째가 되면 지켜보기를 끝내고(reason stall) 평소 돌아가기로 넘긴다. 그 전에는 옆걸음으로 이어간다(R7c).
55차(20261205-220303)에서 지켜보기 4번이 모두 막힘으로 14.0/13.6/4.8/3.8초 만에 끝났다. 경로와 위협이 둘 다 정면이라 부서진 차·콘크리트 벽에 w를 누른 채 섰다."""
WATCH_SIDESTEP_MS = 1500.0
"""지켜보는 중 막혔을 때 옆걸음(왼쪽·오른쪽 키 하나만 hold)을 하는 시간(관측 시각. WATCH_STALL_MAX 참고)."""
BEHIND_DEG = 150.0
"""이보다 크면 경로가 등 뒤다. +/-180 근처에서 부호가 틀마다 바뀌어 좌우로 흔들리지 않게 직전 회전 방향을 지킨다."""
JUMP_DEG = 35.0
"""직전에 따르던 각도(이번에 돌린 만큼 뺀 예상값 포함)와 이보다 크게 다른 판독은 다른 가지로 본다.
미니맵에 경로와 같은 색의 구역 테두리가 붙으면 탐지기가 두 가지를 번갈아 골라 좌우로 떨었다. 튀는 판독은 따르지 않는다.
45였을 때는 40도쯤 떨어진 두 가지를 같은 가지로 받아 좌우로 떨었다(12-04 실행 151534의 녹화 재생: 뒤집힘 911 → 124)."""
SWITCH_N = 4
"""다른 가지가 이만큼 연달아 서로 맞게 나오면 그쪽으로 바꾼다(경로가 정말 바뀐 경우)."""
END_HOLD_MS = 1500.0
"""앞쪽 갈래(|따르던 각| <= FORWARD_MAX_DEG)를 따르다 뒤쪽 판독(|각| > BEHIND_DEG)만 남으면 끝 보류 에피소드가 시작되고, 그 안의 전환은
에피소드 시작부터 이만큼 지나야 한다(미니맵이 2D로 접히거나 화살표가 고리 모서리를 가려 앞 갈래가 잠깐 빠져도 곧바로 180도 돌지 않는다)."""
RESYNC_MS = 1000.0
"""따르던 각도를 이보다 오래 받아들이지 못했으면 다음 판독을 그대로 받는다."""
MATCH_DEG = 12.0
"""지도 회전을 맞춘 뒤 두 갈래를 같은 갈래로 보는 각도 차."""
MAX_SHIFT_DEG = 45.0
"""두 관측 사이 지도 회전으로 볼 최대 각도. 이보다 크게 돈 것으로 맞추는 가설은 세우지 않는다."""
FORWARD_MAX_DEG = 60.0
SPRINT_MAX_DEG = 20.0
HISTORY_MS = 3000.0
"""잎이 소비한 관측(t_ns, 주 판독, 갈래 묶음)을 이만큼(관측 시각 기준) 기억한다. route_bias를 그 시각의 갈래에 대 보는 데 쓴다."""
BIAS_MATCH_MS = 150.0
"""route_bias의 t_ns와 이 안에 있는 관측(갈래 하나 이상)을 bias 프레임으로 쓴다. 없으면 look이 없었던 경우에 한해 지금 관측을 쓴다."""
BIAS_PICK_DEG = 40.0
"""편향 각도와 가장 가까운 갈래가 이보다 멀면 적용하지 않는다."""
YAW_MEMORY_MS = 10000.0
"""따르던 갈래를 마지막으로 받아들인 지 이보다 오래면 돌린 각도로 다시 잡지 않는다(주 판독으로 시작한다)."""
REANCHOR_DEG = JUMP_DEG
"""다시 잡을 때 돌린 기대각과 가장 가까운 갈래가 이 안이어야 잡는다. 밖이면 기억을 놓는다."""
LOOK_SETTLE_MS = 100.0
"""남이 보낸 마지막 look(actuator.last_look_ns)이 관측 시각에서 이 안이면 그 화면은 아직 안 돌았다(캡처 지연). 다시 잡기를 다음 관측으로 미룬다."""
MARKER_AHEAD_DEG = 20.0
MARKER_SPLIT_DEG = 45.0
MARKER_ROUTE_MAX_DEG = 90.0
MARKER_WALK_MS = 3000.0
"""돌아가는 걸음이 walk_ms를 다 걸었을 때 화면 목표 마커가 정면(|marker_bearing| <= MARKER_AHEAD_DEG)이고 따르는 경로 각(RouteSteer._prev, 관측 시각에서
RESYNC_MS 안에 받아들인 것)이 마커와 MARKER_SPLIT_DEG 이상 갈리되 옆(|각| <= MARKER_ROUTE_MAX_DEG)이면(경로가 방금 피한 장애물 쪽으로
되돌린다. 경로가 등 뒤인 되돌아가기는 아니다: 12-05 06–07시 세션들에서 |경로| 107–160도, 마커 정면인 walked 끝이 150번 넘게 있었다)
마커 쪽으로 이만큼 더 걷는다(깊이 신호 front_blocked가 신선하게 True면 걷지 않는다). 37–41차(160311·163408·165235·181721·182609) 하역장 앞 80 m에서 상자 수레를 오른쪽으로 돌아
마커가 -5~-13도 정면인데 경로 -64~-83도로 되돌아 밴 옆면에 붙었다(11번)."""
DETOUR_JUMP_CUT_MS = 1000.0
"""돌아가기의 점프 걸음이 시작한 지 이보다 이르게 halted·aborted로 끝나면 끊긴 점프로 본다(RouteDetour. 카드 detour.jump_cut_ms가 없거나 틀릴 때의 값).
66차(20261206-011102): 점프가 390 ms 만에 프레임 지연 release_all(halt)로 끊겨 w를 뗐는데 쓴 것으로 세어, 5.9초 뒤 막힘이 돌기가 됐고 그 뒤 176초 동안 돌기 고리였다."""
SIDE_MARGIN = 0.2
"""깊이 신호 side_open_right - side_open_left가 이 이상이면 오른쪽(+1), 왼쪽 - 오른쪽이 이 이상이면 왼쪽(-1)으로 돌아간다. 그보다 작으면 깊이로는 고르지 않는다
(38–45차 저장 프레임 재생: 첫 돌기 때 깊이로 고를 수 있는 묶음 18/23, 수레 앞 오른쪽 트임 m 0.16–0.3·왼쪽 1.0)."""
FRONT_STALL_MS = 600.0
"""걷는 중 신선한 깊이 view의 front_blocked가 첫 True view부터 지금 view까지 이만큼 이어지면 막힘(route_stall src depth)으로 보고 돌아가기를 시작한다."""
DEPTH_SETTLE_MS = 100.0
"""돌아가는 걸음의 돌기를 마친 시각보다 이만큼 뒤의 t_ns를 가진 깊이 view만 '돈 뒤 앞'으로 본다(그 전 view는 아직 안 돈 화면이다)."""
LOOK_WAIT_MS = 700.0
"""돈 뒤 앞 확인('look' 단계)을 기다리는 최대 시간. 그동안 그런 view가 안 오면 지금처럼 걷는다."""
VETO_WINDOW_MS = 10000.0
"""썸네일 막힘을 깊이로 거른(veto) 시각에서 이 안에 다시 막힘이 서면 이번에는 거르지 않고 돌아가기를 한다(진짜 막혔는데 앞이 트여 보여도 영원히 갇히지 않게).
거른 시각은 veto했을 때만 갱신한다."""
STILL_BLOCKED_MAX = 6
"""한 묶음에서 돈 뒤 앞이 아직 막혔다(still_blocked)며 다음 걸음으로 가는 최대 횟수. 넘으면 깊이를 무시하고 걷는다."""
FAST_WINDOW_MS = 15000.0
FAST_MAX = 2
"""(a) 빠른 막힘이 최근 FAST_WINDOW_MS(관측 시각) 안에 이미 FAST_MAX번 났으면 (a)는 더 내지 않는다(깊이 오탐이 이어져도 영원히 돌기만 하지 않게. 썸네일 막힘은 그대로).
기록은 start를 거쳐도 남기고(start는 20초쯤마다 다시 불린다) halt에서 지운다."""
SCAN_DIST_FRESH_MS = 5000.0
"""벽 훑기(R9)가 목표 거리 읽기(bb objective_dist의 stable_t_ns·t_ns)를 믿는 최대 나이(관측 시각 기준)."""
SCAN_FAR_MARGIN_M = 5
"""벽 훑기 중 확정 거리나 최근 읽기가 near_m + 이만큼보다 멀면 세션을 끝낸다(reason far)."""
SCAN_TRIED_DEG = 20.0
"""벽 훑기에서 막힌 것으로 기억한 월드 yaw와 이 안인 후보는 건너뛴다."""
SCAN_AIM_DEG = 5.0
"""벽 훑기에서 목표 월드 yaw까지 남은 각이 이 이하면 다 돌았다."""
SCAN_BLOCKED_MIN_MS = 500.0
"""벽 훑기 걸음에서 깊이 front_blocked로 일찍 끝내려면 이만큼은 걸어야 한다."""
SCAN_COOLDOWN_MS = 30000.0
"""벽 훑기 세션이 max·exhausted로 끝난 뒤 이 시간(관측 시각) 동안은 새 세션을 열지 않고 평소 돌아가기를 한다."""
DEPTH_STEER_MAX_BASE_DEG = 45.0
"""연속 깊이 회피 조향(v5.62, subgoal)을 적용할 최대 전방 경로 방위 절댓값(도)."""
DEPTH_STEER_CLEAR_MIN = 0.55
"""경로 방위의 어깨 폭 3-tap 평활 트임 최솟값이 이 미만일 때만 인접 트인 열로 부드럽게 비켜 간다(grid 몸통 띠 우선, strips 폴백)."""
DEPTH_STEER_CLEAR_FLOOR = 0.35
DEPTH_STEER_WINDOW_DEG = 42.0
DEPTH_STEER_MAX_COL_DEG = 44.0
DEPTH_STEER_GAIN_MIN = 0.14
DEPTH_STEER_ANGLE_WEIGHT = 0.20
DEPTH_STEER_HYST_BONUS = 0.03
DEPTH_STEER_MAX_OFFSET_DEG = 34.0
DEPTH_STEER_SHOULDER_COLS = 0.65
DEPTH_STEER_DEADZONE_DEG = 4.0


def torso_open_from_grid(grid) -> Optional[list[float]]:
    """Derive per-column torso-band openness (0..1, larger = farther/open) from ``view['grid']`` ignoring sky and floor."""
    if not isinstance(grid, Sequence) or isinstance(grid, (str, bytes)) or len(grid) < 3:
        return None
    rows = len(grid)
    r0, r1 = rows // 3, max(rows // 3 + 1, (2 * rows) // 3)
    band = grid[r0:r1]
    if not all(isinstance(r, Sequence) and not isinstance(r, (str, bytes)) and len(r) >= 6 for r in band):
        return None
    cols = len(band[0])
    if any(len(r) != cols for r in band):
        return None
    out: list[float] = []
    for c in range(cols):
        peak = 0.0
        for r in band:
            v = r[c]
            if isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v):
                return None
            if float(v) > peak:
                peak = float(v)
        out.append(max(0.0, min(1.0, 1.0 - peak)))
    return out


def blend_depth_steering(base_bearing_deg: float, strips: Sequence[float], hfov_deg: float = 80.0,
                         prev_sign: int = 0) -> Optional[float]:
    """Return a softly deflected forward bearing (deg, +right) toward clearer depth columns when ``base_bearing_deg`` is narrowed.

    Uses the minimum 3-tap smoothed clearance across the player's shoulder footprint (``±DEPTH_STEER_SHOULDER_COLS``)
    so grazing the edge of a wall or container deflects cleanly before contact.
    """
    if (isinstance(base_bearing_deg, bool) or not isinstance(base_bearing_deg, Real)
            or not math.isfinite(base_bearing_deg) or abs(float(base_bearing_deg)) > DEPTH_STEER_MAX_BASE_DEG):
        return None
    if not isinstance(strips, Sequence) or isinstance(strips, (str, bytes)) or len(strips) < 6:
        return None
    vals: list[float] = []
    for x in strips:
        if isinstance(x, bool) or not isinstance(x, Real) or not math.isfinite(x):
            return None
        vals.append(max(0.0, min(1.0, float(x))))
    if isinstance(hfov_deg, bool) or not isinstance(hfov_deg, Real) or not math.isfinite(hfov_deg):
        hfov = 80.0
    else:
        hfov = max(40.0, min(130.0, float(hfov_deg)))
    n = len(vals)
    clear = [0.25 * vals[max(0, i - 1)] + 0.50 * vals[i] + 0.25 * vals[min(n - 1, i + 1)] for i in range(n)]
    base = float(base_bearing_deg)
    pos = max(0.0, min(float(n - 1), (base / hfov + 0.5) * n - 0.5))
    scale_sh = DEPTH_STEER_SHOULDER_COLS * (n / 16.0)
    body_lo = max(0, int(math.floor(pos - scale_sh)))
    body_hi = min(n - 1, int(math.ceil(pos + scale_sh)))
    direct_clear = min(clear[body_lo:body_hi + 1])
    if direct_clear >= DEPTH_STEER_CLEAR_MIN:
        return None
    best_deg: Optional[float] = None
    best_score = -1e9
    for i, cval in enumerate(clear):
        l_v = vals[max(0, i - 1)]
        r_v = vals[min(n - 1, i + 1)]
        safe_c = 0.50 * cval + 0.50 * min(l_v, vals[i], r_v)
        if safe_c < direct_clear + DEPTH_STEER_GAIN_MIN:
            continue
        col_deg = ((i + 0.5) / n - 0.5) * hfov
        delta = col_deg - base
        if abs(delta) > DEPTH_STEER_WINDOW_DEG or abs(col_deg) > DEPTH_STEER_MAX_COL_DEG:
            continue
        side_sign = 1 if delta > 0.0 else (-1 if delta < 0.0 else 0)
        hyst = DEPTH_STEER_HYST_BONUS if (prev_sign and side_sign == prev_sign) else 0.0
        score = safe_c - DEPTH_STEER_ANGLE_WEIGHT * (abs(delta) / DEPTH_STEER_WINDOW_DEG) + hyst
        if score > best_score:
            best_score, best_deg = score, col_deg
    if best_deg is None:
        return None
    span = max(1e-6, DEPTH_STEER_CLEAR_MIN - DEPTH_STEER_CLEAR_FLOOR)
    alpha = max(0.0, min(1.0, (DEPTH_STEER_CLEAR_MIN - direct_clear) / span))
    off = max(-DEPTH_STEER_MAX_OFFSET_DEG, min(DEPTH_STEER_MAX_OFFSET_DEG, alpha * (best_deg - base)))
    if abs(off) < 1.0:
        return None
    return base + off


def _diff(a: float, b: float) -> float:
    """두 각도의 차(0~180). +/-180 근처의 부호 바뀜은 차이로 보지 않는다."""
    return abs((a - b + 180.0) % 360.0 - 180.0)


def _wrap(a: float) -> float:
    """각도를 [-180, 180)으로 접는다."""
    return (a + 180.0) % 360.0 - 180.0


def _is_int(v) -> bool:
    """bool이 아닌 int."""
    return isinstance(v, int) and not isinstance(v, bool)


class Steer(NamedTuple):
    turn_deg: float      # 이번에 돌릴 각도(오른쪽 +). 0이면 돌지 않는다
    forward: bool
    sprint: bool


class RouteSteer:
    """경로 각도 판독을 한 걸음의 조향(Steer)으로 바꾼다. 입력을 보내지 않고 시계도 읽지 않는다(시각은 호출자가 준다).

    튀는 판독은 None이다(이번 관측은 돌지도 걷기를 바꾸지도 않는다). 예상 각도는 돌린 각도(도)를 빼서 센다.
    갈래 묶음(branches)이 두 관측 모두 2개 이상이면 묶음끼리 맞춰 지도 회전을 추정하고, 직전에 따르던 갈래가 그 회전 뒤
    어디 있는지로 이번 갈래를 고른다(주 판독과 달라도 된다). 회전 가설은 직전 묶음의 갈래 두 개 이상이 MATCH_DEG 안에서
    맞아야 세운다. 맞추지 못하면 위의 판독 규칙으로 넘어간다.
    맞추는 동안에는 주 판독이 오래 다른 갈래를 가리켜도 바꾸지 않는다(주 판독이 지도 회전마다 갈래를 바꾸던 것이 떨림의
    원인이었다). 따르던 갈래는 묶음에서 사라지거나(경로가 다시 그려짐), 묶음이 하나 이하가 되거나, RESYNC_MS 동안
    받아들이지 못하면(막힘 돌아가기·배회 뒤) 놓는다. 틀린 갈래에 묶였을 때 빠져나오는 길은 BT의 막힘 돌아가기다.
    끝 보류 에피소드: 따르던 기억이 앞쪽(|_track| <= FORWARD_MAX_DEG)인데 등 뒤 판독(|각| > BEHIND_DEG)이 따르던 가지와 달리 처음 나오면
    에피소드가 시작되고 ends가 한 번 오른다(후보 열과 따로 센다). 에피소드 중에는 어떤 전환이든(뒤가 아닌 판독 포함) SWITCH_N에 더해
    에피소드 시작부터 END_HOLD_MS가 지나야 하고(그동안 step은 None, end_holding), hold_behind_until_ns가 t_ns보다 크면 그 뒤에도 하지
    않는다. 전환이 일어나면 end_switches를 올린다. 에피소드는 판독을 받아들이면(전환이든 앞 갈래 복귀든 갈래 묶음 맞추기든) 끝나고,
    관측이 RESYNC_MS 넘게 끊기거나 시각이 뒤로 가도 끝나며 그때는 기존 fresh 동작으로 돌아간다. 에피소드 중에는 관측이 이어지는 한
    마지막으로 받아들인 지 RESYNC_MS가 지나도 주 판독을 그냥 받지 않는다(END_HOLD_MS가 RESYNC_MS보다 길다). 에피소드가 없을 때의
    전환(뒤가 아니거나 기억이 앞쪽이 아닌 경우)은 그대로다.
    """

    def __init__(self, deadzone_deg: float = TURN_DEADZONE_DEG) -> None:
        self.deadzone_deg = float(deadzone_deg)  # 이보다 작은 각도는 돌지 않는다
        self._turn_sign = 0                       # 직전 회전 방향(+1 오른쪽, -1 왼쪽)
        self._track: Optional[float] = None       # 따르는 가지의 각도(이번에 돌린 만큼 뺀 예상값)
        self._prev: Optional[float] = None        # 직전에 받아들인 판독(캡처 지연으로 돌린 것이 아직 안 보일 때)
        self._track_ns: Optional[int] = None      # 따르는 가지를 마지막으로 받아들인 시각
        self._cand: list[float] = []              # 따르는 가지와 다른 판독이 연달아 나온 것
        self._ep_ns: Optional[int] = None         # 끝 보류 에피소드가 시작된 시각(후보 열과 따로 둔다. 판독을 받아들이거나 관측이 끊기면 끝난다)
        self._ep_last_ns: Optional[int] = None    # 에피소드 중 마지막으로 step을 받은 관측 시각
        self._set: tuple[float, ...] = ()         # 마지막으로 받아들인 관측의 갈래 묶음
        self.hold_behind_until_ns: Optional[int] = None   # t_ns가 이보다 작은 동안은 끝 전환을 하지 않는다
        self.last_end_held_ms = 0.0               # 마지막 끝 전환이 에피소드 시작부터 기다린 시간
        self.seen = 0
        self.accepted = 0
        self.jumps = 0
        self.switches = 0
        self.ends = 0                             # 끝 전환이 보류되기 시작한 수
        self.end_switches = 0                     # 보류 뒤 받아들인 끝 전환 수
        self.alt = 0                              # 받아들인 조향 가운데 주 판독과 다른 갈래를 따른 수

    def step(self, bearing_deg: float, t_ns: int, branches: tuple[float, ...] = ()) -> Optional[Steer]:
        self.seen += 1
        angle = float(bearing_deg)
        if self._ep_ns is not None and not 0 <= (t_ns - self._ep_last_ns) / 1e6 <= RESYNC_MS:
            self._end_episode()                       # 관측이 끊겼거나 시각이 뒤로 갔다: 기존 fresh 동작으로 돌아간다
        picked = self._match_set(t_ns, branches)
        if picked is not None:
            self.accepted += 1
            if _diff(picked, angle) > 1e-6:
                self.alt += 1
            self._cand = []
            self._end_episode()
            self._prev = picked
            self._track_ns = t_ns
            self._set = tuple(branches)
            return self._steer_to(picked)
        if not self._accept(angle, t_ns):
            if self._ep_ns is not None:
                self._ep_last_ns = t_ns
            return None
        self.accepted += 1
        self._set = tuple(branches)
        return self._steer_to(angle)

    def reanchor(self, rot_deg: float, t_ns: int, branches: tuple[float, ...]) -> Optional[float]:
        """남이 시점을 돌린 뒤 따르던 갈래를 다시 잡는다. rot_deg는 그 때문에 갈래가 미니맵에서 돈 각도다(오른쪽 +).
        기억(_track)이 없거나 YAW_MEMORY_MS보다 오래면 아무것도 하지 않고 None. 아니면 기대각(_track + rot_deg)에 가장 가까운 갈래가
        REANCHOR_DEG 안일 때 그 갈래를 따르는 갈래로 삼아 돌려준다(_turn_sign과 카운터는 건드리지 않는다).
        갈래가 없거나 밖이면 기억을 놓고(다음 step은 주 판독으로 시작한다) None이다."""
        if self._track is None or self._track_ns is None or (t_ns - self._track_ns) / 1e6 > YAW_MEMORY_MS:
            return None
        expected = (self._track + rot_deg + 180.0) % 360.0 - 180.0
        pick = min(branches, key=lambda x: _diff(x, expected)) if branches else None
        if pick is None or _diff(pick, expected) > REANCHOR_DEG:
            self._track = None
            self._prev = None
            self._set = ()
            self._cand = []
            self._end_episode()
            return None
        self._prev = self._track = pick
        self._track_ns = t_ns
        self._set = tuple(branches)
        self._cand = []
        self._end_episode()
        return pick

    def _match_set(self, t_ns: int, branches: tuple[float, ...]) -> Optional[float]:
        """직전 묶음과 이번 묶음을 맞춰 지도 회전을 추정하고, 따르던 갈래가 이번 묶음 어디 있는지 돌려준다. 못 맞추면 None."""
        if self._stale(t_ns) or len(self._set) < 2 or len(branches) < 2 or self._prev is None:
            return None
        best = None
        for p in self._set:
            for c in branches:
                shift = (c - p + 180.0) % 360.0 - 180.0
                if abs(shift) > MAX_SHIFT_DEG:
                    continue
                miss = [min(_diff(q + shift, x) for x in branches) for q in self._set]
                if sum(m <= MATCH_DEG for m in miss) < 2:    # 갈래 한 쌍이 우연히 맞는 가설은 회전으로 보지 않는다
                    continue
                cost = sum(min(m, MATCH_DEG) for m in miss)
                key = (cost, abs(shift))
                if best is None or key < best[0]:
                    best = (key, shift)
        if best is None:
            return None
        expected = self._prev + best[1]
        picked = min(branches, key=lambda x: _diff(x, expected))
        return picked if _diff(picked, expected) <= MATCH_DEG else None

    def _steer_to(self, angle: float) -> Steer:
        """받아들인 각도를 한 걸음의 조향으로 바꾸고 따르는 각도(_track)를 갱신한다."""
        if abs(angle) > BEHIND_DEG and self._turn_sign:
            angle = self._turn_sign * abs(angle)
        if abs(angle) > self.deadzone_deg:
            turn = max(-MAX_TURN_DEG, min(MAX_TURN_DEG, angle * TURN_GAIN))
            self._turn_sign = 1 if turn > 0 else -1
            self._track = angle - turn
        else:
            turn = 0.0
            self._track = angle
        return Steer(turn, abs(angle) < FORWARD_MAX_DEG, abs(angle) < SPRINT_MAX_DEG)

    @property
    def end_holding(self) -> bool:
        """끝 보류 에피소드가 진행 중이다(앞쪽 갈래를 따르다 뒤쪽 판독만 남아 전환을 미루는 중)."""
        return self._ep_ns is not None

    def _end_episode(self) -> None:
        self._ep_ns = None
        self._ep_last_ns = None

    def _stale(self, t_ns: int) -> bool:
        """따르던 가지를 RESYNC_MS 넘게 받아들이지 못했다(기억이 없으면 참). 끝 보류 에피소드 중에는 관측이 이어지는 한 아니다."""
        if self._track is None:
            return True
        return (t_ns - self._track_ns) / 1e6 > RESYNC_MS and self._ep_ns is None

    def _accept(self, angle: float, t_ns: int) -> bool:
        """이번 판독을 따르는가. 따르던 가지와 맞거나, 다른 가지가 SWITCH_N번 연달아 서로 맞게 나왔으면 True.
        끝 보류 에피소드(앞쪽 기억에서 등 뒤 판독이 처음 나온 때부터)가 진행 중이면 어떤 전환이든 SWITCH_N에 더해 에피소드 시작부터
        END_HOLD_MS가 지나야 하고 hold_behind_until_ns 동안은 하지 않는다. 판독을 받아들이면 에피소드가 끝난다."""
        near = self._stale(t_ns) or any(_diff(angle, ref) <= JUMP_DEG for ref in (self._track, self._prev) if ref is not None)
        if not near:
            self.jumps += 1
            if self._cand and _diff(angle, self._cand[-1]) > JUMP_DEG:
                self._cand = []
            self._cand.append(angle)
            if (self._ep_ns is None and abs(angle) > BEHIND_DEG and self._track is not None
                    and abs(self._track) <= FORWARD_MAX_DEG):
                self._ep_ns = self._ep_last_ns = t_ns
                self.ends += 1
            if len(self._cand) < SWITCH_N:
                return False
            if self._ep_ns is not None:
                held_ms = (t_ns - self._ep_ns) / 1e6
                if held_ms < END_HOLD_MS or (self.hold_behind_until_ns is not None and t_ns < self.hold_behind_until_ns):
                    return False
                self.end_switches += 1
                self.last_end_held_ms = held_ms
            self.switches += 1
        self._cand = []
        self._end_episode()
        self._prev = angle
        self._track_ns = t_ns
        return True


class RouteDetour:
    """막혀서 돌아가는 걸음의 기억(입력을 보내지 않고 시계도 읽지 않는다. 시각은 호출자가 준다).

    막힘이 이어지는 동안(마지막 걸음이 끝난 뒤 bout_ms 안에 다시 막히면 같은 묶음)은 같은 쪽으로 돌되 step_deg씩 늘려
    (최대 max_deg) 벽을 한쪽으로 끼고 돈다. 묶음에서 돈 각도의 합이 flip_deg를 넘기려 하면 반대쪽으로 바꾸고 step_deg부터 다시 센다.
    새 묶음의 첫 방향은 prefer_side(깊이로 고른 트인 쪽, +1/-1)가 있으면 그것을, 없으면 경로 쪽 남은 각도(track_deg, 오른쪽 +)의 부호를 따른다(없거나 0이면 오른쪽).
    새 묶음의 첫 걸음은 jump=True면 돌지 않고 점프다(돌 각도 0을 돌려준다. k·cum·steps는 세지 않고 jumps만 센다).
    점프만 한 묶음의 첫 돌기(k == 0)는 prefer_side가 있으면 쪽을 그것으로 바꾼 뒤 돈다(flip으로 세지 않는다).
    side_src는 이번 걸음의 쪽을 정한 것('depth' 깊이로 골랐다, 'track' 경로·기본 부호. 쪽 바꾸기(flip)는 'track')이다.
    묶음 안의 다음 걸음은 그 쪽으로 step_deg부터 돈다.
    점프 더 하기(R18. jump_max가 1 이상 정수일 때만. 없거나 타입이 틀리면 위 규칙 그대로다. jump=True일 때만). 점프 걸음의 결과는 end의 reason과 시각으로 안다.
    - 끊긴 점프: 점프 걸음이 halted·aborted로 시작한 지 jump_cut_ms 미만에 끝나면 세지 않고, 묶음 안의 다음 막힘도 점프다(jump_why 'retry'. 묶음 밖이면 새 묶음의 첫 점프다).
    점프 tap이 거절된 걸음(호출자가 end에 reason refused를 준다)은 끊긴 점프가 아니라 쓴 점프로 센다.
    - 방향 바꿈: 돌기가 쪽을 바꿀 차례이고 센 점프가 jump_max 미만이면 쪽을 바꾸되 돌지 않고 점프다(jump_why 'flip'). 그다음 돌기는 바꾼 쪽으로
    step_deg부터이고 prefer_side가 그 쪽을 되돌리지 않는다.
    - 상한: 한 묶음에서 센 점프(bout_counted, 첫 점프 포함)는 jump_max번까지, 끊긴 점프를 다시 하기(bout_retries)도 jump_max번까지다(그 뒤 끊긴 점프는 센다).
    그래서 한 묶음의 점프는 많아야 2 * jump_max번이고, 다하면 돌기만 한다. 새 묶음에서 다시 센다.
    """

    def __init__(self, bout_ms: float = 0, step_deg: float = 1.0, max_deg: float = 1.0, flip_deg: float = 30.0,
                 walk_ms: float = 100, jump_max=None, jump_cut_ms=None) -> None:
        self.configure(bout_ms, step_deg, max_deg, flip_deg, walk_ms, jump_max, jump_cut_ms)
        self.last_end: Optional[int] = None       # 마지막 걸음이 끝난 시각
        self.side = 1                             # 도는 쪽(+1 오른쪽)
        self.k = 0                                # 묶음 안의 걸음 번호
        self.cum = 0.0                            # 이 쪽으로 돈 누적 각도
        self.last_flip = False                    # 직전 begin이 쪽을 바꿨는가
        self.side_src = 'track'                   # 도는 쪽을 정한 것: 'depth'(prefer_side) 또는 'track'
        self.steps = 0
        self.flips = 0
        self.bouts = 0
        self.jumps = 0
        self.jump_why: Optional[str] = None       # 직전 begin이 더 한 점프면 'retry'|'flip', 그 밖(묶음 첫 점프, 돌기)은 None
        self.bout_counted = 0                     # 이 묶음에서 센 점프(jump_max가 있을 때만 센다)
        self.bout_retries = 0                     # 이 묶음에서 끊겨 다시 하기로 한 점프
        self._jump_t0: Optional[int] = None       # 끝나지 않은 점프 걸음의 시작 시각
        self._retry = False                       # 직전 점프가 끊겼다: 묶음 안의 다음 걸음도 점프
        self._keep_side = False                   # 방향 바꿈 점프 뒤 첫 돌기 전: prefer_side로 쪽을 바꾸지 않는다

    def configure(self, bout_ms: float, step_deg: float, max_deg: float, flip_deg: float, walk_ms: float,
                  jump_max=None, jump_cut_ms=None) -> None:
        """설정만 바꾼다(묶음 기억은 남는다). jump_max가 1 이상 정수가 아니면 꺼짐(None), jump_cut_ms가 0 이상 유한한 수가 아니면 DETOUR_JUMP_CUT_MS."""
        self.bout_ms = float(bout_ms)
        self.step_deg = float(step_deg)
        self.max_deg = float(max_deg)
        self.flip_deg = float(flip_deg)
        self.walk_ms = float(walk_ms)
        self.jump_max = jump_max if _is_int(jump_max) and jump_max >= 1 else None
        cut_ok = (isinstance(jump_cut_ms, Real) and not isinstance(jump_cut_ms, bool) and math.isfinite(jump_cut_ms)
                  and jump_cut_ms >= 0)
        self.jump_cut_ms = float(jump_cut_ms) if cut_ok else DETOUR_JUMP_CUT_MS

    def begin(self, now_ns: int, track_deg: Optional[float], jump: bool = False,
              prefer_side: Optional[int] = None) -> tuple[int, float]:
        """돌아가는 걸음 하나를 시작한다. (쪽 +1/-1, 돌 각도)를 돌려준다. 돌 각도 0은 점프 걸음이다(jump=True일 때만. 새 묶음이거나,
        jump_max가 있으면 끊긴 점프의 다시 하기와 방향 바꿈)."""
        self.last_flip = False
        self.jump_why = None
        self._jump_t0 = None
        more = jump and self.jump_max is not None
        prefer = prefer_side if prefer_side in (1, -1) else None
        if self.last_end is None or (now_ns - self.last_end) / 1e6 > self.bout_ms:
            if prefer is not None:
                self.side, self.side_src = prefer, 'depth'
            else:
                self.side = -1 if (track_deg is not None and track_deg < 0) else 1
                self.side_src = 'track'
            self.k = 0
            self.cum = 0.0
            self.bouts += 1
            self.bout_counted = self.bout_retries = 0
            self._retry = self._keep_side = False
            if jump:
                return self._jump_step(now_ns, None)
        elif more and self._retry:
            return self._jump_step(now_ns, 'retry')
        elif self.k == 0 and prefer is not None and not self._keep_side:   # 점프만 한 묶음의 첫 돌기: 깊이가 쪽을 정한다(flip이 아니다)
            self.side, self.side_src = prefer, 'depth'
        self.k += 1
        turn = min(self.step_deg * self.k, self.max_deg)
        self.last_flip = self.cum + turn > self.flip_deg
        if self.last_flip:
            self.side = -self.side
            self.side_src = 'track'
            self.cum = 0.0
            self.k = 1
            turn = min(self.step_deg, self.max_deg)
            self.flips += 1
            if more and self.bout_counted < self.jump_max:
                self.k = 0
                self._keep_side = True
                return self._jump_step(now_ns, 'flip')
        self._keep_side = False
        self.cum += turn
        self.steps += 1
        return self.side, turn

    def _jump_step(self, now_ns: int, why: Optional[str]) -> tuple[int, float]:
        self.jumps += 1
        self.jump_why = why
        self._jump_t0 = now_ns
        self._retry = False
        return self.side, 0.0

    def end(self, now_ns: int, reason: Optional[str] = None) -> None:
        """걸음이 끝났다. reason은 점프 걸음이 끊겼는지 볼 때만 쓴다(jump_max가 있을 때)."""
        self.last_end = now_ns
        t0, self._jump_t0 = self._jump_t0, None
        if t0 is None or self.jump_max is None:
            return
        if (reason in ('halted', 'aborted') and (now_ns - t0) / 1e6 < self.jump_cut_ms
                and self.bout_retries < self.jump_max):
            self.bout_retries += 1
            self._retry = True
        else:
            self.bout_counted += 1


_HEX = {c: i for i, c in enumerate('0123456789abcdef')}
_HEX.update({c.upper(): i for c, i in list(_HEX.items())})


def thumb_diff(a, b) -> Optional[float]:
    """route_thumb 문자열 두 개의 칸당 평균 |자릿수 차|(자릿수 0..15). 문자열이 아니거나 길이가 다르거나 비었거나 16진이 아니면 None."""
    if not isinstance(a, str) or not isinstance(b, str) or len(a) != len(b) or not a:
        return None
    try:
        return sum(abs(_HEX[x] - _HEX[y]) for x, y in zip(a, b)) / len(a)
    except KeyError:
        return None


class StallWatch:
    """전진하는데 미니맵 축소 그림이 안 변하는 시간을 센다(입력을 보내지 않고 시계도 읽지 않는다. 시각은 호출자가 준다).

    update(t_ns, thumb, walking): 걷는 중이고 thumb이 문자열인 관측만 (t_ns, thumb)으로 쌓는다. 걷지 않거나 thumb이 문자열이 아니거나
    t_ns가 뒤로 가면 기억을 지우고 None. 기준 그림은 lag_ms 이상 전 관측 가운데 가장 새것이다(아직 없으면 None). 지금 그림과 기준의
    thumb_diff가 still_max 이하면 '멈춰 있다'이고 처음 멈춘 때(그때 기준의 시각)부터 stall_ms 이상 이어지면 {'ms', 'diff'}를 내고 기억을 지운다.
    diff가 still_max를 넘거나 잴 수 없으면 멈춘 때를 놓는다.
    """

    def __init__(self, lag_ms: float = 1000, still_max: float = 0.5, stall_ms: float = 4000) -> None:
        self.configure(lag_ms, still_max, stall_ms)
        self._q: deque = deque()
        self._since: Optional[int] = None

    def configure(self, lag_ms: float, still_max: float, stall_ms: float) -> None:
        self.lag_ms = float(lag_ms)
        self.still_max = float(still_max)
        self.stall_ms = float(stall_ms)

    def reset(self) -> None:
        self._q.clear()
        self._since = None

    def update(self, t_ns: int, thumb, walking: bool) -> Optional[dict]:
        if not walking or not isinstance(thumb, str) or (self._q and t_ns < self._q[-1][0]):
            self.reset()
            return None
        self._q.append((t_ns, thumb))
        cut = t_ns - self.lag_ms * 1e6
        while len(self._q) >= 2 and self._q[1][0] <= cut:    # 기준보다 오래된 것은 더 쓰지 않는다
            self._q.popleft()
        ref_t, ref = self._q[0]
        if ref_t > cut:
            return None
        diff = thumb_diff(ref, thumb)
        if diff is None or diff > self.still_max:
            self._since = None
            return None
        if self._since is None:
            self._since = ref_t
        if (t_ns - self._since) / 1e6 >= self.stall_ms:
            ms = round((t_ns - self._since) / 1e6)
            self.reset()
            return {'ms': ms, 'diff': round(diff, 3)}
        return None


STAT_KEYS = ('obs', 'accepted', 'jumps', 'switches', 'alt', 'moves')


def _bump(stats, name: str, n: int = 1) -> None:
    if isinstance(stats, dict):
        stats[name] = stats.get(name, 0) + n


def _branches(raw) -> tuple[float, ...]:
    """route_branches 신호를 갈래 각도 튜플로 거른다. list·tuple이 아니면 빈 튜플, 원소는 bool이 아닌 유한한 숫자만 남긴다."""
    if not isinstance(raw, (list, tuple)):
        return ()
    return tuple(float(x) for x in raw if not isinstance(x, bool) and isinstance(x, Real) and math.isfinite(x))


def _bias(raw) -> Optional[dict]:
    """bb['route_bias']를 거른다. deg·t_ns·until_ns가 bool이 아닌 유한한 숫자, src가 문자열, id가 None이 아니고 hashable하며
    자기 자신과 같은(NaN이 아닌) 값인 dict만 받는다(id는 숫자·문자열·UUID 모두 된다). mode가 없거나 'branch'·'heading'이어야 하고
    release가 없거나(None) 'forward_branch'여야 한다. 아니면 None."""
    if not isinstance(raw, dict):
        return None
    if raw.get('mode') not in (None, 'branch', 'heading') or raw.get('release') not in (None, 'forward_branch'):
        return None
    for key in ('deg', 't_ns', 'until_ns'):
        v = raw.get(key)
        if isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v):
            return None
    if not isinstance(raw.get('src'), str):
        return None
    bid = raw.get('id')
    if bid is None:
        return None
    try:
        hash(bid)
        if not bid == bid:
            return None
    except TypeError:
        return None
    return raw


class FollowMinimapRoute:
    """미니맵 경로를 따라 걷는다. ms가 지나면 SUCCESS(키는 떼지 않는다. 다음 틱에 다시 시작하므로 끊기지 않는다).

    관측은 snap['obs'] 하나만 읽는다. 경로가 안 보이거나 각도가 없거나 전진 조작이 없으면 FAILURE이고 입력은 보내지 않는다
    (누르고 있던 키를 떼는 것만 한다). 게임 상태가 gameplay가 아닌 관측은 소비만 하고 move·hold 없이 RUNNING이다
    (누르고 있던 키는 뗀다).
    같은 관측(frame_id)으로는 시점을 한 번만 돌린다. 걷기 hold는 틱마다 갱신한다: 마지막으로 받아들인 조향의
    걷기 상태(전진·달리기 누름 여부)를 기억해 두고, 새 조향이 없는 틱(같은 관측, 튀는 판독)에도 그 상태의 hold를
    다시 보낸다(임대 갱신. 튀는 판독은 걷기 상태를 바꾸지도 release하지도 않는다). 기억은 halt, FAILURE,
    gameplay가 아닌 관측에서 키를 뗄 때 함께 지우고, 지운 뒤에는 새 조향을 받아들일 때까지 hold를 보내지 않는다.
    조향 상태와 마지막 관측 기록은 halt를 거쳐도 남긴다(낡은 조향 상태는 RESYNC_MS가 정리한다. 카운터 look_dx_total이 있으면 YAW_MEMORY_MS까지는 정리하는 대신 돌린 각도로 따르던 갈래를 다시 잡는다).
    보내기가 거절되면 전진·달리기를 떼고 FAILURE.
    신호 combat이 True(bool)인 관측에서 받아들인 조향이 전진이면 각도와 무관하게 달리기도 누른다(전투 지역을 달려서 지나간다).
    갈래 신호 route_branches가 list나 tuple이면 숫자(bool 아님, 유한)인 원소만 갈래 묶음으로 쓴다. 그 밖의 값은 묶음 없음이고
    갈래 신호 때문에 FAILURE를 내지 않는다.
    통계(services['route_stats']가 dict일 때): obs(소비한 새 관측 수), accepted, jumps, switches,
    alt(받아들인 조향 가운데 주 판독과 다른 갈래를 따른 수), moves.
    돌아가기(카드 perception.minimap_route.detour가 있을 때만. 없으면 신호 blocked를 무시한다): snap['blocked']가 True면
    조향 대신 한 걸음을 한다. 새 묶음(RouteDetour)의 첫 걸음은 카드에 jump 조작(key)이 있으면 앞을 누른 채 점프(tap, tag 'jump')하고
    walk_ms 동안 걷는다. 그 밖의 걸음은 앞·달리기를 떼고 제자리에서 돈 뒤(관측 한 장에 한 번, 한 번에 30도 이하, tag 'detour')
    walk_ms 동안 앞으로 걷는다. 도는 쪽과 각도는 RouteDetour가 정한다(같은 묶음이면 같은 쪽으로 점점 크게, 경로 쪽 남은 각도
    RouteSteer._track의 부호가 묶음의 첫 방향. |_track|이 deadzone 이하이거나 없으면 화면 목표 마커 쪽(marker_seen이 참이고
    marker_bearing이 0이 아닌 수일 때, 36차 20261205-155347 278초에 _track +2·마커 -20인데 오른쪽 벽으로 돌았다).
    깊이 신호(bb의 front_blocked·side_open_left·side_open_right를 depth_cues로 읽는다. 신선할 때만)가 있고 side_open_right - left가 SIDE_MARGIN 이상이면 오른쪽,
    left - right가 SIDE_MARGIN 이상이면 왼쪽이 이 모든 것보다 앞선다. 점프만 한 묶음의 첫 돌기에서도 같다. 깊이가 없거나 낡았거나 차이가 작으면 위 규칙 그대로다). 걷는 동안 새로 막히면(걷기 시작 뒤 blocked가 한 번 False였다가 다시 True) 걸음을 일찍 끝내고(blocked) 다음 걸음을
    바로 시작한다. 점프는 시점을 돌리지 않아 막힘 신호가 그대로 남으므로, 안 풀리면 walk_ms를 다 걷고(walked) 다음 걸음으로 간다.
    카드 detour에 jump_max가 있으면(R18. RouteDetour) 점프를 더 한다: 점프 걸음이 jump_cut_ms 안에 halted·aborted로 끊겼으면 다음 막힘도 점프(사건에 why retry),
    돌기가 쪽을 바꿀 차례면 먼저 돌지 않고 점프(why flip)하고 그다음 막힘에서 바꾼 쪽으로 돈다. 한 묶음의 수는 jump_max로 막는다.
    walk_ms를 다 걸었을 때 마커가 정면이고 경로가 마커와 크게 갈리되 등 뒤는 아니면(heading·전투·막힘 중이 아닐 때) 그 조건이 이어지는 동안 MARKER_WALK_MS까지
    더 걷는다(사건 bt/route_detour_marker(marker, route), 끝나면 reason은 그대로 walked). 깊이 신호 front_blocked가 신선하게 True면(앞이 막혔다) 마커 쪽으로 더 걷지 않는다.
    돌아가는 동안에도 RouteSteer는 관측마다 돌려 경로를 놓치지 않지만 그 조향은 쓰지 않는다. 사건 bt/route_detour
    (kind jump|turn, bout, step, turn이면 side·turn_deg·flip·side_src depth|track, 더 한 점프면 why retry|flip), bt/route_detour_end(reason walked|blocked|aborted|halted, ms).
    돌아가는 걸음이 끝나기 전에는 ms가 지나도 SUCCESS로 끝내지 않는다. 기억(RouteDetour)은 halt를 거쳐도 남긴다.
    갇힘(카드 perception.minimap_route.stall과 detour가 둘 다 있을 때만. 없으면 동작이 그대로다): 벽 모서리에 전진을 누른 채 걸려도 화면 움직임은
    커서 blocked가 안 서므로, 신호 route_thumb(미니맵 축소 그림. 걸으면 흐르고 막히면 가만하다)을 StallWatch(lag_ms, still_max, stall_ms)로 본다.
    걷는 중(마지막으로 받아들인 조향이 전진이고 돌아가는 걸음이 없다)인 새 관측마다 update하고, 그림이 stall_ms 동안 안 변했으면
    사건 bt/route_stall(ms, diff, src thumb)을 내고 그 틱을 blocked가 선 것으로 보아 돌아가기를 시작한다(돌아가는 걸음 중에는 보지 않는다).
    기억은 halt·_stop·돌아가기 시작에서 지운다.
    깊이 보태기(depth_cues가 신선하게 값을 줄 때만, 이번 관측의 combat이 True이거나 heading 중이면 꺼진다. 깊이가 없거나 낡으면 아래는 하나도 일어나지 않고 동작이 그대로다):
    (a) 빠른 막힘: 걷는 중(StallWatch의 walking과 같다) front_blocked가 True인 view가 첫 True view의 t_ns부터 지금 view까지 FRONT_STALL_MS 이어지면(같은 view는 한 번만 센다.
    False view·깊이 없음·걷지 않음·전투·heading이면 다시 센다) 사건 bt/route_stall(ms, diff None, src depth)을 내고 돌아가기를 시작한다(썸네일 막힘은 src thumb).
    (b) 돈 뒤 앞 확인: 돌아가는 걸음이 돌기를 마친 틱에 깊이가 있으면 바로 걷지 않고 키를 뗀 채 'look' 단계에서 돈 끝 + DEPTH_SETTLE_MS보다 뒤 view를 최대 LOOK_WAIT_MS 기다린다.
    그 view의 front_blocked가 True면 사건 bt/route_detour_end(reason still_blocked)로 걸음을 끝내고 같은 틱에 같은 묶음의 다음 걸음(더 돈다)을 시작한다(한 묶음 STILL_BLOCKED_MAX번까지,
    넘으면 깊이를 무시하고 걷는다). False면 걷고, view가 안 오면 LOOK_WAIT_MS 뒤에 걷는다.
    (c) 썸네일 막힘 거르기: StallWatch가 막힘을 냈는데 depth_cues의 front(grid 가운데 행·가운데 열 최댓값)가 수이고 FRONT_OPEN보다 작으면(앞이 트였다) route_stall과 돌아가기를 하지 않고
    사건 bt/route_stall_veto(ms, diff, front)만 낸다(직전에 거른 관측 시각에서 VETO_WINDOW_MS 안에 다시 서면 거르지 않고 원래대로 돌아가기를 한다. 거른 시각은 veto했을 때만 갱신한다. 40–45차 하역장 리스폰 막힘 12번은 웅크린 걸음 + 곧은 길에서 썸네일 차 0.08–0.14인 오탐이었다. depth front 0.08. 실제 막힘 9번은 front 0.79–1.55).
    편향(bb['route_bias'], 읽기만 한다. 없거나 모양이 틀리면 무시하고 동작은 달라지지 않는다): 다른 곳이 낸 '이 출구 쪽' 각도
    {deg, t_ns, until_ns, src, id}를 새 id마다 한 번 다룬다. 잎은 소비한 관측(t_ns, 주 판독, 갈래 묶음)을 약 HISTORY_MS 기억해 두고,
    t_ns에서 BIAS_MATCH_MS 안인 관측(갈래 하나 이상)의 갈래 중 deg에 가장 가까운 것(BIAS_PICK_DEG 이내)을 고른 뒤, 그 뒤 관측들을
    이어 지금 관측까지 옮긴다: 갈래 묶음 맞추기를 먼저 쓰고, 안 되면(갈래가 하나인 관측 등) 두 관측의 look 카운터 차로 센 지도 회전
    rot = -(차)/마우스단위/도(카운터가 없으면 0)를 직전 갈래에 더한 기대각에서 JUMP_DEG 안의 가장 가까운 갈래로 잇는다(두 관측 사이가 RESYNC_MS를 넘으면 잇지 않는다.
    지금 관측은 묶음 맞추기면 맞는지만 보고, 카운터로 이었으면 그 갈래로 씨앗만 심는다).
    t_ns 근처 관측이 없으면(잎이 멈춘 동안 낸 편향) actuator.last_look_ns가 정수이고 t_ns보다 이전일 때(그 뒤 시점 회전이 없었다) 지금 관측을
    bias 프레임으로 쓰고(갈래 하나 이상, 이어 옮기기는 없다) 그 밖에는 no_frame이다. 한 번이라도 못 이으면 적용하지 않는다. 옮겨지면 RouteSteer의
    따르는 상태(_prev·_set·_track·_track_ns·_turn_sign)를 그 갈래로 바꾸고 _cand를 비운 뒤 지금 관측은 평소처럼 돌린다
    (막힘 돌아가기의 첫 방향도 그 갈래 쪽이 된다). 사건 bt/route_bias(id, src, applied, reason ok|no_frame|far|lost|expired, deg, pick).
    다시 잡기(actuator.look_dx_total이 정수로 있을 때만. 없으면 동작이 달라지지 않는다): 다른 서브트리가 이 잎을 멈추고 시점을 돌렸다가
    잎이 재개하면 미니맵이 그만큼 돌아 있는데 RESYNC_MS가 지나 있어 주 판독(뒤쪽 선일 수 있다)으로 떨어지고 뒤돌았다. 잎은 틱이 끝날 때마다
    보낸 look 입력 누적값을 _yaw_ref에 두어 자기 회전을 흡수하고, 새 gameplay 관측에서 total - _yaw_ref(남이 보낸 look. 잎이 멈춘 동안 것)가
    0이 아니거나(재개한 잎이 기억이 RESYNC_MS보다 오래다면 0이어도) 기억한 갈래 각을 -ext/units_per_degree도(카메라가 오른쪽으로 돌면
    갈래는 왼쪽에 보인다)만큼 돌려 기대각으로 삼고, 그에 가장 가까운 갈래(REANCHOR_DEG 이내)를 따르는 갈래로 다시 잡는다
    (RouteSteer.reanchor. 기억이 YAW_MEMORY_MS보다 오래면 하지 않는다. 맞는 갈래가 없으면 기억을 놓고 주 판독으로 간다).
    회전 없이 RESYNC_MS 안에 재개하면 평소 step이 한다. 남의 look(actuator.last_look_ns)이 LOOK_SETTLE_MS 안이면 화면이 아직 안 돌았으므로
    그 관측은 RouteSteer.step을 하지 않고(걷기 hold만 갱신) 다음 관측으로 미룬다(기준을 옮기지 않아 남의 회전이 남는다).
    사건 bt/route_reanchor(rot_deg, expected, pick, ok, age_ms)는 다시 잡기를 한 때만 난다.
    끝 전환 보류(RouteSteer 참고): 앞쪽 갈래를 따르다 등 뒤 판독이 나오면 보류 에피소드가 시작되어 END_HOLD_MS 동안 돌지 않고 기다린다(미니맵이
    접히거나 화살표가 가려 앞 갈래가 잠깐 빠진 경우). 기다리는 동안 새 조향이 없는 틱은 달리기를 떼고(한 번 release) 전진만 hold한다.
    에피소드가 시작될 때 사건 bt/route_end(track, angle, branches, hold_ms, blocked_by_bias), 보류 뒤 실제로 바꾸면
    bt/route_end_switch(angle, held_ms). route_bias를 채택하면(reason ok) 그 until_ns까지는 끝 전환을 하지 않는다
    (관측 시각이 뒤로 가 기억을 새로 쌓을 때는 이 차단도 놓는다).
    끝 알림(bb['route_end']): 잎이 bt/route_end를 내는 순간 {'t_ns': 그 관측의 t_ns, 'n': 이 잎 객체의 누적 횟수(1부터)}를 쓴다
    (ctx.bb에 set이 있으면 set, dict면 항목 대입, bb가 없으면 쓰지 않는다).
    편향 확인(bb['route_bias_ack']): bt/route_bias 또는 bt/route_heading 사건을 내는 순간 {'id', 'applied', 'reason'(사건과 같은 값),
    't_ns': ctx.now_ns}를 같은 방식으로 쓴다. heading 끝(bb['route_heading_end']): bt/route_heading_end를 내는 순간(halt 포함)
    {'id', 'reason', 'ms'(사건과 같은 값), 't_ns': ctx.now_ns}를 같은 방식으로 쓴다.
    방향 편향(bb['route_bias'].mode == 'heading', {mode, deg, t_ns, until_ns, src, id, release?}. mode가 없거나 'branch'면 위의 갈래 고르기.
    그 밖의 mode·release(없음 또는 'forward_branch'가 아닌 값)는 모양이 틀린 것이라 무시한다): deg는 t_ns 관측 화면 기준 각도(오른쪽 +)다.
    카운터(actuator.look_dx_total)가 정수여야 하고, t_ns 시점 카운터 값은 _hist에 적어 둔 값(t_ns에서 BIAS_MATCH_MS 안 관측)이나, 없으면
    actuator.last_look_ns < t_ns일 때 지금 값이다. 목표 카운터 target = 기준 + deg * 마우스단위/도. 시작하면 사건 bt/route_heading
    (id, src, deg, applied, reason ok|no_frame|expired|no_counter)을 내고, 성공하면 until_ns까지 틱마다 err = (target - 지금 카운터)를 도로 접어
    RouteSteer._steer_to와 같은 식(deadzone, TURN_GAIN, MAX_TURN_DEG, FORWARD_MAX_DEG, SPRINT_MAX_DEG)으로 돈다. 진행 중에는
    RouteSteer.step·끝 보류·route_end·다시 잡기를 하지 않고(_hist 기록과 bias 처리, 막힘 돌아가기는 한다) 갈래 판독을 따르지 않는다.
    끝나면 bt/route_heading_end(id, reason, ms)를 내고 RouteSteer 기억(_track·_prev·_set·_cand·끝 보류 에피소드)을 놓는다
    (hold_behind_until_ns는 그대로. 끝난 그 관측부터 주 판독으로 시작한다). reason: until(now_ns >= until_ns), new_bias(새 id의 bias가 왔다.
    어떤 mode든), halted(halt), released(release가 'forward_branch'이고 직전 관측 갈래에 |각| <= FORWARD_MAX_DEG가 없었는데 이번에 생겼다),
    lost(카운터가 사라졌다). 잎이 SUCCESS로 끝나 start되어도 이어진다(halt만 끝낸다).
    heading이 ok로 시작되면 끝 보류 에피소드와 후보 열을 끝낸다. heading 중 막힘 돌아가기의 첫 방향은 남은 각 err의 부호를 따른다
    (err가 0이면 RouteSteer._track).
    위협 아이콘 멈춰 서기(카드에 perception.minimap_route.threat가 있을 때만. 없으면 동작이 그대로다. 신호 threat_icon_bearing_deg·threat_icon_dist):
    이번 관측의 combat이 True가 아니고 heading·돌아가는 걸음 중이 아니고 쿨다운 중이 아닐 때 아이콘이 있고 |방위| <= front_deg이고 거리 <= hold_px이면
    전진·달리기를 떼고 멈춘다(사건 bt/route_threat_hold(bearing, dist)). 멈춰 있는 동안 새 관측마다 아이콘 쪽으로 마우스만 돌려(경로 조향과 같은 TURN_GAIN·MAX_TURN_DEG,
    |방위| <= face_deadzone_deg면 돌지 않는다. tag 'threat') 아이콘을 정면에 둔다. 아이콘이 사라지면 마지막으로 향한 채 기다린다. 키는 누르지 않고 mouse_left도 보내지 않는다.
    멈춰 있는 동안 RouteSteer·돌아가기·썸네일 막힘·깊이 빠른 막힘·마커 보태기는 하지 않는다(끝나면 StallWatch·빠른 막힘 기억과 RouteSteer 따르던 갈래 기억을 놓는다.
    멈춰서 돌린 시점 때문에 미니맵이 돌았다). 끝: hold_ms가 지나면 reason timeout(관측 시각)으로 끝내고 그 관측부터 다시 걷는다, 잎이 스스로 combat True를 보면 reason combat으로
    끝내고 그 틱은 아무것도 보내지 않는다, halt·경로를 잃음·gameplay가 아닌 관측·입력 거절이면 reason halted(사건 bt/route_threat_hold_end(reason, ms), 한 번만).
    쿨다운: 멈춤이 끝난 뒤(어떤 reason이든) cooldown_ms(관측 시각) 동안은 새로 멈추지 않는다(아이콘 한 무리를 한 목숨에 한 번만 멈추려는 것). start·halt를 거쳐도 남긴다.
    멈춰 있는 동안에는 SUCCESS로 끝내지 않는다(RUNNING).
    지켜보기(R7b. 카드 threat.watch {face_deg, exit_px, max_ms}가 있을 때만. 없으면 위 R7의 동작이 그대로고 사건·bb 쓰기도 늘지 않는다): 멈춤이 reason timeout으로 끝나면
    (combat·halted로 끝났으면 아니다) 같은 관측부터 지켜보기가 시작된다(사건 bt/route_watch_start(bearing, dist, alert). 대상은 베이지 아이콘 threat_icon_*과
    빨간 경보 threat_alert_*(카드에 threat.alert가 있을 때만 신호가 온다) 중 가까운 것이고 alert는 빨간 쪽이 가까울 때 True. 둘 다 없으면 bearing·dist None).
    새 관측마다 RouteSteer·돌아가기·깊이 빠른 막힘·깊이 거르기보다 먼저 이것을 본다: combat True면 끝(reason combat)내고 키를 떼고 그 틱은 아무것도 보내지 않는다.
    대상이 없으면 처음 없어진 때부터 1500 ms가 넘어야 끝(gone), 그 전에는 눌린 키를 유지하고 돌지 않는다. 대상 거리 > exit_px면 far, 시작 뒤 max_ms 초과면 max.
    |방위| > face_deg면 마우스를 clamp(방위 * WATCH_TURN_GAIN, +/-WATCH_MAX_TURN_DEG)도 돌려(tag 'watch') 대상을 정면으로 당긴다(아니면 돌지 않는다).
    걷기: r = wrap(route_bearing - 이번에 돌린 각)로 |r| < 67.5면 앞, |r| > 112.5면 뒤, 22.5 < r < 157.5면 오른쪽, -157.5 < r < -22.5면 왼쪽
    (카드 controls forward·back·left·right. 합쳐질 수 있다. 달리기는 하지 않는다). 원하는 키는 HOLD_LEASE_MS로 hold, 눌렀다가 더는 원하지 않는 키는 release한다
    (tag forward·back·left·right). 경로가 안 보이는 관측은 이 잎 맨 앞의 검사가 FAILURE로 거르므로(halt와 같게 끝: halted) 거기까지 오지 않는다.
    지켜보는 중 막힘: 깊이 빠른 막힘·깊이 거르기는 끄고, 썸네일 StallWatch만 걷는 키가 하나라도 눌려 있을 때 돈다. 막힘이 나면 reason stall로 끝내고 평소 돌아가기를 시작한다.
    (R7c) 단 지켜보기 한 번에 막힘이 WATCH_STALL_MAX(3)번째가 되기 전까지는 끝내지 않고 WATCH_SIDESTEP_MS(1500 ms) 동안 옆걸음을 한다(사건 bt/route_watch_sidestep(n, side, src)):
    왼쪽·오른쪽 키 하나만 hold하고(앞·뒤는 뗀다. 대상을 보려고 도는 것은 그대로다) 깊이 side_open이 신선하게 갈리면 트인 쪽(src depth), 아니면 눌려 있던 옆키의 반대쪽, 그것도 없으면
    직전 옆걸음의 반대쪽(src flip), 처음이면 오른쪽(src default). 끝나면(관측 시각. 시각이 거꾸로 가면 취소) 평소 키로 돌아가고(대상이 없는 관측이면 그 관측만 경로 키를 돌지 않은 채 hold, 그 뒤는 누른 키 유지) StallWatch는 옆걸음 중에도 계속 센다. 카드 controls에 left·right가 없으면 옆걸음은 제자리에 서는 것이다(사이버펑크 카드에는 a·d가 있다).
    같은 관측의 틱은 눌린 키를 hold만 갱신한다. 끝(사건 bt/route_watch_end(reason, ms, turns, stalls). reason: combat|gone|far|max|stall|halted): 키를 모두 떼고,
    R7 쿨다운을 끝난 시각부터 다시 세고, RouteSteer 기억을 놓는다. halt·_stop·입력 거절은 halted. 지켜보는 동안에는 SUCCESS로 끝내지 않는다(RUNNING).
    벽 훑기(R9. 카드 perception.minimap_route.scan {near_m, marker_deg, offsets_deg, walk_ms, max_ms}가 있고 detour도 있을 때만. 없으면 동작·사건·bb 쓰기가 그대로다):
    목표 근처에서 마커가 정면인데 벽에 막히면(돌아가기를 시작할 자리) 돌아가기 걸음 대신 입구를 찾는다(54차 20261205-215246 256–298초: 목표 10 m, 마커 정면 벽 뒤,
    입구는 왼쪽 30~45도. 돌아가기가 되풀이해 실패했고 다른 서브트리의 hit_turn이 이 잎을 멈추고 시점을 돌렸다). 시작 조건(모두): 카드에 scan, look 카운터가 정수,
    objective_dist의 stable_m <= near_m(stable_t_ns가 SCAN_DIST_FRESH_MS 안), 최근 읽기(valid True인 m)가 신선하게 near_m + SCAN_FAR_MARGIN_M보다 멀지 않다(목표가 멀리 바뀌는 5초 동안 stable_m이 낡은 값으로 남는다. 읽기 사이에 ''·'M' 같은 무효 읽기가 끼므로
    잎은 새 gameplay 관측마다 멀다는 유효한 읽기의 t_ns를 기억해 SCAN_DIST_FRESH_MS 동안 같게 본다. 20261205-165235 48.9초: 125 m 읽기가 47.9초였다),
    화면 마커 |방위| <= marker_deg, 깊이 front_blocked가 신선하다(전투 중에도 쓴다). 세션(_sc)이 이미 있으면 scan과 카운터만 있으면 이어간다.
    시작 관측이 마지막 look에서 LOOK_SETTLE_MS 안이면(화면이 아직 안 돌았다) 세션은 열되 단계 'settle'로 아무것도 보내지 않고 안정된 새 화면에서 마커가 보여 마커 월드 yaw를 고치면
    (LOOK_WAIT_MS가 지나면 시작 관측 값 그대로) 첫 후보를 시작한다.
    세션은 시도한 방향을 월드 yaw(카운터 / 마우스단위/도)로 기억해 남이 시점을 돌려도 지워지지 않고, halt·start·_stop·입력 거절을 거쳐도 이어진다(끝나지 않은 걸음은 재개한 첫 새 관측에서 다시 겨눈다).
    한 걸음 = 후보(마커 월드 yaw + s*offset. s는 깊이 트인 쪽, 없으면 마지막으로 걸은 쪽, 없으면 마커 부호. offsets마다 [s, -s] 순서, 시도한 yaw의 SCAN_TRIED_DEG 안이면 건너뜀)를
    제자리에서 돌아(turn, 새 관측마다 30도 이하, tag 'scan') 앞을 보고(look. 막혔으면 기억하고 바로 다음 후보, 트였거나 깊이가 없으면 걷는다), 달리지 않고 walk_ms 걷고(걷는 중 새로 막히면 일찍 끝냄),
    마커를 다시 향해(face) 앞을 본다(막혔으면 바로 다음 후보, 아니면 한 걸음이 끝나 평소 조향으로 돌아간다). 걷는 동안 StallWatch·빠른 막힘은 세지 않고 RouteSteer는 돌리되 조향은 버리며 SUCCESS로 끝내지 않는다.
    세션 끝(사건 bt/route_scan_end(reason, ms, steps, tries)): max(max_ms 초과·시계 되돌림), far(확정 거리나 신선한 최근 읽기가 near_m + SCAN_FAR_MARGIN_M보다 멂),
    exhausted(남은 후보가 없다. 같은 틱에 평소 돌아가기를 시작한다), off(look 카운터가 사라졌다). max·exhausted 뒤에는 SCAN_COOLDOWN_MS 동안 새 세션을 열지 않는다.
    사건 bt/route_scan_start(dist, marker, side), bt/route_scan_try(off, yaw, result blocked|open|nodepth), bt/route_scan_walk(off, ms, reason walked|blocked).
    bb route_scan_active(시작 True, 끝 False)와 route_scan_until_ns(시작 t0 + max_ms, 끝 None)를 쓴다.
    """

    def __init__(self, ms: float = 20_000) -> None:
        self.ms = ms
        self._steer = RouteSteer()
        self._dt = RouteDetour()
        self._dt_on = False                           # 카드에 detour가 있다
        self._dt_phase: Optional[str] = None          # 돌아가는 걸음의 단계: None(없음), 'turn', 'look'(돈 뒤 앞 확인), 'walk'
        self._dt_remain = 0.0                         # 더 돌 각도(오른쪽 +)
        self._dt_t0 = 0                               # 걸음 시작 시각
        self._dt_walk_t0 = 0                          # 걷기 시작 시각
        self._dt_clear = False                        # 걷기 시작 뒤 막힘 신호가 한 번이라도 False였다
        self._dt_marker = False                       # 이 걸음이 마커 쪽으로 더 걷기 시작했다(사건을 냈다)
        self._sw = StallWatch()
        self._sw_on = False                           # 카드에 stall이 있고 detour도 켜져 있다(갇힘의 대응이 돌아가기다)
        self._stall = False                           # 이번 틱에 갇힘이 감지됐다(_detour_tick이 읽고 지운다)
        self._fs_first: Optional[int] = None          # 이어진 front_blocked view의 첫 t_ns(빠른 막힘)
        self._fs_last: Optional[int] = None           # 마지막으로 센 view의 t_ns
        self._fs_fires: list[int] = []                # (a)가 난 관측 시각들(start를 거쳐도 남기고 halt에서 지운다)
        self._dt_look_t0 = 0                          # 'look' 단계 시작(돈 끝) 시각
        self._veto_ns: Optional[int] = None           # 마지막으로 썸네일 막힘을 거른(veto) 관측 시각(start·halt를 거쳐도 남긴다)
        self._still_n = 0                             # 이 묶음에서 still_blocked로 끝낸 걸음 수
        self._still_bout = 0                          # _still_n이 센 묶음 번호(RouteDetour.bouts)
        self._jump: Optional[str] = None
        self._jump_ms = DEFAULT_TAP_MS
        self._last_frame_id: Optional[int] = None
        self._hist: deque = deque()                   # 소비한 관측 (t_ns, 주 판독, 갈래 묶음, 그때 look 누적 카운터 또는 None)
        self._bias_id = None                          # 마지막으로 다룬 route_bias의 id
        self._route_end_n = 0                         # bb['route_end']에 쓴 누적 횟수
        self._hd: Optional[dict] = None               # 진행 중인 heading(id, target, until_ns, release, t0_ns, front)
        self._th: Optional[dict] = None               # 카드 perception.minimap_route.threat(없으면 None: 멈춰 서기를 하지 않는다)
        self._th_hold: Optional[dict] = None          # 진행 중인 위협 아이콘 멈춤(t0_ns: 시작한 관측 시각)
        self._th_cool_ns: Optional[int] = None        # 마지막 멈춤이 끝난 시각(start·halt를 거쳐도 남긴다)
        self._th_watch: Optional[dict] = None         # 카드 threat.watch(없으면 None: 지켜보기를 하지 않는다)
        self._wt: Optional[dict] = None               # 진행 중인 지켜보기(t0_ns, turns, missing_ns, 막힘 stalls와 옆걸음 side_*·last_side)
        self._wt_keys: dict[str, str] = {}            # 지켜보기가 눌러 둔 키(tag -> key)
        self._wk: dict[str, Optional[str]] = {}       # 지켜보기가 쓰는 카드 조작 키(forward·back·left·right. start가 채운다)
        self._sc_cfg: Optional[dict] = None           # 카드 scan(없거나 detour가 없으면 None: 벽 훑기를 하지 않는다)
        self._sc: Optional[dict] = None               # 벽 훑기 세션(t0_ns, marker_yaw, tried, last_side, steps, tries. halt·start를 거쳐도 남긴다)
        self._sc_phase: Optional[str] = None          # 벽 훑기 걸음의 단계: None, 'settle'(시작 직후 화면이 돌기를 기다림), 'turn', 'look', 'walk', 'face'
        self._sc_target = 0.0                         # 돌아 겨눌 월드 yaw(도)
        self._sc_cand = 0.0                           # 지금 후보의 마커 기준 각(도, 부호 있음)
        self._sc_look_t0: Optional[int] = None        # 'look'(face의 마커 확인 포함) 시작 시각. face에서 아직 도는 중이면 None
        self._sc_walk_t0 = 0                          # 걷기 시작 시각
        self._sc_clear = False                        # 걷기 시작 뒤 막힘 신호가 한 번이라도 False였다
        self._sc_cool_ns: Optional[int] = None        # 세션이 max·exhausted로 끝난 관측 시각(새 세션 쿨다운)
        self._sc_far_ns: Optional[int] = None         # 마지막으로 본 '멀다'는 유효한 읽기(m > near_m + SCAN_FAR_MARGIN_M)의 t_ns(start·halt를 거쳐도 남긴다)
        self._yaw_ref: Optional[int] = None           # 잎 자신의 회전을 흡수한 look_dx_total(남이 보낸 look만 그 뒤에 남는다)
        self._resumed = False                         # start·halt 뒤 첫 gameplay 관측을 기다린다
        self._yaw_ext = False                         # 이번 틱에서 남의 look(ext)을 재서 썼다
        self._upd = DEFAULT_LOOK / 45                 # 마우스 단위/도
        self._forward: Optional[str] = None
        self._sprint: Optional[str] = None
        self._pressed = False                         # 누른 키가 있을 수 있다(release할 때만 지운다)
        self._walk: Optional[tuple[bool, bool]] = None   # 마지막으로 받아들인 조향의 (전진, 달리기)
        self._ds_view_t: Optional[int] = None            # 마지막으로 연속 깊이 조향을 계산한 view.t_ns
        self._ds_world_yaw: Optional[float] = None       # 5 Hz 깊이 갱신 사이에 유지할 월드 회피 방위
        self._ds_off_deg = 0.0
        self._ds_sign = 0
        self._nav_strafe_bias = 0.0
        self._nav_look_used = False
        self._t0 = 0

    def start(self, ctx) -> None:
        spec = ctx.services['card'].minimap_route() or {}
        dz = spec.get('turn_deadzone_deg')
        self._steer.deadzone_deg = TURN_DEADZONE_DEG if dz is None else float(dz)
        self._forward = _key(ctx, 'forward')
        self._sprint = _key(ctx, 'sprint')
        detour = spec.get('detour')
        self._dt_on = bool(detour)
        if self._dt_on:
            self._dt.configure(*(detour[k] for k in ('bout_ms', 'step_deg', 'max_deg', 'flip_deg', 'walk_ms')),
                               jump_max=detour.get('jump_max'), jump_cut_ms=detour.get('jump_cut_ms'))
            self._jump = _key(ctx, 'jump')
            jump_spec = ctx.services['card'].control('jump') or {}
            self._jump_ms = int(jump_spec.get('ms', DEFAULT_TAP_MS))
        stall = spec.get('stall')
        self._sw_on = bool(stall) and self._dt_on
        self._sw.reset()
        self._fs_reset()
        self._ds_reset()
        self._stall = False
        if self._sw_on:
            self._sw.configure(*(stall[k] for k in ('lag_ms', 'still_max', 'stall_ms')))
        threat = spec.get('threat')
        self._th = {k: float(threat[k]) for k in ('hold_px', 'front_deg', 'hold_ms', 'face_deadzone_deg', 'cooldown_ms')} if threat else None
        watch = threat.get('watch') if threat else None
        self._th_watch = {k: float(watch[k]) for k in ('face_deg', 'exit_px', 'max_ms')} if watch else None
        self._wk = {tag: _key(ctx, tag) for tag in ('forward', 'back', 'left', 'right')} if self._th_watch else {}
        scan = spec.get('scan')
        self._sc_cfg = ({'near_m': float(scan['near_m']), 'marker_deg': float(scan['marker_deg']),
                         'offsets': tuple(float(o) for o in scan['offsets_deg']), 'walk_ms': float(scan['walk_ms']),
                         'max_ms': float(scan['max_ms'])} if scan and self._dt_on else None)
        look = ctx.services['card'].control('look') or {}
        self._upd = look.get('units_per_degree') or DEFAULT_LOOK / 45
        self._resumed = True
        self._t0 = ctx.now_ns

    @staticmethod
    def _yaw_total(ctx) -> Optional[int]:
        """actuator.look_dx_total. 없거나 bool·정수가 아니면 None(다시 잡기를 하지 않는다)."""
        total = getattr(ctx.actuator, 'look_dx_total', None)
        return total if isinstance(total, int) and not isinstance(total, bool) else None

    def tick(self, ctx) -> Status:
        before = self._yaw_total(ctx)
        self._yaw_ext = False
        status = self._tick(ctx, before)
        after = self._yaw_total(ctx)
        if after is not None:
            if self._yaw_ext or self._yaw_ref is None or before is None:
                self._yaw_ref = after                    # 남의 look을 이번 관측에서 썼다: 기준을 지금으로
            else:
                self._yaw_ref += after - before          # 이번 틱에 잎이 보낸 look만 흡수한다(남의 look은 다음 새 관측까지 남는다)
        return status

    def _tick(self, ctx, yaw_total: Optional[int]) -> Status:
        bb = getattr(ctx, 'bb', None)
        if (bb is not None and bb.get('input_rest') is True) or ctx.snap.get('input_rest') is True:
            self._stop(ctx)
            return self._running(ctx)
        obs = ctx.snap.get('obs')
        signals = getattr(obs, 'signals', None) or {}
        bearing = signals.get('route_bearing')
        if (not signals.get('route_visible') or isinstance(bearing, bool) or not isinstance(bearing, Real)
                or not math.isfinite(bearing) or self._forward is None):
            return self._fail(ctx)
        stats = ctx.services.get('route_stats')
        if isinstance(stats, dict):
            for name in STAT_KEYS:
                stats.setdefault(name, 0)
        steer = None
        new_frame = obs.frame_id != self._last_frame_id
        if new_frame:
            self._last_frame_id = obs.frame_id
            _bump(stats, 'obs')
            if ctx.services['card'].state_class(obs.state) != 'gameplay':
                self._stop(ctx)
                return self._running(ctx)
            if self._sc_cfg is not None:
                self._scan_note_far(ctx)
            branches = _branches(signals.get('route_branches'))
            if self._hist and obs.t_ns < self._hist[-1][0]:      # 관측 시각이 뒤로 갔다(새 녹화·시계 되돌림): 기억을 새로 쌓는다
                self._hist.clear()
                self._steer.hold_behind_until_ns = None          # 낡은 시계의 편향 차단도 함께 놓는다
            self._hist.append((obs.t_ns, float(bearing), branches, yaw_total))
            while (obs.t_ns - self._hist[0][0]) / 1e6 > HISTORY_MS:
                self._hist.popleft()
            if self._th is not None and self._wt is None and self._threat_gate(ctx, obs, signals):     # 위협 아이콘 앞에서 멈춰 서 있다(다른 것은 하지 않는다)
                if not self._threat_step(ctx, signals):
                    self._threat_end(ctx, 'halted', obs.t_ns)
                    self._release(ctx)
                    return FAILURE
                return self._running(ctx)
            if self._wt is not None:                             # 지켜보는 중(끝나지 않은 틱은 여기서 마친다. 끝난 관측은 평소대로 이어간다)
                status = self._watch_tick(ctx, obs, signals, float(bearing))
                if status is not None:
                    return status
            if self._sw_on:
                walking = self._walk is not None and self._walk[0] and self._dt_phase is None and self._sc_phase is None
                hit = self._sw.update(obs.t_ns, signals.get('route_thumb'), walking)
                if hit is not None:
                    front = depth_cues(ctx.snap, ctx.now_ns)['front'] if self._depth_on(ctx) else None
                    recent = self._veto_ns is not None and 0 <= obs.t_ns - self._veto_ns <= VETO_WINDOW_MS * 1e6
                    if front is not None and front < FRONT_OPEN and not recent:     # 깊이는 앞이 트였다고 한다: 썸네일 오탐
                        self._veto_ns = obs.t_ns
                        ctx.emit('bt', 'route_stall_veto', {'ms': hit['ms'], 'diff': hit['diff'], 'front': round(front, 3)})
                    else:
                        ctx.emit('bt', 'route_stall', {'ms': hit['ms'], 'diff': hit['diff'], 'src': 'thumb'})
                        self._stall = True
            if self._dt_on and not self._stall:
                self._front_stall(ctx)
            deferred = False
            if self._hd is not None:                             # heading 중에는 다시 잡지 않는다(그동안 남이 돌린 look은 기준에 흡수한다)
                self._yaw_ext = True
                self._resumed = False
            else:
                deferred = self._reanchor(ctx, obs.t_ns, branches, yaw_total)
            self._apply_bias(ctx, yaw_total)
            if self._hd is not None and self._heading_alive(ctx, branches, yaw_total):
                steer = self._heading_steer(yaw_total)           # 갈래를 따르지 않고 카운터 목표로 돈다
            elif not deferred:                                   # 미룬 관측은 회전 전 화면이라 조향하지 않고 걷기만 갱신한다
                jumps, switches, alt = self._steer.jumps, self._steer.switches, self._steer.alt
                ends, end_switches = self._steer.ends, self._steer.end_switches
                steer = self._steer.step(bearing, obs.t_ns, branches)
                _bump(stats, 'jumps', self._steer.jumps - jumps)
                _bump(stats, 'switches', self._steer.switches - switches)
                _bump(stats, 'alt', self._steer.alt - alt)
                if self._steer.ends > ends:
                    hold = self._steer.hold_behind_until_ns
                    track = self._steer._track
                    ctx.emit('bt', 'route_end', {
                        'track': None if track is None else round(track, 1), 'angle': round(float(bearing), 1),
                        'branches': [round(b, 1) for b in branches], 'hold_ms': END_HOLD_MS,
                        'blocked_by_bias': hold is not None and hold > obs.t_ns})
                    self._route_end_n += 1
                    self._write_bb(ctx, 'route_end', {'t_ns': obs.t_ns, 'n': self._route_end_n})
                if self._steer.end_switches > end_switches:
                    ctx.emit('bt', 'route_end_switch', {'angle': round(float(bearing), 1),
                                                        'held_ms': round(self._steer.last_end_held_ms)})
        elif self._th_hold is not None:                              # 같은 관측: 멈춰 선 채 기다린다(보낼 것이 없다)
            return self._running(ctx)
        elif self._wt is not None:                                   # 같은 관측: 지켜보며 누른 키의 hold만 갱신한다
            if not self._watch_hold(ctx, tuple(self._wt_keys)):
                self._watch_end(ctx, 'halted', ctx.now_ns)
                self._release(ctx)
                return FAILURE
            return RUNNING
        ok = self._detour_tick(ctx, new_frame) if self._dt_on else None     # 조향은 버리고 돌아가는 걸음을 한다
        if ok is None and steer is not None:
            _bump(stats, 'accepted')
            steer = self._apply_depth_steer(ctx, steer)
            if signals.get('combat') is True and steer.forward:
                steer = steer._replace(sprint=True)        # 전투 중에는 걷는 동안 달려서 지나간다(각도와 무관)
            self._walk = (steer.forward, steer.sprint)
            ok = self._send(ctx, steer, stats)
        elif ok is None:
            ok = self._renew(ctx)
        if not ok:
            self._detour_end(ctx, 'aborted')
            self._scan_pause()
            self._release(ctx)
            return FAILURE
        return self._running(ctx)

    def halt(self, ctx) -> None:
        self._sw.reset()
        self._fs_reset()
        self._ds_reset()
        self._fs_fires.clear()
        self._detour_end(ctx, 'halted')
        self._scan_pause()
        self._heading_end(ctx, 'halted')
        self._threat_end(ctx, 'halted', ctx.now_ns)
        self._watch_end(ctx, 'halted', ctx.now_ns)
        self._release(ctx)
        self._resumed = True

    def _reanchor(self, ctx, t_ns: int, branches: tuple[float, ...], total: Optional[int]) -> bool:
        """멈춰 있는 동안 남이 돌린 시점(total - _yaw_ref)만큼 따르던 갈래 각을 돌려 다시 잡는다. 지금 관측은 아직 RouteSteer에 안 넣었다.
        다시 잡는 때: 남이 돌렸다(ext != 0), 또는 재개했고 기억이 RESYNC_MS보다 오래다(회전이 없어도 주 판독으로 떨어질 참이다).
        그 밖에는 평소 step에 맡긴다. 남의 look이 LOOK_SETTLE_MS 안이면 화면이 아직 안 돌았으니 True를 돌려 이번 관측의 step을 미룬다."""
        if total is None:
            return False
        if self._yaw_ref is None:
            self._resumed = False
            return False
        ext_px = total - self._yaw_ref
        steer = self._steer
        age_ms = (t_ns - steer._track_ns) / 1e6 if steer._track is not None and steer._track_ns is not None else None
        remembered = age_ms is not None and age_ms <= YAW_MEMORY_MS
        if ext_px != 0 or (self._resumed and age_ms is not None and age_ms > RESYNC_MS):
            last = getattr(ctx.actuator, 'last_look_ns', None)
            if (remembered and isinstance(last, int) and not isinstance(last, bool)
                    and last + LOOK_SETTLE_MS * 1e6 > t_ns):
                return True                              # 기준·재개 표시를 그대로 둔다(남의 회전을 흡수하지 않는다)
            self._yaw_ext = True
            track = steer._track
            rot_deg = -ext_px / self._upd
            pick = steer.reanchor(rot_deg, t_ns, branches)
            if remembered:
                ctx.emit('bt', 'route_reanchor', {
                    'rot_deg': round(rot_deg, 1), 'expected': round((track + rot_deg + 180.0) % 360.0 - 180.0, 1),
                    'pick': None if pick is None else round(pick, 1), 'ok': pick is not None, 'age_ms': round(age_ms)})
        self._resumed = False
        return False

    @staticmethod
    def _write_bb(ctx, key: str, value) -> None:
        """ctx.bb에 쓴다. set이 있으면 set, dict면 항목 대입, bb가 없으면 쓰지 않는다."""
        bb = getattr(ctx, 'bb', None)
        if bb is None:
            return
        setter = getattr(bb, 'set', None)
        if callable(setter):
            setter(key, value)
        else:
            bb[key] = value

    def _apply_bias(self, ctx, total: Optional[int] = None) -> None:
        """새 route_bias가 있으면 한 번 다룬다(적용 못 해도 id는 기억한다). 지금 관측은 _hist의 마지막이고 아직 RouteSteer에 안 넣었다.
        total은 이 틱을 시작할 때의 look 누적 카운터(heading의 기준이다). 새 id가 오면 진행 중인 heading을 먼저 끝낸다."""
        bb = getattr(ctx, 'bb', None)
        bias = _bias(bb.get('route_bias')) if bb is not None else None
        if bias is None or bias['id'] == self._bias_id:
            return
        self._bias_id = bias['id']
        self._heading_end(ctx, 'new_bias')
        if bias.get('mode') == 'heading':
            self._heading_start(ctx, bias, total)
            return
        deg = float(bias['deg'])
        pick, reason = None, 'expired'
        if ctx.now_ns < bias['until_ns']:
            pick, reason = self._carry_bias(deg, bias['t_ns'], getattr(ctx.actuator, 'last_look_ns', None))
            if reason == 'ok':
                self._steer.hold_behind_until_ns = bias['until_ns']      # 채택한 동안은 앞에서 뒤로 끝 전환을 하지 않는다
        ctx.emit('bt', 'route_bias', {'id': bias['id'], 'src': bias['src'], 'applied': reason == 'ok', 'reason': reason,
                                      'deg': deg, 'pick': pick})
        self._write_bb(ctx, 'route_bias_ack', {'id': bias['id'], 'applied': reason == 'ok', 'reason': reason, 't_ns': ctx.now_ns})

    def _heading_start(self, ctx, bias: dict, total: Optional[int]) -> None:
        """heading 편향을 한 번 다룬다. 기준 카운터(t_ns 시점의 look 누적값)를 구해 목표 카운터로 삼고 사건을 낸다."""
        deg = float(bias['deg'])
        reason, base = 'ok', None
        if ctx.now_ns >= bias['until_ns']:
            reason = 'expired'
        elif total is None:
            reason = 'no_counter'
        else:
            base = self._heading_base(ctx, bias['t_ns'], total)
            if base is None:
                reason = 'no_frame'
        if reason == 'ok':
            branches = self._hist[-1][2]
            self._hd = {'id': bias['id'], 'target': base + deg * self._upd, 'until_ns': bias['until_ns'],
                        'release': bias.get('release'), 't0_ns': ctx.now_ns,
                        'front': any(abs(b) <= FORWARD_MAX_DEG for b in branches)}
            self._steer._cand = []                    # 끝 보류 에피소드 중이었다면 끝낸다(heading 동안 달리기 떼기가 되풀이되지 않게)
            self._steer._end_episode()
        ctx.emit('bt', 'route_heading', {'id': bias['id'], 'src': bias['src'], 'deg': deg, 'applied': reason == 'ok',
                                         'reason': reason})
        self._write_bb(ctx, 'route_bias_ack', {'id': bias['id'], 'applied': reason == 'ok', 'reason': reason, 't_ns': ctx.now_ns})

    def _heading_base(self, ctx, t_ns, total: int) -> Optional[int]:
        """t_ns 시점의 look 누적값. t_ns 근처(BIAS_MATCH_MS) 관측에 적어 둔 값, 없으면 t_ns 뒤에 보낸 look이 없을 때 지금 값, 아니면 None."""
        near = [h for h in self._hist if h[3] is not None and abs(h[0] - t_ns) / 1e6 <= BIAS_MATCH_MS]
        if near:
            return min(near, key=lambda h: abs(h[0] - t_ns))[3]
        last = getattr(ctx.actuator, 'last_look_ns', None)
        if isinstance(last, int) and not isinstance(last, bool) and last < t_ns:
            return total
        return None

    def _heading_alive(self, ctx, branches: tuple[float, ...], total: Optional[int]) -> bool:
        """진행 중인 heading이 이번 관측에서도 이어지는가. 끝나는 조건이면 끝내고 False."""
        hd = self._hd
        front = any(abs(b) <= FORWARD_MAX_DEG for b in branches)
        reason = None
        if ctx.now_ns >= hd['until_ns']:
            reason = 'until'
        elif total is None:
            reason = 'lost'
        elif hd['release'] == 'forward_branch' and hd['front'] is False and front:
            reason = 'released'
        if reason is not None:
            self._heading_end(ctx, reason)
            return False
        hd['front'] = front
        return True

    def _heading_steer(self, total: int) -> Steer:
        """목표 카운터까지 남은 각도 err(도)로 RouteSteer._steer_to와 같은 식의 조향을 만든다."""
        err = _wrap((self._hd['target'] - total) / self._upd)
        turn = max(-MAX_TURN_DEG, min(MAX_TURN_DEG, err * TURN_GAIN)) if abs(err) > self._steer.deadzone_deg else 0.0
        return Steer(turn, abs(err) < FORWARD_MAX_DEG, abs(err) < SPRINT_MAX_DEG)

    def _heading_end(self, ctx, reason: str) -> None:
        """진행 중인 heading이 있으면 끝내고 RouteSteer 기억을 놓는다(hold_behind_until_ns는 그대로). 다음 step은 주 판독으로 시작한다."""
        hd = self._hd
        if hd is None:
            return
        self._hd = None
        steer = self._steer
        steer._track = steer._prev = None
        steer._set = ()
        steer._cand = []
        steer._end_episode()
        ms = round((ctx.now_ns - hd['t0_ns']) / 1e6)
        ctx.emit('bt', 'route_heading_end', {'id': hd['id'], 'reason': reason, 'ms': ms})
        self._write_bb(ctx, 'route_heading_end', {'id': hd['id'], 'reason': reason, 'ms': ms, 't_ns': ctx.now_ns})

    def _carry_bias(self, deg: float, t_ns, last_look_ns=None) -> tuple[Optional[float], str]:
        """편향 각도 deg를 bias 프레임(t_ns 근처의 갈래가 있는 관측)의 갈래에 대고, 지금 관측까지 옮겨 RouteSteer에 넘긴다. (고른 갈래, 이유).
        근처 관측이 없으면 last_look_ns가 정수이고 t_ns보다 이전일 때 지금 관측이 bias 프레임이다(이어 옮기기 없음)."""
        hist = list(self._hist)
        near = [i for i, h in enumerate(hist) if h[2] and abs(h[0] - t_ns) / 1e6 <= BIAS_MATCH_MS]
        if near:
            i = min(near, key=lambda k: abs(hist[k][0] - t_ns))
        elif (hist and hist[-1][2] and isinstance(last_look_ns, int) and not isinstance(last_look_ns, bool)
                and last_look_ns < t_ns):
            i = len(hist) - 1
        else:
            return None, 'no_frame'
        pick = min(hist[i][2], key=lambda b: _diff(b, deg))
        if _diff(pick, deg) > BIAS_PICK_DEG:
            return pick, 'far'
        temp = RouteSteer(self._steer.deadzone_deg)
        temp._prev, temp._set, temp._track, temp._track_ns = pick, hist[i][2], pick, hist[i][0]
        temp._turn_sign = self._steer._turn_sign
        for k in range(i + 1, len(hist)):
            t, bearing, branches, total = hist[k]
            last = k == len(hist) - 1
            if temp._match_set(t, branches) is not None:
                if not last:                            # 지금 관측은 맞는지만 보고 넣지 않는다(잎이 평소처럼 돌린다)
                    temp.step(bearing, t, branches)
                continue
            if (t - hist[k - 1][0]) / 1e6 > RESYNC_MS:    # 오래 끊긴 사이는 카운터로 잇지 않는다(그동안 걸었을 수 있다)
                return pick, 'lost'
            near_pick = self._dead_reckon(temp._prev, hist[k - 1][3], total, branches)
            if near_pick is None:
                return pick, 'lost'
            temp._prev = temp._track = near_pick        # 지금 관측이어도 회전한 각으로 씨앗만 심는다(step은 잎이 평소처럼 한다)
            temp._set, temp._track_ns = branches, t
        for name in ('_prev', '_set', '_track', '_track_ns', '_turn_sign'):
            setattr(self._steer, name, getattr(temp, name))
        self._steer._cand = []
        self._steer._end_episode()
        return pick, 'ok'

    def _dead_reckon(self, prev: float, before: Optional[int], after: Optional[int], branches: tuple[float, ...]) -> Optional[float]:
        """갈래 묶음을 못 맞출 때: 직전 갈래 prev를 두 관측 사이 look 카운터 차가 돌린 만큼(없으면 0) 옮긴 기대각에 JUMP_DEG 안으로 가까운 갈래."""
        rot = -(after - before) / self._upd if before is not None and after is not None else 0.0
        expected = _wrap(prev + rot)
        pick = min(branches, key=lambda b: _diff(b, expected), default=None)
        return pick if pick is not None and _diff(pick, expected) <= JUMP_DEG else None

    def _running(self, ctx) -> Status:
        if self._dt_phase is not None or self._sc_phase is not None or self._th_hold is not None or self._wt is not None:
            return RUNNING
        return SUCCESS if (ctx.now_ns - self._t0) / 1e6 >= self.ms else RUNNING

    @staticmethod
    def _threat_icon(signals) -> Optional[tuple[float, float]]:
        """신호 threat_icon_bearing_deg·threat_icon_dist를 (방위, 거리)로. 둘 다 bool이 아닌 유한한 수일 때만, 아니면 None(아이콘 없음)."""
        bearing, dist = signals.get('threat_icon_bearing_deg'), signals.get('threat_icon_dist')
        for v in (bearing, dist):
            if isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v):
                return None
        return float(bearing), float(dist)

    def _threat_gate(self, ctx, obs, signals) -> bool:
        """새 관측 한 장에서 위협 아이콘 멈춤이 이번 틱을 맡는가(MARKER·heading과 달리 입력은 _threat_step이 보낸다).
        멈춤 중이면 combat True(끝, 이번 틱은 보낼 것 없이 True)·hold_ms 경과(끝, False로 평소 걷기로)를 먼저 보고, 아니면 True.
        멈춤 중이 아니면 combat·heading·돌아가는 걸음·쿨다운이 아니고 아이콘이 앞쪽 front_deg 안, hold_px 안일 때 멈추기 시작한다."""
        th, hold, t = self._th, self._th_hold, obs.t_ns
        combat = signals.get('combat') is True
        if hold is not None:
            if combat:
                self._threat_end(ctx, 'combat', t)
                return True
            svcs = getattr(ctx, 'services', None)
            use_sg = isinstance(svcs, Mapping) and svcs.get('subgoal_monitor') is not None
            hold_ms = min(float(th['hold_ms']), SUBGOAL_THREAT_HOLD_MAX_MS) if use_sg else float(th['hold_ms'])
            if not 0 <= (t - hold['t0_ns']) / 1e6 < hold_ms:
                self._threat_end(ctx, 'timeout', t)
                if self._th_watch is not None:                 # 시간이 다 차서 끝났으면 위협 쪽을 보며 경로를 따라 걷는다(R7b)
                    self._watch_start(ctx, t, signals)
                return False
            return True
        icon = self._threat_icon(signals)
        if combat or self._hd is not None or self._dt_phase is not None or self._sc_phase is not None or icon is None:
            return False
        if self._th_cool_ns is not None and 0 <= t - self._th_cool_ns < th['cooldown_ms'] * 1e6:
            return False
        bearing, dist = icon
        if abs(bearing) > th['front_deg'] or dist > th['hold_px']:
            return False
        self._th_hold = {'t0_ns': t}
        self._sw.reset()
        self._fs_reset()
        self._ds_reset()
        self._stall = False
        self._release(ctx)                                     # 전진·달리기를 떼고 선다
        ctx.emit('bt', 'route_threat_hold', {'bearing': round(bearing, 1), 'dist': round(dist, 1)})
        return True

    def _threat_step(self, ctx, signals) -> bool:
        """멈춰 선 채 아이콘 쪽으로 마우스만 돌린다(경로 조향과 같은 TURN_GAIN·MAX_TURN_DEG. |방위| <= face_deadzone_deg면 돌지 않는다).
        아이콘이 없으면 마지막으로 향한 채 기다린다. 보내기가 거절되면 False."""
        icon = self._threat_icon(signals)
        if self._th_hold is None or icon is None or abs(icon[0]) <= self._th['face_deadzone_deg']:
            return True
        turn = max(-MAX_TURN_DEG, min(MAX_TURN_DEG, icon[0] * TURN_GAIN))
        dx = max(-MAX_MOVE, min(MAX_MOVE, look_units(ctx.services['card'], turn)))
        return ctx.actuator.send(Intent('move', dx=dx, tag='threat'))

    def _threat_end(self, ctx, reason: str, t_ns: int) -> None:
        """위협 아이콘 멈춤이 있으면 끝낸다(키는 건드리지 않는다). 쿨다운을 시작하고, 멈춰 있는 동안 센 막힘 기억과
        돌린 시점 때문에 어긋난 RouteSteer 기억(heading 끝과 같게 _hist·hold_behind_until_ns는 그대로)을 놓는다."""
        hold = self._th_hold
        if hold is None:
            return
        self._th_hold = None
        self._th_cool_ns = t_ns
        self._sw.reset()
        self._fs_reset()
        steer = self._steer
        steer._track = steer._prev = None
        steer._set = ()
        steer._cand = []
        steer._end_episode()
        ctx.emit('bt', 'route_threat_hold_end', {'reason': reason, 'ms': round((t_ns - hold['t0_ns']) / 1e6)})

    @staticmethod
    def _alert_icon(signals) -> Optional[tuple[float, float]]:
        """신호 threat_alert_bearing_deg·threat_alert_dist를 (방위, 거리)로. _threat_icon과 같은 검증(둘 다 bool이 아닌 유한한 수), 아니면 None."""
        bearing, dist = signals.get('threat_alert_bearing_deg'), signals.get('threat_alert_dist')
        for v in (bearing, dist):
            if isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v):
                return None
        return float(bearing), float(dist)

    def _watch_target(self, signals) -> Optional[tuple[float, float, bool]]:
        """베이지 아이콘과 빨간 경보 중 가까운 것의 (방위, 거리, 경보인가). 거리가 같으면 아이콘. 둘 다 없으면 None."""
        icon, red = self._threat_icon(signals), self._alert_icon(signals)
        if red is not None and (icon is None or red[1] < icon[1]):
            return red[0], red[1], True
        return None if icon is None else (icon[0], icon[1], False)

    def _watch_start(self, ctx, t_ns: int, signals) -> None:
        """지켜보기를 시작한다(달리기는 뗀다). 지금 대상을 사건 bt/route_watch_start에 싣는다."""
        self._wt = {'t0_ns': t_ns, 'turns': 0, 'missing_ns': None, 'stalls': 0, 'side_t0_ns': None, 'side_until_ns': None,
                    'side_tag': None, 'last_side': None}
        if self._sprint is not None:
            ctx.actuator.send(Intent('release', key=self._sprint, tag='sprint'))
        target = self._watch_target(signals)
        ctx.emit('bt', 'route_watch_start', {
            'bearing': None if target is None else round(target[0], 1),
            'dist': None if target is None else round(target[1], 1), 'alert': target is not None and target[2]})

    def _watch_tick(self, ctx, obs, signals, route_bearing: float) -> Optional[Status]:
        """지켜보는 중인 새 관측 한 장. 끝나지 않은 틱은 Status를 돌려주고, 끝난 틱(combat 말고)은 None이라 평소 흐름이 이 관측을 이어 받는다.
        combat이면 끝내고 키를 떼며 이 틱은 아무것도 더 보내지 않는다. 막힘은 썸네일 StallWatch만 본다(깊이는 쓰지 않는다)."""
        wt, wc, t = self._wt, self._th_watch, obs.t_ns
        if signals.get('combat') is True:
            self._watch_end(ctx, 'combat', t)
            return RUNNING
        target = self._watch_target(signals)
        was_side = wt['side_tag'] is not None
        side = self._watch_side(wt, t)                               # 옆걸음 중이면 그 키(아니면 None)
        side_over = was_side and side is None                        # 이 관측에서 옆걸음이 끝났다(만료·시각 역행)
        over = not 0 <= (t - wt['t0_ns']) / 1e6 <= wc['max_ms']     # 관측 시각이 거꾸로 가면 끝낸다(R7 멈춤의 hold_ms와 같다)
        if target is None:
            if wt['missing_ns'] is None or wt['missing_ns'] > t:       # 거꾸로 간 시각이면 지금부터 다시 센다
                wt['missing_ns'] = t
            if (t - wt['missing_ns']) / 1e6 > WATCH_GONE_MS:
                self._watch_end(ctx, 'gone', t)
                return None
            if over:
                self._watch_end(ctx, 'max', t)
                return None
            if side is not None:                                 # 대상을 놓친 동안은 누른 키(옆걸음이면 옆키)를 그대로 두고 돌지 않는다
                keys = (side,)
            elif side_over:                                      # 옆걸음이 끝난 관측은 옆키를 버리고 경로 키(돌지 않았으니 보정 없음)로
                keys = self._watch_wanted(_wrap(route_bearing))
            else:
                keys = tuple(self._wt_keys)
            ok = self._watch_hold(ctx, keys)
        else:
            wt['missing_ns'] = None
            bearing, dist, _ = target
            if dist > wc['exit_px']:
                self._watch_end(ctx, 'far', t)
                return None
            if over:
                self._watch_end(ctx, 'max', t)
                return None
            turn = 0.0
            ok = True
            if abs(bearing) > wc['face_deg']:
                turn = max(-WATCH_MAX_TURN_DEG, min(WATCH_MAX_TURN_DEG, bearing * WATCH_TURN_GAIN))
                dx = max(-MAX_MOVE, min(MAX_MOVE, look_units(ctx.services['card'], turn)))
                ok = ctx.actuator.send(Intent('move', dx=dx, tag='watch'))
                wt['turns'] += 1
            if ok:
                ok = self._watch_hold(ctx, self._watch_wanted(_wrap(route_bearing - turn)) if side is None else (side,))
        if not ok:
            return self._watch_fail(ctx, t)
        if self._sw_on:
            hit = self._sw.update(t, signals.get('route_thumb'), bool(self._wt_keys))
            if hit is not None:
                ctx.emit('bt', 'route_stall', {'ms': hit['ms'], 'diff': hit['diff'], 'src': 'thumb'})
                wt['stalls'] += 1
                if wt['stalls'] >= WATCH_STALL_MAX:
                    self._watch_end(ctx, 'stall', t)
                    self._stall = True
                    return None
                return self._watch_sidestep(ctx, wt, t)
        return RUNNING

    def _watch_fail(self, ctx, t_ns: int) -> Status:
        """입력이 거절됐다: halted로 끝내고 키를 모두 뗀다."""
        self._watch_end(ctx, 'halted', t_ns)
        self._release(ctx)
        return FAILURE

    @staticmethod
    def _watch_side(wt: dict, t_ns: int) -> Optional[str]:
        """진행 중인 옆걸음의 키 이름('left'·'right'). 없거나 끝났거나(t >= side_until_ns) 시각이 거꾸로 갔으면(t < side_t0_ns) 기억을 놓고 None."""
        tag = wt['side_tag']
        if tag is None:
            return None
        if wt['side_t0_ns'] <= t_ns < wt['side_until_ns']:
            return tag
        wt['side_tag'] = wt['side_t0_ns'] = wt['side_until_ns'] = None
        return None

    def _watch_sidestep(self, ctx, wt: dict, t_ns: int) -> Status:
        """막힌 지켜보기를 끝내지 않고 WATCH_SIDESTEP_MS 동안 옆키 하나만 hold한다(R7c). 쪽: 깊이 side_open(src depth) > 눌려 있던 옆키의 반대(flip)
        > 직전 옆걸음의 반대(flip) > 오른쪽(default). 키는 이 틱에 바로 바꾼다(거절되면 halted)."""
        side, src = self._depth_side(ctx), 'depth'
        if side is None:
            if 'right' in self._wt_keys:
                side, src = -1, 'flip'
            elif 'left' in self._wt_keys:
                side, src = 1, 'flip'
            elif wt['last_side'] is not None:
                side, src = -wt['last_side'], 'flip'
            else:
                side, src = 1, 'default'
        ctx.emit('bt', 'route_watch_sidestep', {'n': wt['stalls'], 'side': side, 'src': src})
        wt['side_tag'] = tag = 'right' if side > 0 else 'left'
        wt['side_t0_ns'] = t_ns
        wt['side_until_ns'] = t_ns + WATCH_SIDESTEP_MS * 1e6
        wt['last_side'] = side
        self._sw.reset()
        if not self._watch_hold(ctx, (tag,)):
            return self._watch_fail(ctx, t_ns)
        return RUNNING

    @staticmethod
    def _watch_wanted(r: float) -> tuple[str, ...]:
        """경로 방위 r(도. 오른쪽 +, 이번에 돌린 각을 뺀 것)로 누를 방향 키 이름들. 네 검사는 서로 독립이라 앞·뒤와 좌·우가 합쳐질 수 있다."""
        out = []
        if abs(r) < 67.5:
            out.append('forward')
        if abs(r) > 112.5:
            out.append('back')
        if 22.5 < r < 157.5:
            out.append('right')
        if -157.5 < r < -22.5:
            out.append('left')
        return tuple(out)

    def _watch_hold(self, ctx, tags: tuple[str, ...]) -> bool:
        """tags의 키만 hold하고(HOLD_LEASE_MS), 눌러 뒀지만 tags에 없는 키는 release한다. 카드에 키가 없는 조작은 건너뛴다. hold가 거절되면 False."""
        for tag in [name for name in self._wt_keys if name not in tags]:
            ctx.actuator.send(Intent('release', key=self._wt_keys.pop(tag), tag=tag))
        for tag in tags:
            key = self._wk.get(tag)
            if key is None:
                continue
            self._wt_keys[tag] = key
            self._pressed = True
            if not ctx.actuator.send(Intent('hold', key=key, ms=HOLD_LEASE_MS, tag=tag)):
                return False
        return True

    def _watch_end(self, ctx, reason: str, t_ns: int) -> None:
        """지켜보기가 있으면 끝낸다: 지켜보며 누른 키를 모두 떼고, R7 쿨다운을 지금부터 다시 세고, 센 막힘 기억과 RouteSteer 기억을 놓는다(_threat_end와 같다)."""
        wt = self._wt
        if wt is None:
            return
        self._wt = None
        self._watch_release(ctx)
        self._th_cool_ns = t_ns
        self._sw.reset()
        self._fs_reset()
        steer = self._steer
        steer._track = steer._prev = None
        steer._set = ()
        steer._cand = []
        steer._end_episode()
        ctx.emit('bt', 'route_watch_end', {'reason': reason, 'ms': round((t_ns - wt['t0_ns']) / 1e6), 'turns': wt['turns'],
                                           'stalls': wt['stalls']})

    def _watch_release(self, ctx) -> None:
        """지켜보며 누른 키를 모두 뗀다."""
        if not self._wt_keys:
            return
        for tag, key in self._wt_keys.items():
            ctx.actuator.send(Intent('release', key=key, tag=tag))
        self._wt_keys.clear()
        svcs = getattr(ctx, 'services', None)
        chan = svcs.get('channel_controller') if isinstance(svcs, Mapping) else None
        if chan is not None:
            chan.nav_move.release_all(ctx)
            chan.look.reset('nav')
        self._nav_strafe_bias = 0.0
        self._nav_look_used = False
        self._pressed = False
        self._walk = None

    def _detour_tick(self, ctx, new_frame: bool) -> Optional[bool]:
        """돌아가는 걸음이 이번 틱을 맡으면 보내기 성공 여부를, 아니면(막히지 않았고 걸음도 없다) None을 돌려준다."""
        blocked = ctx.snap.get('blocked') is True
        stalled, self._stall = self._stall, False
        if self._sc is not None:
            self._scan_check(ctx)                      # max·far·off로 세션이 끝났으면 걸음도 끝난다
        if self._sc_phase is not None:
            return self._scan_tick(ctx, new_frame)
        if self._dt_phase is None:
            if not (blocked or stalled):
                return None
            return self._detour_or_scan(ctx, new_frame)
        if self._dt_phase == 'walk':
            if not blocked:
                self._dt_clear = True
            elif self._dt_clear:                       # 걷는 중 새로 막혔다(점프는 시점을 안 돌려 막힘 신호가 그대로 남는다)
                self._detour_end(ctx, 'blocked')
                return self._detour_or_scan(ctx, new_frame)
            ok = self._walk_inputs(ctx, True, False, False)
            walked_ms = (ctx.now_ns - self._dt_walk_t0) / 1e6
            if ok and walked_ms >= self._dt.walk_ms and not (     # 막힘이 안 풀린 채면 더 걷지 않는다(점프 걸음 등)
                    not blocked and walked_ms < self._dt.walk_ms + MARKER_WALK_MS and self._marker_lead(ctx)):
                self._detour_end(ctx, 'walked')
            return ok
        if self._dt_phase == 'look':
            return self._detour_look(ctx, new_frame)
        return self._detour_turn(ctx, new_frame)

    def _detour_or_scan(self, ctx, new_frame: bool) -> bool:
        """돌아가는 걸음을 새로 시작할 자리(막힘·갇힘, 걷다 새로 막힘, still_blocked)에서 벽 훑기 조건이 서면 훑기를, 아니면 평소 돌아가기를 시작한다."""
        if self._scan_wanted(ctx):
            return self._scan_begin(ctx, new_frame)
        return self._detour_begin(ctx, new_frame)

    def _scan_yaw(self, ctx) -> Optional[float]:
        """월드 yaw(도, 오른쪽 +) = look 카운터 / 마우스단위/도. 카운터가 없으면 None."""
        total = self._yaw_total(ctx)
        return None if total is None else total / self._upd

    @staticmethod
    def _scan_stable_m(ctx) -> Optional[int]:
        """bb objective_dist의 확정 거리 stable_m. int(bool 아님)이고 stable_t_ns가 관측 시각에서 SCAN_DIST_FRESH_MS 안일 때만, 아니면 None."""
        od, obs = ctx.snap.get('objective_dist'), ctx.snap.get('obs')
        if not isinstance(od, dict) or obs is None:
            return None
        m, t = od.get('stable_m'), od.get('stable_t_ns')
        if not _is_int(m) or not _is_int(t):
            return None
        return m if 0 <= obs.t_ns - t <= SCAN_DIST_FRESH_MS * 1e6 else None

    def _scan_far_t(self, ctx) -> Optional[int]:
        """bb objective_dist의 가장 최근 읽기가 valid True이고 m이 near_m + SCAN_FAR_MARGIN_M보다 멀면 그 t_ns, 아니면 None."""
        od = ctx.snap.get('objective_dist')
        if not isinstance(od, dict) or od.get('valid') is not True:
            return None
        m, t = od.get('m'), od.get('t_ns')
        if not _is_int(m) or not _is_int(t) or m <= self._sc_cfg['near_m'] + SCAN_FAR_MARGIN_M:
            return None
        return t

    def _scan_note_far(self, ctx) -> None:
        """새 gameplay 관측마다(훑기 중이 아니어도) 멀다는 유효한 읽기가 있으면 그 시각을 기억한다. 마커 거리 글자는 '', 'M' 같은 읽기가 사이사이 끼어 최근 읽기만으로는 놓친다."""
        t = self._scan_far_t(ctx)
        if t is not None:
            self._sc_far_ns = t

    def _scan_far_read(self, ctx) -> bool:
        """가장 최근 읽기(valid True인 m)가 신선하게 near_m + SCAN_FAR_MARGIN_M보다 멀거나, 기억한 멀다는 읽기가 신선하다(목표가 멀리 바뀌는 중이라 stable_m은 아직 낡은 값)."""
        obs = ctx.snap.get('obs')
        if obs is None:
            return False
        t = self._scan_far_t(ctx)
        if t is not None and 0 <= obs.t_ns - t <= SCAN_DIST_FRESH_MS * 1e6:
            return True
        far = self._sc_far_ns
        return far is not None and 0 <= obs.t_ns - far <= SCAN_DIST_FRESH_MS * 1e6

    def _scan_wanted(self, ctx) -> bool:
        """돌아가기를 시작할 자리에서 벽 훑기를 할까. 세션이 있으면 scan 설정과 카운터만 보고, 없으면 시작 조건 전부를 본다."""
        cfg = self._sc_cfg
        if cfg is None or self._yaw_total(ctx) is None:
            return False
        if self._sc is not None:
            return True
        if self._hd is not None:                     # heading 중에는 새 세션을 열지 않는다(목표 카운터와 겨누기가 서로 당긴다)
            return False
        t = ctx.snap['obs'].t_ns
        if self._sc_cool_ns is not None and 0 <= t - self._sc_cool_ns < SCAN_COOLDOWN_MS * 1e6:
            return False
        dist = self._scan_stable_m(ctx)
        if dist is None or dist > cfg['near_m'] or self._scan_far_read(ctx):
            return False
        marker = self._marker(ctx)
        if marker is None or abs(marker) > cfg['marker_deg']:
            return False
        return depth_cues(ctx.snap, ctx.now_ns)['front_blocked'] is not None     # 전투 중에도 깊이를 쓴다

    def _scan_check(self, ctx) -> None:
        """세션이 max·far·off로 끝났는지 본다(걸음이 있으면 함께 끝난다). exhausted는 다음 후보를 고를 때 난다."""
        sc, cfg = self._sc, self._sc_cfg
        age = ctx.snap['obs'].t_ns - sc['t0_ns']
        if cfg is not None and not 0 <= age <= cfg['max_ms'] * 1e6:     # 시계가 거꾸로 가도 끝낸다
            self._scan_end(ctx, 'max')
        elif cfg is None or self._yaw_total(ctx) is None:
            self._scan_end(ctx, 'off')
        else:
            dist = self._scan_stable_m(ctx)
            if (dist is not None and dist > cfg['near_m'] + SCAN_FAR_MARGIN_M) or self._scan_far_read(ctx):
                self._scan_end(ctx, 'far')

    def _scan_end(self, ctx, reason: str) -> None:
        """세션이 있으면 끝낸다(키는 건드리지 않는다). max·exhausted면 새 세션 쿨다운을 시작한다."""
        sc = self._sc
        if sc is None:
            return
        t = ctx.snap['obs'].t_ns
        self._sc = None
        self._sc_phase = None
        self._sc_look_t0 = None
        if reason in ('max', 'exhausted'):
            self._sc_cool_ns = t
        ctx.emit('bt', 'route_scan_end', {'reason': reason, 'ms': round((t - sc['t0_ns']) / 1e6), 'steps': sc['steps'],
                                          'tries': sc['tries']})
        self._write_bb(ctx, 'route_scan_active', False)
        self._write_bb(ctx, 'route_scan_until_ns', None)

    def _scan_pause(self) -> None:
        """halt·_stop·입력 거절: 세션과 목표 월드 yaw는 두고 걸음만 멈춘다. 걷던 중·보던 중이면 다시 겨누는 데서 이어가고, face는 마커 확인을 다시 한다.
        settle은 그대로 두되 기다린 시간은 다시 센다."""
        if self._sc_phase in ('walk', 'look'):
            self._sc_phase = 'turn'
            self._sc_look_t0 = None
        elif self._sc_phase in ('face', 'settle'):
            self._sc_look_t0 = None

    def _scan_side(self, ctx) -> int:
        """후보를 먼저 보는 쪽: 깊이 트인 쪽, 없으면 마지막으로 걸은 쪽, 없으면 마커 쪽(마커가 안 보이면 기억한 마커 월드 yaw 쪽)."""
        side = self._depth_side(ctx)
        if side is not None:
            return side
        sc = self._sc
        if sc['last_side'] is not None:
            return sc['last_side']
        marker = self._marker(ctx)
        if marker is None:
            marker = _wrap(sc['marker_yaw'] - self._scan_yaw(ctx))
        return -1 if marker < 0 else 1

    @staticmethod
    def _look_settled(ctx) -> bool:
        """이번 관측 화면이 마지막 look(actuator.last_look_ns)을 반영했다(LOOK_SETTLE_MS가 지났거나 look 기록이 없다)."""
        last = getattr(ctx.actuator, 'last_look_ns', None)
        return not (_is_int(last) and last + LOOK_SETTLE_MS * 1e6 > ctx.snap['obs'].t_ns)

    def _scan_track_marker(self, ctx) -> bool:
        """새 관측에서 마커가 보이면 마커 월드 yaw를 고치고 True. 남(또는 이 잎)의 look이 LOOK_SETTLE_MS 안이면 그 화면은 아직 안 돌았으니 건너뛴다(False)."""
        marker, yaw = self._marker(ctx), self._scan_yaw(ctx)
        if marker is None or yaw is None or not self._look_settled(ctx):
            return False
        self._sc['marker_yaw'] = yaw + marker
        return True

    def _scan_begin(self, ctx, new_frame: bool) -> bool:
        """세션이 없으면 열고(사건·bb) 다음 후보를 시작한다."""
        if self._sc is None:
            cfg, obs, marker = self._sc_cfg, ctx.snap['obs'], self._marker(ctx)
            self._sc = {'t0_ns': obs.t_ns, 'marker_yaw': self._scan_yaw(ctx) + marker, 'tried': [], 'last_side': None,
                        'steps': 0, 'tries': 0}
            ctx.emit('bt', 'route_scan_start', {'dist': self._scan_stable_m(ctx), 'marker': round(marker, 1),
                                                'side': self._scan_side(ctx)})
            self._write_bb(ctx, 'route_scan_active', True)
            self._write_bb(ctx, 'route_scan_until_ns', obs.t_ns + int(cfg['max_ms'] * 1e6))
            if not self._look_settled(ctx):                         # 시작 화면이 아직 안 돌았다: 마커 yaw가 어긋났을 수 있으니 안정된 화면을 기다린다
                svcs = getattr(ctx, 'services', None)
                chan = svcs.get('channel_controller') if isinstance(svcs, Mapping) else None
                if chan is not None:
                    chan.nav_move.release_all(ctx)
                    chan.look.reset('nav')
                self._nav_strafe_bias = 0.0
                self._nav_look_used = False
                self._sc_phase, self._sc_look_t0 = 'settle', ctx.now_ns
                return True
        return self._scan_next(ctx, new_frame)

    def _scan_settle(self, ctx, new_frame: bool, updated: bool) -> bool:
        """'settle': 아무것도 보내지 않고 키도 누르지 않는다. 안정된 새 화면에서 마커가 보여 마커 월드 yaw를 고쳤거나(updated) LOOK_WAIT_MS가 지나면
        (시작 화면 값 그대로) 첫 후보를 시작한다."""
        if self._sc_look_t0 is None:
            self._sc_look_t0 = ctx.now_ns
        if updated or (ctx.now_ns - self._sc_look_t0) / 1e6 >= LOOK_WAIT_MS:
            return self._scan_next(ctx, new_frame)
        return True

    def _scan_next(self, ctx, new_frame: bool) -> bool:
        """시도하지 않은 다음 후보로 돈다. 없으면 세션을 exhausted로 끝내고 같은 틱에 평소 돌아가기를 시작한다."""
        sc = self._sc
        side = self._scan_side(ctx)
        for off in self._sc_cfg['offsets']:
            for cand in (side * off, -side * off):
                world = sc['marker_yaw'] + cand
                if any(_diff(world, t) <= SCAN_TRIED_DEG for t in sc['tried']):
                    continue
                self._sc_cand, self._sc_target = cand, world
                self._release(ctx)                                  # 앞·달리기를 떼고 제자리에서 돈다
                self._sc_phase, self._sc_look_t0 = 'turn', None
                return self._scan_turn(ctx, new_frame)
        self._scan_end(ctx, 'exhausted')
        return self._detour_begin(ctx, new_frame)

    def _scan_tick(self, ctx, new_frame: bool) -> Optional[bool]:
        """벽 훑기 걸음이 이번 틱을 맡는다. 걸음이 끝나 평소 조향으로 돌아가면 None."""
        updated = self._scan_track_marker(ctx) if new_frame else False
        if self._sc_phase == 'settle':
            return self._scan_settle(ctx, new_frame, updated)
        if self._sc_phase == 'walk':
            return self._scan_walk(ctx, new_frame)
        if self._sc_phase == 'look':
            return self._scan_look(ctx, new_frame)
        if self._sc_phase == 'face':
            return self._scan_face(ctx, new_frame)
        return self._scan_turn(ctx, new_frame)

    def _scan_aim(self, ctx, new_frame: bool) -> Optional[bool]:
        """목표 월드 yaw를 향해 관측 한 장에 한 번만 돈다(한 번에 MAX_TURN_DEG 이하, tag 'scan'). 다 돌았으면 None, 아니면 보내기 성공 여부."""
        if not new_frame:
            return True
        rem = _wrap(self._sc_target - self._scan_yaw(ctx))
        if abs(rem) <= SCAN_AIM_DEG:
            return None
        dx = max(-MAX_MOVE, min(MAX_MOVE, look_units(ctx.services['card'], max(-MAX_TURN_DEG, min(MAX_TURN_DEG, rem)))))
        return ctx.actuator.send(Intent('move', dx=dx, tag='scan'))

    def _scan_turn(self, ctx, new_frame: bool) -> bool:
        ok = self._scan_aim(ctx, new_frame)
        if ok is not None:
            return ok
        self._sc_phase, self._sc_look_t0 = 'look', ctx.now_ns
        return True

    def _scan_probe(self, ctx) -> Optional[str]:
        """돈 끝 + DEPTH_SETTLE_MS보다 뒤 view의 front_blocked로 'blocked'|'open'. 기다리는 중이면 None, LOOK_WAIT_MS가 지나도 없으면 'nodepth'."""
        blocked = depth_cues(ctx.snap, ctx.now_ns)['front_blocked']
        if blocked is not None and ctx.snap['view']['t_ns'] > self._sc_look_t0 + int(DEPTH_SETTLE_MS * 1e6):
            return 'blocked' if blocked else 'open'
        return None if (ctx.now_ns - self._sc_look_t0) / 1e6 < LOOK_WAIT_MS else 'nodepth'

    def _scan_look(self, ctx, new_frame: bool) -> bool:
        result = self._scan_probe(ctx)
        if result is None:
            return True
        sc = self._sc
        if result == 'blocked':
            sc['tried'].append(self._sc_target)
            sc['tries'] += 1
        ctx.emit('bt', 'route_scan_try', {'off': round(self._sc_cand, 1), 'yaw': round(_wrap(self._sc_target), 1), 'result': result})
        if result == 'blocked':
            return self._scan_next(ctx, new_frame)
        self._sc_phase = 'walk'
        self._sc_walk_t0 = ctx.now_ns
        self._sc_clear = ctx.snap.get('blocked') is not True
        self._walk = (True, False)
        return self._walk_inputs(ctx, True, False, False)

    def _scan_walk(self, ctx, new_frame: bool) -> bool:
        """달리지 않고 walk_ms 걷는다. 걷는 중 새로 막히거나(blocked가 한 번 False였다 True) SCAN_BLOCKED_MIN_MS 뒤 깊이가 앞이 막혔다고 하면 일찍 끝내고 이 방향을 막힌 것으로 기억한다."""
        blocked = ctx.snap.get('blocked') is True
        walked_ms = (ctx.now_ns - self._sc_walk_t0) / 1e6
        reason = None
        if not blocked:
            self._sc_clear = True
        if (blocked and self._sc_clear) or (walked_ms >= SCAN_BLOCKED_MIN_MS
                                            and depth_cues(ctx.snap, ctx.now_ns)['front_blocked'] is True):
            reason = 'blocked'
        elif walked_ms >= self._sc_cfg['walk_ms']:
            reason = 'walked'
        if reason is None:
            return self._walk_inputs(ctx, True, False, False)
        sc, cand = self._sc, self._sc_cand
        if reason == 'blocked':
            sc['tried'].append(self._sc_target)
        if walked_ms >= self._sc_cfg['walk_ms'] * 0.5:
            sc['last_side'] = 1 if cand > 0 else -1
        sc['steps'] += 1
        ctx.emit('bt', 'route_scan_walk', {'off': round(cand, 1), 'ms': round(walked_ms), 'reason': reason})
        self._release(ctx)                                          # 마커를 다시 향하는 동안 앞은 뗀다
        self._sc_phase, self._sc_look_t0 = 'face', None
        return self._scan_face(ctx, new_frame)

    def _scan_face(self, ctx, new_frame: bool) -> Optional[bool]:
        """마커 월드 yaw를 다시 향한 뒤 그 방향 앞을 본다. 막혔으면 바로 다음 후보, 아니면 한 걸음이 끝나 None(평소 조향)."""
        if self._sc_look_t0 is None:
            self._sc_target = self._sc['marker_yaw']
            ok = self._scan_aim(ctx, new_frame)
            if ok is not None:
                return ok
            self._sc_look_t0 = ctx.now_ns
            return True
        result = self._scan_probe(ctx)
        if result is None:
            return True
        if result == 'blocked':
            return self._scan_next(ctx, new_frame)
        self._sc_phase, self._sc_look_t0 = None, None
        return None

    def _depth_on(self, ctx) -> bool:
        """깊이 보태기((a)(b)(c))를 쓸 수 있는 상태: 이번 관측의 신호 combat이 True가 아니고 heading 중이 아니다."""
        obs = ctx.snap.get('obs')
        signals = getattr(obs, 'signals', None) or {}
        return self._hd is None and signals.get('combat') is not True

    def _fs_reset(self) -> None:
        self._fs_first = self._fs_last = None

    def _ds_reset(self) -> None:
        self._ds_view_t = None
        self._ds_world_yaw = None
        self._ds_off_deg = 0.0
        self._ds_sign = 0
        self._nav_strafe_bias = 0.0
        self._nav_look_used = False

    def _apply_depth_steer(self, ctx, steer: Steer) -> Steer:
        """In subgoal non-combat forward walking, plan via 2D local costmap (A*+DWA) with smooth look & diagonal slide,
        falling back to single-frame torso-grid steering when no local costmap service is attached."""
        self._nav_look_used = False
        svcs = getattr(ctx, 'services', None)
        if not (isinstance(svcs, Mapping) and svcs.get('subgoal_monitor') is not None):
            return steer
        if not steer.forward or not self._depth_on(ctx):
            self._ds_reset()
            return steer
        base = self._steer._prev
        if base is None:
            self._ds_reset()
            return steer
        cur_yaw = self._scan_yaw(ctx)
        costmap = svcs.get('local_costmap')
        chan = svcs.get('channel_controller')
        if costmap is not None and cur_yaw is not None:
            stable_m = self._scan_stable_m(ctx)
            g_dist = float(stable_m) if stable_m is not None else 5.2
            plan = costmap.plan_steering(base, cur_yaw, goal_dist_m=g_dist)
            if plan is not None:
                self._nav_strafe_bias = float(plan.strafe_bias)
                blended = float(plan.steer_bearing_deg)
                is_clear = plan.source == 'clear'
                dz = self._steer.deadzone_deg if is_clear else min(self._steer.deadzone_deg, DEPTH_STEER_DEADZONE_DEG)
                if chan is not None:
                    turn = chan.look.step_deg(
                        'nav', blended, int(ctx.now_ns), ctx.actuator,
                        max_vel_deg=MAX_TURN_DEG,
                        max_accel_deg=14.0 if is_clear else 16.0,
                        gain=TURN_GAIN if is_clear else 0.58,
                        deadband_deg=dz,
                    )
                    self._nav_look_used = True
                else:
                    g = TURN_GAIN if is_clear else 0.58
                    turn = max(-MAX_TURN_DEG, min(MAX_TURN_DEG, blended * g)) if abs(blended) > dz else 0.0
                self._steer._track = _wrap(base - turn)
                sprint = steer.sprint and plan.speed_scale >= 0.70 and ctx.snap.get('front_blocked') is not True
                return Steer(turn, True, sprint)
        self._nav_strafe_bias = 0.0
        if abs(base) > DEPTH_STEER_MAX_BASE_DEG:
            self._ds_reset()
            return steer
        view = _fresh_view(ctx.snap, ctx.now_ns, CUE_MAX_AGE_MS)
        if view is None:
            self._ds_reset()
            return steer
        vt = view['t_ns']
        if vt != self._ds_view_t:
            self._ds_view_t = vt
            hfov = view.get('hfov_deg')
            if isinstance(hfov, bool) or not isinstance(hfov, Real) or not math.isfinite(hfov):
                card = svcs.get('card')
                cam = card.camera() if card is not None and callable(getattr(card, 'camera', None)) else None
                hfov = cam.get('hfov_deg', 80.0) if isinstance(cam, Mapping) else 80.0
            dyaw = ctx.snap.get('depth_yaw_deg')
            if cur_yaw is not None and isinstance(dyaw, Real) and not isinstance(dyaw, bool) and math.isfinite(dyaw):
                view_yaw: Optional[float] = float(dyaw)
                base_in_view = _wrap(base + cur_yaw - view_yaw)
            else:
                view_yaw = cur_yaw
                base_in_view = base
            profile = torso_open_from_grid(view.get('grid'))
            if profile is None:
                profile = view.get('strips')
            blended_new = blend_depth_steering(base_in_view, profile, hfov, self._ds_sign)
            if blended_new is None:
                self._ds_world_yaw = None
                self._ds_off_deg = 0.0
                self._ds_sign = 0
                return steer
            off = blended_new - base_in_view
            self._ds_off_deg = off
            self._ds_sign = 1 if off > 1.0 else (-1 if off < -1.0 else self._ds_sign)
            self._ds_world_yaw = (view_yaw + blended_new) if view_yaw is not None else None
        if self._ds_world_yaw is not None and cur_yaw is not None:
            raw_off = _wrap(_wrap(self._ds_world_yaw - cur_yaw) - base)
            off_now = max(-DEPTH_STEER_MAX_OFFSET_DEG, min(DEPTH_STEER_MAX_OFFSET_DEG, raw_off))
            blended = base + off_now
        elif abs(self._ds_off_deg) > 1e-6:
            off_now = self._ds_off_deg
            blended = base + off_now
        else:
            return steer
        dz = min(self._steer.deadzone_deg, DEPTH_STEER_DEADZONE_DEG) if abs(off_now) >= DEPTH_STEER_DEADZONE_DEG else self._steer.deadzone_deg
        turn = max(-MAX_TURN_DEG, min(MAX_TURN_DEG, blended * TURN_GAIN)) if abs(blended) > dz else 0.0
        self._steer._track = _wrap(base - turn)
        if self._ds_world_yaw is None:
            delta_turn = turn - steer.turn_deg
            if delta_turn:
                rem = max(-DEPTH_STEER_MAX_OFFSET_DEG, min(DEPTH_STEER_MAX_OFFSET_DEG, self._ds_off_deg - delta_turn))
                self._ds_off_deg = rem if rem * self._ds_off_deg > 0.0 else 0.0
        sprint = steer.sprint and ctx.snap.get('front_blocked') is not True and abs(off_now) < 12.0
        return Steer(turn, True, sprint)

    def _front_stall(self, ctx) -> None:
        """(a) 빠른 막힘. 걷는 중 새 관측마다 신선한 front_blocked view가 FRONT_STALL_MS 이어지는지 본다."""
        walking = self._walk is not None and self._walk[0] and self._dt_phase is None and self._sc_phase is None
        cues = depth_cues(ctx.snap, ctx.now_ns) if walking and self._depth_on(ctx) else None
        if cues is None or cues['front_blocked'] is not True:
            self._fs_reset()
            return
        view_t = ctx.snap['view']['t_ns']
        if view_t == self._fs_last:                            # 같은 view는 한 번만 센다
            return
        if self._fs_first is None or view_t < self._fs_last:
            self._fs_first = view_t
        self._fs_last = view_t
        ms = (view_t - self._fs_first) / 1e6
        if ms >= FRONT_STALL_MS:
            now = ctx.snap['obs'].t_ns
            self._fs_fires = [t for t in self._fs_fires if 0 <= now - t <= FAST_WINDOW_MS * 1e6]
            if len(self._fs_fires) >= FAST_MAX:                # 최근에 이미 FAST_MAX번 났다: 이번에는 내지 않는다(창이 지나면 다시 난다)
                return
            self._fs_fires.append(now)
            ctx.emit('bt', 'route_stall', {'ms': round(ms), 'diff': None, 'src': 'depth'})
            self._stall = True
            self._fs_reset()

    def _detour_look(self, ctx, new_frame: bool) -> bool:
        """(b) 돈 뒤 앞 확인: 돈 끝 + DEPTH_SETTLE_MS보다 뒤 view를 LOOK_WAIT_MS까지 기다린다. 막혔으면 다음 걸음, 아니면(시간이 다 됐어도) 걷는다."""
        if self._depth_on(ctx):
            cues = depth_cues(ctx.snap, ctx.now_ns)
            if cues['front_blocked'] is not None and ctx.snap['view']['t_ns'] > self._dt_look_t0 + int(DEPTH_SETTLE_MS * 1e6):
                if cues['front_blocked']:
                    self._still_n += 1
                    self._detour_end(ctx, 'still_blocked')
                    return self._detour_or_scan(ctx, new_frame)
            elif (ctx.now_ns - self._dt_look_t0) / 1e6 < LOOK_WAIT_MS:
                return True
        self._detour_walk(ctx)
        return self._walk_inputs(ctx, True, False, False)

    def _look_start(self, ctx) -> bool:
        """다 돈 틱에 깊이를 쓸 수 있으면 'look' 단계로 간다(키는 뗀 채)."""
        if (self._still_n >= STILL_BLOCKED_MAX or not self._depth_on(ctx)
                or depth_cues(ctx.snap, ctx.now_ns)['front_blocked'] is None):
            return False
        self._dt_phase = 'look'
        self._dt_look_t0 = ctx.now_ns
        return True

    def _detour_track(self, ctx) -> Optional[float]:
        """돌아가기 첫 방향이 따를 경로 쪽 남은 각도. heading 중이면 목표까지 남은 각 err(0이면 _track).
        _track이 없거나 |_track|이 deadzone 이하(경로가 거의 정면이라 부호가 뜻이 없다)면 화면 목표 마커 쪽 marker_bearing."""
        if self._hd is not None:
            total = self._yaw_total(ctx)
            if total is not None:
                err = _wrap((self._hd['target'] - total) / self._upd)
                if err:
                    return err
        track = self._steer._track
        if track is None or abs(track) <= self._steer.deadzone_deg:
            bearing = self._marker(ctx)
            if bearing:
                return bearing
        return track

    @staticmethod
    def _depth_side(ctx) -> Optional[int]:
        """깊이 신호(신선할 때만)로 고른 트인 쪽. 오른쪽 - 왼쪽 >= SIDE_MARGIN이면 +1, 반대면 -1, 그 밖(신호 없음·낡음·차이 작음)은 None."""
        cues = depth_cues(ctx.snap, ctx.now_ns)
        left, right = cues['side_open_left'], cues['side_open_right']
        if left is None or right is None:
            return None
        diff = round(right - left, 3)                           # 0.7 - 0.5 같은 부동소수점 오차가 경계를 넘지 않게
        if diff >= SIDE_MARGIN:
            return 1
        if -diff >= SIDE_MARGIN:
            return -1
        return None

    @staticmethod
    def _marker(ctx) -> Optional[float]:
        """화면 목표 마커 각도(오른쪽 +). marker_seen이 참이고 marker_bearing이 유한한 수(bool 아님)일 때만, 아니면 None."""
        obs = ctx.snap.get('obs')
        signals = getattr(obs, 'signals', None) or {}
        bearing = signals.get('marker_bearing')
        if (signals.get('marker_seen') is True and isinstance(bearing, Real) and not isinstance(bearing, bool)
                and math.isfinite(bearing)):
            return float(bearing)
        return None

    def _marker_lead(self, ctx) -> bool:
        """walk_ms를 다 걸은 돌아가는 걸음을 마커 쪽으로 더 걸을까(MARKER_WALK_MS 참고). heading 중이거나 전투 중이면 아니다.
        더 걷기 시작하는 틱에 사건 bt/route_detour_marker(marker, route)를 한 번 낸다."""
        obs = ctx.snap.get('obs')
        signals = getattr(obs, 'signals', None) or {}
        steer = self._steer
        marker, route = self._marker(ctx), steer._prev
        fresh = (route is not None and steer._track_ns is not None and obs is not None
                 and 0 <= (obs.t_ns - steer._track_ns) / 1e6 <= RESYNC_MS)
        lead = (self._hd is None and signals.get('combat') is not True
                and depth_cues(ctx.snap, ctx.now_ns)['front_blocked'] is not True and marker is not None and fresh
                and abs(marker) <= MARKER_AHEAD_DEG and _diff(route, marker) >= MARKER_SPLIT_DEG
                and abs(route) <= MARKER_ROUTE_MAX_DEG)
        if lead and not self._dt_marker:
            self._dt_marker = True
            ctx.emit('bt', 'route_detour_marker', {'marker': round(marker, 1), 'route': round(route, 1)})
        return lead

    def _detour_begin(self, ctx, new_frame: bool) -> bool:
        self._sw.reset()
        self._fs_reset()
        self._ds_reset()
        side, turn = self._dt.begin(ctx.now_ns, self._detour_track(ctx), self._jump is not None, self._depth_side(ctx))
        if self._dt.bouts != self._still_bout:
            self._still_bout, self._still_n = self._dt.bouts, 0
        self._dt_t0 = ctx.now_ns
        bout = self._dt.bouts
        svcs = getattr(ctx, 'services', None)
        if svcs is not None and callable(getattr(svcs, 'get', None)) and svcs.get('subgoal_monitor') is not None:
            self._write_bb(ctx, 'route_detour_state', {'bout': int(bout), 'step': int(self._dt.k), 't_ns': int(ctx.now_ns)})
        if not turn:                                  # 점프 걸음(새 묶음의 첫 걸음, R18의 다시·방향 바꿈): 앞을 누른 채 점프하고 걷는다
            why = {'why': self._dt.jump_why} if self._dt.jump_why else {}
            ctx.emit('bt', 'route_detour', {'kind': 'jump', 'bout': bout, 'step': 0, **why})
            self._detour_walk(ctx)
            if not ctx.actuator.send(Intent('tap', key=self._jump, ms=self._jump_ms, tag='jump')):
                self._dt.end(ctx.now_ns, 'refused')      # 거절된 점프는 쓴 것으로 센다(뒤따르는 aborted를 끊긴 점프로 보지 않게)
                return False
            return self._walk_inputs(ctx, True, False, True)   # 달리기는 뗀다(전투 중 달리던 경우)
        self._release(ctx)                            # 앞·달리기를 떼고 제자리에서 돈다
        self._dt_phase = 'turn'
        self._dt_remain = side * turn
        ctx.emit('bt', 'route_detour', {'kind': 'turn', 'side': side, 'turn_deg': turn, 'step': self._dt.k, 'bout': bout,
                                        'flip': self._dt.last_flip, 'side_src': self._dt.side_src})
        return self._detour_turn(ctx, new_frame)

    def _detour_turn(self, ctx, new_frame: bool) -> bool:
        """관측 한 장에 한 번만 돈다(한 번에 MAX_TURN_DEG 이하). 다 돌았으면 걷기로 넘어간다."""
        if not new_frame:
            return True
        chunk = max(-MAX_TURN_DEG, min(MAX_TURN_DEG, self._dt_remain))
        dx = max(-MAX_MOVE, min(MAX_MOVE, look_units(ctx.services['card'], chunk)))
        if not ctx.actuator.send(Intent('move', dx=dx, tag='detour')):
            return False
        self._dt_remain -= chunk
        if abs(self._dt_remain) < 1e-9:
            if self._look_start(ctx):
                return True
            self._detour_walk(ctx)
            return self._walk_inputs(ctx, True, False, False)
        return True

    def _detour_walk(self, ctx) -> None:
        self._dt_phase = 'walk'
        self._dt_walk_t0 = ctx.now_ns
        self._dt_clear = ctx.snap.get('blocked') is not True   # 막힘이 풀린 뒤에 다시 서야 걸음을 일찍 끝낸다
        self._dt_marker = False
        self._walk = (True, False)

    def _detour_end(self, ctx, reason: str) -> None:
        """돌아가는 걸음이 있으면 끝내고 기억에 알린다(키는 건드리지 않는다)."""
        if self._dt_phase is None:
            return
        self._dt_phase = None
        self._dt.end(ctx.now_ns, reason)
        ctx.emit('bt', 'route_detour_end', {'reason': reason, 'ms': round((ctx.now_ns - self._dt_t0) / 1e6)})

    def _send(self, ctx, steer: Steer, stats) -> bool:
        card = ctx.services['card']
        nav_used = self._nav_look_used
        self._nav_look_used = False
        if steer.turn_deg:
            dx = max(-MAX_MOVE, min(MAX_MOVE, look_units(card, steer.turn_deg)))
            if not ctx.actuator.send(Intent('move', dx=dx, tag='route')):
                return False
            svcs = getattr(ctx, 'services', None)
            chan = svcs.get('channel_controller') if isinstance(svcs, Mapping) else None
            if chan is not None:
                if nav_used:
                    chan.look.note_sent(ctx.actuator)
                else:
                    chan.look.reset('nav')
            _bump(stats, 'moves')
        return self._walk_inputs(ctx, steer.forward, steer.sprint, True)

    def _renew(self, ctx) -> bool:
        """새 조향이 없는 틱: 기억한 걷기 상태의 hold만 다시 보낸다. 기억이 없으면 아무것도 보내지 않는다."""
        if self._walk is None:
            return True
        if self._hd is None and self._steer.end_holding and self._walk[1]:    # 끝 전환을 기다리는 동안은 달리지 않고 걷는다(heading 중에는 아니다)
            self._walk = (self._walk[0], False)
            return self._walk_inputs(ctx, *self._walk, True)
        return self._walk_inputs(ctx, *self._walk, False)

    def _walk_inputs(self, ctx, forward: bool, sprint: bool, releases: bool) -> bool:
        """전진·달리기를 on이면 hold, 아니면(releases일 때만) release한다. hold가 거절되면 False."""
        for key, on, tag in ((self._forward, forward, 'forward'), (self._sprint, sprint, 'sprint')):
            if key is None:
                continue
            if on:
                self._pressed = True
                if not ctx.actuator.send(Intent('hold', key=key, ms=HOLD_LEASE_MS, tag=tag)):
                    return False
            elif releases:
                ctx.actuator.send(Intent('release', key=key, tag=tag))
        svcs = getattr(ctx, 'services', None)
        chan = svcs.get('channel_controller') if isinstance(svcs, Mapping) else None
        if chan is not None:
            if forward and self._dt_phase is None and self._sc_phase is None and self._wt is None and self._depth_on(ctx):
                chan.nav_move.apply_side(ctx, self._nav_strafe_bias, lease_ms=HOLD_LEASE_MS)
            else:
                chan.nav_move.release_all(ctx)
        return True

    def _fail(self, ctx) -> Status:
        self._stop(ctx)
        return FAILURE

    def _stop(self, ctx) -> None:
        """누르고 있던 키가 있으면 떼고 걷기 상태 기억을 지운다. 돌아가는 걸음이 있으면 끝낸다."""
        self._sw.reset()
        self._fs_reset()
        self._ds_reset()
        self._detour_end(ctx, 'aborted')
        self._scan_pause()
        self._threat_end(ctx, 'halted', ctx.now_ns)
        self._watch_end(ctx, 'halted', ctx.now_ns)
        if self._pressed:
            self._release(ctx)
        self._walk = None

    def _release(self, ctx) -> None:
        for key, tag in ((self._forward, 'forward'), (self._sprint, 'sprint')):
            if key is not None:
                ctx.actuator.send(Intent('release', key=key, tag=tag))
        for tag, key in self._wt_keys.items():             # 지켜보기가 누른 뒤·좌·우(앞은 위에서 뗐다)
            if tag != 'forward':
                ctx.actuator.send(Intent('release', key=key, tag=tag))
        self._wt_keys.clear()
        svcs = getattr(ctx, 'services', None)
        chan = svcs.get('channel_controller') if isinstance(svcs, Mapping) else None
        if chan is not None:
            chan.nav_move.release_all(ctx)
            chan.look.reset('nav')
        self._nav_strafe_bias = 0.0
        self._nav_look_used = False
        self._pressed = False
        self._walk = None


def register_route_leaves(registry: Registry) -> None:
    registry.register_action('follow_minimap_route', FollowMinimapRoute)
