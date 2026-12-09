"""깊이 지각. 5 Hz쯤으로 단안 깊이 모델을 돌려 "화면의 어느 쪽이 멀리 트였는가"를 블랙보드 `view`에 쓴다.

BT 틱은 이 스레드를 기다리지 않는다. 소비자는 다음 틱에 블랙보드에서 읽는다.
bb['view'] = {'t_ns': 프레임 시각, 'frame_id': int, 'strips': [float × N], 'grid': [[float × C] × R], 'hfov_deg': float}
(통째로 바꿔 쓴다). strips[k]는 왼쪽부터 k번째 세로 띠에서 가장 먼 곳의 점수(0..1, 클수록 멀다)다.
grid[r][c]는 위에서 r번째·왼쪽에서 c번째 칸의 상대 역깊이다(grid_from_disparity. 약 1이면 발밑 앞 바닥만큼 가깝고, 클수록 가깝고, 0에 가까우면 멀다).
view와 함께 한 번에 쓰는 키: front_blocked(bool, 앞이 막혔다), side_open_left·side_open_right(0..1, 클수록 그쪽이 트였다). cues_from_grid가 만들고 depth_cues가 나이를 보며 읽는다.
같은 때 쓰는 엄폐·후퇴 키: cover_bearing_deg·cover_dist_rel(가장 가까운 낮은 엄폐 덩어리(cover_blobs)의 방향·상대 거리), retreat_open_deg(뒤쪽 반원에서 가장 트인 방향), retreat_open(그 칸의 트임 0..1), depth_yaw_deg(프레임 때의 몸 yaw). DepthRing이 마우스 yaw 칸에 5초 기억해 만들고 cover_cues가 나이를 보며 읽는다.
at_cover(bool|None)는 화면 가운데에 가까운 낮은 엄폐 덩어리가 있고 위협(threat_bearing)이 앞쪽인가다(at_cover_from). DepthPerception이 같은 때 쓰고 cover_cues가 함께 읽는다.
motion_stalled·stalled_ms·came_from_bearing_deg(이동 정체와 걸어온 쪽)도 MotionTracker(motion 모듈)를 받았으면 같은 때 쓰고 motion_cues가 나이를 보며 읽는다.
threat_dist_m(float|None)·threat_dist_band('near'|'mid'|'far'|None)는 obs의 표적 표시(해골, 없으면 갈매기표) 한 칸 아래 grid 값으로 어림한 표적까지의 거리다. DepthPerception이 같은 때 쓰고 threat_cues가 나이를 보며 읽는다.

torch와 transformers는 DepthModel 안에서만 늦게 가져온다. 이 모듈을 가져오는 것만으로는 올라오지 않는다.
"""
from __future__ import annotations

import math
import statistics
import threading
from collections import deque
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Callable, Optional

import numpy as np

from agent.contracts import Blackboard, Clock, Emit, FrameSource, default_clock, null_emit

if TYPE_CHECKING:
    from agent.perception.motion import MotionTracker

MODEL_NAME = 'depth-anything/Depth-Anything-V2-Small-hf'
SHORT_SIDE = 308
GRID = (16, 9)
"""view grid의 (열, 행). 카드 perception.depth.grid로 바꾼다."""
GRID_MAX = 10.0
"""grid 칸 값의 상한(ref가 0에 가까운 화면에서 값이 터지지 않게)."""

FRONT_BLOCK = 0.6
"""가운데 행의 가운데 열 grid 최댓값이 이 이상이면 앞이 막혔다(front_blocked)."""
FRONT_OPEN = 0.5
"""depth_cues의 'front'(가운데 행·가운데 열 grid 최댓값)가 이보다 작으면 앞이 트였다고 본다(route 잎이 썸네일 막힘 오탐을 거른다)."""
CUE_MAX_AGE_MS = 1000
"""view의 t_ns가 now에서 이보다 낡았으면 depth_cues는 None을 준다."""
CUE_FUTURE_TOL_MS = 50
"""view의 t_ns가 now보다 이만큼까지 미래인 것은 신선하게 본다(스냅샷이 틱의 now 뒤에 찍혀 view가 조금 앞설 수 있다). 더 미래면 None이다."""
COVER_BASE_MIN = 0.6
"""cover_blobs: base 행(rows // 2 + 1)의 grid 값이 이 이상인 열만 엄폐 후보다. 아래 COVER_* 값과 COVER_NEAR의 근거: 54-58차 저장 프레임 4046장 눈 확인(R10, 12-05)."""
COVER_BASE_MAX = 1.8
"""cover_blobs: base 행 값이 이보다 크면 손·무기라 후보가 아니다. below 행 값이 이보다 크면 무기가 가린 것으로 보고 평평함 검사를 넘긴다."""
COVER_TOP_DROP = 0.6
"""cover_blobs: top 행(rows // 2 - 2) 값이 base 값의 이 배 이하(위가 훨씬 멀다 = 몸 높이쯤에서 끝난다)여야 한다."""
COVER_FLAT = 1.25
"""cover_blobs: below 행(rows // 2 + 2) 값이 base 값의 이 배보다 크면(아래가 급히 가까워진다 = 바닥·기운 몸) 뺀다."""
COVER_MIN_COLS_16 = 4
"""cover_blobs: 이어진 후보 열의 최소 폭(16열 기준, 다른 열 수는 비례). 3열 이하 덩어리는 대개 사람이었다."""
COVER_NEAR = 0.75
"""at_cover_from: 덩어리의 d가 이 이상이어야 몸을 가릴 만큼 가깝다고 본다."""
AT_COVER_MAX = 1.15
"""at_cover_from: 덩어리의 d가 이보다 크면 화면 아래 바닥보다 앞에 든 것(바짝 붙은 사람·손)이라 엄폐로 보지 않는다. 바닥에 선 장애물은 바짝 붙어도 d가 1 안팎이었다(54-58차 at_cover 표본: 오탐 사람 1.19~1.51, 정탐 0.95~1.09)."""
AT_COVER_PERSIST_FRAMES = 2
"""DepthPerception: at_cover가 True이려면 앞선 AT_COVER_PERSIST_LOOKBACK 걸음 가운데 이만큼에도 화면 가운데 가까운 덩어리가 있어야 한다(아니면 None). 달려든 사람은 대개 한두 걸음만 덩어리가 됐다(54-58차 at_cover 표본)."""
AT_COVER_PERSIST_LOOKBACK = 3
AT_COVER_PERSIST_MS = 1500
"""앞 걸음은 프레임 시각이 지금보다 이만큼 안쪽인 것만 센다(hz 3에서 세 걸음은 약 1초)."""
AT_COVER_THREAT_DEG = 45.0
"""at_cover_from: 위협 방위의 절댓값이 이 이하면 화면 가운데 덩어리가 위협을 가린다고 본다."""
THREAT_HOLD_MS = 3000
"""DepthPerception이 위협의 world yaw를 마지막으로 본 프레임 시각부터 이만큼 기억한다(yaw가 있을 때만)."""
THREAT_DIST_K = 2.0
"""threat_distance: 거리(m) = THREAT_DIST_K / g. 아래 THREAT_DIST_* 값과 같이 근거: 54-62차 저장 프레임 눈 라벨(R13, 12-06). near는 g 0.4 이상에서 13장 중 12장, mid는 17장 중 14장. 틀린 mid는 표적이 차 뒤였다. far 표본은 1장뿐이라 far는 믿기 어렵다."""
THREAT_DIST_MIN_G = 0.03
"""threat_distance: g가 이보다 작으면 하늘이거나 자료가 없어 거리를 모른다."""
THREAT_DIST_MAX_M = 40.0
"""threat_distance: 거리는 이 값에서 자른다."""
THREAT_DIST_NEAR_M = 5.0
"""threat_distance: 거리가 이 이하면 'near'."""
THREAT_DIST_MID_M = 25.0
"""threat_distance: 거리가 near보다 멀고 이 이하면 'mid', 더 멀면 'far'."""
THREAT_DIST_MAX_SKEW_MS = 500
"""threat_point: obs 시각과 깊이 프레임 시각의 차가 이보다 크면 표적 점을 쓰지 않는다."""
THREAT_DIST_MAX_TURN_DEG = 15.0
"""DepthPerception: obs와 깊이 프레임 사이에 몸 yaw가 이보다 많이 돌았으면 거리를 모른다."""
THREAT_DIST_YAW_HIST_MS = 2000
"""DepthPerception: obs 시각의 yaw를 보간할 (프레임 t_ns, yaw) 기록을 이만큼 둔다."""
THREAT_DIST_HIST_TOL_MS = 150
"""DepthPerception: obs 시각이 yaw 기록의 가장 앞 시각보다 이보다 많이 앞서면 그때 yaw를 몰라 거리를 모른다(이 안이면 가장 앞 값을 쓴다)."""
RING_BIN_DEG = 10.0
"""DepthRing이 world yaw를 나누는 칸의 폭(도)."""
RING_MAX_AGE_MS = 5000
"""DepthRing의 칸이 now보다 이만큼 넘게 낡았으면 cues가 쓰지 않는다(minimap 회전과 견준 yaw 어긋남: 8초 창 p75 20도·p90 38도, 4초 창 p75 10도·p90 19도라 5초로 줄였다).
나이는 읽는 쪽의 now가 아니라 깊이 프레임 시각(칸의 t_ns)부터 잰다. 읽는 쪽 view는 CUE_MAX_AGE_MS(1초)까지 신선하게 보므로 읽는 쪽이 보는 칸은 최대 약 6초(5초 + 1초) 묵은 것일 수 있다."""
RING_MOVE_MAX_MS = 2000
"""DepthRing의 칸을 본 뒤 이동 키를 누른 시간이 합쳐서 이보다 길면 그 칸은 낡은 것으로 본다(몸이 많이 움직여 기억이 안 맞는다)."""
LOOK_SETTLE_MS = 150
"""프레임 시각 앞 이 안에 시점 회전이 있었으면 그 화면은 아직 안 돌았을 수 있어 DepthRing에 넣지 않는다."""

_WINDOW = 200  # 추론 시간은 최근 이만큼만 남긴다
_MOTION_KEYS = ('motion_stalled', 'stalled_ms', 'came_from_bearing_deg')
_THREAT_DIST_KEYS = ('threat_dist_m', 'threat_dist_band')
_THREAT_BANDS = ('near', 'mid', 'far')
_EVENT_CUE_KEYS = ('front_blocked', 'side_open_left', 'side_open_right', 'cover_bearing_deg', 'cover_dist_rel',
                   'retreat_open_deg', 'retreat_open', 'depth_yaw_deg', 'at_cover',
                   *_MOTION_KEYS, *_THREAT_DIST_KEYS)  # view 이벤트에 같이 싣는 깊이·이동 신호(bb에 쓴 값 그대로)
_THREAT_SOURCES = (('enemy_seen', 'enemy_yaw'), ('enemy_chevron', 'enemy_chevron_yaw'), ('enemy_cover', 'enemy_cover_yaw'),
                   (None, 'hit_direction_deg'))  # threat_bearing의 (참이어야 하는 신호, 방위 신호) 우선순위
_THREAT_POINTS = (('enemy_seen', 'enemy_x', 'enemy_y'),
                  ('enemy_chevron', 'enemy_chevron_x', 'enemy_chevron_y'))  # threat_point의 (참이어야 하는 신호, x, y) 우선순위
_EPS = 1e-6
_MULTIPLE = 14  # 모델 입력 변은 14의 배수여야 한다(ViT 패치 크기)


class DepthUnavailable(Exception):
    """깊이 모델을 쓸 수 없다(GPU 없음, 라이브러리 없음, 적재 실패)."""


def strips_from_disparity(disp: np.ndarray, strips: int = 16, top: float = 0.12,
                          bottom: float = 0.90) -> list[float]:
    """상대 역깊이(값이 클수록 가깝다) 2차원 배열에서 띠마다 '가장 먼 곳'의 점수를 낸다.

    점수는 clip(1 - q05/ref, 0, 1)이다. q05는 띠 안(높이 top~bottom 비율)의 낮은 5 % 값이다.
    화면마다 눈금이 달라 ref(아래 가운데 높이 0.85~0.97, 폭 0.35~0.65의 중앙값)로 나눈다.
    NaN은 0으로 보고, ref가 0이어도 죽지 않는다.
    """
    d = _clean(disp)
    h, w = d.shape
    ref = _ref(d)
    t0 = min(int(h * top), h - 1)
    body = d[t0:max(int(h * bottom), t0 + 1)]
    out: list[float] = []
    for k in range(strips):
        lo = min(int(w * k / strips), w - 1)
        col = body[:, lo:max(int(w * (k + 1) / strips), lo + 1)]
        out.append(float(np.clip(1.0 - float(np.quantile(col, 0.05)) / ref, 0.0, 1.0)))
    return out


def grid_from_disparity(disp: np.ndarray, cols: int = GRID[0], rows: int = GRID[1]) -> list[list[float]]:
    """상대 역깊이 2차원 배열을 rows x cols 칸으로 나눠 칸마다 중앙값/ref를 낸다(위 행부터, 왼쪽 칸부터, 소수 셋째 자리).

    ref는 strips_from_disparity와 같은 아래 가운데 중앙값이라 약 1이면 발밑 앞 바닥만큼 가깝고, 클수록 가깝고, 0에 가까우면 멀다.
    값은 0..GRID_MAX로 자른다. NaN은 0으로 보고, ref가 0 이하여도 죽지 않는다(_EPS로 올린다).
    """
    d = _clean(disp)
    h, w = d.shape
    ref = max(_ref(d), _EPS)
    out: list[list[float]] = []
    for r in range(rows):
        r0 = min(int(h * r / rows), h - 1)
        row = d[r0:max(int(h * (r + 1) / rows), r0 + 1)]
        cells = []
        for c in range(cols):
            c0 = min(int(w * c / cols), w - 1)
            cell = row[:, c0:max(int(w * (c + 1) / cols), c0 + 1)]
            cells.append(round(min(GRID_MAX, max(0.0, float(np.median(cell)) / ref)), 3))
        out.append(cells)
    return out


def front_score(grid) -> float:
    """grid의 가운데 행(rows // 2)에서 가운데 열(cols의 6/16~10/16, 16열이면 6~9열) 칸들의 최댓값. 클수록 앞이 가깝다."""
    row = grid[len(grid) // 2]
    cols = len(row)
    lo = cols * 6 // 16
    return float(max(float(v) for v in row[lo:max(cols * 10 // 16, lo + 1)]))


def cues_from_grid(grid) -> dict:
    """grid(위 행부터 [[float × cols] × rows])의 가운데 행에서 앞 막힘과 좌우 트임을 낸다.

    front_blocked: 가운데 열(cols의 6/16~10/16, 16열이면 6~9열)의 최댓값 >= FRONT_BLOCK(bool).
    side_open_left·side_open_right: 바깥 q = max(1, cols // 4)열의 중앙값 m으로 round(clip(1 - m, 0, 1), 3). 1에 가까울수록 트였다.
    """
    row = [float(v) for v in grid[len(grid) // 2]]
    cols = len(row)
    q = max(1, cols // 4)
    return {'front_blocked': front_score(grid) >= FRONT_BLOCK,
            'side_open_left': round(min(1.0, max(0.0, 1.0 - float(np.median(row[:q])))), 3),
            'side_open_right': round(min(1.0, max(0.0, 1.0 - float(np.median(row[-q:])))), 3)}


def depth_cues(snap, now_ns: int, max_age_ms: float = CUE_MAX_AGE_MS) -> dict:
    """snap(bb.snapshot())의 깊이 신호 {'front_blocked', 'side_open_left', 'side_open_right', 'front'}. 믿을 수 없으면 값이 None이다.

    snap['view']가 dict가 아니거나, 그 t_ns가 int(bool 아님)가 아니거나, 나이((now_ns - t_ns)/1e6)가 max_age_ms보다 크거나 -CUE_FUTURE_TOL_MS보다 작으면(너무 미래) 모두 None.
    그 밖에는 snap의 값을 그대로 주되 없거나 타입이 틀린 키(front_blocked는 bool, side_open은 유한한 수, bool 아님)는 None이다.
    'front'는 bb 키가 아니라 신선한 view['grid']에서 front_score(grid)로 그때그때 구한다(grid가 없거나 모양이 틀리거나 유한하지 않으면 None).
    """
    none = {'front_blocked': None, 'side_open_left': None, 'side_open_right': None, 'front': None}
    view = _fresh_view(snap, now_ns, max_age_ms)
    if view is None:
        return none
    blocked = snap.get('front_blocked')
    out: dict = {'front_blocked': blocked if isinstance(blocked, bool) else None}
    try:
        front = front_score(view.get('grid'))
    except (TypeError, ValueError, IndexError, KeyError):
        front = None
    out['front'] = front if front is not None and math.isfinite(front) else None
    for key in ('side_open_left', 'side_open_right'):
        v = snap.get(key)
        out[key] = v if (isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)) else None
    return out


def _fresh_view(snap, now_ns: int, max_age_ms: float) -> Optional[dict]:
    """snap['view']가 dict이고 t_ns가 int(bool 아님)이며 나이가 -CUE_FUTURE_TOL_MS..max_age_ms 안이면 그 view, 아니면 None(depth_cues·cover_cues가 같이 쓴다)."""
    view = snap.get('view')
    if not isinstance(view, dict):
        return None
    t_ns = view.get('t_ns')
    if not isinstance(t_ns, int) or isinstance(t_ns, bool):
        return None
    age_ms = (now_ns - t_ns) / 1e6
    if age_ms < -CUE_FUTURE_TOL_MS or age_ms > max_age_ms:
        return None
    return view


def _wrap180(deg: float) -> float:
    """각도를 (-180, 180]로 접는다."""
    y = (deg + 180.0) % 360.0 - 180.0
    return 180.0 if y == -180.0 else y


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _yaw_ok(got) -> bool:
    """yaw 함수의 반환이 길이 2~4의 tuple·list이고 앞 두 원소(yaw_deg, last_look_ns)가 유한한 수인가."""
    return isinstance(got, (tuple, list)) and len(got) in (2, 3, 4) and _num(got[0]) and _num(got[1])


def column_cues(grid, hfov_deg: float) -> list[tuple[float, float]]:
    """grid의 열마다 (angle_deg, open)을 낸다.

    angle_deg = ((c + 0.5) / cols - 0.5) * hfov_deg라 0이 화면 가운데, 오른쪽이 양수다.
    m = rows // 2일 때 near = max(grid[m][c], grid[m-1][c]), open = clip(1 - near, 0, 1)이다.
    rows가 2보다 작으면 가운데 행 하나로 구한다.
    """
    rows = len(grid)
    m = rows // 2
    mid = [float(v) for v in grid[m]]
    up = [float(v) for v in grid[m - 1]] if rows >= 2 else mid
    cols = len(mid)
    out = []
    for c in range(cols):
        near = max(mid[c], up[c])
        out.append((((c + 0.5) / cols - 0.5) * hfov_deg, min(1.0, max(0.0, 1.0 - near))))
    return out


def cover_blobs(grid) -> list[tuple[int, int, float]]:
    """grid에서 낮은 엄폐 덩어리 (c0, c1, d) 목록을 왼쪽부터 낸다. 열 범위는 c0..c1-1(c1은 배타적), d는 그 열들의 base 행 값 중앙값이다.

    m = rows // 2일 때 base = m + 1, top = m - 2, below = m + 2행을 본다(9행이면 5, 2, 6). 이 행들이 없으면 []다.
    열 c는 d = grid[base][c]가 COVER_BASE_MIN..COVER_BASE_MAX이고, grid[top][c] <= COVER_TOP_DROP * d이며,
    grid[below][c]가 COVER_FLAT * d 이하이거나 COVER_BASE_MAX보다 크면 후보다.
    이어진 후보 열의 폭이 max(1, cols * COVER_MIN_COLS_16 // 16) 이상인 것만 덩어리다.
    """
    rows = len(grid)
    m = rows // 2
    top, base, below = m - 2, m + 1, m + 2
    if top < 0 or below >= rows:
        return []
    cols = len(grid[base])
    min_cols = max(1, cols * COVER_MIN_COLS_16 // 16)
    out: list[tuple[int, int, float]] = []
    run: list[float] = []
    for c in range(cols + 1):                            # c == cols는 오른쪽 끝의 덩어리를 닫는 자리다
        if c < cols:
            above, d, under = float(grid[top][c]), float(grid[base][c]), float(grid[below][c])
            if (COVER_BASE_MIN <= d <= COVER_BASE_MAX and above <= COVER_TOP_DROP * d
                    and (under <= COVER_FLAT * d or under > COVER_BASE_MAX)):
                run.append(d)
                continue
        if len(run) >= min_cols:
            out.append((c - len(run), c, float(statistics.median(run))))
        run = []
    return out


def _blob_bearing(c0: int, c1: int, cols: int, hfov_deg: float) -> float:
    """열 범위 c0..c1-1의 가운데 방위(도). 화면 가운데가 0, 오른쪽이 양수다."""
    return ((c0 + c1) / 2 / cols - 0.5) * hfov_deg


def _fresh_obs(snap, now_ns: int, max_age_ms: float) -> Optional[tuple[Any, int, Mapping]]:
    """snap['obs']의 t_ns가 int(bool 아님)이며 나이가 -CUE_FUTURE_TOL_MS..max_age_ms 안이고 signals가 Mapping이면 (obs, t_ns, signals), 아니면 None(threat_bearing·threat_point가 같이 쓴다)."""
    obs = snap.get('obs')
    t_ns = getattr(obs, 't_ns', None)
    if not isinstance(t_ns, int) or isinstance(t_ns, bool):
        return None
    age_ms = (now_ns - t_ns) / 1e6
    if age_ms < -CUE_FUTURE_TOL_MS or age_ms > max_age_ms:
        return None
    signals = getattr(obs, 'signals', None)
    if not isinstance(signals, Mapping):
        return None
    return obs, t_ns, signals


def threat_bearing(snap, now_ns: int, max_age_ms: float = CUE_MAX_AGE_MS) -> Optional[float]:
    """snap(bb.snapshot())의 obs 신호에서 위협 방위(도, 정면 0·오른쪽 +, wrap180)를 낸다. 없으면 None이다.

    obs.t_ns가 int(bool 아님)이고 나이가 -CUE_FUTURE_TOL_MS..max_age_ms이며 obs.signals가 Mapping이어야 한다.
    우선순위는 enemy_seen이 True면 enemy_yaw, enemy_chevron이 True면 enemy_chevron_yaw, enemy_cover가 True면 enemy_cover_yaw,
    그다음 hit_direction_deg다. 값이 유한한 수(bool 아님)가 아니면 다음 항목을 본다.
    """
    got = _fresh_obs(snap, now_ns, max_age_ms)
    if got is None:
        return None
    signals = got[2]
    for flag, key in _THREAT_SOURCES:
        if flag is not None and signals.get(flag) is not True:
            continue
        v = signals.get(key)
        if _num(v):
            return _wrap180(float(v))
    return None


def near_middle_blob(grid) -> bool:
    """화면 가운데 열(front_score와 같은 cols의 6/16~10/16)과 한 열이라도 겹치고 COVER_NEAR <= d <= AT_COVER_MAX인 낮은 엄폐 덩어리가 있는가."""
    blobs = cover_blobs(grid)
    if not blobs:
        return False
    cols = len(grid[0])
    lo = cols * 6 // 16
    hi = max(cols * 10 // 16, lo + 1)
    return any(COVER_NEAR <= d <= AT_COVER_MAX and c0 < hi and c1 > lo for c0, c1, d in blobs)


def at_cover_from(grid, threat_deg: Optional[float]) -> Optional[bool]:
    """화면 가운데의 가까운 낮은 엄폐 덩어리가 위협을 가리는가.

    COVER_NEAR <= d <= AT_COVER_MAX이고 가운데 열(front_score와 같은 cols의 6/16~10/16)과 한 열이라도 겹치는 덩어리가 없으면 False(위협을 몰라도).
    있는데 threat_deg가 None이면 None. 있고 |threat_deg| <= AT_COVER_THREAT_DEG면 True, 아니면 False.
    """
    if not near_middle_blob(grid):
        return False
    if threat_deg is None:
        return None
    return abs(threat_deg) <= AT_COVER_THREAT_DEG


def threat_point(snap, now_ns: int, frame_t_ns: int,
                 max_age_ms: float = CUE_MAX_AGE_MS) -> Optional[tuple[float, float, int]]:
    """snap(bb.snapshot())의 obs에서 표적 표시의 화면 점 (x, y, obs t_ns)를 낸다. x·y는 화면 비율 0..1이다. 없으면 None이다.

    obs는 threat_bearing과 같은 t_ns·나이·signals 검사를 지나고, state가 'gameplay'이며, frame_t_ns와의 차가 THREAT_DIST_MAX_SKEW_MS 안이어야 한다.
    enemy_seen이 True면 (enemy_x, enemy_y), 그다음 enemy_chevron이 True면 (enemy_chevron_x, enemy_chevron_y)다.
    두 좌표가 유한한 수(bool 아님)이고 0..1 안이 아니면 다음 항목을 본다. enemy_cover는 y가 없어 쓰지 않는다.
    """
    got = _fresh_obs(snap, now_ns, max_age_ms)
    if got is None:
        return None
    obs, t_ns, signals = got
    if getattr(obs, 'state', None) != 'gameplay' or abs(t_ns - frame_t_ns) / 1e6 > THREAT_DIST_MAX_SKEW_MS:
        return None
    for flag, key_x, key_y in _THREAT_POINTS:
        if signals.get(flag) is not True:
            continue
        x, y = signals.get(key_x), signals.get(key_y)
        if _num(x) and _num(y) and 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
            return float(x), float(y), t_ns
    return None


def threat_distance(grid, x: float, y: float) -> tuple[Optional[float], Optional[str]]:
    """표적 표시가 화면 비율 (x, y)에 있을 때 grid에서 어림한 (거리 m, 'near'|'mid'|'far'). 모르면 (None, None)이다.

    표시가 든 칸의 한 행 아래(몸, 마지막 행에서 자른다) 값 g를 읽는다. g가 유한하지 않거나 THREAT_DIST_MIN_G보다 작으면 모른다.
    거리는 THREAT_DIST_K / g(소수 첫째 자리, THREAT_DIST_MAX_M에서 자른다)다.
    """
    rows, cols = len(grid), len(grid[0])
    g = float(grid[min(rows - 1, int(y * rows) + 1)][min(cols - 1, int(x * cols))])
    if not math.isfinite(g) or g < THREAT_DIST_MIN_G:
        return None, None
    dist = min(THREAT_DIST_MAX_M, round(THREAT_DIST_K / g, 1))
    band = 'near' if dist <= THREAT_DIST_NEAR_M else 'mid' if dist <= THREAT_DIST_MID_M else 'far'
    return dist, band


def _turned_x(x: float, delta_deg: float, hfov_deg: float) -> Optional[float]:
    """화면 비율 x에 보이던 것이 몸이 delta_deg(시계 방향 +) 돈 뒤의 화면에서 있는 x(핀홀). 화면 밖이면 None이다."""
    half = hfov_deg / 2
    f = 0.5 / math.tan(math.radians(half))                 # 초점 거리(프레임 폭 단위)
    angle = math.degrees(math.atan((x - 0.5) / f)) - delta_deg
    if abs(angle) >= half:
        return None
    return 0.5 + f * math.tan(math.radians(angle))


class DepthRing:
    """열 단서(트임)와 낮은 엄폐 덩어리를 몸 yaw(world 각도) 칸에 짧게 기억한다. 카메라는 앞 hfov만 보므로 뒤쪽 반원은 돌아본 적이 있어야 채워진다.

    칸은 bin_deg 폭이고 칸 번호는 floor(world / bin_deg)다(world = wrap180(yaw + 열 각도), 정확히 180.0은 -180도 칸으로 접는다). 한 프레임에서 한 칸에 열이 여럿 들어오면 open은 최솟값을 둔다.
    cover는 덩어리(cover_blobs)에 속한 열이 들어간 칸의 (d, 덩어리 중심의 world yaw)이고 아니면 None이다. 한 프레임에서 한 칸에 여럿이면 d가 최댓값인 것을 둔다.
    칸에는 (t_ns, open, cover, 그때까지 누적 이동 ms)를 덮어쓴다. 스레드 안전하지 않다(DepthPerception.step의 잠금 안에서만 쓴다).
    """

    def __init__(self, bin_deg: float = RING_BIN_DEG) -> None:
        self._bin = float(bin_deg)
        self._bins: dict[int, tuple[int, float, Optional[tuple[float, float]], float]] = {}

    def clear(self) -> None:
        self._bins.clear()

    def add(self, t_ns: int, yaw_deg: float, grid, hfov_deg: float, odo_ms: float = 0.0) -> None:
        """프레임 한 장(t_ns, 그때 몸 yaw_deg)의 열 단서를 칸에 덮어쓴다. odo_ms는 그때까지의 누적 이동 ms다."""
        columns = column_cues(grid, hfov_deg)
        in_blob: dict[int, tuple[float, float]] = {}      # 열 -> (d, 덩어리 중심의 world yaw)
        for c0, c1, d in cover_blobs(grid):
            world = _wrap180(yaw_deg + _blob_bearing(c0, c1, len(columns), hfov_deg))
            for c in range(c0, c1):
                in_blob[c] = (d, world)
        seen: dict[int, tuple[float, Optional[tuple[float, float]]]] = {}
        for c, (angle, open_) in enumerate(columns):
            # _wrap180이 정확히 180.0을 줄 수 있어, 180도 칸이 -180도 칸과 따로 생기지 않게 [-180, 180)로 접어 번호를 매긴다
            k = math.floor(((_wrap180(yaw_deg + angle) + 180.0) % 360.0) / self._bin) - round(180.0 / self._bin)
            cover = in_blob.get(c)
            if k in seen:
                prev_open, prev_cover = seen[k]
                open_ = min(prev_open, open_)
                if prev_cover is not None and (cover is None or prev_cover[0] >= cover[0]):
                    cover = prev_cover
            seen[k] = (open_, cover)
        for k, (open_, cover) in seen.items():
            self._bins[k] = (int(t_ns), open_, cover, float(odo_ms))

    def cues(self, t_ns: int, yaw_deg: float, max_age_ms: float = RING_MAX_AGE_MS,
             odo_ms: float = 0.0, move_max_ms: float = RING_MOVE_MAX_MS) -> dict:
        """지금 몸 yaw_deg 기준의 {'cover_bearing_deg', 'cover_dist_rel', 'retreat_open_deg', 'retreat_open'}. 없으면 값이 None이다.

        나이((t_ns - 칸 t_ns)/1e6)가 -CUE_FUTURE_TOL_MS..max_age_ms 안이고, 그 칸을 본 뒤 이동한 시간(odo_ms - 칸의 값)이 move_max_ms 이하인 칸만 쓴다.
        rel = wrap180(칸 가운데 - yaw_deg)(오른쪽 양수). retreat_open_deg는 |rel| >= 90인 칸 가운데 open이 가장 큰 칸의 rel이다(같으면 180도에 가까운 쪽). retreat_open은 그 칸의 open을 round(.., 3)한 값이다(뒤가 다 막혀도 방향은 나오지만 이 값이 낮다).
        cover는 같은 칸들의 덩어리 가운데 d가 가장 큰(가장 가까운) 것이고, cover_bearing_deg = wrap180(덩어리의 world yaw - yaw_deg), cover_dist_rel = 1 / d다.
        """
        retreat: Optional[tuple] = None
        cover: Optional[tuple[float, float]] = None
        for k, (bin_t, open_, bin_cover, bin_odo) in self._bins.items():
            age_ms = (t_ns - bin_t) / 1e6
            if age_ms < -CUE_FUTURE_TOL_MS or age_ms > max_age_ms or odo_ms - bin_odo > move_max_ms:
                continue
            rel = _wrap180((k + 0.5) * self._bin - yaw_deg)
            if abs(rel) >= 90.0 and (retreat is None or (open_, abs(rel)) > retreat[0]):
                retreat = ((open_, abs(rel)), rel, open_)
            if bin_cover is not None and (cover is None or bin_cover[0] > cover[0]):
                cover = bin_cover
        return {'cover_bearing_deg': round(_wrap180(cover[1] - yaw_deg), 1) if cover else None,
                'cover_dist_rel': round(1.0 / cover[0], 3) if cover else None,
                'retreat_open_deg': round(retreat[1], 1) if retreat else None,
                'retreat_open': round(retreat[2], 3) if retreat else None}


def cover_cues(snap, now_ns: int, yaw_deg: Optional[float] = None, max_age_ms: float = CUE_MAX_AGE_MS) -> dict:
    """snap(bb.snapshot())의 엄폐·후퇴 신호 {'cover_bearing_deg', 'cover_dist_rel', 'retreat_open_deg', 'retreat_open', 'at_cover'}. 믿을 수 없으면 값이 None이다.

    view가 신선하지 않으면(depth_cues와 같은 규칙) 모두 None이다. 유한한 수(bool 아님)가 아닌 값은 None이고, at_cover는 bool이 아니면 None이다.
    yaw_deg(지금 몸 yaw)가 유한한 수이고 snap['depth_yaw_deg']도 유한한 수면 두 방향(cover_bearing_deg, retreat_open_deg)에
    wrap180(depth_yaw_deg - yaw_deg)를 더해 프레임 뒤에 돈 만큼 고친다. 거리·retreat_open은 방향이 아니라 옮기지 않고, at_cover는 다시 계산하지 않는다.
    """
    out = {'cover_bearing_deg': None, 'cover_dist_rel': None, 'retreat_open_deg': None, 'retreat_open': None,
           'at_cover': None}
    if _fresh_view(snap, now_ns, max_age_ms) is None:
        return out
    for key in ('cover_bearing_deg', 'cover_dist_rel', 'retreat_open_deg', 'retreat_open'):
        v = snap.get(key)
        out[key] = float(v) if _num(v) else None
    at_cover = snap.get('at_cover')
    out['at_cover'] = at_cover if isinstance(at_cover, bool) else None
    depth_yaw = snap.get('depth_yaw_deg')
    if _num(yaw_deg) and _num(depth_yaw):
        shift = _wrap180(depth_yaw - yaw_deg)
        for key in ('cover_bearing_deg', 'retreat_open_deg'):
            if out[key] is not None:
                out[key] = round(_wrap180(out[key] + shift), 1)
    return out


def motion_cues(snap, now_ns: int, yaw_deg: Optional[float] = None, max_age_ms: float = CUE_MAX_AGE_MS) -> dict:
    """snap(bb.snapshot())의 이동 신호 {'motion_stalled', 'stalled_ms', 'came_from_bearing_deg'}. 믿을 수 없으면 값이 None이다.

    view가 신선하지 않으면(depth_cues와 같은 규칙) 모두 None이다. motion_stalled는 bool, stalled_ms는 int(bool 아님),
    came_from_bearing_deg는 유한한 수(bool 아님)가 아니면 None이다. came_from_bearing_deg는 cover_cues의 방향처럼
    yaw_deg와 snap['depth_yaw_deg']가 모두 유한한 수면 wrap180(depth_yaw_deg - yaw_deg)를 더해 고친다.
    """
    out: dict = dict.fromkeys(_MOTION_KEYS)
    if _fresh_view(snap, now_ns, max_age_ms) is None:
        return out
    stalled = snap.get('motion_stalled')
    out['motion_stalled'] = stalled if isinstance(stalled, bool) else None
    ms = snap.get('stalled_ms')
    out['stalled_ms'] = ms if isinstance(ms, int) and not isinstance(ms, bool) else None
    bearing = snap.get('came_from_bearing_deg')
    if _num(bearing):
        depth_yaw = snap.get('depth_yaw_deg')
        out['came_from_bearing_deg'] = (round(_wrap180(bearing + _wrap180(depth_yaw - yaw_deg)), 1)
                                        if _num(yaw_deg) and _num(depth_yaw) else float(bearing))
    return out


def threat_cues(snap, now_ns: int, max_age_ms: float = CUE_MAX_AGE_MS) -> dict:
    """snap(bb.snapshot())의 표적 거리 신호 {'threat_dist_m', 'threat_dist_band'}. 믿을 수 없으면 값이 None이다.

    view가 신선하지 않으면(depth_cues와 같은 규칙) 모두 None이다. threat_dist_m은 유한한 수(bool 아님),
    threat_dist_band는 'near'·'mid'·'far' 가운데 하나가 아니면 None이다.
    """
    out: dict = dict.fromkeys(_THREAT_DIST_KEYS)
    if _fresh_view(snap, now_ns, max_age_ms) is None:
        return out
    dist = snap.get('threat_dist_m')
    out['threat_dist_m'] = float(dist) if _num(dist) else None
    band = snap.get('threat_dist_band')
    out['threat_dist_band'] = band if band in _THREAT_BANDS else None
    return out


def input_size(h: int, w: int, short_side: int = SHORT_SIDE) -> tuple[int, int]:
    """h x w 화면에서 모델에 넣을 (높이, 너비). 짧은 변을 short_side에 맞추고 비율을 지키며 각 변을 14의 배수로 반올림한다(최소 14).

    줄일 때(짧은 변 > short_side) HF 이미지 처리기의 keep_aspect_ratio + ensure_multiple_of=14와 같다. 1280x720, 308이면 (308, 546).
    키울 때는 다르다(HF는 1에 가까운 배율이라 긴 변을 맞춘다). 게임 캡처(720p)는 늘 줄이는 쪽이다.
    """
    scale = short_side / min(h, w)
    return (max(_MULTIPLE, round(h * scale / _MULTIPLE) * _MULTIPLE),
            max(_MULTIPLE, round(w * scale / _MULTIPLE) * _MULTIPLE))


def _clean(disp) -> np.ndarray:
    return np.nan_to_num(np.asarray(disp, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)


def _ref(d: np.ndarray) -> float:
    """눈금 기준: 아래 가운데(높이 0.85~0.97, 폭 0.35~0.65)의 중앙값 + _EPS."""
    h, w = d.shape
    r0 = min(int(h * 0.85), h - 1)
    c0 = min(int(w * 0.35), w - 1)
    return float(np.median(d[r0:max(int(h * 0.97), r0 + 1), c0:max(int(w * 0.65), c0 + 1)])) + _EPS


def _pack(groups: list) -> tuple:
    """평평한 색인 묶음 목록을 (색인[n, 최대 길이], 빈칸 마스크, 묶음 길이)로 채운다."""
    cnt = np.array([len(g) for g in groups], dtype=np.int64)
    ix = np.zeros((len(groups), int(cnt.max())), dtype=np.int64)
    for i, g in enumerate(groups):
        ix[i, :len(g)] = g
    return ix, np.arange(ix.shape[1])[None, :] >= cnt[:, None], cnt


def _rows_quantile(d, group: tuple, q: float):
    """d(1차원 float32/float64 텐서)에서 묶음마다 q 분위수를 정렬 한 번으로 구한다."""
    ix, mask, cnt = group
    v = d[ix].masked_fill(mask, float('inf')).sort(dim=1).values
    pos = (cnt - 1).to(d.dtype) * q
    lo = pos.floor().long()
    hi = pos.ceil().long()
    a = v.gather(1, lo[:, None])[:, 0]
    b = v.gather(1, hi[:, None])[:, 0]
    if q == 0.5:
        return (a + b) * 0.5
    gamma = pos - lo.to(d.dtype)
    diff = b - a
    import torch
    return torch.where(gamma < 0.5, a + diff * gamma, b - diff * (1.0 - gamma))


class ViewPost:
    """strips_from_disparity + grid_from_disparity를 텐서 위에서(GPU면 GPU에서) 한 번에 하는 후처리.

    (h, w) 2차원 텐서를 받아 (strips, grid)를 낸다. 두 CPU 함수와 같은 정의다(띠·칸 경계, 낮은 5 % 분위수, ref 중앙값 + _EPS,
    NaN·inf는 0, float32 계산, grid는 _EPS 아래로 내린 ref로 나눠 0..GRID_MAX로 자르고 소수 셋째 자리까지 반올림, strips는 0..1).
    칸·띠·ref의 색인은 만들 때 한 번 정하고, 텐서를 처음 받은 장치에 한 번 올린다. CPU로 돌아오는 것은 strips + rows*cols개의 수뿐이다.
    torch는 호출할 때 가져온다.
    """

    def __init__(self, h: int, w: int, strips: int = 16, cols: int = GRID[0], rows: int = GRID[1],
                 top: float = 0.12, bottom: float = 0.90) -> None:
        self.h, self.w, self.strips, self.cols, self.rows = h, w, strips, cols, rows
        flat = np.arange(h * w).reshape(h, w)
        cells = []
        for r in range(rows):
            r0 = min(int(h * r / rows), h - 1)
            band = flat[r0:max(int(h * (r + 1) / rows), r0 + 1)]
            for c in range(cols):
                c0 = min(int(w * c / cols), w - 1)
                cells.append(band[:, c0:max(int(w * (c + 1) / cols), c0 + 1)].ravel())
        t0 = min(int(h * top), h - 1)
        body = flat[t0:max(int(h * bottom), t0 + 1)]
        bands = []
        for k in range(strips):
            lo = min(int(w * k / strips), w - 1)
            bands.append(body[:, lo:max(int(w * (k + 1) / strips), lo + 1)].ravel())
        r0 = min(int(h * 0.85), h - 1)
        c0 = min(int(w * 0.35), w - 1)
        ref = [flat[r0:max(int(h * 0.97), r0 + 1), c0:max(int(w * 0.65), c0 + 1)].ravel()]
        self._host = {'cells': _pack(cells), 'strips': _pack(bands), 'ref': _pack(ref)}
        self._on: dict = {}

    def _groups(self, device) -> dict:
        got = self._on.get(device)
        if got is None:
            import torch
            got = {k: tuple(torch.as_tensor(a, device=device) for a in v) for k, v in self._host.items()}
            self._on[device] = got
        return got

    def __call__(self, disp) -> tuple[list[float], list[list[float]]]:
        import torch
        if tuple(disp.shape) != (self.h, self.w):
            raise ValueError(f'ViewPost는 {(self.h, self.w)} 텐서용이다: {tuple(disp.shape)}')
        g = self._groups(disp.device)
        d = torch.nan_to_num(disp.reshape(-1).float(), nan=0.0, posinf=0.0, neginf=0.0)
        ref = _rows_quantile(d, g['ref'], 0.5)[0] + _EPS
        grid = (_rows_quantile(d, g['cells'], 0.5) / torch.clamp(ref, min=_EPS)).clamp(0.0, GRID_MAX)
        strips = (1.0 - _rows_quantile(d, g['strips'], 0.05) / ref).clamp(0.0, 1.0)
        out = torch.cat([strips, grid, ref.reshape(1)]).cpu().numpy()   # ref도 한 번에 가져와 동기화를 늘리지 않는다
        if out[-1] == 0.0:
            raise ValueError('ref가 0이다(CPU 경로의 ZeroDivisionError와 같은 경우)')
        n, cols = self.strips, self.cols
        return ([float(x) for x in out[:n]],
                [[round(float(x), 3) for x in out[n + r * cols:n + (r + 1) * cols]] for r in range(self.rows)])


class DepthModel:
    """Depth Anything V2 계열 깊이 모델. 처음 infer()(또는 load())를 부를 때 적재한다.

    infer(image)는 RGB uint8 배열(H, W, 3)을 받아 상대 역깊이 2차원 배열(값이 클수록 가깝다)을 낸다.
    전처리(줄이기·정규화)는 HF 이미지 처리기(PIL·CPU) 대신 GPU 텐서로 하고, 모델은 fp16이면 .half()로 직접 돌린다
    (autocast는 쓰지 않는다. 오프라인 추론 15.5 -> 6.0 ms, 출력은 거의 같다). 정규화 평균·표준편차만 처리기 설정에서 읽는다.
    GPU가 없거나 가져오기·적재에 실패하면 DepthUnavailable을 던진다.

    infer_view(image, strips, cols, rows)는 같은 전처리·모델 뒤에 후처리(ViewPost)까지 GPU에서 하고 (strips, grid)만 CPU로 가져온다.
    cuda_graph가 True이면 모델 순전파를 CUDA 그래프로 한 번 잡아 두고 되풀이한다(입력 모양이 바뀌면 다시 잡는다).
    잡기가 실패하면 그 뒤로는 늘 즉시 실행으로 돌고 graph_fallback_reason에 이유가 남는다. infer()(오프라인 재생용)는 늘 즉시 실행이다.
    """

    def __init__(self, model_name: str = MODEL_NAME, short_side: int = SHORT_SIDE, fp16: bool = True,
                 cuda_graph: bool = True) -> None:
        self._name = model_name
        self._short_side = int(short_side)
        self._fp16 = fp16
        self._cuda_graph = bool(cuda_graph)
        self.graph_fallback_reason: Optional[str] = None
        self._graph: Any = None
        self._graph_shape: Optional[tuple] = None
        self._static_in: Any = None
        self._static_out: Any = None
        self._posts: dict = {}
        self._pin_buf: Any = None
        self._pin_event: Any = None
        self._torch: Any = None
        self._mean: Any = None
        self._std: Any = None
        self._model: Any = None
        self.load_ms = 0.0

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        if self._model is not None:
            return
        import time
        began = time.perf_counter()
        try:
            import torch
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation
            if not torch.cuda.is_available():
                raise DepthUnavailable('CUDA GPU가 없다')
            processor = AutoImageProcessor.from_pretrained(self._name)
            model = AutoModelForDepthEstimation.from_pretrained(self._name).eval().cuda()
            if self._fp16:
                model = model.half()
            mean = torch.tensor(list(processor.image_mean), dtype=torch.float32, device='cuda').view(1, 3, 1, 1)
            std = torch.tensor(list(processor.image_std), dtype=torch.float32, device='cuda').view(1, 3, 1, 1)
        except DepthUnavailable:
            raise
        except Exception as ex:
            raise DepthUnavailable(f'{type(ex).__name__}: {ex}') from ex
        self._torch, self._mean, self._std, self._model = torch, mean, std, model
        self.load_ms = (time.perf_counter() - began) * 1000

    @property
    def graph_active(self) -> Optional[bool]:
        """True: 잡아 둔 CUDA 그래프를 되풀이 중. False: 꺼졌거나 즉시 실행으로 물러났다. None: 아직 돌지 않았다."""
        if self._graph is not None:
            return True
        if not self._cuda_graph or self.graph_fallback_reason is not None:
            return False
        return None

    def _preprocess(self, image: np.ndarray):
        """RGB uint8 프레임을 모델 입력 텐서(1, 3, th, tw. fp16이면 half)로 만든다. 전처리는 GPU에서 한다."""
        torch = self._torch
        img = np.asarray(image)
        if img.dtype != np.uint8:
            raise ValueError(f'uint8 RGB 프레임이어야 한다: {img.dtype}')  # 0..1 float 등을 조용히 잘못 읽지 않게(step이 오류로 센다)
        if img.ndim == 2:
            img = np.stack([img] * 3, axis=-1)
        elif img.shape[2] == 4:
            img = img[:, :, :3]
        if not img.flags.c_contiguous:
            img = np.ascontiguousarray(img, dtype=np.uint8)
        th, tw = input_size(img.shape[0], img.shape[1], self._short_side)
        with torch.inference_mode():
            if self._pin_event is not None:
                self._pin_event.synchronize()
            pin = self._pin_buf
            if pin is None or tuple(pin.shape) != tuple(img.shape):
                pin = torch.empty(img.shape, dtype=torch.uint8, pin_memory=True)
                self._pin_buf = pin
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', UserWarning)
                pin.copy_(torch.from_numpy(img))
            x = pin.to('cuda', non_blocking=True)
            ev = self._pin_event
            if ev is None:
                ev = torch.cuda.Event()
                self._pin_event = ev
            ev.record()
            x = x.permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
            x = torch.nn.functional.interpolate(x, size=(th, tw), mode='bicubic', align_corners=False, antialias=True)
            x = (x - self._mean) / self._std
            if self._fp16:
                x = x.half()
        return x

    def infer(self, image: np.ndarray) -> np.ndarray:
        self.load()
        with self._torch.inference_mode():
            x = self._preprocess(image)
            out = self._model(pixel_values=x).predicted_depth
            return out[0].float().cpu().numpy()

    def infer_view(self, image: np.ndarray, strips: int, cols: int, rows: int) -> tuple[list[float], list[list[float]]]:
        """infer()와 같은 전처리·순전파 뒤 ViewPost까지 GPU에서 하고 (strips, grid)를 낸다(strips_from_disparity·grid_from_disparity와 같은 값)."""
        self.load()
        with self._torch.inference_mode():
            d = self._forward(self._preprocess(image))[0].float()
            key = (int(d.shape[0]), int(d.shape[1]), strips, cols, rows)
            post = self._posts.get(key)
            if post is None:
                post = self._posts[key] = ViewPost(key[0], key[1], strips, cols, rows)
            return post(d)

    def _forward(self, x):
        """모델 순전파(1, th, tw 출력). CUDA 그래프가 켜져 있고 안 깨졌으면 그래프로, 아니면 즉시 실행으로 돈다. 절대 던지지 않는 쪽으로 물러난다."""
        if self._cuda_graph and self.graph_fallback_reason is None:
            try:
                if self._graph is None or self._graph_shape != tuple(x.shape):
                    self._capture(x)
                self._static_in.copy_(x)
                self._graph.replay()
                return self._static_out
            except Exception as ex:
                self._graph = self._static_in = self._static_out = self._graph_shape = None
                self.graph_fallback_reason = f'{type(ex).__name__}: {ex}'
        return self._model(pixel_values=x).predicted_depth

    def _capture(self, x) -> None:
        """x와 같은 모양의 정적 입력으로 곁 스트림에서 몇 번 돌려 데운 뒤 순전파를 CUDA 그래프로 잡는다."""
        torch = self._torch
        self._graph = self._static_in = self._static_out = self._graph_shape = None  # 이전 그래프의 메모리를 먼저 놓는다
        static_in = torch.zeros(tuple(x.shape), dtype=torch.half if self._fp16 else torch.float32, device=x.device)
        static_in.copy_(x)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                self._model(pixel_values=static_in)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        # thread_local: 잡는 동안 다른 스레드(장소 인코더 등)의 CUDA 호출이 잡기를 깨뜨리거나 실패시키지 않게 한다
        with torch.cuda.graph(graph, capture_error_mode='thread_local'):
            out = self._model(pixel_values=static_in).predicted_depth
        self._graph, self._static_in, self._static_out, self._graph_shape = graph, static_in, out, tuple(x.shape)


class DepthPerception:
    """최신 프레임에 깊이 모델을 돌려 세로 띠마다 먼 정도를 블랙보드 `view`에 쓴다.

    model은 infer(image) -> 2차원 배열을 가진 것이다(infer_view(image, strips, cols, rows) -> (strips, grid)도 있으면 그것을 쓴다). None이면 DepthModel(model_name, short_side, fp16)을 쓰고,
    그 적재는 스레드 안에서 처음 step()이 할 때 한 번 한다. 모델이 DepthUnavailable을 던지면
    available이 False가 되고 그 뒤로 step()은 None, start()는 스레드를 시작하지 않는다.
    step()은 그 밖의 예외를 밖으로 던지지 않고 오류 수만 센다.

    yaw는 선택이다. () -> (yaw_deg, last_look_ns) 또는 (yaw_deg, last_look_ns, moving: bool) 또는
    (yaw_deg, last_look_ns, moving, move) 또는 None을 돌려주는 함수로,
    yaw_deg는 마우스 회전으로 센 몸 yaw(시계 방향 양수), last_look_ns는 마지막 시점 회전 시각, moving은 이동 키를 누르는 중인가다(2개짜리는 False).
    move는 (몸 기준 이동 방향 도 | None, sprint: bool)이고 모양이 틀리면 없는 것으로 본다.
    step()은 프레임을 받자마자(추론 전) 이것을 부르고, 던지면 None으로 보고 오류로 센다. yaw가 있고 프레임 앞 LOOK_SETTLE_MS 안에 회전이 없었으면
    그 프레임의 열 단서를 DepthRing에 넣고, 어느 쪽이든 링에서 엄폐·후퇴 신호를 뽑아 view와 같이 쓴다(cover_bearing_deg, cover_dist_rel, retreat_open_deg, retreat_open, depth_yaw_deg).
    yaw가 없으면 링 없이 지금 프레임만으로 cover를 내고 retreat_open_deg는 None이다.
    at_cover도 같이 쓴다. 위협 방위는 블랙보드 obs에서 threat_bearing으로 읽고(나이는 clock 기준), yaw가 있으면 그 world yaw를 기억해
    위협이 없는 걸음에도 THREAT_HOLD_MS 안이면 쓴다. yaw가 없는 걸음은 지금 읽은 위협만 쓰고 기억하지 않는다.
    이동 계수(_move_ms)는 yaw가 있는 연속한 두 걸음 사이에서 앞 걸음이 moving이었으면 그 프레임 간격(1000 ms로 자름)을 더한다.
    motion(MotionTracker)을 받았으면 yaw와 move가 있고 블랙보드 obs의 state가 'gameplay'인 걸음마다 갱신해
    motion_stalled·stalled_ms·came_from_bearing_deg를 view와 같이 쓴다. 그 밖의 걸음에는 motion의 기록을 지우고 세 값이 None이다.
    threat_dist_m·threat_dist_band도 같이 쓴다. 표적 점은 threat_point로 읽고, yaw가 있으면 obs 시각의 yaw를 (프레임 t_ns, yaw) 기록에서
    보간해 그 뒤에 돈 만큼 x를 옮긴다(THREAT_DIST_MAX_TURN_DEG 넘게 돌았거나 화면 밖이면 None). obs가 프레임보다 새것이면 yaw 함수를 한 번 더 불러
    지금 yaw까지 보간하고, 기록의 맨 앞보다 THREAT_DIST_HIST_TOL_MS 넘게 앞서면 None이다. yaw가 없는 걸음은 x를 그대로 쓰고 기록을 지운다.
    """

    def __init__(self, source: FrameSource, bb: Blackboard, model: Any = None,
                 clock: Clock = default_clock, emit: Emit = null_emit, hz: float = 5.0,
                 strips: int = 16, hfov_deg: float = 107.5, event_hz: float = 2.0,
                 model_name: str = MODEL_NAME, short_side: int = SHORT_SIDE, grid: tuple = GRID,
                 fp16: bool = True, yaw: Optional[Callable[[], Any]] = None,
                 motion: Optional[MotionTracker] = None) -> None:
        if hz <= 0:
            raise ValueError('hz는 0보다 커야 한다')
        if event_hz <= 0:
            raise ValueError('event_hz는 0보다 커야 한다')
        if strips < 1:
            raise ValueError('strips는 1 이상이어야 한다')
        if (not isinstance(grid, (list, tuple)) or len(grid) != 2
                or any(not isinstance(n, int) or isinstance(n, bool) or n < 1 for n in grid)):
            raise ValueError('grid는 1 이상 정수 두 개 (열, 행)이어야 한다')
        if not isinstance(fp16, bool):
            raise ValueError('fp16은 bool이어야 한다')
        if isinstance(hfov_deg, bool) or not isinstance(hfov_deg, (int, float)) or not 0 < hfov_deg < 180:
            raise ValueError('hfov_deg는 0..180 사이 수여야 한다')
        self._source = source
        self._bb = bb
        self._model = model if model is not None else DepthModel(model_name, short_side, fp16)
        self._clock = clock
        self._emit = emit
        self._strips = int(strips)
        self._grid = (grid[0], grid[1])
        self._hfov_deg = float(hfov_deg)
        self._yaw = yaw
        self._motion = motion
        self._move: Optional[tuple[Optional[float], bool]] = None     # 이번 걸음에 yaw 함수가 준 move
        self._ring = DepthRing()
        self._near_hist: deque = deque(maxlen=AT_COVER_PERSIST_LOOKBACK)     # 앞 걸음들의 (프레임 t_ns, 가까운 가운데 덩어리 있음)
        self._threat: Optional[tuple[int, float]] = None     # 마지막으로 본 위협의 (프레임 t_ns, world yaw)
        self._yaw_hist: deque = deque()                      # yaw가 있던 걸음의 (프레임 t_ns, yaw_deg), THREAT_DIST_YAW_HIST_MS만큼
        """yaw_deg는 -180..180으로 감기지 않은 누적값이라는 전제로 선형 보간한다."""
        self._move_ms = 0.0
        self._prev_moving: Optional[bool] = None     # 앞 걸음에 yaw가 있었으면 그때의 moving, 없었으면 None
        self._prev_t_ns = 0
        self._period_ns = int(1e9 / hz)
        self._event_period_ns = int(1e9 / event_hz)
        self._lock = threading.RLock()
        self._last_frame_id: Optional[int] = None
        self._last_event_ns: Optional[int] = None
        self._processed = 0
        self._errors = 0
        self._last_error: Optional[str] = None
        self._available = True
        self._times: deque = deque(maxlen=_WINDOW)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    @property
    def available(self) -> bool:
        return self._available

    def _fail(self, ex: BaseException) -> None:
        self._errors += 1
        self._last_error = f'{type(ex).__name__}: {ex}'

    # ------------------------------------------------------------ 한 걸음

    def step(self) -> Optional[dict]:
        """새 프레임이 있으면 깊이를 추정해 블랙보드에 쓰고, 쓴 값을 돌려준다. 건너뛰면 None."""
        with self._lock:
            if not self._available:
                return None
            try:
                frame = self._source.latest()
            except Exception as ex:
                self._fail(ex)
                return None
            if frame is None or frame.frame_id == self._last_frame_id:
                return None
            self._last_frame_id = frame.frame_id
            yaw = self._read_yaw(int(frame.t_ns))
            began = self._clock()
            try:
                infer_view = getattr(self._model, 'infer_view', None)
                if callable(infer_view):
                    values, cells = infer_view(np.asarray(frame.image), self._strips, *self._grid)
                else:
                    disp = self._model.infer(np.asarray(frame.image))
                    values = strips_from_disparity(disp, self._strips)
                    cells = grid_from_disparity(disp, *self._grid)
            except DepthUnavailable as ex:
                self._available = False
                self._last_error = f'{type(ex).__name__}: {ex}'
                return None
            except Exception as ex:
                self._fail(ex)
                return None
            now = self._clock()
            ms = (now - began) / 1e6
            self._times.append(ms)
            view = {'t_ns': int(frame.t_ns), 'frame_id': int(frame.frame_id),
                    'strips': values, 'grid': cells, 'hfov_deg': self._hfov_deg}
            written = {'view': view, **cues_from_grid(cells), **self._cover(frame, cells, yaw),
                       'at_cover': self._at_cover(int(frame.t_ns), cells, yaw), **self._motion_values(frame, yaw),
                       **self._threat_dist(int(frame.t_ns), cells, yaw)}
            self._bb.update(written)
            self._processed += 1
            if self._last_event_ns is None or now - self._last_event_ns >= self._event_period_ns:
                self._last_event_ns = now
                try:
                    data = {'frame_id': view['frame_id'], 'strips': list(values), 'ms': ms}
                    for key in _EVENT_CUE_KEYS:                  # 같은 걸음에 bb에 쓴 깊이 신호를 그대로 싣는다(None 포함)
                        data[key] = written[key]
                    self._emit('perception', 'view', data)
                except Exception as ex:
                    self._fail(ex)
            return view

    def _read_yaw(self, t_ns: int) -> Optional[tuple[float, int]]:
        """yaw 함수를 불러 (yaw_deg, last_look_ns)를 낸다. 함수가 없거나 None이거나 모양이 틀리면 None, 던지면 None이고 오류로 센다.

        yaw가 있으면 이동 계수도 갱신한다: 앞 걸음에도 yaw가 있었고 그때 moving이었으면 프레임 간격(0..1000 ms)을 더하고, 이번 걸음의 moving·t_ns를 기억한다.
        yaw가 없으면 앞 걸음 기억을 지운다(간격을 걸은 시간으로 세지 않는다).
        네 번째 원소 move는 반환에 넣지 않고 self._move에 둔다(없거나 모양이 틀리면 None).
        """
        got = None
        self._move = None
        if self._yaw is not None:
            try:
                got = self._yaw()
            except Exception as ex:
                self._fail(ex)
        if not _yaw_ok(got):
            self._prev_moving = None
            return None
        if self._prev_moving:
            self._move_ms += min(1000.0, max(0.0, (t_ns - self._prev_t_ns) / 1e6))
        self._prev_moving = bool(got[2]) if len(got) >= 3 else False
        self._prev_t_ns = t_ns
        move = got[3] if len(got) == 4 else None
        if (isinstance(move, (tuple, list)) and len(move) == 2 and (move[0] is None or _num(move[0]))
                and isinstance(move[1], bool)):
            self._move = (None if move[0] is None else float(move[0]), move[1])
        return float(got[0]), int(got[1])

    def _cover(self, frame, cells, yaw: Optional[tuple[float, int]]) -> dict:
        """view와 같이 쓸 {'cover_bearing_deg', 'cover_dist_rel', 'retreat_open_deg', 'retreat_open', 'depth_yaw_deg'}. 계산이 틀리면 값이 None이고 오류로 센다."""
        out = {'cover_bearing_deg': None, 'cover_dist_rel': None, 'retreat_open_deg': None, 'retreat_open': None,
               'depth_yaw_deg': yaw[0] if yaw is not None else None}
        t_ns = int(frame.t_ns)
        try:
            if yaw is not None:
                if yaw[1] <= t_ns - LOOK_SETTLE_MS * 1e6:        # 프레임 때 카메라가 서 있었다
                    self._ring.add(t_ns, yaw[0], cells, self._hfov_deg, self._move_ms)
                out.update(self._ring.cues(t_ns, yaw[0], odo_ms=self._move_ms))
            else:
                blobs = cover_blobs(cells)
                if blobs:
                    c0, c1, d = max(blobs, key=lambda b: b[2])
                    out['cover_bearing_deg'] = round(_blob_bearing(c0, c1, len(cells[0]), self._hfov_deg), 1)
                    out['cover_dist_rel'] = round(1.0 / d, 3)
        except Exception as ex:
            self._fail(ex)
        return out

    def _at_cover(self, t_ns: int, cells, yaw: Optional[tuple[float, int]]) -> Optional[bool]:
        """view와 같이 쓸 at_cover. True는 앞선 걸음에도 가까운 가운데 덩어리가 있어야 한다(AT_COVER_PERSIST_*, 아니면 None). yaw가 있으면 위협의 world yaw를 기억하고 위협이 없으면 THREAT_HOLD_MS 안의 기억을 쓴다. 계산이 틀리면 None이고 오류로 센다."""
        try:
            threat = threat_bearing(self._bb.snapshot(), self._clock())
            if yaw is not None:
                if threat is not None:
                    self._threat = (t_ns, _wrap180(yaw[0] + threat))
                elif self._threat is not None and (t_ns - self._threat[0]) / 1e6 <= THREAT_HOLD_MS:
                    threat = _wrap180(self._threat[1] - yaw[0])
            got = at_cover_from(cells, threat)
            seen = sum(1 for old_ns, near in self._near_hist if near and 0 <= (t_ns - old_ns) / 1e6 <= AT_COVER_PERSIST_MS)
            self._near_hist.append((t_ns, near_middle_blob(cells)))
            return None if got is True and seen < AT_COVER_PERSIST_FRAMES else got
        except Exception as ex:
            self._fail(ex)
            return None

    def _motion_values(self, frame, yaw: Optional[tuple[float, int]]) -> dict:
        """view와 같이 쓸 {'motion_stalled', 'stalled_ms', 'came_from_bearing_deg'}. motion·yaw·move가 없거나 obs의 state가 'gameplay'가 아니면
        motion의 기록을 지우고 모두 None이다. 계산이 틀리면 None이고 오류로 세며 motion의 기록을 지운다."""
        out: dict = dict.fromkeys(_MOTION_KEYS)
        if self._motion is None:
            return out
        try:
            state = getattr(self._bb.snapshot().get('obs'), 'state', None)
            if yaw is None or self._move is None or state != 'gameplay':
                self._motion.clear()
                return out
            out.update(self._motion.update(int(frame.t_ns), np.asarray(frame.image), yaw[0], yaw[1], self._move))
        except Exception as ex:
            try:
                self._motion.clear()                  # 반쯤 갱신된 기록을 이어 쓰지 않는다
            except Exception as clear_ex:
                self._fail(clear_ex)
            self._fail(ex)                            # last_error에는 처음 원인이 남는다
        return out

    def _threat_dist(self, t_ns: int, cells, yaw: Optional[tuple[float, int]]) -> dict:
        """view와 같이 쓸 {'threat_dist_m', 'threat_dist_band'}. yaw 기록도 여기서 갱신한다. 계산이 틀리면 두 값이 None이고 오류로 센다."""
        out: dict = dict.fromkeys(_THREAT_DIST_KEYS)
        try:
            if yaw is None:
                self._yaw_hist.clear()
            else:
                self._yaw_hist.append((t_ns, yaw[0]))
                while (t_ns - self._yaw_hist[0][0]) / 1e6 > THREAT_DIST_YAW_HIST_MS:
                    self._yaw_hist.popleft()
            point = threat_point(self._bb.snapshot(), self._clock(), t_ns)
            if point is None:
                return out
            x, y, obs_t_ns = point
            if yaw is not None:
                if (self._yaw_hist[0][0] - obs_t_ns) / 1e6 > THREAT_DIST_HIST_TOL_MS:
                    return out
                samples = list(self._yaw_hist)
                if obs_t_ns > samples[-1][0]:                # obs가 프레임보다 새것: 지금 yaw를 임시 점으로 더한다(기록에는 안 넣는다)
                    got = self._yaw()                        # _read_yaw는 이동 계수를 바꾸므로 부르지 않는다
                    if not _yaw_ok(got):
                        return out
                    samples.append((max(self._clock(), obs_t_ns), float(got[0])))
                times, yaws = zip(*samples)
                delta = _wrap180(yaw[0] - float(np.interp(obs_t_ns, times, yaws)))   # 맨 앞보다 앞이면(허용 안) 맨 앞 값
                if abs(delta) > THREAT_DIST_MAX_TURN_DEG:
                    return out
                x = _turned_x(x, delta, self._hfov_deg)
                if x is None:
                    return out
            out['threat_dist_m'], out['threat_dist_band'] = threat_distance(cells, x, y)
        except Exception as ex:
            self._fail(ex)
        return out

    # ------------------------------------------------------------ 스레드

    def start(self) -> None:
        """hz로 step()을 도는 스레드를 시작한다. 쓸 수 없거나 이미 돌면 시작하지 않는다."""
        if not self._available:
            return
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name='depth-perception', daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        t = self._thread
        if t is not None and t is not threading.current_thread():
            t.join(timeout)

    def _run(self) -> None:
        while not self._stop.is_set() and self._available:
            began = self._clock()
            try:
                self.step()
            except Exception as ex:  # step이 스스로 못 잡은 예외에도 스레드는 산다
                with self._lock:
                    self._fail(ex)
            elapsed = self._clock() - began
            self._stop.wait(max(0.0, (self._period_ns - elapsed) / 1e9))

    # ------------------------------------------------------------ 통계

    def stats(self) -> dict[str, Any]:
        with self._lock:
            times = list(self._times)
            p50, p95 = (np.percentile(times, [50, 95]) if times else (0.0, 0.0))
            return {'processed': self._processed, 'errors': self._errors,
                    'last_error': self._last_error, 'available': self._available,
                    'ms_p50': float(p50), 'ms_p95': float(p95),
                    'graph': getattr(self._model, 'graph_active', None),
                    'graph_fallback_reason': getattr(self._model, 'graph_fallback_reason', None)}
