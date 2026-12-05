"""깊이 지각. 5 Hz쯤으로 단안 깊이 모델을 돌려 "화면의 어느 쪽이 멀리 트였는가"를 블랙보드 `view`에 쓴다.

BT 틱은 이 스레드를 기다리지 않는다. 소비자는 다음 틱에 블랙보드에서 읽는다.
bb['view'] = {'t_ns': 프레임 시각, 'frame_id': int, 'strips': [float × N], 'grid': [[float × C] × R], 'hfov_deg': float}
(통째로 바꿔 쓴다). strips[k]는 왼쪽부터 k번째 세로 띠에서 가장 먼 곳의 점수(0..1, 클수록 멀다)다.
grid[r][c]는 위에서 r번째·왼쪽에서 c번째 칸의 상대 역깊이다(grid_from_disparity. 약 1이면 발밑 앞 바닥만큼 가깝고, 클수록 가깝고, 0에 가까우면 멀다).
view와 함께 한 번에 쓰는 키: front_blocked(bool, 앞이 막혔다), side_open_left·side_open_right(0..1, 클수록 그쪽이 트였다). cues_from_grid가 만들고 depth_cues가 나이를 보며 읽는다.
같은 때 쓰는 엄폐·후퇴 키: cover_bearing_deg·cover_dist_rel(가장 가까운 키 큰 장애물의 방향·상대 거리), retreat_open_deg(뒤쪽 반원에서 가장 트인 방향), retreat_open(그 칸의 트임 0..1), depth_yaw_deg(프레임 때의 몸 yaw). DepthRing이 마우스 yaw 칸에 5초 기억해 만들고 cover_cues가 나이를 보며 읽는다.

torch와 transformers는 DepthModel 안에서만 늦게 가져온다. 이 모듈을 가져오는 것만으로는 올라오지 않는다.
"""
from __future__ import annotations

import math
import threading
from collections import deque
from typing import Any, Callable, Optional

import numpy as np

from agent.contracts import Blackboard, Clock, Emit, FrameSource, default_clock, null_emit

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
COVER_MIN = 0.6
"""가운데 행(rows // 2)과 그 윗행의 grid 값이 둘 다 이 이상인 열은 키 큰 장애물(엄폐 후보)이다."""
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
_EVENT_CUE_KEYS = ('front_blocked', 'side_open_left', 'side_open_right', 'cover_bearing_deg', 'cover_dist_rel',
                   'retreat_open_deg', 'retreat_open', 'depth_yaw_deg')  # view 이벤트에 같이 싣는 깊이 신호(bb에 쓴 값 그대로)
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


def column_cues(grid, hfov_deg: float) -> list[tuple[float, float, float]]:
    """grid의 열마다 (angle_deg, open, tall)을 낸다.

    angle_deg = ((c + 0.5) / cols - 0.5) * hfov_deg라 0이 화면 가운데, 오른쪽이 양수다.
    m = rows // 2일 때 near = max(grid[m][c], grid[m-1][c]), open = clip(1 - near, 0, 1), tall = min(grid[m][c], grid[m-1][c])다.
    rows가 2보다 작으면 가운데 행 하나로 둘 다 구한다.
    """
    rows = len(grid)
    m = rows // 2
    mid = [float(v) for v in grid[m]]
    up = [float(v) for v in grid[m - 1]] if rows >= 2 else mid
    cols = len(mid)
    out = []
    for c in range(cols):
        near = max(mid[c], up[c])
        out.append((((c + 0.5) / cols - 0.5) * hfov_deg, min(1.0, max(0.0, 1.0 - near)), min(mid[c], up[c])))
    return out


class DepthRing:
    """열 단서(트임·키 큰 정도)를 몸 yaw(world 각도) 칸에 짧게 기억한다. 카메라는 앞 hfov만 보므로 뒤쪽 반원은 돌아본 적이 있어야 채워진다.

    칸은 bin_deg 폭이고 칸 번호는 floor(world / bin_deg)다(world = wrap180(yaw + 열 각도), 정확히 180.0은 -180도 칸으로 접는다). 한 프레임에서 한 칸에 열이 여럿 들어오면 open은 최솟값, tall은 최댓값을 둔다.
    칸에는 (t_ns, open, tall, 그때까지 누적 이동 ms)를 덮어쓴다. 스레드 안전하지 않다(DepthPerception.step의 잠금 안에서만 쓴다).
    """

    def __init__(self, bin_deg: float = RING_BIN_DEG) -> None:
        self._bin = float(bin_deg)
        self._bins: dict[int, tuple[int, float, float, float]] = {}

    def clear(self) -> None:
        self._bins.clear()

    def add(self, t_ns: int, yaw_deg: float, grid, hfov_deg: float, odo_ms: float = 0.0) -> None:
        """프레임 한 장(t_ns, 그때 몸 yaw_deg)의 열 단서를 칸에 덮어쓴다. odo_ms는 그때까지의 누적 이동 ms다."""
        seen: dict[int, tuple[float, float]] = {}
        for angle, open_, tall in column_cues(grid, hfov_deg):
            # _wrap180이 정확히 180.0을 줄 수 있어, 180도 칸이 -180도 칸과 따로 생기지 않게 [-180, 180)로 접어 번호를 매긴다
            k = math.floor(((_wrap180(yaw_deg + angle) + 180.0) % 360.0) / self._bin) - round(180.0 / self._bin)
            if k in seen:
                seen[k] = (min(seen[k][0], open_), max(seen[k][1], tall))
            else:
                seen[k] = (open_, tall)
        for k, (open_, tall) in seen.items():
            self._bins[k] = (int(t_ns), open_, tall, float(odo_ms))

    def cues(self, t_ns: int, yaw_deg: float, max_age_ms: float = RING_MAX_AGE_MS,
             odo_ms: float = 0.0, move_max_ms: float = RING_MOVE_MAX_MS) -> dict:
        """지금 몸 yaw_deg 기준의 {'cover_bearing_deg', 'cover_dist_rel', 'retreat_open_deg', 'retreat_open'}. 없으면 값이 None이다.

        나이((t_ns - 칸 t_ns)/1e6)가 -CUE_FUTURE_TOL_MS..max_age_ms 안이고, 그 칸을 본 뒤 이동한 시간(odo_ms - 칸의 값)이 move_max_ms 이하인 칸만 쓴다.
        rel = wrap180(칸 가운데 - yaw_deg)(오른쪽 양수). retreat_open_deg는 |rel| >= 90인 칸 가운데 open이 가장 큰 칸의 rel이다(같으면 180도에 가까운 쪽). retreat_open은 그 칸의 open을 round(.., 3)한 값이다(뒤가 다 막혀도 방향은 나오지만 이 값이 낮다).
        cover는 tall >= COVER_MIN인 칸 가운데 tall이 가장 큰(가장 가까운) 칸이고, cover_bearing_deg = rel, cover_dist_rel = 1 / tall이다.
        """
        retreat: Optional[tuple] = None
        cover: Optional[tuple] = None
        for k, (bin_t, open_, tall, bin_odo) in self._bins.items():
            age_ms = (t_ns - bin_t) / 1e6
            if age_ms < -CUE_FUTURE_TOL_MS or age_ms > max_age_ms or odo_ms - bin_odo > move_max_ms:
                continue
            rel = _wrap180((k + 0.5) * self._bin - yaw_deg)
            if abs(rel) >= 90.0 and (retreat is None or (open_, abs(rel)) > retreat[0]):
                retreat = ((open_, abs(rel)), rel, open_)
            if tall >= COVER_MIN and (cover is None or tall > cover[0]):
                cover = (tall, rel)
        return {'cover_bearing_deg': round(cover[1], 1) if cover else None,
                'cover_dist_rel': round(1.0 / cover[0], 3) if cover else None,
                'retreat_open_deg': round(retreat[1], 1) if retreat else None,
                'retreat_open': round(retreat[2], 3) if retreat else None}


def cover_cues(snap, now_ns: int, yaw_deg: Optional[float] = None, max_age_ms: float = CUE_MAX_AGE_MS) -> dict:
    """snap(bb.snapshot())의 엄폐·후퇴 신호 {'cover_bearing_deg', 'cover_dist_rel', 'retreat_open_deg', 'retreat_open'}. 믿을 수 없으면 값이 None이다.

    view가 신선하지 않으면(depth_cues와 같은 규칙) 모두 None이다. 유한한 수(bool 아님)가 아닌 값은 None이다.
    yaw_deg(지금 몸 yaw)가 유한한 수이고 snap['depth_yaw_deg']도 유한한 수면 두 방향(cover_bearing_deg, retreat_open_deg)에
    wrap180(depth_yaw_deg - yaw_deg)를 더해 프레임 뒤에 돈 만큼 고친다. 거리·retreat_open은 방향이 아니라 옮기지 않는다.
    """
    out = {'cover_bearing_deg': None, 'cover_dist_rel': None, 'retreat_open_deg': None, 'retreat_open': None}
    if _fresh_view(snap, now_ns, max_age_ms) is None:
        return out
    for key in out:
        v = snap.get(key)
        out[key] = float(v) if _num(v) else None
    depth_yaw = snap.get('depth_yaw_deg')
    if _num(yaw_deg) and _num(depth_yaw):
        shift = _wrap180(depth_yaw - yaw_deg)
        for key in ('cover_bearing_deg', 'retreat_open_deg'):
            if out[key] is not None:
                out[key] = round(_wrap180(out[key] + shift), 1)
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
    """d(1차원 float64 텐서)에서 묶음마다 q 분위수를 정렬 한 번으로 구한다. 정의는 np.median(q=0.5)·np.quantile(선형 보간)과 같다."""
    ix, mask, cnt = group
    v = d[ix].masked_fill(mask, float('inf')).sort(dim=1).values
    pos = (cnt - 1).double() * q                    # numpy 선형 방식의 가상 색인 (n - 1) * q와 같은 식·같은 연산 순서
    lo = pos.floor().long()
    hi = pos.ceil().long()
    a = v.gather(1, lo[:, None])[:, 0]
    b = v.gather(1, hi[:, None])[:, 0]
    if q == 0.5:
        return (a + b) * 0.5
    gamma = pos - lo.double()
    diff = b - a
    import torch
    return torch.where(gamma < 0.5, a + diff * gamma, b - diff * (1.0 - gamma))


class ViewPost:
    """strips_from_disparity + grid_from_disparity를 텐서 위에서(GPU면 GPU에서) 한 번에 하는 후처리.

    (h, w) 2차원 텐서를 받아 (strips, grid)를 낸다. 두 CPU 함수와 같은 정의다(띠·칸 경계, 낮은 5 % 분위수, ref 중앙값 + _EPS,
    NaN·inf는 0, float64 계산, grid는 _EPS 아래로 내린 ref로 나눠 0..GRID_MAX로 자르고 소수 셋째 자리까지 반올림, strips는 0..1).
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
        d = torch.nan_to_num(disp.reshape(-1).double(), nan=0.0, posinf=0.0, neginf=0.0)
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
        img = np.array(img, dtype=np.uint8, order='C')  # 쓰기 가능한 연속 복사(읽기 전용 배열에서 torch 경고를 막는다)
        th, tw = input_size(img.shape[0], img.shape[1], self._short_side)
        with torch.inference_mode():
            x = torch.from_numpy(img).cuda().permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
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

    yaw는 선택이다. () -> (yaw_deg, last_look_ns) 또는 (yaw_deg, last_look_ns, moving: bool) 또는 None을 돌려주는 함수로,
    yaw_deg는 마우스 회전으로 센 몸 yaw(시계 방향 양수), last_look_ns는 마지막 시점 회전 시각, moving은 이동 키를 누르는 중인가다(2개짜리는 False).
    step()은 프레임을 받자마자(추론 전) 이것을 부르고, 던지면 None으로 보고 오류로 센다. yaw가 있고 프레임 앞 LOOK_SETTLE_MS 안에 회전이 없었으면
    그 프레임의 열 단서를 DepthRing에 넣고, 어느 쪽이든 링에서 엄폐·후퇴 신호를 뽑아 view와 같이 쓴다(cover_bearing_deg, cover_dist_rel, retreat_open_deg, retreat_open, depth_yaw_deg).
    yaw가 없으면 링 없이 지금 프레임만으로 cover를 내고 retreat_open_deg는 None이다.
    이동 계수(_move_ms)는 yaw가 있는 연속한 두 걸음 사이에서 앞 걸음이 moving이었으면 그 프레임 간격(1000 ms로 자름)을 더한다.
    """

    def __init__(self, source: FrameSource, bb: Blackboard, model: Any = None,
                 clock: Clock = default_clock, emit: Emit = null_emit, hz: float = 5.0,
                 strips: int = 16, hfov_deg: float = 107.5, event_hz: float = 2.0,
                 model_name: str = MODEL_NAME, short_side: int = SHORT_SIDE, grid: tuple = GRID,
                 fp16: bool = True, yaw: Optional[Callable[[], Any]] = None) -> None:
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
        self._ring = DepthRing()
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
            written = {'view': view, **cues_from_grid(cells), **self._cover(frame, cells, yaw)}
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
        """
        got = None
        if self._yaw is not None:
            try:
                got = self._yaw()
            except Exception as ex:
                self._fail(ex)
        if (not isinstance(got, (tuple, list)) or len(got) not in (2, 3) or not _num(got[0]) or not _num(got[1])):
            self._prev_moving = None
            return None
        if self._prev_moving:
            self._move_ms += min(1000.0, max(0.0, (t_ns - self._prev_t_ns) / 1e6))
        self._prev_moving = bool(got[2]) if len(got) == 3 else False
        self._prev_t_ns = t_ns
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
                best = None
                for angle, _open, tall in column_cues(cells, self._hfov_deg):
                    if tall >= COVER_MIN and (best is None or tall > best[1]):
                        best = (angle, tall)
                if best is not None:
                    out['cover_bearing_deg'] = round(best[0], 1)
                    out['cover_dist_rel'] = round(1.0 / best[1], 3)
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
