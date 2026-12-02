"""표지 기억(M4) 채점 도구. 게임 카드에 적은 색 범위로 화면에서 출구(바닥의 초록 판)와 단말기(청록 화면)를 찾고,
그 세계 좌표를 기억해 나중에 그쪽으로 가는 규칙을 실행 코드에 넣기 전에 기존 녹화와 정답 로그로 채점한다.

정답 로그는 이 모듈과 arena_geom 안에서만 읽는다. 에이전트(runtime)는 import하지 않는다.
세 부분이다.
1. 정답 시야: pitch_track(타임라인의 세로 시점 이동을 누적), target_truth(정답 자세에서 표지의 표본점이 화면에 보이는가).
   표지 면은 테두리까지 덮는 성긴 격자("보임", 재현율의 분모)와 촘촘한 격자("확실히 안 보임", 오탐을 세는 프레임)로 본다.
   둘 사이(성긴 격자로는 안 보이나 촘촘한 격자로는 보임)는 애매함으로 따로 세고 재현율 분모와 오탐 어디에도 넣지 않는다.
2. cues: 프레임마다 색 단서(freespace.make_signals의 'landmarks')를 정답 시야와 맞춰 재현율·오탐·방위·거리 오차를 낸다.
   min_area는 단서를 한 번만 계산하고 거른다(덩어리 하나만 고르고 넓이로 거르므로 min_area를 0으로 돌린 값을 나중에 거르면
   카드에서 min_area를 바꿔 돌린 것과 같다).
3. replay: 실행과 같은 규칙으로 프레임을 LandmarkMemory에 흘려 R1(출구를 본 뒤 단말기를 켤 때 표지가 있었나),
   R2(정답상 확실히 안 보이는 프레임의 오탐 관측. 회전 중·애매한 프레임은 뺀다), 표지 위치 오차, R3(단말기를 켠 뒤 표지를 향한 방위와 출구 선택)을 잰다.
   프레임은 마지막 시점 이동 뒤 150 ms가 지난 것만 쓰고(explore._fresh와 같다), 같은 종류의 단서가 연속 2장 이어질 때부터
   observe를 부른다. 자세는 추정 자세(pose_est의 보정된 값)이고 정답 자세는 채점에만 쓴다.
4. live: 실행이 끝난 세션 폴더를 M4 판정(10분 실행 5회 가운데 과제 완주 3회 이상)으로 채점한다. 과제 완주, 출구 방 진입,
   표지를 안 시점과 위치 오차, 오탐에서 생긴 표지, 돌아가기(goto) 시도를 타임라인 사건과 정답 로그로 잰다.

좌표는 아레나와 같다: x 오른쪽, z 앞, yaw·방위는 위에서 볼 때 시계 방향 도(0이 +z, 90이 +x). 화면 좌표 u는 오른쪽 +, v는 아래 +.
정렬(추정 좌표 -> 정답 좌표)은 loop_eval.score의 anchor 규약과 같다: 보정 전(raw) 추정의 첫 프레임 자세를 그 프레임의 정답 자세에 맞춘다.

실행: qa 폴더에서
  python -m agent.eval.landmark_eval cues <세션>:<정답> ... --card <카드 json 또는 게임 이름> [--step 3] [--min-area a,b,c] [--out 결과.json]
  python -m agent.eval.landmark_eval replay <세션>:<정답> ... --card ... [--update first,latest] [--step 1] [--out 결과.json]
  python -m agent.eval.landmark_eval live <세션>:<정답> ... --card ... [--limit-s 600] [--out 결과.json]
시험: python -m unittest agent.tests.test_landmark_eval
"""
from __future__ import annotations

import argparse
import bisect
import copy
import json
import math
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import cv2
import numpy as np

from agent.eval import arena_geom, map_eval, oracle_arena
from agent.eval.arena_geom import ArenaGeometry, door_open_times, list_session_frames, load_truth, match_poses
from agent.timeline.store import read_events

# ------------------------------------------------------------------ 상수

KINDS = ('exit', 'terminal')                 # 채점하는 표지 종류(카드의 perception.landmarks 이름과 같다)
DEFAULT_HEIGHT_M = {'exit': 0.0, 'terminal': 1.0}   # 카드에 height_m이 없을 때 시선이 만나는 수평면의 높이
PLATE_SIDE_M = 2.0                           # 출구 바닥 판 한 변
PLATE_GRID = 5                               # "보임" 판정용 표본점 격자(5 x 5, 판 끝·모서리 포함)
PLATE_GRID_DENSE = 21                        # "확실히 안 보임" 판정용 촘촘한 격자(21 x 21, 판 끝까지)
TERMINAL_CENTER_Y = 1.0                      # 단말기 화면 중심 높이(MapBuilder.cs:149)
TERMINAL_SCREEN_W_M = 0.9                    # 단말기 화면 가로(MapBuilder.cs:149의 Screen 크기 0.9 x 0.5 x 0.02)
TERMINAL_SCREEN_H_M = 0.5                    # 단말기 화면 세로
TERMINAL_GRID = (5, 3)                       # 화면 표본점 격자(가로 x 세로, 테두리 포함)
TERMINAL_GRID_DENSE = (13, 7)                # 화면 촘촘한 격자
TERMINAL_DEPTH_M = 0.6                       # 단말기 몸통 두께(ArenaGeometry.cs:15 TerminalDepth)
# 화면은 단말기 위치(terminal.pos = 벽 쪽 안쪽 면에서 TerminalDepth/2)에서 방 안쪽으로 TerminalDepth/2 + 0.01 나온 곳
# (MapBuilder.cs:149의 Screen 지역 위치 z = -TerminalDepth/2 - 0.01. 지역 -z가 방 안쪽이다: 146행의 회전 DirYaw(side)와
# ArenaGeometry.cs:38의 위치 center + Dir(side) * (InnerHalf - TerminalDepth/2)로 벽 쪽이 +Dir(side)다)
TERMINAL_SCREEN_OFFSET_M = TERMINAL_DEPTH_M / 2.0 + 0.01
PITCH_LIMIT_DEG = 80.0                       # 게임의 세로 시점 제한(PlayerController.cs:76 Mathf.Clamp(pitch + delta, -80, 80))
MOTION_MPS = 0.5                             # 정답상 판 중심까지 거리가 이 속도보다 빨리 줄면 다가감, 늘면 멀어짐
OCCLUSION_TOL_M = 0.3                        # 광선의 자유 거리가 점까지 거리 - 이 값 이상이면 가리지 않은 것
SETTLE_MS = 150.0                            # 마지막 시점 이동 뒤 이 시간이 지난 프레임만 쓴다(explore.settle_ms)
CONSECUTIVE = 2                              # 같은 종류의 단서가 연속 이만큼 이어질 때부터 observe한다
R1_MIN_FRAMES = 5                            # 정답상 보인 프레임이 이만큼은 돼야 "출구를 본 적이 있다"
GAP_FACTOR = 3.5                             # 프레임 간격 중앙값의 이 배수보다 벌어지면 시퀀스가 끊긴 것(cue_eval과 같다)
_NS = 1_000_000_000


# ------------------------------------------------------------------ 정답 시야: 시점 이동

def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _intents(events):
    """타임라인 사건에서 (t_ns, data)인 intent들."""
    for e in events:
        d = e.get('data')
        if e.get('kind') == 'intent' and isinstance(d, dict) and isinstance(e.get('t_ns'), int):
            yield e['t_ns'], d


def look_upd(card) -> float:
    """카드의 controls.look.units_per_degree(1도당 마우스 단위). 없거나 0 이하면 ValueError(Odometry.from_card와 같다).

    세로 시점 이동(dy)도 가로(dx)와 같은 값을 쓴다. 게임 코드가 가로·세로 모두 마우스 1단위당 0.1도다
    (PlayerController.cs:14 DegreesPerMouseUnit, 125~126행). 카드에는 가로 값만 적혀 있다."""
    look = card.control('look') or {}
    upd = look.get('units_per_degree')
    if not _is_num(upd) or upd <= 0:
        raise ValueError(f'카드 controls.look.units_per_degree가 없거나 0 이하: {upd!r}')
    return float(upd)


def pitch_track(events, units_per_degree):
    """타임라인의 intent 가운데 세로 시점 이동(kind='move'의 dy)을 누적해 [(t_ns, pitch_deg)](시각순)을 낸다. 아래가 +.

    dy는 skills.set_pitch가 보내는 마우스 단위(아래가 +)이고 1도당 units_per_degree 단위다. dy가 0인 이동은 건너뛴다.
    게임 코드로 확인된 사실(PlayerController.cs): 세로도 가로처럼 1단위당 0.1도(14, 125~126행), 시작 pitch는 0(22행),
    pitch는 +-80도로 제한된다(76행). 이동마다 누적 pitch를 +-80도로 자른다(게임은 프레임마다 자르지만 한 방향으로
    몰아 보낸 이동에서는 결과가 같다).
    """
    out = []
    pitch = 0.0
    for t, d in sorted(_intents(events), key=lambda r: r[0]):
        dy = d.get('dy')
        if d.get('kind') != 'move' or not _is_num(dy) or dy == 0:
            continue
        pitch = max(-PITCH_LIMIT_DEG, min(PITCH_LIMIT_DEG, pitch + dy / units_per_degree))
        out.append((t, pitch))
    return out


def pitch_at(track, t_ns) -> float:
    """시각 t_ns의 pitch(도, 아래 +). 그 시각 이전(같은 시각 포함)의 마지막 값이고, 첫 이동 전이면 0."""
    k = bisect.bisect_right(track, t_ns, key=lambda r: r[0])
    return track[k - 1][1] if k else 0.0


def look_times(events):
    """모든 move 의도(kind='move', dx=dy=0도 포함)의 시각 [t_ns](시각순).

    runtime/monitors.py 84~85행이 모든 move 의도에서 last_look_ns를 갱신하는 것과 같다(실행이 쓰는 150 ms 규칙을 그대로
    재현한다). 세로 이동도 화면을 바꾸므로 들어간다."""
    out = [t for t, d in _intents(events) if d.get('kind') == 'move']
    out.sort()
    return out


def settled(t_ns, look_ts, settle_ms=SETTLE_MS) -> bool:
    """프레임 시각 t_ns가 마지막 시점 이동(look_ts: 시각순)보다 settle_ms 뒤인가. 프레임보다 늦은 이동은 보지 않는다.

    explore._fresh의 `t_ns > looked_ns + settle_ms`와 같다(같은 시각이면 아직 아니다)."""
    k = bisect.bisect_right(look_ts, t_ns)
    return k == 0 or t_ns > look_ts[k - 1] + int(settle_ms * 1e6)


# ------------------------------------------------------------------ 정답 시야: 표지가 보이는가

def terminal_screen_frame(header):
    """단말기 화면의 {'center': (x, z), 'tangent': (tx, tz), 'orientation': 문자열} 또는 None(header에 단말기 위치가 없다).

    화면은 단말기가 놓인 벽과 나란하고 방 안쪽을 본다. 어느 벽인지는 terminal.pos와 그 방의 center의 차에서 알아낸다
    (차가 큰 축과 부호가 벽 쪽 Dir(side)다). 화면 중심은 pos에서 방 안쪽으로 TERMINAL_SCREEN_OFFSET_M 나온 곳이고,
    tangent는 화면의 가로 방향(벽을 따르는 방향)이다.
    orientation: 'wall'(벽을 알아냈다), 'no_wall_side0'(두 축의 차가 같다: 게임의 TerminalSide < 0 배치. MapBuilder.cs:146이
    Mathf.Max(0, side)로 side 0, 곧 Dir = +z로 돌린다), 'assumed_x_axis'(방 정보가 없어 pos 그대로, 화면이 x축과
    나란하다고 본 근사)."""
    term = header.get('terminal') or {}
    pos = term.get('pos')
    if not pos:
        return None
    px, pz = float(pos[0]), float(pos[2])
    room = next((r for r in header.get('rooms', []) if r.get('id') == term.get('room')), None)
    center = (room or {}).get('center')
    if not center:
        return {'center': (px, pz), 'tangent': (1.0, 0.0), 'orientation': 'assumed_x_axis'}
    dx, dz = px - float(center[0]), pz - float(center[2])
    if math.isclose(abs(dx), abs(dz), abs_tol=1e-6):
        ndx, ndz, ori = 0.0, 1.0, 'no_wall_side0'
    elif abs(dx) > abs(dz):
        ndx, ndz, ori = math.copysign(1.0, dx), 0.0, 'wall'
    else:
        ndx, ndz, ori = 0.0, math.copysign(1.0, dz), 'wall'
    off = TERMINAL_SCREEN_OFFSET_M
    return {'center': (px - ndx * off, pz - ndz * off), 'tangent': (abs(ndz), abs(ndx)), 'orientation': ori}


def target_samples(header, kind, dense=False):
    """(표본점 (n, 3) 배열 [x, 높이, z], 중심 표본점의 번호) 또는 None(header에 그 표지의 위치가 없다).

    표본점은 표지 면의 테두리와 모서리까지 덮는다(판 가장자리만 화면에 걸려도 표본점이 잡히게). dense가 거짓이면 "보임"
    판정용 성긴 격자, 참이면 "확실히 안 보임" 판정용 촘촘한 격자다. 성긴 격자의 점은 촘촘한 격자의 점 가운데 일부다.
    exit: header['exit']['pos'] 중심의 2 x 2 m 바닥 판(높이 0). 5 x 5 / 21 x 21(linspace(-1, 1, n)).
    terminal: terminal_screen_frame의 화면(가로 0.9 x 세로 0.5 m, 중심 높이 1.0 m의 세로 면). 가로 5 x 세로 3 / 13 x 7."""
    if kind not in KINDS:
        raise ValueError(f'알 수 없는 표지 종류: {kind!r}')
    pos = (header.get(kind) or {}).get('pos')
    if not pos:
        return None
    if kind == 'exit':
        cx, cz = float(pos[0]), float(pos[2])
        offs = np.linspace(-1.0, 1.0, PLATE_GRID_DENSE if dense else PLATE_GRID) * (PLATE_SIDE_M / 2.0)
        pts = [(cx + a, 0.0, cz + b) for b in offs for a in offs]
    else:
        screen = terminal_screen_frame(header)
        sx, sz = screen['center']
        tx, tz = screen['tangent']
        nh, nv = TERMINAL_GRID_DENSE if dense else TERMINAL_GRID
        hs = np.linspace(-0.5, 0.5, nh) * TERMINAL_SCREEN_W_M
        vs = np.linspace(-0.5, 0.5, nv) * TERMINAL_SCREEN_H_M
        pts = [(sx + a * tx, TERMINAL_CENTER_Y + b, sz + a * tz) for b in vs for a in hs]
    return np.array(pts, dtype=np.float64), len(pts) // 2


def _in_frustum(dx, dy, dz, yaw_deg, pitch_deg, hfov_deg, vfov_deg):
    """카메라 기준 상대 위치(세계 dx, 높이 차 dy, dz)가 시야 안인가(핀홀. 배열). project_to_plane과 같은 규약이다.

    카메라 좌표: 앞 = 수평 앞을 pitch만큼 숙인 방향, 오른쪽 = (cos yaw, -sin yaw)."""
    y, p = math.radians(yaw_deg), math.radians(pitch_deg)
    fwd = dx * math.sin(y) + dz * math.cos(y)
    right = dx * math.cos(y) - dz * math.sin(y)
    depth = fwd * math.cos(p) - dy * math.sin(p)
    up = fwd * math.sin(p) + dy * math.cos(p)
    th, tv = math.tan(math.radians(hfov_deg) / 2.0), math.tan(math.radians(vfov_deg) / 2.0)
    return (depth > 1e-9) & (np.abs(right) <= th * depth) & (np.abs(up) <= tv * depth)


def target_truth(geo, header, kind, x, z, yaw, pitch, t_ns, camera):
    """정답 자세(x, z, yaw 도, pitch 도 아래 +)에서 표지가 화면에 보이는가. header에 그 표지가 없으면 None.

    {'visible': 성긴 격자에서 보이는 표본점 수, 'n': 성긴 격자의 표본점 수, 'dist': 중심까지 수평 거리,
    'bearing': 중심의 방위(도, yaw 기준 오른쪽 +, (-180, 180]), 'in_view': 중심 표본점이 시야 안인가(가림은 따지지 않는다),
    'dense_visible': 촘촘한 격자에서 보이는 점 수, 'dense_n': 촘촘한 격자의 점 수}.
    "보임"(재현율의 분모)은 visible로, "확실히 안 보임"(오탐을 세는 프레임)은 dense_visible == 0으로 가른다.
    표본점은 눈높이(camera['eye_m'])의 카메라에서 본 방향이 시야(가로 hfov, 세로 vfov, pitch 반영) 안에 있고,
    arena_geom.cast로 쏜 그 방위의 자유 거리가 그 점까지의 수평 거리 - 0.3 m 이상이면 보이는 것이다(문은 t_ns 시각의 상태).
    """
    got = target_samples(header, kind)
    if got is None:
        return None
    pts, mid = got
    visible, inside, d, heading = _visible_mask(geo, pts, x, z, yaw, pitch, t_ns, camera)
    dense_pts, _ = target_samples(header, kind, dense=True)
    dense_visible = _visible_mask(geo, dense_pts, x, z, yaw, pitch, t_ns, camera)[0]
    return {'visible': int(visible.sum()), 'n': int(len(pts)), 'dist': float(d[mid]),
            'bearing': float(map_eval._wrap(float(heading[mid]) - yaw)), 'in_view': bool(inside[mid]),
            'dense_visible': int(dense_visible.sum()), 'dense_n': int(len(dense_pts))}


def _visible_mask(geo, pts, x, z, yaw, pitch, t_ns, camera):
    """표본점마다 (보이는가, 시야 안인가, 수평 거리, 방위 도). 모두 배열이다."""
    dx, dz = pts[:, 0] - x, pts[:, 2] - z
    dy = pts[:, 1] - float(camera['eye_m'])
    d = np.hypot(dx, dz)
    heading = np.degrees(np.arctan2(dx, dz))
    inside = _in_frustum(dx, dy, dz, yaw, pitch, camera['hfov_deg'], camera['vfov_deg'])
    free = geo.cast(x, z, heading, t_ns, far=max(30.0, float(d.max()) + 1.0))
    visible = inside & (free >= d - OCCLUSION_TOL_M) & (d > 1e-6)
    return visible, inside, d, heading


# ------------------------------------------------------------------ 방 그래프와 출구 선택

class RoomGraph:
    """header의 문(doors)으로 이은 방 그래프. 문이 닫혀 있는지는 따지지 않는다(길이 있느냐만 본다)."""

    def __init__(self, header):
        self._adj = {}
        for d in header.get('doors', []):
            pos = d.get('pos')
            if not pos:
                raise ValueError(f"header의 문 {d.get('id')!r}에 pos가 없습니다(출구 선택을 채점할 수 없다)")
            xz = (float(pos[0]), float(pos[2]))
            self._adj.setdefault(d['a'], []).append((d['b'], xz))
            self._adj.setdefault(d['b'], []).append((d['a'], xz))
        self._dist = {}

    def distances(self, goal):
        """{방: goal까지의 최소 문 수}(BFS). goal에 닿지 못하는 방은 없다."""
        if goal not in self._dist:
            dist = {goal: 0}
            q = deque([goal])
            while q:
                r = q.popleft()
                for other, _ in self._adj.get(r, ()):
                    if other not in dist:
                        dist[other] = dist[r] + 1
                        q.append(other)
            self._dist[goal] = dist
        return self._dist[goal]

    def next_rooms(self, room, goal):
        """room에서 goal로 가는 최단 경로의 다음 방들(최단 경로가 여럿이면 모두). 이미 goal이거나 닿지 못하면 빈 집합."""
        dist = self.distances(goal)
        if room not in dist or room == goal:
            return set()
        return {o for o, _ in self._adj.get(room, ()) if dist.get(o) == dist[room] - 1}

    def choose(self, room, x, z, heading_deg):
        """room에 붙은 문 가운데 (x, z)에서 문 위치를 향한 방위가 heading_deg에 가장 가까운 문 너머의 방. 문이 없으면 None."""
        best, best_diff = None, math.inf
        for other, (px, pz) in self._adj.get(room, ()):
            diff = abs(map_eval._wrap(math.degrees(math.atan2(px - x, pz - z)) - heading_deg))
            if diff < best_diff:
                best, best_diff = other, diff
        return best


# ------------------------------------------------------------------ 정답 로그와 프레임 읽기

class _TruthTrack:
    """정답 자세 열. 시각 t_ns의 (x, z, yaw)와 방을 낸다."""

    def __init__(self, track, rooms):
        self.t = np.array([r[0] for r in track], dtype=np.float64)
        self.x = np.array([r[1] for r in track], dtype=np.float64)
        self.z = np.array([r[2] for r in track], dtype=np.float64)
        self.yaw = np.degrees(np.unwrap(np.radians([r[3] for r in track])))
        self.rooms = rooms

    def at(self, t_ns):
        return (float(np.interp(t_ns, self.t, self.x)), float(np.interp(t_ns, self.t, self.z)),
                float(map_eval._wrap(float(np.interp(t_ns, self.t, self.yaw)))))

    def room_at(self, t_ns):
        k = int(np.searchsorted(self.t, t_ns, 'right')) - 1
        return self.rooms[min(max(k, 0), len(self.rooms) - 1)]


def load_truth_rooms(truth_path):
    """(header, track, events, rooms). track·events는 arena_geom.load_truth와 같고 rooms는 track과 같은 순서의 방 번호(없으면 None)."""
    header, track, events = load_truth(truth_path)
    rooms = [p.get('room') for p in oracle_arena.load(truth_path)[1]]
    return header, track, events, rooms


def _event_ns(header, events, name):
    """정답 사건 name이 처음 난 시각(ns). 없으면 None."""
    for e in events:
        if e.get('name') == name and 'qpc' in e:
            return oracle_arena.qpc_to_ns(e['qpc'], header)
    return None


def _read_rgb(path) -> Optional[np.ndarray]:
    buf = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size else None
    return None if img is None else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _make_signals(card, zero_min_area):
    """freespace.make_signals(card.data). zero_min_area이면 모든 표지의 min_area를 0으로 둔 사본을 쓴다."""
    from agent.perception import freespace
    data = copy.deepcopy(card.data)
    if zero_min_area:
        for spec in data['perception']['landmarks'].values():
            spec['min_area'] = 0.0
    return freespace.make_signals(data)


def _landmark_blobs(poses, signals, workers=6, chunk=48):
    """프레임마다 signals(image)['landmarks'](못 읽은 프레임은 None). 차례를 지킨다."""
    def work(fp):
        img = _read_rgb(fp.path)
        return None if img is None else (signals(img).get('landmarks') or {})

    out = []
    with ThreadPoolExecutor(workers) as ex:
        for i in range(0, len(poses), chunk):
            out.extend(ex.map(work, poses[i:i + chunk]))
    return out


def _card_kinds(card, header):
    """(채점할 종류들, {종류: 카드의 표지 규칙}). 카드에 규칙이 있고 header에 위치가 있는 종류만."""
    specs = card.landmarks()
    kinds = [k for k in KINDS if k in specs and (header.get(k) or {}).get('pos')]
    if not kinds:
        raise ValueError(f'카드의 perception.landmarks에 {"·".join(KINDS)}가 없거나 정답 header에 그 위치가 없습니다')
    return kinds, specs


def _height(specs, kind):
    h = specs[kind].get('height_m')
    return float(h) if _is_num(h) else DEFAULT_HEIGHT_M[kind]


def _timeline(session_dir):
    path = Path(session_dir) / 'timeline.jsonl'
    if not path.is_file():
        raise ValueError(f'timeline.jsonl이 없습니다: {path}')
    return read_events(str(path))


def _pct(values) -> dict:
    v = np.asarray(values, dtype=np.float64)
    return {'n': int(v.size), 'p50': float(np.percentile(v, 50)) if v.size else None,
            'p90': float(np.percentile(v, 90)) if v.size else None}


# ------------------------------------------------------------------ cues: 프레임 단위 단서 채점

@dataclass
class CueFrame:
    t_ns: int
    pose_ns: int
    x: float                    # 정답 자세
    z: float
    yaw: float
    pitch: float                # 정답 시각(pose_ns)의 pitch
    room: Optional[int]
    blobs: dict                 # {종류: {u, v, area, width}} min_area를 0으로 둔 단서
    truth: dict                 # {종류: target_truth 결과}


@dataclass
class CueData:
    name: str
    frames: list
    kinds: list
    specs: dict
    camera: dict
    heights: dict
    counts: dict = field(default_factory=dict)
    header: dict = field(default_factory=dict)       # 정답 header(단말기 화면 방향을 결과에 남기는 데 쓴다)


def collect_cue_frames(session_dir, truth_path, card, step=3, skip_turning=True,
                       lag_ns=arena_geom.FRAME_LAG_NS) -> CueData:
    """세션의 프레임(step개마다 하나)에 색 단서를 계산하고 정답 시야를 맞춘다. 단서는 min_area를 0으로 두고 계산한다.

    skip_turning이면 정답상 회전 중인 프레임(match_poses의 turning)은 뺀다(cue_eval과 같다. 정답 자세가 프레임과 어긋난다).
    pitch는 타임라인의 세로 시점 이동을 정답 시각(프레임 시각 - 30 ms)에서 읽는다. timeline.jsonl이 없으면 ValueError."""
    header, track, events, rooms = load_truth_rooms(truth_path)
    kinds, specs = _card_kinds(card, header)
    cam = card.camera()
    pt = pitch_track(_timeline(session_dir), look_upd(card))
    geo = ArenaGeometry(header, door_open_times(header, events))
    truth = _TruthTrack(track, rooms)

    listed = list_session_frames(session_dir)[::max(1, step)]
    poses = match_poses(listed, track, lag_ns)
    used = [fp for fp in poses if not (skip_turning and fp.turning)]
    blobs = _landmark_blobs(used, _make_signals(card, True))
    frames = []
    for fp, b in zip(used, blobs):
        if b is None:
            continue
        pitch = pitch_at(pt, fp.pose_ns)
        frames.append(CueFrame(
            fp.t_ns, fp.pose_ns, fp.x, fp.z, fp.yaw, pitch, truth.room_at(fp.pose_ns), b,
            {k: target_truth(geo, header, k, fp.x, fp.z, fp.yaw, pitch, fp.pose_ns, cam) for k in kinds}))
    counts = {'listed': len(listed), 'out_of_track': len(listed) - len(poses),
              'turning_excluded': len(poses) - len(used), 'unreadable': len(used) - len(frames), 'used': len(frames)}
    return CueData(f'{Path(session_dir).parent.name}/{Path(session_dir).name}', frames, kinds, specs, cam,
                   {k: _height(specs, k) for k in kinds}, counts, header)


def _gap_s(t_s) -> float:
    """시퀀스가 끊겼다고 보는 시간 간격(s). 프레임 간격 중앙값의 3.5배(cue_eval.seq_gap과 같다). 프레임이 둘 미만이면 0.35."""
    t = np.asarray(t_s, dtype=np.float64)
    return float(np.median(np.diff(t))) * GAP_FACTOR if len(t) >= 2 else 0.35


def _frame_dt(t_s) -> np.ndarray:
    """프레임마다 대표하는 시간(s). 다음 프레임까지의 간격이되 끊김 문턱을 넘지 않는다. 마지막은 간격 중앙값."""
    t = np.asarray(t_s, dtype=np.float64)
    if len(t) == 0:
        return np.zeros(0)
    if len(t) == 1:
        return np.array([0.35 / GAP_FACTOR])
    return np.append(np.minimum(np.diff(t), _gap_s(t)), float(np.median(np.diff(t))))


def count_runs(flags, t_s, min_len=CONSECUTIVE) -> int:
    """flags(참 = 해당 프레임)가 min_len장 이상 이어진 묶음의 수. 프레임 시간(t_s)이 끊김 문턱보다 벌어지면 이어진 것이 아니다."""
    gap = _gap_s(t_s)
    run = n = 0
    for i, f in enumerate(flags):
        if i > 0 and t_s[i] - t_s[i - 1] > gap:
            run = 0
        run = run + 1 if f else 0
        if run == min_len:
            n += 1
    return n


def _need(kind, min_visible) -> int:
    """정답상 보인다고 치는 최소 표본점 수(단말기는 화면이 작아 2까지만 요구한다)."""
    return min(min_visible, 2) if kind == 'terminal' else min_visible


def _frame_state(tr, need, max_dist_m):
    """정답 시야 결과 tr의 (보임, 확실히 안 보임, 애매함).

    보임: 성긴 격자의 보이는 점 >= need이고 중심 거리 <= max_dist_m. 확실히 안 보임: 촘촘한 격자에서 보이는 점이 0.
    애매함: 성긴 격자에서 need 미만인데 촘촘한 격자에서는 보이는 점이 있다(판 가장자리만 걸린 경우 등). 재현율의 분모와
    오탐 어느 쪽에도 넣지 않는다."""
    seen = tr['visible'] >= need and tr['dist'] <= max_dist_m
    return seen, tr['dense_visible'] == 0, tr['visible'] < need and tr['dense_visible'] > 0


def _dist_rates(dists, pose_s, gap_s):
    """프레임마다 정답상 중심까지 거리의 변화율(m/s). 앞뒤 프레임(시간 간격이 gap_s 이내인 것)의 차이로 구한다.

    한쪽 이웃만 있으면 그쪽과의 차이, 둘 다 없으면 None."""
    n = len(dists)
    out = []
    for i in range(n):
        lo = i - 1 if i > 0 and pose_s[i] - pose_s[i - 1] <= gap_s else i
        hi = i + 1 if i + 1 < n and pose_s[i + 1] - pose_s[i] <= gap_s else i
        out.append(None if lo == hi else (dists[hi] - dists[lo]) / (pose_s[hi] - pose_s[lo]))
    return out


def _motion(rate):
    """변화율 -> 'approach'(거리가 MOTION_MPS보다 빨리 준다) | 'away'(그보다 빨리 는다) | 'still' | None(모름)."""
    if rate is None:
        return None
    return 'approach' if rate < -MOTION_MPS else 'away' if rate > MOTION_MPS else 'still'


MOTIONS = ('approach', 'still', 'away')


def _motion_summary(signed_by_motion) -> dict:
    """{움직임: {'n', 'p50'(오차 절댓값의 중앙값), 'signed_p50'(부호 있는 오차의 중앙값)}}."""
    out = {}
    for m in MOTIONS:
        s = np.asarray(signed_by_motion[m], dtype=np.float64)
        out[m] = {'n': int(s.size), 'p50': float(np.median(np.abs(s))) if s.size else None,
                  'signed_p50': float(np.median(s)) if s.size else None}
    return out


def _tally_kind(data, kind, min_visible, max_dist_m, min_area, t_s, dt):
    from agent.world.landmarks import project_to_plane
    cam = data.camera
    mn = float(data.specs[kind].get('min_area', 0.0)) if min_area is None else float(min_area)
    need = _need(kind, min_visible)
    th = math.tan(math.radians(cam['hfov_deg']) / 2.0)
    pos_n = pos_hit = false_frames = ambiguous = unproj = bearing_fallback = motion_unknown = 0
    false_flags, none_dt = [], 0.0
    bearing, dist, signed = [], [], []
    by_motion = {m: [] for m in MOTIONS}
    rooms = {}
    rates = None
    if kind == 'exit':
        rates = _dist_rates([f.truth[kind]['dist'] for f in data.frames], [f.pose_ns / 1e9 for f in data.frames],
                            _gap_s(t_s))
    for i, (f, sec) in enumerate(zip(data.frames, dt)):
        tr = f.truth[kind]
        blob = f.blobs.get(kind)
        hit = blob is not None and blob['area'] >= mn
        seen, none, amb = _frame_state(tr, need, max_dist_m)
        row = rooms.setdefault('none' if f.room is None else str(f.room), {'frames': 0, 'hit': 0, 'truth_visible': 0})
        row['frames'] += 1
        row['hit'] += int(hit)
        row['truth_visible'] += int(seen)
        false_flags.append(bool(none and hit))
        false_frames += int(none and hit)
        ambiguous += int(amb)
        none_dt += float(sec) if none else 0.0
        if seen:
            pos_n += 1
            pos_hit += int(hit)
        if not (seen and hit):
            continue
        got = project_to_plane(f.x, f.z, f.yaw, blob['u'], blob['v'], f.pitch, cam['hfov_deg'], cam['vfov_deg'],
                               cam['eye_m'], data.heights[kind])
        if kind == 'exit':
            if got is None:
                unproj += 1
                continue
            est = map_eval._wrap(got[3] - f.yaw)
            dist.append(abs(got[2] - tr['dist']))
            signed.append(got[2] - tr['dist'])
            m = _motion(rates[i])
            if m is None:
                motion_unknown += 1
            else:
                by_motion[m].append(got[2] - tr['dist'])
        elif got is None:                      # 시선이 그 높이의 면과 만나지 않는다: 근사식으로 내려간다
            bearing_fallback += 1
            est = math.degrees(math.atan(blob['u'] * th))
        else:
            est = map_eval._wrap(got[3] - f.yaw)
        bearing.append(abs(map_eval._wrap(est - tr['bearing'])))
    events = count_runs(false_flags, t_s)
    neg_min, all_min = none_dt / 60.0, float(np.sum(dt)) / 60.0
    d50 = _pct(dist)
    screen = terminal_screen_frame(data.header) if kind == 'terminal' else None
    return {'min_area': mn,
            'recall': {'hit': pos_hit, 'n': pos_n, 'ratio': pos_hit / pos_n if pos_n else None},
            'false_frames': false_frames, 'ambiguous': ambiguous,
            'false_events': {'n': events, 'negative_min': neg_min, 'total_min': all_min,
                             'per_min': events / neg_min if neg_min > 0 else None,
                             'per_min_all': events / all_min if all_min > 0 else None},
            'bearing_err_deg': _pct(bearing),
            'dist_err_m': {**d50, 'bias_p50': float(np.median(signed)) if signed else None,
                           'by_motion': _motion_summary(by_motion), 'motion_unknown': motion_unknown}
            if kind == 'exit' else None,
            'unprojectable': unproj, 'bearing_fallback': bearing_fallback,
            'screen_orientation': screen['orientation'] if screen else None, 'by_room': rooms,
            'raw': {'bearing': bearing, 'dist': dist, 'dist_signed': signed, 'dist_by_motion': by_motion}}


def tally_cues(data, min_visible=3, max_dist_m=10.0, min_area=None) -> dict:
    """collect_cue_frames의 결과를 채점한다. {'session', 'counts', 'kinds': {종류: {...}}}.

    min_area가 None이면 카드의 값(종류마다), 숫자면 모든 종류에 그 값으로 단서를 거른다(넓이 >= min_area).
    정답상 보이는 프레임: 성긴 격자의 보이는 표본점 >= min_visible(단말기는 >= 2)이고 중심 거리 <= max_dist_m.
    false_frames: "확실히 안 보임"(촘촘한 격자에서 보이는 점이 0)인데 단서가 난 프레임. false_events는 그런 프레임이 연속 2장
    이상인 묶음의 수이고 분당 값은 확실히 안 보이는 시간(per_min)과 전체 시간(per_min_all) 두 가지로 낸다.
    ambiguous: 성긴 격자에서 min_visible 미만인데 촘촘한 격자에서는 보이는 프레임의 수. 재현율의 분모에도 오탐에도 넣지 않는다.
    bearing_err_deg: 단서 화면 위치의 방위 - 정답 중심 방위(정답 자세에서 yaw 기준)의 절댓값. 둘 다 project_to_plane의
    heading이다(단말기는 그 높이의 면과 만나지 않으면 atan(u·tan(hfov/2))로 내려가고 그 수를 bearing_fallback으로 센다).
    dist_err_m은 출구만(project_to_plane의 거리 - 정답 거리). by_motion은 그 프레임 앞뒤 프레임 기준 정답상 판 중심까지
    거리가 -0.5 m/s보다 빨리 줄면 approach, +0.5 m/s보다 빨리 늘면 away, 그 사이는 still이다(이웃이 없어 모르는
    프레임은 motion_unknown). screen_orientation은 단말기 화면 방향을 어떻게 정했는지(terminal_screen_frame).
    raw는 합칠 때 쓰는 값이다."""
    t_s = np.array([f.t_ns / 1e9 for f in data.frames])
    dt = _frame_dt(t_s)
    return {'session': data.name, 'counts': data.counts,
            'kinds': {k: _tally_kind(data, k, min_visible, max_dist_m, min_area, t_s, dt) for k in data.kinds}}


def score_cues(session_dir, truth_path, card, step=3, min_visible=3, max_dist_m=10.0, min_area=None) -> dict:
    """세션 하나의 프레임 단위 단서 채점(collect_cue_frames + tally_cues)."""
    data = collect_cue_frames(session_dir, truth_path, card, step)
    return {'step': step, 'min_visible': min_visible, 'max_dist_m': max_dist_m,
            **tally_cues(data, min_visible, max_dist_m, min_area)}


def _median_of(values):
    v = [x for x in values if x is not None]
    return float(np.median(v)) if v else None


def _pool_errors(parts, key, raw_key):
    """세션별 오차 목록을 합친다: 세션별 p50들의 중앙값, 전체 p50·p90, 개수."""
    raw = [v for p in parts for v in p['raw'][raw_key]]
    allp = _pct(raw)
    return {'n': allp['n'], 'p50_of_session_p50': _median_of([p[key]['p50'] for p in parts if p.get(key)]),
            'p50_all': allp['p50'], 'p90_all': allp['p90']}


def pool_cues(results) -> dict:
    """tally_cues 결과들(세션별)을 합친다. 비율은 분자·분모를 더해 내고, 오차는 세션별 중앙값들의 중앙값과 전체 p50·p90을 낸다."""
    out = {}
    for kind in sorted({k for r in results for k in r['kinds']}):
        parts = [r['kinds'][kind] for r in results if kind in r['kinds']]
        hit, n = sum(p['recall']['hit'] for p in parts), sum(p['recall']['n'] for p in parts)
        ev = sum(p['false_events']['n'] for p in parts)
        neg = sum(p['false_events']['negative_min'] for p in parts)
        tot = sum(p['false_events']['total_min'] for p in parts)
        rooms = {}
        for p in parts:
            for room, row in p['by_room'].items():
                acc = rooms.setdefault(room, {'frames': 0, 'hit': 0, 'truth_visible': 0})
                for k2 in acc:
                    acc[k2] += row[k2]
        dist = _pool_errors([p for p in parts if p['dist_err_m']], 'dist_err_m', 'dist') if kind == 'exit' else None
        if dist is not None:
            sg = [v for p in parts for v in p['raw']['dist_signed']]
            dist['bias_p50_all'] = float(np.median(sg)) if sg else None
            dist['bias_p50_of_session'] = _median_of([p['dist_err_m']['bias_p50'] for p in parts if p['dist_err_m']])
            dist['by_motion'] = _motion_summary({m: [v for p in parts for v in p['raw']['dist_by_motion'][m]]
                                                 for m in MOTIONS})
            dist['motion_unknown'] = sum(p['dist_err_m']['motion_unknown'] for p in parts)
        orient = {}
        for p in parts:
            if p['screen_orientation']:
                orient[p['screen_orientation']] = orient.get(p['screen_orientation'], 0) + 1
        out[kind] = {'sessions': len(parts), 'recall': {'hit': hit, 'n': n, 'ratio': hit / n if n else None},
                     'false_frames': sum(p['false_frames'] for p in parts),
                     'ambiguous': sum(p['ambiguous'] for p in parts),
                     'false_events': {'n': ev, 'negative_min': neg, 'total_min': tot,
                                      'per_min': ev / neg if neg > 0 else None, 'per_min_all': ev / tot if tot > 0 else None},
                     'bearing_err_deg': _pool_errors(parts, 'bearing_err_deg', 'bearing'),
                     'dist_err_m': dist, 'unprojectable': sum(p['unprojectable'] for p in parts),
                     'bearing_fallback': sum(p['bearing_fallback'] for p in parts),
                     'screen_orientation': orient or None, 'by_room': rooms}
    return out


# ------------------------------------------------------------------ replay: 표지 기억 재생

@dataclass
class ReplayFrame:
    t_ns: int
    pose_ns: int
    x: float                    # 정답 자세(채점에만 쓴다)
    z: float
    yaw: float
    turning: bool               # 정답상 회전 중
    est: tuple                  # 추정 자세 (x, z, yaw), pose_est의 보정된 값을 프레임 시각에 보간
    pitch: float                # 프레임 시각까지 보낸 세로 시점 이동(실행이 아는 값)
    settled: bool               # 마지막 시점 이동 뒤 150 ms가 지났다
    blobs: dict                 # 카드 그대로의 색 단서 {종류: {u, v, area, width}}
    room: Optional[int]
    truth: dict                 # {종류: target_truth 결과(정답 시각 pitch)}


@dataclass
class ReplayData:
    name: str
    header: dict
    frames: list
    kinds: list
    specs: dict
    camera: dict
    heights: dict
    t_on: Optional[int]
    t_done: Optional[int]
    truth: _TruthTrack
    est_t: list
    est: list
    anchor: dict                # {'raw0': (x, z, yaw), 'truth0': (x, z, yaw)}
    counts: dict = field(default_factory=dict)


def collect_replay_frames(session_dir, truth_path, card, step=1, lag_ns=arena_geom.FRAME_LAG_NS) -> ReplayData:
    """재생에 쓸 프레임(step개마다 하나)을 모은다. 정답 로그에 덮이고 pose_est 범위 안인 프레임만 쓴다.

    timeline.jsonl이나 pose_est가 없거나 쓸 프레임이 없으면 ValueError."""
    from agent.eval import loop_eval
    header, track, events, rooms = load_truth_rooms(truth_path)
    kinds, specs = _card_kinds(card, header)
    cam = card.camera()
    tevents = _timeline(session_dir)
    est = map_eval.live_track(tevents)
    raw = map_eval.live_track(tevents, raw=True)
    if not est:
        raise ValueError(f'timeline.jsonl에 pose_est가 없습니다: {session_dir}')
    pt = pitch_track(tevents, look_upd(card))
    looks = look_times(tevents)
    geo = ArenaGeometry(header, door_open_times(header, events))
    truth = _TruthTrack(track, rooms)

    est_t = [p[0] for p in est]
    listed = list_session_frames(session_dir)[::max(1, step)]
    aligned = match_poses(listed, track, lag_ns)
    poses = [fp for fp in aligned if est_t[0] <= fp.t_ns <= est_t[-1]]
    if not poses:
        raise ValueError(f'정답과 pose_est가 모두 덮는 프레임이 없습니다: {session_dir}')
    blobs = _landmark_blobs(poses, _make_signals(card, False))
    frames = []
    for fp, b in zip(poses, blobs):
        if b is None:
            continue
        ptruth = pitch_at(pt, fp.pose_ns)
        frames.append(ReplayFrame(
            fp.t_ns, fp.pose_ns, fp.x, fp.z, fp.yaw, fp.turning, loop_eval._lerp_pose(est_t, est, fp.t_ns),
            pitch_at(pt, fp.t_ns), settled(fp.t_ns, looks), b, truth.room_at(fp.pose_ns),
            {k: target_truth(geo, header, k, fp.x, fp.z, fp.yaw, ptruth, fp.pose_ns, cam) for k in kinds}))
    if not frames:
        raise ValueError(f'읽을 수 있는 프레임이 없습니다: {session_dir}')
    first = poses[0]
    raw0 = loop_eval._lerp_pose(est_t, raw, first.t_ns)
    t_on = _event_ns(header, events, 'terminal_on')
    t_done = _event_ns(header, events, 'task_complete')
    counts = {'listed': len(listed), 'out_of_range': len(listed) - len(poses), 'unreadable': len(poses) - len(frames),
              'used': len(frames), 'settled': sum(1 for f in frames if f.settled),
              'unsettled': sum(1 for f in frames if not f.settled)}
    return ReplayData(f'{Path(session_dir).parent.name}/{Path(session_dir).name}', header, frames, kinds, specs, cam,
                      {k: _height(specs, k) for k in kinds}, t_on, t_done, truth, est_t, est,
                      {'raw0': raw0, 'truth0': (first.x, first.z, first.yaw)}, counts)


def _align_point(anchor, x, z):
    """추정 좌표계의 점을 정답 좌표계로 옮긴다(loop_eval.score의 align과 같다: raw 첫 자세 기준)."""
    raw0, truth0 = anchor['raw0'], anchor['truth0']
    dx, dz = map_eval._rot(x - raw0[0], z - raw0[1], truth0[2] - raw0[2])
    return truth0[0] + dx, truth0[1] + dz


def _body_vector(x, z, yaw_deg, tx, tz):
    """(x, z)에서 (tx, tz)로 가는 벡터를 yaw 기준 (오른쪽, 앞)으로 돌린다."""
    dx, dz = tx - x, tz - z
    y = math.radians(yaw_deg)
    return dx * math.cos(y) - dz * math.sin(y), dx * math.sin(y) + dz * math.cos(y)


def _snapshot(lm):
    return None if lm is None else {'x': lm.x, 'z': lm.z, 'dist': lm.dist, 'frames': lm.frames, 'episodes': lm.episodes}


def run_memory(data, config, min_visible=3, max_dist_m=10.0) -> dict:
    """모은 프레임을 LandmarkMemory(config)에 차례로 흘려 R1·R2·표지 위치 오차·R3를 낸다.

    프레임 규칙: 마지막 시점 이동 뒤 150 ms가 안 지난 프레임은 건너뛴다(연속 횟수를 올리지도 지우지도 않는다).
    쓰는 프레임에서 종류의 단서가 없으면 연속 횟수는 0, 있으면 +1이고 2 이상이면 project_to_plane(추정 자세, 프레임
    시각까지의 pitch)으로 표지 위치를 구해 observe한다(못 구하면 건너뛰고 unprojectable로 센다).
    R1은 단말기를 켠 시각(정답의 terminal_on), R3는 그 뒤 task_complete(없으면 마지막 프레임)까지다.
    정답상 회전 중인 프레임은 R1·R3에서 뺀다(추정 시각과 정답 시각이 어긋난다).
    R2의 오탐 관측은 정답상 "확실히 안 보임"(촘촘한 격자에서 보이는 점 0)인 프레임의 관측만 센다. 정답상 회전 중인
    프레임의 관측(turning_excluded)과 애매한 프레임(성긴 격자 min_visible 미만인데 촘촘한 격자에서는 보임)의
    관측(ambiguous)은 기억에는 넣되 오탐 집계에서 따로 센다."""
    from agent.world.landmarks import LandmarkMemory, project_to_plane
    mem = LandmarkMemory(config)
    cam, header = data.camera, data.header
    exit_info = header.get('exit') or {}
    exit_room = exit_info.get('room')
    ex, ez = (float(exit_info['pos'][0]), float(exit_info['pos'][2])) if 'exit' in data.kinds else (None, None)
    graph = RoomGraph(header)
    t_on = data.t_on
    t_end = data.t_done if data.t_done is not None and (t_on is None or data.t_done >= t_on) else None

    streak = {k: 0 for k in data.kinds}
    need = {k: _need(k, min_visible) for k in data.kinds}
    obs = {k: {'n': 0, 'false_obs': 0, 'false_set_position': 0, 'unprojectable': 0, 'ambiguous': 0,
               'turning_excluded': 0, 'status': {'new': 0, 'moved': 0, 'seen': 0}} for k in data.kinds}
    # 지금 표지 위치를 마지막으로 정한 관측이 정답상 확실히 안 보이는 프레임이었나(True/False, 회전 중·애매한 프레임이면 None)
    set_by_false = {k: None for k in data.kinds}
    visible_before_on = 0
    snap = None
    r3 = {'frames': 0, 'turning_excluded': 0, 'no_landmark': 0, 'errs': [],
          'choice': {'n': 0, 'agree_n': 0, 'ceiling_n': 0, 'excluded_doorway': 0, 'excluded_exit_room': 0,
                     'excluded_no_path': 0}}

    def take_snapshot():
        lm = mem.best('exit', t_on) if 'exit' in data.kinds else None
        return {'lm': _snapshot(lm), 'from_false': set_by_false.get('exit')}

    for f in data.frames:
        if t_on is not None and snap is None and f.t_ns > t_on:
            snap = take_snapshot()
        if f.settled:
            for kind in data.kinds:
                blob = f.blobs.get(kind)
                if blob is None:
                    streak[kind] = 0
                    continue
                streak[kind] += 1
                if streak[kind] < CONSECUTIVE:
                    continue
                got = project_to_plane(f.est[0], f.est[1], f.est[2], blob['u'], blob['v'], f.pitch, cam['hfov_deg'],
                                       cam['vfov_deg'], cam['eye_m'], data.heights[kind])
                if got is None:
                    obs[kind]['unprojectable'] += 1
                    continue
                _, status = mem.observe(kind, f.t_ns, got[0], got[1], got[2])
                o = obs[kind]
                o['n'] += 1
                o['status'][status] += 1
                # 오탐 집계: 회전 중 프레임(정답 자세가 어긋난다)과 애매한 프레임(성긴 격자 min_visible 미만, 촘촘한
                # 격자에서는 보임)은 오탐도 정상도 아닌 모름(None)이다. 기억에는 이미 넣었다(실행은 정답을 모른다).
                _, none, amb = _frame_state(f.truth[kind], need[kind], math.inf)
                if f.turning:
                    false = None
                    o['turning_excluded'] += 1
                elif amb:
                    false = None
                    o['ambiguous'] += 1
                else:
                    false = bool(none)
                o['false_obs'] += int(false is True)
                if status != 'seen':
                    o['false_set_position'] += int(false is True)
                    set_by_false[kind] = false
        if 'exit' not in data.kinds or f.turning:
            if f.turning and t_on is not None and t_on <= f.t_ns and (t_end is None or f.t_ns <= t_end):
                r3['turning_excluded'] += 1
            continue
        tr = f.truth['exit']
        if t_on is not None and f.t_ns < t_on and tr['visible'] >= min_visible and tr['dist'] <= max_dist_m:
            visible_before_on += 1
        if t_on is None or f.t_ns < t_on or (t_end is not None and f.t_ns > t_end):
            continue
        r3['frames'] += 1
        lm = mem.best('exit', f.t_ns)
        if lm is None:
            r3['no_landmark'] += 1
            continue
        est_rel = map_eval._wrap(math.degrees(math.atan2(lm.x - f.est[0], lm.z - f.est[1])) - f.est[2])
        true_abs = math.degrees(math.atan2(ex - f.x, ez - f.z))
        r3['errs'].append(abs(map_eval._wrap(est_rel - map_eval._wrap(true_abs - f.yaw))))
        ch = r3['choice']
        if f.room is None:
            ch['excluded_doorway'] += 1
        elif f.room == exit_room:
            ch['excluded_exit_room'] += 1
        else:
            ok = graph.next_rooms(f.room, exit_room)
            if not ok:
                ch['excluded_no_path'] += 1
                continue
            ch['n'] += 1
            ch['agree_n'] += int(graph.choose(f.room, f.x, f.z, f.yaw + est_rel) in ok)
            ch['ceiling_n'] += int(graph.choose(f.room, f.x, f.z, true_abs) in ok)
    if t_on is not None and snap is None:
        snap = take_snapshot()

    res = {'update': config.update, 'confirm_frames': config.confirm_frames, 'frames': data.counts,
           'terminal_on': t_on is not None, 'task_complete': data.t_done is not None,
           'observations': obs,
           'R2': {k: {'obs': o['n'], 'false_obs': o['false_obs'], 'false_set_position': o['false_set_position'],
                      'ambiguous': o['ambiguous'], 'turning_excluded': o['turning_excluded'],
                      'ever_set_by_false': o['false_set_position'] > 0, 'final_set_by_false': set_by_false[k]}
                  for k, o in obs.items()},
           'screen_orientation': (terminal_screen_frame(header) or {}).get('orientation') if 'terminal' in data.kinds
           else None,
           'R1': None, 'landmark_err_m': None, 'R3': None,
           'final': {k: _snapshot(mem.get(k)) for k in data.kinds}}
    if 'exit' in data.kinds and t_on is not None:
        lm = snap['lm']
        res['R1'] = {'exit_visible_frames': visible_before_on, 'seen': visible_before_on >= R1_MIN_FRAMES,
                     'landmark_at_on': lm is not None, 'set_by_false': snap['from_false'] if lm else None}
        if lm is not None:
            res['landmark_err_m'] = _landmark_err(data, lm, t_on, ex, ez)
        ch = r3['choice']
        res['R3'] = {'frames': r3['frames'], 'turning_excluded': r3['turning_excluded'],
                     'no_landmark': r3['no_landmark'], 'bearing_err_deg': _pct(r3['errs']),
                     'exit_choice': {**ch, 'agree': ch['agree_n'] / ch['n'] if ch['n'] else None,
                                     'ceiling': ch['ceiling_n'] / ch['n'] if ch['n'] else None}}
    res['raw'] = {'r3_bearing': r3['errs']}
    return res


def _landmark_err(data, lm, t_on, ex, ez):
    """terminal_on 시각의 출구 표지 오차. abs_m: 정답 좌표계로 옮긴 표지와 정답 출구의 거리. rel_*: 그 시각 추정 자세에서
    표지까지의 벡터와 정답 자세에서 정답 출구까지의 벡터(각자 yaw 기준 (오른쪽, 앞))의 차."""
    ax, az = _align_point(data.anchor, lm['x'], lm['z'])
    out = {'abs_m': math.hypot(ax - ex, az - ez), 'rel_m': None, 'rel_right_m': None, 'rel_fwd_m': None,
           'landmark_frames': lm['frames']}
    if data.est_t[0] <= t_on <= data.est_t[-1]:
        from agent.eval import loop_eval
        px, pz, pyaw = loop_eval._lerp_pose(data.est_t, data.est, t_on)
        er, ef = _body_vector(px, pz, pyaw, lm['x'], lm['z'])
        tx, tz, tyaw = data.truth.at(t_on)
        tr_, tf = _body_vector(tx, tz, tyaw, ex, ez)
        out.update({'rel_m': math.hypot(er - tr_, ef - tf), 'rel_right_m': er - tr_, 'rel_fwd_m': ef - tf})
    return out


def replay_memory(session_dir, truth_path, card, config, step=1) -> dict:
    """세션 하나를 표지 기억에 재생해 채점한다(collect_replay_frames + run_memory)."""
    return run_memory(collect_replay_frames(session_dir, truth_path, card, step), config)


def pool_replay(results) -> dict:
    """같은 update의 세션별 run_memory 결과들을 합친다. 비율은 분자·분모를 더하고, 오차는 세션별 값의 중앙값과 전체 p50·p90."""
    r1 = [r['R1'] for r in results if r.get('R1')]
    seen = [x for x in r1 if x['seen']]
    errs = [r['landmark_err_m'] for r in results if r.get('landmark_err_m')]
    r3 = [r['R3'] for r in results if r.get('R3')]
    raw = [v for r in results for v in r['raw']['r3_bearing']]
    ch = {k: sum(x['exit_choice'][k] for x in r3) for k in
          ('n', 'agree_n', 'ceiling_n', 'excluded_doorway', 'excluded_exit_room', 'excluded_no_path')}
    r2 = {}
    for kind in sorted({k for r in results for k in r['R2']}):
        parts = [r['R2'][kind] for r in results if kind in r['R2']]
        r2[kind] = {'obs': sum(p['obs'] for p in parts), 'false_obs': sum(p['false_obs'] for p in parts),
                    'false_set_position': sum(p['false_set_position'] for p in parts),
                    'ambiguous': sum(p['ambiguous'] for p in parts),
                    'turning_excluded': sum(p['turning_excluded'] for p in parts),
                    'sessions_set_by_false': sum(1 for p in parts if p['ever_set_by_false'])}
    allp = _pct(raw)
    rel = [e['rel_m'] for e in errs if e['rel_m'] is not None]
    return {'sessions': len(results),
            'R1': {'with_terminal_on': len(r1), 'exit_seen': len(seen),
                   'landmark_given_seen': sum(1 for x in seen if x['landmark_at_on'])},
            'R2': r2,
            'landmark_err_m': {'n': len(errs), 'abs_median': _median_of([e['abs_m'] for e in errs]),
                               'abs_max': max((e['abs_m'] for e in errs), default=None),
                               'rel_median': _median_of(rel), 'rel_max': max(rel, default=None)},
            'R3': {'frames': sum(x['frames'] for x in r3), 'no_landmark': sum(x['no_landmark'] for x in r3),
                   'bearing_err_deg': {'n': allp['n'], 'p50_of_session_p50': _median_of(
                       [x['bearing_err_deg']['p50'] for x in r3]), 'p50_all': allp['p50'], 'p90_all': allp['p90']},
                   'exit_choice': {**ch, 'agree': ch['agree_n'] / ch['n'] if ch['n'] else None,
                                   'ceiling': ch['ceiling_n'] / ch['n'] if ch['n'] else None}}}


# ------------------------------------------------------------------ live: 실행이 끝난 세션 채점

GATE_MIN_RUNS = 5                            # M4 게이트: 유효 실행이 이만큼은 있어야 하고
GATE_MIN_COMPLETED = 3                       # 그 가운데 과제 완주가 이만큼 이상이어야 통과한다
EXIT_ENTRY_WITHIN_S = 15.0                   # 출구 방에 들어간 뒤 이 시간 안에 task_complete가 나면 "바로 완주"
EXIT_SIDE_WITHIN_S = 120.0                   # 단말기를 켠 뒤 출구 방 쪽에 닿기까지 걸린 시간의 기준
KNOWN_MIN_FRAMES = 3                         # "표지를 알았다"에 필요한 landmark_seen의 frames
FALSE_WINDOW_MS = 150                        # 오탐 표지 판정에서 사건 시각 앞뒤로 정답 자세를 살피는 폭
FALSE_STEP_MS = 50                           # 그 폭 안에서 정답 자세를 보는 간격(정답 로그의 pose 간격)
GOTO_RESULTS = ('arrived', 'no_cue', 'timeout', 'failed', 'halted', 'unfinished')   # unfinished: 끝 사건이 없는 시도


def _sec(ns, t0):
    return None if ns is None else (ns - t0) / _NS


def _timeline_data(tevents, kind):
    """타임라인의 kind 사건들을 [(t_ns, data)](시각순)로."""
    out = [(e['t_ns'], e['data']) for e in tevents
           if e.get('kind') == kind and isinstance(e.get('data'), dict) and isinstance(e.get('t_ns'), int)]
    out.sort(key=lambda r: r[0])
    return out


def _exit_room_entries(truth, t_on, t_done, exit_room, t0) -> list:
    """단말기를 켠 뒤 정답 방이 출구 방인 구간마다 {enter_s, leave_s, completed_within_15s}(세션 첫 정답 pose 기준 초).

    단말기 전에 끝난 구간은 세지 않는다. 단말기를 켤 때 이미 출구 방 안이면 그 구간은 단말기를 켠 시각부터 센다
    (enter_s가 단말기를 켠 시각이고 at_terminal_on이 참). 완주(task_complete)한 뒤에 시작한 구간은 세지 않는다
    (과제가 끝난 뒤에도 실행은 이어져 출구 방을 드나든다). leave_s는 출구 방이 아닌 첫 정답 pose의 시각(문간처럼 방이
    없는 pose도 나간 것)이고 로그가 끝날 때까지 나가지 않았으면 None. completed_within_15s는 task_complete가
    enter 이후 15초 안에 났는가다."""
    if t_on is None or exit_room is None:
        return []
    spans, cur = [], None
    if truth.room_at(t_on) == exit_room:
        cur = {'enter': float(t_on), 'leave': None, 'at_on': True}
    for t, r in zip(truth.t, truth.rooms):
        if t <= t_on:
            continue
        if r == exit_room:
            if cur is None:
                cur = {'enter': float(t), 'leave': None, 'at_on': False}
        elif cur is not None:
            cur['leave'] = float(t)
            spans.append(cur)
            cur = None
    if cur is not None:
        spans.append(cur)
    if t_done is not None:
        spans = [s for s in spans if s['enter'] <= t_done]
    return [{'enter_s': _sec(s['enter'], t0), 'leave_s': _sec(s['leave'], t0), 'at_terminal_on': s['at_on'],
             'completed_within_15s': t_done is not None
             and s['enter'] <= t_done <= s['enter'] + EXIT_ENTRY_WITHIN_S * _NS} for s in spans]


def _landmark_stats(seen, t_on, t0) -> dict:
    """{종류: {first_seen_s, seen_events, known_at_terminal_on}}. seen은 landmark_seen의 [(t_ns, data)].

    known_at_terminal_on: 단말기를 켠 시각 전에 그 종류의 landmark_seen이 있고 그 frames가 3 이상이었는가
    (단말기를 켠 일이 없으면 거짓)."""
    kinds = list(KINDS) + sorted({d.get('kind') for _, d in seen if isinstance(d.get('kind'), str)} - set(KINDS))
    out = {}
    for kind in kinds:
        evs = [(t, d) for t, d in seen if d.get('kind') == kind]
        out[kind] = {'first_seen_s': _sec(evs[0][0], t0) if evs else None, 'seen_events': len(evs),
                     'known_at_terminal_on': t_on is not None and any(
                         t < t_on and _is_num(d.get('frames')) and d['frames'] >= KNOWN_MIN_FRAMES for t, d in evs)}
    return out


def _false_landmarks(seen, header, track, truth, pt, cam, geo, t0, kind='exit') -> dict:
    """landmark_seen(kind) 사건 가운데 cause가 new·moved인 것(표지 위치를 새로 정한 관측)을 정답 시야로 가른다. kind는 기본 'exit'.

    사건마다 그 시각의 정답 자세(와 pitch_track의 pitch)로 target_truth를 내어 _frame_state(보임 판정은 성긴 격자
    _need(kind, 3)점 이상. 출구 3, 단말기 2. 거리 제한 없음)로 나눈다. false_set: 확실히 안 보이는 시각에 정해진 위치(오탐에서 생긴 표지).
    visible: 보이는 시각. ambiguous: 애매한 시각. turning_excluded: 정답상 회전 중(match_poses의 turning)이라 정답 자세를
    믿을 수 없는 시각. out_of_track: 정답 로그가 앞뒤 150 ms를 덮지 못하는 시각. 이 넷과 아래 window_visible은 서로 겹치지 않는다.
    한계: 사건의 시각은 사건이 난 시각(t_ns)이지 표지를 정한 프레임의 시각이 아니다. 프레임은 사건보다 100 ms쯤 앞서
    찍혔을 수 있고(캡처, 지각, 판단 지연) 정답 자세와도 어긋난다. 그래서 사건 시각이 "확실히 안 보임"이어도 앞뒤 150 ms
    (50 ms 간격)의 정답 자세 가운데 하나라도 보임이나 애매함이면 오탐으로 세지 않고 window_visible로 센다.
    이 방법은 오탐을 적게 세는 쪽으로 기운다(실제 오탐이 보이는 자세 옆에서 났으면 놓친다).
    header에 그 종류의 위치(header[kind]['pos'])가 없으면 모두 0이다."""
    out = {'events': 0, 'false_set': 0, 'visible': 0, 'ambiguous': 0, 'turning_excluded': 0, 'window_visible': 0,
           'out_of_track': 0, 'false_set_s': []}
    if not (header.get(kind) or {}).get('pos'):
        return out
    need = _need(kind, 3)

    def state(ns):
        x, z, yaw = truth.at(ns)
        return _frame_state(target_truth(geo, header, kind, x, z, yaw, pitch_at(pt, ns), ns, cam), need, math.inf)

    for t, d in seen:
        if d.get('kind') != kind or d.get('cause') not in ('new', 'moved'):
            continue
        out['events'] += 1
        fp = match_poses([(None, t)], track, 0)
        if not fp:
            out['out_of_track'] += 1
            continue
        if fp[0].turning:
            out['turning_excluded'] += 1
            continue
        vis, none, amb = state(t)
        if vis:
            out['visible'] += 1
        elif amb:
            out['ambiguous'] += 1
        else:
            near = [state(t + k * 1_000_000) for k in range(-FALSE_WINDOW_MS, FALSE_WINDOW_MS + 1, FALSE_STEP_MS) if k]
            if any(v or a for v, _, a in near):
                out['window_visible'] += 1
            else:
                out['false_set'] += 1
                out['false_set_s'].append(_sec(t, t0))
    return out


def _goto_attempts(tevents, t0) -> dict:
    """goto_start와 goto_end를 시각순으로 짝짓는다(종류가 같은 첫 끝 사건). 끝이 없이 다음 시작이 오거나 로그가 끝난 시도는
    result가 'unfinished'(ms, dist_end는 None). 시작 없는 끝 사건은 버린다.

    {'attempts': [{kind, start_s, ms, result, dist_start, dist_end}], 'counts': {결과: 수}}(counts는 GOTO_RESULTS를 항상 넣는다)."""
    events = sorted(((t, k, d) for k in ('goto_start', 'goto_end') for t, d in _timeline_data(tevents, k)),
                    key=lambda r: r[0])
    attempts, cur = [], None

    def close(start, end):
        s, e = start[2], (end[2] if end else {})
        attempts.append({'kind': s.get('kind'), 'start_s': _sec(start[0], t0), 'ms': e.get('ms') if end else None,
                         'result': e.get('result') if end else 'unfinished', 'dist_start': s.get('dist'),
                         'dist_end': e.get('dist') if end else None})

    for ev in events:
        if ev[1] == 'goto_start':
            if cur is not None:
                close(cur, None)
            cur = ev
        elif cur is not None and ev[2].get('kind') == cur[2].get('kind'):
            close(cur, ev)
            cur = None
    if cur is not None:
        close(cur, None)
    counts = {r: 0 for r in GOTO_RESULTS}
    for a in attempts:
        counts[a['result']] = counts.get(a['result'], 0) + 1
    return {'attempts': attempts, 'counts': counts}


def _reached_exit_side(truth, graph, exit_room, t_on):
    """단말기를 켠 뒤(켠 시각 포함) 정답 방이 출구 방이거나 출구 방과 문으로 이어진 방이 된 첫 시각까지 걸린 초. 없으면 None."""
    near = {r for r, d in graph.distances(exit_room).items() if d <= 1}
    if truth.room_at(t_on) in near:
        return 0.0
    k = int(np.searchsorted(truth.t, t_on, 'right'))
    for t, r in zip(truth.t[k:], truth.rooms[k:]):
        if r in near:
            return float((t - t_on) / _NS)
    return None


def score_live(session_dir, truth_path, card, limit_s=600.0) -> dict:
    """실행이 끝난 세션 폴더 하나를 M4 판정 지표로 채점한다.

    {'name', 'valid', 'reasons', 'meta', 'task', 'exit_room', 'landmarks', 'landmark_err_m', 'false_landmarks',
    'false_landmarks_terminal', 'goto', 'reached_exit_side_s'}. 시각(_s)은 모두 세션의 첫 정답 pose 기준 초다.
    valid: summary.json이 있고 capture_fresh(새 프레임 비율)가 0.9 이상일 때만 참이다(map_eval.capture_fresh). 돌아온 곳 확인
    관련 값(agent.map.loop.observed 등)은 유효 판정에 쓰지 않고 meta에 남긴다.
    task: terminal_on_s, complete_s(정답 사건 terminal_on, task_complete. 없으면 None), completed(complete_s가 있고 limit_s 이하).
    exit_room: 단말기를 켠 뒤 출구 방에 들어간 구간들(_exit_room_entries)과 그 수, 15초 안에 완주한 수.
    landmarks: 종류별 first_seen_s, seen_events, known_at_terminal_on(_landmark_stats).
    landmark_err_m: 단말기를 켠 시각 직전의 landmark_seen(exit) 위치 오차(replay의 landmark_err_m과 같은 정의, _landmark_err).
    abs_m은 _align_point로 정답 좌표계에 옮긴 표지와 정답 출구의 거리, rel_m은 추정 자세에서 표지까지의 벡터와 정답
    자세에서 정답 출구까지의 벡터의 차다. 그런 사건이 없거나 정렬 기준(pose_est 범위의 첫 프레임)이 없으면 None.
    false_landmarks: 출구의 오탐에서 생긴 표지(_false_landmarks). false_landmarks_terminal: 같은 집계의 단말기 쪽(카드에
    terminal 규칙이 없거나 header에 단말기 위치가 없으면 모두 0). goto: 돌아가기 시도(_goto_attempts).
    reached_exit_side_s: 단말기를 켤 때 출구 표지를 알던 실행만, 켠 뒤 출구 방 쪽에 닿기까지 걸린 초(없으면 None).
    timeline.jsonl이 없거나 정답 로그에 pose가 없으면 ValueError."""
    from agent.eval import loop_eval
    header, track, events, rooms = load_truth_rooms(truth_path)
    if not track:
        raise ValueError(f'정답 로그에 pose가 없습니다: {truth_path}')
    tevents = _timeline(session_dir)
    cam = card.camera()
    truth = _TruthTrack(track, rooms)
    t0 = track[0][0]
    t_on = _event_ns(header, events, 'terminal_on')
    t_done = _event_ns(header, events, 'task_complete')
    exit_info = header.get('exit') or {}
    exit_room = exit_info.get('room')

    summary = loop_eval._read_summary(session_dir)
    fresh = map_eval.capture_fresh(session_dir)
    reasons = []
    if summary is None:
        reasons.append('summary.json이 없거나 읽을 수 없습니다')
    elif fresh is None:
        reasons.append('summary.json에 capture 통계(frames, grabbed)가 없습니다')
    elif fresh < map_eval.CAPTURE_FRESH_MIN:
        reasons.append(f'capture_fresh {fresh:.3f}이 {map_eval.CAPTURE_FRESH_MIN} 미만입니다')

    complete_s = _sec(t_done, t0)
    completed = complete_s is not None and complete_s <= limit_s
    entries = _exit_room_entries(truth, t_on, t_done, exit_room, t0)
    seen = _timeline_data(tevents, 'landmark_seen')
    lms = _landmark_stats(seen, t_on, t0)

    est = map_eval.live_track(tevents)
    listed = list_session_frames(session_dir)
    est_t = [p[0] for p in est]
    anchor = None
    if est:
        first = next((fp for fp in match_poses(listed, track) if est_t[0] <= fp.t_ns <= est_t[-1]), None)
        if first is not None:
            raw0 = loop_eval._lerp_pose(est_t, map_eval.live_track(tevents, raw=True), first.t_ns)
            anchor = {'raw0': raw0, 'truth0': (first.x, first.z, first.yaw)}
    landmark_err = None
    prior = [(t, d) for t, d in seen if d.get('kind') == 'exit' and t_on is not None and t < t_on
             and _is_num(d.get('x')) and _is_num(d.get('z'))]
    if exit_info.get('pos') and prior and anchor is not None:
        t_lm, d = prior[-1]
        got = _landmark_err(SimpleNamespace(anchor=anchor, est_t=est_t, est=est, truth=truth),
                            {'x': float(d['x']), 'z': float(d['z']), 'frames': d.get('frames')}, t_on,
                            float(exit_info['pos'][0]), float(exit_info['pos'][2]))
        landmark_err = {**got, 'seen_s': _sec(t_lm, t0)}

    geo = ArenaGeometry(header, door_open_times(header, events))
    pt = pitch_track(tevents, look_upd(card))
    false_lm = _false_landmarks(seen, header, track, truth, pt, cam, geo, t0)
    # 카드에 단말기 표지 규칙이 없으면 단말기 사건은 세지 않는다(header를 비워 모두 0으로 낸다)
    false_lm_terminal = _false_landmarks(seen, header if 'terminal' in card.landmarks() else {}, track, truth, pt, cam,
                                         geo, t0, 'terminal')

    reached = None
    if t_on is not None and exit_room is not None and lms['exit']['known_at_terminal_on']:
        reached = _reached_exit_side(truth, RoomGraph(header), exit_room, t_on)

    stamps = [e['t_ns'] for e in tevents if isinstance(e.get('t_ns'), int)]
    meta = {'frames': len(listed), 'capture_fresh': fresh,
            'place_perception_available': loop_eval._dig(summary, 'agent', 'place_perception', 'available'),
            'loop_observed': loop_eval._dig(summary, 'agent', 'map', 'loop', 'observed'),
            'landmarks': loop_eval._dig(summary, 'agent', 'landmarks'),
            'run_s': (max(stamps) - min(stamps)) / _NS if stamps else None, 'truth_s': (track[-1][0] - t0) / _NS}
    return {'name': f'{Path(session_dir).parent.name}/{Path(session_dir).name}', 'valid': not reasons,
            'reasons': reasons, 'meta': meta,
            'task': {'terminal_on_s': _sec(t_on, t0), 'complete_s': complete_s, 'completed': completed,
                     'limit_s': limit_s},
            'exit_room': {'entries': entries, 'exit_room_entries': len(entries),
                          'completed_within_15s': sum(1 for e in entries if e['completed_within_15s'])},
            'landmarks': lms, 'landmark_err_m': landmark_err, 'false_landmarks': false_lm,
            'false_landmarks_terminal': false_lm_terminal,
            'goto': _goto_attempts(tevents, t0), 'reached_exit_side_s': reached}


def evaluate_live(pairs, card, limit_s=600.0) -> dict:
    """[(세션 폴더, 정답 로그)]마다 score_live를 돌려 합친다. 합은 유효한 실행만으로 낸다.

    {'limit_s', 'runs'(전체 수), 'valid_runs', 'completed'(완주 수), 'completed_wilson'([하한, 상한] 95 %),
    'gate_pass'(유효 5회 이상이고 완주 3회 이상), 'terminal_on'({'runs', 'median_s'}), 'complete_s'(완주 시각 목록, 오름차순),
    'known_at_terminal_on'({종류: 수}), 'exit_room_entries'({'entries', 'completed_within_15s', 'ratio'}),
    'goto'({결과: 수}), 'false_landmarks'(출구 오탐 표지 집계의 합), 'false_landmarks_terminal'(단말기 쪽 합. 게이트 판정에는
    넣지 않는다), 'reached_exit_side'({'known_runs', 'within_120s'}),
    'invalid'([{'name', 'reasons'}]), 'results'(실행별 score_live 결과)}.
    score_live가 ValueError를 내는 세션(timeline 없음 등)은 무효로 치고 이유만 남긴 항목이 results에 들어간다."""
    results = []
    for sess, truth in pairs:
        try:
            results.append(score_live(sess, truth, card, limit_s))
        except ValueError as ex:
            results.append({'name': f'{Path(sess).parent.name}/{Path(sess).name}', 'valid': False,
                            'reasons': [str(ex)], 'meta': {}})
    ok = [r for r in results if r['valid']]
    done = sorted(r['task']['complete_s'] for r in ok if r['task']['completed'])
    on = [r['task']['terminal_on_s'] for r in ok if r['task']['terminal_on_s'] is not None]
    kinds = sorted({k for r in ok for k in r['landmarks']})
    entries = sum(r['exit_room']['exit_room_entries'] for r in ok)
    quick = sum(r['exit_room']['completed_within_15s'] for r in ok)
    goto = {r_: 0 for r_ in GOTO_RESULTS}
    for r in ok:
        for k, n in r['goto']['counts'].items():
            goto[k] = goto.get(k, 0) + n
    counted = ('events', 'false_set', 'visible', 'ambiguous', 'turning_excluded', 'window_visible', 'out_of_track')
    false_lm = {k: sum(r['false_landmarks'][k] for r in ok) for k in counted}
    false_lm_terminal = {k: sum(r['false_landmarks_terminal'][k] for r in ok) for k in counted}
    known_exit = [r for r in ok if r['landmarks']['exit']['known_at_terminal_on']]
    return {'limit_s': limit_s, 'runs': len(results), 'valid_runs': len(ok), 'completed': len(done),
            'completed_wilson': list(map_eval.wilson(len(done), len(ok))),
            'gate_pass': len(ok) >= GATE_MIN_RUNS and len(done) >= GATE_MIN_COMPLETED,
            'terminal_on': {'runs': len(on), 'median_s': _median_of(on)}, 'complete_s': done,
            'known_at_terminal_on': {k: sum(1 for r in ok if r['landmarks'][k]['known_at_terminal_on']) for k in kinds},
            'exit_room_entries': {'entries': entries, 'completed_within_15s': quick,
                                  'ratio': quick / entries if entries else None},
            'goto': goto, 'false_landmarks': false_lm, 'false_landmarks_terminal': false_lm_terminal,
            'reached_exit_side': {'known_runs': len(known_exit), 'within_120s': sum(
                1 for r in known_exit if r['reached_exit_side_s'] is not None
                and r['reached_exit_side_s'] <= EXIT_SIDE_WITHIN_S)},
            'invalid': [{'name': r['name'], 'reasons': r['reasons']} for r in results if not r['valid']],
            'results': results}


# ------------------------------------------------------------------ CLI

def load_card(arg):
    """카드 json 경로, 아니면 게임 이름(games/<이름>/gamecard.json). 못 읽으면 ValueError."""
    from agent.world.gamecard import CardError, GameCard
    path = Path(arg)
    if not path.is_file():
        path = map_eval._GAMES_DIR / str(arg) / 'gamecard.json'
    if not path.is_file():
        raise ValueError(f'카드를 찾을 수 없습니다(경로도 게임 이름도 아님): {arg}')
    try:
        return GameCard.load(path)
    except CardError as ex:
        raise ValueError(f'카드 오류: {ex}') from ex


def _round(obj, nd=4):
    if isinstance(obj, (np.floating, np.integer, np.bool_)):
        obj = obj.item()
    if isinstance(obj, float):
        return round(obj, nd) + 0.0 if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _round(v, nd) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_round(v, nd) for v in obj]
    return obj


def _strip_raw(obj):
    """합치는 데만 쓰는 raw 값(오차 목록)을 뺀 사본."""
    if isinstance(obj, dict):
        return {k: _strip_raw(v) for k, v in obj.items() if k != 'raw'}
    if isinstance(obj, list):
        return [_strip_raw(v) for v in obj]
    return obj


def _fmt(v, spec='.3f'):
    return '-' if v is None else format(v, spec)


def _cues_line(label, pooled):
    parts = []
    for kind, p in pooled.items():
        r, ev = p['recall'], p['false_events']
        parts.append(f"{kind} 재현율 {r['hit']}/{r['n']}={_fmt(r['ratio'])} 오탐사건 {ev['n']}건"
                     f"({_fmt(ev['per_min'], '.2f')}/분) 방위p50 {_fmt(p['bearing_err_deg']['p50_all'], '.1f')}도")
    return f'min_area {label}: ' + '; '.join(parts)


def _replay_line(update, p):
    r1, ch = p['R1'], p['R3']['exit_choice']
    return (f"{update}: R1 출구 본 {r1['exit_seen']}/{r1['with_terminal_on']}, 표지 있음 {r1['landmark_given_seen']}; "
            f"표지오차 중앙 {_fmt(p['landmark_err_m']['abs_median'], '.2f')} m(상대 {_fmt(p['landmark_err_m']['rel_median'], '.2f')}); "
            f"R3 방위p50 {_fmt(p['R3']['bearing_err_deg']['p50_all'], '.1f')}도 agree {_fmt(ch['agree'])} ceiling {_fmt(ch['ceiling'])}")


def _write_or_print(result, out, summary_lines):
    text = json.dumps(_round(_strip_raw(result)), ensure_ascii=False, indent=2)
    if out:
        path = Path(out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + '\n', encoding='utf-8')
        print(' | '.join(summary_lines) + f' (결과 저장: {path})')
    else:
        print(text)


def _runs_and_card(args):
    runs = []
    for a in args.runs:
        got = map_eval._split_run(a)
        if got is None:
            raise ValueError(f'<세션 폴더>:<정답 jsonl> 형식이어야 하고 둘 다 있어야 합니다: {a}')
        runs.append(got)
    return runs, load_card(args.card)


def _cues_cmd(args):
    runs, card = _runs_and_card(args)
    areas = [float(v) for v in args.min_area.split(',')] if args.min_area else [None]
    began = time.perf_counter()
    datas = []
    for sd, tp in runs:
        print(f'단서 계산 중: {sd}', file=sys.stderr, flush=True)
        datas.append(collect_cue_frames(sd, tp, card, args.step))
    results = {}
    for area in areas:
        label = 'card' if area is None else f'{area:g}'
        per = [tally_cues(d, args.min_visible, args.max_dist_m, area) for d in datas]
        results[label] = {'sessions': {r['session']: r for r in per}, 'pooled': pool_cues(per)}
    result = {'tool': 'agent.eval.landmark_eval cues', 'date': time.strftime('%Y-%m-%d %H:%M:%S'),
              'args': {'runs': args.runs, 'card': args.card, 'step': args.step, 'min_area': args.min_area,
                       'min_visible': args.min_visible, 'max_dist_m': args.max_dist_m},
              'camera': card.camera(), 'elapsed_s': time.perf_counter() - began, 'results': results}
    _write_or_print(result, args.out, [_cues_line(k, v['pooled']) for k, v in results.items()])
    return 0


def _replay_cmd(args):
    from agent.world.landmarks import LandmarkConfig
    runs, card = _runs_and_card(args)
    updates = [u.strip() for u in args.update.split(',') if u.strip()]
    began = time.perf_counter()
    extra = {} if args.confirm is None else {'confirm_frames': args.confirm}
    configs = {u: LandmarkConfig(update=u, **extra) for u in updates}      # update 값이 틀리면 ValueError
    per = {u: [] for u in updates}
    for sd, tp in runs:
        print(f'재생 중: {sd}', file=sys.stderr, flush=True)
        data = collect_replay_frames(sd, tp, card, args.step)
        for u in updates:
            per[u].append({'session': data.name, **run_memory(data, configs[u])})
    result = {'tool': 'agent.eval.landmark_eval replay', 'date': time.strftime('%Y-%m-%d %H:%M:%S'),
              'args': {'runs': args.runs, 'card': args.card, 'step': args.step, 'update': args.update,
                       'confirm': args.confirm},
              'camera': card.camera(), 'elapsed_s': time.perf_counter() - began,
              'updates': {u: {'sessions': {r['session']: r for r in rs}, 'pooled': pool_replay(rs)}
                          for u, rs in per.items()}}
    _write_or_print(result, args.out, [_replay_line(u, v['pooled']) for u, v in result['updates'].items()])
    return 0


def _live_line(res):
    return (f"유효 {res['valid_runs']}/{res['runs']}회, 완주 {res['completed']}회, "
            f"게이트 {'통과' if res['gate_pass'] else '미달'}, "
            f"출구 오탐 표지 {res['false_landmarks']['false_set']}건, "
            f"단말기 오탐 표지 {res['false_landmarks_terminal']['false_set']}건")


def _live_cmd(args):
    runs, card = _runs_and_card(args)
    began = time.perf_counter()
    res = evaluate_live(runs, card, args.limit_s)
    result = {'tool': 'agent.eval.landmark_eval live', 'date': time.strftime('%Y-%m-%d %H:%M:%S'),
              'args': {'runs': args.runs, 'card': args.card, 'limit_s': args.limit_s},
              'elapsed_s': time.perf_counter() - began, **res}
    _write_or_print(result, args.out, [_live_line(res)])
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog='landmark_eval', description='표지 기억(출구·단말기 색 단서)을 녹화와 정답 로그로 채점한다')
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('cues', help='프레임 단위 단서 채점')
    r = sub.add_parser('replay', help='표지 기억 재생')
    lv = sub.add_parser('live', help='실행이 끝난 세션의 M4 판정(과제 완주) 채점')
    for p in (c, r, lv):
        p.add_argument('runs', nargs='+', help='<세션 폴더>:<정답 jsonl>')
        p.add_argument('--card', required=True, help='카드 json 경로 또는 게임 이름')
        p.add_argument('--out', help='결과 JSON 경로(있으면 표준 출력에는 요약만 낸다)')
    c.add_argument('--step', type=int, default=3, help='프레임 N개마다 하나(기본 3)')
    c.add_argument('--min-area', help='카드의 min_area 대신 쓸 값(쉼표로 여러 개를 훑는다)')
    c.add_argument('--min-visible', type=int, default=3, help='정답상 보인다고 칠 최소 표본점(단말기는 2, 기본 3)')
    c.add_argument('--max-dist', dest='max_dist_m', type=float, default=10.0, help='정답상 보인다고 칠 최대 거리(m, 기본 10)')
    r.add_argument('--step', type=int, default=1, help='프레임 N개마다 하나(기본 1)')
    r.add_argument('--update', default='first,latest', help="표지 갱신 규칙 'first', 'latest'(쉼표로 둘 다, 기본 둘 다)")
    r.add_argument('--confirm', type=int, help='LandmarkConfig.confirm_frames(기본은 설정의 기본값)')
    lv.add_argument('--limit-s', type=float, default=600.0, help='완주로 치는 제한 시간(초, 기본 600)')
    args = ap.parse_args(argv)
    try:
        if args.cmd == 'live':
            return _live_cmd(args)
        return _cues_cmd(args) if args.cmd == 'cues' else _replay_cmd(args)
    except ValueError as ex:
        print(f'오류: {ex}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
