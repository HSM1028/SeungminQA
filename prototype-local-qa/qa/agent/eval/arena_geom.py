"""아레나 정답 기하. 정답 로그로 "화면의 각 방향이 실제로 몇 m 트여 있는가"를 계산하는 채점용 모듈이다.

정답 로그(truth.jsonl)는 이 모듈과 eval 안에서만 읽는다. 에이전트는 읽지 않는다. 표준 라이브러리와 numpy만 쓴다.
spikes/depth_probe.py의 Geometry·auroc(일회성 판)를 정식으로 옮기고 C# 치수(ArenaGeometry.cs, MapBuilder.cs)와 대조해 고쳤다.

세계는 위에서 본 2D 상자 모음이다. 시점 높이(1.6 m)의 수평 광선만 쏜다.
- 벽: 칸 경계에서 안쪽으로 0.3 m 두께(칸 중심에서 5.7~6.0 m). 연결된 면은 가운데 2.4 m가 뚫린다.
- 문: 연결의 문 위치(칸 경계)에 두께 0.2 m, 폭 2.4 m. 처음 상호작용한 시각부터 사라진다.
  걸림 버그(header의 door.bug)가 있는 문은 열리지 않는다.
- 복도 칸: 열린 두 면을 잇는 방향으로 안쪽 벽 두 장(중심선에서 2.0~2.3 m, 길이 11.4 m).
- 접합부 칸: 네 모서리 블록(칸 중심에서 2.0~5.7 m).
빼는 것: 단말기(높이 1.4 m라 시점 아래), 상자(1 m), 구덩이·바닥, 기둥(Landmark, 높이 3 m지만 위치가 header에 없다).

좌표는 아레나와 같다: x 오른쪽, z 앞, yaw는 위에서 볼 때 시계 방향 도(0이 +z, 90이 +x).

실행: qa 폴더에서
  python -m agent.eval.arena_geom <session_dir> <truth.jsonl> [--step 6] [--out 결과.json]
"""
import argparse
import bisect
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from agent.eval import oracle_arena

CELL = 12.0                      # 칸 한 변(MapLayout.CellSize)
INNER_HALF = 5.7                 # 칸 중심에서 벽 안쪽 면까지
OUTER_HALF = 6.0                 # 칸 중심에서 벽 바깥 면까지(칸 경계)
DOOR_HALF_WIDTH = 1.2            # 문간 폭 2.4 m의 절반
DOOR_HALF_THICK = 0.1            # 문 두께 0.2 m의 절반
CORRIDOR_WALL = (2.0, 2.3)       # 복도 안쪽 벽의 중심선에서의 거리 범위
JUNCTION_BLOCK = (2.0, 5.7)      # 접합부 모서리 블록의 칸 중심에서의 거리 범위
DX, DZ = (0, 1, 0, -1), (1, 0, -1, 0)   # 면 0..3의 방향: +z, +x, -z, -x

HFOV_DEG = 107.5                 # 세로 시야 75도, 16:9
FRAME_LAG_NS = 30_000_000        # 프레임이 정답 자세보다 늦는 정도(추정)
TURN_WINDOW_NS = 150_000_000     # 회전 중 판정의 앞뒤 창
TURN_DEG = 2.0                   # 창 안에서 yaw가 이보다 크게 변하면 회전 중
_FRAME_RE = re.compile(r'^(\d+)_(\d+)\.jpg$')


def _rect(cx, cz, side, lo, hi, d0, d1):
    """칸 중심 (cx, cz)에서 면 side 쪽으로 깊이 d0..d1, 옆으로 lo..hi인 상자 (x0, x1, z0, z1)."""
    if side == 0:
        return (cx + lo, cx + hi, cz + d0, cz + d1)
    if side == 2:
        return (cx + lo, cx + hi, cz - d1, cz - d0)
    if side == 1:
        return (cx + d0, cx + d1, cz + lo, cz + hi)
    return (cx - d1, cx - d0, cz + lo, cz + hi)


def door_open_times(header, events):
    """{문 id: 처음 상호작용한 시각(ns)}. 걸림 버그가 있는 문은 열리지 않으므로 뺀다."""
    stuck = {d['id'] for d in header.get('doors', []) if d.get('bug')}
    out = {}
    for e in events:
        if e.get('name') != 'interact':
            continue
        detail = e.get('detail') or {}
        if detail.get('target') == 'door' and detail.get('door') not in stuck:
            out.setdefault(detail['door'], oracle_arena.qpc_to_ns(e['qpc'], header))
    return out


class ArenaGeometry:
    """정답 로그 header의 방·문 배치에서 만든 2D 상자 모음. 문은 열린 시각부터 뺀다."""

    def __init__(self, header, door_open_ns=None):
        """header: 정답 로그 첫 줄. door_open_ns: {문 id: 열린 시각 ns}(없으면 모든 문이 닫혀 있다)."""
        rooms = {r['id']: r for r in header['rooms']}
        self._a_cell = {d['id']: tuple(rooms[d['a']]['cell']) for d in header.get('doors', [])}
        self._cells = {tuple(r['cell']): r for r in header['rooms']}
        self._conn = {}                                  # (칸, 면) -> 그 면의 연결
        for d in header.get('doors', []):
            ca, cb = tuple(rooms[d['a']]['cell']), tuple(rooms[d['b']]['cell'])
            for side in range(4):
                if (ca[0] + DX[side], ca[1] + DZ[side]) == cb:
                    self._conn[(ca, side)] = (d, side)
                    self._conn[(cb, (side + 2) % 4)] = (d, (side + 2) % 4)
        self._opens = sorted((t, i) for i, t in (door_open_ns or {}).items())
        self._open_t = [t for t, _ in self._opens]
        self._cache = {}

    def boxes(self, t_ns):
        """시각 t_ns에 서 있는 상자들. (n, 4) 배열, 열은 x0, x1, z0, z1."""
        k = bisect.bisect_right(self._open_t, t_ns)
        if k not in self._cache:
            opened = {i for _, i in self._opens[:k]}
            out = []
            for c, room in self._cells.items():
                cx, cz = c[0] * CELL, c[1] * CELL
                open_sides = {s for s in range(4) if (c, s) in self._conn}
                for side in range(4):
                    segs = [(-OUTER_HALF, OUTER_HALF)] if side not in open_sides \
                        else [(-OUTER_HALF, -DOOR_HALF_WIDTH), (DOOR_HALF_WIDTH, OUTER_HALF)]
                    out += [_rect(cx, cz, side, lo, hi, INNER_HALF, OUTER_HALF) for lo, hi in segs]
                    d = self._conn.get((c, side))
                    # 문은 연결마다 한 번만(a쪽 칸에서) 넣는다
                    if d and d[0]['door'] and d[0]['id'] not in opened and self._a_cell[d[0]['id']] == c:
                        out.append(_rect(cx, cz, side, -DOOR_HALF_WIDTH, DOOR_HALF_WIDTH,
                                         OUTER_HALF - DOOR_HALF_THICK, OUTER_HALF + DOOR_HALF_THICK))
                if room['module'] == 'corridor':
                    lo, hi = CORRIDOR_WALL
                    along_z = 0 in open_sides
                    for s in (1, -1):
                        if along_z:
                            out.append((cx + s * lo, cx + s * hi, cz - INNER_HALF, cz + INNER_HALF))
                        else:
                            out.append((cx - INNER_HALF, cx + INNER_HALF, cz + s * lo, cz + s * hi))
                elif room['module'] == 'junction':
                    lo, hi = JUNCTION_BLOCK
                    out += [(cx + sx * lo, cx + sx * hi, cz + sz * lo, cz + sz * hi)
                            for sx in (1, -1) for sz in (1, -1)]
            self._cache[k] = np.array([(min(a, b), max(a, b), min(c2, d2), max(c2, d2))
                                       for a, b, c2, d2 in out], dtype=np.float64)
        return self._cache[k]

    def cast(self, x, z, yaws_deg, t_ns, far=30.0):
        """한 점에서 여러 방향(yaw 도)의 광선을 한꺼번에 쏜다. 광선마다 처음 만나는 상자까지의 거리(far 상한)."""
        yaws = np.atleast_1d(np.asarray(yaws_deg, dtype=np.float64))
        b = self.boxes(t_ns)
        if len(b) == 0:
            return np.full(len(yaws), far)
        a = np.radians(yaws)
        dx, dz = np.sin(a)[:, None], np.cos(a)[:, None]
        dx = np.where(np.abs(dx) < 1e-12, 1e-12, dx)           # 축에 나란한 광선은 아주 작은 기울기로 본다
        dz = np.where(np.abs(dz) < 1e-12, 1e-12, dz)
        t1x, t2x = (b[:, 0] - x) / dx, (b[:, 1] - x) / dx
        t1z, t2z = (b[:, 2] - z) / dz, (b[:, 3] - z) / dz
        tmin = np.maximum(np.minimum(t1x, t2x), np.minimum(t1z, t2z))
        tmax = np.minimum(np.maximum(t1x, t2x), np.maximum(t1z, t2z))
        hit = (tmax >= tmin) & (tmin > 0)                      # 상자 안에서 시작한 광선은 그 상자를 무시한다
        return np.minimum(np.where(hit, tmin, far).min(axis=1), far)

    def free_distance(self, x, z, yaw_deg, t_ns, far=30.0):
        """수평 광선 하나의 자유 거리(m). 아무것도 안 만나면 far."""
        return float(self.cast(x, z, [yaw_deg], t_ns, far)[0])

    def strip_distances(self, x, z, yaw_deg, t_ns, hfov_deg, strips, rays=5, far=30.0):
        """화면을 세로 띠 strips개로 나눠 띠마다 광선 rays개를 쏘고 가장 먼 거리를 왼쪽 띠부터 돌려준다.

        띠 안의 점수가 가장 먼 곳을 보기 때문에 정답도 가장 먼 곳이다. 화면 좌표 u(-1 왼쪽 ~ 1 오른쪽)의
        광선 각도는 atan(u * tan(hfov / 2))이다(핀홀)."""
        half = math.tan(math.radians(hfov_deg / 2))
        offs = [math.degrees(math.atan(((k + (j + 0.5) / rays) / strips * 2 - 1) * half))
                for k in range(strips) for j in range(rays)]
        d = self.cast(x, z, [yaw_deg + o for o in offs], t_ns, far)
        return [float(v) for v in d.reshape(strips, rays).max(axis=1)]


# ------------------------------------------------------------------ 프레임과 자세 맞추기

@dataclass(frozen=True)
class FramePose:
    path: Path
    t_ns: int                  # 프레임 파일 이름의 시각
    pose_ns: int               # 맞춘 정답 시각(t_ns - lag)
    x: float
    z: float
    yaw: float                 # 도, (-180, 180]
    turning: bool


def load_truth(path):
    """(header, track, events). track은 [(t_ns, x, z, yaw)] 시각순. clock이 qpc_raw가 아니면 ValueError."""
    header, poses, events = oracle_arena.load(path)
    clock = oracle_arena.header_clock(header)
    if clock != 'qpc_raw':
        raise ValueError(f'정답 로그의 시계가 qpc_raw가 아니라 프레임과 맞출 수 없습니다: {clock}')
    track = [(oracle_arena.qpc_to_ns(p['qpc'], header), p['pos'][0], p['pos'][2], p.get('yaw', 0.0)) for p in poses]
    return header, track, events


def list_session_frames(session_dir):
    """세션의 frames 폴더에서 [(파일 경로, t_ns)] 시각순. 이름이 `<t_ns>_<frame_id>.jpg`가 아니면 건너뛴다."""
    d = Path(session_dir) / 'frames'
    found = []
    if d.is_dir():
        for p in d.glob('*.jpg'):
            m = _FRAME_RE.match(p.name)
            if m:
                found.append((int(m.group(1)), int(m.group(2)), p))
    found.sort(key=lambda r: (r[0], r[1]))
    return [(p, t) for t, _, p in found]


def match_poses(frames, track, lag_ns=FRAME_LAG_NS, window_ns=TURN_WINDOW_NS, turn_deg=TURN_DEG):
    """프레임마다 정답 자세를 맞춘다. frames: [(경로, t_ns)], track: [(t_ns, x, z, yaw)] 시각순.

    프레임 시각에서 lag_ns를 뺀 시각의 자세를 정답 사이에서 직선(yaw는 돌려 감은 값)으로 보간한다.
    그 시각 앞뒤 window_ns가 정답 범위를 벗어난 프레임은 뺀다. 그 창 안에서 yaw가 turn_deg를 넘게 변하면
    turning=True다(창 양끝의 보간 값과 창 안의 정답 자세를 모두 본다)."""
    if len(track) < 2:
        return []
    tt = np.array([r[0] for r in track], dtype=np.float64)
    xs = np.array([r[1] for r in track])
    zs = np.array([r[2] for r in track])
    yaw = np.degrees(np.unwrap(np.radians([r[3] for r in track])))
    out = []
    for path, t_ns in frames:
        t = t_ns - lag_ns
        if t - window_ns < tt[0] or t + window_ns > tt[-1]:
            continue
        lo, hi = np.searchsorted(tt, t - window_ns, 'right'), np.searchsorted(tt, t + window_ns, 'left')
        ys = [float(np.interp(t - window_ns, tt, yaw)), float(np.interp(t + window_ns, tt, yaw))]
        ys += [float(v) for v in yaw[lo:hi]]
        y = float(np.interp(t, tt, yaw))
        out.append(FramePose(path, t_ns, t, float(np.interp(t, tt, xs)), float(np.interp(t, tt, zs)),
                             (y + 180.0) % 360.0 - 180.0, max(ys) - min(ys) > turn_deg))
    return out


def align_session(session_dir, truth_path, step=1, lag_ns=FRAME_LAG_NS):
    """(ArenaGeometry, [FramePose]). 프레임은 step개마다 하나씩 쓴다."""
    header, track, events = load_truth(truth_path)
    geo = ArenaGeometry(header, door_open_times(header, events))
    return geo, match_poses(list_session_frames(session_dir)[::max(1, step)], track, lag_ns)


# ------------------------------------------------------------------ 채점 보조

def auroc(score, label):
    """label이 True인 것의 점수가 False인 것보다 클 확률(동점은 반). 한쪽 라벨만 있으면 None."""
    score, label = np.asarray(score, dtype=np.float64), np.asarray(label, dtype=bool)
    n_pos, n_neg = int(label.sum()), int((~label).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    _, inv, cnt = np.unique(score, return_inverse=True, return_counts=True)
    avg_rank = np.cumsum(cnt) - (cnt - 1) / 2.0                # 1부터 세는 평균 순위
    ranks = avg_rank[inv]
    return float((ranks[label].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


# ------------------------------------------------------------------ CLI

def summarize(geo, frames, hfov_deg=HFOV_DEG, strips=8):
    """프레임별 정면 자유 거리로 요약한다. 회전 중 프레임은 거리 통계에서 뺀다."""
    still = [f for f in frames if not f.turning]
    front = np.array([geo.free_distance(f.x, f.z, f.yaw, f.pose_ns) for f in still])
    mid = [strips // 2 - 1, strips // 2]
    # depth_probe의 옛 정의: 가운데 두 띠 각각의 가장 먼 거리 중 가까운 쪽
    strip_front = np.array([min(geo.strip_distances(f.x, f.z, f.yaw, f.pose_ns, hfov_deg, strips)[i] for i in mid)
                            for f in still])
    n = len(still)
    return {'frames': len(frames), 'turning_excluded': len(frames) - n, 'used': n,
            'front_median_m': float(np.median(front)) if n else None,
            'front_lt_1p5_ratio': float((front < 1.5).mean()) if n else None,
            'front_lt_2p5_ratio': float((front < 2.5).mean()) if n else None,
            'front_strips_lt_1p5_ratio': float((strip_front < 1.5).mean()) if n else None}


def _round(obj):
    if isinstance(obj, float):
        return round(obj, 3) + 0.0 if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _round(v) for k, v in obj.items()}
    return obj


def main(argv=None):
    ap = argparse.ArgumentParser(prog='arena_geom', description='정답 기하로 프레임별 정면 자유 거리를 잰다')
    ap.add_argument('session_dir', help='frames 폴더가 든 녹화 폴더')
    ap.add_argument('truth', help='truth.jsonl 경로')
    ap.add_argument('--step', type=int, default=6, help='프레임 N개마다 하나(기본 6)')
    ap.add_argument('--lag-ms', type=float, default=FRAME_LAG_NS / 1e6, help='프레임 지연(ms, 기본 30)')
    ap.add_argument('--out', help='결과 JSON을 저장할 경로')
    args = ap.parse_args(argv)
    if not (Path(args.session_dir) / 'frames').is_dir() or not Path(args.truth).is_file():
        print(f'오류: frames 폴더나 정답 로그가 없습니다: {args.session_dir}, {args.truth}', file=sys.stderr)
        return 2
    try:
        geo, frames = align_session(args.session_dir, args.truth, args.step, int(args.lag_ms * 1e6))
    except ValueError as ex:
        print(f'오류: {ex}', file=sys.stderr)
        return 2
    text = json.dumps(_round({'session': Path(args.session_dir).name, 'step': args.step, **summarize(geo, frames)}),
                      ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text + '\n', encoding='utf-8')
    return 0


if __name__ == '__main__':
    sys.exit(main())
