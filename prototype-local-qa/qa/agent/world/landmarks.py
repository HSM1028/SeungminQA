"""표지 기억(M4): 화면의 색 단서로 찾은 목표물(출구의 바닥 판, 단말기 화면)의 세계 좌표를 기억한다.

두 가지를 한다.
- project_to_plane: 그때의 자세와 화면 좌표(u, v)로 시선이 어느 높이의 수평면과 만나는 곳을 계산한다(핀홀 카메라).
- LandmarkMemory: 종류마다 표지 하나의 위치를 쌓고, 나중에 "그쪽으로 가라"의 목표로 내준다.
순수 계산이다(시계, 스레드, 파일을 쓰지 않는다). 시각은 호출하는 쪽이 ns 정수로 준다.
그래서 실행 중과 녹화 재생에서 같은 입력에 같은 결과가 나온다. 표준 라이브러리만 쓴다.

좌표 규약은 agent.world.spatial.bearing을 따른다(+z가 0도, 오른쪽 +x가 90도, 각은 오른쪽으로 커진다).
yaw는 오도메트리와 같다. 카메라가 yaw를 향할 때 앞은 (sin yaw, cos yaw), 오른쪽은 (cos yaw, -sin yaw)다.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

_NS_PER_MS = 1_000_000


def project_to_plane(x: float, z: float, yaw_deg: float, u: float, v: float, pitch_deg: float,
                     hfov_deg: float, vfov_deg: float, eye_m: float, height_m: float,
                     max_dist_m: float = 15.0) -> Optional[tuple[float, float, float, float]]:
    """화면의 한 점(u, v)을 지나는 시선이 높이 height_m의 수평면과 만나는 곳. (lx, lz, dist, heading) 또는 None.

    (x, z)는 카메라의 세계 위치, eye_m은 카메라 높이, yaw_deg는 보는 방향(spatial.bearing과 같은 규약),
    pitch_deg는 아래로 숙인 각(아래가 +). u는 -1..1(오른쪽 +), v는 -1..1(아래 +).
    카메라 좌표의 시선 (오른쪽, 위, 앞) = (tan(hfov/2)·u, -tan(vfov/2)·v, 1)을 pitch만큼 아래로 기울이고
    yaw만큼 돌린다. 시선이 eye_m에서 height_m으로 향할 때(높이 차와 시선의 세로 성분의 부호가 같을 때)만 만난다.
    시선이 수평이거나 반대쪽을 보거나 eye_m == height_m이면 None이고, 수평 거리 dist가 max_dist_m을 넘어도 None이다.
    heading은 [0, 360)의 방위(카메라에서 그 점을 향한 방향)다. u가 0이 아니고 pitch가 있으면
    yaw + atan(u·tan(hfov/2))와 다르다(근사식을 쓰지 않는다).
    """
    right = math.tan(math.radians(hfov_deg) / 2.0) * u
    up = -math.tan(math.radians(vfov_deg) / 2.0) * v
    p = math.radians(pitch_deg)
    fwd_h = math.cos(p) + up * math.sin(p)       # 수평으로 앞
    dy = -math.sin(p) + up * math.cos(p)         # 위
    dh = height_m - eye_m
    if dh == 0.0 or dy == 0.0 or (dh > 0.0) != (dy > 0.0):
        return None
    t = dh / dy
    y = math.radians(yaw_deg)
    dx = fwd_h * math.sin(y) + right * math.cos(y)
    dz = fwd_h * math.cos(y) - right * math.sin(y)
    dist = t * math.hypot(dx, dz)
    if dist > max_dist_m:
        return None
    heading = math.degrees(math.atan2(dx, dz)) % 360.0
    if heading >= 360.0:
        heading = 0.0
    return x + t * dx, z + t * dz, dist, heading


@dataclass(frozen=True)
class LandmarkConfig:
    """표지 기억의 문턱들."""
    update: str = 'latest'
    """'first'면 첫 에피소드에서만 위치를 정하고, 'latest'면 새 에피소드마다 다시 정한다."""
    confirm_frames: int = 3
    """누적으로 이만큼 봐야 쓴다(best)."""
    episode_gap_ms: float = 2000.0
    """직전 관측에서 이보다 오래 끊겼다 다시 보면 새로 본 것(에피소드)이다."""
    backoff_ms: tuple = (30000.0, 60000.0, 120000.0)
    """반박될 때마다 쉬는 시간. 반박이 이보다 많으면 마지막 값."""

    def __post_init__(self) -> None:
        if self.update not in ('first', 'latest'):
            raise ValueError(f"update must be 'first' or 'latest': {self.update!r}")
        if not (self.confirm_frames >= 1):
            raise ValueError(f'confirm_frames must be >= 1: {self.confirm_frames!r}')
        if not (self.episode_gap_ms > 0):
            raise ValueError(f'episode_gap_ms must be > 0: {self.episode_gap_ms!r}')
        if len(self.backoff_ms) == 0:
            raise ValueError('backoff_ms must not be empty')


@dataclass
class Landmark:
    kind: str
    x: float
    z: float
    dist: float          # 지금 위치를 정한 관측의 거리
    first_ns: int
    last_ns: int
    frames: int
    episodes: int
    refutes: int
    retry_ns: int        # 이 시각 전에는 best가 주지 않는다
    src: str
    x0: float            # 이번 실행의 첫 에피소드에서 가장 가까이 본 위치. 실행 사이에 남기는 값이다(표류가 가장 적을 때의 값)
    z0: float
    dist0: float         # 첫 에피소드에서 지금까지 가장 가까이 본 거리(x0, z0를 정한 관측). x, z의 채택과 따로 센다


class LandmarkMemory:
    """종류마다 표지 하나를 기억한다. 한 스레드에서만 부른다. 자물쇠가 없다.

    - 에피소드 안에서는 가장 가까이서 본(dist가 가장 작은) 관측의 위치를 쓴다. 멀리서 본 값이 가까이서 본 값보다
      오차가 크기 때문이다.
    - 'latest'는 새 에피소드가 시작될 때 그 첫 관측으로 위치를 바꾼다(그 안에서는 다시 가까운 값으로).
      'first'는 첫 에피소드에서만 위치를 정한다.
    - 새로 보면(어느 관측이든) 반박 횟수와 쉬는 시간을 지운다.
    - refute는 표지를 지우지 않고 쉬는 시간만 건다(가 봤더니 없더라). 반박이 쌓일수록 오래 쉰다.
    - seed는 지난 실행의 표지를 미리 채운다(src='prior'). 관측 전에만 하고, frames를 그대로 둬서 확정 규칙이 걸린다.
    - 미리 채운 표지는 첫 관측이 위치를 언제나 바꾼다('first'여도). 그 뒤로는 보통 표지와 같다.
    - 미리 채운 표지를 refute하면 지운다(지난 실행의 값을 더 믿지 않는다).
    - x0, z0는 첫 에피소드에서 가장 가까이 본 위치로, 실행 중 쓰는 x, z와 따로 정해 두 번째 에피소드부터는 바꾸지 않는다.
      실행 사이에 남기는 값이다(후반의 위치 표류가 섞이지 않는다).
    - observe, best, refute, get이 돌려주는 Landmark는 내부 객체 그대로다. 밖에서 고치면 기억도 바뀐다
      (사본을 만들지 않는 것이 가장 단순해서다). 읽기만 한다.
    """

    def __init__(self, config: LandmarkConfig = LandmarkConfig()) -> None:
        self._cfg = config
        self._marks: dict[str, Landmark] = {}

    def observe(self, kind: str, t_ns: int, x: float, z: float, dist: float,
                src: str = 'color') -> tuple[Landmark, str]:
        """표지 하나를 봤다. (x, z)는 세계 좌표, dist는 그때 카메라에서의 수평 거리.
        ('new' | 'moved' | 'seen')을 함께 돌려준다. 'moved'는 위치(x, z)가 바뀐 경우다."""
        lm = self._marks.get(kind)
        if lm is None:
            lm = Landmark(kind=kind, x=x, z=z, dist=dist, first_ns=t_ns, last_ns=t_ns, frames=1,
                          episodes=1, refutes=0, retry_ns=0, src=src, x0=x, z0=z, dist0=dist)
            self._marks[kind] = lm
            return lm, 'new'
        if t_ns < lm.last_ns:
            raise ValueError(f't_ns went backwards: {t_ns} < {lm.last_ns}')
        seeded = lm.src == 'prior'
        new_episode = seeded or (t_ns - lm.last_ns) > self._cfg.episode_gap_ms * _NS_PER_MS
        lm.frames += 1
        lm.last_ns = t_ns
        lm.refutes = 0
        lm.retry_ns = 0
        if seeded:
            lm.first_ns = t_ns
            lm.x0, lm.z0, lm.dist0 = x, z, dist      # 첫 실제 관측이 첫 에피소드의 시작이다
        elif not new_episode and lm.episodes == 1 and dist < lm.dist0:
            lm.x0, lm.z0, lm.dist0 = x, z, dist
        if new_episode:
            lm.episodes += 1
            adopt = seeded or self._cfg.update == 'latest'
        else:
            adopt = (self._cfg.update == 'latest' or lm.episodes == 1) and dist < lm.dist
        if not adopt:
            return lm, 'seen'
        moved = (x, z) != (lm.x, lm.z)
        lm.x, lm.z, lm.dist, lm.src = x, z, dist, src
        return lm, 'moved' if moved else 'seen'

    def seed(self, kind: str, x: float, z: float, frames: int) -> Landmark:
        """지난 실행에서 온 표지를 미리 채운다(src='prior'). 그 종류가 이미 있으면 ValueError.
        frames를 그대로 둬서 best의 확정 규칙(frames >= confirm_frames)이 걸린다."""
        if kind in self._marks:
            raise ValueError(f'landmark already exists: {kind!r}')
        lm = Landmark(kind=kind, x=x, z=z, dist=math.inf, first_ns=0, last_ns=0, frames=frames,
                      episodes=0, refutes=0, retry_ns=0, src='prior', x0=x, z0=z, dist0=math.inf)
        self._marks[kind] = lm
        return lm

    def best(self, kind: str, now_ns: int) -> Optional[Landmark]:
        """쓸 수 있는 표지. 확정됐고(frames >= confirm_frames) now_ns >= retry_ns일 때만, 아니면 None."""
        lm = self._marks.get(kind)
        if lm is None or lm.frames < self._cfg.confirm_frames or now_ns < lm.retry_ns:
            return None
        return lm

    def refute(self, kind: str, now_ns: int) -> Optional[Landmark]:
        """그 표지가 틀렸다(가 봤더니 없다). 쉬는 시간을 건다. 표지는 지우지 않는다. 없는 종류면 None.
        미리 채운 표지(src='prior')는 지우고 지운 객체를 돌려준다(refutes는 1, retry_ns는 now_ns)."""
        lm = self._marks.get(kind)
        if lm is None:
            return None
        if lm.src == 'prior':
            del self._marks[kind]
            lm.refutes = 1
            lm.retry_ns = now_ns     # 쉬는 시간이 없다. landmark_refuted의 retry_ms가 0으로 나가게
            return lm
        lm.refutes += 1
        backoff = self._cfg.backoff_ms
        lm.retry_ns = now_ns + int(round(backoff[min(lm.refutes, len(backoff)) - 1] * _NS_PER_MS))
        return lm

    def get(self, kind: str) -> Optional[Landmark]:
        """확정과 쉬는 시간을 따지지 않고 기억된 표지를 그대로 돌려준다."""
        return self._marks.get(kind)

    def stats(self) -> dict:
        """{kind: {'x', 'z', 'frames', 'episodes', 'refutes', 'x0', 'z0'}}. x0, z0는 첫 에피소드에서 가장 가까이 본 위치."""
        return {k: {'x': m.x, 'z': m.z, 'frames': m.frames, 'episodes': m.episodes, 'refutes': m.refutes,
                    'x0': m.x0, 'z0': m.z0}
                for k, m in self._marks.items()}
