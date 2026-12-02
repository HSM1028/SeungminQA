"""공간 그래프: 이번 실행에서 다닌 곳의 지도(노드, 간선, 노드마다 방향 8칸의 상태).

추정 자세(Pose)를 받아 노드를 만들고, 탐색이 다음에 갈 곳을 고른다.
46_맵_학습_설계.md §4의 M1 범위다. 위치 추정이 1분쯤 지나면 틀어지므로 최근 trust_ms 안에
확인한 노드만 믿는다(오래된 노드는 지우지 않고 위치 비교와 경로 찾기에서만 뺀다).
표준 라이브러리와 agent.contracts만 쓴다. 시계·스레드·입력을 쓰지 않고 시각은 인자로 받는다.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Sequence

from agent.contracts import Pose

SECTORS = 8
UNKNOWN, OPEN, BLOCKED = '?', 'o', 'x'
RADIUS_M = 2.0
"""노드 반경. 이 안은 같은 노드로 본다."""
TRUST_MS = 60_000
"""이 시간 안에 위치를 확인한 노드만 믿는다."""
EDGE_BLOCK_MS = 30_000
"""fail_edge로 막은 간선을 경로 찾기에서 빼는 시간."""
OPEN_MIN = 0.5
"""화면으로 본 '먼 정도'가 이 값 이상인 칸만 걸어 본다(생성자 open_min의 기본값)."""
SCAN_COVER = 0.5
"""한 장의 화면이 칸 폭(45도)의 이 비율 이상을 덮어야 그 칸을 '화면으로 봤다'(scanned)고 한다.
가장자리에 띠 하나만 걸친 칸을 다 본 것으로 치지 않기 위해서다."""
SEEN_TOL_DEG = 22.5
"""열려 보이는 칸의 향할 방향에서 이 각 안에 믿는 노드가 있으면 그쪽으로 이미 가 본 것으로 본다."""
SEEN_FAR_M = 15.0
"""'그쪽으로 이미 가 봤다'를 판정하는 최대 거리(생성자 seen_far_m의 기본값). 방 한 변(12 m)보다 조금 길다."""
TOWARD_DEG = 110.0
"""목표 방위에서 이 각 안의 칸을 '목표 쪽'으로 본다. 12-02 EXP-009 녹화의 한 장 기준 근사에서 90, 110, 130도의 차이는 작았다
(통로를 고른 비율 0.52~0.57, 각도만 볼 때 0.39). 근거: artifacts/task/m5pre/m5pick2.txt"""

_STEP_DEG = 360.0 / SECTORS
_MS = 1_000_000


def sector_of(deg: float) -> int:
    """방향(도)이 속한 칸 0..7. 0번 칸의 중심이 0도(+z)이고 45도씩 오른쪽으로, 칸은 중심 ±22.5도."""
    return int(((deg % 360.0) + _STEP_DEG / 2) // _STEP_DEG) % SECTORS


def bearing(x0: float, z0: float, x1: float, z1: float) -> float:
    """(x0,z0)에서 (x1,z1)을 보는 방향, 도, [0, 360). +z가 0도, 오른쪽(+x)이 90도."""
    deg = math.degrees(math.atan2(x1 - x0, z1 - z0)) % 360.0
    return 0.0 if deg >= 360.0 else deg


def _turn(a: float, b: float) -> float:
    """a에서 b까지 도는 각의 크기, [0, 180]."""
    return abs((b - a + 180.0) % 360.0 - 180.0)


@dataclass
class Node:
    id: int
    x: float
    z: float
    visits: int
    """이 노드에 들어온 횟수(만들 때 1)."""
    dirs: list[str]
    """길이 8, UNKNOWN|OPEN|BLOCKED."""
    created_ns: int
    anchor_ns: int
    """위치를 마지막으로 '확실히' 안 시각. 만든 때, 또는 반경 안에 머무는 동안 계속 갱신."""
    view: list[Optional[float]] = field(default_factory=lambda: [None] * SECTORS)
    """길이 8. 화면으로 본 칸별 먼 정도 0..1(여러 번 보면 최댓값), 본 적 없으면 None."""
    prefer: list[Optional[float]] = field(default_factory=lambda: [None] * SECTORS)
    """길이 8. 그 칸에서 view가 가장 컸던 띠의 절대 방위(도), 없으면 None."""
    door: list[bool] = field(default_factory=lambda: [False] * SECTORS)
    """길이 8. 그 칸에서 문이 보였다."""
    door_at: list[Optional[float]] = field(default_factory=lambda: [None] * SECTORS)
    """길이 8. 그 칸에서 마지막으로 본 문의 절대 방위(도). 닫힌 문은 트여 보이지 않아 prefer로는 문을 향하지 못한다."""
    scanned: list[bool] = field(default_factory=lambda: [False] * SECTORS)
    """길이 8. 그 칸 폭의 SCAN_COVER 이상을 화면이 덮은 적이 있다."""

    def dirs_text(self) -> str:
        return ''.join(self.dirs)


@dataclass(frozen=True)
class Target:
    mode: str
    """'here'(지금 노드의 모르는 칸으로) | 'path'(다른 노드까지 경로로)."""
    node: int
    """here: 지금 노드 id. path: 다음에 갈 노드 id."""
    dir: int
    """향할 칸 번호."""
    heading: float
    """향할 방향(도, [0, 360))."""
    goal: int
    """here: 지금 노드 id. path: 최종 목표 노드 id."""
    why: str = 'unknown'
    """고른 까닭. 'door'(문이 보인 칸) | 'open'(멀리 트여 보이고 그쪽으로 안 가 본 칸) | 'unknown'(화면 정보 없는 칸)
    | 'path' | 'revisit'(갈 곳이 다 떨어져 이미 가 본 열린 칸 가운데 가장 덜 가 본 쪽을 다시 간다)
    | 'goal'(choose_toward가 목표 쪽으로 고른 칸. 문이 보인 칸이면 'door')."""


class SpatialMap:
    """공간 그래프. 틱 스레드 하나에서만 부른다(자물쇠 없음).

    update는 틱마다 부르고, choose는 탐색이 목표를 고를 때 부른다(choose는 지도를 바꾸지 않는다).
    믿는 노드는 앵커 시각 순으로 유지해 오래된 것을 앞에서 떼므로, 전체 노드가 늘어도 update는 느려지지 않는다.
    """

    def __init__(self, radius_m: float = RADIUS_M, trust_ms: float = TRUST_MS,
                 open_min: float = OPEN_MIN, seen_far_m: float = SEEN_FAR_M) -> None:
        self._radius = radius_m
        self._open_min = open_min
        self._seen_far = seen_far_m
        self._trust_ns = int(trust_ms * _MS)
        self._nodes: dict[int, Node] = {}
        # 믿는 노드. 앵커가 오래된 순. 지금 노드는 늘 맨 뒤(들어갈 때 뒤로 옮긴다).
        self._trusted: dict[int, Node] = {}
        self._adj: dict[int, set[int]] = {}
        self._edge_count = 0
        self._visits = 0
        self._edge_block: dict[tuple[int, int], int] = {}   # (작은 id, 큰 id) -> 막은 시각
        self._cur: Optional[Node] = None
        self._prev_blocked = False
        self._noted: list[tuple[str, Node]] = []   # set_dir이 바꾼 것. 다음 update가 돌려준다
        self._next_id = 0

    @property
    def current(self) -> Optional[Node]:
        return self._cur

    def node(self, id: int) -> Optional[Node]:
        """오래돼 믿지 않는 노드도 돌려준다."""
        return self._nodes.get(id)

    # ------------------------------------------------------------ 갱신

    def update(self, pose: Pose, blocked: bool, now_ns: int) -> list[tuple[str, Node]]:
        """틱마다 부른다. 바뀐 것을 [(cause, node), ...]로 돌려준다. cause: 'new'|'enter'|'dir'."""
        out: list[tuple[str, Node]] = self._noted
        self._noted = []
        if self._cur is None:
            out.append(('new', self._make(pose, now_ns)))
        elif math.hypot(pose.x - self._cur.x, pose.z - self._cur.z) <= self._radius:
            self._cur.anchor_ns = now_ns
        else:
            left = self._cur
            near = self._nearest_trusted(pose, now_ns, left.id)
            if near is not None:
                near.visits += 1
                self._visits += 1
                near.anchor_ns = now_ns
                self._trusted.pop(near.id, None)
                self._trusted[near.id] = near   # 지금 노드를 맨 뒤로
                self._cur = near
                out.append(('enter', near))
            else:
                out.append(('new', self._make(pose, now_ns)))
            arrive = self._cur
            changed = self._set_open(left, sector_of(bearing(left.x, left.z, arrive.x, arrive.z)))
            self._set_open(arrive, sector_of(bearing(arrive.x, arrive.z, left.x, left.z)))
            self._link(left.id, arrive.id)
            if changed:
                out.append(('dir', left))
        if blocked and not self._prev_blocked:
            node = self._cur
            yaw = pose.move_yaw if pose.move_yaw is not None else pose.yaw
            k = sector_of(yaw)
            if node.dirs[k] == UNKNOWN:
                node.dirs[k] = BLOCKED
                out.append(('dir', node))
        self._prev_blocked = blocked
        self._prune(now_ns)
        return out

    def relocate(self, pose: Pose, now_ns: int) -> list[tuple[str, Node]]:
        """추정 위치가 보정으로 튄 뒤에 부른다. 걸어서 온 것이 아니므로 간선과 열림 칸을 만들지 않고 지금 노드만 옮긴다.

        지금 노드가 없으면 아무것도 하지 않는다(다음 update가 처음 노드를 만든다). 반경 안이면 앵커만 갱신한다.
        반경 밖이면 update와 같게 가장 가까운 믿는 노드로 들어가거나('enter') 새 노드를 만든다('new').
        떠난 노드의 칸은 그대로다. _prune은 이어서 부르는 update가 맡는다.
        """
        if self._cur is None:
            return []
        if math.hypot(pose.x - self._cur.x, pose.z - self._cur.z) <= self._radius:
            self._cur.anchor_ns = now_ns
            return []
        near = self._nearest_trusted(pose, now_ns, self._cur.id)
        if near is None:
            return [('new', self._make(pose, now_ns))]
        near.visits += 1
        self._visits += 1
        near.anchor_ns = now_ns
        self._trusted.pop(near.id, None)
        self._trusted[near.id] = near   # 지금 노드를 맨 뒤로
        self._cur = near
        return [('enter', near)]

    def set_dir(self, id: int, k: int, state: str) -> bool:
        """탐색이 그 노드에서 k칸으로 가 본 결과를 적는다. 모르는 칸만 바꾼다. 바꿨으면 True.

        update의 추론(지나간 방향, 막힌 순간의 진행 방향)은 노드 중심이 아닌 곳에서 출발하면 시도한 칸과
        다른 칸에 적힌다. 그러면 시도한 칸이 모름으로 남아 계속 다시 골라진다(실측: 7분에 칸 160개를 284번 골랐다).
        """
        node = self._nodes.get(id)
        if node is None or state not in (OPEN, BLOCKED) or not 0 <= k < SECTORS or node.dirs[k] != UNKNOWN:
            return False
        node.dirs[k] = state
        self._noted.append(('dir', node))
        return True

    def observe_view(self, yaw_deg: float, strips: Sequence[float], hfov_deg: float, now_ns: int,
                     door_bearing: Optional[float] = None) -> list[int]:
        """지금 노드에 화면 한 장을 적는다. 바뀐 칸 번호(오름차순)를 돌려준다. 지금 노드가 없으면 빈 목록.

        strips는 왼쪽에서 오른쪽으로 n개 세로 띠의 '먼 정도'(0..1)다. 띠 k의 화면 좌표 u=(k+0.5)/n·2−1,
        정면 기준 각 atan(u·tan(hfov/2)), 절대 방위 yaw+그 각이고 그 방위의 칸에 넣는다. 칸의 view는 그 칸에 든
        띠의 최댓값이며 이미 값이 있으면 큰 쪽을 둔다(같으면 그대로). prefer는 view가 갱신될 때만 그 띠의 방위로 바꾼다.
        띠가 하나도 들지 않은 칸의 view·prefer는 건드리지 않는다.
        scanned는 이 한 장이 칸 폭의 SCAN_COVER 이상을 덮었을 때 참으로 한다(여러 장의 덮음을 합치지 않는다).
        door_bearing(정면 기준 도)이 있으면 그 절대 방위 칸의 door를 참으로 한다.
        바뀐 것이 있으면 다음 update가 ('dir', node)로 알린다(set_dir과 같은 방식).
        """
        node = self._cur
        n = len(strips)
        if node is None or n == 0:
            return []
        tan_half = math.tan(math.radians(hfov_deg) / 2)
        edges = [math.degrees(math.atan((2.0 * i / n - 1.0) * tan_half)) for i in range(n + 1)]
        half = _STEP_DEG / 2
        best: dict[int, tuple[float, float]] = {}      # 칸 -> (띠 최댓값, 그 띠의 절대 방위)
        cover = [0.0] * SECTORS
        for i, v in enumerate(strips):
            u = (i + 0.5) / n * 2.0 - 1.0
            deg = (yaw_deg + math.degrees(math.atan(u * tan_half))) % 360.0
            deg = 0.0 if deg >= 360.0 else deg
            k = sector_of(deg)
            if k not in best or v > best[k][0]:
                best[k] = (v, deg)
            left, width = yaw_deg + edges[i], edges[i + 1] - edges[i]
            for s in range(SECTORS):
                d0 = (left - s * _STEP_DEG + 180.0) % 360.0 - 180.0      # 칸 중심에서 띠 왼쪽 끝까지의 각
                cover[s] += max(0.0, min(d0 + width, half) - max(d0, -half))
        changed: set[int] = set()
        for k, (v, deg) in best.items():
            if node.view[k] is None or v > node.view[k]:
                node.view[k], node.prefer[k] = v, deg
                changed.add(k)
        for s in range(SECTORS):
            if cover[s] >= SCAN_COVER * _STEP_DEG - 1e-9 and not node.scanned[s]:
                node.scanned[s] = True
                changed.add(s)
        if door_bearing is not None:
            k = sector_of(yaw_deg + door_bearing)
            node.door_at[k] = (yaw_deg + door_bearing) % 360.0
            if not node.door[k]:
                node.door[k] = True
                changed.add(k)
        if changed:
            self._noted.append(('dir', node))
        return sorted(changed)

    def needs_scan(self, now_ns: int, yaw_deg: Optional[float] = None) -> Optional[float]:
        """지금 노드에 화면으로 안 본(scanned 거짓) 칸이 있으면 향할 절대 방위(도), 다 봤거나 노드가 없으면 None.

        안 본 칸 가운데 하나의 중심 방위를 돌려준다. yaw_deg(지금 향한 방위)를 주면 가장 적게 도는 칸(같으면 번호가
        작은 칸)이고, 안 주면 본 칸에서 가장 먼 칸(같으면 번호가 작은 칸)이다. 같은 입력이면 같은 값이다.
        """
        node = self._cur
        if node is None:
            return None
        todo = [k for k in range(SECTORS) if not node.scanned[k]]
        if not todo:
            return None
        if yaw_deg is not None:
            return min(todo, key=lambda k: (_turn(yaw_deg, k * _STEP_DEG), k)) * _STEP_DEG
        seen = [j for j in range(SECTORS) if node.scanned[j]]

        def gap(k: int) -> int:
            return min((min((k - j) % SECTORS, (j - k) % SECTORS) for j in seen), default=SECTORS)

        return min(todo, key=lambda k: (-gap(k), k)) * _STEP_DEG

    def skip_scan(self) -> bool:
        """훑기를 포기했다. 안 본 칸을 본 것으로 쳐서 이 노드가 '안 본 칸이 남은 노드'로 경로 목표가 되지 않게 한다.

        지금 노드의 모든 칸의 scanned를 참으로 한다. view·dirs·door는 건드리지 않는다. 바뀐 것이 있으면 True.
        """
        node = self._cur
        if node is None or all(node.scanned):
            return False
        node.scanned[:] = [True] * SECTORS
        return True

    def fail_edge(self, a: int, b: int, now_ns: int) -> None:
        """a-b 간선을 양방향으로 EDGE_BLOCK_MS 동안 경로 찾기에서 뺀다. 없는 간선이면 아무 일도 없다."""
        if b in self._adj.get(a, ()):
            self._edge_block[(min(a, b), max(a, b))] = now_ns

    def _make(self, pose: Pose, now_ns: int) -> Node:
        node = Node(self._next_id, pose.x, pose.z, 1, [UNKNOWN] * SECTORS, now_ns, now_ns)
        self._next_id += 1
        self._visits += 1
        self._nodes[node.id] = node
        self._trusted[node.id] = node
        self._adj[node.id] = set()
        self._cur = node
        return node

    def _nearest_trusted(self, pose: Pose, now_ns: int, skip: int) -> Optional[Node]:
        """pose에서 반경 안인 믿는 노드 가운데 가장 가까운 것(같으면 id가 작은 것)."""
        best, best_d = None, 0.0
        for n in self._trusted.values():
            if n.id == skip or now_ns - n.anchor_ns > self._trust_ns:
                continue
            d = math.hypot(pose.x - n.x, pose.z - n.z)
            if d <= self._radius and (best is None or d < best_d or (d == best_d and n.id < best.id)):
                best, best_d = n, d
        return best

    @staticmethod
    def _set_open(node: Node, k: int) -> bool:
        if node.dirs[k] == OPEN:
            return False
        node.dirs[k] = OPEN
        return True

    def _link(self, a: int, b: int) -> None:
        if b not in self._adj[a]:
            self._adj[a].add(b)
            self._adj[b].add(a)
            self._edge_count += 1

    def _prune(self, now_ns: int) -> None:
        """오래된 노드를 믿는 목록 앞에서 뗀다(지도에서는 지우지 않는다)."""
        cur_id = self._cur.id if self._cur is not None else -1
        while self._trusted:
            first = next(iter(self._trusted.values()))
            if first.id == cur_id or now_ns - first.anchor_ns <= self._trust_ns:
                break
            del self._trusted[first.id]

    # ------------------------------------------------------------ 고르기

    def choose(self, pose: Pose, now_ns: int) -> Optional[Target]:
        """다음 목표. 지도를 바꾸지 않는다. 순서는 다음과 같다.

        1. 지금 노드에서 문이 보인 칸, 2. 지금 노드에서 view가 open_min 이상이고 그쪽으로 안 가 본 칸(view 큰 순),
        3. 문·안 가 본 트인 칸이나 안 본 칸이 남은 가장 가까운 노드까지의 경로, 4. 지금 노드에서 화면 정보가 없는 모르는 칸,
        5. 화면 정보 없는 모르는 칸이 남은 가장 가까운 노드까지의 경로,
        6. 지금 노드의 걸어 보지 않은 트인 칸 가운데 가장 덜 가 본 쪽(why 'revisit'), 7. 없으면 None.
        1~3과 6은 걸어 보지 않은(UNKNOWN) 칸만 본다. view가 open_min 미만인 칸은 걸어 보지 않는다.
        '그쪽으로 가 봤다'는 _seen_along으로 판정한다(칸의 향할 방향 ±SEEN_TOL_DEG, 거리 (반경, seen_far_m]에 믿는 노드).
        observe_view를 한 번도 부르지 않았으면 1~3과 6은 아무것도 고르지 않아 4~5가 이전 동작과 같다.
        """
        cur = self._cur
        if cur is None:
            return None
        trusted = [n for n in self._trusted.values()
                   if n.id == cur.id or now_ns - n.anchor_ns <= self._trust_ns]
        got = self._pick_view(cur, trusted, pose.yaw)
        if got is not None:
            return Target('here', cur.id, got[0], self._heading(cur, got[0], got[1]), cur.id, got[1])
        route = self._route(cur, trusted, pose, now_ns, lambda g: self._view_goal(g, trusted, pose.yaw))
        if route is not None:
            return route
        k = self._pick_dir(cur, trusted, pose.yaw)
        if k is not None:
            return Target('here', cur.id, k, self._heading(cur, k), cur.id, 'unknown')
        route = self._route(cur, trusted, pose, now_ns, lambda g: self._pick_dir(g, trusted, pose.yaw) is not None)
        if route is not None:
            return route
        k = self._pick_revisit(cur, trusted, pose.yaw)
        if k is not None:
            return Target('here', cur.id, k, self._heading(cur, k), cur.id, 'revisit')
        return None

    def choose_toward(self, pose: Pose, goal_x: float, goal_z: float, now_ns: int,
                      avoid: frozenset = frozenset()) -> Optional[Target]:
        """지금 노드에서 (goal_x, goal_z) 쪽으로 가장 가까운, 갈 수 있는 칸을 'here' 목표로 돌려준다. 지도를 바꾸지 않는다. 없으면 None.

        지도 그래프의 경로는 쓰지 않는다. 벽·문간·문은 이 목표를 받는 화면 탐색의 hop이 처리한다.
        후보는 BLOCKED가 아니고 avoid((노드 id, 칸 번호))에 없는 칸 가운데 문이 보였거나, 걸어 봤거나(OPEN),
        view가 open_min 이상인 칸이다(choose와 달리 가 본 칸도 후보). 순서는 다음과 같다.
        1. 칸의 방향(_heading)이 목표 방위에서 TOWARD_DEG 안인 '목표 쪽' 칸이 먼저다.
        2. 목표 쪽 칸끼리는 문이 보인 칸, 그다음 view가 큰 칸(view가 None이면 0), 같으면 목표 방위와의 각 차가 작은 칸,
        같으면 pose.yaw에서 덜 도는 칸, 같으면 번호가 작은 칸이다.
        3. 목표 쪽이 아닌 칸끼리는 각 차가 작은 칸, 같으면 pose.yaw에서 덜 도는 칸, 같으면 번호가 작은 칸이다.
        왜: 목표 쪽이 벽일 때 각도만 보면 벽 쪽 칸을 하나씩 걸어 보다 멈추기를 되풀이한다(12-02 EXP-009).
        why는 문이 보인 칸이면 'door'(벽 앞 멈춤 규칙이 문을 막지 않게), 아니면 'goal'이다.
        """
        cur = self._cur
        if cur is None:
            return None
        want = bearing(pose.x, pose.z, goal_x, goal_z)
        best, best_key = None, None
        for k in range(SECTORS):
            if cur.dirs[k] == BLOCKED or (cur.id, k) in avoid:
                continue
            if not (cur.door[k] or cur.dirs[k] == OPEN
                    or (cur.view[k] is not None and cur.view[k] >= self._open_min)):
                continue
            heading = self._heading(cur, k, 'door' if cur.door[k] else 'goal')
            off = _turn(heading, want)
            turn = _turn(pose.yaw, heading)
            if off <= TOWARD_DEG:
                view = cur.view[k] if cur.view[k] is not None else 0.0
                key = (0, not cur.door[k], -view, off, turn, k)
            else:
                key = (1, 0, 0.0, off, turn, k)
            if best_key is None or key < best_key:
                best, best_key = k, key
        if best is None:
            return None
        why = 'door' if cur.door[best] else 'goal'
        return Target('here', cur.id, best, self._heading(cur, best, why), cur.id, why)

    @staticmethod
    def _heading(node: Node, k: int, why: str = 'unknown') -> float:
        """k칸으로 향할 방향. 문을 보러 가면 문의 방위, 아니면 화면으로 본 가장 트인 방위(prefer), 없으면 칸 중심."""
        if why == 'door' and node.door_at[k] is not None:
            return node.door_at[k]
        return node.prefer[k] if node.prefer[k] is not None else k * _STEP_DEG

    def _route(self, cur: Node, trusted: list[Node], pose: Pose, now_ns: int, is_goal) -> Optional[Target]:
        """지금 노드에서 가장 가까운(같으면 id가 작은) 목표 노드까지의 경로에서 첫 걸음을 'path' 목표로 돌려준다."""
        by_id = {n.id: n for n in trusted}
        parent: dict[int, Optional[int]] = {cur.id: None}
        level = [cur.id]
        while level:
            nxt: list[int] = []
            for nid in level:
                for m in sorted(self._adj[nid]):
                    if m in parent or m not in by_id or self._edge_blocked(nid, m, now_ns):
                        continue
                    parent[m] = nid
                    nxt.append(m)
            nxt.sort()
            for gid in nxt:
                if not is_goal(by_id[gid]):
                    continue
                step = gid
                while parent[step] != cur.id:
                    step = parent[step]
                nn = by_id[step]
                return Target('path', step, sector_of(bearing(cur.x, cur.z, nn.x, nn.z)),
                              bearing(pose.x, pose.z, nn.x, nn.z), gid, 'path')
            level = nxt
        return None

    def _pick_view(self, node: Node, trusted: list[Node], yaw: float) -> Optional[tuple[int, str]]:
        """node의 걸어 보지 않은 칸 가운데 문이 보인 칸, 없으면 view가 open_min 이상이고 그쪽으로 안 가 본 칸을 고른다. (칸, why).

        문 칸끼리는 yaw에서 덜 도는 칸, 트인 칸끼리는 view가 큰 칸이 먼저이고 같으면 덜 도는 칸, 그래도 같으면 번호가 작은 칸.
        문 칸은 '이미 가 본 쪽'(_seen_side)을 빼고, 트인 칸은 그쪽으로 이미 가 본 칸(_seen_along이 값을 줌)을 뺀다.
        """
        best, best_key = None, None
        for k in range(SECTORS):
            if node.dirs[k] != UNKNOWN:
                continue
            turn = _turn(yaw, k * _STEP_DEG)
            if node.door[k]:
                key, seen = (0, 0.0, turn), self._seen_side(node, k, trusted)
            elif node.view[k] is not None and node.view[k] >= self._open_min:
                key, seen = (1, -node.view[k], turn), None
            else:
                continue
            if best is not None and key >= best_key:
                continue
            if key[0] == 0 and seen:
                continue
            if key[0] == 1 and self._seen_along(node, self._heading(node, k), trusted) is not None:
                continue
            best, best_key = k, key
        return None if best is None else (best, 'door' if best_key[0] == 0 else 'open')

    def _pick_revisit(self, node: Node, trusted: list[Node], yaw: float) -> Optional[int]:
        """node의 걸어 보지 않은 트인 칸(view가 open_min 이상) 가운데 가장 덜 가 본 쪽을 고른다.

        그쪽으로 가 본 가장 가까운 노드가 가장 먼 칸이 먼저이고, 같으면 view가 큰 칸, 그다음 덜 도는 칸, 번호가 작은 칸.
        그쪽으로 가 본 흔적이 없는 칸은 _pick_view가 이미 골랐을 것이므로 여기서는 흔적이 있는 칸만 본다.
        """
        best, best_key = None, None
        for k in range(SECTORS):
            if node.dirs[k] != UNKNOWN or node.view[k] is None or node.view[k] < self._open_min:
                continue
            d = self._seen_along(node, self._heading(node, k), trusted)
            if d is None:
                continue
            key = (-d, -node.view[k], _turn(yaw, k * _STEP_DEG))
            if best is None or key < best_key:
                best, best_key = k, key
        return best

    def _seen_along(self, node: Node, heading_deg: float, trusted: list[Node]) -> Optional[float]:
        """node에서 heading_deg 방향 ±SEEN_TOL_DEG 안, 거리 (반경, seen_far_m]에 믿는 다른 노드가 있으면 가장 가까운 거리, 없으면 None."""
        best = None
        for n in trusted:
            if n.id == node.id:
                continue
            d = math.hypot(n.x - node.x, n.z - node.z)
            if self._radius < d <= self._seen_far and (best is None or d < best) \
                    and _turn(heading_deg, bearing(node.x, node.z, n.x, n.z)) <= SEEN_TOL_DEG:
                best = d
        return best

    def _view_goal(self, node: Node, trusted: list[Node], yaw: float) -> bool:
        """경로의 목표가 될 노드인가: 문·안 가 본 트인 칸(_pick_view)이 있거나, 화면으로 본 적이 있는데 안 본 모르는 칸이 남았다.

        화면으로 본 적이 없는 노드는 여기서 목표가 아니다(그런 노드는 _pick_dir 쪽 경로가 맡는다).
        """
        if self._pick_view(node, trusted, yaw) is not None:
            return True
        if not any(node.scanned) and all(v is None for v in node.view):
            return False
        return any(node.dirs[k] == UNKNOWN and not node.scanned[k] and not self._seen_side(node, k, trusted)
                   for k in range(SECTORS))

    def _edge_blocked(self, a: int, b: int, now_ns: int) -> bool:
        t = self._edge_block.get((min(a, b), max(a, b)))
        return t is not None and now_ns - t < EDGE_BLOCK_MS * _MS

    def _pick_dir(self, node: Node, trusted: list[Node], yaw: float) -> Optional[int]:
        """node의 모르는 칸 가운데 '이미 가 본 쪽'을 빼고 고른다.

        막힌 칸에서 먼 칸이 먼저다(벽에 막힌 바로 옆 칸은 같은 벽일 가능성이 높다. 실측: 덜 도는 칸부터
        고르면 벽 앞에서 45도씩 돌며 같은 벽을 계속 밀었다). 그다음은 yaw에서 덜 도는 칸, 같으면 번호가 작은 칸.
        화면으로 본 칸(view가 None이 아닌 칸)은 _pick_view가 맡으므로 여기서 빼고, 화면 정보가 없는 칸만 본다.
        """
        blocked = [j for j in range(SECTORS) if node.dirs[j] == BLOCKED]
        best, best_key = None, None
        for k in range(SECTORS):
            if node.dirs[k] != UNKNOWN or node.view[k] is not None:
                continue
            clear = min((min((k - j) % SECTORS, (j - k) % SECTORS) for j in blocked), default=SECTORS)
            key = (-clear, _turn(yaw, k * _STEP_DEG))
            if best is not None and key >= best_key:
                continue
            if self._seen_side(node, k, trusted):
                continue
            best, best_key = k, key
        return best

    def _seen_side(self, node: Node, k: int, trusted: list[Node]) -> bool:
        """node에서 k칸 중심 방향 ±22.5도 안, 거리 (반경, 2×반경]에 믿는 다른 노드가 있다."""
        center = k * _STEP_DEG
        for n in trusted:
            if n.id == node.id:
                continue
            d = math.hypot(n.x - node.x, n.z - node.z)
            if self._radius < d <= 2 * self._radius \
                    and _turn(center, bearing(node.x, node.z, n.x, n.z)) <= _STEP_DEG / 2:
                return True
        return False

    # ------------------------------------------------------------ 통계

    def stats(self) -> dict:
        cur = self._cur
        return {
            'nodes': len(self._nodes),
            'trusted': len(self._trusted),
            'edges': self._edge_count,
            'visits': self._visits,
            'unknown': cur.dirs.count(UNKNOWN) if cur is not None else 0,
            'current': cur.id if cur is not None else None,
        }
