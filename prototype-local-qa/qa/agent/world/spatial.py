"""공간 그래프: 이번 실행에서 다닌 곳의 지도(노드, 간선, 노드마다 방향 8칸의 상태).

추정 자세(Pose)를 받아 노드를 만들고, 탐색이 다음에 갈 곳을 고른다.
46_맵_학습_설계.md §4의 M1 범위다. 위치 추정이 1분쯤 지나면 틀어지므로 최근 trust_ms 안에
확인한 노드만 믿는다(오래된 노드는 지우지 않고 위치 비교와 경로 찾기에서만 뺀다).
표준 라이브러리와 agent.contracts만 쓴다. 시계·스레드·입력을 쓰지 않고 시각은 인자로 받는다.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from agent.contracts import Pose

SECTORS = 8
UNKNOWN, OPEN, BLOCKED = '?', 'o', 'x'
RADIUS_M = 2.0
"""노드 반경. 이 안은 같은 노드로 본다."""
TRUST_MS = 60_000
"""이 시간 안에 위치를 확인한 노드만 믿는다."""
EDGE_BLOCK_MS = 30_000
"""fail_edge로 막은 간선을 경로 찾기에서 빼는 시간."""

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


class SpatialMap:
    """공간 그래프. 틱 스레드 하나에서만 부른다(자물쇠 없음).

    update는 틱마다 부르고, choose는 탐색이 목표를 고를 때 부른다(choose는 지도를 바꾸지 않는다).
    믿는 노드는 앵커 시각 순으로 유지해 오래된 것을 앞에서 떼므로, 전체 노드가 늘어도 update는 느려지지 않는다.
    """

    def __init__(self, radius_m: float = RADIUS_M, trust_ms: float = TRUST_MS) -> None:
        self._radius = radius_m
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
        """다음 목표. 지금 노드의 모르는 칸이 먼저, 없으면 모르는 칸이 남은 가장 가까운 노드까지의 경로. 지도를 바꾸지 않는다."""
        cur = self._cur
        if cur is None:
            return None
        trusted = [n for n in self._trusted.values()
                   if n.id == cur.id or now_ns - n.anchor_ns <= self._trust_ns]
        k = self._pick_dir(cur, trusted, pose.yaw)
        if k is not None:
            return Target('here', cur.id, k, k * _STEP_DEG, cur.id)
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
                goal = by_id[gid]
                if self._pick_dir(goal, trusted, pose.yaw) is None:
                    continue
                step = gid
                while parent[step] != cur.id:
                    step = parent[step]
                nn = by_id[step]
                return Target('path', step, sector_of(bearing(cur.x, cur.z, nn.x, nn.z)),
                              bearing(pose.x, pose.z, nn.x, nn.z), gid)
            level = nxt
        return None

    def _edge_blocked(self, a: int, b: int, now_ns: int) -> bool:
        t = self._edge_block.get((min(a, b), max(a, b)))
        return t is not None and now_ns - t < EDGE_BLOCK_MS * _MS

    def _pick_dir(self, node: Node, trusted: list[Node], yaw: float) -> Optional[int]:
        """node의 모르는 칸 가운데 '이미 가 본 쪽'을 빼고 고른다.

        막힌 칸에서 먼 칸이 먼저다(벽에 막힌 바로 옆 칸은 같은 벽일 가능성이 높다. 실측: 덜 도는 칸부터
        고르면 벽 앞에서 45도씩 돌며 같은 벽을 계속 밀었다). 그다음은 yaw에서 덜 도는 칸, 같으면 번호가 작은 칸.
        """
        blocked = [j for j in range(SECTORS) if node.dirs[j] == BLOCKED]
        best, best_key = None, None
        for k in range(SECTORS):
            if node.dirs[k] != UNKNOWN:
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
