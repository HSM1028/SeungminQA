"""Game-agnostic visual topological graph and depth-guided frontier navigator.

Pure stdlib + numpy module. Combines visual place embeddings (DINOv2 from
bb['place_vec'] or CPU fallback via fast_place_descriptor) with monocular
inverse-depth grids (agent.perception.depth convention: higher value = closer,
lower value = farther/open) to build a topological graph, detect looping via
novelty decay, and pick frontier headings with optional vertical affordance
bias (ascending stairs/ramps/openings vs flat dead-end walls).
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np

# Matches agent.perception.depth.FRONT_BLOCK / GRID_MAX without importing torch/depth.
DEPTH_GRID_MAX = 10.0
DEPTH_FRONT_BLOCK = 0.6
_EPS = 1e-8


def wrap180(deg: float) -> float:
    """Wrap angle in degrees into (-180, 180]."""
    y = (float(deg) + 180.0) % 360.0 - 180.0
    return 180.0 if y == -180.0 else y


def _normalize_vec(vec: Any) -> np.ndarray:
    """Convert to finite 1D float32 unit vector."""
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        raise ValueError('embedding vector must be non-empty')
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    norm = float(np.linalg.norm(arr))
    if norm <= _EPS:
        out = np.zeros_like(arr, dtype=np.float32)
        out[0] = 1.0
        return out
    return (arr / norm).astype(np.float32, copy=False)


def fast_place_descriptor(image: np.ndarray) -> np.ndarray:
    """Fast CPU 8x8 normalized luminance + gradient place descriptor (L2-normalized float32).

    Works offline with numpy only as a fallback when GPU embeddings (e.g. DINOv2)
    are unavailable. Accepts (H, W, 3/4) RGB(A) or (H, W) grayscale arrays.
    """
    arr = np.asarray(image)
    if arr.ndim == 3 and arr.shape[2] >= 3:
        rgb = arr[:, :, :3]
        # Strided subsample large images before float conversion so tick cost stays sub-ms.
        h, w = rgb.shape[:2]
        sh = max(1, h // 64)
        sw = max(1, w // 64)
        sub = rgb[::sh, ::sw, :].astype(np.float32, copy=False)
        lum = 0.299 * sub[:, :, 0] + 0.587 * sub[:, :, 1] + 0.114 * sub[:, :, 2]
    elif arr.ndim == 2:
        h, w = arr.shape
        sh = max(1, h // 64)
        sw = max(1, w // 64)
        lum = arr[::sh, ::sw].astype(np.float32, copy=False)
    else:
        raise ValueError(f'expected 2D or 3D image array, got shape {arr.shape}')

    lum = np.nan_to_num(lum, nan=0.0, posinf=255.0, neginf=0.0)
    if float(np.max(lum)) > 1.5:
        lum = lum / 255.0
    lum = np.clip(lum, 0.0, 1.0)

    # Pool onto an 8x8 grid deterministically for any H >= 1, W >= 1.
    gh, gw = 8, 8
    h, w = lum.shape
    grid = np.empty((gh, gw), dtype=np.float32)
    for r in range(gh):
        r0 = min(int(h * r / gh), h - 1)
        r1 = max(int(h * (r + 1) / gh), r0 + 1)
        band = lum[r0:r1]
        for c in range(gw):
            c0 = min(int(w * c / gw), w - 1)
            c1 = max(int(w * (c + 1) / gw), c0 + 1)
            grid[r, c] = float(np.mean(band[:, c0:c1]))

    mean = float(np.mean(grid))
    std = float(np.std(grid))
    lum_centered = (grid - mean) / max(std, 0.05)

    # Spatial gradients capture structural layout (doorways, corridors, corners).
    gy = np.zeros_like(grid)
    gx = np.zeros_like(grid)
    gy[1:-1, :] = 0.5 * (grid[2:, :] - grid[:-2, :])
    gy[0, :] = grid[1, :] - grid[0, :]
    gy[-1, :] = grid[-1, :] - grid[-2, :]
    gx[:, 1:-1] = 0.5 * (grid[:, 2:] - grid[:, :-2])
    gx[:, 0] = grid[:, 1] - grid[:, 0]
    gx[:, -1] = grid[:, -1] - grid[:, -2]

    # Small absolute-luminance term keeps uniform images well-conditioned.
    desc = np.concatenate([
        lum_centered.ravel(),
        (2.0 * gx).ravel(),
        (2.0 * gy).ravel(),
        (0.25 * grid).ravel(),
    ]).astype(np.float32, copy=False)
    return _normalize_vec(desc)


def analyze_depth_grid(
    grid: Sequence[Sequence[float]],
    hfov_deg: float = 90.0,
    sectors: int = 3,
) -> dict[str, Any]:
    """Analyze a relative inverse-depth grid (rows x cols, default 9x16).

    Matches agent.perception.depth.grid_from_disparity convention:
      - Row 0 is top of screen, Row R-1 is bottom of screen.
      - Col 0 is left of screen, Col C-1 is right of screen.
      - Higher value = CLOSER (1.0 ~= near floor/wall); 0.0 = far/open.
      - Openness = clip(1.0 - inv_depth, 0.0, 1.0) (higher = farther/more open).

    Returns:
      - sector_open: list[float] openness [0..1] per horizontal FOV sector (left -> right)
      - sector_angles: list[float] relative center angle (deg, 0=center, +=right) per sector
      - sector_vertical: list[float] upper_open_delta [-1..1] per sector
      - upper_open_delta: float mean vertical affordance across columns
        (positive = upper rows significantly more open than lower rows -> ascending
        stairs/ramp/open doorway; ~0 = flat dead-end wall; negative = descending drop)
      - col_open: list[float] per-column openness matching depth.column_cues
      - col_upper_open_delta: list[float] per-column (upper_open - lower_open)
      - front_open: float center openness [0..1]
      - front_blocked: bool center inverse depth >= DEPTH_FRONT_BLOCK
    """
    sectors = max(1, int(sectors))
    try:
        arr = np.asarray(grid, dtype=np.float32)
    except (TypeError, ValueError):
        arr = np.empty((0, 0), dtype=np.float32)

    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        angles = [((i + 0.5) / sectors - 0.5) * float(hfov_deg) for i in range(sectors)]
        return {
            'sector_open': [0.0] * sectors,
            'sector_angles': angles,
            'sector_vertical': [0.0] * sectors,
            'upper_open_delta': 0.0,
            'col_open': [],
            'col_upper_open_delta': [],
            'front_open': 0.0,
            'front_blocked': False,
        }

    arr = np.nan_to_num(arr, nan=0.0, posinf=DEPTH_GRID_MAX, neginf=0.0)
    arr = np.clip(arr, 0.0, DEPTH_GRID_MAX)
    rows, cols = arr.shape

    # Per-column openness matches agent.perception.depth.column_cues:
    # near = max(grid[m][c], grid[m-1][c]), open = clip(1 - near, 0, 1).
    m = rows // 2
    mid_row = arr[m]
    up_row = arr[m - 1] if rows >= 2 else mid_row
    near_col = np.maximum(mid_row, up_row)
    col_open = np.clip(1.0 - near_col, 0.0, 1.0)

    # Center front blockage matches agent.perception.depth.front_score / cues_from_grid.
    lo = cols * 6 // 16
    hi = max(cols * 10 // 16, lo + 1)
    front_inv = float(np.max(mid_row[lo:hi]))
    front_open = float(np.clip(1.0 - front_inv, 0.0, 1.0))
    front_blocked = front_inv >= DEPTH_FRONT_BLOCK

    # Vertical affordance: compare openness of upper rows vs lower rows per column.
    open_grid = np.clip(1.0 - arr, 0.0, 1.0)
    if rows >= 3:
        upper_band = open_grid[:m]
        lower_band = open_grid[m + 1:]
        col_upper = np.mean(upper_band, axis=0)
        col_lower = np.mean(lower_band, axis=0)
        col_delta = col_upper - col_lower
    elif rows == 2:
        col_delta = open_grid[0] - open_grid[1]
    else:
        col_delta = np.zeros(cols, dtype=np.float32)

    sector_open: list[float] = []
    sector_vertical: list[float] = []
    sector_angles: list[float] = []
    for k in range(sectors):
        c0 = min(int(cols * k / sectors), cols - 1)
        c1 = max(int(cols * (k + 1) / sectors), c0 + 1)
        sector_open.append(round(float(np.median(col_open[c0:c1])), 4))
        sector_vertical.append(round(float(np.mean(col_delta[c0:c1])), 4))
        sector_angles.append(round(((k + 0.5) / sectors - 0.5) * float(hfov_deg), 2))

    return {
        'sector_open': sector_open,
        'sector_angles': sector_angles,
        'sector_vertical': sector_vertical,
        'upper_open_delta': round(float(np.mean(col_delta)), 4),
        'col_open': [round(float(v), 4) for v in col_open],
        'col_upper_open_delta': [round(float(v), 4) for v in col_delta],
        'front_open': round(front_open, 4),
        'front_blocked': bool(front_blocked),
    }


@dataclass(frozen=True)
class TopoConfig:
    """Configuration for VisualTopoGraph."""

    merge_cosine: float = 0.90
    sector_deg: float = 45.0
    loop_window: int = 20
    loop_novelty_max: float = 0.15
    vertical_bias_weight: float = 0.35
    min_open_depth: float = 0.35
    visit_decay: float = 1.0
    max_nodes: int = 512
    hfov_deg: float = 90.0

    def __post_init__(self) -> None:
        if not (-1.0 <= self.merge_cosine <= 1.0):
            raise ValueError('merge_cosine must be in [-1, 1]')
        if self.sector_deg <= 0.0 or self.sector_deg > 360.0:
            raise ValueError('sector_deg must be in (0, 360]')
        if self.loop_window < 1:
            raise ValueError('loop_window must be >= 1')
        if not (0.0 <= self.loop_novelty_max <= 1.0):
            raise ValueError('loop_novelty_max must be in [0, 1]')
        if self.max_nodes < 1:
            raise ValueError('max_nodes must be >= 1')
        if not (0.0 < self.visit_decay <= 1.0):
            raise ValueError('visit_decay must be in (0, 1]')


@dataclass
class PlaceNode:
    """Visual topological place node with directional frontier metadata."""

    id: int
    embedding: np.ndarray
    visits: int = 1
    sector_visits: dict[int, int] = field(default_factory=dict)
    sector_open: dict[int, float] = field(default_factory=dict)
    sector_vertical: dict[int, float] = field(default_factory=dict)
    edges: dict[int, set[int]] = field(default_factory=dict)
    last_seen_step: int = 0


@dataclass(frozen=True)
class NavDecision:
    """Navigation decision produced by VisualTopoGraph.step."""

    node_id: int
    is_new_node: bool
    target_yaw_deg: float
    turn_deg: float
    target_sector: int
    score: float
    reason: str
    novelty_rate: float
    looping: bool
    goal_node_id: int


class VisualTopoGraph:
    """Game-agnostic visual topological map with depth-guided frontier selection."""

    _UNKNOWN_OPEN_PRIOR = 0.55
    _BLOCKED_PENALTY = 0.15
    _HOP_DISCOUNT = 0.85

    def __init__(self, config: Optional[TopoConfig] = None) -> None:
        self.config = config or TopoConfig()
        self.num_sectors = max(1, int(round(360.0 / self.config.sector_deg)))
        self._step_deg = 360.0 / self.num_sectors
        self.nodes: dict[int, PlaceNode] = {}
        self.current_node_id: Optional[int] = None
        # Entries: (node_id, sector, is_new_node, is_novel_pair)
        self.recent_history: deque[tuple[int, int, bool, bool]] = deque(maxlen=self.config.loop_window)
        self._next_id = 0
        self._total_steps = 0
        self._novelty_rate = 1.0
        self._looping = False
        self._visit_weights: dict[int, dict[int, float]] = {}

    def sector_of(self, yaw_deg: float) -> int:
        """Map world yaw (deg) to sector index 0..num_sectors-1."""
        return int(((float(yaw_deg) % 360.0) + self._step_deg / 2.0) // self._step_deg) % self.num_sectors

    def sector_center(self, sector: int) -> float:
        """Center yaw in degrees [0, 360) for a sector index."""
        return (int(sector) % self.num_sectors) * self._step_deg

    def mark_sector_blocked(self, node_id: int, yaw_deg: float, open_value: float = 0.05) -> None:
        """Record that moving along yaw_deg from node_id hit an obstacle."""
        node = self.nodes.get(node_id)
        if node is None:
            return
        sec = self.sector_of(yaw_deg)
        clamped = max(0.0, min(1.0, float(open_value)))
        prev = node.sector_open.get(sec)
        node.sector_open[sec] = clamped if prev is None else min(prev, clamped)
        node.sector_visits[sec] = node.sector_visits.get(sec, 0) + 1
        wmap = self._visit_weights.setdefault(node.id, {})
        wmap[sec] = wmap.get(sec, 0.0) + 1.0

    def step(
        self,
        embedding: Any,
        yaw_deg: float,
        depth_grid: Optional[Sequence[Sequence[float]]] = None,
        target_vertical_hint: float = 0.0,
        hfov_deg: Optional[float] = None,
        count_sector_visit: bool = True,
    ) -> NavDecision:
        """Ingest one visual+depth observation and choose the next frontier heading."""
        self._total_steps += 1
        vec = _normalize_vec(embedding)
        yaw = float(yaw_deg) % 360.0
        cur_sec = self.sector_of(yaw)

        # 1. Match existing PlaceNode or create a new one.
        matched = self._match_node(vec)
        if matched is not None:
            node = matched
            node.visits += 1
            node.last_seen_step = self._total_steps
            is_new_node = False
        else:
            node = self._create_node(vec)
            is_new_node = True

        # 2. Update bidirectional topological edge from previous node.
        if self.current_node_id is not None and self.current_node_id != node.id:
            prev = self.nodes.get(self.current_node_id)
            if prev is not None:
                opp_sec = (cur_sec + self.num_sectors // 2) % self.num_sectors
                prev.edges.setdefault(cur_sec, set()).add(node.id)
                node.edges.setdefault(opp_sec, set()).add(prev.id)
        self.current_node_id = node.id

        # 3. Record sector visit and novelty (skip marking swept sectors while turning rapidly in place).
        prior_visits = node.sector_visits.get(cur_sec, 0)
        is_novel_pair = is_new_node or (prior_visits == 0 and count_sector_visit)
        if self.config.visit_decay < 1.0:
            self._decay_visits()
        if count_sector_visit:
            node.sector_visits[cur_sec] = prior_visits + 1
            wmap = self._visit_weights.setdefault(node.id, {})
            wmap[cur_sec] = wmap.get(cur_sec, 0.0) + 1.0

        # 4. Update directional openness & vertical affordance from depth grid.
        if depth_grid is not None:
            fov = float(self.config.hfov_deg if hfov_deg is None else hfov_deg)
            info = analyze_depth_grid(depth_grid, hfov_deg=fov, sectors=3)
            self._ingest_depth(node, yaw, info)

        # 5. Update loop / novelty detector.
        self.recent_history.append((node.id, cur_sec, is_new_node, is_novel_pair))
        w_len = len(self.recent_history)
        self._novelty_rate = sum(1 for item in self.recent_history if item[3]) / w_len
        if w_len >= self.config.loop_window:
            unique_nodes = len({item[0] for item in self.recent_history})
            new_nodes_in_window = sum(1 for item in self.recent_history if item[2])
            low_novelty = self._novelty_rate <= self.config.loop_novelty_max
            trapped = (unique_nodes <= 2 and new_nodes_in_window == 0)
            self._looping = low_novelty or trapped
        else:
            self._looping = False

        # 6. Choose best frontier heading (local sectors vs BFS toward nearest frontier node).
        hint = max(-1.0, min(1.0, float(target_vertical_hint))) if math.isfinite(target_vertical_hint) else 0.0
        target_sec, score, goal_id, vert_aligned = self._select_frontier(node, yaw, cur_sec, hint)
        target_yaw = self.sector_center(target_sec)
        turn = wrap180(target_yaw - yaw)

        if self._looping:
            reason = 'escape_loop'
        elif hint != 0.0 and vert_aligned:
            reason = 'vertical_frontier'
        else:
            reason = 'frontier'

        return NavDecision(
            node_id=node.id,
            is_new_node=is_new_node,
            target_yaw_deg=target_yaw,
            turn_deg=turn,
            target_sector=target_sec,
            score=round(score, 4),
            reason=reason,
            novelty_rate=round(self._novelty_rate, 4),
            looping=self._looping,
            goal_node_id=goal_id,
        )

    def stats(self) -> dict[str, Any]:
        """Summary metrics for diagnostics and telemetry."""
        undirected: set[tuple[int, int]] = set()
        for uid, node in self.nodes.items():
            for neighbors in node.edges.values():
                for vid in neighbors:
                    if vid in self.nodes:
                        undirected.add((min(uid, vid), max(uid, vid)))
        return {
            'nodes': len(self.nodes),
            'edges': len(undirected),
            'novelty_rate': round(self._novelty_rate, 4),
            'looping': self._looping,
            'current_node_id': self.current_node_id,
            'total_steps': self._total_steps,
        }

    # ------------------------------------------------------------ internals

    def _match_node(self, vec: np.ndarray) -> Optional[PlaceNode]:
        best_node: Optional[PlaceNode] = None
        best_sim = -2.0
        for node in self.nodes.values():
            if node.embedding.shape != vec.shape:
                continue
            sim = float(np.dot(vec, node.embedding))
            if sim > best_sim:
                best_sim = sim
                best_node = node
        if best_node is not None and best_sim >= self.config.merge_cosine:
            return best_node
        return None

    def _create_node(self, vec: np.ndarray) -> PlaceNode:
        if len(self.nodes) >= self.config.max_nodes:
            self._evict_oldest()
        nid = self._next_id
        self._next_id += 1
        node = PlaceNode(id=nid, embedding=vec, visits=1, last_seen_step=self._total_steps)
        self.nodes[nid] = node
        self._visit_weights[nid] = {}
        return node

    def _evict_oldest(self) -> None:
        victim_id: Optional[int] = None
        oldest_step = self._total_steps + 1
        for nid, node in self.nodes.items():
            if nid == self.current_node_id:
                continue
            if node.last_seen_step < oldest_step:
                oldest_step = node.last_seen_step
                victim_id = nid
        if victim_id is None:
            victim_id = next(iter(self.nodes))
        self.nodes.pop(victim_id, None)
        self._visit_weights.pop(victim_id, None)
        for node in self.nodes.values():
            for neighbors in node.edges.values():
                neighbors.discard(victim_id)

    def _decay_visits(self) -> None:
        decay = self.config.visit_decay
        for wmap in self._visit_weights.values():
            for sec in list(wmap):
                wmap[sec] *= decay

    def _ingest_depth(self, node: PlaceNode, yaw_deg: float, info: dict[str, Any]) -> None:
        angles = info.get('sector_angles') or ()
        opens = info.get('sector_open') or ()
        verts = info.get('sector_vertical') or ()
        for angle_off, open_val, vert_val in zip(angles, opens, verts):
            sec = self.sector_of(yaw_deg + angle_off)
            if sec in node.sector_open:
                node.sector_open[sec] = round(0.5 * node.sector_open[sec] + 0.5 * float(open_val), 4)
            else:
                node.sector_open[sec] = round(float(open_val), 4)
            if sec in node.sector_vertical:
                node.sector_vertical[sec] = round(0.5 * node.sector_vertical[sec] + 0.5 * float(vert_val), 4)
            else:
                node.sector_vertical[sec] = round(float(vert_val), 4)

    def _effective_visits(self, node: PlaceNode, sector: int) -> float:
        if self.config.visit_decay < 1.0:
            return self._visit_weights.get(node.id, {}).get(sector, 0.0)
        return float(node.sector_visits.get(sector, 0))

    def _score_sector(self, node: PlaceNode, sector: int, hint: float) -> tuple[float, bool]:
        visits = self._effective_visits(node, sector)
        unvisited_bonus = 1.0 / (1.0 + visits)
        observed = sector in node.sector_open
        openness = node.sector_open.get(sector, self._UNKNOWN_OPEN_PRIOR)
        blocked = observed and openness < self.config.min_open_depth

        base = unvisited_bonus * (0.35 + 0.65 * openness)
        if blocked:
            base *= self._BLOCKED_PENALTY

        vert = node.sector_vertical.get(sector, 0.0)
        vert_term = hint * vert
        vert_scale = self._BLOCKED_PENALTY if blocked else 1.0
        vert_bonus = self.config.vertical_bias_weight * vert_term * vert_scale
        vert_aligned = (not blocked) and (vert_term > 0.05)
        return base + vert_bonus, vert_aligned

    def _has_unexplored_frontier(self, node: PlaceNode) -> bool:
        for sec in range(self.num_sectors):
            if node.sector_visits.get(sec, 0) > 0:
                continue
            if sec in node.sector_open and node.sector_open[sec] < self.config.min_open_depth:
                continue
            return True
        return False

    def _best_node_frontier(self, node: PlaceNode, hint: float) -> tuple[int, float, bool]:
        best_sec = 0
        best_score = -1e9
        best_aligned = False
        for sec in range(self.num_sectors):
            sc, aligned = self._score_sector(node, sec, hint)
            if sc > best_score:
                best_score = sc
                best_sec = sec
                best_aligned = aligned
        return best_sec, best_score, best_aligned

    def _bfs_nearest_frontier(self, start: PlaceNode, hint: float) -> Optional[tuple[int, float, int, bool]]:
        """BFS for nearest reachable node with an unexplored open frontier sector.

        Returns (exit_sector_from_start, discounted_score, goal_node_id, vert_aligned) or None.
        """
        visited: set[int] = {start.id}
        queue: deque[tuple[int, int, int]] = deque()
        for sec, neighbors in sorted(start.edges.items()):
            for nid in sorted(neighbors):
                if nid in self.nodes and nid not in visited:
                    visited.add(nid)
                    queue.append((nid, sec, 1))

        best_candidate: Optional[tuple[int, float, int, bool]] = None
        best_dist: Optional[int] = None

        while queue:
            nid, first_sec, dist = queue.popleft()
            if best_dist is not None and dist > best_dist:
                break
            node = self.nodes.get(nid)
            if node is None:
                continue
            if self._has_unexplored_frontier(node):
                _, raw_score, aligned = self._best_node_frontier(node, hint)
                discounted = raw_score * (self._HOP_DISCOUNT ** dist)
                if best_candidate is None or discounted > best_candidate[1]:
                    best_dist = dist
                    best_candidate = (first_sec, discounted, nid, aligned)
            else:
                for neighbors in node.edges.values():
                    for nxt in sorted(neighbors):
                        if nxt in self.nodes and nxt not in visited:
                            visited.add(nxt)
                            queue.append((nxt, first_sec, dist + 1))
        return best_candidate

    def _select_frontier(
        self,
        node: PlaceNode,
        yaw_deg: float,
        cur_sec: int,
        hint: float,
    ) -> tuple[int, float, int, bool]:
        local_has_frontier = self._has_unexplored_frontier(node)

        # Evaluate all local sectors at the current node.
        best_local_sec = cur_sec
        best_local_key = (-1e9, -1e9)
        best_local_score = -1e9
        best_local_aligned = False

        for sec in range(self.num_sectors):
            sc, aligned = self._score_sector(node, sec, hint)
            # When looping, slightly penalize staying on the currently facing sector to break repetition.
            eff_sc = sc - (0.08 if self._looping and sec == cur_sec else 0.0)
            turn_mag = abs(wrap180(self.sector_center(sec) - yaw_deg))
            # Tie-break: when looping prefer turning away; otherwise prefer smaller turn.
            tie = turn_mag if self._looping else -turn_mag
            key = (round(eff_sc, 6), tie)
            if key > best_local_key:
                best_local_key = key
                best_local_sec = sec
                best_local_score = sc
                best_local_aligned = aligned

        # If current node is saturated (no unexplored open sectors), BFS to nearest frontier node.
        remote = self._bfs_nearest_frontier(node, hint)
        if remote is not None:
            r_sec, r_score, r_goal, r_aligned = remote
            if (not local_has_frontier) or (r_score > best_local_score):
                return r_sec, r_score, r_goal, r_aligned

        return best_local_sec, best_local_score, node.id, best_local_aligned
