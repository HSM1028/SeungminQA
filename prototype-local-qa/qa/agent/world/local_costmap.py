"""Ego-centered, world-aligned 2D local occupancy costmap with bounded A* and DWA steering.

Pure game-agnostic spatial memory updated on the tick thread from monocular torso-band
inverse-depth grids (``view['grid']`` paired with ``depth_yaw_deg``), dead-reckoned motion
from held directional controls, and direct collision contact (``blocked``).

Coordinate convention matches ``agent.contracts.Pose``:
  - yaw = 0 deg looks toward +z (north), yaw = +90 deg looks toward +x (east).
  - Grid indices ``(gx, gz)`` keep the player anchored inside center cell ``(half, half)``
    by rolling the array whenever fractional displacement exceeds one cell.
"""
from __future__ import annotations

import heapq
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from typing import Optional

import numpy as np

from agent.perception.depth import CUE_MAX_AGE_MS, THREAT_DIST_K, _fresh_view

GRID_SIZE = 41
CELL_M = 0.40
HALF = GRID_SIZE // 2
LOG_MIN = -2.0
LOG_MAX = 4.0
LOG_FREE = -0.42
LOG_OCC = 1.15
LOG_BUMP = 1.50
OCC_THRESH = 0.70
INFLATE_SOFT = 0.35
HALF_LIFE_S = 6.0
DEPTH_MIN_G = 0.32
RAY_MIN_M = 0.45
RAY_MAX_M = 7.40
WALK_MPS = 3.2
SPRINT_MPS = 5.0
STILL_MOTION_MIN = 0.002
ASTAR_MAX_EXPAND = 320
LOOKAHEAD_M = 2.0
DWA_ANGLES_DEG = (-60.0, -48.0, -36.0, -26.0, -18.0, -10.0, -4.0, 0.0, 4.0, 10.0, 18.0, 26.0, 36.0, 48.0, 60.0)
CLEAR_FWD_THRESH = 0.72

_NEIGHBORS = (
    (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
    (1, 1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (-1, -1, 1.414),
)


def _finite(v) -> bool:
    return isinstance(v, Real) and not isinstance(v, bool) and math.isfinite(v)


def _wrap(deg: float) -> float:
    return ((float(deg) + 180.0) % 360.0) - 180.0


def _torso_peak_g(grid) -> Optional[list[float]]:
    """Return peak torso-band inverse depth per column (larger = closer), ignoring sky and floor rows."""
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
            if not _finite(v):
                return None
            fv = float(v)
            if fv > peak:
                peak = fv
        out.append(peak)
    return out


@dataclass(frozen=True)
class PlanResult:
    """Short-horizon local steering recommendation relative to current camera yaw."""

    steer_bearing_deg: float
    strafe_bias: float          # body-frame lateral dodge [-1 left .. +1 right]
    clearance_fwd: float        # 0..1 forward safety score along goal axis
    speed_scale: float          # 0..1 (<0.7 advises releasing sprint)
    source: str                 # 'clear' | 'astar_dwa' | 'dwa'


class LocalCostmap2D:
    """Rolling world-aligned 2D log-odds occupancy grid with A* + DWA queries."""

    def __init__(self, size: int = GRID_SIZE, cell_m: float = CELL_M, *, half_life_s: float = HALF_LIFE_S) -> None:
        self.size = int(size)
        self.half = self.size // 2
        self.cell_m = float(cell_m)
        self.half_life_s = max(0.5, float(half_life_s))
        self._log = np.zeros((self.size, self.size), dtype=np.float32)
        self._inflated = np.zeros((self.size, self.size), dtype=np.float32)
        self._dirty = False
        self._frac_x = 0.0
        self._frac_z = 0.0
        self._last_ns: Optional[int] = None
        self._last_view_t: Optional[int] = None
        self._last_bump_ns: Optional[int] = None
        self._prev_steer_world: Optional[float] = None
        self._updates = 0
        self._has_obs = False

    def reset(self) -> None:
        """Clear accumulated occupancy memory (e.g. after teleport, loading, or death recovery)."""
        self._log.fill(0.0)
        self._inflated.fill(0.0)
        self._dirty = False
        self._frac_x = 0.0
        self._frac_z = 0.0
        self._last_ns = None
        self._last_view_t = None
        self._last_bump_ns = None
        self._prev_steer_world = None
        self._has_obs = False

    def _roll(self, dx_cells: int, dz_cells: int) -> None:
        if dx_cells == 0 and dz_cells == 0:
            return
        n = self.size
        if abs(dx_cells) >= n or abs(dz_cells) >= n:
            self._log.fill(0.0)
            self._dirty = True
            return
        nxt = np.zeros_like(self._log)
        src_x0 = max(0, dx_cells)
        src_x1 = min(n, n + dx_cells)
        dst_x0 = max(0, -dx_cells)
        dst_x1 = dst_x0 + (src_x1 - src_x0)
        src_z0 = max(0, dz_cells)
        src_z1 = min(n, n + dz_cells)
        dst_z0 = max(0, -dz_cells)
        dst_z1 = dst_z0 + (src_z1 - src_z0)
        nxt[dst_z0:dst_z1, dst_x0:dst_x1] = self._log[src_z0:src_z1, src_x0:src_x1]
        self._log = nxt
        self._dirty = True

    def _to_cell(self, wx_rel: float, wz_rel: float) -> Optional[tuple[int, int]]:
        gx = int(round(self.half + wx_rel / self.cell_m))
        gz = int(round(self.half + wz_rel / self.cell_m))
        if 0 <= gx < self.size and 0 <= gz < self.size:
            return gx, gz
        return None

    def _trace_ray(
        self,
        yaw_deg: float,
        dist_m: float,
        hit_obstacle: bool,
        free_cells: set[tuple[int, int]],
        hit_cells: set[tuple[int, int]],
    ) -> None:
        rad = math.radians(yaw_deg)
        sx, sz = math.sin(rad), math.cos(rad)
        step = self.cell_m * 0.75
        free_end = max(0.0, dist_m - self.cell_m * 0.9)
        origin = (self.half, self.half)
        d = RAY_MIN_M
        while d < free_end:
            cell = self._to_cell(sx * d, sz * d)
            if cell is None:
                break
            if cell != origin:
                free_cells.add(cell)
            d += step
        if hit_obstacle and RAY_MIN_M <= dist_m <= RAY_MAX_M:
            cell = self._to_cell(sx * dist_m, sz * dist_m)
            if cell is not None and cell != origin:
                hit_cells.add(cell)

    def _ensure_inflated(self) -> np.ndarray:
        if not self._dirty:
            return self._inflated
        hard = (self._log >= OCC_THRESH).astype(np.float32)
        padded = np.pad(hard, 1, mode='constant', constant_values=0.0)
        nbr1 = np.maximum.reduce([
            padded[0:-2, 1:-1], padded[2:, 1:-1], padded[1:-1, 0:-2], padded[1:-1, 2:],
        ])
        diag1 = np.maximum.reduce([
            padded[0:-2, 0:-2], padded[0:-2, 2:], padded[2:, 0:-2], padded[2:, 2:],
        ])
        padded2 = np.pad(np.maximum(hard, nbr1), 1, mode='constant', constant_values=0.0)
        ring2 = np.maximum.reduce([
            padded2[0:-2, 1:-1], padded2[2:, 1:-1], padded2[1:-1, 0:-2], padded2[1:-1, 2:],
        ])
        # 1.0 = hard blocked or tight cardinal adjacency, 0.72 = diagonal shoulder graze, 0.35 = soft wall buffer
        inf = np.maximum(hard, np.maximum(nbr1 * 0.92, np.maximum(diag1 * 0.68, ring2 * INFLATE_SOFT)))
        inf[self.half, self.half] = 0.0
        self._inflated = inf
        self._dirty = False
        return inf

    def update(
        self,
        snap: Mapping,
        now_ns: int,
        cur_yaw_deg: Optional[float],
        *,
        move_fwd: float = 0.0,
        move_side: float = 0.0,
        sprinting: bool = False,
        blocked: bool = False,
        in_gameplay: bool = True,
    ) -> None:
        """Advance decay/ego shift and integrate any newly captured depth grid or forward bump."""
        if not in_gameplay or cur_yaw_deg is None or not _finite(cur_yaw_deg):
            if not in_gameplay:
                self.reset()
            return
        if self._last_ns is not None:
            dt_s = (now_ns - self._last_ns) / 1e9
            if dt_s < 0.0 or dt_s > 4.0:
                self.reset()
            elif dt_s > 0.0:
                decay = float(0.5 ** (dt_s / self.half_life_s))
                self._log *= decay
                self._dirty = True
                obs = snap.get('obs')
                sigs = getattr(obs, 'signals', None) if obs is not None else None
                motion = sigs.get('self_motion') if isinstance(sigs, Mapping) else None
                still = _finite(motion) and float(motion) < STILL_MOTION_MIN
                mag = math.hypot(move_fwd, move_side)
                if mag > 1e-3 and not blocked and not still:
                    speed = SPRINT_MPS if (sprinting and move_fwd > 0.2) else WALK_MPS
                    nf, ns = move_fwd / mag, move_side / mag
                    rad = math.radians(float(cur_yaw_deg))
                    wx = (nf * math.sin(rad) + ns * math.cos(rad)) * speed * dt_s
                    wz = (nf * math.cos(rad) - ns * math.sin(rad)) * speed * dt_s
                    self._frac_x += wx
                    self._frac_z += wz
                    sx_c = int(math.trunc(self._frac_x / self.cell_m))
                    sz_c = int(math.trunc(self._frac_z / self.cell_m))
                    if sx_c or sz_c:
                        self._frac_x -= sx_c * self.cell_m
                        self._frac_z -= sz_c * self.cell_m
                        self._roll(sx_c, sz_c)
        self._last_ns = int(now_ns)

        # Register physical collision bump right along the commanded movement vector.
        if blocked and (abs(move_fwd) > 0.2 or abs(move_side) > 0.2):
            if self._last_bump_ns is None or (now_ns - self._last_bump_ns) / 1e6 >= 250.0:
                self._last_bump_ns = int(now_ns)
                rel = math.degrees(math.atan2(move_side, move_fwd))
                rad = math.radians(float(cur_yaw_deg) + rel)
                cell = self._to_cell(math.sin(rad) * 0.65, math.cos(rad) * 0.65)
                if cell is not None and cell != (self.half, self.half):
                    self._log[cell[1], cell[0]] = min(LOG_MAX, float(self._log[cell[1], cell[0]]) + LOG_BUMP)
                    self._dirty = True

        view = _fresh_view(snap, now_ns, CUE_MAX_AGE_MS)
        if view is None:
            return
        vt = view.get('t_ns')
        if vt == self._last_view_t:
            return
        self._last_view_t = vt
        peaks = _torso_peak_g(view.get('grid'))
        if peaks is None:
            return
        dyaw = snap.get('depth_yaw_deg')
        view_yaw = float(dyaw) if _finite(dyaw) else float(cur_yaw_deg)
        hfov_raw = view.get('hfov_deg')
        hfov = max(40.0, min(130.0, float(hfov_raw))) if _finite(hfov_raw) else 80.0
        n = len(peaks)
        free_cells: set[tuple[int, int]] = set()
        hit_cells: set[tuple[int, int]] = set()
        for i, g in enumerate(peaks):
            col_deg = ((i + 0.5) / n - 0.5) * hfov
            if g >= DEPTH_MIN_G:
                dist_m = max(RAY_MIN_M, min(RAY_MAX_M, THREAT_DIST_K / g))
                self._trace_ray(view_yaw + col_deg, dist_m, True, free_cells, hit_cells)
            else:
                self._trace_ray(view_yaw + col_deg, RAY_MAX_M, False, free_cells, hit_cells)
        for gx, gz in free_cells - hit_cells:
            self._log[gz, gx] = max(LOG_MIN, float(self._log[gz, gx]) + LOG_FREE)
        for gx, gz in hit_cells:
            self._log[gz, gx] = min(LOG_MAX, float(self._log[gz, gx]) + LOG_OCC)
        self._dirty = True
        self._has_obs = True
        self._updates += 1

    def ray_clearance(self, world_yaw_deg: float, max_dist_m: float = 2.6) -> float:
        """Return normalized clearance (0 = immediately blocked, 1 = fully clear to ``max_dist_m``)."""
        inf = self._ensure_inflated()
        rad = math.radians(world_yaw_deg)
        sx, sz = math.sin(rad), math.cos(rad)
        step = self.cell_m * 0.75
        d = self.cell_m * 1.1
        worst_penalty = 0.0
        while d <= max_dist_m:
            cell = self._to_cell(sx * d, sz * d)
            if cell is None:
                break
            c = float(inf[cell[1], cell[0]])
            if c >= 0.88:
                return max(0.0, (d - self.cell_m) / max(0.2, max_dist_m))
            weight = 1.0 - 0.45 * (d / max_dist_m)
            worst_penalty = max(worst_penalty, c * weight)
            d += step
        return max(0.0, min(1.0, 1.0 - worst_penalty * 0.75))

    def _nearest_free(self, gx: int, gz: int, inf: np.ndarray, max_r: int = 4) -> Optional[tuple[int, int]]:
        if inf[gz, gx] < 0.88:
            return gx, gz
        best: Optional[tuple[float, int, int]] = None
        for r in range(1, max_r + 1):
            for dz in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    if max(abs(dx), abs(dz)) != r:
                        continue
                    nx, nz = gx + dx, gz + dz
                    if 0 <= nx < self.size and 0 <= nz < self.size and inf[nz, nx] < 0.88:
                        sc = math.hypot(dx, dz) + float(inf[nz, nx])
                        if best is None or sc < best[0]:
                            best = (sc, nx, nz)
            if best is not None:
                return best[1], best[2]
        return None

    def _astar_lookahead(self, goal_wx: float, goal_wz: float, inf: np.ndarray) -> Optional[tuple[float, float]]:
        raw = self._to_cell(goal_wx, goal_wz)
        if raw is None:
            return None
        goal = self._nearest_free(raw[0], raw[1], inf)
        start = (self.half, self.half)
        if goal is None or goal == start:
            return None
        gx_t, gz_t = goal
        open_q: list[tuple[float, float, int, int]] = [(math.hypot(gx_t - start[0], gz_t - start[1]), 0.0, start[0], start[1])]
        g_cost: dict[tuple[int, int], float] = {start: 0.0}
        came: dict[tuple[int, int], tuple[int, int]] = {}
        closest = start
        closest_h = math.hypot(gx_t - start[0], gz_t - start[1])
        expanded = 0
        n = self.size
        while open_q and expanded < ASTAR_MAX_EXPAND:
            _, popped_g, cx, cz = heapq.heappop(open_q)
            cur = (cx, cz)
            if popped_g > g_cost[cur] + 1e-9:
                continue
            if cur == goal:
                closest = cur
                break
            expanded += 1
            base_g = popped_g
            for dx, dz, step_c in _NEIGHBORS:
                nx, nz = cx + dx, cz + dz
                if not (0 <= nx < n and 0 <= nz < n):
                    continue
                cell_pen = float(inf[nz, nx])
                if cell_pen >= 0.90:
                    continue
                ng = base_g + step_c * (1.0 + 2.4 * cell_pen)
                nxt = (nx, nz)
                if ng >= g_cost.get(nxt, 1e9):
                    continue
                g_cost[nxt] = ng
                came[nxt] = cur
                h = math.hypot(gx_t - nx, gz_t - nz)
                if h < closest_h:
                    closest_h = h
                    closest = nxt
                heapq.heappush(open_q, (ng + 1.15 * h, ng, nx, nz))
        if closest == start:
            return None
        path: list[tuple[int, int]] = []
        node = closest
        while node != start and node in came:
            path.append(node)
            node = came[node]
        path.reverse()
        if not path:
            return None
        target_cells = LOOKAHEAD_M / self.cell_m
        pick = path[-1]
        for px, pz in path:
            if math.hypot(px - self.half, pz - self.half) >= target_cells:
                pick = (px, pz)
                break
        return (pick[0] - self.half) * self.cell_m, (pick[1] - self.half) * self.cell_m

    def plan_steering(
        self,
        goal_bearing_deg: float,
        cur_yaw_deg: float,
        *,
        goal_dist_m: float = 5.2,
        max_offset_deg: float = 48.0,
    ) -> Optional[PlanResult]:
        """Compute smooth obstacle-avoiding heading and lateral dodge bias from the 2D costmap."""
        if not self._has_obs or not (_finite(goal_bearing_deg) and _finite(cur_yaw_deg)):
            return None
        base = _wrap(goal_bearing_deg)
        if abs(base) > 65.0:
            self._prev_steer_world = None
            return None
        cy = float(cur_yaw_deg)
        goal_wy = cy + base
        fwd_clear = self.ray_clearance(goal_wy, 2.8)
        left_sh = self.ray_clearance(cy - 24.0, 1.8)
        right_sh = self.ray_clearance(cy + 24.0, 1.8)
        if fwd_clear >= CLEAR_FWD_THRESH and min(left_sh, right_sh) >= 0.58:
            self._prev_steer_world = None
            return PlanResult(base, 0.0, fwd_clear, 1.0, 'clear')

        inf = self._ensure_inflated()
        r = max(1.8, min(5.6, float(goal_dist_m) if _finite(goal_dist_m) else 5.2))
        grad = math.radians(goal_wy)
        la = self._astar_lookahead(math.sin(grad) * r, math.cos(grad) * r, inf)
        if la is not None:
            ref_bearing = _wrap(math.degrees(math.atan2(la[0], la[1])) - cy)
            src = 'astar_dwa'
        else:
            ref_bearing = base
            src = 'dwa'

        prev_rel = _wrap(self._prev_steer_world - cy) if self._prev_steer_world is not None else None
        best_rel = ref_bearing
        best_score = -1e9
        best_clear = fwd_clear
        for cand in DWA_ANGLES_DEG:
            if abs(_wrap(cand - base)) > max_offset_deg:
                continue
            cl = self.ray_clearance(cy + cand, 2.6)
            align_ref = 1.0 - min(1.0, abs(_wrap(cand - ref_bearing)) / 90.0)
            align_goal = 1.0 - min(1.0, abs(_wrap(cand - base)) / 90.0)
            smooth = (0.10 * (1.0 - min(1.0, abs(_wrap(cand - prev_rel)) / 60.0))) if prev_rel is not None else 0.0
            sc = 1.15 * cl + 0.72 * align_ref + 0.25 * align_goal + smooth
            if sc > best_score:
                best_score, best_rel, best_clear = sc, cand, cl

        if best_clear < fwd_clear + 0.08 and fwd_clear >= 0.45:
            best_rel = base
        self._prev_steer_world = cy + best_rel
        asym = right_sh - left_sh
        strafe_bias = 0.0
        if abs(asym) >= 0.26 and min(left_sh, right_sh) < 0.55:
            strafe_bias = max(-1.0, min(1.0, asym * 1.45))
        elif abs(_wrap(best_rel - base)) >= 14.0 and fwd_clear < 0.50:
            strafe_bias = 0.65 if _wrap(best_rel - base) > 0.0 else -0.65
        speed_scale = 1.0 if (fwd_clear >= 0.64 and abs(_wrap(best_rel - base)) < 12.0) else max(0.35, min(0.68, best_clear))
        return PlanResult(best_rel, strafe_bias, fwd_clear, speed_scale, src)

    def best_combat_move_vec(
        self,
        target_bearing_deg: float,
        cur_yaw_deg: float,
        *,
        preferred_strafe_sign: int = 1,
        want_advance: bool = False,
        target_dist_px: Optional[float] = None,
        flank_bearings_deg: Sequence[float] = (),
        lock_fwd: Optional[float] = None,
        lock_side: Optional[float] = None,
        allow_back: bool = True,
    ) -> tuple[float, float]:
        """Pick a collision-aware body-frame ``(fwd, side)`` direction for smooth combat movement."""
        s = 1.0 if preferred_strafe_sign >= 0 else -1.0
        has_lf = _finite(lock_fwd)
        has_ls = _finite(lock_side)
        default_vec = (
            float(lock_fwd) if has_lf else (1.0 if want_advance else 0.0),
            float(lock_side) if has_ls else (0.0 if want_advance else s),
        )
        if not (_finite(target_bearing_deg) and _finite(cur_yaw_deg)):
            return default_vec
        cy = float(cur_yaw_deg)
        if has_lf and has_ls:
            return default_vec
        if has_lf:
            lf = float(lock_fwd)
            raw_cands: tuple[tuple[float, float], ...] = (
                (lf, 0.0), (lf, 0.55 * s), (lf, -0.55 * s), (lf, s), (lf, -s),
            )
        elif has_ls:
            ls = float(lock_side)
            raw_cands = ((0.0, ls), (0.65, ls), (-0.55, ls))
        else:
            raw_cands = (
                (0.0, s), (1.0, 0.55 * s), (0.65, s), (1.0, 0.0),
                (1.0, -0.55 * s), (0.65, -s), (0.0, -s), (-0.55, s), (-0.55, -s),
            )
        candidates = tuple(c for c in raw_cands if allow_back or c[0] >= 0.0) or (default_vec,)
        des_fwd = 0.75 if want_advance else 0.0
        if _finite(target_dist_px):
            td = float(target_dist_px)
            if td < 14.0 and allow_back:
                des_fwd = -0.55
            elif td > 34.0:
                des_fwd = max(des_fwd, 0.55)
        w_fwd = 0.85 if want_advance else 0.55
        w_side = 0.25 if want_advance else 0.35
        best_vec = candidates[0]
        best_sc = -1e9
        for cf, cs in candidates:
            mag = math.hypot(cf, cs)
            if mag <= 1e-6:
                continue
            rel_deg = math.degrees(math.atan2(cs, cf))
            cl = self.ray_clearance(cy + rel_deg, 1.9) if self._has_obs else 0.7
            nf, ns = cf / mag, cs / mag
            sc = 1.25 * cl + w_fwd * (nf * des_fwd) + w_side * (ns * s)
            if want_advance and abs(_wrap(rel_deg - target_bearing_deg)) <= 40.0:
                sc += 0.30
            for fb in flank_bearings_deg:
                if _finite(fb) and abs(_wrap(rel_deg - float(fb))) < 50.0:
                    sc -= 0.45
            if sc > best_sc:
                best_sc = sc
                best_vec = (cf, cs)
        return best_vec

    def stats(self) -> dict:
        occ_cells = int(np.count_nonzero(self._log >= OCC_THRESH))
        return {'updates': self._updates, 'occ_cells': occ_cells, 'size': self.size, 'cell_m': self.cell_m}
