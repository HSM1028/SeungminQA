"""Persistent 360-degree multi-threat tracker and utility-based target selector (aim-only).

Fuses fast perception markers (primary skulls, primary + alternate weak chevrons, occluded cover
diamonds, horizontal HP bars), all alerted minimap radar pips, optional external object detector
boxes (``bb['targets']``), settled ``visual_aim`` cues, and directional hit arcs into world-yaw
tracks with angular smoothing, occlusion memory, and switch hysteresis.

NEVER authorizes firing — all firing gates stay strictly in frozen safety / reticle contracts.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from typing import Any, Optional

from agent.perception.depth import CUE_MAX_AGE_MS, LOOK_SETTLE_MS, _fresh_view

MATCH_DEG = 14.0
RADAR_ASSOC_DEG = 16.0
CHEVRON_PITCH_MATCH_DEG = 6.0
TRACK_TTL_MS = 2200.0
HIT_BOOST_HALF_LIFE_MS = 1400.0
OCCLUDE_HOLD_MS = 2500.0
HYSTERESIS_BONUS = 0.38
ON_SCREEN_HALF_FOV_DEG = 39.0
VISUAL_AIM_MAX_AGE_MS = 500.0
VISUAL_AIM_MIN_PROB = 0.55
EXT_TARGETS_MAX_AGE_MS = 500.0
MAX_TRACKS = 12
EMA_ALPHA = 0.55

_KIND_WEIGHT: dict[str, float] = {
    'skull': 1.15,
    'chevron': 0.88,
    'hpbar': 0.68,
    'detector': 0.62,
    'hit': 0.72,
    'radar': 0.56,
    'cover': 0.46,
    'visual': 0.42,
}
_KIND_PRIORITY: dict[str, int] = {
    'skull': 6,
    'chevron': 5,
    'hpbar': 4,
    'detector': 3,
    'cover': 2,
    'visual': 1,
    'radar': 0,
    'hit': 0,
}


def _finite(v: Any) -> bool:
    return isinstance(v, Real) and not isinstance(v, bool) and math.isfinite(v)


def _wrap(deg: float) -> float:
    return ((float(deg) + 180.0) % 360.0) - 180.0


def _diff(a: float, b: float) -> float:
    return abs(_wrap(a - b))


@dataclass
class _Det:
    rel_yaw: float
    pitch_deg: Optional[float]
    kind: str
    dist_px: Optional[float]
    visual: bool
    confirmed_single: bool = False
    is_hit: bool = False
    from_radar: bool = False


@dataclass
class ThreatTrack:
    track_id: int
    world_yaw: float
    pitch_deg: float
    has_pitch: bool
    kind: str
    dist_px: Optional[float]
    hits: int
    visual_hits: int
    first_ns: int
    last_ns: int
    last_visual_ns: Optional[int]
    hit_boost: float
    occluded_until_ns: int = 0
    chevron_hits: int = 0
    last_chevron_ns: Optional[int] = None
    radar_dist_px: Optional[float] = None
    last_radar_ns: Optional[int] = None


@dataclass(frozen=True)
class ThreatDecision:
    """Highest-utility tracked threat expressed relative to current camera yaw."""

    track_id: int
    rel_yaw_deg: float
    pitch_deg: float
    has_pitch: bool
    dist_px: Optional[float]
    kind: str
    utility: float
    on_screen: bool
    confirmed_visual: bool
    occluded: bool
    threat_count: int
    flank_bearings_deg: tuple[float, ...]
    nearest_off_axis: Optional[tuple[float, float]] = None   # (rel_yaw_deg, dist_px)
    has_radar_dist: bool = False
    radar_dist_px: Optional[float] = None
    last_radar_ns: Optional[int] = None


class MultiThreatTracker:
    """Maintains smoothed world-yaw tracks across all active hostile perception cues."""

    def __init__(self) -> None:
        self._tracks: list[ThreatTrack] = []
        self._next_id = 1
        self._active_id: Optional[int] = None
        self._last_ns: Optional[int] = None
        self._last_fid: Any = None
        self._last_ext_key: Optional[tuple[int, Any]] = None
        self._last_va_key: Optional[tuple[int, Any]] = None
        self._episode: Optional[int] = None
        self.last_decision: Optional[ThreatDecision] = None

    def reset(self) -> None:
        self._tracks.clear()
        self._active_id = None
        self._last_ns = None
        self._last_fid = None
        self._last_ext_key = None
        self._last_va_key = None
        self._episode = None
        self.last_decision = None

    @staticmethod
    def _estimate_dist_px_from_grid(snap: Mapping, now_ns: int, rel_yaw: float, pitch_deg: float) -> Optional[float]:
        view = _fresh_view(snap, now_ns, CUE_MAX_AGE_MS)
        if view is None:
            return None
        grid = view.get('grid')
        if not isinstance(grid, Sequence) or isinstance(grid, (str, bytes)) or len(grid) < 3:
            return None
        rows = len(grid)
        if not isinstance(grid[0], Sequence) or len(grid[0]) < 6:
            return None
        cols = len(grid[0])
        hfov = float(view['hfov_deg']) if _finite(view.get('hfov_deg')) else 80.0
        vfov = hfov * 9.0 / 16.0
        c = max(0, min(cols - 1, int((rel_yaw / max(20.0, hfov) + 0.5) * cols)))
        r = max(0, min(rows - 1, int(((pitch_deg + 4.0) / max(15.0, vfov) + 0.5) * rows)))
        row_seq = grid[r]
        if c >= len(row_seq) or not _finite(row_seq[c]) or float(row_seq[c]) < 0.08:
            return None
        # Map relative inverse depth g onto comparable minimap pixel scale (~10..70 px)
        est_m = max(1.5, min(28.0, 2.0 / float(row_seq[c])))
        return est_m * 2.4

    def _collect(
        self,
        snap: Mapping,
        now_ns: int,
        last_look_ns: Any,
    ) -> tuple[list[_Det], list[tuple[float, float]]]:
        obs = snap.get('obs')
        sigs = getattr(obs, 'signals', None) if obs is not None else None
        if not isinstance(sigs, Mapping):
            return [], []
        dets: list[_Det] = []
        radar_pips: list[tuple[float, float]] = []

        raw_alerts = sigs.get('threat_alerts')
        if isinstance(raw_alerts, (list, tuple)) and raw_alerts:
            for item in raw_alerts:
                if isinstance(item, (list, tuple)) and len(item) >= 2 and _finite(item[0]) and _finite(item[1]):
                    b, d = _wrap(float(item[0])), float(item[1])
                    if d >= 0.0:
                        radar_pips.append((b, d))
        else:
            ab, ad = sigs.get('threat_alert_bearing_deg'), sigs.get('threat_alert_dist')
            if _finite(ab) and _finite(ad) and float(ad) >= 0.0:
                radar_pips.append((_wrap(float(ab)), float(ad)))

        def _assoc_radar(ry: float, pitch: float) -> tuple[Optional[float], bool]:
            best_d: Optional[float] = None
            best_err = RADAR_ASSOC_DEG + 1.0
            for rb, rd in radar_pips:
                err = _diff(ry, rb)
                if err <= RADAR_ASSOC_DEG and (err < best_err - 1e-6 or (abs(err - best_err) <= 1e-6 and (best_d is None or rd < best_d))):
                    best_err, best_d = err, rd
            if best_d is not None:
                return best_d, True
            return self._estimate_dist_px_from_grid(snap, now_ns, ry, pitch), False

        if sigs.get('enemy_seen') is True and _finite(sigs.get('enemy_yaw')):
            ey = _wrap(float(sigs['enemy_yaw']))
            ep = float(sigs['enemy_pitch']) if _finite(sigs.get('enemy_pitch')) else 0.0
            ed, e_rad = _assoc_radar(ey, ep)
            dets.append(_Det(ey, ep, 'skull', ed, visual=True, confirmed_single=True, from_radar=e_rad))
        if sigs.get('enemy_chevron') is True and _finite(sigs.get('enemy_chevron_yaw')):
            cy = _wrap(float(sigs['enemy_chevron_yaw']))
            cp = float(sigs['enemy_chevron_pitch']) if _finite(sigs.get('enemy_chevron_pitch')) else 0.0
            cd, c_rad = _assoc_radar(cy, cp)
            dets.append(_Det(cy, cp, 'chevron', cd, visual=True, from_radar=c_rad))
        alts = sigs.get('enemy_chevron_alts')
        if isinstance(alts, (list, tuple)):
            for item in alts:
                if isinstance(item, (list, tuple)) and len(item) >= 2 and _finite(item[0]) and _finite(item[1]):
                    ay, ap = _wrap(float(item[0])), float(item[1])
                    ad_val, a_rad = _assoc_radar(ay, ap)
                    dets.append(_Det(ay, ap, 'chevron', ad_val, visual=True, from_radar=a_rad))
        if sigs.get('enemy_hpbar') is True and _finite(sigs.get('enemy_hpbar_yaw')):
            hy = _wrap(float(sigs['enemy_hpbar_yaw']))
            hp = float(sigs['enemy_hpbar_pitch']) if _finite(sigs.get('enemy_hpbar_pitch')) else 0.0
            hd, h_rad = _assoc_radar(hy, hp)
            dets.append(_Det(hy, hp, 'hpbar', hd, visual=True, from_radar=h_rad))
        if sigs.get('enemy_cover') is True and _finite(sigs.get('enemy_cover_yaw')):
            vy = _wrap(float(sigs['enemy_cover_yaw']))
            vp = float(sigs['enemy_cover_pitch']) if _finite(sigs.get('enemy_cover_pitch')) else 0.0
            vd, v_rad = _assoc_radar(vy, vp)
            dets.append(_Det(vy, vp, 'cover', vd, visual=True, from_radar=v_rad))

        # Optional pluggable external detector boxes (e.g. RT-DETR in bb['targets'], aim-only).
        ext = snap.get('targets')
        if isinstance(ext, Mapping) and _finite(ext.get('t_ns')):
            et = float(ext['t_ns'])
            ext_key = (int(et), ext.get('frame_id'))
            settled_ext = not (_finite(last_look_ns) and et <= float(last_look_ns) + LOOK_SETTLE_MS * 1e6)
            if ext_key != self._last_ext_key and settled_ext and 0.0 <= (now_ns - et) / 1e6 <= EXT_TARGETS_MAX_AGE_MS:
                self._last_ext_key = ext_key
                items = ext.get('items')
                if isinstance(items, (list, tuple)):
                    for it in items[:6]:
                        if not isinstance(it, Mapping) or not _finite(it.get('yaw_deg')):
                            continue
                        link = it.get('link')
                        if link is not None and isinstance(link, (list, tuple)) and not link:
                            continue
                        dy = _wrap(float(it['yaw_deg']))
                        dp = float(it['pitch_deg']) if _finite(it.get('pitch_deg')) else 0.0
                        dd, d_rad = _assoc_radar(dy, dp)
                        dets.append(_Det(dy, dp, 'detector', dd, visual=True, from_radar=d_rad))

        va = snap.get('visual_aim')
        if isinstance(va, Mapping) and _finite(va.get('t_ns')) and _finite(va.get('prob')) and _finite(va.get('yaw_deg')):
            vt = float(va['t_ns'])
            va_key = (int(vt), va.get('frame_id'))
            settled_va = not (_finite(last_look_ns) and vt <= float(last_look_ns) + LOOK_SETTLE_MS * 1e6)
            if (va_key != self._last_va_key and settled_va
                    and 0.0 <= (now_ns - vt) / 1e6 <= VISUAL_AIM_MAX_AGE_MS
                    and float(va['prob']) >= VISUAL_AIM_MIN_PROB):
                self._last_va_key = va_key
                vy = _wrap(float(va['yaw_deg']))
                vp = float(va['pitch_deg']) if _finite(va.get('pitch_deg')) else 0.0
                vd_va, va_rad = _assoc_radar(vy, vp)
                dets.append(_Det(vy, vp, 'visual', vd_va, visual=True, from_radar=va_rad))

        for rb, rd in radar_pips:
            dets.append(_Det(rb, None, 'radar', rd, visual=False, confirmed_single=True, from_radar=True))

        hit_deg = sigs.get('hit_direction_deg')
        if _finite(hit_deg):
            dets.append(_Det(_wrap(float(hit_deg)), None, 'hit', None, visual=False, confirmed_single=True, is_hit=True))
        return dets, radar_pips

    def update(
        self,
        snap: Mapping,
        now_ns: int,
        cur_yaw_deg: Optional[float],
        *,
        last_look_ns: Any = None,
    ) -> Optional[ThreatDecision]:
        """Ingest current observation cues and return the top-utility target decision."""
        obs = snap.get('obs')
        sigs = getattr(obs, 'signals', None) if obs is not None else None
        if not isinstance(sigs, Mapping) or sigs.get('combat') is not True or cur_yaw_deg is None or not _finite(cur_yaw_deg):
            if self._tracks or self.last_decision is not None:
                self.reset()
            return None
        since = snap.get('combat_since_ns')
        ep = int(since) if _finite(since) else None
        if ep != self._episode:
            self.reset()
            self._episode = ep

        cy = float(cur_yaw_deg)
        if self._last_ns is not None:
            dt_ms = (now_ns - self._last_ns) / 1e6
            if dt_ms < 0.0 or dt_ms > 5000.0:
                self.reset()
                self._episode = ep
            elif dt_ms > 0.0:
                decay = float(0.5 ** (dt_ms / HIT_BOOST_HALF_LIFE_MS))
                for tr in self._tracks:
                    tr.hit_boost *= decay
        self._last_ns = int(now_ns)

        # Synchronize cyan cover-occluded world yaws emitted by combat safety leaves.
        raw_cyan = snap.get('combat_cyan_world_yaw')
        cyan_yaws: list[float] = []
        if isinstance(raw_cyan, list):
            for item in raw_cyan:
                if (isinstance(item, Mapping) and _finite(item.get('yaw')) and _finite(item.get('t_ns'))
                        and (ep is None or float(item['t_ns']) >= ep)
                        and 0.0 <= (now_ns - float(item['t_ns'])) / 1e6 <= OCCLUDE_HOLD_MS):
                    cyan_yaws.append(float(item['yaw']))

        fid = getattr(obs, 'frame_id', None)
        obs_t = getattr(obs, 't_ns', None)
        obs_settled = not (_finite(last_look_ns) and _finite(obs_t) and float(obs_t) <= float(last_look_ns) + LOOK_SETTLE_MS * 1e6)
        new_frame = fid is None or fid != self._last_fid
        if new_frame and obs_settled:
            self._last_fid = fid
            dets, _ = self._collect(snap, now_ns, last_look_ns)
            used_tracks: set[int] = set()
            radar_updated_tracks: set[int] = set()
            for det in dets:
                wy = _wrap(cy + det.rel_yaw)
                if det.is_hit:
                    matched_any = False
                    for tr in self._tracks:
                        if _diff(tr.world_yaw, wy) <= 35.0:
                            tr.hit_boost = min(1.5, max(tr.hit_boost, 1.0))
                            matched_any = True
                    if matched_any:
                        continue
                best_tr: Optional[ThreatTrack] = None
                best_err = max(MATCH_DEG, RADAR_ASSOC_DEG) + 1.0
                for tr in self._tracks:
                    tol = RADAR_ASSOC_DEG if det.kind == 'radar' else MATCH_DEG
                    if (det.kind == 'chevron' and tr.kind == 'chevron'
                            and tr.has_pitch and det.pitch_deg is not None
                            and abs(det.pitch_deg - tr.pitch_deg) > CHEVRON_PITCH_MATCH_DEG):
                        continue
                    err = _diff(tr.world_yaw, wy)
                    if err <= tol and err < best_err and (tr.track_id not in used_tracks or det.kind == 'radar'):
                        best_err, best_tr = err, tr
                if best_tr is not None:
                    delta = _wrap(wy - best_tr.world_yaw)
                    dup_radar = det.kind == 'radar' and best_tr.track_id in radar_updated_tracks
                    closer_dup = dup_radar and det.dist_px is not None and (best_tr.radar_dist_px is None or det.dist_px < best_tr.radar_dist_px)
                    if det.kind != 'radar' or (best_tr.kind in ('radar', 'hit') and (not dup_radar or closer_dup)):
                        best_tr.world_yaw = _wrap(best_tr.world_yaw + EMA_ALPHA * delta)
                    prev_has_pitch = best_tr.has_pitch
                    prev_pitch = best_tr.pitch_deg
                    if det.pitch_deg is not None:
                        best_tr.pitch_deg = (best_tr.pitch_deg + EMA_ALPHA * (det.pitch_deg - best_tr.pitch_deg)) if best_tr.has_pitch else det.pitch_deg
                        best_tr.has_pitch = True
                    if det.dist_px is not None:
                        if det.from_radar:
                            if best_tr.track_id in radar_updated_tracks and best_tr.radar_dist_px is not None:
                                kept = min(best_tr.radar_dist_px, det.dist_px)
                                best_tr.radar_dist_px = kept
                                best_tr.dist_px = min(best_tr.dist_px, kept) if best_tr.dist_px is not None else kept
                            else:
                                best_tr.radar_dist_px = det.dist_px
                                best_tr.dist_px = det.dist_px
                                radar_updated_tracks.add(best_tr.track_id)
                            best_tr.last_radar_ns = int(now_ns)
                        else:
                            best_tr.dist_px = det.dist_px if best_tr.dist_px is None else (0.5 * best_tr.dist_px + 0.5 * det.dist_px)
                    if _KIND_PRIORITY.get(det.kind, 0) >= _KIND_PRIORITY.get(best_tr.kind, 0):
                        best_tr.kind = det.kind
                    best_tr.last_ns = int(now_ns)
                    best_tr.hits += 1
                    if det.visual:
                        best_tr.visual_hits += 1
                        best_tr.last_visual_ns = int(now_ns)
                    if det.kind == 'chevron':
                        pitch_ok = (best_tr.last_chevron_ns is not None
                                    and (now_ns - best_tr.last_chevron_ns) / 1e6 <= 650.0
                                    and prev_has_pitch and det.pitch_deg is not None
                                    and abs(det.pitch_deg - prev_pitch) <= CHEVRON_PITCH_MATCH_DEG)
                        best_tr.chevron_hits = (best_tr.chevron_hits + 1) if pitch_ok else 1
                        best_tr.last_chevron_ns = int(now_ns)
                    if det.is_hit:
                        best_tr.hit_boost = min(1.5, max(best_tr.hit_boost, 1.0))
                    used_tracks.add(best_tr.track_id)
                else:
                    tr = ThreatTrack(
                        track_id=self._next_id,
                        world_yaw=wy,
                        pitch_deg=float(det.pitch_deg) if det.pitch_deg is not None else 0.0,
                        has_pitch=det.pitch_deg is not None,
                        kind=det.kind,
                        dist_px=det.dist_px,
                        hits=2 if det.confirmed_single else 1,
                        visual_hits=1 if det.visual else 0,
                        first_ns=int(now_ns),
                        last_ns=int(now_ns),
                        last_visual_ns=int(now_ns) if det.visual else None,
                        hit_boost=1.0 if det.is_hit else 0.0,
                        chevron_hits=1 if det.kind == 'chevron' else 0,
                        last_chevron_ns=int(now_ns) if det.kind == 'chevron' else None,
                        radar_dist_px=det.dist_px if (det.from_radar and det.dist_px is not None) else None,
                        last_radar_ns=int(now_ns) if (det.from_radar and det.dist_px is not None) else None,
                    )
                    self._next_id += 1
                    self._tracks.append(tr)
                    used_tracks.add(tr.track_id)
                    if det.from_radar and det.dist_px is not None:
                        radar_updated_tracks.add(tr.track_id)

        # Prune expired tracks and refresh occlusion tags.
        fresh: list[ThreatTrack] = []
        for tr in self._tracks:
            age_ms = (now_ns - tr.last_ns) / 1e6
            if 0.0 <= age_ms <= TRACK_TTL_MS:
                if cyan_yaws and any(_diff(tr.world_yaw, cw) < MATCH_DEG for cw in cyan_yaws):
                    tr.occluded_until_ns = max(tr.occluded_until_ns, int(now_ns + 400_000_000))
                elif not cyan_yaws:
                    tr.occluded_until_ns = 0
                if tr.last_radar_ns is not None and (now_ns - tr.last_radar_ns) / 1e6 > TRACK_TTL_MS:
                    tr.radar_dist_px = None
                    tr.last_radar_ns = None
                if tr.last_chevron_ns is not None and (now_ns - tr.last_chevron_ns) / 1e6 > 650.0:
                    tr.chevron_hits = 0
                if tr.last_visual_ns is not None and (now_ns - tr.last_visual_ns) / 1e6 > 650.0 and tr.kind not in ('radar', 'hit'):
                    tr.kind = 'radar' if tr.radar_dist_px is not None else 'hit'
                    tr.visual_hits = 0
                    tr.chevron_hits = 0
                fresh.append(tr)
        if len(fresh) > MAX_TRACKS:
            fresh.sort(key=lambda t: (t.last_ns, t.hits), reverse=True)
            fresh = fresh[:MAX_TRACKS]
        self._tracks = fresh

        self.last_decision = self.select_primary(cy, now_ns)
        return self.last_decision

    def _score(self, tr: ThreatTrack, rel_yaw: float, now_ns: int) -> tuple[float, bool]:
        age_s = max(0.0, (now_ns - tr.last_ns) / 1e9)
        on_screen = abs(rel_yaw) <= ON_SCREEN_HALF_FOV_DEG
        prox = 1.65 / (1.0 + (tr.dist_px / 28.0)) if tr.dist_px is not None else 0.60
        base_w = _KIND_WEIGHT.get(tr.kind, 0.4)
        vis_bonus = 0.24 if (on_screen and tr.visual_hits >= 1) else 0.0
        urgency = 0.95 * tr.hit_boost
        turn_cost = 0.30 * (abs(rel_yaw) / 180.0)
        freshness_pen = 0.25 * age_s
        occluded = now_ns < tr.occluded_until_ns
        occ_pen = 1.35 if occluded else 0.0
        hyst = HYSTERESIS_BONUS if tr.track_id == self._active_id else 0.0
        return prox + base_w + vis_bonus + urgency + hyst - turn_cost - freshness_pen - occ_pen, occluded

    def select_primary(self, cur_yaw_deg: float, now_ns: int) -> Optional[ThreatDecision]:
        """Rank confirmed tracks by utility with switch hysteresis."""
        if not self._tracks or not _finite(cur_yaw_deg):
            self._active_id = None
            return None
        cy = float(cur_yaw_deg)
        eligible = [tr for tr in self._tracks if tr.hits >= 2 or tr.kind == 'skull']
        if not eligible:
            self._active_id = None
            return None
        scored: list[tuple[float, ThreatTrack, float, bool]] = []
        flanks: list[float] = []
        nearest_off: Optional[tuple[float, float]] = None
        for tr in eligible:
            rel = _wrap(tr.world_yaw - cy)
            u, occ = self._score(tr, rel, now_ns)
            scored.append((u, tr, rel, occ))
            if abs(rel) >= 40.0 and (tr.dist_px is None or tr.dist_px <= 36.0):
                flanks.append(rel)
            if abs(rel) >= 30.0 and tr.dist_px is not None and tr.kind in ('radar', 'skull', 'chevron', 'hit'):
                if nearest_off is None or tr.dist_px < nearest_off[1]:
                    nearest_off = (rel, float(tr.dist_px))
        scored.sort(key=lambda item: item[0], reverse=True)
        best_u, best_tr, best_rel, best_occ = scored[0]
        self._active_id = best_tr.track_id
        confirmed_vis = best_tr.visual_hits >= 2 or best_tr.kind == 'skull'
        has_radar = best_tr.radar_dist_px is not None and best_tr.last_radar_ns is not None
        return ThreatDecision(
            track_id=best_tr.track_id,
            rel_yaw_deg=best_rel,
            pitch_deg=best_tr.pitch_deg,
            has_pitch=best_tr.has_pitch,
            dist_px=best_tr.dist_px,
            kind=best_tr.kind,
            utility=round(best_u, 3),
            on_screen=abs(best_rel) <= ON_SCREEN_HALF_FOV_DEG,
            confirmed_visual=confirmed_vis,
            occluded=best_occ,
            threat_count=len(eligible),
            flank_bearings_deg=tuple(round(f, 1) for f in flanks[:4]),
            nearest_off_axis=nearest_off,
            has_radar_dist=has_radar,
            radar_dist_px=best_tr.radar_dist_px if has_radar else None,
            last_radar_ns=best_tr.last_radar_ns if has_radar else None,
        )

    def best_visual_chevron(self, cur_yaw_deg: float, now_ns: int, *, exclude_occluded: bool = True) -> Optional[tuple[float, float]]:
        """Return ``(rel_yaw_deg, pitch_deg)`` of the highest-utility confirmed visible chevron track."""
        if not self._tracks or not _finite(cur_yaw_deg):
            return None
        cy = float(cur_yaw_deg)
        best: Optional[tuple[float, float, float]] = None
        for tr in self._tracks:
            if tr.kind != 'chevron' or tr.chevron_hits < 2 or not tr.has_pitch:
                continue
            if tr.last_chevron_ns is None or not (0.0 <= (now_ns - tr.last_chevron_ns) / 1e6 <= 180.0):
                continue
            rel = _wrap(tr.world_yaw - cy)
            if abs(rel) > ON_SCREEN_HALF_FOV_DEG:
                continue
            u, occ = self._score(tr, rel, now_ns)
            if exclude_occluded and occ:
                continue
            if best is None or u > best[0]:
                best = (u, rel, tr.pitch_deg)
        return None if best is None else (best[1], best[2])

    def stats(self) -> dict:
        d = self.last_decision
        return {
            'tracks': len(self._tracks),
            'active_id': self._active_id,
            'active_kind': None if d is None else d.kind,
            'active_yaw': None if d is None else round(d.rel_yaw_deg, 1),
        }
