"""16-column Spatial Navigable Affordance Head (DINOv2 16x16 patches + Depth 16x9 grid).

Predicts 4 game-agnostic 3D navigation affordances per horizontal screen column ``c in 0..15``
(aligned directly with both DINOv2-ViT-S/14's 16x16 patch grid and Depth-Anything's 16x9 grid):
  0: ``open_passage``  — genuinely walkable open doorway, corridor, or hall
  1: ``climb_step``    — stairs, ladder, or waist/chest-high stepped ledge with headroom above
  2: ``closed_trap``   — closed/locked door, glass double-door, or debris-blocked fake exit
  3: ``low_headroom``  — low ceiling beam, pipe, or overhead duct risking collision wedge

Runtime latency: <0.4 ms reusing ``bb['vision'].patch_grid`` (no extra backbone forward).
Pure PyTorch + NumPy, 100% game-agnostic (C5 clean). Lazy-imports ``torch``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

AFFORDANCE_CHANNELS: tuple[str, ...] = (
    'open_passage',
    'climb_step',
    'closed_trap',
    'low_headroom',
)
NUM_COLS = 16
NUM_CHANNELS = len(AFFORDANCE_CHANNELS)
DEPTH_FEAT_DIM = 24
DEFAULT_PATCH_DIM = 384
CHECKPOINT_FORMAT = 'spatial_affordance_v5'


@dataclass(frozen=True)
class AffordanceMap:
    """Immutable 16-column spatial affordance prediction published to ``bb['affordance']``."""

    t_ns: int
    probs: np.ndarray              # shape (16, 4), float32 in [0, 1]
    hfov_deg: float
    confidence: float              # max actionable utility in [0, 1]
    best_walk_deg: Optional[float]
    best_walk_score: float
    best_climb_deg: Optional[float]
    best_climb_score: float
    hazard_front: bool             # mean low_headroom on center cols 6..9 >= 0.65
    trap_front: bool               # mean closed_trap on center cols 6..9 >= 0.65

    def to_summary(self) -> dict[str, Any]:
        return {
            'confidence': round(float(self.confidence), 3),
            'best_walk_deg': None if self.best_walk_deg is None else round(float(self.best_walk_deg), 1),
            'best_walk_score': round(float(self.best_walk_score), 3),
            'best_climb_deg': None if self.best_climb_deg is None else round(float(self.best_climb_deg), 1),
            'best_climb_score': round(float(self.best_climb_score), 3),
            'hazard_front': bool(self.hazard_front),
            'trap_front': bool(self.trap_front),
        }


def col_to_rel_deg(col: float, hfov_deg: float = 80.0, num_cols: int = NUM_COLS) -> float:
    """Convert column index ``[0, num_cols-1]`` to signed degrees from screen center."""
    tx = (float(col) + 0.5) / float(num_cols)
    return (tx - 0.5) * float(hfov_deg)


def rel_deg_to_col(rel_deg: float, hfov_deg: float = 80.0, num_cols: int = NUM_COLS) -> int:
    tx = 0.5 + float(rel_deg) / max(10.0, float(hfov_deg))
    return int(np.clip(math.floor(tx * num_cols), 0, num_cols - 1))


def extract_dino_col_bands(patch_grid: np.ndarray) -> np.ndarray:
    """Pool ``(16, 16, D)`` DINOv2 patch tokens into vertical ``(16, 3, D)`` bands per column.

    Bands (top HUD 14% is already cropped in encoder_input):
      - band 0 (rows 0..4): upper headroom / ceiling / mezzanine edge
      - band 1 (rows 5..10): eye/chest level doorways, closed glass doors, wall blockers
      - band 2 (rows 11..15): floor, ground-level crates, lower stair steps
    """
    arr = np.asarray(patch_grid, dtype=np.float32)
    if arr.ndim == 2 and arr.shape[0] == NUM_COLS * NUM_COLS:
        arr = arr.reshape(NUM_COLS, NUM_COLS, arr.shape[1])
    if arr.ndim != 3:
        raise ValueError(f'Expected 3D patch grid, got shape {arr.shape}')
    h, w, d = arr.shape
    if w != NUM_COLS:
        idx = np.linspace(0, w - 1, NUM_COLS).round().astype(np.intp)
        arr = arr[:, idx, :]
    r1 = max(1, (h * 5) // 16)
    r2 = max(r1 + 1, (h * 11) // 16)
    top = arr[:r1, :, :].mean(axis=0)      # (16, D)
    mid = arr[r1:r2, :, :].mean(axis=0)    # (16, D)
    bot = arr[r2:, :, :].mean(axis=0)      # (16, D)
    return np.stack([top, mid, bot], axis=1).astype(np.float32, copy=False)  # (16, 3, D)


def extract_depth_col_features(grid: Any) -> np.ndarray:
    """Convert a ``(R, C)`` inverse-disparity depth grid into ``(16, 24)`` normalized column features.

    When ``grid`` is ``None`` or malformed, returns zeros so inference degrades gracefully to vision-only.
    """
    out = np.zeros((NUM_COLS, DEPTH_FEAT_DIM), dtype=np.float32)
    if grid is None:
        return out
    arr = np.asarray(grid, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] < 3 or arr.shape[1] < 3 or not np.isfinite(arr).all():
        return out
    # Resample to (9, 16) via nearest/linear index grid
    ry = np.linspace(0, arr.shape[0] - 1, 9).round().astype(np.intp)
    cx = np.linspace(0, arr.shape[1] - 1, NUM_COLS).round().astype(np.intp)
    g = np.clip(arr[np.ix_(ry, cx)], 0.0, 3.0) / 3.0  # (9, 16) in [0, 1]

    gt = g.T  # (16, 9)
    out[:, 0:9] = gt
    out[:, 9:17] = np.diff(gt, axis=1)  # vertical gradients (step-up ledges & overhangs)
    top_m = gt[:, 0:3].mean(axis=1)
    mid_m = gt[:, 3:6].mean(axis=1)
    bot_m = gt[:, 6:9].mean(axis=1)
    out[:, 17] = top_m
    out[:, 18] = mid_m
    out[:, 19] = bot_m
    left_m = np.roll(mid_m, 1)
    left_m[0] = mid_m[0]
    right_m = np.roll(mid_m, -1)
    right_m[-1] = mid_m[-1]
    out[:, 20] = mid_m - left_m
    out[:, 21] = mid_m - right_m
    out[:, 22] = bot_m - top_m          # positive => close lower step, open space above
    out[:, 23] = np.maximum(gt[:, 0], gt[:, 1])  # ceiling/overhead beam closeness
    return out


def summarize_affordance(
    probs: np.ndarray,
    *,
    t_ns: int = 0,
    hfov_deg: float = 80.0,
    min_walk: float = 0.35,
    min_climb: float = 0.35,
    min_trap: float = 0.65,
    min_hazard: float = 0.65,
) -> AffordanceMap:
    """Turn ``(16, 4)`` column probabilities into an actionable ``AffordanceMap``."""
    p = np.clip(np.asarray(probs, dtype=np.float32), 0.0, 1.0)
    if p.shape != (NUM_COLS, NUM_CHANNELS):
        raise ValueError(f'Expected probs shape {(NUM_COLS, NUM_CHANNELS)}, got {p.shape}')
    open_p = p[:, 0]
    climb_p = p[:, 1]
    trap_p = p[:, 2]
    head_p = p[:, 3]

    # Utility suppresses doorways that look closed/blocked or dangerously low-headroom
    walk_util = open_p * (1.0 - 0.85 * trap_p) * (1.0 - 0.60 * head_p)
    climb_util = climb_p * (1.0 - 0.85 * head_p) * (1.0 - 0.70 * trap_p)

    # Smooth lightly across adjacent columns so single-column noise cannot pull steering
    k = np.array([0.2, 0.6, 0.2], dtype=np.float32)
    walk_s = np.convolve(np.pad(walk_util, 1, mode='edge'), k, mode='valid')
    climb_s = np.convolve(np.pad(climb_util, 1, mode='edge'), k, mode='valid')

    wi = int(np.argmax(walk_s))
    ws = float(walk_s[wi])
    ci = int(np.argmax(climb_s))
    cs = float(climb_s[ci])

    best_walk_deg = col_to_rel_deg(wi, hfov_deg) if ws >= min_walk else None
    best_climb_deg = col_to_rel_deg(ci, hfov_deg) if cs >= min_climb else None
    hazard_front = bool(float(head_p[6:10].mean()) >= min_hazard)
    trap_front = bool(float(trap_p[6:10].mean()) >= min_trap)
    conf = float(max(ws, cs))

    return AffordanceMap(
        t_ns=int(t_ns),
        probs=p,
        hfov_deg=float(hfov_deg),
        confidence=conf,
        best_walk_deg=best_walk_deg,
        best_walk_score=ws,
        best_climb_deg=best_climb_deg,
        best_climb_score=cs,
        hazard_front=hazard_front,
        trap_front=trap_front,
    )


def _select_device(device: str) -> str:
    if device == 'auto':
        import torch
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    return device


def make_affordance_module(
    patch_dim: int = DEFAULT_PATCH_DIM,
    band_proj: int = 32,
    depth_dim: int = DEPTH_FEAT_DIM,
    hidden_ch: int = 96,
    dropout: float = 0.15,
) -> Any:
    """Build compact ~110K-parameter column-aligned 1D-Conv affordance network."""
    import torch
    import torch.nn as nn

    class _AffordanceNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.top_proj = nn.Linear(patch_dim, band_proj)
            self.mid_proj = nn.Linear(patch_dim, band_proj)
            self.bot_proj = nn.Linear(patch_dim, band_proj)
            in_ch = band_proj * 3 + depth_dim
            self.norm_in = nn.GroupNorm(8, in_ch)
            self.conv1 = nn.Conv1d(in_ch, hidden_ch, kernel_size=3, padding=1)
            self.gn1 = nn.GroupNorm(8, hidden_ch)
            self.drop = nn.Dropout(dropout)
            self.conv2 = nn.Conv1d(hidden_ch, hidden_ch, kernel_size=3, padding=1)
            self.gn2 = nn.GroupNorm(8, hidden_ch)
            self.head = nn.Conv1d(hidden_ch, NUM_CHANNELS, kernel_size=1)
            self.act = nn.GELU()

        def forward(self, dino_bands: Any, depth_cols: Any) -> Any:
            # dino_bands: (B, 16, 3, D), depth_cols: (B, 16, 24)
            t = self.top_proj(dino_bands[:, :, 0, :])
            m = self.mid_proj(dino_bands[:, :, 1, :])
            b = self.bot_proj(dino_bands[:, :, 2, :])
            x = torch.cat([t, m, b, depth_cols], dim=-1).permute(0, 2, 1).contiguous()  # (B, C, 16)
            x = self.norm_in(x)
            h = self.drop(self.act(self.gn1(self.conv1(x))))
            h = h + self.drop(self.act(self.gn2(self.conv2(h))))
            logits = self.head(h).permute(0, 2, 1).contiguous()  # (B, 16, 4)
            return logits

    return _AffordanceNet()


class SpatialAffordanceHead:
    """Runtime wrapper for 16-column 3D navigation affordance inference."""

    def __init__(
        self,
        *,
        net: Any,
        patch_dim: int = DEFAULT_PATCH_DIM,
        band_proj: int = 32,
        depth_dim: int = DEPTH_FEAT_DIM,
        hidden_ch: int = 96,
        device: str = 'cpu',
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        self.net = net
        self.patch_dim = int(patch_dim)
        self.band_proj = int(band_proj)
        self.depth_dim = int(depth_dim)
        self.hidden_ch = int(hidden_ch)
        self.device = _select_device(device)
        self.net.to(self.device)
        self.net.eval()
        self.metadata = dict(metadata or {})

    def predict(
        self,
        patch_grid: np.ndarray,
        depth_grid: Any = None,
        *,
        t_ns: int = 0,
        hfov_deg: float = 80.0,
    ) -> AffordanceMap:
        import torch

        bands = extract_dino_col_bands(patch_grid)[None, :, :, :]  # (1, 16, 3, D)
        dc = extract_depth_col_features(depth_grid)[None, :, :]    # (1, 16, 24)
        with torch.inference_mode():
            xb = torch.from_numpy(bands).to(self.device)
            xd = torch.from_numpy(dc).to(self.device)
            logits = self.net(xb, xd)
            probs = torch.sigmoid(logits)[0].float().cpu().numpy()
        return summarize_affordance(probs, t_ns=t_ns, hfov_deg=hfov_deg, **self._summary_thresholds())

    def _summary_thresholds(self) -> dict[str, float]:
        # Opt-in via metadata['apply_thresholds']=True so legacy v5 checkpoints keep their validated runtime defaults
        if not self.metadata.get('apply_thresholds'):
            return {}
        raw = self.metadata.get('thresholds')
        if not isinstance(raw, dict):
            return {}
        out: dict[str, float] = {}
        mapping = (
            ('open_passage', 'min_walk', 0.15, 0.85),
            ('climb_step', 'min_climb', 0.15, 0.85),
            ('closed_trap', 'min_trap', 0.35, 0.90),
            ('low_headroom', 'min_hazard', 0.35, 0.90),
        )
        for src_k, dst_k, lo, hi in mapping:
            v = raw.get(src_k)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
                out[dst_k] = float(np.clip(float(v), lo, hi))
        return out

    def predict_tensor(
        self,
        patch_t: Any,
        depth_grid: Any = None,
        *,
        t_ns: int = 0,
        hfov_deg: float = 80.0,
    ) -> AffordanceMap:
        """GPU-resident inference avoiding D2H+H2D bounce of ``(H, W, D)`` DINOv2 patch tokens."""
        import torch

        t = patch_t
        if t.ndim == 2 and t.shape[0] == NUM_COLS * NUM_COLS:
            t = t.reshape(NUM_COLS, NUM_COLS, t.shape[1])
        if t.ndim != 3:
            raise ValueError(f'Expected 3D patch tensor, got shape {tuple(t.shape)}')
        dev = torch.device(self.device)
        with torch.inference_mode():
            if t.device != dev or t.dtype != torch.float32:
                t = t.to(device=dev, dtype=torch.float32, non_blocking=(dev.type == 'cuda'))
            h, w, _ = t.shape
            if w != NUM_COLS:
                idx = torch.linspace(0, w - 1, NUM_COLS, device=t.device).round().long()
                t = t.index_select(1, idx)
            r1 = max(1, (h * 5) // 16)
            r2 = max(r1 + 1, (h * 11) // 16)
            xb = torch.stack([t[:r1].mean(dim=0), t[r1:r2].mean(dim=0), t[r2:].mean(dim=0)], dim=1).unsqueeze(0)
            dc = extract_depth_col_features(depth_grid)[None, :, :]
            xd = torch.from_numpy(dc).to(dev, non_blocking=(dev.type == 'cuda'))
            logits = self.net(xb, xd)
            probs = torch.sigmoid(logits)[0].float().cpu().numpy()
        return summarize_affordance(probs, t_ns=t_ns, hfov_deg=hfov_deg, **self._summary_thresholds())

    def predict_batch(self, dino_bands: np.ndarray, depth_cols: np.ndarray) -> np.ndarray:
        import torch

        with torch.inference_mode():
            xb = torch.from_numpy(np.asarray(dino_bands, dtype=np.float32)).to(self.device)
            xd = torch.from_numpy(np.asarray(depth_cols, dtype=np.float32)).to(self.device)
            return torch.sigmoid(self.net(xb, xd)).float().cpu().numpy()

    def save(self, path: Path) -> Path:
        import torch

        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            'format': CHECKPOINT_FORMAT,
            'channels': list(AFFORDANCE_CHANNELS),
            'num_cols': NUM_COLS,
            'patch_dim': self.patch_dim,
            'band_proj': self.band_proj,
            'depth_dim': self.depth_dim,
            'hidden_ch': self.hidden_ch,
            'state_dict': {k: v.detach().cpu() for k, v in self.net.state_dict().items()},
            'metadata': self.metadata,
        }, out)
        return out

    @classmethod
    def load(cls, path: Path, *, device: str = 'auto') -> 'SpatialAffordanceHead':
        import torch

        payload = torch.load(Path(path), map_location='cpu', weights_only=False)
        if not isinstance(payload, dict) or payload.get('format') != CHECKPOINT_FORMAT:
            raise ValueError(f'Unexpected affordance checkpoint format in {path}')
        net = make_affordance_module(
            patch_dim=int(payload['patch_dim']),
            band_proj=int(payload['band_proj']),
            depth_dim=int(payload['depth_dim']),
            hidden_ch=int(payload['hidden_ch']),
        )
        net.load_state_dict(payload['state_dict'], strict=True)
        return cls(
            net=net,
            patch_dim=int(payload['patch_dim']),
            band_proj=int(payload['band_proj']),
            depth_dim=int(payload['depth_dim']),
            hidden_ch=int(payload['hidden_ch']),
            device=device,
            metadata=payload.get('metadata') or {},
        )


def compute_auroc(y_true: Sequence[float], y_score: Sequence[float]) -> float:
    """Pure-NumPy Mann-Whitney AUROC (avoids scikit-learn dependency)."""
    yt = np.asarray(y_true, dtype=np.float64)
    ys = np.asarray(y_score, dtype=np.float64)
    pos = ys[yt > 0.5]
    neg = ys[yt <= 0.5]
    if pos.size == 0 or neg.size == 0:
        return float('nan')
    order = np.argsort(ys)
    ranks = np.empty_like(order, dtype=np.float64)
    # Average ranks for ties
    ys_s = ys[order]
    n = ys.size
    i = 0
    while i < n:
        j = i + 1
        while j < n and ys_s[j] == ys_s[i]:
            j += 1
        avg_r = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_r
        i = j
    n_pos = float(pos.size)
    n_neg = float(neg.size)
    sum_pos = float(ranks[yt > 0.5].sum())
    return float((sum_pos - n_pos * (n_pos + 1.0) * 0.5) / (n_pos * n_neg))
