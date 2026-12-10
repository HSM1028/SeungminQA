"""Game-agnostic Spatial Visual Enemy Aim-Offset Head over DINOv2 16x16 Patch Tokens.

Ported cleanly from arch-v3 with ``strict=True`` compatibility for ``visual_enemy_aim_v38.pt``
(AUROC 0.9103, F1 0.8165, yaw MAE 9.5 deg on verified human-demo IK holdout).

Reuses the 16x16 spatial patch tokens already published by ``VisionBus`` (<0.5 ms head inference,
0 ms extra backbone latency). Strictly used as an **aim-only** Tier-3 bridge when HUD enemy
markers briefly drop during active combat; firing always remains gated by live red reticle.

100% game-agnostic (C5 clean). Lazy-imports ``torch``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np

CHECKPOINT_FORMAT = 'spatial_enemy_aim_v1'


def _select_device(device: str) -> str:
    if device == 'auto':
        import torch
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    return device


def _make_spatial_aim_module(patch_dim: int = 384, hidden_ch: int = 128, grid_size: int = 16) -> Any:
    import torch
    import torch.nn as nn

    class _SpatialAimNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv2d(patch_dim, hidden_ch, kernel_size=1),
                nn.GroupNorm(8, hidden_ch),
                nn.GELU(),
                nn.Dropout2d(0.15),
                nn.Conv2d(hidden_ch, hidden_ch, kernel_size=3, padding=1),
                nn.GroupNorm(8, hidden_ch),
                nn.GELU(),
            )
            self.heatmap_head = nn.Conv2d(hidden_ch, 1, kernel_size=1)
            self.presence_head = nn.Sequential(
                nn.Linear(hidden_ch * 2, 64),
                nn.GELU(),
                nn.Linear(64, 1),
            )
            coords = torch.linspace(0.5 / grid_size, 1.0 - 0.5 / grid_size, grid_size)
            gy, gx = torch.meshgrid(coords, coords, indexing='ij')
            self.register_buffer('gx', gx.reshape(1, -1))
            self.register_buffer('gy', gy.reshape(1, -1))

        def forward(self, patches: Any) -> tuple[Any, Any, Any]:
            x = patches.permute(0, 3, 1, 2).contiguous()
            feat = self.conv(x)
            hm_logits = self.heatmap_head(feat)
            b = feat.shape[0]
            attn = torch.softmax(hm_logits.reshape(b, -1), dim=-1)
            cx = (attn * self.gx).sum(dim=-1)
            cy = (attn * self.gy).sum(dim=-1)
            f_flat = feat.reshape(b, feat.shape[1], -1)
            f_mean = f_flat.mean(dim=-1)
            f_attn = torch.bmm(f_flat, attn.unsqueeze(-1)).squeeze(-1)
            pres_logit = self.presence_head(torch.cat([f_mean, f_attn], dim=-1)).squeeze(-1)
            return pres_logit, torch.stack([cx, cy], dim=-1), hm_logits.squeeze(1)

    return _SpatialAimNet()


class SpatialEnemyAimHead:
    """Runtime wrapper for spatial DINOv2 patch-token enemy presence and aim-offset prediction."""

    def __init__(
        self,
        *,
        net: Any,
        patch_dim: int = 384,
        hidden_ch: int = 128,
        grid_size: int = 16,
        hfov_deg: float = 103.0,
        vfov_deg: float = 58.0,
        hud_top_frac: float = 0.14,
        device: str = 'cpu',
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        self.net = net
        self.patch_dim = int(patch_dim)
        self.hidden_ch = int(hidden_ch)
        self.grid_size = int(grid_size)
        self.hfov_deg = float(hfov_deg)
        self.vfov_deg = float(vfov_deg)
        self.hud_top_frac = float(hud_top_frac)
        self.device = _select_device(device)
        self.net.to(self.device)
        self.net.eval()
        self.metadata = dict(metadata or {})

    def predict(self, patch_grid: np.ndarray) -> dict[str, Any]:
        """Predict enemy presence probability and angular offset ``(yaw_deg, pitch_deg)``."""
        import torch

        arr = np.asarray(patch_grid, dtype=np.float32)
        if arr.ndim == 2 and arr.shape[0] == self.grid_size * self.grid_size:
            arr = arr.reshape(1, self.grid_size, self.grid_size, arr.shape[1])
        elif arr.ndim == 3:
            arr = arr[None, :, :, :]
        with torch.inference_mode():
            x = torch.from_numpy(arr).to(self.device)
            pres_logit, xy, _ = self.net(x)
            prob = float(torch.sigmoid(pres_logit).cpu().item())
            cx = float(xy[0, 0].cpu().item())
            cy_crop = float(xy[0, 1].cpu().item())
        cy = self.hud_top_frac + cy_crop * (1.0 - self.hud_top_frac)
        yaw_deg = (cx - 0.5) * self.hfov_deg
        pitch_deg = (cy - 0.5) * self.vfov_deg
        return {
            'prob': round(prob, 4),
            'cx': round(cx, 4),
            'cy': round(cy, 4),
            'yaw_deg': round(yaw_deg, 2),
            'pitch_deg': round(pitch_deg, 2),
        }

    def predict_tensor(self, patch_t: Any) -> dict[str, Any]:
        """GPU-resident prediction from a ``(H, W, D)`` or ``(1, H, W, D)`` patch token tensor."""
        import torch

        t = patch_t
        if t.ndim == 2 and t.shape[0] == self.grid_size * self.grid_size:
            t = t.reshape(1, self.grid_size, self.grid_size, t.shape[1])
        elif t.ndim == 3:
            t = t.unsqueeze(0)
        dev = torch.device(self.device)
        with torch.inference_mode():
            if t.device != dev or t.dtype != torch.float32:
                t = t.to(device=dev, dtype=torch.float32, non_blocking=(dev.type == 'cuda'))
            pres_logit, xy, _ = self.net(t)
            vals = torch.stack([torch.sigmoid(pres_logit[0]), xy[0, 0], xy[0, 1]]).float().cpu().tolist()
        prob, cx, cy_crop = float(vals[0]), float(vals[1]), float(vals[2])
        cy = self.hud_top_frac + cy_crop * (1.0 - self.hud_top_frac)
        yaw_deg = (cx - 0.5) * self.hfov_deg
        pitch_deg = (cy - 0.5) * self.vfov_deg
        return {
            'prob': round(prob, 4),
            'cx': round(cx, 4),
            'cy': round(cy, 4),
            'yaw_deg': round(yaw_deg, 2),
            'pitch_deg': round(pitch_deg, 2),
        }

    def save(self, path: Path) -> Path:
        import torch

        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            'format': CHECKPOINT_FORMAT,
            'patch_dim': self.patch_dim,
            'hidden_ch': self.hidden_ch,
            'grid_size': self.grid_size,
            'hfov_deg': self.hfov_deg,
            'vfov_deg': self.vfov_deg,
            'hud_top_frac': self.hud_top_frac,
            'state_dict': {k: v.detach().cpu() for k, v in self.net.state_dict().items()},
            'metadata': self.metadata,
        }, out)
        return out

    @classmethod
    def load(cls, path: Path, *, device: str = 'auto', hfov_deg: Optional[float] = None) -> 'SpatialEnemyAimHead':
        import torch

        payload = torch.load(Path(path), map_location='cpu', weights_only=False)
        if not isinstance(payload, dict) or payload.get('format') != CHECKPOINT_FORMAT:
            raise ValueError(f'Unexpected visual_aim checkpoint format in {path}')
        net = _make_spatial_aim_module(
            patch_dim=int(payload['patch_dim']),
            hidden_ch=int(payload['hidden_ch']),
            grid_size=int(payload['grid_size']),
        )
        net.load_state_dict(payload['state_dict'], strict=True)
        eff_hfov = float(hfov_deg) if hfov_deg is not None else float(payload.get('hfov_deg', 103.0))
        return cls(
            net=net,
            patch_dim=int(payload['patch_dim']),
            hidden_ch=int(payload['hidden_ch']),
            grid_size=int(payload['grid_size']),
            hfov_deg=eff_hfov,
            vfov_deg=float(payload.get('vfov_deg', 58.0)),
            hud_top_frac=float(payload.get('hud_top_frac', 0.14)),
            device=device,
            metadata=payload.get('metadata') or {},
        )
