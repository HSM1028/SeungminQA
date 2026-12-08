"""Offline AWR Tactical Combat Actor-Critic Head (v5.10).

Lightweight (<0.2 ms CPU) 6-action Actor-Critic + Danger predictor trained via
Advantage-Weighted Regression (AWR) over recorded combat episodes at 10 Hz.
Provides soft tactical priors for tie-breaking strafe/dodge directions and
short-horizon (3 s) damage-danger probability without overriding safety gates
or watchdog limits.

Normalized state vector (``STATE_DIM = 22``):
  0: hp_frac              (0..1, 0.75 if unknown)
  1: recent_hit_inv       (exp(-hit_age_s / 1.5), 0 if none)
  2: hit_count_5s         (min(count, 6) / 6)
  3: hit_dir_present      (0/1)
  4: hit_dir_sin          (sin(rad(hit_dir_deg)))
  5: hit_dir_cos          (cos(rad(hit_dir_deg)))
  6: hit_dir_abs          (abs(hit_dir_deg) / 180)
  7: enemy_seen           (0/1)
  8: enemy_chevron        (0/1)
  9: enemy_cover          (0/1)
 10: enemy_yaw_norm       (clip(yaw / 60, -1, 1))
 11: ret_red              (0/1)
 12: ret_cyan             (0/1)
 13: ret_unknown          (0/1)
 14: threat_icon_present  (0/1)
 15: threat_icon_sin      (sin(rad(bearing_deg)))
 16: threat_icon_cos      (cos(rad(bearing_deg)))
 17: threat_icon_close    (clip(1 - dist_px / 80, 0, 1))
 18: front_blocked        (0/1)
 19: side_open_left       (clip(left, 0, 1), 0.5 if unknown)
 20: side_open_right      (clip(right, 0, 1), 0.5 if unknown)
 21: threat_dist_norm     (clip(dist_m / 30, 0, 1), 0.5 if unknown)

100% game-agnostic (C5 clean). Lazy-imports ``torch``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np

CHECKPOINT_FORMAT = 'combat_awr_v5'
STATE_DIM = 22
ACTIONS: tuple[str, ...] = (
    'hold_engage',
    'strafe_left',
    'strafe_right',
    'advance_push',
    'retreat_back',
    'turn_flank',
)
N_ACTIONS = len(ACTIONS)
ACTION_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(ACTIONS)}


def _is_finite(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


@dataclass(frozen=True)
class CombatTactics:
    t_ns: int
    value: float
    danger_prob: float
    probs: dict[str, float]
    best_action: str
    confidence: float

    def to_bb(self) -> dict[str, Any]:
        return {
            't_ns': int(self.t_ns),
            'value': round(float(self.value), 3),
            'danger_prob': round(float(self.danger_prob), 3),
            'probs': {k: round(float(v), 4) for k, v in self.probs.items()},
            'best_action': self.best_action,
            'confidence': round(float(self.confidence), 4),
        }


def encode_combat_state(
    *,
    hp_frac: Optional[float] = None,
    hit_age_s: Optional[float] = None,
    hit_count_5s: float = 0.0,
    hit_dir_deg: Optional[float] = None,
    enemy_seen: bool = False,
    enemy_chevron: bool = False,
    enemy_cover: bool = False,
    enemy_yaw_deg: Optional[float] = None,
    reticle_state: Optional[str] = None,
    threat_icon_bearing_deg: Optional[float] = None,
    threat_icon_dist_px: Optional[float] = None,
    front_blocked: Optional[bool] = None,
    side_open_left: Optional[float] = None,
    side_open_right: Optional[float] = None,
    threat_dist_m: Optional[float] = None,
) -> np.ndarray:
    """Encode instantaneous combat signals into a fixed 22-D float32 vector."""
    hp_v = max(0.0, min(1.0, float(hp_frac))) if _is_finite(hp_frac) else 0.75
    hit_inv = math.exp(-max(0.0, float(hit_age_s)) / 1.5) if (_is_finite(hit_age_s) and float(hit_age_s) >= 0.0) else 0.0
    hc_v = max(0.0, min(6.0, float(hit_count_5s))) / 6.0 if _is_finite(hit_count_5s) else 0.0

    hd_ok = _is_finite(hit_dir_deg)
    if hd_ok:
        hd_f = ((float(hit_dir_deg) + 180.0) % 360.0) - 180.0
        hd_rad = math.radians(hd_f)
        hd_sin, hd_cos, hd_abs = math.sin(hd_rad), math.cos(hd_rad), abs(hd_f) / 180.0
    else:
        hd_sin, hd_cos, hd_abs = 0.0, 0.0, 0.0

    yaw_v = max(-1.0, min(1.0, float(enemy_yaw_deg) / 60.0)) if _is_finite(enemy_yaw_deg) else 0.0
    ret = str(reticle_state or '').strip().lower()
    ret_red = 1.0 if ret == 'red' else 0.0
    ret_cyan = 1.0 if ret == 'cyan' else 0.0
    ret_unk = 1.0 if (not ret_red and not ret_cyan) else 0.0

    ti_ok = _is_finite(threat_icon_bearing_deg)
    if ti_ok:
        ti_rad = math.radians(float(threat_icon_bearing_deg))
        ti_sin, ti_cos = math.sin(ti_rad), math.cos(ti_rad)
        ti_close = max(0.0, min(1.0, 1.0 - max(0.0, float(threat_icon_dist_px)) / 80.0)) if _is_finite(threat_icon_dist_px) else 0.5
    else:
        ti_sin, ti_cos, ti_close = 0.0, 0.0, 0.0

    fb_v = 1.0 if front_blocked is True else 0.0
    sl_v = max(0.0, min(1.0, float(side_open_left))) if _is_finite(side_open_left) else 0.5
    sr_v = max(0.0, min(1.0, float(side_open_right))) if _is_finite(side_open_right) else 0.5
    td_v = max(0.0, min(1.0, float(threat_dist_m) / 30.0)) if _is_finite(threat_dist_m) else 0.5

    return np.array([
        hp_v,
        hit_inv,
        hc_v,
        1.0 if hd_ok else 0.0,
        hd_sin,
        hd_cos,
        hd_abs,
        1.0 if enemy_seen else 0.0,
        1.0 if enemy_chevron else 0.0,
        1.0 if enemy_cover else 0.0,
        yaw_v,
        ret_red,
        ret_cyan,
        ret_unk,
        1.0 if ti_ok else 0.0,
        ti_sin,
        ti_cos,
        ti_close,
        fb_v,
        sl_v,
        sr_v,
        td_v,
    ], dtype=np.float32)


def make_combat_awr_module(state_dim: int = STATE_DIM, hidden_dim: int = 64, n_actions: int = N_ACTIONS) -> Any:
    import torch.nn as nn

    class _CombatAWRNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Linear(state_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(0.10),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
            )
            self.actor = nn.Linear(hidden_dim, n_actions)
            self.critic = nn.Linear(hidden_dim, 1)
            self.danger = nn.Linear(hidden_dim, 1)

        def forward(self, x: Any) -> tuple[Any, Any, Any]:
            h = self.encoder(x)
            return self.actor(h), self.critic(h).squeeze(-1), self.danger(h).squeeze(-1)

    return _CombatAWRNet()


def select_strafe_side(
    tactics: Any,
    now_ns: int,
    *,
    max_age_ms: float = 600.0,
    min_margin: float = 0.12,
    cond_margin: float = 0.30,
    min_mass: float = 0.04,
    allow_back: bool = False,
) -> Optional[str]:
    """Return ``'left'``, ``'right'`` (or ``'back'`` when ``allow_back``) from fresh ``bb['combat_tactics']``.

    v5.31 ML1: Uses conditional strafe balance ``(pr - pl) / (pr + pl)`` when ``pl + pr >= min_mass``
    so dominant ``hold_engage`` probability (~0.70) does not suppress genuine left/right preference.
    """
    if not isinstance(tactics, Mapping):
        return None
    t_ns = tactics.get('t_ns')
    if not _is_finite(t_ns) or not (0.0 <= (now_ns - float(t_ns)) / 1e6 <= max_age_ms):
        return None
    probs = tactics.get('probs')
    if not isinstance(probs, Mapping):
        return None
    pl = probs.get('strafe_left')
    pr = probs.get('strafe_right')
    if not (_is_finite(pl) and _is_finite(pr)):
        return None
    pl_f, pr_f = max(0.0, float(pl)), max(0.0, float(pr))
    pb_f = max(0.0, float(probs.get('retreat_back'))) if (allow_back and _is_finite(probs.get('retreat_back'))) else -1.0
    if allow_back and pb_f >= max(pl_f, pr_f) + min_margin:
        return 'back'
    diff = pr_f - pl_f
    if diff >= min_margin:
        return 'right'
    if -diff >= min_margin:
        return 'left'
    mass = pl_f + pr_f
    eff_cond = max(float(cond_margin), float(min_margin))
    if allow_back and pb_f >= 0.0:
        mass3 = mass + pb_f
        if pb_f > max(pl_f, pr_f):
            if mass3 >= min_mass and (pb_f - max(pl_f, pr_f)) / (mass3 + 1e-6) >= eff_cond:
                return 'back'
            return None
    if mass >= min_mass:
        rel = diff / (mass + 1e-6)
        if rel >= eff_cond:
            return 'right'
        if -rel >= eff_cond:
            return 'left'
    return None


class CombatPolicyHead:
    """CPU-fast (<0.2 ms) wrapper around the AWR tactical combat actor-critic."""

    def __init__(
        self,
        *,
        net: Any,
        state_dim: int = STATE_DIM,
        hidden_dim: int = 64,
        ret_mean: float = 0.0,
        ret_std: float = 1.0,
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        self.net = net.to('cpu').eval()
        self.state_dim = int(state_dim)
        self.hidden_dim = int(hidden_dim)
        self.ret_mean = float(ret_mean)
        self.ret_std = max(1e-4, float(ret_std))
        self.metadata = dict(metadata or {})

    def predict(self, state: np.ndarray, *, t_ns: int = 0) -> CombatTactics:
        import torch

        arr = np.asarray(state, dtype=np.float32)
        if arr.ndim != 1 or arr.shape[0] != self.state_dim:
            raise ValueError(f'Expected ({self.state_dim},) state vector, got {arr.shape}')
        with torch.inference_mode():
            x = torch.from_numpy(np.ascontiguousarray(arr[None, :]))
            logits, val_z, d_logit = self.net(x)
            p_np = torch.softmax(logits, dim=-1)[0].numpy()
            val = float(val_z[0].item()) * self.ret_std + self.ret_mean
            d_prob = float(torch.sigmoid(d_logit[0]).item())
        best_i = int(np.argmax(p_np))
        probs = {ACTIONS[i]: float(p_np[i]) for i in range(N_ACTIONS)}
        return CombatTactics(
            t_ns=int(t_ns),
            value=val,
            danger_prob=d_prob,
            probs=probs,
            best_action=ACTIONS[best_i],
            confidence=float(p_np[best_i]),
        )

    def predict_batch(self, states: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        import torch

        arr = np.asarray(states, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != self.state_dim:
            raise ValueError(f'Expected (N, {self.state_dim}) states, got {arr.shape}')
        with torch.inference_mode():
            x = torch.from_numpy(np.ascontiguousarray(arr))
            logits, val_z, d_logit = self.net(x)
            probs = torch.softmax(logits, dim=-1).numpy()
            vals = val_z.numpy() * self.ret_std + self.ret_mean
            d_probs = torch.sigmoid(d_logit).numpy()
        return probs, vals, d_probs

    def save(self, path: Path) -> Path:
        import torch

        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            'format': CHECKPOINT_FORMAT,
            'state_dim': self.state_dim,
            'hidden_dim': self.hidden_dim,
            'actions': list(ACTIONS),
            'ret_mean': self.ret_mean,
            'ret_std': self.ret_std,
            'state_dict': {k: v.detach().cpu() for k, v in self.net.state_dict().items()},
            'metadata': self.metadata,
        }
        torch.save(payload, out)
        return out

    @classmethod
    def load(cls, path: Path) -> 'CombatPolicyHead':
        import torch

        p = Path(path)
        payload = torch.load(p, map_location='cpu', weights_only=True)
        if not isinstance(payload, dict) or payload.get('format') != CHECKPOINT_FORMAT:
            raise ValueError(f'Invalid combat policy checkpoint format at {p}: {payload.get("format") if isinstance(payload, dict) else type(payload)}')
        if tuple(payload.get('actions') or ()) != ACTIONS:
            raise ValueError(f'Incompatible combat action space at {p}: {payload.get("actions")}')
        sdim = int(payload['state_dim'])
        if sdim != STATE_DIM:
            raise ValueError(f'Incompatible combat state_dim at {p}: got {sdim}, expected {STATE_DIM}')
        hdim = int(payload['hidden_dim'])
        net = make_combat_awr_module(state_dim=sdim, hidden_dim=hdim, n_actions=N_ACTIONS)
        net.load_state_dict(payload['state_dict'], strict=True)
        return cls(
            net=net,
            state_dim=sdim,
            hidden_dim=hdim,
            ret_mean=float(payload.get('ret_mean', 0.0)),
            ret_std=float(payload.get('ret_std', 1.0)),
            metadata=dict(payload.get('metadata') or {}),
        )
