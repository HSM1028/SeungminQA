"""2-second Temporal Physical-Stuck & False-Freeze Classifier (v5.6).

Replaces ineffective multi-step latent frame predictors with a direct binary micro-classifier
(<0.1 ms CPU) over a 2-second kinematic + perceptual sliding window (20 steps at 10 Hz):
  - ``p_stuck_physical``: movement keys are actively pushed, yet avatar makes zero real progress
    (even when spinning the camera or jumping into a low overhead duct).
  - ``p_false_freeze``: frame looks static ONLY because no movement keys are held (e.g. awaiting
    async VLM verdict, slow wall rotation, dialogue hold) — suppresses false S2 freeze alerts.

Per-step feature vector (``STEP_DIM = 10``):
  0: move_key_on (0/1, w/a/s/d held)
  1: fwd_key_on  (0/1, w held)
  2: jump_tap    (0/1, space pressed)
  3: look_abs_dx (min(|dx|, 1500) / 1500)
  4: look_abs_dy (min(|dy|, 500) / 500)
  5: self_motion (min(motion, 0.25) / 0.25)
  6: thumb_delta (min(thumb_diff, 1.5) / 1.5)
  7: front_block (0/1)
  8: ceil_close  (min(ceiling_close, 2.0) / 2.0)
  9: slm_waiting (0/1)

Pure PyTorch + NumPy, 100% game-agnostic (C5 clean). Lazy-imports ``torch``.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

WINDOW_STEPS = 20
STEP_DIM = 10
CHECKPOINT_FORMAT = 'temporal_stuck_head_v5'


@dataclass(frozen=True)
class StuckPrediction:
    t_ns: int
    p_stuck_physical: float
    p_false_freeze: float
    move_ratio: float
    mean_motion: float


def encode_step(
    *,
    move_key: bool = False,
    fwd_key: bool = False,
    jump_tap: bool = False,
    abs_dx: float = 0.0,
    abs_dy: float = 0.0,
    motion: float = 0.0,
    thumb_delta: float = 0.0,
    front_blocked: bool = False,
    ceiling_close: float = 0.0,
    slm_waiting: bool = False,
) -> np.ndarray:
    return np.array([
        1.0 if move_key else 0.0,
        1.0 if fwd_key else 0.0,
        1.0 if jump_tap else 0.0,
        min(max(0.0, float(abs_dx)), 1500.0) / 1500.0,
        min(max(0.0, float(abs_dy)), 500.0) / 500.0,
        min(max(0.0, float(motion)), 0.25) / 0.25,
        min(max(0.0, float(thumb_delta)), 1.5) / 1.5,
        1.0 if front_blocked else 0.0,
        min(max(0.0, float(ceiling_close)), 2.0) / 2.0,
        1.0 if slm_waiting else 0.0,
    ], dtype=np.float32)


def make_stuck_module(step_dim: int = STEP_DIM, hidden_ch: int = 32) -> Any:
    import torch
    import torch.nn as nn

    class _StuckTCN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv1 = nn.Conv1d(step_dim, hidden_ch, kernel_size=3, padding=1)
            self.conv2 = nn.Conv1d(hidden_ch, hidden_ch, kernel_size=5, padding=2)
            self.act = nn.GELU()
            self.head = nn.Sequential(
                nn.Linear(hidden_ch * 2 + step_dim, 32),
                nn.GELU(),
                nn.Dropout(0.15),
                nn.Linear(32, 2),
            )

        def forward(self, seq: Any) -> Any:
            # seq: (B, T, D)
            x = seq.permute(0, 2, 1).contiguous()
            h = self.act(self.conv1(x))
            h = h + self.act(self.conv2(h))
            feat = torch.cat([h.mean(dim=-1), h.amax(dim=-1), seq.mean(dim=1)], dim=-1)
            return self.head(feat)  # (B, 2): [stuck_physical, false_freeze]

    return _StuckTCN()


class TemporalStuckHead:
    """CPU-fast (<0.1 ms) wrapper for physical-stuck & false-freeze detection."""

    def __init__(
        self,
        *,
        net: Any,
        step_dim: int = STEP_DIM,
        window_steps: int = WINDOW_STEPS,
        hidden_ch: int = 32,
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        self.net = net.to('cpu').eval()
        self.step_dim = int(step_dim)
        self.window_steps = int(window_steps)
        self.hidden_ch = int(hidden_ch)
        self.metadata = dict(metadata or {})

    def predict(self, seq: np.ndarray, *, t_ns: int = 0) -> StuckPrediction:
        import torch

        arr = np.asarray(seq, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != self.step_dim:
            raise ValueError(f'Expected (T, {self.step_dim}) sequence, got {arr.shape}')
        if arr.shape[0] < self.window_steps:
            pad = np.repeat(arr[:1], self.window_steps - arr.shape[0], axis=0)
            arr = np.concatenate([pad, arr], axis=0)
        elif arr.shape[0] > self.window_steps:
            arr = arr[-self.window_steps:]
        with torch.inference_mode():
            x = torch.from_numpy(arr[None, :, :])
            probs = torch.sigmoid(self.net(x))[0].numpy()
        return StuckPrediction(
            t_ns=int(t_ns),
            p_stuck_physical=float(probs[0]),
            p_false_freeze=float(probs[1]),
            move_ratio=float(arr[:, 0].mean()),
            mean_motion=float(arr[:, 5].mean() * 0.25),
        )

    def predict_batch(self, seqs: np.ndarray) -> np.ndarray:
        import torch

        with torch.inference_mode():
            x = torch.from_numpy(np.asarray(seqs, dtype=np.float32))
            return torch.sigmoid(self.net(x)).numpy()

    def save(self, path: Path) -> Path:
        import torch

        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            'format': CHECKPOINT_FORMAT,
            'step_dim': self.step_dim,
            'window_steps': self.window_steps,
            'hidden_ch': self.hidden_ch,
            'state_dict': {k: v.detach().cpu() for k, v in self.net.state_dict().items()},
            'metadata': self.metadata,
        }, out)
        return out

    @classmethod
    def load(cls, path: Path) -> 'TemporalStuckHead':
        import torch

        payload = torch.load(Path(path), map_location='cpu', weights_only=False)
        if not isinstance(payload, dict) or payload.get('format') != CHECKPOINT_FORMAT:
            raise ValueError(f'Unexpected stuck_head checkpoint format in {path}')
        net = make_stuck_module(
            step_dim=int(payload['step_dim']),
            hidden_ch=int(payload['hidden_ch']),
        )
        net.load_state_dict(payload['state_dict'], strict=True)
        return cls(
            net=net,
            step_dim=int(payload['step_dim']),
            window_steps=int(payload['window_steps']),
            hidden_ch=int(payload['hidden_ch']),
            metadata=payload.get('metadata') or {},
        )


def heuristic_stuck_fallback(arr: np.ndarray, *, t_ns: int = 0) -> StuckPrediction:
    """Zero-dependency fallback when ``stuck_head_v5.pt`` is not yet trained or absent."""
    move_r = float(arr[:, 0].mean())
    mot = float(arr[:, 5].mean() * 0.25)
    td = float(arr[:, 6].mean() * 1.5)
    slm_r = float(arr[:, 9].mean())
    ceil_m = float(arr[:, 8].mean() * 2.0)
    stuck_p = 0.0
    if move_r >= 0.55 and mot < 0.012 and td < 0.08:
        stuck_p = 0.85 if ceil_m >= 0.85 else 0.72
    false_p = 0.0
    if move_r <= 0.10 and (slm_r >= 0.25 or mot < 0.005):
        false_p = 0.88
    return StuckPrediction(int(t_ns), stuck_p, false_p, move_r, mot)


class StuckWindowTracker:
    """Online 2-second ring buffer updated at ~10 Hz by the agent monitor loop."""

    def __init__(
        self,
        head: Optional[TemporalStuckHead] = None,
        *,
        window_steps: int = WINDOW_STEPS,
        stuck_thresh: Optional[float] = None,
    ) -> None:
        self.head = head
        self.window_steps = max(5, int(window_steps))
        meta_th = (head.metadata.get('stuck_thresh') if head is not None and isinstance(head.metadata, dict) else None)
        if stuck_thresh is not None:
            self.stuck_thresh = float(max(0.35, min(0.95, stuck_thresh)))
        elif isinstance(meta_th, (int, float)) and not isinstance(meta_th, bool):
            self.stuck_thresh = float(max(0.55, min(0.85, float(meta_th))))
        else:
            self.stuck_thresh = 0.72
        self._buf: deque[np.ndarray] = deque(maxlen=self.window_steps)
        self._stuck_streak_ms = 0.0
        self._last_ns: Optional[int] = None
        self.last: Optional[StuckPrediction] = None

    def reset(self) -> None:
        self._buf.clear()
        self._stuck_streak_ms = 0.0
        self._last_ns = None
        self.last = None

    def push(self, step_vec: np.ndarray, now_ns: int) -> Optional[StuckPrediction]:
        dt_ms = 100.0 if self._last_ns is None else min(max(0.0, (now_ns - self._last_ns) / 1e6), 500.0)
        self._last_ns = int(now_ns)
        self._buf.append(np.asarray(step_vec, dtype=np.float32))
        if len(self._buf) < max(8, self.window_steps // 2):
            return None
        arr = np.stack(list(self._buf), axis=0)
        pred = self.head.predict(arr, t_ns=now_ns) if self.head is not None else heuristic_stuck_fallback(arr, t_ns=now_ns)
        self.last = pred
        if pred.p_stuck_physical >= self.stuck_thresh:
            self._stuck_streak_ms = min(5_000.0, self._stuck_streak_ms + dt_ms)
        elif pred.p_stuck_physical < self.stuck_thresh * 0.5:
            # Clear accumulated wedge streak promptly once the player clearly breaks free
            self._stuck_streak_ms = max(0.0, self._stuck_streak_ms - dt_ms * 5.0)
        else:
            self._stuck_streak_ms = max(0.0, self._stuck_streak_ms - dt_ms * 1.5)
        return pred

    @property
    def stuck_streak_ms(self) -> float:
        return self._stuck_streak_ms
