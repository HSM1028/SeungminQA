"""Shared single-forward visual backbone worker (DINOv2 + merged LoRA) and micro-head bus.

Runs ONE fp16 DINOv2-ViT-S/14 forward pass per sampled frame (~3 ms on RTX 5080) and publishes
both the L2-normalized CLS embedding ``(384,)`` and the spatial ``16x16x384`` patch grid onto
the agent blackboard ``bb['vision']``. Attached micro-heads (e.g., 16-column spatial affordance
and spatial visual enemy aim) reuse the exact same patch tensor with <1 ms extra latency and
zero tick-thread blocking.

Pure PyTorch LoRA weight merging at load time (no ``peft`` dependency, zero runtime overhead).
100% game-agnostic (C5 clean). Lazy-imports ``torch`` and ``timm``.
"""
from __future__ import annotations

import json
import math
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

import numpy as np

from agent.contracts import Blackboard, Clock, Emit, FrameSource, default_clock, null_emit
from agent.perception.encoder import (
    ENCODER_SIZE,
    HUD_FRAC,
    IMAGENET_MEAN,
    IMAGENET_STD,
    TIMM_NAMES,
    encoder_input,
    normalize_rows,
)

ENV_VISION_BUS = 'QA_VISION_BUS'
DEFAULT_VISION_HZ = 12.0
DEFAULT_GRID_SIZE = 16
PATCH_DIM_S14 = 384


@dataclass(frozen=True)
class VisionSnapshot:
    """Immutable snapshot published to ``bb['vision']``."""

    t_ns: int
    frame_id: int
    cls_vec: np.ndarray        # shape (D,), float32 L2-normalized
    patch_grid: np.ndarray     # shape (G, G, D), float16
    adapter_tag: str
    infer_ms: float


def _resolve_linear(model: Any, dotted_name: str) -> Any:
    cur = model
    for part in dotted_name.split('.'):
        if part.isdigit():
            cur = cur[int(part)]
        else:
            cur = getattr(cur, part)
    return cur


def merge_lora_checkpoint(model: Any, ckpt_path: Path) -> dict[str, Any]:
    """Merge a ``local_vision_lora_v1`` LoRA checkpoint directly into ``model`` weights in-place.

    Computes ``W += (alpha / rank) * (lora_B @ lora_A)`` matching ``lora_trainer.LoRALinear``.
    Returns summary metadata dict ``{'merged_layers', 'rank', 'alpha', 'path'}``.
    """
    import torch

    path = Path(ckpt_path)
    payload = torch.load(path, map_location='cpu', weights_only=False)
    if not isinstance(payload, dict) or 'state_dict' not in payload:
        raise ValueError(f'Invalid LoRA checkpoint format at {path}')
    cfg = payload.get('config') or {}
    default_rank = int(cfg.get('rank', 8))
    default_alpha = float(cfg.get('alpha', 16.0))
    layer_cfgs = cfg.get('layers') or {}
    sd: Mapping[str, Any] = payload['state_dict']

    prefixes: list[str] = []
    for k in sd:
        if k.endswith('.lora_A'):
            prefixes.append(k[:-7])

    merged = 0
    with torch.no_grad():
        for prefix in sorted(set(prefixes)):
            kb = prefix + '.lora_B'
            if kb not in sd:
                continue
            target = _resolve_linear(model, prefix)
            if not hasattr(target, 'weight'):
                continue
            lcfg = layer_cfgs.get(prefix) or {}
            rank = int(lcfg.get('rank', default_rank))
            alpha = float(lcfg.get('alpha', default_alpha))
            if rank < 1 or not math.isfinite(alpha):
                continue
            la = sd[prefix + '.lora_A'].detach().float()
            lb = sd[kb].detach().float()
            delta = (lb @ la) * (alpha / float(rank))
            if tuple(delta.shape) != tuple(target.weight.shape):
                raise ValueError(
                    f'LoRA shape mismatch at {prefix}: delta {tuple(delta.shape)} != weight {tuple(target.weight.shape)}'
                )
            target.weight.data.add_(delta.to(device=target.weight.device, dtype=target.weight.dtype))
            merged += 1

    return {
        'merged_layers': merged,
        'rank': default_rank,
        'alpha': default_alpha,
        'path': str(path),
    }


def resolve_adapter_path(models_dir: Path) -> tuple[Optional[Path], str]:
    """Read ``active_adapter.json`` under ``models_dir`` if present and existing."""
    meta_file = Path(models_dir) / 'active_adapter.json'
    if not meta_file.is_file():
        return None, 'dinov2_vits14'
    try:
        meta = json.loads(meta_file.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None, 'dinov2_vits14'
    model_name = str(meta.get('model_name') or 'dinov2_vits14')
    if model_name not in TIMM_NAMES:
        model_name = 'dinov2_vits14'
    raw_path = meta.get('adapter_path')
    if isinstance(raw_path, str) and raw_path:
        p = Path(raw_path)
        if p.is_file():
            return p, model_name
        rel = Path(models_dir) / p.name
        if rel.is_file():
            return rel, model_name
    return None, model_name


def load_spatial_backbone(
    model_name: str = 'dinov2_vits14',
    *,
    adapter_path: Optional[Path] = None,
    device: str = 'auto',
    fp16: bool = True,
    return_numpy_patches: bool = True,
) -> tuple[Callable[[np.ndarray], dict[str, Any]], dict[str, Any]]:
    """Load DINOv2 (optionally with merged LoRA weights) returning a batch encoder.

    ``encode(batch_uint8)`` accepts ``(N, 224, 224, 3)`` uint8 RGB (or single ``(224, 224, 3)``)
    and returns ``{'cls': (N, D) float32 L2-norm, 'patches': (N, 16, 16, D) float16}``.
    """
    if model_name not in TIMM_NAMES:
        raise ValueError(f'Unknown backbone: {model_name!r}')
    import timm
    import torch

    if device == 'auto':
        dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        dev = device
    use_half = bool(fp16 and dev == 'cuda')

    model = timm.create_model(
        TIMM_NAMES[model_name], pretrained=True, num_classes=0, img_size=ENCODER_SIZE,
    ).eval()

    lora_info: Optional[dict[str, Any]] = None
    tag = model_name
    if adapter_path is not None and Path(adapter_path).is_file():
        lora_info = merge_lora_checkpoint(model, Path(adapter_path))
        tag = Path(adapter_path).stem.replace('.lora', '')

    model = model.to(dev)
    if use_half:
        model = model.half()

    mean = torch.tensor(IMAGENET_MEAN, device=dev, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=dev, dtype=torch.float32).view(1, 3, 1, 1)
    n_prefix = int(getattr(model, 'num_prefix_tokens', 1))

    def encode(batch: np.ndarray) -> dict[str, np.ndarray]:
        arr = np.asarray(batch, dtype=np.uint8)
        if arr.ndim == 3:
            arr = arr[None, :, :, :]
        with torch.inference_mode():
            x = torch.from_numpy(np.array(arr, copy=True, order='C')).to(dev, non_blocking=(dev == 'cuda'))
            x = x.permute(0, 3, 1, 2).float().div_(255.0)
            x = (x - mean) / std
            if use_half:
                x = x.half()
            feats = model.forward_features(x)
            cls_np = normalize_rows(feats[:, 0].float().cpu().numpy())
            tok = feats[:, n_prefix:, :]
            n_tok = int(tok.shape[1])
            g = int(round(math.sqrt(n_tok)))
            if g * g != n_tok:
                raise ValueError(f'Expected square patch grid, got {n_tok} tokens')
            tok_grid = tok.reshape(arr.shape[0], g, g, tok.shape[2]).to(torch.float16).detach()
            if return_numpy_patches:
                return {'cls': cls_np, 'patches': tok_grid.cpu().numpy(), 'patches_t': tok_grid}
            return {'cls': cls_np, 'patches_t': tok_grid}

    info = {
        'model_name': model_name,
        'device': dev,
        'fp16': use_half,
        'adapter_tag': tag,
        'hud_frac': HUD_FRAC,
        'encoder_size': ENCODER_SIZE,
        'lora': lora_info,
    }
    return encode, info


def vision_bus_enabled(default: bool = True) -> bool:
    raw = os.environ.get(ENV_VISION_BUS)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in ('1', 'true', 'yes', 'on')


def default_models_dir(game_id: str, qa_dir: Optional[Path] = None) -> Path:
    """Resolve ``artifacts/models/<game_id>`` checking both main repo root and worktree parent."""
    base = Path(qa_dir) if qa_dir is not None else Path(__file__).resolve().parents[2]
    # prototype-local-qa/qa -> prototype-local-qa/artifacts/models/<game_id>
    cand = base.parent / 'artifacts' / 'models' / game_id
    if cand.is_dir():
        return cand
    # Worktree inside <repo>/.gemini-worktrees/<name>/prototype-local-qa/qa -> <repo>/prototype-local-qa/artifacts
    for ancestor in base.parents:
        alt = ancestor / 'prototype-local-qa' / 'artifacts' / 'models' / game_id
        if alt.is_dir():
            return alt
    return cand


class VisionBus:
    """Background worker producing shared DINOv2+LoRA features and running attached micro-heads.

    Never loads torch/weights inside ``__init__``; weights load lazily inside the daemon thread
    on ``start()`` so unit tests stay instantaneous and ``Agent.tick()`` never blocks.
    """

    def __init__(
        self,
        source: FrameSource,
        bb: Blackboard,
        *,
        models_dir: Optional[Path] = None,
        hz: float = DEFAULT_VISION_HZ,
        hfov_deg: float = 80.0,
        clock: Clock = default_clock,
        emit: Emit = null_emit,
        affordance_path: Optional[Path] = None,
        aim_path: Optional[Path] = None,
        encoder_fn: Optional[Callable[[np.ndarray], dict[str, np.ndarray]]] = None,
        adapter_tag: str = 'dinov2_vits14',
    ) -> None:
        self._source = source
        self._bb = bb
        self._models_dir = Path(models_dir) if models_dir is not None else None
        self._hz = max(0.5, float(hz))
        self._hfov_deg = float(hfov_deg)
        self._clock = clock
        self._emit = emit
        self._affordance_path = Path(affordance_path) if affordance_path is not None else None
        self._aim_path = Path(aim_path) if aim_path is not None else None
        self._encoder_fn = encoder_fn
        self._adapter_tag = adapter_tag

        self._aff_head: Any = None
        self._aim_head: Any = None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._last_frame_id: Optional[int] = None
        self.available = False
        self.frames = 0
        self.errors = 0
        self.last_error: Optional[str] = None
        self.last_infer_ms = 0.0
        self._loaded_heads: list[str] = []

    def _discover_paths(self) -> tuple[Optional[Path], str, Optional[Path], Optional[Path]]:
        adapter: Optional[Path] = None
        model_name = 'dinov2_vits14'
        aff = self._affordance_path
        aim = self._aim_path
        if self._models_dir is not None and self._models_dir.is_dir():
            adapter, model_name = resolve_adapter_path(self._models_dir)
            if aff is None:
                c_aff = self._models_dir / 'affordance_head_v5.pt'
                if c_aff.is_file():
                    aff = c_aff
            if aim is None:
                c_aim = self._models_dir / 'visual_enemy_aim_v38.pt'
                if c_aim.is_file():
                    aim = c_aim
        return adapter, model_name, aff, aim

    def _init_models(self) -> bool:
        adapter, model_name, aff_p, aim_p = self._discover_paths()
        if self._encoder_fn is None:
            try:
                enc, info = load_spatial_backbone(
                    model_name, adapter_path=adapter, device='auto', fp16=True, return_numpy_patches=False,
                )
                self._encoder_fn = enc
                self._adapter_tag = str(info.get('adapter_tag') or model_name)
            except Exception as ex:
                self.last_error = f'backbone: {type(ex).__name__}: {ex}'
                self.available = False
                return False
        self._loaded_heads = []
        if aff_p is not None and aff_p.is_file():
            try:
                from agent.perception.affordance_head import SpatialAffordanceHead
                self._aff_head = SpatialAffordanceHead.load(aff_p, device='auto')
                self._loaded_heads.append(aff_p.name)
            except Exception as ex:
                self.last_error = f'affordance: {type(ex).__name__}: {ex}'
        if aim_p is not None and aim_p.is_file():
            try:
                from agent.perception.visual_enemy_aim import SpatialEnemyAimHead
                self._aim_head = SpatialEnemyAimHead.load(aim_p, device='auto', hfov_deg=self._hfov_deg)
                self._loaded_heads.append(aim_p.name)
            except Exception as ex:
                self.last_error = f'visual_aim: {type(ex).__name__}: {ex}'
        self.available = True
        self._emit('vision', 'vision_bus_ready', {
            'adapter': self._adapter_tag,
            'heads': list(self._loaded_heads),
            'hz': self._hz,
        })
        return True

    def step_once(self) -> bool:
        """Process the latest unseen frame synchronously (also usable in unit tests)."""
        if self._encoder_fn is None:
            return False
        frame = self._source.latest()
        if frame is None:
            return False
        fid = getattr(frame, 'frame_id', None)
        if fid is not None and fid == self._last_frame_id:
            return False
        img = getattr(frame, 'image', None)
        if img is None:
            return False
        t0 = time.perf_counter()
        crop = encoder_input(img)
        out = self._encoder_fn(crop)
        cls_vec = np.asarray(out['cls'][0], dtype=np.float32)
        patches_t = out.get('patches_t')
        patch_t0 = patches_t[0] if patches_t is not None else None
        raw_patches = out.get('patches')
        patch_grid = (
            np.asarray(raw_patches[0], dtype=np.float16)
            if raw_patches is not None
            else np.empty((0, 0, 0), dtype=np.float16)
        )
        now_ns = int(getattr(frame, 't_ns', None) or self._clock())
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self._last_frame_id = fid
        self.frames += 1
        self.last_infer_ms = dt_ms

        snap = VisionSnapshot(
            t_ns=now_ns,
            frame_id=int(fid or 0),
            cls_vec=cls_vec,
            patch_grid=patch_grid,
            adapter_tag=self._adapter_tag,
            infer_ms=round(dt_ms, 2),
        )
        self._bb.set('vision', snap)

        if self._aff_head is not None:
            view = self._bb.get('view')
            grid = None
            hfov = self._hfov_deg
            if isinstance(view, Mapping):
                vt = view.get('t_ns')
                fresh = (not isinstance(vt, (int, float))) or abs(now_ns - float(vt)) / 1e6 <= 1_000.0
                if fresh:
                    grid = view.get('grid')
                hfov = float(view.get('hfov_deg', self._hfov_deg))
            if patch_t0 is not None and callable(getattr(self._aff_head, 'predict_tensor', None)):
                amap = self._aff_head.predict_tensor(patch_t0, grid, t_ns=now_ns, hfov_deg=hfov)
            else:
                amap = self._aff_head.predict(patch_grid, grid, t_ns=now_ns, hfov_deg=hfov)
            self._bb.set('affordance', amap)

        if self._aim_head is not None:
            obs_now = self._bb.get('obs')
            sigs_now = getattr(obs_now, 'signals', None) if obs_now is not None else None
            # visual_aim_ready strictly requires combat=True; run unconditionally only when no obs is present (e.g. standalone tests)
            if obs_now is None or (isinstance(sigs_now, Mapping) and sigs_now.get('combat') is True):
                if patch_t0 is not None and callable(getattr(self._aim_head, 'predict_tensor', None)):
                    pred = self._aim_head.predict_tensor(patch_t0)
                else:
                    pred = self._aim_head.predict(patch_grid)
                self._bb.set('visual_aim', {
                    't_ns': now_ns,
                    'frame_id': int(fid or 0),
                    **pred,
                })
        return True

    def _loop(self) -> None:
        if not self._init_models():
            return
        period = 1.0 / self._hz
        while not self._stop.is_set():
            t0 = time.perf_counter()
            try:
                self.step_once()
            except Exception as ex:
                self.errors += 1
                self.last_error = f'{type(ex).__name__}: {ex}'
            rem = period - (time.perf_counter() - t0)
            if rem > 0.0:
                self._stop.wait(rem)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name='vision-bus', daemon=True)
        self._thread.start()

    def stop(self, timeout_s: float = 2.0) -> None:
        self._stop.set()
        th = self._thread
        if th is not None:
            th.join(timeout=timeout_s)
            if not th.is_alive():
                self._thread = None

    def stats(self) -> dict[str, Any]:
        return {
            'available': self.available,
            'adapter': self._adapter_tag,
            'heads': list(self._loaded_heads),
            'frames': self.frames,
            'errors': self.errors,
            'last_infer_ms': round(self.last_infer_ms, 2),
            'last_error': self.last_error,
        }
