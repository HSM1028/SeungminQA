"""장면 인코더(DINOv2) 공용 부품. 녹화 재생(eval.place_eval)과 실행(perception.place)이 같은 함수를 쓰게 여기 둔다.

프레임 -> `encoder_input`(HUD 띠를 자르고 224x224로 줄임) -> `load_encoder`가 돌려준 `encode`(fp16 DINOv2)
-> `normalize_rows`(L2 정규화) 순서다. 재생은 녹화기가 저장한 JPEG를 읽은 프레임에서, 실행은 메모리의 프레임을
`jpeg_roundtrip`으로 같은 JPEG 손실을 거치게 한 프레임에서 시작한다.

torch/timm은 `load_encoder`를 불렀을 때만 늦게 불러온다. CUDA나 torch/timm이 없으면 ValueError.
"""
from __future__ import annotations

import io

import numpy as np
from PIL import Image

HUD_FRAC = 0.14                        # 위쪽 HUD 띠
ENCODER_SIZE = 224
TIMM_NAMES = {
    'dinov2_vits14': 'vit_small_patch14_dinov2.lvd142m',
    'dinov2_vitb14': 'vit_base_patch14_dinov2.lvd142m',
}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
REPLAY_JPEG_QUALITY = 80               # 녹화기(harness.recorder.FrameRecorder)의 저장 품질 기본값


def encoder_input(arr):
    """HUD 띠를 자르고 224x224로 줄인 (224,224,3) uint8."""
    h, w = arr.shape[:2]
    im = Image.fromarray(np.ascontiguousarray(arr, dtype=np.uint8)).crop((0, int(h * HUD_FRAC), w, h))
    return np.asarray(im.resize((ENCODER_SIZE, ENCODER_SIZE), Image.Resampling.BOX), dtype=np.uint8)


def load_encoder(name):
    """timm DINOv2를 fp16으로 올려 encode((N,224,224,3) uint8 RGB) -> {'cls': (N,D), 'mean': (N,D)}를 돌려준다."""
    if name not in TIMM_NAMES:
        raise ValueError(f'모르는 인코더: {name!r} (가능: {", ".join(TIMM_NAMES)})')
    try:
        import timm
        import torch
    except ImportError as ex:
        raise ValueError(f'인코더를 쓰려면 torch와 timm이 필요합니다: {ex}')
    if not torch.cuda.is_available():
        raise ValueError('인코더를 쓰려면 CUDA가 필요합니다: torch.cuda.is_available()이 False')
    model = timm.create_model(TIMM_NAMES[name], pretrained=True, num_classes=0,
                              img_size=ENCODER_SIZE).eval().cuda().half()
    mean = torch.tensor(IMAGENET_MEAN, device='cuda').view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device='cuda').view(1, 3, 1, 1)

    def encode(batch):
        with torch.inference_mode():
            x = torch.from_numpy(np.ascontiguousarray(batch)).cuda().permute(0, 3, 1, 2).float() / 255.0
            f = model.forward_features(((x - mean) / std).half())
            return {'cls': f[:, 0].float().cpu().numpy(),
                    'mean': f[:, model.num_prefix_tokens:].float().mean(dim=1).cpu().numpy()}
    return encode


def normalize_rows(v):
    """(N,D)를 행마다 L2 정규화한 float32. 0 벡터는 0으로 남는다(NaN이 되지 않는다)."""
    v = np.asarray(v, dtype=np.float32)
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)


def jpeg_roundtrip(arr, quality=REPLAY_JPEG_QUALITY):
    """(H,W,3) uint8 RGB를 녹화기와 같은 호출로 JPEG에 눌렀다가 다시 읽은 (H,W,3) uint8 RGB.

    재생의 서술자는 녹화기가 저장한 JPEG(품질 80)를 다시 읽은 프레임에서 나왔으므로, 실행에서도 같은 손실을 거치게 한다."""
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(arr)).save(buf, format='JPEG', quality=quality)
    buf.seek(0)
    with Image.open(buf) as im:
        return np.asarray(im.convert('RGB'))
