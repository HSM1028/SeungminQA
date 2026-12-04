"""상호작용 안내의 키 상자(예: 사이버펑크 화면 가운데 아래 '[F] Continue conversation'의 [F])를 템플릿으로 찾는 빠른 지각 신호.

게임 카드의 perception.prompt_cue {template, rect, gt, ref_width}가 값을 주고, 이 모듈은 값을 인자로만 받는다.
make_signals(spec, base_dir)가 프레임 -> {'prompt_cue': bool, 'prompt_cue_score': float} 함수를 만든다(상태 없음).
rect(비율 사각형) 안을 회색조로 바꿔 템플릿(ref_width 폭 기준, 프레임 폭에 비례해 늘린다)과 TM_CCOEFF_NORMED로 맞춘
최댓값이 score이고 score > gt면 prompt_cue가 참이다(perception.classifier의 template 조건과 같은 계산).

왜 있나: 안내는 그 대상을 마주 볼 때만 0.3~0.6초 떠서 2 Hz 느린 OCR(text_rois.prompt)이 놓치거나 깨진 글자로 읽는다
(25차 20261205-082910: 안내 두 번, 살아 있는 prompt 읽기 281번 가운데 허용 단어 0번). 빠른 지각(10 Hz)은 매 프레임 본다.
글자를 읽지 않으므로 어떤 안내인지는 모른다(줍기 '[F] Take'도 같다). 누를지는 미션 쪽이 목표 거리로 거른다.

시험: python -m unittest agent.tests.test_prompt_cue
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Mapping, Optional

import cv2
import numpy as np
from PIL import Image

from agent.perception.signals import roi


def load_template(path: Any, base_dir: Optional[Path] = None) -> np.ndarray:
    """템플릿 그림을 회색조로 읽는다. 상대 경로는 base_dir 기준. 읽지 못하거나 단색이면 ValueError."""
    p = Path(path)
    if not p.is_absolute() and base_dir is not None:
        p = Path(base_dir) / p
    try:
        with Image.open(p) as im:
            gray = cv2.cvtColor(np.asarray(im.convert('RGB')), cv2.COLOR_RGB2GRAY)
    except (OSError, ValueError) as e:
        raise ValueError(f'prompt_cue: 템플릿 그림을 읽을 수 없다 ({p}): {e}') from e
    if int(gray.min()) == int(gray.max()):
        raise ValueError(f'prompt_cue: 단색 그림은 템플릿이 될 수 없다 ({p})')
    return gray


def cue_score(image: np.ndarray, template: np.ndarray, rect, ref_width: int, cache: dict) -> float:
    """rect 안 회색조와 (프레임 폭에 맞춘) 템플릿의 정규화 상관 최댓값. 영역이 템플릿보다 작으면 0."""
    w = image.shape[1]
    if w not in cache:
        s = w / ref_width
        h0, w0 = template.shape
        cache[w] = template if s == 1 else cv2.resize(
            template, (max(1, round(w0 * s)), max(1, round(h0 * s))),
            interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    tmpl = cache[w]
    crop = np.ascontiguousarray(roi(image, rect), dtype=np.uint8)
    area = crop if crop.ndim == 2 else cv2.cvtColor(crop[..., :3], cv2.COLOR_RGB2GRAY)
    if tmpl.shape[0] > area.shape[0] or tmpl.shape[1] > area.shape[1]:
        return 0.0
    return float(cv2.matchTemplate(area, tmpl, cv2.TM_CCOEFF_NORMED).max())


def make_signals(spec: Mapping, base_dir: Optional[Path] = None) -> Callable[[np.ndarray], dict]:
    """카드 perception.prompt_cue spec(GameCard.prompt_cue())으로 프레임 -> 신호 dict 함수를 만든다."""
    template = load_template(spec['template'], base_dir)
    rect = tuple(float(v) for v in spec['rect'])
    gt = float(spec['gt'])
    ref_width = int(spec['ref_width'])
    cache: dict = {}

    def signals(image: np.ndarray) -> dict:
        score = cue_score(np.asarray(image), template, rect, ref_width, cache)
        return {'prompt_cue': score > gt, 'prompt_cue_score': round(score, 3)}

    return signals
