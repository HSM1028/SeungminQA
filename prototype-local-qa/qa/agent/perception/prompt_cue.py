"""상호작용 안내의 키 상자(예: 사이버펑크 화면 가운데 아래 '[F] Continue conversation'의 [F])를 템플릿으로 찾는 빠른 지각 신호.

게임 카드의 perception.prompt_cue {template, rect, gt, ref_width, deny_ranges?, deny_gt}가 값을 주고, 이 모듈은 값을 인자로만 받는다.
make_signals(spec, base_dir)가 프레임 -> {'prompt_cue': bool, 'prompt_cue_score': float, 'prompt_cue_deny': float, 'prompt_cue_x': float}
함수를 만든다(상태 없음). prompt_cue_x는 맞춘 자리 왼쪽 끝의 프레임 폭 비율이다(영역이 템플릿보다 작으면 -1.0). 사이버펑크 안내 줄은
가운데 정렬이라 F 상자 x가 글자 길이를 나타낸다: '[F] Talk' 0.497(x 636), '[F] Continue conversation' 0.431(x 552)
(27·28·30차 프레임). 미션 쪽이 이 값으로 안내를 갈라 막는다(mission.prompt.cue_x).
rect(비율 사각형) 안을 회색조로 바꿔 템플릿(ref_width 폭 기준, 프레임 폭에 비례해 늘린다)과 TM_CCOEFF_NORMED로 맞춘
최댓값이 score이고 score > gt면 prompt_cue가 참이다(perception.classifier의 template 조건과 같은 계산).
deny_ranges(HSV 범위 목록)가 있으면 맞춘 자리(템플릿 크기 상자)의 화소 가운데 그 색인 비율이 deny이고, deny > deny_gt면
prompt_cue는 거짓이다. 사이버펑크의 빨간 안내(불법 'Break in', 막힌 '(Disabled)')는 키 상자 모양이 같아 점수가 넘으므로 색으로 거른다.

왜 있나: 안내는 그 대상을 마주 볼 때만 0.3~0.6초 떠서 2 Hz 느린 OCR(text_rois.prompt)이 놓치거나 깨진 글자로 읽는다
(25차 20261205-082910: 안내 두 번, 살아 있는 prompt 읽기 281번 가운데 허용 단어 0번). 빠른 지각(10 Hz)은 매 프레임 본다.
글자를 읽지 않으므로 어떤 안내인지는 모른다(줍기 '[F] Take'도 같다). 누를지는 미션 쪽이 목표 거리로 거른다.
같은 계산을 다른 HUD 표시에도 쓴다: make_signals(spec, base_dir, name='talk_cue')는 신호 이름만 talk_cue·talk_cue_score·
talk_cue_deny로 바꾼다(카드 perception.talk_cue: 사이버펑크 대사 중 오른쪽 아래 'Skip Ahead [Y]' 안내).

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


def cue_match(image: np.ndarray, template: np.ndarray, rect, ref_width: int, cache: dict):
    """(score, box): rect 안 회색조와 (프레임 폭에 맞춘) 템플릿의 정규화 상관 최댓값과 그 자리의 원본 화소 상자.
    영역이 템플릿보다 작으면 (0.0, None)."""
    score, box, _ = cue_find(image, template, rect, ref_width, cache)
    return score, box


def cue_find(image: np.ndarray, template: np.ndarray, rect, ref_width: int, cache: dict):
    """(score, box, x): cue_match에 맞춘 자리 왼쪽 끝의 프레임 폭 비율 x를 더한다. 영역이 템플릿보다 작으면 (0.0, None, -1.0)."""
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
        return 0.0, None, -1.0
    _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(area, tmpl, cv2.TM_CCOEFF_NORMED))
    px0 = min(int(np.floor(min(1.0, max(0.0, float(rect[0]))) * w)), w - 1)     # signals.roi와 같은 왼쪽 끝
    return float(score), crop[y:y + tmpl.shape[0], x:x + tmpl.shape[1]], (px0 + x) / w


def cue_score(image: np.ndarray, template: np.ndarray, rect, ref_width: int, cache: dict) -> float:
    """rect 안 회색조와 (프레임 폭에 맞춘) 템플릿의 정규화 상관 최댓값. 영역이 템플릿보다 작으면 0."""
    return cue_match(image, template, rect, ref_width, cache)[0]


def color_frac(box: Optional[np.ndarray], ranges) -> float:
    """RGB 상자 화소 가운데 HSV 범위(OpenCV, 양 끝 포함) 합집합에 드는 비율. 상자가 없거나 회색조면 0."""
    if box is None or box.ndim != 3 or not box.size or not ranges:
        return 0.0
    hsv = cv2.cvtColor(np.ascontiguousarray(box[..., :3]), cv2.COLOR_RGB2HSV)
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in ranges:
        mask |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
    return float(np.count_nonzero(mask)) / mask.size


def make_signals(spec: Mapping, base_dir: Optional[Path] = None,
                 name: str = 'prompt_cue') -> Callable[[np.ndarray], dict]:
    """카드 perception.prompt_cue spec(GameCard.prompt_cue())으로 프레임 -> 신호 dict 함수를 만든다.
    신호 이름은 name, name_score, name_deny, name_x다(perception.talk_cue는 name='talk_cue')."""
    template = load_template(spec['template'], base_dir)
    rect = tuple(float(v) for v in spec['rect'])
    gt = float(spec['gt'])
    ref_width = int(spec['ref_width'])
    deny_ranges = [tuple(tuple(int(c) for c in p) for p in r) for r in spec.get('deny_ranges') or []]
    deny_gt = float(spec.get('deny_gt', 0.1))
    cache: dict = {}

    def signals(image: np.ndarray) -> dict:
        score, box, x = cue_find(np.asarray(image), template, rect, ref_width, cache)
        deny = color_frac(box, deny_ranges)
        return {name: score > gt and not deny > deny_gt, f'{name}_score': round(score, 3),
                f'{name}_deny': round(deny, 3), f'{name}_x': round(x, 4)}

    return signals
