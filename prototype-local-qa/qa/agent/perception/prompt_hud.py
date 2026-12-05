"""키 안내 목록(사이버펑크 오른쪽 아래 빨간 글자 줄)을 템플릿으로 읽어 탈것·무기 상태를 내는 빠른 지각 신호(A1b, 지각만).

게임 카드의 perception.prompts {rect, ref_width, red, min_pixels, match_min, templates: {안내 이름: 그림 또는 그림 목록}, signals: {신호 이름:
{true: [안내 이름], false: [안내 이름]}}}가 값을 주고, 이 모듈은 값을 인자로만 받는다. make_signals(spec, base_dir)가 프레임 ->
{신호 이름: bool|None} 함수를 만든다(카드 signals의 in_vehicle·weapon_drawn). 어느 안내가 어느 신호의 참·거짓인지는 카드가 정한다.

왜 있나: 실기에서 F 안내로 오토바이에 탄 뒤 무기 없이 117발을 눌렀다. 실행기가 '탈것에 타 있나', '무기를 들고 있나'를 알아야
한다. 이 신호는 관측만 하고 입력을 내지 않는다.

읽기(match_prompts, read_flags):
- rect를 자르고 ref_width 폭 기준 크기로 맞춘다(hp_number.crop_hp).
- 빨강 마스크(R > red[0], R - G > red[1], R - B > red[2])를 프레임당 한 번 만든다. 켜진 화소가 min_pixels 미만이면 일치 없음.
- 마스크(0/1)와 템플릿(PNG 0/255를 0..1로)을 똑같이 3x3 가우시안으로 흐리고, TM_CCOEFF_NORMED 최댓값이 match_min 이상인 템플릿을
  모두 일치로 본다(안내는 여러 줄이 함께 뜬다). 그림이 목록인 안내는 모든 그림이 match_min 이상이어야 일치다.
- 신호마다 일치한 안내가 true 쪽에만 있으면 True, false 쪽에만 있으면 False, 양쪽 다 있거나 어느 쪽도 없으면 None이다.

템플릿(prompt_*.png)은 1280x720 기준 프레임에서 잘라 낸 빨강 마스크다.

실측(시제품, 실프레임 3370장, match_min 0.90; 차 안 목록은 거의 없는 표본): 틀린 일치의 최고 점수는 0.87이었다. 밝은 배경에서 흐려진 진짜 글자는 0.88~0.89라
놓치고 None이 된다.

draw_weapon은 그림 둘(전체 'Draw Weapon'과 앞 낱말 'Draw')을 함께 본다. 전체 그림만으로는 차 안의 'Cycle Weapon'이 최고 0.926으로
맞아 weapon_drawn이 뒤집혔다. 12-06 표본(000857·233308·001251) 낮은 쪽 점수: 'Cycle Weapon' 프레임 63장 최고 0.888, 총을 든 보행
878장 최고 0.851, 'Draw Weapon' 보행 94장은 모두 0.90 이상.

holster_weapon을 탈것 참으로 두는 근거: 'Dodge/Dash'·'Crouch'가 맞은 보행 826장에서 holster_weapon 최고 0.858(차 안 목록에만 뜬다).
일치한 안내의 아래 끝은 y 611(1280 기준)까지여서 영역 아래(660)와 탄약 영역(648부터)에 닿지 않았다.

시험: python -m unittest agent.tests.test_prompt_hud
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Mapping, Optional

import cv2
import numpy as np
from PIL import Image

from agent.perception.hp_number import crop_hp


def _blur(mask: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(mask.astype(np.float32), (3, 3), 0)


def load_template(path: Any, base_dir: Optional[Path] = None) -> np.ndarray:
    """안내 템플릿 그림(0/255 회색조)을 흐린 float 0..1로 읽는다."""
    p = Path(path)
    if not p.is_absolute() and base_dir is not None:
        p = Path(base_dir) / p
    try:
        with Image.open(p) as im:
            gray = np.asarray(im.convert('L'), dtype=np.float32) / 255.0
    except (OSError, ValueError) as e:
        raise ValueError(f'prompts: 안내 템플릿을 읽을 수 없다 ({p}): {e}') from e
    return _blur(gray)


def match_prompts(crop: np.ndarray, templates: Mapping[str, list], spec: Mapping) -> set[str]:
    """영역 crop(RGB)에서 일치한 안내 이름들."""
    z = np.asarray(crop).astype(np.int16)
    r, g, b = z[..., 0], z[..., 1], z[..., 2]
    c = spec['red']
    mask = (r > c[0]) & (r - g > c[1]) & (r - b > c[2])
    if np.count_nonzero(mask) < spec['min_pixels']:
        return set()
    soft = _blur(mask)

    def hit(t: np.ndarray) -> bool:
        if t.shape[0] > soft.shape[0] or t.shape[1] > soft.shape[1]:     # 아주 납작한 프레임: 영역이 템플릿보다 작다
            return False
        return cv2.matchTemplate(soft, t, cv2.TM_CCOEFF_NORMED).max() >= spec['match_min']

    return {name for name, parts in templates.items() if all(hit(t) for t in parts)}


def read_flags(matched: set[str], rules: Mapping) -> dict:
    """일치한 안내 이름들 -> {신호 이름: True|False|None}. rules는 카드의 signals."""
    out = {}
    for name, sides in rules.items():
        yes, no = bool(matched.intersection(sides['true'])), bool(matched.intersection(sides['false']))
        out[name] = yes if yes != no else None
    return out


def make_signals(spec: Mapping, base_dir: Optional[Path] = None) -> Callable[[np.ndarray], dict]:
    """카드 perception.prompts spec(GameCard.prompt_hud())으로 프레임 -> 신호 dict 함수를 만든다."""
    templates = {name: [load_template(p, base_dir) for p in ([path] if isinstance(path, str) else path)]
                 for name, path in spec['templates'].items()}
    rect = tuple(float(v) for v in spec['rect'])
    ref_width = int(spec['ref_width'])

    def signals(image: np.ndarray) -> dict:
        crop = crop_hp(np.asarray(image), rect, ref_width)
        return read_flags(match_prompts(crop, templates, spec), spec['signals'])

    return signals
