"""무기 HUD(사이버펑크 오른쪽 아래 빨간 무기 윤곽 아이콘+이름)를 템플릿으로 읽는 빠른 지각 신호(A1, 지각만).

게임 카드의 perception.weapon {rect, ref_width, red, min_pixels, match_min, margin, templates: [{name, class, template}]}가 값을
주고, 이 모듈은 값을 인자로만 받는다. make_signals(spec, base_dir, ammo_present)가 프레임 -> {'weapon_name': 일치한 항목의
name(str|None), 'weapon_class': 일치한 항목의 class(str|None), 'weapon_slot': None} 함수를 만든다. 일치가 없는데
ammo_present(프레임)가 참이면(탄약 HUD는 읽힌다) weapon_class는 'unknown'이다.

weapon_slot은 늘 None이다. HUD에 슬롯 번호가 없다. 전환 기록으로 슬롯을 아는 것은 다음 단위의 몫이다.

읽기(match_weapon):
- rect를 자르고 ref_width 폭 기준 크기로 맞춘다(hp_number.crop_hp).
- 빨강 마스크(R > red[0], R - G > red[1], R - B > red[2])의 켜진 화소가 min_pixels 미만이면 불일치.
- 마스크(0/1)와 템플릿(PNG 0/255를 0..1로)을 똑같이 3x3 가우시안으로 흐리고 템플릿마다 TM_CCOEFF_NORMED 최댓값을 점수로 한다.
- 가장 높은 점수가 match_min 이상이고 둘째와의 차이가 margin 이상이면 확정, 아니면 불일치. 점수가 유한하지 않아도 불일치.

실측 근거는 카드 노트에 있다.

시험: python -m unittest agent.tests.test_weapon_hud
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


def load_templates(spec: Mapping, base_dir: Optional[Path] = None) -> list[tuple[str, str, np.ndarray]]:
    """카드 templates 항목을 (name, class, 흐린 템플릿)으로 읽는다. 영역(ref_width 폭 16:9 프레임 기준)보다 큰 템플릿은 ValueError."""
    ref_width = int(spec['ref_width'])
    blank = np.zeros((ref_width * 9 // 16, ref_width, 3), np.uint8)
    rh, rw = crop_hp(blank, spec['rect'], ref_width).shape[:2]
    out = []
    for item in spec['templates']:
        p = Path(item['template'])
        if not p.is_absolute() and base_dir is not None:
            p = Path(base_dir) / p
        try:
            with Image.open(p) as im:
                gray = np.asarray(im.convert('L'), dtype=np.float32) / 255.0
        except (OSError, ValueError) as e:
            raise ValueError(f'weapon: 무기 템플릿을 읽을 수 없다 ({p}): {e}') from e
        h, w = gray.shape
        if h > rh or w > rw:
            raise ValueError(f'weapon: 무기 템플릿이 영역 {rw}x{rh} px보다 크다 ({p}: {w}x{h})')
        out.append((item['name'], item['class'], _blur(gray)))
    return out


RED_GB_MAX = 0.55    # v5.31 C1: cap G/R and B/R to reject sunlit forearm skin (e.g. 199,119,78) while keeping HUD red


def match_weapon(crop: np.ndarray, templates: list, spec: Mapping) -> Optional[tuple[str, str]]:
    """(name, class) 또는 None."""
    z = np.asarray(crop).astype(np.int16)
    r, g, b = z[..., 0], z[..., 1], z[..., 2]
    c = spec['red']
    gb_max = float(spec.get('red_gb_max', RED_GB_MAX))
    mask = (r > c[0]) & (r - g > c[1]) & (r - b > c[2]) & (g <= gb_max * r) & (b <= gb_max * r)
    if np.count_nonzero(mask) < spec['min_pixels']:
        return None
    soft = _blur(mask)
    if any(t.shape[0] > soft.shape[0] or t.shape[1] > soft.shape[1] for _, _, t in templates):
        return None                                   # 16:9보다 납작한 프레임: 영역이 템플릿보다 작다
    scores = np.array([cv2.matchTemplate(soft, t, cv2.TM_CCOEFF_NORMED).max() for _, _, t in templates])
    if not np.isfinite(scores).all():
        return None
    order = np.argsort(scores)
    best = float(scores[order[-1]])
    second = float(scores[order[-2]]) if len(order) > 1 else -1.0
    if best < spec['match_min'] or best - second < spec['margin']:
        return None
    name, cls, _ = templates[int(order[-1])]
    return name, cls


def make_signals(spec: Mapping, base_dir: Optional[Path] = None,
                 ammo_present: Optional[Callable[[np.ndarray], bool]] = None) -> Callable[[np.ndarray], dict]:
    """카드 perception.weapon spec(GameCard.weapon_hud())으로 프레임 -> 신호 dict 함수를 만든다.
    ammo_present: 프레임 -> 탄약 HUD가 읽히는가. 일치가 없을 때만 부른다. 없으면 'unknown'은 나오지 않는다."""
    templates = load_templates(spec, base_dir)
    rect = tuple(float(v) for v in spec['rect'])
    ref_width = int(spec['ref_width'])

    def signals(image: np.ndarray) -> dict:
        image = np.asarray(image)
        got = match_weapon(crop_hp(image, rect, ref_width), templates, spec)
        if got is not None:
            name, cls = got
        else:
            name, cls = None, 'unknown' if ammo_present is not None and ammo_present(image) else None
        return {'weapon_name': name, 'weapon_class': cls, 'weapon_slot': None}

    return signals
