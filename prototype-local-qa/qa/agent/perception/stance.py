"""자세 아이콘 읽기: 화면 오른쪽 아래 빨간 사람 아이콘의 높이로 서기(stand)·웅크림(crouch)을 가른다(카드 perception.stance).

왜 있나(12-05 Head): 은신 웅크리기(mission_stealth)는 토글 키라 웅크린 채 다시 누르면 일어선다. 36·37차 main-live 확인:
웅크리기 키를 누르면 아이콘이 선 사람(1280x720에서 높이 42, 폭 12 px)에서 웅크린 사람(높이 22~23, 폭 13~15)으로 바뀐다.
37차 실행 기록 gameplay 1280장(2장에 1장): 높이 40대 389장, 20대 887장, 그 밖(전투·사망 아이콘 높이 12 폭 31, 로딩 0) 25장.
은신 목숨에서는 점프·우회 걸음마다 약 0.6초 선 사람으로 바뀌었다가 저절로 웅크림으로 돌아온다(101.6·107.1·112.5초 …).
37차 첫 프레임(1.1초)은 36차가 끝날 때의 웅크림 그대로였다(실행을 웅크린 채 시작할 수 있다).

읽기(read_stance): rect 안에서 R >= red_min, R-G >= 60, R-B >= 50인 화소의 가장 큰 8-연결 성분을 본다. 폭이 max_w 이하이고
높이가 stand_h 안이면 'stand', crouch_h 안이면 'crouch', 그 밖(성분 없음 포함)은 None. 크기는 ref_width 폭 기준(프레임 폭에 비례).
확정(StanceStabilizer): 같은 읽기가 confirm번 잇따르면 stance로 확정한다. 확정과 같은 읽기 없이 None·다른 읽기가 stale_reads번 쌓이면 stance를 비운다.
신호: stance_read(이번 프레임), stance(확정, 없으면 None).
시험: python -m unittest agent.tests.test_stance
"""
from __future__ import annotations

from typing import Callable, Mapping, Optional

import cv2
import numpy as np


def read_stance(image_rgb: np.ndarray, spec: Mapping) -> Optional[str]:
    """image_rgb: HxWx3 uint8 RGB 프레임 전체."""
    h_img, w_img = image_rgb.shape[:2]
    if h_img == 0 or w_img == 0:
        return None
    x0, y0, x1, y1 = (float(v) for v in spec['rect'])
    crop = np.asarray(image_rgb[int(y0 * h_img):int(y1 * h_img), int(x0 * w_img):int(x1 * w_img), :3]).astype(np.int16)
    if crop.size == 0:
        return None
    r, g, b = crop[..., 0], crop[..., 1], crop[..., 2]
    mask = ((r >= int(spec['red_min'])) & (r - g >= 60) & (r - b >= 50)).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    scale = w_img / float(spec['ref_width'])
    w, h = stats[k, cv2.CC_STAT_WIDTH] / scale, stats[k, cv2.CC_STAT_HEIGHT] / scale
    if w > float(spec['max_w']):
        return None
    for name in ('stand', 'crouch'):
        lo, hi = spec[f'{name}_h']
        if lo <= h <= hi:
            return name
    return None


class StanceStabilizer:
    def __init__(self, confirm: int, stale_reads: int) -> None:
        self.confirm = confirm
        self.stale_reads = stale_reads
        self.stable: Optional[str] = None
        self._last: Optional[str] = None
        self._run = 0
        self._misses = 0

    def feed(self, v: Optional[str]) -> Optional[str]:
        self._run = self._run + 1 if v is not None and v == self._last else (1 if v is not None else 0)
        self._last = v
        if v is not None and (self._run >= self.confirm or v == self.stable):   # 확정과 같은 읽기 한 번도 어긋남 수를 비운다
            self.stable = v
            self._misses = 0
        elif v != self.stable:
            self._misses += 1
            if self._misses >= self.stale_reads:
                self.stable = None
        return self.stable


def make_signals(spec: Mapping) -> Callable[[np.ndarray], dict]:
    """카드 perception.stance spec(GameCard.stance())으로 프레임 -> 신호 dict 함수를 만든다(상태를 가진다)."""
    stab = StanceStabilizer(int(spec['confirm']), int(spec['stale_reads']))

    def signals(image: np.ndarray) -> dict:
        v = read_stance(np.asarray(image), spec)
        return {'stance_read': v, 'stance': stab.feed(v)}

    return signals
