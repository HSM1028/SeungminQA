"""목표 마커 아래의 거리 글자(예: "500M"). 마커 위치(quest_marker.detect_marker)를 기준으로 글자 상자를 잘라
이진화해 OCR로 읽고, 두 번 연달아 같게 읽힐 때만 믿는다. 느린 지각 스레드에서만 부른다(BT 틱 안에서 부르지 않는다).

게임 카드의 perception.marker_dist가 상자·이진화·해석 값(DistParams)을 준다. 코어는 게임 값을 품지 않는다.

순수 함수: label_crop(프레임에서 글자 상자 자르기), binarize(노란 글자를 검은 글자·흰 바탕으로), parse_dist(글자 -> 미터).
MarkerDistReader가 SlowPerception처럼 스레드로 돌며 블랙보드에 쓴다:
bb['objective_dist'] = {'m': 이번 읽기(int|None), 'raw': OCR 원문, 'valid': 형식에 맞았는가, 't_ns': 프레임 시각,
                        'stable_m': 확정값(int|None), 'stable_t_ns': 확정한 읽기의 프레임 시각, 'reads': OCR을 돌린 횟수}
(통째로 바꿔 쓴다). stable_m은 형식에 맞는 같은 값이 연달아 두 번 읽힐 때 생긴다.
큰 변화: 지금 stable_m과의 차이가 jump_m(50 M) + walk_mps(10 m/s) x (stable_t_ns부터 지난 초)보다 크면 짧은 시간에 걸어서 못 가는
변화다. 그런 값은 jump_reads(10, 2 Hz로 5초)번 이어져야 확정한다. 이어짐은 앞 읽기와 jump_band_m(25 M, 한 칸) 안이면 센다(걸으면서 475 -> 450으로
줄어도 이어진다). 형식에 맞지 않은 읽기는 이 이어짐을 끊지 않고 건너뛴다(가장자리 마커는 '500'·'560M' 같은 오독이 섞인다).
마커가 화면 끝에 붙거나 밝은 배경이면 같은 오독이 몇 번씩 이어진다: 14차(20261205-050046) 오른쪽 끝 '500M'을 '300M'·'200M'으로 2~3번,
21차(20261205-070830) 382~385초 오른쪽 끝 '500M'을 '0M'·'00M'으로 4번 넘게(상자는 프레임 안, 앞의 '50'이 베이지 벽 위 이진화에서 사라짐),
21차 375·401초 '600M' 두 번. 시간 여유를 두는 까닭: 사람 녹화 20261204-000857은 마커가 안 보이는 동안 걸어 650 -> 475(11초),
375 -> 80(25초)처럼 크게 줄었고, 801초 목표가 바뀐 뒤에는 가장자리 마커가 500·550·600을 오가며 실제로 475·450으로 줄었다.
시간 여유 없이 10번 연속만 요구하면 이 확정들이 아예 안 났다. 이 규칙으로는 191·824초에 확정된다(옛 규칙 187·803초).
대가: 확정값이 오래 묵은 뒤(마커가 오래 안 보임)의 오독은 그만큼 쉽게 들어온다(20초 묵으면 250 M 차이까지 두 번).
0·자리 빠짐: 확정값과 jump_m보다 크게 다르면서 0이거나 자리가 빠진 꼴(읽은 숫자가 확정값 숫자보다 짧고 그 안에 들어 있다:
500 -> 0·00·50)인 읽기는 몇 번이 이어져도 확정에 쓰지 않는다(형식에 맞지 않은 읽기처럼 m None. stats suspect_reads).
가장 잦고 위험한 오독이다: 21차(20261205-070830) 오른쪽 끝, 23차(20261205-074714) 181.5초 아래 끝(뒤) 마커가 어두운 벽 앞에서
'500M'을 '0M'으로 10번 넘게 읽어 0 M가 확정됐고, 가짜 작은 값은 M2 거짓 성공과 LoopHeading 거짓 성공으로 바로 이어진다.
걸어서 500에서 0이나 50으로 가려면 그 사이 값(475, 450, …, 100, 90, …)을 지나고 그 값들은 이 꼴이 아니라 차례로 확정된다.
대가: 새 목표의 거리가 마침 지난 확정값의 일부 숫자면(500 -> 50) 숫자가 그 꼴에서 벗어날 때까지(걸어서 45 M 등) 확정되지 않는다.
크게 줄어든 읽기: 확정값의 1/5(shrink_frac) 이하로 줄어든 읽기는, 마커가 화면 끝(left·right·behind)에 있거나 확정 뒤 지난
시간에 걸어서(walk_mps) 못 줄 만큼 줄었으면 jump_m 안이어도 큰 변화처럼 jump_reads번 이어져야 확정한다. 36차(20261205-155347)
225·249초와 37차(20261205-160311) 162초에 50·30 M를 '5M'·'3M'으로 두 번 읽어 5·3 M가 확정됐다(1~2초 뒤 50·30으로 돌아옴,
249·162초는 마커가 왼쪽 끝 '<' 옆, 225초 재생은 마커가 등 뒤이고 50을 0.5초 전에 확정). 30 -> 3은 차이 27 M라 jump_m 안이고
40 -> 3은 자리 빠짐 꼴도 아니다. 화면 가운데 마커의 묵은 확정값에서는 받는다: 33차 75초 80 -> 15(40초), 35차 81초 50 -> 10(15초),
133초 60 -> 10(9.5초)은 마커가 가려진 동안 걸어 들어간 진짜 값이다(사이 읽기 20·15가 빈 읽기에 짝이 끊겨 확정되지 못했다).
미룬 읽기는 두 번 확정의 짝으로 세지 않는다. 가운데 마커의 미룸은 걸어서 설명될 때까지만이다(30 확정 뒤 '3M'이 이어지면
약 2.7초 뒤부터 다시 두 번으로 확정한다). 늘어나는 쪽(경유 지점이 바뀌어 15 -> 100)은 건드리지 않는다. 남는 오독: 32차(20261205-103036) 799초 묵은 80(20초) 뒤 가운데
마커의 60을 '6M'으로 두 번 읽은 것은 걸러지지 않는다.
격자(카드 grid_m, grid_from_m): grid_from_m 이상인 값이 grid_m의 배수가 아니면 형식에 맞지 않은 읽기로 본다(m None, 짝을 끊는다).
사이버펑크는 100 M 이상을 25 M 단위로 보인다(사람 녹화 20261204-000857: 950·900·…·650, 475·450·425·400·375, 550·500만 두 번 넘게
이어졌고 730·590·508·460·430·153은 한두 번 튄 오독). 20차(20261205-065130) 왼쪽 끝 '500M'을 '590M'으로 읽은 확정 3번이 이것으로 걸린다.
100 M 아래는 단위가 잘다(100·90·…·50·40·35·…·15·10, 15·16). 카드에 grid_m이 없으면 검사하지 않는다.
사이에 틀리거나 다른 값이 끼면 짝만 끊기고
지난 stable_m은 그대로 둔다(낡았는지는 읽는 쪽이 stable_t_ns로 본다). 마커가 안 보인 프레임은 OCR을 돌리지 않고 짝도 건드리지 않는다.
stable_m이 바뀔 때 사건 perception/objective_dist{m, raw, t_ns}를 낸다.

시험: python -m unittest agent.tests.test_marker_dist
"""
from __future__ import annotations

import re
import threading
from collections import deque
from dataclasses import dataclass, replace
from typing import Any, Mapping, Optional

import cv2
import numpy as np

from agent.contracts import Blackboard, Clock, Emit, FrameSource, default_clock, null_emit
from agent.perception.ocr import OcrUnavailable
from agent.perception.quest_marker import MarkerObs, MarkerParams, detect_marker

_WINDOW = 200   # OCR 시간은 최근 이만큼만 남긴다
_BORDER = 12    # Tesseract는 글자가 가장자리에 붙으면 못 읽는다. 흰 테두리(px, 확대 뒤)


@dataclass(frozen=True)
class DistParams:
    """게임 카드 perception.marker_dist에서 온 값. 모두 기본값이 있다(GameCard.marker_dist()가 채운다).

    box_px: 마커 원 중심 기준 [x0, y0, x1, y1] 오프셋(ref_width 폭 기준 px, 프레임 폭에 비례해 늘린다).
    scale: 이진화 전 확대 배율. level: 어두운 쪽(5%)과 밝은 쪽(99.5%) 백분위 사이에서 문턱이 놓일 비율.
    chars: OCR이 낼 수 있는 글자(화이트리스트). pattern: 글자 전체가 맞아야 하고 묶음 하나가 미터 수다.
    """
    box_px: tuple[float, float, float, float] = (-24.0, 10.0, 24.0, 27.0)
    ref_width: int = 1280
    scale: int = 5
    level: float = 0.75
    chars: str = '0123456789M'
    pattern: str = r'^(\d{1,4})M$'
    hz: float = 2.0
    grid_m: Optional[int] = None    # grid_from_m 이상의 거리는 grid_m의 배수여야 한다. None이면 검사하지 않는다
    grid_from_m: int = 100
    jump_m: int = 50            # 아래 일곱은 카드에서 읽지 않는다(실측으로 정한 판정 규칙)
    jump_reads: int = 10
    jump_band_m: int = 25
    walk_mps: float = 10.0
    near_band_m: int = 100
    near_tol_m: int = 5
    shrink_frac: float = 0.2    # 확정값의 이 비율 이하로 줄어든 읽기(화면 끝 마커이거나 걸어서 못 줄 때)는 jump_reads번 이어져야 확정한다

    @classmethod
    def from_spec(cls, spec: Mapping) -> "DistParams":
        """GameCard.marker_dist()의 spec에서 만든다. 적지 않은 값은 기본값."""
        d = cls()
        return cls(
            box_px=tuple(float(v) for v in spec.get('box_px', d.box_px)),
            ref_width=int(spec.get('ref_width', d.ref_width)),
            scale=int(spec.get('scale', d.scale)),
            level=float(spec.get('level', d.level)),
            chars=str(spec.get('chars', d.chars)),
            pattern=str(spec.get('pattern', d.pattern)),
            hz=float(spec.get('hz', d.hz)),
            grid_m=int(spec['grid_m']) if spec.get('grid_m') is not None else None,
            grid_from_m=int(spec.get('grid_from_m', d.grid_from_m)),
        )


# ---------------------------------------------------------------- 순수 함수

def label_crop(image: np.ndarray, obs: MarkerObs, params: DistParams) -> Optional[np.ndarray]:
    """마커 아래 글자 상자를 프레임에서 자른다(프레임 안으로 자른다). 비면(마커가 안 보이거나 상자가 프레임 밖) None."""
    if not obs.seen:
        return None
    h_img, w_img = image.shape[:2]
    k = w_img / params.ref_width
    cx, cy = obs.x * w_img, obs.y * h_img
    x0 = max(0, int(cx + params.box_px[0] * k))
    y0 = max(0, int(cy + params.box_px[1] * k))
    x1 = min(w_img, int(cx + params.box_px[2] * k))
    y1 = min(h_img, int(cy + params.box_px[3] * k))
    if x1 <= x0 or y1 <= y0:
        return None
    return image[y0:y1, x0:x1]


def binarize(crop: np.ndarray, params: DistParams) -> np.ndarray:
    """노란 글자를 흰 바탕의 검은 글자로 바꾼 2차원 uint8 이미지(흰 테두리 포함).

    노란색은 R과 G가 모두 밝아서 min(R, G)를 밝기로 쓴다(배경의 하늘·건물은 한쪽이 낮다).
    확대한 뒤 백분위로 문턱을 잡아 밝은 쪽(글자)을 0, 나머지를 255로 만든다."""
    g = np.ascontiguousarray(crop[..., :2].min(axis=2), dtype=np.uint8)
    h, w = g.shape
    g = cv2.resize(g, (w * params.scale, h * params.scale), interpolation=cv2.INTER_CUBIC)
    lo, hi = np.percentile(g, 5), np.percentile(g, 99.5)
    _, b = cv2.threshold(g, float(lo + params.level * (hi - lo)), 255, cv2.THRESH_BINARY_INV)
    return cv2.copyMakeBorder(b, _BORDER, _BORDER, _BORDER, _BORDER, cv2.BORDER_CONSTANT, value=255)


def dropped_digits(m: int, stable_m: Optional[int]) -> bool:
    """m이 0이거나, m의 숫자가 stable_m 숫자보다 짧고 그 안에 들어 있다(자리가 빠진 꼴: 500 -> 0, 50)."""
    if stable_m is None or m == stable_m:
        return False
    return m == 0 or (len(str(m)) < len(str(stable_m)) and str(m) in str(stable_m))


def parse_dist(text: str, params: DistParams) -> Optional[int]:
    """공백을 뺀 글자 전체가 pattern과 맞으면 첫 묶음의 정수, 아니면 None. 격자(grid_m) 밖의 값도 None."""
    s = ''.join(str(text).split())
    m = re.match(params.pattern, s)
    if m is None or m.end() != len(s):
        return None
    try:
        v = int(m.group(1))
    except (IndexError, ValueError):
        return None
    if params.grid_m and v >= params.grid_from_m and v % params.grid_m:
        return None
    return v


# ---------------------------------------------------------------- 읽는 스레드

class MarkerDistReader:
    """최신 프레임에서 마커를 찾고 그 아래 거리 글자를 OCR로 읽어 블랙보드 objective_dist에 쓴다.

    ocr는 read(image) -> str을 가진 것(errors 속성이 있으면 늘어난 것을 실패로 센다). None이거나 OcrUnavailable을 던지면
    available이 False가 된다. step()은 OCR 예외를 밖으로 던지지 않고 오류 수만 센다(실패한 프레임은 블랙보드를 건드리지 않는다).
    """

    def __init__(self, source: FrameSource, marker_params: MarkerParams, dist_params: DistParams, ocr: Any,
                 bb: Blackboard, clock: Clock = default_clock, emit: Emit = null_emit) -> None:
        if dist_params.hz <= 0:
            raise ValueError('hz는 0보다 커야 한다')
        self._source = source
        self._marker = marker_params
        self._params = dist_params
        self._ocr = ocr
        self._bb = bb
        self._clock = clock
        self._emit = emit
        self._period_ns = int(1e9 / dist_params.hz)
        self._lock = threading.RLock()
        self._last_frame_id: Optional[int] = None
        self._processed = 0
        self._errors = 0
        self._last_error: Optional[str] = None
        self._available = ocr is not None
        self._times: deque = deque(maxlen=_WINDOW)
        self._reads = 0
        self._run_m: Optional[int] = None        # 연달아 형식에 맞게 읽힌 같은 값
        self._run_len = 0                         # 그 값이 연달아 읽힌 횟수
        self._far_m: Optional[int] = None        # 큰 변화 읽기의 마지막 값
        self._far_len = 0                         # 큰 변화 읽기가 jump_band_m 안에서 이어진 횟수
        self._off_grid = 0                        # 형식은 맞지만 격자 밖이라 버린 읽기 수
        self._suspect = 0                         # 0이거나 자리가 빠진 꼴이라 확정에 쓰지 않은 읽기 수
        self._stable_m: Optional[int] = None
        self._stable_t_ns: Optional[int] = None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _agrees(self, m: int, prev: Optional[int]) -> bool:
        """연달아 읽힌 두 값을 같은 값으로 본다. near_band_m 아래(1 M 단위 표시)에서는 near_tol_m 차이까지 같다고 본다:
        걸으면서 2 Hz로 읽으면 가까운 거리는 읽을 때마다 몇 M씩 바뀌어 똑같은 값이 두 번 이어지지 않는다."""
        if prev is None:
            return False
        if m == prev:
            return True
        p = self._params
        return max(m, prev) < p.near_band_m and abs(m - prev) <= p.near_tol_m

    def _far_change(self, m: int, t_ns: int) -> bool:
        """stable_m에서 jump_m + walk_mps x (stable_t_ns부터 지난 초)보다 크게 바뀐 값이다(짧은 시간에 걸어서 못 가는 변화)."""
        if self._stable_m is None or self._stable_t_ns is None:
            return False
        p = self._params
        allow = p.jump_m + p.walk_mps * max(0.0, (t_ns - self._stable_t_ns) / 1e9)
        return abs(m - self._stable_m) > allow

    def _shrunk(self, m: int, t_ns: int, edge: str) -> bool:
        """stable_m의 shrink_frac(1/5) 이하로 줄었거나, 화면 끝(left·right·behind) 마커에서
        짧은 시간에 절반 이하·12M 이상 급락(예: 햇빛 배경 35M→10M→4M)한 읽기는 jump_reads번 확인한다."""
        s, p = self._stable_m, self._params
        if s is None or self._stable_t_ns is None or m >= s:
            return False
        dt_s = max(0.0, (t_ns - self._stable_t_ns) / 1e9)
        if m <= s * p.shrink_frac:
            return True if edge != 'none' else (s - m > p.walk_mps * dt_s)
        if edge != 'none' and s >= 15 and m <= s * 0.5 and (s - m) >= 12:
            return (s - m) > 4.0 * dt_s
        return False

    def _suspect_read(self, m: int) -> bool:
        """확정값과 jump_m보다 크게 다르면서 0이거나 자리가 빠진 꼴이다(500 -> 0·00·50). 확정에 쓰지 않는다."""
        return (self._stable_m is not None and abs(m - self._stable_m) > self._params.jump_m
                and dropped_digits(m, self._stable_m))

    @property
    def available(self) -> bool:
        return self._available

    def _fail(self, ex: BaseException) -> None:
        self._errors += 1
        self._last_error = f'{type(ex).__name__}: {ex}'

    # ------------------------------------------------------------ 한 걸음

    def step(self) -> Optional[dict]:
        """새 프레임이 있으면 읽어 블랙보드에 쓰고, 쓴 값을 돌려준다. 건너뛰거나 읽기에 실패하면 None."""
        with self._lock:
            if not self._available:
                return None
            try:
                frame = self._source.latest()
            except Exception as ex:
                self._fail(ex)
                return None
            if frame is None or frame.frame_id == self._last_frame_id:
                return None
            self._last_frame_id = frame.frame_id
            try:
                image = np.asarray(frame.image)
                bb_obs = self._bb.get('obs')
                bb_sigs = getattr(bb_obs, 'signals', None) if bb_obs is not None else None
                if (
                    bb_obs is not None
                    and getattr(bb_obs, 'frame_id', None) == frame.frame_id
                    and isinstance(bb_sigs, dict)
                    and 'marker_seen' in bb_sigs
                ):
                    obs = MarkerObs(
                        seen=bool(bb_sigs['marker_seen']),
                        x=float(bb_sigs.get('marker_x', -1.0)),
                        y=float(bb_sigs.get('marker_y', -1.0)),
                        bearing_deg=float(bb_sigs.get('marker_bearing', 0.0)),
                        edge=str(bb_sigs.get('marker_edge', 'none')),
                    )
                else:
                    obs = detect_marker(image, self._marker)
                crop = label_crop(image, obs, self._params)
                binary = binarize(crop, self._params) if crop is not None else None
            except Exception as ex:
                self._fail(ex)
                return None
            raw, m = '', None
            changed = False
            if binary is not None:
                began = self._clock()
                errors_before = getattr(self._ocr, 'errors', 0)
                try:
                    raw = str(self._ocr.read(binary))
                except OcrUnavailable:
                    self._available = False
                    return None
                except Exception as ex:
                    self._fail(ex)
                    return None
                if getattr(self._ocr, 'errors', 0) > errors_before:
                    self._errors += 1             # OCR이 스스로 센 실패(시간 초과 등)도 같다
                    self._last_error = str(getattr(self._ocr, 'last_error', None))
                    return None
                self._times.append((self._clock() - began) / 1e6)
                self._reads += 1
                m = parse_dist(raw, self._params)
                if m is None and parse_dist(raw, replace(self._params, grid_m=None)) is not None:
                    self._off_grid += 1
                if m is not None and self._suspect_read(m):
                    self._suspect += 1
                    m = None                      # 몇 번이 이어져도 확정에 쓰지 않는다
                if m is None:
                    self._run_m, self._run_len = None, 0
                else:
                    self._run_len = self._run_len + 1 if self._agrees(m, self._run_m) else 1
                    self._run_m = m
                    shrunk = self._shrunk(m, frame.t_ns, obs.edge)
                    if self._far_change(m, frame.t_ns) or shrunk:
                        self._far_len = self._far_len + 1 if (self._far_m is not None and
                                                              abs(m - self._far_m) <= self._params.jump_band_m) else 1
                        self._far_m = m
                        confirm = self._far_len >= self._params.jump_reads
                        if shrunk:
                            self._run_len = 0     # 미룬 읽기는 두 번 확정의 짝으로 세지 않는다(마커가 끝에서 벗어나도 새로 센다)
                    else:
                        self._far_m, self._far_len = None, 0
                        confirm = self._run_len >= 2
                    if confirm:
                        changed = m != self._stable_m
                        self._stable_m = m
                        self._stable_t_ns = frame.t_ns
            out = {'m': m, 'raw': raw, 'valid': m is not None, 't_ns': frame.t_ns,
                   'stable_m': self._stable_m, 'stable_t_ns': self._stable_t_ns, 'reads': self._reads}
            self._bb.set('objective_dist', out)
            self._processed += 1
            if changed:
                try:
                    self._emit('perception', 'objective_dist', {'m': self._stable_m, 'raw': raw, 't_ns': frame.t_ns})
                except Exception as ex:
                    self._fail(ex)
            return dict(out)

    # ------------------------------------------------------------ 스레드

    def start(self) -> None:
        """hz로 step()을 도는 스레드를 시작한다. 읽을 수 없거나 이미 돌면 시작하지 않는다."""
        if not self._available:
            return
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name='marker-dist', daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        t = self._thread
        if t is not None and t is not threading.current_thread():
            t.join(timeout)
        if t is None or not t.is_alive():
            close_fn = getattr(self._ocr, 'close', None)
            if callable(close_fn):
                close_fn()

    def _run(self) -> None:
        while not self._stop.is_set() and self._available:
            began = self._clock()
            try:
                self.step()
            except Exception as ex:  # step이 스스로 못 잡은 예외에도 스레드는 산다
                with self._lock:
                    self._fail(ex)
            elapsed = self._clock() - began
            self._stop.wait(max(0.0, (self._period_ns - elapsed) / 1e9))

    # ------------------------------------------------------------ 통계

    def stats(self) -> dict[str, Any]:
        with self._lock:
            times = list(self._times)
            p50, p95 = (np.percentile(times, [50, 95]) if times else (0.0, 0.0))
            return {'processed': self._processed, 'errors': self._errors,
                    'last_error': self._last_error, 'available': self._available,
                    'reads': self._reads, 'stable_m': self._stable_m, 'off_grid_reads': self._off_grid,
                    'suspect_reads': self._suspect,
                    'ocr_p50_ms': float(p50), 'ocr_p95_ms': float(p95)}
