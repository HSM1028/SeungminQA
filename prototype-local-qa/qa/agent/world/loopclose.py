"""돌아온 곳 확인(루프 닫기): 예전에 본 곳과 같은 장면이 다시 보이면 위치 추정의 누적 오차를 고친다.

오도메트리가 준 자세와 그 자리에서 본 장면의 서술자(L2 정규화 벡터)만 받는다. 정답 좌표는 읽지 않는다.
순수 계산이다(시계, 이미지, 입력 장치, 스레드를 쓰지 않는다). 시각은 호출하는 쪽이 ns 정수로 준다.
그래서 실행 중(프레임마다)과 녹화 재생에서 같은 입력에 같은 결과가 나온다.
46_맵_학습_설계.md §4.2를 따른다. numpy와 표준 라이브러리만 쓴다.

보정은 오도메트리 자세를 바꾸지 않고 따로 쥔 보정량(offset)으로 둔다. 쓰는 쪽이 correct()로 더한다.

위치의 불확실도 u(미터)를 늘 갖고 다닌다. 처음에는 0이고, observe 사이에 흐른 초 × gate_rate_mps만큼 커진다.
위치 좁히기 반경은 min(gate_max_m, gate_base_m + u)다. 기억마다 넣을 때의 u를 함께 적는다.
돌아온 곳을 받을 때 고르는 방식이 둘이다(LoopConfig.fix_noise_m).
- 아무 기억(None): 후보를 가리지 않고, 받으면 u를 0으로 되돌린다.
- 더 확실한 기억(숫자): 기억의 u + fix_noise_m이 지금의 u 이하인 기억만 후보다. 받으면 u를
  (1 − gain) × u + gain × (맞은 기억의 u + fix_noise_m)로 바꾼다. 틀어진 채 적힌 최근 기억으로
  옮겨 가며 오차가 번지는 것을 막으려는 방식이다.

기억의 위치는 적힌 뒤 고치지 않는 것이 기본이다. LoopConfig.refit을 켜면 보정을 받을 때 드러난 표류를
그 표류가 쌓이는 동안 적은 기억들에 나눠 되돌린다(직선으로 나누는 것은 표류가 시간에 고르게 쌓였다는 가정이다).
이미 낸 Closure와 지나간 correct() 값은 바뀌지 않는다. 기억만 고친다.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

_NS_PER_S = 1_000_000_000
_INITIAL_CAPACITY = 256


@dataclass(frozen=True)
class LoopConfig:
    """돌아온 곳 확인의 문턱들."""
    accept_dist: float
    """서술자 거리(제곱 L2) 문턱. 이 값 이하만 받는다. 음수면 아무것도 받지 않는다."""
    yaw_deg: float = 22.5
    """기억과 지금의 방향 차 한계(도)."""
    min_age_ns: int = 20_000_000_000
    """이보다 최근의 기억은 후보에서 뺀다(방금 본 곳과 맞는 것은 돌아온 것이 아니다)."""
    gate_base_m: float = 4.0
    """위치 좁히기 반경 = min(gate_max_m, gate_base_m + u). u는 불확실도(미터)로, 흐른 초 × gate_rate_mps씩 커지고
    아무 기억 방식에서는 보정을 받으면 0으로 돌아간다(마지막 보정 뒤 흐른 초 × gate_rate_mps)."""
    gate_rate_mps: float = 0.15
    gate_max_m: float = 24.0
    gain: float = 1.0
    """보정량에 곱한다. (0, 1]."""
    confirm: int = 1
    """연속 몇 번 같은 보정이 제안돼야 받는가. 1 이상. 세는 단위는 observe를 연속으로 부른 횟수라서
    observe를 부르는 빈도에 따라 걸리는 시간이 달라진다."""
    confirm_m: float = 3.0
    """연속 제안의 보정량 차이 한계(m)."""
    fix_noise_m: Optional[float] = None
    """None이면 아무 기억으로나 고친다. 숫자(0 이상)면 더 확실한 기억으로만 고친다: 기억의 u + fix_noise_m이
    지금의 u 이하인 기억만 후보이고, 받으면 u = (1 − gain) × u + gain × (맞은 기억의 u + fix_noise_m)."""
    refit: bool = False
    """True면 보정을 받을 때 지난 보정(또는 맞은 기억) 뒤에 적힌 기억들의 위치와 불확실도도 고친다
    (표류가 시간에 고르게 쌓였다는 가정으로 보정량을 시각 비율로 나눈다). False면 기억을 고치지 않는다."""

    def __post_init__(self) -> None:
        if self.fix_noise_m is not None and not (self.fix_noise_m >= 0):
            raise ValueError(f'fix_noise_m must be >= 0: {self.fix_noise_m!r}')
        if not (0.0 < self.gain <= 1.0):
            raise ValueError(f'gain must be in (0, 1]: {self.gain!r}')
        if not (self.confirm >= 1):
            raise ValueError(f'confirm must be >= 1: {self.confirm!r}')
        for name in ('yaw_deg', 'gate_base_m', 'gate_rate_mps', 'gate_max_m', 'confirm_m', 'min_age_ns'):
            v = getattr(self, name)
            if not (v >= 0):
                raise ValueError(f'{name} must be >= 0: {v!r}')


@dataclass(frozen=True)
class Closure:
    """받은 보정 하나."""
    t_ns: int
    keyframe: int          # 맞은 기억의 번호(observe를 부른 순서, 0부터)
    keyframe_t_ns: int
    dist: float            # 서술자 거리
    dx: float              # 실제로 더한 보정량(gain을 곱한 값)
    dz: float
    radius_m: float        # 그때의 위치 좁히기 반경


class LoopCloser:
    """장면 기억을 쌓으면서 돌아온 곳을 찾아 보정량을 고친다. 스레드 하나에서만 부른다. 자물쇠가 없다.

    - 기억은 observe를 부를 때마다 하나씩 쌓이고 지우지 않는다. 위치는 그때의 보정된 위치다.
      그때의 불확실도 u도 함께 적는다(받았으면 받은 뒤의 u).
    - 후보는 충분히 오래됐고, 방향이 비슷하고, 위치 좁히기 반경 안에 있는 기억이다.
      fix_noise_m이 숫자면 기억의 u + fix_noise_m이 지금의 u 이하여야 한다.
      후보 가운데 서술자 거리가 가장 작은 것이 문턱 안이면 그 기억에 지금 위치를 맞추자고 제안한다.
    - confirm번 연속으로 비슷한 제안이 와야 받는다. 받으면 보정량에 gain × 제안을 더한다.
    - refit이 켜져 있으면 받을 때 지나간 기억의 위치도 고친다. 맞은 기억의 시각과 지난 보정 시각 가운데
      늦은 쪽 t_s부터 지금 t_i까지 표류가 시간에 고르게 쌓였다고 보고, t_s보다 나중에 적힌 기억 k의 위치에
      (t_k − t_s)/(t_i − t_s) × (실제로 더한 보정량)을 더하고 불확실도를 min(지금 값, 받은 뒤의 u +
      gate_rate_mps × (t_i − t_k))로 줄인다. t_s 이전의 기억과 맞은 기억은 건드리지 않는다.
      이미 낸 Closure와 지나간 correct() 값은 바뀌지 않는다(지나간 추정은 그대로이고 기억만 고친다).
    """

    def __init__(self, config: LoopConfig) -> None:
        self._cfg = config
        self._ox = 0.0
        self._oz = 0.0
        self._u = 0.0                        # 지금의 불확실도(미터)
        self._t_fix = 0                      # 마지막으로 보정을 받은 시각(처음에는 첫 observe의 시각)
        self._last_t: Optional[int] = None
        self._streak = 0
        self._last_proposal = (0.0, 0.0)
        self._n = 0
        self._dim: Optional[int] = None
        cap = _INITIAL_CAPACITY
        self._pos = np.zeros((cap, 2), dtype=np.float64)
        self._yaw = np.zeros(cap, dtype=np.float64)
        self._t = np.zeros(cap, dtype=np.int64)
        self._umem = np.zeros(cap, dtype=np.float64)    # 기억마다 넣을 때의 불확실도
        self._vecs: Optional[np.ndarray] = None

    @property
    def offset(self) -> tuple[float, float]:
        """지금 보정량 (ox, oz)."""
        return self._ox, self._oz

    @property
    def keyframes(self) -> int:
        """기억 수."""
        return self._n

    @property
    def uncertainty(self) -> float:
        """지금의 위치 불확실도 u(미터)."""
        return self._u

    def positions(self) -> np.ndarray:
        """지금 기억에 적힌 위치의 사본. (N, 2) float64, 넣은 순서."""
        return self._pos[:self._n].copy()

    def uncertainties(self) -> np.ndarray:
        """지금 기억에 적힌 불확실도의 사본. (N,) float64, 넣은 순서."""
        return self._umem[:self._n].copy()

    def correct(self, x: float, z: float) -> tuple[float, float]:
        """오도메트리 위치에 지금 보정량을 더한 위치."""
        return x + self._ox, z + self._oz

    def observe(self, t_ns: int, x: float, z: float, yaw: float, vec) -> Optional[Closure]:
        """장면 하나. x, z, yaw는 보정 전의 오도메트리 자세(미터, 도), vec은 L2 정규화된 1차원 서술자.
        보정을 받으면 Closure, 아니면 None. 어느 쪽이든 이 장면을 기억에 넣는다."""
        v = np.asarray(vec, dtype=np.float64)
        if v.ndim != 1:
            raise ValueError(f'vec must be 1-D: shape {v.shape}')
        if self._dim is not None and v.shape[0] != self._dim:
            raise ValueError(f'vec length {v.shape[0]} != {self._dim}')
        if not np.all(np.isfinite(v)):
            raise ValueError('vec has NaN or inf')
        if self._last_t is not None and t_ns < self._last_t:
            raise ValueError(f't_ns went backwards: {t_ns} < {self._last_t}')
        v32 = v.astype(np.float32)
        v = v32.astype(np.float64)
        cfg = self._cfg
        if self._last_t is None:
            self._dim = v.shape[0]
            self._vecs = np.zeros((self._pos.shape[0], self._dim), dtype=np.float32)
            self._t_fix = t_ns
        else:
            self._u += cfg.gate_rate_mps * (t_ns - self._last_t) / _NS_PER_S
        self._last_t = t_ns

        cx, cz = x + self._ox, z + self._oz
        radius = min(cfg.gate_max_m, cfg.gate_base_m + self._u)

        n = self._n
        proposal: Optional[tuple[float, float]] = None
        best = -1
        best_dist = 0.0
        if n:
            ok = (t_ns - self._t[:n]) >= cfg.min_age_ns
            diff = np.abs((yaw - self._yaw[:n] + 180.0) % 360.0 - 180.0)
            ok &= diff <= cfg.yaw_deg
            ok &= np.hypot(self._pos[:n, 0] - cx, self._pos[:n, 1] - cz) <= radius
            if cfg.fix_noise_m is not None:
                ok &= self._umem[:n] + cfg.fix_noise_m <= self._u
            idx = np.flatnonzero(ok)
            if idx.size:
                d = self._vecs[idx].astype(np.float64) - v
                d = np.einsum('ij,ij->i', d, d)
                k = int(np.argmin(d))            # 같으면 앞의 것(번호가 작은 것)
                if d[k] <= cfg.accept_dist:
                    best = int(idx[k])
                    best_dist = float(d[k])
                    proposal = (float(self._pos[best, 0]) - cx, float(self._pos[best, 1]) - cz)

        accepted = False
        if proposal is None:
            self._streak = 0
        else:
            if (self._streak >= 1 and
                    math.hypot(proposal[0] - self._last_proposal[0],
                               proposal[1] - self._last_proposal[1]) <= cfg.confirm_m):
                self._streak += 1
            else:
                self._streak = 1
            self._last_proposal = proposal
            accepted = self._streak >= cfg.confirm

        closure: Optional[Closure] = None
        if accepted:
            dx = cfg.gain * proposal[0]
            dz = cfg.gain * proposal[1]
            self._ox += dx
            self._oz += dz
            if cfg.fix_noise_m is None:
                self._u = 0.0
            else:
                self._u = (1.0 - cfg.gain) * self._u + cfg.gain * (float(self._umem[best]) + cfg.fix_noise_m)
            self._streak = 0
            closure = Closure(t_ns=t_ns, keyframe=best, keyframe_t_ns=int(self._t[best]),
                              dist=best_dist, dx=dx, dz=dz, radius_m=radius)
            if cfg.refit:
                self._refit(t_ns, best, dx, dz)
            self._t_fix = t_ns

        self._remember(t_ns, x + self._ox, z + self._oz, yaw, v32)
        return closure

    def _refit(self, t_ns: int, best: int, dx: float, dz: float) -> None:
        """보정으로 드러난 표류를 지난 보정(또는 맞은 기억) 뒤에 적힌 기억들에 시각 비율로 나눠 되돌린다.
        이번 장면은 아직 기억에 없다. self._u는 받은 뒤의 값이다."""
        t_s = max(self._t_fix, int(self._t[best]))
        if t_ns <= t_s:
            return
        n = self._n
        idx = np.flatnonzero(self._t[:n] > t_s)
        if not idx.size:
            return
        w = (self._t[idx] - t_s) / (t_ns - t_s)
        self._pos[idx, 0] += w * dx
        self._pos[idx, 1] += w * dz
        self._umem[idx] = np.minimum(self._umem[idx],
                                     self._u + self._cfg.gate_rate_mps * (t_ns - self._t[idx]) / _NS_PER_S)

    def _remember(self, t_ns: int, x: float, z: float, yaw: float, v32: np.ndarray) -> None:
        n = self._n
        if n == self._pos.shape[0]:
            cap = n * 2
            self._pos = np.resize(self._pos, (cap, 2))
            self._yaw = np.resize(self._yaw, cap)
            self._t = np.resize(self._t, cap)
            self._umem = np.resize(self._umem, cap)
            self._vecs = np.resize(self._vecs, (cap, self._dim))
        self._pos[n, 0] = x
        self._pos[n, 1] = z
        self._yaw[n] = yaw
        self._t[n] = t_ns
        self._umem[n] = self._u
        self._vecs[n] = v32
        self._n = n + 1
