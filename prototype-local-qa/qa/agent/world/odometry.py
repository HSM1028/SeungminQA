"""자세 추정(오도메트리): 에이전트가 보낸 입력만으로 자기 위치와 방향을 추정한다.

게임 좌표는 읽지 않는다. 누른 이동 키 × 걷는 속도 + 시점 이동(마우스)을 더한다.
순수 계산이다(시계, 이미지, 입력 장치, 스레드를 쓰지 않는다). 시각은 호출하는 쪽이 ns 정수로 준다.
그래서 실행 중(틱마다)과 실행 뒤 타임라인 재생에서 같은 입력에 같은 결과가 나온다.
46_맵_학습_설계.md §3·§4를 따른다. 표준 라이브러리와 agent.contracts만 쓴다.

좌표 규약은 agent.contracts.Pose를 따른다(+z는 처음 바라본 쪽, +x는 그 오른쪽, 미터, yaw는 도).
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Mapping, Optional

from agent.contracts import Pose

if TYPE_CHECKING:
    from agent.world.gamecard import GameCard

STILL_MOTION = 0.002
"""화면 변화가 이 값보다 작으면 '안 움직였다'고 본다. 실측(아레나 15분, 10 Hz 프레임 6,015장): 벽을 밀 때는
92 %가 이 값 아래이고 자유롭게 걸을 때는 1 %다. 0.01로 두면 걷는 프레임의 21 %를 멈춘 것으로 잘못 본다
(밋밋한 벽과 바닥에서는 걸어도 화면이 조금만 변한다). 벽을 타고 미끄러질 때는 44 %가 이 값 아래라 가려내지 못한다."""

DEFAULT_TAP_MS = 80
"""tap에 ms가 없을 때 누르고 있는 시간."""

_MOVE_CONTROLS = (('forward', (0.0, 1.0)), ('back', (0.0, -1.0)),
                  ('left', (-1.0, 0.0)), ('right', (1.0, 0.0)))
"""이동 키를 얻는 카드 조작 이름 → (옆, 앞) 성분."""

_NS_PER_S = 1_000_000_000
_NS_PER_MS = 1_000_000


def _number(v: Any) -> bool:
    """bool이 아닌 유한한 숫자."""
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _positive(v: Any) -> bool:
    return _number(v) and v > 0


class Odometry:
    """입력만으로 자세를 추정한다. 스레드 하나(틱 스레드)에서만 부른다. 자물쇠가 없다.

    - yaw는 의도(move)가 오는 즉시 pose().yaw에 반영된다.
    - 위치는 on_frame이 올 때, [직전 프레임, 지금] 구간을 적분해 더한다.
      구간 안에서 키가 바뀌거나 회전이 온 시각, tap이 끝나는 시각에서 구간을 잘라 조각마다 계산한다.
    - still이 참인 프레임 구간의 이동량은 버린다(yaw 변화는 남는다).
    - hold는 release/release_all이 올 때까지 눌린 것이다. ms는 무시하므로 다시 보내도 결과가 같다.
    - 이전보다 이른 시각의 입력은 직전 시각으로 당겨 처리한다.
    """

    def __init__(self, keys: Mapping[str, tuple[float, float]], walk_mps: float,
                 units_per_degree: float, start_ns: int = 0) -> None:
        if not _positive(walk_mps):
            raise ValueError(f'walk_mps must be > 0: {walk_mps!r}')
        if not _positive(units_per_degree):
            raise ValueError(f'units_per_degree must be > 0: {units_per_degree!r}')
        self._keys = {k: (float(side), float(fwd)) for k, (side, fwd) in keys.items()}
        self._walk = float(walk_mps)
        self._upd = float(units_per_degree)
        self._active = True
        self._last_t = start_ns          # 처리한 가장 늦은 시각(이보다 이른 입력은 이 값으로 당긴다)
        self._frame_t = start_ns         # 마지막 프레임 시각
        self._cursor = start_ns          # 위치를 적분한 데까지의 시각
        self._x = 0.0
        self._z = 0.0
        self._yaw = 0.0                  # 지금 yaw
        self._yaw_int = 0.0              # _cursor 시점의 yaw(적분용)
        self._move_yaw: Optional[float] = None
        self._held: set[str] = set()     # 적분 시점에 hold로 눌린 키
        self._taps: dict[str, int] = {}  # 적분 시점에 tap으로 눌린 키 → 끝나는 시각
        self._events: list[tuple[int, str, Any]] = []   # 적분 전 의도(시각 순)
        self._carry = (0.0, 0.0)         # set_active(False)가 닫은 구간의 이동량(다음 on_frame이 정한다)
        self._carry_dir: Optional[tuple[float, float]] = None

    @classmethod
    def from_card(cls, card: 'GameCard', start_ns: int = 0) -> 'Odometry':
        """게임 카드에서 만든다. 이동 키는 forward/back/left/right 조작,
        걷는 속도는 map.walk_mps, 시점 보정값은 look.units_per_degree. 없으면 ValueError."""
        keys: dict[str, tuple[float, float]] = {}
        for name, vec in _MOVE_CONTROLS:
            c = card.control(name)
            key = c.get('key') if c else None
            if key:
                keys[key] = vec
            elif name == 'forward':
                raise ValueError('카드에 forward 조작의 key가 없다')
        m = card.data.get('map')
        walk = m.get('walk_mps') if isinstance(m, dict) else None
        if not _positive(walk):
            raise ValueError(f'카드 map.walk_mps가 없거나 0 이하: {walk!r}')
        look = card.control('look')
        upd = look.get('units_per_degree') if look else None
        if not _positive(upd):
            raise ValueError(f'카드 controls.look.units_per_degree가 없거나 0 이하: {upd!r}')
        return cls(keys, walk, upd, start_ns)

    # ------------------------------------------------------------ 입력

    def on_intent(self, t_ns: int, data: Mapping[str, Any]) -> None:
        """의도 하나. 꺼져 있거나, 모르는 kind·키, 이상한 data는 조용히 무시한다."""
        if not self._active or not isinstance(data, Mapping):
            return
        kind = data.get('kind')
        key = data.get('key')
        t = max(t_ns, self._last_t)
        if kind == 'move':
            dx = data.get('dx')
            if not _number(dx):
                return
            deg = dx / self._upd
            self._yaw += deg
            self._events.append((t, 'turn', deg))
        elif kind in ('hold', 'tap', 'release'):
            if not isinstance(key, str) or key not in self._keys:
                return
            if kind == 'tap':
                ms = data.get('ms')
                if ms is None:
                    ms = DEFAULT_TAP_MS
                if not _number(ms) or ms < 0:
                    return
                self._events.append((t, 'tap', (key, t + round(ms * _NS_PER_MS))))
            else:
                self._events.append((t, kind, key))
        elif kind == 'release_all':
            self._events.append((t, 'release_all', None))
        else:
            return
        self._last_t = t

    def on_frame(self, t_ns: int, still: bool) -> None:
        """프레임 하나. 꺼져 있으면 시각만 옮긴다."""
        t = max(t_ns, self._last_t)
        self._last_t = t
        self._frame_t = t
        if self._active:
            dx, dz, d = self._advance(t)
        else:
            dx, dz, d = 0.0, 0.0, None
            self._cursor = t
        cdx, cdz = self._carry
        cd = self._carry_dir
        self._carry = (0.0, 0.0)
        self._carry_dir = None
        if still:
            return
        dx += cdx
        dz += cdz
        d = d if d is not None else cd
        if d is not None:
            self._x += dx
            self._z += dz
            self._move_yaw = math.degrees(math.atan2(d[0], d[1])) % 360.0

    def set_active(self, active: bool, t_ns: int) -> None:
        """게임플레이 여부. 끄면 t까지의 구간을 닫고(이동량은 다음 on_frame의 still이 정한다)
        눌린 키를 전부 뗀다. 켜면 t부터 다시 적분한다. 같은 값이면 아무 일도 없다."""
        active = bool(active)
        if active == self._active:
            return
        t = max(t_ns, self._last_t)
        self._last_t = t
        if active:
            self._cursor = t
            self._active = True
            return
        dx, dz, d = self._advance(t)
        self._carry = (self._carry[0] + dx, self._carry[1] + dz)
        if d is not None:
            self._carry_dir = d
        self._held.clear()
        self._taps.clear()
        self._active = False

    def pose(self) -> Pose:
        """지금 자세. t_ns는 마지막 프레임 시각, yaw는 의도가 온 즉시의 값이다."""
        return Pose(t_ns=self._frame_t, x=self._x, z=self._z, yaw=self._yaw,
                    move_yaw=self._move_yaw, fix_ns=0)

    # ------------------------------------------------------------ 적분

    def _advance(self, t_end: int) -> tuple[float, float, Optional[tuple[float, float]]]:
        """_cursor부터 t_end까지 조각내 이동량을 더한다. (dx, dz, 마지막으로 움직인 조각의 방향)."""
        ev = self._events
        n = len(ev)
        i = 0
        cur = self._cursor
        dx = dz = 0.0
        last: Optional[tuple[float, float]] = None
        while True:
            while i < n and ev[i][0] <= cur:
                self._apply(ev[i])
                i += 1
            for k in [k for k, end in self._taps.items() if end <= cur]:
                del self._taps[k]
            if cur >= t_end:
                break
            nxt = t_end
            if i < n and ev[i][0] < nxt:
                nxt = ev[i][0]
            for end in self._taps.values():
                if end < nxt:
                    nxt = end
            sx, sz = self._step((nxt - cur) / _NS_PER_S)
            if sx or sz:
                dx += sx
                dz += sz
                last = (sx, sz)
            cur = nxt
        self._events = []
        self._cursor = cur
        return dx, dz, last

    def _apply(self, ev: tuple[int, str, Any]) -> None:
        _, kind, arg = ev
        if kind == 'turn':
            self._yaw_int += arg
        elif kind == 'hold':
            self._held.add(arg)
        elif kind == 'release':
            self._held.discard(arg)
            self._taps.pop(arg, None)
        elif kind == 'release_all':
            self._held.clear()
            self._taps.clear()
        elif kind == 'tap':
            key, end = arg
            self._taps[key] = max(end, self._taps.get(key, end))

    def _step(self, dt_s: float) -> tuple[float, float]:
        """지금 눌린 키와 yaw로 dt_s초 동안 움직인 (dx, dz)."""
        side = fwd = 0.0
        for k in self._held | self._taps.keys():
            s, f = self._keys[k]
            side += s
            fwd += f
        norm = math.hypot(side, fwd)
        if norm == 0.0:
            return 0.0, 0.0
        side /= norm
        fwd /= norm
        yaw = math.radians(self._yaw_int)
        sin, cos = math.sin(yaw), math.cos(yaw)
        dist = self._walk * dt_s
        return (fwd * sin + side * cos) * dist, (fwd * cos - side * sin) * dist
