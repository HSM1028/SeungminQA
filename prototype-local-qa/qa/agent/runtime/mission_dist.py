"""목표까지 남은 거리(HUD의 'N M')를 보고 마커 쪽으로 걸어도 되는지 가르는 BT 조건.

  조건  marker_near

왜 있나: 사이버펑크의 목표는 보통 500 M 쯤 떨어져 건물 뒤에 있다. 화면 마커의 직선 방향(bearing)은 건물을 뚫고 가리켜서
쓸모가 없고, 체크포인트에서는 지하실 쪽을 도로 가리키기도 한다. 그래서 목표가 가까울 때만 마커를 따라 걷는다.

지각이 쓰는 블랙보드 키(여기서는 읽기만 한다):
  bb['objective_dist'] {'m': int|None, 'raw': str, 'valid': bool, 't_ns': int, 'stable_m': int|None,
                        'stable_t_ns': int|None, 'reads': int}
stable_m은 연속 두 번 같게 읽힌 거리(미터), stable_t_ns는 그 확인을 낸 프레임의 시각이다. 한 번만 읽힌 값(m)은 쓰지 않는다.

규칙: 카드에 mission.marker가 없거나 marker.near_m이 없으면 True(문턱 없음, 예전 동작).
near_m이 있으면 지금 관측의 신호 objective_close가 참이거나, objective_dist가 있고 stable_m이 정수이고 DIST_FRESH_MS 안에
확인됐고 stable_m <= near_m일 때만 True. 그 밖에 신호가 없거나 낡았거나 멀면 False(신호 없음은 멀다고 본다).

생산자 DistBias(틱 스레드): 확정 거리(stable_m)의 변화로 route 쪽 편향 bb['route_bias']를 낸다.
왜 있나: 사람 플레이어도 처음엔 틀린 쪽으로 걸었고, 거리가 500 -> 550으로 늘어나는 걸 보고 돌아섰다. 거리가 줄면 지금 방향이 맞으니
계속 가고(keep), 늘기만 하면 반대로 돌아선다(turn). 미니맵 갈래 고르기(route 잎)가 이 편향을 읽는다. 여기서는 만들기만 한다.
  bb['route_bias'] {'deg': 화면 기준 각도(+오른쪽, 0 앞, 180 뒤), 't_ns': 그 각도를 잰 관측 프레임 시각, 'until_ns': 유효 끝,
                    'src': 'dist', 'id': 'dist:<n>'}  (새 id가 있어야 소비자가 다시 쓴다)
규칙(틱마다): 게임 화면이고 전투가 아니고 경로가 보이고 stable_m이 fresh_ms 안일 때만 본다(아니면 늘어남 세기를 접는다).
기준은 둘이고 처음 본 stable_m으로 잡는다. 가까워짐 기준 keep_ref는 마지막 편향 때 값이라 천천히 줄어도(1 M 단위 구간) 누적된다:
stable_m <= keep_ref - step_m이면 keep(deg 0, keep_until_ms). 멀어짐 기준 ref_m은 마지막 편향 뒤 최솟값이다:
stable_m >= ref_m + step_m이 worse_hold_ms 넘게 이어지면 turn(deg 180, turn_until_ms)을 turn_cooldown_ms 간격으로 낸다.
편향을 내면 두 기준을 지금 값으로 다시 잡는다. 그 사이면 늘어남 세기를 접고 ref_m = min(ref_m, stable_m).
목표(bb.objective.id)가 바뀌면 둘 다 새로 잡는다.
경유 지점 점프: 직전에 본 stable_m이 WAYPOINT_NEAR_M(50) 이하였는데 다음 확정이 WAYPOINT_JUMP_M(80) 이상이면 두 기준만 새 값으로
잡고 편향은 내지 않는다(waypoint_jumps로 센다). 직전 값을 본 지 WAYPOINT_GAP_MS(15초)가 지났으면 점프로 보지 않는다(오래 쉰 뒤의 차이는
걸어서 생길 수 있다). 12-05 Head: 'Enter the mall.'은 첫 경유 지점(10~15 M)을 지나면 마커가 하역장 안 100~125 M로
옮겨 가는데, 이것을 멀어짐으로 읽어 목숨마다 'farther' 180도를 냈다(36차 20261205-155347 287.0초 dist:11, 대부분 채택 안 됨).
Head 제안은 15 M였지만 2 Hz 읽기가 10~15 M를 놓치고 20·25·45·50 M에서 바로 125 M로 뛴 경우가 32~37차에 7번 있어 50 M로 넓혔다.
걸어서는 확정 두 번 사이에 30 M 넘게 멀어지지 못한다(진짜 멀어짐은 60 -> 70 -> 80 -> 90 -> 100처럼 10 M씩, 32차 932초).
다른 생산자(src가 'dist'가 아닌 SLM 등)의 편향이 아직 유효하면 덮어쓰지 않는다(yielded로 센다). 상태는 갱신해 매 틱 다시 시도하지 않는다.
사건: route_bias_set{id, src, deg, reason, m, ref_m}(reason: closer|farther).
카드 mission.dist_bias(양수 값, 모두 선택): step_m 25, worse_hold_ms 3000, turn_until_ms 8000, keep_until_ms 20000,
turn_cooldown_ms 15000, fresh_ms 5000. perception.marker_dist가 있어야 켜진다(dist_bias_enabled).
"""
from __future__ import annotations

import math
from numbers import Real
from typing import Any, Mapping, Optional

from agent.bt.registry import Registry
from agent.contracts import Emit, resolve

DIST_FRESH_MS = 5000                                  # 확인된 거리를 믿는 최대 나이(프레임 시각 기준)


def _near_m(ctx) -> Optional[float]:
    """카드 mission.marker.near_m. 카드에 mission.marker가 없거나 near_m이 없으면 None(문턱 없음)."""
    card = ctx.services.get('card')
    mission_fn = getattr(card, 'mission', None)
    mission = mission_fn() if callable(mission_fn) else None
    marker = mission.get('marker') if isinstance(mission, dict) else None
    near = marker.get('near_m') if isinstance(marker, dict) else None
    return near


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def marker_near(ctx) -> bool:
    """목표가 가깝다(또는 문턱이 없다). 문턱이 있으면 지금 관측의 objective_close(가까울 때만 뜨는 목표 아이콘)가 참이거나
    신선하게 확인된 거리가 near_m 이하일 때만 True."""
    near = _near_m(ctx)
    if near is None:
        return True
    if not isinstance(near, Real) or isinstance(near, bool):
        return False
    signals = getattr(ctx.snap.get('obs'), 'signals', None)
    if isinstance(signals, Mapping) and signals.get('objective_close') is True:
        return True
    dist = ctx.snap.get('objective_dist')
    if not isinstance(dist, dict):
        return False
    stable_m, stable_t = dist.get('stable_m'), dist.get('stable_t_ns')
    if not _is_int(stable_m) or not _is_int(stable_t):
        return False
    if (ctx.now_ns - stable_t) / 1e6 > DIST_FRESH_MS:
        return False
    return stable_m <= near


SRC = 'mission'
BIAS_DEFAULTS = {'step_m': 25, 'worse_hold_ms': 3000, 'turn_until_ms': 8000, 'keep_until_ms': 20000,
                 'turn_cooldown_ms': 15000, 'fresh_ms': 5000}
"""mission.dist_bias에서 적지 않은(또는 양수가 아닌) 값."""
WAYPOINT_NEAR_M = 50
WAYPOINT_JUMP_M = 80
WAYPOINT_GAP_MS = 15_000
"""경유 지점 점프: 직전 stable_m <= WAYPOINT_NEAR_M에서 >= WAYPOINT_JUMP_M로 뛰면 편향 없이 기준만 다시 잡는다(모듈 설명)."""


def _finite(v: Any) -> bool:
    return isinstance(v, Real) and not isinstance(v, bool) and math.isfinite(v)


def _card_section(card, getter: str) -> Any:
    fn = getattr(card, getter, None)
    try:
        return fn() if callable(fn) else None
    except Exception:
        return None


def dist_bias_enabled(card) -> bool:
    """카드에 mission.dist_bias가 있고 perception.marker_dist도 있다(거리를 읽어야 편향을 낼 수 있다)."""
    mission = _card_section(card, 'mission')
    return (isinstance(mission, dict) and mission.get('dist_bias') is not None
            and _card_section(card, 'marker_dist') is not None)


def _in_gameplay(snap: Mapping[str, Any], bb, card, obs) -> bool:
    """게임 화면이다(mission_combat._in_gameplay와 같은 기준): 믿음·관측 부류가 gameplay이고 forbidden이 아니다."""
    if resolve(snap, 'belief.state_class') != 'gameplay':
        return False
    if (bb is not None and bb.get('forbidden')) or snap.get('forbidden'):
        return False
    state_class = getattr(card, 'state_class', None)
    observed = state_class(obs.state) if callable(state_class) else getattr(obs, 'state', None)
    return observed == 'gameplay'


class DistBias:
    """거리 변화로 route_bias를 낸다. 틱 스레드에서만 부른다. 모듈 docstring 참고."""

    def __init__(self, card, emit: Emit) -> None:
        self._emit = emit
        section = _card_section(card, 'mission')
        section = section.get('dist_bias') if isinstance(section, dict) else None
        section = section if isinstance(section, dict) else {}
        self._p = {k: float(section[k]) if _finite(section.get(k)) and section[k] > 0 else float(d)
                   for k, d in BIAS_DEFAULTS.items()}
        self._card = card
        self._ref_m: Optional[int] = None              # 멀어짐 기준: 마지막 편향(또는 초기화) 뒤 최솟값
        self._keep_ref: Optional[int] = None           # 가까워짐 기준: 마지막 편향(또는 초기화) 때 값(천천히 줄어도 누적된다)
        self._worse_since: Optional[int] = None
        self._last_turn: Optional[int] = None
        self._last_m: Optional[int] = None             # 직전에 본 stable_m(경유 지점 점프 판정)
        self._last_ns: Optional[int] = None            # 그것을 본 틱
        self._objective: Any = None
        self._n = 0
        self._jumps = 0
        self._keeps = 0
        self._turns = 0
        self._yielded = 0

    def update(self, snap: Mapping[str, Any], now_ns: int, bb) -> None:
        dist = self._gate(snap, now_ns, bb)
        if dist is None:
            self._worse_since = None
            return
        obs = snap['obs']
        oid = self._objective_id(snap, bb)
        if oid != self._objective:
            self._objective = oid
            self._ref_m = None
            self._worse_since = None
            self._last_m = None
        m = dist['stable_m']
        last, last_ns = self._last_m, self._last_ns
        self._last_m, self._last_ns = m, now_ns
        if self._ref_m is None or self._keep_ref is None:
            self._ref_m = self._keep_ref = m
            return
        if (last is not None and last <= WAYPOINT_NEAR_M and m >= WAYPOINT_JUMP_M     # 경유 지점을 지나 마커가 옮겨 갔다
                and _finite(last_ns) and (now_ns - last_ns) / 1e6 <= WAYPOINT_GAP_MS):
            self._jumps += 1
            self._ref_m = self._keep_ref = m
            self._worse_since = None
            return
        ref, step, p = self._ref_m, self._p['step_m'], self._p
        if m <= self._keep_ref - step:
            self._issue(bb, obs, now_ns, 0.0, p['keep_until_ms'], 'closer', m, self._keep_ref)
            self._ref_m = self._keep_ref = m
            self._worse_since = None
        elif m >= ref + step:
            if self._worse_since is None:
                self._worse_since = now_ns
            elif ((now_ns - self._worse_since) / 1e6 >= p['worse_hold_ms']
                  and (self._last_turn is None or (now_ns - self._last_turn) / 1e6 >= p['turn_cooldown_ms'])):
                self._issue(bb, obs, now_ns, 180.0, p['turn_until_ms'], 'farther', m, ref)
                self._ref_m = self._keep_ref = m
                self._last_turn = now_ns
                self._worse_since = None
        else:
            self._worse_since = None
            self._ref_m = min(ref, m)

    def _gate(self, snap: Mapping[str, Any], now_ns: int, bb) -> Optional[dict]:
        """볼 만한 상황이면 objective_dist를 돌려주고, 아니면 None."""
        if not isinstance(snap, Mapping) or not _finite(now_ns):
            return None
        obs = snap.get('obs')
        signals = getattr(obs, 'signals', None)
        if obs is None or not isinstance(signals, Mapping) or not _finite(getattr(obs, 't_ns', None)):
            return None
        if not _in_gameplay(snap, bb, self._card, obs):
            return None
        if signals.get('combat') is True or signals.get('route_visible') is not True:
            return None
        dist = snap.get('objective_dist')
        if not isinstance(dist, dict):
            return None
        stable_m, stable_t = dist.get('stable_m'), dist.get('stable_t_ns')
        if not _is_int(stable_m) or not _is_int(stable_t):
            return None
        if (now_ns - stable_t) / 1e6 > self._p['fresh_ms']:
            return None
        return dist

    @staticmethod
    def _objective_id(snap: Mapping[str, Any], bb) -> Any:
        objective = bb.get('objective') if bb is not None else snap.get('objective')
        return objective.get('id') if isinstance(objective, dict) else None

    def _issue(self, bb, obs, now_ns: int, deg: float, until_ms: float, reason: str, m: int, ref: int) -> None:
        """편향을 낸다. 다른 생산자의 유효한 편향이 있으면 덮어쓰지 않는다."""
        cur = bb.get('route_bias')
        if (isinstance(cur, dict) and cur.get('src') != 'dist'
                and _finite(cur.get('until_ns')) and cur['until_ns'] > now_ns):
            self._yielded += 1
            return
        self._n += 1
        if reason == 'closer':
            self._keeps += 1
        else:
            self._turns += 1
        bias = {'deg': deg, 't_ns': obs.t_ns, 'until_ns': now_ns + int(until_ms * 1e6), 'src': 'dist',
                'id': f'dist:{self._n}'}
        bb.set('route_bias', bias)
        self._emit(SRC, 'route_bias_set', {'id': bias['id'], 'src': 'dist', 'deg': deg, 'reason': reason,
                                           'm': m, 'ref_m': ref})

    def stats(self) -> dict:
        return {'issued': self._n, 'keeps': self._keeps, 'turns': self._turns, 'yielded': self._yielded,
                'ref_m': self._ref_m, 'waypoint_jumps': self._jumps}


def register_dist_leaves(registry: Registry) -> None:
    registry.register_condition('marker_near', marker_near)
