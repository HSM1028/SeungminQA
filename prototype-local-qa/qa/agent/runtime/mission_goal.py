"""목표 바로 앞·돌파 중에 몸을 경로 반대로 돌려세우지 않는 문(카드 mission.combat.goal_guard, 12-06 U14). BT 잎이 아니다.

왜 있나: 71차는 83.8초에 목표 10 m 앞 출입구까지 갔는데 85.07초 hit_turn(-178.5도)이 몸을 돌려세워 다시 나왔고, 80.97초에도 hit_turn
(-98.4도 x 0.5)이 경로(26도) 반대로 돌렸다. 65차 107.45초에는 물러나기(고정 180도)가 목표 10 m 앞에서 돌아 나왔다.

turn_allowed(ctx, turn_deg): 지금 몸을 turn_deg(도, 정면 0, 시계 방향 +. hit_direction_deg·retreat_open_deg·route_bearing과 같다)만큼
돌려도 되는가. 기준 방위 ref를 정한다.
  (a) 돌파 중(mission_combat.breaking_through)이면 route_bearing(route_visible True이고 유한), 없으면 0(지금 정면).
  (b) 아니면, 목표 확정 거리(objective_dist.stable_m)가 mission.retreat.breakaway.close_m 이하이고 dist_fresh_ms 안에 확인됐고,
      경로가 보이며 |route_bearing| <= mission.retreat.breakaway.close_deg(기본 60)면 route_bearing. close_m이 없으면 (b)는 꺼진다.
      마지막 죽음(bb.death_seen_ns, mission_monitor)보다 먼저 읽은 거리는 쓰지 않는다.
  (c) 그 밖에는 ref가 없어 허용한다.
ref가 있으면 turn_deg와 ref의 원형 차이(0..180)가 max_deg 이하일 때만 허용한다.

카드 mission.combat.goal_guard {max_deg 기본 60, dist_fresh_ms 기본 20000, note}. 절이 없거나 객체가 아니면 아무것도 막지 않는다.
빠지거나 틀린 수치는 기본값. mission_retreat이 이 모듈을 가져오므로 mission_breakaway(mission_retreat을 가져온다)는 가져오지 않고
같은 키(objective_dist의 stable_m·stable_t_ns, 카드 breakaway의 close_m·close_deg)를 여기서 읽기만 한다.
"""
from __future__ import annotations

from typing import Optional

from agent.runtime.mission_combat import _finite, _pos, _signals, breaking_through

DEFAULT_MAX_DEG = 60.0
DEFAULT_DIST_FRESH_MS = 20_000.0
DEFAULT_CLOSE_DEG = 60.0


def _section(mission, name: str, child: str) -> Optional[dict]:
    """mission[name][child]가 객체면 그것, 아니면 None."""
    outer = mission.get(name) if isinstance(mission, dict) else None
    inner = outer.get(child) if isinstance(outer, dict) else None
    return inner if isinstance(inner, dict) else None


def _route_bearing(ctx) -> Optional[float]:
    signals = _signals(ctx)
    bearing = signals.get('route_bearing')
    return float(bearing) if signals.get('route_visible') is True and _finite(bearing) else None


def _goal_bearing(ctx, mission, fresh_ms: float) -> Optional[float]:
    """목표 바로 앞이고 경로가 앞이면 경로 방위((b)), 아니면 None."""
    breakaway = _section(mission, 'retreat', 'breakaway')
    close_m = breakaway.get('close_m') if breakaway is not None else None
    dist = ctx.snap.get('objective_dist')
    if not (_finite(close_m) and close_m > 0) or not isinstance(dist, dict):
        return None
    m, t_ns = dist.get('stable_m'), dist.get('stable_t_ns')
    if not (_finite(m) and _finite(t_ns)) or m > close_m or (ctx.now_ns - t_ns) / 1e6 > fresh_ms:
        return None
    bb = getattr(ctx, 'bb', None)
    death = bb.get('death_seen_ns') if bb is not None else None
    if _finite(death) and t_ns <= death:                  # 죽기 전에 읽은 거리: 부활한 곳의 거리가 아니다
        return None
    bearing = _route_bearing(ctx)
    if bearing is None or abs(bearing) > _pos(breakaway, 'close_deg', DEFAULT_CLOSE_DEG):
        return None
    return bearing


def turn_allowed(ctx, turn_deg: float) -> bool:
    """몸을 turn_deg만큼 돌려도 된다(모듈 설명). 입력도 블랙보드 쓰기도 없다."""
    card = ctx.services.get('card')
    mission_fn = getattr(card, 'mission', None)
    mission = mission_fn() if callable(mission_fn) else None
    spec = _section(mission, 'combat', 'goal_guard')
    if spec is None:
        return True
    if breaking_through(ctx):
        bearing = _route_bearing(ctx)
        ref = 0.0 if bearing is None else bearing
    else:
        ref = _goal_bearing(ctx, mission, _pos(spec, 'dist_fresh_ms', DEFAULT_DIST_FRESH_MS))
        if ref is None:
            return True
    return abs((turn_deg - ref + 180.0) % 360.0 - 180.0) <= _pos(spec, 'max_deg', DEFAULT_MAX_DEG)
