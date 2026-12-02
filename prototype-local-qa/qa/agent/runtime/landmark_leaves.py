"""표지 기억(M4)을 쓰는 행동 트리 잎: 화면에 보이는 단서로 다가가고, 기억해 둔 표지 쪽으로 걸어간다.

블랙보드 `cues`({kind: {'t_ns','x','z','dist','heading','u','v','area'}})는 표지 감시자가 틱마다 쓴다.
이 모듈은 읽기만 한다. 단서의 나이는 읽는 쪽이 now - t_ns로 본다. heading은 세계 방위(spatial.bearing 규약)다.
서비스(ctx.services): card, landmarks(LandmarkMemory, 없으면 표지를 쓰지 않는 구성), map(GoToLandmark만).
틱 안에서 기다리거나 파일을 읽지 않는다.
"""
from __future__ import annotations

import inspect
import math
from typing import Optional

from agent.bt.registry import HOLD_LEASE_MS, Registry
from agent.contracts import MAX_MOVE, Intent, Status
from agent.runtime.explore import ExploreVisual
from agent.runtime.leaves import _key, look_units
from agent.world.spatial import SECTORS, bearing, sector_of

SUCCESS, FAILURE, RUNNING = Status.SUCCESS, Status.FAILURE, Status.RUNNING

CUE_FRESH_MS = 1000
"""cue_seen의 기본 신선도와 GoToLandmark가 '단서가 보인다'고 치는 나이."""

DEFAULT_WALK_MPS = 2.0
"""카드에 map.walk_mps가 없을 때 단서를 잃은 뒤 걷는 시간을 셈하는 속도(m/s). 느리게 쳐서 더 걷는 쪽이 안전하다."""


# ---------------------------------------------------------------- 읽기 도우미

def _cue(ctx, kind: str) -> Optional[dict]:
    """cues[kind]. 시각(t_ns)이나 방위(heading)가 숫자가 아니면 없는 것으로 본다."""
    table = ctx.snap.get('cues')
    cue = table.get(kind) if isinstance(table, dict) else None
    if not isinstance(cue, dict):
        return None
    for f in ('t_ns', 'heading'):
        v = cue.get(f)
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return None
    return cue


def _walk_mps(ctx) -> float:
    card = ctx.services.get('card')
    getter = getattr(card, 'map_config', None)
    cfg = getter() if callable(getter) else None
    walk = cfg.get('walk_mps') if isinstance(cfg, dict) else None
    ok = isinstance(walk, (int, float)) and not isinstance(walk, bool) and walk > 0
    return float(walk) if ok else DEFAULT_WALK_MPS


def _turn_units(ctx, err: float) -> int:
    return max(-MAX_MOVE, min(MAX_MOVE, look_units(ctx.services.get('card'), err)))


# ---------------------------------------------------------------- 조건

def cue_seen(ctx, kind: str, max_age_ms: float = CUE_FRESH_MS) -> bool:
    """cues[kind]가 있고 그 프레임이 max_age_ms 안이다."""
    cue = _cue(ctx, kind)
    return cue is not None and (ctx.now_ns - cue['t_ns']) / 1e6 <= max_age_ms


def landmark_known(ctx, kind: str) -> bool:
    """쓸 수 있는 표지(확정됐고 쉬는 시간이 아님)가 있다. 표지 기억이 없는 구성이면 거짓."""
    lms = ctx.services.get('landmarks')
    return lms is not None and lms.best(kind, ctx.now_ns) is not None


# ---------------------------------------------------------------- 행동

class ApproachCue:
    """화면에 보이는 단서 쪽으로 돌아서 걸어간다.

    신선한 단서(fresh_ms 안)가 있으면 그 방위(heading)로 tol_deg 안까지 돌고 전진한다. 마지막으로 본 거리와 방위를 기억한다.
    단서를 잃으면(출구는 판이 발밑으로 들어가 화면에서 사라졌을 수 있다) 마지막으로 본 프레임부터
    (마지막 거리 + extra_m) / map.walk_mps 가 될 때까지 마지막 방위로 계속 걷고, 그 뒤에는 키를 떼고 FAILURE다.
    출구는 닿았다면 과제 문구가 바뀌어 위쪽 트리가 이 잎을 끊는다. 단말기(kind "terminal")는 닿아도 과제 문구가
    바뀌지 않고, 안내("Hold E")가 읽히면 트리의 켜기 가지가 이 잎을 끊는다. 신선한 단서를 본 적이 없으면 바로 FAILURE.
    막힘이 새로 서거나 ms가 지나거나 입력이 거부돼도 키를 떼고 FAILURE. 사건은 내지 않는다.
    fresh_ms는 트리의 cue_seen 기준(max_age_ms)과 같아야 한다. 작으면 트리가 접근 가지에 들어온 틱에
    이 잎이 '신선한 단서를 본 적 없음'으로 바로 FAILURE를 내고 쿨다운만 날린다.
    """

    WALK_TURN_DEG = 45.0
    """전진 중에 이보다 크게 돌아야 하면 먼저 키를 뗀다."""

    def __init__(self, kind: str, ms: float = 6000, tol_deg: float = 8, extra_m: float = 0.6,
                 fresh_ms: float = 1000) -> None:
        self.kind = kind
        self.ms = ms
        self.tol_deg = tol_deg
        self.extra_m = extra_m
        self.fresh_ms = fresh_ms
        self._key: Optional[str] = None
        self._pressed = False
        self._t0 = 0
        self._prev_blocked = False
        self._seen_ns: Optional[int] = None          # 마지막으로 신선한 단서를 본 프레임의 시각
        self._dist = 0.0                             # 그 프레임에서의 거리(m)
        self._heading = 0.0                          # 그 프레임에서의 방위(도)

    def start(self, ctx) -> None:
        self._key = _key(ctx, 'forward')
        self._pressed = False
        self._t0 = ctx.now_ns
        self._prev_blocked = bool(ctx.snap.get('blocked'))
        self._seen_ns = None

    def tick(self, ctx) -> Status:
        now = ctx.now_ns
        pose = ctx.snap.get('pose')
        blocked = bool(ctx.snap.get('blocked'))
        rising = blocked and not self._prev_blocked
        self._prev_blocked = blocked
        if pose is None or self._key is None or rising or (now - self._t0) / 1e6 >= self.ms:
            return self._fail(ctx)
        cue = _cue(ctx, self.kind)
        if cue is not None and (now - cue['t_ns']) / 1e6 <= self.fresh_ms:
            self._seen_ns, self._heading = cue['t_ns'], float(cue['heading'])
            dist = cue.get('dist')
            self._dist = float(dist) if isinstance(dist, (int, float)) and not isinstance(dist, bool) else 0.0
        elif self._seen_ns is None:
            return self._fail(ctx)
        else:
            walk_ms = (self._dist + self.extra_m) / _walk_mps(ctx) * 1000.0
            if (now - self._seen_ns) / 1e6 >= walk_ms:
                return self._fail(ctx)
        err = (self._heading - pose.yaw + 180.0) % 360.0 - 180.0
        if abs(err) > self.tol_deg:
            if self._pressed and abs(err) > self.WALK_TURN_DEG:
                self._release(ctx)
                return RUNNING
            if not ctx.actuator.send(Intent('move', dx=_turn_units(ctx, err), dy=0, tag='look')):
                return self._fail(ctx)
            return RUNNING
        if not ctx.actuator.send(Intent('hold', key=self._key, ms=HOLD_LEASE_MS, tag='forward')):
            return self._fail(ctx)
        self._pressed = True
        return RUNNING

    def halt(self, ctx) -> None:
        self._release(ctx)

    def _fail(self, ctx) -> Status:
        self._release(ctx)
        return FAILURE

    def _release(self, ctx) -> None:
        if self._pressed and self._key is not None:
            ctx.actuator.send(Intent('release', key=self._key, tag='forward'))
        self._pressed = False


class GoToLandmark(ExploreVisual):
    """기억해 둔 표지 쪽으로 화면 탐색(ExploreVisual)의 hop으로 간다. 지도 그래프의 경로는 쓰지 않는다.

    칸은 SpatialMap.choose_toward가 고른다. 후보 사이의 순서는 목표 방위 ±110도(TOWARD_DEG) 안의 칸이 먼저고,
    그 안에서는 문이 보인 칸, 그다음 view가 큰 칸이다(목표 쪽이 벽이면 각도만 볼 때 벽 쪽 칸을 하나씩 걸어 보기 때문이다).
    목표 쪽 칸이 없으면 표지 방위와의 각 차가 작은 칸이다. 고르는 절차는 다음과 같다.
    1. avoid에 이번 시도에서 이미 고른 (노드, 칸)과, 방금 온 쪽으로 바로 되돌아가는 칸을 넣어 표지 쪽 칸을 고른다.
    2. 없으면 되돌아가는 칸만 풀고(이번 시도에서 고른 칸은 계속 피한다) 다시 고른다. 막다른 노드(도착한 칸만 OPEN이고
       나머지는 BLOCKED)에서 걸어 나올 길이다. 되돌아가는 칸이 따로 없었으면(avoid가 고른 칸뿐이면) 다시 묻지 않는다.
    3. 그래도 없으면 ExploreVisual의 평소 고르기(SpatialMap.choose)로 내려간다.
    4. 그것도 없으면 ExploreVisual.tick이 FAILURE를 내고 failed로 끝난다(아래).
    avoid를 통째로 비워 다시 묻지 않는다: 걸어 본 칸(OPEN)은 벽 앞에서 멈춰도 막힘으로 적히지 않아(SpatialMap.set_dir은
    모르는 칸만 바꾼다) 비우면 같은 칸이 되풀이해 골라진다. 12-02 확인 실행에서 표지 쪽이 벽인 방을 90초 맴돌았다.
    그래서 한 시도(start부터 끝까지) 안에서 표지 쪽 고르기로는 같은 (노드, 칸)이 두 번 나오지 않는다(_picked는 start에서만 빈다).
    표지는 틱마다 services['landmarks'].best로 다시 읽는다. 끝나는 방식(goto_end의 result):
    arrived  단서(cues[kind])가 1초 안으로 보인다(가는 중이든 도착해 둘러보는 중이든). SUCCESS.
    no_cue   표지에서 arrive_m 안에 들어와 제자리에서 90도씩 돌며 네 방향을 보았는데 단서가 없었다. refute를 부르고
             landmark_refuted를 낸다. FAILURE.
    timeout  ms가 지났다. ExploreVisual.tick이 SUCCESS를 돌려주는 경우(자기 ms가 찼을 때)도 같다. refute를 부르고
             landmark_refuted를 낸다(다다를 수 없는 표지에 갇혀 탐색이 멈추지 않게 쉬게 한다). FAILURE.
    failed   ExploreVisual.tick이 FAILURE를 낸 모든 경우: hop이 연속 실패했거나(MAX_FAILS), 고를 칸이 없거나(평소 고르기도
             None), 걷기·돌기 입력이 거부됐거나, 지도나 전진 키가 없다. 이 경우는 refute를 부르고 landmark_refuted를 낸다
             (timeout과 같은 까닭: 갈 곳이 없는 표지를 쉬게 하고 트리의 다른 가지에 넘긴다). FAILURE.
             표지가 없어졌거나 쉬는 시간에 들어갔거나, 자세가 없거나, 둘러보는 중 입력이 거부된 경우도 failed지만
             refute를 부르지 않는다. FAILURE.
    halted   halt됐다(시작했고 아직 끝나지 않았을 때 한 번).
    refute를 부르는 끝은 landmark_refuted를 goto_end 앞에 낸다. arrived, halted와, ExploreVisual.tick 밖에서 난 failed는
    refute를 부르지 않는다.
    보정으로 지금 노드가 바뀌면 hop을 버리는 기존 동작(pose.fix_ns)은 ExploreVisual의 것이다.

    둘러보기는 ExploreVisual의 scan(지도의 안 본 칸을 view로 훑는다)을 쓰지 않는다. scan은 깊이 view가 살아 있어야 하고,
    이미 훑은 노드에서는 돌지 않아 '네 방향을 다 봤다'를 알 수 없다. 대신 이 클래스가 LOOK_DWELL_MS씩 머물며
    90도씩 돌고 SCAN_STEPS(4)번째 머문 뒤에 한 바퀴가 끝난 것으로 센다.

    ExploreVisual의 내부에 기대는 곳: _choose(훅), _origin(직전 hop을 고를 때의 노드 id. 되돌아가는 칸을 셈한다),
    _hop(도착해 둘러볼 때 _drop_hop으로 버린다), _release, _drop_hop, _look_ns(돌린 시각을 알린다), _t0·ms(자기 시간 종료),
    SCAN_STEPS, start/halt/tick의 반환값(SUCCESS는 timeout, FAILURE는 failed로 읽는다).
    """

    LOOK_DWELL_MS = 800
    """도착해 둘러볼 때 한 방향에 머무는 시간. 돈 뒤 새 프레임에서 단서가 읽히기를 기다린다.
    표지 감시자는 돌린 뒤 150 ms가 지난 프레임만 쓰고 같은 단서가 연속 2장이어야 적는다. 지각이 10 Hz이고 지연이
    있으면 500 ms로는 2장이 안 들어올 수 있어 800 ms로 한다."""

    LOOK_DEG = 90.0

    def __init__(self, kind: str, ms: float = 90000, arrive_m: float = 4.0, **kwargs) -> None:
        super().__init__(ms=ms, **kwargs)
        self.kind = kind
        self.arrive_m = arrive_m
        self._goto_reset()

    def _goto_reset(self) -> None:
        self._began = False                          # goto_start를 냈다
        self._ended = False                          # goto_end를 냈다
        self._g_t0 = 0                               # goto_start를 낸 시각
        self._lm = None                              # 이번 틱에 읽은 표지
        self._dist = 0.0                             # 마지막으로 잰 표지까지의 거리(m)
        self._picked: set[tuple[int, int]] = set()   # 이번 시도에서 고른 (노드 id, 칸)
        self._looking = False                        # 도착해 둘러보는 중
        self._look_i = 0                             # 둘러보기에서 머문 방향 수
        self._look_t = 0                             # 이 방향에 머물기 시작한 시각

    def start(self, ctx) -> None:
        super().start(ctx)
        self._goto_reset()

    def tick(self, ctx) -> Status:
        now, pose = ctx.now_ns, ctx.snap.get('pose')
        lms = ctx.services.get('landmarks')
        lm = lms.best(self.kind, now) if lms is not None else None
        if not self._began:
            if pose is None or lm is None:
                return FAILURE
            self._began, self._g_t0 = True, now
            self._measure(lm, pose)
            ctx.emit('bt', 'goto_start', {'kind': self.kind, 'x': lm.x, 'z': lm.z, 'dist': self._dist,
                                          'heading': bearing(pose.x, pose.z, lm.x, lm.z)})
        elif pose is None:
            return self._finish(ctx, 'failed')
        if lm is not None:
            self._measure(lm, pose)
        if (now - self._g_t0) / 1e6 >= self.ms:
            return self._finish(ctx, 'timeout', refute=lm is not None)
        if cue_seen(ctx, self.kind, CUE_FRESH_MS):
            return self._finish(ctx, 'arrived', SUCCESS)
        if lm is None:
            return self._finish(ctx, 'failed')
        if self._looking or self._dist <= self.arrive_m:
            return self._look_around(ctx, now)
        status = super().tick(ctx)
        if status is SUCCESS:
            return self._finish(ctx, 'timeout', refute=True)
        if status is FAILURE:
            return self._finish(ctx, 'failed', refute=True)
        return RUNNING

    def halt(self, ctx) -> None:
        super().halt(ctx)
        if self._began and not self._ended:
            self._end(ctx, 'halted')

    # ------------------------------------------------------------ 칸 고르기

    def _choose(self, smap, pose, now_ns: int):
        lm, cur = self._lm, smap.current
        if lm is None or cur is None:
            return super()._choose(smap, pose, now_ns)
        avoid = set(self._picked)
        prev = smap.node(self._origin) if self._origin is not None else None
        if prev is not None and prev.id != cur.id:   # 직전 hop의 출발 노드에서 온 방향의 반대 칸: 바로 되돌아가는 칸
            back = (sector_of(bearing(prev.x, prev.z, cur.x, cur.z)) + SECTORS // 2) % SECTORS
            avoid.add((cur.id, back))
        target = smap.choose_toward(pose, lm.x, lm.z, now_ns, avoid=frozenset(avoid))
        if target is None and avoid != self._picked:  # 되돌아가는 칸만 풀어 준다(막다른 노드에서 걸어 나올 길)
            target = smap.choose_toward(pose, lm.x, lm.z, now_ns, avoid=frozenset(self._picked))
        if target is None:
            target = super()._choose(smap, pose, now_ns)
        if target is not None:
            self._picked.add((cur.id, target.dir))
        return target

    # ------------------------------------------------------------ 도착해 둘러보기

    def _look_around(self, ctx, now: int) -> Status:
        if not self._looking:
            self._looking = True
            self._release(ctx)
            self._drop_hop()
            self._look_i, self._look_t = 0, now
            return RUNNING
        if (now - self._look_t) / 1e6 < self.LOOK_DWELL_MS:
            return RUNNING
        self._look_i += 1
        if self._look_i >= self.SCAN_STEPS:
            return self._finish(ctx, 'no_cue', refute=True)
        if not ctx.actuator.send(Intent('move', dx=_turn_units(ctx, self.LOOK_DEG), dy=0, tag='look')):
            return self._finish(ctx, 'failed')
        self._look_ns = now
        self._look_t = now
        return RUNNING

    # ------------------------------------------------------------ 끝내기

    def _measure(self, lm, pose) -> None:
        self._lm = lm
        self._dist = math.hypot(lm.x - pose.x, lm.z - pose.z)

    def _end(self, ctx, result: str) -> None:
        self._ended = True
        ctx.emit('bt', 'goto_end', {'kind': self.kind, 'result': result,
                                    'ms': (ctx.now_ns - self._g_t0) / 1e6, 'dist': self._dist})

    def _refute(self, ctx) -> None:
        """표지를 쉬게 하고 landmark_refuted를 낸다. 표지 기억이 없거나 이 종류의 표지가 없으면 아무것도 하지 않는다."""
        lms = ctx.services.get('landmarks')
        got = lms.refute(self.kind, ctx.now_ns) if lms is not None else None
        if got is not None:
            ctx.emit('bt', 'landmark_refuted', {'kind': self.kind, 'refutes': got.refutes,
                                                'retry_ms': (got.retry_ns - ctx.now_ns) / 1e6})

    def _finish(self, ctx, result: str, status: Status = FAILURE, refute: bool = False) -> Status:
        """키를 떼고(refute면 표지를 쉬게 하고 landmark_refuted를 낸 뒤) goto_end를 내고 status를 돌려준다."""
        self._release(ctx)
        if refute:
            self._refute(ctx)
        self._end(ctx, result)
        return status


# ---------------------------------------------------------------- 등록

_EXPLORE_PARAMS = tuple(n for n in inspect.signature(ExploreVisual.__init__).parameters
                        if n not in ('self', 'ms'))
"""GoToLandmark가 ExploreVisual에서 그대로 넘기는 인자 이름(**kwargs는 레지스트리가 시그니처에서 읽지 못해 따로 적는다)."""


def register_landmark_leaves(registry: Registry) -> None:
    registry.register_condition('cue_seen', cue_seen)
    registry.register_condition('landmark_known', landmark_known)
    registry.register_action('approach_cue', ApproachCue)
    registry.register_action('go_to_landmark', GoToLandmark,
                             params=('kind', 'ms', 'arrive_m', *_EXPLORE_PARAMS),
                             optional=('ms', 'arrive_m', *_EXPLORE_PARAMS))
