"""틱마다 도는 감시자들. 신호를 만들고 사건을 남긴다. 행동은 BT가 한다.

TrackingActuator  보낸 의도를 기록하고 무엇이 눌려 있는지 안다.
StuckMonitor      움직이려는데 화면이 안 변하면(카드에 place_stuck이 있으면 장면 해시가 그대로여도) bb.stuck을 세운다.
BumpMonitor       움직이려는데 화면이 잠깐 안 변하면 bb.blocked를 세운다. 전투 밖 은신(bb.stealth.active) 중에는 StuckMonitor는 화면 변화로
                  보지 않고, BumpMonitor는 낮은 문턱 STEALTH_LOW로 본다.
RecoveryMonitor   끼어드는 상태와 막힘의 시작·끝을 사건으로 남기고 예산 초과를 본다.
ProgressMonitor   진행 사건을 낸다.
MapMonitor        화면이 멈췄는지로 자세 추정을 굴리고, 지도를 갱신하고, 지도 사건을 낸다.
LandmarkMonitor   화면의 색 단서를 표지 기억에 적고, 블랙보드 cues에 넣을 값을 돌려주고, 표지 사건을 낸다.
SlmBridge       SLM 요청과 응답 적용. 응답은 검증을 통과해야 쓰인다(불변식 I5).
"""
from __future__ import annotations

import threading
from collections import deque
from dataclasses import replace
from typing import Any, Mapping, Optional

import numpy as np

from agent.contracts import SELF_MOTION, Actuator, Belief, Blackboard, Emit, Intent, Observation, Pose
from agent.slm import requests as slm_requests
from agent.world.landmarks import project_to_plane
from agent.world.odometry import STILL_MOTION

MOVE_CONTROLS = ('forward', 'back', 'left', 'right')

_POSE_KEEP_NS = 3_000_000_000      # 돌아온 곳 확인용 자세 이력을 이만큼만 쥔다
_LAG_KEEP = 200                    # 서술자 지연 표본은 최근 이만큼만 남긴다
_DEFAULT_HEIGHT_M = {'exit': 0.0, 'terminal': 1.0}   # 카드에 height_m이 없을 때 시선이 만나는 수평면의 높이(eval.landmark_eval과 같다)
_DEFAULT_UNITS_PER_DEGREE = 200 / 45                 # 카드에 look.units_per_degree가 없을 때(leaves.look_units의 기본값과 같다)
STEALTH_LOW = 0.002
"""전투 밖 은신 중 BumpMonitor의 화면 변화 문턱(카드 low가 더 낮으면 그것). 웅크린 걸음은 대개 0.003 위이고 벽·턱에 붙으면
0.0008~0.0015다(36·37·38차 웅크린 구간 2 Hz 관측: 0.002 아래 연속 두 표본 9곳이 모두 place 해시가 그대로인 실제 붙음, 38차
20261205-163408 80 m 방벽 129.8·251.8초, 수레 135.9·257.9초). 0.003이면 38차에서 13곳이 더 걸린다(실제 붙음인지 가리지 않았다)."""


def _wrap(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


def _lerp_pose(hist, t: int):
    """자세 이력 [(t_ns, x, z, yaw), ...](시각 오름차순)의 시각 t에서의 (x, z, yaw).
    위치는 직선, yaw는 짧은 쪽으로 도는 직선 보간. eval.loop_eval._lerp_pose와 같은 식이다. t는 이력 범위 안이다."""
    k = len(hist)
    while k > 0 and hist[k - 1][0] > t:
        k -= 1
    a = hist[k - 1]
    if k >= len(hist):
        return a[1], a[2], a[3]
    b = hist[k]
    f = (t - a[0]) / (b[0] - a[0])
    return (a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f,
            a[3] + _wrap(b[3] - a[3]) * f)


class TrackingActuator:
    """Actuator를 감싸 의도를 타임라인에 남기고 눌린 키를 추적한다.

    on_intent(now_ns, data)가 있으면 안쪽이 받아들인 의도마다 부른다(기한만 늘린 hold도).
    훅이 던진 예외는 삼키고 hook_errors로 센다. 훅은 나중에 바꿔 끼울 수 있다.
    look_dx_total은 안쪽이 받아들인 move 의도의 dx 누적합이다(마우스 단위, 거절된 move는 세지 않는다).
    """

    def __init__(self, inner: Actuator, emit: Emit, clock, on_intent=None) -> None:
        self._lock = threading.RLock()
        self._inner = inner
        self._emit = emit
        self._clock = clock
        self.on_intent = on_intent
        self.hook_errors = 0
        self._held: dict[str, int] = {}          # key -> 기한(ns)
        self._last_sent: dict[str, int] = {}     # key -> 마지막으로 누른 시각(ns)
        self.last_look_ns = -10**18
        self._look_dx_total = 0
        self._look_dy_total = 0
        self.sent = 0
        self.refused = 0

    @property
    def look_dx_total(self) -> int:
        with self._lock:
            return self._look_dx_total

    @property
    def look_dy_total(self) -> int:
        with self._lock:
            return self._look_dy_total

    def send(self, intent: Intent) -> bool:
        with self._lock:
            now = self._clock()
            ok = self._inner.send(intent)
            if not ok:
                self.refused += 1
                return False
            self.sent += 1
            fresh = True
            if intent.kind in ('tap', 'hold') and intent.key:
                fresh = intent.kind == 'tap' or self._held.get(intent.key, 0) <= now
                self._held[intent.key] = now + int(intent.ms * 1e6)
                self._last_sent[intent.key] = now
            elif intent.kind == 'release' and intent.key:
                fresh = intent.key in self._held
                self._held.pop(intent.key, None)
            elif intent.kind == 'release_all':
                fresh = bool(self._held)
                self._held.clear()
            elif intent.kind == 'move':
                self.last_look_ns = now
                self._look_dx_total += intent.dx
                self._look_dy_total += intent.dy
            data = {'kind': intent.kind, 'key': intent.key, 'ms': intent.ms, 'dx': intent.dx,
                    'dy': intent.dy, 'x': intent.x, 'y': intent.y, 'tag': intent.tag}
            if fresh:                                # 기한만 늘리는 hold는 다시 적지 않는다
                self._emit('bt', 'intent', data)
            self._call_hook(now, data)
            return True

    def release_all(self) -> None:
        with self._lock:
            had = bool(self._held)
            self._held.clear()
            self._inner.release_all()
            if had:                                   # 타임라인에도 남긴다. 재생한 자세 추정이 실행 중과 같아야 한다
                self._emit('bt', 'intent', {'kind': 'release_all', 'key': None, 'ms': 0, 'dx': 0, 'dy': 0,
                                            'x': None, 'y': None, 'tag': None})
            self._call_hook(self._clock(), {'kind': 'release_all'})

    def _call_hook(self, now_ns: int, data: dict) -> None:
        if self.on_intent is None:
            return
        try:
            self.on_intent(now_ns, data)
        except Exception:                        # 훅 때문에 BT가 멈추면 안 된다
            self.hook_errors += 1

    def stopped(self) -> bool:
        return self._inner.stopped()

    def held(self, now_ns: int) -> set[str]:
        with self._lock:
            return {k for k, until in self._held.items() if until > now_ns}

    def holding_any(self, keys, now_ns: int) -> bool:
        held = self.held(now_ns)
        return any(k in held for k in keys)

    def active_recently(self, keys, now_ns: int, grace_ms: float = 600) -> bool:
        """keys 중 하나를 누르고 있거나 방금까지 눌렀는가. 단계 사이의 짧은 틈을 메운다."""
        with self._lock:
            if any(self._held.get(k, 0) > now_ns for k in keys):
                return True
            grace = int(grace_ms * 1e6)
            return any(now_ns - self._last_sent.get(k, -10**18) <= grace for k in keys)


def _move_keys(card) -> list[str]:
    out = []
    for name in MOVE_CONTROLS:
        control = card.control(name)
        if control and control.get('key'):
            out.append(control['key'])
    return out


def _motion_signal(obs: Optional[Observation]) -> tuple[Optional[str], Optional[float]]:
    """막힘·부딪힘·진행 판정이 쓰는 화면 변화 신호의 (이름, 값). self_motion(가림 영역을 뺀 값)이 숫자로 있으면 그것을,
    없으면 motion을 쓴다. 둘 다 없으면 (None, None)."""
    if obs is None:
        return None, None
    for name in (SELF_MOTION, 'motion'):
        value = obs.signals.get(name)
        if isinstance(value, (int, float)):
            return name, float(value)
    return None, None


def _motion(obs: Optional[Observation]) -> Optional[float]:
    return _motion_signal(obs)[1]


def _self_limits(card) -> Optional[tuple[float, float]]:
    """카드 perception.motion_roi의 (low, ok). self_motion을 쓸 때의 문턱이다. motion_roi가 없으면 None."""
    roi = getattr(card, 'motion_roi', None)
    spec = roi() if callable(roi) else None
    return (float(spec['low']), float(spec['ok'])) if spec else None


def _stealth(snap: Mapping[str, Any]) -> bool:
    """은신 중이고 전투 밖인가(bb.stealth.active가 참이고, 신호 combat이 True가 아니고 bb.combat_since_ns가 유한한 수가 아니다.
    mission_stealth의 전투 밖과 같은 뜻). 웅크려 걸으면 화면 변화가 느려 37차 20261205-160311 부두에서 앞으로 걷는 관측의 81%가
    self_motion low 아래였다. 그동안 화면 변화로는 막힘을 보지 않고 부딪힘은 STEALTH_LOW로 본다. 은신은 목표가 바뀔 때만 풀리고 전투 중에는
    달리기를 막지 않으므로(물러나기·빠져나가기는 서서 달린다) 전투 중에는 예전처럼 본다."""
    stealth = snap.get('stealth')
    if not (isinstance(stealth, Mapping) and stealth.get('active') is True):
        return False
    obs = snap.get('obs')
    if obs is not None and obs.signals.get('combat') is True:
        return False
    since = snap.get('combat_since_ns')
    return not (isinstance(since, (int, float)) and not isinstance(since, bool) and np.isfinite(since))


def _place_limits(card) -> Optional[tuple[int, float]]:
    """카드 perception.place_stuck의 (max_bits, after_ms). 없으면 None(place 해시로는 막힘을 보지 않는다)."""
    getter = getattr(card, 'place_stuck', None)
    spec = getter() if callable(getter) else None
    return (int(spec['max_bits']), float(spec['after_ms'])) if spec else None


def _place_bits(a: Any, b: Any) -> Optional[int]:
    """두 place 해시(16진 문자열)의 해밍 거리. 둘 중 하나라도 16진 문자열이 아니면 None."""
    try:
        return bin(int(a, 16) ^ int(b, 16)).count('1')
    except (TypeError, ValueError):
        return None


class StuckMonitor:
    """이동 키를 누르고 있는데 화면 변화가 없으면 막힘으로 본다.

    탐침 중에는 보지 않는다(벽에 미는 것이 탐침의 목적이다).
    시점을 돌리면 제자리에서도 화면이 변하므로, 최근에 시점을 돌렸으면 '움직였다'로 치지 않는다.
    카드에 perception.place_stuck(max_bits, after_ms)이 있으면 뒷받침 하나를 더한다: 이동 키를 누르고 있는 동안 신호 place
    (장면 해시)가 창 시작 해시에서 max_bits 이하로 after_ms 이어지면 화면 변화와 상관없이 막힘이다(벽 앞에서 그림자·빛이 움직여
    화면 변화가 문턱을 넘는 경우. 12-05 실행 072549에서 564초 동안 막힘이 안 났다). 이렇게 선 막힘은 화면 변화로 풀지 않고
    place가 창 시작 해시에서 max_bits보다 멀어지면 푼다. 시점을 돌리면 해시가 바뀌어 창이 새로 시작한다.
    전투 밖 은신(bb.stealth.active, _stealth) 중에는 화면 변화로 막힘을 세우지 않고(화면 변화로 선 막힘도 내린다) place 뒷받침만 본다.
    웅크린 걸음은 느려 화면 변화가 문턱 아래로 떨어진다(37차 은신 목숨에서 막힘 회복 13번이 다 이 경로였다).
    """

    def __init__(self, card, stuck_after_ms: float = 3000, motion_low: float = 0.01,
                 motion_ok: float = 0.03, look_grace_ms: float = 400) -> None:
        self._keys = _move_keys(card)
        self.stuck_after_ms = stuck_after_ms
        self.motion_low = motion_low
        self.motion_ok = motion_ok
        self._self = _self_limits(card)           # self_motion을 쓸 때만 카드의 문턱(low, ok)
        self.look_grace_ms = look_grace_ms
        self._low_since: Optional[int] = None
        self._suppress_until = 0
        self.stuck = False
        self._place = _place_limits(card)         # (max_bits, after_ms) 또는 None
        self._place0: Optional[tuple[int, str]] = None   # place 창의 (시작 시각, 시작 해시)
        self.by_place = False                     # 지금 막힘이 place 뒷받침으로 섰다
        self.place_count = 0                      # place 뒷받침으로 막힘을 세운 횟수

    def give_up(self, now_ns: int, quiet_ms: float = 10_000) -> None:
        """사다리로도 못 빠져나왔다. 잠시 막힘 판정을 쉬고 기본 진행으로 돌아간다."""
        self.stuck = False
        self._low_since = None
        self._place0 = None
        self.by_place = False
        self._suppress_until = now_ns + int(quiet_ms * 1e6)

    def _place_update(self, snap: Mapping[str, Any], tracker: TrackingActuator, now_ns: int) -> None:
        """place 뒷받침. 막힘을 세우거나(by_place) place로 선 막힘을 푼다. 카드에 place_stuck이 없으면 아무것도 안 한다."""
        if self._place is None:
            return
        max_bits, after_ms = self._place
        obs = snap.get('obs')
        place = obs.signals.get('place') if obs is not None else None
        moving = tracker.active_recently(self._keys, now_ns)
        bits = _place_bits(place, self._place0[1]) if self._place0 is not None else None
        if self.stuck and self.by_place:
            if bits is not None and bits > max_bits:
                self.stuck = self.by_place = False
                self._place0 = None
                self._low_since = None
            return
        if not moving or _place_bits(place, place) is None:
            self._place0 = None
        elif bits is None or bits > max_bits:
            self._place0 = (now_ns, place)
        elif not self.stuck and (now_ns - self._place0[0]) / 1e6 >= after_ms:
            self.stuck = self.by_place = True
            self.place_count += 1

    def update(self, snap: Mapping[str, Any], tracker: TrackingActuator, now_ns: int) -> bool:
        belief: Belief = snap.get('belief')
        name, motion = _motion_signal(snap.get('obs'))
        low, ok = self._self if name == SELF_MOTION and self._self else (self.motion_low, self.motion_ok)
        if belief is None or belief.state_class != 'gameplay' or motion is None \
                or snap.get('mode') == 'probe' or now_ns < self._suppress_until:
            self._low_since = None
            if not self.by_place:                 # place로 선 막힘은 창 시작 해시를 쥐고 있어야 place로 풀 수 있다
                self._place0 = None
            if belief is not None and belief.state_class != 'gameplay':
                self.stuck = False
                self.by_place = False
                self._place0 = None
            return self.stuck
        self._place_update(snap, tracker, now_ns)
        if self.by_place:
            return self.stuck                     # place로 선 막힘은 place로만 푼다
        if _stealth(snap):
            self._low_since = None                # 은신 중에는 화면 변화로 막힘을 보지 않는다(place 뒷받침은 위에서 돈다)
            self.stuck = False
            return self.stuck
        if (now_ns - tracker.last_look_ns) / 1e6 < self.look_grace_ms:
            return self.stuck                     # 방금 시점을 돌렸다. 이 표본으로는 판단하지 않는다
        moving = tracker.active_recently(self._keys, now_ns)
        if self.stuck:
            if moving and motion > ok:
                self.stuck = False
                self._low_since = None
            return self.stuck
        if not moving or motion >= low:
            self._low_since = None
        elif self._low_since is None:
            self._low_since = now_ns
        elif (now_ns - self._low_since) / 1e6 >= self.stuck_after_ms:
            self.stuck = True
        return self.stuck


class BumpMonitor:
    """앞이 막혔다는 빠른 신호. 이동 키를 누르는데 화면이 after_ms 동안 안 변하면 참.

    StuckMonitor(3초)보다 먼저 서서 탐색이 방향을 바꾸게 한다. 시점을 돌리면 처음부터 다시 센다.
    돌려도 계속 막혀 있으면 StuckMonitor가 막힘으로 보고 사다리를 꺼낸다(그쪽은 시점 회전으로 풀리지 않는다).
    전투 밖 은신(bb.stealth.active, _stealth) 중에는 문턱이 STEALTH_LOW다. 웅크린 걸음이 느려 카드 low(0.008)로는 36·37차 은신 목숨의
    경로 우회 걸음 대부분이 거짓 막힘에서 났고, 아예 끄면 38차 은신 목숨이 방벽·수레에 붙을 때마다 미니맵 막힘(약 3초)까지 섰다.
    """

    def __init__(self, card, after_ms: float = 700, motion_low: float = 0.01, look_grace_ms: float = 400) -> None:
        self._keys = _move_keys(card)
        self.after_ms = after_ms
        self.motion_low = motion_low
        self._self = _self_limits(card)           # self_motion을 쓸 때만 카드의 low
        self.look_grace_ms = look_grace_ms
        self._low_since: Optional[int] = None
        self.blocked = False
        self.count = 0

    def update(self, snap: Mapping[str, Any], tracker: TrackingActuator, now_ns: int) -> bool:
        belief: Belief = snap.get('belief')
        name, motion = _motion_signal(snap.get('obs'))
        low = self._self[0] if name == SELF_MOTION and self._self else self.motion_low
        if _stealth(snap):
            low = min(low, STEALTH_LOW)
        judged = belief is not None and belief.state_class == 'gameplay' and motion is not None             and snap.get('mode') != 'probe'             and (now_ns - tracker.last_look_ns) / 1e6 >= self.look_grace_ms             and tracker.active_recently(self._keys, now_ns) and motion < low
        if not judged:
            self._low_since = None
            self.blocked = False
        elif self._low_since is None:
            self._low_since = now_ns
        elif not self.blocked and (now_ns - self._low_since) / 1e6 >= self.after_ms:
            self.blocked = True
            self.count += 1
        return self.blocked


class RecoveryMonitor:
    """게임플레이를 벗어난 구간과 막힘 구간을 recovery_start/recovery_end로 남긴다.

    예산(게임 카드 rules.budgets_ms)을 넘기면 ok=false로 한 번 닫는다.
    """

    def __init__(self, card, emit: Emit) -> None:
        self._card = card
        self._emit = emit
        self._state: Optional[dict] = None        # {'cls', 't0', 'failed'}
        self._stuck: Optional[dict] = None
        self.failed: list[str] = []

    def update(self, belief: Belief, stuck: bool, now_ns: int, by_place: bool = False) -> Optional[str]:
        """예산을 넘긴 부류가 있으면 그 이름을 돌려준다(이번 틱에 처음 넘긴 것만).
        by_place: 막힘이 StuckMonitor의 place 뒷받침으로 섰다. 막힘 구간의 recovery_start에 by_place로 함께 적는다."""
        over = None
        if belief.version > 0:                    # 첫 관측 전의 unknown은 세지 않는다
            cls = belief.state_class
            if self._state is not None and cls != self._state['cls']:
                # 부류가 바뀌면(메뉴 → 로딩 등) 그 구간은 끝난 것이다. 부류마다 예산을 따로 잰다
                if not self._state['failed']:
                    self._end(self._state, True, now_ns)
                self._state = None
            if cls != 'gameplay' and self._state is None:
                self._state = {'cls': cls, 't0': now_ns, 'failed': False}
                self._emit('runtime', 'recovery_start', {'class': cls, 'cause': belief.state})
            if self._state is not None and self._over(self._state, now_ns):
                over = self._state['cls']
        if stuck and self._stuck is None:
            self._stuck = {'cls': 'stuck', 't0': now_ns, 'failed': False}
            self._emit('runtime', 'recovery_start', {'class': 'stuck', 'cause': 'no_motion', 'by_place': bool(by_place)})
        elif not stuck and self._stuck is not None:
            if not self._stuck['failed']:
                self._end(self._stuck, True, now_ns)
            self._stuck = None
        if self._stuck is not None and self._over(self._stuck, now_ns):
            over = 'stuck'
        return over

    def _over(self, episode: dict, now_ns: int) -> bool:
        budget = self._card.budget_ms(episode['cls'])
        if episode['failed'] or budget <= 0 or (now_ns - episode['t0']) / 1e6 <= budget:
            return False
        episode['failed'] = True
        self.failed.append(episode['cls'])
        self._end(episode, False, now_ns)
        return True

    def _end(self, episode: dict, ok: bool, now_ns: int) -> None:
        self._emit('runtime', 'recovery_end',
                   {'class': episode['cls'], 'ok': ok, 'ms': (now_ns - episode['t0']) / 1e6})

    def close(self, now_ns: int) -> None:
        """세션이 끝날 때 열려 있는 구간은 닫지 않는다(지표가 실패로 센다)."""


class ProgressMonitor:
    """진행 사건을 낸다. 게임별 신호(route_remaining)가 있으면 그것을, 없으면 이동을 진행으로 본다."""

    def __init__(self, card, emit: Emit, every_ms: float = 1000, motion_ok: float = 0.03) -> None:
        self._keys = _move_keys(card)
        self._emit = emit
        self.every_ms = every_ms
        self.motion_ok = motion_ok
        self._self = _self_limits(card)           # self_motion을 쓸 때만 카드의 ok
        self._last_ns = -10**18
        self._route: Optional[float] = None
        self.route_step = 0.005                   # 남은 경로 비율이 이만큼 줄면 진행
        self.last_progress_ns = -10**18

    def update(self, snap: Mapping[str, Any], tracker: TrackingActuator, now_ns: int) -> None:
        belief: Belief = snap.get('belief')
        obs: Optional[Observation] = snap.get('obs')
        if belief is None or obs is None or belief.state_class != 'gameplay' or snap.get('mode') == 'probe':
            return
        route = obs.signals.get('route_remaining')
        if isinstance(route, (int, float)):
            # 마지막으로 진행을 알린 때의 값과 비교한다. 틱마다 비교하면 느린 진행을 영영 놓친다
            if self._route is None or route > self._route:
                self._route = float(route)
            elif route < self._route - self.route_step:
                self._route = float(route)
                self._fire('route_remaining', float(route), now_ns)
            return
        if (now_ns - self._last_ns) / 1e6 < self.every_ms:
            return
        signal, motion = _motion_signal(obs)
        ok = self._self[1] if signal == SELF_MOTION and self._self else self.motion_ok
        turned = (now_ns - tracker.last_look_ns) / 1e6 < 400
        if motion is not None and motion > ok and not turned \
                and tracker.active_recently(self._keys, now_ns):
            self._fire(signal, motion, now_ns)

    def _fire(self, signal: str, value: float, now_ns: int) -> None:
        self._last_ns = now_ns
        self.last_progress_ns = now_ns
        self._emit('runtime', 'progress', {'signal': signal, 'value': value})


class MapMonitor:
    """틱마다 관측을 '화면이 멈췄는가'로 바꿔 자세 추정에 넣고, 지도를 갱신하고, 지도 사건을 낸다.

    게임플레이일 때만 지도를 건드린다. 자세 사건(pose_est)은 아닐 때도 every_ms마다 낸다.
    예외를 삼키지 않는다(부르는 쪽이 감싸서 센다). 틱 스레드에서만 부른다.

    closer(world.loopclose.LoopCloser)가 있으면 돌아온 곳 확인을 이어 쓴다. 지각 스레드가 블랙보드 place_vec에
    {'t_ns', 'frame_id', 'vec'}로 쓴 장면 서술자를 틱마다 받아, 그 시각의 보정 전 오도메트리 자세(이력에서 보간)와
    함께 closer.observe에 넣는다. 보정이 나오면 loop_closed 사건을 내고, 돌려주는 자세와 지도에는 보정된 위치를 쓴다.
    closer는 틱 스레드에서만 만진다. closer가 없으면 이전과 똑같이 돈다.
    """

    def __init__(self, odometry, space, emit: Emit, motion_low: float = STILL_MOTION,
                 every_ms: float = 500, closer=None) -> None:
        self._odo = odometry
        self._space = space
        self._emit = emit
        self.motion_low = motion_low
        self.every_ms = every_ms
        self._frame_id: Optional[int] = None      # 마지막으로 넣은 프레임
        self._last_pose_ns: Optional[int] = None
        self._frames = 0
        self._still = 0
        self._pose_events = 0
        self._node_events = 0
        self._closer = closer
        self._hist: deque = deque()               # 보정 전 자세 이력 (t_ns, x, z, yaw). closer가 있을 때만 쌓는다
        self._place_id: Optional[int] = None      # 마지막으로 받은 서술자의 frame_id
        self._pending: Optional[dict] = None      # 처리를 기다리는 서술자(하나)
        self._fix_ns = 0                          # 마지막 보정 시각
        self._observed = 0
        self._closures = 0
        self._stale = 0
        self._inactive = 0
        self._lags: deque = deque(maxlen=_LAG_KEEP)

    def _consume_place(self, snap: Mapping[str, Any], active: bool, now_ns: int) -> bool:
        """대기 칸의 서술자를 처리한다. 이번 틱에 보정이 있었으면 True."""
        place = snap.get('place_vec')
        if place is not None and place['frame_id'] != self._place_id:
            self._place_id = place['frame_id']
            if self._pending is not None:
                self._stale += 1
            self._pending = place
        pend = self._pending
        if pend is None:
            return False
        t = pend['t_ns']
        if not active:
            self._pending = None
            self._inactive += 1
            return False
        if t < self._hist[0][0]:
            self._pending = None
            self._stale += 1
            return False
        if t > self._hist[-1][0]:
            return False                          # 아직 그 시각의 자세가 없다. 다음 틱까지 둔다
        self._pending = None
        x, z, yaw = _lerp_pose(self._hist, t)
        closure = self._closer.observe(t, x, z, yaw, pend['vec'])
        self._observed += 1
        self._lags.append((now_ns - t) / 1e6)
        if closure is None:
            return False
        self._closures += 1
        self._fix_ns = closure.t_ns
        self._emit('world', 'loop_closed', {
            'frame_ns': closure.t_ns, 'key_ns': closure.keyframe_t_ns, 'keyframe': closure.keyframe,
            'dist': round(closure.dist, 4), 'dx': round(closure.dx, 3), 'dz': round(closure.dz, 3),
            'radius_m': round(closure.radius_m, 2)})
        return True

    def update(self, snap: Mapping[str, Any], blocked: bool, now_ns: int) -> Pose:
        belief: Optional[Belief] = snap.get('belief')
        active = belief is not None and belief.state_class == 'gameplay'
        self._odo.set_active(active, now_ns)
        obs: Optional[Observation] = snap.get('obs')
        if obs is not None and obs.frame_id != self._frame_id:
            self._frame_id = obs.frame_id
            motion = obs.signals.get('motion')
            still = isinstance(motion, (int, float)) and not isinstance(motion, bool) \
                and motion < self.motion_low
            self._odo.on_frame(obs.t_ns, still)
            self._frames += 1
            self._still += 1 if still else 0
        pose = self._odo.pose()
        closer = self._closer
        corrected = False
        pose_c = pose
        ox = oz = 0.0
        if closer is not None:
            if not self._hist or pose.t_ns > self._hist[-1][0]:
                self._hist.append((pose.t_ns, pose.x, pose.z, pose.yaw))
                while self._hist[0][0] < pose.t_ns - _POSE_KEEP_NS:
                    self._hist.popleft()
            corrected = self._consume_place(snap, active, now_ns)
            ox, oz = closer.offset
            x, z = closer.correct(pose.x, pose.z)
            pose_c = replace(pose, x=x, z=z, fix_ns=self._fix_ns)
        if active:
            if corrected:
                for cause, node in self._space.relocate(pose_c, now_ns):
                    self._node_events += 1
                    self._emit('world', 'map_node', {
                        'id': node.id, 'prev': None,
                        'x': round(node.x, 2), 'z': round(node.z, 2), 'visits': node.visits,
                        'dirs': node.dirs_text(), 'cause': cause})
            cur = self._space.current
            prev = cur.id if cur is not None else None
            for cause, node in self._space.update(pose_c, bool(blocked), now_ns):
                self._node_events += 1
                self._emit('world', 'map_node', {
                    'id': node.id, 'prev': None if cause == 'dir' else prev,
                    'x': round(node.x, 2), 'z': round(node.z, 2), 'visits': node.visits,
                    'dirs': node.dirs_text(), 'cause': cause})
        if self._last_pose_ns is None or (now_ns - self._last_pose_ns) / 1e6 >= self.every_ms:
            self._last_pose_ns = now_ns
            cur = self._space.current
            self._pose_events += 1
            self._emit('world', 'pose_est', {
                'x': round(pose_c.x, 2), 'z': round(pose_c.z, 2), 'yaw': round(pose_c.yaw, 1),
                'node': cur.id if cur is not None else None,
                'lag_ms': round((now_ns - pose_c.t_ns) / 1e6, 1),
                'ox': round(ox, 3), 'oz': round(oz, 3)})
        return pose_c

    def stats(self) -> dict:
        loop = None
        if self._closer is not None:
            p50, p95 = np.percentile(self._lags, [50, 95]) if self._lags else (0.0, 0.0)
            ox, oz = self._closer.offset
            loop = {'observed': self._observed, 'closures': self._closures,
                    'stale': self._stale, 'inactive': self._inactive,
                    'keyframes': self._closer.keyframes, 'ox': ox, 'oz': oz,
                    'lag_ms_p50': float(p50), 'lag_ms_p95': float(p95)}
        return {'frames': self._frames, 'still': self._still,
                'pose_events': self._pose_events, 'node_events': self._node_events, 'loop': loop}


class LandmarkMonitor:
    """관측의 색 단서를 표지 기억에 적고 블랙보드 cues에 넣을 값을 돌려준다. 틱 스레드에서만 부른다. 예외를 삼키지 않는다.

    eval.landmark_eval.run_memory와 같은 규칙으로 센다(그쪽이 녹화를 재생해 채점한 규칙이다).
    - 마지막 시점 이동 뒤 settle_ms가 안 지난 프레임은 쓰지 않는다. 연속 횟수는 올리지도 지우지도 않는다.
    - 쓰는 프레임에서 종류의 단서가 없으면 연속 횟수는 0, 있으면 +1이고 streak 이상이면 project_to_plane으로
      표지 위치를 구해 memory.observe에 넣는다(못 구하면 건너뛰고 unprojectable로 센다).
    자세는 부르는 쪽이 준 pose(보정된 자세)고, pitch는 블랙보드 pitch_units(마우스 단위)를 1도당 단위로 나눈 값이다.
    cues는 종류마다 마지막으로 확정된 관측을 그대로 쥔다. 오래된 것도 지우지 않는다(읽는 쪽이 t_ns로 나이를 본다).

    재생과 다른 점: 재생(eval.landmark_eval의 settled)은 프레임보다 나중에 나간 시점 이동을 보지 않지만, 감시자는
    인자로 받은 last_look_ns(가장 최근 이동)로 판정하므로 캡처 뒤에 시점 이동이 있었던 프레임도 버린다
    (그 프레임에 지금 자세의 yaw를 쓰면 틀리기 때문이다). 그래서 자주 도는 동안에는 실행의 관측이 재생보다 적다.
    건너뛴 수는 stats()['unsettled']로 본다.

    landmark_seen 사건: new는 늘 낸다. moved와 seen은 종류마다 emit_every_ms에 한 번까지만 낸다.
    새 에피소드의 첫 관측(observe가 돌려준 Landmark.episodes가 지난번보다 늘었을 때)은 늘 낸다.
    제한 창 안에서 moved가 한 번이라도 있었으면 다음에 내는 사건의 cause는 moved다(위치가 바뀐 사실이 seen에 묻히지 않게).
    사건의 x·z는 내는 시점의 표지 위치다.
    """

    def __init__(self, card, memory, emit: Emit, settle_ms: float = 150.0, streak: int = 2,
                 emit_every_ms: float = 1000.0) -> None:
        self._memory = memory
        self._emit = emit
        self._settle_ns = int(settle_ms * 1e6)
        self._streak_need = streak
        self._every_ns = int(emit_every_ms * 1e6)
        self._heights: dict[str, float] = {}
        for kind, spec in card.landmarks().items():
            h = (spec or {}).get('height_m')
            ok = isinstance(h, (int, float)) and not isinstance(h, bool)
            self._heights[kind] = float(h) if ok else _DEFAULT_HEIGHT_M.get(kind, 0.0)
        self._camera = card.camera()
        look = card.control('look') or {}
        upd = look.get('units_per_degree')
        ok = isinstance(upd, (int, float)) and not isinstance(upd, bool) and upd > 0
        self._upd = float(upd) if ok else _DEFAULT_UNITS_PER_DEGREE
        self._frame_id: Optional[int] = None      # 마지막으로 본 프레임
        self._runs = {k: 0 for k in self._heights}
        self._cues: dict[str, dict] = {}
        self._last_emit_ns: dict[str, int] = {}
        self._episodes: dict[str, int] = {}       # 마지막 관측 때의 Landmark.episodes
        self._moved_held: dict[str, bool] = {}    # 마지막으로 낸 사건 뒤에 moved가 있었다
        self._frames = 0
        self._unsettled = 0
        self._observed = {k: 0 for k in self._heights}
        self._unprojectable = 0
        self._events = 0

    def _cues_copy(self) -> dict:
        return {k: dict(v) for k, v in self._cues.items()}

    def update(self, snap: Mapping[str, Any], pose: Pose, last_look_ns: int, now_ns: int) -> dict:
        """블랙보드 cues에 넣을 {kind: {'t_ns','x','z','dist','heading','u','v','area'}}. 늘 새 dict다."""
        if not self._heights:
            return {}
        obs: Optional[Observation] = snap.get('obs')
        belief: Optional[Belief] = snap.get('belief')
        if obs is None or obs.frame_id == self._frame_id:
            return self._cues_copy()
        self._frame_id = obs.frame_id
        if belief is None or belief.state_class != 'gameplay':
            self._runs = {k: 0 for k in self._heights}
            return self._cues_copy()
        if not obs.t_ns > last_look_ns + self._settle_ns:
            self._unsettled += 1                  # 방금 시점을 돌렸다. 연속 횟수는 그대로 둔다
            return self._cues_copy()
        self._frames += 1
        found = obs.signals.get('landmarks') or {}
        pitch = (snap.get('pitch_units') or 0) / self._upd
        cam = self._camera
        for kind, height in self._heights.items():
            blob = found.get(kind)
            if blob is None:
                self._runs[kind] = 0
                continue
            self._runs[kind] += 1
            if self._runs[kind] < self._streak_need:
                continue
            u, v = blob['u'], blob['v']
            got = project_to_plane(pose.x, pose.z, pose.yaw, u, v, pitch, cam['hfov_deg'], cam['vfov_deg'],
                                   cam['eye_m'], height)
            if got is None:
                self._unprojectable += 1
                continue
            lx, lz, dist, heading = got
            lm, cause = self._memory.observe(kind, obs.t_ns, lx, lz, dist)
            self._observed[kind] += 1
            self._cues[kind] = {'t_ns': obs.t_ns, 'x': lx, 'z': lz, 'dist': dist, 'heading': heading,
                                'u': u, 'v': v, 'area': blob.get('area')}
            new_episode = lm.episodes > self._episodes.get(kind, 0)
            self._episodes[kind] = lm.episodes
            if cause == 'moved':
                self._moved_held[kind] = True
            due = now_ns - self._last_emit_ns.get(kind, -10**18) >= self._every_ns
            if cause == 'new' or new_episode or due:
                if cause != 'new' and self._moved_held.get(kind):
                    cause = 'moved'
                self._moved_held[kind] = False
                self._last_emit_ns[kind] = now_ns
                self._events += 1
                self._emit('world', 'landmark_seen', {
                    'kind': kind, 'cause': cause, 'x': round(lm.x, 2), 'z': round(lm.z, 2),
                    'dist': round(dist, 2), 'heading': round(heading, 1),
                    'frames': lm.frames, 'episodes': lm.episodes, 'src': lm.src})
        return self._cues_copy()

    def stats(self) -> dict:
        return {'frames': self._frames, 'unsettled': self._unsettled, 'observed': dict(self._observed),
                'unprojectable': self._unprojectable, 'events': self._events}


class SlmBridge:
    """BT와 SLM 조언자 사이. 묻는 것은 막히지 않고, 답은 검증을 거쳐야 블랙보드에 들어간다."""

    HINT_MS = 3000
    LOCATE_WAIT_MS = 6000     # 답이 안 오는 위치 질문을 이만큼 지나면 잊는다

    def __init__(self, advisor, card, emit: Emit, subtree_ok=None) -> None:
        self._advisor = advisor
        self._card = card
        self._emit = emit
        self._subtree_ok = subtree_ok or (lambda name: False)
        self._plan_version = 0
        self._locating = ''
        self._locate: Optional[dict] = None    # 답을 기다리는 위치 질문 {'target', 'asked_ns', 'actuator'}
        self.asked = 0
        self.applied = 0
        self.discarded = 0

    def ask(self, kind: str, ctx, **params) -> bool:
        if self._advisor is None or self._advisor.busy():
            return False
        belief: Belief = ctx.snap.get('belief')
        source = ctx.services.get('frame_source')
        frame = source.latest() if source is not None else None
        image = frame.image if frame is not None else None
        if kind == 'classify_screen':
            system, text, schema, validate = slm_requests.classify_screen(list(self._card.states()))
        elif kind == 'choose_subtree':
            names = ctx.services.get('plan_choices') or []
            if not names:
                return False
            system, text, schema, validate = slm_requests.choose_subtree(
                list(names), f'state={belief.state}')
        elif kind == 'locate_target':
            from agent.slm.locate import locate_target, mask_rois
            target = str(params.get('target') or '').strip()
            if not target or image is None:
                return False
            if self._locate is not None and (ctx.now_ns - self._locate['asked_ns']) / 1e6 < self.LOCATE_WAIT_MS:
                return False                      # 앞 질문의 답을 아직 받지 않았다. 답이 다른 대상에 붙지 않게 한다
            system, text, schema, validate = locate_target(target)
            image = mask_rois(image, (self._card.data.get('screen') or {}).get('text_rois'))
            if target != self._locating:
                ctx.bb.set('target', None)        # 다른 대상에 대한 지난 답으로 돌지 않게 한다
            self._locating = target
            self._locate = {'target': target, 'asked_ns': ctx.now_ns, 'actuator': ctx.actuator}
        else:
            return False
        self._advisor.request(kind, system, text, schema, belief.version, image=image, validate=validate)
        self.asked += 1
        return True

    def poll(self, bb: Blackboard, now_ns: int) -> None:
        if self._advisor is None:
            return
        result = self._advisor.poll()
        if result is None:
            return
        pending = None
        if result.kind == 'locate_target':
            pending, self._locate = self._locate, None
        if not result.ok or not result.data:
            return
        belief: Belief = bb.get('belief')
        if result.kind == 'locate_target':
            # 어느 쪽에 보이는지는 곧 낡는 정보다. 물은 시각(그 화면의 시각)을 붙여 두고, 쓰는 쪽이 신선한지 본다
            where = result.data.get('where')
            looked = getattr(pending['actuator'], 'last_look_ns', None) if pending else None
            if pending is None or where not in ('left', 'center', 'right', 'none'):
                self.discarded += 1
            elif looked is not None and looked >= pending['asked_ns']:
                self.discarded += 1               # 물은 뒤에 시점을 돌렸다. 돌기 전 화면의 방향이다
            else:
                bb.set('target', {'target': pending['target'], 'where': where, 't_ns': pending['asked_ns']})
                self._emit('slm', 'target_located', {'target': pending['target'], 'where': where})
                self.applied += 1
            return
        if result.belief_version != belief.version:            # 묻던 때와 상황이 달라졌다
            self.discarded += 1
            self._emit('runtime', 'plan_rejected', {'reason': 'stale'})
            return
        if result.kind == 'classify_screen':
            state = result.data.get('state')
            if state in self._card.states():
                bb.set('slm_hint', {'state': state, 'until_ns': now_ns + int(self.HINT_MS * 1e6)})
                self.applied += 1
            else:
                self.discarded += 1
        elif result.kind == 'choose_subtree':
            name = result.data.get('subtree')
            if isinstance(name, str) and self._subtree_ok(name):
                self._plan_version += 1
                bb.set('plan', {'version': self._plan_version, 'belief_version': belief.version,
                                'subtrees': [name]})
                self._emit('runtime', 'plan_adopted', {'version': self._plan_version,
                                                      'belief_version': belief.version,
                                                      'subtrees': [name]})
                self.applied += 1
            else:
                self.discarded += 1
                self._emit('runtime', 'plan_rejected', {'reason': f'invalid subtree: {name}'})
