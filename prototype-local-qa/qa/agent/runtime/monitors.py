"""틱마다 도는 감시자들. 신호를 만들고 사건을 남긴다. 행동은 BT가 한다.

TrackingActuator  보낸 의도를 기록하고 무엇이 눌려 있는지 안다.
StuckMonitor      움직이려는데 화면이 안 변하면 bb.stuck을 세운다.
RecoveryMonitor   끼어드는 상태와 막힘의 시작·끝을 사건으로 남기고 예산 초과를 본다.
ProgressMonitor   진행 사건을 낸다.
MapMonitor        화면이 멈췄는지로 자세 추정을 굴리고, 지도를 갱신하고, 지도 사건을 낸다.
SlmBridge        SLM 요청과 응답 적용. 응답은 검증을 통과해야 쓰인다(불변식 I5).
"""
from __future__ import annotations

from typing import Any, Mapping, Optional

from agent.contracts import Actuator, Belief, Blackboard, Emit, Intent, Observation, Pose
from agent.slm import requests as slm_requests
from agent.world.odometry import STILL_MOTION

MOVE_CONTROLS = ('forward', 'back', 'left', 'right')


class TrackingActuator:
    """Actuator를 감싸 의도를 타임라인에 남기고 눌린 키를 추적한다.

    on_intent(now_ns, data)가 있으면 안쪽이 받아들인 의도마다 부른다(기한만 늘린 hold도).
    훅이 던진 예외는 삼키고 hook_errors로 센다. 훅은 나중에 바꿔 끼울 수 있다.
    """

    def __init__(self, inner: Actuator, emit: Emit, clock, on_intent=None) -> None:
        self._inner = inner
        self._emit = emit
        self._clock = clock
        self.on_intent = on_intent
        self.hook_errors = 0
        self._held: dict[str, int] = {}          # key -> 기한(ns)
        self._last_sent: dict[str, int] = {}     # key -> 마지막으로 누른 시각(ns)
        self.last_look_ns = -10**18
        self.sent = 0
        self.refused = 0

    def send(self, intent: Intent) -> bool:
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
        data = {'kind': intent.kind, 'key': intent.key, 'ms': intent.ms, 'dx': intent.dx,
                'dy': intent.dy, 'x': intent.x, 'y': intent.y, 'tag': intent.tag}
        if fresh:                                # 기한만 늘리는 hold는 다시 적지 않는다
            self._emit('bt', 'intent', data)
        self._call_hook(now, data)
        return True

    def release_all(self) -> None:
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
        return {k for k, until in self._held.items() if until > now_ns}

    def holding_any(self, keys, now_ns: int) -> bool:
        held = self.held(now_ns)
        return any(k in held for k in keys)

    def active_recently(self, keys, now_ns: int, grace_ms: float = 600) -> bool:
        """keys 중 하나를 누르고 있거나 방금까지 눌렀는가. 단계 사이의 짧은 틈을 메운다."""
        if self.holding_any(keys, now_ns):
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


def _motion(obs: Optional[Observation]) -> Optional[float]:
    if obs is None:
        return None
    value = obs.signals.get('motion')
    return float(value) if isinstance(value, (int, float)) else None


class StuckMonitor:
    """이동 키를 누르고 있는데 화면 변화가 없으면 막힘으로 본다.

    탐침 중에는 보지 않는다(벽에 미는 것이 탐침의 목적이다).
    시점을 돌리면 제자리에서도 화면이 변하므로, 최근에 시점을 돌렸으면 '움직였다'로 치지 않는다.
    """

    def __init__(self, card, stuck_after_ms: float = 3000, motion_low: float = 0.01,
                 motion_ok: float = 0.03, look_grace_ms: float = 400) -> None:
        self._keys = _move_keys(card)
        self.stuck_after_ms = stuck_after_ms
        self.motion_low = motion_low
        self.motion_ok = motion_ok
        self.look_grace_ms = look_grace_ms
        self._low_since: Optional[int] = None
        self._suppress_until = 0
        self.stuck = False

    def give_up(self, now_ns: int, quiet_ms: float = 10_000) -> None:
        """사다리로도 못 빠져나왔다. 잠시 막힘 판정을 쉬고 기본 진행으로 돌아간다."""
        self.stuck = False
        self._low_since = None
        self._suppress_until = now_ns + int(quiet_ms * 1e6)

    def update(self, snap: Mapping[str, Any], tracker: TrackingActuator, now_ns: int) -> bool:
        belief: Belief = snap.get('belief')
        motion = _motion(snap.get('obs'))
        if belief is None or belief.state_class != 'gameplay' or motion is None \
                or snap.get('mode') == 'probe' or now_ns < self._suppress_until:
            self._low_since = None
            if belief is not None and belief.state_class != 'gameplay':
                self.stuck = False
            return self.stuck
        if (now_ns - tracker.last_look_ns) / 1e6 < self.look_grace_ms:
            return self.stuck                     # 방금 시점을 돌렸다. 이 표본으로는 판단하지 않는다
        moving = tracker.active_recently(self._keys, now_ns)
        if self.stuck:
            if moving and motion > self.motion_ok:
                self.stuck = False
                self._low_since = None
            return self.stuck
        if not moving or motion >= self.motion_low:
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
    """

    def __init__(self, card, after_ms: float = 700, motion_low: float = 0.01, look_grace_ms: float = 400) -> None:
        self._keys = _move_keys(card)
        self.after_ms = after_ms
        self.motion_low = motion_low
        self.look_grace_ms = look_grace_ms
        self._low_since: Optional[int] = None
        self.blocked = False
        self.count = 0

    def update(self, snap: Mapping[str, Any], tracker: TrackingActuator, now_ns: int) -> bool:
        belief: Belief = snap.get('belief')
        motion = _motion(snap.get('obs'))
        judged = belief is not None and belief.state_class == 'gameplay' and motion is not None             and snap.get('mode') != 'probe'             and (now_ns - tracker.last_look_ns) / 1e6 >= self.look_grace_ms             and tracker.active_recently(self._keys, now_ns) and motion < self.motion_low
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

    def update(self, belief: Belief, stuck: bool, now_ns: int) -> Optional[str]:
        """예산을 넘긴 부류가 있으면 그 이름을 돌려준다(이번 틱에 처음 넘긴 것만)."""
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
            self._emit('runtime', 'recovery_start', {'class': 'stuck', 'cause': 'no_motion'})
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
        motion = _motion(obs)
        turned = (now_ns - tracker.last_look_ns) / 1e6 < 400
        if motion is not None and motion > self.motion_ok and not turned \
                and tracker.active_recently(self._keys, now_ns):
            self._fire('motion', motion, now_ns)

    def _fire(self, signal: str, value: float, now_ns: int) -> None:
        self._last_ns = now_ns
        self.last_progress_ns = now_ns
        self._emit('runtime', 'progress', {'signal': signal, 'value': value})


class MapMonitor:
    """틱마다 관측을 '화면이 멈췄는가'로 바꿔 자세 추정에 넣고, 지도를 갱신하고, 지도 사건을 낸다.

    게임플레이일 때만 지도를 건드린다. 자세 사건(pose_est)은 아닐 때도 every_ms마다 낸다.
    예외를 삼키지 않는다(부르는 쪽이 감싸서 센다). 틱 스레드에서만 부른다.
    """

    def __init__(self, odometry, space, emit: Emit, motion_low: float = STILL_MOTION,
                 every_ms: float = 500) -> None:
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
        if active:
            cur = self._space.current
            prev = cur.id if cur is not None else None
            for cause, node in self._space.update(pose, bool(blocked), now_ns):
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
                'x': round(pose.x, 2), 'z': round(pose.z, 2), 'yaw': round(pose.yaw, 1),
                'node': cur.id if cur is not None else None,
                'lag_ms': round((now_ns - pose.t_ns) / 1e6, 1)})
        return pose

    def stats(self) -> dict:
        return {'frames': self._frames, 'still': self._still,
                'pose_events': self._pose_events, 'node_events': self._node_events}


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
