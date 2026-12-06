"""Navigator(runtime/navigator.py)를 런타임에 붙이는 어댑터. 틱 스레드에서만 부르고 파일·시계·모델을 쓰지 않는다.

NavStep.step()이 틱마다 하는 일: 직전 틱 BT 결과로 owner(누가 조작을 쥐었나)를 가르고, 몸통 실패 표지를 한 틱만 body_failed로 넘기고,
snap·actuator·카드에서 NavInputs를 만들어 Navigator.update()를 부르고, 돌려받은 bb를 bb['nav']로 쓰고, 사건(nav_start·nav_end)을 내고,
선택이 없어지면 bb['nav'].choice가 None이 되어 같은 틱 BT가 nav 몸통을 halt하고 Hold가 키를 뗀다(여기서 release_all은 부르지 않는다). 예외는 삼키되 wiring_errors·last_error로 summary에 드러낸다(bb['nav']는 None이라 nav 가드가 거짓).

owner 규약(설계 14·15절): 약속이 없을 때 아무도 조작을 안 쥐고 있으면 None을 넘겨야 새 약속이 선다.
  승자 = 루트 자식 중 직전 틱 status가 SUCCESS·RUNNING인 첫 자식(앞 자식은 FAILURE, 반응형 루트라 매 틱 앞에서부터 다시 평가한다).
  승자 없음(한 번도 안 돌았거나 전부 FAILURE) -> owner None, 지표 라벨 'none'.
  nav 가지 -> 'nav', stuck 가지 -> 'stuck'(Navigator가 자기 실패로 센다).
  채움 가지(filler_names, 기본 route) 또는 루트의 마지막 자식(기본 진행 서브트리) -> owner None, 라벨 'safety_net'(nav가 못 쥘 때 받쳐 주는 쪽).
  task_* 가지 -> 그 안쪽 승자의 이름(조건 노드는 건너뛰고, 승자가 서브트리 노드면 그 안까지 한 단계). 못 찾으면 task 이름.
  그 밖 -> 승자 이름(남의 가지: 선점으로 센다).
시간 소유 집계(owner_ms): 직전 step 이후 시간(상한 1000ms)을 이번 틱의 라벨에 더한다. nav_own_ratio·safety_net_ratio의 분모는
gameplay가 아닌 시간(메뉴·사망 화면 등)도 포함한 총시간이다.
켜짐의 의도된 변화(Head 지시): DistBias·LoopHeading을 끈다(서로 방향을 되돌리던 주체라 선택의 결과를 해석할 수 없어서). 그래서 follow_route 몸통의
방향 편향 부분은 꺼짐 때와 다르다. UpperEscape는 신호만 내고 행동 가지(mission_upper*)는 nav의 find_way_up이 대신한다.
import는 표준 라이브러리 일부와 agent 내부 모듈뿐이고 open·시계 호출이 없다(AST 시험으로 지킨다)."""
from __future__ import annotations

import math
import os
from typing import Any, Mapping, Optional

from agent.bt.nodes import Condition, Subtree
from agent.contracts import Emit, Status
from agent.runtime.navigator import NavParams, Navigator, read_inputs

BRANCH = 'nav'                                   # 루트 자식 이름(트리 쪽과 같은 문자열)
ENV_ENABLE = 'QA_NAV'
FAILED_KEY = 'nav_body_failed'                   # 몸통 잎이 실패한 선택지 이름을 적는 bb 키
LOOK_RECENT_MS = 400                             # monitors.ProgressMonitor와 같다: 이 안에 시점을 돌렸으면 회전 중
MOVE_CONTROLS = ('forward', 'back', 'left', 'right')   # monitors.MOVE_CONTROLS와 같다
DEFAULT_MOVE_KEYS = ('w', 'a', 's', 'd')         # 카드 controls에 이동 조작이 하나도 없을 때
DEFAULT_MOTION_OK = 0.03                         # monitors.ProgressMonitor의 기본 문턱
DT_CAP_MS = 1000.0                               # 한 step 사이 시간이 이보다 길어도 이만큼만 센다
TASK_PREFIX = 'task_'
_ACTIVE = (Status.SUCCESS, Status.RUNNING)


def nav_enabled(card, env: Optional[Mapping[str, str]] = None) -> bool:
    """env(기본 os.environ)['QA_NAV']=='1'이고 card.mission()에 nav 절이 매핑으로 있을 때만 True."""
    env = os.environ if env is None else env
    if env.get(ENV_ENABLE) != '1':
        return False
    return isinstance(_nav_spec(card), Mapping)


def _nav_spec(card) -> Any:
    fn = getattr(card, 'mission', None)
    mission = fn() if callable(fn) else None
    return mission.get('nav') if isinstance(mission, Mapping) else None


def _as_float(v: Any) -> Optional[float]:
    """수(numpy 수 포함)를 float로. bool·문자열·NaN·무한은 None."""
    if isinstance(v, (bool, str, bytes)) or v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError, OverflowError):
        return None
    return f if math.isfinite(f) else None


def _move_keys(card) -> tuple:
    """이동 키: monitors._move_keys와 같은 방식(카드 controls의 forward·back·left·right 키). 하나도 없으면 w a s d."""
    out = []
    control = getattr(card, 'control', None)
    if callable(control):
        for name in MOVE_CONTROLS:
            c = control(name)
            if isinstance(c, Mapping) and c.get('key'):
                out.append(c['key'])
    return tuple(out) if out else DEFAULT_MOVE_KEYS


def _motion_ok(card, spec: Any) -> float:
    """화면 변화 문턱: nav 절의 motion_ok -> 카드 motion_roi()['ok'] -> 0.03 순."""
    v = _as_float(spec.get('motion_ok')) if isinstance(spec, Mapping) else None
    if v is not None and 0.0 <= v <= 1.0:               # NavParams의 motion_ok 범위와 같다(밖이면 다음 순서)
        return v
    roi_fn = getattr(card, 'motion_roi', None)
    roi = roi_fn() if callable(roi_fn) else None
    v = _as_float(roi.get('ok')) if isinstance(roi, Mapping) else None
    return v if v is not None else DEFAULT_MOTION_OK


def _near_m(card) -> Optional[float]:
    fn = getattr(card, 'mission', None)
    mission = fn() if callable(fn) else None
    marker = mission.get('marker') if isinstance(mission, Mapping) else None
    return _as_float(marker.get('near_m')) if isinstance(marker, Mapping) else None


def _first_active(node: Any, skip_conditions: bool = False) -> Any:
    """node의 자식 중 직전 틱 status가 SUCCESS·RUNNING인 첫 자식(없으면 None). skip_conditions면 조건 노드는 건너뛴다."""
    for child in getattr(node, 'children', ()) or ():
        if skip_conditions and isinstance(child, Condition):
            continue
        if child.status in _ACTIVE:
            return child
    return None


def _task_inner(task: Any) -> Optional[str]:
    """task_* 노드 안쪽 승자의 이름. 서브트리 노드가 승자면 그 안(서브트리의 자식 노드)의 승자까지 한 단계. 못 찾으면 None."""
    win = _first_active(task, skip_conditions=True)
    if win is None:
        return None
    if isinstance(win, Subtree):
        inner = _first_active(win.child, skip_conditions=True)
        return inner.name if inner is not None else None
    return win.name


class NavStep:
    """Navigator 한 개와 그것을 틱에 붙이는 풀이. navigator 속성은 시험이 바꿔 끼울 수 있다."""

    def __init__(self, card, emit: Emit, memory=None, *, branch_name: str = BRANCH, failed_key: str = FAILED_KEY,
                 filler_names=('route',), keyer=None) -> None:
        spec = _nav_spec(card)
        self._emit = emit
        self._branch = branch_name
        self._failed_key = failed_key
        self._fillers = frozenset(filler_names)
        self._move_keys = _move_keys(card)
        self._motion_ok = _motion_ok(card, spec)
        self._near_m = _near_m(card)
        # weights는 따로 넘기지 않는다: memory(PlaceStore)가 카드 가중치를 가진다. keyer가 None이면 Navigator가
        # situation_key를 mission.nav.key(KeyParams)로 감싼 기본 keyer를 만든다.
        self.navigator = Navigator(NavParams.from_spec(spec), memory, keyer)
        self.errors = 0
        self.last_error: Optional[str] = None
        self._bb = None                                   # step이 받은 마지막 bb(halt가 nav를 비운다)
        self._last_ns: Optional[int] = None
        self._owner_ms: dict[str, float] = {}

    # ------------------------------------------------------------ 틱

    def step(self, snap, bb, actuator, root, now_ns, prompt_ready: bool = False) -> None:
        self._bb = bb
        try:
            now = int(now_ns)
            owner, label = self._classify(root)
            self._account(label, now)
            prev = bb.get('nav')
            failed = bb.get(self._failed_key)
            if failed is not None:
                bb.set(self._failed_key, None)            # 그 틱에만 True
            cur_choice = prev.get('choice') if isinstance(prev, Mapping) else None
            body_failed = failed is not None and cur_choice is not None and failed == cur_choice
            inputs = read_inputs(snap, now, prompt_ready=bool(prompt_ready), look_recent=self._look_recent(actuator, now),
                                 moving_keys_active=self._moving_keys(actuator, now), motion_ok=self._motion_ok,
                                 near_m=self._near_m)
            cmd = self.navigator.update(inputs, owner, body_failed)
            bb.set('nav', cmd.bb)                         # choice가 None이면 nav 가드(bb_equals nav.choice)가 거짓이다
            for ev in cmd.events:
                self._emit('nav', ev['kind'], ev['data'])
            # 선택이 사라져도 release_all을 부르지 않는다: 같은 틱 BT에서 nav 가드가 거짓이 되면 반응형 루트가 nav 몸통을 halt하고
            # HoldControl.halt가 쥐던 키를 뗀다(leaves.py:105-110, 실제 BT 시험 test_nav_agent). release_all은 쥔 쪽(전투·unstuck·route)의 hold까지 끊는다
        except Exception as e:                            # 삼키되 summary에 드러낸다
            self._fail(e)
            try:
                bb.set('nav', None)
            except Exception:
                pass

    def halt(self, now_ns, actuator, reason: str = 'halt') -> None:
        try:
            cmd = self.navigator.halt(int(now_ns), reason)
            for ev in cmd.events:
                self._emit('nav', ev['kind'], ev['data'])
            if self._bb is not None:
                self._bb.set('nav', None)
            if cmd.release:
                actuator.release_all()
        except Exception as e:
            self._fail(e)

    def summary(self) -> dict:
        out = dict(self.navigator.summary())
        total = sum(self._owner_ms.values())
        out['owner_ms'] = dict(self._owner_ms)
        out['nav_own_ratio'] = self._owner_ms.get('nav', 0.0) / total if total > 0 else None
        out['safety_net_ratio'] = self._owner_ms.get('safety_net', 0.0) / total if total > 0 else None
        out['wiring_errors'] = self.errors
        out['last_error'] = self.last_error
        return out

    # ------------------------------------------------------------ 안쪽

    def _fail(self, e: Exception) -> None:
        self.errors += 1
        if self.last_error is None:
            self.last_error = f'{type(e).__name__}: {e}'

    def _account(self, label: str, now: int) -> None:
        dt = 0.0 if self._last_ns is None else min(max(0.0, (now - self._last_ns) / 1e6), DT_CAP_MS)
        self._last_ns = now
        self._owner_ms[label] = self._owner_ms.get(label, 0.0) + dt

    def _classify(self, root) -> tuple:
        """(owner, 라벨). root는 루트 노드(직전 틱 status를 가진 ReactiveFallback)이고 BehaviorTree면 .root를 쓴다."""
        node = root
        if not hasattr(node, 'children') and hasattr(node, 'root'):
            node = node.root
        children = tuple(getattr(node, 'children', ()) or ())
        win, idx = None, -1
        for i, child in enumerate(children):
            if child.status in _ACTIVE:
                win, idx = child, i
                break
        if win is None:
            return None, 'none'
        name = win.name
        if name == self._branch:
            return 'nav', 'nav'
        if name == 'stuck':
            return 'stuck', 'stuck'
        if name in self._fillers or idx == len(children) - 1:
            return None, 'safety_net'
        if isinstance(name, str) and name.startswith(TASK_PREFIX):
            inner = _task_inner(win) or name
            return inner, inner
        return name, name

    @staticmethod
    def _look_recent(actuator, now: int) -> bool:
        last = _as_float(getattr(actuator, 'last_look_ns', None))
        return last is not None and (now - last) / 1e6 < LOOK_RECENT_MS

    def _moving_keys(self, actuator, now: int) -> Optional[bool]:
        fn = getattr(actuator, 'active_recently', None)
        return bool(fn(self._move_keys, now)) if callable(fn) else None   # 모르면 거르지 않는다(None)
