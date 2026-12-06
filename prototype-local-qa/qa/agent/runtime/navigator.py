"""Navigator: 정한 선택을 약속 시간만큼 밀고 가고, 선택의 결과를 배워 같은 실패를 덜 반복하는 순수 코어(nav-core).

주장은 "공간을 기억한다"가 아니라 "약속 + 같은 실패 회피"다. 장소 키는 겉모습이 아니라 HUD 신호 서명(world/situation_key)이고
상수여도 동작한다(전역 되물림). 이 파일은 블랙보드·BT·시계·파일·모델을 모른다: 배선이 틱마다 NavInputs를 만들어 update()에 주고
NavCommand(choice, seq, release, bb, events)를 받는다. 사건 발행·bb 쓰기·누르던 키 떼기는 배선이 한다.
import는 표준 라이브러리 일부와 world.place_memory·world.situation_key뿐이다(AST 시험으로 지킨다). 객체를 만들지 않으면 부작용이 없다.

선택지(닫힌 집합 6개): follow_route, go_to_marker, find_way_up, explore_unvisited, turn_back, wait.
  press_interact는 뺐다(기존 mission_prompt 반사가 앞에 남는다). prompt_ready 입력은 남기되 선택에는 안 쓰고 wait의 변화 신호로만 본다.
  owner가 'mission_prompt'처럼 남의 가지면 일반 선점 규칙(3초 이하면 이어 감, 넘으면 'preempted:<owner>'로 끝, 기록 없음)을 그대로 따른다.

약속: 최소 유지 min(commit_min_ms, 약속), 약속 시간은 선택지마다 다르다. 약속 동안 더 나은 후보가 와도 바꾸지 않는다.
  조기 중단은 명시 사유만: stuck, not_gameplay, combat, inapplicable(적용 조건이 1초 넘게 연속 거짓), leaf_failed(배선이 넘기는 몸통 실패),
  objective_changed, done(층 표시 up/down -> same), preempted:<owner>, halt.
  기록(memory.record와 실행 안 통계)은 timeout·done·stuck·inapplicable·leaf_failed만 한다. 나머지는 사건·지표(breaks)에만 남는다.
  선점: owner가 None·'nav'면 자기 틱, 'stuck'이면 자기 실패(stuck), 그 밖은 선점 구간이다. 한 구간이 preempt_max_ms 이하로 돌려주면
  그 시간을 약속 마감에 더해 이어 가고, 넘으면 preempted로 끝낸다. 약속이 있는 동안에만 owner로 선점을 센다.
  새 약속은 owner가 None·'nav'이고 gameplay·금지 화면 아님·전투 아님·stuck 아님일 때만 시작한다(약속이 끝난 같은 틱의 재시작도 같다).
  남의 가지가 쥐고 있으면(owner가 그 밖의 이름) 시작을 미루고 keyer·memory·visit을 부르지 않는다. 약속이 없을 때 아무도 안 쥐면 배선이 None을 넘겨야 한다.

고르기: 점수 = m_eff + ucb_c * sqrt(ln(1 + sum(n_eff)) / n_eff), n_eff = n_run + n_x + n0 + n_cross.
  n_run·평균은 이번 실행의 (키, 선택지) 통계, n_x = 0.5 * min(tried, 5)는 이전 실행(memory.choice_stats, 키마다 실행당 한 번만 읽어 캐시),
  n0는 카드 사전값 priors(가짜 시도), n_cross는 이번 실행에서 그 선택지가 모든 키에 걸쳐 낸 결과의 평균을 min(weight * n, cap) 무게로 섞은 것이다.
  n_eff == 0(안 해 본 것)은 적용 조건이 참인 것 가운데 CHOICES 순서로 먼저 고른다.
  금기: 같은 키에서 방금 실패한 선택지는 tabu_ms 동안 안 고른다. 다른 후보가 없을 때만 강제로 고르고 센다.
  후보 적용 조건: follow_route는 route_visible, go_to_marker는 marker_seen(과 marker_near_ok), find_way_up은 objective_floor 'up'이나 upper_active,
  explore_unvisited·wait는 늘, turn_back은 최근 5초 안에 stuck 또는 blocked가 한 번이라도 참이었을 때(약속 중에는 이 조건을 다시 보지 않는다).

보상 접기: Outcome(goal_delta, floor_delta, new_place=False, stuck, extra)를 만들어 RewardWeights.reward(outcome) 하나로 센다
  (저장소 choice_stats와 같은 식이고 Navigator 안에 식 복사본이 없다). 실행 안 통계도 클립 없이 같은 값을 쓴다 -> 저장소 평균과 일치한다.
  g = clip(-(m1 - m0) / max(10, 0.2 * m0), -1, 1)(같은 목표 id에서 서로 다른 stable_t_ns로 새로 확정된 신선한 거리 둘이 있을 때만, 아니면 None. 같은 확정값 재읽기는 모름이다), goal_delta = -g.
  f = up/down -> same이면 +1(목표 층 쪽), same -> up/down이면 -1, 그 밖에 둘 다 알면 0, 모르면 None. stuck은 사유가 stuck(bb.stuck)일 때만 True.
  leaf_failed(몸통 실패)는 extra -1이다. None 항은 0으로 센다. 모든 항이 None이면 '모름'(R=None, 실패 아님).
  실패 판정은 R <= fail_reward(-0.1)이거나 사유가 stuck·leaf_failed이다.
  보상 퇴화 방지(12-06): 거리·층 신호는 D60 표본에서 드물어 결과 대부분이 '모름'이었고 제자리에서 도는 것도 안 걸러졌다. 그래서
  (1) 이동 의도 선택지(follow_route, go_to_marker, find_way_up, explore_unvisited)는 약속 구간의 moving 표본(None 제외) 중 True 비율이
      move_min_frac 미만이고 표본이 move_min_samples 이상이면 mv = -1(움직이지 못함). 표본이 모자라면 mv = None, 충분하고 괜찮으면 0.
      moving은 NavInputs가 낸다: 이동 키가 눌린 채 화면 변화(self_motion, 없으면 motion)가 motion_ok 넘고 시점 회전(look_recent)이 아닐 때만 True.
      시점 회전은 이동으로 세지 않는다(StuckMonitor의 look_grace_ms 400과 같은 취지). v1 progress(self_motion)가 제자리에서 시점만 돌아도
      '진행'으로 세던 알려진 결함을 피하려는 것이다(metrics/continuity.py의 주석). 회전 중 표본은 False로 센다.
  (2) wait: 약속 동안 변화 신호(route_visible, marker_seen, objective_floor, objective_dist_m, prompt_ready, gameplay, combat) 중 하나라도 바뀌면
      0(중립), 하나도 안 바뀌면(목표 거리도 그대로) R = -1. 아무 일도 안 일어난 기다림을 보상하지 않는다.
  (3) turn_back은 독립 선택지로 두되 적용 조건을 위처럼 좁히고 자기 결과를 따로 정의한다: 약속이 끝나기 직전 3초 동안 stuck·blocked가 모두
      거짓이고 moving 표본 가운데 True 비율이 move_min_frac 이상이면 +0.5, 그 구간에 stuck·blocked가 있었거나 움직이지 못했으면 -1.
      그 구간에 moving 표본이 하나도 없고 stuck·blocked도 없으면 None(모름: 신호가 없는 것을 실패로 세지 않는다). g·f는 turn_back에 쓰지 않는다.
      각 약속의 m0·f0는 그 약속을 시작한 틱의 값이라 다음 선택의 결과에 묻어가지 않는다.
  mv·wait·turn_back 가감점은 Outcome.extra로 넣는다(성공 +0.5도 저장소에 남는다). 모름은 Outcome 0으로 기록하고 실행 안 통계에는 보상 0으로 센다
  (저장소 평균도 같은 0이다). R은 [-1, 1]을 넘을 수 있다(예: 거리 +1과 층 +1).

타당성 지표(summary): unknown_ratio = '모름'으로 끝난 평가 약속 수 / 평가 약속 수, nonzero_reward_commits = R != 0인 약속 수, evaluated_commits.
v1 한계: commit_min_ms는 지표(commit_kept_ratio)에만 쓴다(약속 중 후보 전환이 설계에 없다)."""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional

from agent.world.place_memory import Outcome, PlaceMemory, RewardWeights
from agent.world.situation_key import KeyParams, situation_key

MS = 1_000_000

CHOICES = ('follow_route', 'go_to_marker', 'find_way_up', 'explore_unvisited', 'turn_back', 'wait')
MOVE_CHOICES = ('follow_route', 'go_to_marker', 'find_way_up', 'explore_unvisited')

DEFAULT_COMMIT_MS = {'follow_route': 20000.0, 'go_to_marker': 20000.0, 'find_way_up': 30000.0,
                     'explore_unvisited': 15000.0, 'turn_back': 5000.0, 'wait': 3000.0}
# 카드 사전값: (가짜 시도 수 n0, 평균). wait는 낮게. 실제 결과 몇 번이면 밀린다.
DEFAULT_PRIORS = {'follow_route': (2.0, 0.5), 'go_to_marker': (2.0, 0.5), 'find_way_up': (2.0, 0.3),
                  'explore_unvisited': (1.0, 0.2), 'turn_back': (1.0, 0.0), 'wait': (1.0, -0.3)}

RECORD_REASONS = ('timeout', 'done', 'stuck', 'inapplicable', 'leaf_failed')
FAIL_REASONS = ('stuck', 'leaf_failed')
FLOORS_KNOWN = ('up', 'down', 'same')
DIST_FRESH_MS = 5000          # 확정 거리가 이보다 낡으면 None
TURN_RECENT_MS = 5000         # turn_back 적용: 이 안에 stuck 또는 blocked가 참이었다
TURN_TAIL_MS = 3000           # turn_back 결과를 보는 약속 끝 직전 구간
TURN_OK = 0.5
TURN_BAD = -1.0
X_TRIED_CAP = 5
X_WEIGHT = 0.5
LATENCY_RECENT = 50


def _within(v: Any, lo: float, hi: float) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and lo <= v <= hi


def _clip(v: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, v))


# ---------------------------------------------------------------- 매개변수

_SCALARS = {'commit_min_ms': (0, 600000), 'preempt_max_ms': (0, 60000), 'tabu_ms': (0, 600000), 'ucb_c': (0, 5),
            'fail_reward': (-1, 0), 'motion_ok': (0, 1), 'move_min_frac': (0, 1), 'move_min_samples': (1, 100)}
_COMMIT_RANGE = (100, 600000)
_CROSS = {'weight': (0, 10), 'cap': (0, 10)}
_REWARD = ('goal', 'floor', 'new_place', 'stuck')
_PRIOR_N = (0, 5)
_PRIOR_MEAN = (-1, 1)


@dataclass(frozen=True)
class NavParams:
    commit_ms: Mapping[str, float] = field(default_factory=lambda: dict(DEFAULT_COMMIT_MS))
    commit_min_ms: float = 6000.0
    preempt_max_ms: float = 3000.0
    tabu_ms: float = 20000.0
    ucb_c: float = 0.5
    fail_reward: float = -0.1
    inapplicable_ms: float = 1000.0
    cross_weight: float = 1.0
    cross_cap: float = 1.0
    priors: Mapping[str, tuple] = field(default_factory=lambda: dict(DEFAULT_PRIORS))
    motion_ok: float = 0.03
    move_min_frac: float = 0.2
    move_min_samples: int = 5
    weights: RewardWeights = field(default_factory=lambda: RewardWeights(goal=1.0, floor=1.0, new_place=0.0, stuck=1.0))
    key: Mapping[str, Any] = field(default_factory=dict)       # 카드 mission.nav.key 그대로(KeyParams는 배선이 만든다)

    def commit(self, choice: str) -> float:
        return float(self.commit_ms.get(choice, DEFAULT_COMMIT_MS[choice]))

    def min_ms(self, choice: str) -> float:
        return min(self.commit_min_ms, self.commit(choice))

    def prior(self, choice: str) -> tuple:
        n, mean = self.priors.get(choice, (0.0, 0.0))
        return float(n), float(mean)

    @classmethod
    def from_spec(cls, spec: Any) -> 'NavParams':
        """카드 mission.nav 절에서 만든다. 없거나 범위 밖인 값은 기본값(문제 목록은 check)."""
        spec = spec if isinstance(spec, Mapping) else {}
        kw: dict[str, Any] = {}
        for name, (lo, hi) in _SCALARS.items():
            v = spec.get(name)
            if _within(v, lo, hi):
                kw[name] = int(v) if name == 'move_min_samples' else float(v)
        commit = dict(DEFAULT_COMMIT_MS)
        sub = spec.get('commit_ms')
        if isinstance(sub, Mapping):
            for c in CHOICES:
                if _within(sub.get(c), *_COMMIT_RANGE):
                    commit[c] = float(sub[c])
        kw['commit_ms'] = commit
        cross = spec.get('cross')
        if isinstance(cross, Mapping):
            if _within(cross.get('weight'), *_CROSS['weight']):
                kw['cross_weight'] = float(cross['weight'])
            if _within(cross.get('cap'), *_CROSS['cap']):
                kw['cross_cap'] = float(cross['cap'])
        reward = spec.get('reward')
        if isinstance(reward, Mapping):
            base = cls.__dataclass_fields__['weights'].default_factory()
            vals = {k: (float(reward[k]) if _within(reward.get(k), 0, 5) else getattr(base, k)) for k in _REWARD}
            kw['weights'] = RewardWeights(**vals)
        priors = dict(DEFAULT_PRIORS)
        sub = spec.get('priors')
        if isinstance(sub, Mapping):
            for c in CHOICES:
                p = sub.get(c)
                if isinstance(p, Mapping) and _within(p.get('n'), *_PRIOR_N) and _within(p.get('mean'), *_PRIOR_MEAN):
                    priors[c] = (float(p['n']), float(p['mean']))
        kw['priors'] = priors
        key = spec.get('key')
        if isinstance(key, Mapping):
            kw['key'] = dict(key)
        return cls(**kw)

    @staticmethod
    def check(spec: Any) -> list[str]:
        """카드 mission.nav 절의 문제 목록. 비었으면 통과."""
        if not isinstance(spec, Mapping):
            return ['mission.nav: 객체가 아니다']
        out: list[str] = []
        for name, (lo, hi) in _SCALARS.items():
            if name in spec:
                v = spec[name]
                if not _within(v, lo, hi):
                    out.append(f'mission.nav.{name}: {lo}~{hi}의 수여야 한다')
                elif name == 'move_min_samples' and v != int(v):
                    out.append(f'mission.nav.{name}: 정수여야 한다')
        for name, rng, allowed in (('commit_ms', _COMMIT_RANGE, CHOICES), ('priors', None, CHOICES)):
            if name not in spec:
                continue
            sub = spec[name]
            if not isinstance(sub, Mapping):
                out.append(f'mission.nav.{name}: 객체가 아니다')
                continue
            for c, v in sub.items():
                if c not in allowed:
                    out.append(f'mission.nav.{name}.{c}: 선택지 이름이 아니다({", ".join(CHOICES)})')
                elif name == 'commit_ms':
                    if not _within(v, *rng):
                        out.append(f'mission.nav.commit_ms.{c}: {rng[0]}~{rng[1]}의 수여야 한다')
                elif not isinstance(v, Mapping):
                    out.append(f'mission.nav.priors.{c}: 객체가 아니다')
                else:
                    if not _within(v.get('n'), *_PRIOR_N):
                        out.append(f'mission.nav.priors.{c}.n: {_PRIOR_N[0]}~{_PRIOR_N[1]}의 수여야 한다')
                    if not _within(v.get('mean'), *_PRIOR_MEAN):
                        out.append(f'mission.nav.priors.{c}.mean: {_PRIOR_MEAN[0]}~{_PRIOR_MEAN[1]}의 수여야 한다')
        for name, fields_ in (('cross', _CROSS), ('reward', {k: (0, 5) for k in _REWARD})):
            if name not in spec:
                continue
            sub = spec[name]
            if not isinstance(sub, Mapping):
                out.append(f'mission.nav.{name}: 객체가 아니다')
                continue
            for k, v in sub.items():
                if k not in fields_:
                    out.append(f'mission.nav.{name}.{k}: 알 수 없는 키다')
                elif not _within(v, *fields_[k]):
                    out.append(f'mission.nav.{name}.{k}: {fields_[k][0]}~{fields_[k][1]}의 수여야 한다')
        if 'key' in spec and not isinstance(spec['key'], Mapping):
            out.append('mission.nav.key: 객체가 아니다')
        return out


# ---------------------------------------------------------------- 입력

@dataclass(frozen=True)
class NavInputs:
    now_ns: int
    gameplay: bool = True
    forbidden: bool = False
    combat: bool = False
    stuck: bool = False
    blocked: bool = False
    route_visible: Optional[bool] = None
    marker_seen: Optional[bool] = None
    marker_near_ok: bool = True
    objective_floor: Optional[str] = None
    objective_dist_m: Optional[float] = None        # 신선한 확정 거리(m). 없거나 낡으면 None
    objective_dist_t_ns: Optional[int] = None       # 그 확정값의 stable_t_ns(새로 확정됐는지 가르는 표). 거리가 없으면 None
    objective_id: Any = None
    upper_active: Optional[bool] = None
    prompt_ready: bool = False
    moving: Optional[bool] = None                   # 이 틱에 실제로 앞으로 움직였다는 증거. 모르면 None
    look_recent: bool = False
    snap: Optional[Mapping[str, Any]] = field(default=None, compare=False, repr=False)   # keyer에 넘길 원본(약속 시작 때만 읽는다)


def _get(cur: Any, key: str) -> Any:
    if isinstance(cur, Mapping):
        return cur.get(key)
    return getattr(cur, key, None) if cur is not None else None


def _num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _fresh_dist(snap: Mapping[str, Any], now_ns: int) -> tuple:
    """(확정 거리 m, stable_t_ns). 없거나 낡았으면 (None, None)."""
    dist = snap.get('objective_dist')
    if not isinstance(dist, Mapping):
        return None, None
    m, t = dist.get('stable_m'), dist.get('stable_t_ns')
    if not _num(m) or not _num(t) or not 0 <= (now_ns - t) / 1e6 <= DIST_FRESH_MS:
        return None, None
    return float(m), int(t)


def read_inputs(snap: Mapping[str, Any], now_ns: int, *, prompt_ready: bool = False, look_recent: bool = False,
                moving_keys_active: Optional[bool] = None, motion_ok: float = 0.03,
                near_m: Optional[float] = None) -> NavInputs:
    """블랙보드 snapshot(runtime/agent.py:367)에서 읽기만 한다. 없는 값은 None.
    경로: belief.state_class, forbidden, obs.signals(combat, route_visible, marker_seen, objective_floor, objective_close, self_motion|motion),
    stuck, blocked, objective{id|text}, objective_dist{stable_m, stable_t_ns}, upper_escape{active}.
    moving_keys_active: 이동 키를 누르는 중인가(배선이 actuator에서). False면 moving=None, None(모름)이면 거르지 않는다.
    near_m: 카드 mission.marker.near_m(있으면 objective_close 참이거나 확정 거리가 near_m 이하일 때만 marker_near_ok)."""
    signals = _get(snap.get('obs'), 'signals')
    signals = signals if isinstance(signals, Mapping) else {}
    belief = snap.get('belief')
    gameplay = _get(belief, 'state_class') == 'gameplay'
    route = signals.get('route_visible')
    marker = signals.get('marker_seen')
    floor = signals.get('objective_floor')
    dist, dist_t = _fresh_dist(snap, now_ns)
    obj =snap.get('objective')
    obj_id = (obj.get('id') or obj.get('text')) if isinstance(obj, Mapping) else None
    upper = snap.get('upper_escape')
    near_ok = True
    if near_m is not None:
        near_ok = signals.get('objective_close') is True or (dist is not None and dist <= near_m)
    motion = None
    for name in ('self_motion', 'motion'):      # monitors._motion_signal과 같은 순서
        if _num(signals.get(name)):
            motion = float(signals[name])
            break
    moving: Optional[bool] = None
    if moving_keys_active is not False and motion is not None:
        moving = bool(motion > motion_ok and not look_recent)   # 회전만 있는 구간은 이동이 아니다
    return NavInputs(
        now_ns=now_ns, gameplay=gameplay, forbidden=bool(snap.get('forbidden')), combat=signals.get('combat') is True,
        stuck=bool(snap.get('stuck')), blocked=bool(snap.get('blocked')),
        route_visible=route if isinstance(route, bool) else None, marker_seen=marker if isinstance(marker, bool) else None,
        marker_near_ok=near_ok, objective_floor=floor if isinstance(floor, str) else None, objective_dist_m=dist, objective_dist_t_ns=dist_t,
        objective_id=obj_id, upper_active=upper.get('active') is True if isinstance(upper, Mapping) else None,
        prompt_ready=bool(prompt_ready), moving=moving, look_recent=bool(look_recent), snap=snap)


# ---------------------------------------------------------------- 출력

@dataclass(frozen=True)
class NavCommand:
    choice: Optional[str]
    seq: int
    release: bool
    bb: dict
    events: tuple          # 각 항목은 {'kind': 'nav_start'|'nav_end', 'data': {...}}


# ---------------------------------------------------------------- 상태

@dataclass
class _RS:
    n: int = 0            # 시도 수('모름' 포함: 탐색 보너스를 줄인다)
    nk: int = 0           # 평가된(모름이 아닌) 결과 수: 평균의 분모
    total: float = 0.0
    last_fail: bool = False
    fail_ns: Optional[int] = None


@dataclass
class _KeyInfo:
    pid: Optional[str]
    xstats: Mapping[str, Any]
    run: dict = field(default_factory=dict)


@dataclass
class _Active:
    choice: str
    seq: int
    key: str
    start_ns: int
    until_ns: int
    obj_id: Any
    sig0: tuple
    pre_total: int = 0
    pre_start: Optional[int] = None
    inapp_since: Optional[int] = None
    f0: Optional[tuple] = None
    f1: Optional[tuple] = None
    d0: Optional[tuple] = None
    d1: Optional[tuple] = None
    mv_n: int = 0
    mv_true: int = 0
    changed: bool = False
    done: bool = False
    tail: deque = field(default_factory=deque)


def _signature(inp: NavInputs) -> tuple:
    return (inp.route_visible, inp.marker_seen, inp.objective_floor, inp.objective_dist_m, inp.prompt_ready,
            inp.gameplay, inp.combat)


def _default_keyer(snap: Mapping[str, Any], now_ns: int) -> str:
    return situation_key(snap, now_ns, KeyParams())


class Navigator:
    def __init__(self, params: NavParams, memory: Optional[PlaceMemory] = None,
                 keyer: Callable[[Mapping, int], str] = _default_keyer, weights: Optional[RewardWeights] = None) -> None:
        self._p = params
        self._mem = memory
        self._keyer = keyer
        self._w = weights if weights is not None else params.weights
        self._seq = 0
        self._cur: Optional[_Active] = None
        self._last_ns: Optional[int] = None
        self._hit_ns: Optional[int] = None          # 마지막으로 stuck 또는 blocked가 참이었던 틱
        self._keys: dict[str, _KeyInfo] = {}
        self._glob: dict[str, list] = {}            # 선택지 -> [n, 합] (모든 키)
        self._last = {'last': None, 'last_ok': None, 'last_goal_delta': None}
        self._pc = {c: {'tried': 0, 'reward_sum': 0.0, 'fails': 0, 'unknown': 0, 'own_ms': 0.0} for c in CHOICES}
        self._breaks: dict[str, int] = {}
        self._ended = 0
        self._kept = 0
        self._refail_picks = 0
        self._refail_forced = 0
        self._same_fail = 0
        self._lat: list = []
        self._pending: Optional[tuple] = None       # (실패 종료 시각 ns, 선택지)
        self._evaluated = 0
        self._unknown = 0
        self._nonzero = 0

    # ------------------------------------------------------------ 공개

    def update(self, inp: NavInputs, owner: Optional[str], body_failed: bool = False) -> NavCommand:
        now = inp.now_ns
        events: list = []
        if inp.stuck or inp.blocked:
            self._hit_ns = now
        if self._cur is not None:
            reason = self._check(inp, owner, body_failed, now)
            if reason is not None:
                events.append(self._end(reason, now))
        # 새 약속은 남의 가지가 쥐고 있지 않을 때만(owner가 None·'nav'): 미루는 동안 keyer·memory·visit을 부르지 않는다
        if (self._cur is None and (owner is None or owner == 'nav') and inp.gameplay and not inp.forbidden
                and not inp.combat and not inp.stuck):
            events.append(self._start(inp, now))
        self._last_ns = now
        return NavCommand(self._cur.choice if self._cur is not None else None, self._seq, False, self._bb(), tuple(events))

    def halt(self, now_ns: int, reason: str = 'halt') -> NavCommand:
        events = []
        if self._cur is not None:
            events.append(self._end(reason, now_ns))
        self._last_ns = now_ns
        return NavCommand(None, self._seq, True, self._bb(), tuple(events))

    def summary(self) -> dict:
        lat = sorted(self._lat)
        n = len(lat)
        per = {}
        for c, d in self._pc.items():
            per[c] = {'tried': d['tried'], 'mean_reward': d['reward_sum'] / (d['tried'] - d['unknown']) if d['tried'] > d['unknown'] else None,   # 모름은 평균에서 뺀다
                      'fails': d['fails'], 'unknown': d['unknown'], 'own_ms': d['own_ms']}
        return {
            'refail_picks': self._refail_picks, 'refail_forced': self._refail_forced, 'same_fail_repeats': self._same_fail,
            'switch_latency_ms': {'n': n, 'p50': lat[n // 2] if n else None, 'max': lat[-1] if n else None,
                                  'recent': list(self._lat[-LATENCY_RECENT:]), 'pending': 1 if self._pending is not None else 0},
            'commit_kept_ratio': self._kept / self._ended if self._ended else None,
            'breaks': dict(self._breaks), 'per_choice': per, 'keys_seen': len(self._keys),
            'unknown_ratio': self._unknown / self._evaluated if self._evaluated else 0.0,
            'nonzero_reward_commits': self._nonzero, 'evaluated_commits': self._evaluated,
        }

    # ------------------------------------------------------------ bb

    def _bb(self) -> dict:
        c = self._cur
        return {'choice': c.choice if c else None, 'seq': self._seq, 'since_ns': c.start_ns if c else None,
                'until_ns': c.until_ns if c else None, 'key': c.key if c else None, **self._last}

    # ------------------------------------------------------------ 적용 조건

    def _applicable(self, choice: str, inp: NavInputs, now: int, starting: bool) -> bool:
        if choice == 'follow_route':
            return inp.route_visible is True
        if choice == 'go_to_marker':
            return inp.marker_seen is True and inp.marker_near_ok
        if choice == 'find_way_up':
            return inp.objective_floor == 'up' or inp.upper_active is True
        if choice == 'turn_back':
            return not starting or (self._hit_ns is not None and now - self._hit_ns <= TURN_RECENT_MS * MS)
        return True

    # ------------------------------------------------------------ 약속 점검

    def _observe(self, cur: _Active, inp: NavInputs, now: int, own: bool, first: bool = False) -> None:
        if _signature(inp) != cur.sig0:
            cur.changed = True
        if cur.obj_id is None and inp.objective_id is not None:
            cur.obj_id = inp.objective_id
            cur.d0 = cur.d1 = None
        m, t = inp.objective_dist_m, inp.objective_dist_t_ns
        if m is not None and t is not None and math.isfinite(m) and inp.objective_id == cur.obj_id:
            if cur.d0 is None:
                cur.d0 = (float(m), t)              # (거리, 그 확정값의 stable_t_ns)
            elif t != cur.d0[1]:                    # 새로 확정된 값만 m1로 인정한다(같은 확정값 재읽기는 모름)
                cur.d1 = (float(m), t)
        floor = inp.objective_floor if inp.objective_floor in FLOORS_KNOWN else None
        if floor is not None:
            prev = cur.f1 or cur.f0
            if cur.f0 is None:
                cur.f0 = (floor, now)
            elif now > cur.f0[1]:
                cur.f1 = (floor, now)
                if prev is not None and prev[0] in ('up', 'down') and floor == 'same':
                    cur.done = True
        if own and not first:
            if inp.moving is not None:
                cur.mv_n += 1
                cur.mv_true += 1 if inp.moving else 0
            if cur.choice == 'turn_back':
                cur.tail.append((now, inp.stuck, inp.blocked, inp.moving))
                while cur.tail and now - cur.tail[0][0] > TURN_TAIL_MS * MS:
                    cur.tail.popleft()

    def _check(self, inp: NavInputs, owner: Optional[str], body_failed: bool, now: int) -> Optional[str]:
        p, cur = self._p, self._cur
        own = owner is None or owner == 'nav'
        if own or owner != 'stuck':
            self._observe(cur, inp, now, own)
        if owner == 'stuck' or inp.stuck:
            return 'stuck'
        if not inp.gameplay or inp.forbidden:
            return 'not_gameplay'
        if inp.combat:
            return 'combat'
        if not own:
            if cur.pre_start is None:
                cur.pre_start = self._last_ns if self._last_ns is not None else now
            if now - cur.pre_start > p.preempt_max_ms * MS:
                return f'preempted:{owner}'
            return None
        if cur.pre_start is not None:               # 남의 가지가 돌려줬다: 마지막 선점 보고 시각까지를 마감에 더한다
            lost = (self._last_ns if self._last_ns is not None else now) - cur.pre_start
            cur.pre_total += lost
            cur.until_ns += lost
            cur.pre_start = None
            cur.inapp_since = None                  # 선점 동안 흐른 거짓 시간은 세지 않는다
        if body_failed:
            return 'leaf_failed'
        if cur.obj_id is not None and inp.objective_id is not None and inp.objective_id != cur.obj_id:
            return 'objective_changed'
        if cur.done:
            return 'done'
        if self._applicable(cur.choice, inp, now, False):
            cur.inapp_since = None
        else:
            if cur.inapp_since is None:
                cur.inapp_since = now
            if now - cur.inapp_since > p.inapplicable_ms * MS:
                return 'inapplicable'
        if now >= cur.until_ns:
            return 'timeout'
        return None

    # ------------------------------------------------------------ 끝

    def _result(self, cur: _Active, reason: str, now: int) -> dict:
        p = self._p
        g = f = extra = None
        if cur.choice == 'wait':
            extra = 0.0 if cur.changed else -1.0
        elif cur.choice == 'turn_back':
            extra = self._turn_term(cur, now)
        else:
            if cur.d0 is not None and cur.d1 is not None:
                m0, m1 = cur.d0[0], cur.d1[0]
                g = _clip(-(m1 - m0) / max(10.0, 0.2 * m0))
            if cur.f0 is not None and cur.f1 is not None:
                a, b = cur.f0[0], cur.f1[0]
                f = 1 if a in ('up', 'down') and b == 'same' else -1 if a == 'same' and b in ('up', 'down') else 0
            if cur.mv_n >= max(1, p.move_min_samples):
                extra = -1.0 if cur.mv_true / cur.mv_n < p.move_min_frac else 0.0
        if reason == 'leaf_failed':                 # 몸통이 못 했다: 가감점 -1(끼임 항이 아니다)
            extra = (extra or 0.0) - 1.0
        goal_delta = -g if g is not None else None
        stuck = reason == 'stuck'                   # 진짜 끼임(bb.stuck)만 stuck
        unknown = g is None and f is None and not stuck and extra is None
        outcome = Outcome(goal_delta=float(goal_delta) if goal_delta is not None else 0.0, floor_delta=int(f or 0),
                          new_place=False, stuck=stuck, extra=float(extra or 0.0))
        reward = None if unknown else float(self._w.reward(outcome))   # 저장소 choice_stats와 같은 식, 클립 없음
        fail = (reward is not None and reward <= p.fail_reward) or reason in FAIL_REASONS
        return {'reward': reward, 'goal_delta': goal_delta, 'floor_delta': f, 'stuck': stuck, 'unknown': unknown,
                'fail': fail, 'outcome': outcome}

    def _turn_term(self, cur: _Active, now: int) -> Optional[float]:
        window = [x for x in cur.tail if now - x[0] <= TURN_TAIL_MS * MS]
        if any(x[1] or x[2] for x in window):
            return TURN_BAD
        samples = [x[3] for x in window if x[3] is not None]
        if not samples:
            return None
        return TURN_OK if sum(1 for x in samples if x) / len(samples) >= self._p.move_min_frac else TURN_BAD

    def _end(self, reason: str, now: int) -> dict:
        cur = self._cur
        self._cur = None
        p = self._p
        ms = (now - cur.start_ns) / 1e6
        pre_ns = cur.pre_total + (now - cur.pre_start if cur.pre_start is not None else 0)
        own_ms = max(0.0, ms - pre_ns / 1e6)
        r = self._result(cur, reason, now)
        recorded = reason in RECORD_REASONS and not r['unknown']   # 사건의 recorded는 저장소에 실제로 남겼는가
        self._pc[cur.choice]['own_ms'] += own_ms
        self._ended += 1
        if own_ms >= p.min_ms(cur.choice):
            self._kept += 1
        if reason != 'timeout':
            self._breaks[reason] = self._breaks.get(reason, 0) + 1
        ok = None
        if reason in RECORD_REASONS:
            self._record(cur, r, now)
            ok = False if r['fail'] else (True if (r['reward'] or 0.0) > 0 else None)
            if r['fail'] and self._pending is None:
                self._pending = (now, cur.choice)
        self._last = {'last': cur.choice, 'last_ok': ok, 'last_goal_delta': r['goal_delta']}
        return {'kind': 'nav_end', 'data': {
            'seq': cur.seq, 'choice': cur.choice, 'key': cur.key, 'reason': reason, 'ms': ms, 'own_ms': own_ms,
            'preempt_ms': pre_ns / 1e6, 'reward': r['reward'], 'goal_delta': r['goal_delta'],
            'floor_delta': r['floor_delta'], 'stuck': r['stuck'], 'recorded': recorded}}

    def _record(self, cur: _Active, r: dict, now: int) -> None:
        info = self._keys[cur.key]
        rs = info.run.setdefault(cur.choice, _RS())
        reward = r['reward'] if r['reward'] is not None else 0.0
        if r['fail'] and rs.last_fail:
            self._same_fail += 1
        rs.n += 1
        rs.last_fail = r['fail']
        if r['fail']:
            rs.fail_ns = now
        if not r['unknown']:                  # '모름'은 평균·전역 되물림에 넣지 않는다(시도 수와 unknown 수로만 센다)
            rs.nk += 1
            rs.total += reward
            g = self._glob.setdefault(cur.choice, [0, 0.0])
            g[0] += 1
            g[1] += reward
        pc = self._pc[cur.choice]
        pc['tried'] += 1
        pc['reward_sum'] += reward
        pc['fails'] += 1 if r['fail'] else 0
        pc['unknown'] += 1 if r['unknown'] else 0
        self._evaluated += 1
        self._unknown += 1 if r['unknown'] else 0
        self._nonzero += 1 if reward != 0.0 else 0
        if self._mem is not None and info.pid is not None and not r['unknown']:   # 실행 사이에는 평가된 결과만 남긴다
            self._mem.record(info.pid, cur.choice, r['outcome'])

    # ------------------------------------------------------------ 시작(고르기)

    def _info(self, key: str) -> _KeyInfo:
        info = self._keys.get(key)
        if info is None:
            pid = self._mem.locate_key(key) if self._mem is not None and isinstance(key, str) and key else None
            xstats = dict(self._mem.choice_stats(pid)) if pid is not None else {}
            info = self._keys[key] = _KeyInfo(pid, xstats)
        return info

    def _eff(self, info: _KeyInfo, choice: str) -> tuple:
        """(n_eff, m_eff)."""
        p = self._p
        rs = info.run.get(choice)
        n_run, nk_run, tot_run = (rs.n, rs.nk, rs.total) if rs is not None else (0, 0, 0.0)
        xs = info.xstats.get(choice)
        n_x, m_x = (X_WEIGHT * min(xs.tried, X_TRIED_CAP), xs.mean_reward) if xs is not None else (0.0, 0.0)
        n0, m0 = p.prior(choice)
        gl = self._glob.get(choice)
        n_g, tot_g = (gl[0], gl[1]) if gl is not None else (0, 0.0)
        wg = min(p.cross_weight * n_g, p.cross_cap) if n_g else 0.0
        n = n_run + n_x + n0 + wg                 # 탐색 보너스용(모름 시도 포함)
        if n <= 0:
            return 0.0, 0.0
        n_mean = nk_run + n_x + n0 + wg           # 평균의 분모(모름 제외)
        m = (tot_run + n_x * m_x + n0 * m0 + (wg * tot_g / n_g if n_g else 0.0)) / n_mean if n_mean > 0 else 0.0
        return n, m

    def _tabu(self, info: _KeyInfo, choice: str, now: int) -> bool:
        rs = info.run.get(choice)
        return rs is not None and rs.last_fail and rs.fail_ns is not None and now - rs.fail_ns < self._p.tabu_ms * MS

    def _start(self, inp: NavInputs, now: int) -> dict:
        p = self._p
        snap = dict(inp.snap) if inp.snap is not None else {}
        snap['nav'] = self._bb()
        key = self._keyer(snap, now)
        info = self._info(key)
        cands = [c for c in CHOICES if self._applicable(c, inp, now, True)]
        eff = {c: self._eff(info, c) for c in cands}
        untried = [c for c in cands if eff[c][0] <= 0]
        score: Optional[float] = None
        forced = False
        if untried:
            choice, why = untried[0], 'untried'
        else:
            ok = [c for c in cands if not self._tabu(info, c, now)]
            forced = not ok
            pool = cands if forced else ok
            total = sum(eff[c][0] for c in cands)
            choice = None
            for c in pool:
                n, m = eff[c]
                s = m + p.ucb_c * math.sqrt(math.log1p(total) / n)
                if score is None or s > score:
                    choice, score = c, s
            why = 'forced' if forced else 'score'
        rs = info.run.get(choice)
        since_fail = (now - rs.fail_ns) / 1e6 if rs is not None and rs.fail_ns is not None else None
        if rs is not None and rs.last_fail:
            self._refail_picks += 1
            self._refail_forced += 1 if forced else 0
        if self._pending is not None and self._pending[1] != choice:
            self._lat.append((now - self._pending[0]) / 1e6)
            self._pending = None
        if self._mem is not None and info.pid is not None:
            self._mem.visit(info.pid)
        self._seq += 1
        cur = _Active(choice=choice, seq=self._seq, key=key, start_ns=now, until_ns=now + int(p.commit(choice) * MS),
                      obj_id=inp.objective_id, sig0=_signature(inp))
        self._cur = cur
        self._observe(cur, inp, now, True, first=True)
        n, m = eff[choice]
        return {'kind': 'nav_start', 'data': {
            'seq': cur.seq, 'choice': choice, 'key': key, 'why': why, 'score': score, 'n': n,
            'mean': m if n > 0 else None, 'since_fail_ms': since_fail}}
