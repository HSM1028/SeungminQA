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
  objective_done(목표가 다음 단계로 바뀜: 성공), done(층 표시 up/down -> same), preempted:<owner>, halt.
  기록(memory.record와 실행 안 통계)은 timeout·done·stuck·inapplicable·leaf_failed·objective_done만 한다. 나머지는 사건·지표(breaks)에만 남는다.
  목표가 바뀐 것을 어떻게 아는가(objective_done): bb['objective']['id']는 mission_monitor가 확정한 목표 id 'quest:<n>'이다
  (runtime/mission_monitor.py 396줄 `quest:{n}`, OCR 흔들림은 모니터가 이미 걸러 확정한 뒤에만 바뀐다). 그래서 id가 문자열 'quest:'로
  시작하고 약속 시작 때의 id와 다르면 즉시 objective_done이다. 그 형식이 아닌 id(문구 등)는 OCR 글자가 흔들릴 수 있으니 바뀐 id가
  OBJ_HOLD_MS(2초) 넘게 연속 유지될 때만 바뀐 것으로 보고, 그 전에는 변화를 무시하고 약속을 이어 간다(원래 id로 돌아오거나 다른 값이면
  세기를 처음부터). 시작 때 id가 None이었다가 값이 생기는 것은 바뀐 것이 아니다. objective_done은 실제 진행 신호라 Outcome.extra=+1이다.
  선점: owner가 None·'nav'면 자기 틱, 'stuck'이면 자기 실패(stuck), 그 밖은 선점 구간이다. 한 구간이 preempt_max_ms 이하로 돌려주면
  그 시간을 약속 마감에 더해 이어 가고, 넘으면 preempted로 끝낸다. 약속이 있는 동안에만 owner로 선점을 센다.
  선점이 마감에 더해 주는 누적 시간은 약속 시간(commit_ms)의 1배까지만이다(짧은 선점 반복으로 약속이 무한정 길어지지 않게):
  넘으면 돌려받은 틱에 preempted:<owner>로 끝낸다(기록 없음).
  선점 중에 quest: 형식(확정된) 목표 id가 시작 id와 달라진 것이 보이면 그 변화는 이 선택지의 성과가 아니므로 즉시 preempted:<owner>로
  끝낸다(objective_done +1을 주지 않고 기록 없음). quest: 형식이 아닌 id는 위 OBJ_HOLD_MS 규칙을 그대로 따른다.
  선점이 있었던 약속은 선점 때 이미 켜져 있던 stuck을 돌려받은 첫 틱에 이 선택지의 실패로 세지 않는다: 돌려받은 뒤 자기 틱에서
  stuck이 새로 올라가거나(False -> True) 이어받은 stuck이 STUCK_HOLD_MS(1초) 이상 이어질 때만 실패다. 선점이 없었던 약속은 자기 틱의
  stuck이 곧바로 실패다.
  소유 확인이 stuck 판정보다 먼저다: 남의 가지가 쥔 틱의 stuck은 이 선택지의 실패가 아니다(owner=='stuck'만 자기 실패). 선점 구간에는
  관측(_observe)도 멈춘다: 거리 d1·층 f1·바뀜 changed·moving 표본·turn_back 꼬리가 남의 행동으로 갱신되지 않는다.
  새 약속은 owner가 None·'nav'이고 gameplay·금지 화면 아님·전투 아님·stuck 아님일 때만 시작한다(약속이 끝난 같은 틱의 재시작도 같다).
  남의 가지가 쥐고 있으면(owner가 그 밖의 이름) 시작을 미루고 keyer·memory·visit을 부르지 않는다. 약속이 없을 때 아무도 안 쥐면 배선이 None을 넘겨야 한다.

고르기: 점수 = m_eff + ucb_c * sqrt(ln(1 + sum(n_eff)) / n_eff), n_eff = n_run + n_x + n0 + n_cross.
  n_run·평균은 이번 실행의 (키, 선택지) 통계, n_x = 0.5 * min(tried, 5)는 이전 실행(memory.choice_stats, 키마다 실행당 한 번만 읽어 캐시),
  n0는 카드 사전값 priors(가짜 시도), n_cross는 이번 실행에서 그 선택지가 모든 키에 걸쳐 낸 결과의 평균을 min(weight * n, cap) 무게로 섞은 것이다.
  안 해 본 것: 이번 실행의 실제 시도(모든 키의 합, 모름 시도도 시도로 센다)와 실행 사이 기록(memory.choice_stats의 tried, 해당 키)이
  둘 다 0인 선택지다. 적용 조건이 참인 안 해 본 것이 있으면 사전값 평균(m0)이 높은 순서(동률이면 CHOICES 순서)로 한 번씩 먼저 해 본다.
  한 번이라도 해 본 선택지는 새 키에서도 안 해 본 것이 아니고 전역 되물림으로 점수를 받는다(정의가 키별이 아니라 실행 전체다).
  점수 식의 n_eff가 0인데 해 본 선택지(사전값 없음, 모름만 냈다)는 점수에서만 n=1로 센다(0으로 나누지 않는다).
  금기: 같은 키에서 방금 실패한 선택지는 tabu_ms 동안 안 고른다. 다른 후보가 없을 때만 강제로 고르고 센다.
  기본 keyer는 NavParams.key(카드 mission.nav.key)를 KeyParams.from_spec으로 만든 설정을 쓴다. 기본 필드는 r v d s라 실패 직후에도
  키가 그대로여서 금기와 같은 실패 반복 지표가 켜진다(t·p는 필드 목록으로 켤 수 있다).
  '모름' 약속은 실패 연속(last_fail)을 끊지도 잇지도 않는다(직전 값 유지). same_fail_repeats도 모름에서는 건드리지 않는다.
  후보 적용 조건: follow_route는 route_visible, go_to_marker는 marker_seen(과 marker_near_ok), find_way_up은 objective_floor 'up'이나 upper_active,
  explore_unvisited·wait는 늘, turn_back은 최근 5초 안에 stuck 또는 blocked가 한 번이라도 참이었을 때(약속 중에는 이 조건을 다시 보지 않는다).

보상 접기: Outcome(goal_delta, floor_delta, new_place=False, stuck, extra)를 만들어 RewardWeights.reward(outcome) 하나로 센다
  (저장소 choice_stats와 같은 식이고 Navigator 안에 식 복사본이 없다). 실행 안 통계도 클립 없이 같은 값을 쓴다 -> 저장소 평균과 일치한다.
  가중치는 하나만 쓴다: memory가 있고 memory.weights 속성이 있으면 그것을 쓰고, 인자 weights가 그것과 다르면 생성 때 ValueError다
  (memory.weights가 없으면 인자 weights, 그것도 없으면 params.weights).
  g = clip(-(m1 - m0) / max(10, 0.2 * m0), -1, 1)(같은 목표 id에서 서로 다른 stable_t_ns로 새로 확정된 신선한 거리 둘이 있을 때만, 아니면 None. 같은 확정값 재읽기는 모름이다. 약속 끝의 확정값은 끝나기 전 DIST_FRESH_MS(5초) 안에 새로 확정된 것, 즉 stable_t_ns가 끝 시각-5초 이상일 때만 쓴다), goal_delta = -g.
  f = up/down -> same이면 +1(목표 층 쪽), same -> up/down이면 -1, 그 밖에 둘 다 알면 0, 모르면 None. stuck은 사유가 stuck(bb.stuck)일 때만 True.
  leaf_failed(몸통 실패)는 extra -1이다. None 항은 0으로 센다. 모든 항이 None이면 '모름'(R=None, 실패 아님).
  실패 판정은 R <= fail_reward(-0.1)이거나 사유가 stuck·leaf_failed이다.
  보상 퇴화 방지(12-06): 거리·층 신호는 D60 표본에서 드물어 결과 대부분이 '모름'이었고 제자리에서 도는 것도 안 걸러졌다. 그래서
  (1) 이동 의도 선택지(follow_route, go_to_marker, find_way_up, explore_unvisited)는 약속 구간의 moving 표본(None 제외) 중 True 비율이
      move_min_frac 미만이고 표본이 move_min_samples 이상이면 mv = -1(움직이지 못함). 표본이 모자라면 mv = None, 충분하고 괜찮으면 0.
      moving은 NavInputs가 낸다: 이동 키가 눌린 채 화면 변화(self_motion, 없으면 motion)가 motion_ok 넘고 시점 회전(look_recent)이 아닐 때만 True.
      시점 회전은 이동으로 세지 않는다(StuckMonitor의 look_grace_ms 400과 같은 취지). v1 progress(self_motion)가 제자리에서 시점만 돌아도
      '진행'으로 세던 알려진 결함을 피하려는 것이다(metrics/continuity.py의 주석). 회전 중 표본은 False로 센다.
  (2) wait: 약속 동안 prompt_ready가 켜지거나 화면 상태(gameplay)가 바뀌거나 확정된 목표 id가 바뀌면 0(중립), 아니면 R = -1.
      route_visible·marker_seen 깜박임과 거리가 낡아 None이 되는 것은 변화로 세지 않는다(신호 흔들림으로 벌을 피하지 못하게).
      확정된 목표 id 변화는 위 objective_done으로 약속이 끝나며 진행 신호(+1)로 센다. 아무 일도 안 일어난 기다림을 보상하지 않는다.
  (3) turn_back은 독립 선택지로 두되 적용 조건을 위처럼 좁히고 자기 결과를 따로 정의한다: 약속이 끝나기 직전 3초 동안 stuck·blocked가 모두
      거짓이고 moving 표본 가운데 True 비율이 move_min_frac 이상이면 0(중립: 실제 진행 신호가 없어 양수를 주지 않는다), 그 구간에
      stuck·blocked가 있었거나 움직이지 못했으면 -1.
      그 구간에 moving 표본이 하나도 없고 stuck·blocked도 없으면 None(모름: 신호가 없는 것을 실패로 세지 않는다). g·f는 turn_back에 쓰지 않는다.
      각 약속의 m0·f0는 그 약속을 시작한 틱의 값이라 다음 선택의 결과에 묻어가지 않는다.
  mv·wait·turn_back 가감점과 leaf_failed -1은 Outcome.extra로 넣는다. 어떤 선택지도 실제 진행 신호(거리·층·목표 달성) 없이 양수를 받지 않는다.
  한 약속의 (extra + stuck 항) 합은 min(-1, stuck 항) 아래로 내려가지 않게 자른다(stuck -1과 꼬리 -1이 겹쳐 -2가 되지 않는다. stuck 가중치를
  1보다 크게 준 카드는 stuck 항 자체는 그대로 둔다). 자르는 것은 음수 가감점뿐이라 extra는 진행 신호 말고는 양수가 되지 않는다.
  objective_done은 extra = +1로 고정한다(진행 신호가 mv·wait·turn_back 꼬리를 덮는다. g·f는 그대로 더해진다).
  모름은 저장소에 기록하지 않고 실행 안에서는 시도 수 n에만 센다(평균 분모 nk·전역 되물림에는 넣지 않는다). R은 [-1, 1]을 넘을 수 있다
  (예: 거리 +1과 층 +1).

타당성 지표(summary): unknown_ratio = '모름'으로 끝난 평가 약속 수 / 평가 약속 수(평가 0건이면 None), nonzero_reward_commits = R != 0인 약속 수,
evaluated_commits. commit_kept_ratio_nav는 commit_kept_ratio에서 외부 사유(combat, not_gameplay, halt, preempted:*, objective_done)로 끝난 것을
뺀 비율이다. switch_latency_nav_ms는 switch_latency_ms에서 nav가 조작을 쥐지 않은 시간(약속이 없어 새 약속을 미룬 틱 사이 간격: 선점·끼임·전투·
비게임플레이 대기)을 뺀 값이다(n, p50, max, recent).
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

RECORD_REASONS = ('timeout', 'done', 'stuck', 'inapplicable', 'leaf_failed', 'objective_done')
FAIL_REASONS = ('stuck', 'leaf_failed')
EXTERNAL_REASONS = ('combat', 'not_gameplay', 'halt', 'objective_done')   # preempted:*도 외부 사유(commit_kept_ratio_nav에서 뺀다)
QUEST_ID_PREFIX = 'quest:'    # mission_monitor가 확정한 목표 id 형식
OBJ_HOLD_MS = 2000            # quest: 형식이 아닌 id는 이만큼 연속 유지돼야 바뀐 것으로 본다
STUCK_HOLD_MS = 1000          # 선점에서 돌려받은 뒤 이어받은 stuck이 이만큼 이어져야 이 선택지의 실패로 센다
OBJ_DONE_EXTRA = 1.0          # objective_done의 Outcome.extra(실제 진행 신호)
FLOORS_KNOWN = ('up', 'down', 'same')
DIST_FRESH_MS = 5000          # 확정 거리가 이보다 낡으면 None(약속 끝의 확정값도 끝나기 전 이 안에 확정돼야 쓴다)
TURN_RECENT_MS = 5000         # turn_back 적용: 이 안에 stuck 또는 blocked가 참이었다
TURN_TAIL_MS = 3000           # turn_back 결과를 보는 약속 끝 직전 구간
TURN_OK = 0.0                 # 진행 신호 없이는 양수를 주지 않는다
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
            try:
                KeyParams.from_spec(key)
                kw['key'] = dict(key)
            except ValueError:                  # 틀린 키 설정은 기본값(문제 목록은 check)
                pass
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
        if 'key' in spec:
            if not isinstance(spec['key'], Mapping):
                out.append('mission.nav.key: 객체가 아니다')
            else:
                try:
                    KeyParams.from_spec(spec['key'])
                except ValueError as e:
                    out.append(str(e))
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


def _plain(v: Any) -> bool:
    """수로 바꿀 수 있는 값인가: bool(numpy bool 포함)·문자열은 아니다."""
    return not isinstance(v, (bool, str, bytes)) and not type(v).__name__.startswith('bool')


def _to_float(v: Any) -> Optional[float]:
    """numpy 수처럼 int가 아닌 수도 float()로 바꿔 받는다. bool·문자열·NaN·무한은 None."""
    if not _plain(v):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError, OverflowError):
        return None
    return f if math.isfinite(f) else None


def _to_int(v: Any) -> Optional[int]:
    """numpy 정수처럼 int가 아닌 수도 int()로 바꿔 받는다. bool·문자열·NaN·무한은 None."""
    if not _plain(v):
        return None
    try:
        return int(v)
    except (TypeError, ValueError, OverflowError):
        return None


def _fresh_dist(snap: Mapping[str, Any], now_ns: int) -> tuple:
    """(확정 거리 m, stable_t_ns). 없거나 낡았으면 (None, None)."""
    dist = snap.get('objective_dist')
    if not isinstance(dist, Mapping):
        return None, None
    m, t = _to_float(dist.get('stable_m')), _to_int(dist.get('stable_t_ns'))
    if m is None or t is None or not 0 <= (now_ns - t) / 1e6 <= DIST_FRESH_MS:
        return None, None
    return m, t


def read_inputs(snap: Mapping[str, Any], now_ns: int, *, prompt_ready: bool = False, look_recent: bool = False,
                moving_keys_active: Optional[bool] = None, motion_ok: float = 0.03,
                near_m: Optional[float] = None) -> NavInputs:
    """블랙보드 snapshot(runtime/agent.py:367)에서 읽기만 한다. 없는 값은 None.
    경로: belief.state_class, forbidden, obs.signals(combat, route_visible, marker_seen, objective_floor, objective_close, self_motion|motion),
    stuck, blocked, objective{id|text}, objective_dist{stable_m, stable_t_ns}, upper_escape{active}.
    moving_keys_active: 이동 키를 누르는 중인가(배선이 actuator에서). False면 moving=None, None(모름)이면 거르지 않는다.
    near_m: 카드 mission.marker.near_m(있으면 objective_close 참이거나 확정 거리가 near_m 이하일 때만 marker_near_ok)."""
    now_ns = int(now_ns)                         # numpy 정수도 Python int로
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
    pre_seen: bool = False                  # 남의 가지가 쥔 틱이 한 번이라도 있었다
    pre_owner: Optional[str] = None         # 마지막으로 쥐었던 남의 가지 이름(preempted:<owner>에 쓴다)
    stuck_prev: bool = False                # 직전 자기 틱의 stuck
    stuck_since: Optional[int] = None       # 지금 이어지는 자기 틱 stuck 구간의 시작 시각
    inapp_since: Optional[int] = None
    f0: Optional[tuple] = None
    f1: Optional[tuple] = None
    d0: Optional[tuple] = None
    d1: Optional[tuple] = None
    mv_n: int = 0
    mv_true: int = 0
    changed: bool = False
    done: bool = False
    obj_cand: Optional[tuple] = None        # (바뀐 것처럼 보이는 quest: 형식이 아닌 id, 처음 본 시각)
    tail: deque = field(default_factory=deque)


def _signature(inp: NavInputs) -> tuple:
    """wait가 '일이 일어났다'고 보는 신호만: (prompt_ready, gameplay). route_visible·marker_seen·거리는 흔들리므로 뺐다."""
    return (inp.prompt_ready, inp.gameplay)


class Navigator:
    def __init__(self, params: NavParams, memory: Optional[PlaceMemory] = None,
                 keyer: Optional[Callable[[Mapping, int], str]] = None, weights: Optional[RewardWeights] = None) -> None:
        self._p = params
        self._mem = memory
        if keyer is None:                           # 기본 keyer는 카드 mission.nav.key 설정을 쓴다(틀리면 ValueError)
            key_params = KeyParams.from_spec(params.key)
            keyer = lambda snap, now_ns: situation_key(snap, now_ns, key_params)
        self._keyer = keyer
        mem_w = getattr(memory, 'weights', None) if memory is not None else None
        if mem_w is not None:                       # 저장소와 같은 가중치만 쓴다(따로 주입되면 평균이 어긋난다)
            if weights is not None and weights != mem_w:
                raise ValueError('navigator: weights 인자가 memory.weights와 다르다')
            self._w = mem_w
        else:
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
        self._ended_nav = 0                         # 외부 사유(EXTERNAL_REASONS, preempted:*)를 뺀 약속 수
        self._kept_nav = 0
        self._refail_picks = 0
        self._refail_forced = 0
        self._same_fail = 0
        self._lat: list = []
        self._lat_nav: list = []                    # _lat에서 nav가 조작을 쥐지 않은 시간을 뺀 값
        self._pending: Optional[tuple] = None       # (실패 종료 시각 ns, 선택지)
        self._pend_defer = 0                        # pending 동안 약속이 없어 새 약속을 미룬 시간(ns)
        self._evaluated = 0
        self._unknown = 0
        self._nonzero = 0

    # ------------------------------------------------------------ 공개

    def update(self, inp: NavInputs, owner: Optional[str], body_failed: bool = False) -> NavCommand:
        now = inp.now_ns
        events: list = []
        if self._cur is None and self._pending is not None and self._last_ns is not None:
            self._pend_defer += max(0, now - self._last_ns)     # 약속이 없던 구간: nav가 조작을 쥐지 않았다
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
        lat_nav = sorted(self._lat_nav)
        n_nav = len(lat_nav)
        per = {}
        for c, d in self._pc.items():
            per[c] = {'tried': d['tried'], 'mean_reward': d['reward_sum'] / (d['tried'] - d['unknown']) if d['tried'] > d['unknown'] else None,   # 모름은 평균에서 뺀다
                      'fails': d['fails'], 'unknown': d['unknown'], 'own_ms': d['own_ms']}
        return {
            'refail_picks': self._refail_picks, 'refail_forced': self._refail_forced, 'same_fail_repeats': self._same_fail,
            'switch_latency_ms': {'n': n, 'p50': lat[n // 2] if n else None, 'max': lat[-1] if n else None,
                                  'recent': list(self._lat[-LATENCY_RECENT:]), 'pending': 1 if self._pending is not None else 0},
            'switch_latency_nav_ms': {'n': n_nav, 'p50': lat_nav[n_nav // 2] if n_nav else None,
                                      'max': lat_nav[-1] if n_nav else None, 'recent': list(self._lat_nav[-LATENCY_RECENT:])},
            'commit_kept_ratio': self._kept / self._ended if self._ended else None,
            'commit_kept_ratio_nav': self._kept_nav / self._ended_nav if self._ended_nav else None,
            'breaks': dict(self._breaks), 'per_choice': per, 'keys_seen': len(self._keys),
            'unknown_ratio': self._unknown / self._evaluated if self._evaluated else None,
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

    def _observe(self, cur: _Active, inp: NavInputs, now: int, first: bool = False) -> None:
        """자기 틱에만 부른다(선점 구간에는 부르지 않아 남의 행동이 이 선택지의 관측에 섞이지 않는다)."""
        sig = _signature(inp)
        if (sig[0] and not cur.sig0[0]) or sig[1] != cur.sig0[1]:     # prompt_ready가 켜짐, 화면 상태 변화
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
        if not first:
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
        returned = own and cur.pre_start is not None    # 남의 가지가 막 돌려준 첫 자기 틱
        if own:
            self._observe(cur, inp, now)
        if owner == 'stuck' or (own and self._own_stuck(cur, inp, now, returned)):   # 남의 가지가 쥔 틱의 stuck은 이 선택지의 실패가 아니다
            return 'stuck'
        if not inp.gameplay or inp.forbidden:
            return 'not_gameplay'
        if inp.combat:
            return 'combat'
        if not own:
            if cur.pre_start is None:
                cur.pre_start = self._last_ns if self._last_ns is not None else now
            cur.pre_seen = True
            cur.pre_owner = owner
            if now - cur.pre_start > p.preempt_max_ms * MS:
                return f'preempted:{owner}'
            if (cur.obj_id is not None and isinstance(inp.objective_id, str) and inp.objective_id.startswith(QUEST_ID_PREFIX)
                    and inp.objective_id != cur.obj_id):    # 선점 중 확정 목표가 바뀌었다: 이 선택지의 성과가 아니다
                return f'preempted:{owner}'
            return None
        if cur.pre_start is not None:               # 남의 가지가 돌려줬다: 마지막 선점 보고 시각까지를 마감에 더한다
            lost = (self._last_ns if self._last_ns is not None else now) - cur.pre_start
            cur.pre_total += lost
            cur.until_ns += lost
            cur.pre_start = None
            cur.inapp_since = None                  # 선점 동안 흐른 거짓 시간은 세지 않는다
            cur.obj_cand = None                     # 선점 동안 못 본 id의 유지 시간은 세지 않는다
            if cur.pre_total > p.commit(cur.choice) * MS:   # 짧은 선점 반복으로 약속이 무한정 길어지지 않게: 연장은 약속 시간의 1배까지
                return f'preempted:{cur.pre_owner}'
        if body_failed:
            return 'leaf_failed'
        if cur.obj_id is not None and inp.objective_id is not None and inp.objective_id != cur.obj_id:
            if self._objective_moved(cur, inp.objective_id, now):
                return 'objective_done'
        else:
            cur.obj_cand = None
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

    @staticmethod
    def _own_stuck(cur: _Active, inp: NavInputs, now: int, returned: bool) -> bool:
        """자기 틱의 stuck이 이 선택지의 실패인가(매 자기 틱에 부른다). 선점이 없었던 약속은 stuck이면 곧바로 실패다.
        선점이 있었던 약속은 선점 때 이미 켜져 있던 stuck을 이어받은 것을 실패로 세지 않는다: 돌려받은 뒤 새로 올라가거나
        (False -> True) 이어받은 stuck이 STUCK_HOLD_MS 이상 이어질 때만 실패다."""
        prev = cur.stuck_prev
        cur.stuck_prev = inp.stuck
        if not inp.stuck:
            cur.stuck_since = None
            return False
        if not cur.pre_seen:
            return True
        if returned or not prev:                    # 돌려받은 첫 틱(이어받음) 또는 새로 올라감
            cur.stuck_since = now
            return not returned
        return cur.stuck_since is not None and now - cur.stuck_since >= STUCK_HOLD_MS * MS

    @staticmethod
    def _objective_moved(cur: _Active, oid: Any, now: int) -> bool:
        """약속 시작 id와 다른 id를 봤다. quest: 형식은 모니터가 확정한 id라 즉시, 그 밖은 OBJ_HOLD_MS 넘게 연속 유지돼야 한다."""
        if isinstance(oid, str) and oid.startswith(QUEST_ID_PREFIX):
            return True
        if cur.obj_cand is None or cur.obj_cand[0] != oid:
            cur.obj_cand = (oid, now)
            return False
        return now - cur.obj_cand[1] >= OBJ_HOLD_MS * MS

    # ------------------------------------------------------------ 끝

    def _result(self, cur: _Active, reason: str, now: int) -> dict:
        p = self._p
        g = f = tail = None
        if cur.choice == 'wait':
            tail = 0.0 if cur.changed else -1.0
        elif cur.choice == 'turn_back':
            tail = self._turn_term(cur, now)
        else:
            if cur.d0 is not None and cur.d1 is not None and cur.d1[1] >= now - DIST_FRESH_MS * MS:   # 끝값이 낡았으면 모름
                m0, m1 = cur.d0[0], cur.d1[0]
                g = _clip(-(m1 - m0) / max(10.0, 0.2 * m0))
            if cur.f0 is not None and cur.f1 is not None:
                a, b = cur.f0[0], cur.f1[0]
                f = 1 if a in ('up', 'down') and b == 'same' else -1 if a == 'same' and b in ('up', 'down') else 0
            if cur.mv_n >= max(1, p.move_min_samples):
                tail = -1.0 if cur.mv_true / cur.mv_n < p.move_min_frac else 0.0
        goal_delta = -g if g is not None else None
        stuck = reason == 'stuck'                   # 진짜 끼임(bb.stuck)만 stuck
        leaf = reason == 'leaf_failed'              # 몸통이 못 했다: 가감점 -1(끼임 항이 아니다)
        done = reason == 'objective_done'
        if done:                                    # 실제 진행 신호: 꼬리 가감점을 덮는다
            extra = OBJ_DONE_EXTRA
        elif tail is None and not leaf:
            extra = None
        else:
            neg = (tail if tail is not None and tail < 0 else 0.0) + (-1.0 if leaf else 0.0)
            stuck_term = -self._w.stuck if stuck else 0.0
            # (extra + stuck 항)이 min(-1, stuck 항) 아래로 내려가지 않게: stuck -1과 꼬리 -1이 겹쳐 -2가 되지 않는다
            extra = max(neg, min(-1.0, stuck_term) - stuck_term)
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
        if reason not in EXTERNAL_REASONS and not reason.startswith('preempted:'):
            self._ended_nav += 1
            if own_ms >= p.min_ms(cur.choice):
                self._kept_nav += 1
        if reason != 'timeout':
            self._breaks[reason] = self._breaks.get(reason, 0) + 1
        ok = None
        if reason in RECORD_REASONS:
            self._record(cur, r, now)
            ok = False if r['fail'] else (True if (r['reward'] or 0.0) > 0 else None)
            if r['fail'] and self._pending is None:
                self._pending = (now, cur.choice)
                self._pend_defer = 0
        self._last = {'last': cur.choice, 'last_ok': ok, 'last_goal_delta': r['goal_delta']}
        return {'kind': 'nav_end', 'data': {
            'seq': cur.seq, 'choice': cur.choice, 'key': cur.key, 'reason': reason, 'ms': ms, 'own_ms': own_ms,
            'preempt_ms': pre_ns / 1e6, 'reward': r['reward'], 'goal_delta': r['goal_delta'],
            'floor_delta': r['floor_delta'], 'stuck': r['stuck'], 'recorded': recorded}}

    def _record(self, cur: _Active, r: dict, now: int) -> None:
        info = self._keys[cur.key]
        rs = info.run.setdefault(cur.choice, _RS())
        reward = r['reward'] if r['reward'] is not None else 0.0
        rs.n += 1
        if not r['unknown']:                  # '모름'은 평균·전역 되물림·실패 연속에 넣지 않는다(시도 수와 unknown 수로만 센다)
            if r['fail'] and rs.last_fail:
                self._same_fail += 1
            rs.last_fail = r['fail']
            if r['fail']:
                rs.fail_ns = now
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

    def _untried(self, info: _KeyInfo, choice: str) -> bool:
        """안 해 본 것: 이번 실행의 실제 시도(모든 키, 모름 포함)와 실행 사이 기록(해당 키의 tried)이 둘 다 0."""
        xs = info.xstats.get(choice)
        return self._pc[choice]['tried'] == 0 and not (xs is not None and xs.tried > 0)

    def _start(self, inp: NavInputs, now: int) -> dict:
        p = self._p
        snap = dict(inp.snap) if inp.snap is not None else {}
        snap['nav'] = self._bb()
        key = self._keyer(snap, now)
        info = self._info(key)
        cands = [c for c in CHOICES if self._applicable(c, inp, now, True)]
        eff = {c: self._eff(info, c) for c in cands}
        untried = [c for c in cands if self._untried(info, c)]
        score: Optional[float] = None
        forced = False
        if untried:                                 # 사전값 평균이 높은 순(동률은 CHOICES 순서)으로 한 번씩
            choice, why = max(untried, key=lambda c: (p.prior(c)[1], -CHOICES.index(c))), 'untried'
        else:
            ok = [c for c in cands if not self._tabu(info, c, now)]
            forced = not ok
            pool = cands if forced else ok
            total = sum(eff[c][0] for c in cands)
            choice = None
            for c in pool:
                n, m = eff[c]
                s = m + p.ucb_c * math.sqrt(math.log1p(total) / (n if n > 0 else 1.0))   # 해 봤지만 정보 0이면 n=1로(0 나눗셈 방지)
                if score is None or s > score:
                    choice, score = c, s
            why = 'forced' if forced else 'score'
        rs = info.run.get(choice)
        since_fail = (now - rs.fail_ns) / 1e6 if rs is not None and rs.fail_ns is not None else None
        if rs is not None and rs.last_fail:
            self._refail_picks += 1
            self._refail_forced += 1 if forced else 0
        if self._pending is not None and self._pending[1] != choice:
            total_ms = (now - self._pending[0]) / 1e6
            self._lat.append(total_ms)
            self._lat_nav.append(max(0.0, total_ms - self._pend_defer / 1e6))
            self._pending = None
        if self._mem is not None and info.pid is not None:
            self._mem.visit(info.pid)
        self._seq += 1
        cur = _Active(choice=choice, seq=self._seq, key=key, start_ns=now, until_ns=now + int(p.commit(choice) * MS),
                      obj_id=inp.objective_id, sig0=_signature(inp))
        self._cur = cur
        self._observe(cur, inp, now, first=True)
        n, m = eff[choice]
        return {'kind': 'nav_start', 'data': {
            'seq': cur.seq, 'choice': choice, 'key': key, 'why': why, 'score': score, 'n': n,
            'mean': m if n > 0 else None, 'since_fail_ms': since_fail}}
