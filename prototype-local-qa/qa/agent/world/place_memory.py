"""장소 기억 저장소: (장소 id, 선택지 이름) -> 결과를 실행 사이에 쌓는다.

explore_memory는 시작 자세 기준 추정 좌표 칸이라 사이버펑크(좌표 없음, 시작 자세 불명)에서 못 쓴다.
여기서는 장면 서술자로 "장소 id"를 얻고, 그 id 위에 선택 결과를 쌓는다. 좌표·미션별 지식은 담지 않는다.

흐름(틱 스레드, 모델을 부르지 않는다):
  place_id = memory.locate(vec)            # place_vec(노름 1, float32 (D,)) -> 장소 id. 가까운 장소가 없으면 새 장소를 만든다
  memory.visit(place_id)                   # 장소 방문 한 번
  memory.record(place_id, 'stairs_up', Outcome(goal_delta=-12.0, floor_delta=1, new_place=True))
  stats = memory.choice_stats(place_id)    # {'stairs_up': ChoiceStats(tried, mean_reward, ...)}
  memory.save(path) / PlaceStore.load(path, game, map_key, weights)

키 계산(locate)은 PlaceKeyer로 갈아 끼울 수 있다(실험 ①에서 후보를 비교한다).
문서(JSON): {'version', 'game', 'map_key', 'source', 'keyer': {'name', 'params': {'tau'}, 'centroids': {id: {'sum': [float], 'n': int}}},
            'places': {id: {'visits': int, 'choices': {name: {'tried', 'goal_delta_sum', 'floor_delta_sum', 'floor_changed', 'new_place', 'stuck', 'extra_sum'?}}}}}
보상은 저장하지 않고 원자료(합)만 저장한다(extra_sum은 없으면 0이라 옛 문서도 읽힌다). 보상 가중치는 호출자가 정한다(RewardWeights, 코어가 정하지 않는다).

기본 키 CosineKeyer(코사인 + 최근접 중심 군집)는 실험 ① 기준을 통과하지 못했다(artifacts/scratch-20261206/nav1/nav_place_exp1.md:
DINOv2 tau 0.82 재방문 0.79·합쳐짐 0.26, 축소 썸네일 재방문 0.25). 그래서 키는 PlaceKeyer로 갈아 끼울 수 있게 두었고, 이 구현은 "미통과 기본값"이다.
중심 = 들어온 단위 벡터들의 합(sum)을 정규화한 것이다(place_key_eval.cluster_online과 같은 규칙, 시험으로 id 열이 같음을 확인).
불투명 키: HUD 신호 서명 같은 문자열은 locate_key(key)로 장소 id 'k:<key>'를 얻는다(군집 id 'p<N>'과 섞이지 않는다).
런타임 기본 경로는 불투명 키(locate_key)다. 겉모습 키(CosineKeyer)는 실험 ① 미통과, 런타임 기본 아님이며 keyer를 주입할 때만 쓴다.
키 갈아 끼우기: PlaceStore.load는 지금 CosineKeyer 문서만 읽는다(다른 키 구현이 생기면 load에 키 복원 인자를 추가해야 한다).
형식과 오류 처리는 world/explore_memory.py를 따른다(임시 파일에 쓰고 바꿔 넣기, 틀리면 ValueError).
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Protocol, Sequence

import numpy as np

PLACE_VERSION = 1


@dataclass(frozen=True)
class Outcome:
    """선택 한 번의 결과.
    goal_delta: 목표 거리 변화(음수면 가까워짐, 단위는 호출자가 정한 값이고 없으면 0.0).
    floor_delta: 목표 층 쪽으로 가까워지면 +1, 멀어지면 -1, 변화 없으면 0(물리적 위 방향이 아니다. 목표가 위층이면 위로 가는 것과 같다).
    new_place: 그 선택 뒤 처음 보는 장소에 닿았다.
    stuck: 선택했는데 장면이 안 바뀌었다(끼임).
    extra: 호출자가 직접 주는 가감점(예: 움직이지 못함 -1, 돌아서기 성공 +0.5). 보상에 그대로 더하고 저장소에 합으로 남는다."""
    goal_delta: float = 0.0
    floor_delta: int = 0
    new_place: bool = False
    stuck: bool = False
    extra: float = 0.0


@dataclass(frozen=True)
class ChoiceStats:
    """한 장소에서 한 선택지의 누적. mean_reward는 RewardWeights로 센 보상의 평균."""
    tried: int
    mean_reward: float
    floor_changed: int
    new_place: int
    stuck: int
    mean_goal_delta: float = 0.0


class PlaceKeyer(Protocol):
    """장면 서술자 -> 장소 id. 빠르고 모델을 부르지 않는다(벡터 비교만). 상태(군집 중심)는 PlaceMemory가 문서에 담는다."""

    name: str

    def locate(self, vec: Sequence[float], *, create: bool = True) -> Optional[str]:
        """가장 가까운 장소 id. 문턱 안에 없으면 create이면 새 id를 만들어 돌려주고 아니면 None. create=False는 상태를 바꾸지 않는다."""
        ...

    def export(self) -> dict:
        """저장용 {'name', 'params', 'centroids': {id: {'sum': [float], 'n': int}}}."""
        ...


class PlaceMemory(Protocol):
    """실행 사이에 이어 쌓는 장소 기억. 틱 스레드만 만진다(잠금 없음)."""

    def locate(self, vec: Sequence[float], *, create: bool = True) -> Optional[str]: ...

    def locate_key(self, key: str) -> str:
        """불투명 키 문자열 -> 장소 id('k:<key>'). 없으면 만든다. 빈 문자열은 ValueError."""
        ...

    def visit(self, place_id: str) -> None:
        """장소 방문 한 번. 모르는 id면 ValueError."""
        ...

    def record(self, place_id: str, choice: str, outcome: Outcome) -> None:
        """(장소, 선택지) 결과 한 건을 쌓는다. 모르는 id나 빈 선택지 이름이면 ValueError."""
        ...

    def visits(self, place_id: str) -> int: ...

    def choice_stats(self, place_id: str) -> Mapping[str, ChoiceStats]:
        """그 장소의 선택지별 통계. 기록이 없으면 빈 매핑."""
        ...

    def place_count(self) -> int: ...

    def to_doc(self) -> dict: ...

    def save(self, path: Any) -> None: ...


# ------------------------------------------------------------------ 구현

@dataclass(frozen=True)
class RewardWeights:
    """보상 = -goal * goal_delta + floor * floor_delta + new_place * (새 장소) - stuck * (끼임) + extra. 값은 호출자가 정한다(기본값 없음).
    reward(outcome)이 이 식의 유일한 구현이다(저장소 choice_stats가 쓰고, Navigator도 실행 안 통계에 같은 함수를 쓰도록 요청받았다)."""
    goal: float
    floor: float
    new_place: float
    stuck: float

    def __post_init__(self) -> None:
        for k in ('goal', 'floor', 'new_place', 'stuck'):
            if not _finite(getattr(self, k)):
                raise ValueError(f'place_memory: 보상 가중치 {k}가 유한한 수가 아니다')

    def total(self, goal_delta: float, floor_delta: float, new_place: float, stuck: float, extra: float) -> float:
        """합(또는 한 건)으로 센 보상. 식이 선형이라 한 건에도, 여러 건의 합에도 쓴다."""
        return (-self.goal * goal_delta + self.floor * floor_delta + self.new_place * new_place
                - self.stuck * stuck + extra)

    def reward(self, outcome: 'Outcome') -> float:
        _check_outcome(outcome)
        return self.total(outcome.goal_delta, outcome.floor_delta, int(bool(outcome.new_place)), int(bool(outcome.stuck)),
                          outcome.extra)


def _finite(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _count(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0


def _check_outcome(o: Outcome) -> None:
    """goal_delta·extra는 유한한 Python 수(numpy 값은 float()로 바꿔 넘긴다), floor_delta는 int. 아니면 ValueError."""
    if not _finite(o.goal_delta) or not isinstance(o.floor_delta, int) or not _finite(o.extra):
        raise ValueError('place_memory: Outcome 값이 틀리다')


_OPAQUE = 'k:'
_CHOICE_COUNTS = ('tried', 'floor_changed', 'new_place', 'stuck')


class CosineKeyer:
    """코사인 유사도 >= tau인 가장 가까운 중심의 id, 없으면 새 id('p0', 'p1', ...). 중심은 들어온 벡터로 정규화 평균이 된다.
    vec은 노름 1(place_vec)이어야 하고 길이(D)는 처음 들어온 벡터가 정한다. 틱 스레드 전용."""
    name = 'cosine_online'

    def __init__(self, tau: float, centroids: Optional[Mapping[str, Mapping]] = None) -> None:
        if not _finite(tau) or not -1.0 <= tau <= 1.0:
            raise ValueError('place_memory: tau는 -1..1의 유한수여야 한다')
        self.tau = float(tau)
        self._ids: list[str] = []
        self._mat: Optional[np.ndarray] = None  # (P, D) 정규화 중심
        self._sum: list[np.ndarray] = []  # 들어온 단위 벡터의 합
        self._n: list[int] = []
        for pid, c in (centroids or {}).items():
            v = np.asarray(c['sum'], dtype=np.float64)
            if v.ndim != 1 or not np.isfinite(v).all() or float(np.linalg.norm(v)) <= 0.0 or not _count(c['n']) or c['n'] < 1:
                raise ValueError(f'place_memory: 중심 {pid!r}가 틀리다')
            self._add(pid, v, int(c['n']))

    def _add(self, pid: str, total: np.ndarray, n: int) -> None:
        if self._mat is not None and total.shape != self._mat.shape[1:]:
            raise ValueError('place_memory: 벡터 길이가 다르다')
        unit = total / float(np.linalg.norm(total))
        self._mat = unit[None] if self._mat is None else np.vstack([self._mat, unit])
        self._sum.append(total.copy())
        self._ids.append(pid)
        self._n.append(n)

    def _vec(self, vec: Sequence[float]) -> np.ndarray:
        v = np.asarray(vec, dtype=np.float64)
        if v.ndim != 1 or v.size == 0 or not np.isfinite(v).all():
            raise ValueError('place_memory: 벡터가 1차원 유한수 열이 아니다')
        if self._mat is not None and v.shape != self._mat.shape[1:]:
            raise ValueError('place_memory: 벡터 길이가 다르다')
        norm = float(np.linalg.norm(v))
        if norm <= 0.0:
            raise ValueError('place_memory: 영벡터는 받지 않는다')
        return v / norm

    def locate(self, vec: Sequence[float], *, create: bool = True) -> Optional[str]:
        v = self._vec(vec)
        if self._mat is not None:
            sims = self._mat @ v
            j = int(np.argmax(sims))
            if sims[j] >= self.tau:
                if create:  # create=False는 조회만 한다(중심을 안 바꾼다)
                    self._sum[j] = self._sum[j] + v
                    self._mat[j] = self._sum[j] / float(np.linalg.norm(self._sum[j]))
                    self._n[j] += 1
                return self._ids[j]
        if not create:
            return None
        pid = f'p{len(self._ids)}'
        self._add(pid, v.copy(), 1)
        return pid

    def export(self) -> dict:
        cents = {} if self._mat is None else {pid: {'sum': [float(x) for x in self._sum[i]], 'n': self._n[i]}
                                               for i, pid in enumerate(self._ids)}
        return {'name': self.name, 'params': {'tau': self.tau}, 'centroids': cents}


class PlaceStore:
    """PlaceMemory의 구현. 키(PlaceKeyer)와 보상 가중치는 주입한다. 이어 쌓기는 load()로 이전 문서를 읽어 시작한다."""

    def __init__(self, game: str, map_key: str, keyer: Optional[PlaceKeyer], weights: RewardWeights, *, source: str = 'run',
                 places: Optional[Mapping[str, Mapping]] = None) -> None:
        if not game:
            raise ValueError('place_memory: game이 비어 있다')
        if not map_key:
            raise ValueError('place_memory: map_key가 비어 있다')
        self._game, self._map_key, self._source = game, map_key, source
        self.keyer, self.weights = keyer, weights
        self._places: dict[str, dict] = {k: _check_place(k, v) for k, v in (places or {}).items()}

    def _place(self, pid: str) -> dict:
        if pid not in self._places:
            raise ValueError(f'place_memory: 모르는 장소 id({pid!r})')
        return self._places[pid]

    def locate(self, vec: Sequence[float], *, create: bool = True) -> Optional[str]:
        if self.keyer is None:
            raise ValueError('place_memory: keyer가 없다(불투명 키는 locate_key를 쓴다)')
        pid = self.keyer.locate(vec, create=create)
        if pid is not None and pid not in self._places:
            self._places[pid] = {'visits': 0, 'choices': {}}
        return pid

    def locate_key(self, key: str) -> str:
        """불투명 키 문자열(예: HUD 신호 서명) -> 장소 id 'k:<key>'. 없으면 만든다. 빈 문자열은 ValueError."""
        if not isinstance(key, str) or not key:
            raise ValueError('place_memory: 키가 비어 있다')
        pid = _OPAQUE + key
        self._places.setdefault(pid, {'visits': 0, 'choices': {}})
        return pid

    def visit(self, place_id: str) -> None:
        self._place(place_id)['visits'] += 1

    def record(self, place_id: str, choice: str, outcome: Outcome) -> None:
        if not isinstance(choice, str) or not choice:
            raise ValueError('place_memory: 선택지 이름이 비어 있다')
        _check_outcome(outcome)
        c = self._place(place_id)['choices'].setdefault(
            choice, {'tried': 0, 'goal_delta_sum': 0.0, 'floor_delta_sum': 0, 'floor_changed': 0, 'new_place': 0, 'stuck': 0,
                       'extra_sum': 0.0})
        c['tried'] += 1
        c['goal_delta_sum'] += float(outcome.goal_delta)
        c['extra_sum'] += float(outcome.extra)
        c['floor_delta_sum'] += int(outcome.floor_delta)
        c['floor_changed'] += outcome.floor_delta != 0
        c['new_place'] += bool(outcome.new_place)
        c['stuck'] += bool(outcome.stuck)

    def visits(self, place_id: str) -> int:
        return self._place(place_id)['visits']

    def place_count(self) -> int:
        return len(self._places)

    def choice_stats(self, place_id: str) -> Mapping[str, ChoiceStats]:
        w, out = self.weights, {}
        for name, c in self._place(place_id)['choices'].items():
            n = c['tried']
            total = w.total(c['goal_delta_sum'], c['floor_delta_sum'], c['new_place'], c['stuck'], c['extra_sum'])
            out[name] = ChoiceStats(tried=n, mean_reward=total / n, floor_changed=c['floor_changed'],
                                    new_place=c['new_place'], stuck=c['stuck'], mean_goal_delta=c['goal_delta_sum'] / n)
        return out

    def to_doc(self) -> dict:
        return {'version': PLACE_VERSION, 'game': self._game, 'map_key': self._map_key, 'source': self._source,
                'keyer': None if self.keyer is None else self.keyer.export(),
                'places': {k: {'visits': v['visits'], 'choices': {n: dict(c) for n, c in v['choices'].items()}}
                           for k, v in self._places.items()}}

    def save(self, path: Any) -> None:
        p = Path(path)
        tmp = p.with_name(p.name + '.tmp')
        tmp.write_text(json.dumps(self.to_doc(), ensure_ascii=False, indent=1), encoding='utf-8')
        os.replace(tmp, p)

    @classmethod
    def load(cls, path: Any, game: str, map_key: str, weights: RewardWeights, *, source: str = 'run') -> "PlaceStore":
        """이전 실행의 문서를 읽어 이어 쌓는다. 파일이 없거나 형식·게임·맵이 틀리면 ValueError(처음이면 호출자가 새로 만든다)."""
        try:
            doc = json.loads(Path(path).read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError) as e:
            raise ValueError(f'place_memory: 읽을 수 없다: {e}') from e
        if not isinstance(doc, dict):
            raise ValueError('place_memory: 문서가 객체가 아니다')
        if doc.get('version') != PLACE_VERSION:
            raise ValueError(f"place_memory: 지원하지 않는 형식({doc.get('version')!r})")
        if doc.get('game') != game:
            raise ValueError(f"place_memory: 다른 게임의 문서({doc.get('game')!r})")
        if doc.get('map_key') != map_key:
            raise ValueError(f"place_memory: 다른 맵의 문서({doc.get('map_key')!r})")
        k = doc.get('keyer')
        if k is None:
            places = doc.get('places')
            if not isinstance(places, dict) or any(not str(pid).startswith(_OPAQUE) for pid in places):
                raise ValueError('place_memory: keyer 없는 문서에 불투명 키가 아닌 장소가 있다')
            return cls(game, map_key, None, weights, source=source, places=places)
        if not isinstance(k, dict) or k.get('name') != CosineKeyer.name or not isinstance(k.get('params'), dict) \
                or not isinstance(k.get('centroids'), dict):
            raise ValueError('place_memory: keyer 항목이 틀리다')
        places = doc.get('places')
        if not isinstance(places, dict):
            raise ValueError('place_memory: places가 객체가 아니다')
        try:
            for pid, c in k['centroids'].items():
                if not (isinstance(c, dict) and _count(c.get('n')) and isinstance(c.get('sum'), list)
                        and all(_finite(x) for x in c['sum']) and c['sum']):
                    raise ValueError(f'place_memory: 중심 {pid!r}가 틀리다')
            if list(k['centroids']) != [f'p{i}' for i in range(len(k['centroids']))]:
                raise ValueError('place_memory: 중심 id가 p0..p(N-1) 순서가 아니다')
            for pid in places:
                if pid not in k['centroids'] and not pid.startswith(_OPAQUE):
                    raise ValueError(f'place_memory: 장소 {pid!r}에 중심이 없다')
            if any(pid not in places for pid in k['centroids']):
                raise ValueError('place_memory: 중심에 대응하는 장소가 없다')
            keyer = CosineKeyer(k['params'].get('tau'), k['centroids'])
        except (TypeError, KeyError) as e:
            raise ValueError(f'place_memory: keyer 항목이 틀리다: {e}') from e
        return cls(game, map_key, keyer, weights, source=source, places=places)


def _check_place(pid: str, p: Any) -> dict:
    if not isinstance(p, Mapping) or not _count(p.get('visits')) or not isinstance(p.get('choices'), Mapping):
        raise ValueError(f'place_memory: 장소 {pid!r}가 틀리다')
    choices = {}
    for name, c in p['choices'].items():
        if not isinstance(name, str) or not name or not isinstance(c, Mapping) \
                or not all(_count(c.get(f)) for f in _CHOICE_COUNTS) \
                or not _finite(c.get('goal_delta_sum')) or not isinstance(c.get('floor_delta_sum'), int) \
                or isinstance(c.get('floor_delta_sum'), bool) or not _finite(c.get('extra_sum', 0.0)):
            raise ValueError(f'place_memory: 장소 {pid!r}의 선택지 {name!r}가 틀리다')
        if c['floor_changed'] > c['tried'] or c['new_place'] > c['tried'] or c['stuck'] > c['tried']:
            raise ValueError(f'place_memory: 장소 {pid!r}의 선택지 {name!r} 횟수가 tried보다 크다')
        choices[name] = {'tried': c['tried'], 'goal_delta_sum': float(c['goal_delta_sum']),
                         'floor_delta_sum': c['floor_delta_sum'], 'floor_changed': c['floor_changed'],
                         'new_place': c['new_place'], 'stuck': c['stuck'], 'extra_sum': float(c.get('extra_sum', 0.0))}
    return {'visits': p['visits'], 'choices': choices}
