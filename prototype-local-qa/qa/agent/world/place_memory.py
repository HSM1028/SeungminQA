"""장소 기억 저장소(인터페이스 초안, 구현 없음): (장소 id, 선택지 이름) -> 결과를 실행 사이에 쌓는다.

explore_memory는 시작 자세 기준 추정 좌표 칸이라 사이버펑크(좌표 없음, 시작 자세 불명)에서 못 쓴다.
여기서는 장면 서술자로 "장소 id"를 얻고, 그 id 위에 선택 결과를 쌓는다. 좌표·미션별 지식은 담지 않는다.

흐름(틱 스레드, 모델을 부르지 않는다):
  place_id = memory.locate(vec)            # place_vec(노름 1, float32 (D,)) -> 장소 id. 가까운 장소가 없으면 새 장소를 만든다
  memory.visit(place_id)                   # 장소 방문 한 번
  memory.record(place_id, 'stairs_up', Outcome(goal_delta=-12.0, floor_delta=1, new_place=True))
  stats = memory.choice_stats(place_id)    # {'stairs_up': ChoiceStats(tried, mean_reward, ...)}
  memory.save(path) / PlaceMemory.load(path, game, map_key)

키 계산(locate)은 PlaceKeyer로 갈아 끼울 수 있다(실험 ①에서 후보를 비교한다).
문서(JSON): {'version', 'game', 'map_key', 'source', 'keyer': {'name', 'params'},
            'places': {id: {'visits', 'centroid'?: [float], 'choices': {name: {'tried', 'reward_sum', 'floor_changed', 'new_place', 'stuck'}}}}}
형식과 오류 처리는 world/explore_memory.py를 따른다(임시 파일에 쓰고 바꿔 넣기, 틀리면 ValueError).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Protocol, Sequence

PLACE_VERSION = 1


@dataclass(frozen=True)
class Outcome:
    """선택 한 번의 결과.
    goal_delta: 목표 거리 변화(음수면 가까워짐, 단위는 호출자가 정한 값이고 없으면 0.0).
    floor_delta: 층 변화(+1 위, -1 아래, 0 없음).
    new_place: 그 선택 뒤 처음 보는 장소에 닿았다.
    stuck: 선택했는데 장면이 안 바뀌었다(끼임)."""
    goal_delta: float = 0.0
    floor_delta: int = 0
    new_place: bool = False
    stuck: bool = False


@dataclass(frozen=True)
class ChoiceStats:
    """한 장소에서 한 선택지의 누적. mean_reward는 reward_fn(Outcome) 평균(시도가 없으면 0.0)."""
    tried: int
    mean_reward: float
    floor_changed: int
    new_place: int
    stuck: int


class PlaceKeyer(Protocol):
    """장면 서술자 -> 장소 id. 빠르고 모델을 부르지 않는다(벡터 비교만). 상태(군집 중심)는 PlaceMemory가 문서에 담는다."""

    name: str

    def locate(self, vec: Sequence[float], *, create: bool = True) -> Optional[str]:
        """가장 가까운 장소 id. 문턱 안에 없으면 create이면 새 id를 만들어 돌려주고 아니면 None."""
        ...

    def export(self) -> dict:
        """저장용 {'name', 'params', 'centroids': {id: [float]}}."""
        ...


class PlaceMemory(Protocol):
    """실행 사이에 이어 쌓는 장소 기억. 틱 스레드만 만진다(잠금 없음)."""

    def locate(self, vec: Sequence[float], *, create: bool = True) -> Optional[str]: ...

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
