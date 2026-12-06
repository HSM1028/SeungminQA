"""실행 사이에 이어지는 탐색 기억(C1): 칸별 방문 횟수와 칸별 수직 행동 결과(시도·움직임·층 변화)를 파일로 남기고 다음 실행이 읽는다.
frontier 집계(방문한 칸 중 이웃 칸을 아직 안 가 본 것)는 저장하지 않고 문서에서 계산한다.

칸은 정수 (ix, iy)이고 한 변이 cell_size(그 실행의 추정 좌표 단위)다. 좌표는 "그 실행의 시작 자세를 원점으로 한 추정 좌표"라서
같은 맵, 같은 시작 자세에서만 뜻이 있다(world/prior.py와 같다). 같은 맵인지는 운영자가 주는 map_key로만 가린다.
저장 위치는 카드가 아니라 artifacts다(호출자가 path를 정한다). 오늘은 기록만 한다. 행동에는 연결하지 않았다.
순수 부품이다(snapshot·frontier·summary는 순수 함수, save와 load만 파일을 만진다). 표준 라이브러리만 쓴다.
형식과 오류 처리는 world/prior.py를 따른다(임시 파일에 쓰고 바꿔 넣기, 키·형식이 틀리면 ValueError).

문서: {'version', 'game', 'map_key', 'source', 'frame': 'start_pose', 'cell_size': float,
       'cells': {'ix,iy': {'visits': int >= 0, 'vertical': {'tried': int, 'moved': int, 'floor_changed': int}}}}
vertical: 그 칸에서 시도한 수직 행동(점프·계단 오르기 등) 수, 그중 몸이 움직인 수, 그중 층이 바뀐 수. floor_changed <= moved <= tried.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Iterable, Mapping

EXPLORE_VERSION = 1
_FRAME = 'start_pose'
_VERTICAL = ('tried', 'moved', 'floor_changed')
_NEIGHBORS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def cell_key(ix: int, iy: int) -> str:
    return f'{int(ix)},{int(iy)}'


def parse_key(key: str) -> tuple[int, int]:
    """'ix,iy' -> (ix, iy). 형식이 틀리면 ValueError."""
    parts = key.split(',') if isinstance(key, str) else []
    if len(parts) != 2:
        raise ValueError(f'explore_memory: 칸 키 형식이 틀리다({key!r})')
    try:
        return int(parts[0]), int(parts[1])
    except ValueError as e:
        raise ValueError(f'explore_memory: 칸 키 형식이 틀리다({key!r})') from e


def _is_count(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0


def _is_finite_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _check_cell(key: str, cell: Any) -> dict:
    parse_key(key)
    if not isinstance(cell, Mapping) or 'visits' not in cell:
        raise ValueError(f'explore_memory: {key!r}에 visits가 없다')
    if not _is_count(cell['visits']):
        raise ValueError(f'explore_memory: {key!r}의 visits가 0 이상의 정수가 아니다')
    vertical = cell.get('vertical', {})
    if not isinstance(vertical, Mapping) or not all(k in vertical for k in _VERTICAL):
        raise ValueError(f'explore_memory: {key!r}의 vertical에 {", ".join(_VERTICAL)}가 없다')
    if not all(_is_count(vertical[k]) for k in _VERTICAL):
        raise ValueError(f'explore_memory: {key!r}의 vertical 값이 0 이상의 정수가 아니다')
    if not vertical['floor_changed'] <= vertical['moved'] <= vertical['tried']:
        raise ValueError(f'explore_memory: {key!r}의 vertical이 floor_changed <= moved <= tried가 아니다')
    return {'visits': cell['visits'], 'vertical': {k: vertical[k] for k in _VERTICAL}}


def snapshot(game: str, map_key: str, cells: Mapping[str, Mapping], cell_size: float, source: str) -> dict:
    """칸 기록({'ix,iy': {'visits', 'vertical'?}})에서 저장 문서를 만든다. vertical이 없으면 0으로 채운다.
    game이나 map_key가 비거나 cell_size가 양의 유한수가 아니거나 칸이 틀리면 ValueError."""
    if not game:
        raise ValueError('explore_memory: game이 비어 있다')
    if not map_key:
        raise ValueError('explore_memory: map_key가 비어 있다')
    if not _is_finite_number(cell_size) or cell_size <= 0:
        raise ValueError('explore_memory: cell_size가 양의 유한수가 아니다')
    out = {k: _check_cell(k, {'vertical': dict.fromkeys(_VERTICAL, 0), **dict(c)}) for k, c in cells.items()}
    return {'version': EXPLORE_VERSION, 'game': game, 'map_key': map_key, 'source': source, 'frame': _FRAME,
            'cell_size': float(cell_size), 'cells': out}


def save(doc: dict, path: Any) -> None:
    """문서를 JSON으로 쓴다(임시 파일에 쓰고 바꿔 넣는다)."""
    p = Path(path)
    tmp = p.with_name(p.name + '.tmp')
    tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(tmp, p)


def load(path: Any, game: str, map_key: str) -> dict:
    """save로 쓴 문서를 읽어 검사한 뒤 돌려준다. 파일이 없거나 형식·게임·맵이 틀리면 ValueError."""
    try:
        doc = json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as e:
        raise ValueError(f'explore_memory: 읽을 수 없다: {e}') from e
    if not isinstance(doc, dict):
        raise ValueError('explore_memory: 문서가 객체가 아니다')
    if doc.get('version') != EXPLORE_VERSION:
        raise ValueError(f"explore_memory: 지원하지 않는 형식({doc.get('version')!r})")
    if doc.get('game') != game:
        raise ValueError(f"explore_memory: 다른 게임의 문서({doc.get('game')!r})")
    if doc.get('map_key') != map_key:
        raise ValueError(f"explore_memory: 다른 맵의 문서({doc.get('map_key')!r})")
    if doc.get('frame') != _FRAME:
        raise ValueError(f"explore_memory: 지원하지 않는 좌표계({doc.get('frame')!r})")
    if not _is_finite_number(doc.get('cell_size')) or doc['cell_size'] <= 0:
        raise ValueError('explore_memory: cell_size가 양의 유한수가 아니다')
    cells = doc.get('cells')
    if not isinstance(cells, dict):
        raise ValueError('explore_memory: cells가 객체가 아니다')
    return {'version': EXPLORE_VERSION, 'game': doc['game'], 'map_key': doc['map_key'], 'source': doc.get('source'),
            'frame': _FRAME, 'cell_size': float(doc['cell_size']),
            'cells': {k: _check_cell(k, c) for k, c in cells.items()}}


def frontier(doc: Mapping) -> list[tuple[int, int, int]]:
    """방문한 칸(visits >= 1) 중 상하좌우 이웃에 방문한 적 없는 칸이 있는 것: [(ix, iy, 안 가 본 이웃 수)], (ix, iy) 순."""
    visited = {parse_key(k) for k, c in doc['cells'].items() if c['visits'] >= 1}
    out = []
    for ix, iy in sorted(visited):
        open_sides = sum((ix + dx, iy + dy) not in visited for dx, dy in _NEIGHBORS)
        if open_sides:
            out.append((ix, iy, open_sides))
    return out


def summary(doc: Mapping) -> dict:
    """집계: visited(방문한 칸 수), visits(방문 합), frontier(frontier 칸 수), 수직 행동 합 tried·moved·floor_changed."""
    cells = doc['cells'].values()
    return {'visited': sum(c['visits'] >= 1 for c in cells), 'visits': sum(c['visits'] for c in cells),
            'frontier': len(frontier(doc)),
            **{k: sum(c['vertical'][k] for c in cells) for k in _VERTICAL}}


def cells_of(points: Iterable[tuple[float, float]], cell_size: float) -> dict[str, dict]:
    """추정 좌표 (x, z) 목록에서 칸별 방문 횟수 기록을 만든다(수직 행동은 0). 방문 횟수는 점의 수다(연속 같은 칸도 센다)."""
    if not _is_finite_number(cell_size) or cell_size <= 0:
        raise ValueError('explore_memory: cell_size가 양의 유한수가 아니다')
    out: dict[str, dict] = {}
    for x, z in points:
        if not (_is_finite_number(x) and _is_finite_number(z)):
            raise ValueError('explore_memory: 좌표가 유한한 수가 아니다')
        c = out.setdefault(cell_key(math.floor(x / cell_size), math.floor(z / cell_size)),
                           {'visits': 0, 'vertical': dict.fromkeys(_VERTICAL, 0)})
        c['visits'] += 1
    return out


# ------------------------------------------------------------ 질의 API: 칸 → 방문 횟수·실패한 행동, 다음 frontier

def _pose(pose: Any) -> tuple[float, float, float]:
    """자세 {'x', 'z', 'yaw_deg'} 또는 (x, z, yaw_deg)를 (x, z, yaw_deg)로. yaw_deg가 없으면 0. 유한한 수가 아니면 ValueError.
    x는 시작 정면 기준 오른쪽, z는 시작 정면 방향, yaw_deg는 시계 방향(오른쪽 회전)이 +, 0은 시작 정면이다."""
    if isinstance(pose, Mapping):
        vals = (pose.get('x'), pose.get('z'), pose.get('yaw_deg', 0.0))
    elif isinstance(pose, (tuple, list)) and len(pose) in (2, 3):
        vals = tuple(pose) + (0.0,) * (3 - len(pose))
    else:
        vals = (None, None, None)
    if len(vals) != 3 or not all(_is_finite_number(v) for v in vals):
        raise ValueError(f'explore_memory: 자세가 {{x, z, yaw_deg}}가 아니다({pose!r})')
    return float(vals[0]), float(vals[1]), float(vals[2])


class ExploreMemory:
    """실행 중 쌓는 탐색 기억. visit·record_vertical로 기록하고, penalty·best_frontier로 묻는다. save·load는 문서 형식(위)을 쓴다.

    penalty(칸) = visit_weight * 방문 횟수 + fail_weight * (수직 행동 시도 - 움직임). 클수록 덜 가 볼 칸이다.
    best_frontier(자세): frontier 칸 중 (자세에서 칸 중심까지 거리 / cell_size) + penalty가 가장 작은 칸. 같으면 (ix, iy) 작은 쪽.
    가중치는 코어가 정하지 않는다(호출자가 카드에서 받아 넘긴다)."""

    def __init__(self, game: str, map_key: str, cell_size: float, *, visit_weight: float, fail_weight: float,
                 source: str = 'run', doc: Mapping | None = None) -> None:
        for name, v in (('visit_weight', visit_weight), ('fail_weight', fail_weight)):
            if not _is_finite_number(v) or v < 0:
                raise ValueError(f'explore_memory: {name}이 0 이상의 유한수가 아니다')
        base = doc if doc is not None else snapshot(game, map_key, {}, cell_size, source)
        if base['game'] != game or base['map_key'] != map_key or base['cell_size'] != float(cell_size):
            raise ValueError('explore_memory: 문서의 game·map_key·cell_size가 다르다')
        self._game, self._map_key, self._size, self._source = game, map_key, float(cell_size), source
        self._vw, self._fw = float(visit_weight), float(fail_weight)
        self._cells = {k: {'visits': c['visits'], 'vertical': dict(c['vertical'])} for k, c in base['cells'].items()}

    @classmethod
    def load(cls, path: Any, game: str, map_key: str, cell_size: float, *, visit_weight: float, fail_weight: float,
             source: str = 'run') -> "ExploreMemory":
        """이전 실행의 문서를 읽어 이어 쌓는다. 파일이 없으면 ValueError(처음이면 호출자가 새로 만든다)."""
        return cls(game, map_key, cell_size, visit_weight=visit_weight, fail_weight=fail_weight, source=source,
                   doc=load(path, game, map_key))

    def _key(self, pose: Any) -> str:
        x, z, _ = _pose(pose)
        return cell_key(math.floor(x / self._size), math.floor(z / self._size))

    def _cell(self, key: str) -> dict:
        return self._cells.setdefault(key, {'visits': 0, 'vertical': dict.fromkeys(_VERTICAL, 0)})

    def visit(self, pose: Any) -> None:
        self._cell(self._key(pose))['visits'] += 1

    def record_vertical(self, pose: Any, *, moved: bool, floor_changed: bool) -> None:
        """수직 행동 한 번의 결과. floor_changed이면 moved도 참이어야 한다(아니면 ValueError)."""
        if floor_changed and not moved:
            raise ValueError('explore_memory: floor_changed인데 moved가 아니다')
        v = self._cell(self._key(pose))['vertical']
        v['tried'] += 1
        v['moved'] += bool(moved)
        v['floor_changed'] += bool(floor_changed)

    def penalty(self, pose: Any) -> float:
        """자세가 놓인 칸의 벌점. 기록이 없는 칸은 0."""
        c = self._cells.get(self._key(pose))
        return 0.0 if c is None else self._cell_penalty(c)

    def _cell_penalty(self, c: Mapping) -> float:
        v = c['vertical']
        return self._vw * c['visits'] + self._fw * (v['tried'] - v['moved'])

    def best_frontier(self, pose: Any, max_dist: float | None = None) -> dict | None:
        """가장 가 볼 만한 frontier 칸: {'ix', 'iy', 'bearing_deg'(0 정면, + 오른쪽), 'dist', 'penalty', 'open_sides'}.
        max_dist(추정 좌표 단위)가 있으면 그보다 먼 칸은 뺀다. frontier가 없으면 None."""
        x, z, yaw = _pose(pose)
        best = None
        for ix, iy, open_sides in frontier(self.to_doc()):
            cx, cz = (ix + 0.5) * self._size, (iy + 0.5) * self._size
            dist = math.hypot(cx - x, cz - z)
            if max_dist is not None and dist > max_dist:
                continue
            pen = self._cell_penalty(self._cells[cell_key(ix, iy)])
            cost = dist / self._size + pen
            if best is None or (cost, ix, iy) < best[0]:
                bearing = (math.degrees(math.atan2(cx - x, cz - z)) - yaw + 180.0) % 360.0 - 180.0
                best = ((cost, ix, iy), {'ix': ix, 'iy': iy, 'bearing_deg': bearing, 'dist': dist, 'penalty': pen,
                                         'open_sides': open_sides})
        return None if best is None else best[1]

    def to_doc(self) -> dict:
        return snapshot(self._game, self._map_key, self._cells, self._size, self._source)

    def save(self, path: Any) -> None:
        save(self.to_doc(), path)
