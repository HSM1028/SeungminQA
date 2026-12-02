"""표지 사전 지식(M5): 지난 실행이 기억한 표지(종류별 x, z)를 파일로 남기고 다음 실행이 읽는다.

좌표는 "그 실행의 시작 자세를 원점으로 한 추정 좌표"다. 그래서 같은 맵, 같은 시작 자세에서만 뜻이 있다.
같은 맵인지는 운영자가 주는 map_key로만 가린다.
순수 부품이다(snapshot은 순수 함수, save와 load만 파일을 만진다). 표준 라이브러리만 쓴다.
형식과 오류 처리는 WorldModel.save/load를 따른다(임시 파일에 쓰고 바꿔 넣기, 형식이 틀리면 ValueError).
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

PRIOR_VERSION = 1
_FRAME = 'start_pose'


def snapshot(game: str, map_key: str, landmarks: dict, source: str) -> dict:
    """LandmarkMemory.stats() 모양({kind: {'x', 'z', 'frames', ...}})에서 저장 문서를 만든다.
    x, z, frames만 옮긴다. game이나 map_key가 비면 ValueError."""
    if not game:
        raise ValueError('prior: game이 비어 있다')
    if not map_key:
        raise ValueError('prior: map_key가 비어 있다')
    return {
        'version': PRIOR_VERSION, 'game': game, 'map_key': map_key, 'source': source, 'frame': _FRAME,
        'landmarks': {k: {'x': float(v['x']), 'z': float(v['z']), 'frames': int(v['frames'])}
                      for k, v in landmarks.items()},
    }


def save(doc: dict, path: Any) -> None:
    """문서를 JSON으로 쓴다(임시 파일에 쓰고 바꿔 넣는다)."""
    p = Path(path)
    tmp = p.with_name(p.name + '.tmp')
    tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(tmp, p)


def _is_finite_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def load(path: Any, game: str, map_key: str) -> dict:
    """save로 쓴 문서를 읽어 검사한 뒤 돌려준다. 파일이 없거나 형식이 틀리면 ValueError."""
    try:
        doc = json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as e:
        raise ValueError(f'prior: 읽을 수 없다: {e}') from e
    if not isinstance(doc, dict):
        raise ValueError('prior: 문서가 객체가 아니다')
    if doc.get('version') != PRIOR_VERSION:
        raise ValueError(f"prior: 지원하지 않는 형식({doc.get('version')!r})")
    if doc.get('game') != game:
        raise ValueError(f"prior: 다른 게임의 문서({doc.get('game')!r})")
    if doc.get('map_key') != map_key:
        raise ValueError(f"prior: 다른 맵의 문서({doc.get('map_key')!r})")
    if doc.get('frame') != _FRAME:
        raise ValueError(f"prior: 지원하지 않는 좌표계({doc.get('frame')!r})")
    marks = doc.get('landmarks')
    if not isinstance(marks, dict):
        raise ValueError('prior: landmarks가 객체가 아니다')
    out: dict[str, dict] = {}
    for kind, v in marks.items():
        if not isinstance(v, dict) or not all(k in v for k in ('x', 'z', 'frames')):
            raise ValueError(f'prior: {kind!r}에 x, z, frames가 없다')
        if not _is_finite_number(v['x']) or not _is_finite_number(v['z']):
            raise ValueError(f'prior: {kind!r}의 x, z가 유한한 수가 아니다')
        frames = v['frames']
        if not isinstance(frames, int) or isinstance(frames, bool) or frames < 1:
            raise ValueError(f'prior: {kind!r}의 frames가 1 이상의 정수가 아니다')
        out[kind] = {'x': float(v['x']), 'z': float(v['z']), 'frames': frames}
    return {'version': PRIOR_VERSION, 'game': doc['game'], 'map_key': doc['map_key'],
            'source': doc.get('source'), 'frame': _FRAME, 'landmarks': out}
