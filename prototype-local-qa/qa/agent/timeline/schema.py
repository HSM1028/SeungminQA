"""타임라인 사건의 모양과 검사."""
from __future__ import annotations

import json
from typing import Any, Optional

from agent.contracts import EVENT_FIELDS, EVENT_KINDS


def make_event(t_ns: int, src: str, kind: str, session: str, data: Any) -> dict:
    """사건 한 건을 만든다. 검사는 validate_event가 한다."""
    return {'t_ns': t_ns, 'src': src, 'kind': kind, 'session': session, 'data': data}


def validate_event(ev: Any) -> Optional[str]:
    """맞으면 None, 틀리면 이유 문자열."""
    if not isinstance(ev, dict):
        return 'event is not a dict'
    if set(ev) != set(EVENT_FIELDS):
        return f'event fields must be {EVENT_FIELDS}'
    if type(ev['t_ns']) is not int:
        return 't_ns must be int'
    if not isinstance(ev['src'], str):
        return 'src must be str'
    if not isinstance(ev['kind'], str) or ev['kind'] not in EVENT_KINDS:
        return f"unknown kind: {ev['kind']!r}"
    if not isinstance(ev['session'], str):
        return 'session must be str'
    if not isinstance(ev['data'], dict):
        return 'data must be dict'
    try:
        json.dumps(ev['data'])
    except Exception as ex:  # 직렬화 불가: 순환, 알 수 없는 타입 등
        return f'data is not JSON serializable: {ex}'
    return None
