"""탐침 서브트리 스펙 만들기. 게임 카드의 조작 이름으로 BT JSON dict를 낸다.

반복 노드가 없으므로 반복은 Sequence 안에 단계를 펼친다.
단계 사이마다 probe_mark를 넣어 무엇을 했는지 남긴다.
"""
from __future__ import annotations

from typing import Optional

from agent.world.gamecard import GameCard

PROBE_KINDS = (
    'wall_rub', 'corner_wedge', 'jump_spam', 'interact_spam',
    'drop_pickup_spam', 'door_wedge',
)

FIT_RATIO = 0.8
"""공칭 길이를 max_ms의 이 비율 안에 둔다. 틱 간격 때문에 생기는 초과를 흡수한다."""

LOOK_DX = 400
"""wall_rub에서 시점을 한 번 돌리는 마우스 이동량(MAX_MOVE 안)."""

# 종류별 한 번(주기)의 공칭 길이(ms)와 최대 반복 수
_CYCLE_MS = {
    'wall_rub': 700, 'corner_wedge': 500, 'jump_spam': 220, 'interact_spam': 140,
    'drop_pickup_spam': 500, 'door_wedge': 500,
}
_MAX_CYCLES = {
    'wall_rub': 8, 'corner_wedge': 10, 'jump_spam': 20, 'interact_spam': 25,
    'drop_pickup_spam': 10, 'door_wedge': 10,
}


def _key(card: GameCard, name: str) -> Optional[str]:
    """조작의 키 이름. 조작이 없거나 키가 없으면 None."""
    c = card.control(name)
    if c is None:
        return None
    k = c.get('key')
    return k if isinstance(k, str) and k else None


def _act(action: str, **args) -> dict:
    return {'type': 'Action', 'action': action, 'args': args}


def _cond(condition: str, **args) -> dict:
    return {'type': 'Condition', 'condition': condition, 'args': args}


def _mark(step: str, kind: str, key: Optional[str] = None) -> dict:
    return _act('probe_mark', step=step, kind=kind, **({'key': key} if key else {}))


def _wait(ms: int) -> dict:
    return _act('wait', ms=ms)


def _cycles(kind: str, max_ms: float) -> int:
    """max_ms 안에 들어가는 반복 수. 최소 1."""
    fit = int(max_ms * FIT_RATIO // _CYCLE_MS[kind])
    return max(1, min(_MAX_CYCLES[kind], fit))


def _walking(forward: str, steps: list[dict], max_ms: float) -> dict:
    """앞으로 걷는 키를 누른 채 steps를 한다. steps가 끝나면 걷기를 멈춘다."""
    return {'type': 'Parallel', 'success_threshold': 1, 'children': [
        _act('hold', key=forward, ms=max_ms),
        {'type': 'Sequence', 'children': steps},
    ]}


def build_probe(kind: str, card: GameCard, max_ms: float) -> Optional[dict]:
    """탐침 서브트리 스펙(루트는 Timeout(max_ms)). 필요한 조작이 없으면 None."""
    if kind not in PROBE_KINDS or not max_ms or max_ms <= 0:
        return None
    fwd = _key(card, 'forward')
    n = _cycles(kind, max_ms)
    steps: list[dict] = []
    if kind == 'wall_rub':
        if fwd is None:
            return None
        steps.append(_mark('hold_forward', kind, fwd))
        for _ in range(n):
            steps += [_mark('turn_right', kind), _act('move', dx=LOOK_DX, dy=0), _wait(350),
                      _mark('turn_left', kind), _act('move', dx=-LOOK_DX, dy=0), _wait(350)]
        body = _walking(fwd, steps, max_ms)
    elif kind == 'corner_wedge':
        left, right = _key(card, 'left'), _key(card, 'right')
        if fwd is None or left is None or right is None:
            return None
        steps.append(_mark('hold_forward', kind, fwd))
        for _ in range(n):
            steps += [_mark('strafe_left', kind, left), _act('tap', key=left, ms=200), _wait(250),
                      _mark('strafe_right', kind, right), _act('tap', key=right, ms=200), _wait(250)]
        body = _walking(fwd, steps, max_ms)
    elif kind == 'jump_spam':
        jump = _key(card, 'jump')
        if fwd is None or jump is None:
            return None
        steps.append(_mark('hold_forward', kind, fwd))
        for _ in range(n):
            steps += [_mark('jump', kind, jump), _act('tap', key=jump, ms=80), _wait(220)]
        body = _walking(fwd, steps, max_ms)
    elif kind == 'interact_spam':
        use = _key(card, 'interact')
        if use is None:
            return None
        for _ in range(n):
            steps += [_mark('interact', kind, use), _act('tap', key=use, ms=60), _wait(140)]
        body = {'type': 'Sequence', 'children': steps}
    elif kind == 'drop_pickup_spam':
        use = _key(card, 'interact')
        if fwd is None or use is None:
            return None
        drop = _key(card, 'drop')
        back = _key(card, 'back')
        for _ in range(n):
            if drop is not None:
                steps += [_mark('drop', kind, drop), _act('tap', key=drop, ms=60), _wait(100)]
            steps += [_mark('interact', kind, use), _act('tap', key=use, ms=60), _wait(100)]
            steps += [_mark('nudge_forward', kind, fwd), _act('hold', key=fwd, ms=100), _wait(50)]
            if back is not None:
                steps += [_mark('nudge_back', kind, back), _act('hold', key=back, ms=100), _wait(50)]
        body = {'type': 'Sequence', 'children': steps}
    else:  # door_wedge
        use, left, right = _key(card, 'interact'), _key(card, 'left'), _key(card, 'right')
        if fwd is None or use is None or left is None or right is None:
            return None
        steps.append(_mark('hold_forward', kind, fwd))
        for _ in range(n):
            steps += [
                _mark('interact', kind, use), _act('tap', key=use, ms=60), _wait(100),
                _mark('strafe_left', kind, left), _act('tap', key=left, ms=120), _wait(150),
                _mark('interact', kind, use), _act('tap', key=use, ms=60), _wait(100),
                _mark('strafe_right', kind, right), _act('tap', key=right, ms=120), _wait(150),
            ]
        body = _walking(fwd, steps, max_ms)
    return {'type': 'Timeout', 'ms': max_ms, 'name': f'probe_{kind}', 'child': body}


def probe_library(card: GameCard) -> dict[str, dict]:
    """카드가 허용하고 만들 수 있는 탐침만. 키는 probe_<kind>."""
    rules = card.probe_rules()
    allowed = rules['allowed']
    out: dict[str, dict] = {}
    for kind in PROBE_KINDS:
        if kind not in allowed:
            continue
        spec = build_probe(kind, card, rules['max_ms'])
        if spec is not None:
            out[f'probe_{kind}'] = spec
    return out


def probe_branch(card: GameCard) -> dict:
    """루트에 끼워 넣을 탐침 가지.

    바깥 ReactiveSequence가 매 틱 probe_due를 다시 평가한다(선점 감지, False면 안쪽을 halt).
    안쪽은 기억형 Sequence라 probe_begin은 시작 때 한 번만 불린다.
    서브트리가 실패·시간 초과여도 probe_finish가 불리도록 서브트리와 Fallback을 Succeeder로 감싼다.
    """
    kinds = [name[len('probe_'):] for name in probe_library(card)]
    children: list[dict] = [_cond('probe_due')]
    if kinds:
        children.append({'type': 'Sequence', 'name': 'probe_run', 'children': [
            _act('probe_begin'),
            {'type': 'Succeeder', 'child': {'type': 'Fallback', 'children': [
                {'type': 'Sequence', 'children': [
                    _cond('probe_selected', kind=k),
                    {'type': 'Succeeder', 'child': {'type': 'Subtree', 'ref': f'probe_{k}'}}]}
                for k in kinds]}},
            _act('probe_finish'),
        ]})
    return {'type': 'ReactiveSequence', 'name': 'probe_branch', 'children': children}
