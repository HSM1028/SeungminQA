"""게임 카드: 게임별 사실(상태, 전이, 조작, 규칙)을 JSON으로 적은 것.

형식은 plans/2026-11-21_QA머신_계획/30_게임별_적용.md §4를 따른다.
표준 라이브러리와 agent.contracts만 쓴다.
"""
from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from agent.contracts import MAX_HOLD_MS, STATE_CLASSES, UNKNOWN_STATE

REQUIRED_FIELDS = ('game', 'build', 'controls', 'states', 'transitions', 'default_actions', 'rules')
"""없으면 카드가 아니다. title, capabilities, objective_types는 없어도 된다."""

BUDGET_KEYS = frozenset(STATE_CLASSES) | {'stuck'}
"""budgets_ms에 쓸 수 있는 이름. 10_아키텍처.md §4 복귀 표의 '막힘'이 부류 밖이라 따로 둔다."""

DEFAULT_BUDGETS_MS = {
    'loading': 120_000, 'cutscene': 180_000, 'menu': 10_000, 'dialog': 30_000,
    'dead': 60_000, 'stuck': 60_000, 'unknown': 30_000,
}
"""카드가 예산을 안 적었을 때 쓰는 값(복귀 표). gameplay·forbidden은 0(예산 없음, 즉시)."""

DEFAULT_PROBE = {'allowed': [], 'session_ratio': 0.2, 'max_ms': 20_000, 'cooldown_ms': 120_000}
"""rules.probe가 없을 때의 값. 허용 탐침이 없으니 탐침을 하지 않는다."""

_STEP_KEYS = ('tap', 'hold', 'wait', 'point')


class CardError(ValueError):
    """게임 카드 검증 실패. problems에 문제 목록이 있다."""

    def __init__(self, problems: list[str]) -> None:
        super().__init__('invalid game card: ' + '; '.join(problems))
        self.problems = list(problems)


def _num(v: Any) -> bool:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return False
    return isinstance(v, int) or math.isfinite(v)


def _int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _text(v: Any) -> bool:
    return isinstance(v, str) and bool(v)


def _check_step(where: str, step: Any, out: list[str]) -> None:
    """macro 단계 하나: tap/hold/wait/point 중 정확히 하나."""
    if not isinstance(step, dict):
        out.append(f'{where}: 단계가 객체가 아님')
        return
    kinds = [k for k in _STEP_KEYS if k in step]
    if len(kinds) != 1:
        out.append(f'{where}: tap/hold/wait/point 중 하나만 있어야 함')
        return
    kind = kinds[0]
    if kind in ('tap', 'hold'):
        if not _text(step[kind]):
            out.append(f'{where}: {kind} 키가 문자열이 아님')
        ms = step.get('ms')
        low = 20 if kind == 'tap' else 0
        if not _int(ms) or not low <= ms <= MAX_HOLD_MS:
            out.append(f'{where}: {kind} ms는 {low}..{MAX_HOLD_MS} 정수여야 함')
    elif kind == 'wait':
        if not _num(step['wait']) or step['wait'] < 0:
            out.append(f'{where}: wait는 0 이상 숫자여야 함')
    else:
        p = step['point']
        if (not isinstance(p, (list, tuple)) or len(p) != 2
                or not all(_num(c) and 0 <= c <= 1 for c in p)):
            out.append(f'{where}: point는 0..1 범위의 [x, y]여야 함')


def _check_states(states: Any, out: list[str]) -> None:
    if not isinstance(states, dict) or not states:
        out.append('states: 비어 있지 않은 객체여야 함')
        return
    for name, st in states.items():
        w = f'states.{name}'
        if not _text(name):
            out.append('states: 상태 이름이 빈 문자열')
        if not isinstance(st, dict):
            out.append(f'{w}: 객체가 아님')
            continue
        cls = st.get('class')
        if cls not in STATE_CLASSES:
            out.append(f'{w}.class: {cls!r}은 STATE_CLASSES에 없음')
        elif name == UNKNOWN_STATE and cls != UNKNOWN_STATE:
            out.append(f'{w}: 이름 unknown은 부류도 unknown이어야 함')
        if not isinstance(st.get('detect'), list):
            out.append(f'{w}.detect: 목록이 아님')


def _check_transitions(trs: Any, states: Any, out: list[str]) -> None:
    if not isinstance(trs, list):
        out.append('transitions: 목록이 아님')
        return
    names = states if isinstance(states, dict) else {}
    for i, t in enumerate(trs):
        w = f'transitions[{i}]'
        if not isinstance(t, dict):
            out.append(f'{w}: 객체가 아님')
            continue
        for end in ('from', 'to'):
            v = t.get(end)
            if not isinstance(v, str) or v not in names:
                out.append(f'{w}.{end}: {v!r}은 states에 없음')
        if t.get('from') == t.get('to') and t.get('from') is not None:
            out.append(f'{w}: from과 to가 같음')
        if not _text(t.get('action')):
            out.append(f'{w}.action: 비어 있지 않은 문자열이어야 함')
        em = t.get('expect_ms')
        if not _num(em) or em <= 0:
            out.append(f'{w}.expect_ms: 양수여야 함')
        macro = t.get('macro', [])
        if not isinstance(macro, list):
            out.append(f'{w}.macro: 목록이 아님')
        else:
            for j, step in enumerate(macro):
                _check_step(f'{w}.macro[{j}]', step, out)


def _check_rules(rules: Any, states: Any, out: list[str]) -> None:
    if not isinstance(rules, dict):
        out.append('rules: 객체가 아님')
        return
    budgets = rules.get('budgets_ms')
    if not isinstance(budgets, dict):
        out.append('rules.budgets_ms: 객체가 아님')
    else:
        for k, v in budgets.items():
            if k not in BUDGET_KEYS:
                out.append(f'rules.budgets_ms.{k}: 알 수 없는 이름')
            if not _num(v) or v <= 0:
                out.append(f'rules.budgets_ms.{k}: 양수여야 함')
    forb = rules.get('forbidden_states', [])
    if not isinstance(forb, list):
        out.append('rules.forbidden_states: 목록이 아님')
    else:
        names = states if isinstance(states, dict) else {}
        for s in forb:
            if not isinstance(s, str) or s not in names:
                out.append(f'rules.forbidden_states: {s!r}은 states에 없음')
    if not isinstance(rules.get('not_bugs', []), list):
        out.append('rules.not_bugs: 목록이 아님')
    probe = rules.get('probe', DEFAULT_PROBE)
    if not isinstance(probe, dict):
        out.append('rules.probe: 객체가 아님')
        return
    allowed = probe.get('allowed', [])
    if not isinstance(allowed, list) or not all(_text(a) for a in allowed):
        out.append('rules.probe.allowed: 문자열 목록이어야 함')
    ratio = probe.get('session_ratio', DEFAULT_PROBE['session_ratio'])
    if not _num(ratio) or not 0 <= ratio <= 1:
        out.append('rules.probe.session_ratio: 0..1이어야 함')
    mx = probe.get('max_ms', DEFAULT_PROBE['max_ms'])
    if not _num(mx) or mx <= 0:
        out.append('rules.probe.max_ms: 양수여야 함')
    cd = probe.get('cooldown_ms', DEFAULT_PROBE['cooldown_ms'])
    if not _num(cd) or cd < 0:
        out.append('rules.probe.cooldown_ms: 0 이상이어야 함')


def _check_controls(controls: Any, out: list[str]) -> None:
    if not isinstance(controls, dict):
        out.append('controls: 객체가 아님')
        return
    for name, c in controls.items():
        w = f'controls.{name}'
        if c is None:
            continue  # 그 게임에 없는 조작
        if not isinstance(c, dict):
            out.append(f'{w}: 객체 또는 null이어야 함')
            continue
        if 'key' in c and not _text(c['key']):
            out.append(f'{w}.key: 비어 있지 않은 문자열이어야 함')
        if 'ms' in c and (not _num(c['ms']) or c['ms'] <= 0):
            out.append(f'{w}.ms: 양수여야 함')
        if name == 'look':
            u = c.get('units_per_degree')
            if u is not None and (not _num(u) or u <= 0):
                out.append(f'{w}.units_per_degree: null 또는 양수여야 함')


INPUT_MODES = ('os', 'virtual')
"""입력 모드. os는 SendInput(전경 필요, 한 번에 게임 하나), virtual은 게임 안 수신기(전경 불필요, 동시 실행)."""

DEFAULT_VIRTUAL_ARGS = ['-qa-input-port', '{port}', '-qa-input-token', '{token}']


def _check_input(spec: Any, out: list[str]) -> None:
    if not isinstance(spec, dict):
        out.append('input: 객체가 아님')
        return
    modes = spec.get('modes')
    if not isinstance(modes, list) or not modes or any(m not in INPUT_MODES for m in modes) \
            or len(set(modes)) != len(modes):
        out.append(f'input.modes: {list(INPUT_MODES)} 중에서 겹치지 않게 하나 이상')
        return
    if 'default' in spec and spec['default'] not in modes:
        out.append('input.default: input.modes에 있어야 함')
    args = spec.get('virtual_args')
    if args is not None:
        if 'virtual' not in modes:
            out.append('input.virtual_args: virtual 모드가 없는데 지정됨')
        if not isinstance(args, list) or not all(_text(a) for a in args):
            out.append('input.virtual_args: 문자열 목록이어야 함')
        elif not any('{port}' in a for a in args) or not any('{token}' in a for a in args):
            out.append('input.virtual_args: {port}와 {token}이 들어 있어야 함')


POSE_SOURCES = ('odometry',)
"""map.pose_source로 쓸 수 있는 자기 위치 출처. odometry는 보낸 입력(걸음 속도·시선 회전량)으로 추정한다."""


def _check_map(spec: Any, controls: Any, out: list[str]) -> None:
    """map 섹션(선택). 없으면 지도를 끈다는 뜻이라 검사하지 않는다. 모르는 키는 다른 섹션처럼 무시한다."""
    if spec is None:
        return
    if not isinstance(spec, dict):
        out.append('map: 객체가 아님')
        return
    source = spec.get('pose_source')
    if source not in POSE_SOURCES:
        out.append(f'map.pose_source: {list(POSE_SOURCES)} 중 하나여야 함')
        return
    if source == 'odometry':
        walk = spec.get('walk_mps')
        if not _num(walk) or walk <= 0:
            out.append('map.walk_mps: 양수여야 함')
        ctl = controls if isinstance(controls, dict) else {}
        look = ctl.get('look')
        u = look.get('units_per_degree') if isinstance(look, dict) else None
        if not _num(u) or u <= 0:
            out.append('map.pose_source: odometry에는 controls.look.units_per_degree(양수)가 필요함')
        fwd = ctl.get('forward')
        if not isinstance(fwd, dict) or 'key' not in fwd:
            out.append('map.pose_source: odometry에는 controls.forward.key가 필요함')


def validate_card(data: Any) -> list[str]:
    """카드의 문제 목록. 비어 있으면 올바른 카드다. 어떤 입력에도 예외를 던지지 않는다."""
    if not isinstance(data, dict):
        return ['카드가 객체(dict)가 아님']
    out: list[str] = []
    for f in REQUIRED_FIELDS:
        if f not in data:
            out.append(f'필수 필드 없음: {f}')
    if 'game' in data and not _text(data['game']):
        out.append('game: 비어 있지 않은 문자열이어야 함')
    if 'build' in data:
        b = data['build']
        if not isinstance(b, dict):
            out.append('build: 객체가 아님')
        else:
            for f in ('process', 'window_title'):
                if not _text(b.get(f)):
                    out.append(f'build.{f}: 비어 있지 않은 문자열이어야 함')
    for f in ('capabilities', 'objective_types'):
        if f in data and not isinstance(data[f], dict):
            out.append(f'{f}: 객체가 아님')
    if 'input' in data:
        _check_input(data['input'], out)
    if 'controls' in data:
        _check_controls(data['controls'], out)
    if 'map' in data:
        _check_map(data['map'], data.get('controls'), out)
    if 'states' in data:
        _check_states(data['states'], out)
    if 'transitions' in data:
        _check_transitions(data['transitions'], data.get('states'), out)
    if 'rules' in data:
        _check_rules(data['rules'], data.get('states'), out)
    if 'default_actions' in data:
        da = data['default_actions']
        if not isinstance(da, dict):
            out.append('default_actions: 객체가 아님')
        else:
            for k, v in da.items():
                if k not in STATE_CLASSES:
                    out.append(f'default_actions.{k}: STATE_CLASSES에 없음')
                if not _text(v):
                    out.append(f'default_actions.{k}: 비어 있지 않은 문자열이어야 함')
            states = data.get('states')
            if isinstance(states, dict):
                # I2: 카드에 나오는 모든 상태 부류에 기본 행동이 있어야 한다
                used = {st.get('class') for st in states.values()
                        if isinstance(st, dict) and isinstance(st.get('class'), str)}
                for cls in STATE_CLASSES:
                    if cls in used and cls not in da:
                        out.append(f'default_actions.{cls}: 상태 부류 {cls}의 기본 행동이 없음 (I2)')
    return out


@dataclass(frozen=True, eq=False)
class GameCard:
    """검증을 통과한 카드. 안의 데이터는 복사본이고, 조회 결과도 복사본이라 밖에서 못 바꾼다."""
    data: Any

    @classmethod
    def from_dict(cls, d: Any) -> 'GameCard':
        problems = validate_card(d)
        if problems:
            raise CardError(problems)
        return cls(copy.deepcopy(d))

    @classmethod
    def load(cls, path: Any) -> 'GameCard':
        """JSON 파일을 읽어 카드를 만든다. 읽기·해석 실패도 CardError."""
        try:
            with open(Path(path), encoding='utf-8') as f:
                d = json.load(f)
        except (OSError, ValueError) as e:
            raise CardError([f'카드를 읽을 수 없음: {e}']) from e
        return cls.from_dict(d)

    @property
    def game(self) -> str:
        return self.data['game']

    def states(self) -> tuple[str, ...]:
        return tuple(self.data['states'])

    def transitions(self) -> list[dict]:
        return copy.deepcopy(self.data['transitions'])

    def state_class(self, state: str) -> str:
        """상태의 부류. 'unknown'과 카드에 없는 이름은 'unknown'."""
        if state == UNKNOWN_STATE:
            return UNKNOWN_STATE
        st = self.data['states'].get(state)
        return st['class'] if st else UNKNOWN_STATE

    def control(self, name: str) -> Optional[dict]:
        """조작 설정. 없거나 null이면 None(그 게임에 없는 조작)."""
        c = self.data['controls'].get(name)
        return copy.deepcopy(c) if c is not None else None

    def map_config(self) -> Optional[dict]:
        """map 섹션의 사본. 섹션이 없으면 None(지도를 끈다)."""
        m = self.data.get('map')
        return copy.deepcopy(m) if m is not None else None

    def input_modes(self) -> tuple[str, ...]:
        """이 게임에서 쓸 수 있는 입력 모드. 카드에 적지 않으면 OS 입력만이다."""
        return tuple((self.data.get('input') or {}).get('modes') or ('os',))

    def default_input(self) -> str:
        spec = self.data.get('input') or {}
        return spec.get('default') or self.input_modes()[0]

    def resolve_input(self, requested: Optional[str]) -> str:
        """요청한 모드(None이면 기본값)를 돌려준다. 이 게임이 지원하지 않으면 ValueError."""
        mode = requested or self.default_input()
        if mode not in self.input_modes():
            raise ValueError(f'{self.game}은(는) 입력 모드 {mode}를 지원하지 않습니다 '
                             f'(지원: {", ".join(self.input_modes())})')
        return mode

    def virtual_args(self, port: int, token: str) -> list[str]:
        """가상 입력 수신기를 켜는 게임 실행 인자."""
        template = (self.data.get('input') or {}).get('virtual_args') or DEFAULT_VIRTUAL_ARGS
        return [a.replace('{port}', str(port)).replace('{token}', token) for a in template]

    def budget_ms(self, cls: str) -> int:
        """부류별 예산(ms). 카드에 없으면 복귀 표 기본값, 그것도 없으면 0(예산 없음)."""
        v = self.data['rules']['budgets_ms'].get(cls, DEFAULT_BUDGETS_MS.get(cls, 0))
        return int(v)

    def default_action(self, cls: str) -> Optional[str]:
        return self.data['default_actions'].get(cls)

    def is_forbidden(self, state: str) -> bool:
        """금지 목록에 있거나 부류가 forbidden이면 True."""
        if state in self.data['rules'].get('forbidden_states', []):
            return True
        return self.state_class(state) == 'forbidden'

    def probe_rules(self) -> dict:
        """탐침 설정. 카드에 적지 않은 값은 기본값."""
        p = copy.deepcopy(DEFAULT_PROBE)
        p.update(copy.deepcopy(self.data['rules'].get('probe', {})))
        return p
