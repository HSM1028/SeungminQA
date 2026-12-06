"""게임 카드: 게임별 사실(상태, 전이, 조작, 규칙)을 JSON으로 적은 것.

형식은 plans/2026-11-21_QA머신_계획/30_게임별_적용.md §4를 따른다.
표준 라이브러리와 agent.contracts만 쓴다.
"""
from __future__ import annotations

import copy
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from agent.contracts import MAX_HOLD_MS, MAX_MOVE, MOUSE_KEYS, STATE_CLASSES, UNKNOWN_STATE
from agent.perception.registry import flatten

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

_STEP_KEYS = ('tap', 'hold', 'wait', 'point', 'move')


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
    """macro 단계 하나: tap/hold/wait/point/move 중 정확히 하나.

    move는 마우스 상대 이동이다. 마우스 이동 사건이 와야 커서 위치를 읽는 게임에서 point 뒤에 쓴다."""
    if not isinstance(step, dict):
        out.append(f'{where}: 단계가 객체가 아님')
        return
    kinds = [k for k in _STEP_KEYS if k in step]
    if len(kinds) != 1:
        out.append(f'{where}: tap/hold/wait/point/move 중 하나만 있어야 함')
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
    elif kind == 'move':
        p = step['move']
        if (not isinstance(p, (list, tuple)) or len(p) != 2
                or not all(_int(c) and abs(c) <= MAX_MOVE for c in p)):
            out.append(f'{where}: move는 -{MAX_MOVE}..{MAX_MOVE} 정수의 [dx, dy]여야 함')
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
        else:
            for i, rule in enumerate(st['detect']):
                _check_detect_rule(f'{w}.detect[{i}]', rule, out)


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


POSITION_STUCK_KEYS = ('window_s', 'new_scene_frac', 'scene_bits', 'move_frac', 'rearm_frac', 'min_hz')


def _check_position_stuck(spec: Any, out: list[str]) -> None:
    """rules.position_stuck(자리 끼임 사건의 문턱). 없거나 False거나 아는 키만 담은 객체."""
    if spec is None or spec is False:
        return
    w = 'rules.position_stuck'
    if not isinstance(spec, dict):
        out.append(f'{w}: 객체 또는 false여야 함')
        return
    for k, v in spec.items():
        if k not in POSITION_STUCK_KEYS:
            out.append(f'{w}.{k}: 알 수 없는 이름')
        elif k == 'scene_bits':
            if not _int(v) or not 0 <= v <= 63:
                out.append(f'{w}.{k}: 0..63 정수여야 함')
        elif k in ('window_s', 'min_hz'):
            if not _num(v) or v <= 0:
                out.append(f'{w}.{k}: 양수여야 함')
        elif not _num(v) or not 0 <= v <= 1:
            out.append(f'{w}.{k}: 0..1이어야 함')
    new, rearm = spec.get('new_scene_frac', 0.04), spec.get('rearm_frac', 0.12)   # 탐지기 기본값과 같다
    if _num(new) and _num(rearm) and rearm < new:
        out.append(f'{w}.rearm_frac: new_scene_frac보다 작으면 같은 끼임을 관측마다 다시 낸다')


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
    _check_position_stuck(rules.get('position_stuck'), out)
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


EXPLORERS = ('sectors', 'visual')
"""map.explorer로 쓸 수 있는 탐색 방식. sectors는 지금의 탐색, visual은 깊이 지각을 쓰는 새 탐색."""

DEFAULT_EXPLORER = 'sectors'

DEFAULT_CAMERA = {'hfov_deg': 107.5, 'vfov_deg': 75, 'eye_m': 1.6}
"""map.camera가 없을 때의 값(아레나 기준). 화각은 도, eye_m은 눈높이(미터)."""

DEFAULT_NEAR_WALL = {'stop': 0.7, 'frames': 2}
"""perception.near_wall이 없을 때의 값. 문턱은 자리만 잡은 값이다."""

DEFAULT_DEPTH = {'model': 'depth-anything/Depth-Anything-V2-Small-hf', 'short_side': 308, 'hz': 5, 'strips': 16}
"""perception.depth가 없을 때의 값."""


def _check_camera(cam: Any, out: list[str]) -> None:
    if not isinstance(cam, dict):
        out.append('map.camera: 객체가 아님')
        return
    for k in DEFAULT_CAMERA:
        if k in cam and (not _num(cam[k]) or cam[k] <= 0):
            out.append(f'map.camera.{k}: 양수여야 함')


def _check_perception(spec: Any, out: list[str], screen: Any = None, states: Any = None, controls: Any = None) -> None:
    """perception 섹션(선택). 있는 항목만 검사하고, 모르는 키는 무시한다. screen은 카드의 screen 섹션(minimap_route의 roi 대체값 검사용),
    states는 카드의 states 섹션(knn.rules_only의 상태 이름 검사용)."""
    if not isinstance(spec, dict):
        out.append('perception: 객체가 아님')
        return
    for name in ('near_wall', 'depth', 'door', 'landmarks'):
        if name in spec and not isinstance(spec[name], dict):
            out.append(f'perception.{name}: 객체가 아님')
    nw = spec.get('near_wall')
    if isinstance(nw, dict):
        if 'stop' in nw and (not _num(nw['stop']) or not 0 <= nw['stop'] <= 1):
            out.append('perception.near_wall.stop: 0..1이어야 함')
        if 'frames' in nw and (not _int(nw['frames']) or nw['frames'] < 1):
            out.append('perception.near_wall.frames: 1 이상 정수여야 함')
    depth = spec.get('depth')
    if isinstance(depth, dict):
        if 'model' in depth and not _text(depth['model']):
            out.append('perception.depth.model: 비어 있지 않은 문자열이어야 함')
        if 'hz' in depth and (not _num(depth['hz']) or depth['hz'] <= 0):
            out.append('perception.depth.hz: 양수여야 함')
        for k in ('short_side', 'strips', 'near_frames', 'near_strips'):     # 픽셀 수, 띠 수, 장 수는 정수다
            if k in depth and (not _int(depth[k]) or depth[k] < 1):
                out.append(f'perception.depth.{k}: 1 이상 정수여야 함')
        for k in ('open_min', 'near_stop'):
            if k in depth and (not _num(depth[k]) or not 0 <= depth[k] <= 1):
                out.append(f'perception.depth.{k}: 0..1이어야 함')
    door = spec.get('door')
    if isinstance(door, dict):
        for k in ('hsv_lo', 'hsv_hi'):
            if k in door and (not isinstance(door[k], (list, tuple)) or len(door[k]) != 3
                              or not all(_num(c) for c in door[k])):
                out.append(f'perception.door.{k}: 길이 3의 숫자 목록이어야 함')
        for k in ('min_width', 'min_height'):
            if k in door and (not _num(door[k]) or not 0 <= door[k] <= 1):
                out.append(f'perception.door.{k}: 0..1이어야 함')
    marks = spec.get('landmarks')
    if isinstance(marks, dict):
        for kind, m in marks.items():
            if not _text(kind):
                out.append('perception.landmarks: 종류 이름은 비어 있지 않은 문자열이어야 함')
            if not isinstance(m, dict):
                out.append(f'perception.landmarks.{kind}: 객체가 아님')
                continue
            for k in ('hsv_lo', 'hsv_hi'):
                if (not isinstance(m.get(k), (list, tuple)) or len(m[k]) != 3
                        or not all(_num(c) for c in m[k])):
                    out.append(f'perception.landmarks.{kind}.{k}: 길이 3의 숫자 목록이어야 함')
            if not _num(m.get('min_area')) or not 0 <= m['min_area'] <= 1:
                out.append(f'perception.landmarks.{kind}.min_area: 0..1이어야 함')
            if 'height_m' in m and (not _num(m['height_m']) or m['height_m'] < 0):
                out.append(f'perception.landmarks.{kind}.height_m: 0 이상이어야 함')
    if spec.get('motion_roi') is not None:        # null은 없는 것과 같다
        _check_motion_roi(spec['motion_roi'], out)
    if spec.get('place_stuck') is not None:
        _check_place_stuck(spec['place_stuck'], out)
    if spec.get('knn') is not None:
        _check_knn(spec['knn'], out, states)
    if spec.get('minimap_route') is not None:
        _check_minimap_route(spec['minimap_route'], out, screen, controls)
    if spec.get('quest_marker') is not None:
        _check_quest_marker(spec['quest_marker'], out)
    if spec.get('marker_dist') is not None:
        _check_marker_dist(spec['marker_dist'], out)
        if spec.get('quest_marker') is None:
            out.append('perception.marker_dist: perception.quest_marker가 필요함')
    if spec.get('combat') is not None:
        _check_combat(spec['combat'], out)
    if spec.get('talk_sub') is not None:
        _check_combat(spec['talk_sub'], out, 'perception.talk_sub')
    if spec.get('hp_bar') is not None:
        _check_combat(spec['hp_bar'], out, 'perception.hp_bar')
    if spec.get('enemy_marker') is not None:
        _check_enemy_marker(spec['enemy_marker'], out)
    else:       # rtdetr의 link는 적 표시와 잇는다. 없으면 Agent를 만들 때에야 ValueError가 난다
        for concept, section in (spec.get('concepts') or {}).items():
            if any(e.get('detector') == 'rtdetr' and e.get('link') is True for e in section['detectors']):
                out.append(f'perception.concepts.{concept}: rtdetr의 link는 enemy_marker가 필요함')
    if spec.get('minimap_route') is None:       # minimap_openings는 화살표·경로 색·ROI를 minimap_route에서 가져온다
        for concept, section in (spec.get('concepts') or {}).items():
            if any(e.get('detector') == 'minimap_openings' for e in section['detectors']):
                out.append(f'perception.concepts.{concept}: minimap_openings는 minimap_route가 필요함')
    if spec.get('prompt_cue') is not None:
        _check_prompt_cue(spec['prompt_cue'], out)
    if spec.get('talk_cue') is not None:
        _check_prompt_cue(spec['talk_cue'], out, 'perception.talk_cue')
    if spec.get('burn_cue') is not None:
        _check_prompt_cue(spec['burn_cue'], out, 'perception.burn_cue')
    if spec.get('hp_number') is not None:
        _check_hp_number(spec['hp_number'], out)
    if spec.get('stance') is not None:
        _check_stance(spec['stance'], out)
    if spec.get('hit_direction') is not None:
        _check_hit_direction(spec['hit_direction'], out)
    if spec.get('ammo') is not None:
        _check_ammo(spec['ammo'], out, screen)
    if spec.get('prompts') is not None:
        _check_prompt_hud(spec['prompts'], out)
    if spec.get('skill') is not None:
        _check_skill_hud(spec['skill'], out)
    if spec.get('weapon') is not None:
        _check_weapon_hud(spec['weapon'], out)


DEFAULT_KNN = {'k': 3, 'min_confidence': 0.6}
"""perception.knn에서 적지 않은 값."""

MOTION_STATS = ('mean', 'median')
"""perception.motion_roi.stat으로 쓸 수 있는 값."""

DEFAULT_MOTION_LOW = 0.01
DEFAULT_MOTION_OK = 0.03
"""perception.motion_roi.low·ok를 적지 않았을 때의 값. runtime/monitors.py의 motion 문턱 기본값과 같다."""

DEFAULT_TEMPLATE_GT = 0.8
"""detect 규칙 template의 문턱(gt)을 적지 않았을 때의 값."""

DEFAULT_WINDOW_WAIT_S = 60
"""build.window_wait_s를 적지 않았을 때의 값."""

DEFAULT_OCR_LANG = 'eng'

_OCR_LANG = re.compile(r'^[A-Za-z_]+(\+[A-Za-z_]+)*$')


def _rect(v: Any) -> bool:
    """비율 좌표 [x0, y0, x1, y1]: 0..1이고 x0 < x1, y0 < y1."""
    return (isinstance(v, (list, tuple)) and len(v) == 4 and all(_num(c) and 0 <= c <= 1 for c in v)
            and v[0] < v[2] and v[1] < v[3])


_HSV_MAX = (179, 255, 255)


def _hsv(v: Any) -> bool:
    """OpenCV 단위의 HSV [h, s, v]: H 0..179, S·V 0..255."""
    return (isinstance(v, (list, tuple)) and len(v) == 3
            and all(_num(c) and 0 <= c <= m for c, m in zip(v, _HSV_MAX)))


def _check_motion_roi(spec: Any, out: list[str]) -> None:
    w = 'perception.motion_roi'
    if not isinstance(spec, dict):
        out.append(f'{w}: 객체가 아님')
        return
    exclude = spec.get('exclude', [])
    if not isinstance(exclude, list) or not all(_rect(r) for r in exclude):
        out.append(f'{w}.exclude: 비율 사각형 [x0, y0, x1, y1]의 목록이어야 함')
    if 'include' in spec and not _rect(spec['include']):
        out.append(f'{w}.include: 비율 사각형 [x0, y0, x1, y1]이어야 함')
    inc = spec.get('include', [0, 0, 1, 1])
    if _rect(inc) and isinstance(exclude, list) and any(
            _rect(r) and r[0] <= inc[0] and r[1] <= inc[1] and r[2] >= inc[2] and r[3] >= inc[3] for r in exclude):
        out.append(f'{w}.exclude: include 영역을 통째로 덮는 사각형이 있음(잴 곳이 남지 않는다)')
    if 'stat' in spec and spec['stat'] not in MOTION_STATS:
        out.append(f'{w}.stat: {list(MOTION_STATS)} 중 하나여야 함')
    for k in ('low', 'ok'):
        if k in spec and (not _num(spec[k]) or not 0 <= spec[k] <= 1):
            out.append(f'{w}.{k}: 0..1이어야 함')
    low = spec.get('low', DEFAULT_MOTION_LOW)
    ok = spec.get('ok', DEFAULT_MOTION_OK)
    if _num(low) and _num(ok) and low > ok:
        out.append(f'{w}: low가 ok보다 클 수 없음')


def _check_place_stuck(spec: Any, out: list[str]) -> None:
    """perception.place_stuck: StuckMonitor의 place 해시 뒷받침. 두 키 모두 필수."""
    w = 'perception.place_stuck'
    if not isinstance(spec, dict):
        out.append(f'{w}: 객체가 아님')
        return
    if not _int(spec.get('max_bits')) or not 0 <= spec['max_bits'] <= 64:
        out.append(f'{w}.max_bits: 0..64 정수여야 함(필수)')
    if not _int(spec.get('after_ms')) or not 1000 <= spec['after_ms'] <= 120000:
        out.append(f'{w}.after_ms: 1000..120000 정수여야 함(필수)')


def _check_knn(spec: Any, out: list[str], states: Any = None) -> None:
    w = 'perception.knn'
    if not isinstance(spec, dict):
        out.append(f'{w}: 객체가 아님')
        return
    if not _text(spec.get('path')):
        out.append(f'{w}.path: 비어 있지 않은 문자열이어야 함')
    if 'k' in spec and (not _int(spec['k']) or spec['k'] < 1):
        out.append(f'{w}.k: 1 이상 정수여야 함')
    if 'min_confidence' in spec and (not _num(spec['min_confidence']) or not 0 <= spec['min_confidence'] <= 1):
        out.append(f'{w}.min_confidence: 0..1이어야 함')
    if 'rules_only' in spec:
        ro = spec['rules_only']
        if not isinstance(ro, list) or not all(_text(s) for s in ro):
            out.append(f'{w}.rules_only: 상태 이름(비어 있지 않은 문자열)의 목록이어야 함')
        elif isinstance(states, dict):
            for s in ro:
                if s not in states:
                    out.append(f'{w}.rules_only: {s!r}은 states에 없음')


def _check_minimap_route(spec: Any, out: list[str], screen: Any = None, controls: Any = None) -> None:
    """perception.minimap_route: 미니맵 화살표·경로의 색과 ROI 픽셀 문턱. 코어 기본값이 없어 필수 키를 모두 본다."""
    w = 'perception.minimap_route'
    if not isinstance(spec, dict):
        out.append(f'{w}: 객체가 아님')
        return
    for name, counts in (('arrow', ()), ('route', ('min_extent_px', 'min_area_px'))):
        sec = spec.get(name)
        ws = f'{w}.{name}'
        if not isinstance(sec, dict):
            out.append(f'{ws}: 객체여야 함(필수)')
            continue
        ok = True
        for k in ('hsv_lo', 'hsv_hi'):
            if not _hsv(sec.get(k)):
                ok = False
                out.append(f'{ws}.{k}: [H 0..179, S 0..255, V 0..255] 숫자 세 개여야 함')
        if ok and any(lo > hi for lo, hi in zip(sec['hsv_lo'], sec['hsv_hi'])):
            out.append(f'{ws}: hsv_lo가 hsv_hi보다 큰 채널이 있음(색상은 돌아 넘지 않는다)')
        for k in counts:
            if not _int(sec.get(k)) or sec[k] < 0:
                out.append(f'{ws}.{k}: 0 이상 정수여야 함')
    route = spec.get('route')
    if isinstance(route, dict) and route.get('close_px') is not None:
        if not _int(route['close_px']) or not 0 <= route['close_px'] <= 31:
            out.append(f'{w}.route.close_px: 0..31 정수여야 함')
    if spec.get('branch_ring_px') is not None:
        if not _int(spec['branch_ring_px']) or not 0 <= spec['branch_ring_px'] <= 200:
            out.append(f'{w}.branch_ring_px: 0..200 정수여야 함')
    if spec.get('turn_deadzone_deg') is not None:
        if not _num(spec['turn_deadzone_deg']) or not 0 <= spec['turn_deadzone_deg'] <= 45:
            out.append(f'{w}.turn_deadzone_deg: 0..45 숫자여야 함')
    if spec.get('detour') is not None:
        wd = f'{w}.detour'
        dt = spec['detour']
        if not isinstance(dt, dict):
            out.append(f'{wd}: 객체여야 함')
        else:
            bout, step, mx, flip, walk = (dt.get(k) for k in ('bout_ms', 'step_deg', 'max_deg', 'flip_deg', 'walk_ms'))
            if not _int(bout) or not 0 <= bout <= 60000:
                out.append(f'{wd}.bout_ms: 0..60000 정수여야 함(필수)')
            step_ok = _num(step) and 1 <= step <= 180
            if not step_ok:
                out.append(f'{wd}.step_deg: 1..180 숫자여야 함(필수)')
            max_ok = _num(mx) and (step if step_ok else 1) <= mx <= 180
            if not max_ok:
                out.append(f'{wd}.max_deg: step_deg 이상 180 이하 숫자여야 함(필수)')
            # flip_deg가 한 번 도는 각도보다 작으면 걸음마다 쪽이 바뀐다
            if not _num(flip) or not max(30, mx if max_ok else 30) <= flip <= 1080:
                out.append(f'{wd}.flip_deg: 30 이상, max_deg 이상, 1080 이하 숫자여야 함(필수)')
            if not _int(walk) or not 100 <= walk <= 10000:
                out.append(f'{wd}.walk_ms: 100..10000 정수여야 함(필수)')
            jmax, jcut = dt.get('jump_max'), dt.get('jump_cut_ms')
            if jmax is not None and (not _int(jmax) or jmax < 1):
                out.append(f'{wd}.jump_max: 1 이상 정수여야 함')
            if jcut is not None and (not _num(jcut) or not 0 <= jcut <= 10000):
                out.append(f'{wd}.jump_cut_ms: 0..10000 숫자여야 함')
    if spec.get('stall') is not None:
        wt = f'{w}.stall'
        st = spec['stall']
        if not isinstance(st, dict):
            out.append(f'{wt}: 객체여야 함')
        else:
            top, rpx, lag, still, stall = (st.get(k) for k in ('top_band', 'arrow_r_px', 'lag_ms', 'still_max', 'stall_ms'))
            if not _num(top) or not 0 <= top < 1:
                out.append(f'{wt}.top_band: 0 이상 1 미만 숫자여야 함(필수)')
            if not _int(rpx) or not 0 <= rpx <= 100:
                out.append(f'{wt}.arrow_r_px: 0..100 정수여야 함(필수)')
            if not _int(lag) or not 200 <= lag <= 5000:
                out.append(f'{wt}.lag_ms: 200..5000 정수여야 함(필수)')
            if not _num(still) or not 0 <= still <= 15:
                out.append(f'{wt}.still_max: 0..15 숫자여야 함(필수)')
            if not _int(stall) or not 500 <= stall <= 60000:
                out.append(f'{wt}.stall_ms: 500..60000 정수여야 함(필수)')
    if spec.get('threat') is not None:
        wh = f'{w}.threat'
        th = spec['threat']
        if not isinstance(th, dict):
            out.append(f'{wh}: 객체여야 함')
        else:
            ok = True
            for k in ('hsv_lo', 'hsv_hi'):
                v = th.get(k)
                if not (isinstance(v, (list, tuple)) and len(v) == 3 and all(_int(c) for c in v)
                        and all(0 <= c <= m for c, m in zip(v, (180, 255, 255)))):
                    ok = False
                    out.append(f'{wh}.{k}: [H 0..180, S 0..255, V 0..255] 정수 세 개여야 함(필수)')
            if ok and any(lo > hi for lo, hi in zip(th['hsv_lo'], th['hsv_hi'])):
                out.append(f'{wh}: hsv_lo가 hsv_hi보다 큰 채널이 있음')
            a = th.get('area_px')
            if not (isinstance(a, (list, tuple)) and len(a) == 2 and all(_int(c) and c > 0 for c in a) and a[0] <= a[1]):
                out.append(f'{wh}.area_px: 0 < 최소 <= 최대인 정수 두 개여야 함(필수)')
            if not _num(th.get('min_dist_px')) or th['min_dist_px'] < 0:
                out.append(f'{wh}.min_dist_px: 0 이상 숫자여야 함(필수)')
            if not _num(th.get('top_band')) or not 0 <= th['top_band'] <= 1:
                out.append(f'{wh}.top_band: 0..1 숫자여야 함(필수)')
            if not _num(th.get('hold_px')) or th['hold_px'] <= 0:
                out.append(f'{wh}.hold_px: 0보다 큰 숫자여야 함(필수)')
            if not _num(th.get('front_deg')) or not 0 < th['front_deg'] <= 180:
                out.append(f'{wh}.front_deg: 0 초과 180 이하 숫자여야 함(필수)')
            if not _num(th.get('hold_ms')) or th['hold_ms'] <= 0:
                out.append(f'{wh}.hold_ms: 0보다 큰 숫자여야 함(필수)')
            if not _num(th.get('face_deadzone_deg')) or th['face_deadzone_deg'] < 0:
                out.append(f'{wh}.face_deadzone_deg: 0 이상 숫자여야 함(필수)')
            # cooldown_ms < hold_ms면 멈춤이 끝나자마자(0이면 한 걸음 뒤) 다시 멈춰 같은 아이콘 앞에서 끝없이 선다
            hold = th.get('hold_ms')
            floor = hold if _num(hold) and hold > 0 else 0
            if not _num(th.get('cooldown_ms')) or th['cooldown_ms'] < floor:
                out.append(f'{wh}.cooldown_ms: hold_ms 이상 숫자여야 함(필수. 이보다 작으면 같은 아이콘 앞에서 끝없이 멈춤)')
            if th.get('alert') is not None:
                wa = f'{wh}.alert'
                al = th['alert']
                if not isinstance(al, dict):
                    out.append(f'{wa}: 객체여야 함')
                else:
                    rs = al.get('hsv_ranges')
                    if not (isinstance(rs, (list, tuple)) and rs):
                        out.append(f'{wa}.hsv_ranges: 비어 있지 않은 [lo, hi] 목록이어야 함(필수)')
                    else:
                        for i, r in enumerate(rs):
                            pair_ok = isinstance(r, (list, tuple)) and len(r) == 2
                            bound_ok = pair_ok and all(
                                isinstance(v, (list, tuple)) and len(v) == 3 and all(_int(c) for c in v)
                                and all(0 <= c <= m for c, m in zip(v, (180, 255, 255))) for v in r)
                            if not bound_ok:
                                out.append(f'{wa}.hsv_ranges[{i}]: [lo, hi] 두 개, 각각 [H 0..180, S 0..255, V 0..255] 정수 세 개여야 함')
                            elif any(lo > hi for lo, hi in zip(r[0], r[1])):
                                out.append(f'{wa}.hsv_ranges[{i}]: lo가 hi보다 큰 채널이 있음')
                    a = al.get('area_px')
                    if not (isinstance(a, (list, tuple)) and len(a) == 2 and all(_int(c) and c > 0 for c in a) and a[0] <= a[1]):
                        out.append(f'{wa}.area_px: 0 < 최소 <= 최대인 정수 두 개여야 함(필수)')
                    if not _int(al.get('max_side_px')) or al['max_side_px'] <= 0:
                        out.append(f'{wa}.max_side_px: 양의 정수여야 함(필수)')
            if th.get('watch') is not None:
                ww = f'{wh}.watch'
                wc = th['watch']
                if not isinstance(wc, dict):
                    out.append(f'{ww}: 객체여야 함')
                else:
                    if not _num(wc.get('face_deg')) or not 0 < wc['face_deg'] <= 180:
                        out.append(f'{ww}.face_deg: 0 초과 180 이하 숫자여야 함(필수)')
                    if not _num(wc.get('exit_px')) or wc['exit_px'] <= 0:
                        out.append(f'{ww}.exit_px: 0보다 큰 숫자여야 함(필수)')
                    if not _num(wc.get('max_ms')) or wc['max_ms'] < 1000:
                        out.append(f'{ww}.max_ms: 1000 이상 숫자여야 함(필수)')
                    ctl = controls if isinstance(controls, dict) else {}
                    for c in ('forward', 'back', 'left', 'right'):
                        if not isinstance(ctl.get(c), dict) or 'key' not in ctl[c]:
                            out.append(f'{ww}: controls.{c}.key가 있어야 함(w·a·s·d로 걷는다)')
    if spec.get('floor') is not None:
        _check_floor(spec['floor'], out, f'{w}.floor')
    if spec.get('scan') is not None:
        wsc = f'{w}.scan'
        sc = spec['scan']
        if not isinstance(sc, dict):
            out.append(f'{wsc}: 객체여야 함')
        else:
            if not _num(sc.get('near_m')) or sc['near_m'] <= 0:
                out.append(f'{wsc}.near_m: 0보다 큰 숫자여야 함(필수)')
            if not _num(sc.get('marker_deg')) or not 0 < sc['marker_deg'] <= 90:
                out.append(f'{wsc}.marker_deg: 0 초과 90 이하 숫자여야 함(필수)')
            offs = sc.get('offsets_deg')
            if not (isinstance(offs, (list, tuple)) and offs and all(_num(o) and 0 < o < 180 for o in offs)):
                out.append(f'{wsc}.offsets_deg: 비어 있지 않은 목록이고 원소가 모두 0 초과 180 미만 숫자여야 함(필수)')
            if not _num(sc.get('walk_ms')) or sc['walk_ms'] < 200:
                out.append(f'{wsc}.walk_ms: 200 이상 숫자여야 함(필수)')
            if not _num(sc.get('max_ms')) or sc['max_ms'] < 1000:
                out.append(f'{wsc}.max_ms: 1000 이상 숫자여야 함(필수)')
        if spec.get('detour') is None:
            out.append(f'{wsc}: detour가 있어야 함(벽 훑기가 돌아가기 걸음을 대신한다)')
    arrow = spec.get('arrow')
    if isinstance(arrow, dict):
        a = arrow.get('area_px')
        if not (isinstance(a, (list, tuple)) and len(a) == 2 and all(_int(c) for c in a) and 0 <= a[0] <= a[1]):
            out.append(f'{w}.arrow.area_px: 0 <= 최소 <= 최대인 정수 두 개여야 함')
    if not _int(spec.get('look_px')) or spec['look_px'] < 1:
        out.append(f'{w}.look_px: 1 이상 정수여야 함')
    if not _num(spec.get('seed_slack_px')) or spec['seed_slack_px'] < 0:
        out.append(f'{w}.seed_slack_px: 0 이상이어야 함')
    if 'bottom_band' in spec and (not _num(spec['bottom_band']) or not 0 <= spec['bottom_band'] < 1):
        out.append(f'{w}.bottom_band: 0 이상 1 미만이어야 함')
    if 'roi' in spec:
        if not _rect(spec['roi']):
            out.append(f'{w}.roi: 비율 사각형 [x0, y0, x1, y1]이어야 함')
    else:
        rois = screen.get('hud_rois') if isinstance(screen, dict) else None
        if not isinstance(rois, dict) or not _rect(rois.get('minimap')):
            out.append(f'{w}.roi: 없으면 screen.hud_rois.minimap(비율 사각형)이 필요함')


def _check_floor(fl: Any, out: list[str], w: str) -> None:
    """perception.minimap_route.floor: 미니맵 목표 아이콘의 층(갈매기표 ^/v)을 읽는 값. 모든 키가 필수다(코어 기본값 없음)."""
    if not isinstance(fl, dict):
        out.append(f'{w}: 객체여야 함')
        return
    ok = True
    for k in ('hsv_lo', 'hsv_hi'):
        v = fl.get(k)
        if not (isinstance(v, (list, tuple)) and len(v) == 3 and all(_int(c) for c in v)
                and all(0 <= c <= m for c, m in zip(v, (179, 255, 255)))):
            ok = False
            out.append(f'{w}.{k}: [H 0..179, S 0..255, V 0..255] 정수 세 개여야 함(필수)')
    if ok and any(lo > hi for lo, hi in zip(fl['hsv_lo'], fl['hsv_hi'])):
        out.append(f'{w}: hsv_lo가 hsv_hi보다 큰 채널이 있음')

    v = fl.get('tick_rows')     # (gap, 높이): 순서 조건 없음. 높이 0이면 갈매기표 띠가 비어 늘 up이므로 1 이상
    if not (isinstance(v, (list, tuple)) and len(v) == 2 and _int(v[0]) and v[0] >= 0 and _int(v[1]) and v[1] >= 1):
        out.append(f'{w}.tick_rows: (gap 0 이상, 높이 1 이상) 정수 두 개여야 함(필수)')
    v = fl.get('tick_mass')     # (최소, 최대): 최소 0이면 빈 띠도 갈매기표라 1 이상
    if not (isinstance(v, (list, tuple)) and len(v) == 2 and all(_int(c) for c in v) and 1 <= v[0] <= v[1]):
        out.append(f'{w}.tick_mass: 1 <= 최소 <= 최대인 정수 두 개여야 함(필수)')
    v = fl.get('icon_px')
    if not (isinstance(v, (list, tuple)) and len(v) == 4 and all(_int(c) and c > 0 for c in v) and v[0] <= v[1] and v[2] <= v[3]):
        out.append(f'{w}.icon_px: (w_min, w_max, h_min, h_max) 양의 정수 네 개여야 함(필수)')
    for k, lo, hi in (('narrow_w', 1, 30), ('merged_rows', 1, 30), ('gap_mass', 0, 30), ('far_rows', 0, 30), ('far_mass', 0, 200),
                      ('window', 1, 200), ('min_known', 1, 200)):
        if not _int(fl.get(k)) or not lo <= fl[k] <= hi:
            out.append(f'{w}.{k}: {lo}..{hi} 정수여야 함(필수)')
    if _int(fl.get('window')) and _int(fl.get('min_known')) and fl['min_known'] > fl['window']:
        out.append(f'{w}.min_known: window 이하여야 함(더 크면 늘 unknown)')
    if not _num(fl.get('dx_px')) or not 0 <= fl['dx_px'] <= 30:
        out.append(f'{w}.dx_px: 0..30 숫자여야 함(필수)')
    if not _num(fl.get('top_band')) or not 0 <= fl['top_band'] < 1:
        out.append(f'{w}.top_band: 0 이상 1 미만 숫자여야 함(필수)')


DEFAULT_QUEST_MARKER = {'ref_width': 1280, 'aspect': [0.75, 1.33], 'min_fill': 0.6, 'min_hole': 0.0, 'exclude': [],
                        'edge_margin': 0.035, 'behind_y': 0.9}
"""perception.quest_marker에서 적지 않은 값."""

DEFAULT_MARKER_DIST = {'box_px': [-24, 10, 24, 27], 'ref_width': 1280, 'scale': 5, 'level': 0.75,
                       'chars': '0123456789M', 'pattern': r'^(\d{1,4})M$', 'hz': 2.0}
"""perception.marker_dist에서 적지 않은 값."""

DEFAULT_HP_NUMBER = {'ref_width': 1280, 'level': 0.6, 'match_min': 0.75, 'tol': 3, 'stale_reads': 20}
"""perception.hp_number에서 적지 않은 값."""

DEFAULT_STANCE = {'ref_width': 1280, 'red_min': 140, 'max_w': 20, 'confirm': 2, 'stale_reads': 10}
"""perception.stance에서 적지 않은 값."""

DEFAULT_HIT_DIRECTION = {'center': [0.5, 0.5], 'ref_width': 1280, 'red_min': 150, 'red_over': 80, 'bin_deg': 5,
                         'edge_min': 8, 'conc': 0.8, 'min_bins': 4, 'min_px': 60}
"""perception.hit_direction에서 적지 않은 값."""

DEFAULT_AMMO = {'ref_width': 1280, 'cyan': [110, 110, 40], 'glyph_h': [14, 26], 'glyph_w': [3, 18], 'match_min': 0.7,
                'margin': 0.02, 'low_total': 10, 'red': [170, 100, 90], 'red_glyph_h': [11, 24],
                'red_glyph_w': [3, 16], 'red_margin': 0.04, 'red_gap': 20, 'red_inner': 8}
"""perception.ammo에서 적지 않은 값. rect는 적지 않으면 screen.hud_rois.ammo다."""

DEFAULT_PROMPT_HUD = {'ref_width': 1280, 'red': [130, 60, 50], 'min_pixels': 80, 'match_min': 0.9}
"""perception.prompts에서 적지 않은 값."""

DEFAULT_SKILL_HUD = {'cyan': [110, 110, 40], 'ready_gt': 0.06}
"""perception.skill에서 적지 않은 값."""

PROMPT_HUD_SIGNALS = ('in_vehicle', 'weapon_drawn')
"""perception.prompts.signals에 있어야 하는 신호 이름."""

DEFAULT_WEAPON_HUD = {'ref_width': 1280, 'red': [130, 60, 50], 'min_pixels': 150, 'match_min': 0.65, 'margin': 0.15}
"""perception.weapon에서 적지 않은 값."""

WEAPON_CLASSES = ('pistol', 'smg', 'rifle', 'shotgun', 'sniper', 'melee')
"""perception.weapon.templates[].class로 쓸 수 있는 값."""

DEFAULT_COMBAT = {'on_frames': 3, 'off_frames': 10}
"""perception.combat에서 적지 않은 값."""

DEFAULT_ENEMY_MARKER = {'ref_width': 1280, 'aspect': [0.5, 1.5], 'fill': [0.6, 1.0], 'aim_dy': 0.0, 'exclude': []}
"""perception.enemy_marker에서 적지 않은 값."""

DEFAULT_PROMPT_CUE = {'gt': 0.7, 'ref_width': 1280, 'deny_gt': 0.1}
"""perception.prompt_cue에서 적지 않은 값."""

DEFAULT_MISSION = {
    'threat': {},                                 # 위협 대응 제어기(D60). 값과 검사는 agent.control.threat가 갖는다
    'strategy': {},                               # 사망 뒤 전략 전환(D60). 검사는 agent.slm.strategy가 갖는다
    'prompt': {'min_chars': 3, 'fresh_ms': 1500, 'retry_ms': 1500, 'tries': 2, 'block_ms': 60000},
    'quest': {'stable_reads': 2, 'min_change': 0.25, 'min_chars': 6},
    'choice': {'cooldown_ms': 1200, 'repeat_max': 4},
    'marker': {'align_deg': 30, 'turn_gain': 0.8, 'forward_ms': 700},
    'combat': {'fire_ms': 80, 'fire_interval_ms': 250, 'align_deg': 2.0, 'turn_gain': 0.7, 'pitch_scale': 1.0,
               'max_pitch_deg': 20, 'engage_ms': 1500, 'yield_ms': 2500, 'lost_ms': 500},
    'dist_bias': {'step_m': 25, 'worse_hold_ms': 3000, 'turn_until_ms': 8000, 'keep_until_ms': 20000,
                  'turn_cooldown_ms': 15000, 'fresh_ms': 5000},
    'loop_heading': {'offsets_deg': [-20, 20, -60, 60, -100, 100], 'loops': 2, 'loop_window_ms': 180000,
                     'heading_ms': 25000, 'step_m': 25, 'far_m': 75, 'fail_hold_ms': 3000, 'fresh_ms': 5000,
                     'settle_ms': 100, 'max_resend': 5, 'min_walk_ms': 10000, 'max_interrupts': 5, 'seek_deg': 60,
                     'seek_behind_deg': 150, 'seek_ms': 2000, 'seek_turn_max_deg': 360, 'seek_max_sends': 12,
                     'exhausted_reset_ms': 120000, 'exhausted_reset_ends': 4, 'objective_reset_m': 100,
                     'stall_ms': 75000, 'stall_near_m': 100},
    'talk_hold': {'idle_ms': 20000, 'max_ms': 180000, 'confirm_ms': 10000, 'block_ms': [60000, 120000, 300000]},
    'damage': {'back_ms': 1500, 'forward_ms': 2500, 'refractory_ms': 6000},
    'retreat': {'run_ms': 3500, 'settle_ms': 1000, 'max_retreats': 3, 'hold_max_ms': 45000},
    'stealth': {'deaths': 2, 'tap_ms': 150, 'settle_ms': 1000, 'block': ['sprint'], 'restore_ms': 3000, 'cooldown_ms': 10000,
                'max_taps': 5},
    'weapon': {},
    'crouch': {},
    'safety_gate': {'after_combat_ms': 10000, 'threat_ms': 2000, 'confirm': 2, 'stale_ms': 5000, 'unknown_rest_ms': 3000},
    'skill': {},
    'upper_escape': {},                           # 위층 목표 맴돌이 벗어나기. 기본값은 agent.runtime.mission_upper가 갖는다
    'nav': {},                                    # 길 찾기 선택기(Navigator). 기본값과 검사는 agent.runtime.navigator가 갖는다
}
"""mission 절에서 적지 않은 값. 절이 카드에 있을 때만 채운다."""

SKILL_KEYS = {'gadget': 'mouse_middle', 'dodge': 'ctrl', 'special': 'q'}
"""mission.skill 하위 절의 key는 이 값만 쓴다(사용자가 허용한 입력)."""

SKILL_DEFAULTS = {
    'gadget': {'tap_ms': 80, 'cooldown_ms': 31000, 'align_deg': 10, 'dist_m': [8, 25]},
    'dodge': {'tap_ms': 80, 'move_ms': 250, 'cooldown_ms': 3500, 'hit_ms': 2000},
    'special': {'tap_ms': 80, 'cooldown_ms': 21000, 'align_deg': 10, 'near_m': 10},
}
"""mission.skill 하위 절에서 적지 않은 값. cooldown_ms는 하한이기도 하다(감시기 input_watchdog.SKILL_COOLDOWN_NS보다 여유를 둔 값)."""


def _pair(v: Any, lo_ok: Any) -> bool:
    """숫자 두 개 [최소, 최대] (최소 <= 최대). lo_ok는 각 값이 만족할 조건."""
    return (isinstance(v, (list, tuple)) and len(v) == 2 and all(_num(c) and lo_ok(c) for c in v)
            and v[0] <= v[1])


def _check_quest_marker(spec: Any, out: list[str]) -> None:
    """perception.quest_marker: 목표 마커의 색·크기·시야각. hsv_lo·hsv_hi·size_px·hfov_deg는 필수."""
    w = 'perception.quest_marker'
    if not isinstance(spec, dict):
        out.append(f'{w}: 객체가 아님')
        return
    ok = True
    for k in ('hsv_lo', 'hsv_hi'):
        if not _hsv(spec.get(k)):
            ok = False
            out.append(f'{w}.{k}: [H 0..179, S 0..255, V 0..255] 숫자 세 개여야 함')
    if ok and any(lo > hi for lo, hi in zip(spec['hsv_lo'], spec['hsv_hi'])):
        out.append(f'{w}: hsv_lo가 hsv_hi보다 큰 채널이 있음(색상은 돌아 넘지 않는다)')
    if not _pair(spec.get('size_px'), lambda c: c > 0):
        out.append(f'{w}.size_px: 0 < 최소 <= 최대인 숫자 두 개여야 함')
    if not _num(spec.get('hfov_deg')) or not 0 < spec['hfov_deg'] <= 360:
        out.append(f'{w}.hfov_deg: 0 초과 360 이하여야 함(필수)')
    if 'ref_width' in spec and (not _int(spec['ref_width']) or spec['ref_width'] < 1):
        out.append(f'{w}.ref_width: 1 이상 정수여야 함')
    if 'aspect' in spec and not _pair(spec['aspect'], lambda c: c > 0):
        out.append(f'{w}.aspect: 0 < 최소 <= 최대인 숫자 두 개여야 함')
    for k in ('min_fill', 'min_hole'):
        if k in spec and (not _num(spec[k]) or not 0 <= spec[k] <= 1):
            out.append(f'{w}.{k}: 0..1이어야 함')
    if 'exclude' in spec and (not isinstance(spec['exclude'], list) or not all(_rect(r) for r in spec['exclude'])):
        out.append(f'{w}.exclude: 비율 사각형 [x0, y0, x1, y1]의 목록이어야 함')
    if 'edge_margin' in spec and (not _num(spec['edge_margin']) or not 0 <= spec['edge_margin'] < 0.5):
        out.append(f'{w}.edge_margin: 0 이상 0.5 미만이어야 함')
    if 'behind_y' in spec and (not _num(spec['behind_y']) or not 0 < spec['behind_y'] <= 1):
        out.append(f'{w}.behind_y: 0 초과 1 이하여야 함')
    if spec.get('ring') is not None:
        _check_marker_ring(spec['ring'], out)


def _check_marker_ring(spec: Any, out: list[str]) -> None:
    """perception.quest_marker.ring: 고리 아이콘 템플릿·색·문턱(필수 넷), near(선택 bool)."""
    w = 'perception.quest_marker.ring'
    if not isinstance(spec, dict):
        out.append(f'{w}: 객체가 아님')
        return
    if not _text(spec.get('template')):
        out.append(f'{w}.template: 비어 있지 않은 경로 문자열이어야 함')
    ok = True
    for k in ('hsv_lo', 'hsv_hi'):
        if not _hsv(spec.get(k)):
            ok = False
            out.append(f'{w}.{k}: [H 0..179, S 0..255, V 0..255] 숫자 세 개여야 함')
    if ok and any(lo > hi for lo, hi in zip(spec['hsv_lo'], spec['hsv_hi'])):
        out.append(f'{w}: hsv_lo가 hsv_hi보다 큰 채널이 있음(색상은 돌아 넘지 않는다)')
    if not _num(spec.get('gt')) or not 0 < spec['gt'] < 1:
        out.append(f'{w}.gt: 0 초과 1 미만이어야 함(필수)')
    if 'near' in spec and not isinstance(spec['near'], bool):
        out.append(f'{w}.near: true·false여야 함')


def _check_marker_dist(spec: Any, out: list[str]) -> None:
    """perception.marker_dist: 목표 마커 아래 거리 글자(예: 500M)를 읽는 영역과 이진화·해석 값. 모두 선택."""
    w = 'perception.marker_dist'
    if not isinstance(spec, dict):
        out.append(f'{w}: 객체가 아님')
        return
    box = spec.get('box_px', DEFAULT_MARKER_DIST['box_px'])
    if (not isinstance(box, (list, tuple)) or len(box) != 4 or not all(_num(c) for c in box)
            or not box[0] < box[2] or not box[1] < box[3]):
        out.append(f'{w}.box_px: 마커 중심 기준 [x0, y0, x1, y1] 숫자 네 개여야 함(x0 < x1, y0 < y1)')
    if 'ref_width' in spec and (not _int(spec['ref_width']) or spec['ref_width'] < 1):
        out.append(f'{w}.ref_width: 1 이상 정수여야 함')
    if 'scale' in spec and (not _int(spec['scale']) or not 1 <= spec['scale'] <= 10):
        out.append(f'{w}.scale: 1..10 정수여야 함')
    if 'level' in spec and (not _num(spec['level']) or not 0 < spec['level'] < 1):
        out.append(f'{w}.level: 0 초과 1 미만이어야 함')
    if 'chars' in spec and not _text(spec['chars']):
        out.append(f'{w}.chars: 비어 있지 않은 문자열이어야 함')
    if 'pattern' in spec:
        try:
            groups = re.compile(spec['pattern']).groups if isinstance(spec['pattern'], str) else None
        except re.error:
            groups = None
        if groups != 1:
            out.append(f'{w}.pattern: 올바른 정규식이고 묶음(group)이 정확히 하나여야 함')
    if 'hz' in spec and (not _num(spec['hz']) or spec['hz'] <= 0):
        out.append(f'{w}.hz: 양수여야 함')
    if spec.get('grid_m') is not None and (not _int(spec['grid_m']) or spec['grid_m'] < 1):
        out.append(f'{w}.grid_m: 1 이상 정수여야 함')
    if 'grid_from_m' in spec and (not _int(spec['grid_from_m']) or spec['grid_from_m'] < 0):
        out.append(f'{w}.grid_from_m: 0 이상 정수여야 함')


def _check_combat(spec: Any, out: list[str], w: str = 'perception.combat') -> None:
    """perception.combat(전투 HUD)·perception.talk_sub(대사 자막)·perception.hp_bar(체력 막대): 색 비율 검사 목록과 히스테리시스 프레임 수. checks는 필수."""
    if not isinstance(spec, dict):
        out.append(f'{w}: 객체가 아님')
        return
    checks = spec.get('checks')
    if not isinstance(checks, list) or not checks:
        out.append(f'{w}.checks: 1개 이상의 객체 목록이어야 함')
    else:
        for i, c in enumerate(checks):
            wc = f'{w}.checks[{i}]'
            if not isinstance(c, dict):
                out.append(f'{wc}: 객체가 아님')
                continue
            if not _rect(c.get('rect')):
                out.append(f'{wc}.rect: 비율 사각형 [x0, y0, x1, y1]이어야 함')
            if not _num(c.get('gt')) or not 0 <= c['gt'] <= 1:
                out.append(f'{wc}.gt: 0..1이어야 함(필수)')
            ranges = c.get('ranges')
            if not isinstance(ranges, list) or not ranges:
                out.append(f'{wc}.ranges: 색 범위 [[h, s, v], [h, s, v]]의 목록(1개 이상)이어야 함')
                continue
            for j, r in enumerate(ranges):
                if (not isinstance(r, (list, tuple)) or len(r) != 2 or not _hsv(r[0]) or not _hsv(r[1])):
                    out.append(f'{wc}.ranges[{j}]: [[H, S, V], [H, S, V]] 두 점이어야 함(H 0..179, S·V 0..255)')
                elif any(lo > hi for lo, hi in zip(r[0], r[1])):
                    out.append(f'{wc}.ranges[{j}]: lo가 hi보다 큰 채널이 있음(색상은 돌아 넘지 않는다. 빨강은 범위 둘로)')
    for k in DEFAULT_COMBAT:
        if k in spec and (not _int(spec[k]) or spec[k] < 1):
            out.append(f'{w}.{k}: 1 이상 정수여야 함')
    if spec.get('banner') is not None:
        if w != 'perception.combat':
            out.append(f'{w}.banner: perception.combat에만 둘 수 있음')
        else:
            _check_combat_banner(spec['banner'], out)


def _check_combat_banner(spec: Any, out: list[str]) -> None:
    """perception.combat.banner: 띠 글자를 템플릿으로 읽어 적대 구역과 전투를 가르는 값. 절이 있으면 모두 필수."""
    w = 'perception.combat.banner'
    if not isinstance(spec, dict):
        out.append(f'{w}: 객체가 아님')
        return
    size = spec.get('ref_size')
    size_ok = isinstance(size, (list, tuple)) and len(size) == 2 and all(_int(v) and v > 0 for v in size)
    if not size_ok:
        out.append(f'{w}.ref_size: [폭, 높이] 1 이상 정수 두 개여야 함(필수)')
    box = spec.get('search_px')
    if (not isinstance(box, (list, tuple)) or len(box) != 4 or not all(_int(v) and v >= 0 for v in box)
            or not box[0] < box[2] or not box[1] < box[3]
            or (size_ok and (box[2] > size[0] or box[3] > size[1]))):
        out.append(f'{w}.search_px: ref_size 안의 [x0, y0, x1, y1] 정수 네 개여야 함(필수, x0 < x1, y0 < y1)')
    for k in ('hostile_template', 'combat_template'):
        if not _text(spec.get(k)):
            out.append(f'{w}.{k}: 템플릿 그림 경로(비어 있지 않은 문자열)여야 함(필수)')
    if not _num(spec.get('match_min')) or not 0 < spec['match_min'] <= 1:
        out.append(f'{w}.match_min: 0 초과 1 이하여야 함(필수)')
    if not _num(spec.get('hostile_max_frac')) or not 0 < spec['hostile_max_frac'] <= 1:
        out.append(f'{w}.hostile_max_frac: 0 초과 1 이하여야 함(필수)')
    if not _num(spec.get('margin')) or not 0 <= spec['margin'] <= 1:
        out.append(f'{w}.margin: 0..1이어야 함(필수)')


def _check_hp_number(spec: Any, out: list[str]) -> None:
    """perception.hp_number: 체력 숫자를 숫자 템플릿으로 읽는 영역과 판정 값. template·rect·max_hp는 필수."""
    w = 'perception.hp_number'
    if not isinstance(spec, dict):
        out.append(f'{w}: 객체가 아님')
        return
    if not _text(spec.get('template')):
        out.append(f'{w}.template: 숫자 템플릿 그림 경로(비어 있지 않은 문자열)여야 함(필수)')
    if not _rect(spec.get('rect')):
        out.append(f'{w}.rect: 비율 사각형 [x0, y0, x1, y1]이어야 함(필수)')
    if not _int(spec.get('max_hp')) or spec['max_hp'] < 1:
        out.append(f'{w}.max_hp: 1 이상 정수여야 함(필수)')
    if 'ref_width' in spec and (not _int(spec['ref_width']) or spec['ref_width'] < 1):
        out.append(f'{w}.ref_width: 1 이상 정수여야 함')
    for k in ('level', 'match_min'):
        if k in spec and (not _num(spec[k]) or not 0 < spec[k] < 1):
            out.append(f'{w}.{k}: 0 초과 1 미만이어야 함')
    if 'tol' in spec and (not _int(spec['tol']) or spec['tol'] < 0):
        out.append(f'{w}.tol: 0 이상 정수여야 함')
    if 'stale_reads' in spec and (not _int(spec['stale_reads']) or spec['stale_reads'] < 1):
        out.append(f'{w}.stale_reads: 1 이상 정수여야 함')


def _check_stance(spec: Any, out: list[str]) -> None:
    """perception.stance: 자세 아이콘(빨간 사람)의 높이로 서기·웅크림을 가르는 영역과 높이 범위. rect·stand_h·crouch_h는 필수."""
    w = 'perception.stance'
    if not isinstance(spec, dict):
        out.append(f'{w}: 객체가 아님')
        return
    if not _rect(spec.get('rect')):
        out.append(f'{w}.rect: 비율 사각형 [x0, y0, x1, y1]이어야 함(필수)')
    for k in ('stand_h', 'crouch_h'):
        if not _pair(spec.get(k), lambda v: v > 0):
            out.append(f'{w}.{k}: 양수 [최소, 최대]여야 함(필수, ref_width 폭 기준 px)')
    if (_pair(spec.get('stand_h'), lambda v: v > 0) and _pair(spec.get('crouch_h'), lambda v: v > 0)
            and spec['crouch_h'][1] >= spec['stand_h'][0]):
        out.append(f'{w}.crouch_h: 최대가 stand_h 최소보다 작아야 함')
    for k in ('ref_width', 'confirm', 'stale_reads'):
        if k in spec and (not _int(spec[k]) or spec[k] < 1):
            out.append(f'{w}.{k}: 1 이상 정수여야 함')
    if 'red_min' in spec and (not _int(spec['red_min']) or not 0 <= spec['red_min'] <= 255):
        out.append(f'{w}.red_min: 0..255 정수여야 함')
    if 'max_w' in spec and (not _num(spec['max_w']) or spec['max_w'] <= 0):
        out.append(f'{w}.max_w: 양수여야 함')


def _check_hit_direction(spec: Any, out: list[str]) -> None:
    """perception.hit_direction: 조준선 둘레 피격 방향 호의 반지름 띠와 판정 값. edge_r·ring_r·window_r은 필수."""
    w = 'perception.hit_direction'
    if not isinstance(spec, dict):
        out.append(f'{w}: 객체가 아님')
        return
    radii = {k: spec.get(k) for k in ('edge_r', 'ring_r', 'window_r')}
    for k, v in radii.items():
        if not _pair(v, lambda c: c > 0) or v[0] == v[1]:
            out.append(f'{w}.{k}: 양수 [안, 밖](안 < 밖)이어야 함(필수, ref_width 폭 기준 px)')
    if all(_pair(v, lambda c: c > 0) for v in radii.values()):
        e, r, win = radii['edge_r'], radii['ring_r'], radii['window_r']
        if not (win[0] <= r[0] <= e[0] and e[1] <= r[1] <= win[1]):
            out.append(f'{w}.ring_r: edge_r을 품고 window_r 안에 있어야 함')
    c = spec.get('center')
    if 'center' in spec and not (isinstance(c, (list, tuple)) and len(c) == 2 and all(_num(v) and 0 < v < 1 for v in c)):
        out.append(f'{w}.center: 비율 [x, y](0 초과 1 미만)여야 함')
    for k in ('ref_width', 'min_bins'):
        if k in spec and (not _int(spec[k]) or spec[k] < 1):
            out.append(f'{w}.{k}: 1 이상 정수여야 함')
    if 'bin_deg' in spec and (not _int(spec['bin_deg']) or not 1 <= spec['bin_deg'] <= 90 or 360 % spec['bin_deg']):
        out.append(f'{w}.bin_deg: 360을 나누는 1..90 정수여야 함')
    for k in ('red_min', 'red_over'):
        if k in spec and (not _int(spec[k]) or not 0 <= spec[k] <= 255):
            out.append(f'{w}.{k}: 0..255 정수여야 함')
    for k in ('edge_min', 'min_px'):
        if k in spec and (not _num(spec[k]) or spec[k] <= 0):
            out.append(f'{w}.{k}: 양수여야 함')
    if 'conc' in spec and (not _num(spec['conc']) or not 0 < spec['conc'] <= 1):
        out.append(f'{w}.conc: 0 초과 1 이하여야 함')


def _check_ammo(spec: Any, out: list[str], screen: Any = None) -> None:
    """perception.ammo: 탄약 HUD(청록 탄창, 빨간 예비)를 숫자 템플릿으로 읽는 판정 값. template·red_template은 필수, rect는 없으면 screen.hud_rois.ammo."""
    w = 'perception.ammo'
    if not isinstance(spec, dict):
        out.append(f'{w}: 객체가 아님')
        return
    if not _text(spec.get('template')):
        out.append(f'{w}.template: 숫자 템플릿 그림 경로(비어 있지 않은 문자열)여야 함(필수)')
    if 'rect' in spec:
        if not _rect(spec['rect']):
            out.append(f'{w}.rect: 비율 사각형 [x0, y0, x1, y1]이어야 함')
    else:
        rois = screen.get('hud_rois') if isinstance(screen, dict) else None
        if not isinstance(rois, dict) or not _rect(rois.get('ammo')):
            out.append(f'{w}.rect: 없으면 screen.hud_rois.ammo(비율 사각형)가 필요함')
    if 'ref_width' in spec and (not _int(spec['ref_width']) or spec['ref_width'] < 1):
        out.append(f'{w}.ref_width: 1 이상 정수여야 함')
    c = spec.get('cyan')
    if 'cyan' in spec and not (isinstance(c, (list, tuple)) and len(c) == 3 and all(_int(v) and 0 <= v <= 255 for v in c)):
        out.append(f'{w}.cyan: [G 하한, B 하한, G-R 하한] 0..255 정수 셋이어야 함')
    if not _text(spec.get('red_template')):
        out.append(f'{w}.red_template: 빨간 숫자 템플릿 그림 경로(비어 있지 않은 문자열)여야 함(필수)')
    c = spec.get('red')
    if 'red' in spec and not (isinstance(c, (list, tuple)) and len(c) == 3 and all(_int(v) and 0 <= v <= 255 for v in c)):
        out.append(f'{w}.red: [R 하한, R-G 하한, R-B 하한] 0..255 정수 셋이어야 함')
    for k in ('glyph_h', 'glyph_w', 'red_glyph_h', 'red_glyph_w'):
        if k in spec and (not _pair(spec[k], lambda v: v > 0) or not all(_int(v) for v in spec[k])):
            out.append(f'{w}.{k}: 양의 정수 [최소, 최대]여야 함(ref_width 폭 기준 px)')
    if 'match_min' in spec and (not _num(spec['match_min']) or not 0 < spec['match_min'] < 1):
        out.append(f'{w}.match_min: 0 초과 1 미만이어야 함')
    for k in ('margin', 'red_margin'):
        if k in spec and (not _num(spec[k]) or not 0 <= spec[k] < 1):
            out.append(f'{w}.{k}: 0 이상 1 미만이어야 함')
    for k in ('low_total', 'red_gap', 'red_inner'):
        if k in spec and (not _int(spec[k]) or spec[k] < 0):
            out.append(f'{w}.{k}: 0 이상 정수여야 함')


def _check_prompt_hud(spec: Any, out: list[str]) -> None:
    """perception.prompts: 키 안내 목록(빨간 글자 줄)을 템플릿으로 읽는 영역·판정 값과 안내-신호 짝. rect·templates·signals는 필수."""
    w = 'perception.prompts'
    if not isinstance(spec, dict):
        out.append(f'{w}: 객체가 아님')
        return
    if not _rect(spec.get('rect')):
        out.append(f'{w}.rect: 비율 사각형 [x0, y0, x1, y1]이어야 함(필수)')
    templates = spec.get('templates')
    if not isinstance(templates, dict) or not templates:
        out.append(f'{w}.templates: 비어 있지 않은 객체(안내 이름 -> 그림 경로)여야 함(필수)')
        templates = {}
    for name, path in templates.items():
        parts = path if isinstance(path, list) else [path]
        if not _text(name) or not parts or not all(_text(p) for p in parts):
            out.append(f'{w}.templates.{name}: 비어 있지 않은 안내 이름과 그림 경로 문자열(또는 그 비어 있지 않은 목록)이어야 함')
    signals = spec.get('signals')
    if not isinstance(signals, dict) or set(signals) != set(PROMPT_HUD_SIGNALS):
        out.append(f'{w}.signals: 키가 {"·".join(PROMPT_HUD_SIGNALS)}인 객체여야 함(필수)')
    else:
        for name, sides in signals.items():
            ws = f'{w}.signals.{name}'
            if not isinstance(sides, dict) or set(sides) != {'true', 'false'}:
                out.append(f'{ws}: 키가 true·false인 객체여야 함')
                continue
            ok = True
            for side, items in sides.items():
                if not isinstance(items, list) or not items or not all(_text(v) and v in templates for v in items):
                    out.append(f'{ws}.{side}: templates에 있는 안내 이름의 비어 있지 않은 목록이어야 함')
                    ok = False
            if ok and set(sides['true']) & set(sides['false']):
                out.append(f'{ws}: 같은 안내가 true와 false에 함께 있으면 안 됨')
    if 'ref_width' in spec and (not _int(spec['ref_width']) or spec['ref_width'] < 1):
        out.append(f'{w}.ref_width: 1 이상 정수여야 함')
    c = spec.get('red')
    if 'red' in spec and not (isinstance(c, (list, tuple)) and len(c) == 3 and all(_int(v) and 0 <= v <= 255 for v in c)):
        out.append(f'{w}.red: [R 하한, R-G 하한, R-B 하한] 0..255 정수 셋이어야 함')
    if 'min_pixels' in spec and (not _int(spec['min_pixels']) or spec['min_pixels'] < 1):
        out.append(f'{w}.min_pixels: 1 이상 정수여야 함')
    if 'match_min' in spec and (not _num(spec['match_min']) or not 0 < spec['match_min'] < 1):
        out.append(f'{w}.match_min: 0 초과 1 미만이어야 함')


def _check_skill_hud(spec: Any, out: list[str]) -> None:
    """perception.skill: 전투 장비 칸의 청록 화소 비율을 보는 영역과 판정 값. rect는 필수."""
    w = 'perception.skill'
    if not isinstance(spec, dict):
        out.append(f'{w}: 객체가 아님')
        return
    if not _rect(spec.get('rect')):
        out.append(f'{w}.rect: 비율 사각형 [x0, y0, x1, y1]이어야 함(필수)')
    c = spec.get('cyan')
    if 'cyan' in spec and not (isinstance(c, (list, tuple)) and len(c) == 3 and all(_int(v) and 0 <= v <= 255 for v in c)):
        out.append(f'{w}.cyan: [G 하한, B 하한, G-R 하한] 0..255 정수 셋이어야 함')
    if 'ready_gt' in spec and (not _num(spec['ready_gt']) or not 0 <= spec['ready_gt'] < 1):
        out.append(f'{w}.ready_gt: 0 이상 1 미만이어야 함')


def _check_mission_skill(spec: dict, controls: dict, perception: Any, out: list[str]) -> None:
    """mission.skill: 하위 절 gadget·dodge·special은 각각 있으면 켠다. key는 SKILL_KEYS만, cooldown_ms는 SKILL_DEFAULTS 이상."""
    w = 'mission.skill'
    for name, key in SKILL_KEYS.items():
        sub = spec.get(name)
        if sub is None:
            continue
        if not isinstance(sub, dict):
            out.append(f'{w}.{name}: 객체여야 함')
            continue
        if sub.get('key') != key:
            out.append(f'{w}.{name}.key: "{key}"만 가능함(필수)')
        for field, default in SKILL_DEFAULTS[name].items():
            if field not in sub:
                continue
            v = sub[field]
            if field in ('tap_ms', 'move_ms'):
                if not _num(v) or not 20 <= v <= 6000:
                    out.append(f'{w}.{name}.{field}: 20..6000이어야 함')
            elif field == 'cooldown_ms':
                if not _num(v) or v < default:
                    out.append(f'{w}.{name}.cooldown_ms: {default} 이상이어야 함(입력 감시기의 재누름 한도)')
            elif field == 'dist_m':
                if not _pair(v, lambda c: c > 0):
                    out.append(f'{w}.{name}.dist_m: 양수 [최소, 최대]여야 함')
            elif not _num(v) or v <= 0:
                out.append(f'{w}.{name}.{field}: 양수여야 함')
    if spec.get('gadget') is not None and (not isinstance(perception, dict) or perception.get('skill') is None):
        out.append(f'{w}.gadget: perception.skill이 필요함(신호 gadget_ready가 여기서 온다)')
    if spec.get('dodge') is not None:
        for c in ('left', 'right', 'back'):                       # 회피 방향 키
            if not isinstance(controls.get(c), dict) or not _text(controls[c].get('key')):
                out.append(f'{w}.dodge: controls.{c}.key가 있어야 함')


def _check_weapon_hud(spec: Any, out: list[str]) -> None:
    """perception.weapon: 무기 HUD(빨간 윤곽 아이콘+이름)를 템플릿으로 읽는 영역과 판정 값. rect·templates는 필수."""
    w = 'perception.weapon'
    if not isinstance(spec, dict):
        out.append(f'{w}: 객체가 아님')
        return
    if not _rect(spec.get('rect')):
        out.append(f'{w}.rect: 비율 사각형 [x0, y0, x1, y1]이어야 함(필수)')
    items = spec.get('templates')
    if not isinstance(items, list) or not items:
        out.append(f'{w}.templates: 비어 있지 않은 목록이어야 함(필수)')
    else:
        for j, item in enumerate(items):
            wt = f'{w}.templates[{j}]'
            if not isinstance(item, dict):
                out.append(f'{wt}: 객체가 아님')
                continue
            if not _text(item.get('name')):
                out.append(f'{wt}.name: 비어 있지 않은 문자열이어야 함(필수)')
            if item.get('class') not in WEAPON_CLASSES:
                out.append(f'{wt}.class: {"|".join(WEAPON_CLASSES)} 가운데 하나여야 함(필수)')
            if not _text(item.get('template')):
                out.append(f'{wt}.template: 템플릿 그림 경로(비어 있지 않은 문자열)여야 함(필수)')
    if 'ref_width' in spec and (not _int(spec['ref_width']) or spec['ref_width'] < 1):
        out.append(f'{w}.ref_width: 1 이상 정수여야 함')
    c = spec.get('red')
    if 'red' in spec and not (isinstance(c, (list, tuple)) and len(c) == 3 and all(_int(v) and 0 <= v <= 255 for v in c)):
        out.append(f'{w}.red: [R 하한, R-G 하한, R-B 하한] 0..255 정수 셋이어야 함')
    if 'min_pixels' in spec and (not _int(spec['min_pixels']) or spec['min_pixels'] < 1):
        out.append(f'{w}.min_pixels: 1 이상 정수여야 함')
    if 'match_min' in spec and (not _num(spec['match_min']) or not 0 < spec['match_min'] < 1):
        out.append(f'{w}.match_min: 0 초과 1 미만이어야 함')
    if 'margin' in spec and (not _num(spec['margin']) or not 0 <= spec['margin'] < 1):
        out.append(f'{w}.margin: 0 이상 1 미만이어야 함')


def _check_prompt_cue(spec: Any, out: list[str], w: str = 'perception.prompt_cue') -> None:
    """perception.prompt_cue(상호작용 안내 키 상자)·perception.talk_cue(대사 중 HUD 안내)·perception.burn_cue(화상 아이콘) 템플릿. template·rect는 필수."""
    if not isinstance(spec, dict):
        out.append(f'{w}: 객체가 아님')
        return
    if not _text(spec.get('template')):
        out.append(f'{w}.template: 템플릿 그림 경로(비어 있지 않은 문자열)여야 함(필수)')
    if not _rect(spec.get('rect')):
        out.append(f'{w}.rect: 비율 사각형 [x0, y0, x1, y1]이어야 함(필수)')
    if 'gt' in spec and (not _num(spec['gt']) or not 0 <= spec['gt'] <= 1):
        out.append(f'{w}.gt: 0..1이어야 함')
    if 'ref_width' in spec and (not _int(spec['ref_width']) or spec['ref_width'] < 1):
        out.append(f'{w}.ref_width: 1 이상 정수여야 함')
    if 'deny_ranges' in spec:
        ranges = spec['deny_ranges']
        if not isinstance(ranges, list) or not ranges:
            out.append(f'{w}.deny_ranges: 색 범위 [[h, s, v], [h, s, v]]의 목록(1개 이상)이어야 함')
        else:
            for j, r in enumerate(ranges):
                if not isinstance(r, (list, tuple)) or len(r) != 2 or not _hsv(r[0]) or not _hsv(r[1]):
                    out.append(f'{w}.deny_ranges[{j}]: [[H, S, V], [H, S, V]] 두 점이어야 함(H 0..179, S·V 0..255)')
                elif any(lo > hi for lo, hi in zip(r[0], r[1])):
                    out.append(f'{w}.deny_ranges[{j}]: lo가 hi보다 큰 채널이 있음(색상은 돌아 넘지 않는다. 빨강은 범위 둘로)')
    if 'deny_gt' in spec and (not _num(spec['deny_gt']) or not 0 <= spec['deny_gt'] <= 1):
        out.append(f'{w}.deny_gt: 0..1이어야 함')


def _check_enemy_marker(spec: Any, out: list[str]) -> None:
    """perception.enemy_marker: 적 머리 위 해골 표시의 색 범위·크기·시야각. ranges·w_px·h_px·hfov_deg는 필수."""
    w = 'perception.enemy_marker'
    if not isinstance(spec, dict):
        out.append(f'{w}: 객체가 아님')
        return
    ranges = spec.get('ranges')
    if not isinstance(ranges, list) or not ranges:
        out.append(f'{w}.ranges: 색 범위 [[h, s, v], [h, s, v]]의 목록(1개 이상)이어야 함')
    else:
        for j, r in enumerate(ranges):
            if not isinstance(r, (list, tuple)) or len(r) != 2 or not _hsv(r[0]) or not _hsv(r[1]):
                out.append(f'{w}.ranges[{j}]: [[H, S, V], [H, S, V]] 두 점이어야 함(H 0..179, S·V 0..255)')
            elif any(lo > hi for lo, hi in zip(r[0], r[1])):
                out.append(f'{w}.ranges[{j}]: lo가 hi보다 큰 채널이 있음(색상은 돌아 넘지 않는다. 빨강은 범위 둘로)')
    for k in ('w_px', 'h_px'):
        if not _pair(spec.get(k), lambda c: c > 0):
            out.append(f'{w}.{k}: 0 < 최소 <= 최대인 숫자 두 개여야 함')
    if not _num(spec.get('hfov_deg')) or not 0 < spec['hfov_deg'] < 180:
        out.append(f'{w}.hfov_deg: 0 초과 180 미만이어야 함(필수)')
    if 'ref_width' in spec and (not _int(spec['ref_width']) or spec['ref_width'] < 1):
        out.append(f'{w}.ref_width: 1 이상 정수여야 함')
    if 'aspect' in spec and not _pair(spec['aspect'], lambda c: c > 0):
        out.append(f'{w}.aspect: 0 < 최소 <= 최대인 숫자 두 개여야 함')
    if 'fill' in spec and not _pair(spec['fill'], lambda c: 0 <= c <= 1):
        out.append(f'{w}.fill: 0..1 범위의 최소 <= 최대인 숫자 두 개여야 함')
    if 'aim_dy' in spec and (not _num(spec['aim_dy']) or not -0.5 <= spec['aim_dy'] <= 0.5):
        out.append(f'{w}.aim_dy: -0.5..0.5여야 함')
    if 'exclude' in spec and (not isinstance(spec['exclude'], list) or not all(_rect(r) for r in spec['exclude'])):
        out.append(f'{w}.exclude: 비율 사각형 [x0, y0, x1, y1]의 목록이어야 함')
    chev = spec.get('chevron')
    if chev is not None:
        wc = f'{w}.chevron'
        if not isinstance(chev, dict):
            out.append(f'{wc}: 객체가 아님')
        else:
            for k in ('w_px', 'h_px'):
                if not _pair(chev.get(k), lambda c: c > 0):
                    out.append(f'{wc}.{k}: 0 < 최소 <= 최대인 숫자 두 개여야 함')
            if not _num(chev.get('dx_px')) or chev['dx_px'] < 0:
                out.append(f'{wc}.dx_px: 0 이상 숫자여야 함(필수)')
            if not _pair(chev.get('dy_px'), lambda c: True):
                out.append(f'{wc}.dy_px: 최소 <= 최대인 숫자 두 개여야 함(필수)')
    cov = spec.get('cover')
    if cov is not None:
        wc = f'{w}.cover'
        if not isinstance(cov, dict):
            out.append(f'{wc}: 객체가 아님')
        else:
            for k in ('w_px', 'h_px', 'aspect'):
                if not _pair(cov.get(k), lambda c: c > 0):
                    out.append(f'{wc}.{k}: 0 < 최소 <= 최대인 숫자 두 개여야 함(필수)')
            if not _pair(cov.get('fill'), lambda c: 0 <= c <= 1):
                out.append(f'{wc}.fill: 0..1 범위의 최소 <= 최대인 숫자 두 개여야 함(필수)')
    xh = spec.get('crosshair')
    if xh is not None:
        wc = f'{w}.crosshair'
        if not isinstance(xh, dict):
            out.append(f'{wc}: 객체가 아님')
        else:
            for k in ('tick_half_px', 'min_px'):
                if not _num(xh.get(k)) or xh[k] <= 0:
                    out.append(f'{wc}.{k}: 양수여야 함(필수)')
            for k in ('tick_dx_px', 'mark_d_px'):
                if not _pair(xh.get(k), lambda c: c > 0):
                    out.append(f'{wc}.{k}: 0 < 최소 <= 최대인 숫자 두 개여야 함(필수)')
            if not _int(xh.get('mark_min')) or xh['mark_min'] < 1:
                out.append(f'{wc}.mark_min: 1 이상 정수여야 함(필수)')
            if not _int(xh.get('mark_quads')) or not 1 <= xh['mark_quads'] <= 4:
                out.append(f'{wc}.mark_quads: 1..4 정수여야 함(필수)')
            for k, n in (('red', 3), ('cyan', 4)):
                v = xh.get(k)
                if (not isinstance(v, list) or len(v) != n
                        or not all(_int(c) and 0 <= c <= 255 for c in v)):
                    out.append(f'{wc}.{k}: 0..255 정수 {n}개여야 함(필수)')
    lone = spec.get('lone_chevron')
    if lone is not None:
        wc = f'{w}.lone_chevron'
        if not isinstance(lone, dict):
            out.append(f'{wc}: 객체가 아님')
        else:
            for k in ('w_px', 'h_px', 'aspect'):
                if not _pair(lone.get(k), lambda c: c > 0):
                    out.append(f'{wc}.{k}: 0 < 최소 <= 최대인 숫자 두 개여야 함(필수)')
            if not _pair(lone.get('fill'), lambda c: 0 <= c <= 1):
                out.append(f'{wc}.fill: 0..1 범위의 최소 <= 최대인 숫자 두 개여야 함(필수)')
            if not _rect(lone.get('region')):
                out.append(f'{wc}.region: 비율 사각형 [x0, y0, x1, y1]이어야 함(필수)')
            if not _num(lone.get('ring_px')) or lone['ring_px'] <= 0:
                out.append(f'{wc}.ring_px: 0보다 큰 숫자여야 함(필수)')
            if not _num(lone.get('ring_max')) or not 0 < lone['ring_max'] <= 1:
                out.append(f'{wc}.ring_max: 0 초과 1 이하여야 함(필수)')
            if not _num(lone.get('aim_dy_px')):
                out.append(f'{wc}.aim_dy_px: 숫자여야 함(필수)')
            lr = lone.get('loose_ranges')
            if (not isinstance(lr, list) or not lr
                    or not all(isinstance(r, (list, tuple)) and len(r) == 2 and _hsv(r[0]) and _hsv(r[1])
                               and all(a <= b for a, b in zip(r[0], r[1])) for r in lr)):
                out.append(f'{wc}.loose_ranges: [[H, S, V], [H, S, V]] 두 점(lo <= hi)의 목록이어야 함(필수)')


def _check_threat(sec: dict, out: list[str]) -> None:
    """mission.threat: 검사는 제어기 모듈의 check(spec)에 맡긴다. 그 모듈이 아직 없으면 enabled의 꼴만 보고,
    모듈 없이 켠 카드는 거부한다."""
    if 'enabled' in sec and not isinstance(sec['enabled'], bool):
        out.append('mission.threat.enabled: true 또는 false여야 함')
    try:
        from agent.control.threat import check
        out.extend(f'mission.threat: {p}' for p in check(sec))
    except Exception as e:                  # 카드 검증은 어떤 입력에도 예외를 내지 않는다
        if isinstance(e, ModuleNotFoundError) and e.name in ('agent.control', 'agent.control.threat'):
            if sec.get('enabled') is True:
                out.append('mission.threat.enabled: 위협 대응 제어기(agent.control.threat)가 없음')
        else:
            out.append(f'mission.threat: 검사할 수 없음({type(e).__name__}: {e})')


def _check_nav(sec: dict, ctl: dict, out: list[str]) -> None:
    """mission.nav: 값 검사(key 절 포함)는 Navigator 모듈의 NavParams.check에 맡긴다. 앞으로 가는 선택지가 있으니 controls.forward가 있어야 한다."""
    try:
        from agent.runtime.navigator import NavParams
        out.extend(NavParams.check(sec))
    except Exception as e:                  # 카드 검증은 어떤 입력에도 예외를 내지 않는다
        out.append(f'mission.nav: 검사할 수 없음({type(e).__name__}: {e})')
    if not isinstance(ctl.get('forward'), dict) or not _text(ctl['forward'].get('key')):
        out.append('mission.nav: controls.forward.key가 있어야 함')


def _check_strategy(sec: dict, mission: dict, out: list[str]) -> None:
    """mission.strategy: 검사는 agent.slm.strategy의 check(section, mission)에 맡긴다(덮어쓰기 허용 목록 포함). 그 모듈이
    없으면 enabled의 꼴만 보고, 모듈 없이 켠 카드는 거부한다."""
    if 'enabled' in sec and not isinstance(sec['enabled'], bool):
        out.append('mission.strategy.enabled: true 또는 false여야 함')
    try:
        from agent.slm.strategy import check
        out.extend(f'mission.strategy{p}' for p in check(sec, mission))
    except Exception as e:                  # 카드 검증은 어떤 입력에도 예외를 내지 않는다
        if isinstance(e, ModuleNotFoundError) and e.name in ('agent.slm', 'agent.slm.strategy'):
            if sec.get('enabled') is True:
                out.append('mission.strategy.enabled: 전략 모듈(agent.slm.strategy)이 없음')
        else:
            out.append(f'mission.strategy: 검사할 수 없음({type(e).__name__}: {e})')


def _check_mission(spec: Any, controls: Any, screen: Any, perception: Any, out: list[str]) -> None:
    """mission 섹션(선택). prompt·quest·choice·marker·combat·dist_bias·loop_heading·talk_hold·damage·retreat·stealth 중 하나 이상. roi는 screen.text_rois에, control은 controls의 null 아닌 조작에 있어야 한다."""
    w = 'mission'
    if not isinstance(spec, dict):
        out.append(f'{w}: 객체가 아님')
        return
    sections = [k for k in DEFAULT_MISSION if spec.get(k) is not None]
    if not sections:
        out.append(f'{w}: prompt·quest·choice·marker·combat·dist_bias·loop_heading·talk_hold·damage·retreat·stealth 중 하나 이상 있어야 함')
        return
    rois = screen.get('text_rois') if isinstance(screen, dict) else None
    ctl = controls if isinstance(controls, dict) else {}

    def pos(name: str, sec: dict, k: str, whole: bool) -> None:
        if k in sec and (not (_int(sec[k]) if whole else _num(sec[k])) or sec[k] <= 0):
            out.append(f'{w}.{name}.{k}: 양수 {"정수" if whole else "숫자"}여야 함')

    for name in sections:
        sec = spec[name]
        if not isinstance(sec, dict):
            out.append(f'{w}.{name}: 객체가 아님')
            continue
        if name in ('prompt', 'quest'):
            roi = sec.get('roi')
            if not _text(roi) or not isinstance(rois, dict) or roi not in rois:
                out.append(f'{w}.{name}.roi: screen.text_rois에 있는 이름이어야 함(필수)')
        if name in ('prompt', 'choice'):
            c = sec.get('control')
            if not _text(c) or ctl.get(c) is None:
                out.append(f'{w}.{name}.control: controls에 있고 null이 아닌 조작 이름이어야 함(필수)')
        if name == 'prompt':
            for k in ('deny', 'allow'):
                if k in sec and (not isinstance(sec[k], list) or not all(_text(s) for s in sec[k])):
                    out.append(f'{w}.prompt.{k}: 비어 있지 않은 문자열의 목록이어야 함')
            for k in ('min_chars', 'tries'):
                pos(name, sec, k, True)
            for k in ('fresh_ms', 'retry_ms', 'block_ms', 'cue_m'):
                pos(name, sec, k, False)
            if sec.get('cue_m') is not None and (not isinstance(perception, dict) or perception.get('prompt_cue') is None):
                out.append(f'{w}.prompt.cue_m: perception.prompt_cue가 필요함')
            cx = sec.get('cue_x')
            if cx is not None and not (isinstance(cx, dict) and _num(cx.get('origin')) and 0 <= cx['origin'] <= 1
                                       and _num(cx.get('step')) and cx['step'] > 0):
                out.append(f'{w}.prompt.cue_x: {{"origin": 0..1, "step": 양수}}여야 함(F 상자 x 구간으로 안내 차단 키를 가른다)')
        elif name == 'quest':
            for k in ('stable_reads', 'min_chars'):
                pos(name, sec, k, True)
            if 'min_change' in sec and (not _num(sec['min_change']) or not 0 < sec['min_change'] <= 1):
                out.append(f'{w}.quest.min_change: 0 초과 1 이하여야 함')
            pos(name, sec, 'blocked_ms', False)
        elif name == 'choice':
            pos(name, sec, 'repeat_max', True)
            pos(name, sec, 'cooldown_ms', False)
        elif name == 'marker':
            for k in ('align_deg', 'turn_gain', 'forward_ms', 'near_m'):
                pos(name, sec, k, False)
        elif name == 'combat':
            if sec.get('fire_key') not in MOUSE_KEYS:
                out.append(f'{w}.combat.fire_key: {list(MOUSE_KEYS)} 중 하나여야 함(필수)')
            if 'fire_ms' in sec and (not _num(sec['fire_ms']) or not 20 <= sec['fire_ms'] <= 6000):
                out.append(f'{w}.combat.fire_ms: 20..6000이어야 함')
            for k in ('fire_interval_ms', 'align_deg', 'turn_gain', 'max_pitch_deg', 'engage_ms', 'yield_ms', 'lost_ms',
                      'cyan_grace_ms'):
                pos(name, sec, k, False)
            pos(name, sec, 'cyan_unlock_streak', True)
            if 'pitch_scale' in sec and (not _num(sec['pitch_scale']) or sec['pitch_scale'] == 0):
                out.append(f'{w}.combat.pitch_scale: 0이 아닌 숫자여야 함(음수면 세로가 뒤집힘)')
            rr = sec.get('reticle_red')
            if rr is not None:                                  # 조준선 빨강 발사(U5c): 절이 있으면 켠다
                if not isinstance(rr, dict):
                    out.append(f'{w}.combat.reticle_red: 객체여야 함')
                else:
                    pos('combat.reticle_red', rr, 'streak', True)
            fh = sec.get('fire_hold')
            if fh is not None:                                  # 발사 키 누르고 있기(U10): 절이 있으면 켠다
                if not isinstance(fh, dict):
                    out.append(f'{w}.combat.fire_hold: 객체여야 함')
                else:
                    pos('combat.fire_hold', fh, 'gap_ms', False)
                    if 'ms' in fh and (not _num(fh['ms']) or not 100 <= fh['ms'] <= 280):
                        out.append(f'{w}.combat.fire_hold.ms: 100..280이어야 함')
            sv = sec.get('survive')
            if sv is not None:                                  # 도는 교전 붙들기(U8c): 절이 있으면 켠다
                if not isinstance(sv, dict):
                    out.append(f'{w}.combat.survive: 객체여야 함')
                else:
                    for k in ('lost_ms', 'glitch_ms'):
                        pos('combat.survive', sv, k, False)
                    pos('combat.survive', sv, 'cyan_streak', True)
            gg = sec.get('goal_guard')
            if gg is not None:                                  # 목표 앞·돌파 중 경로 반대 돌기 막기(U14): 절이 있으면 켠다
                if not isinstance(gg, dict):
                    out.append(f'{w}.combat.goal_guard: 객체여야 함')
                else:
                    for k in ('max_deg', 'dist_fresh_ms'):
                        pos('combat.goal_guard', gg, k, False)
            ht = sec.get('hit_turn')
            if ht is not None:                                  # 맞은 쪽으로 돌기(U4b): 절이 있으면 켠다
                if not isinstance(ht, dict):
                    out.append(f'{w}.combat.hit_turn: 객체여야 함')
                else:
                    pos('combat.hit_turn', ht, 'streak', True)
                    for k in ('gap_ms', 'hold_ms', 'gain', 'target_ms', 'behind_gain', 'scan_gap_ms'):
                        pos('combat.hit_turn', ht, k, False)
                    if 'min_deg' in ht and (not _num(ht['min_deg']) or not 0 < ht['min_deg'] < 180):
                        out.append(f'{w}.combat.hit_turn.min_deg: 0 초과 180 미만 숫자여야 함')
                    if 'behind_deg' in ht:                      # 바로 뒤 큰 돌기(U4c): min_deg보다 크고 180 미만(180이면 |각| > 180이 없어 큰 돌기가 꺼진다)
                        lo = ht['min_deg'] if _num(ht.get('min_deg')) else 60
                        if not _num(ht['behind_deg']) or not lo < ht['behind_deg'] < 180:
                            out.append(f'{w}.combat.hit_turn.behind_deg: min_deg 초과 180 미만 숫자여야 함')
        elif name == 'crouch':                                  # U8c의 새 수치(나머지는 mission_crouch가 틀리면 기본값)
            for k in ('move_rest_ms', 'hold_move_ms'):
                pos(name, sec, k, False)
            pos(name, sec, 'low_reads', True)
        elif name == 'dist_bias':
            for k in DEFAULT_MISSION['dist_bias']:
                pos(name, sec, k, False)
        elif name in ('talk_hold', 'damage'):
            for k in DEFAULT_MISSION[name]:
                if k != 'block_ms':
                    pos(name, sec, k, False)
            steps = sec.get('block_ms')
            if name == 'talk_hold' and 'block_ms' in sec and (
                    not isinstance(steps, list) or not steps or not all(_num(s) and s > 0 for s in steps)):
                out.append(f'{w}.talk_hold.block_ms: 양수의 비어 있지 않은 목록이어야 함(n번째 대화 없는 누름의 차단 ms)')
        elif name == 'retreat':
            pos(name, sec, 'max_retreats', True)
            for k in ('run_ms', 'settle_ms', 'hold_max_ms'):
                pos(name, sec, k, False)
            if spec.get('combat') is None:
                out.append(f'{w}.retreat: mission.combat이 필요함')
            heal = sec.get('heal')
            if heal is not None:
                key = heal.get('key') if isinstance(heal, dict) else None
                if not _text(key) or key in MOUSE_KEYS or key.lower() in ('enter', 'return'):
                    out.append(f'{w}.retreat.heal.key: 마우스 키·enter가 아닌 비어 있지 않은 문자열이어야 함(필수)')
                if isinstance(heal, dict) and 'max_taps' in heal:
                    pos('retreat.heal', heal, 'max_taps', True)
                if isinstance(heal, dict) and 'tap_ms' in heal:
                    pos('retreat.heal', heal, 'tap_ms', False)
                if isinstance(heal, dict) and 'min_gap_ms' in heal:
                    pos('retreat.heal', heal, 'min_gap_ms', False)
                if isinstance(heal, dict) and 'confirm_reads' in heal:
                    pos('retreat.heal', heal, 'confirm_reads', True)
                if isinstance(heal, dict) and 'read_gap_ms' in heal:
                    pos('retreat.heal', heal, 'read_gap_ms', False)
                if isinstance(heal, dict) and 'hp_frac' in heal and (not _num(heal['hp_frac'])
                                                                    or not 0 < heal['hp_frac'] < 1):
                    out.append(f'{w}.retreat.heal.hp_frac: 0 초과 1 미만이어야 함(체력 숫자 기준 회복 문턱)')
                at = heal.get('at_ms') if isinstance(heal, dict) else None
                if isinstance(heal, dict) and 'at_ms' in heal and (
                        not isinstance(at, list) or not at
                        or not all(isinstance(t, (int, float)) and not isinstance(t, bool) and t > 0 for t in at)):
                    out.append(f'{w}.retreat.heal.at_ms: 양수의 비어 있지 않은 목록이어야 함(전투 시작 뒤 회복 탭 시각 ms)')
            ba = sec.get('breakaway')
            if ba is not None:
                if not isinstance(ba, dict):
                    out.append(f'{w}.retreat.breakaway: 객체여야 함')
                else:
                    if 'deaths' in ba:
                        pos('retreat.breakaway', ba, 'deaths', True)
                    pos('retreat.breakaway', ba, 'close_max', True)
                    for k in ('run_ms', 'reset_ms', 'death_ms', 'close_gap_ms'):
                        if k in ba:
                            pos('retreat.breakaway', ba, k, False)
                    steps = ba.get('close_strafes_ms')
                    if 'close_strafes_ms' in ba and (not isinstance(steps, list) or not steps
                                                     or not all(_num(s) and s > 0 for s in steps)):
                        out.append(f'{w}.retreat.breakaway.close_strafes_ms: 양수의 비어 있지 않은 목록이어야 함')
            rl = sec.get('relocate')
            if rl is not None:
                if not isinstance(rl, dict):
                    out.append(f'{w}.retreat.relocate: 객체여야 함')
                else:
                    for k in ('stall_ms', 'strafe_ms', 'advance_ms'):
                        if not _num(rl.get(k)) or rl[k] <= 0:
                            out.append(f'{w}.retreat.relocate.{k}: 양수여야 함(필수)')
                    for c in ('left', 'right', 'forward'):        # 옆걸음·전진 키(없으면 잎이 사건 없이 끝난다)
                        if not isinstance(ctl.get(c), dict) or not _text(ctl[c].get('key')):
                            out.append(f'{w}.retreat.relocate: controls.{c}.key가 있어야 함')
        elif name == 'stealth':
            key = sec.get('key')
            if not _text(key) or key in MOUSE_KEYS or key.lower() in ('enter', 'return'):
                out.append(f'{w}.stealth.key: 마우스 키·enter가 아닌 비어 있지 않은 문자열이어야 함(필수)')
            if 'deaths' in sec and (not _int(sec['deaths']) or sec['deaths'] < 0):
                out.append(f'{w}.stealth.deaths: 0 이상 정수여야 함(0이면 첫 목숨부터)')
            pos(name, sec, 'max_taps', True)
            for k in ('tap_ms', 'settle_ms', 'restore_ms', 'cooldown_ms'):
                pos(name, sec, k, False)
            block = sec.get('block')
            if 'block' in sec and (not isinstance(block, list) or not all(_text(b) and ctl.get(b) is not None for b in block)):
                out.append(f'{w}.stealth.block: controls에 있고 null이 아닌 조작 이름의 목록이어야 함')
            names = block if isinstance(block, list) else DEFAULT_MISSION['stealth']['block']
            if _text(key) and any(isinstance(ctl.get(b), dict) and ctl[b].get('key') == key for b in names if _text(b)):
                out.append(f'{w}.stealth.key: block 조작의 키와 같으면 안 됨(막기가 웅크리기 탭을 버린다)')
        elif name == 'skill':                                   # 하위 절 gadget·dodge·special은 각각 있으면 켠다(A3)
            if spec.get('combat') is None:
                out.append(f'{w}.skill: mission.combat이 필요함')
            _check_mission_skill(sec, ctl, perception, out)
        elif name == 'threat':
            _check_threat(sec, out)
        elif name == 'strategy':
            _check_strategy(sec, spec, out)
        elif name == 'nav':
            _check_nav(sec, ctl, out)
        elif name == 'safety_gate':                             # 입력 안전 문(U12): 절이 있으면 켠다
            for k in ('after_combat_ms', 'threat_ms', 'stale_ms', 'unknown_rest_ms'):
                pos(name, sec, k, False)
            pos(name, sec, 'confirm', True)
        elif name == 'weapon':                                  # 하위 절 switch·reload는 각각 있으면 켠다(U6)
            sw = sec.get('switch')
            if sw is not None:
                if not isinstance(sw, dict):
                    out.append(f'{w}.weapon.switch: 객체여야 함')
                else:
                    keys = sw.get('keys')
                    if 'keys' in sw and (not isinstance(keys, list) or not keys or len(set(map(str, keys))) != len(keys)
                                         or not all(isinstance(k, str) and k in ('1', '2', '3') for k in keys)):
                        out.append(f'{w}.weapon.switch.keys: "1"·"2"·"3" 가운데서만 고른 비어 있지 않은 중복 없는 목록이어야 함')
                    for k in ('wait_ms', 'tap_ms'):
                        pos('weapon.switch', sw, k, False)
            rl = sec.get('reload')
            if rl is not None:
                if not isinstance(rl, dict):
                    out.append(f'{w}.weapon.reload: 객체여야 함')
                else:
                    if 'key' in rl and rl['key'] != 'r':
                        out.append(f'{w}.weapon.reload.key: "r"만 가능함')
                    for k in ('gap_ms', 'tap_ms'):
                        pos('weapon.reload', rl, k, False)
                    if 'mag_max' in rl and (not _int(rl['mag_max']) or rl['mag_max'] < 0):
                        out.append(f'{w}.weapon.reload.mag_max: 0 이상 정수여야 함')
        elif name == 'upper_escape':
            offsets = sec.get('offsets_deg')
            if 'offsets_deg' in sec and (not isinstance(offsets, list) or not offsets
                                         or not all(_num(o) and -180 <= o <= 180 for o in offsets)):
                out.append(f'{w}.upper_escape.offsets_deg: -180..180 숫자의 비어 있지 않은 목록이어야 함')
            for k in ('top_y', 'hold_ms', 'stall_ms', 'progress_m', 'fresh_ms', 'escape_ms', 'segment_ms', 'min_sep_deg', 'plain_max_m'):
                pos(name, sec, k, False)
            for k in ('unstick', 'require_close'):
                if k in sec and not isinstance(sec[k], bool):
                    out.append(f'{w}.upper_escape.{k}: true/false여야 함')
            if sec.get('unstick') is True and any(not (isinstance(ctl.get(k), dict) and ctl[k].get('key')) for k in ('back', 'left', 'right', 'forward', 'jump')):
                out.append(f'{w}.upper_escape.unstick: controls의 forward·back·left·right·jump가 필요함')
            if _num(sec.get('top_y')) and sec['top_y'] >= 1:
                out.append(f'{w}.upper_escape.top_y: 1 미만이어야 함')
        elif name == 'loop_heading':
            offsets = sec.get('offsets_deg')
            if 'offsets_deg' in sec and (not isinstance(offsets, list) or not offsets
                                         or not all(_num(o) and -180 <= o <= 180 for o in offsets)):
                out.append(f'{w}.loop_heading.offsets_deg: -180..180 숫자의 비어 있지 않은 목록이어야 함')
            for k in ('loops', 'max_resend', 'max_interrupts', 'seek_max_sends', 'exhausted_reset_ends'):
                pos(name, sec, k, True)
            for k in ('loop_window_ms', 'heading_ms', 'step_m', 'far_m', 'fail_hold_ms', 'fresh_ms', 'settle_ms',
                      'min_walk_ms', 'seek_deg', 'seek_behind_deg', 'seek_ms', 'seek_turn_max_deg', 'exhausted_reset_ms',
                      'objective_reset_m', 'stall_ms', 'stall_near_m'):
                pos(name, sec, k, False)
            for k in ('seek_deg', 'seek_behind_deg'):
                if _num(sec.get(k)) and sec[k] > 180:
                    out.append(f'{w}.loop_heading.{k}: 180 이하여야 함')
            walk = sec.get('min_walk_ms', DEFAULT_MISSION['loop_heading']['min_walk_ms'])
            head = sec.get('heading_ms', DEFAULT_MISSION['loop_heading']['heading_ms'])
            if _num(walk) and _num(head) and walk > 0 and head > 0 and walk >= head * 0.5:
                out.append(f'{w}.loop_heading.min_walk_ms: heading_ms의 절반보다 작아야 함(늦은 ack도 절반은 남기고 받는다)')
    if spec.get('marker') is not None:
        if not isinstance(perception, dict) or perception.get('quest_marker') is None:
            out.append(f'{w}.marker: perception.quest_marker가 필요함')
        if isinstance(spec['marker'], dict) and 'near_m' in spec['marker']:
            if not isinstance(perception, dict) or perception.get('marker_dist') is None:
                out.append(f'{w}.marker.near_m: perception.marker_dist가 필요함')
    if spec.get('dist_bias') is not None:
        if not isinstance(perception, dict) or perception.get('marker_dist') is None:
            out.append(f'{w}.dist_bias: perception.marker_dist가 필요함')
    if spec.get('damage') is not None:
        # 전투 신호가 없으면 전투 중 피해에도 반사가 돌아 전투 가지와 겹친다
        if not isinstance(perception, dict) or perception.get('combat') is None:
            out.append(f'{w}.damage: perception.combat이 필요함')
        if not isinstance(perception, dict) or (perception.get('hp_bar') is None and perception.get('burn_cue') is None):
            out.append(f'{w}.damage: perception.hp_bar·burn_cue 중 하나 이상이 필요함')
    if spec.get('safety_gate') is not None:
        # 전투 신호가 없으면 전투·전투 직후를 알 수 없다(MissionMonitor가 전투 지각이 있는 카드에서 돈다)
        if not isinstance(perception, dict) or perception.get('combat') is None:
            out.append(f'{w}.safety_gate: perception.combat이 필요함')
    if spec.get('stealth') is not None:
        # 전투 신호가 없으면 진 전투(DeathStreak)를 셀 수 없고 전투 밖 달리기 막기를 풀 때를 모른다
        if not isinstance(perception, dict) or perception.get('combat') is None:
            out.append(f'{w}.stealth: perception.combat이 필요함')
        if spec.get('quest') is None:                       # 목표 id(bb.objective)가 없으면 은신이 풀리지 않는다
            out.append(f'{w}.stealth: mission.quest가 필요함')
    if spec.get('weapon') is not None:
        # 탄약 신호(ammo_mag·ammo_reserve)가 없으면 bb.ammo_confirmed가 없어 두 잎이 조용히 죽고, 바꾸기는 전투 신호가 있어야 한다
        if not isinstance(perception, dict) or perception.get('ammo') is None:
            out.append(f'{w}.weapon: perception.ammo가 필요함(신호 ammo_mag·ammo_reserve가 여기서 온다)')
        if isinstance(spec['weapon'], dict) and spec['weapon'].get('switch') is not None and (
                not isinstance(perception, dict) or perception.get('combat') is None):
            out.append(f'{w}.weapon.switch: perception.combat이 필요함')
    if spec.get('upper_escape') is not None and (not isinstance(perception, dict) or perception.get('quest_marker') is None):
        out.append(f'{w}.upper_escape: perception.quest_marker가 필요함')
    if spec.get('loop_heading') is not None:
        for k in ('marker_dist', 'quest_marker'):
            if not isinstance(perception, dict) or perception.get(k) is None:
                out.append(f'{w}.loop_heading: perception.{k}가 필요함')
    if spec.get('combat') is not None:
        for k in ('enemy_marker', 'combat'):
            if not isinstance(perception, dict) or perception.get(k) is None:
                out.append(f'{w}.combat: perception.{k}가 필요함')
        # 발사 키가 controls에 있으면 SLM 행동 목록과 이름으로 누르는 잎이 전투 신호 없이 누를 수 있다
        rr = spec['combat'].get('reticle_red') if isinstance(spec['combat'], dict) else None
        marker = perception.get('enemy_marker') if isinstance(perception, dict) else None
        if rr is not None and not (isinstance(marker, dict) and marker.get('crosshair') is not None):
            out.append(f'{w}.combat.reticle_red: perception.enemy_marker.crosshair가 필요함(신호 reticle_state가 여기서 온다)')
        ht = spec['combat'].get('hit_turn') if isinstance(spec['combat'], dict) else None
        if ht is not None and not (isinstance(perception, dict) and perception.get('hit_direction') is not None):
            out.append(f'{w}.combat.hit_turn: perception.hit_direction이 필요함(신호 hit_direction_deg가 여기서 온다)')
        fire = spec['combat'].get('fire_key') if isinstance(spec['combat'], dict) else None
        for cname, c in (controls.items() if isinstance(controls, dict) else ()):
            if fire is not None and isinstance(c, dict) and c.get('key') == fire:
                out.append(f'controls.{cname}: 발사 키 {fire}를 조작에 둘 수 없음(mission.combat.fire_key만 쓴다)')


def _check_detect_rule(where: str, rule: Any, out: list[str]) -> None:
    """detect 규칙 하나의 template·hsv_frac 형식. 다른 조건 키는 분류기가 만들 때 검사한다."""
    if not isinstance(rule, dict):
        return
    if 'template' in rule:
        t = rule['template']
        w = f'{where}.template'
        if not isinstance(t, dict):
            out.append(f'{w}: 객체가 아님')
        else:
            if not _text(t.get('path')):
                out.append(f'{w}.path: 비어 있지 않은 문자열이어야 함')
            if 'rect' in t and not _rect(t['rect']):
                out.append(f'{w}.rect: 비율 사각형 [x0, y0, x1, y1]이어야 함')
            if 'gt' in t and (not _num(t['gt']) or not 0 <= t['gt'] <= 1):
                out.append(f'{w}.gt: 0..1이어야 함')
            if 'ref_width' in t and (not _int(t['ref_width']) or t['ref_width'] < 1):
                out.append(f'{w}.ref_width: 1 이상 정수여야 함')
    if 'hsv_frac' in rule:
        h = rule['hsv_frac']
        w = f'{where}.hsv_frac'
        if not isinstance(h, dict):
            out.append(f'{w}: 객체가 아님')
        else:
            if 'rect' in h and not _rect(h['rect']):
                out.append(f'{w}.rect: 비율 사각형 [x0, y0, x1, y1]이어야 함')
            ok = True
            for k in ('hsv_lo', 'hsv_hi'):
                if not _hsv(h.get(k)):
                    ok = False
                    out.append(f'{w}.{k}: [H 0..179, S 0..255, V 0..255] 숫자 세 개여야 함')
            if ok and any(lo > hi for lo, hi in zip(h['hsv_lo'], h['hsv_hi'])):
                out.append(f'{w}: hsv_lo가 hsv_hi보다 큰 채널이 있음(색상은 돌아 넘지 않는다. 빨강은 규칙 둘로)')
            if 'gt' not in h and 'lt' not in h:
                out.append(f'{w}: gt나 lt 중 하나는 있어야 함')
            bounds_ok = True
            for k in ('gt', 'lt'):
                if k in h and (not _num(h[k]) or not 0 <= h[k] <= 1):
                    bounds_ok = False
                    out.append(f'{w}.{k}: 0..1이어야 함')
            if bounds_ok and 'gt' in h and 'lt' in h and h['gt'] >= h['lt']:
                out.append(f'{w}: gt가 lt보다 작아야 함(아니면 늘 거짓)')


def _check_screen(spec: Any, out: list[str]) -> None:
    """screen 섹션(선택). ocr_lang과 text_rois(이름 → 비율 사각형)를 검사한다."""
    if not isinstance(spec, dict):
        out.append('screen: 객체가 아님')
        return
    lang = spec.get('ocr_lang')
    if lang is not None and (not isinstance(lang, str) or not _OCR_LANG.match(lang)):
        out.append('screen.ocr_lang: "eng", "kor+eng" 같은 Tesseract 언어 이름이어야 함')
    rois = spec.get('text_rois')
    if rois is not None:
        if not isinstance(rois, dict):
            out.append('screen.text_rois: 객체가 아님')
        else:
            for name, r in rois.items():
                if not _text(name):
                    out.append('screen.text_rois: 이름이 빈 문자열')
                if not _rect(r):
                    out.append(f'screen.text_rois.{name}: 비율 사각형 [x0, y0, x1, y1]이어야 함(x0 < x1, y0 < y1)')


def _check_loop(loop: Any, out: list[str]) -> None:
    """map.loop(돌아온 곳 확인)의 형태. 그 밖의 키 값은 실행 쪽 LoopConfig가 검증한다."""
    if not isinstance(loop, dict):
        out.append('map.loop: 객체가 아님')
        return
    if not _text(loop.get('encoder')):
        out.append('map.loop.encoder: 비어 있지 않은 문자열이어야 함')
    hz = loop.get('hz')
    if not _num(hz) or hz <= 0:
        out.append('map.loop.hz: 양수여야 함')
    if not _num(loop.get('accept_dist')):
        out.append('map.loop.accept_dist: 숫자여야 함')


def _check_map(spec: Any, controls: Any, out: list[str]) -> None:
    """map 섹션(선택). 없으면 지도를 끈다는 뜻이라 검사하지 않는다. 모르는 키는 다른 섹션처럼 무시한다."""
    if spec is None:
        return
    if not isinstance(spec, dict):
        out.append('map: 객체가 아님')
        return
    if 'explorer' in spec and spec['explorer'] not in EXPLORERS:
        out.append(f'map.explorer: {list(EXPLORERS)} 중 하나여야 함')
    if 'camera' in spec:
        _check_camera(spec['camera'], out)
    if 'loop' in spec:
        _check_loop(spec['loop'], out)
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


SAVE_LOAD_START_STATES = ('pause_menu', 'main_menu')
"""save_load.start_states로 쓸 수 있는 상태. 사망·게임 화면·불러오기 목록 등은 시작점이 될 수 없다."""

SAVE_LOAD_KEYS = ('mouse_left', 'down', 'escape')
"""save_load.keys로 쓸 수 있는 키의 닫힌 목록. Enter·x·3·9·0·F5·mouse_right 등은 쓸 수 없다."""

SAVE_LOAD_LIMITS = ('p0', 'p1', 'p2', 'p3', 'p4', 'p5', 'total', 'list_dwell', 'frame_age', 'verify_escape', 'sample_age')
"""save_load.limits_ms에 있어야 하는 이름."""


def _point(v: Any) -> bool:
    """비율 좌표 [x, y]: 0..1."""
    return isinstance(v, (list, tuple)) and len(v) == 2 and all(_num(c) and 0 <= c <= 1 for c in v)


def _check_save_load(spec: Any, states: Any, out: list[str]) -> None:
    """save_load 절(세이브 불러오기 사전 단계). 필수 키를 모두 본다(note만 선택). 값 의미는 계약 문서 save_load_contract.md U3."""
    w = 'save_load'
    if not isinstance(spec, dict):
        out.append(f'{w}: 객체가 아님')
        return
    names = states if isinstance(states, dict) else {}
    for k in ('name_pattern', 'time_regex'):
        v = spec.get(k)
        if not _text(v):
            out.append(f'{w}.{k}: 비어 있지 않은 문자열이어야 함(필수)')
            continue
        try:
            re.compile(v)
        except Exception as e:          # re.error 밖의 재귀·크기 오류도 카드 문제로 보고 예외를 내지 않는다
            out.append(f'{w}.{k}: 정규식을 컴파일할 수 없음({e})')
    starts = spec.get('start_states')
    if not isinstance(starts, list) or not starts or not all(isinstance(s, str) for s in starts):
        out.append(f'{w}.start_states: 비어 있지 않은 문자열 목록이어야 함(필수)')
        starts = []
    else:
        for s in starts:
            if s not in SAVE_LOAD_START_STATES:
                out.append(f'{w}.start_states: {s!r}은 시작 상태가 될 수 없음({list(SAVE_LOAD_START_STATES)}만)')
            elif s not in names:
                out.append(f'{w}.start_states: {s!r}은 states에 없음')
    mc = spec.get('start_min_conf')
    if not _num(mc) or not 0 < mc <= 1:
        out.append(f'{w}.start_min_conf: 0 초과 1 이하 숫자여야 함(필수)')
    for k in ('start_stable_reads', 'stable_reads'):
        if not _int(spec.get(k)) or spec[k] < 1:
            out.append(f'{w}.{k}: 1 이상 정수여야 함(필수)')
    entries = spec.get('entries')
    if not isinstance(entries, dict):
        out.append(f'{w}.entries: 객체여야 함(필수)')
    else:
        for s in starts:
            if s not in entries:
                out.append(f'{w}.entries: 시작 상태 {s!r}의 칸이 없음')
        for name, e in entries.items():
            we = f'{w}.entries.{name}'
            if name not in SAVE_LOAD_START_STATES:
                out.append(f'{we}: 시작 상태가 될 수 없는 이름({list(SAVE_LOAD_START_STATES)}만)')
            if not isinstance(e, dict):
                out.append(f'{we}: 객체가 아님')
                continue
            if not _point(e.get('point')):
                out.append(f'{we}.point: 0..1 범위의 [x, y]여야 함(필수)')
            if not _rect(e.get('rect')):
                out.append(f'{we}.rect: 0..1 범위의 비율 사각형 [x0, y0, x1, y1]이어야 함(필수)')
            if not _text(e.get('text')):
                out.append(f'{we}.text: 비어 있지 않은 문자열이어야 함(필수)')
            nb = e.get('neighbors')
            if not isinstance(nb, list) or not all(_text(n) for n in nb):
                out.append(f'{we}.neighbors: 문자열 목록이어야 함(필수)')
    hl = spec.get('highlight')
    if not isinstance(hl, dict):
        out.append(f'{w}.highlight: 객체여야 함(필수)')
    else:
        ok = True
        for k in ('hsv_lo', 'hsv_hi'):
            if not _hsv(hl.get(k)):
                ok = False
                out.append(f'{w}.highlight.{k}: [H 0..179, S 0..255, V 0..255] 숫자 세 개여야 함(필수)')
        if ok and any(lo > hi for lo, hi in zip(hl['hsv_lo'], hl['hsv_hi'])):
            out.append(f'{w}.highlight: hsv_lo가 hsv_hi보다 큰 채널이 있음')
        if not _num(hl.get('min_frac')) or not 0 < hl['min_frac'] <= 1:
            out.append(f'{w}.highlight.min_frac: 0 초과 1 이하 숫자여야 함(필수)')
        if not _num(hl.get('margin')) or not 0 < hl['margin'] <= 1:
            out.append(f'{w}.highlight.margin: 0 초과 1 이하 숫자여야 함(필수, 대상 행 점수와 2등 줄 점수가 이 비율 이상 벌어져야 강조로 인정)')
        if 'y_offset' in hl and (not _num(hl['y_offset']) or not -0.5 <= hl['y_offset'] <= 0.5):
            out.append(f'{w}.highlight.y_offset: -0.5..0.5 숫자여야 함(행 줄 y에서 행 상자 중심까지, 선택)')
    mh = spec.get('menu_highlight')
    if not isinstance(mh, dict):
        out.append(f'{w}.menu_highlight: 객체여야 함(필수, 메뉴 칸 강조의 노란 HSV 범위와 최소 비율)')
    else:
        ok = True
        for k in ('hsv_lo', 'hsv_hi'):
            if not _hsv(mh.get(k)):
                ok = False
                out.append(f'{w}.menu_highlight.{k}: [H 0..179, S 0..255, V 0..255] 숫자 세 개여야 함(필수)')
        if ok and any(lo > hi for lo, hi in zip(mh['hsv_lo'], mh['hsv_hi'])):
            out.append(f'{w}.menu_highlight: hsv_lo가 hsv_hi보다 큰 채널이 있음')
        if not _num(mh.get('min_frac')) or not 0 < mh['min_frac'] <= 1:
            out.append(f'{w}.menu_highlight.min_frac: 0 초과 1 이하 숫자여야 함(필수)')
    title = spec.get('title')
    if not isinstance(title, dict):
        out.append(f'{w}.title: 객체여야 함(필수)')
    else:
        if not _rect(title.get('rect')):
            out.append(f'{w}.title.rect: 0..1 범위의 비율 사각형 [x0, y0, x1, y1]이어야 함(필수)')
        if not _text(title.get('text')):
            out.append(f'{w}.title.text: 비어 있지 않은 문자열이어야 함(필수)')
        forbid = title.get('forbid')
        if not isinstance(forbid, list) or not all(_text(f) for f in forbid):
            out.append(f'{w}.title.forbid: 문자열 목록이어야 함(필수)')
    lst = spec.get('list')
    if not isinstance(lst, dict):
        out.append(f'{w}.list: 객체여야 함(필수)')
    else:
        if not _rect(lst.get('rect')):
            out.append(f'{w}.list.rect: 0..1 범위의 비율 사각형 [x0, y0, x1, y1]이어야 함(필수)')
        if not _num(lst.get('row_h')) or not 0 < lst['row_h'] <= 1:
            out.append(f'{w}.list.row_h: 0 초과 1 이하 숫자여야 함(필수)')
        if not _num(lst.get('click_x')) or not 0 <= lst['click_x'] <= 1:
            out.append(f'{w}.list.click_x: 0..1 숫자여야 함(필수)')
        if not _point(lst.get('neutral_point')):
            out.append(f'{w}.list.neutral_point: 0..1 범위의 [x, y]여야 함(필수)')
    if not _num(spec.get('stable_gap_ms')) or spec['stable_gap_ms'] <= 0:
        out.append(f'{w}.stable_gap_ms: 양수여야 함(필수)')
    if not _num(spec.get('y_tol')) or not 0 < spec['y_tol'] <= 1:
        out.append(f'{w}.y_tol: 0 초과 1 이하 숫자여야 함(필수)')
    elif isinstance(lst, dict) and _num(lst.get('row_h')) and lst['row_h'] > 0 and spec['y_tol'] >= lst['row_h'] / 12:
        out.append(f'{w}.y_tol: list.row_h({lst["row_h"]})의 1/12({lst["row_h"] / 12:.4f}) 미만이어야 함'
                   '(행 클릭 직전 글자 재확인은 커서에서 2*y_tol까지 받으니 그 이상이면 이웃 줄에 가까운 어긋남이 통과한다)')
    if not _num(spec.get('min_conf')) or not 0 < spec['min_conf'] <= 100:
        out.append(f'{w}.min_conf: 0 초과 100 이하 숫자여야 함(필수, Tesseract 신뢰도)')
    if not _int(spec.get('max_down')) or not 0 <= spec['max_down'] <= 30:
        out.append(f'{w}.max_down: 0..30 정수여야 함(필수)')
    kv = spec.get('keys')
    if not isinstance(kv, list) or not kv or not all(isinstance(k, str) for k in kv):
        out.append(f'{w}.keys: 비어 있지 않은 문자열 목록이어야 함(필수)')
    else:
        for k in kv:
            if k not in SAVE_LOAD_KEYS:
                out.append(f'{w}.keys: {k!r}은 쓸 수 없는 키({list(SAVE_LOAD_KEYS)}만)')
    for k, hi in (('max_mouse_left', 2), ('max_escape', 1)):
        if not _int(spec.get(k)) or not 0 <= spec[k] <= hi:
            out.append(f'{w}.{k}: 0..{hi} 정수여야 함(필수)')
    limits = spec.get('limits_ms')
    if not isinstance(limits, dict):
        out.append(f'{w}.limits_ms: 객체여야 함(필수)')
    else:
        for k in SAVE_LOAD_LIMITS:
            if k not in limits:
                out.append(f'{w}.limits_ms.{k}: 없음(필수)')
        for k, v in limits.items():
            if not _num(v) or v <= 0:
                out.append(f'{w}.limits_ms.{k}: 양수여야 함')
    eyt = spec.get('entry_y_tol')
    if not _num(eyt) or not 0 < eyt <= 0.03:
        out.append(f'{w}.entry_y_tol: 0 초과 0.03 이하 숫자여야 함(필수, 칸 안 노란 화소의 세로 중심이 point.y·칸 사각형 중심과 맞아야 하는 허용 오차)')
    rdm = spec.get('row_diff_max')
    if not _num(rdm) or not 0 < rdm <= 0.3:
        out.append(f'{w}.row_diff_max: 0 초과 0.3 이하 숫자여야 함(필수, 행 클릭 직전 줄 띠의 평균 절대 화소 차이 상한 0~1)')
    tdm = spec.get('title_diff_min')
    if not _num(tdm) or not 0 < tdm <= 0.5:
        out.append(f'{w}.title_diff_min: 0 초과 0.5 이하 숫자여야 함(필수, 성공 판정에서 제목이 사라졌다고 보는 제목 영역 평균 절대 화소 차이 하한 0~1)')
    nbr = spec.get('neighbor_rects')
    if not isinstance(nbr, dict):
        out.append(f'{w}.neighbor_rects: 객체여야 함(필수, 상태별 이웃(위·아래) 칸 사각형 목록)')
    else:
        for name in (entries if isinstance(entries, dict) else {}):
            wn = f'{w}.neighbor_rects.{name}'
            rects = nbr.get(name)
            if not isinstance(rects, list) or not rects or not all(_rect(r) for r in rects):
                out.append(f'{wn}: 0..1 범위 비율 사각형의 비어 있지 않은 목록이어야 함(필수)')
                continue
            own = entries[name].get('rect') if isinstance(entries[name], dict) else None
            if _rect(own) and any(own[0] < r[2] and r[0] < own[2] and own[1] < r[3] and r[1] < own[3] for r in rects):
                out.append(f'{wn}: 칸 자신의 rect와 겹치면 안 됨(이웃 칸만 가리켜야 함)')
            pt = entries[name].get('point') if isinstance(entries[name], dict) else None
            if _num(eyt) and isinstance(pt, list) and len(pt) == 2 and _num(pt[1]):
                pitch = min(abs((r[1] + r[3]) / 2 - pt[1]) for r in rects)      # point.y와 이웃 칸 중심 사이 최소 거리(칸 간격)
                if eyt >= pitch / 4:
                    out.append(f'{w}.entry_y_tol: {name}의 칸 간격({pitch:.4f})의 1/4({pitch / 4:.4f}) 미만이어야 함'
                               '(그 이상이면 반 칸 밀린 강조도 통과한다)')
        for name in nbr:
            if not isinstance(entries, dict) or name not in entries:
                out.append(f'{w}.neighbor_rects.{name}: entries에 없는 상태')
    fs = spec.get('frame_size')
    if not isinstance(fs, dict):
        out.append(f'{w}.frame_size: 객체 {{w, h, tol}}여야 함(필수, 카드 좌표를 잡은 기준 해상도)')
    else:
        for k in ('w', 'h'):
            if not _int(fs.get(k)) or fs[k] <= 0:
                out.append(f'{w}.frame_size.{k}: 양의 정수여야 함(필수)')
        if not _num(fs.get('tol')) or not 0 < fs['tol'] <= 0.1:
            out.append(f'{w}.frame_size.tol: 0 초과 0.1 이하 숫자여야 함(필수, 가로·세로 비율 허용 오차)')
    if not _int(spec.get('after_click_reads')) or not 2 <= spec['after_click_reads'] <= 20:
        out.append(f'{w}.after_click_reads: 2..20 정수여야 함(필수, loading 확인 뒤 제목이 안 보이는 연속 표본 수)')
    after = spec.get('after_click_states')
    if not isinstance(after, list) or not after or not all(isinstance(s, str) for s in after):
        out.append(f'{w}.after_click_states: 비어 있지 않은 문자열 목록이어야 함(필수)')
    else:
        for s in after:
            if s not in names:
                out.append(f'{w}.after_click_states: {s!r}은 states에 없음')


def validate_card(data: Any) -> list[str]:
    """카드의 문제 목록. 비어 있으면 올바른 카드다. 어떤 입력에도 예외를 던지지 않는다."""
    if not isinstance(data, dict):
        return ['카드가 객체(dict)가 아님']
    data, out = flatten(data)           # perception.concepts의 내장 탐지기 절은 평평한 자리에서 검사한다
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
            if 'launch' in b and b['launch'] is not None and not _text(b['launch']):
                out.append('build.launch: null 또는 비어 있지 않은 문자열이어야 함')
            if 'window_wait_s' in b and (not _num(b['window_wait_s']) or b['window_wait_s'] <= 0):
                out.append('build.window_wait_s: 양수여야 함')
    if data.get('screen') is not None:           # 쓰는 쪽이 null을 없는 것으로 읽는다(freespace.py)
        _check_screen(data['screen'], out)
    for f in ('capabilities', 'objective_types'):
        if f in data and not isinstance(data[f], dict):
            out.append(f'{f}: 객체가 아님')
    if 'input' in data:
        _check_input(data['input'], out)
    if 'controls' in data:
        _check_controls(data['controls'], out)
    if 'map' in data:
        _check_map(data['map'], data.get('controls'), out)
    if 'perception' in data:
        _check_perception(data['perception'], out, data.get('screen'), data.get('states'), data.get('controls'))
    if data.get('mission') is not None:
        _check_mission(data['mission'], data.get('controls'), data.get('screen'), data.get('perception'), out)
    if data.get('save_load') is not None:        # 없거나 null이면 사전 단계가 없는 카드다
        _check_save_load(data['save_load'], data.get('states'), out)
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
    """검증을 통과한 카드. 안의 데이터는 복사본이고, 조회 결과도 복사본이라 밖에서 못 바꾼다.

    base_dir는 카드의 상대 경로(템플릿, kNN 자료)를 푸는 기준 폴더다. load가 카드 파일의 폴더로 채운다.
    """
    data: Any
    base_dir: Optional[Path] = None

    @classmethod
    def from_dict(cls, d: Any, base_dir: Any = None) -> 'GameCard':
        """dict로 카드를 만든다. 다른 카드를 고쳐 다시 만들 때는 상대 경로가 풀리도록 base_dir=card.base_dir를 넘긴다."""
        problems = validate_card(d)
        if problems:
            raise CardError(problems)
        return cls(copy.deepcopy(flatten(d)[0]), Path(base_dir) if base_dir is not None else None)

    @classmethod
    def load(cls, path: Any) -> 'GameCard':
        """JSON 파일을 읽어 카드를 만든다. 읽기·해석 실패도 CardError."""
        try:
            with open(Path(path), encoding='utf-8') as f:
                d = json.load(f)
        except (OSError, ValueError) as e:
            raise CardError([f'카드를 읽을 수 없음: {e}']) from e
        return cls.from_dict(d, Path(path).resolve().parent)

    def resolve_path(self, p: Any) -> Path:
        """카드에 적힌 경로. 절대 경로는 그대로, 상대 경로는 base_dir 기준(없으면 현재 폴더 기준)."""
        path = Path(p)
        if path.is_absolute() or self.base_dir is None:
            return path
        return self.base_dir / path

    def motion_roi(self) -> Optional[dict]:
        """자기 움직임 영역 {'exclude': [사각형, ...], 'include': 사각형, 'stat': 'mean'|'median', 'low', 'ok'}.
        카드에 적지 않은 값은 기본값(뺄 영역 없음, 화면 전체, mean, 0.01, 0.03). low·ok는 막힘·부딪힘·진행 판정이
        self_motion에 쓰는 문턱이다. perception.motion_roi가 없으면 None(self_motion을 내지 않는다)."""
        spec = (self.data.get('perception') or {}).get('motion_roi')
        if spec is None:
            return None
        spec = copy.deepcopy(spec)
        return {'exclude': [list(r) for r in spec.get('exclude', [])],
                'include': list(spec.get('include', [0.0, 0.0, 1.0, 1.0])),
                'stat': spec.get('stat', 'mean'),
                'low': float(spec.get('low', DEFAULT_MOTION_LOW)),
                'ok': float(spec.get('ok', DEFAULT_MOTION_OK))}

    def place_stuck(self) -> Optional[dict]:
        """place 해시 막힘 뒷받침 {'max_bits', 'after_ms'}. 이동 키를 누르는 동안 신호 place가 max_bits 이하로 after_ms 이어지면
        StuckMonitor가 막힘으로 본다. perception.place_stuck이 없으면 None(뒷받침 없음)."""
        spec = (self.data.get('perception') or {}).get('place_stuck')
        if spec is None:
            return None
        return {'max_bits': int(spec['max_bits']), 'after_ms': int(spec['after_ms'])}

    def knn(self) -> Optional[dict]:
        """kNN 설정 {'path': 푼 경로(Path), 'k', 'min_confidence', 'rules_only': 상태 이름 튜플(없으면 빈 튜플)}.
        rules_only 상태는 규칙으로만 판정한다(체인에서 kNN이 그 상태를 답하면 버린다). perception.knn이 없으면 None(규칙만 쓴다)."""
        spec = (self.data.get('perception') or {}).get('knn')
        if spec is None:
            return None
        out = copy.deepcopy(DEFAULT_KNN)
        out.update({k: copy.deepcopy(v) for k, v in spec.items() if k in ('k', 'min_confidence')})
        out['rules_only'] = tuple(spec.get('rules_only') or ())
        out['path'] = self.resolve_path(spec['path'])
        return out

    def minimap_route(self) -> Optional[dict]:
        """미니맵 경로 지각 설정. 카드의 perception.minimap_route 깊은 사본에 bottom_band(없으면 0.0)와
        roi(없으면 screen.hud_rois.minimap의 사본)를 채운다. 없거나 null이면 None(route_visible·route_bearing을 내지 않는다)."""
        spec = (self.data.get('perception') or {}).get('minimap_route')
        if spec is None:
            return None
        out = copy.deepcopy(spec)
        out.setdefault('bottom_band', 0.0)
        if 'roi' not in out:
            out['roi'] = list(self.data['screen']['hud_rois']['minimap'])
        return out

    def mission(self) -> Optional[dict]:
        """미션 행동 설정. 카드의 mission 깊은 사본에서 있는 절(prompt·quest·choice·marker·combat·dist_bias·loop_heading·talk_hold·damage·retreat·stealth·safety_gate 등 DEFAULT_MISSION의 절)만 남기고
        적지 않은 값을 DEFAULT_MISSION으로 채운다(prompt의 deny·allow는 기본값이 없어 적었을 때만 있다: allow가 없으면 제한 없음).
        없거나 null이면 None(미션 행동을 끈다)."""
        spec = self.data.get('mission')
        if spec is None:
            return None
        out = {}
        for name, defaults in DEFAULT_MISSION.items():
            if spec.get(name) is not None:
                sec = copy.deepcopy(defaults)
                sec.update(copy.deepcopy(spec[name]))
                out[name] = sec
        return out

    def save_load(self) -> Optional[dict]:
        """세이브 불러오기 사전 단계 설정(save_load 절)의 깊은 사본. 없거나 null이면 None(이 카드로는 --load-save를 할 수 없다)."""
        spec = self.data.get('save_load')
        return copy.deepcopy(spec) if spec is not None else None

    def quest_marker(self) -> Optional[dict]:
        """목표 마커 지각 설정. 카드의 perception.quest_marker 깊은 사본에 적지 않은 값을 DEFAULT_QUEST_MARKER로 채운다.
        ring.template은 카드 폴더 기준 경로로 푼다. 없거나 null이면 None(marker_* 신호를 내지 않는다)."""
        spec = (self.data.get('perception') or {}).get('quest_marker')
        if spec is None:
            return None
        out = copy.deepcopy(DEFAULT_QUEST_MARKER)
        out.update(copy.deepcopy(spec))
        if out.get('ring') is not None:
            out['ring']['template'] = str(self.resolve_path(out['ring']['template']))
        return out

    def marker_dist(self) -> Optional[dict]:
        """목표 마커 거리 글자 지각 설정. 카드의 perception.marker_dist 깊은 사본에 적지 않은 값을 DEFAULT_MARKER_DIST로 채운다.
        없거나 null이면 None(objective_dist를 내지 않는다)."""
        spec = (self.data.get('perception') or {}).get('marker_dist')
        if spec is None:
            return None
        out = copy.deepcopy(DEFAULT_MARKER_DIST)
        out.update(copy.deepcopy(spec))
        return out

    def prompt_cue(self) -> Optional[dict]:
        """상호작용 안내 키 상자 지각 설정. 카드의 perception.prompt_cue 깊은 사본에 적지 않은 값을 DEFAULT_PROMPT_CUE로 채운다.
        없거나 null이면 None(prompt_cue 신호를 내지 않는다). template의 상대 경로는 base_dir 기준이다."""
        spec = (self.data.get('perception') or {}).get('prompt_cue')
        if spec is None:
            return None
        out = copy.deepcopy(DEFAULT_PROMPT_CUE)
        out.update(copy.deepcopy(spec))
        return out

    def talk_cue(self) -> Optional[dict]:
        """대사 중 HUD 안내(예: 'Skip Ahead') 지각 설정. perception.talk_cue 깊은 사본에 적지 않은 값을 DEFAULT_PROMPT_CUE로 채운다.
        없거나 null이면 None(talk_cue 신호를 내지 않는다)."""
        spec = (self.data.get('perception') or {}).get('talk_cue')
        if spec is None:
            return None
        out = copy.deepcopy(DEFAULT_PROMPT_CUE)
        out.update(copy.deepcopy(spec))
        return out

    def enemy_marker(self) -> Optional[dict]:
        """적 표시(해골) 지각 설정. 카드의 perception.enemy_marker 깊은 사본에 적지 않은 값을 DEFAULT_ENEMY_MARKER로 채운다.
        없거나 null이면 None(enemy_* 신호를 내지 않는다)."""
        spec = (self.data.get('perception') or {}).get('enemy_marker')
        if spec is None:
            return None
        out = copy.deepcopy(DEFAULT_ENEMY_MARKER)
        out.update(copy.deepcopy(spec))
        return out

    def combat_hud(self) -> Optional[dict]:
        """전투 HUD 지각 설정. 카드의 perception.combat 깊은 사본에 on_frames·off_frames 기본값을 채운다.
        없거나 null이면 None(combat 신호를 내지 않는다). banner의 템플릿 상대 경로는 base_dir 기준이다."""
        spec = (self.data.get('perception') or {}).get('combat')
        if spec is None:
            return None
        out = copy.deepcopy(DEFAULT_COMBAT)
        out.update(copy.deepcopy(spec))
        return out

    def hp_bar(self) -> Optional[dict]:
        """체력 막대 지각 설정(perception.combat과 같은 꼴). 깊은 사본에 on_frames·off_frames 기본값을 채운다.
        없거나 null이면 None(hp_bar 신호를 내지 않는다)."""
        spec = (self.data.get('perception') or {}).get('hp_bar')
        if spec is None:
            return None
        out = copy.deepcopy(DEFAULT_COMBAT)
        out.update(copy.deepcopy(spec))
        return out

    def hp_number(self) -> Optional[dict]:
        """체력 숫자 지각 설정. perception.hp_number 깊은 사본에 적지 않은 값을 DEFAULT_HP_NUMBER로 채운다.
        없거나 null이면 None(hp_read·hp·hp_frac 신호를 내지 않는다)."""
        spec = (self.data.get('perception') or {}).get('hp_number')
        if spec is None:
            return None
        out = copy.deepcopy(DEFAULT_HP_NUMBER)
        out.update(copy.deepcopy(spec))
        return out

    def hit_direction(self) -> Optional[dict]:
        """피격 방향 호 지각 설정. perception.hit_direction 깊은 사본에 적지 않은 값을 DEFAULT_HIT_DIRECTION으로 채운다.
        없거나 null이면 None(hit_direction_deg 신호를 내지 않는다)."""
        spec = (self.data.get('perception') or {}).get('hit_direction')
        if spec is None:
            return None
        out = copy.deepcopy(DEFAULT_HIT_DIRECTION)
        out.update(copy.deepcopy(spec))
        return out

    def ammo(self) -> Optional[dict]:
        """탄약 HUD 지각 설정. perception.ammo 깊은 사본에 적지 않은 값을 DEFAULT_AMMO로 채우고 rect(없으면 screen.hud_rois.ammo의 사본)를 채운다.
        없거나 null이면 None(ammo_mag·ammo_reserve·ammo_empty·ammo_low 신호를 내지 않는다)."""
        spec = (self.data.get('perception') or {}).get('ammo')
        if spec is None:
            return None
        out = copy.deepcopy(DEFAULT_AMMO)
        out.update(copy.deepcopy(spec))
        if 'rect' not in out:
            out['rect'] = list(self.data['screen']['hud_rois']['ammo'])
        return out

    def prompt_hud(self) -> Optional[dict]:
        """키 안내 목록 지각 설정. perception.prompts 깊은 사본에 적지 않은 값을 DEFAULT_PROMPT_HUD로 채운다.
        없거나 null이면 None(in_vehicle·weapon_drawn 신호를 내지 않는다)."""
        spec = (self.data.get('perception') or {}).get('prompts')
        if spec is None:
            return None
        out = copy.deepcopy(DEFAULT_PROMPT_HUD)
        out.update(copy.deepcopy(spec))
        return out

    def skill_hud(self) -> Optional[dict]:
        """전투 장비 칸 지각 설정. perception.skill 깊은 사본에 적지 않은 값을 DEFAULT_SKILL_HUD로 채운다.
        없거나 null이면 None(gadget_ready 신호를 내지 않는다)."""
        spec = (self.data.get('perception') or {}).get('skill')
        if spec is None:
            return None
        out = copy.deepcopy(DEFAULT_SKILL_HUD)
        out.update(copy.deepcopy(spec))
        return out

    def weapon_hud(self) -> Optional[dict]:
        """무기 HUD 지각 설정. perception.weapon 깊은 사본에 적지 않은 값을 DEFAULT_WEAPON_HUD로 채운다.
        없거나 null이면 None(weapon_name·weapon_class·weapon_slot 신호를 내지 않는다)."""
        spec = (self.data.get('perception') or {}).get('weapon')
        if spec is None:
            return None
        out = copy.deepcopy(DEFAULT_WEAPON_HUD)
        out.update(copy.deepcopy(spec))
        return out

    def stance(self) -> Optional[dict]:
        """자세 아이콘 지각 설정. perception.stance 깊은 사본에 적지 않은 값을 DEFAULT_STANCE로 채운다.
        없거나 null이면 None(stance_read·stance 신호를 내지 않는다)."""
        spec = (self.data.get('perception') or {}).get('stance')
        if spec is None:
            return None
        out = copy.deepcopy(DEFAULT_STANCE)
        out.update(copy.deepcopy(spec))
        return out

    def burn_cue(self) -> Optional[dict]:
        """화상 상태 아이콘 지각 설정. perception.burn_cue 깊은 사본에 적지 않은 값을 DEFAULT_PROMPT_CUE로 채운다.
        없거나 null이면 None(burn_cue 신호를 내지 않는다)."""
        spec = (self.data.get('perception') or {}).get('burn_cue')
        if spec is None:
            return None
        out = copy.deepcopy(DEFAULT_PROMPT_CUE)
        out.update(copy.deepcopy(spec))
        return out

    def talk_sub(self) -> Optional[dict]:
        """대사 자막 지각 설정(perception.combat과 같은 꼴). 깊은 사본에 on_frames·off_frames 기본값을 채운다.
        없거나 null이면 None(talk_sub 신호를 내지 않는다)."""
        spec = (self.data.get('perception') or {}).get('talk_sub')
        if spec is None:
            return None
        out = copy.deepcopy(DEFAULT_COMBAT)
        out.update(copy.deepcopy(spec))
        return out

    def launch(self) -> Optional[str]:
        """게임을 띄우는 문자열(build.launch). 없으면 None."""
        return self.data['build'].get('launch') or None

    def window_wait_s(self) -> float:
        """게임 창을 기다리는 초(build.window_wait_s). 없으면 DEFAULT_WINDOW_WAIT_S."""
        return float(self.data['build'].get('window_wait_s', DEFAULT_WINDOW_WAIT_S))

    def ocr_lang(self) -> str:
        """Tesseract 언어(screen.ocr_lang). 없으면 'eng'."""
        return (self.data.get('screen') or {}).get('ocr_lang') or DEFAULT_OCR_LANG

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

    def loop(self) -> Optional[dict]:
        """map.loop 섹션(돌아온 곳 확인)의 사본. map이나 loop가 없으면 None(확인을 끈다)."""
        lp = (self.data.get('map') or {}).get('loop')
        return copy.deepcopy(lp) if lp is not None else None

    def explorer(self) -> str:
        """탐색 방식 'sectors' | 'visual'. map 섹션이나 map.explorer가 없으면 'sectors'."""
        return (self.data.get('map') or {}).get('explorer', DEFAULT_EXPLORER)

    def camera(self) -> dict:
        """카메라 {'hfov_deg', 'vfov_deg', 'eye_m'}. 카드에 적지 않은 값은 기본값. 사본."""
        c = copy.deepcopy(DEFAULT_CAMERA)
        c.update(copy.deepcopy((self.data.get('map') or {}).get('camera') or {}))
        return c

    def near_wall(self) -> dict:
        """벽 가까움 설정 {'stop', 'frames'}. 카드에 적지 않은 값은 기본값. 사본."""
        return self._perception('near_wall', DEFAULT_NEAR_WALL)

    def depth(self) -> dict:
        """깊이 지각 설정 {'model', 'short_side', 'hz', 'strips'}. 카드에 적지 않은 값은 기본값. 사본."""
        return self._perception('depth', DEFAULT_DEPTH)

    def door(self) -> Optional[dict]:
        """문 규칙. 카드의 perception.door 사본(hsv_lo, hsv_hi, min_width 중 적은 것). 없으면 None(문을 찾지 않는다)."""
        d = (self.data.get('perception') or {}).get('door')
        return copy.deepcopy(d) if d is not None else None

    def landmarks(self) -> dict:
        """표지 규칙 {종류: {hsv_lo, hsv_hi, min_area, height_m}}. 카드의 perception.landmarks 깊은 사본. 없으면 {}(표지를 찾지 않는다)."""
        return copy.deepcopy((self.data.get('perception') or {}).get('landmarks') or {})

    def _perception(self, name: str, defaults: dict) -> dict:
        p = copy.deepcopy(defaults)
        p.update(copy.deepcopy((self.data.get('perception') or {}).get(name) or {}))
        return p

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

    def position_stuck(self) -> Any:
        """rules.position_stuck의 사본: None(기본 문턱), False(끔), 객체(문턱)."""
        return copy.deepcopy(self.data['rules'].get('position_stuck'))

    def probe_rules(self) -> dict:
        """탐침 설정. 카드에 적지 않은 값은 기본값."""
        p = copy.deepcopy(DEFAULT_PROBE)
        p.update(copy.deepcopy(self.data['rules'].get('probe', {})))
        return p
