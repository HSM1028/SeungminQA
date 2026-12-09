"""탐지기 등록표. 게임 카드의 perception.concepts.<개념>.detectors가 개념마다 어느 탐지기를 어떤 값으로 쓸지 고른다.

카드 형식:
    "perception": {
      "concepts": {
        "enemy": {"detectors": [{"detector": "hsv_marker", "ranges": [...], ...}]},
        "hp":    {"detectors": [{"detector": "hud_color", "signal": "hp_bar", "checks": [...]}]}
      }
    }
detector는 TYPES의 이름, signal은 한 탐지기를 여러 신호에 쓰는 종류에서만 적고, 나머지 키는 그 탐지기의 값(문턱 등)이다.

flatten(card)은 내장 탐지기의 절을 옛 평평한 자리(perception.enemy_marker 등)로 옮긴다. GameCard는 이 결과를 들고 있어
검증기와 카드 조회, 실행 코드는 두 형식을 구별하지 않는다. 평평한 형식의 카드도 그대로 쓴다. 한 자리를 두 곳에 적으면 오류다.
새 탐지기(평평한 자리가 없는 것)는 register로 더하고, 그 절은 perception.concepts에 남는다.

build_signals(card)는 빠른 지각이 부를 신호 함수 목록을 만든다. 순서는 같은 키를 낼 때 뒤가 이긴다(FastPerception).

표준 라이브러리만 쓴다. 지각 모듈은 쓸 때 읽는다.
"""
from __future__ import annotations

import copy
import importlib
from typing import Any, Callable, NamedTuple, Optional

CONCEPTS = ('enemy', 'hostile_signal', 'ally', 'objective', 'route', 'hp', 'ammo', 'weapon', 'body', 'interact', 'talk',
            'space')
"""perception.concepts에 쓸 수 있는 개념 이름. 신호 표(agent.perception.vocab)의 개념(코어 화면 신호 frame 제외)과 ally다."""


class Detector(NamedTuple):
    concepts: tuple                         # 이 탐지기를 적을 수 있는 개념
    flat: Optional[str] = None              # 옮겨 갈 평평한 자리
    signals: tuple = ()                     # signal로 평평한 자리를 고르는 종류의 허용 (signal, 개념) 쌍
    build: Optional[Callable] = None        # 등록한 탐지기만: (spec, card) -> (image -> 신호 dict)
    check: Optional[Callable] = None        # 등록한 탐지기만: (spec) -> 문제 문자열 목록


TYPES: dict[str, Detector] = {
    'hsv_marker': Detector(('enemy',), 'enemy_marker'),                      # 색 성분 표시 + 조준선
    'hud_color': Detector(('hostile_signal', 'hp', 'talk'),
                          signals=(('combat', 'hostile_signal'), ('hp_bar', 'hp'), ('talk_sub', 'talk'))),
    'template_match': Detector(('hp', 'interact', 'talk'),
                               signals=(('burn_cue', 'hp'), ('prompt_cue', 'interact'), ('talk_cue', 'talk'))),
    'hit_arc': Detector(('hostile_signal',), 'hit_direction'),
    'hsv_ring_marker': Detector(('objective',), 'quest_marker'),
    'marker_distance_ocr': Detector(('objective',), 'marker_dist'),           # 따로 도는 OCR(빠른 지각 아님)
    'minimap_route': Detector(('route',), 'minimap_route'),
    'hp_digits': Detector(('hp',), 'hp_number'),
    'ammo_digits': Detector(('ammo',), 'ammo'),
    'weapon_template': Detector(('weapon',), 'weapon'),
    'skill_icon': Detector(('weapon',), 'skill'),
    'stance_icon': Detector(('body',), 'stance'),
    'prompt_templates': Detector(('body',), 'prompts'),
}


def register(name: str, concepts: tuple, build: Callable, check: Optional[Callable] = None) -> None:
    """평평한 자리가 없는 새 탐지기를 더한다. 카드를 읽기 전에 불러야 한다(이 파일의 TYPES에 한 줄 더해도 같다).
    build(spec, card)는 image -> 신호 dict 함수를 준다. 신호 이름은 agent.perception.vocab의 표준 이름을 쓴다."""
    unknown = [c for c in concepts if c not in CONCEPTS]
    if name in TYPES or unknown or not concepts:
        raise ValueError(f'탐지기를 등록할 수 없음: {name} {concepts}')
    TYPES[name] = Detector(tuple(concepts), build=build, check=check)


def flatten(data: Any) -> tuple[Any, list[str]]:
    """(내장 탐지기 절을 평평한 자리로 옮긴 카드 사본, 문제 목록). perception.concepts가 없으면 받은 객체를 그대로 준다.
    등록한 탐지기의 항목만 perception.concepts에 남고, 남는 것이 없으면 concepts를 지운다. 어떤 입력에도 예외를 던지지 않는다."""
    if not isinstance(data, dict) or not isinstance(data.get('perception'), dict) or 'concepts' not in data['perception']:
        return data, []
    out = copy.deepcopy(data)
    perception = out['perception']
    concepts = perception.pop('concepts')
    problems: list[str] = []
    if not isinstance(concepts, dict):
        return out, ['perception.concepts: 객체가 아님']
    kept: dict = {}
    for concept, section in concepts.items():
        where = f'perception.concepts.{concept}'
        if concept not in CONCEPTS:
            problems.append(f'{where}: 모르는 개념({", ".join(CONCEPTS)})')
            continue
        entries = section.get('detectors') if isinstance(section, dict) else None
        if not isinstance(entries, list):
            problems.append(f'{where}.detectors: 목록이 아님')
            continue
        for i, entry in enumerate(entries):
            w = f'{where}.detectors[{i}]'
            name = entry.get('detector') if isinstance(entry, dict) else None
            kind = TYPES.get(name) if isinstance(name, str) else None
            if kind is None:
                problems.append(f'{w}.detector: 모르는 탐지기 {name!r}')
                continue
            if concept not in kind.concepts:
                problems.append(f'{w}: {name}은 {"·".join(kind.concepts)} 개념에만 쓴다')
                continue
            spec = {k: v for k, v in entry.items() if k != 'detector'}
            if kind.build is not None:                      # 등록한 탐지기
                if kind.check is not None:
                    try:
                        problems.extend(f'{w}.{p}' for p in kind.check(spec))
                    except Exception as e:                  # 검사 모듈을 읽지 못해도 카드 검증은 예외를 내지 않는다
                        problems.append(f'{w}: {name} 값을 검사할 수 없음({type(e).__name__}: {e})')
                kept.setdefault(concept, {'detectors': []})['detectors'].append(copy.deepcopy(entry))
                continue
            flat = kind.flat
            if kind.signals:
                allowed = [s for s, c in kind.signals if c == concept]
                flat = spec.pop('signal', None)
                if flat not in allowed:
                    problems.append(f'{w}.signal: {concept}의 {name}은 {", ".join(allowed)} 중 하나')
                    continue
            elif 'signal' in spec:
                problems.append(f'{w}.signal: {name}은 signal을 받지 않는다')
                continue
            if perception.get(flat) is not None:
                problems.append(f'{w}: perception.{flat}을 두 곳에 적었다')
                continue
            perception[flat] = spec
    if kept:
        perception['concepts'] = kept
    return out, problems


# ------------------------------------------------------------ 빠른 지각 신호 함수

def _mod(name: str):
    return importlib.import_module(f'agent.perception.{name}')


def _spec(card: Any, accessor: str) -> Optional[dict]:
    get = getattr(card, accessor, None)     # 시험의 가짜 카드는 일부 조회만 있다
    return get() if get is not None else None


def _plain(accessor: str, module: str, with_dir: bool = False, name: Optional[str] = None) -> Callable:
    def make(card: Any, shared: dict) -> Optional[Callable]:
        spec = _spec(card, accessor)
        if spec is None:
            return None
        args = (spec, card.base_dir) if with_dir else (spec,)
        kw = {} if name is None else {'name': name}
        return _mod(module).make_signals(*args, **kw)
    return make


def _combat(card: Any, shared: dict) -> Optional[Callable]:
    spec = _spec(card, 'combat_hud')
    return None if spec is None else _mod('combat_hud').make_signals(spec, base_dir=card.base_dir)


def _ammo(card: Any, shared: dict) -> Optional[Callable]:
    spec = _spec(card, 'ammo')
    if spec is None:
        return None
    from agent.perception.fast import _HSV_TLS
    raw_signals = _mod('ammo_hud').make_signals(spec, card.base_dir)
    cache_key = ('ammo', id(raw_signals))

    def signals(image: Any) -> dict:
        # v5.31 L1 / v5.32 P2: deduplicate ammo_hud strictly inside hsv_frame_scope (no dangling frame ref!)
        entry = getattr(_HSV_TLS, 'entry', None)
        if entry is not None and entry[0] is image and len(entry) >= 3:
            memo = entry[2]
            if cache_key in memo:
                return dict(memo[cache_key])
            res = raw_signals(image)
            memo[cache_key] = res
            return dict(res)
        return raw_signals(image)

    shared['ammo_present'] = lambda image: signals(image)['ammo_mag'] is not None   # 무기 판독이 쓴다
    return signals


def _weapon(card: Any, shared: dict) -> Optional[Callable]:
    spec = _spec(card, 'weapon_hud')
    return None if spec is None else _mod('weapon_hud').make_signals(spec, card.base_dir, shared.get('ammo_present'))


def _combat_throttle(fn: Callable, stride: int) -> Callable:
    """Inside FastPerception hsv_frame_scope during active combat, reuse output for (stride - 1) frames."""
    from agent.perception.fast import _HSV_TLS, frame_combat_active
    cache: list = [None, None, 0]

    def signals(image: Any) -> dict:
        if getattr(_HSV_TLS, 'entry', None) is None:
            cache[1] = None
            return dict(fn(image))
        shape = getattr(image, 'shape', None)
        if frame_combat_active() and cache[1] is not None and cache[0] == shape and cache[2] + 1 < stride:
            cache[2] += 1
            return dict(cache[1])
        out = fn(image)
        cache[0], cache[1], cache[2] = shape, out, 0
        return dict(out)

    return signals


def _enemy_marker(card: Any, shared: dict) -> Optional[Callable]:
    spec = _spec(card, 'enemy_marker')
    return None if spec is None else _mod('enemy_marker').make_signals(spec, include_alt_chevron=True)


def _minimap_route(card: Any, shared: dict) -> Optional[Callable]:
    spec = _spec(card, 'minimap_route')
    if spec is None:
        return None
    fn = _mod('minimap_route').make_signals(spec, include_reach=True, include_alerts_all=True)
    return _combat_throttle(fn, 2)


def _quest_marker(card: Any, shared: dict) -> Optional[Callable]:
    spec = _spec(card, 'quest_marker')
    return None if spec is None else _combat_throttle(_mod('quest_marker').make_signals(spec), 3)


FAST: tuple = (
    # (평평한 자리, 만드는 함수). 이 순서로 만들고, 신호는 거꾸로 적용한다(뒤에 만든 것이 먼저 돈다).
    ('minimap_route', _minimap_route),
    ('quest_marker', _quest_marker),
    ('combat', _combat),
    ('enemy_marker', _enemy_marker),
    ('prompt_cue', _plain('prompt_cue', 'prompt_cue', with_dir=True)),
    ('talk_sub', _plain('talk_sub', 'combat_hud', name='talk_sub')),
    ('talk_cue', _plain('talk_cue', 'prompt_cue', with_dir=True, name='talk_cue')),
    ('hp_bar', _plain('hp_bar', 'combat_hud', name='hp_bar')),
    ('burn_cue', _plain('burn_cue', 'prompt_cue', with_dir=True, name='burn_cue')),
    ('hp_number', _plain('hp_number', 'hp_number', with_dir=True)),
    ('stance', _plain('stance', 'stance')),
    ('hit_direction', _plain('hit_direction', 'hit_direction')),
    ('ammo', _ammo),
    ('prompts', lambda card, shared: (
        None if _spec(card, 'prompt_hud') is None
        else _combat_throttle(_mod('prompt_hud').make_signals(_spec(card, 'prompt_hud'), card.base_dir), 2)
    )),
    ('skill', _plain('skill_hud', 'skill_hud')),
    ('weapon', _weapon),
)


def build_signals(card: Any) -> list[Callable]:
    """카드가 고른 탐지기의 신호 함수 목록: 내장(FAST의 거꾸로 순서) 다음에 등록한 탐지기(카드에 적은 순서)."""
    shared: dict = {}
    built = [fn for fn in (make(card, shared) for _, make in FAST) if fn is not None]
    built.reverse()
    perception = (getattr(card, 'data', None) or {}).get('perception') or {}
    for section in (perception.get('concepts') or {}).values():
        for entry in section['detectors']:
            spec = {k: copy.deepcopy(v) for k, v in entry.items() if k != 'detector'}
            built.append(TYPES[entry['detector']].build(spec, card))
    return built


# ------------------------------------------------------------ 등록한 탐지기(평평한 자리가 없다)

def _rtdetr(spec: dict, card: Any) -> Callable:
    return _mod('detector').make_signals(spec, card)


def _rtdetr_check(spec: dict) -> list[str]:
    return _mod('detector').check(spec)


register('rtdetr', ('enemy',), _rtdetr, _rtdetr_check)      # 사람 탐지기(main-perceive-d60). 조준 전용
