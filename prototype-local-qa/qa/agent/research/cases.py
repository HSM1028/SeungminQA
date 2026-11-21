"""연구 케이스와 군 정의(JSON)를 읽고 검증한다. 표준 라이브러리만 쓴다."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

RESEARCH_DIR = Path(__file__).resolve().parents[2] / 'research'
"""케이스·군 정의가 있는 폴더(qa/research)."""

ROLES = ('experimental', 'comparison')
DRIVERS = ('bt', 'slm_only')
LEVELS = ('recognition', 'prediction', 'situation')
MODES = ('offline_frames', 'live')
SUBJECT_STATUSES = ('connected', 'pending')
TESTCASE_COUNT = 3


def _text(v: Any) -> bool:
    return isinstance(v, str) and bool(v.strip())


def _text_list(v: Any) -> bool:
    return isinstance(v, list) and len(v) >= 1 and all(_text(x) for x in v)


def _read_json(path: Path) -> Any:
    """UTF-8 JSON을 읽는다. 파일이 없으면 OSError, 형식이 틀리면 ValueError."""
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except UnicodeDecodeError as e:
        raise ValueError(f'{path}: UTF-8이 아님: {e}') from e
    except json.JSONDecodeError as e:
        raise ValueError(f'{path}: JSON 형식 오류: {e}') from e


# ---------------------------------------------------------------- 군

def load_groups(path: Any = None) -> dict:
    """군 정의를 읽는다. 기본은 research/groups.json."""
    return _read_json(Path(path) if path else RESEARCH_DIR / 'groups.json')


def validate_groups(data: Any) -> list[str]:
    """군 정의의 문제 목록. 비어 있으면 올바르다. 어떤 입력에도 예외를 던지지 않는다."""
    if not isinstance(data, dict):
        return ['군 정의가 객체(dict)가 아님']
    out: list[str] = []
    if not data:
        out.append('군이 하나도 없음')
    experimental = 0
    for name, g in data.items():
        w = f'군 {name}'
        if not _text(name):
            out.append('군 이름이 비어 있음')
        if not isinstance(g, dict):
            out.append(f'{w}: 객체가 아님')
            continue
        if not _text(g.get('title')):
            out.append(f'{w}.title: 비어 있지 않은 문자열이어야 함')
        role = g.get('role')
        if role not in ROLES:
            out.append(f'{w}.role: {role!r}은 {"|".join(ROLES)} 중 하나여야 함')
        elif role == 'experimental':
            experimental += 1
        if g.get('driver') not in DRIVERS:
            out.append(f'{w}.driver: {g.get("driver")!r}은 {"|".join(DRIVERS)} 중 하나여야 함')
        for f in ('slm', 'world_model'):
            if not isinstance(g.get(f), bool):
                out.append(f'{w}.{f}: 불리언이어야 함')
    if data and experimental != 1:
        out.append(f'실험군은 정확히 1개여야 함(현재 {experimental}개)')
    return out


# ---------------------------------------------------------------- 케이스

def list_cases(research_dir: Any = None) -> list[str]:
    """cases/*.json의 이름(확장자 뺀 것)을 정렬해 준다. 폴더가 없으면 빈 목록."""
    d = (Path(research_dir) if research_dir else RESEARCH_DIR) / 'cases'
    if not d.is_dir():
        return []
    return sorted(p.stem for p in d.glob('*.json'))


def load_case(name: str, research_dir: Any = None) -> dict:
    """케이스 하나를 읽는다. 파일이 없으면 FileNotFoundError, 형식이 틀리면 ValueError."""
    if not isinstance(name, str) or not name or Path(name).name != name or name in ('.', '..'):
        raise ValueError(f'케이스 이름이 올바르지 않음: {name!r}')
    base = Path(research_dir) if research_dir else RESEARCH_DIR
    return _read_json(base / 'cases' / f'{name}.json')


def _check_testcase(where: str, tc: Any, out: list[str]) -> None:
    if not isinstance(tc, dict):
        out.append(f'{where}: 객체가 아님')
        return
    for f in ('id', 'title', 'status'):
        if not _text(tc.get(f)):
            out.append(f'{where}.{f}: 비어 있지 않은 문자열이어야 함')
    if tc.get('level') not in LEVELS:
        out.append(f'{where}.level: {tc.get("level")!r}은 {"|".join(LEVELS)} 중 하나여야 함')
    if tc.get('mode') not in MODES:
        out.append(f'{where}.mode: {tc.get("mode")!r}은 {"|".join(MODES)} 중 하나여야 함')
    if not isinstance(tc.get('task'), dict):
        out.append(f'{where}.task: 객체가 아님')
    for f in ('procedure', 'measures'):
        if not _text_list(tc.get(f)):
            out.append(f'{where}.{f}: 비어 있지 않은 문자열 목록이어야 함')


def _check_subject(s: Any, out: list[str]) -> None:
    if not isinstance(s, dict):
        out.append('subject: 객체가 아님')
        return
    game = s.get('game')
    if game is not None and not _text(game):
        out.append('subject.game: 문자열 또는 null이어야 함')
    status = s.get('status')
    if status not in SUBJECT_STATUSES:
        out.append(f'subject.status: {status!r}은 {"|".join(SUBJECT_STATUSES)} 중 하나여야 함')
    elif status == 'connected' and game is None:
        out.append('subject: status가 connected인데 game이 null')


def _check_case_groups(names: Any, groups: Any, out: list[str]) -> None:
    if not isinstance(names, list) or not names or not all(_text(n) for n in names):
        out.append('groups: 비어 있지 않은 문자열 목록이어야 함')
        return
    defined = groups if isinstance(groups, dict) else {}
    for n in names:
        if n not in defined:
            out.append(f'groups: {n!r}은 군 정의에 없음')
    has_experimental = any(isinstance(defined.get(n), dict) and defined[n].get('role') == 'experimental'
                           for n in names)
    if not has_experimental:
        out.append('groups: 실험군이 포함되지 않음')


def validate_case(data: Any, groups: Any) -> list[str]:
    """케이스의 문제 목록. 비어 있으면 올바르다. 어떤 입력에도 예외를 던지지 않는다."""
    if not isinstance(data, dict):
        return ['케이스가 객체(dict)가 아님']
    out: list[str] = []
    for f in ('case', 'title', 'question'):
        if not _text(data.get(f)):
            out.append(f'{f}: 비어 있지 않은 문자열이어야 함')
    _check_subject(data.get('subject'), out)
    _check_case_groups(data.get('groups'), groups, out)

    tcs = data.get('testcases')
    if not isinstance(tcs, list):
        out.append('testcases: 목록이 아님')
        return out
    if len(tcs) != TESTCASE_COUNT:
        out.append(f'testcases: 정확히 {TESTCASE_COUNT}개여야 함(현재 {len(tcs)}개)')
    seen_ids: set[str] = set()
    levels: dict[str, int] = {}
    for i, tc in enumerate(tcs):
        label = tc.get('id') if isinstance(tc, dict) and _text(tc.get('id')) else f'[{i}]'
        _check_testcase(f'testcases {label}', tc, out)
        if not isinstance(tc, dict):
            continue
        tid = tc.get('id')
        if _text(tid):
            if tid in seen_ids:
                out.append(f'testcases: id {tid!r}가 중복됨')
            seen_ids.add(tid)
        if tc.get('level') in LEVELS:
            levels[tc['level']] = levels.get(tc['level'], 0) + 1
    for lv in LEVELS:
        n = levels.get(lv, 0)
        if n > 1:
            out.append(f'testcases: level {lv}가 {n}번 나옴(한 번씩이어야 함)')
        elif n == 0:
            out.append(f'testcases: level {lv}가 없음')
    return out


def find_testcase(case: Any, tc_id: Any) -> Optional[dict]:
    """케이스에서 id가 같은 테스트케이스를 찾는다. 없으면 None."""
    tcs = case.get('testcases') if isinstance(case, dict) else None
    if not isinstance(tcs, list):
        return None
    for tc in tcs:
        if isinstance(tc, dict) and tc.get('id') == tc_id:
            return tc
    return None
