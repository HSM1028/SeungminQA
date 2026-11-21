"""연구 실행 계획: (케이스, 테스트케이스, 군) 행렬, 세션 옵션 변환, 결과 폴더 요약."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from agent.research import cases as rc

ARTIFACTS_DIR = Path(__file__).resolve().parents[3] / 'artifacts' / 'research'
"""결과 폴더의 기본 위치(prototype-local-qa/artifacts/research)."""

RUNNABLE_STATUSES = ('ready', 'needs_live_input')
"""이 status만 실행을 허용한다. needs_live_input은 실제 입력이 필요하다는 표시일 뿐이다."""

TIMESTAMP_FORMAT = '%Y%m%d-%H%M%S'

if TYPE_CHECKING:
    from agent.runtime.session import SessionOptions


def _qa_dir(research_dir: Any = None) -> Path:
    return (Path(research_dir) if research_dir else rc.RESEARCH_DIR).parent


def gamecard_path(game: str, research_dir: Any = None) -> Path:
    return _qa_dir(research_dir) / 'games' / game / 'gamecard.json'


def blocked_by(case: dict, tc: dict, research_dir: Any = None) -> Optional[str]:
    """테스트케이스를 지금 실행할 수 없는 이유. 실행할 수 있으면 None."""
    subject = case.get('subject') if isinstance(case.get('subject'), dict) else {}
    game = subject.get('game')
    if subject.get('status') == 'pending' or not game:
        return '대상 미정'
    if not gamecard_path(game, research_dir).is_file():
        return f'게임 카드 없음: qa/games/{game}/gamecard.json'
    status = tc.get('status')
    if status not in RUNNABLE_STATUSES:
        return str(status)
    return None


def matrix(research_dir: Any = None) -> list[dict]:
    """모든 (케이스, 테스트케이스, 군) 조합. 케이스나 군 정의가 올바르지 않으면 ValueError."""
    groups = rc.load_groups(Path(research_dir) / 'groups.json' if research_dir else None)
    problems = rc.validate_groups(groups)
    if problems:
        raise ValueError('군 정의 오류: ' + '; '.join(problems))
    rows: list[dict] = []
    for name in rc.list_cases(research_dir):
        case = rc.load_case(name, research_dir)
        problems = rc.validate_case(case, groups)
        if problems:
            raise ValueError(f'케이스 {name} 정의 오류: ' + '; '.join(problems))
        game = case['subject']['game']
        for tc in case['testcases']:
            reason = blocked_by(case, tc, research_dir)
            for g in case['groups']:
                rows.append({
                    'case': case['case'], 'tc': tc['id'], 'group': g,
                    'role': groups[g]['role'], 'mode': tc['mode'], 'subject': game,
                    'runnable': reason is None, 'blocked_by': reason,
                })
    return rows


def session_options(case: dict, tc: dict, group: str, groups: dict, *,
                    seconds: Optional[float] = None, exe: Optional[str] = None, exe_args: str = '',
                    dry_input: bool = False, backend: str = 'wgc',
                    out_root: Any = None, input: Optional[str] = None) -> SessionOptions:
    """'live' 테스트케이스와 군을 세션 실행 옵션으로 바꾼다. 못 돌리는 조합이면 ValueError."""
    from agent.runtime.session import SessionOptions
    subject = case.get('subject') if isinstance(case.get('subject'), dict) else {}
    game = subject.get('game')
    if subject.get('status') == 'pending' or not game:
        raise ValueError('대상 미정: 실행할 게임이 없음')
    if tc.get('mode') != 'live':
        raise ValueError(f'{tc.get("id")}: mode가 live가 아님({tc.get("mode")!r})')
    g = groups.get(group)
    if not isinstance(g, dict):
        raise ValueError(f'군 {group!r}이 정의돼 있지 않음')
    if seconds is None:
        seconds = (tc.get('task') or {}).get('seconds')
    kwargs: dict[str, Any] = {}
    if seconds is not None:
        kwargs['seconds'] = float(seconds)
    stamp = datetime.now().strftime(TIMESTAMP_FORMAT)
    out = Path(out_root) if out_root else ARTIFACTS_DIR
    out = out / case['case'] / tc['id'] / group / stamp
    return SessionOptions(
        game=game, exe=exe, exe_args=exe_args, backend=backend, dry_input=dry_input,
        slm=g['slm'], probe=False, world_model=g['world_model'], driver=g['driver'],
        label=f"{case['case']}/{tc['id']}/{group}", out=str(out), input=input, **kwargs)


def summarize_runs(out_root: Any = None) -> list[dict]:
    """결과 폴더를 훑어 (케이스, 테스트케이스, 군)별 실행 수와 마지막 summary.json의 end_reason을 모은다."""
    root = Path(out_root) if out_root else ARTIFACTS_DIR
    if not root.is_dir():
        return []
    rows: list[dict] = []
    for case_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for tc_dir in sorted(p for p in case_dir.iterdir() if p.is_dir()):
            for group_dir in sorted(p for p in tc_dir.iterdir() if p.is_dir()):
                runs = sorted(p for p in group_dir.iterdir() if p.is_dir())
                with_summary = [p for p in runs if (p / 'summary.json').is_file()]
                last = with_summary[-1] if with_summary else None
                rows.append({
                    'case': case_dir.name, 'tc': tc_dir.name, 'group': group_dir.name,
                    'runs': len(runs),
                    'evals': len(list(group_dir.glob('eval-*.json'))),
                    'last_run': last.name if last else None,
                    'end_reason': _end_reason(last / 'summary.json') if last else None,
                })
    return rows


def _end_reason(path: Path) -> Optional[str]:
    try:
        v = json.loads(path.read_text(encoding='utf-8')).get('end_reason')
    except (OSError, ValueError, AttributeError):
        return None
    return v if isinstance(v, str) else None
