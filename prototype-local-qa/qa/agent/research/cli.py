"""`research` 하위 명령: list, show, run, eval, status.

agent/__main__.py가 add_parser(sub)로 등록하고 handle(args)로 실행한다.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

from agent.research import cases as rc
from agent.research import plan

OK_END_REASONS = ('done', 'stopped', 'game_exit', 'interrupted')


def add_parser(subparsers: Any) -> Any:
    """`research` 하위 명령을 등록한다."""
    research = subparsers.add_parser('research', help='연구 실험(케이스·군)을 보고 돌린다')
    sub = research.add_subparsers(dest='research_command', required=True)

    sub.add_parser('list', help='케이스·테스트케이스·군 표(실행 가능 여부 포함)')

    show = sub.add_parser('show', help='케이스의 질문, 대상, 절차와 지표')
    show.add_argument('--case', required=True)

    run = sub.add_parser('run', help='live 테스트케이스를 한 군으로 돌린다')
    run.add_argument('--case', required=True)
    run.add_argument('--tc', required=True)
    run.add_argument('--group', required=True)
    run.add_argument('--seconds', type=float, help='기본은 테스트케이스의 task.seconds')
    run.add_argument('--exe', help='게임 실행 파일. 안 주면 이미 떠 있는 창에 붙는다')
    run.add_argument('--exe-args', default='', help='게임 실행 인자(한 문자열)')
    run.add_argument('--dry-input', action='store_true', help='입력을 보내지 않는다')
    run.add_argument('--backend', default='wgc', choices=['wgc', 'dxcam', 'gdi'])
    run.add_argument('--input', choices=['os', 'virtual'], help='입력 모드. 생략하면 게임 카드의 기본값')

    ev = sub.add_parser('eval', help='기록된 프레임으로 오프라인 평가')
    ev.add_argument('--case', required=True)
    ev.add_argument('--tc', required=True)
    ev.add_argument('--group', required=True)
    ev.add_argument('--labels', help='정답 파일. 기본은 테스트케이스의 task.frames')

    sub.add_parser('status', help='결과 폴더의 실행 현황')
    return research


# ---------------------------------------------------------------- 출력

def _table(headers: list[str], rows: list[list[Any]]) -> None:
    cells = [[str(c) for c in r] for r in rows]
    widths = [max(len(h), *(len(r[i]) for r in cells)) if cells else len(h) for i, h in enumerate(headers)]
    for r in [headers, *cells]:
        print('  '.join(c.ljust(w) for c, w in zip(r, widths)).rstrip())


def _fail(message: str) -> int:
    print(message)
    return 2


def _load(case_name: str, research_dir: Any) -> tuple[Optional[dict], Optional[dict], Optional[str]]:
    """(케이스, 군, 오류 문구). 검증을 통과해야 케이스를 준다."""
    try:
        groups = rc.load_groups(Path(research_dir) / 'groups.json' if research_dir else None)
        case = rc.load_case(case_name, research_dir)
    except (OSError, ValueError) as e:
        return None, None, f'정의를 읽을 수 없음: {e}'
    problems = rc.validate_groups(groups) + rc.validate_case(case, groups)
    if problems:
        return None, None, '정의 검증 실패:\n' + '\n'.join(f'  - {p}' for p in problems)
    return case, groups, None


# ---------------------------------------------------------------- 하위 명령

def _list(research_dir: Any) -> int:
    try:
        rows = plan.matrix(research_dir)
    except (OSError, ValueError) as e:
        return _fail(f'목록을 만들 수 없음: {e}')
    _table(['케이스', '테스트케이스', '군', '역할', '방식', '대상', '실행', '막힌 이유'],
           [[r['case'], r['tc'], r['group'], r['role'], r['mode'], r['subject'] or '-',
             '가능' if r['runnable'] else '불가', r['blocked_by'] or ''] for r in rows])
    ok = sum(1 for r in rows if r['runnable'])
    print(f'\n전체 {len(rows)}행, 실행 가능 {ok}행')
    return 0


def _show(args: Any, research_dir: Any) -> int:
    case, groups, err = _load(args.case, research_dir)
    if err:
        return _fail(err)
    s = case['subject']
    print(f"[{case['case']}] {case['title']}")
    print(f"질문: {case['question']}")
    print(f"대상: {s.get('title') or '-'} (game={s['game']}, {s['status']})")
    if s.get('note'):
        print(f"  메모: {s['note']}")
    print('군: ' + ', '.join(f'{g}({groups[g]["title"]})' for g in case['groups']))
    for tc in case['testcases']:
        print(f"\n{tc['id']} {tc['title']}  [{tc['level']} / {tc['mode']} / {tc['status']}]")
        print('  절차:')
        for i, step in enumerate(tc['procedure'], 1):
            print(f'    {i}. {step}')
        print('  지표: ' + ', '.join(tc['measures']))
    return 0


def _run(args: Any, research_dir: Any, out_root: Any, run_session: Optional[Callable]) -> int:
    case, groups, err = _load(args.case, research_dir)
    if err:
        return _fail(err)
    tc = rc.find_testcase(case, args.tc)
    if tc is None:
        return _fail(f'테스트케이스를 찾을 수 없음: {args.tc}')
    if args.group not in case['groups']:
        return _fail(f"군 {args.group!r}은 이 케이스의 군이 아님: {', '.join(case['groups'])}")
    reason = plan.blocked_by(case, tc, research_dir)
    if reason:
        return _fail(f'실행할 수 없음: {reason}')
    if tc['mode'] != 'live':
        return _fail(f"{tc['id']}는 live가 아니라 {tc['mode']}입니다. `research eval`로 돌리세요")
    try:
        opt = plan.session_options(case, tc, args.group, groups, seconds=args.seconds, exe=args.exe,
                                   exe_args=args.exe_args, dry_input=args.dry_input,
                                   backend=args.backend, out_root=out_root,
                                   input=getattr(args, 'input', None))
    except ValueError as e:
        return _fail(f'옵션을 만들 수 없음: {e}')
    if run_session is None:
        from agent.runtime.session import run_session
    summary = run_session(opt)
    brief = {k: summary.get(k) for k in ('session', 'label', 'out', 'end_reason', 'notes', 'events', 'incidents')}
    print(json.dumps(brief, ensure_ascii=False, indent=2))
    return 0 if summary.get('end_reason') in OK_END_REASONS else 1


def _eval(args: Any, research_dir: Any, out_root: Any, client_factory: Optional[Callable]) -> int:
    from agent.research import offline
    from agent.world.gamecard import CardError, GameCard

    case, groups, err = _load(args.case, research_dir)
    if err:
        return _fail(err)
    tc = rc.find_testcase(case, args.tc)
    if tc is None:
        return _fail(f'테스트케이스를 찾을 수 없음: {args.tc}')
    if args.group not in case['groups']:
        return _fail(f"군 {args.group!r}은 이 케이스의 군이 아님: {', '.join(case['groups'])}")
    if tc['mode'] != 'offline_frames':
        return _fail(f"{tc['id']}는 offline_frames가 아니라 {tc['mode']}입니다. `research run`으로 돌리세요")
    game = case['subject']['game']
    if case['subject']['status'] == 'pending' or not game:
        return _fail('실행할 수 없음: 대상 미정')
    card_path = plan.gamecard_path(game, research_dir)
    if not card_path.is_file():
        return _fail(f'실행할 수 없음: 게임 카드 없음: qa/games/{game}/gamecard.json')
    try:
        card = GameCard.load(card_path)
    except CardError as e:
        return _fail(f'게임 카드를 읽을 수 없음: {e}')

    labels = args.labels
    if not labels:
        frames = tc['task'].get('frames')
        if not isinstance(frames, str) or not frames:
            return _fail('정답 파일을 알 수 없음: --labels를 주세요')
        labels = (Path(research_dir) if research_dir else rc.RESEARCH_DIR) / frames
    if not Path(labels).is_file():
        return _fail(f'정답 파일이 없음: {labels}')

    group = groups[args.group]
    client = None
    if group['driver'] == 'slm_only' or group['slm']:
        if client_factory is None:
            from agent.slm.client import LmStudioClient as client_factory
        client = client_factory()
    try:
        result = offline.evaluate(labels, args.group, groups, card, client)
    except ValueError as e:
        return _fail(f'평가할 수 없음: {e}')
    result = {'case': case['case'], 'tc': tc['id'], 'labels': str(labels), **result}
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    out_dir = (Path(out_root) if out_root else plan.ARTIFACTS_DIR) / case['case'] / tc['id'] / args.group
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"eval-{datetime.now().strftime(plan.TIMESTAMP_FORMAT)}.json"
    path.write_text(text, encoding='utf-8')
    print(f'저장: {path}')
    return 0


def _status(out_root: Any) -> int:
    rows = plan.summarize_runs(out_root)
    if not rows:
        print('실행 기록이 없습니다')
        return 0
    _table(['케이스', '테스트케이스', '군', '실행 수', '평가 수', '마지막 실행', '종료 이유'],
           [[r['case'], r['tc'], r['group'], r['runs'], r['evals'], r['last_run'] or '-',
             r['end_reason'] or '-'] for r in rows])
    return 0


def handle(args: Any, *, run_session: Optional[Callable] = None, client_factory: Optional[Callable] = None,
           research_dir: Any = None, out_root: Any = None) -> int:
    """research 하위 명령을 실행하고 종료 코드를 준다. 선택 인자는 시험이 가짜를 끼우는 자리다."""
    cmd = getattr(args, 'research_command', None)
    if cmd == 'list':
        return _list(research_dir)
    if cmd == 'show':
        return _show(args, research_dir)
    if cmd == 'run':
        return _run(args, research_dir, out_root, run_session)
    if cmd == 'eval':
        return _eval(args, research_dir, out_root, client_factory)
    if cmd == 'status':
        return _status(out_root)
    return _fail(f'알 수 없는 research 명령: {cmd!r}')
