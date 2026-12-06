"""명령줄. prototype-local-qa/qa 에서 `python -m agent <명령>` 으로 실행한다.

run        게임 창에 붙어 에이전트를 돌린다.
research   이해 연구의 케이스·테스트케이스·군을 보고 실행한다(list, show, run, eval, status).
doctor     환경을 점검한다.
summarize  세션 폴더의 타임라인으로 지표를 다시 계산한다.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog='agent', description='SeungminQA 에이전트')
    sub = parser.add_subparsers(dest='command', required=True)

    run = sub.add_parser('run', help='게임 창에 붙어 에이전트를 돌린다')
    run.add_argument('--game', required=True, help='qa/games/<game>/gamecard.json 의 게임 이름')
    run.add_argument('--seconds', type=float, default=60.0)
    run.add_argument('--exe', help='게임 실행 파일. 주면 실행하고 세션이 끝날 때 종료시킨다. '
                                   '안 주면 이미 떠 있는 창에 붙는다')
    run.add_argument('--exe-args', default='', help='게임 실행 인자(한 문자열)')
    run.add_argument('--launch', action='store_true',
                     help='게임 카드의 build.launch(Steam URI 등)로 게임을 띄운 뒤 창에 붙는다. '
                          '세션이 끝나도 게임을 끄지 않는다(--exe와 함께 쓰지 않는다)')
    run.add_argument('--title', help='창 제목. 기본은 게임 카드의 window_title')
    run.add_argument('--backend', default='wgc', choices=['wgc', 'dxcam', 'gdi'])
    run.add_argument('--dry-input', action='store_true', help='입력을 보내지 않는다(캡처·지각·BT만 확인)')
    run.add_argument('--input', choices=['os', 'virtual'],
                     help='입력 모드. os: SendInput(창이 전경이어야 함). virtual: 게임 안 수신기로 보냄'
                          '(전경 불필요). 생략하면 게임 카드의 기본값')
    run.add_argument('--input-port', type=int, help='가상 입력 포트. --exe를 주면 자동으로 고른다')
    run.add_argument('--input-token', help='가상 입력 토큰')
    run.add_argument('--driver', choices=['bt', 'slm_only', 'route_slm'], default='bt',
                     help='구동기. bt: 본 시스템, slm_only: 비교군(SLM이 화면을 보고 행동 하나씩 고른다), '
                          'route_slm: 미니맵 경로를 따라 걷고 SLM은 경로 밖 판단만 한다')
    run.add_argument('--objective', default='', help='slm_only·route_slm 구동기에 줄 목표 문장')
    run.add_argument('--slm-control', action='append', default=[], metavar='NAME=KEY',
                     help='slm_only·route_slm 구동기에만 주는 추가 조작(예: map=m). 여러 번 줄 수 있다')
    run.add_argument('--no-slm', action='store_true')
    run.add_argument('--no-probe', action='store_true')
    run.add_argument('--no-perf', action='store_true', help='성능 수집과 성능 탐지를 끈다')
    run.add_argument('--no-task', action='store_true', help='과제 서브트리 없이 기본 탐색만 한다')
    run.add_argument('--out', help='세션 폴더. 기본은 artifacts/sessions/<game>/<시각>')
    run.add_argument('--seed', type=int, default=0)
    run.add_argument('--map-in', help='지난 실행의 표지 파일. 주면 시작할 때 읽어 표지 기억을 미리 채운다(--map-key 필요)')
    run.add_argument('--map-out', help='이번 실행이 본 표지를 끝날 때 쓸 파일(--map-key 필요)')
    run.add_argument('--map-key', help='같은 맵임을 가리는 운영자 키(예: arena-seed3)')
    run.add_argument('--nav-in', help='지난 실행의 길 찾기 선택 기억 파일(QA_NAV=1일 때만, --map-key 필요)')
    run.add_argument('--nav-out', help='이번 실행의 선택 기억을 끝날 때 쓸 파일(깨끗한 정상 종료일 때만, --map-key 필요)')
    run.add_argument('--load-save', metavar='NAME',
                     help='에이전트를 돌리기 전에 메뉴에서 이 수동 세이브(카드 save_load.name_pattern에 맞는 이름)를 불러온다'
                          '(--load-save-time 필요. 시작 화면은 일시정지 메뉴나 메인 메뉴여야 한다)')
    run.add_argument('--load-save-time', metavar='T',
                     help="그 세이브의 시각. 'YYYY-MM-DD HH:MM'(24시간) 또는 화면 표기 'M/D/YY, h:mm AM|PM'(--load-save 필요)")
    run.add_argument('--load-save-verify-only', action='store_true',
                     help='세이브 행을 클릭하지 않고 찾아 확인만 한다(끝에서 Esc 한 번. --load-save, --load-save-time 필요)')

    sub.add_parser('doctor', help='환경 점검')

    multi = sub.add_parser('multi', help='같은 게임을 여러 개 띄워 가상 입력으로 동시에 돌린다')
    multi.add_argument('--game', required=True)
    multi.add_argument('--count', type=int, default=2)
    multi.add_argument('--seconds', type=float, default=30.0)
    multi.add_argument('--exe', required=True)
    multi.add_argument('--exe-args', default='',
                       help='실행 인자. {i}는 인스턴스 번호, {out}은 그 인스턴스의 결과 폴더로 바뀐다')
    multi.add_argument('--out', help='결과 폴더. 기본은 artifacts/multi/<game>/<시각>')
    multi.add_argument('--no-slm', action='store_true')
    multi.add_argument('--no-probe', action='store_true')

    from agent.research import cli as research_cli
    research_cli.add_parser(sub)

    summ = sub.add_parser('summarize', help='세션 폴더의 지표를 다시 계산한다')
    summ.add_argument('session_dir')
    summ.add_argument('--progress', choices=('v1', 'v2'), default='v1',
                      help='M1·M2의 진행 정의. v1은 기록된 progress 사건, v2는 새 장면(metrics/continuity.py)')

    args = parser.parse_args(argv)
    if args.command == 'research':
        return research_cli.handle(args)
    if args.command == 'multi':
        from agent.runtime.multi import run_multi
        try:
            report = run_multi(args.game, args.count, args.seconds, args.exe, args.exe_args,
                               out=args.out, slm=not args.no_slm, probe=not args.no_probe)
        except ValueError as exc:                 # 가상 입력을 지원하지 않는 게임 등
            print(str(exc))
            return 2
        print(json.dumps(report['brief'], ensure_ascii=False, indent=2))
        return 0 if report['ok'] else 1
    if args.command == 'doctor':
        from agent.runtime.session import doctor
        print(json.dumps(doctor(), ensure_ascii=False, indent=2))
        return 0
    if args.command == 'summarize':
        from agent.metrics import continuity
        from agent.timeline.store import read_events
        events = read_events(str(Path(args.session_dir) / 'timeline.jsonl'))
        try:
            result = continuity.summarize(events, progress=args.progress)
        except continuity.NoSceneHashes as exc:
            print(str(exc), file=sys.stderr)
            return 2
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        return 0
    if (args.map_in or args.map_out) and not args.map_key:
        parser.error('--map-in, --map-out에는 --map-key가 필요합니다')
    if (args.nav_in or args.nav_out) and not args.map_key:
        parser.error('--nav-in, --nav-out에는 --map-key가 필요합니다')
    if args.nav_in and args.nav_out and Path(args.nav_in).resolve() == Path(args.nav_out).resolve():
        parser.error('--nav-in과 --nav-out은 다른 파일이어야 합니다(실행마다 기억 파일을 따로 둔다: 지난 기록을 덮어쓰지 않는다)')
    if args.exe and args.launch:
        parser.error('--exe와 --launch는 함께 쓸 수 없습니다')
    slm_controls = {}
    for item in args.slm_control:
        name, sep, key = item.partition('=')
        if not sep or not name or not key:
            parser.error(f'--slm-control은 NAME=KEY 형식이어야 합니다: {item}')
        slm_controls[name] = key
    if (args.objective or args.slm_control) and args.driver not in ('slm_only', 'route_slm'):
        parser.error('--objective, --slm-control은 --driver slm_only 또는 route_slm과 함께만 쓸 수 있습니다')
    if args.load_save is not None or args.load_save_time is not None or args.load_save_verify_only:
        from agent.runtime.load_save_reader import build_request
        from agent.runtime.session import QA_DIR
        from agent.world.gamecard import GameCard
        try:                                      # 세션 시작 전에 이름·시각·카드 절을 검사한다
            card = GameCard.load(QA_DIR / 'games' / args.game / 'gamecard.json')
            build_request(card.save_load(), args.load_save, args.load_save_time, args.load_save_verify_only)
        except (ValueError, OSError) as exc:
            parser.error(f'--load-save: {exc}')
    from agent.runtime.session import SessionOptions, run_session
    summary = run_session(SessionOptions(
        game=args.game, seconds=args.seconds, exe=args.exe, exe_args=args.exe_args, launch=args.launch,
        title=args.title,
        backend=args.backend, dry_input=args.dry_input, slm=not args.no_slm, probe=not args.no_probe,
        out=args.out, seed=args.seed, perf=not args.no_perf, task=not args.no_task,
        input=args.input, input_port=args.input_port,
        input_token=args.input_token,
        map_in=args.map_in, map_out=args.map_out, map_key=args.map_key, nav_in=args.nav_in, nav_out=args.nav_out,
        driver=args.driver, objective=args.objective, slm_controls=slm_controls,
        load_save=args.load_save, load_save_time=args.load_save_time,
        load_save_verify_only=args.load_save_verify_only))
    brief = {k: summary[k] for k in ('session', 'out', 'end_reason', 'notes', 'events', 'incidents')}
    print(json.dumps(brief, ensure_ascii=False, indent=2))
    # crash, hang, forbidden, load_save_failed, error는 1을 돌려준다
    return 0 if summary['end_reason'] in ('done', 'stopped', 'game_exit', 'interrupted', 'load_save_verified') else 1


if __name__ == '__main__':
    sys.exit(main())
