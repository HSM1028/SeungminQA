"""`python -m agent.report <세션 폴더> [...]`: 세션 폴더마다 보고서를 만들고 만든 파일을 출력한다."""
from __future__ import annotations

import argparse
import os
from typing import Optional, Sequence

from agent.report.render import render_session


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog='agent.report', description='세션 폴더에서 로컬 보고서를 만든다')
    parser.add_argument('sessions', nargs='+', help='세션 폴더(summary.json, timeline.jsonl이 있는 곳)')
    args = parser.parse_args(argv)
    code = 0
    for folder in args.sessions:
        if not any(os.path.isfile(os.path.join(folder, n)) for n in ('summary.json', 'timeline.jsonl')):
            print(f'{folder}: summary.json과 timeline.jsonl이 모두 없다')
            code = 1
            continue
        result = render_session(folder)
        for path in (*result['session'], *result['perf'], *(p for pair in result['incidents'].values() for p in pair)):
            print(path)
        for err in result['errors']:
            print(f'{folder}: 오류 {err}')
    return code


if __name__ == '__main__':
    raise SystemExit(main())
