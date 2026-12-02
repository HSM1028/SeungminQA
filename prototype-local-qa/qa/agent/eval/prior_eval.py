"""맵 학습(M5) 채점 도구. 같은 맵에서 지도 없이 돈 첫 실행과, 그 실행이 남긴 표지 파일을 불러와 돈 두 번째 실행을 쌍으로 묶어
두 번째 실행의 과제 완주 시간이 첫 실행의 절반 이하인지 본다. 실행 하나의 채점은 landmark_eval.score_live를 그대로 쓴다.

정답 로그는 score_live 안에서만 읽는다. 에이전트(runtime)는 import하지 않는다.
- 첫 실행이 제한 시간 안에 완주하지 못하면 완주 시각을 제한 시간으로 친다(검열값).
- 두 번째 실행이 완주하지 못하면 그 쌍은 실패다(비 없음).
- 두 실행의 summary.json이 표지 파일을 저장·불러온 것으로 적혀 있고 맵 키가 같아야 유효한 쌍이다.
- 게이트: 유효한 쌍이 5개 이상이고 그 가운데 절반 이하가 3개 이상.

실행: qa 폴더에서
  python -m agent.eval.prior_eval pairs <첫 세션>:<첫 정답>=<두 번째 세션>:<두 번째 정답> ... --card <카드 json 또는 게임 이름> [--limit-s 600] [--out 결과.json]
시험: python -m unittest agent.tests.test_prior_eval
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

from agent.eval import landmark_eval, map_eval

RATIO_MAX = 0.5                              # 두 번째 실행의 완주 시각이 첫 실행의 이 비 이하여야 통과다
GATE_MIN_PAIRS = 5                           # 게이트: 유효한 쌍이 이만큼은 있어야 하고
GATE_NEED = 3                                # 그 가운데 통과가 이만큼 이상이어야 한다


def _prior(summary) -> dict:
    p = summary.get('prior') if isinstance(summary, dict) else None
    return p if isinstance(p, dict) else {}


def _run(res: dict) -> dict:
    task = res.get('task') or {}
    return {'name': res.get('name'), 'valid': bool(res.get('valid')), 'terminal_on_s': task.get('terminal_on_s'),
            'complete_s': task.get('complete_s'), 'completed': bool(task.get('completed'))}


def _after_terminal(run: dict):
    if run['complete_s'] is None or run['terminal_on_s'] is None:
        return None
    return run['complete_s'] - run['terminal_on_s']


def score_pair(first: dict, second: dict, first_summary: dict | None, second_summary: dict | None,
               limit_s: float = 600.0) -> dict:
    """첫 실행과 두 번째 실행의 score_live 결과 한 쌍을 채점한다.

    first, second는 score_live의 결과(name, valid, reasons, task만 쓴다). first_summary, second_summary는 각 세션의
    summary.json 내용(없으면 None. 그 가운데 prior의 key, in, out, loaded, saved만 쓴다).
    {'first', 'second'({'name', 'valid', 'terminal_on_s', 'complete_s', 'completed'}), 't1_s'(첫 실행의 완주 시각. 제한 시간 안에
    완주하지 못했으면 limit_s이고 't1_censored'가 참), 't2_s'(두 번째 실행의 완주 시각. 못 했으면 None),
    'ratio'(t2_s / t1_s. t2_s가 None이면 None), 'pass'(ratio가 0.5 이하), 'valid', 'reasons',
    'stages'({'terminal_on_s': [첫, 두 번째], 'after_terminal_s': [첫, 두 번째]})}.
    무효: 두 실행 가운데 score_live가 무효(까닭이 없어도 무효), 두 번째가 표지를 불러오지 않음, 첫 실행이 표지를 저장하지 않았거나 불러옴,
    두 번째가 불러온 파일이 첫 실행이 쓴 파일과 다름, 맵 키가 다름."""
    r1, r2 = _run(first), _run(second)
    reasons = []
    if not r1['valid']:
        reasons += [f'first: {r}' for r in first.get('reasons') or []] or ['first: 무효']
    if not r2['valid']:
        reasons += [f'second: {r}' for r in second.get('reasons') or []] or ['second: 무효']
    p1, p2 = _prior(first_summary), _prior(second_summary)
    if not p2.get('loaded'):
        reasons.append('second: 표지를 불러오지 않았다')
    if not p1.get('saved'):
        reasons.append('first: 표지를 저장하지 않았다')
    if p1.get('loaded'):
        reasons.append('first: 지도 없이 돈 실행이 아니다')
    loaded_file, saved_file = p2.get('in'), p1.get('out')
    if (isinstance(loaded_file, str) and isinstance(saved_file, str)
            and os.path.normcase(os.path.normpath(loaded_file)) != os.path.normcase(os.path.normpath(saved_file))):
        reasons.append('second: 첫 실행이 쓴 표지 파일을 불러오지 않았다')
    if p1 and p2 and p1.get('key') != p2.get('key'):
        reasons.append('맵 키가 다르다')
    censored = not r1['completed']
    t1 = limit_s if censored else r1['complete_s']
    t2 = r2['complete_s'] if r2['completed'] else None
    ratio = None if t2 is None else t2 / t1
    return {'first': r1, 'second': r2, 't1_s': t1, 't1_censored': censored, 't2_s': t2, 'ratio': ratio,
            'pass': ratio is not None and ratio <= RATIO_MAX, 'valid': not reasons, 'reasons': reasons,
            'stages': {'terminal_on_s': [r1['terminal_on_s'], r2['terminal_on_s']],
                       'after_terminal_s': [_after_terminal(r1), _after_terminal(r2)]}}


def _median(values):
    v = [x for x in values if x is not None]
    return float(statistics.median(v)) if v else None


def evaluate_pairs(pairs: list[dict], min_pairs: int = GATE_MIN_PAIRS, need: int = GATE_NEED) -> dict:
    """score_pair 결과 목록을 합친다. 합은 유효한 쌍만으로 낸다.

    {'pairs'(전체 수), 'valid_pairs', 'passed'(유효한 쌍 가운데 통과 수), 'passed_wilson'([하한, 상한] 95 %. 유효한 쌍이 없으면 None),
    'gate_pass'(유효한 쌍이 min_pairs 이상이고 passed가 need 이상), 'ratio_median'(유효한 쌍의 비 중앙값. 두 번째 실행이 완주하지
    못한 쌍은 무한대로 치고 중앙값이 무한대면 None), 't1_s', 't2_s'(유효한 쌍의 값 목록. t2_s는 None 포함),
    'cross'({'n', 'passed', 'fraction'}. 유효한 쌍의 t1 목록과 t2 목록을 모두 짝지은 것 가운데 t2가 t1의 절반 이하인 몫.
    쌍을 맺는 방식이 우연을 묶지 못하므로 참고로만 내고 판정에는 안 쓴다),
    'stages'({'terminal_on_median_s', 'after_terminal_median_s': 각각 [첫, 두 번째]}. None은 빼고 중앙값),
    'invalid'([{'name': '<첫 이름>=<두 번째 이름>', 'reasons'}]), 'results'(pairs 그대로)}."""
    ok = [p for p in pairs if p['valid']]
    passed = sum(1 for p in ok if p['pass'])
    t1s = [p['t1_s'] for p in ok]
    t2s = [p['t2_s'] for p in ok]
    med = statistics.median([float('inf') if p['ratio'] is None else p['ratio'] for p in ok]) if ok else None
    hits = sum(1 for a in t1s for b in t2s if b is not None and b / a <= RATIO_MAX)
    n = len(t1s) * len(t2s)
    return {'pairs': len(pairs), 'valid_pairs': len(ok), 'passed': passed,
            'passed_wilson': list(map_eval.wilson(passed, len(ok))) if ok else None,
            'gate_pass': len(ok) >= min_pairs and passed >= need,
            'ratio_median': None if med is None or med == float('inf') else float(med),
            't1_s': t1s, 't2_s': t2s, 'cross': {'n': n, 'passed': hits, 'fraction': hits / n if n else None},
            'stages': {'terminal_on_median_s': [_median([p['stages']['terminal_on_s'][i] for p in ok]) for i in (0, 1)],
                       'after_terminal_median_s': [_median([p['stages']['after_terminal_s'][i] for p in ok])
                                                   for i in (0, 1)]},
            'invalid': [{'name': f"{p['first']['name']}={p['second']['name']}", 'reasons': p['reasons']}
                        for p in pairs if not p['valid']],
            'results': pairs}


# ------------------------------------------------------------------ CLI

def _pair_arg(arg):
    """'<세션 폴더>:<정답 jsonl>=<세션 폴더>:<정답 jsonl>'을 나눈다. 모양이 틀리면 argparse 오류."""
    for i, ch in enumerate(arg):
        if ch == '=':
            a, b = map_eval._split_run(arg[:i]), map_eval._split_run(arg[i + 1:])
            if a is not None and b is not None:
                return arg, a, b
    raise argparse.ArgumentTypeError(f'<세션 폴더>:<정답 jsonl>=<세션 폴더>:<정답 jsonl> 형식이어야 합니다: {arg}')


def _read_summary(session_dir):
    try:
        got = json.loads((Path(session_dir) / 'summary.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    return got if isinstance(got, dict) else None


def _score_run(session_dir, truth_path, card, limit_s):
    try:
        return landmark_eval.score_live(session_dir, truth_path, card, limit_s)
    except ValueError as ex:
        return {'name': Path(session_dir).name, 'valid': False, 'reasons': [str(ex)], 'task': {}}


def _line(res) -> str:
    return (f"유효 {res['valid_pairs']}/{res['pairs']}쌍, 절반 이하 {res['passed']}쌍, "
            f"게이트 {'통과' if res['gate_pass'] else '미달'}, 비 중앙값 {landmark_eval._fmt(res['ratio_median'], '.2f')}")


def _pairs_cmd(args):
    card = landmark_eval.load_card(args.card)
    began = time.perf_counter()
    scored = []
    for _, (s1, t1), (s2, t2) in args.pairs:
        scored.append(score_pair(_score_run(s1, t1, card, args.limit_s), _score_run(s2, t2, card, args.limit_s),
                                 _read_summary(s1), _read_summary(s2), args.limit_s))
    res = evaluate_pairs(scored)
    result = {'tool': 'agent.eval.prior_eval pairs', 'date': time.strftime('%Y-%m-%d %H:%M:%S'),
              'args': {'pairs': [raw for raw, _, _ in args.pairs], 'card': args.card, 'limit_s': args.limit_s},
              'limit_s': args.limit_s, 'elapsed_s': time.perf_counter() - began, **res}
    landmark_eval._write_or_print(result, args.out, [_line(res)])
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog='prior_eval', description='표지 파일을 불러온 두 번째 실행이 첫 실행보다 빨리 끝나는지 채점한다')
    sub = ap.add_subparsers(dest='cmd', required=True)
    pr = sub.add_parser('pairs', help='첫 실행과 두 번째 실행의 쌍 채점')
    pr.add_argument('pairs', nargs='+', type=_pair_arg, help='<첫 세션 폴더>:<첫 정답 jsonl>=<두 번째 세션 폴더>:<두 번째 정답 jsonl>')
    pr.add_argument('--card', required=True, help='카드 json 경로 또는 게임 이름')
    pr.add_argument('--limit-s', type=float, default=600.0, help='완주로 치는 제한 시간(초, 기본 600)')
    pr.add_argument('--out', help='결과 JSON 경로(있으면 표준 출력에는 요약만 낸다)')
    args = ap.parse_args(argv)
    try:
        return _pairs_cmd(args)
    except ValueError as ex:
        print(f'오류: {ex}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
