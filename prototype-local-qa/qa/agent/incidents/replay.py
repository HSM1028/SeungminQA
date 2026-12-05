"""기록된 타임라인을 탐지기에 다시 먹여 후보를 다시 만든다(오프라인 재생).

세션 폴더는 읽기만 한다. 아무것도 쓰지 않는다.
쓰임: (1) 탐지기가 기록된 실행과 같은 후보를 내는지 확인, (2) 문턱값을 바꾼 탐지기를 같은 기록에 돌려 비교
(탐지기 목록을 파이썬에서 직접 넘긴다. 명령줄에는 문턱값 옵션이 없다).

재생은 파일 순서로 사건을 먹인다. 기록된 incident_candidate 사건은 파이프라인이 되먹임 방지로 무시하므로
재생의 후보는 오직 탐지기가 새로 낸 것이다. 후보 id는 순번이라 달라질 수 있어 비교에서 뺀다.
성능 탐지기는 실행 때 --perf를 줬을 때만 붙는다: summary.json의 config.perf가 사실이고,
없으면 타임라인에 perf_frame·perf_sys가 있는지로 정한다.

    python -m agent.incidents.replay <session_dir> [--json]    # 같으면 종료 코드 0, 다르면 2

알려진 한계(재생이 기록과 달라도 탐지기 잘못이 아닐 수 있다):
  (a) 실행 중 파이프라인은 session_start·clock_pair가 나간 뒤에 버스를 구독한다(runtime/session.py, 고치는 곳은 L1).
      그래서 session_start에 맞춘 warmup을 쓰는 탐지기(FrameHitch, Stutter)는 재생에서 창 위상이 어긋날 수 있다
      (exp009/s0: stutter 창이 2.0초 일찍 시작).
  (b) 실행 중 구독이 큐가 넘쳐서(maxsize 200k) 버린 사건은 파일에만 있다. 재생이 더 많이 볼 수 있다.
  (c) 재생은 지금의 탐지기 코드를 쓴다. 탐지기를 바꾸기 전에 기록한 실행(예: R3 이전의 freeze)은 정당하게 달라지고
      종료 코드 2가 나온다. 이것이 문턱·규칙을 조정할 때 쓰는 의도된 쓰임이다.
  (d) 재생은 게임 카드를 읽지 않아 자리 끼임(rules.position_stuck)은 기본 문턱을 쓴다. 카드 문턱을 바꾼 게임은 달라진다.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Iterable, Optional

from agent.incidents.detectors import default_detectors
from agent.incidents.perf_detectors import default_perf_detectors
from agent.incidents.pipeline import IncidentPipeline
from agent.timeline.store import read_events

_PERF_KINDS = frozenset({'perf_frame', 'perf_sys'})


def _resolve_perf(events: list, perf: Optional[bool]) -> bool:
    """perf가 None이면 성능 사건이 하나라도 있는지로 정한다."""
    if perf is not None:
        return bool(perf)
    return any(e.get('kind') in _PERF_KINDS for e in events)


def replay(events: Iterable[dict], detectors: Optional[list] = None, perf: Optional[bool] = None) -> dict:
    """사건을 파일 순서대로 새 IncidentPipeline에 먹인다.

    detectors를 주면 그것을 쓴다(새로 만든 것이어야 한다. 탐지기는 상태를 가진다). 주지 않으면
    default_detectors()에 perf가 참일 때 default_perf_detectors()를 더한다.
    돌려주는 값: {'candidates': [incident_candidate의 data...], 'stats': pipeline.stats()}.
    지금의 탐지기 코드로 다시 만든다: 탐지기를 바꾸기 전의 기록과는 정당하게 다를 수 있다(모듈 설명의 한계 참고).
    """
    events = list(events)
    if detectors is None:
        detectors = default_detectors()
        if _resolve_perf(events, perf):
            detectors = detectors + default_perf_detectors()
    candidates: list[dict] = []
    pipeline = IncidentPipeline(lambda src, kind, data: candidates.append(data), detectors=detectors)
    for event in events:
        pipeline.feed(event)
    return {'candidates': candidates, 'stats': pipeline.stats()}


def recorded_candidates(events: Iterable[dict]) -> list[dict]:
    """타임라인에 기록된 incident_candidate 사건의 data."""
    return [e.get('data') or {} for e in events if e.get('kind') == 'incident_candidate']


def _key(cand: dict) -> tuple:
    return (cand.get('kind'), cand.get('t0_ns'), cand.get('t1_ns'), cand.get('severity'))


def compare(recorded: list, replayed: list) -> dict:
    """(kind, t0_ns, t1_ns, severity)로 맞춘다. id는 보지 않는다. 같은 키가 여럿이면 개수까지 맞춘다."""
    pool: dict[tuple, list] = {}
    for cand in replayed:
        pool.setdefault(_key(cand), []).append(cand)
    matched = 0
    missing = []
    for cand in recorded:
        bucket = pool.get(_key(cand))
        if bucket:
            bucket.pop(0)
            matched += 1
        else:
            missing.append(cand)
    extra = [c for bucket in pool.values() for c in bucket]
    by_kind: dict[str, dict] = {}
    for cand in recorded:
        by_kind.setdefault(cand.get('kind'), {'recorded': 0, 'replayed': 0})['recorded'] += 1
    for cand in replayed:
        by_kind.setdefault(cand.get('kind'), {'recorded': 0, 'replayed': 0})['replayed'] += 1
    return {'same': not missing and not extra, 'matched': matched,
            'missing': missing, 'extra': extra, 'by_kind': by_kind}


def _read_summary(session_dir: str) -> dict:
    try:
        with open(os.path.join(session_dir, 'summary.json'), 'rb') as f:
            summary = json.loads(f.read().decode('utf-8'))
    except (OSError, ValueError):
        return {}
    return summary if isinstance(summary, dict) else {}


def replay_session(session_dir: str, detectors: Optional[list] = None) -> dict:
    """세션 폴더의 timeline.jsonl을 재생해 기록과 비교한다.

    성능 탐지기를 붙일지는 summary.json의 config.perf가 정한다(없거나 불리언이 아니면 타임라인으로 판단).
    돌려주는 값: {'recorded', 'replayed', 'compare', 'stats', 'perf'}. perf는 실제로 쓴 판단이다.
    """
    session_dir = str(session_dir)
    events = read_events(os.path.join(session_dir, 'timeline.jsonl'))
    config = _read_summary(session_dir).get('config')
    configured = config.get('perf') if isinstance(config, dict) else None
    perf = _resolve_perf(events, configured if isinstance(configured, bool) else None)
    result = replay(events, detectors=detectors, perf=perf)
    recorded = recorded_candidates(events)
    return {'recorded': recorded, 'replayed': result['candidates'],
            'compare': compare(recorded, result['candidates']), 'stats': result['stats'], 'perf': perf}


def _brief(cand: dict) -> str:
    return (f"{cand.get('kind')} {cand.get('severity')} "
            f"t0_ns={cand.get('t0_ns')} t1_ns={cand.get('t1_ns')} id={cand.get('id')}")


def _format(session_dir: str, result: dict) -> str:
    cmp = result['compare']
    lines = [f'재생: {session_dir}',
             f"성능 탐지기: {'켬' if result['perf'] else '끔'}",
             f"기록 후보 {len(result['recorded'])}건, 재생 후보 {len(result['replayed'])}건, 일치 {cmp['matched']}건"]
    for kind in sorted(cmp['by_kind'], key=str):
        n = cmp['by_kind'][kind]
        lines.append(f"  {kind}: 기록 {n['recorded']} / 재생 {n['replayed']}")
    lines.append(f"같음: {'예' if cmp['same'] else '아니오'}")
    # R0 "탐지기 가동 표"(report/render.py의 _detector_state)와 같은 상태 글자를 쓴다
    lines.append('탐지기별(받은 사건 / 판정 / 후보 / 억제 / 오류):')
    for name, st in result['stats']['detectors'].items():
        state = ('입력 없음' if not st['events'] else
                 '판정 없음' if st['judged'] is not None and not st['judged'] else '가동')
        lines.append(f"  {name}: {st['events']} / {st['judged']} / {st['candidates']} / "
                     f"{st['suppressed']} / {st['errors']} {state}")
    for cand in cmp['missing']:
        lines.append(f'  빠짐(기록에만 있음): {_brief(cand)}')
    for cand in cmp['extra']:
        lines.append(f'  더함(재생에만 있음): {_brief(cand)}')
    return '\n'.join(lines)


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(prog='python -m agent.incidents.replay',
                                     description='기록된 타임라인을 지금의 탐지기에 다시 먹여 후보를 비교한다(읽기 전용). '
                                                 '기록 때와 탐지기 코드·구독 시점이 다르면 달라질 수 있다(종료 코드 2).')
    parser.add_argument('session_dir')
    parser.add_argument('--json', action='store_true', help='요약 대신 전체 결과를 JSON으로 낸다')
    args = parser.parse_args(argv)
    if not os.path.isfile(os.path.join(args.session_dir, 'timeline.jsonl')):
        print(f'timeline.jsonl이 없다: {args.session_dir}', file=sys.stderr)
        return 1
    result = replay_session(args.session_dir)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(_format(args.session_dir, result))
    return 0 if result['compare']['same'] else 2


if __name__ == '__main__':
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    raise SystemExit(main())
