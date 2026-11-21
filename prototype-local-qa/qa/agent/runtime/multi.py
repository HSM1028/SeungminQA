"""다중 실행 조정자. 같은 게임을 여러 개 띄우고, 인스턴스마다 에이전트 하나를 가상 입력으로 붙인다.

인스턴스마다 `python -m agent run --input virtual`을 따로 띄운다. 에이전트끼리 프로세스가 달라
한쪽의 지연이나 오류가 다른 쪽으로 번지지 않는다. 끝나면 요약을 모으고 서로 간섭이 없었는지 본다.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

QA_DIR = Path(__file__).resolve().parents[2]
PROTOTYPE_DIR = QA_DIR.parent
STAGGER_S = 1.5
"""인스턴스를 띄우는 간격. 창이 뜨는 시점을 겹치지 않게 한다."""


def _instance_command(game: str, seconds: float, exe: str, exe_args: str, out: Path,
                      slm: bool, probe: bool) -> list[str]:
    cmd = [sys.executable, '-m', 'agent', 'run', '--game', game, '--seconds', str(seconds),
           '--input', 'virtual', '--exe', exe, '--exe-args', exe_args, '--out', str(out)]
    if not slm:
        cmd.append('--no-slm')
    if not probe:
        cmd.append('--no-probe')
    return cmd


def _read_summary(out: Path) -> Optional[dict]:
    path = out / 'summary.json'
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding='utf-8'))


def _timeline_counts(out: Path) -> dict:
    """그 인스턴스의 에이전트가 보낸 입력 수."""
    counts = {'key_down': 0, 'key_up': 0, 'move': 0, 'ack': 0, 'rejected': 0}
    path = out / 'timeline.jsonl'
    if not path.exists():
        return counts
    for line in path.read_text(encoding='utf-8').splitlines():
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        kind, data = ev.get('kind'), ev.get('data') or {}
        if kind == 'input_sent':
            if data.get('key') is None:
                counts['move'] += 1
            elif data.get('down'):
                counts['key_down'] += 1
            else:
                counts['key_up'] += 1
        elif kind == 'input_ack':
            counts['ack'] += 1
        elif kind == 'input_rejected':
            counts['rejected'] += 1
    return counts


def run_multi(game: str, count: int, seconds: float, exe: str, exe_args: str = '', *,
              out: Optional[str] = None, slm: bool = True, probe: bool = True) -> dict:
    if not 1 <= count <= 8:
        raise ValueError('count는 1~8')
    from agent.world.gamecard import GameCard
    card = GameCard.load(QA_DIR / 'games' / game / 'gamecard.json')
    if 'virtual' not in card.input_modes():
        raise ValueError(f'{game}은(는) 가상 입력을 지원하지 않아 동시에 여러 개를 조작할 수 없습니다. '
                         'OS 입력은 한 번에 게임 하나만 조작합니다')
    stamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    root = Path(out) if out else PROTOTYPE_DIR / 'artifacts' / 'multi' / game / stamp
    root.mkdir(parents=True, exist_ok=True)

    procs = []
    started = time.monotonic()
    for i in range(count):
        inst = root / f'i{i}'
        inst.mkdir(parents=True, exist_ok=True)
        args = exe_args.replace('{i}', str(i)).replace('{out}', inst.as_posix())
        log = open(inst / 'agent.log', 'w', encoding='utf-8')
        cmd = _instance_command(game, seconds, exe, args, inst / 'session', slm, probe)
        procs.append((i, inst, subprocess.Popen(cmd, cwd=str(QA_DIR), stdout=log, stderr=subprocess.STDOUT), log))
        time.sleep(STAGGER_S)

    instances = []
    for i, inst, proc, log in procs:
        try:
            code = proc.wait(timeout=seconds + 120)
        except subprocess.TimeoutExpired:
            proc.kill()
            code = -1
        log.close()
        summary = _read_summary(inst / 'session')
        agent = (summary or {}).get('agent') or {}
        instances.append({
            'i': i,
            'exit_code': code,
            'end_reason': (summary or {}).get('end_reason'),
            'ticks': agent.get('ticks'),
            'tree_errors': agent.get('tree_errors'),
            'control': ((summary or {}).get('metrics') or {}).get('control'),
            'capture': (summary or {}).get('capture'),
            'input_stats': (summary or {}).get('input_stats'),
            'sent': _timeline_counts(inst / 'session'),
            'notes': (summary or {}).get('notes'),
            'out': str(inst),
        })

    ok = all(x['exit_code'] == 0 and x['end_reason'] == 'done' for x in instances)
    report = {
        'game': game, 'count': count, 'seconds': seconds, 'out': str(root), 'ok': ok,
        'wall_seconds': round(time.monotonic() - started, 1),
        'instances': instances,
        'brief': {
            'out': str(root), 'ok': ok,
            'instances': [{'i': x['i'], 'end_reason': x['end_reason'], 'ticks': x['ticks'],
                           'sent': x['sent']} for x in instances],
        },
    }
    (root / 'multi.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str),
                                     encoding='utf-8')
    return report
