"""아레나 v0 통과 기준 확인. 빌드한 Arena.exe를 자동 주행으로 여러 번 돌려 정답 로그를 채점한다.

확인 항목 (`plans/2026-11-02_연구계획/11_아레나_v0_설계.md` §8):
1. 같은 시드 두 번 → 같은 map_hash. 버그 설정이 달라도 같은 맵.
2. 자동 주행으로 시드 10개 완주.
3. 버그 4종이 켰을 때만 정답 로그에 발동 기록. B07은 Player.log에 예외. B08은 우회 시드·막힘 시드 각 1개.

실행: qa 폴더에서 `python -m agent.eval.arena_gate --exe <Arena.exe> --out <폴더>`
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from agent.eval import oracle_arena


def run(exe, out, name, seed, bugs=(), visit=False, timeout=240):
    out = Path(out).resolve()  # 플레이어의 작업 폴더와 무관하게 절대 경로로 넘긴다
    truth, log = out / f'{name}.jsonl', out / f'{name}.log'
    argv = [str(exe), '-seed', str(seed), '-truth', str(truth), '-logFile', str(log), '-window', '640x360',
            '-autopilot', '-quit-after', str(timeout - 20)]
    if bugs: argv += ['-bugs', ','.join(bugs)]
    if visit: argv.append('-autopilot-bugs')
    started = time.monotonic()
    code = subprocess.run(argv, timeout=timeout).returncode
    header, poses, events = oracle_arena.load(truth)
    result = oracle_arena.score(header, poses, events)
    text = log.read_text(encoding='utf-8', errors='replace') if log.exists() else ''
    result.update(name=name, exit_code=code, wall_s=round(time.monotonic() - started, 1),
                  events=[e['name'] for e in events], exception_in_log='InvalidOperationException' in text)
    (out / f'{name}.score.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f"{name}: seed={seed} bugs={','.join(bugs) or '-'} completed={result['completed']} "
          f"spl={result['spl']:.2f} triggered={result['bugs_triggered']} last={result['events'][-2:]} wall={result['wall_s']}s",
          flush=True)
    return result


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--exe', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--seeds', type=int, default=10)
    a = p.parse_args(argv)
    exe, out = Path(a.exe), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    checks = []

    def check(label, ok, detail=''):
        checks.append({'check': label, 'pass': bool(ok), 'detail': detail})
        print(('PASS ' if ok else 'FAIL ') + label + (f' — {detail}' if detail else ''), flush=True)

    first = run(exe, out, 'det-a', 3)
    second = run(exe, out, 'det-b', 3)
    with_bugs = run(exe, out, 'det-bugs', 3, bugs=('B04', 'B08'))
    check('같은 시드 같은 맵', first['map_hash'] == second['map_hash'], first['map_hash'][:12])
    check('버그 설정과 무관한 맵', first['map_hash'] == with_bugs['map_hash'])

    plain = [run(exe, out, f'plain-{s}', s) for s in range(a.seeds)]
    done = sum(r['completed'] for r in plain)
    check(f'자동 주행 시드 {a.seeds}개 완주', done == a.seeds, f'{done}/{a.seeds}')
    check('버그를 끄면 발동 기록 없음', all(not r['bugs_triggered'] for r in plain))

    b04 = run(exe, out, 'bug-B04', 5, bugs=('B04',))
    check('B04 발동 + 완주', 'B04' in b04['bugs_triggered'] and b04['completed'])
    b07 = run(exe, out, 'bug-B07', 5, bugs=('B07',), visit=True)
    check('B07 발동 + Player.log 예외 + 완주', 'B07' in b07['bugs_triggered'] and b07['exception_in_log'] and b07['completed'])
    b01 = run(exe, out, 'bug-B01', 5, bugs=('B01',), visit=True)
    check('B01 발동', 'B01' in b01['bugs_triggered'])

    detour = blocked = None
    for s in range(30):
        r = run(exe, out, f'bug-B08-{s}', s, bugs=('B08',))
        if 'B08' not in r['bugs_triggered']: continue
        if r['completed'] and detour is None: detour = r
        if 'autopilot_blocked' in r['events'] and blocked is None: blocked = r
        if detour and blocked: break
    check('B08 우회 시드(발동 후 완주)', detour is not None, detour['name'] if detour else '')
    check('B08 막힘 시드(발동 후 진행 불가)', blocked is not None, blocked['name'] if blocked else '')

    passed = all(c['pass'] for c in checks)
    (out / 'gate.json').write_text(json.dumps({'pass': passed, 'checks': checks}, ensure_ascii=False, indent=2), encoding='utf-8')
    print('GATE ' + ('PASS' if passed else 'FAIL'), flush=True)
    return 0 if passed else 1


if __name__ == '__main__':
    sys.exit(main())
