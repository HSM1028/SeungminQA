"""Multi-window probe for one-PC LAN QA: launch N game windows, tile them, and drive them one at a time.
Input goes through windows_actor (focus first, bounded, released); screenshots of tiled windows need no focus."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import windows_actor as actor
from player import HIDDEN, sha
from runner import load, expand, find_text, ocr

ROOT = Path(__file__).resolve().parent
TILE = (1280, 720)

def bindings(run): return {p.parent.name: p for p in sorted(Path(run).glob('*/binding.json'))}

def record(run, entry):
    entry = {'utc': actor.utc(), **entry}
    with (Path(run) / 'probe.jsonl').open('a', encoding='utf-8') as f: f.write(json.dumps(entry, ensure_ascii=False) + '\n')
    print(json.dumps(entry, ensure_ascii=False), flush=True)

def actor_call(args):
    started = time.perf_counter()
    done = subprocess.run([sys.executable, '-X', 'utf8', str(ROOT / 'windows_actor.py'), *args], capture_output=True, text=True, encoding='utf-8', timeout=30, creationflags=HIDDEN)
    try: receipt = json.loads(done.stdout.strip().splitlines()[-1])
    except (IndexError, ValueError): receipt = {'error': (done.stderr or done.stdout)[-300:]}
    return receipt, time.perf_counter() - started

def frame_path(run, role, tag):
    folder = Path(run) / role / 'frames'; folder.mkdir(parents=True, exist_ok=True)
    return folder / f'{len(list(folder.glob("*.png"))):04}-{tag}.png'

def launch(args):
    run = Path(args.run).resolve(); run.mkdir(parents=True, exist_ok=False)
    target = load(args.target); backend = actor.Windows(); exe = actor.exact_exe(target['executable'])
    if backend.windows(exe): raise SystemExit('게임 창이 이미 열려 있습니다. 닫고 다시 실행하세요.')
    for i, role in enumerate(args.roles):
        folder = run / role; (folder / 'saves').mkdir(parents=True)
        argv = [target['executable'], '-screen-fullscreen', '0', '-popupwindow', '-screen-width', str(TILE[0]), '-screen-height', str(TILE[1]), '-logFile', str(folder / 'Player.log')]
        env = dict(os.environ); env.update({k: expand(v, folder) for k, v in target.get('environment', {}).items()})
        child = subprocess.Popen(argv, cwd=target.get('workingDirectory') or str(Path(exe).parent), env=env)
        until = time.monotonic() + 120; found = []
        while time.monotonic() < until and len(found) != 1:
            if child.poll() is not None: raise SystemExit(f'{role}: 게임이 창을 띄우기 전에 종료됨')
            found = [w for w in backend.windows(exe) if w['pid'] == child.pid]; time.sleep(.3)
        if len(found) != 1: raise SystemExit(f'{role}: 게임 창을 찾지 못함')
        actor.write_new(folder / 'binding.json', found[0])
        x, y = (i % 2) * TILE[0], (i // 2) * TILE[1]
        time.sleep(1.5); backend.place(found[0], x, y)
        record(run, {'step': 'launch', 'role': role, 'pid': child.pid, 'hwnd': found[0]['hwnd'], 'tile': [x, y], 'argv': argv, 'exeSha256': sha(exe) if i == 0 else None})
    return 0

def shot(args):
    run = Path(args.run); out = {}
    for role, binding in bindings(run).items():
        if args.roles and role not in args.roles: continue
        frame = frame_path(run, role, args.tag)
        receipt, seconds = actor_call(['capture', '--background', '--binding', str(binding), '--output', str(frame)])
        words = [] if receipt.get('error') else ocr(frame)
        out[role] = {'frame': str(frame), 'error': receipt.get('error'), 'seconds': round(seconds, 2), 'text': ' '.join(w['text'] for w in words)}
        (frame.with_suffix('.ocr.json')).write_text(json.dumps(words, ensure_ascii=False), encoding='utf-8')
    record(run, {'step': 'shot', 'tag': args.tag, 'result': out}); return 0

def focus(args):
    run = Path(args.run); times = []; all_ok = True; b = bindings(run); backend = actor.Windows()
    for n in range(args.rounds):
        for role in args.roles or list(b):
            frame = frame_path(run, role, f'focus{n}')
            receipt, seconds = actor_call(['capture', '--focus', '--binding', str(b[role]), '--output', str(frame)])
            ok = not receipt.get('error') and backend.u.GetForegroundWindow() == json.loads(b[role].read_text(encoding='utf-8'))['hwnd']
            all_ok &= ok; times.append(round(seconds, 2))
            record(run, {'step': 'focus', 'round': n, 'role': role, 'ok': ok, 'seconds': round(seconds, 2), 'error': receipt.get('error')})
    record(run, {'step': 'focus-summary', 'ok': all_ok, 'switches': len(times), 'meanSeconds': round(sum(times) / max(1, len(times)), 2), 'maxSeconds': max(times, default=0)})
    return 0 if all_ok else 1

def click(args):
    run = Path(args.run); binding = bindings(run)[args.role]
    if args.text:
        frames = sorted((run / args.role / 'frames').glob('*.ocr.json'))
        if not frames: raise SystemExit('먼저 shot으로 화면을 캡처하세요')
        hit = find_text(json.loads(frames[-1].read_text(encoding='utf-8')), args.text)
        if hit is None: record(run, {'step': 'click', 'role': args.role, 'text': args.text, 'error': '글자를 찾지 못함'}); return 1
        point = (hit['x'], hit['y'])
    else: point = tuple(args.at)
    frame = frame_path(run, args.role, 'click')
    receipt, seconds = actor_call(['act', '--focus', '--binding', str(binding), '--output', str(frame), '--at', str(point[0]), str(point[1]), '--buttons', 'left', '--seconds', '0.08'])
    record(run, {'step': 'click', 'role': args.role, 'text': args.text, 'at': point, 'seconds': round(seconds, 2), 'error': receipt.get('error')})
    return 1 if receipt.get('error') else 0

def keys(args):
    run = Path(args.run); binding = bindings(run)[args.role]; frame = frame_path(run, args.role, 'keys')
    extra = (['--keys', *args.keys] if args.keys else []) + (['--dx', str(args.dx), '--dy', str(args.dy)] if args.dx or args.dy else [])
    receipt, seconds = actor_call(['act', '--focus', '--binding', str(binding), '--output', str(frame), *extra, '--seconds', str(args.seconds)])
    record(run, {'step': 'keys', 'role': args.role, 'keys': args.keys, 'dx': args.dx, 'dy': args.dy, 'hold': args.seconds, 'seconds': round(seconds, 2), 'error': receipt.get('error')})
    return 1 if receipt.get('error') else 0

def close(args):
    run = Path(args.run); backend = actor.Windows()
    for role, path in bindings(run).items():
        b = json.loads(path.read_text(encoding='utf-8'))
        try: backend.check(b, False); backend.u.PostMessageW(b['hwnd'], 0x0010, 0, 0); record(run, {'step': 'close', 'role': role, 'sent': 'WM_CLOSE'})
        except actor.SafetyError as ex: record(run, {'step': 'close', 'role': role, 'skipped': str(ex)})
    return 0

def main():
    parser = argparse.ArgumentParser(); sub = parser.add_subparsers(dest='mode', required=True)
    p = sub.add_parser('launch'); p.add_argument('--run', required=True); p.add_argument('--target', default=str(ROOT.parent / 'targets' / 'cgw.json')); p.add_argument('--roles', nargs='+', default=['host', 'client'])
    p = sub.add_parser('shot'); p.add_argument('--run', required=True); p.add_argument('--tag', default='shot'); p.add_argument('--roles', nargs='*')
    p = sub.add_parser('focus'); p.add_argument('--run', required=True); p.add_argument('--rounds', type=int, default=3); p.add_argument('--roles', nargs='*')
    p = sub.add_parser('click'); p.add_argument('--run', required=True); p.add_argument('--role', required=True); g = p.add_mutually_exclusive_group(required=True); g.add_argument('--text', nargs='+'); g.add_argument('--at', nargs=2, type=int)
    p = sub.add_parser('keys'); p.add_argument('--run', required=True); p.add_argument('--role', required=True); p.add_argument('--keys', nargs='*', default=[]); p.add_argument('--seconds', type=float, default=.1)
    p.add_argument('--dx', type=int, default=0); p.add_argument('--dy', type=int, default=0)
    p = sub.add_parser('close'); p.add_argument('--run', required=True)
    args = parser.parse_args()
    return {'launch': launch, 'shot': shot, 'focus': focus, 'click': click, 'keys': keys, 'close': close}[args.mode](args)

if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8'); raise SystemExit(main())
