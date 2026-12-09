"""Standalone pre-session QuickSave (F5) / QuickLoad (F9) helper for Cyberpunk 2077.

Runs strictly outside active agent sessions (refuses to send input when heavy.lock exists),
so runtime input_proc.py reserved hotkeys (F9 stop) and gamecard.json forbidden load_list guards
remain completely untouched. Uses RealWinBackend without bypassing Windows foreground locks.

Examples:
    python -m agent.spikes.quickload_once save "Cyberpunk 2077" --allow-resume --note "ManualSave-28"
    python -m agent.spikes.quickload_once load "Cyberpunk 2077" --pause-after
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from agent.spikes import esc_once as E

SCAN_ESC = 0x01
SCAN_F5 = 0x3F
SCAN_F9 = 0x43

LOAD_ALLOWED_CLASSES = frozenset({'gameplay', 'death'})
LOAD_REFUSED_STATES = frozenset({'loading', 'main_menu', 'load_list', 'quit_confirm', 'intro_splash', 'press_continue'})
FRAME_DIFF_MIN = 18.0
POLL_S = 0.2
RETRY_LOAD_S = 3.5
RESUME_TIMEOUT_S = 3.0


def default_save_dir() -> Path:
    return Path(os.path.expanduser('~')) / 'Saved Games' / 'CD Projekt Red' / 'Cyberpunk 2077'


def default_artifacts_dir() -> Path:
    qa_dir = Path(__file__).resolve().parents[2]
    cand = qa_dir.parent / 'artifacts'
    if cand.is_dir():
        return cand
    # Support git worktrees rooted under <repo>/.gemini-worktrees/<name>/prototype-local-qa/qa
    for parent in qa_dir.parents:
        alt = parent / 'prototype-local-qa' / 'artifacts'
        if alt.is_dir():
            return alt
    return cand


def default_lock_path() -> Path:
    return default_artifacts_dir() / 'heavy.lock'


def default_pin_path() -> Path:
    return default_artifacts_dir() / 'pinned_quicksave.json'


def latest_quicksave(save_dir: Path) -> Optional[dict]:
    """Return {'name': str, 'mtime_ns': int} for the newest QuickSave-* folder, or None."""
    if not save_dir.is_dir():
        return None
    best_name: Optional[str] = None
    best_mtime = -1
    for entry in save_dir.iterdir():
        if not entry.is_dir() or not entry.name.startswith('QuickSave-'):
            continue
        try:
            st = entry.stat()
            mtime = int(st.st_mtime_ns)
            for child in entry.iterdir():
                cm = int(child.stat().st_mtime_ns)
                if cm > mtime:
                    mtime = cm
        except OSError:
            continue
        if mtime > best_mtime:
            best_mtime = mtime
            best_name = entry.name
    if best_name is None:
        return None
    return {'name': best_name, 'mtime_ns': best_mtime}


def _thumb(img: np.ndarray) -> np.ndarray:
    arr = np.ascontiguousarray(img[:, :, :3], dtype=np.uint8)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    return cv2.resize(gray, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)


def _frame_diff(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(a - b)))


def _tap(backend, hwnd: int, scan: int, hold_s: float, sleep: Callable[[float], None]) -> bool:
    if backend.foreground_hwnd() != hwnd:
        return False
    backend.key(scan, True, False)
    sleep(hold_s)
    backend.key(scan, False, False)
    return True


def _shot(grab, clock, sleep, retries: int = 20):
    for _ in range(retries):
        img = grab()
        if img is not None:
            return img, clock()
        sleep(0.05)
    return None, 0.0


def _resume_if_paused(grab, reader, backend, hwnd: int, sample: dict, clock, sleep, out) -> Optional[dict]:
    if sample.get('state') != 'pause_menu':
        return sample
    if not _tap(backend, hwnd, SCAN_ESC, 0.08, sleep):
        out('전경 아님 - pause 해제 중단')
        return None
    out('pause_menu 감지 - Esc로 복귀 대기')
    deadline = clock() + RESUME_TIMEOUT_S
    while clock() < deadline:
        sleep(POLL_S)
        img, t = _shot(grab, clock, sleep, retries=6)
        if img is None:
            continue
        cur = reader.read(img, t)
        if cur.get('state_class') == 'gameplay':
            return cur
    out('pause_menu 복귀 시간 초과')
    return None


def _calm_gameplay_ok(grab, reader, sample: dict, clock, sleep, out) -> tuple[bool, dict]:
    if E.plain_gameplay(sample):
        return True, sample
    if E.hostile_banner(sample) is None:
        out(f"비전투 gameplay 아님(state={sample.get('state')} banner={sample.get('banner')}) - 저장 중단")
        return False, sample
    samples = [sample]
    while (samples[-1]['t'] - samples[0]['t'] < E.WINDOW_S or len(samples) < E.MIN_SAMPLES
           or (E.hostile_banner(samples[-1]) == 'dim' and len(samples) <= 100)):
        sleep(E.SAMPLE_S)
        img, t = _shot(grab, clock, sleep, retries=6)
        if img is None:
            out('캡처 실패 - 저장 중단')
            return False, samples[-1]
        cur = reader.read(img, t)
        samples.append(cur)
        if len(samples) > 100 or E.hostile_banner(cur) is None or cur.get('state_class') != 'gameplay' or E.threat(cur):
            break
    ok, why = E.hostile_exception(samples)
    out(f'{why}: 표본 {len(samples)}개')
    return ok, samples[-1]


def run_save(
    grab,
    reader,
    backend,
    hwnd: int,
    *,
    allow_resume: bool = False,
    save_dir: Optional[Path] = None,
    pin_path: Optional[Path] = None,
    note: str = '',
    timeout_s: float = 8.0,
    pause_after: bool = False,
    clock=time.monotonic,
    sleep=time.sleep,
    out=print,
) -> dict:
    """Send F5 QuickSave only during calm, zero-threat gameplay and optionally pin the resulting slot."""
    img, t = _shot(grab, clock, sleep)
    if img is None:
        return {'ok': False, 'error': 'capture_failed'}
    sample = reader.read(img, t)
    if sample.get('state') == 'pause_menu':
        if not allow_resume:
            return {'ok': False, 'error': 'pause_menu_without_allow_resume'}
        resumed = _resume_if_paused(grab, reader, backend, hwnd, sample, clock, sleep, out)
        if resumed is None:
            return {'ok': False, 'error': 'resume_timeout'}
        sample = resumed
    ok_calm, last = _calm_gameplay_ok(grab, reader, sample, clock, sleep, out)
    if not ok_calm:
        return {'ok': False, 'error': 'not_calm_gameplay', 'state': last.get('state'), 'banner': last.get('banner')}
    if backend.foreground_hwnd() != hwnd or clock() - last['t'] > E.AGE_MAX_S:
        return {'ok': False, 'error': 'not_foreground_or_stale'}
    before = latest_quicksave(save_dir) if save_dir is not None else None
    if not _tap(backend, hwnd, SCAN_F5, 0.10, sleep):
        return {'ok': False, 'error': 'lost_foreground'}
    out(f'F5 QuickSave sent hwnd={hwnd}')
    after = before
    verified = False
    if save_dir is not None and save_dir.is_dir():
        deadline = clock() + timeout_s
        while clock() < deadline:
            cur = latest_quicksave(save_dir)
            if cur is not None and (before is None or cur['mtime_ns'] > before['mtime_ns'] or cur['name'] != before['name']):
                after = cur
                verified = True
                break
            sleep(POLL_S)
        if not verified:
            return {'ok': False, 'error': 'quicksave_not_observed_on_disk', 'before': before}
        if pin_path is not None and after is not None:
            payload = {
                'name': after['name'],
                'mtime_ns': after['mtime_ns'],
                'save_dir': str(save_dir),
                'note': note,
                'pinned_utc': datetime.now(timezone.utc).isoformat(),
            }
            pin_path.parent.mkdir(parents=True, exist_ok=True)
            pin_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')
            out(f"pinned {after['name']} -> {pin_path}")
    paused = E.run(grab, reader, backend, hwnd, clock=clock, sleep=sleep, out=out) if pause_after else None
    return {'ok': True, 'before': before, 'after': after, 'verified_disk': verified, 'paused': paused}


def check_pinned(save_dir: Path, pin_path: Path) -> tuple[bool, dict]:
    if not pin_path.is_file():
        return False, {'error': 'pin_file_missing', 'pin_path': str(pin_path)}
    try:
        pinned = json.loads(pin_path.read_text(encoding='utf-8'))
    except Exception as exc:
        return False, {'error': f'pin_file_invalid: {exc}'}
    cur = latest_quicksave(save_dir)
    if cur is None:
        return False, {'error': 'no_quicksave_found', 'pinned': pinned}
    ok = (cur['name'] == pinned.get('name') and int(cur['mtime_ns']) == int(pinned.get('mtime_ns', -1)))
    return ok, {'pinned': pinned, 'latest': cur}


def run_load(
    grab,
    reader,
    backend,
    hwnd: int,
    *,
    timeout_s: float = 35.0,
    settle_s: float = 1.5,
    pause_after: bool = False,
    save_dir: Optional[Path] = None,
    pin_path: Optional[Path] = None,
    require_pinned: bool = False,
    diff_fn: Callable[[np.ndarray, np.ndarray], float] = _frame_diff,
    thumb_fn: Callable[[np.ndarray], np.ndarray] = _thumb,
    clock=time.monotonic,
    sleep=time.sleep,
    out=print,
) -> dict:
    """Send F9 QuickLoad from foreground gameplay/pause_menu/death and wait for stable gameplay."""
    pin_info = None
    if require_pinned and save_dir is not None and pin_path is not None:
        ok_pin, pin_info = check_pinned(save_dir, pin_path)
        if not ok_pin:
            return {'ok': False, 'error': 'pinned_quicksave_mismatch', 'pin_info': pin_info}
    img, t = _shot(grab, clock, sleep)
    if img is None:
        return {'ok': False, 'error': 'capture_failed'}
    sample = reader.read(img, t)
    if sample.get('state') == 'pause_menu':
        resumed = _resume_if_paused(grab, reader, backend, hwnd, sample, clock, sleep, out)
        if resumed is None:
            return {'ok': False, 'error': 'resume_timeout'}
        sample = resumed
        img, t = _shot(grab, clock, sleep, retries=10)
        if img is None:
            return {'ok': False, 'error': 'capture_failed_after_resume'}
        sample = reader.read(img, t)
    if sample.get('state') in LOAD_REFUSED_STATES or sample.get('state_class') not in LOAD_ALLOWED_CLASSES:
        return {'ok': False, 'error': 'invalid_state_for_quickload', 'state': sample.get('state'),
                'state_class': sample.get('state_class')}
    if backend.foreground_hwnd() != hwnd or clock() - sample['t'] > E.AGE_MAX_S:
        return {'ok': False, 'error': 'not_foreground_or_stale'}
    ref_thumb = thumb_fn(img)
    started = clock()
    if not _tap(backend, hwnd, SCAN_F9, 0.12, sleep):
        return {'ok': False, 'error': 'lost_foreground'}
    taps = 1
    out(f'F9 QuickLoad sent hwnd={hwnd} (tap 1)')
    saw_transition = False
    transition_kind = None
    gameplay_since: Optional[float] = None
    deadline = started + timeout_s
    while clock() < deadline:
        sleep(POLL_S)
        cur_img, ct = _shot(grab, clock, sleep, retries=6)
        if cur_img is None:
            continue
        cur = reader.read(cur_img, ct)
        st = cur.get('state')
        sc = cur.get('state_class')
        if not saw_transition:
            if st == 'loading' or sc == 'loading':
                saw_transition = True
                transition_kind = 'loading'
                gameplay_since = None
                out(f'loading transition observed at {ct - started:.2f}s')
                continue
            diff = diff_fn(ref_thumb, thumb_fn(cur_img))
            if ct - started >= 1.0 and diff >= FRAME_DIFF_MIN and sc == 'gameplay':
                saw_transition = True
                transition_kind = f'frame_diff:{diff:.1f}'
                gameplay_since = ct
                out(f'fast load transition observed ({transition_kind}) at {ct - started:.2f}s')
                continue
            if taps == 1 and ct - started >= RETRY_LOAD_S:
                if not _tap(backend, hwnd, SCAN_F9, 0.12, sleep):
                    return {'ok': False, 'error': 'lost_foreground_before_retry'}
                taps = 2
                out(f'F9 QuickLoad retry sent at {ct - started:.2f}s')
        else:
            if sc == 'gameplay':
                if gameplay_since is None:
                    gameplay_since = ct
                elif ct - gameplay_since >= settle_s:
                    paused = E.run(grab, reader, backend, hwnd, clock=clock, sleep=sleep, out=out) if pause_after else None
                    return {
                        'ok': True,
                        'taps': taps,
                        'elapsed_s': round(ct - started, 2),
                        'transition': transition_kind,
                        'state': st,
                        'banner': cur.get('banner'),
                        'paused': paused,
                        'pin_info': pin_info,
                    }
            else:
                gameplay_since = None
    return {
        'ok': False,
        'error': 'quickload_timeout',
        'taps': taps,
        'saw_transition': saw_transition,
        'transition': transition_kind,
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description='Standalone pre-session QuickSave/QuickLoad helper.')
    sub = p.add_subparsers(dest='action', required=True)
    for name in ('save', 'load'):
        sp = sub.add_parser(name)
        sp.add_argument('title', help='Substring or title of game window (e.g. "Cyberpunk 2077")')
        sp.add_argument('--lock-path', type=Path, default=default_lock_path())
        sp.add_argument('--save-dir', type=Path, default=default_save_dir())
        sp.add_argument('--pin-path', type=Path, default=default_pin_path())
        sp.add_argument('--pause-after', action='store_true')
        if name == 'save':
            sp.add_argument('--allow-resume', action='store_true')
            sp.add_argument('--note', default='ManualSave-28')
            sp.add_argument('--timeout', type=float, default=8.0)
        else:
            sp.add_argument('--timeout', type=float, default=35.0)
            sp.add_argument('--settle', type=float, default=1.5)
            sp.add_argument('--require-pinned', action='store_true')
    return p


def main(argv=None) -> int:
    args = _build_parser().parse_args(sys.argv[1:] if argv is None else argv)
    if args.lock_path.exists():
        print(json.dumps({'ok': False, 'error': 'active_session_lock_present', 'lock': str(args.lock_path)},
                         ensure_ascii=False))
        return 2
    from agent.harness import capture as cap
    from agent.harness.winapi import RealWinBackend, find_window_by_title

    hwnd = find_window_by_title(args.title)
    if not hwnd:
        print(json.dumps({'ok': False, 'error': 'window_not_found', 'title': args.title}, ensure_ascii=False))
        return 1
    backend = RealWinBackend()
    if backend.foreground_hwnd() != hwnd and not backend.set_foreground(hwnd):
        print(json.dumps({'ok': False, 'error': 'cannot_focus_window', 'hwnd': hwnd}, ensure_ascii=False))
        return 1
    time.sleep(0.3)
    if backend.foreground_hwnd() != hwnd:
        print(json.dumps({'ok': False, 'error': 'window_not_foreground', 'hwnd': hwnd}, ensure_ascii=False))
        return 1
    reader = E.Reader()
    cap.enable_dpi_awareness()
    grab_hwnd = cap.find_window(args.title) or hwnd
    grabber = cap.make_backend('wgc', hwnd=grab_hwnd)

    def grab():
        img = grabber.grab()
        return None if img is None else np.ascontiguousarray(img[:, :, :3])

    try:
        if args.action == 'save':
            res = run_save(
                grab, reader, backend, hwnd,
                allow_resume=args.allow_resume,
                save_dir=args.save_dir,
                pin_path=args.pin_path,
                note=args.note,
                timeout_s=args.timeout,
                pause_after=args.pause_after,
                out=lambda msg: print(msg, file=sys.stderr),
            )
        else:
            res = run_load(
                grab, reader, backend, hwnd,
                timeout_s=args.timeout,
                settle_s=args.settle,
                pause_after=args.pause_after,
                save_dir=args.save_dir,
                pin_path=args.pin_path,
                require_pinned=args.require_pinned,
                out=lambda msg: print(msg, file=sys.stderr),
            )
    finally:
        close_fn = getattr(grabber, 'close', None)
        if callable(close_fn):
            close_fn()
    print(json.dumps(res, ensure_ascii=False))
    return 0 if res.get('ok') else 1


if __name__ == '__main__':
    sys.exit(main())
