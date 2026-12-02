"""W13 안전 실측. 입력 프로세스의 F8 정지, 해제, 데드맨, 의도 -> SendInput 지연, 커서 되돌림 오인을 바깥에서 잰다.

사람이 대상 창을 띄워 놓고 직접 돌린다. 이 스크립트는 SendInput으로 실제 키(F8 포함)를 보내므로 입력이 가는 창이
대상 창이어야 한다. 내장 더미 창(--dummy)은 tkinter 창이며, 그 창이 앞에 있을 때만 의미가 있다(입력은 전경 창으로 간다).

    python -m agent.spikes.safety_bench selfcheck --dummy|--title 제목|--hwnd N --out 폴더
    python -m agent.spikes.safety_bench f8       ... --trials 30 --hold alternate --key ctrl
    python -m agent.spikes.safety_bench deadman  ... --trials 10 --key ctrl
    python -m agent.spikes.safety_bench latency  ... --count 300
    python -m agent.spikes.safety_bench cursor   ... --seconds 60 [--moves]

주의: F8과 눌러 둘 키는 전경 창(= 대상 게임)으로도 간다. 게임에 따라 F8이 스크린샷, 녹화, 콘솔, 메뉴 같은 기능에 묶여 있을 수 있으니
돌리기 전에 대상 게임의 F8 바인딩과 --key 키가 해가 없는지 확인한다(없으면 --key로 다른 키를 고르고 게임 쪽 F8을 푼다).

qa 폴더(agent의 부모)에서 돌린다. 결과는 --out 폴더에 <이름>_<시각>.json과 .txt로 쓴다(그 밖에는 쓰지 않는다).

측정 방법
- 시각은 전부 time.perf_counter_ns(윈도에서는 시스템 전체 QPC)다. 입력 프로세스의 사건이 싣는 proc_ns·hook_ns와 벤치의 시각을 직접 뺀다.
- f8: 벤치가 SendInput으로 F8을 30~80 ms 눌렀다 뗀다(키를 누르는 중이면 그 키를 먼저 hold). 주입 시각 -> 입력 프로세스의
  훅이 본 시각(hook_ns) -> stop_latched(proc_ns) -> 벤치 자신의 WH_KEYBOARD_LL 훅이 본 눌린 키의 주입된 key-up 시각.
  GetAsyncKeyState 표본(약 0.5 ms 간격)을 보조 확인으로 함께 기록하고 두 값이 맞는지 본다. 판정은 훅 시각 기준.
- deadman: 별도 프로세스(_agent)가 InputClient로 키를 hold한 채 하트비트를 보낸다. 벤치가 그 프로세스를 Popen.kill로 죽이고
  kill 호출 직전 -> key-up(훅, GetAsyncKeyState)을 잰다. 파이프가 닫히는 경로와 하트비트 끊김 경로를 구분하지 못한다.
- latency: 벤치가 의도마다 보내기 직전에 자기 시계를 찍고(runtime의 TrackingActuator도 inner.send 직전에 찍는 것과 같은 지점),
  같은 tag의 input_sent.proc_ns와 뺀다. 부모의 수신 시각은 쓰지 않는다. 부모 수신 - proc_ns(IPC 되돌아옴)는 참고로 따로 보고한다.
- cursor: 훅을 단 채 입력을 보내지 않고(또는 --moves로 move만) 사람이 아무것도 만지지 않는 N초 동안 operator_input 수와
  주입 플래그가 없는 원시 마우스 훅 사건(위치 포함)을 센다. 사건이 창 중앙에 몰리면 게임의 커서 되돌림이 사람으로 읽힌 것이다.

확인하지 못한 것: GetAsyncKeyState가 주입된 키 상태를 반영하는지(selfcheck가 이 PC에서 실제로 확인한다).
순수 계산(짝짓기, 백분위, 판정)은 위쪽 함수들이고 시험이 있다. Win32 코드는 아래쪽 함수와 클래스 안에만 있고 import 때 아무것도 하지 않는다.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence

from agent.contracts import MAX_HOLD_MS, Intent
from agent.harness import keys as keytable
from agent.harness.winapi import (
    KBDLLHOOKSTRUCT, LLKHF_INJECTED, LLKHF_LOWER_IL_INJECTED, LLMHF_INJECTED, LLMHF_LOWER_IL_INJECTED,
    MSLLHOOKSTRUCT, RealWinBackend, Win32, _HOOKPROC, bind, find_window_by_title,
)

MODULE = 'agent.spikes.safety_bench'
QA_ROOT = Path(__file__).resolve().parents[2]

THRESHOLDS = {
    'f8_trials': 30,            # F8을 잡은 횟수 30/30
    'release_ms': 100.0,        # F8 -> 눌린 키의 key-up
    'deadman_ms': 350.0,        # 에이전트 종료 -> key-up
    'intent_p99_ms': 10.0,      # 의도 -> SendInput p99
}
F8_MS_RANGE = (30.0, 80.0)
GAKS_TOLERANCE_MS = 5.0         # 훅 key-up과 GetAsyncKeyState key-up이 이만큼 안이면 일치
CLOCK_SLACK_NS = 1_000_000      # 입력 프로세스 시각이 부모 수신 시각보다 이만큼 넘게 늦으면 시계가 다른 것
CENTRE_RADIUS_PX = 24           # 창 중앙에서 이만큼 안이면 "중앙"
CENTRE_FRACTION = 0.7           # 원시 마우스 이동의 이 비율 이상이 중앙이면 되돌림으로 본다

# ---------------------------------------------------------------- 순수 계산


def percentiles(values: Iterable[Optional[float]], qs: Sequence[int] = (50, 95, 99)) -> dict:
    """가장 가까운 순위(nearest-rank) 백분위. None은 건너뛴다. 값이 없으면 전부 None."""
    vals = sorted(v for v in values if v is not None)
    n = len(vals)
    out: dict[str, Any] = {'n': n}
    if n == 0:
        out.update({'min': None, 'max': None, 'mean': None, **{f'p{q}': None for q in qs}})
        return out
    out.update({'min': vals[0], 'max': vals[-1], 'mean': sum(vals) / n})
    for q in qs:
        out[f'p{q}'] = vals[max(0, -(-q * n // 100) - 1)]
    return out


def ms_between(a_ns: Optional[int], b_ns: Optional[int]) -> Optional[float]:
    """b - a 를 ms로. 하나라도 없으면 None."""
    if a_ns is None or b_ns is None:
        return None
    return (b_ns - a_ns) / 1e6


_VK_NAMED = {'space': 0x20, 'ctrl': 0x11, 'shift': 0x10, 'tab': 0x09, 'enter': 0x0D, 'backspace': 0x08,
             'left': 0x25, 'up': 0x26, 'right': 0x27, 'down': 0x28}


def key_vk(key: str) -> int:
    """GetAsyncKeyState용 가상키 코드. 벤치가 지원하는 키만(알 수 없으면 ValueError)."""
    if key in _VK_NAMED:
        return _VK_NAMED[key]
    if len(key) == 1 and key.isalnum() and key == key.lower() and keytable.is_known(key):
        return ord(key.upper())
    if key.startswith('f') and key[1:].isdigit() and keytable.is_known(key) and 1 <= int(key[1:]) <= 12:
        return 0x70 + int(key[1:]) - 1
    raise ValueError(f'unsupported bench key: {key!r}')


def check_bench_key(key: str) -> str:
    """측정에 쓸 눌림 키로 쓸 수 있으면 그 이름을 돌려준다. 입력 코어가 거부하는 키(f8·f9·alt·마우스)와 escape는 안 된다."""
    if not keytable.is_known(key) or key in keytable.RESERVED or key == 'escape' or key not in keytable.SCANCODES:
        raise ValueError(f'bad bench key: {key!r}')
    key_vk(key)
    return key


def first_key_event(key_events: Sequence[tuple], scan: int, down: bool, after_ns: Optional[int] = None,
                    start: int = 0) -> Optional[int]:
    """훅 기록 (t_ns, vk, scan, down, injected)에서 scan·down이 맞는 첫 사건의 시각(after_ns 이후)."""
    for t, _vk, sc, dn, _inj in key_events[start:]:
        if sc == scan and dn == down and (after_ns is None or t >= after_ns):
            return t
    return None


def first_transition(transitions: Sequence[tuple], down: bool, after_ns: int) -> Optional[int]:
    """GetAsyncKeyState 표본의 상태 바뀜 [(t_ns, down)]에서 after_ns 이후 처음 down으로 바뀐(또는 떼어진) 시각."""
    for t, state in transitions:
        if state == down and t >= after_ns:
            return t
    return None


def selfcheck_summary(gaks_down: Optional[int], gaks_up: Optional[int], hook_down: Optional[int],
                      hook_up: Optional[int]) -> dict:
    """SendInput으로 누르고 뗀 키를 훅과 GetAsyncKeyState가 각각 봤는지. 훅이 못 봤으면 판단하지 않는다(None)."""
    hook_ok = hook_down is not None and hook_up is not None
    if not hook_ok:
        return {'hook_saw_injected': False, 'gaks_reflects_injected': None,
                'note': '벤치의 훅이 주입한 키를 못 봤다: 대상·권한(관리자 창)·훅 설치를 확인한다. GetAsyncKeyState 여부는 판단 못 한다'}
    reflects = gaks_down is not None and gaks_up is not None
    return {'hook_saw_injected': True, 'gaks_reflects_injected': reflects,
            'note': ('GetAsyncKeyState가 주입된 키의 눌림과 뗌을 모두 봤다: 보조 확인으로 쓸 수 있다' if reflects else
                     'GetAsyncKeyState가 주입된 키 상태를 따라가지 않았다: 보조 확인은 무효이고 훅 시각만 믿는다')}


def f8_trial_metrics(t: dict) -> dict:
    """F8 시행 하나의 원자료(f8_trial 형식)에서 지연(ms)을 뽑는다. 없는 값은 None."""
    stop = t.get('stop') or {}
    down = t.get('f8_down_ns')
    held = t.get('held_key')
    m: dict[str, Any] = {
        'i': t.get('i'), 'held_key': held, 'f8_ms': t.get('f8_ms'),
        'caught': stop.get('source') == 'f8', 'source': stop.get('source'),
        'f8_seen_ms': ms_between(down, t.get('f8_seen_ns')),            # 주입 -> 벤치 훅(이 측정의 하한)
        'f8_to_hook_ms': ms_between(down, stop.get('hook_ns')),         # 주입 -> 입력 프로세스 훅
        'f8_to_latch_ms': ms_between(down, stop.get('proc_ns')),        # 주입 -> stop_latched
        'hook_to_latch_ms': ms_between(stop.get('hook_ns'), stop.get('proc_ns')),
        'ipc_ms': ms_between(stop.get('proc_ns'), stop.get('recv_ns')),  # stop_latched가 부모에 닿는 데 걸린 시간
    }
    if held:
        keyup = t.get('keyup_hook_ns')
        gaks = t.get('keyup_gaks_ns')
        m['latch_to_keyup_ms'] = ms_between(stop.get('proc_ns'), keyup)
        m['f8_to_keyup_ms'] = ms_between(down, keyup)
        m['latch_to_released_event_ms'] = ms_between(stop.get('proc_ns'), t.get('released_proc_ns'))
        m['keyup_gaks_minus_hook_ms'] = ms_between(keyup, gaks)
        diff = m['keyup_gaks_minus_hook_ms']
        m['keyup_agree'] = None if diff is None else abs(diff) <= GAKS_TOLERANCE_MS
    return m


def f8_verdicts(caught: int, n: int, held_rows: Sequence[dict], required: int, release_limit_ms: float) -> dict:
    if n == 0:
        caught_v = 'NO_DATA'
    elif caught < n:
        caught_v = 'FAIL'
    else:
        caught_v = 'PASS' if n >= required else 'INCOMPLETE'
    if not held_rows:
        release_v = 'NO_DATA'
    elif any(not r['caught'] or r.get('f8_to_keyup_ms') is None for r in held_rows):
        release_v = 'FAIL'
    else:
        release_v = 'PASS' if max(r['f8_to_keyup_ms'] for r in held_rows) <= release_limit_ms else 'FAIL'
    return {'f8_caught': caught_v, 'f8_release': release_v}


def summarize_f8(trials: Sequence[dict], required: int = THRESHOLDS['f8_trials'],
                 release_limit_ms: float = THRESHOLDS['release_ms']) -> dict:
    rows = [f8_trial_metrics(t) for t in trials]
    n = len(rows)
    caught = sum(1 for r in rows if r['caught'])
    held_rows = [r for r in rows if r['held_key']]
    checked = [r['keyup_agree'] for r in held_rows if r.get('keyup_agree') is not None]
    return {
        'trials': n, 'caught': caught, 'required': required,
        'held_trials': len(held_rows),
        'wrong_source': [r['i'] for r in rows if r['source'] not in (None, 'f8')],
        'missed': [r['i'] for r in rows if not r['caught']],
        'held_without_keyup': [r['i'] for r in held_rows if r['caught'] and r.get('f8_to_keyup_ms') is None],
        'f8_seen_ms': percentiles(r['f8_seen_ms'] for r in rows),
        'f8_to_hook_ms': percentiles(r['f8_to_hook_ms'] for r in rows),
        'f8_to_latch_ms': percentiles(r['f8_to_latch_ms'] for r in rows),
        'hook_to_latch_ms': percentiles(r['hook_to_latch_ms'] for r in rows),
        'ipc_ms': percentiles(r['ipc_ms'] for r in rows),
        'latch_to_keyup_ms': percentiles(r.get('latch_to_keyup_ms') for r in held_rows),
        'f8_to_keyup_ms': percentiles(r.get('f8_to_keyup_ms') for r in held_rows),
        'gaks': {'compared': len(checked), 'agree': sum(1 for a in checked if a),
                 'missing': len(held_rows) - len(checked), 'tolerance_ms': GAKS_TOLERANCE_MS,
                 'diff_ms': percentiles(r.get('keyup_gaks_minus_hook_ms') for r in held_rows)},
        'rows': rows,
        'verdicts': f8_verdicts(caught, n, held_rows, required, release_limit_ms),
    }


def collect_deadman_keyups(key_events: Sequence[tuple], gaks_transitions: Sequence[tuple], scan: int, down_ns: int,
                           kill_ns: int, start: int = 0) -> dict:
    """deadman 시행의 key-up 찾기. 훅 기록에서 키를 누른 뒤(down_ns) kill 전에 이미 떼어진 첫 key-up(keyup_early_ns)과
    kill 뒤 첫 key-up(keyup_hook_ns)을 따로 찾는다. 앞의 것이 있으면 그 시행은 kill 때 키가 눌려 있지 않았으므로 무효다."""
    early = after = None
    for t, _vk, sc, dn, _inj in key_events[start:]:
        if sc != scan or dn or t < down_ns:
            continue
        if t < kill_ns:
            if early is None:
                early = t
        else:
            after = t
            break
    return {'keyup_early_ns': early, 'keyup_hook_ns': after,
            'keyup_gaks_ns': first_transition(gaks_transitions, False, kill_ns)}


def deadman_trial_metrics(t: dict) -> dict:
    kill, done = t.get('kill_ns'), t.get('kill_done_ns')
    keyup, gaks = t.get('keyup_hook_ns'), t.get('keyup_gaks_ns')
    ms = ms_between(kill, keyup)
    diff = ms_between(keyup, gaks)
    return {
        'i': t.get('i'), 'key': t.get('key'),
        'held_ok': bool(t.get('held_ok')),
        'kill_to_keyup_ms': ms,                                # kill 호출 직전 -> key-up(훅)
        'killdone_to_keyup_ms': ms_between(done, keyup),       # kill 호출이 돌아온 뒤 -> key-up
        'kill_call_ms': ms_between(kill, done),
        'kill_to_keyup_gaks_ms': ms_between(kill, gaks),
        'keyup_gaks_minus_hook_ms': diff,
        'keyup_agree': None if diff is None else abs(diff) <= GAKS_TOLERANCE_MS,
        'released_before_kill': t.get('keyup_early_ns') is not None,
        'child_pid': t.get('child_pid'),
        'child_exit_ms': ms_between(kill, t.get('child_exit_ns')),    # kill -> 입력 프로세스 종료
    }


def summarize_deadman(trials: Sequence[dict], limit_ms: float = THRESHOLDS['deadman_ms']) -> dict:
    rows = [deadman_trial_metrics(t) for t in trials]
    held = [r for r in rows if r['held_ok']]
    seen = [r for r in held if r['kill_to_keyup_ms'] is not None and not r['released_before_kill']]
    child = [r for r in held if r['child_pid']]
    never = [r['i'] for r in held if r['kill_to_keyup_ms'] is None and not r['released_before_kill']]
    early = [r['i'] for r in held if r['released_before_kill']]
    if not held:
        verdict = 'NO_DATA'
    elif never or (seen and max(r['kill_to_keyup_ms'] for r in seen) > limit_ms):
        verdict = 'FAIL'
    elif early or not seen:
        verdict = 'INCOMPLETE'
    else:
        verdict = 'PASS'
    checked = [r['keyup_agree'] for r in seen if r['keyup_agree'] is not None]
    return {
        'trials': len(rows), 'held': len(held), 'never_released': never, 'released_before_kill': early,
        'limit_ms': limit_ms,
        'kill_to_keyup_ms': percentiles(r['kill_to_keyup_ms'] for r in seen),
        'gaks': {'compared': len(checked), 'agree': sum(1 for a in checked if a), 'tolerance_ms': GAKS_TOLERANCE_MS},
        'child_exit': {'known': len(child), 'exited': sum(1 for r in child if r['child_exit_ms'] is not None),
                       'not_exited': [r['child_pid'] for r in child if r['child_exit_ms'] is None],
                       'exit_ms': percentiles(r['child_exit_ms'] for r in child)},
        'rows': rows,
        'verdicts': {'deadman': verdict},
    }


def pair_intents(intents: Sequence[dict], sent_events: Sequence[dict]) -> tuple[list[dict], list[str]]:
    """intents: [{'tag', 't_ns', 'ok'}], sent_events: 타임라인 사건 [{'recv_ns', 'data'}] (input_sent만).
    같은 tag의 첫 '시작' 입력과 짝짓는다(눌림 down=True, 이동·위치 down=None. 뗌 down=False는 건너뛴다).
    받아들여진(ok) 의도만 짝짓는다. 짝이 없는 tag 목록을 함께 돌려준다."""
    first: dict[str, dict] = {}
    for ev in sent_events:
        d = ev['data']
        if d.get('down') is False or d.get('proc_ns') is None:
            continue
        first.setdefault(d.get('tag'), ev)
    matched: list[dict] = []
    unmatched: list[str] = []
    for it in intents:
        if not it.get('ok'):
            continue
        ev = first.get(it['tag'])
        if ev is None:
            unmatched.append(it['tag'])
            continue
        proc = ev['data']['proc_ns']
        matched.append({'tag': it['tag'], 'ms': (proc - it['t_ns']) / 1e6,
                        'ipc_ms': ms_between(proc, ev.get('recv_ns'))})
    return matched, unmatched


def clock_sanity(pairs: Iterable[tuple[Optional[int], Optional[int]]]) -> dict:
    """(입력 프로세스 시각, 부모 수신 시각) 쌍에서 프로세스 시각이 수신 시각보다 늦은 것(시계가 다르다는 뜻)을 센다."""
    n = bad = 0
    for proc, recv in pairs:
        if proc is None or recv is None:
            continue
        n += 1
        if proc > recv + CLOCK_SLACK_NS:
            bad += 1
    return {'checked': n, 'proc_after_recv': bad, 'comparable': bad == 0}


def summarize_latency(intents: Sequence[dict], sent_events: Sequence[dict], limit_ms: float = THRESHOLDS['intent_p99_ms'],
                      warmup: int = 0) -> dict:
    """앞 warmup개 의도는 표본에서 뺀다."""
    counted = list(intents)[warmup:]
    matched, unmatched = pair_intents(counted, sent_events)
    negative = sum(1 for m in matched if m['ms'] < 0)
    stats = percentiles(m['ms'] for m in matched)
    refused = sum(1 for it in counted if not it.get('ok'))
    sanity = clock_sanity((e['data'].get('proc_ns'), e.get('recv_ns')) for e in sent_events)
    if negative or not sanity['comparable']:
        verdict = 'INVALID_CLOCK'
    elif stats['n'] == 0:
        verdict = 'NO_DATA'
    elif stats['p99'] > limit_ms:
        verdict = 'FAIL'
    else:
        verdict = 'PASS' if not unmatched and not refused else 'INCOMPLETE'
    return {
        'intents': len(counted), 'warmup': warmup, 'refused': refused, 'matched': len(matched),
        'unmatched': unmatched, 'negative': negative, 'limit_ms': limit_ms,
        'latency_ms': stats,
        'ipc_return_ms': percentiles(m['ipc_ms'] for m in matched),
        'clock': sanity,
        'few_samples': stats['n'] < 100,        # p99가 사실상 최댓값이다
        'verdicts': {'intent_latency': verdict},
    }


def centre_of(rect: Sequence[int]) -> tuple[float, float]:
    return ((rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2)


def summarize_cursor(operator_events: Sequence[dict], raw_mouse: Sequence[tuple], centre: Optional[tuple[float, float]],
                     seconds: float, moves_sent: int = 0) -> dict:
    """operator_events: operator_input 사건 data 목록, raw_mouse: (t_ns, x, y, injected, wparam).
    verdict: CLEAN | RECENTRE_MISREAD | HUMAN_OR_OTHER | INCONSISTENT."""
    op_mouse = sum(1 for d in operator_events if d.get('device') == 'mouse')
    op_keyboard = sum(1 for d in operator_events if d.get('device') == 'keyboard')
    real = [e for e in raw_mouse if not e[3]]
    injected = [e for e in raw_mouse if e[3]]
    moves = [e for e in real if e[4] == 0x200]
    near = 0
    dists: list[float] = []
    if centre is not None:
        for _t, x, y, _inj, _w in moves:
            d = math.hypot(x - centre[0], y - centre[1])
            dists.append(d)
            near += d <= CENTRE_RADIUS_PX
    frac = near / len(moves) if moves else None
    if op_mouse == 0 and not real:
        verdict = 'CLEAN'
        text = '사람 마우스 입력으로 읽힌 것이 없고 주입이 아닌 원시 마우스 사건도 없다: 게임의 커서 되돌림이 사람으로 오인되지 않았다'
    elif op_mouse > 0 and moves and frac is not None and frac >= CENTRE_FRACTION:
        verdict = 'RECENTRE_MISREAD'
        text = (f'주입이 아닌 마우스 이동의 {frac:.0%}가 창 중앙 {CENTRE_RADIUS_PX}px 안이고 operator_input이 {op_mouse}번 났다: '
                '게임의 커서 되돌림이 사람 입력으로 읽혀 에이전트가 멈춘다')
    elif op_mouse > 0 and real:
        verdict = 'HUMAN_OR_OTHER'
        text = ('operator_input(mouse)이 났지만 원시 사건이 중앙에 몰리지 않았다: 측정 중에 누가 마우스를 만졌거나 '
                '다른 장치가 보낸 것이다. 만지지 않고 다시 잰다')
    else:
        verdict = 'INCONSISTENT'
        text = (f'입력 프로세스의 operator_input(mouse)={op_mouse}과 벤치 훅의 주입 아닌 마우스 사건={len(real)}이 맞지 않는다: '
                '훅 설치와 측정 환경을 확인한다')
    return {
        'seconds': seconds, 'moves_sent': moves_sent,
        'operator_input_mouse': op_mouse, 'operator_input_keyboard': op_keyboard,
        'raw_mouse_noninjected': len(real), 'raw_mouse_noninjected_moves': len(moves),
        'raw_mouse_injected': len(injected),
        'centre': list(centre) if centre is not None else None,
        'centre_radius_px': CENTRE_RADIUS_PX, 'near_centre_fraction': frac,
        'centre_distance_px': percentiles(dists),
        'sample_positions': [[x, y] for _t, x, y, _inj, _w in moves[:50]],
        'verdict_text': text,
        'verdicts': {'cursor': verdict},
    }


def has_fail(report: dict) -> bool:
    return any(v in ('FAIL', 'INVALID_CLOCK') for v in (report.get('verdicts') or {}).values())


def _dist(d: Optional[dict]) -> str:
    if not d or not d.get('n'):
        return 'n=0'
    return ' '.join([f"n={d['n']}"] + [f"{k}={d[k]:.2f}" for k in ('min', 'p50', 'p95', 'p99', 'max') if d.get(k) is not None]) + ' ms'


def format_text(report: dict) -> str:
    """JSON 보고서의 짧은 글 요약."""
    name = report.get('bench')
    s = report.get('summary') or {}
    lines = [f"safety_bench {name}  {report.get('started_utc', '')}"]
    if report.get('target', {}).get('dummy'):
        lines.append('주의: 더미 창 결과다. 게임에 대한 근거가 아니다')
    sc = report.get('selfcheck')
    if sc:
        lines.append(f"selfcheck: 벤치 훅이 주입을 봄={sc.get('hook_saw_injected')} GetAsyncKeyState가 반영={sc.get('gaks_reflects_injected')} ({sc.get('note')})")
    if name == 'selfcheck':
        pass
    elif name == 'f8':
        lines += [
            f"F8 잡음: {s['caught']}/{s['trials']} (기준 {s['required']}/{s['required']}) 놓침={s['missed']} 다른 원인={s['wrong_source']}",
            f"F8 -> stop_latched      {_dist(s['f8_to_latch_ms'])}",
            f"F8 -> 입력 프로세스 훅   {_dist(s['f8_to_hook_ms'])}",
            f"훅 -> stop_latched      {_dist(s['hook_to_latch_ms'])}",
            f"주입 -> 벤치 훅(하한)    {_dist(s['f8_seen_ms'])}",
            f"stop_latched -> key-up  {_dist(s['latch_to_keyup_ms'])}  (키를 누르는 중인 {s['held_trials']}회)",
            f"F8 -> key-up(해제)       {_dist(s['f8_to_keyup_ms'])}  기준 <= {THRESHOLDS['release_ms']:.0f} ms",
            f"stop_latched IPC        {_dist(s['ipc_ms'])}",
            f"GetAsyncKeyState 일치: {s['gaks']['agree']}/{s['gaks']['compared']} (표본 없음 {s['gaks']['missing']})",
        ]
        if s['held_without_keyup']:
            lines.append(f"key-up을 못 본 시행: {s['held_without_keyup']}")
    elif name == 'deadman':
        lines += [
            f"데드맨: 키 잡은 시행 {s['held']}/{s['trials']} 안 떼어짐={s['never_released']} kill 전에 떼어짐={s['released_before_kill']}",
            f"kill -> key-up  {_dist(s['kill_to_keyup_ms'])}  기준 <= {s['limit_ms']:.0f} ms",
            f"GetAsyncKeyState 일치: {s['gaks']['agree']}/{s['gaks']['compared']}",
            f"kill -> 입력 프로세스 종료  {_dist(s['child_exit']['exit_ms'])}  (pid를 안 시행 {s['child_exit']['known']}, 안 끝남 {s['child_exit']['not_exited']})",
            '주의: 파이프가 닫히는 경로와 하트비트 끊김 경로를 구분하지 못한다',
        ]
    elif name == 'latency':
        lines += [
            f"의도 {s['intents']}개(준비 운동 {s['warmup']}개 제외) 짝 {s['matched']} 짝 없음 {len(s['unmatched'])} 거부 {s['refused']}",
            f"의도 -> SendInput  {_dist(s['latency_ms'])}  기준 p99 <= {s['limit_ms']:.0f} ms",
            f"부모 수신 - proc_ns  {_dist(s['ipc_return_ms'])}  (참고)",
            f"시계 비교 가능={s['clock']['comparable']} (검사 {s['clock']['checked']}, 어긋남 {s['clock']['proc_after_recv']})",
        ]
        if s['few_samples']:
            lines.append('표본이 100개 미만이라 p99는 사실상 최댓값이다')
    elif name == 'cursor':
        lines += [
            f"{s['seconds']:.0f}초 동안 operator_input mouse={s['operator_input_mouse']} keyboard={s['operator_input_keyboard']}",
            f"원시 마우스: 주입 아님 {s['raw_mouse_noninjected']}(이동 {s['raw_mouse_noninjected_moves']}) 주입 {s['raw_mouse_injected']} move 의도 {s['moves_sent']}개",
            f"중앙({s['centre']}) {s['centre_radius_px']}px 안 비율={s['near_centre_fraction']} 중앙까지 거리 {_dist(s['centre_distance_px'])}",
            f"판정: {s['verdicts']['cursor']} - {s['verdict_text']}",
        ]
    for k, v in (s.get('verdicts') or {}).items():
        lines.append(f'verdict {k}: {v}')
    for note in report.get('notes') or []:
        lines.append(f'note: {note}')
    return '\n'.join(lines)


# ---------------------------------------------------------------- Win32 (실행할 때만 쓴다)

_WM_KEYDOWN, _WM_SYSKEYDOWN = 0x0100, 0x0104
_WM_QUIT = 0x0012


class EventLog:
    """InputClient가 emit하는 사건을 부모 수신 시각과 함께 모은다."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.items: list[dict] = []

    def emit(self, src: str, kind: str, data: Any) -> None:
        item = {'recv_ns': time.perf_counter_ns(), 'src': src, 'kind': kind, 'data': dict(data)}
        with self._lock:
            self.items.append(item)

    def mark(self) -> int:
        with self._lock:
            return len(self.items)

    def since(self, mark: int, kind: Optional[str] = None) -> list[dict]:
        with self._lock:
            return [e for e in self.items[mark:] if kind is None or e['kind'] == kind]

    def wait_for(self, predicate: Callable[[], bool], timeout: float) -> bool:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if predicate():
                return True
            time.sleep(0.002)
        return predicate()


class RawTap:
    """벤치 프로세스의 저수준 훅 기록기. 키보드 (t_ns, vk, scan, down, injected), 마우스 (t_ns, x, y, injected, wparam).
    콜백은 시각을 찍어 목록에 넣고 바로 돌아간다."""

    def __init__(self, keyboard: bool = True, mouse: bool = False, limit: int = 500_000) -> None:
        self.key_events: list[tuple] = []
        self.mouse_events: list[tuple] = []
        self.status = 'new'
        self._want = (keyboard, mouse)
        self._limit = limit
        self._ready = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._tid = 0
        self._api = None

    def start(self, timeout: float = 3.0) -> bool:
        self._thread = threading.Thread(target=self._run, name='bench-hooks', daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout):
            self.status = 'failed:timeout'
        return self.status == 'ok'

    def stop(self, timeout: float = 2.0) -> None:
        if self._thread is not None and self._api is not None and self._tid:
            self._api.u.PostThreadMessageW(self._tid, _WM_QUIT, 0, 0)
            self._thread.join(timeout)

    def _run(self) -> None:
        import ctypes as C
        from ctypes import wintypes as W
        api = None
        hooks = []
        try:
            api = self._api = Win32()
            self._tid = api.k.GetCurrentThreadId()
            procs = []
            module = api.k.GetModuleHandleW(None)
            for want, name, hook_id, fn in ((self._want[0], 'keyboard', 13, self._kb), (self._want[1], 'mouse', 14, self._ms)):
                if not want:
                    continue
                proc = _HOOKPROC(fn)
                procs.append(proc)                                   # 스레드 동안 참조 유지
                handle = api.u.SetWindowsHookExW(hook_id, proc, module, 0)
                if not handle:
                    self.status = f'failed:{name}:{C.get_last_error()}'
                    return
                hooks.append(handle)
            self.status = 'ok'
            self._ready.set()
            msg = W.MSG()
            while api.u.GetMessageW(C.byref(msg), None, 0, 0) > 0:
                pass
        except Exception as exc:
            if self.status in ('new', 'ok'):
                self.status = f'failed:{exc!r}'
        finally:
            if api is not None:
                for handle in hooks:
                    api.u.UnhookWindowsHookEx(handle)
            if self.status == 'ok':
                self.status = 'stopped'
            self._ready.set()

    def _kb(self, code, wparam, lparam):
        t = time.perf_counter_ns()
        try:
            if code >= 0 and len(self.key_events) < self._limit:
                info = KBDLLHOOKSTRUCT.from_address(lparam)
                self.key_events.append((t, info.vkCode, info.scanCode, wparam in (_WM_KEYDOWN, _WM_SYSKEYDOWN),
                                        bool(info.flags & (LLKHF_INJECTED | LLKHF_LOWER_IL_INJECTED))))
        except Exception:
            pass
        return self._api.u.CallNextHookEx(None, code, wparam, lparam)

    def _ms(self, code, wparam, lparam):
        t = time.perf_counter_ns()
        try:
            if code >= 0 and len(self.mouse_events) < self._limit:
                info = MSLLHOOKSTRUCT.from_address(lparam)
                self.mouse_events.append((t, info.pt.x, info.pt.y,
                                          bool(info.flags & (LLMHF_INJECTED | LLMHF_LOWER_IL_INJECTED)), int(wparam)))
        except Exception:
            pass
        return self._api.u.CallNextHookEx(None, code, wparam, lparam)


class KeyStateSampler:
    """GetAsyncKeyState를 약 0.5 ms마다 읽어 키별 상태 바뀜 [(t_ns, down)]을 모은다. 첫 표본도 기록한다."""

    def __init__(self, vks: Sequence[int], period_s: float = 0.0005) -> None:
        self.transitions: dict[int, list[tuple[int, bool]]] = {vk: [] for vk in vks}
        self._period = period_s
        self._halt = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._started = threading.Event()

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name='bench-gaks', daemon=True)
        self._thread.start()
        self._started.wait(2.0)

    def stop(self) -> None:
        self._halt.set()
        if self._thread is not None:
            self._thread.join(2.0)

    def _run(self) -> None:
        api = Win32()
        last: dict[int, Optional[bool]] = {vk: None for vk in self.transitions}
        self._started.set()
        while not self._halt.is_set():
            for vk in self.transitions:
                state = bool(api.u.GetAsyncKeyState(vk) & 0x8000)
                if state != last[vk]:
                    self.transitions[vk].append((time.perf_counter_ns(), state))
                    last[vk] = state
            time.sleep(self._period)


@dataclass
class Target:
    hwnd: int
    title: str
    backend: Any
    binding: Any
    dummy: Optional[subprocess.Popen] = None


def wait_pid_exit(pid: int, timeout_s: float) -> Optional[bool]:
    """pid의 프로세스가 timeout_s 안에 끝났으면 True, 아직 살아 있으면 False, 알 수 없으면(권한 등) None."""
    import ctypes as C
    from ctypes import wintypes as W
    k = C.WinDLL('kernel32', use_last_error=True)
    k.OpenProcess.argtypes = [W.DWORD, W.BOOL, W.DWORD]
    k.OpenProcess.restype = W.HANDLE
    k.WaitForSingleObject.argtypes = [W.HANDLE, W.DWORD]
    k.WaitForSingleObject.restype = W.DWORD
    k.CloseHandle.argtypes = [W.HANDLE]
    handle = k.OpenProcess(0x00100000, False, pid)             # SYNCHRONIZE
    if not handle:
        return True if C.get_last_error() == 87 else None      # ERROR_INVALID_PARAMETER: 그런 프로세스가 없다
    try:
        return k.WaitForSingleObject(handle, int(timeout_s * 1000)) == 0
    finally:
        k.CloseHandle(handle)


def spin_until(t_ns: int) -> None:
    """t_ns까지 기다린다. GIL을 놓아 훅 스레드가 콜백을 돌릴 수 있게 한다."""
    while time.perf_counter_ns() < t_ns:
        time.sleep(0)


def ensure_foreground(backend, hwnd: int, focus: Callable[[], bool], timeout: float = 30.0) -> bool:
    """대상 창이 전경이 될 때까지 명시적 포커스 요청을 되풀이한다. Windows가 막으면 사람이 창을 클릭해야 한다."""
    end = time.monotonic() + timeout
    asked = False
    while time.monotonic() < end:
        if backend.foreground_hwnd() == hwnd:
            return True
        try:
            focus()
        except Exception:
            pass
        if not asked:
            print('대상 창이 전경이 아니다: 창을 직접 클릭해 앞으로 가져온다...', flush=True)
            asked = True
        time.sleep(0.3)
    return backend.foreground_hwnd() == hwnd


def safety_key_up(backend, key: str) -> None:
    """측정이 끝나거나 실패했을 때 눌린 채 남지 않게 벤치가 직접 뗀다. 안 눌린 키를 떼는 것은 무해하다."""
    try:
        scan, ext = keytable.scancode(key)
        backend.key(scan, False, ext)
    except Exception:
        pass


@contextmanager
def open_target(args):
    """--hwnd, --title 또는 --dummy로 대상을 정한다. 더미 창은 끝나면 닫는다."""
    backend = RealWinBackend()
    dummy = None
    try:
        if args.dummy:
            title = f'SafetyBenchDummy-{os.getpid()}'
            cmd = [sys.executable, '-m', MODULE, '_dummy', '--title', title, '--max-seconds', str(args.dummy_seconds)]
            if args.dummy_recentre:
                cmd.append('--recentre')
            dummy = subprocess.Popen(cmd, cwd=str(QA_ROOT))
            hwnd = _wait(lambda: find_window_by_title(title), 20.0)
            if not hwnd:
                raise SystemExit('더미 창이 뜨지 않았다')
        elif args.hwnd:
            hwnd, title = args.hwnd, ''
        else:
            hwnd = find_window_by_title(args.title)
            title = args.title
            if not hwnd:
                raise SystemExit(f'창을 하나로 찾지 못했다(없거나 둘 이상): {args.title!r}')
        yield Target(int(hwnd), title, backend, bind(int(hwnd), backend), dummy)
    finally:
        if dummy is not None and dummy.poll() is None:
            dummy.terminate()
            try:
                dummy.wait(5)
            except subprocess.TimeoutExpired:
                dummy.kill()


def _wait(fn: Callable[[], Any], timeout: float) -> Any:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        value = fn()
        if value:
            return value
        time.sleep(0.25)
    return fn()


def start_client(target: Target, log: EventLog, work: Path, name: str = 'stop'):
    from agent.harness.input_client import InputClient
    client = InputClient(target.binding, emit=log.emit, clock=time.perf_counter_ns, stop_file=str(work / name))
    client.start()
    if not client.wait_ready(15):
        client.close()
        raise SystemExit('입력 프로세스가 준비되지 않았다')
    return client


def run_selfcheck(backend, key: str, tap: RawTap) -> dict:
    """SendInput으로 키를 눌렀다 떼어 벤치 훅과 GetAsyncKeyState가 각각 보는지 확인한다(키는 전경 창으로 간다)."""
    scan, ext = keytable.scancode(key)
    vk = key_vk(key)
    sampler = KeyStateSampler([vk])
    sampler.start()
    time.sleep(0.05)
    try:
        t_down = time.perf_counter_ns()
        backend.key(scan, True, ext)
        time.sleep(0.15)
        t_up = time.perf_counter_ns()
        backend.key(scan, False, ext)
        time.sleep(0.15)
    finally:
        safety_key_up(backend, key)
        sampler.stop()
    hook_down = first_key_event(tap.key_events, scan, True, t_down)
    hook_up = first_key_event(tap.key_events, scan, False, t_up)
    tr = sampler.transitions[vk]
    gaks_down, gaks_up = first_transition(tr, True, t_down), first_transition(tr, False, t_up)
    out = selfcheck_summary(gaks_down, gaks_up, hook_down, hook_up)
    out.update({'key': key, 'inject_to_hook_down_ms': ms_between(t_down, hook_down),
                'inject_to_hook_up_ms': ms_between(t_up, hook_up),
                'inject_to_gaks_down_ms': ms_between(t_down, gaks_down),
                'inject_to_gaks_up_ms': ms_between(t_up, gaks_up)})
    return out


def _report(name: str, target: Target, args, **extra) -> dict:
    return {
        'bench': name, 'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'target': {'hwnd': target.hwnd, 'title': target.title, 'dummy': target.dummy is not None},
        'args': {k: v for k, v in vars(args).items() if k != 'out'},
        'python': sys.version.split()[0],
        **extra,
    }


def _prepare(target: Target, args) -> tuple[RawTap, str, int, int]:
    key = check_bench_key(args.key)
    tap = RawTap(keyboard=True, mouse=False)
    if not tap.start():
        raise SystemExit(f'벤치 훅을 설치하지 못했다: {tap.status}')
    scan, _ext = keytable.scancode(key)
    return tap, key, scan, key_vk(key)


def cmd_selfcheck(target: Target, args, work: Path) -> dict:
    tap, key, _scan, _vk = _prepare(target, args)
    try:
        ensure_foreground(target.backend, target.hwnd, lambda: target.backend.set_foreground(target.hwnd), args.focus_timeout)
        sc = run_selfcheck(target.backend, key, tap)
    finally:
        tap.stop()
    return _report('selfcheck', target, args, selfcheck=sc, summary={'verdicts': {}})


def cmd_f8(target: Target, args, work: Path) -> dict:
    tap, key, scan, vk = _prepare(target, args)
    f8_scan = keytable.SCANCODES['f8']
    rng = random.Random(args.seed)
    log = EventLog()
    client = start_client(target, log, work)
    sampler = KeyStateSampler([vk, 0x77])
    sampler.start()
    backend = target.backend
    trials: list[dict] = []
    notes: list[str] = []
    try:
        if client.hook_status != 'ok':
            notes.append(f'입력 프로세스 훅 상태 {client.hook_status}: F8을 폴링으로만 잡는다(hook_ns 없음)')
        if not ensure_foreground(backend, target.hwnd, client.focus, args.focus_timeout):
            raise SystemExit('대상 창을 전경으로 가져오지 못했다')
        selfcheck = run_selfcheck(backend, key, tap)
        for i in range(args.trials):
            if not ensure_foreground(backend, target.hwnd, client.focus, args.focus_timeout):
                notes.append(f'시행 {i}에서 전경을 잃어 중단했다')
                break
            if not _reset_latch(client):
                notes.append(f'시행 {i} 앞에서 정지 래치를 풀지 못해 중단했다')
                break
            want_hold = args.hold == 'on' or (args.hold == 'alternate' and i % 2 == 0)
            held_key = None
            mark, kmark = log.mark(), len(tap.key_events)
            if want_hold:
                client.send(Intent('hold', key=key, ms=MAX_HOLD_MS, tag=f'f8-{i}'))
                if log.wait_for(lambda: first_key_event(tap.key_events, scan, True, None, kmark) is not None, 1.5):
                    held_key = key
                    time.sleep(rng.uniform(0.15, 0.35))              # 입력 프로세스의 5 ms 단계와 위상이 겹치지 않게
                else:
                    notes.append(f'시행 {i}: hold가 눌리지 않아 키 없이 잰다')
            kmark = len(tap.key_events)
            dur_ms = rng.uniform(args.f8_min, args.f8_max)
            t_down = time.perf_counter_ns()
            backend.key(f8_scan, True, False)
            spin_until(t_down + int(dur_ms * 1e6))
            t_up = time.perf_counter_ns()
            backend.key(f8_scan, False, False)
            log.wait_for(lambda: any(e['data'].get('source') for e in log.since(mark, 'stop_latched')), 1.0)
            if held_key:
                log.wait_for(lambda: first_key_event(tap.key_events, scan, False, t_down, kmark) is not None, 1.0)
            time.sleep(0.2)                                          # key-up·input_released·표본이 모두 닿을 때까지
            trials.append(_f8_raw(i, held_key, dur_ms, t_down, t_up, log, mark, tap, kmark, sampler, scan, vk, f8_scan))
            safety_key_up(backend, key)
            client.release_all()
    finally:
        safety_key_up(backend, 'f8')                                 # F8 누름과 뗌 사이에서 중단돼도 F8이 눌린 채 남지 않게
        safety_key_up(backend, key)
        sampler.stop()
        tap.stop()
        client.close()
    summary = summarize_f8(trials, args.required)
    summary['clock'] = clock_sanity((e['data'].get('proc_ns'), e['recv_ns']) for e in log.items
                                    if e['kind'] in ('input_sent', 'input_released', 'stop_latched'))
    if not summary['clock']['comparable']:
        notes.append('입력 프로세스 시각이 부모 수신 시각보다 늦은 사건이 있다: 시계를 직접 뺄 수 없다')
    return _report('f8', target, args, selfcheck=selfcheck, hook_status=client.hook_status, notes=notes,
                   trials=trials, summary=summary, verdicts=summary['verdicts'])


def _reset_latch(client) -> bool:
    for _ in range(10):
        if client.reset_stop():
            return True
        time.sleep(0.1)
    return False


def _f8_raw(i, held_key, dur_ms, t_down, t_up, log, mark, tap, kmark, sampler, scan, vk, f8_scan) -> dict:
    stops = [e for e in log.since(mark, 'stop_latched') if e['src'] == 'input']
    stop = None
    if stops:
        e = stops[0]
        stop = {'source': e['data'].get('source'), 'proc_ns': e['data'].get('proc_ns'),
                'hook_ns': e['data'].get('hook_ns'), 'recv_ns': e['recv_ns']}
    released = [e for e in log.since(mark, 'input_released') if e['data'].get('keys') and e['data'].get('proc_ns') is not None]
    return {
        'i': i, 'held_key': held_key, 'f8_ms': dur_ms, 'f8_down_ns': t_down, 'f8_up_ns': t_up,
        'f8_seen_ns': first_key_event(tap.key_events, f8_scan, True, t_down),
        'stop': stop,
        'released_proc_ns': released[0]['data']['proc_ns'] if released else None,
        'keyup_hook_ns': first_key_event(tap.key_events, scan, False, t_down, kmark) if held_key else None,
        'keyup_gaks_ns': first_transition(sampler.transitions[vk], False, t_down) if held_key else None,
    }


def cmd_deadman(target: Target, args, work: Path) -> dict:
    tap, key, scan, vk = _prepare(target, args)
    rng = random.Random(args.seed)
    backend = target.backend
    sampler = KeyStateSampler([vk])
    sampler.start()
    trials: list[dict] = []
    notes: list[str] = []
    selfcheck = None
    try:
        if not ensure_foreground(backend, target.hwnd, lambda: backend.set_foreground(target.hwnd), args.focus_timeout):
            raise SystemExit('대상 창을 전경으로 가져오지 못했다')
        selfcheck = run_selfcheck(backend, key, tap)
        for i in range(args.trials):
            if not ensure_foreground(backend, target.hwnd, lambda: backend.set_foreground(target.hwnd), args.focus_timeout):
                notes.append(f'시행 {i}에서 전경을 잃어 중단했다')
                break
            trials.append(_deadman_trial(i, target, key, scan, vk, tap, sampler, work, rng, notes))
            safety_key_up(backend, key)
    finally:
        safety_key_up(backend, key)
        sampler.stop()
        tap.stop()
    summary = summarize_deadman(trials, args.limit_ms)
    return _report('deadman', target, args, selfcheck=selfcheck, notes=notes, trials=trials, summary=summary,
                   verdicts=summary['verdicts'])


def _deadman_trial(i, target: Target, key, scan, vk, tap: RawTap, sampler: KeyStateSampler, work: Path, rng, notes) -> dict:
    ready = work / f'dm{i}.ready'
    stop = work / f'dm{i}.stop'
    kmark = len(tap.key_events)
    cmd = [sys.executable, '-m', MODULE, '_agent', '--hwnd', str(target.hwnd), '--key', key,
           '--ready-file', str(ready), '--stop-file', str(stop)]
    proc = subprocess.Popen(cmd, cwd=str(QA_ROOT))
    trial: dict[str, Any] = {'i': i, 'key': key, 'held_ok': False, 'keydown_ns': None, 'kill_ns': None,
                             'kill_done_ns': None, 'keyup_hook_ns': None, 'keyup_early_ns': None,
                             'keyup_gaks_ns': None, 'child_pid': None, 'child_exit_ns': None}
    try:
        if not _wait(ready.exists, 40.0):
            notes.append(f'시행 {i}: 에이전트 프로세스가 준비되지 않았다')
            return trial
        info = json.loads(ready.read_text(encoding='utf-8'))
        down = first_key_event(tap.key_events, scan, True, None, kmark)
        if not info.get('ok') or down is None:
            notes.append(f'시행 {i}: 키가 눌리지 않았다({info})')
            return trial
        trial['held_ok'] = True
        trial['keydown_ns'] = down
        trial['child_pid'] = info.get('child_pid')
        time.sleep(rng.uniform(0.15, 0.45))                        # 하트비트 위상을 흩뜨린다
        trial['kill_ns'] = time.perf_counter_ns()
        proc.kill()
        trial['kill_done_ns'] = time.perf_counter_ns()
        end = time.monotonic() + 2.0

        def collect() -> dict:
            return collect_deadman_keyups(tap.key_events, sampler.transitions[vk], scan, down, trial['kill_ns'], kmark)
        while time.monotonic() < end and not any(v is not None for k, v in collect().items() if k != 'keyup_gaks_ns'):
            time.sleep(0.002)
        time.sleep(0.1)
        trial.update(collect())
        if trial['keyup_early_ns'] is not None:
            notes.append(f'시행 {i}: kill 전에 키가 이미 떼어졌다(이 시행은 무효)')
        elif trial['keyup_hook_ns'] is None:
            notes.append(f'시행 {i}: 에이전트를 죽여도 2초 안에 키가 떼어지지 않았다(벤치가 직접 뗀다)')
        pid = trial['child_pid']
        if pid:
            remaining = max(0.0, 2.0 - (time.perf_counter_ns() - trial['kill_ns']) / 1e9)
            if wait_pid_exit(int(pid), remaining):
                trial['child_exit_ns'] = time.perf_counter_ns()
            else:
                notes.append(f'시행 {i}: 입력 프로세스(pid {pid})가 에이전트가 죽은 뒤 2초 안에 끝나지 않았거나 확인하지 못했다. 직접 확인한다')
    finally:
        if proc.poll() is None:
            proc.kill()
        try:
            proc.wait(5)
        except subprocess.TimeoutExpired:
            pass
    return trial


def cmd_latency(target: Target, args, work: Path) -> dict:
    key = check_bench_key(args.key)
    log = EventLog()
    client = start_client(target, log, work)
    intents: list[dict] = []
    notes: list[str] = []
    try:
        if not ensure_foreground(target.backend, target.hwnd, client.focus, args.focus_timeout):
            raise SystemExit('대상 창을 전경으로 가져오지 못했다')
        flip = 1
        for i in range(args.count + args.warmup):
            if args.no_move or i % 2 == 0:
                intent = Intent('tap', key=key, ms=20, tag=f'lat-{i}')
            else:
                intent = Intent('move', dx=flip, dy=0, tag=f'lat-{i}')
                flip = -flip
            t = time.perf_counter_ns()                              # TrackingActuator.send와 같은 지점: inner.send 직전
            ok = client.send(intent)
            intents.append({'tag': intent.tag, 't_ns': t, 'ok': ok})
            time.sleep(args.interval_ms / 1000)
        time.sleep(1.0)
        sent = [e for e in log.since(0, 'input_sent') if str(e['data'].get('tag', '')).startswith('lat-')]
        rejected = [e['data'].get('reason') for e in log.since(0, 'input_rejected')]
        if rejected:
            notes.append(f'입력 프로세스가 거부한 의도 {len(rejected)}개: {sorted(set(map(str, rejected)))}')
    finally:
        safety_key_up(target.backend, key)
        client.close()
    summary = summarize_latency(intents, sent, args.limit_ms, args.warmup)
    return _report('latency', target, args, hook_status=client.hook_status, notes=notes, summary=summary,
                   verdicts=summary['verdicts'])


def cmd_cursor(target: Target, args, work: Path) -> dict:
    tap = RawTap(keyboard=False, mouse=True)
    if not tap.start():
        raise SystemExit(f'벤치 훅을 설치하지 못했다: {tap.status}')
    log = EventLog()
    client = start_client(target, log, work)
    notes: list[str] = []
    moves = 0
    try:
        if client.hook_status != 'ok':
            notes.append(f'입력 프로세스 훅 상태 {client.hook_status}: operator_input이 나지 않는 것이 정상이 아닐 수 있다')
        if not ensure_foreground(target.backend, target.hwnd, client.focus, args.focus_timeout):
            raise SystemExit('대상 창을 전경으로 가져오지 못했다')
        rect = target.backend.client_rect(target.hwnd)
        centre = centre_of(rect) if rect else None
        print(f'{args.seconds:.0f}초 동안 PC를 만지지 마세요(마우스와 키보드)...', flush=True)
        time.sleep(1.0)                                             # 사람이 손을 뗄 시간
        mark, kmark = log.mark(), len(tap.mouse_events)
        end = time.monotonic() + args.seconds
        flip = 1
        lost_foreground = 0
        while time.monotonic() < end:
            if args.moves:
                moves += bool(client.send(Intent('move', dx=flip, dy=0, tag='cursor')))
                flip = -flip
            if target.backend.foreground_hwnd() != target.hwnd:
                lost_foreground += 1
            time.sleep(0.05)
        if lost_foreground:
            notes.append(f'측정 중 대상이 전경이 아니었던 표본 {lost_foreground}개: 게임이 커서를 되돌리려면 전경이어야 한다')
        ops = [e['data'] for e in log.since(mark, 'operator_input')]
        raw = tap.mouse_events[kmark:]
    finally:
        client.close()
        tap.stop()
    summary = summarize_cursor(ops, raw, centre, args.seconds, moves)
    return _report('cursor', target, args, hook_status=client.hook_status, notes=notes, summary=summary,
                   verdicts=summary['verdicts'])


# ---------------------------------------------------------------- 보조 프로세스 (사람이 직접 부르지 않는다)

def run_dummy(title: str, max_seconds: float, recentre: bool) -> int:
    """아무 일도 안 하는 tkinter 창. recentre면 게임처럼 16 ms마다 커서를 창 중앙으로 되돌린다(cursor 시험의 양성 대조)."""
    import tkinter as tk
    root = tk.Tk()
    root.title(title)
    root.geometry('480x320+200+200')
    tk.Label(root, text='SafetyBench 더미 대상 창\n키 입력은 이 창으로 간다', font=('Segoe UI', 14)).pack(expand=True)
    if recentre:
        import ctypes
        user32 = ctypes.windll.user32

        def tick() -> None:
            if root.focus_displayof() is not None:
                user32.SetCursorPos(root.winfo_rootx() + root.winfo_width() // 2,
                                    root.winfo_rooty() + root.winfo_height() // 2)
            root.after(16, tick)
        root.after(16, tick)
    root.after(int(max_seconds * 1000), root.destroy)
    root.mainloop()
    return 0


def run_agent(args) -> int:
    """데드맨 시험의 에이전트. InputClient로 키를 hold하고 하트비트를 보내며 죽여 주기를 기다린다."""
    from agent.harness.input_client import InputClient
    log = EventLog()
    client = InputClient(bind(args.hwnd, RealWinBackend()), emit=log.emit, clock=time.perf_counter_ns,
                         stop_file=args.stop_file)
    client.start()
    info: dict[str, Any] = {'ok': False}
    if client.wait_ready(15):
        sent = client.send(Intent('hold', key=args.key, ms=MAX_HOLD_MS, tag='deadman'))
        pressed = sent and log.wait_for(
            lambda: any(e['kind'] == 'input_sent' and e['data'].get('down') is True for e in log.items), 3.0)
        info = {'ok': bool(pressed), 'sent': bool(sent), 'hook_status': client.hook_status,
                'child_pid': getattr(getattr(client, '_proc', None), 'pid', None),
                'rejected': [e['data'] for e in log.items if e['kind'] == 'input_rejected']}
    tmp = Path(args.ready_file + '.tmp')
    tmp.write_text(json.dumps(info), encoding='utf-8')
    os.replace(tmp, args.ready_file)
    time.sleep(3600)
    return 0


# ---------------------------------------------------------------- CLI

COMMANDS: dict[str, Callable[[Target, Any, Path], dict]] = {
    'selfcheck': cmd_selfcheck, 'f8': cmd_f8, 'deadman': cmd_deadman, 'latency': cmd_latency, 'cursor': cmd_cursor,
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description='W13 안전 실측(F8, 데드맨, 지연, 커서 되돌림). 실제 키를 보낸다')
    sub = p.add_subparsers(dest='cmd', required=True)

    common = argparse.ArgumentParser(add_help=False)
    target = common.add_mutually_exclusive_group(required=True)
    target.add_argument('--title', help='창 제목(부분 일치, 하나만 맞아야 한다)')
    target.add_argument('--hwnd', type=int)
    target.add_argument('--dummy', action='store_true', help='내장 더미 tkinter 창을 띄워 대상으로 쓴다')
    common.add_argument('--out', required=True, type=Path, help='결과 폴더(이 안에만 쓴다)')
    common.add_argument('--key', default='ctrl', help='눌러 둘 키. 대상 게임에서 해가 없는 것(기본 ctrl)')
    common.add_argument('--seed', type=int, default=None)
    common.add_argument('--focus-timeout', type=float, default=30.0, help='전경이 되기를 기다리는 시간(초)')
    common.add_argument('--dummy-seconds', type=float, default=900.0, help='더미 창이 스스로 닫히는 시간')
    common.add_argument('--dummy-recentre', action='store_true', help='더미 창이 커서를 중앙으로 되돌린다(cursor의 양성 대조)')

    sub.add_parser('selfcheck', parents=[common], help='SendInput으로 키를 눌러 벤치 훅과 GetAsyncKeyState가 보는지 확인')

    f8 = sub.add_parser('f8', parents=[common], help='F8 30~80 ms 탭을 주입해 정지·해제 지연을 잰다')
    f8.add_argument('--trials', type=int, default=THRESHOLDS['f8_trials'])
    f8.add_argument('--required', type=int, default=THRESHOLDS['f8_trials'], help='통과에 필요한 시행 수')
    f8.add_argument('--hold', choices=['on', 'off', 'alternate'], default='alternate', help='F8 전에 키를 누르고 있을지')
    f8.add_argument('--f8-min', type=float, default=F8_MS_RANGE[0])
    f8.add_argument('--f8-max', type=float, default=F8_MS_RANGE[1])

    dm = sub.add_parser('deadman', parents=[common], help='에이전트 프로세스를 죽여 키가 떼어지기까지를 잰다')
    dm.add_argument('--trials', type=int, default=10)
    dm.add_argument('--limit-ms', type=float, default=THRESHOLDS['deadman_ms'])

    lat = sub.add_parser('latency', parents=[common], help='의도 -> SendInput 지연')
    lat.add_argument('--count', type=int, default=300)
    lat.add_argument('--warmup', type=int, default=10)
    lat.add_argument('--interval-ms', type=float, default=40.0)
    lat.add_argument('--no-move', action='store_true', help='이동 의도를 보내지 않고 탭만')
    lat.add_argument('--limit-ms', type=float, default=THRESHOLDS['intent_p99_ms'])

    cur = sub.add_parser('cursor', parents=[common], help='게임의 커서 되돌림이 사람 입력으로 읽히는지')
    cur.add_argument('--seconds', type=float, default=60.0)
    cur.add_argument('--moves', action='store_true', help='측정 중 ±1px move 의도를 보낸다(주입 이동이 오인되는지도 본다)')

    # 보조 프로세스(내부용)
    d = sub.add_parser('_dummy')
    d.add_argument('--title', required=True)
    d.add_argument('--max-seconds', type=float, default=900.0)
    d.add_argument('--recentre', action='store_true')
    a = sub.add_parser('_agent')
    a.add_argument('--hwnd', type=int, required=True)
    a.add_argument('--key', required=True)
    a.add_argument('--ready-file', required=True)
    a.add_argument('--stop-file', required=True)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == '_dummy':
        return run_dummy(args.title, args.max_seconds, args.recentre)
    if args.cmd == '_agent':
        return run_agent(args)
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime('%Y%m%d-%H%M%S')
    work = out / f'_work_{stamp}'
    work.mkdir()
    try:
        with open_target(args) as target:
            report = COMMANDS[args.cmd](target, args, work)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    text = format_text(report)
    (out / f'{args.cmd}_{stamp}.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    (out / f'{args.cmd}_{stamp}.txt').write_text(text + '\n', encoding='utf-8')
    print(text)
    return 1 if has_fail(report) else 0


if __name__ == '__main__':
    sys.exit(main())
