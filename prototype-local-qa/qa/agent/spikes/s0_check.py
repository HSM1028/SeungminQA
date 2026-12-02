"""S0 환경 확인표. 게임 카드 하나로 실행 중인 게임 창을 확인하고 항목마다 PASS/FAIL/NOT_RUN을 남긴다.

prototype-local-qa/qa 에서:
    ..\\.venv\\Scripts\\python -m agent.spikes.s0_check --game gta5 [--out 폴더] [--no-input]
        [--capture-seconds 60] [--dry-run-seconds 60] [--countdown 5]

확인 항목(plans/2026-11-21_QA머신_계획/20_단계와_게이트.md §3, 92 §6):
    window        카드의 창 제목으로 창을 찾고 프로세스가 카드의 build.process와 같은지
    anticheat     카드의 build.anticheat_processes(예: BattlEye) 중 떠 있는 것이 없는지. 있으면 입력을 보내지 않는다
    affinity      --affinity 16-31을 주면 게임과 이 프로세스를 그 논리 CPU에 묶는다(PC 자원 공유 규칙, 12-11까지).
                  이 프로세스가 띄우는 입력 프로세스·PresentMon·dry-input 세션은 묶임을 물려받는다. 묶은 뒤의
                  capture·presentmon 결과가 "묶은 상태에서 게임이 정상으로 도는지"의 근거다
    memory        시스템 메모리 합계: 남은 메모리 >= 4 GB 이고 사용률 <= 90 %. 게임 작업 집합도 적는다
    uipi          게임 프로세스의 무결성 수준이 이 프로세스보다 높지 않은지(높으면 SendInput이 조용히 막힌다)
    capture       60초 캡처: 새 이미지 30 fps 이상, 장당 p95 <= 15 ms (harness/capture.py, spikes/capture_bench.py 재사용)
    presentmon    캡처하는 동안 PresentMon이 게임 프레임을 받는지 (timeline/sources/presentmon.py 재사용)
    vram          nvidia-smi 사용량 <= 90 %
    input_walk    W를 2초 눌러 화면이 바뀌는지
    input_look    마우스 상대 이동으로 시점이 도는지
    input_esc     Esc로 메뉴가 열리고 다시 Esc로 닫히는지
    false_human   입력 확인 동안 사람 입력(operator_input)이 0건인지. 사람이 손을 떼고 있었는데 나오면
                  게임의 커서 되돌림 등을 사람 입력으로 오인한 것이다
    agent_dry_run `python -m agent run --dry-input`과 같은 세션을 짧게 돌려 카드·창 연결·기록이 되는지
    waypoint, slm_latency  이번 범위 밖이라 NOT_RUN(지도를 쓰지 않고 판정 실행에서 SLM을 끈다, 92 §1·§2)

입력은 harness/input_client.py(입력 프로세스: 전경 확인, 사람 입력 감지, F8 정지, 하트비트)로만 보낸다.
게임 화면 판정(input_*)은 앞뒤 프레임 차이로 하는 휴리스틱이다. 앞뒤 프레임을 PNG로 남기니 사람이 확인한다.
게임을 띄우지 않는다. 사람이 게임을 준비한 뒤 실행한다.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

PASS, FAIL, NOT_RUN = 'PASS', 'FAIL', 'NOT_RUN'

CAPTURE_MIN_FPS = 30.0
CAPTURE_MAX_P95_MS = 15.0
VRAM_MAX_USED = 0.90
CHANGE_FLOOR = 0.015
"""앞뒤 썸네일 평균 절대 차이(0..1)의 최소값. 가만히 있을 때의 차이(기준선)의 2배도 넘어야 바뀐 것으로 본다."""
CHANGE_RATIO = 2.0
RECOMMENDED_SIZE = (1280, 720)

ITEMS = ('window', 'anticheat', 'affinity', 'uipi', 'capture', 'presentmon', 'vram', 'memory', 'input_walk',
         'input_look', 'input_esc', 'false_human', 'agent_dry_run', 'waypoint', 'slm_latency')
MEMORY_MIN_AVAIL_MB = 4096
MEMORY_MAX_USED = 0.90


@dataclass
class Result:
    item: str
    status: str
    detail: str = ''
    data: dict = field(default_factory=dict)


# ---------------------------------------------------------------- 판정(순수 함수)

def process_matches(exe_path: Optional[str], expected: str) -> bool:
    """창 프로세스의 실행 파일 이름이 카드의 build.process와 같은지(대소문자 무시)."""
    if not exe_path or not expected:
        return False
    return os.path.basename(exe_path.replace('/', '\\').rstrip('\\')).lower() == expected.lower()


def verdict_window(found: bool, exe_path: Optional[str], expected: str, title: str,
                   size: Optional[tuple[int, int]], by_title: bool = True, candidates: Optional[list] = None) -> Result:
    """by_title이 False면 카드의 제목으로는 못 찾고 프로세스 이름으로 찾은 창이다(카드 제목을 고쳐야 한다)."""
    data = {'exe': exe_path, 'expected_process': expected, 'title': title, 'client_size': list(size) if size else None,
            'found_by': 'title' if by_title else 'process', 'candidates': candidates or []}
    if not found:
        extra = f' 후보: {candidates}' if candidates else ''
        return Result('window', FAIL, '창을 찾지 못했습니다(제목·프로세스가 카드와 다르거나 같은 창이 여럿).' + extra, data)
    if not process_matches(exe_path, expected):
        return Result('window', FAIL, f'창의 프로세스가 카드와 다릅니다: {os.path.basename(exe_path or "?")} '
                                      f'(카드: {expected}). 입력 항목을 돌리지 않습니다', data)
    note = ''
    if size and tuple(size) != RECOMMENDED_SIZE:
        note = f' 클라이언트 크기 {size[0]}x{size[1]}는 권장 1280x720이 아닙니다(HUD 영역이 달라진다).'
    if not by_title:
        return Result('window', FAIL, f'카드의 창 제목으로는 찾지 못했고 프로세스로 찾았습니다. 실제 제목 {title!r}. '
                                      f'카드의 build.window_title을 고쳐야 한다(다른 항목은 이 창으로 계속 확인).{note}', data)
    return Result('window', PASS, f'제목 {title!r}, 프로세스 {os.path.basename(exe_path)}.{note}', data)


def pick_by_process(windows: list[tuple[int, str, Optional[str]]], expected: str) -> tuple[int, list[str]]:
    """(hwnd, 제목, exe) 목록에서 카드 프로세스의 제목 있는 창. 하나일 때만 hwnd, 아니면 0. 두 번째 값은 후보 제목."""
    hits = [(h, t) for h, t, exe in windows if t and process_matches(exe, expected)]
    return (hits[0][0] if len(hits) == 1 else 0), [t for _, t in hits]


def verdict_integrity(game_rid: Optional[int], own_rid: Optional[int], error: str = '') -> Result:
    """무결성 수준 RID(0x2000 중간, 0x3000 높음=관리자, 0x4000 시스템)."""
    data = {'game_rid': game_rid, 'own_rid': own_rid}
    if game_rid is None or own_rid is None:
        return Result('uipi', FAIL, f'게임 프로세스의 무결성 수준을 읽지 못했습니다({error or "까닭 모름"}). '
                                    '관리자 권한이나 보호 프로세스일 수 있다. 입력 항목 결과로 판단한다', data)
    if game_rid > own_rid:
        return Result('uipi', FAIL, f'게임({game_rid:#x})이 이 프로세스({own_rid:#x})보다 높은 권한입니다. '
                                    'SendInput이 조용히 막힌다(UIPI). 게임을 관리자 권한 없이 띄워야 한다', data)
    return Result('uipi', PASS, f'게임 {game_rid:#x} <= 에이전트 {own_rid:#x}', data)


def verdict_capture(stats: dict, seconds: float) -> Result:
    new_fps = stats.get('grabbed', 0) / seconds if seconds > 0 else 0.0
    p95 = stats.get('grab_ms_p95')
    data = {**stats, 'seconds': round(seconds, 2), 'new_fps': round(new_fps, 2)}
    problems = []
    if new_fps < CAPTURE_MIN_FPS:
        problems.append(f'새 이미지 {new_fps:.1f} fps < {CAPTURE_MIN_FPS:.0f}')
    if p95 is None or p95 > CAPTURE_MAX_P95_MS:
        problems.append(f'장당 p95 {p95} ms > {CAPTURE_MAX_P95_MS:.0f}')
    if stats.get('errors'):
        problems.append(f"캡처 오류 {stats['errors']}회")
    text = f"새 이미지 {new_fps:.1f} fps, 장당 p95 {p95} ms, 해상도 {stats.get('resolution')}"
    return Result('capture', FAIL if problems else PASS, '; '.join(problems) or text, data)


def verdict_presentmon(ok: bool, stats: dict, seconds: float, missing: list[str]) -> Result:
    frames = stats.get('frames', 0)
    data = {**stats, 'seconds': round(seconds, 2), 'perf_missing': missing[:3]}
    if not ok or frames <= 0:
        why = missing[0] if missing else '프레임이 오지 않았습니다'
        return Result('presentmon', FAIL, f'PresentMon이 게임 프레임을 받지 못했습니다: {why}', data)
    return Result('presentmon', PASS, f'게임 프레임 {frames}장, 약 {frames / seconds:.1f} fps', data)


def parse_nvidia_smi(text: str) -> list[dict]:
    """`nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader,nounits` 출력."""
    gpus = []
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split(',')]
        if len(parts) < 3:
            continue
        try:
            gpus.append({'name': parts[0], 'total_mb': float(parts[1]), 'used_mb': float(parts[2])})
        except ValueError:
            continue
    return gpus


def verdict_vram(gpus: list[dict], error: str = '') -> Result:
    if not gpus:
        return Result('vram', FAIL, f'GPU 메모리를 읽지 못했습니다({error or "nvidia-smi 출력 없음"})', {})
    worst = max(gpus, key=lambda g: g['used_mb'] / g['total_mb'] if g['total_mb'] else 1.0)
    frac = worst['used_mb'] / worst['total_mb'] if worst['total_mb'] else 1.0
    data = {'gpus': gpus, 'used_frac': round(frac, 3)}
    text = f"{worst['name']}: {worst['used_mb']:.0f}/{worst['total_mb']:.0f} MB ({frac:.0%})"
    if frac > VRAM_MAX_USED:
        return Result('vram', FAIL, f'{text} > {VRAM_MAX_USED:.0%}', data)
    return Result('vram', PASS, text, data)


def verdict_change(item: str, diff: Optional[float], baseline: Optional[float], sent: int,
                   rejected: list[str], what: str) -> Result:
    """입력 뒤 화면이 바뀌었는지. diff, baseline은 썸네일 평균 절대 차이(0..1)."""
    data = {'diff': diff, 'baseline': baseline, 'sent': sent, 'rejected': rejected[:5]}
    if sent <= 0:
        why = f" (거부: {', '.join(rejected[:3])})" if rejected else ''
        return Result(item, FAIL, f'입력이 하나도 나가지 않았습니다{why}', data)
    if diff is None:
        return Result(item, FAIL, '앞뒤 프레임을 얻지 못했습니다', data)
    need = max(CHANGE_FLOOR, CHANGE_RATIO * (baseline or 0.0))
    data['need'] = round(need, 4)
    if diff >= need:
        return Result(item, PASS, f'{what}: 화면 차이 {diff:.3f} >= {need:.3f}(가만히 {baseline or 0:.3f}). 프레임으로 확인할 것', data)
    return Result(item, FAIL, f'{what}: 화면 차이 {diff:.3f} < {need:.3f}(가만히 {baseline or 0:.3f}). '
                              '입력이 게임에 닿지 않았을 수 있다', data)


def verdict_false_human(operator_events: list[dict], ran: bool) -> Result:
    if not ran:
        return Result('false_human', NOT_RUN, '입력 확인을 돌리지 않았습니다')
    devices = sorted({e.get('device', '?') for e in operator_events})
    data = {'count': len(operator_events), 'devices': devices}
    if operator_events:
        return Result('false_human', FAIL, f'사람 입력 {len(operator_events)}건({", ".join(devices)}). 사람이 손을 '
                                           '떼고 있었다면 게임의 커서 되돌림 등을 사람 입력으로 오인한 것이다', data)
    return Result('false_human', PASS, '입력 확인 동안 사람 입력 0건', data)


def verdict_dry_run(summary: Optional[dict], error: str = '') -> Result:
    if summary is None:
        return Result('agent_dry_run', FAIL, f'세션을 돌리지 못했습니다: {error}', {})
    reason = summary.get('end_reason')
    notes = summary.get('notes') or []
    invalid = [n for n in notes if '무효' in n]
    data = {'out': summary.get('out'), 'end_reason': reason, 'notes': notes, 'capture': summary.get('capture')}
    if reason != 'done' or invalid:
        return Result('agent_dry_run', FAIL, f"종료 사유 {reason}{'; ' + invalid[0] if invalid else ''}", data)
    return Result('agent_dry_run', PASS, f"종료 사유 done, 세션 {summary.get('out')}", data)


def render_markdown(game: str, results: list[Result], started: str) -> str:
    lines = [f'# S0 확인표: {game}', '', f'- 시각: {started}',
             f"- 결과: PASS {sum(r.status == PASS for r in results)}, FAIL {sum(r.status == FAIL for r in results)}, "
             f"NOT_RUN {sum(r.status == NOT_RUN for r in results)}", '',
             '| 항목 | 결과 | 내용 |', '|---|---|---|']
    for r in results:
        lines.append(f"| {r.item} | {r.status} | {r.detail.replace('|', '/')} |")
    return '\n'.join(lines) + '\n'


def thumb_diff(a: Any, b: Any) -> Optional[float]:
    """두 RGB 이미지의 썸네일 평균 절대 차이(0..1). perception.signals를 쓴다."""
    if a is None or b is None:
        return None
    from agent.perception.signals import motion, thumbnail
    return motion(thumbnail(a), thumbnail(b))


# ---------------------------------------------------------------- OS 조회

def integrity_rid(pid: Optional[int]) -> tuple[Optional[int], str]:
    """프로세스(pid=None이면 자기 자신)의 무결성 수준 RID. 못 읽으면 (None, 까닭)."""
    import ctypes
    from ctypes import wintypes as W
    k32, adv = ctypes.WinDLL('kernel32', use_last_error=True), ctypes.WinDLL('advapi32', use_last_error=True)
    k32.OpenProcess.restype = W.HANDLE
    k32.OpenProcess.argtypes = [W.DWORD, W.BOOL, W.DWORD]
    k32.GetCurrentProcess.restype = W.HANDLE
    k32.CloseHandle.argtypes = [W.HANDLE]
    adv.OpenProcessToken.argtypes = [W.HANDLE, W.DWORD, ctypes.POINTER(W.HANDLE)]
    adv.GetTokenInformation.argtypes = [W.HANDLE, ctypes.c_int, ctypes.c_void_p, W.DWORD, ctypes.POINTER(W.DWORD)]
    adv.GetSidSubAuthorityCount.restype = ctypes.POINTER(ctypes.c_ubyte)
    adv.GetSidSubAuthorityCount.argtypes = [ctypes.c_void_p]
    adv.GetSidSubAuthority.restype = ctypes.POINTER(W.DWORD)
    adv.GetSidSubAuthority.argtypes = [ctypes.c_void_p, W.DWORD]
    proc = k32.GetCurrentProcess() if pid is None else k32.OpenProcess(0x1000, False, pid)  # QUERY_LIMITED_INFORMATION
    if not proc:
        return None, f'OpenProcess 실패({ctypes.get_last_error()})'
    token = W.HANDLE()
    try:
        if not adv.OpenProcessToken(proc, 0x0008, ctypes.byref(token)):          # TOKEN_QUERY
            return None, f'OpenProcessToken 실패({ctypes.get_last_error()})'
        try:
            need = W.DWORD()
            adv.GetTokenInformation(token, 25, None, 0, ctypes.byref(need))       # TokenIntegrityLevel
            buf = ctypes.create_string_buffer(need.value or 64)
            if not adv.GetTokenInformation(token, 25, buf, len(buf), ctypes.byref(need)):
                return None, f'GetTokenInformation 실패({ctypes.get_last_error()})'
            sid = ctypes.cast(buf, ctypes.POINTER(ctypes.c_void_p))[0]            # TOKEN_MANDATORY_LABEL.Label.Sid
            count = adv.GetSidSubAuthorityCount(sid)[0]
            return int(adv.GetSidSubAuthority(sid, count - 1)[0]), ''
        finally:
            k32.CloseHandle(token)
    finally:
        if pid is not None:
            k32.CloseHandle(proc)


def parse_cpu_set(text: str, cpu_count: int) -> int:
    """'16-31', '16,18,20-23' → 친화도 마스크. 범위 밖이거나 비면 ValueError."""
    mask = 0
    for part in text.split(','):
        part = part.strip()
        if not part:
            continue
        lo, dash, hi = part.partition('-')
        if dash and not hi:
            raise ValueError(f'CPU 범위 {part!r}의 끝이 없다')
        a, b = int(lo), int(hi) if dash else int(lo)
        if a > b or a < 0 or b >= cpu_count:
            raise ValueError(f'CPU 범위 {part!r}가 0..{cpu_count - 1} 밖이거나 거꾸로다')
        for i in range(a, b + 1):
            mask |= 1 << i
    if not mask:
        raise ValueError('CPU 집합이 비었다')
    return mask


def verdict_affinity(requested: Optional[int], game_mask: Optional[int], own_mask: Optional[int],
                     error: str = '') -> Result:
    data = {'requested': hex(requested) if requested else None, 'game': hex(game_mask) if game_mask else None,
            'agent': hex(own_mask) if own_mask else None}
    if not requested:
        return Result('affinity', NOT_RUN, '--affinity를 주지 않았습니다', data)
    problems = []
    if game_mask != requested:
        problems.append(f'게임 친화도 {data["game"]} != 요청 {data["requested"]}')
    if own_mask != requested:
        problems.append(f'에이전트 친화도 {data["agent"]} != 요청 {data["requested"]}')
    if problems:
        return Result('affinity', FAIL, '; '.join(problems) + (f' ({error})' if error else ''), data)
    return Result('affinity', PASS, f'게임과 에이전트를 {data["requested"]}에 묶었습니다. 정상 동작 여부는 '
                                    'capture·presentmon 결과로 본다', data)


def set_affinity(pid: Optional[int], mask: int) -> tuple[Optional[int], str]:
    """프로세스(pid=None이면 자기 자신)의 친화도를 mask로 바꾸고 바뀐 값을 읽어 돌려준다. 실패하면 (None, 까닭)."""
    import ctypes
    from ctypes import wintypes as W
    k32 = ctypes.WinDLL('kernel32', use_last_error=True)
    k32.OpenProcess.restype = W.HANDLE
    k32.OpenProcess.argtypes = [W.DWORD, W.BOOL, W.DWORD]
    k32.GetCurrentProcess.restype = W.HANDLE
    k32.SetProcessAffinityMask.argtypes = [W.HANDLE, ctypes.c_size_t]
    k32.GetProcessAffinityMask.argtypes = [W.HANDLE, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
    k32.CloseHandle.argtypes = [W.HANDLE]
    h = k32.GetCurrentProcess() if pid is None else k32.OpenProcess(0x0200 | 0x1000, False, pid)  # SET_INFORMATION | QUERY_LIMITED
    if not h:
        return None, f'OpenProcess 실패({ctypes.get_last_error()})'
    try:
        if not k32.SetProcessAffinityMask(h, mask):
            return None, f'SetProcessAffinityMask 실패({ctypes.get_last_error()})'
        proc, system = ctypes.c_size_t(), ctypes.c_size_t()
        if not k32.GetProcessAffinityMask(h, ctypes.byref(proc), ctypes.byref(system)):
            return None, f'GetProcessAffinityMask 실패({ctypes.get_last_error()})'
        return int(proc.value), ''
    finally:
        if pid is not None:
            k32.CloseHandle(h)


def verdict_memory(total_mb: Optional[float], avail_mb: Optional[float], game_ws_mb: Optional[float],
                   error: str = '') -> Result:
    data = {'total_mb': total_mb, 'avail_mb': avail_mb, 'game_working_set_mb': game_ws_mb}
    if not total_mb or avail_mb is None:
        return Result('memory', FAIL, f'메모리 상태를 읽지 못했습니다({error})', data)
    used = 1 - avail_mb / total_mb
    data['used_frac'] = round(used, 3)
    game = f', 게임 작업 집합 {game_ws_mb:.0f} MB' if game_ws_mb is not None else (f' ({error})' if error else '')
    text = f'합계 {total_mb:.0f} MB 중 남은 {avail_mb:.0f} MB(사용 {used:.0%}){game}'
    if avail_mb < MEMORY_MIN_AVAIL_MB or used > MEMORY_MAX_USED:
        return Result('memory', FAIL, f'{text}: 남은 메모리 < {MEMORY_MIN_AVAIL_MB} MB 이거나 사용 > {MEMORY_MAX_USED:.0%}', data)
    return Result('memory', PASS, text, data)


def query_memory(pid: Optional[int]) -> tuple[Optional[float], Optional[float], Optional[float], str]:
    """(합계 MB, 남은 MB, 게임 작업 집합 MB). GlobalMemoryStatusEx, K32GetProcessMemoryInfo."""
    import ctypes
    from ctypes import wintypes as W

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [('dwLength', W.DWORD), ('dwMemoryLoad', W.DWORD), ('ullTotalPhys', ctypes.c_ulonglong),
                    ('ullAvailPhys', ctypes.c_ulonglong), ('ullTotalPageFile', ctypes.c_ulonglong),
                    ('ullAvailPageFile', ctypes.c_ulonglong), ('ullTotalVirtual', ctypes.c_ulonglong),
                    ('ullAvailVirtual', ctypes.c_ulonglong), ('ullAvailExtendedVirtual', ctypes.c_ulonglong)]

    class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [('cb', W.DWORD), ('PageFaultCount', W.DWORD), ('PeakWorkingSetSize', ctypes.c_size_t),
                    ('WorkingSetSize', ctypes.c_size_t), ('QuotaPeakPagedPoolUsage', ctypes.c_size_t),
                    ('QuotaPagedPoolUsage', ctypes.c_size_t), ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t),
                    ('QuotaNonPagedPoolUsage', ctypes.c_size_t), ('PagefileUsage', ctypes.c_size_t),
                    ('PeakPagefileUsage', ctypes.c_size_t)]

    k32 = ctypes.WinDLL('kernel32', use_last_error=True)
    st = MEMORYSTATUSEX()
    st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    if not k32.GlobalMemoryStatusEx(ctypes.byref(st)):
        return None, None, None, f'GlobalMemoryStatusEx 실패({ctypes.get_last_error()})'
    total, avail = st.ullTotalPhys / 2**20, st.ullAvailPhys / 2**20
    game, err = None, ''
    if pid:
        k32.OpenProcess.restype = W.HANDLE
        k32.OpenProcess.argtypes = [W.DWORD, W.BOOL, W.DWORD]
        k32.K32GetProcessMemoryInfo.argtypes = [W.HANDLE, ctypes.c_void_p, W.DWORD]
        k32.CloseHandle.argtypes = [W.HANDLE]
        h = k32.OpenProcess(0x1000, False, pid)
        if not h:
            err = f'게임 작업 집합: OpenProcess 실패({ctypes.get_last_error()})'
        else:
            try:
                pmc = PROCESS_MEMORY_COUNTERS()
                pmc.cb = ctypes.sizeof(pmc)
                if k32.K32GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
                    game = pmc.WorkingSetSize / 2**20
                else:
                    err = f'게임 작업 집합: K32GetProcessMemoryInfo 실패({ctypes.get_last_error()})'
            finally:
                k32.CloseHandle(h)
    return total, avail, game, err


def query_vram() -> tuple[list[dict], str]:
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total,memory.used',
                              '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError) as exc:
        return [], f'{type(exc).__name__}: {exc}'
    return parse_nvidia_smi(out.stdout), out.stderr.strip()[:200]


# ---------------------------------------------------------------- 실행

UNSAFE_KEYS = frozenset({'enter', 'return', 'alt'})
"""S0 스크립트가 어떤 카드에서도 보내지 않는 키. Enter는 확인 대화상자의 '예'(GTA Online 진입·종료), Alt는 GTA 캐릭터 휠."""


def safe_key(key: Optional[str], default: str) -> str:
    """카드의 키를 쓰되 비었으면 default. 위험한 키면 ValueError(입력 항목을 FAIL로 남기고 보내지 않는다)."""
    from agent.harness import keys
    k = (key or default).lower()
    if k in UNSAFE_KEYS or k in keys.RESERVED:
        raise ValueError(f'S0 스크립트는 {k} 키를 보내지 않는다')
    return k


def verdict_anticheat(names: list[str], running: Optional[set], error: str = '') -> Result:
    """카드의 build.anticheat_processes 중 떠 있는 것이 있으면 FAIL(입력을 보내지 않는다)."""
    hits = sorted(running & {n.lower() for n in names}) if running else []
    data = {'watch': names, 'running': hits}
    if not names:
        return Result('anticheat', NOT_RUN, '카드에 build.anticheat_processes가 없습니다', data)
    if running is None:
        return Result('anticheat', FAIL, f'프로세스 목록을 읽지 못했습니다({error}). 입력을 보내지 않습니다', data)
    if hits:
        return Result('anticheat', FAIL, f"안티치트 프로세스가 떠 있습니다: {', '.join(hits)}. "
                                         '입력을 보내지 않습니다(런처에서 끄고 게임을 다시 띄운다)', data)
    return Result('anticheat', PASS, f"떠 있지 않음: {', '.join(names)}", data)


def parse_tasklist(text: str) -> set:
    """`tasklist /fo csv /nh` 출력의 프로세스 이름(소문자)."""
    return {line.split('","')[0].strip().strip('"').lower() for line in text.splitlines() if line.startswith('"')}


def running_processes() -> tuple[Optional[set], str]:
    try:
        out = subprocess.run(['tasklist', '/fo', 'csv', '/nh'], capture_output=True, timeout=15)
    except (OSError, subprocess.SubprocessError) as exc:
        return None, f'{type(exc).__name__}: {exc}'
    names = parse_tasklist(out.stdout.decode('mbcs', errors='replace'))
    return (names or None), out.stderr.decode('mbcs', errors='replace').strip()[:200]


class Events:
    """emit(src, kind, data)을 모은다. 스레드 안전."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.items: list[tuple[str, str, dict]] = []

    def __call__(self, src: str, kind: str, data: Any) -> None:
        with self._lock:
            self.items.append((src, kind, dict(data or {})))

    def mark(self) -> int:
        with self._lock:
            return len(self.items)

    def since(self, start: int, kind: str) -> list[dict]:
        with self._lock:
            return [d for _, k, d in self.items[start:] if k == kind]


def save_png(image: Any, path: Path) -> None:
    if image is None:
        return
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(path)


class S0Runner:
    INPUT_ITEMS = ('input_walk', 'input_look', 'input_esc')

    def __init__(self, args: argparse.Namespace, card: Any, out: Path, say: Callable[[str], None] = print,
                 on_result: Optional[Callable[[list], None]] = None) -> None:
        self.args = args
        self.card = card
        self.out = out
        self.say = say
        self.on_result = on_result                # 결과가 생길 때마다 보고서를 다시 쓴다(중간에 죽어도 앞 결과가 남게)
        self.results: dict[str, Result] = {}
        self.hwnd = 0
        self.pid: Optional[int] = None
        self.window_ok = False                    # 창의 프로세스가 카드와 같다(입력을 보내도 되는 첫 조건)
        self.anticheat_ok = False
        self.title: Optional[str] = args.title
        self.errors: list[str] = []               # 단계에서 난 예외(보고서에 함께 쓴다)
        self._last_after = None

    def put(self, r: Result) -> None:
        self.results[r.item] = r
        self.say(f'[{r.status}] {r.item}: {r.detail}')
        if self.on_result is not None:
            try:
                self.on_result(self.ordered())
            except Exception as exc:              # noqa: BLE001  보고서 쓰기 실패로 확인을 멈추지 않는다
                self.say(f'보고서 쓰기 실패: {exc}')

    def ordered(self) -> list[Result]:
        return [self.results[i] for i in ITEMS if i in self.results]

    # ---- window, anticheat, uipi
    def check_window(self) -> None:
        from agent.harness import capture as cap
        from agent.harness.winapi import RealWinBackend
        from agent.runtime.session import _wait_window
        build = self.card.data['build']
        title = self.args.title or build['window_title']
        match = build.get('window_title_match', 'exact')
        self.hwnd = _wait_window(title, 3, match)
        win = RealWinBackend()
        by_title, candidates = bool(self.hwnd), []
        if not self.hwnd:
            listed = []
            for h in win.w.top_windows():
                ident = win.identity(h)
                listed.append((h, win.w.window_title(h), ident[1] if ident else None))
            self.hwnd, candidates = pick_by_process(listed, build['process'])
        exe, real_title, size, size_note = None, '', None, ''
        if self.hwnd:
            ident = win.identity(self.hwnd)
            if ident:
                self.pid, exe = ident[0], ident[1]
            real_title = win.w.window_title(self.hwnd)
            try:
                rect = cap.client_rect_of(self.hwnd)
                size = (rect[2] - rect[0], rect[3] - rect[1])
            except (OSError, ValueError) as exc:  # 최소화된 창은 클라이언트 영역이 비었다
                size_note = f' 클라이언트 영역을 읽지 못했습니다({exc}). 창이 최소화됐는지 본다.'
        r = verdict_window(bool(self.hwnd), exe, build['process'], real_title, size, by_title, candidates)
        r.detail += size_note
        # 입력을 보내도 되는지는 프로세스로 가린다(BattlEye 켠 실행 파일 등 다른 프로세스면 보내지 않는다)
        self.window_ok = bool(self.hwnd) and process_matches(exe, build['process'])
        if self.window_ok and not by_title:
            self.title = real_title               # agent_dry_run이 실제 제목으로 붙게 한다
        self.put(r)

    def check_anticheat(self) -> None:
        names = list(self.card.data['build'].get('anticheat_processes') or [])
        running, err = running_processes() if names else (set(), '')
        r = verdict_anticheat(names, running, err)
        self.anticheat_ok = r.status != FAIL
        self.put(r)

    def check_affinity(self) -> None:
        """--affinity를 주면 이 프로세스부터 묶는다(뒤에 띄우는 자식이 물려받게). 게임은 창이 있을 때만."""
        text = getattr(self.args, 'affinity', None)
        if not text:
            self.put(verdict_affinity(None, None, None))
            return
        mask = parse_cpu_set(text, os.cpu_count() or 1)
        own, err = set_affinity(None, mask)
        if not self.pid:
            game, err2 = None, '게임 pid를 모름'
        elif not (self.window_ok and self.anticheat_ok):
            # 안티치트가 지키는 프로세스에 쓰기 핸들을 열지 않는다(입력을 막는 것과 같은 까닭)
            game, err2 = None, '창 프로세스가 카드와 다르거나 안티치트 확인이 FAIL이라 게임은 묶지 않았다'
        else:
            game, err2 = set_affinity(self.pid, mask)
        self.put(verdict_affinity(mask, game, own, '; '.join(e for e in (err, err2) if e)))

    def check_memory(self) -> None:
        total, avail, game, err = query_memory(self.pid)
        self.put(verdict_memory(total, avail, game, err))

    def check_uipi(self) -> None:
        if not self.pid:
            self.put(Result('uipi', NOT_RUN, '게임 창을 찾지 못했습니다'))
            return
        game, err = integrity_rid(self.pid)
        own, err2 = integrity_rid(None)
        self.put(verdict_integrity(game, own, err or err2))

    # ---- capture + presentmon(같은 시간 동안)
    def check_capture_and_presentmon(self) -> None:
        if not self.hwnd:
            for item in ('capture', 'presentmon'):
                self.put(Result(item, NOT_RUN, '게임 창을 찾지 못했습니다'))
            return
        from agent.contracts import default_clock
        from agent.harness import capture as cap
        from agent.timeline.sources.presentmon import PresentMonSource
        events = Events()
        pm = PresentMonSource(self.pid, events, default_clock, session_name=f'sqa-s0-{self.pid}') if self.pid else None
        backend = ct = last = None
        stats: dict = {}
        pm_ok = False
        seconds = float(self.args.capture_seconds)
        t0 = time.perf_counter()
        try:
            pm_ok = pm.start() if pm is not None else False
            self.say(f'캡처 {seconds:.0f}초(창을 가리거나 최소화하지 마세요)...')
            backend = cap.make_backend(self.args.backend, hwnd=self.hwnd)
            ct = cap.CaptureThread(backend, fps=60, emit=events)
            t0 = time.perf_counter()
            ct.start()
            time.sleep(seconds)
        finally:
            elapsed = time.perf_counter() - t0
            try:
                if ct is not None:
                    ct.stop()
                    stats, last = ct.stats(), ct.latest()
                if backend is not None:
                    backend.close()
            finally:
                if pm is not None:
                    pm.stop()                     # ETW 세션이 남으면 다음 수집이 프레임을 잃는다
        stats['resolution'] = [int(last.image.shape[1]), int(last.image.shape[0])] if last is not None else None
        save_png(last.image if last is not None else None, self.out / 'capture_last.png')
        self.put(verdict_capture(stats, elapsed))
        missing = [d.get('reason', '') for d in events.since(0, 'perf_missing')]
        if pm is None:
            self.put(Result('presentmon', NOT_RUN, '게임 pid를 몰라 돌리지 않았습니다'))
        else:
            self.put(verdict_presentmon(pm_ok and pm.ok, pm.stats(), elapsed, missing))

    def check_vram(self) -> None:
        gpus, err = query_vram()
        self.put(verdict_vram(gpus, err))

    # ---- 입력
    def input_blocker(self) -> Optional[str]:
        """입력을 보내면 안 되는 까닭. 없으면 None."""
        if self.args.no_input:
            return '--no-input'
        if not self.window_ok:
            return '창이 없거나 창의 프로세스가 카드의 build.process와 달라 입력을 보내지 않았습니다'
        if not self.anticheat_ok:
            return '안티치트 확인이 FAIL이라 입력을 보내지 않았습니다'
        return None

    def _skip_input(self, status: str, why: str) -> None:
        for item in self.INPUT_ITEMS:
            self.put(Result(item, status, why))
        self.put(verdict_false_human([], False))

    def make_capture(self, events: 'Events'):
        from agent.harness import capture as cap
        backend = cap.make_backend(self.args.backend, hwnd=self.hwnd)
        try:
            return backend, cap.CaptureThread(backend, fps=30, emit=events)
        except Exception:
            backend.close()
            raise

    def make_input_client(self, events: 'Events'):
        from agent.contracts import default_clock
        from agent.harness.input_client import InputClient
        from agent.harness.winapi import RealWinBackend, bind
        return InputClient(bind(self.hwnd, RealWinBackend()), emit=events, clock=default_clock,
                           stop_file=str(self.out / 'stop'))

    def check_input(self) -> None:
        why = self.input_blocker()
        if why is not None:
            self._skip_input(NOT_RUN, why)
            return
        try:
            fwd = safe_key((self.card.control('forward') or {}).get('key'), 'w')
            back = safe_key((self.card.control('menu_back') or {}).get('key'), 'escape')
        except ValueError as exc:
            self._skip_input(FAIL, str(exc))
            return
        from agent.contracts import Intent

        events = Events()
        backend = ct = client = None
        ran = False
        mark0 = events.mark()
        try:
            backend, ct = self.make_capture(events)
            ct.start()
            client = self.make_input_client(events)
            client.start()
            if not client.wait_ready(10) or client.hook_status != 'ok':
                for item in self.INPUT_ITEMS:
                    self.put(Result(item, FAIL, f'입력 프로세스 준비 실패(훅 {client.hook_status}). 입력을 보내지 않았습니다'))
                return
            self.say(f'{self.args.countdown}초 뒤 게임 창을 전경으로 가져와 입력을 보냅니다. '
                     '키보드·마우스에서 손을 떼세요. 멈추려면 F8.')
            time.sleep(self.args.countdown)
            if not client.focus():
                for item in self.INPUT_ITEMS:
                    self.put(Result(item, FAIL, '게임 창을 전경으로 가져오지 못했습니다(창을 한 번 클릭해 두고 다시 실행)'))
                return
            ran = True
            time.sleep(1.0)
            mark0 = events.mark()

            def frame():
                f = ct.latest()
                return None if f is None else f.image

            def step(item: str, what: str, send: Callable[[], None], settle: float, gap: float) -> Optional[Result]:
                if client.stopped():
                    self.put(Result(item, NOT_RUN, 'F8 또는 정지 파일로 멈췄습니다'))
                    return None
                a = frame()
                time.sleep(gap)                   # 입력 없이 같은 시간 동안의 화면 차이(기준선)
                before = frame()
                base = thumb_diff(a, before)
                start = events.mark()
                send()
                time.sleep(settle)
                after = frame()
                sent = len(events.since(start, 'input_sent'))
                rejected = [d.get('reason', '') for d in events.since(start, 'input_rejected')]
                save_png(before, self.out / f'{item}_before.png')
                save_png(after, self.out / f'{item}_after.png')
                r = verdict_change(item, thumb_diff(before, after), base, sent, rejected, what)
                self._last_after = after
                self.put(r)
                return r

            step('input_walk', f'{fwd} 2초', lambda: client.send(Intent('hold', key=fwd, ms=2000, tag='s0')),
                 settle=2.4, gap=2.4)

            def look() -> None:
                for _ in range(8):
                    client.send(Intent('move', dx=60, dy=0, tag='s0'))
                    time.sleep(0.04)
            step('input_look', '마우스 오른쪽 480 단위', look, settle=0.8, gap=1.1)
            for _ in range(8):                        # 시점을 되돌린다
                client.send(Intent('move', dx=-60, dy=0, tag='s0'))
                time.sleep(0.04)
            time.sleep(0.8)

            r = step('input_esc', f'{back}로 메뉴 열기',
                     lambda: client.send(Intent('tap', key=back, ms=80, tag='s0')), settle=2.0, gap=2.0)
            # 첫 키가 나가 화면이 바뀐 것을 봤을 때만 닫는다. 아니면 두 번째 키가 오히려 메뉴를 연 채로 끝날 수 있다
            if r is not None and r.status == PASS and not client.stopped():
                opened = self._last_after
                start = events.mark()
                client.send(Intent('tap', key=back, ms=80, tag='s0'))
                time.sleep(2.5)
                closed = frame()
                save_png(closed, self.out / 'input_esc_closed.png')
                close_diff = thumb_diff(opened, closed)
                r.data['close_diff'] = close_diff
                r.data['close_sent'] = len(events.since(start, 'input_sent'))
                if close_diff is None or close_diff < CHANGE_FLOOR:
                    r.status = FAIL
                    r.detail += f'; 두 번째 {back} 뒤 화면 차이 {close_diff}: 메뉴가 닫히지 않았을 수 있다(사람이 확인)'
                else:
                    r.detail += f'; 닫기 차이 {close_diff:.3f}'
                self.put(r)
            elif r is not None:
                r.detail += f'; 두 번째 {back}는 보내지 않았다(메뉴가 열려 있으면 사람이 닫는다)'
                self.put(r)
        finally:
            try:
                if client is not None:
                    client.close()
            finally:
                if ct is not None:
                    ct.stop()
                if backend is not None:
                    backend.close()
            exc = sys.exc_info()[1]
            why = f': {type(exc).__name__}: {exc}' if exc is not None else ''
            for item in self.INPUT_ITEMS:          # 예외로 빠져나와 남지 않은 항목도 적는다
                if item not in self.results:
                    self.put(Result(item, FAIL, f'입력 확인이 중간에 끝났습니다{why}'))
            self.put(verdict_false_human(events.since(mark0, 'operator_input'), ran))
            stops = events.since(mark0, 'stop_latched')
            if stops:
                self.say(f"정지 래치: {[d.get('source') for d in stops]}")

    def check_dry_run(self) -> None:
        seconds = float(self.args.dry_run_seconds)
        if seconds <= 0:
            self.put(Result('agent_dry_run', NOT_RUN, '--dry-run-seconds 0'))
            return
        if not self.hwnd:
            self.put(Result('agent_dry_run', NOT_RUN, '게임 창을 찾지 못했습니다'))
            return
        from agent.runtime.session import SessionOptions, run_session
        self.say(f'에이전트 dry-input 세션 {seconds:.0f}초(입력 없음)...')
        try:
            summary = run_session(SessionOptions(game=self.args.game, seconds=seconds, title=self.title,
                                                 backend=self.args.backend, dry_input=True, slm=False, probe=False,
                                                 out=str(self.out / 'dry_run')))
        except Exception as exc:                  # noqa: BLE001
            self.put(verdict_dry_run(None, f'{type(exc).__name__}: {exc}'))
            return
        self.put(verdict_dry_run(summary))

    STEPS = ((('window',), 'check_window'), (('anticheat',), 'check_anticheat'), (('affinity',), 'check_affinity'),
             (('uipi',), 'check_uipi'), (('vram',), 'check_vram'),
             (('capture', 'presentmon'), 'check_capture_and_presentmon'), (('memory',), 'check_memory'),
             (INPUT_ITEMS + ('false_human',), 'check_input'), (('agent_dry_run',), 'check_dry_run'))

    def run(self) -> list[Result]:
        for items, name in self.STEPS:
            try:
                getattr(self, name)()
            except Exception as exc:              # noqa: BLE001  한 항목의 오류로 나머지 확인과 보고서를 잃지 않는다
                text = f'{name} 오류: {type(exc).__name__}: {exc}'
                self.errors.append(text)          # 이미 나온 결과는 덮지 않는다. 결과가 없는 항목만 FAIL로 채운다
                self.say(text)
                for item in items:
                    if item not in self.results:
                        self.put(Result(item, FAIL, f'오류: {type(exc).__name__}: {exc}'))
                if self.on_result is not None:
                    self.on_result(self.ordered())
        self.put(Result('waypoint', NOT_RUN, '지도·웨이포인트를 쓰지 않는다(92 §1, 배회 탐색)'))
        self.put(Result('slm_latency', NOT_RUN, '판정 실행에서 SLM을 끈다(92 §2)'))
        return self.ordered()


def _cpu_set_arg(text: str) -> str:
    """argparse에서 바로 검사한다(창 확인을 다 돈 뒤에 틀린 값을 알게 되지 않게)."""
    try:
        parse_cpu_set(text, os.cpu_count() or 1)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return text


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog='agent.spikes.s0_check', description='S0 환경 확인표(PASS/FAIL/NOT_RUN)')
    p.add_argument('--game', required=True, help='qa/games/<game>/gamecard.json')
    p.add_argument('--title', help='창 제목. 기본은 카드의 build.window_title')
    p.add_argument('--backend', default='wgc', choices=['wgc', 'dxcam', 'gdi'])
    p.add_argument('--capture-seconds', type=float, default=60.0)
    p.add_argument('--dry-run-seconds', type=float, default=60.0, help='0이면 agent_dry_run을 건너뛴다')
    p.add_argument('--countdown', type=float, default=5.0, help='입력 확인 전에 손을 뗄 시간(초)')
    p.add_argument('--no-input', action='store_true', help='입력 항목을 돌리지 않는다')
    p.add_argument('--affinity', type=_cpu_set_arg,
                   help='게임과 에이전트를 묶을 논리 CPU(예: 16-31). 주지 않으면 affinity는 NOT_RUN')
    p.add_argument('--out', help='결과 폴더. 기본은 artifacts/s0/<game>/<시각>')
    return p


def write_report(out: Path, game: str, started: str, args: argparse.Namespace, results: list,
                 errors: tuple = ()) -> str:
    doc = {'game': game, 'started': started, 'args': vars(args), 'results': [asdict(r) for r in results],
           'errors': list(errors)}
    (out / 's0.json').write_text(json.dumps(doc, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    md = render_markdown(game, results, started)
    if errors:
        md += '\n## 오류\n\n' + ''.join(f'- {e}\n' for e in errors)
    (out / 's0.md').write_text(md, encoding='utf-8')
    return md


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    from agent.harness import capture as cap
    from agent.runtime.session import PROTOTYPE_DIR, QA_DIR
    from agent.world.gamecard import GameCard
    card = GameCard.load(QA_DIR / 'games' / args.game / 'gamecard.json')
    started = datetime.now().strftime('%Y%m%d-%H%M%S')
    out = Path(args.out) if args.out else PROTOTYPE_DIR / 'artifacts' / 's0' / args.game / started
    out.mkdir(parents=True, exist_ok=True)
    cap.enable_dpi_awareness()
    runner = S0Runner(args, card, out)
    runner.on_result = lambda rs: write_report(out, args.game, started, args, rs, tuple(runner.errors))
    results = runner.run()
    md = write_report(out, args.game, started, args, results, tuple(runner.errors))
    print(md)
    print(f'결과: {out}')
    return 1 if any(r.status == FAIL for r in results) else 0


if __name__ == '__main__':
    sys.exit(main())
