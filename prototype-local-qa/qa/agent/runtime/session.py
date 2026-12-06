"""세션 실행기. 실제 캡처·입력 프로세스·타임라인·기록기·탐지기를 묶어 에이전트를 돌린다.

산출물: artifacts/sessions/<game>/<id>/ 아래 timeline.jsonl, frames/, incidents/, summary.json.
"""
from __future__ import annotations

import json
import shlex
import subprocess
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from agent.contracts import Intent, default_clock
from agent.harness import capture as cap
from agent.harness.recorder import FrameRecorder
from agent.incidents.bundle import write_bundle
from agent.incidents.pipeline import IncidentPipeline
from agent.metrics import continuity
from agent.metrics.perf import perf_report
from agent.runtime.agent import Agent
from agent.timeline.bus import TimelineBus
from agent.timeline.clock import clock_pair
from agent.timeline.store import JsonlWriter, read_events
from agent.world import prior as prior_file
from agent.world.gamecard import GameCard

QA_DIR = Path(__file__).resolve().parents[2]
HANG_CHECKS = 5
"""창이 이 횟수만큼 연속으로 응답하지 않으면 멈춘 것으로 본다(약 1초 간격)."""
PROTOTYPE_DIR = QA_DIR.parent


class NullActuator:
    """입력을 보내지 않는 Actuator. 캡처·지각·BT만 실제 창으로 확인할 때 쓴다(--dry-input)."""

    def __init__(self) -> None:
        self.count = 0

    def send(self, intent: Intent) -> bool:
        if intent.problem():
            return False
        self.count += 1
        return True

    def release_all(self) -> None:
        pass

    def stopped(self) -> bool:
        return False


@dataclass
class SessionOptions:
    game: str
    seconds: float = 60.0
    exe: Optional[str] = None
    exe_args: str = ''
    launch: bool = False              # 게임 카드의 build.launch(Steam URI 등)로 게임을 띄운 뒤 창에 붙는다. exe와 함께 쓰지 않는다
    title: Optional[str] = None
    backend: str = 'wgc'
    dry_input: bool = False
    slm: bool = True
    probe: bool = True
    world_model: bool = True
    driver: str = 'bt'                # 'bt' | 'slm_only'(비교군: SLM이 직접 행동을 고른다)
    objective: str = ''               # slm_only 구동기에 줄 목표 문장
    slm_controls: dict = field(default_factory=dict)  # slm_only 구동기에만 주는 추가 조작(행동 이름 -> 키 이름)
    label: str = ''                   # 실험에서 붙이는 이름(케이스·테스트케이스·군)
    input: Optional[str] = None       # 'os'(SendInput, 전경 필요) | 'virtual'(게임 안 수신기, 전경 불필요). None이면 게임 카드의 기본값
    input_port: Optional[int] = None  # 가상 입력 포트. exe를 직접 띄우면 빈 포트를 고른다
    input_token: Optional[str] = None
    perf: bool = True                 # 프레임 시간·CPU·메모리를 수집하고 성능 이상을 탐지한다
    task: bool = True                 # 게임의 과제 서브트리(games/<game>/trees.json)를 쓴다
    out: Optional[str] = None
    seed: int = 0
    hz: float = 10.0
    model: str = 'qwen3.5-4b'
    map_in: Optional[str] = None      # 지난 실행의 표지 파일. 주면 시작할 때 읽어 표지 기억을 미리 채운다
    map_out: Optional[str] = None     # 이번 실행이 본 표지를 끝날 때 쓸 파일
    map_key: Optional[str] = None     # 같은 맵임을 가리는 운영자 키(예: arena-seed3). map_in·map_out과 같이 준다
    nav_in: Optional[str] = None      # 지난 실행의 길 찾기 선택 기억(PlaceStore 파일). QA_NAV=1이고 카드에 mission.nav가 있을 때만 쓴다(--map-key 필요)
    nav_out: Optional[str] = None     # 이번 실행의 선택 기억을 끝날 때 쓸 파일(깨끗한 정상 종료일 때만 쓴다)
    load_save: Optional[str] = None   # 에이전트 앞에서 불러올 수동 세이브 이름(카드 save_load.name_pattern에 맞아야 한다). load_save_time과 함께 준다
    load_save_time: Optional[str] = None   # 그 세이브의 시각('YYYY-MM-DD HH:MM' 또는 화면 표기 'M/D/YY, h:mm AM|PM')
    load_save_verify_only: bool = False    # 행을 클릭하지 않고 찾아 확인만 한다(끝에서 Esc 한 번)
    extra: dict = field(default_factory=dict)


def find_window_by_prefix(prefix: str) -> int:
    """제목이 prefix로 시작하는 보이는 최상위 창. 하나일 때만 돌려준다(없거나 여럿이면 0)."""
    import ctypes
    from ctypes import wintypes
    user32 = ctypes.windll.user32
    found: list[int] = []

    @ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)
    def each(hwnd, _lparam):
        if user32.IsWindowVisible(hwnd):
            n = user32.GetWindowTextLengthW(hwnd)
            if n:
                buf = ctypes.create_unicode_buffer(n + 1)
                user32.GetWindowTextW(hwnd, buf, n + 1)
                if buf.value.startswith(prefix):
                    found.append(int(hwnd))
        return True

    user32.EnumWindows(each, 0)
    return found[0] if len(found) == 1 else 0


def _wait_window(title: str, timeout_s: float, match: str = 'exact') -> int:
    deadline = time.monotonic() + timeout_s
    while True:
        hwnd = find_window_by_prefix(title) if match == 'prefix' else cap.find_window(title)
        if hwnd or time.monotonic() >= deadline:
            return hwnd
        time.sleep(0.25)


def _window_state(hwnd: int) -> str:
    """'ok' | 'gone' | 'minimized' | 'hung'. 창이 살아 있고 보이고 응답하는지 본다."""
    import ctypes
    user32 = ctypes.windll.user32
    if not user32.IsWindow(ctypes.c_void_p(hwnd)):
        return 'gone'
    if user32.IsIconic(ctypes.c_void_p(hwnd)):
        return 'minimized'                        # 최소화된 창은 캡처가 새 프레임을 주지 않는다
    return 'hung' if user32.IsHungAppWindow(ctypes.c_void_p(hwnd)) else 'ok'


def _nudge_window(hwnd: int, timeout_ms: int = 50) -> bool:
    """창에 빈 메시지(WM_NULL)를 보내 답하는지 본다. 답하면 True. 게임 상태는 바뀌지 않는다.

    실측(11-28): 아레나(Unity 6000.3) 창은 정상으로 그리는 중에도 5초마다 응답 없음으로 표시된다. 그 상태에서
    Windows가 창을 대체 창(Ghost)으로 바꾸면 WGC가 새 화면을 주지 않는다(600초 실행에서 16~160초 구간).
    빈 메시지를 보내자 대체 창이 사라지고 캡처가 돌아왔고, 1초마다 보내는 동안에는 응답 없음 표시가 한 번도
    붙지 않았다(21초 동안 0회, 안 보낼 때 4회). 정말 멎은 창은 답하지 않으므로 hang 판정은 그대로다.
    """
    import ctypes
    from ctypes import wintypes
    send = ctypes.windll.user32.SendMessageTimeoutW
    send.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM, wintypes.UINT, wintypes.UINT,
                     ctypes.POINTER(ctypes.c_size_t)]
    send.restype = wintypes.LPARAM
    result = ctypes.c_size_t()                # 64비트에서 8바이트(PDWORD_PTR)
    return bool(send(hwnd, 0, 0, 0, 0x0002, timeout_ms, ctypes.byref(result)))   # WM_NULL, SMTO_ABORTIFHUNG


class _HangWatch:
    """창이 응답 없음으로 보고된 검사가 몇 번 이어졌는지 센다. 프레임이 계속 나오고 있으면 멎은 것으로 치지 않는다.

    실측: 게임이 60 fps로 그리고 입력에 답하는 중에도 IsHungAppWindow가 5초 넘게 참이었다(창이 뒤에 있을 때).
    놓치는 경우: 메시지 처리와 게임 논리는 멎었는데 다른 스레드가 계속 그리는 게임. 그것은 로딩 예산 쪽이 잡는다.
    """

    def __init__(self, checks: int = HANG_CHECKS) -> None:
        self._need = checks
        self._hung = 0
        self._shown = 0
        self.overruled = False                    # 프레임 근거로 응답 없음 보고를 뒤집은 적이 있다

    def check(self, state: str, shown: Optional[int]) -> bool:
        """검사 한 번. state는 'ok'|'hung', shown은 지금까지 나온 프레임 수(모르면 None). 멎었다고 볼 때 True."""
        if state == 'hung' and shown is not None and shown > self._shown:
            state = 'ok'
            self.overruled = True
        if shown is not None:
            self._shown = shown
        self._hung = self._hung + 1 if state == 'hung' else 0
        return self._hung >= self._need


class _CaptureWatch:
    """게임은 프레임을 내는데 캡처가 새 화면을 받지 못하는지 본다(약 1초마다 한 번 부른다).

    WGC는 게임이 프레임을 낼 때마다 새 이미지를 준다. 화면 내용이 그대로여도 준다(실측: 벽만 보고 선 구간이
    있는 10분 실행에서 18,070장 중 변화 없음 12~35장). 그래서 게임이 그리는 동안 새 이미지가 몇 초째 없으면
    캡처가 멎은 것이다. 프레임 수는 파이프로 0.4~1.8초씩 묶여 오므로 SPAN_S초 구간으로 본다.
    성능 수집이 없으면(shown이 None) 판단하지 않는다.
    """
    SPAN_S = 4

    def __init__(self) -> None:
        self._grabbed: list = []
        self._shown: list = []
        self.lost = False

    def check(self, grabbed: Optional[int], shown: Optional[int]) -> bool:
        if grabbed is None or shown is None:
            self._grabbed, self._shown = [], []
            return self.lost
        self._grabbed = (self._grabbed + [grabbed])[-(self.SPAN_S + 1):]
        self._shown = (self._shown + [shown])[-(self.SPAN_S + 1):]
        if self.lost:
            if grabbed > self._grabbed[0]:        # 새 화면이 다시 온다
                self.lost = False
        elif len(self._grabbed) > self.SPAN_S and grabbed == self._grabbed[0] and shown > self._shown[0]:
            self.lost = True
        return self.lost


def _frames_shown(perf_sources) -> Optional[int]:
    """성능 수집기가 지금까지 본 프레임 수. 프레임 수를 주는 수집기가 없으면 None."""
    for src in perf_sources:
        stats = getattr(src, 'stats', None)
        if stats is None:
            continue
        try:
            frames = stats().get('frames')
        except Exception:                         # noqa: BLE001
            continue
        if isinstance(frames, int):
            return frames
    return None


def _free_port() -> int:
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


STILL_ACTIVE = 259
"""GetExitCodeProcess가 아직 살아 있는 프로세스에 주는 값."""
EXIT_WAIT_S = 5.0
"""창이 사라진 뒤 게임 프로세스가 끝나기를 기다리는 초. 창을 먼저 닫고 정리하는 게임이 있다."""


def end_reason_for_exit(code: Optional[int]) -> str:
    """게임 창이 사라졌을 때의 종료 사유. code는 게임 프로세스의 종료 코드.

    0이 아닌 종료 코드는 crash(예외 코드 0xC0000005 등). 0, 모름(None), 아직 살아 있음(STILL_ACTIVE)은 game_exit다.
    """
    return 'crash' if code not in (None, 0, STILL_ACTIVE) else 'game_exit'


class _Kernel32Process:
    """OpenProcess·WaitForSingleObject·GetExitCodeProcess·CloseHandle을 ctypes로 부른다."""

    def __init__(self) -> None:
        import ctypes
        from ctypes import wintypes
        self._c = ctypes
        k = ctypes.WinDLL('kernel32', use_last_error=True)
        k.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        k.OpenProcess.restype = wintypes.HANDLE
        k.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        k.WaitForSingleObject.restype = wintypes.DWORD
        k.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        k.GetExitCodeProcess.restype = wintypes.BOOL
        k.CloseHandle.argtypes = [wintypes.HANDLE]
        k.CloseHandle.restype = wintypes.BOOL
        self._k = k
        self._dword = wintypes.DWORD

    def open(self, pid: int) -> Optional[int]:
        # PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE: 관리자 권한으로 도는 게임에도 대개 열린다
        return self._k.OpenProcess(0x1000 | 0x00100000, False, pid) or None

    def wait(self, handle: int, ms: int) -> None:
        self._k.WaitForSingleObject(handle, ms)

    def exit_code(self, handle: int) -> Optional[int]:
        code = self._dword()
        return int(code.value) if self._k.GetExitCodeProcess(handle, self._c.byref(code)) else None

    def close(self, handle: int) -> None:
        self._k.CloseHandle(handle)


class GameProcess:
    """붙은 게임 프로세스의 핸들. 창을 찾자마자 그 창의 pid로 연다(나중에 열면 pid가 재사용됐을 수 있다).

    런처로 띄웠거나 이미 떠 있던 게임은 우리 자식이 아니라 Popen.poll()로 종료 코드를 알 수 없다.
    핸들을 쥐고 있으면 프로세스가 끝난 뒤에도 종료 코드를 읽을 수 있다. 열지 못하면 opened가 False다.
    """

    def __init__(self, pid: int, api: Any = None) -> None:
        self.pid = pid
        self._api = api if api is not None else _Kernel32Process()
        self._lock = threading.Lock()             # 감시 스레드가 기다리는 중에 핸들을 닫지 않는다
        self._handle = self._api.open(pid)
        self.opened = self._handle is not None

    def exit_code(self, wait_s: float = 0.0) -> Optional[int]:
        """종료 코드. wait_s까지 끝나기를 기다린다. 아직 살아 있으면 STILL_ACTIVE, 핸들이 없거나 못 읽으면 None."""
        with self._lock:
            handle = self._handle
            if handle is None:
                return None
            if wait_s > 0:
                self._api.wait(handle, int(wait_s * 1000))
            return self._api.exit_code(handle)

    def close(self) -> None:
        with self._lock:
            if self._handle is not None:
                self._api.close(self._handle)
                self._handle = None


def gone_verdict(game_proc: Optional[GameProcess], process: Any,
                 wait_s: float = EXIT_WAIT_S) -> tuple[Optional[int], str, Optional[str]]:
    """게임 창이 사라졌을 때 (종료 코드, 종료 사유, 남길 메모 또는 None).

    창 주인 프로세스의 핸들이 있으면 그 종료 코드를, 없으면 우리가 띄운 프로세스(--exe)의 poll()을 본다.
    """
    code = game_proc.exit_code(wait_s) if game_proc is not None else None
    if code is None and process is not None:
        code = process.poll()
    note = (f'게임 창이 사라졌지만 프로세스가 {wait_s:g}초 뒤에도 살아 있습니다'
            if code == STILL_ACTIVE else None)
    return code, end_reason_for_exit(code), note


def _open_game_process(hwnd: int, notes: list) -> Optional[GameProcess]:
    """창 주인 프로세스의 핸들. 못 열면 까닭을 notes에 적고 None(종료 사유는 예전처럼 판정한다)."""
    try:
        from agent.harness.winapi import Win32
        pid = Win32().window_pid(hwnd)            # 관리자 권한 게임도 pid는 읽힌다(identity는 exe 경로까지 읽어야 한다)
        if not pid:
            notes.append('game_process: 창의 프로세스를 알지 못해 종료 코드를 볼 수 없습니다')
            return None
        proc = GameProcess(pid)
    except Exception as exc:                      # noqa: BLE001
        notes.append(f'game_process: {type(exc).__name__}: {exc}')
        return None
    if not proc.opened:
        notes.append(f'game_process: pid {proc.pid}의 핸들을 열지 못해 종료 코드를 볼 수 없습니다')
        return None
    return proc


def _launch(target: str) -> None:
    """카드의 build.launch를 셸로 연다(steam:// 같은 URI나 실행 파일 경로). 띄운 프로세스는 우리 것이 아니다."""
    import os
    os.startfile(target)                          # noqa: S606  카드에 적힌 값만 연다


def _render_r0(out: Path, notes: list) -> Optional[dict]:
    """세션 끝 R0 보고서. 실패해도 세션 결과는 그대로이고 까닭만 notes에 남긴다."""
    try:
        from agent.report import render_session
    except Exception as exc:                      # noqa: BLE001  보고서 모듈이 아직 없거나 깨졌다
        notes.append(f'r0: 보고서 모듈을 불러오지 못했습니다: {type(exc).__name__}: {exc}')
        return None
    try:
        result = render_session(out)
        errors = result.get('errors') if isinstance(result, dict) else None
        if errors:
            errors = list(errors)
            notes.append(f'r0: 보고서 오류 {len(errors)}건: {errors[0]}')
        json.dumps(result, default=str)           # summary에 넣을 수 있는지(키가 문자열이 아니면 여기서 실패)
    except Exception as exc:                      # noqa: BLE001
        notes.append(f'r0: 보고서를 만들지 못했습니다: {type(exc).__name__}: {exc}')
        return None
    return result


def _wait_window_of(pid: int, timeout_s: float) -> int:
    """그 프로세스의 창. 같은 게임을 여러 개 띄우면 제목이 같으므로 pid로 찾는다."""
    from agent.harness.winapi import find_window_by_pid
    deadline = time.monotonic() + timeout_s
    while True:
        hwnd = find_window_by_pid(pid)
        if hwnd or time.monotonic() >= deadline:
            return hwnd or 0
        time.sleep(0.25)


def _make_backend(name: str, hwnd: int, timeout_s: float):
    """캡처 백엔드를 만든다. 갓 뜬 창은 아직 캡처 대상이 못 될 수 있어 잠깐 다시 시도한다."""
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            cap.client_rect_of(hwnd)              # 창이 그려질 준비가 됐는지
            return cap.make_backend(name, hwnd=hwnd)
        except Exception:                         # noqa: BLE001
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.5)


def _strategy_runner(card, opt, bus, emit, notes: list):
    """카드의 mission.strategy가 켜져 있으면 전략 전환 실행기. --slm이 아니면 모델 없이 규칙 대안만 쓴다. 꺼져 있으면 None."""
    from agent.runtime.mission_strategy import build_strategy, strategy_clause
    clause = strategy_clause(card)
    if clause is None:
        return None
    client = None
    if opt.slm:
        from agent.slm.client import LmStudioClient
        client = LmStudioClient(model=opt.model, timeout_s=clause.get('deadline_ms', 15000) / 1000)
    runner = build_strategy(card, bus.subscribe, client, emit)
    if runner is None:
        notes.append('strategy: 켜진 절이지만 덮은 카드가 검증을 통과한 옵션이 없어 전략 전환 없이 돕니다')
    return runner


def _load_prior(map_in: Optional[str], map_key: Optional[str], game: str, notes: list) -> Optional[dict]:
    """지난 실행의 표지 문서. 주지 않았으면 None(조용히). 못 읽으면 까닭을 notes에 적고 None."""
    if map_in is None:
        return None
    if not map_key:
        notes.append('prior: map_key가 없어 지도 없이 돕니다')
        return None
    try:
        return prior_file.load(map_in, game, map_key)
    except ValueError as exc:
        notes.append(f'prior: 불러오지 못해 지도 없이 돕니다: {exc}')
        return None


def _load_nav_memory(opt: 'SessionOptions', card: Any, notes: list) -> Any:
    """길 찾기 선택기(Navigator)의 실행 사이 기억. QA_NAV가 꺼졌거나 구동기가 bt가 아니면 None.
    map_key가 없으면 None(실행 안 학습만). nav_in 파일이 없으면 새로 만들고, 있는데 깨졌으면 ValueError를 그대로 올린다:
    게임에 붙기 전에 세션 시작 실패(end_reason error)로 끝나, 깨진 기억으로 조용히 도는 일이 없다."""
    from agent.runtime.nav_wiring import nav_enabled
    if opt.driver != 'bt' or not nav_enabled(card):
        if opt.nav_in or opt.nav_out:
            notes.append('nav: QA_NAV가 꺼졌거나 카드에 mission.nav가 없어 --nav-in/--nav-out을 쓰지 않았습니다')
        return None
    if not opt.map_key:
        notes.append('nav: map_key가 없어 실행 사이 기억 없이(실행 안 학습만) 돕니다')
        return None
    from agent.runtime.navigator import NavParams
    from agent.world.place_memory import PlaceStore
    weights = NavParams.from_spec(card.mission()['nav']).weights      # 카드 mission.nav.reward: 한 곳에서 정한다
    if opt.nav_in and Path(opt.nav_in).exists():
        store = PlaceStore.load(opt.nav_in, card.game, opt.map_key, weights)
        store.nav_loaded = True
        return store
    if opt.nav_in:
        notes.append(f'nav: {opt.nav_in} 파일이 없어 새 기억으로 시작합니다')
    store = PlaceStore(card.game, opt.map_key, None, weights)
    store.nav_loaded = False                          # 시작 때 파일에서 불러왔는가(저장 뒤 파일 유무로 판단하지 않는다)
    return store


_NAV_SAVE_REASONS = ('done',)      # 계획된 종료(시간 만료)만. stopped(F8 비상 정지·입력 프로세스 유실)·interrupted·game_exit는 저장하지 않는다


def _save_nav(opt: 'SessionOptions', memory: Any, reason: str, events: list, capture_stats: dict, notes: list,
              agent_report: Optional[dict]) -> None:
    """계획된 종료(end_reason done)일 때만 선택 기억을 저장한다. 사람 입력(operator_input·intervention_mark)이 섞였거나,
    done이 아닌 모든 끝 사유(stopped·interrupted·game_exit·error·crash 등)이거나, stop_latched 사건(F8·입력 프로세스 유실)이 있거나,
    캡처가 무효(받은 프레임 0.9 미만)이면 저장하지 않고 notes와 summary.agent.nav.store.why_not_saved에 까닭을 남긴다."""
    nav = (agent_report or {}).get('nav')
    if nav is None:
        return
    why = None
    if memory is None:
        why = 'no_memory'
    elif not opt.nav_out:
        why = 'no_nav_out'
    elif reason not in _NAV_SAVE_REASONS:
        why = f'end_reason:{reason}'
    elif capture_stats.get('frames') and capture_stats.get('grabbed', 0) / capture_stats['frames'] < 0.9:
        why = 'capture_invalid'
    elif any(ev.get('kind') == 'stop_latched' for ev in events):
        why = 'stop_latched'                          # F8·입력 프로세스 유실은 끝 사유가 stopped라도 사건으로 한 번 더 막는다
    elif any(ev.get('kind') in ('operator_input', 'intervention_mark') for ev in events):
        why = 'operator_input'
    saved = False
    if why is None:
        try:
            Path(opt.nav_out).parent.mkdir(parents=True, exist_ok=True)
            memory.save(opt.nav_out)
            saved = True
        except Exception as exc:                      # noqa: BLE001  저장이 틀려도 summary는 남긴다
            why = f'save_failed:{type(exc).__name__}: {exc}'
    if why is not None and memory is not None and opt.nav_out:
        notes.append(f'nav: 선택 기억을 저장하지 않았습니다({why})')
    nav['store'] = {'key': opt.map_key, 'in': opt.nav_in, 'out': opt.nav_out, 'loaded': bool(getattr(memory, 'nav_loaded', False)),
                    'saved': saved, 'why_not_saved': why}


def _note_unused_prior(doc: Optional[dict], agent_prior: Optional[dict], notes: list) -> None:
    """표지 파일을 읽었는데 에이전트가 채운 표지가 없으면 notes에 적는다."""
    if doc is not None and agent_prior is None:
        notes.append('prior: 표지 파일을 읽었지만 채운 표지가 없습니다(카드에 없는 종류이거나 표지 기억이 없는 구성)')


def _prior_summary(opt: 'SessionOptions', agent: Any, saved: bool) -> dict:
    """summary의 prior 블록. 채점 도구 agent.eval.prior_eval이 이 키(key, in, out, loaded, saved)로 쌍의 유효성을 가린다.
    키를 바꾸면 그쪽도 바꾼다."""
    return {'key': opt.map_key, 'in': opt.map_in, 'out': opt.map_out,
            'loaded': getattr(agent, 'prior', None) is not None, 'saved': saved}


def _save_prior(map_out: Optional[str], map_key: Optional[str], game: str, source: str,
                agent_report: Optional[dict], capture_stats: dict, notes: list) -> bool:
    """이번 실행이 실제로 본 표지(episodes >= 1)만 파일로 남긴다. 남겼으면 True, 건너뛰면 까닭을 notes에 적고 False.

    실행 중의 마지막 위치가 아니라 첫 에피소드에서 가장 가까이 본 위치(x0, z0)를 남긴다(실행 후반의 표류가 섞이지 않게).
    x0, z0가 없거나 유한한 수가 아닌 표지는 건너뛴다. 근거: artifacts/task/m5pre/prior-estimators.txt
    """
    if map_out is None:
        return False
    if not map_key:
        notes.append('prior: map_key가 없어 표지를 저장하지 않았습니다')
        return False
    marks = (agent_report or {}).get('landmarks')
    if marks is None:
        notes.append('prior: 표지 기억이 없어 표지를 저장하지 않았습니다')
        return False
    if capture_stats.get('frames') and capture_stats.get('grabbed', 0) / capture_stats['frames'] < 0.9:
        notes.append('prior: 캡처가 무효라 표지를 저장하지 않았습니다')
        return False
    def finite(n: Any) -> bool:
        return isinstance(n, (int, float)) and not isinstance(n, bool) and abs(n) < float('inf')   # nan은 비교가 거짓

    seen = {k: {'x': v['x0'], 'z': v['z0'], 'frames': v['frames']}
            for k, v in (marks.get('memory') or {}).items()
            if v['episodes'] >= 1 and finite(v.get('x0')) and finite(v.get('z0'))}
    if not seen:
        notes.append('prior: 이번 실행에서 본 표지가 없어 저장하지 않았습니다')
        return False
    try:
        path = Path(map_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        prior_file.save(prior_file.snapshot(game, map_key, seen, source), path)
    except OSError as exc:
        notes.append(f'prior: 저장하지 못했습니다: {exc}')
        return False
    return True


LOAD_SAVE_FIRST_FRAME_S = 3.0
"""세이브 불러오기 사전 단계가 첫 프레임을 기다리는 최대 초. 그 뒤에도 없으면 run_load_save가 frame_stale로 끝낸다."""
_LOAD_SAVE_INPUT_EVENTS = frozenset({'operator_input', 'input_rejected', 'stop_latched', 'heartbeat_lost'})


def _load_save_setup(opt: 'SessionOptions', card: Any) -> Optional[tuple]:
    """꺼짐(load_save 세 값이 모두 없음)이면 None, 아니면 (요청, spec, reader). 인자가 틀리면 ValueError:
    게임에 붙기 전에 세션 시작 실패(end_reason error)로 끝난다."""
    if opt.load_save is None and opt.load_save_time is None and not opt.load_save_verify_only:
        return None
    from agent.runtime import load_save_reader
    spec = card.save_load()
    req = load_save_reader.build_request(spec, opt.load_save, opt.load_save_time, opt.load_save_verify_only)
    return req, spec, load_save_reader.build_reader(card, spec)


def _load_save_stage(spec: dict, req: Any, reader: Any, *, capture: Any, classifier: Any, actuator: Any, bus: Any,
                     emit: Any, clock: Any, stop: threading.Event, dry: bool, sleep: Any = time.sleep) -> Any:
    """watcher 시작 뒤 agent.run 앞의 세이브 불러오기 사전 단계(BT 밖). 입력은 에이전트에 넘기는 것과 같은 입력 프로세스 통로(actuator)를
    거치고(F8·사람 입력 감지를 받는다), TrackingActuator로 의도 사건이 timeline에 남는다. dry면 입력 의도 0으로 읽기만 한다."""
    from agent.perception import signals as sg
    from agent.runtime import load_save, load_save_reader
    from agent.runtime.monitors import TrackingActuator

    def classify(image):
        return classifier.predict(image, {'dark': sg.darkness(sg.thumbnail(image)), 'letterbox': sg.letterbox(image)})

    def stage_emit(kind: str, data: dict) -> None:
        emit('load_save', kind, data)

    sub = None if dry else bus.subscribe('load_save', maxsize=256, kinds=_LOAD_SAVE_INPUT_EVENTS)
    try:
        deadline = time.monotonic() + LOAD_SAVE_FIRST_FRAME_S
        while capture.latest() is None and not stop.is_set() and time.monotonic() < deadline:
            sleep(0.05)
        if dry:
            return load_save_reader.dry_check(spec, req, source=capture, classify=classify, reader=reader,
                                              emit=stage_emit, clock=clock, sleep=sleep, stop=stop.is_set)
        return load_save.run_load_save(spec, req, source=capture, classify=classify, reader=reader,
                                       actuator=TrackingActuator(actuator, emit, clock),
                                       input_events=lambda: [ev['kind'] for ev in sub.drain()],
                                       emit=stage_emit, clock=clock, sleep=sleep, stop=stop.is_set)
    finally:
        if sub is not None:
            # timeline/bus.py에 구독 하나만 닫는 공개 경로가 없다(TimelineBus.close는 모든 구독을 닫고 Subscription에는 읽기 전용 closed뿐).
            # 다른 구독(incidents 등)을 건드리지 않으려고 Subscription._close를 쓴다: 닫힌 구독은 사건을 더 받지 않는다(_put이 버린다).
            # bus.py에 공개 close/unsubscribe가 생기면 그것으로 바꾼다.
            sub._close()


def _load_save_after(events: list) -> Optional[int]:
    """load_save_end 뒤 첫 gameplay 확정(belief_change의 state_class gameplay)까지 걸린 ms. 에이전트가 그 사이에 못 정했으면 None."""
    end_ns = None
    for ev in events:
        if ev['kind'] == 'load_save_end':
            end_ns = ev['t_ns']
        elif end_ns is not None and ev['kind'] == 'belief_change' and (ev.get('data') or {}).get('state_class') == 'gameplay':
            return int((ev['t_ns'] - end_ns) // 1_000_000)
    return None


def _load_save_block(opt: 'SessionOptions', req: Any, result: Any, events: list, watch_reason: Optional[str]) -> dict:
    """summary.load_save. result가 None이면 사전 단계가 결과를 못 낸 것(중단·예외).
    loaded면 after에 load_save_end 뒤 첫 gameplay까지 ms(못 정했으면 None)와 reached_gameplay(그 gameplay 확정이 있었는가)를 함께 남긴다.
    result.blocked_click이 있으면(클릭 직전 재확인이 막은 menu|row) blocked_before_click=True와 blocked_click을 남기고, 없으면(None) 두 키 모두 넣지 않는다."""
    block: dict = {'name': req.name, 'time': opt.load_save_time, 'when': list(req.when),
                   'verify_only': req.verify_only, 'dry_input': opt.dry_input}
    if result is None:
        block.update(result='failed', reason='no_result')
        return block
    block.update(result=result.result, reason=result.reason, phase=result.phase, start_state=result.start_state,
                 matched=result.matched, counts=result.counts, read=result.read, elapsed_ms=result.elapsed_ms)
    if result.result == 'loaded':
        block['after'] = _load_save_after(events)
        block['reached_gameplay'] = block['after'] is not None
    blocked_click = getattr(result, 'blocked_click', None)
    if blocked_click is not None:                     # 클릭 직전 재확인이 막았다: 클릭은 나가지 않았다(counts.mouse_left에 안 센다)
        block.update(blocked_before_click=True, blocked_click=blocked_click)
    if watch_reason:
        block['watch_reason'] = watch_reason          # 감시 스레드가 먼저 정한 끝 사유(창 소실·최소화·멈춤 등)
    return block


def run_session(opt: SessionOptions) -> dict:
    card_path = QA_DIR / 'games' / opt.game / 'gamecard.json'
    card = GameCard.load(card_path)
    session_id = datetime.now().strftime('%Y%m%d-%H%M%S')
    out = Path(opt.out) if opt.out else PROTOTYPE_DIR / 'artifacts' / 'sessions' / opt.game / session_id
    out.mkdir(parents=True, exist_ok=True)

    cap.enable_dpi_awareness()
    clock = default_clock
    bus = TimelineBus(session_id, clock)
    writer = JsonlWriter(str(out / 'timeline.jsonl'), bus.subscribe('writer', maxsize=200_000))
    writer.start()
    emit = bus.emit
    # 실시간 탐지기는 첫 사건(session_start)부터 받아야 한다. 기록 재생(incidents/replay.py)은 타임라인 전체를 읽으므로,
    # 늦게 구독하면 실행 중의 후보와 재생의 후보가 어긋난다
    from agent.incidents.detectors import default_detectors
    from agent.incidents.perf_detectors import default_perf_detectors
    detectors = default_detectors(card.position_stuck()) + (default_perf_detectors() if opt.perf else [])
    pipeline = IncidentPipeline(emit, detectors=detectors)
    incident_sub = bus.subscribe('incidents', maxsize=200_000)
    incidents_stop = threading.Event()
    incident_thread = threading.Thread(target=pipeline.run, args=(incident_sub, incidents_stop),
                                       name='incidents', daemon=True)
    incident_thread.start()
    input_mode = None
    try:
        input_mode = card.resolve_input(opt.input)
    except ValueError:
        pass                                  # 아래 try 안에서 같은 오류로 세션을 끝낸다
    emit('session', 'session_start', {'game': opt.game, 'input': input_mode,
                                      'started_utc': datetime.now(timezone.utc).isoformat()})
    emit('session', 'clock_pair', clock_pair(clock))

    process = None
    game_proc: Optional[GameProcess] = None
    exit_code: Optional[int] = None
    watcher: Optional[threading.Thread] = None
    backend = capture = recorder = advisor = actuator = strategy_runner = None
    perf_sources: list = []
    stop = threading.Event()
    reason = 'done'
    agent = None
    notes: list[str] = []
    nav_memory_early = None
    load_save_setup = None                        # (요청, spec, reader). 꺼져 있으면 None이고 사전 단계 코드는 아예 안 탄다
    ls_result = None
    ls_end_reason: Optional[str] = None           # 사전 단계가 정한 끝 사유(load_save_failed·load_save_verified). 없으면 에이전트가 돈 것
    ls_watch_reason: Optional[str] = None
    ls_skipped_run = False                        # 사전 단계가 loaded가 아니어서 agent.run을 부르지 않았다
    try:
        nav_memory_early = _load_nav_memory(opt, card, notes)     # 게임에 붙기 전: 깨진 기억이면 여기서 세션 시작 실패
        load_save_setup = _load_save_setup(opt, card)             # 게임에 붙기 전: 인자·카드가 틀리면 여기서 세션 시작 실패
        classifier = None
        if opt.driver != 'slm_only':
            # 카드가 kNN을 지정하면 규칙 → kNN 체인이다. 템플릿·kNN 자료가 틀리면 게임을 띄우기 전에 error로 끝낸다
            from agent.perception.classifier import build_classifier
            classifier = build_classifier(card)
            notes.append(f'classifier: {classifier.describe()}')
        title = opt.title or card.data['build']['window_title']
        input_mode = card.resolve_input(opt.input)       # 게임 카드가 허용한 모드만
        virtual = input_mode == 'virtual'
        port, token = opt.input_port, opt.input_token
        exe_args = shlex.split(opt.exe_args, posix=False)
        if virtual and opt.exe and port is None:
            import secrets
            port, token = _free_port(), secrets.token_hex(8)
            exe_args += card.virtual_args(port, token)
        if virtual and (port is None or not token):
            raise RuntimeError('가상 입력에는 포트와 토큰이 필요합니다(--input-port, --input-token)')
        if opt.exe and opt.launch:
            raise RuntimeError('--exe와 --launch는 함께 쓸 수 없습니다')
        if opt.exe:
            process = subprocess.Popen([opt.exe, *exe_args])
        elif opt.launch:
            target = card.launch()
            if not target:
                raise RuntimeError('게임 카드에 build.launch가 없어 게임을 띄울 수 없습니다')
            _launch(target)
            notes.append(f'launch: {target}')
        started = bool(opt.exe or opt.launch)     # 우리가 띄웠으면 창이 뜰 때까지 기다린다
        wait_s = card.window_wait_s()
        match = card.data['build'].get('window_title_match', 'exact')
        hwnd = _wait_window_of(process.pid, wait_s) if process is not None else 0
        if not hwnd:                          # 런처가 띄운 게임이거나 이미 떠 있는 창
            hwnd = _wait_window(title, wait_s if started else 3, match)
        if not hwnd:
            raise RuntimeError(f'게임 창을 찾지 못했습니다: {title!r}')
        game_proc = _open_game_process(hwnd, notes)   # 창을 찾자마자 연다. 비정상 종료를 가르는 데 쓴다

        backend = _make_backend(opt.backend, hwnd, 15 if started else 2)
        if opt.perf:
            # 성능은 게임 프로세스 단위로 잰다. 수집에 실패해도 세션은 계속하고 perf_missing으로 남는다
            from agent.harness.winapi import RealWinBackend as _Win
            from agent.timeline.sources.presentmon import PresentMonSource
            from agent.timeline.sources.sysmon import SysmonSource
            ident = _Win().identity(hwnd)
            game_pid = ident[0] if ident else (process.pid if process is not None else None)
            if game_pid:
                perf_sources = [PresentMonSource(game_pid, emit, clock, session_name=f'sqa-{game_pid}'),
                                SysmonSource(game_pid, emit, clock)]
                for src in perf_sources:
                    src.start()
        capture = cap.CaptureThread(backend, clock=clock, emit=emit)
        capture.start()

        if opt.dry_input:
            actuator = NullActuator()
            notes.append('dry-input: 입력을 보내지 않았습니다')
        elif virtual:
            from agent.harness.virtual_input import VirtualInputClient
            actuator = VirtualInputClient(port, token, emit=emit, clock=clock,
                                          stop_file=str(out / 'stop'), session=session_id)
            actuator.start()
            if not actuator.wait_ready(15):
                raise RuntimeError('게임의 가상 입력 수신기에 연결하지 못했습니다')
            notes.append(f'input: virtual port {port} -> {actuator.ready_info}')
        else:
            from agent.harness.input_client import InputClient
            from agent.harness.winapi import RealWinBackend, bind
            target = bind(hwnd, RealWinBackend())
            actuator = InputClient(target, emit=emit, clock=clock, stop_file=str(out / 'stop'))
            actuator.start()
            if not actuator.wait_ready(10):
                raise RuntimeError('입력 프로세스가 준비되지 않았습니다')
            notes.append(f'hook: {actuator.hook_status}')
            if actuator.hook_status != 'ok':
                # 훅이 없으면 사람의 입력을 알아채지 못한다. 그 상태로는 입력을 보내지 않는다.
                raise RuntimeError(f'키보드·마우스 훅을 걸지 못했습니다({actuator.hook_status}). 입력을 보내지 않고 끝냅니다')
            if not actuator.focus():
                raise RuntimeError('게임 창을 전경으로 가져오지 못했습니다. 창을 클릭한 뒤 다시 실행하세요')

        recorder = FrameRecorder(capture, out, clock=clock, emit=emit)
        recorder.start()

        if opt.slm:
            from agent.slm.advisor import Advisor
            from agent.slm.client import LmStudioClient
            advisor = Advisor(LmStudioClient(model=opt.model), clock=clock, emit=emit)

        if opt.driver == 'slm_only':
            from agent.runtime.slm_only import SlmOnlyAgent
            agent = SlmOnlyAgent(card, capture, actuator, clock=clock, emit=emit,
                                 model=opt.model, hz=opt.hz,
                                 objective=opt.objective, extra_controls=opt.slm_controls)
        elif opt.driver == 'route_slm':
            import functools
            from agent.perception.minimap_route import RouteParams, detect_route
            from agent.runtime.route_slm import RouteSlmAgent
            route_spec = card.minimap_route()
            if route_spec is None:
                raise RuntimeError('route_slm 구동기에는 카드의 perception.minimap_route가 필요합니다')
            agent = RouteSlmAgent(card, capture, actuator, clock=clock, emit=emit, advisor=advisor,
                                  hz=opt.hz, objective=opt.objective, extra_controls=opt.slm_controls,
                                  detector=functools.partial(detect_route, params=RouteParams.from_spec(route_spec)))
        else:
            trees_path = QA_DIR / 'games' / opt.game / 'trees.json'
            game_trees = json.loads(trees_path.read_text(encoding='utf-8')) \
                if opt.task and trees_path.exists() else {}
            prior = _load_prior(opt.map_in, opt.map_key, card.game, notes)
            strategy_runner = _strategy_runner(card, opt, bus, emit, notes)
            agent = Agent(card, capture, actuator, clock=clock, emit=emit, advisor=advisor, classifier=classifier,
                          probe=opt.probe, hz=opt.hz, seed=opt.seed, world_model=opt.world_model,
                          extra_library=game_trees.get('library'), task_subtrees=game_trees.get('tasks'),
                          goal=game_trees.get('default_goal'), prior=prior, strategy=strategy_runner,
                          nav_memory=nav_memory_early)
            _note_unused_prior(prior, agent.prior, notes)

        def watch() -> None:
            nonlocal reason, exit_code
            hang = _HangWatch()
            blind = _CaptureWatch()
            noted = blind_noted = False
            checks = 0
            while not stop.wait(0.2):
                checks += 1
                if actuator.stopped():
                    reason = 'stopped'
                    stop.set()
                elif agent.forbidden_entered:
                    reason = 'forbidden'          # 금지 상태(온라인 모드 등)에 들어가면 세션을 멈춘다
                    stop.set()
                elif checks % 5 == 0:             # 약 1초마다 창이 살아 있고 응답하는지 본다
                    state = _window_state(hwnd)
                    if state == 'gone':
                        # 런처는 게임을 띄우고 0으로 끝난다. 그래서 창을 보고, 종료 코드는 창 주인 프로세스의 핸들에서 읽는다
                        exit_code, reason, note = gone_verdict(game_proc, process)
                        if note:
                            notes.append(note)
                        stop.set()
                    elif state == 'minimized':
                        # 실측: 창이 최소화되자 캡처가 마지막 화면만 되풀이해 줬고, 에이전트는 눈먼 줄 모른 채
                        # 10분을 돌았다(프레임 18,070장 중 새 것 242장). 그런 기록은 쓸 수 없으니 세션을 끝낸다
                        reason = 'minimized'
                        stop.set()
                    elif hang.check(state, _frames_shown(perf_sources)):
                        reason = 'hang'
                        stop.set()
                    else:
                        _nudge_window(hwnd)       # 응답 없음 표시와 대체 창을 막는다(_nudge_window의 실측)
                    if hang.overruled and not noted:
                        noted = True
                        notes.append('창이 응답 없음으로 보고됐지만 프레임이 계속 나와 멎은 것으로 보지 않았습니다')
                    lost = blind.check(capture.stats().get('grabbed'), _frames_shown(perf_sources))
                    # 멎었으면 낡은 화면을 새것처럼 넘기지 않게 한다. 프레임이 낡아 에이전트가 눈먼 상태로 가서
                    # 키를 놓고(캡처 스레드가 capture_stale을 낸다), 새 화면이 다시 오면 이어 간다
                    capture.reissue = not lost
                    if lost and not blind_noted:
                        blind_noted = True
                        notes.append('게임은 프레임을 내는데 캡처가 새 화면을 받지 못한 구간이 있습니다'
                                     '(창이 응답 없음 대체 창으로 바뀌었거나, 다른 가상 데스크톱에 있거나, '
                                     '전체 화면 앱이 앞에 있을 때 생깁니다)')

        watcher = threading.Thread(target=watch, name='session-watch', daemon=True)
        watcher.start()
        try:
            if load_save_setup is not None:
                from agent.perception.classifier import build_classifier
                ls_req, ls_spec, ls_reader = load_save_setup
                ls_result = _load_save_stage(ls_spec, ls_req, ls_reader, capture=capture,
                                             classifier=classifier or build_classifier(card),   # slm_only 구동기는 분류기가 없다
                                             actuator=actuator, bus=bus, emit=emit, clock=clock, stop=stop,
                                             dry=opt.dry_input)
                if ls_result.result != 'loaded':
                    ls_skipped_run = True
                    ls_end_reason = {'verified': 'load_save_verified', 'stopped': 'stopped'}.get(ls_result.result, 'load_save_failed')
            if not ls_skipped_run:
                agent.run(stop, opt.seconds)
        except KeyboardInterrupt:
            reason = 'interrupted'
    except Exception as exc:                      # noqa: BLE001  세션 준비·실행 실패도 기록으로 남긴다
        reason = f'error: {type(exc).__name__}: {exc}'
    finally:
        stop.set()
        # 감시 스레드가 창이 사라진 뒤 종료 코드를 기다리는 중일 수 있다. 끝날 때까지 기다려야 종료 사유가
        # session_end보다 늦게 바뀌지 않고, 쓰고 있는 프로세스 핸들을 닫지 않는다
        if watcher is not None:
            watcher.join(EXIT_WAIT_S + 1.0)
        if ls_end_reason is not None:             # 감시 스레드가 끝난 뒤에 정한다(덮어쓰이지 않게). 감시 스레드의 사유는 summary.load_save에 남는다
            ls_watch_reason = reason if reason != 'done' else None
            reason = ls_end_reason
        for closer in (
            lambda: actuator.close() if hasattr(actuator, 'close') else None,
            *[src.stop for src in perf_sources],
            lambda: recorder.stop() if recorder else None,
            lambda: capture.stop() if capture else None,
            lambda: backend.close() if backend else None,
            lambda: advisor.stop() if advisor else None,
            lambda: strategy_runner.stop() if strategy_runner else None,
            lambda: game_proc.close() if game_proc else None,
        ):
            try:
                closer()
            except Exception as exc:              # noqa: BLE001
                notes.append(f'close: {type(exc).__name__}: {exc}')
        stats = capture.stats() if capture is not None else {}
        if stats.get('frames') and stats.get('grabbed', 0) / stats['frames'] < 0.9:
            # 캡처가 마지막 화면만 되풀이해 준 구간이 길었다. 에이전트는 멈춘 화면을 보고 돌았으니 측정에 쓸 수 없다
            notes.append(f"캡처가 새 프레임을 {stats.get('grabbed', 0)}/{stats['frames']}장만 받았습니다. 이 실행은 무효입니다")
        emit('session', 'session_end', {'reason': reason})
        incident_sub = locals().get('incident_sub')
        deadline = time.monotonic() + 3.0         # 탐지기가 마지막 사건까지 읽고 후보를 낼 때까지 기다린다
        while incident_sub is not None and len(incident_sub) and time.monotonic() < deadline:
            time.sleep(0.05)
        time.sleep(0.2)
        incidents_stop.set()
        incident_thread = locals().get('incident_thread')
        if incident_thread is not None:
            incident_thread.join(2)
        bus.close()
        writer.stop(5)
        if process is not None and process.poll() is None:
            process.terminate()

    events = read_events(str(out / 'timeline.jsonl'))
    bundles = []
    for ev in events:
        if ev['kind'] == 'incident_candidate':
            try:
                bundles.append(str(write_bundle(ev['data'], events, out / 'frames', out / 'incidents')))
            except Exception as exc:              # noqa: BLE001
                notes.append(f'bundle: {type(exc).__name__}: {exc}')
    agent_report = agent.report() if agent is not None and not ls_skipped_run else None
    _save_nav(opt, nav_memory_early, reason, events, stats, notes, agent_report)
    saved = _save_prior(opt.map_out, opt.map_key, card.game, session_id, agent_report, stats, notes)
    summary = {
        'session': session_id,
        'game': opt.game,
        'label': opt.label,
        'config': {'driver': opt.driver, 'objective': opt.objective,
                   'slm_controls': dict(opt.slm_controls), 'slm': opt.slm, 'world_model': opt.world_model,
                   'probe': opt.probe, 'dry_input': opt.dry_input, 'backend': opt.backend,
                   'input': input_mode, 'task': opt.task, 'perf': opt.perf, 'launch': opt.launch},
        'input_mode': input_mode,
        'input_stats': actuator.stats() if hasattr(actuator, 'stats') else None,
        'out': str(out),
        'end_reason': reason,
        'game_exit_code': exit_code,                  # 게임 창이 사라졌을 때 읽은 종료 코드(그 밖에는 None)
        'notes': notes,
        'events': len(events),
        'agent': agent_report,
        'capture': capture.stats() if capture is not None else None,
        'recorder': recorder.stats() if recorder is not None else None,
        'incidents': bundles,
        'metrics': continuity.summarize(events),
        'perf': perf_report(events),
        'prior': _prior_summary(opt, agent, saved),
        'incident_stats': pipeline.stats(),           # R0의 탐지기 가동 표가 읽는다(받은 사건 수, 판정 수, 후보, 억제, 오류)
    }
    if load_save_setup is not None:
        summary['load_save'] = _load_save_block(opt, load_save_setup[0], ls_result, events, ls_watch_reason)
    _write_summary(out, summary)
    # R0는 summary.json을 읽어 보고서를 만든다. 그 뒤 결과(또는 실패 까닭)를 더해 summary를 다시 쓴다.
    # 실패해도 end_reason과 다른 값은 그대로다
    summary['r0'] = _render_r0(out, notes)
    _write_summary(out, summary)
    return summary


def _write_summary(out: Path, summary: dict) -> None:
    (out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str),
                                      encoding='utf-8')


def doctor() -> dict:
    """환경 점검. 고치지 않고 보고만 한다."""
    import importlib.util
    import shutil
    import sys
    import urllib.request

    report: dict[str, Any] = {'python': sys.version.split()[0]}
    report['packages'] = {name: importlib.util.find_spec(name) is not None
                          for name in ('numpy', 'PIL', 'dxcam', 'windows_capture', 'cv2', 'torch')}
    report['capture_backends'] = cap.available_backends()
    report['tools'] = {name: shutil.which(name) for name in ('ffmpeg', 'presentmon', 'lms', 'nvidia-smi')}
    report['disk_free_gb'] = round(shutil.disk_usage(str(PROTOTYPE_DIR)).free / 1e9, 1)
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open('http://127.0.0.1:1234/v1/models', timeout=2) as response:
            models = json.loads(response.read(65536)).get('data', [])
        report['lm_studio'] = {'reachable': True, 'models': [m.get('id') for m in models]}
    except Exception as exc:                      # noqa: BLE001
        report['lm_studio'] = {'reachable': False, 'error': f'{type(exc).__name__}: {exc}'}
    if report['tools']['nvidia-smi']:
        try:
            out = subprocess.run(
                ['nvidia-smi', '--query-gpu=name,memory.total,memory.used', '--format=csv,noheader'],
                capture_output=True, text=True, timeout=10).stdout.strip()
            report['gpu'] = out
        except Exception as exc:                  # noqa: BLE001
            report['gpu'] = f'{type(exc).__name__}: {exc}'
    report['games'] = sorted(p.parent.name for p in (QA_DIR / 'games').glob('*/gamecard.json'))
    return report
