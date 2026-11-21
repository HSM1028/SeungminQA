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
from agent.world.gamecard import GameCard

QA_DIR = Path(__file__).resolve().parents[2]
HANG_CHECKS = 5
"""창이 이 횟수만큼 연속으로 응답하지 않으면 멈춘 것으로 본다(약 1초 간격)."""
PROTOTYPE_DIR = QA_DIR.parent
WINDOW_WAIT_S = 60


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
    title: Optional[str] = None
    backend: str = 'wgc'
    dry_input: bool = False
    slm: bool = True
    probe: bool = True
    world_model: bool = True
    driver: str = 'bt'                # 'bt' | 'slm_only'(비교군: SLM이 직접 행동을 고른다)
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
    """'ok' | 'gone' | 'hung'. 창이 살아 있고 응답하는지 본다."""
    import ctypes
    user32 = ctypes.windll.user32
    if not user32.IsWindow(ctypes.c_void_p(hwnd)):
        return 'gone'
    return 'hung' if user32.IsHungAppWindow(ctypes.c_void_p(hwnd)) else 'ok'


def _free_port() -> int:
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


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
    input_mode = None
    try:
        input_mode = card.resolve_input(opt.input)
    except ValueError:
        pass                                  # 아래 try 안에서 같은 오류로 세션을 끝낸다
    emit('session', 'session_start', {'game': opt.game, 'input': input_mode,
                                      'started_utc': datetime.now(timezone.utc).isoformat()})
    emit('session', 'clock_pair', clock_pair(clock))

    process = None
    backend = capture = recorder = advisor = actuator = None
    perf_sources: list = []
    incidents_stop = threading.Event()
    stop = threading.Event()
    reason = 'done'
    agent = None
    notes: list[str] = []
    try:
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
        if opt.exe:
            process = subprocess.Popen([opt.exe, *exe_args])
        match = card.data['build'].get('window_title_match', 'exact')
        hwnd = _wait_window_of(process.pid, WINDOW_WAIT_S) if process is not None else 0
        if not hwnd:                          # 런처가 띄운 게임이거나 이미 떠 있는 창
            hwnd = _wait_window(title, WINDOW_WAIT_S if opt.exe else 3, match)
        if not hwnd:
            raise RuntimeError(f'게임 창을 찾지 못했습니다: {title!r}')

        backend = _make_backend(opt.backend, hwnd, 15 if opt.exe else 2)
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

        from agent.incidents.detectors import default_detectors
        from agent.incidents.perf_detectors import default_perf_detectors
        detectors = default_detectors() + (default_perf_detectors() if opt.perf else [])
        pipeline = IncidentPipeline(emit, detectors=detectors)
        incident_sub = bus.subscribe('incidents', maxsize=200_000)
        incident_thread = threading.Thread(target=pipeline.run, args=(incident_sub, incidents_stop),
                                           name='incidents', daemon=True)
        incident_thread.start()

        if opt.driver == 'slm_only':
            from agent.runtime.slm_only import SlmOnlyAgent
            agent = SlmOnlyAgent(card, capture, actuator, clock=clock, emit=emit,
                                 model=opt.model, hz=opt.hz)
        else:
            trees_path = QA_DIR / 'games' / opt.game / 'trees.json'
            game_trees = json.loads(trees_path.read_text(encoding='utf-8')) \
                if opt.task and trees_path.exists() else {}
            agent = Agent(card, capture, actuator, clock=clock, emit=emit, advisor=advisor,
                          probe=opt.probe, hz=opt.hz, seed=opt.seed, world_model=opt.world_model,
                          extra_library=game_trees.get('library'), task_subtrees=game_trees.get('tasks'),
                          goal=game_trees.get('default_goal'))

        def watch() -> None:
            nonlocal reason
            hung = 0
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
                    hung = hung + 1 if state == 'hung' else 0
                    if state == 'gone':
                        # 런처는 게임을 띄우고 0으로 끝난다. 그래서 프로세스가 아니라 창을 본다
                        code = process.poll() if process is not None else None
                        reason = 'crash' if code else 'game_exit'
                        stop.set()
                    elif hung >= HANG_CHECKS:
                        reason = 'hang'
                        stop.set()

        threading.Thread(target=watch, name='session-watch', daemon=True).start()
        try:
            agent.run(stop, opt.seconds)
        except KeyboardInterrupt:
            reason = 'interrupted'
    except Exception as exc:                      # noqa: BLE001  세션 준비·실행 실패도 기록으로 남긴다
        reason = f'error: {type(exc).__name__}: {exc}'
    finally:
        stop.set()
        for closer in (
            lambda: actuator.close() if hasattr(actuator, 'close') else None,
            *[src.stop for src in perf_sources],
            lambda: recorder.stop() if recorder else None,
            lambda: capture.stop() if capture else None,
            lambda: backend.close() if backend else None,
            lambda: advisor.stop() if advisor else None,
        ):
            try:
                closer()
            except Exception as exc:              # noqa: BLE001
                notes.append(f'close: {type(exc).__name__}: {exc}')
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
    summary = {
        'session': session_id,
        'game': opt.game,
        'label': opt.label,
        'config': {'driver': opt.driver, 'slm': opt.slm, 'world_model': opt.world_model,
                   'probe': opt.probe, 'dry_input': opt.dry_input, 'backend': opt.backend,
                   'input': input_mode, 'task': opt.task, 'perf': opt.perf},
        'input_mode': input_mode,
        'input_stats': actuator.stats() if hasattr(actuator, 'stats') else None,
        'out': str(out),
        'end_reason': reason,
        'notes': notes,
        'events': len(events),
        'agent': agent.report() if agent is not None else None,
        'capture': capture.stats() if capture is not None else None,
        'recorder': recorder.stats() if recorder is not None else None,
        'incidents': bundles,
        'metrics': continuity.summarize(events),
        'perf': perf_report(events),
    }
    (out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str),
                                      encoding='utf-8')
    return summary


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
