"""상주 입력 프로세스의 핵심.

InputCore  스레드 없는 상태 기계. 안전 불변식은 전부 여기 있고, 시험이 가짜 시계로 직접 돌린다.
HookThread 저수준 키보드·마우스 훅 전용 스레드. 콜백은 플래그만 세운다.
run_server 자식 프로세스 진입점. 파이프에서 의도를 읽고 5 ms마다 step()을 돈다.

원본 windows_actor.py의 안전 규칙(대상 확인, 포커스, 클라이언트 영역 밖 클릭 금지, 정지 유지,
오류 시 해제 계속 시도)을 상주 구조로 옮긴 것이다. 입력 코어는 스스로 포커스를 가져오지 않는다.
"""
from __future__ import annotations

import ctypes as C
import queue
import threading
import time
from ctypes import wintypes as W
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

from agent.contracts import Clock, Emit, Intent, MAX_HOLD_MS, MOUSE_KEYS, default_clock, null_emit
from agent.harness import keys as keytable
from agent.harness.winapi import (
    KBDLLHOOKSTRUCT, LLKHF_INJECTED, LLKHF_LOWER_IL_INJECTED, LLMHF_INJECTED, LLMHF_LOWER_IL_INJECTED,
    MSLLHOOKSTRUCT, TargetBinding, WinBackend, Win32, RealWinBackend, _HOOKPROC,
)

SRC = 'input'
STEP_MS = 5
IDENTITY_INTERVAL_MS = 100       # 대상 identity 재확인 간격
STOP_FILE_INTERVAL_MS = 50       # 정지 파일 확인 간격
OPERATOR_EVENT_GAP_MS = 250      # operator_input 사건 최소 간격(기기별)
SELF_MOVE_GRACE_MS = 50          # point로 커서를 옮긴 직후의 마우스 알림은 사람 입력으로 보지 않는다
RETRY_BASE_MS = 250              # 해제 실패 재시도 간격(두 배씩, 최대 RETRY_MAX_MS)
RETRY_MAX_MS = 2000
CLOCKED_EVENTS = frozenset({'input_sent', 'stop_latched', 'input_released'})   # data에 proc_ns(입력 프로세스 시계)를 붙이는 사건


def _ns(ms: float) -> int:
    return int(ms * 1_000_000)


@dataclass
class _Held:
    deadline: int
    tag: str
    kind: str   # tap | hold


class InputCore:
    """스레드 없는 입력 상태 기계. notify_hotkey/notify_operator만 다른 스레드에서 불러도 된다."""

    def __init__(self, backend: WinBackend, target: TargetBinding, clock: Clock = default_clock,
                 emit: Emit = null_emit, stop_file: Optional[str | Path] = None,
                 heartbeat_ms: int = 300, operator_pause_ms: int = 2000) -> None:
        self._b = backend
        self._target = target
        self._clock = clock
        self._emit_fn = emit
        self._stop_file = Path(stop_file) if stop_file else None
        self._hb_ns = _ns(heartbeat_ms)
        self._pause_ns = _ns(operator_pause_ms)
        self._lock = threading.Lock()                 # 훅 스레드와 공유하는 플래그만 보호한다
        self._pending_hotkeys: set[str] = set()
        self._hotkey_ns: dict[str, int] = {}          # 훅이 키다운을 본 시각(먼저 본 것만)
        self._pending_devices: set[str] = set()
        self._held: dict[str, _Held] = {}
        self._failed: set[str] = set()                # 해제가 실패해 재시도 중인 키
        self._retry_at = 0
        self._retry_n = 0
        self._stopped = False
        self._last_hb = clock()
        self._hb_lost = False
        self._pause_until = 0
        self._ignore_mouse_until = 0
        self._last_op_emit: dict[str, int] = {}
        self._next_identity = 0
        self._next_file = 0

    # ------------------------------------------------------------ 바깥에서 부르는 것

    def submit(self, intent: Intent) -> tuple[bool, str]:
        """의도를 받아들였는지와 이유. 예외는 밖으로 나가지 않고 전부 해제 후 정지가 된다."""
        try:
            return self._submit(intent)
        except Exception as exc:
            self.fail(exc, intent)
            return False, f'error: {exc}'

    def step(self) -> None:
        """약 5 ms마다. 예약 해제, 하트비트, 정지, 포커스·대상 확인."""
        try:
            now = self._clock()
            self._drain(now)
            self._poll_stop(now, force=False)
            self._check_heartbeat(now)
            self._expire(now)
            self._watch_target(now)
            self._retry_release(now)
        except Exception as exc:
            self.fail(exc)

    def heartbeat(self) -> None:
        now = self._clock()
        self._check_heartbeat(now)          # 늦게 도착한 하트비트가 끊김을 가리지 않게 먼저 본다
        self._last_hb = now
        self._hb_lost = False

    def notify_hotkey(self, name: str, t_ns: Optional[int] = None) -> None:
        """훅 스레드가 'f8'·'f9' 키다운을 알린다. 플래그와 본 시각(t_ns)만 적는다.
        t_ns는 파이썬 훅 콜백이 찍은 시각이라 콜백이 GIL을 기다린 시간이 들어 있다(실제 키다운보다 늦을 수 있다)."""
        if name in ('f8', 'f9'):
            with self._lock:
                self._pending_hotkeys.add(name)
                if t_ns is not None:
                    self._hotkey_ns.setdefault(name, t_ns)

    def notify_operator(self, device: str) -> None:
        """훅 스레드가 사람의 물리 입력('keyboard'|'mouse')을 알린다. 플래그만 세운다."""
        if device in ('keyboard', 'mouse'):
            with self._lock:
                self._pending_devices.add(device)

    def stop(self, source: str = 'api', hook_ns: Optional[int] = None) -> None:
        """정지 래치. 사건을 내고 전부 뗀다. reset_stop() 전에는 풀리지 않는다.
        hook_ns: 훅이 F8 키다운을 본 시각. 훅으로 알게 된 f8일 때만 값이 있다. 파이썬 콜백이 찍으므로 GIL 대기를 포함한다."""
        if self._stopped:
            return
        self._stopped = True
        self._emit('stop_latched', {'source': source, 'hook_ns': hook_ns})
        self._release_all('stop')
        if self._stop_file is not None:           # 프로세스가 다시 떠도 사람이 풀기 전에는 정지로 남는다
            try:
                self._stop_file.touch()
            except OSError as exc:
                self._emit('input_rejected', {'reason': f'stop file: {exc}', 'kind': None, 'key': None})

    def reset_stop(self) -> bool:
        """래치를 푼다. F8이 눌려 있거나, 정지 파일을 못 지우거나, 키가 안 떼어지면 풀지 않고 False."""
        if not self._stopped:
            return True
        try:
            if self._b.f8_down():
                return False
            if self._stop_file is not None:
                self._stop_file.unlink(missing_ok=True)
            if not self.release_all('reset'):
                return False
        except Exception as exc:
            self._emit('input_rejected', {'reason': f'reset_stop failed: {exc}', 'kind': None, 'key': None})
            return False
        self._stopped = False
        return True

    def release_all(self, reason: str = 'api') -> bool:
        """눌린 것을 전부 뗀다. 모두 떼었으면 True."""
        self._release_keys(list(self._held), reason)
        return not self._held

    def focus(self) -> bool:
        """호출자가 명시적으로 요청할 때만 대상 창을 전경으로 가져온다."""
        if self._stopped:
            return False
        try:
            hwnd = self._target.hwnd
            ident = self._b.identity(hwnd)
            if ident is None or ident != self._target.identity():
                self.stop('target_gone' if ident is None else 'identity_changed')
                return False
            if not self._b.window_usable(hwnd):
                return False
            return bool(self._b.set_foreground(hwnd)) and self._b.foreground_hwnd() == hwnd
        except Exception as exc:
            self.fail(exc)
            return False

    def fail(self, exc: BaseException, intent: Optional[Intent] = None) -> None:
        """예상 밖 오류. 사건을 남기고 전부 떼기를 시도하며 정지한다."""
        self._emit('input_rejected', {'reason': f'error: {exc}', 'kind': getattr(intent, 'kind', None),
                                      'key': getattr(intent, 'key', None)})
        if self._stopped:
            self._release_all('error')
        else:
            self.stop('error')

    def held(self) -> set[str]:
        return set(self._held)

    def stopped(self) -> bool:
        with self._lock:
            return self._stopped or 'f8' in self._pending_hotkeys

    # ------------------------------------------------------------ 의도 처리

    def _submit(self, intent: Intent) -> tuple[bool, str]:
        now = self._clock()
        self._drain(now)
        self._poll_stop(now, force=True)
        self._check_heartbeat(now)
        if not isinstance(intent, Intent):
            return self._reject(intent, 'bad_intent: not an Intent')
        problem = intent.problem()
        if problem:
            return self._reject(intent, f'bad_intent: {problem}')
        kind = intent.kind
        if kind in ('tap', 'hold', 'release'):
            if not keytable.is_known(intent.key):
                return self._reject(intent, 'unknown_key')
            if intent.key in keytable.RESERVED:
                return self._reject(intent, 'reserved_key')
            if intent.kind != 'release' and {intent.key, *self._held} >= {'ctrl', 'escape'}:
                return self._reject(intent, 'system_combo')      # Ctrl+Esc는 시작 메뉴를 연다
        if kind == 'release_all':
            self.release_all('release_all')
            return (True, 'ok') if not self._held else self._reject(intent, 'release_failed')
        if kind == 'release':
            self._release_keys([intent.key], 'release')
            return (True, 'ok') if intent.key not in self._held else self._reject(intent, 'release_failed')
        if self._stopped:
            return self._reject(intent, 'stopped')
        if now < self._pause_until:
            return self._reject(intent, 'operator_pause')
        if self._hb_lost:
            return self._reject(intent, 'heartbeat_lost')
        problem_fatal = self._target_problem(full=True)
        if problem_fatal:
            reason, fatal = problem_fatal
            if fatal:
                self.stop(reason)
            else:
                self.release_all(reason)
            return self._reject(intent, reason)
        if kind in ('tap', 'hold'):
            return self._press(intent, now)
        if kind == 'move':
            self._b.mouse_move(intent.dx, intent.dy)
            self._sent_move(intent.dx, intent.dy, intent.tag)
            return True, 'ok'
        return self._point(intent, now)

    def _press(self, intent: Intent, now: int) -> tuple[bool, str]:
        key = intent.key
        if key in MOUSE_KEYS:
            problem = self._cursor_problem()
            if problem:
                return self._reject(intent, problem)
        ms = intent.ms if intent.kind == 'tap' else (intent.ms or MAX_HOLD_MS)
        deadline = now + _ns(ms)
        cur = self._held.get(key)
        if cur is not None:             # 이미 눌려 있으면 다시 누르지 않고 기한만 늘린다
            cur.deadline = max(cur.deadline, deadline)
            if intent.kind == 'hold':
                cur.kind = 'hold'
            return True, 'ok'
        self._held[key] = _Held(deadline, intent.tag, intent.kind)   # 보내기 전에 기록: 실패해도 해제를 시도한다
        self._send(key, True, intent.tag)
        return True, 'ok'

    def _point(self, intent: Intent, now: int) -> tuple[bool, str]:
        rect = self._b.client_rect(self._target.hwnd)
        if rect is None:
            return self._reject(intent, 'no_client')
        left, top, right, bottom = rect
        w, h = right - left, bottom - top
        px = left + min(int(intent.x * w), w - 1)
        py = top + min(int(intent.y * h), h - 1)
        if self._b.root_window_at(px, py) != self._target.hwnd:
            return self._reject(intent, 'point_obscured')
        self._b.set_cursor(px, py)
        self._ignore_mouse_until = now + _ns(SELF_MOVE_GRACE_MS)
        self._emit('input_sent', {'key': None, 'down': None, 'dx': 0, 'dy': 0, 'tag': intent.tag, 'x': px, 'y': py})
        return True, 'ok'

    def _cursor_problem(self) -> Optional[str]:
        """마우스 버튼은 커서가 대상 클라이언트 영역 안에 있고 그 위에 다른 창이 없을 때만 허용한다."""
        rect = self._b.client_rect(self._target.hwnd)
        if rect is None:
            return 'no_client'
        pos = self._b.cursor_pos()
        if pos is None:
            return 'cursor_unavailable'
        if not (rect[0] <= pos[0] < rect[2] and rect[1] <= pos[1] < rect[3]):
            return 'cursor_outside'
        if self._b.root_window_at(pos[0], pos[1]) != self._target.hwnd:
            return 'cursor_covered'
        return None

    def _target_problem(self, full: bool) -> Optional[tuple[str, bool]]:
        """(이유, 치명적인가). 치명적이면 정지, 아니면 전부 떼고 거부."""
        hwnd = self._target.hwnd
        if full:
            ident = self._b.identity(hwnd)
            if ident is None:
                return 'target_gone', True
            if ident != self._target.identity():
                return 'identity_changed', True
            if not self._b.window_usable(hwnd):
                return 'window_unusable', False
        if self._b.foreground_hwnd() != hwnd:
            return 'not_foreground', False
        return None

    # ------------------------------------------------------------ step의 부분

    def _drain(self, now: int) -> None:
        with self._lock:
            hot, devs, seen_ns = self._pending_hotkeys, self._pending_devices, self._hotkey_ns
            self._pending_hotkeys, self._pending_devices, self._hotkey_ns = set(), set(), {}
        if 'f9' in hot:
            self._emit('intervention_mark', {})
        if 'f8' in hot:
            self.stop('f8', seen_ns.get('f8'))
        for dev in sorted(devs):
            if dev == 'mouse' and now < self._ignore_mouse_until:
                continue
            self._pause_until = now + self._pause_ns
            self.release_all('operator')
            last = self._last_op_emit.get(dev)
            if last is None or now - last >= _ns(OPERATOR_EVENT_GAP_MS):
                self._last_op_emit[dev] = now
                self._emit('operator_input', {'device': dev})

    def _poll_stop(self, now: int, force: bool) -> None:
        if self._stopped:
            return
        if self._stop_file is not None and (force or now >= self._next_file):
            self._next_file = now + _ns(STOP_FILE_INTERVAL_MS)
            if self._stop_file.exists():
                self.stop('file')
                return
        if self._b.f8_down():       # 훅이 없거나 제거됐을 때를 위한 보조 확인
            with self._lock:        # 드레인 직후 훅이 알린 시각을 잃지 않게
                hook_ns = self._hotkey_ns.get('f8')
            self.stop('f8', hook_ns)

    def _check_heartbeat(self, now: int) -> None:
        gap = now - self._last_hb
        if gap >= self._hb_ns and not self._hb_lost:
            self._hb_lost = True
            self._emit('heartbeat_lost', {'gap_ms': gap / 1e6})
            self.release_all('heartbeat_lost')

    def _expire(self, now: int) -> None:
        due = [k for k, h in self._held.items() if h.deadline <= now and k not in self._failed]
        for reason, kind in (('tap_end', 'tap'), ('hold_expired', 'hold')):
            # 앞 순서(tap)에서 뗀 키는 이미 _held에 없다
            names = [k for k in due if k in self._held and self._held[k].kind == kind]
            if names:
                self._release_keys(names, reason)

    def _watch_target(self, now: int) -> None:
        if self._stopped:
            return
        full = now >= self._next_identity
        if full:
            self._next_identity = now + _ns(IDENTITY_INTERVAL_MS)
        if not full and not self._held:
            return
        problem = self._target_problem(full)
        if problem:
            reason, fatal = problem
            if fatal:
                self.stop(reason)
            else:
                self.release_all(reason)
            return
        buttons = [k for k in self._held if k in MOUSE_KEYS]
        if buttons and self._cursor_problem():
            self._release_keys(buttons, 'cursor_outside')

    def _retry_release(self, now: int) -> None:
        if self._failed and now >= self._retry_at:
            self._release_keys(list(self._failed), 'retry')

    # ------------------------------------------------------------ 보내기와 떼기

    def _send(self, name: str, down: bool, tag: str) -> None:
        if name in MOUSE_KEYS:
            self._b.mouse_button(name, down)
        else:
            scan, extended = keytable.scancode(name)
            self._b.key(scan, down, extended)
        self._emit('input_sent', {'key': name, 'down': down, 'dx': 0, 'dy': 0, 'tag': tag})

    def _sent_move(self, dx: int, dy: int, tag: str) -> None:
        self._emit('input_sent', {'key': None, 'down': None, 'dx': dx, 'dy': dy, 'tag': tag})

    def _release_all(self, reason: str) -> None:
        self._release_keys(list(self._held), reason)

    def _release_keys(self, names: list[str], reason: str) -> None:
        """뒤에서부터 뗀다. 하나가 실패해도 나머지를 계속 뗀다. 실패는 사건으로 남기고 정지한다."""
        released: list[str] = []
        errors: list[str] = []
        for name in reversed(names):
            held = self._held.get(name)
            if held is None:
                continue
            try:
                self._send(name, False, held.tag)
            except Exception as exc:
                self._failed.add(name)
                errors.append(f'{name}: {exc}')
            else:
                del self._held[name]
                self._failed.discard(name)
                released.append(name)
        if released:
            self._emit('input_released', {'keys': released, 'reason': reason})
        if errors:
            self._retry_n += 1
            self._retry_at = self._clock() + _ns(min(RETRY_MAX_MS, RETRY_BASE_MS * 2 ** (self._retry_n - 1)))
            self._emit('input_released', {'keys': [], 'reason': 'release_failed: ' + '; '.join(errors)})
            if not self._stopped:
                self.stop('error')
        elif not self._failed:
            self._retry_n = 0

    def _reject(self, intent: Any, reason: str) -> tuple[bool, str]:
        self._emit('input_rejected', {'reason': reason, 'kind': getattr(intent, 'kind', None),
                                      'key': getattr(intent, 'key', None)})
        return False, reason

    def _emit(self, kind: str, data: Mapping[str, Any]) -> None:
        try:
            if kind in CLOCKED_EVENTS:
                data = {**data, 'proc_ns': self._clock()}      # 부모의 수신 시각과 섞이지 않는 보낸 시각
            self._emit_fn(SRC, kind, data)
        except Exception:
            pass


# ---------------------------------------------------------------- 훅 스레드

_WM_KEYDOWN, _WM_SYSKEYDOWN = 0x0100, 0x0104
_WM_MOUSEMOVE = 0x0200
_WM_QUIT = 0x0012
_VK_HOTKEYS = {0x77: 'f8', 0x78: 'f9'}
_KB_INJECTED = LLKHF_INJECTED | LLKHF_LOWER_IL_INJECTED
_MS_INJECTED = LLMHF_INJECTED | LLMHF_LOWER_IL_INJECTED


class HookThread:
    """WH_KEYBOARD_LL·WH_MOUSE_LL을 전용 스레드의 메시지 루프에서 건다.

    콜백은 on_hotkey/on_operator(플래그만 세우는 함수)를 부르고 바로 CallNextHookEx로 돌아간다.
    설치 실패는 예외가 아니라 status('failed:...')로 알린다.
    """

    def __init__(self, on_hotkey: Callable[[str, int], None], on_operator: Callable[[str], None],
                 mouse_move_counts: bool = True) -> None:
        self._on_hotkey = on_hotkey
        self._on_operator = on_operator
        self._mouse_move_counts = mouse_move_counts
        self.status = 'new'
        self._ready = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._tid = 0
        self._api: Optional[Win32] = None

    @property
    def installed(self) -> bool:
        return self.status == 'ok'

    def start(self, timeout: float = 2.0) -> bool:
        """훅을 걸고 결과를 기다린다. 설치되면 True."""
        self._thread = threading.Thread(target=self._run, name='input-hooks', daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout):
            self.status = 'failed:timeout'
        return self.installed

    def stop(self, timeout: float = 2.0) -> None:
        if self._thread is not None and self._api is not None and self._tid:
            self._api.u.PostThreadMessageW(self._tid, _WM_QUIT, 0, 0)
            self._thread.join(timeout)

    def _run(self) -> None:
        api = None
        hooks = []
        try:
            api = self._api = Win32()
            self._tid = api.k.GetCurrentThreadId()
            kb_proc, ms_proc = _HOOKPROC(self._keyboard), _HOOKPROC(self._mouse)   # 스레드 동안 참조 유지
            module = api.k.GetModuleHandleW(None)
            for name, hook_id, proc in (('keyboard', 13, kb_proc), ('mouse', 14, ms_proc)):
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

    def _keyboard(self, code, wparam, lparam):
        try:
            if code >= 0:
                info = KBDLLHOOKSTRUCT.from_address(lparam)
                if wparam in (_WM_KEYDOWN, _WM_SYSKEYDOWN) and info.vkCode in _VK_HOTKEYS:
                    self._on_hotkey(_VK_HOTKEYS[info.vkCode], time.perf_counter_ns())
                if not info.flags & _KB_INJECTED:
                    self._on_operator('keyboard')
        except Exception:
            pass
        return self._api.u.CallNextHookEx(None, code, wparam, lparam)

    def _mouse(self, code, wparam, lparam):
        try:
            if code >= 0:
                info = MSLLHOOKSTRUCT.from_address(lparam)
                if not info.flags & _MS_INJECTED and (wparam != _WM_MOUSEMOVE or self._mouse_move_counts):
                    self._on_operator('mouse')
        except Exception:
            pass
        return self._api.u.CallNextHookEx(None, code, wparam, lparam)


# ---------------------------------------------------------------- 서버 루프

class _Outbox:
    """부모로 가는 메시지. 부모가 안 읽어도 서버 루프가 막히지 않게 별도 스레드가 보낸다."""

    def __init__(self, conn: Any, use_thread: bool, maxsize: int = 2000) -> None:
        self._conn = conn
        self.broken = False
        self._q: Optional[queue.Queue] = queue.Queue(maxsize) if use_thread else None
        self._thread: Optional[threading.Thread] = None
        if self._q is not None:
            self._thread = threading.Thread(target=self._pump, name='input-outbox', daemon=True)
            self._thread.start()

    def put(self, msg: tuple) -> None:
        if self.broken:
            return
        if self._q is None:
            self._send(msg)
            return
        try:
            self._q.put_nowait(msg)
        except queue.Full:
            pass

    def close(self) -> None:
        if self._q is not None and self._thread is not None:
            try:
                self._q.put_nowait(None)
            except queue.Full:
                return
            self._thread.join(0.5)

    def _send(self, msg: tuple) -> None:
        try:
            self._conn.send(msg)
        except (OSError, EOFError, ValueError):
            self.broken = True

    def _pump(self) -> None:
        while True:
            msg = self._q.get()
            if msg is None or self.broken:
                return
            self._send(msg)


def _handle(core: InputCore, msg: Any, outbox: _Outbox) -> bool:
    """메시지 하나를 처리한다. 끝내야 하면 False."""
    if not isinstance(msg, tuple) or not msg:
        return True
    tag = msg[0]
    if tag == 'intent':
        core.submit(msg[1])
    elif tag == 'heartbeat':
        core.heartbeat()
    elif tag == 'release_all':
        core.release_all('api')
    elif tag == 'stop':
        core.stop('api')
    elif tag == 'reset_stop':
        outbox.put(('reply', msg[1], core.reset_stop()))
    elif tag == 'focus':
        outbox.put(('reply', msg[1], core.focus()))
    elif tag == 'close':
        return False
    return True


def run_server(conn: Any, target: TargetBinding, stop_file: Optional[str] = None, *,
               backend: Optional[WinBackend] = None, clock: Clock = default_clock,
               hooks: bool = True, async_send: bool = True) -> None:
    """자식 프로세스 진입점. 파이프가 닫히거나 부모가 죽거나 'close'를 받으면 전부 떼고 끝난다.

    키워드 인자는 시험용 주입이다. 부모 쪽 메시지: ('intent', Intent), ('heartbeat',), ('release_all',),
    ('stop',), ('reset_stop', id), ('focus', id), ('close',). 자식 쪽: ('event', src, kind, data),
    ('reply', id, value), ('ready', hook_status).
    """
    outbox = _Outbox(conn, async_send)

    def emit(src: str, kind: str, data: Mapping[str, Any]) -> None:
        outbox.put(('event', src, kind, dict(data)))

    core: Optional[InputCore] = None
    hook: Optional[HookThread] = None
    try:
        core = InputCore(backend if backend is not None else RealWinBackend(), target, clock, emit, stop_file)
        status = 'disabled'
        if hooks:
            hook = HookThread(core.notify_hotkey, core.notify_operator)
            hook.start()
            status = hook.status
        outbox.put(('ready', status))
        running = True
        while running and not outbox.broken:
            try:
                if conn.poll(STEP_MS / 1000):
                    for _ in range(64):
                        running = _handle(core, conn.recv(), outbox)
                        if not running or not conn.poll(0):
                            break
            except (EOFError, OSError):
                break           # 파이프가 닫힘: 부모가 끝났다
            except Exception as exc:
                core.fail(exc)
            core.step()
    finally:
        if core is not None:
            for _ in range(3):
                if core.release_all('shutdown'):
                    break
        if hook is not None:
            hook.stop()
        outbox.close()
        try:
            conn.close()
        except Exception:
            pass
