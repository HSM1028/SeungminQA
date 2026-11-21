"""OS 경계. 입력 코어가 OS에 묻고 시키는 일은 전부 WinBackend를 거친다.

RealWinBackend는 ctypes로 실제 Win32를 부른다(원본 windows_actor.Windows에서 옮김).
FakeWinBackend는 시험용이며 보낸 입력을 기록하고 포커스·커서·identity·주입 실패를 조작할 수 있다.
"""
from __future__ import annotations

import ctypes as C
import os
import time
from ctypes import wintypes as W
from dataclasses import dataclass
from typing import Optional, Protocol

from agent.contracts import MOUSE_KEYS

Rect = tuple[int, int, int, int]
Identity = tuple[int, str, int]


class InputError(RuntimeError):
    """SendInput 등 OS 호출이 실패했다."""


@dataclass(frozen=True)
class TargetBinding:
    """입력 대상 창. pid, exe, created(프로세스 생성 시각)가 같아야 같은 대상이다."""
    hwnd: int
    pid: int
    exe: str
    created: int

    def identity(self) -> Identity:
        return (self.pid, self.exe, self.created)


class WinBackend(Protocol):
    """입력 코어가 OS에 묻고 시키는 것 전부. 실패하면 InputError 등 예외를 던진다."""

    def foreground_hwnd(self) -> int:
        """지금 전경 창. 없으면 0."""

    def identity(self, hwnd: int) -> Optional[Identity]:
        """창의 (pid, 정규화한 exe 경로, 프로세스 생성 시각). 창이 없거나 읽지 못하면 None."""

    def window_usable(self, hwnd: int) -> bool:
        """창이 있고, 보이고, 최소화되지 않았으면 True."""

    def client_rect(self, hwnd: int) -> Optional[Rect]:
        """클라이언트 영역 (l, t, r, b), 화면 좌표. 못 읽거나 비었으면 None."""

    def cursor_pos(self) -> Optional[tuple[int, int]]:
        """커서의 화면 좌표. 못 읽으면 None."""

    def root_window_at(self, x: int, y: int) -> int:
        """화면 좌표 (x, y) 위에 있는 최상위 창."""

    def key(self, scan: int, down: bool, extended: bool) -> None:
        """스캔코드 키 입력 한 번."""

    def mouse_move(self, dx: int, dy: int) -> None:
        """마우스 상대 이동."""

    def mouse_button(self, name: str, down: bool) -> None:
        """name은 contracts.MOUSE_KEYS 중 하나."""

    def set_cursor(self, x: int, y: int) -> None:
        """커서를 화면 좌표로 옮긴다."""

    def set_foreground(self, hwnd: int) -> bool:
        """창을 전경으로 가져온다. 성공하면 True. 호출자가 명시적으로 요청할 때만 쓴다."""

    def f8_down(self) -> bool:
        """F8이 지금 눌려 있으면 True. 훅이 없을 때의 폴링용."""


BACKEND_METHODS = (
    'foreground_hwnd', 'identity', 'window_usable', 'client_rect', 'cursor_pos',
    'root_window_at', 'key', 'mouse_move', 'mouse_button', 'set_cursor', 'set_foreground', 'f8_down',
)


def bind(hwnd: int, backend: WinBackend) -> TargetBinding:
    """창의 현재 identity를 읽어 대상으로 묶는다. 읽지 못하면 ValueError."""
    ident = backend.identity(hwnd)
    if ident is None:
        raise ValueError(f'cannot read identity of window {hwnd}')
    pid, exe, created = ident
    return TargetBinding(int(hwnd), pid, exe, created)


# ---------------------------------------------------------------- ctypes 구조체

class KEYBDINPUT(C.Structure):
    _fields_ = [('wVk', W.WORD), ('wScan', W.WORD), ('dwFlags', W.DWORD), ('time', W.DWORD), ('dwExtraInfo', C.c_size_t)]


class MOUSEINPUT(C.Structure):
    _fields_ = [('dx', W.LONG), ('dy', W.LONG), ('mouseData', W.DWORD), ('dwFlags', W.DWORD),
                ('time', W.DWORD), ('dwExtraInfo', C.c_size_t)]


class HARDWAREINPUT(C.Structure):
    _fields_ = [('uMsg', W.DWORD), ('wParamL', W.WORD), ('wParamH', W.WORD)]


class INPUTUNION(C.Union):
    _fields_ = [('ki', KEYBDINPUT), ('mi', MOUSEINPUT), ('hi', HARDWAREINPUT)]


class INPUT(C.Structure):
    _anonymous_ = ('value',)
    _fields_ = [('type', W.DWORD), ('value', INPUTUNION)]


class KBDLLHOOKSTRUCT(C.Structure):
    _fields_ = [('vkCode', W.DWORD), ('scanCode', W.DWORD), ('flags', W.DWORD), ('time', W.DWORD),
                ('dwExtraInfo', C.c_size_t)]


class MSLLHOOKSTRUCT(C.Structure):
    _fields_ = [('pt', W.POINT), ('mouseData', W.DWORD), ('flags', W.DWORD), ('time', W.DWORD),
                ('dwExtraInfo', C.c_size_t)]


LLKHF_INJECTED = 0x10
LLKHF_LOWER_IL_INJECTED = 0x02
LLMHF_INJECTED = 0x01
LLMHF_LOWER_IL_INJECTED = 0x02

_BUTTON_FLAGS = {'mouse_left': (0x0002, 0x0004), 'mouse_right': (0x0008, 0x0010), 'mouse_middle': (0x0020, 0x0040)}
_ENUMPROC = C.WINFUNCTYPE(W.BOOL, W.HWND, W.LPARAM) if os.name == 'nt' else None
_HOOKPROC = C.WINFUNCTYPE(C.c_ssize_t, C.c_int, W.WPARAM, W.LPARAM) if os.name == 'nt' else None


class Win32:
    """user32·kernel32 함수 묶음. 모든 함수에 argtypes/restype을 지정한다(64비트 핸들 잘림 방지)."""

    def __init__(self) -> None:
        if os.name != 'nt':
            raise OSError('Windows only')
        self.u = C.WinDLL('user32', use_last_error=True)
        self.k = C.WinDLL('kernel32', use_last_error=True)
        P = C.POINTER
        signatures = [
            (self.k, 'OpenProcess', [W.DWORD, W.BOOL, W.DWORD], W.HANDLE),
            (self.k, 'CloseHandle', [W.HANDLE], W.BOOL),
            (self.k, 'QueryFullProcessImageNameW', [W.HANDLE, W.DWORD, W.LPWSTR, P(W.DWORD)], W.BOOL),
            (self.k, 'GetProcessTimes', [W.HANDLE, P(W.FILETIME), P(W.FILETIME), P(W.FILETIME), P(W.FILETIME)], W.BOOL),
            (self.k, 'GetCurrentThreadId', [], W.DWORD),
            (self.k, 'GetModuleHandleW', [W.LPCWSTR], W.HMODULE),
            (self.u, 'GetWindowThreadProcessId', [W.HWND, P(W.DWORD)], W.DWORD),
            (self.u, 'GetForegroundWindow', [], W.HWND),
            (self.u, 'IsWindow', [W.HWND], W.BOOL),
            (self.u, 'IsWindowVisible', [W.HWND], W.BOOL),
            (self.u, 'IsIconic', [W.HWND], W.BOOL),
            (self.u, 'GetClientRect', [W.HWND, P(W.RECT)], W.BOOL),
            (self.u, 'ClientToScreen', [W.HWND, P(W.POINT)], W.BOOL),
            (self.u, 'WindowFromPoint', [W.POINT], W.HWND),
            (self.u, 'GetAncestor', [W.HWND, W.UINT], W.HWND),
            (self.u, 'GetWindow', [W.HWND, W.UINT], W.HWND),
            (self.u, 'GetWindowTextW', [W.HWND, W.LPWSTR, C.c_int], C.c_int),
            (self.u, 'EnumWindows', [_ENUMPROC, W.LPARAM], W.BOOL),
            (self.u, 'SetForegroundWindow', [W.HWND], W.BOOL),
            (self.u, 'SetCursorPos', [C.c_int, C.c_int], W.BOOL),
            (self.u, 'GetCursorPos', [P(W.POINT)], W.BOOL),
            (self.u, 'GetAsyncKeyState', [C.c_int], C.c_short),
            (self.u, 'SendInput', [W.UINT, P(INPUT), C.c_int], W.UINT),
            (self.u, 'SetWindowsHookExW', [C.c_int, _HOOKPROC, W.HINSTANCE, W.DWORD], W.HHOOK),
            (self.u, 'UnhookWindowsHookEx', [W.HHOOK], W.BOOL),
            (self.u, 'CallNextHookEx', [W.HHOOK, C.c_int, W.WPARAM, W.LPARAM], C.c_ssize_t),
            (self.u, 'GetMessageW', [P(W.MSG), W.HWND, W.UINT, W.UINT], C.c_int),
            (self.u, 'PostThreadMessageW', [W.DWORD, W.UINT, W.WPARAM, W.LPARAM], W.BOOL),
        ]
        for lib, name, args, result in signatures:
            fn = getattr(lib, name)
            fn.argtypes = args
            fn.restype = result
        try:
            self.u.SetProcessDpiAwarenessContext(C.c_void_p(-4))
        except AttributeError:
            pass

    def exe_identity(self, pid: int) -> Optional[tuple[str, int]]:
        """pid의 (정규화한 exe 경로, 생성 시각). 읽지 못하면 None."""
        h = self.k.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return None
        try:
            buf = C.create_unicode_buffer(32768)
            n = W.DWORD(len(buf))
            if not self.k.QueryFullProcessImageNameW(h, 0, buf, C.byref(n)):
                return None
            times = [W.FILETIME() for _ in range(4)]
            if not self.k.GetProcessTimes(h, *[C.byref(t) for t in times]):
                return None
            created = (times[0].dwHighDateTime << 32) | times[0].dwLowDateTime
            return (os.path.normcase(os.path.realpath(buf.value)), created)
        finally:
            self.k.CloseHandle(h)

    def client_rect(self, hwnd: int) -> Optional[Rect]:
        if not self.u.IsWindow(hwnd) or not self.u.IsWindowVisible(hwnd) or self.u.IsIconic(hwnd):
            return None
        r = W.RECT()
        p = W.POINT(0, 0)
        if not self.u.GetClientRect(hwnd, C.byref(r)) or not self.u.ClientToScreen(hwnd, C.byref(p)):
            return None
        if r.right <= 0 or r.bottom <= 0:
            return None
        return (p.x, p.y, p.x + r.right, p.y + r.bottom)

    def top_windows(self) -> list[int]:
        """보이는 최상위(소유자 없는) 창 목록."""
        found: list[int] = []

        def visit(hwnd, _):
            if self.u.IsWindowVisible(hwnd) and not self.u.GetWindow(hwnd, 4):  # GW_OWNER
                found.append(int(hwnd))
            return True

        callback = _ENUMPROC(visit)
        if not self.u.EnumWindows(callback, 0):
            raise OSError('EnumWindows failed')
        return found

    def window_pid(self, hwnd: int) -> int:
        pid = W.DWORD()
        self.u.GetWindowThreadProcessId(hwnd, C.byref(pid))
        return int(pid.value)

    def window_title(self, hwnd: int) -> str:
        buf = C.create_unicode_buffer(512)
        self.u.GetWindowTextW(hwnd, buf, len(buf))
        return buf.value


def find_window_by_pid(pid: int) -> Optional[int]:
    """pid의 보이는 최상위 창 중 클라이언트 영역이 가장 큰 것. 없으면 None."""
    api = Win32()
    best, best_area = None, 0
    for hwnd in api.top_windows():
        if api.window_pid(hwnd) != pid:
            continue
        rect = api.client_rect(hwnd)
        area = 0 if rect is None else (rect[2] - rect[0]) * (rect[3] - rect[1])
        if area > best_area:
            best, best_area = hwnd, area
    return best


def find_window_by_title(title: str) -> Optional[int]:
    """제목에 title(대소문자 무시)이 들어간 보이는 최상위 창. 없거나 둘 이상이면 None(모호하면 고르지 않는다)."""
    api = Win32()
    needle = title.casefold()
    hits = [h for h in api.top_windows() if needle and needle in api.window_title(h).casefold()]
    return hits[0] if len(hits) == 1 else None


class RealWinBackend:
    """실제 Win32 구현. 시험에서 만들지 않는다."""

    def __init__(self) -> None:
        self.w = Win32()

    def foreground_hwnd(self) -> int:
        return int(self.w.u.GetForegroundWindow() or 0)

    def identity(self, hwnd: int) -> Optional[Identity]:
        if not self.w.u.IsWindow(hwnd):
            return None
        pid = self.w.window_pid(hwnd)
        if not pid:
            return None
        info = self.w.exe_identity(pid)
        return None if info is None else (pid, info[0], info[1])

    def window_usable(self, hwnd: int) -> bool:
        u = self.w.u
        return bool(u.IsWindow(hwnd) and u.IsWindowVisible(hwnd) and not u.IsIconic(hwnd))

    def client_rect(self, hwnd: int) -> Optional[Rect]:
        return self.w.client_rect(hwnd)

    def cursor_pos(self) -> Optional[tuple[int, int]]:
        p = W.POINT()
        if not self.w.u.GetCursorPos(C.byref(p)):
            return None
        return (p.x, p.y)

    def root_window_at(self, x: int, y: int) -> int:
        hit = self.w.u.WindowFromPoint(W.POINT(x, y))
        return int(self.w.u.GetAncestor(hit, 2) or 0)  # GA_ROOT

    def _send(self, value: INPUT) -> None:
        if self.w.u.SendInput(1, C.byref(value), C.sizeof(INPUT)) != 1:
            raise InputError(f'SendInput rejected (error {C.get_last_error()})')

    def key(self, scan: int, down: bool, extended: bool) -> None:
        value = INPUT(type=1)
        flags = 0x0008 | (0 if down else 0x0002) | (0x0001 if extended else 0)  # SCANCODE | KEYUP | EXTENDEDKEY
        value.ki = KEYBDINPUT(0, scan, flags, 0, 0)
        self._send(value)

    def mouse_move(self, dx: int, dy: int) -> None:
        value = INPUT(type=0)
        value.mi = MOUSEINPUT(dx, dy, 0, 0x0001, 0, 0)  # MOVE(상대)
        self._send(value)

    def mouse_button(self, name: str, down: bool) -> None:
        if name not in MOUSE_KEYS:
            raise InputError(f'unknown mouse button: {name}')
        value = INPUT(type=0)
        value.mi = MOUSEINPUT(0, 0, 0, _BUTTON_FLAGS[name][0 if down else 1], 0, 0)
        self._send(value)

    def set_cursor(self, x: int, y: int) -> None:
        if not self.w.u.SetCursorPos(x, y):
            raise InputError('SetCursorPos failed')

    def set_foreground(self, hwnd: int) -> bool:
        """창을 전경으로 요청한다. Windows가 막으면 False를 돌려주고, 막는 것을 우회하지 않는다.

        백그라운드 프로세스의 전경 전환을 Windows가 막는 것은 사용자가 쓰던 창을 빼앗지 않게 하려는 것이다.
        그 경우 사용자가 게임 창을 직접 클릭해야 한다.
        """
        u = self.w.u
        if u.GetForegroundWindow() != hwnd:
            u.SetForegroundWindow(hwnd)
            time.sleep(0.15)
        return u.GetForegroundWindow() == hwnd

    def f8_down(self) -> bool:
        return bool(self.w.u.GetAsyncKeyState(0x77) & 0x8000)


class FakeWinBackend:
    """시험용 백엔드. 시험이 필드를 직접 바꿔 포커스·커서·identity·실패를 조작한다."""

    def __init__(self, hwnd: int = 100, pid: int = 4242, exe: str = 'c:\\games\\game.exe',
                 created: int = 1000, rect: Rect = (100, 100, 900, 700)) -> None:
        self.hwnd = hwnd
        self.foreground = hwnd                      # 전경 창
        self.ident: Optional[Identity] = (pid, exe, created)   # None이면 창이 사라진 것
        self.usable = True
        self.rect: Optional[Rect] = rect
        self.cursor: Optional[tuple[int, int]] = (500, 400)
        self.covered_by = 0                         # 0이 아니면 이 창이 화면 좌표 위를 덮고 있다
        self.f8 = False
        self.allow_focus = True
        self.fail_down = False                      # 키·버튼 누름이 실패한다
        self.fail_up = False                        # 모든 뗌이 실패한다
        self.fail_up_names: set = set()             # 이 스캔코드(키)나 버튼 이름의 뗌만 실패한다
        self.fail_move = False
        self.log: list[tuple] = []                  # 시도한 OS 호출 전부(실패 포함)
        self.down: set = set()                      # 지금 눌려 있는 것: 스캔코드 또는 버튼 이름

    # ---- 시험용 조회
    def calls(self, name: str) -> list[tuple]:
        return [c for c in self.log if c[0] == name]

    def press_attempts(self) -> list[tuple]:
        """key·mouse_button 시도 중 누름만."""
        return [c for c in self.log if c[0] in ('key', 'mouse_button') and c[-1] is True]

    # ---- WinBackend
    def foreground_hwnd(self) -> int:
        return self.foreground

    def identity(self, hwnd: int) -> Optional[Identity]:
        return self.ident if hwnd == self.hwnd else None

    def window_usable(self, hwnd: int) -> bool:
        return hwnd == self.hwnd and self.ident is not None and self.usable

    def client_rect(self, hwnd: int) -> Optional[Rect]:
        return self.rect if self.window_usable(hwnd) else None

    def cursor_pos(self) -> Optional[tuple[int, int]]:
        return self.cursor

    def root_window_at(self, x: int, y: int) -> int:
        if self.covered_by:
            return self.covered_by
        r = self.rect
        return self.hwnd if r and r[0] <= x < r[2] and r[1] <= y < r[3] else 0

    def key(self, scan: int, down: bool, extended: bool) -> None:
        self.log.append(('key', scan, extended, down))
        if (down and self.fail_down) or (not down and (self.fail_up or scan in self.fail_up_names)):
            raise InputError('injected key failure')
        (self.down.add if down else self.down.discard)(scan)

    def mouse_move(self, dx: int, dy: int) -> None:
        self.log.append(('mouse_move', dx, dy))
        if self.fail_move:
            raise InputError('injected move failure')

    def mouse_button(self, name: str, down: bool) -> None:
        self.log.append(('mouse_button', name, down))
        if (down and self.fail_down) or (not down and (self.fail_up or name in self.fail_up_names)):
            raise InputError('injected button failure')
        (self.down.add if down else self.down.discard)(name)

    def set_cursor(self, x: int, y: int) -> None:
        self.log.append(('set_cursor', x, y))
        self.cursor = (x, y)

    def set_foreground(self, hwnd: int) -> bool:
        self.log.append(('set_foreground', hwnd))
        if self.allow_focus:
            self.foreground = hwnd
        return self.allow_focus and self.foreground == hwnd

    def f8_down(self) -> bool:
        return self.f8
