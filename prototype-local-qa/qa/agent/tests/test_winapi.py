"""키 표, 백엔드 계약, 가짜 백엔드, ctypes 구조체 배치 시험. 실제 OS 호출은 하지 않는다."""
import ctypes
import re
import unittest
from pathlib import Path

from agent.contracts import MOUSE_KEYS
from agent.harness import keys, winapi
from agent.harness.winapi import (
    BACKEND_METHODS, FakeWinBackend, InputError, RealWinBackend, TargetBinding, WinBackend, bind,
)

HARNESS = Path(__file__).resolve().parents[1] / 'harness'


class TestKeys(unittest.TestCase):
    def test_original_scancodes_are_kept(self):
        original = {'w': 0x11, 'a': 0x1e, 's': 0x1f, 'd': 0x20, 'q': 0x10, 'e': 0x12, 'g': 0x22, 't': 0x14,
                    'enter': 0x1c, 'r': 0x13, 'f': 0x21, '1': 2, '2': 3, '3': 4, '4': 5, 'space': 0x39,
                    'ctrl': 0x1d, 'shift': 0x2a, 'escape': 1, 'tab': 0x0f, 'up': 0x48, 'down': 0x50,
                    'left': 0x4b, 'right': 0x4d}
        for name, code in original.items():
            self.assertEqual(keys.SCANCODES[name], code, name)

    def test_required_names_exist(self):
        names = list('abcdefghijklmnopqrstuvwxyz') + list('0123456789') + [f'f{n}' for n in range(1, 13)]
        names += ['space', 'ctrl', 'shift', 'alt', 'escape', 'tab', 'enter', 'backspace', 'up', 'down', 'left', 'right']
        for name in names:
            self.assertTrue(keys.is_known(name), name)

    def test_scancodes_are_unique_and_in_range(self):
        codes = list(keys.SCANCODES.values())
        self.assertEqual(len(codes), len(set(codes)))
        self.assertTrue(all(0 < c < 0x80 for c in codes))

    def test_known_values_spot_check(self):
        self.assertEqual(keys.SCANCODES['f1'], 0x3b)
        self.assertEqual(keys.SCANCODES['f10'], 0x44)
        self.assertEqual(keys.SCANCODES['f11'], 0x57)
        self.assertEqual(keys.SCANCODES['0'], 0x0b)
        self.assertEqual(keys.SCANCODES['9'], 0x0a)
        self.assertEqual(keys.SCANCODES['backspace'], 0x0e)
        self.assertEqual(keys.SCANCODES['alt'], 0x38)

    def test_only_arrows_are_extended(self):
        self.assertEqual(keys.EXTENDED, {'up', 'down', 'left', 'right'})
        self.assertEqual(keys.scancode('up'), (0x48, True))
        self.assertEqual(keys.scancode('w'), (0x11, False))
        self.assertIsNone(keys.scancode('mouse_left'))

    def test_mouse_buttons_are_known(self):
        self.assertEqual(MOUSE_KEYS, ('mouse_left', 'mouse_right', 'mouse_middle'))
        for name in MOUSE_KEYS:
            self.assertTrue(keys.is_known(name))

    def test_unknown_keys(self):
        for bad in ('win', 'W', 'Ctrl', 'ctrl+q', '', 'f13', 'mouse_x', None, 5):
            self.assertFalse(keys.is_known(bad), bad)

    def test_hotkeys_are_reserved(self):
        self.assertEqual(keys.RESERVED, {'f8', 'f9', 'alt'})


class TestBackendContract(unittest.TestCase):
    def test_real_and_fake_provide_every_backend_method(self):
        for name in BACKEND_METHODS:
            self.assertTrue(callable(getattr(RealWinBackend, name, None)), f'Real.{name}')
            self.assertTrue(callable(getattr(FakeWinBackend, name, None)), f'Fake.{name}')
            self.assertTrue(callable(getattr(WinBackend, name, None)), f'Protocol.{name}')

    def test_fake_signatures_match_protocol(self):
        import inspect
        for name in BACKEND_METHODS:
            want = list(inspect.signature(getattr(WinBackend, name)).parameters)
            for cls in (RealWinBackend, FakeWinBackend):
                self.assertEqual(list(inspect.signature(getattr(cls, name)).parameters), want, f'{cls.__name__}.{name}')


class TestBind(unittest.TestCase):
    def test_bind_reads_identity(self):
        backend = FakeWinBackend(hwnd=77, pid=9, exe='c:\\g\\x.exe', created=123)
        target = bind(77, backend)
        self.assertEqual(target, TargetBinding(77, 9, 'c:\\g\\x.exe', 123))
        self.assertEqual(target.identity(), (9, 'c:\\g\\x.exe', 123))

    def test_bind_refuses_unreadable_window(self):
        backend = FakeWinBackend(hwnd=77)
        with self.assertRaises(ValueError):
            bind(78, backend)
        backend.ident = None
        with self.assertRaises(ValueError):
            bind(77, backend)

    def test_binding_is_immutable(self):
        target = bind(100, FakeWinBackend())
        with self.assertRaises(Exception):
            target.pid = 1


class TestFakeBackend(unittest.TestCase):
    def test_records_inputs_and_tracks_pressed(self):
        b = FakeWinBackend()
        b.key(0x11, True, False)
        b.mouse_button('mouse_left', True)
        b.mouse_move(3, 4)
        b.set_cursor(10, 20)
        self.assertEqual(b.down, {0x11, 'mouse_left'})
        self.assertEqual(b.cursor, (10, 20))
        b.key(0x11, False, False)
        b.mouse_button('mouse_left', False)
        self.assertEqual(b.down, set())
        self.assertEqual([c[0] for c in b.log], ['key', 'mouse_button', 'mouse_move', 'set_cursor', 'key', 'mouse_button'])
        self.assertEqual(len(b.press_attempts()), 2)

    def test_injected_failures_are_recorded_but_not_applied(self):
        b = FakeWinBackend()
        b.fail_down = True
        with self.assertRaises(InputError):
            b.key(0x11, True, False)
        with self.assertRaises(InputError):
            b.mouse_button('mouse_left', True)
        self.assertEqual(b.down, set())
        self.assertEqual(len(b.log), 2)
        b.fail_down = False
        b.key(0x11, True, False)
        b.fail_up_names = {0x11}
        with self.assertRaises(InputError):
            b.key(0x11, False, False)
        self.assertEqual(b.down, {0x11})
        b.fail_up_names = set()
        b.fail_up = True
        with self.assertRaises(InputError):
            b.key(0x11, False, False)

    def test_focus_identity_and_window_state(self):
        b = FakeWinBackend(hwnd=5)
        self.assertEqual(b.foreground_hwnd(), 5)
        self.assertIsNone(b.identity(6))
        self.assertTrue(b.window_usable(5))
        self.assertFalse(b.window_usable(6))
        b.usable = False
        self.assertFalse(b.window_usable(5))
        self.assertIsNone(b.client_rect(5))
        b.usable = True
        b.foreground = 9
        self.assertTrue(b.set_foreground(5))
        self.assertEqual(b.foreground_hwnd(), 5)
        b.foreground = 9
        b.allow_focus = False
        self.assertFalse(b.set_foreground(5))
        self.assertEqual(b.foreground_hwnd(), 9)

    def test_root_window_at(self):
        b = FakeWinBackend(hwnd=5, rect=(0, 0, 10, 10))
        self.assertEqual(b.root_window_at(3, 3), 5)
        self.assertEqual(b.root_window_at(10, 3), 0)
        b.covered_by = 8
        self.assertEqual(b.root_window_at(3, 3), 8)


class TestLayout(unittest.TestCase):
    def test_input_structs_match_windows_x64_abi(self):
        if ctypes.sizeof(ctypes.c_void_p) != 8:
            self.skipTest('x64 ABI check')
        self.assertEqual(ctypes.sizeof(winapi.INPUT), 40)
        self.assertEqual(winapi.INPUT.value.offset, 8)
        self.assertEqual(ctypes.sizeof(winapi.KBDLLHOOKSTRUCT), 24)
        self.assertEqual(ctypes.sizeof(winapi.MSLLHOOKSTRUCT), 32)
        self.assertEqual(winapi.MSLLHOOKSTRUCT.dwExtraInfo.offset, 24)

    def test_injected_flag_values(self):
        self.assertEqual(winapi.LLKHF_INJECTED, 0x10)
        self.assertEqual(winapi.LLMHF_INJECTED, 0x01)


class TestDependencies(unittest.TestCase):
    def test_harness_imports_only_contracts_and_itself(self):
        allowed = re.compile(r'^\s*(from|import)\s+agent(\.contracts|\.harness)?\b')
        pattern = re.compile(r'^\s*(from|import)\s+agent\b')
        for name in ('keys', 'winapi', 'input_proc', 'input_client'):
            for line in (HARNESS / f'{name}.py').read_text(encoding='utf-8').splitlines():
                if pattern.match(line):
                    self.assertRegex(line, allowed, f'{name}: {line}')
                    self.assertNotRegex(line, r'agent\.(bt|world|perception|slm|timeline|runtime|metrics|incidents|probe|eval)')


if __name__ == '__main__':
    unittest.main()
