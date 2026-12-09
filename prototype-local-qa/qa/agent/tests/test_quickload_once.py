"""Unit tests for standalone pre-session QuickSave/QuickLoad helper (agent.spikes.quickload_once)."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from agent.spikes import quickload_once as Q
from agent.tests.test_esc_once import FakeBackend, FakeClock, FakeReader, HWND, PLAIN


class QuickLoadOnceTest(unittest.TestCase):
    def test_save_calm_gameplay_writes_pin(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            save_dir = Path(tmp) / 'saves'
            pin_path = Path(tmp) / 'pinned_quicksave.json'
            old = save_dir / 'QuickSave-0'
            old.mkdir(parents=True)
            os.utime(old, (1000, 1000))

            clock = FakeClock()

            class SavingBackend(FakeBackend):
                def key(self, scan, down, extended):
                    super().key(scan, down, extended)
                    if scan == Q.SCAN_F5 and not down:
                        new = save_dir / 'QuickSave-1'
                        new.mkdir(parents=True, exist_ok=True)
                        os.utime(new, (2000, 2000))

            backend = SavingBackend()
            res = Q.run_save(
                lambda: object(), FakeReader(**PLAIN), backend, HWND,
                save_dir=save_dir, pin_path=pin_path, note='ManualSave-28',
                clock=clock, sleep=clock.sleep, out=lambda *_: None,
            )
            self.assertTrue(res['ok'])
            self.assertTrue(res['verified_disk'])
            self.assertEqual(res['after']['name'], 'QuickSave-1')
            self.assertEqual(backend.keys, [(Q.SCAN_F5, True), (Q.SCAN_F5, False)])
            ok_pin, _ = Q.check_pinned(save_dir, pin_path)
            self.assertTrue(ok_pin)
            saved_meta = json.loads(pin_path.read_text(encoding='utf-8'))
            self.assertEqual(saved_meta['note'], 'ManualSave-28')

    def test_save_blocks_combat_and_pause_without_flag(self) -> None:
        clock = FakeClock()
        backend = FakeBackend()
        r_combat = Q.run_save(
            lambda: object(), FakeReader(banner='combat', red=0.16), backend, HWND,
            clock=clock, sleep=clock.sleep, out=lambda *_: None,
        )
        self.assertFalse(r_combat['ok'])
        self.assertEqual(backend.keys, [])

        r_pause = Q.run_save(
            lambda: object(), FakeReader(state='pause_menu', state_class='menu', banner=None, red=0.0, cyan=0.0),
            backend, HWND, allow_resume=False, clock=clock, sleep=clock.sleep, out=lambda *_: None,
        )
        self.assertFalse(r_pause['ok'])
        self.assertEqual(r_pause['error'], 'pause_menu_without_allow_resume')
        self.assertEqual(backend.keys, [])

    def test_load_resumes_pause_waits_for_loading_and_pauses_after(self) -> None:
        clock = FakeClock()
        backend = FakeBackend()
        overrides = {
            0: {'state': 'pause_menu', 'state_class': 'menu', 'banner': None, 'red': 0.0, 'cyan': 0.0},
            1: PLAIN,
            2: PLAIN,
            3: {'state': 'loading', 'state_class': 'loading', 'banner': None, 'red': 0.0, 'cyan': 0.0},
            4: {'state': 'loading', 'state_class': 'loading', 'banner': None, 'red': 0.0, 'cyan': 0.0},
        }
        res = Q.run_load(
            lambda: object(), FakeReader(overrides=overrides, **PLAIN), backend, HWND,
            settle_s=0.6, pause_after=True,
            thumb_fn=lambda _: 0.0, diff_fn=lambda a, b: 0.0,
            clock=clock, sleep=clock.sleep, out=lambda *_: None,
        )
        self.assertTrue(res['ok'])
        self.assertEqual(res['transition'], 'loading')
        self.assertEqual(res['taps'], 1)
        self.assertTrue(res['paused'])
        self.assertEqual(backend.keys, [
            (Q.SCAN_ESC, True), (Q.SCAN_ESC, False),
            (Q.SCAN_F9, True), (Q.SCAN_F9, False),
            (Q.SCAN_ESC, True), (Q.SCAN_ESC, False),
        ])

    def test_load_refuses_forbidden_states_and_pin_mismatch(self) -> None:
        clock = FakeClock()
        backend = FakeBackend()
        for bad_state, bad_cls in (('load_list', 'forbidden'), ('main_menu', 'menu'), ('loading', 'loading')):
            res = Q.run_load(
                lambda: object(), FakeReader(state=bad_state, state_class=bad_cls, banner=None, red=0.0, cyan=0.0),
                backend, HWND, thumb_fn=lambda _: 0.0, diff_fn=lambda a, b: 0.0,
                clock=clock, sleep=clock.sleep, out=lambda *_: None,
            )
            self.assertFalse(res['ok'])
            self.assertEqual(res['error'], 'invalid_state_for_quickload')
        self.assertEqual(backend.keys, [])

        with tempfile.TemporaryDirectory() as tmp:
            save_dir = Path(tmp) / 'saves'
            (save_dir / 'QuickSave-3').mkdir(parents=True)
            pin_path = Path(tmp) / 'pin.json'
            pin_path.write_text(json.dumps({'name': 'QuickSave-1', 'mtime_ns': 1}), encoding='utf-8')
            res = Q.run_load(
                lambda: object(), FakeReader(**PLAIN), backend, HWND,
                save_dir=save_dir, pin_path=pin_path, require_pinned=True,
                thumb_fn=lambda _: 0.0, diff_fn=lambda a, b: 0.0,
                clock=clock, sleep=clock.sleep, out=lambda *_: None,
            )
            self.assertFalse(res['ok'])
            self.assertEqual(res['error'], 'pinned_quicksave_mismatch')
            self.assertEqual(backend.keys, [])

    def test_main_refuses_when_heavy_lock_exists(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lock = Path(tmp) / 'heavy.lock'
            lock.write_text('{"pid": 1}', encoding='utf-8')
            rc = Q.main(['load', 'Cyberpunk 2077', '--lock-path', str(lock)])
            self.assertEqual(rc, 2)

    def test_live_hub_mcp_wiring_lists_and_dispatches_quick_tools(self) -> None:
        from agent.service import live_hub as H

        self.assertIn('quicksave_game', H.WHITELISTED_TOOLS)
        self.assertIn('quickload_game', H.WHITELISTED_TOOLS)
        names = {t['name'] for t in H._mcp_tool_definitions()}
        self.assertTrue({'quicksave_game', 'quickload_game'}.issubset(names))

        calls = []

        class StubController:
            def quicksave_game(self, **kw):
                calls.append(('save', kw))
                return {'ok': True, 'action': 'save'}

            def quickload_game(self, **kw):
                calls.append(('load', kw))
                return {'ok': True, 'action': 'load'}

        st1, body1 = H.dispatch_mcp(StubController(), {
            'jsonrpc': '2.0', 'id': 1, 'method': 'tools/call',
            'params': {'name': 'quicksave_game', 'arguments': {'game': 'cyberpunk2077', 'note': 'ManualSave-28'}},
        })
        st2, body2 = H.dispatch_mcp(StubController(), {
            'jsonrpc': '2.0', 'id': 2, 'method': 'tools/call',
            'params': {'name': 'quickload_game', 'arguments': {'game': 'cyberpunk2077', 'pause_after': True}},
        })
        self.assertEqual((st1, st2), (200, 200))
        self.assertFalse(body1['result']['isError'])
        self.assertFalse(body2['result']['isError'])
        self.assertEqual(calls[0][0], 'save')
        self.assertEqual(calls[1][0], 'load')
        self.assertTrue(calls[1][1]['require_pinned'])
        self.assertTrue(calls[1][1]['pause_after'])


if __name__ == '__main__':
    unittest.main()
