"""입력 코어·서버 루프·클라이언트 시험. FakeWinBackend + 가짜 시계 + 가짜 전송 계층만 쓴다.
실제 SendInput, 훅, 프로세스는 쓰지 않는다."""
import ctypes as C
import tempfile
import threading
import time
import unittest
from collections import deque
from pathlib import Path
from types import SimpleNamespace

from agent.contracts import EVENT_DATA, MAX_HOLD_MS, Intent
from agent.harness import keys
from agent.harness.input_client import InputClient
from agent.harness.input_proc import HookThread, InputCore, run_server
from agent.harness.winapi import KBDLLHOOKSTRUCT, FakeWinBackend, bind

W, A = keys.SCANCODES['w'], keys.SCANCODES['a']


class FakeClock:
    def __init__(self):
        self.now = 0

    def __call__(self):
        return self.now

    def advance(self, ms):
        self.now += int(ms * 1_000_000)


def without_clock(data):
    return {k: v for k, v in data.items() if k not in ('proc_ns', 'hook_ns')}


def hold(key='w', ms=0, **kw):
    return Intent('hold', key=key, ms=ms, **kw)


def tap(key='w', ms=50, **kw):
    return Intent('tap', key=key, ms=ms, **kw)


class Rig(unittest.TestCase):
    """코어 하나와 가짜 백엔드. run()은 5 ms 단계로 시계를 돌린다."""

    def setUp(self):
        self.backend = FakeWinBackend()
        self.clock = FakeClock()
        self.events = []
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.stop_file = Path(self.tmp.name) / 'stop'
        self.make_core()

    def make_core(self, **kw):
        kw.setdefault('stop_file', self.stop_file)
        self.core = InputCore(self.backend, bind(self.backend.hwnd, self.backend), self.clock,
                              lambda src, kind, data: self.events.append((src, kind, dict(data))), **kw)

    def run_ms(self, ms, heartbeat=True):
        for i in range(int(ms // 5)):
            self.clock.advance(5)
            if heartbeat and i % 20 == 0:
                self.core.heartbeat()
            self.core.step()

    def kinds(self, kind):
        """시계 필드(proc_ns, hook_ns)를 뺀 data. 그 필드는 raw()로 본다."""
        return [without_clock(d) for d in self.raw(kind)]

    def raw(self, kind):
        return [d for _, k, d in self.events if k == kind]

    def down_names(self):
        return self.backend.down


class TestPositive(Rig):
    def test_tap_is_released_at_deadline_in_5ms_steps(self):
        self.assertEqual(self.core.submit(tap(ms=50)), (True, 'ok'))
        self.assertEqual(self.down_names(), {W})
        self.run_ms(45)
        self.assertEqual(self.down_names(), {W})
        self.run_ms(5)
        self.assertEqual(self.down_names(), set())
        self.assertEqual(self.core.held(), set())
        self.assertEqual(self.kinds('input_released'), [{'keys': ['w'], 'reason': 'tap_end'}])
        self.assertEqual([d['down'] for d in self.kinds('input_sent')], [True, False])
        # tap이 끝난 뒤에도 정상이어야 한다. 2026-11-21 실제 실행에서 tap이 끝날 때마다 오류로 정지했다
        self.assertFalse(self.core.stopped())
        self.assertEqual(self.kinds('stop_latched'), [])
        self.assertEqual(self.core.submit(tap(ms=50)), (True, 'ok'))

    def test_tap_on_held_key_does_not_press_twice(self):
        self.core.submit(hold(ms=200))
        self.core.submit(tap(ms=50))
        self.assertEqual(len([c for c in self.backend.log if c[0] == 'key' and c[3]]), 1)
        self.run_ms(100)
        self.assertEqual(self.down_names(), {W})        # hold의 기한이 더 길다

    def test_hold_deadline_extends_but_never_shortens(self):
        self.core.submit(hold(ms=100))
        self.run_ms(60)
        self.core.submit(hold(ms=100))                  # 기한 160 ms
        self.run_ms(40)
        self.assertEqual(self.down_names(), {W})        # 100 ms 시점에도 눌려 있다
        self.core.submit(hold(ms=20))                   # 짧은 hold는 기한을 줄이지 못한다
        self.run_ms(55)
        self.assertEqual(self.down_names(), {W})
        self.run_ms(10)
        self.assertEqual(self.down_names(), set())
        self.assertEqual(len([c for c in self.backend.log if c[0] == 'key' and c[3]]), 1)

    def test_hold_without_ms_releases_at_max_hold(self):
        self.core.submit(hold(ms=0))
        self.run_ms(MAX_HOLD_MS - 5)
        self.assertEqual(self.down_names(), {W})
        self.run_ms(10)
        self.assertEqual(self.down_names(), set())
        self.assertEqual(self.kinds('input_released')[-1]['reason'], 'hold_expired')

    def test_hold_over_max_is_rejected(self):
        ok, reason = self.core.submit(hold(ms=MAX_HOLD_MS + 1))
        self.assertFalse(ok)
        self.assertIn('bad_intent', reason)
        self.assertEqual(self.backend.log, [])

    def test_release_and_release_all(self):
        self.core.submit(hold('w'))
        self.core.submit(hold('a'))
        self.assertEqual(self.core.submit(Intent('release', key='w')), (True, 'ok'))
        self.assertEqual(self.down_names(), {A})
        self.assertEqual(self.core.submit(Intent('release_all')), (True, 'ok'))
        self.assertEqual(self.down_names(), set())
        self.assertEqual(self.core.held(), set())

    def test_extended_flag_for_arrow_keys(self):
        self.core.submit(tap('left', 20))
        self.assertIn(('key', keys.SCANCODES['left'], True, True), self.backend.log)

    def test_mouse_button_and_move(self):
        self.assertEqual(self.core.submit(Intent('hold', key='mouse_left', ms=100)), (True, 'ok'))
        self.assertIn(('mouse_button', 'mouse_left', True), self.backend.log)
        self.assertEqual(self.core.submit(Intent('move', dx=10, dy=-5)), (True, 'ok'))
        self.assertIn(('mouse_move', 10, -5), self.backend.log)
        self.run_ms(100)
        self.assertEqual(self.down_names(), set())

    def test_point_maps_ratio_into_client_area(self):
        self.assertEqual(self.core.submit(Intent('point', x=0.5, y=0.5)), (True, 'ok'))
        self.assertEqual(self.backend.cursor, (500, 400))
        self.core.submit(Intent('point', x=0.0, y=0.0))
        self.assertEqual(self.backend.cursor, (100, 100))
        self.core.submit(Intent('point', x=1.0, y=1.0))
        self.assertEqual(self.backend.cursor, (899, 699))     # 오른쪽·아래 끝은 영역 안쪽 마지막 픽셀

    def test_events_follow_contract_fields(self):
        self.core.submit(tap(tag='t1'))
        self.core.submit(tap('win'))
        self.core.notify_operator('keyboard')
        self.core.step()
        self.core.stop('api')
        self.core.submit(tap())
        self.run_ms(400, heartbeat=False)
        seen = set()
        for _, kind, data in self.events:
            seen.add(kind)
            wanted = {f.strip() for f in EVENT_DATA[kind].split(',') if f.strip()}
            self.assertLessEqual(wanted, set(data), kind)
        self.assertLessEqual({'input_sent', 'input_released', 'input_rejected', 'stop_latched', 'operator_input'}, seen)
        self.assertEqual([d['tag'] for d in self.kinds('input_sent')][0], 't1')


class TestRejection(Rig):
    def test_unknown_and_reserved_keys_rejected(self):
        for key in ('win', 'W', 'f8', 'f9', 'mouse_x'):
            with self.subTest(key=key):
                ok, reason = self.core.submit(Intent('tap', key=key, ms=50))
                self.assertFalse(ok)
                self.assertIn(reason, ('unknown_key', 'reserved_key'))
        self.assertEqual(self.backend.log, [])
        self.assertFalse(self.core.stopped())
        self.assertEqual(self.kinds('input_rejected')[0], {'reason': 'unknown_key', 'kind': 'tap', 'key': 'win'})

    def test_malformed_intents_rejected_without_stopping(self):
        for bad in (Intent('tap', key='w', ms=5), Intent('jump'), Intent('move', dx=1.5, dy=0), Intent('point', x=2.0, y=0.5), 'tap'):
            with self.subTest(bad=bad):
                self.assertFalse(self.core.submit(bad)[0])
        self.assertEqual(self.backend.log, [])
        self.assertFalse(self.core.stopped())

    def test_identity_mismatch_stops_before_any_input(self):
        pid, exe, created = self.backend.ident
        self.backend.ident = (pid, exe, created + 1)         # 같은 pid, 다른 프로세스
        ok, reason = self.core.submit(tap())
        self.assertEqual((ok, reason), (False, 'identity_changed'))
        self.assertEqual(self.backend.log, [])
        self.assertTrue(self.core.stopped())
        self.assertEqual(self.kinds('stop_latched'), [{'source': 'identity_changed'}])

    def test_identity_change_while_holding_releases_and_stops(self):
        self.core.submit(hold())
        pid, exe, created = self.backend.ident
        self.backend.ident = (pid + 1, exe, created)
        self.run_ms(100)
        self.assertEqual(self.down_names(), set())
        self.assertTrue(self.core.stopped())
        self.assertEqual(self.core.submit(tap()), (False, 'stopped'))

    def test_target_window_gone_stops(self):
        self.core.submit(hold())
        self.backend.ident = None
        self.run_ms(100)
        self.assertEqual(self.down_names(), set())
        self.assertEqual(self.kinds('stop_latched'), [{'source': 'target_gone'}])

    def test_minimized_window_releases_and_rejects(self):
        self.core.submit(hold())
        self.backend.usable = False
        self.run_ms(100)
        self.assertEqual(self.down_names(), set())
        self.assertEqual(self.core.submit(tap()), (False, 'window_unusable'))
        self.assertFalse(self.core.stopped())

    def test_focus_loss_releases_everything_and_rejects(self):
        self.core.submit(hold('w'))
        self.core.submit(hold('a'))
        self.backend.foreground = 999
        self.core.step()                                     # 한 단계(5 ms) 안에 뗀다
        self.assertEqual(self.down_names(), set())
        self.assertEqual(self.core.held(), set())
        self.assertEqual(self.core.submit(tap()), (False, 'not_foreground'))
        self.assertFalse(self.core.stopped())                # 포커스 상실은 래치가 아니다
        self.backend.foreground = self.backend.hwnd
        self.assertEqual(self.core.submit(tap()), (True, 'ok'))

    def test_core_never_takes_focus_by_itself(self):
        self.backend.foreground = 999
        self.assertEqual(self.core.submit(tap()), (False, 'not_foreground'))
        self.core.submit(Intent('point', x=0.5, y=0.5))
        self.run_ms(500)
        self.assertEqual(self.backend.calls('set_foreground'), [])
        self.assertEqual(self.backend.foreground, 999)

    def test_explicit_focus_request(self):
        self.backend.foreground = 999
        self.assertTrue(self.core.focus())
        self.assertEqual(self.backend.calls('set_foreground'), [('set_foreground', self.backend.hwnd)])
        self.backend.foreground = 999
        self.backend.allow_focus = False
        self.assertFalse(self.core.focus())

    def test_focus_refused_when_stopped_or_identity_changed(self):
        self.core.stop('api')
        self.backend.foreground = 999
        self.assertFalse(self.core.focus())
        self.assertEqual(self.backend.calls('set_foreground'), [])

    def test_click_outside_client_is_refused(self):
        self.backend.cursor = (50, 50)
        self.assertEqual(self.core.submit(Intent('tap', key='mouse_left', ms=50)), (False, 'cursor_outside'))
        self.assertEqual(self.backend.log, [])
        self.backend.cursor = (500, 400)
        self.backend.covered_by = 555                        # 다른 창이 커서 위를 덮고 있다
        self.assertEqual(self.core.submit(Intent('tap', key='mouse_left', ms=50)), (False, 'cursor_covered'))
        self.assertEqual(self.backend.log, [])

    def test_held_button_released_when_cursor_leaves_client(self):
        self.core.submit(hold('w'))
        self.core.submit(Intent('hold', key='mouse_left', ms=1000))
        self.backend.cursor = (50, 50)
        self.core.step()
        self.assertNotIn('mouse_left', self.down_names())
        self.assertEqual(self.down_names(), {W})             # 키는 그대로
        self.assertEqual(self.kinds('input_released')[-1], {'keys': ['mouse_left'], 'reason': 'cursor_outside'})

    def test_point_refused_when_obscured_or_no_client(self):
        self.backend.covered_by = 555
        self.assertEqual(self.core.submit(Intent('point', x=0.5, y=0.5)), (False, 'point_obscured'))
        self.backend.covered_by = 0
        self.backend.rect = None
        self.assertEqual(self.core.submit(Intent('point', x=0.5, y=0.5)), (False, 'no_client'))
        self.assertEqual(self.backend.calls('set_cursor'), [])

    def test_move_refused_without_focus(self):
        self.backend.foreground = 999
        self.assertEqual(self.core.submit(Intent('move', dx=5, dy=5)), (False, 'not_foreground'))
        self.assertEqual(self.backend.calls('mouse_move'), [])


class TestStopLatch(Rig):
    def test_stop_during_hold_releases_at_once(self):
        self.core.submit(hold())
        self.core.stop('api')
        self.assertEqual(self.down_names(), set())
        self.assertEqual(self.kinds('stop_latched'), [{'source': 'api'}])
        self.assertTrue(self.core.stopped())

    def test_stop_persists_until_explicit_reset(self):
        self.core.stop('api')
        for _ in range(3):
            self.run_ms(1000)
            self.assertEqual(self.core.submit(tap()), (False, 'stopped'))
            self.assertEqual(self.core.submit(Intent('move', dx=1, dy=1)), (False, 'stopped'))
            self.assertEqual(self.core.submit(Intent('point', x=.5, y=.5)), (False, 'stopped'))
        self.assertEqual(self.backend.log, [])
        self.assertEqual(len(self.kinds('stop_latched')), 1)
        self.assertTrue(self.core.reset_stop())
        self.assertFalse(self.core.stopped())
        self.assertEqual(self.core.submit(tap()), (True, 'ok'))

    def test_one_f8_notification_latches_even_for_a_short_press(self):
        self.core.submit(hold())
        self.core.notify_hotkey('f8')                        # 사람은 이미 키를 뗐다: f8_down()은 False
        self.assertFalse(self.backend.f8_down())
        self.assertTrue(self.core.stopped())                 # step 전에도 정지로 보인다
        self.core.step()
        self.assertEqual(self.down_names(), set())
        self.assertEqual(self.kinds('stop_latched'), [{'source': 'f8'}])
        self.run_ms(500)
        self.assertEqual(self.core.submit(hold()), (False, 'stopped'))
        self.assertTrue(self.core.reset_stop())

    def test_f8_notification_is_seen_by_submit_before_step(self):
        self.core.notify_hotkey('f8')
        self.assertEqual(self.core.submit(tap()), (False, 'stopped'))
        self.assertEqual(self.backend.log, [])

    def test_f8_polling_fallback_when_no_hook(self):
        self.core.submit(hold())
        self.backend.f8 = True
        self.core.step()
        self.assertEqual(self.down_names(), set())
        self.assertEqual(self.kinds('stop_latched'), [{'source': 'f8'}])
        self.assertFalse(self.core.reset_stop())             # F8이 아직 눌려 있다
        self.assertTrue(self.core.stopped())
        self.backend.f8 = False
        self.assertTrue(self.core.reset_stop())

    def test_stop_file_latches_and_reset_removes_it(self):
        self.core.submit(hold())
        self.stop_file.touch()
        self.run_ms(50)
        self.assertEqual(self.down_names(), set())
        self.assertEqual(self.kinds('stop_latched'), [{'source': 'file'}])
        self.assertTrue(self.core.reset_stop())
        self.assertFalse(self.stop_file.exists())
        self.assertEqual(self.core.submit(tap()), (True, 'ok'))

    def test_any_stop_writes_the_stop_file_so_a_restart_stays_stopped(self):
        self.core.submit(hold())
        self.core.notify_hotkey('f8')
        self.run_ms(20)
        self.assertTrue(self.core.stopped())
        self.assertTrue(self.stop_file.exists())             # 프로세스가 다시 떠도 정지로 남는다
        self.make_core()                                     # 입력 프로세스가 다시 시작된 상황
        self.assertEqual(self.core.submit(tap()), (False, 'stopped'))

    def test_alt_and_ctrl_escape_are_refused(self):
        self.assertEqual(self.core.submit(Intent('hold', key='alt', ms=500)), (False, 'reserved_key'))
        self.assertEqual(self.core.submit(Intent('hold', key='ctrl', ms=500)), (True, 'ok'))
        self.assertEqual(self.core.submit(Intent('tap', key='escape', ms=50)), (False, 'system_combo'))
        self.assertNotIn('escape', self.down_names())
        self.core.submit(Intent('release', key='ctrl'))
        self.assertEqual(self.core.submit(Intent('tap', key='escape', ms=50)), (True, 'ok'))

    def test_stop_file_seen_by_submit_immediately(self):
        self.stop_file.touch()
        self.assertEqual(self.core.submit(tap()), (False, 'stopped'))
        self.assertEqual(self.backend.log, [])

    def test_release_is_honored_while_stopped(self):
        self.core.stop('api')
        self.assertEqual(self.core.submit(Intent('release_all')), (True, 'ok'))

    def test_f9_marks_intervention_without_stopping(self):
        self.core.notify_hotkey('f9')
        self.core.step()
        self.assertEqual(self.kinds('intervention_mark'), [{}])
        self.assertFalse(self.core.stopped())


class TestHeartbeat(Rig):
    def test_heartbeat_gap_releases_everything_within_350ms(self):
        self.core.submit(hold('w'))
        self.core.submit(hold('a'))
        released_at = None
        for i in range(1, 71):                               # 하트비트 없이 350 ms
            self.clock.advance(5)
            self.core.step()
            if not self.down_names():
                released_at = i * 5
                break
        self.assertIsNotNone(released_at)
        self.assertLessEqual(released_at, 350)
        self.assertEqual(len(self.kinds('heartbeat_lost')), 1)
        self.assertGreaterEqual(self.kinds('heartbeat_lost')[0]['gap_ms'], 300)
        self.assertFalse(self.core.stopped())                # 래치가 아니다

    def test_rejects_while_lost_and_recovers_with_heartbeat(self):
        self.run_ms(400, heartbeat=False)
        self.assertEqual(self.core.submit(tap()), (False, 'heartbeat_lost'))
        self.core.heartbeat()
        self.assertEqual(self.core.submit(tap()), (True, 'ok'))

    def test_normal_heartbeats_keep_hold_alive(self):
        self.core.submit(hold(ms=2000))
        self.run_ms(1500)
        self.assertEqual(self.down_names(), {W})
        self.assertEqual(self.kinds('heartbeat_lost'), [])

    def test_late_heartbeat_does_not_hide_the_gap(self):
        self.core.submit(hold())
        self.clock.advance(400)                              # step이 못 돈 사이에 하트비트가 늦게 왔다
        self.core.heartbeat()
        self.assertEqual(self.down_names(), set())
        self.assertEqual(len(self.kinds('heartbeat_lost')), 1)


class TestOperator(Rig):
    def test_operator_input_releases_and_pauses_for_2s(self):
        self.core.submit(hold())
        self.core.notify_operator('keyboard')
        self.core.step()
        self.assertEqual(self.down_names(), set())
        self.assertEqual(self.kinds('operator_input'), [{'device': 'keyboard'}])
        self.assertEqual(self.core.submit(tap()), (False, 'operator_pause'))
        self.run_ms(1900)
        self.assertEqual(self.core.submit(tap()), (False, 'operator_pause'))
        self.run_ms(110)
        self.assertEqual(self.core.submit(tap()), (True, 'ok'))
        self.assertFalse(self.core.stopped())

    def test_operator_events_are_rate_limited_but_pause_extends(self):
        for i in range(60):                                  # 300 ms 동안 5 ms마다 사람 입력
            self.clock.advance(5)
            self.core.notify_operator('mouse')
            self.core.heartbeat()
            self.core.step()
        self.assertEqual(len(self.kinds('operator_input')), 2)   # 0 ms와 250 ms
        self.run_ms(1900)
        self.assertEqual(self.core.submit(tap()), (False, 'operator_pause'))   # 마지막 입력 기준으로 2 s

    def test_mouse_notice_right_after_own_point_is_not_operator(self):
        self.core.submit(Intent('point', x=0.5, y=0.5))
        self.core.notify_operator('mouse')
        self.core.step()
        self.assertEqual(self.kinds('operator_input'), [])
        self.assertEqual(self.core.submit(tap()), (True, 'ok'))
        self.run_ms(60)
        self.core.notify_operator('mouse')
        self.core.step()
        self.assertEqual(len(self.kinds('operator_input')), 1)

    def test_notify_ignores_unknown_device(self):
        self.core.notify_operator('gamepad')
        self.core.step()
        self.assertEqual(self.kinds('operator_input'), [])


class TestErrors(Rig):
    def test_injection_error_releases_and_stops(self):
        self.backend.fail_down = True
        ok, reason = self.core.submit(tap())
        self.assertFalse(ok)
        self.assertIn('error', reason)
        self.assertTrue(self.core.stopped())
        self.assertIn(('key', W, False, False), self.backend.log)       # 뗌을 시도했다
        self.assertEqual(self.down_names(), set())
        self.assertEqual(self.kinds('stop_latched'), [{'source': 'error'}])
        self.assertEqual(self.core.submit(tap()), (False, 'stopped'))

    def test_error_midway_releases_keys_already_down(self):
        self.core.submit(hold('w'))
        self.backend.fail_move = True
        self.assertFalse(self.core.submit(Intent('move', dx=5, dy=5))[0])
        self.assertEqual(self.down_names(), set())
        self.assertTrue(self.core.stopped())

    def test_release_keeps_trying_after_error_and_reports_failure(self):
        self.core.submit(hold('a'))
        self.core.submit(hold('w'))
        self.backend.fail_up_names = {W}                     # w의 뗌이 실패한다. 뒤에서부터 떼므로 w를 먼저 시도한다.
        self.core.release_all('api')
        self.assertNotIn(A, self.down_names())               # 실패 뒤에도 a는 뗐다
        self.assertEqual(self.core.held(), {'w'})            # w는 아직 눌린 것으로 센다
        self.assertTrue(self.core.stopped())
        failures = [d for d in self.kinds('input_released') if d['reason'].startswith('release_failed')]
        self.assertTrue(failures)
        self.assertIn('w', failures[0]['reason'])
        self.assertEqual(failures[0]['keys'], [])
        self.backend.fail_up_names = set()                   # 이제 되돌아온다: 재시도가 뗀다
        self.run_ms(600)
        self.assertEqual(self.core.held(), set())
        self.assertEqual(self.down_names(), set())

    def test_release_retry_backs_off(self):
        self.core.submit(hold('w'))
        self.backend.fail_up = True
        self.core.release_all('api')
        before = len(self.backend.calls('key'))
        self.run_ms(1000)
        attempts = len(self.backend.calls('key')) - before
        self.assertLessEqual(attempts, 3)                    # 5 ms마다가 아니라 간격을 두고 시도한다
        self.assertGreaterEqual(attempts, 1)

    def test_backend_exception_in_step_stops(self):
        self.core.submit(hold())

        def boom():
            raise OSError('lost')
        self.backend.foreground_hwnd = boom
        self.core.step()
        self.assertTrue(self.core.stopped())
        self.assertEqual(self.down_names(), set())

    def test_emit_failure_never_breaks_the_core(self):
        def bad_emit(*a):
            raise RuntimeError('timeline down')
        self.make_core()
        self.core._emit_fn = bad_emit
        self.assertEqual(self.core.submit(tap()), (True, 'ok'))
        self.run_ms(60)
        self.assertEqual(self.down_names(), set())


class TestProcClock(Rig):
    """input_sent·stop_latched·input_released는 입력 프로세스 자신의 시계(proc_ns)를 싣는다.
    f8을 훅으로 알면 stop_latched가 hook_ns(훅이 키다운을 본 시각)도 싣는다."""

    def test_input_sent_carries_proc_ns_at_emit(self):
        self.clock.advance(7)
        self.core.submit(tap(ms=50, tag='t'))
        self.run_ms(50)
        sent = self.raw('input_sent')
        self.assertEqual([d['proc_ns'] for d in sent], [7_000_000, 57_000_000])
        self.assertEqual([d['down'] for d in sent], [True, False])
        self.assertEqual({d['tag'] for d in sent}, {'t'})

    def test_move_and_point_carry_proc_ns(self):
        self.clock.advance(3)
        self.core.submit(Intent('move', dx=4, dy=0))
        self.clock.advance(2)
        self.core.submit(Intent('point', x=0.5, y=0.5))
        self.assertEqual([d['proc_ns'] for d in self.raw('input_sent')], [3_000_000, 5_000_000])

    def test_input_released_carries_proc_ns(self):
        self.core.submit(hold(ms=0))
        self.clock.advance(20)
        self.core.release_all('api')
        self.assertEqual([d['proc_ns'] for d in self.raw('input_released')], [20_000_000])

    def test_release_failure_event_also_carries_proc_ns(self):
        self.core.submit(hold())
        self.backend.fail_up = True
        self.clock.advance(9)
        self.core.release_all('api')
        failures = [d for d in self.raw('input_released') if d['reason'].startswith('release_failed')]
        self.assertTrue(failures)
        self.assertEqual({d['proc_ns'] for d in failures}, {9_000_000})

    def test_stop_latched_api_has_proc_ns_and_no_hook_ns(self):
        self.clock.advance(11)
        self.core.stop('api')
        self.assertEqual(self.raw('stop_latched'), [{'source': 'api', 'hook_ns': None, 'proc_ns': 11_000_000}])

    def test_f8_via_hook_reports_hook_ns_and_later_proc_ns(self):
        self.core.submit(hold())
        self.clock.advance(10)
        self.core.notify_hotkey('f8', 10_000_000)            # 훅이 본 시각
        self.clock.advance(5)                                # step이 오기까지 5 ms
        self.core.step()
        self.assertEqual(self.raw('stop_latched'), [{'source': 'f8', 'hook_ns': 10_000_000, 'proc_ns': 15_000_000}])
        released = self.raw('input_released')
        self.assertEqual([d['reason'] for d in released], ['stop'])
        self.assertGreaterEqual(released[0]['proc_ns'], self.raw('stop_latched')[0]['proc_ns'])
        self.assertEqual(self.down_names(), set())

    def test_f8_via_hook_seen_by_submit_has_hook_ns(self):
        self.core.notify_hotkey('f8', 4_000_000)
        self.clock.advance(6)
        self.core.submit(tap())
        self.assertEqual(self.raw('stop_latched')[0]['hook_ns'], 4_000_000)

    def test_f8_polling_fallback_has_no_hook_ns(self):
        self.core.submit(hold())
        self.backend.f8 = True
        self.clock.advance(5)
        self.core.step()
        self.assertEqual(self.raw('stop_latched'), [{'source': 'f8', 'hook_ns': None, 'proc_ns': 5_000_000}])

    def test_hook_time_arriving_after_the_drain_is_kept_by_the_poll_path(self):
        self.core.submit(hold())

        def f8_down():                                       # 드레인이 끝난 뒤 훅이 알리고, 같은 단계의 폴링도 F8을 본다
            self.core.notify_hotkey('f8', 123)
            return True
        self.backend.f8_down = f8_down
        self.clock.advance(5)
        self.core.step()
        self.assertEqual(self.raw('stop_latched'), [{'source': 'f8', 'hook_ns': 123, 'proc_ns': 5_000_000}])

    def test_hotkey_without_time_gives_none(self):
        self.core.notify_hotkey('f8')
        self.core.step()
        self.assertIsNone(self.raw('stop_latched')[0]['hook_ns'])

    def test_first_hook_time_wins_within_one_drain(self):
        self.core.notify_hotkey('f8', 100)
        self.core.notify_hotkey('f8', 200)                   # 키 반복 등으로 같은 틱에 다시 알려도 처음 시각
        self.core.step()
        self.assertEqual(self.raw('stop_latched')[0]['hook_ns'], 100)

    def test_hook_time_does_not_leak_into_the_next_latch(self):
        self.core.notify_hotkey('f8', 100)
        self.core.step()
        self.assertTrue(self.core.reset_stop())
        self.core.stop('api')
        self.core.notify_hotkey('f8', 300)
        self.core.step()
        self.assertTrue(self.core.reset_stop())
        self.core.notify_hotkey('f8')
        self.core.step()
        self.assertEqual([d['hook_ns'] for d in self.raw('stop_latched')], [100, None, None])

    def test_f9_does_not_leave_a_hook_time_for_f8(self):
        self.core.notify_hotkey('f9', 50)
        self.core.step()
        self.core.stop('file')
        self.assertIsNone(self.raw('stop_latched')[0]['hook_ns'])

    def test_other_events_are_unchanged(self):
        self.core.notify_operator('keyboard')
        self.core.step()
        self.core.submit(Intent('tap', key='win', ms=50))
        for d in self.raw('operator_input') + self.raw('input_rejected'):
            self.assertNotIn('proc_ns', d)

    def test_every_clocked_event_lists_its_fields_in_the_contract(self):
        self.core.submit(hold())
        self.core.notify_hotkey('f8', 1)
        self.core.step()
        for kind in ('input_sent', 'input_released', 'stop_latched'):
            wanted = {f.strip() for f in EVENT_DATA[kind].split(',') if f.strip()}
            self.assertIn('proc_ns', wanted)
            for d in self.raw(kind):
                self.assertEqual(set(d) & {'proc_ns', 'hook_ns'}, wanted & {'proc_ns', 'hook_ns'}, kind)
        self.assertIn('hook_ns', EVENT_DATA['stop_latched'])


class TestHookTime(unittest.TestCase):
    """HookThread._keyboard는 F8 키다운을 본 시각을 time.perf_counter_ns()로 찍어 콜백에 넘긴다. Win32는 쓰지 않는다."""

    def make(self, got):
        hook = HookThread(lambda name, t: got.append((name, t)), lambda dev: got.append((dev, None)))
        hook._api = SimpleNamespace(u=SimpleNamespace(CallNextHookEx=lambda *a: 0))
        return hook

    def press(self, hook, vk, wparam=0x0100, flags=0):
        info = KBDLLHOOKSTRUCT(vk, 0, flags, 0, 0)
        return hook._keyboard(0, wparam, C.addressof(info))

    def test_f8_keydown_passes_the_hook_time(self):
        got = []
        hook = self.make(got)
        before = time.perf_counter_ns()
        self.press(hook, 0x77, flags=0x10)                   # 주입된 키다운
        after = time.perf_counter_ns()
        self.assertEqual([n for n, _ in got], ['f8'])
        self.assertTrue(before <= got[0][1] <= after)

    def test_keyup_and_other_keys_do_not_notify(self):
        got = []
        hook = self.make(got)
        self.press(hook, 0x77, wparam=0x0101, flags=0x10)    # WM_KEYUP
        self.press(hook, 0x41, flags=0x10)
        self.assertEqual(got, [])

    def test_physical_key_still_reports_operator(self):
        got = []
        hook = self.make(got)
        self.press(hook, 0x41)
        self.assertEqual(got, [('keyboard', None)])


# ---------------------------------------------------------------- 서버 루프

class ScriptedConn:
    """가짜 파이프. poll(timeout)이 가짜 시계를 timeout만큼 진행시키고 그 시각의 예약 동작을 실행한다."""

    def __init__(self, clock):
        self.clock = clock
        self.inbox = deque()
        self.sent = []
        self.schedule = []          # (ms, 동작)
        self.eof = False
        self.closed = False

    def at(self, ms, action):
        self.schedule.append((ms, action))
        return self

    def poll(self, timeout=0):
        if not self.inbox and timeout:
            self.clock.advance(timeout * 1000)
        for item in [s for s in self.schedule if s[0] * 1_000_000 <= self.clock.now]:
            self.schedule.remove(item)
            item[1]()
        if self.inbox:
            return True
        if self.eof:
            raise EOFError
        return False

    def recv(self):
        if not self.inbox and self.eof:
            raise EOFError
        return self.inbox.popleft()

    def send(self, msg):
        self.sent.append(msg)

    def close(self):
        self.closed = True

    def push(self, msg):
        return lambda: self.inbox.append(msg)

    def hangup(self):
        self.eof = True


class TestServer(unittest.TestCase):
    def setUp(self):
        self.backend = FakeWinBackend()
        self.clock = FakeClock()
        self.conn = ScriptedConn(self.clock)
        self.target = bind(self.backend.hwnd, self.backend)

    def serve(self):
        run_server(self.conn, self.target, None, backend=self.backend, clock=self.clock, hooks=False, async_send=False)

    def events(self, kind):
        return [without_clock(d) for d in self.raw_events(kind)]

    def raw_events(self, kind):
        return [m[3] for m in self.conn.sent if m[0] == 'event' and m[2] == kind]

    def test_pipe_closing_releases_everything_and_ends(self):
        c = self.conn
        c.at(0, c.push(('heartbeat',))).at(0, c.push(('intent', hold('w')))).at(0, c.push(('intent', hold('a'))))
        c.at(100, c.hangup)
        self.serve()                                          # 반환했다 = 루프가 끝났다
        self.assertEqual(self.backend.down, set())
        self.assertIn(('key', W, False, True), self.backend.log)
        self.assertIn(('key', W, False, False), self.backend.log)
        self.assertTrue(c.closed)
        self.assertIn({'keys': ['a', 'w'], 'reason': 'shutdown'}, self.events('input_released'))

    def test_close_message_releases_and_ends(self):
        c = self.conn
        c.at(0, c.push(('intent', hold('w')))).at(50, c.push(('release_all',))).at(60, c.push(('intent', hold('a'))))
        c.at(80, c.push(('close',)))
        self.serve()
        self.assertEqual(self.backend.down, set())
        self.assertEqual(self.conn.sent[0], ('ready', 'disabled'))

    def test_loop_steps_core_so_tap_ends_without_new_messages(self):
        c = self.conn
        c.at(0, c.push(('intent', tap('w', 50)))).at(0, c.push(('heartbeat',)))
        released_at = []

        def probe():
            pressed = any(call[0] == 'key' and call[3] for call in self.backend.log)
            if pressed and not self.backend.down and not released_at:
                released_at.append(self.clock.now // 1_000_000)
        for ms in range(5, 120, 5):
            c.at(ms, probe)
        c.at(120, c.hangup)
        self.serve()
        self.assertTrue(released_at)
        self.assertLessEqual(released_at[0], 65)

    def test_missing_heartbeats_release_even_while_pipe_stays_open(self):
        c = self.conn
        c.at(0, c.push(('intent', hold('w')))).at(400, c.hangup)
        seen = []
        c.at(350, lambda: seen.append(set(self.backend.down)))
        self.serve()
        self.assertEqual(seen, [set()])
        self.assertEqual(len(self.events('heartbeat_lost')), 1)

    def test_focus_and_reset_stop_are_answered(self):
        c = self.conn
        self.backend.foreground = 999
        c.at(0, c.push(('focus', 1))).at(10, c.push(('stop',))).at(20, c.push(('reset_stop', 2)))
        c.at(30, c.hangup)
        self.serve()
        replies = {m[1]: m[2] for m in c.sent if m[0] == 'reply'}
        self.assertEqual(replies, {1: True, 2: True})
        self.assertEqual(self.events('stop_latched'), [{'source': 'api'}])

    def test_malformed_message_fails_closed(self):
        c = self.conn
        c.at(0, c.push(('intent', hold('w')))).at(10, c.push(('intent',))).at(30, c.hangup)
        self.serve()
        self.assertEqual(self.backend.down, set())
        self.assertEqual(self.events('stop_latched'), [{'source': 'error'}])

    def test_events_sent_to_the_parent_carry_proc_ns(self):
        c = self.conn
        c.at(0, c.push(('intent', tap('w', 50)))).at(0, c.push(('heartbeat',))).at(10, c.push(('stop',)))
        c.at(30, c.hangup)
        self.serve()
        sent, latched = self.raw_events('input_sent'), self.raw_events('stop_latched')
        self.assertEqual([d['down'] for d in sent], [True, False])
        self.assertTrue(all(isinstance(d['proc_ns'], int) for d in sent))
        self.assertLessEqual(sent[0]['proc_ns'], latched[0]['proc_ns'])
        self.assertEqual(latched[0]['hook_ns'], None)

    def test_unknown_message_tag_is_ignored(self):
        c = self.conn
        c.at(0, c.push(('hello',))).at(0, c.push('junk')).at(10, c.hangup)
        self.serve()
        self.assertEqual(self.events('stop_latched'), [])


# ---------------------------------------------------------------- 클라이언트

class ThreadConn:
    """스레드 안전 가짜 파이프. gate가 닫혀 있으면 send가 막힌다(자식이 안 읽는 상황)."""

    def __init__(self, auto_reply=None):
        self._cv = threading.Condition()
        self._in = deque()
        self.sent = []
        self.gate = threading.Event()
        self.gate.set()
        self.closed = False
        self.auto_reply = auto_reply or {}      # 제어 메시지 이름 -> 답

    def feed(self, msg):
        with self._cv:
            self._in.append(msg)
            self._cv.notify_all()

    def poll(self, timeout=0):
        with self._cv:
            if not self._in and not self.closed and timeout:
                self._cv.wait(timeout)
            if not self._in and self.closed:
                raise EOFError
            return bool(self._in)

    def recv(self):
        with self._cv:
            return self._in.popleft()

    def send(self, msg):
        self.gate.wait(5)
        if self.closed:
            raise BrokenPipeError
        with self._cv:
            self.sent.append(msg)
        if msg[0] in self.auto_reply:
            self.feed(('reply', msg[1], self.auto_reply[msg[0]]))

    def close(self):
        with self._cv:
            self.closed = True
            self._cv.notify_all()

    def names(self):
        with self._cv:
            return [m[0] for m in self.sent]


def wait_until(predicate, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.005)
    return predicate()


class TestClient(unittest.TestCase):
    def make(self, conn=None, ready=True, **kw):
        backend = FakeWinBackend()
        self.conn = conn or ThreadConn()
        self.events = []
        kw.setdefault('heartbeat_ms', 10)
        self.client = InputClient(bind(backend.hwnd, backend), emit=lambda *a: self.events.append(a),
                                  conn=self.conn, **kw)
        self.addCleanup(self.client.close)
        self.client.start()
        if ready:
            self.client._ready.set()                         # 자식이 준비를 알린 뒤의 상태
        return self.client

    def test_send_is_refused_until_the_child_is_ready(self):
        client = self.make(ready=False)
        self.assertFalse(client.send(tap()))                 # 준비 전의 의도는 쌓아 두지 않는다
        client._ready.set()
        self.assertTrue(client.send(tap()))

    def test_send_never_blocks_when_queue_is_full(self):
        conn = ThreadConn()
        conn.gate.clear()                                    # 자식이 아무것도 읽지 않는다
        client = self.make(conn, queue_size=4)
        started = time.monotonic()
        results = [client.send(tap()) for _ in range(50)]
        self.assertLess(time.monotonic() - started, 1.0)
        self.assertLessEqual(results.count(True), 4)
        self.assertIn(False, results)
        self.assertEqual(results[:1], [True])
        self.assertIn('queue_full', [d['reason'] for _, k, d in self.events if k == 'input_rejected'])
        conn.gate.set()

    def test_release_all_drops_queued_intents_and_goes_first(self):
        conn = ThreadConn()
        conn.gate.clear()
        client = self.make(conn, queue_size=8, heartbeat_ms=10_000)
        for _ in range(5):
            client.send(tap())
        client.release_all()
        conn.gate.set()
        self.assertTrue(wait_until(lambda: 'release_all' in conn.names()))
        self.assertNotIn('intent', conn.names())             # 대기 중이던 의도는 버려졌다

    def test_heartbeats_are_sent_periodically(self):
        self.make()
        self.assertTrue(wait_until(lambda: self.conn.names().count('heartbeat') >= 3))

    def test_send_false_when_stopped_and_after_reset_true(self):
        conn = ThreadConn(auto_reply={'reset_stop': True})
        client = self.make(conn)
        self.assertTrue(client.send(tap()))
        client._handle(('event', 'input', 'stop_latched', {'source': 'f8'}))
        self.assertTrue(client.stopped())
        self.assertFalse(client.send(tap()))
        self.assertTrue(client.reset_stop())
        self.assertFalse(client.stopped())
        self.assertTrue(client.send(tap()))
        self.assertIn(('input', 'stop_latched', {'source': 'f8'}), self.events)   # 사건은 그대로 전달된다

    def test_reset_stop_failure_keeps_stopped(self):
        client = self.make(ThreadConn(auto_reply={'reset_stop': False}))
        client.stop()
        self.assertTrue(client.stopped())
        self.assertFalse(client.reset_stop())
        self.assertTrue(client.stopped())
        self.assertIn('stop', self.conn.names())

    def test_focus_is_explicit_request(self):
        client = self.make(ThreadConn(auto_reply={'focus': True}))
        self.assertNotIn('focus', self.conn.names())
        self.assertTrue(client.focus())
        self.assertIn('focus', self.conn.names())

    def test_bad_and_unknown_intents_never_leave_the_process(self):
        client = self.make()
        self.assertFalse(client.send(Intent('tap', key='w', ms=1)))
        self.assertFalse(client.send(tap('win')))
        self.assertFalse(client.send('tap'))
        self.client.release_all()
        wait_until(lambda: 'release_all' in self.conn.names())
        self.assertNotIn('intent', self.conn.names())

    def test_hook_status_reported_by_ready_message(self):
        client = self.make(ready=False)
        self.assertIsNone(client.hook_status)
        self.conn.feed(('ready', 'failed:keyboard:5'))
        self.assertTrue(client.wait_ready(2))
        self.assertEqual(client.hook_status, 'failed:keyboard:5')

    def test_close_releases_then_closes_and_is_idempotent(self):
        client = self.make()
        client.send(hold())
        client.close()
        client.close()
        names = self.conn.names()
        self.assertEqual(names[-2:], ['release_all', 'close'])
        self.assertFalse(client.send(tap()))

    def test_lost_child_stops_and_parent_releases_possibly_held_keys(self):
        released = []
        client = self.make(fallback_release=lambda ks: released.append(list(ks)) or [])
        client.send(hold('w'))
        client.send(tap('a'))
        self.assertTrue(wait_until(lambda: self.conn.names().count('intent') == 2))
        self.conn.close()                                    # 자식이 예고 없이 사라졌다
        self.assertTrue(wait_until(client.stopped))
        self.assertTrue(wait_until(lambda: released))
        self.assertEqual(released, [['a', 'w']])
        self.assertFalse(client.send(tap()))
        self.assertIn(('input', 'stop_latched', {'source': 'error'}), self.events)
        self.assertTrue(wait_until(lambda: ('input', 'input_released', {'keys': ['a', 'w'], 'reason': 'child_lost'})
                                   in self.events))

    def test_released_events_clear_the_possibly_held_set(self):
        released = []
        client = self.make(fallback_release=lambda ks: released.append(list(ks)) or [])
        client.send(tap('w'))
        client.send(tap('a'))
        self.assertTrue(wait_until(lambda: self.conn.names().count('intent') == 2))
        client._handle(('event', 'input', 'input_released', {'keys': ['w'], 'reason': 'tap_end'}))
        self.conn.close()
        self.assertTrue(wait_until(lambda: released))
        self.assertEqual(released, [['a']])

    def test_fallback_failure_is_reported(self):
        client = self.make(fallback_release=lambda ks: list(ks))
        client.send(hold('w'))
        self.assertTrue(wait_until(lambda: self.conn.names().count('intent') == 1))
        self.conn.close()
        self.assertTrue(wait_until(lambda: any(k == 'input_released' and 'release_failed' in d['reason']
                                               for _, k, d in self.events)))


if __name__ == '__main__':
    unittest.main()
