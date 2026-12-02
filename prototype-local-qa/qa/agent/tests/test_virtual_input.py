"""가상 입력 클라이언트 시험. 프로세스 안의 가짜 게임 서버(루프백 TCP)로 프로토콜을 흉내 낸다."""
import itertools
import json
import os
import socket
import tempfile
import threading
import time
import unittest

from agent.contracts import EVENT_DATA, MOUSE_KEYS, Actuator, Intent
from agent.harness import keys as keytable
from agent.harness.virtual_input import (
    LOOPBACK, VirtualInputClient, VirtualLink, VirtualWinBackend,
)
from agent.harness.winapi import BACKEND_METHODS

SEQ_TYPES = ('key', 'move', 'point', 'release_all')


def wait_until(pred, timeout=2.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.005)
    return pred()


def free_port():
    s = socket.socket()
    s.bind((LOOPBACK, 0))
    port = s.getsockname()[1]
    s.close()
    return port


class FakeGame:
    """게임 쪽 수신기 흉내. hello 확인 -> ready, 받은 메시지를 기록하고 seq가 있는 것에 ack/nack."""

    def __init__(self, token='tok12345', port=0, ack_delay_ns=2_000_000):
        self.token = token
        self.ack_delay_ns = ack_delay_ns
        self.ack = True
        self.nack_reason = None             # 있으면 key 메시지에 nack
        self.received = []                  # hello 이후 받은 메시지
        self.hellos = []
        self._lock = threading.Lock()
        self._wlock = threading.Lock()
        self._conn = None
        self._frame = 0
        self._stop = threading.Event()
        self.connected = threading.Event()
        self._srv = socket.socket()
        self._srv.bind((LOOPBACK, port))
        self._srv.listen(1)
        self._srv.settimeout(0.1)
        self.port = self._srv.getsockname()[1]
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self):
        while not self._stop.is_set():
            try:
                conn, _ = self._srv.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            self._handle(conn)

    def _handle(self, conn):
        conn.settimeout(0.1)
        with self._lock:
            self._conn = conn
        buf = b''
        first = True
        try:
            while not self._stop.is_set():
                try:
                    data = conn.recv(4096)
                except socket.timeout:
                    continue
                except OSError:
                    return
                if not data:
                    return
                buf += data
                while b'\n' in buf:
                    line, buf = buf.split(b'\n', 1)
                    msg = json.loads(line.decode('utf-8'))
                    if first:
                        first = False
                        with self._lock:
                            self.hellos.append(msg)
                        if msg.get('token') != self.token or msg.get('v') != 0:
                            self.push({'type': 'error', 'reason': 'bad_token'})
                            return
                        self.push({'type': 'ready', 'v': 0, 'game': 'fakegame', 'pid': 4321, 'build': 'b1',
                                   'keys': sorted(keytable.SCANCODES) + list(MOUSE_KEYS)})
                        self.connected.set()
                        continue
                    with self._lock:
                        self.received.append(msg)
                    self._reply(msg)
        finally:
            try:
                conn.close()
            except OSError:
                pass
            with self._lock:
                self._conn = None

    def _reply(self, msg):
        if msg.get('type') not in SEQ_TYPES:
            return
        if self.nack_reason and msg['type'] == 'key':
            self.push({'type': 'nack', 'seq': msg['seq'], 'reason': self.nack_reason})
        elif self.ack:
            self._frame += 1
            self.push({'type': 'ack', 'seq': msg['seq'], 'frame': self._frame,
                       't_ns': msg['t_ns'] + self.ack_delay_ns})

    def push(self, msg):
        with self._lock:
            conn = self._conn
        if conn is None:
            return
        with self._wlock:
            try:
                conn.sendall(json.dumps(msg).encode('utf-8') + b'\n')
            except OSError:
                pass

    def drop(self):
        """게임이 연결을 끊는다."""
        with self._lock:
            conn = self._conn
        if conn is not None:
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def of_type(self, kind):
        with self._lock:
            return [m for m in self.received if m.get('type') == kind]

    def inputs(self):
        with self._lock:
            return [m for m in self.received if m.get('type') in SEQ_TYPES]

    def close(self):
        self._stop.set()
        self.drop()
        try:
            self._srv.close()
        except OSError:
            pass
        self._thread.join(1.0)


class Events:
    """emit 대용. 사건을 모은다."""

    def __init__(self):
        self._lock = threading.Lock()
        self.items = []

    def __call__(self, src, kind, data):
        with self._lock:
            self.items.append((src, kind, dict(data)))

    def of(self, kind):
        """그 종류의 (src, data). 입력 코어의 시각 필드(proc_ns, hook_ns)는 뺀다(test_input_proc가 따로 본다)."""
        with self._lock:
            return [(s, {f: v for f, v in d.items() if f not in ('proc_ns', 'hook_ns')})
                    for s, k, d in self.items if k == kind]

    def count(self, kind):
        return len(self.of(kind))


class StubLink:
    def __init__(self):
        self.sent = []

    def send(self, message):
        self.sent.append(dict(message))
        return len(self.sent)


class LinkTest(unittest.TestCase):
    def setUp(self):
        self.game = FakeGame()
        self.addCleanup(self.game.close)

    def link(self, **kw):
        kw.setdefault('connect_timeout_s', 2.0)
        link = VirtualLink(LOOPBACK, self.game.port, kw.pop('token', self.game.token), 'sess-1', **kw)
        self.addCleanup(link.close)
        return link

    def test_connect_sends_hello_and_keeps_ready(self):
        link = self.link()
        link.connect()
        hello = self.game.hellos[0]
        self.assertEqual((hello['type'], hello['v'], hello['session'], hello['agent'], hello['token']),
                         ('hello', 0, 'sess-1', 'seungminqa', self.game.token))
        self.assertEqual((link.ready['game'], link.ready['pid'], link.ready['build']), ('fakegame', 4321, 'b1'))
        self.assertIn('a', link.ready['keys'])

    def test_bad_token_raises_with_reason(self):
        link = self.link(token='wrongtoken')
        with self.assertRaises(ConnectionError) as cm:
            link.connect()
        self.assertIn('bad_token', str(cm.exception))
        with self.assertRaises(ConnectionError):
            link.send({'type': 'heartbeat'})

    def test_non_loopback_host_rejected(self):
        with self.assertRaises(ValueError):
            VirtualLink('192.168.0.5', self.game.port, 'tok12345', 's')
        with self.assertRaises(ValueError):
            VirtualLink('localhost', self.game.port, 'tok12345', 's')
        with self.assertRaises(ValueError):
            VirtualInputClient(self.game.port, 'tok12345', host='0.0.0.0')

    def test_connect_times_out_when_nobody_listens(self):
        link = VirtualLink(LOOPBACK, free_port(), 'tok12345', 's', connect_timeout_s=0.3)
        t0 = time.monotonic()
        with self.assertRaises(ConnectionError):
            link.connect()
        self.assertLess(time.monotonic() - t0, 2.0)

    def test_connect_retries_until_game_listens(self):
        port = free_port()
        link = VirtualLink(LOOPBACK, port, 'tok12345', 's', connect_timeout_s=4.0)
        self.addCleanup(link.close)
        errors = []

        def run():
            try:
                link.connect()
            except Exception as exc:
                errors.append(exc)

        t = threading.Thread(target=run)
        t.start()
        time.sleep(0.3)
        late = FakeGame(port=port)
        self.addCleanup(late.close)
        t.join(5.0)
        self.assertEqual(errors, [])
        self.assertEqual(link.ready['game'], 'fakegame')

    def test_send_assigns_seq_and_t_ns(self):
        ticks = itertools.count(1000, 10)
        link = self.link(clock=lambda: next(ticks))
        link.connect()
        self.assertEqual(link.send({'type': 'key', 'key': 'a', 'down': True}), 1)
        self.assertEqual(link.send({'type': 'move', 'dx': 1, 'dy': 2}), 2)
        self.assertEqual(link.send({'type': 'heartbeat'}), 0)
        self.assertTrue(wait_until(lambda: len(self.game.received) >= 3))
        key, move, hb = self.game.received[:3]
        self.assertEqual((key['seq'], key['t_ns']), (1, 1000))
        self.assertEqual((move['seq'], move['t_ns']), (2, 1010))
        self.assertNotIn('seq', hb)
        self.assertEqual(hb['t_ns'], 1020)

    def test_ack_latency_stats(self):
        acks = []
        link = self.link(on_ack=lambda seq, frame, ms: acks.append((seq, frame, ms)))
        link.connect()
        for ms in range(1, 21):
            self.game.ack_delay_ns = ms * 1_000_000
            link.send({'type': 'key', 'key': 'a', 'down': ms % 2 == 1})
            self.assertTrue(wait_until(lambda: len(acks) >= ms))
        s = link.stats()
        self.assertEqual((s['sent'], s['acks'], s['nacks'], s['unacked']), (20, 20, 0, 0))
        self.assertAlmostEqual(s['latency_p50_ms'], 10.0)
        self.assertAlmostEqual(s['latency_p95_ms'], 19.0)
        self.assertAlmostEqual(s['latency_max_ms'], 20.0)
        self.assertEqual([a[0] for a in acks], list(range(1, 21)))

    def test_nack_and_unacked_counts(self):
        nacks = []
        link = self.link(on_nack=lambda seq, reason, sent: nacks.append((seq, reason, sent)))
        link.connect()
        self.game.nack_reason = 'unknown_key'
        link.send({'type': 'key', 'key': 'zz', 'down': True})
        self.assertTrue(wait_until(lambda: nacks))
        self.assertEqual(nacks[0], (1, 'unknown_key', {'type': 'key', 'key': 'zz'}))
        self.game.nack_reason = None
        self.game.ack = False
        for _ in range(3):
            link.send({'type': 'move', 'dx': 1, 'dy': 1})
        s = link.stats()
        self.assertEqual((s['sent'], s['nacks'], s['unacked']), (4, 1, 3))
        self.assertIsNone(link.stats()['latency_p50_ms'])

    def test_lost_callback_and_send_raises_after_drop(self):
        lost = []
        link = self.link(on_lost=lost.append)
        link.connect()
        self.game.drop()
        self.assertTrue(wait_until(lambda: lost))
        self.assertTrue(link.lost)
        with self.assertRaises(ConnectionError):
            link.send({'type': 'key', 'key': 'a', 'down': True})

    def test_close_sends_bye_without_lost_callback(self):
        lost = []
        link = self.link(on_lost=lost.append)
        link.connect()
        link.close()
        self.assertTrue(wait_until(lambda: self.game.of_type('bye')))
        time.sleep(0.05)
        self.assertEqual(lost, [])
        link.close()


class BackendTest(unittest.TestCase):
    def setUp(self):
        self.link = StubLink()
        self.b = VirtualWinBackend(self.link)

    def test_has_every_backend_method(self):
        for name in BACKEND_METHODS:
            self.assertTrue(callable(getattr(self.b, name, None)), name)

    def test_fixed_answers(self):
        b = self.b
        self.assertEqual(b.foreground_hwnd(), 1)
        self.assertIsNotNone(b.identity(1))
        self.assertEqual(b.identity(1), b.identity(1))
        self.assertIsNone(b.identity(2))
        self.assertTrue(b.window_usable(1))
        self.assertEqual(b.client_rect(1), VirtualWinBackend.RECT)
        self.assertEqual(b.root_window_at(5, 5), 1)
        self.assertTrue(b.set_foreground(1))
        l, t, r, bt = VirtualWinBackend.RECT
        self.assertEqual(b.cursor_pos(), ((l + r) // 2, (t + bt) // 2))
        self.assertEqual(VirtualWinBackend(self.link, target_hwnd=77).foreground_hwnd(), 77)

    def test_f8_injectable(self):
        flag = {'v': False}
        b = VirtualWinBackend(self.link, f8_down=lambda: flag['v'])
        self.assertFalse(b.f8_down())
        flag['v'] = True
        self.assertTrue(b.f8_down())
        self.assertIsInstance(self.b.f8_down(), bool)      # 실제 GetAsyncKeyState 경로

    def test_every_table_key_round_trips_scancode(self):
        for name in keytable.SCANCODES:
            scan, ext = keytable.scancode(name)
            self.b.key(scan, True, ext)
            self.assertEqual(self.link.sent[-1], {'type': 'key', 'key': name, 'down': True}, name)

    def test_key_up_and_unknown_scancode(self):
        self.b.key(0x1e, False, False)
        self.assertEqual(self.link.sent[-1], {'type': 'key', 'key': 'a', 'down': False})
        with self.assertRaises(ValueError):
            self.b.key(0x4b, True, False)       # 확장 플래그 없는 0x4b는 표에 없다
        with self.assertRaises(ValueError):
            self.b.key(0x7f, True, False)
        self.assertEqual(len(self.link.sent), 1)

    def test_mouse_messages(self):
        for name in MOUSE_KEYS:
            self.b.mouse_button(name, True)
            self.assertEqual(self.link.sent[-1], {'type': 'key', 'key': name, 'down': True})
        with self.assertRaises(ValueError):
            self.b.mouse_button('mouse_x', True)
        self.b.mouse_move(5, -3)
        self.assertEqual(self.link.sent[-1], {'type': 'move', 'dx': 5, 'dy': -3})

    def test_set_cursor_sends_ratio_and_remembers(self):
        r = VirtualWinBackend.RECT
        self.b.set_cursor(r[0], r[1])
        self.assertEqual((self.link.sent[-1]['x'], self.link.sent[-1]['y']), (0.0, 0.0))
        self.b.set_cursor(r[2] - 1, r[3] - 1)
        self.assertEqual((self.link.sent[-1]['x'], self.link.sent[-1]['y']), (1.0, 1.0))
        self.assertEqual(self.b.cursor_pos(), (r[2] - 1, r[3] - 1))
        self.assertEqual(self.link.sent[-1]['type'], 'point')

    def test_send_failure_propagates(self):
        class Dead:
            def send(self, message):
                raise ConnectionError('gone')
        with self.assertRaises(ConnectionError):
            VirtualWinBackend(Dead()).key(0x1e, True, False)


class ClientTest(unittest.TestCase):
    def setUp(self):
        self.game = FakeGame()
        self.addCleanup(self.game.close)
        self.events = Events()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def client(self, **kw):
        kw.setdefault('f8_down', lambda: False)
        c = VirtualInputClient(self.game.port, self.game.token, emit=self.events, connect_timeout_s=2.0, **kw)
        c.start()
        self.addCleanup(c.close)
        return c

    def keys(self):
        return [(m['key'], m['down']) for m in self.game.of_type('key')]

    def test_is_actuator_with_session_runner_surface(self):
        c = self.client(session='s1')
        self.assertIsInstance(c, Actuator)
        self.assertTrue(c.wait_ready(0.1))
        self.assertEqual(c.hook_status, 'virtual')
        self.assertTrue(c.focus())
        self.assertEqual(c.ready_info, {'game': 'fakegame', 'pid': 4321, 'build': 'b1'})
        self.assertEqual(self.game.hellos[0]['session'], 's1')
        self.assertFalse(c.stopped())

    def test_start_failure_raises_connection_error(self):
        c = VirtualInputClient(self.game.port, 'wrongtoken', connect_timeout_s=1.0)
        with self.assertRaises(ConnectionError):
            c.start()
        self.assertFalse(c.send(Intent('tap', key='a', ms=40)))
        c.close()

    def test_tap_sends_down_then_up_after_deadline(self):
        c = self.client()
        self.assertTrue(c.send(Intent('tap', key='a', ms=40)))
        self.assertTrue(wait_until(lambda: len(self.keys()) >= 2))
        self.assertEqual(self.keys(), [('a', True), ('a', False)])
        down, up = self.game.of_type('key')
        self.assertGreaterEqual(up['t_ns'] - down['t_ns'], 30_000_000)
        self.assertEqual(self.events.of('input_released')[0], ('input', {'keys': ['a'], 'reason': 'tap_end'}))

    def test_hold_stays_down_until_release(self):
        c = self.client()
        self.assertTrue(c.send(Intent('hold', key='left', ms=0)))
        self.assertTrue(wait_until(lambda: self.keys() == [('left', True)]))
        time.sleep(0.1)
        self.assertEqual(self.keys(), [('left', True)])
        self.assertEqual(c.stats()['held'], ['left'])
        self.assertTrue(c.send(Intent('release', key='left')))
        self.assertTrue(wait_until(lambda: self.keys() == [('left', True), ('left', False)]))
        self.assertTrue(wait_until(lambda: c.stats()['held'] == []))

    def test_hold_expires_by_itself(self):
        c = self.client()
        c.send(Intent('hold', key='d', ms=50))
        self.assertTrue(wait_until(lambda: self.keys() == [('d', True), ('d', False)]))
        self.assertEqual(self.events.of('input_released')[0][1]['reason'], 'hold_expired')

    def test_move(self):
        c = self.client()
        self.assertTrue(c.send(Intent('move', dx=12, dy=-7)))
        self.assertTrue(wait_until(lambda: self.game.of_type('move')))
        m = self.game.of_type('move')[0]
        self.assertEqual((m['dx'], m['dy']), (12, -7))

    def test_point_goes_out_as_ratio(self):
        c = self.client()
        self.assertTrue(c.send(Intent('point', x=0.25, y=0.75)))
        self.assertTrue(wait_until(lambda: self.game.of_type('point')))
        p = self.game.of_type('point')[0]
        self.assertAlmostEqual(p['x'], 0.25, places=3)
        self.assertAlmostEqual(p['y'], 0.75, places=3)

    def test_mouse_button_names(self):
        c = self.client()
        c.send(Intent('tap', key='mouse_right', ms=40))
        self.assertTrue(wait_until(lambda: len(self.keys()) >= 2))
        self.assertEqual(self.keys(), [('mouse_right', True), ('mouse_right', False)])

    def test_bad_intents_send_nothing(self):
        c = self.client()
        bad = [Intent('tap', key='nope', ms=40), Intent('hold', key='Q', ms=0), Intent('tap', key='a', ms=5),
               Intent('tap', ms=40), Intent('move', dx=1.5, dy=0), Intent('move', dx=99999, dy=0),
               Intent('point', x=2.0, y=0.5), Intent('wiggle'), 'tap a']
        for intent in bad:
            self.assertFalse(c.send(intent), intent)
        time.sleep(0.1)
        self.assertEqual(self.game.inputs(), [])
        rejected = self.events.of('input_rejected')
        self.assertEqual(len(rejected), len(bad))
        self.assertTrue(all(d['reason'].startswith('bad_intent') for _, d in rejected))
        self.assertEqual(rejected[0][1]['reason'], 'bad_intent: unknown_key')

    def test_reserved_key_is_rejected_by_core_without_sending(self):
        c = self.client()
        self.assertTrue(c.send(Intent('tap', key='f8', ms=40)))
        self.assertTrue(wait_until(lambda: self.events.count('input_rejected') >= 1))
        self.assertEqual(self.events.of('input_rejected')[0][1]['reason'], 'reserved_key')
        self.assertEqual(self.game.inputs(), [])

    def test_ack_becomes_input_ack_event_and_stats(self):
        c = self.client()
        c.send(Intent('tap', key='a', ms=40))
        self.assertTrue(wait_until(lambda: self.events.count('input_ack') >= 2))
        src, data = self.events.of('input_ack')[0]
        self.assertEqual(src, 'input')
        self.assertEqual(data['seq'], 1)
        self.assertIsInstance(data['frame'], int)
        self.assertAlmostEqual(data['latency_ms'], 2.0)
        s = c.stats()
        self.assertEqual((s['sent'], s['acks'], s['unacked']), (2, 2, 0))
        self.assertAlmostEqual(s['latency_p50_ms'], 2.0)
        self.assertAlmostEqual(s['latency_max_ms'], 2.0)

    def test_nack_becomes_input_rejected(self):
        self.game.nack_reason = 'unknown_key'
        c = self.client()
        c.send(Intent('tap', key='a', ms=40))
        self.assertTrue(wait_until(lambda: self.events.count('input_rejected') >= 1))
        src, data = self.events.of('input_rejected')[0]
        self.assertEqual((src, data), ('input', {'reason': 'nack: unknown_key', 'kind': 'key', 'key': 'a'}))
        self.assertTrue(wait_until(lambda: c.stats()['nacks'] >= 1))

    def test_game_released_becomes_input_released(self):
        c = self.client()
        self.assertTrue(c.wait_ready(0.1))
        self.game.push({'type': 'released', 'keys': ['a', 'd'], 'reason': 'heartbeat_lost'})
        self.assertTrue(wait_until(lambda: self.events.count('input_released') >= 1))
        self.assertEqual(self.events.of('input_released')[0],
                         ('input', {'keys': ['a', 'd'], 'reason': 'game: heartbeat_lost'}))

    def test_release_all_lifts_every_held_key(self):
        c = self.client()
        c.send(Intent('hold', key='w', ms=0))
        c.send(Intent('hold', key='shift', ms=0))
        c.send(Intent('hold', key='mouse_left', ms=0))
        self.assertTrue(wait_until(lambda: len(self.keys()) == 3))
        c.release_all()
        self.assertTrue(wait_until(lambda: len(self.keys()) == 6))
        ups = {k for k, down in self.keys() if not down}
        self.assertEqual(ups, {'w', 'shift', 'mouse_left'})
        self.assertTrue(wait_until(lambda: c.stats()['held'] == []))

    def test_release_all_intent_lifts_every_held_key(self):
        c = self.client()
        c.send(Intent('hold', key='w', ms=0))
        self.assertTrue(wait_until(lambda: len(self.keys()) == 1))
        self.assertTrue(c.send(Intent('release_all')))
        self.assertTrue(wait_until(lambda: self.keys() == [('w', True), ('w', False)]))

    def test_close_lifts_keys_then_says_bye(self):
        c = self.client()
        c.send(Intent('hold', key='a', ms=0))
        c.send(Intent('hold', key='up', ms=0))
        self.assertTrue(wait_until(lambda: len(self.keys()) == 2))
        c.close()
        self.assertTrue(wait_until(lambda: self.game.of_type('bye')))
        self.assertEqual({k for k, down in self.keys() if not down}, {'a', 'up'})
        self.assertEqual(self.game.received[-1]['type'], 'bye')
        self.assertFalse(c.send(Intent('tap', key='a', ms=40)))
        c.close()

    def test_server_disconnect_latches_stop(self):
        c = self.client()
        c.send(Intent('hold', key='a', ms=0))
        self.assertTrue(wait_until(lambda: len(self.keys()) == 1))
        self.game.drop()
        self.assertTrue(wait_until(c.stopped))
        self.assertTrue(wait_until(lambda: self.events.count('stop_latched') == 1))
        self.assertEqual(self.events.of('stop_latched')[0], ('input', {'source': 'error'}))
        self.assertFalse(c.send(Intent('tap', key='a', ms=40)))
        self.assertFalse(c.reset_stop())
        self.assertTrue(c.stopped())

    def test_stop_file_stops_and_reset_clears(self):
        path = os.path.join(self.tmp.name, 'stop')
        c = self.client(stop_file=path)
        c.send(Intent('hold', key='a', ms=0))
        self.assertTrue(wait_until(lambda: len(self.keys()) == 1))
        with open(path, 'w'):
            pass
        self.assertTrue(wait_until(c.stopped))
        self.assertEqual(self.events.of('stop_latched')[0], ('input', {'source': 'file'}))
        self.assertTrue(wait_until(lambda: self.keys() == [('a', True), ('a', False)]))
        self.assertFalse(c.send(Intent('tap', key='a', ms=40)))
        self.assertTrue(c.reset_stop())
        self.assertFalse(c.stopped())
        self.assertFalse(os.path.exists(path))
        self.assertTrue(c.send(Intent('tap', key='d', ms=40)))
        self.assertTrue(wait_until(lambda: ('d', False) in self.keys()))

    def test_f8_stops_and_reset_waits_for_release_of_f8(self):
        f8 = {'v': False}
        c = self.client(f8_down=lambda: f8['v'])
        f8['v'] = True
        self.assertTrue(wait_until(c.stopped))
        self.assertEqual(self.events.of('stop_latched')[0], ('input', {'source': 'f8'}))
        self.assertFalse(c.reset_stop())
        f8['v'] = False
        self.assertTrue(c.reset_stop())
        self.assertFalse(c.stopped())

    def test_heartbeat_messages_are_periodic(self):
        self.client()
        self.assertTrue(wait_until(lambda: len(self.game.of_type('heartbeat')) >= 3, timeout=3.0))
        beats = self.game.of_type('heartbeat')
        self.assertTrue(all(isinstance(b['t_ns'], int) and 'seq' not in b for b in beats))
        gaps = [(b2['t_ns'] - b1['t_ns']) / 1e6 for b1, b2 in zip(beats, beats[1:])]
        self.assertTrue(all(50 <= g <= 1000 for g in gaps), gaps)

    def test_send_queue_full_returns_false(self):
        c = self.client(queue_size=0)
        self.assertFalse(c.send(Intent('tap', key='a', ms=40)))
        self.assertEqual(self.events.of('input_rejected')[0][1]['reason'], 'queue_full')

    def test_event_data_matches_contract(self):
        c = self.client()
        c.send(Intent('tap', key='a', ms=40))
        c.send(Intent('point', x=0.5, y=0.5))
        c.send(Intent('tap', key='zz', ms=40))
        self.assertTrue(wait_until(lambda: self.events.count('input_ack') >= 3))
        self.assertTrue(wait_until(lambda: self.events.count('input_released') >= 1))
        self.game.nack_reason = 'busy'
        c.send(Intent('tap', key='d', ms=40))
        self.assertTrue(wait_until(lambda: self.events.count('input_rejected') >= 2))
        self.game.drop()
        self.assertTrue(wait_until(lambda: self.events.count('stop_latched') >= 1))
        # 입력 코어의 시각(proc_ns, hook_ns)은 코어가 낸 사건에만 있다. 부모가 대신 내는 사건(연결 끊김 등)에는 없다
        clocked = {'proc_ns', 'hook_ns'}
        for kind in ('input_sent', 'input_released', 'input_rejected', 'input_ack', 'stop_latched'):
            expected = set(EVENT_DATA[kind].split(', '))
            seen = [(s, d) for s, k, d in self.events.items if k == kind]
            self.assertTrue(seen, kind)
            for src, data in seen:
                self.assertEqual(src, 'input', kind)
                self.assertTrue(expected - clocked <= set(data), (kind, data))
                if kind != 'input_sent':
                    self.assertTrue(set(data) <= expected, (kind, data))


if __name__ == '__main__':
    unittest.main()
