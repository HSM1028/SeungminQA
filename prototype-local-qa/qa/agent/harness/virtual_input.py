"""가상 입력 클라이언트. contracts.Actuator 구현.

게임 프로세스 안의 수신기에 TCP 루프백으로 입력을 보낸다(docs/VIRTUAL_INPUT_PROTOCOL.md).
입력 코어(input_proc.InputCore)를 그대로 쓰고, OS 대신 TCP로 보내는 VirtualWinBackend만 끼운다.

VirtualLink          TCP 연결, hello/ready, seq·t_ns 부여, 수신 스레드, 통계.
VirtualWinBackend    WinBackend 프로토콜 구현. 입력을 프로토콜 메시지로 바꿔 링크로 보낸다.
VirtualInputClient   Actuator. 전용 스레드 하나가 InputCore와 링크를 만진다. send()는 막히지 않는다.
"""
from __future__ import annotations

import atexit
import json
import math
import socket
import threading
import time
from collections import deque
from typing import Any, Callable, Mapping, Optional

from agent.contracts import MOUSE_KEYS, Clock, Emit, Intent, default_clock, null_emit
from agent.harness import keys as keytable
from agent.harness.input_proc import SRC, InputCore
from agent.harness.winapi import Identity, Rect, bind

LOOPBACK = '127.0.0.1'
PROTOCOL_VERSION = 0
MAX_LINE = 4096                 # 한 줄 최대 바이트
SEQ_TYPES = ('key', 'move', 'point', 'release_all')
HEARTBEAT_MS = 100
STEP_S = 0.005
QUEUE_SIZE = 64
IO_TIMEOUT_S = 0.5              # 소켓 읽기·쓰기 한 번의 제한. 읽기 시간 초과는 계속 기다리고, 쓰기는 끊김으로 본다
RPC_TIMEOUT_S = 2.0
LATENCY_KEEP = 20000

_SCAN_NAMES: dict[tuple[int, bool], str] = {
    (code, name in keytable.EXTENDED): name for name, code in keytable.SCANCODES.items()
}
"""(스캔코드, 확장 여부) -> 키 이름. keys.SCANCODES의 역표."""


def _percentile(sorted_values: list[float], p: float) -> Optional[float]:
    """최근접 순위 백분위수. 값이 없으면 None."""
    if not sorted_values:
        return None
    return sorted_values[max(0, math.ceil(p * len(sorted_values) / 100) - 1)]


def _call(fn: Optional[Callable[..., Any]], *args: Any) -> None:
    if fn is None:
        return
    try:
        fn(*args)
    except Exception:
        pass


# ---------------------------------------------------------------- 링크

class VirtualLink:
    """게임 수신기와의 TCP 연결. 콜백은 수신 스레드에서 불린다(막히지 않게 짧게 끝내야 한다).

    on_ack(seq, frame, latency_ms), on_nack(seq, reason, sent), on_released(keys, reason),
    on_error(reason), on_lost(reason). sent는 보낸 메시지의 {'type', 'key'}이고 모르면 None.
    """

    def __init__(self, host: str, port: int, token: str, session: str, agent: str = 'seungminqa',
                 clock: Clock = default_clock, connect_timeout_s: float = 10.0, *,
                 on_ack: Optional[Callable[..., None]] = None, on_nack: Optional[Callable[..., None]] = None,
                 on_released: Optional[Callable[..., None]] = None, on_error: Optional[Callable[..., None]] = None,
                 on_lost: Optional[Callable[..., None]] = None) -> None:
        if host != LOOPBACK:
            raise ValueError(f'virtual input host must be {LOOPBACK}, got {host!r}')
        self._host, self._port = host, int(port)
        self._token, self._session, self._agent = token, session, agent
        self._clock = clock
        self._connect_timeout = connect_timeout_s
        self._cb = {'ack': on_ack, 'nack': on_nack, 'released': on_released, 'error': on_error, 'lost': on_lost}
        self._sock: Optional[socket.socket] = None
        self._buf = bytearray()
        self._wlock = threading.Lock()          # 쓰기와 seq 부여를 직렬화한다
        self._slock = threading.Lock()          # 통계·대기 목록·상태
        self._seq = 0
        self._pending: dict[int, tuple[int, str, Optional[str]]] = {}   # seq -> (보낸 t_ns, type, key)
        self._latencies: deque[float] = deque(maxlen=LATENCY_KEEP)
        self._sent = self._heartbeats = self._acks = self._nacks = self._unknown_replies = 0
        self._ready: dict[str, Any] = {}
        self._closing = False
        self._stop_reading = False          # 수신 스레드에게 그만 읽으라고 알린다(닫기의 마지막 단계)
        self._lost_reason: Optional[str] = None
        self._thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------ 연결

    def connect(self) -> None:
        """연결하고 hello를 보낸 뒤 ready를 기다린다. 실패하면 ConnectionError."""
        deadline = time.monotonic() + self._connect_timeout     # 연결 대기는 실제 시간이다(clock은 t_ns용)
        last = 'no attempt'
        while True:
            try:
                sock = socket.create_connection((self._host, self._port),
                                                timeout=max(0.05, min(deadline - time.monotonic(), 1.0)))
                break
            except OSError as exc:
                last = str(exc)
            if time.monotonic() >= deadline:
                raise ConnectionError(f'cannot connect to {self._host}:{self._port}: {last}')
            time.sleep(0.05)       # 게임이 아직 듣기 전일 수 있다
        try:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.settimeout(IO_TIMEOUT_S)
            self._sock = sock
            self.send({'type': 'hello', 'v': PROTOCOL_VERSION, 'session': self._session,
                       'agent': self._agent, 'token': self._token})
            ready = self._await_ready(time.monotonic() + max(self._connect_timeout, 0.5))
        except BaseException as exc:
            self._shutdown_socket()
            if isinstance(exc, (ConnectionError, KeyboardInterrupt)):
                raise
            raise ConnectionError(f'handshake failed: {exc}') from exc
        self._ready = ready
        self._thread = threading.Thread(target=self._recv_loop, name='virtual-link-recv', daemon=True)
        self._thread.start()

    def _await_ready(self, deadline: float) -> dict[str, Any]:
        while True:
            line = self._read_line(deadline)
            if line is None:
                raise ConnectionError('connection closed before ready')
            msg = self._parse(line)
            if msg is None:
                continue
            if msg.get('type') == 'ready':
                return msg
            if msg.get('type') == 'error':
                raise ConnectionError(f"game refused connection: {msg.get('reason')}")

    @property
    def ready(self) -> dict[str, Any]:
        """ready 메시지 전체(game, pid, build, keys). 연결 전에는 빈 dict."""
        return dict(self._ready)

    @property
    def lost(self) -> bool:
        return self._lost_reason is not None

    @property
    def lost_reason(self) -> Optional[str]:
        return self._lost_reason

    # ------------------------------------------------------------ 보내기

    def send(self, message: Mapping[str, Any]) -> int:
        """한 줄로 보낸다. key·move·point·release_all이면 seq와 t_ns를 붙이고 seq를 돌려준다. 그 밖에는 0.

        heartbeat에는 t_ns만 붙인다. 끊긴 뒤에는 ConnectionError.
        """
        msg = dict(message)
        kind = msg.get('type')
        if not isinstance(kind, str):
            raise ValueError('message needs a string type')
        with self._wlock:
            if self._lost_reason is not None or self._sock is None:
                raise ConnectionError(self._lost_reason or 'link is not connected')
            seq = 0
            if kind in SEQ_TYPES:
                seq = self._seq + 1
                msg['seq'] = seq
                msg['t_ns'] = self._clock()
            elif kind == 'heartbeat':
                msg['t_ns'] = self._clock()
            data = json.dumps(msg, separators=(',', ':'), ensure_ascii=False).encode('utf-8') + b'\n'
            if len(data) - 1 > MAX_LINE:
                raise ValueError(f'message longer than {MAX_LINE} bytes')
            with self._slock:
                if seq:
                    self._seq = seq
                    self._pending[seq] = (msg['t_ns'], kind, msg.get('key'))
                    self._sent += 1
                elif kind == 'heartbeat':
                    self._heartbeats += 1
            try:
                self._sock.sendall(data)
            except OSError as exc:
                if seq:
                    with self._slock:
                        self._pending.pop(seq, None)
                        self._sent -= 1
                reason = f'send failed: {exc}'
                self._mark_lost(reason)
                raise ConnectionError(reason) from exc
            return seq

    # ------------------------------------------------------------ 받기

    def _read_line(self, deadline: Optional[float]) -> Optional[bytes]:
        """한 줄을 읽는다. 상대가 닫았거나 닫는 중이면 None. deadline(monotonic)이 지나면 ConnectionError."""
        while True:
            i = self._buf.find(b'\n')
            if i >= 0:
                if i > MAX_LINE:
                    raise ConnectionError('line too long')
                line = bytes(self._buf[:i])
                del self._buf[:i + 1]
                return line
            if len(self._buf) > MAX_LINE:
                raise ConnectionError('line too long')
            if self._stop_reading:
                return None
            try:
                data = self._sock.recv(4096)
            except socket.timeout:
                if deadline is not None and time.monotonic() >= deadline:
                    raise ConnectionError('timed out waiting for ready')
                continue
            if not data:
                return None
            self._buf += data

    @staticmethod
    def _parse(line: bytes) -> Optional[dict[str, Any]]:
        try:
            msg = json.loads(line.decode('utf-8'))
        except (UnicodeDecodeError, ValueError):
            return None
        return msg if isinstance(msg, dict) else None

    def _recv_loop(self) -> None:
        reason = 'closed by peer'
        try:
            while True:
                line = self._read_line(None)
                if line is None:
                    break
                msg = self._parse(line)
                if msg is not None:
                    self._dispatch(msg)
        except (OSError, ConnectionError) as exc:
            reason = str(exc) or type(exc).__name__
        except Exception as exc:
            reason = f'receiver error: {exc!r}'
        self._mark_lost(reason)

    def _dispatch(self, msg: dict[str, Any]) -> None:
        kind = msg.get('type')
        seq = msg.get('seq')
        seq = seq if isinstance(seq, int) and not isinstance(seq, bool) else None
        if kind == 'ack':
            with self._slock:
                info = self._pending.pop(seq, None) if seq is not None else None
                if info is None:
                    self._unknown_replies += 1
                    return
                got = msg.get('t_ns')
                latency = (got - info[0]) / 1e6 if isinstance(got, (int, float)) and not isinstance(got, bool) else None
                self._acks += 1
                if latency is not None:
                    self._latencies.append(latency)
            _call(self._cb['ack'], seq, msg.get('frame'), latency)
        elif kind == 'nack':
            with self._slock:
                info = self._pending.pop(seq, None) if seq is not None else None
                self._nacks += 1
            sent = None if info is None else {'type': info[1], 'key': info[2]}
            _call(self._cb['nack'], seq, str(msg.get('reason')), sent)
        elif kind == 'released':
            keys = msg.get('keys')
            _call(self._cb['released'], [str(k) for k in keys] if isinstance(keys, list) else [], str(msg.get('reason')))
        elif kind == 'error':
            _call(self._cb['error'], str(msg.get('reason')))

    # ------------------------------------------------------------ 끝내기와 통계

    def _mark_lost(self, reason: str) -> None:
        with self._slock:
            if self._closing or self._lost_reason is not None:
                return
            self._lost_reason = reason
        self._shutdown_socket()
        _call(self._cb['lost'], reason)

    def _shutdown_socket(self) -> None:
        sock = self._sock
        if sock is None:
            return
        for fn in (lambda: sock.shutdown(socket.SHUT_RDWR), sock.close):
            try:
                fn()
            except OSError:
                pass

    def close(self, reason: str = 'close') -> None:
        """bye를 보내고 닫는다. 여러 번 불러도 된다."""
        with self._slock:
            if self._closing:
                return
        if self._sock is not None and self._lost_reason is None:
            try:
                self.send({'type': 'bye', 'reason': reason})
            except Exception:
                pass
        with self._slock:
            self._closing = True
        t = self._thread
        waitable = t is not None and t is not threading.current_thread()
        sock = self._sock
        if sock is not None and waitable:
            # 보내는 쪽만 닫고(bye 뒤에 FIN) 상대가 읽고 닫기를 잠깐 기다린다. 아직 읽지 않은 ack가 있는
            # 채로 바로 닫으면 연결이 RST로 끊겨, 마지막 키 뗌과 bye가 상대에게 닿지 않을 수 있다.
            try:
                sock.shutdown(socket.SHUT_WR)
            except OSError:
                pass
            t.join(0.5)
        self._stop_reading = True
        self._shutdown_socket()
        if waitable:
            t.join(1.0)

    def stats(self) -> dict[str, Any]:
        """sent·acks·nacks(받은 수), unacked(답을 못 받은 seq 수), ack 지연(ms)의 p50·p95·최대(없으면 None)."""
        with self._slock:
            lat = sorted(self._latencies)
            return {
                'sent': self._sent, 'heartbeats': self._heartbeats, 'acks': self._acks, 'nacks': self._nacks,
                'unacked': len(self._pending), 'unknown_replies': self._unknown_replies,
                'latency_p50_ms': _percentile(lat, 50), 'latency_p95_ms': _percentile(lat, 95),
                'latency_max_ms': lat[-1] if lat else None,
                'lost': self._lost_reason is not None,
            }


# ---------------------------------------------------------------- 백엔드

_f8_api: Any = None


def _os_f8_down() -> bool:
    """실제 GetAsyncKeyState(F8). Windows가 아니거나 읽지 못하면 False."""
    global _f8_api
    try:
        if _f8_api is None:
            import ctypes
            fn = ctypes.WinDLL('user32').GetAsyncKeyState
            fn.argtypes = [ctypes.c_int]
            fn.restype = ctypes.c_short
            _f8_api = fn
        return bool(_f8_api(0x77) & 0x8000)
    except (AttributeError, OSError):
        return False


class VirtualWinBackend:
    """WinBackend 프로토콜 구현. 입력을 OS에 넣는 대신 링크로 보낸다.

    가상 입력은 전경 창이 필요 없으므로 창 관련 질문에는 고정된 답을 한다.
    클라이언트 영역은 고정 사각형 RECT이고, point는 그 안의 위치를 0~1 비율로 바꿔 보낸다.
    """

    RECT: Rect = (0, 0, 10000, 10000)       # 비율 좌표의 해상도를 위해 크게 잡았다
    IDENTITY: Identity = (1, 'virtual-input', 1)

    def __init__(self, link: Any, target_hwnd: int = 1, f8_down: Optional[Callable[[], bool]] = None) -> None:
        self._link = link
        self.target_hwnd = target_hwnd
        self._f8 = f8_down if f8_down is not None else _os_f8_down
        l, t, r, b = self.RECT
        self._cursor: tuple[int, int] = ((l + r) // 2, (t + b) // 2)

    def foreground_hwnd(self) -> int:
        return self.target_hwnd

    def identity(self, hwnd: int) -> Optional[Identity]:
        return self.IDENTITY if hwnd == self.target_hwnd else None

    def window_usable(self, hwnd: int) -> bool:
        return hwnd == self.target_hwnd

    def client_rect(self, hwnd: int) -> Optional[Rect]:
        return self.RECT if hwnd == self.target_hwnd else None

    def cursor_pos(self) -> Optional[tuple[int, int]]:
        return self._cursor

    def root_window_at(self, x: int, y: int) -> int:
        return self.target_hwnd

    def key(self, scan: int, down: bool, extended: bool) -> None:
        name = _SCAN_NAMES.get((scan, bool(extended)))
        if name is None:
            raise ValueError(f'unknown scancode: {scan:#x} extended={extended}')
        self._link.send({'type': 'key', 'key': name, 'down': bool(down)})

    def mouse_button(self, name: str, down: bool) -> None:
        if name not in MOUSE_KEYS:
            raise ValueError(f'unknown mouse button: {name}')
        self._link.send({'type': 'key', 'key': name, 'down': bool(down)})

    def mouse_move(self, dx: int, dy: int) -> None:
        self._link.send({'type': 'move', 'dx': int(dx), 'dy': int(dy)})

    def set_cursor(self, x: int, y: int) -> None:
        l, t, r, b = self.RECT
        fx = min(1.0, max(0.0, (x - l) / (r - l - 1)))
        fy = min(1.0, max(0.0, (y - t) / (b - t - 1)))
        self._link.send({'type': 'point', 'x': round(fx, 6), 'y': round(fy, 6)})
        self._cursor = (x, y)

    def set_foreground(self, hwnd: int) -> bool:
        return True

    def f8_down(self) -> bool:
        return bool(self._f8())


# ---------------------------------------------------------------- 클라이언트

class VirtualInputClient:
    """Actuator. start()가 연결하고 전용 스레드를 띄운다. 그 스레드만 InputCore와 링크에 쓴다.

    start()는 연결될 때까지 막히고 실패하면 ConnectionError를 던진다. 성공하면 wait_ready()는 True다.
    사람 입력 감지(훅)는 쓰지 않는다. 가상 입력은 사용자의 키보드·마우스와 섞이지 않는다.
    """

    def __init__(self, port: int, token: str, emit: Emit = null_emit, clock: Clock = default_clock,
                 stop_file: Optional[str] = None, session: str = '', host: str = LOOPBACK, *,
                 f8_down: Optional[Callable[[], bool]] = None, connect_timeout_s: float = 10.0,
                 queue_size: int = QUEUE_SIZE, heartbeat_ms: int = HEARTBEAT_MS) -> None:
        self._emit_fn = emit
        self._clock = clock
        self._stop_file = str(stop_file) if stop_file else None
        self._qsize = queue_size
        self._hb_ns = int(heartbeat_ms * 1_000_000)
        self._link = VirtualLink(host, port, token, session, clock=clock, connect_timeout_s=connect_timeout_s,
                                 on_ack=self._on_ack, on_nack=self._on_nack, on_released=self._on_released,
                                 on_error=self._on_error, on_lost=self._on_lost)
        self._backend = VirtualWinBackend(self._link, f8_down=f8_down)
        self._core: Optional[InputCore] = None
        self._cv = threading.Condition()                # 아래 큐와 halt를 보호한다
        self._intents: deque[Intent] = deque()
        self._ctrl: deque[tuple] = deque()
        self._halt = False
        self._held_view: tuple[str, ...] = ()           # 작업 스레드가 갱신하는 눌린 키 사본(다른 스레드는 이것만 읽는다)
        self._lost = threading.Event()
        self._ready = threading.Event()
        self._started = False
        self._closing = False
        self._closed = False
        self._thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------ Actuator

    def start(self) -> None:
        """연결하고 입력 스레드를 시작한다. 연결하지 못하면 ConnectionError."""
        if self._started:
            return
        self._link.connect()
        self._core = InputCore(self._backend, bind(self._backend.target_hwnd, self._backend), self._clock,
                               self._emit_fn, self._stop_file)
        self._started = True
        self._ready.set()
        atexit.register(self.close)
        self._thread = threading.Thread(target=self._run, name='virtual-input', daemon=True)
        self._thread.start()

    def send(self, intent: Intent) -> bool:
        """막히지 않는다. 큐에 넣었으면 True. 정지·끊김·형식 오류·모르는 키·큐 가득이면 False."""
        if not self._started or self._closing or self._lost.is_set():
            return False
        if not isinstance(intent, Intent):
            self._note('input_rejected', {'reason': 'bad_intent: not an Intent', 'kind': None, 'key': None})
            return False
        problem = intent.problem()
        if problem is None and intent.kind in ('tap', 'hold', 'release') and not keytable.is_known(intent.key):
            problem = 'unknown_key'
        if problem:
            self._note('input_rejected', {'reason': f'bad_intent: {problem}', 'kind': intent.kind, 'key': intent.key})
            return False
        if self.stopped():
            return False
        with self._cv:
            full = len(self._intents) >= self._qsize
            if not full:
                self._intents.append(intent)
                self._cv.notify()
        if full:
            self._note('input_rejected', {'reason': 'queue_full', 'kind': intent.kind, 'key': intent.key})
            return False
        return True

    def release_all(self) -> None:
        """대기 중인 의도를 버리고 눌린 것을 전부 뗀다(작업 스레드가 처리한다)."""
        with self._cv:
            self._intents.clear()
            self._ctrl.append(('release_all',))
            self._cv.notify()

    def stopped(self) -> bool:
        return self._lost.is_set() or (self._core is not None and self._core.stopped())

    def reset_stop(self) -> bool:
        """정지 래치를 풀어 달라고 작업 스레드에 요청한다. 연결이 끊겼으면 풀 수 없다."""
        if not self._started or self._closing or self._lost.is_set():
            return False
        slot: list[Any] = [threading.Event(), False]
        with self._cv:
            self._ctrl.append(('reset_stop', slot))
            self._cv.notify()
        slot[0].wait(RPC_TIMEOUT_S)
        return bool(slot[1]) and slot[0].is_set()

    def focus(self) -> bool:
        """가상 입력은 전경이 필요 없다."""
        return True

    @property
    def hook_status(self) -> str:
        return 'virtual'

    def wait_ready(self, timeout: float = 10.0) -> bool:
        return self._ready.wait(timeout)

    @property
    def ready_info(self) -> Optional[dict[str, Any]]:
        """게임이 ready로 알려 준 game·pid·build. 연결 전에는 None."""
        if not self._started:
            return None
        ready = self._link.ready
        return {k: ready.get(k) for k in ('game', 'pid', 'build')}

    def stats(self) -> dict[str, Any]:
        """링크 통계와 지금 눌린 키."""
        out = self._link.stats()
        out['held'] = list(self._held_view)
        return out

    def close(self) -> None:
        """전부 떼고 스레드를 끝내고 bye를 보낸다. 여러 번 불러도 된다."""
        if self._closed:
            return
        self._closed = True
        self._closing = True
        if not self._started:
            return
        atexit.unregister(self.close)
        with self._cv:
            self._intents.clear()
            self._halt = True
            self._cv.notify()
        if self._thread is not None:
            self._thread.join(2.0)
        self._link.close()

    # ------------------------------------------------------------ 작업 스레드

    def _run(self) -> None:
        core, link = self._core, self._link
        next_hb = 0
        lost_handled = False
        while True:
            with self._cv:
                if not (self._ctrl or self._intents or self._halt):
                    self._cv.wait(STEP_S)
                halt = self._halt
                ctrl = list(self._ctrl)
                self._ctrl.clear()
                intents = list(self._intents)
                self._intents.clear()
            if self._lost.is_set():
                if not lost_handled:            # 끊긴 뒤 게임이 스스로 뗀다. 래치만 건다
                    lost_handled = True
                    core.stop('error')
                    self._held_view = tuple(sorted(core.held()))
                for c in ctrl:
                    if c[0] == 'reset_stop':
                        c[1][0].set()           # 결과는 False 그대로
                if halt:
                    return
                continue
            for c in ctrl:
                if c[0] == 'release_all':
                    core.release_all('api')
                elif c[0] == 'reset_stop':
                    c[1][1] = core.reset_stop()
                    c[1][0].set()
            for intent in intents:
                core.submit(intent)
            core.heartbeat()
            core.step()
            now = self._clock()
            if now >= next_hb:
                next_hb = now + self._hb_ns
                try:
                    link.send({'type': 'heartbeat'})
                except Exception:
                    pass                        # 링크 오류는 on_lost가 알린다
            self._held_view = tuple(sorted(core.held()))
            if halt:
                break
        if not self._lost.is_set():
            for _ in range(3):
                if core.release_all('shutdown'):
                    break
            self._held_view = tuple(sorted(core.held()))

    # ------------------------------------------------------------ 링크 콜백(수신 스레드)

    def _on_ack(self, seq: int, frame: Any, latency_ms: Optional[float]) -> None:
        self._note('input_ack', {'seq': seq, 'frame': frame, 'latency_ms': latency_ms})

    def _on_nack(self, seq: Optional[int], reason: str, sent: Optional[dict[str, Any]]) -> None:
        self._note('input_rejected', {'reason': f'nack: {reason}', 'kind': sent['type'] if sent else None,
                                      'key': sent['key'] if sent else None})

    def _on_released(self, keys: list[str], reason: str) -> None:
        self._note('input_released', {'keys': keys, 'reason': f'game: {reason}'})

    def _on_error(self, reason: str) -> None:
        self._note('input_rejected', {'reason': f'game error: {reason}', 'kind': None, 'key': None})

    def _on_lost(self, reason: str) -> None:
        self._lost.set()
        with self._cv:
            self._cv.notify()

    def _note(self, kind: str, data: Mapping[str, Any]) -> None:
        try:
            self._emit_fn(SRC, kind, data)
        except Exception:
            pass
