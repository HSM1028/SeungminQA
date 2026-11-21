"""에이전트 쪽 입력 클라이언트. contracts.Actuator 구현.

입력 프로세스(input_proc.run_server)를 spawn으로 띄우고 파이프로 의도를 보낸다.
send()는 막히지 않는다(유한 큐 + 송신 스레드). 하트비트가 끊기면 입력 프로세스가 스스로 전부 뗀다.
spawn은 호출한 스크립트가 `if __name__ == '__main__':` 보호 아래 있어야 안전하다.
"""
from __future__ import annotations

import atexit
import multiprocessing
import threading
from collections import deque
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

from agent.contracts import MOUSE_KEYS, Clock, Emit, Intent, default_clock, null_emit
from agent.harness import keys as keytable
from agent.harness.input_proc import SRC, run_server
from agent.harness.winapi import RealWinBackend, TargetBinding

HEARTBEAT_MS = 100
QUEUE_SIZE = 64
RPC_TIMEOUT_S = {'reset_stop': 2.0, 'focus': 3.0}

FallbackRelease = Callable[[list[str]], list[str]]
"""fallback_release(keys) -> 떼지 못한 키 목록. 입력 프로세스가 비정상으로 사라졌을 때 부모가 대신 뗀다."""


def _default_fallback(keys: list[str]) -> list[str]:
    backend = RealWinBackend()
    failed: list[str] = []
    for key in reversed(keys):
        try:
            if key in MOUSE_KEYS:
                backend.mouse_button(key, False)
            else:
                scan, extended = keytable.scancode(key)
                backend.key(scan, False, extended)
        except Exception:
            failed.append(key)
    return failed


class InputClient:
    """Actuator. conn(가짜 파이프)과 process를 주입하면 실제 프로세스 없이 돈다."""

    def __init__(self, target: TargetBinding, emit: Emit = null_emit, clock: Clock = default_clock,
                 stop_file: Optional[str | Path] = None, *, conn: Any = None, process: Any = None,
                 queue_size: int = QUEUE_SIZE, heartbeat_ms: int = HEARTBEAT_MS,
                 fallback_release: Optional[FallbackRelease] = None) -> None:
        self._target = target
        self._emit_fn = emit
        self._clock = clock
        self._stop_file = str(stop_file) if stop_file else None
        self._conn = conn
        self._proc = process
        self._qsize = queue_size
        self._hb_s = heartbeat_ms / 1000
        self._fallback = fallback_release or _default_fallback
        self._cv = threading.Condition()                  # 아래 큐와 상태를 보호한다
        self._intents: deque[Intent] = deque()
        self._ctrl: deque[tuple] = deque()                # 제어 메시지는 의도보다 먼저 나간다
        self._hb_queued = False
        self._maybe_down: set[str] = set()                # 눌렸을 수 있는 키(입력 프로세스가 죽었을 때 대신 뗀다)
        self._pending: dict[int, list] = {}               # rpc id -> [Event, 결과]
        self._rid = 0
        self._stopped = False
        self._dead = False                                # 입력 프로세스와의 연결을 잃었다
        self._started = False
        self._closing = False
        self._closed = False
        self._halt = threading.Event()
        self._ready = threading.Event()
        self._hook_status: Optional[str] = None
        self._threads: list[threading.Thread] = []
        self._sender: Optional[threading.Thread] = None

    # ------------------------------------------------------------ Actuator

    def start(self) -> None:
        """입력 프로세스를 띄우고(주입한 conn이 없으면) 송신·수신·하트비트 스레드를 시작한다."""
        if self._started:
            return
        if self._conn is None:
            ctx = multiprocessing.get_context('spawn')
            parent, child = ctx.Pipe(duplex=True)
            proc = ctx.Process(target=run_server, args=(child, self._target, self._stop_file),
                               name='input-proc', daemon=True)
            proc.start()
            child.close()
            self._conn, self._proc = parent, proc
        self._started = True
        atexit.register(self.close)           # 정상 종료에서 자식이 강제 종료되기 전에 먼저 뗀다
        self._put_ctrl(('heartbeat',))
        self._hb_queued = True
        for name, fn in (('sender', self._send_loop), ('receiver', self._recv_loop), ('heartbeat', self._hb_loop)):
            t = threading.Thread(target=fn, name=f'input-client-{name}', daemon=True)
            t.start()
            self._threads.append(t)
            if name == 'sender':
                self._sender = t

    def send(self, intent: Intent) -> bool:
        """막히지 않는다. 큐에 넣었으면 True. 정지·연결 끊김·형식 오류·큐 가득이면 False."""
        if not self._started or self._closing or self._stopped or self._dead:
            return False
        if not self._ready.is_set():              # 입력 프로세스가 준비되기 전의 의도는 쌓아 두지 않는다
            return False
        if not isinstance(intent, Intent):
            return False
        problem = intent.problem()
        if problem is None and intent.kind in ('tap', 'hold', 'release') and not keytable.is_known(intent.key):
            problem = 'unknown_key'
        if problem:
            self._note('input_rejected', {'reason': f'bad_intent: {problem}', 'kind': intent.kind, 'key': intent.key})
            return False
        with self._cv:
            if len(self._intents) >= self._qsize:
                full = True
            else:
                full = False
                self._intents.append(intent)
                if intent.kind in ('tap', 'hold'):
                    self._maybe_down.add(intent.key)
                self._cv.notify()
        if full:
            self._note('input_rejected', {'reason': 'queue_full', 'kind': intent.kind, 'key': intent.key})
            return False
        return True

    def release_all(self) -> None:
        """대기 중인 의도를 버리고 눌린 것을 전부 떼라고 입력 프로세스에 알린다."""
        with self._cv:
            self._intents.clear()
        self._put_ctrl(('release_all',))

    def stop(self) -> None:
        """비상 정지를 건다(래치)."""
        with self._cv:
            self._intents.clear()
        self._stopped = True
        self._put_ctrl(('stop',))

    def stopped(self) -> bool:
        return self._stopped

    def reset_stop(self) -> bool:
        """입력 프로세스에 래치 해제를 요청한다. 풀렸으면 True."""
        ok = self._rpc('reset_stop')
        if ok:
            self._stopped = False
        return ok

    def focus(self) -> bool:
        """대상 창을 전경으로 가져오라고 명시적으로 요청한다. 성공하면 True."""
        return self._rpc('focus')

    @property
    def hook_status(self) -> Optional[str]:
        """입력 프로세스의 훅 상태('ok', 'failed:...', 'disabled'). 아직 모르면 None."""
        return self._hook_status

    def wait_ready(self, timeout: float = 10.0) -> bool:
        return self._ready.wait(timeout)

    def close(self) -> None:
        """전부 떼고 입력 프로세스를 끝낸다. 여러 번 불러도 된다."""
        if self._closed:
            return
        self._closed = True
        self._closing = True
        if not self._started:
            return
        atexit.unregister(self.close)
        with self._cv:
            self._intents.clear()
        self._put_ctrl(('release_all',))
        self._put_ctrl(('close',))
        if self._sender is not None:
            self._sender.join(2.0)
        if self._proc is not None:
            self._proc.join(2.0)
            if self._proc.is_alive():
                self._close_conn()                 # 파이프가 닫히면 자식이 스스로 뗀다
                self._proc.join(1.0)
            if self._proc.is_alive():
                self._proc.terminate()
                self._proc.join(1.0)
                self._release_by_parent('child_terminated')
        self._halt.set()
        for t in self._threads:
            t.join(1.0)
        self._close_conn()

    # ------------------------------------------------------------ 스레드

    def _put_ctrl(self, msg: tuple) -> None:
        with self._cv:
            self._ctrl.append(msg)
            self._cv.notify()

    def _next(self) -> Optional[tuple]:
        with self._cv:
            while not self._ctrl and not self._intents:
                if self._halt.is_set():
                    return None
                self._cv.wait(0.1)
            if self._ctrl:
                msg = self._ctrl.popleft()
                if msg == ('heartbeat',):
                    self._hb_queued = False
                return msg
            return ('intent', self._intents.popleft())

    def _send_loop(self) -> None:
        while True:
            msg = self._next()
            if msg is None:
                return
            try:
                self._conn.send(msg)
            except (OSError, EOFError, ValueError):
                self._link_lost()
                return
            if msg[0] == 'close':
                return

    def _recv_loop(self) -> None:
        while not self._halt.is_set():
            try:
                if not self._conn.poll(0.1):
                    if self._proc is not None and not self._proc.is_alive():
                        self._link_lost()
                        return
                    continue
                msg = self._conn.recv()
            except (EOFError, OSError, ValueError):
                self._link_lost()
                return
            try:
                self._handle(msg)
            except Exception:
                pass

    def _hb_loop(self) -> None:
        while not self._halt.wait(self._hb_s):
            with self._cv:
                if not self._hb_queued:           # 보내지 못하고 쌓이지 않게 하나만 둔다
                    self._hb_queued = True
                    self._ctrl.append(('heartbeat',))
                    self._cv.notify()

    # ------------------------------------------------------------ 입력 프로세스에서 온 것

    def _handle(self, msg: Any) -> None:
        if not isinstance(msg, tuple) or not msg:
            return
        tag = msg[0]
        if tag == 'event':
            _, src, kind, data = msg
            if kind == 'stop_latched':
                self._stopped = True
            elif kind == 'input_released':
                with self._cv:
                    self._maybe_down -= set(data.get('keys') or ())
            self._emit(src, kind, data)
        elif tag == 'reply':
            with self._cv:
                slot = self._pending.get(msg[1])
            if slot is not None:
                slot[1] = bool(msg[2])
                slot[0].set()
        elif tag == 'ready':
            self._hook_status = msg[1]
            self._ready.set()

    def _rpc(self, kind: str) -> bool:
        if not self._started or self._closing or self._dead:
            return False
        with self._cv:
            self._rid += 1
            rid = self._rid
            slot = [threading.Event(), False]
            self._pending[rid] = slot
        self._put_ctrl((kind, rid))
        slot[0].wait(RPC_TIMEOUT_S[kind])
        with self._cv:
            self._pending.pop(rid, None)
        return bool(slot[1]) and slot[0].is_set()

    def _link_lost(self) -> None:
        """입력 프로세스가 예고 없이 사라졌다. 정지하고, 눌렸을 수 있는 키를 부모가 대신 뗀다."""
        if self._closing or self._dead:
            return
        self._dead = True
        self._stopped = True
        self._note('stop_latched', {'source': 'error'})
        self._release_by_parent('child_lost')

    def _release_by_parent(self, reason: str) -> None:
        with self._cv:
            keys = sorted(self._maybe_down)
        if not keys:
            return
        try:
            failed = list(self._fallback(keys))
        except Exception as exc:
            self._note('input_released', {'keys': [], 'reason': f'release_failed: {exc}'})
            return
        done = [k for k in keys if k not in failed]
        if done:
            with self._cv:
                self._maybe_down -= set(done)
            self._note('input_released', {'keys': done, 'reason': reason})
        if failed:
            self._note('input_released', {'keys': [], 'reason': 'release_failed: ' + ', '.join(failed)})

    def _close_conn(self) -> None:
        try:
            self._conn.close()
        except Exception:
            pass

    def _note(self, kind: str, data: Mapping[str, Any]) -> None:
        self._emit(SRC, kind, data)

    def _emit(self, src: str, kind: str, data: Mapping[str, Any]) -> None:
        try:
            self._emit_fn(src, kind, data)
        except Exception:
            pass
