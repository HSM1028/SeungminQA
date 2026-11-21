"""타임라인 JSONL 기록과 읽기."""
from __future__ import annotations

import json
import os
import threading
from typing import Iterator, Optional

from agent.contracts import Clock, default_clock
from agent.timeline.bus import Subscription

_NS = 1_000_000_000


class JsonlWriter:
    """구독 큐를 비워 한 줄에 사건 하나씩 파일에 쓰는 스레드."""

    def __init__(self, path: str, subscription: Subscription, flush_s: float = 1.0,
                 clock: Clock = default_clock) -> None:
        self.path = str(path)
        self._sub = subscription
        self._flush_ns = int(flush_s * _NS)
        self._timeout: Optional[float] = flush_s if flush_s > 0 else None
        self._clock = clock
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._file = None
        self._dirty = False
        self._last_flush = 0
        self._cv = threading.Condition()
        self.written = 0    # 파일 버퍼에 쓴 줄 수
        self.flushed = 0    # flush까지 끝난 줄 수
        self.errors = 0     # 쓰다 실패한 사건 수

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError('already started')
        folder = os.path.dirname(os.path.abspath(self.path))
        os.makedirs(folder, exist_ok=True)
        self._file = open(self.path, 'a', encoding='utf-8', newline='\n')
        self._last_flush = self._clock()
        self._thread = threading.Thread(target=self._run, name='jsonl-writer', daemon=True)
        self._thread.start()

    def stop(self, timeout: Optional[float] = None) -> None:
        """남은 사건을 모두 쓰고 flush한 뒤 파일을 닫는다."""
        t = self._thread
        if t is None:
            return
        self._stop.set()
        self._sub.wake()
        t.join(timeout)

    def wait_flushed(self, n: int, timeout: Optional[float] = None) -> bool:
        """n줄이 flush될 때까지 기다린다. 시험과 종료 확인용."""
        with self._cv:
            return self._cv.wait_for(lambda: self.flushed >= n, timeout)

    def _write(self, ev: dict) -> None:
        try:
            self._file.write(json.dumps(ev, ensure_ascii=False) + '\n')
            self.written += 1
            self._dirty = True
        except Exception:
            self.errors += 1

    def _flush(self) -> None:
        try:
            self._file.flush()
        except Exception:
            self.errors += 1
        self._dirty = False
        self._last_flush = self._clock()
        with self._cv:
            self.flushed = self.written
            self._cv.notify_all()

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                ev = self._sub.get(self._timeout)
                batch = [] if ev is None else [ev]
                batch.extend(self._sub.drain())
                for e in batch:
                    self._write(e)
                if ev is None and not batch and self._sub.closed:
                    break   # 버스가 닫혔고 큐도 비었다
                if self._dirty and (ev is None or self._clock() - self._last_flush >= self._flush_ns):
                    self._flush()
            for e in self._sub.drain():
                self._write(e)
        finally:
            self._flush()
            try:
                self._file.close()
            except Exception:
                pass


def iter_events(path: str) -> Iterator[dict]:
    """JSONL을 사건 단위로 읽는다. 해석할 수 없는 줄(잘린 꼬리 포함)은 버린다."""
    with open(path, 'rb') as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            try:
                ev = json.loads(line.decode('utf-8'))
            except ValueError:  # UnicodeDecodeError도 ValueError다
                continue
            if isinstance(ev, dict):
                yield ev


def read_events(path: str) -> list:
    return list(iter_events(path))
