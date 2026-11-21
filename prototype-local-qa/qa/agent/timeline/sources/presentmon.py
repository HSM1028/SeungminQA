"""PresentMon 수집원. 게임 프로세스 하나의 프레임 시간을 읽어 0.5초 창의 perf_frame 사건으로 낸다.

구조: PresentMon 콘솔(--output_stdout) -> 줄 -> parse_row -> FrameAggregator -> emit.
수집하지 못하면 정상으로 치지 않고 perf_missing으로 알린다. 사건의 src는 'perf'.
"""
from __future__ import annotations

import collections
import csv
import ctypes
import math
import os
import subprocess
import threading
from typing import Any, Optional

from agent.contracts import Clock, Emit

SRC = 'perf'

# 열 이름 후보(앞이 우선). 판에 따라 이름이 달라서 이름으로 찾고, 없으면 None으로 둔다.
_FRAME_NAMES = ('MsBetweenPresents', 'FrameTime')
_CPU_NAMES = ('MsCPUBusy', 'CPUBusy')
_GPU_NAMES = ('MsGPUBusy', 'GPUBusy')
_QPC_NAMES = ('TimeInQPC',)     # --qpc_time을 주면 TimeInMs 대신 나오는 원시 QPC 눈금

_NA = ('', 'NA', 'N/A')


def parse_header(line: str) -> dict[str, int]:
    """CSV 머리 줄에서 {열 이름: 위치}. 못 읽으면 빈 dict."""
    try:
        row = next(csv.reader([line.strip('﻿\r\n')]), [])
    except csv.Error:
        return {}
    out: dict[str, int] = {}
    for i, name in enumerate(row):
        name = name.strip()
        if name and name not in out:
            out[name] = i
    return out


def _find(columns: dict[str, int], names: tuple) -> Optional[int]:
    lowered = {k.lower(): v for k, v in columns.items()}
    for n in names:
        if n.lower() in lowered:
            return lowered[n.lower()]
    return None


def frame_column(columns: dict[str, int]) -> Optional[int]:
    """프레임 시간 열의 위치. 없으면 None."""
    return _find(columns, _FRAME_NAMES)


def _cell(row: list, idx: Optional[int]) -> tuple:
    """(형식 맞음, 값). NA나 없는 열은 (True, None), 숫자가 아니거나 음수·무한은 (False, None)."""
    if idx is None:
        return True, None
    text = row[idx].strip()
    if text in _NA:
        return True, None
    try:
        v = float(text)
    except ValueError:
        return False, None
    if not math.isfinite(v) or v < 0:
        return False, None
    return True, v


_QPC_FREQ: Optional[int] = None


def qpc_frequency() -> int:
    """QueryPerformanceFrequency(초당 눈금 수). 처음 한 번만 읽는다. Windows가 아니면 1e9(나노초 눈금)."""
    global _QPC_FREQ
    if _QPC_FREQ is None:
        freq = 1_000_000_000
        if os.name == 'nt':
            try:
                k = ctypes.WinDLL('kernel32')
                k.QueryPerformanceFrequency.argtypes = [ctypes.POINTER(ctypes.c_int64)]
                k.QueryPerformanceFrequency.restype = ctypes.c_int
                v = ctypes.c_int64()
                if k.QueryPerformanceFrequency(ctypes.byref(v)) and v.value > 0:
                    freq = v.value
            except (OSError, AttributeError):
                pass
        _QPC_FREQ = freq
    return _QPC_FREQ


def _qpc_ns(row: list, idx: Optional[int], freq: Optional[int]) -> tuple:
    """(형식 맞음, t_ns). QPC 눈금은 정수로 읽어 정밀도를 지킨다. NA나 없는 열은 (True, None)."""
    if idx is None:
        return True, None
    text = row[idx].strip()
    if text in _NA:
        return True, None
    try:
        ticks = int(text)
    except ValueError:
        try:
            f = float(text)
        except ValueError:
            return False, None
        if not math.isfinite(f):
            return False, None
        ticks = int(f)
    if ticks < 0:
        return False, None
    return True, ticks * 1_000_000_000 // (freq or qpc_frequency())


def parse_row(line: str, columns: dict[str, int], qpc_freq: Optional[int] = None) -> Optional[dict]:
    """데이터 줄 -> {'frame_ms', 'cpu_busy_ms', 'gpu_busy_ms', 't_ns'}(float, int 또는 None).
    t_ns는 TimeInQPC x 1e9 // qpc_freq(None이면 시스템 주파수)이며 --qpc_time 열이 없으면 None이다.
    열 수가 머리와 다르거나 숫자가 아닌 칸이 있으면(깨진 줄, 경고 줄) None.
    NA와 머리에 없는 열은 값이 None이다."""
    if not columns:
        return None
    try:
        row = next(csv.reader([line.strip('\r\n')]), [])
    except csv.Error:
        return None
    if len(row) != max(columns.values()) + 1:
        return None
    out = {}
    for key, names in (('frame_ms', _FRAME_NAMES), ('cpu_busy_ms', _CPU_NAMES), ('gpu_busy_ms', _GPU_NAMES)):
        ok, v = _cell(row, _find(columns, names))
        if not ok:
            return None
        out[key] = v
    ok, out['t_ns'] = _qpc_ns(row, _find(columns, _QPC_NAMES), qpc_freq)
    if not ok:
        return None
    return out


def _pct(sorted_xs: list, q: float) -> float:
    k = (len(sorted_xs) - 1) * q / 100.0
    lo = int(math.floor(k))
    hi = min(lo + 1, len(sorted_xs) - 1)
    return sorted_xs[lo] + (sorted_xs[hi] - sorted_xs[lo]) * (k - lo)


def _mean(xs: list) -> Optional[float]:
    return sum(xs) / len(xs) if xs else None


class FrameAggregator:
    """프레임을 window_ms 창으로 묶어 perf_frame을 낸다.

    창은 시각이 창 끝을 넘었을 때 닫힌다(프레임이 없던 창은 내지 않는다). 시각은 add의 t_ns(프레임 자신의
    시각, 첫 t_ns로 창 경계를 맞춘다)가 있으면 그것을, 없으면 add가 불린 시각을 쓴다. 파이프로 줄이 묶여 와도
    창마다 약 window_ms 분량만 들어간다. 프레임 시각 방식에서는 flush가 창을 닫지 않는다(다음 프레임이 닫는다).
    perf_frame data에 창의 범위 t0_ns, t1_ns(프레임 시계)가 들어간다.
    spikes는 그 창의 중앙값의 2배를 넘은 프레임 수다(끊김 판정용).
    missing_after_ms 동안 프레임이 도착하지 않으면 도착 시각 기준으로 perf_missing을 한 번 내고,
    프레임이 다시 오면 다음 공백에 또 낸다.
    """

    def __init__(self, emit: Emit, clock: Clock, window_ms: float = 500, missing_after_ms: float = 5000) -> None:
        self._emit = emit
        self._clock = clock
        self._window_ns = int(window_ms * 1e6)
        self._window_ms = window_ms
        self._missing_ns = int(missing_after_ms * 1e6)
        self._lock = threading.Lock()
        now = clock()
        self._start = now
        self._last_frame = now
        self._missing_sent = False
        self._frame_mode = False     # add에 t_ns가 들어오면 True
        self._ft: list = []
        self._cpu: list = []
        self._gpu: list = []

    def add(self, frame_ms: float, cpu_busy_ms: Optional[float] = None, gpu_busy_ms: Optional[float] = None,
            t_ns: Optional[int] = None) -> None:
        now = self._clock()
        with self._lock:
            if t_ns is not None and not self._frame_mode:
                self._frame_mode = True
                self._start = t_ns
            pending = self._roll(t_ns if t_ns is not None else now)
            self._ft.append(frame_ms)
            if cpu_busy_ms is not None:
                self._cpu.append(cpu_busy_ms)
            if gpu_busy_ms is not None:
                self._gpu.append(gpu_busy_ms)
            self._last_frame = now
            self._missing_sent = False
        self._publish(pending)

    def flush(self, now_ns: int) -> None:
        """프레임이 안 와도 시간이 흐르면 창을 닫고 공백을 알린다. 주기적으로 부른다."""
        with self._lock:
            pending = [] if self._frame_mode else self._roll(now_ns)
            if not self._missing_sent and now_ns - self._last_frame >= self._missing_ns:
                self._missing_sent = True
                pending.append(('perf_missing', {
                    'metric': 'frame_time',
                    'reason': f'no frames for {(now_ns - self._last_frame) / 1e6:.0f} ms'}))
        self._publish(pending)

    def _roll(self, now: int) -> list:
        """창 끝을 넘었으면 닫아 낼 사건을 준다. 잠금 안에서 부른다."""
        pending: list = []
        if now - self._start < self._window_ns:
            return pending
        if self._ft:
            xs = sorted(self._ft)
            p50 = _pct(xs, 50)
            pending.append(('perf_frame', {
                'n': len(xs), 'ft_p50': p50, 'ft_p95': _pct(xs, 95), 'ft_p99': _pct(xs, 99),
                'ft_max': xs[-1], 'spikes': sum(1 for x in xs if x > 2 * p50),
                'cpu_busy_ms': _mean(self._cpu), 'gpu_busy_ms': _mean(self._gpu),
                'window_ms': self._window_ms, 't0_ns': self._start, 't1_ns': self._start + self._window_ns}))
        self._ft, self._cpu, self._gpu = [], [], []
        self._start += (now - self._start) // self._window_ns * self._window_ns
        return pending

    def _publish(self, pending: list) -> None:
        for kind, data in pending:
            self._emit(SRC, kind, data)


class PresentMonSource:
    """PresentMon 콘솔을 프로세스 id로 띄워 stdout CSV를 읽는다.

    start()가 프로세스와 스레드를 시작하고 stop()이 끝낸다. 실행할 수 없거나 프레임 없이 바로 죽으면
    예외 없이 perf_missing을 내고 ok가 False가 된다. threaded=False면 스레드를 만들지 않고
    시험이 pump()·tick()·feed_line()을 직접 부른다. popen은 subprocess.Popen과 같은 인자를 받아야 한다.
    """

    def __init__(self, pid: int, emit: Emit, clock: Clock, session_name: str, exe: str = 'presentmon',
                 popen: Any = subprocess.Popen, window_ms: float = 500, missing_after_ms: float = 5000,
                 threaded: bool = True, qpc_freq: Optional[int] = None, run: Any = subprocess.run) -> None:
        self._pid = pid
        self._emit = emit
        self._clock = clock
        self._session = session_name
        self._exe = exe
        self._popen = popen
        self._run = run
        self._threaded = threaded
        self._qpc_freq = qpc_freq
        self._agg = FrameAggregator(emit, clock, window_ms, missing_after_ms)
        self._columns: dict[str, int] = {}
        self._lock = threading.Lock()
        self._lines = 0
        self._frames = 0
        self._dropped = 0
        self._tail: collections.deque = collections.deque(maxlen=3)   # 파싱 못 한 최근 줄(실패 이유용)
        self._fail_sent = False
        self._column_sent = False
        self._lost_sent = False
        self._ok = True
        self._stopping = False
        self._proc: Any = None
        self._stop_evt = threading.Event()
        self._threads: list = []

    @property
    def ok(self) -> bool:
        return self._ok

    def command(self) -> list[str]:
        return [self._exe, '--process_id', str(self._pid), '--output_stdout', '--no_console_stats',
                '--stop_existing_session', '--session_name', self._session, '--terminate_on_proc_exit', '--qpc_time']

    def start(self) -> bool:
        if self._proc is not None:
            return self._ok
        try:
            proc = self._popen(
                self.command(), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding='utf-8', errors='replace', bufsize=1,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        except (OSError, ValueError) as exc:
            self._fail(f'cannot start {self._exe}: {exc}')
            return False
        self._proc = proc
        rc = proc.poll()
        if rc is not None:
            self._fail(f'{self._exe} exited immediately (code {rc})')
            return False
        if self._threaded:
            for target in (self.pump, self._tick_loop):
                t = threading.Thread(target=target, name='presentmon', daemon=True)
                t.start()
                self._threads.append(t)
        return True

    def stop(self) -> None:
        self._stopping = True
        self._stop_evt.set()
        proc = self._proc
        if proc is not None:
            try:
                if proc.poll() is None:
                    # 추적 세션을 끝내 달라고 해야 PresentMon이 남은 줄을 쓰고 스스로 끝난다.
                    # 그냥 죽이면 ETW 세션이 남고, 남은 세션이 쌓이면 다음 수집에서 프레임이 유실된다.
                    self._end_session()
                    try:
                        proc.wait(timeout=3.0)
                    except subprocess.TimeoutExpired:
                        pass
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=2.0)
            except (OSError, subprocess.TimeoutExpired):
                pass
        for t in self._threads:
            t.join(timeout=1.0)

    def _end_session(self) -> None:
        try:
            self._run([self._exe, '--terminate_existing_session', '--session_name', self._session],
                      stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                      timeout=5.0, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        except (OSError, ValueError, subprocess.SubprocessError):
            pass

    def pump(self) -> None:
        """stdout을 끝까지 읽어 줄마다 feed_line을 부른다. 끝(EOF)에서 비정상 종료를 판정한다."""
        proc = self._proc
        stream = getattr(proc, 'stdout', None)
        if stream is not None:
            try:
                for line in iter(stream.readline, ''):
                    self.feed_line(line)
            except (OSError, ValueError):
                pass
        self._on_eof()

    def tick(self) -> None:
        """프레임이 없어도 창을 닫고 공백을 알린다."""
        self._agg.flush(self._clock())

    def _tick_loop(self) -> None:
        while not self._stop_evt.wait(0.25):
            self.tick()

    def feed_line(self, line: str) -> None:
        """CSV 한 줄(머리 줄, 데이터 줄, 섞여 들어온 경고 줄)을 처리한다. 예외를 던지지 않는다."""
        text = line.strip('﻿\r\n')
        with self._lock:
            self._lines += 1
        if not text.strip():
            return
        if 'ETW events were lost' in text and not self._lost_sent:
            self._lost_sent = True      # 추적 세션이 이벤트를 놓쳤다. 프레임 수치가 비어 있을 수 있다
            self._emit(SRC, 'perf_missing', {'metric': 'frame_time', 'reason': text.strip()[:120]})
            return
        if text.startswith('Application,'):
            self._columns = parse_header(text)
            if frame_column(self._columns) is None and not self._column_sent:
                self._column_sent = True
                self._emit(SRC, 'perf_missing', {'metric': 'frame_time',
                                                 'reason': 'frame time column not in header'})
            return
        row = parse_row(text, self._columns, self._qpc_freq)
        if row is None or row['frame_ms'] is None:
            with self._lock:
                self._dropped += 1
                if row is None:
                    self._tail.append(text[:120])
            return
        with self._lock:
            self._frames += 1
        self._agg.add(row['frame_ms'], row['cpu_busy_ms'], row['gpu_busy_ms'], row['t_ns'])

    def stats(self) -> dict:
        with self._lock:
            return {'lines': self._lines, 'frames': self._frames, 'dropped': self._dropped}

    def _on_eof(self) -> None:
        if self._stopping or self._frames > 0:
            return      # 우리가 끈 것이거나 게임이 끝나 PresentMon도 끝난 것
        proc = self._proc
        rc = proc.poll() if proc is not None else None
        tail = f': {" | ".join(self._tail)}' if self._tail else ''
        self._fail(f'{self._exe} exited without frames (code {rc}){tail}')

    def _fail(self, reason: str) -> None:
        self._ok = False
        if self._fail_sent:
            return
        self._fail_sent = True
        self._emit(SRC, 'perf_missing', {'metric': 'frame_time', 'reason': reason})
