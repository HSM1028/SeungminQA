"""프로세스와 GPU 계측 수집원. 1 Hz로 perf_sys 사건을 낸다. 사건의 src는 'perf'.

프로세스 값은 Windows API(ctypes), GPU 값은 nvidia-smi에서 얻는다. 못 얻은 값은 None이고,
수집하지 못한 사실은 perf_missing으로 알린다(정상으로 치지 않는다).
"""
from __future__ import annotations

import ctypes
import os
import subprocess
import threading
from ctypes import wintypes
from typing import Any, Optional

from agent.contracts import Clock, Emit, null_emit

SRC = 'perf'

_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_STILL_ACTIVE = 259
_MB = 1024 * 1024


class _FILETIME(ctypes.Structure):
    _fields_ = [('dwLowDateTime', wintypes.DWORD), ('dwHighDateTime', wintypes.DWORD)]

    def ticks(self) -> int:
        """100 ns 단위."""
        return (self.dwHighDateTime << 32) | self.dwLowDateTime


class _PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
    _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD),
                ('PeakWorkingSetSize', ctypes.c_size_t), ('WorkingSetSize', ctypes.c_size_t),
                ('QuotaPeakPagedPoolUsage', ctypes.c_size_t), ('QuotaPagedPoolUsage', ctypes.c_size_t),
                ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t), ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
                ('PagefileUsage', ctypes.c_size_t), ('PeakPagefileUsage', ctypes.c_size_t),
                ('PrivateUsage', ctypes.c_size_t)]


def _load_kernel32() -> Any:
    """kernel32와 함수 시그니처. Windows가 아니면 None. 64비트에서 핸들·크기가 잘리지 않게 형을 지정한다."""
    if os.name != 'nt':
        return None
    k = ctypes.WinDLL('kernel32', use_last_error=True)
    k.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k.OpenProcess.restype = wintypes.HANDLE
    k.CloseHandle.argtypes = [wintypes.HANDLE]
    k.CloseHandle.restype = wintypes.BOOL
    k.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    k.GetExitCodeProcess.restype = wintypes.BOOL
    k.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(_FILETIME)] * 4
    k.GetProcessTimes.restype = wintypes.BOOL
    k.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESS_MEMORY_COUNTERS_EX),
                                          wintypes.DWORD]
    k.K32GetProcessMemoryInfo.restype = wintypes.BOOL
    k.GetProcessHandleCount.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    k.GetProcessHandleCount.restype = wintypes.BOOL
    return k


class ProcessSampler:
    """프로세스 하나의 CPU·메모리·핸들 수를 읽는다(읽기 전용 OS 호출).

    sample(now_ns) -> {cpu_percent, rss_mb, private_mb, handles}. 프로세스가 없거나 열 수 없으면 None.
    cpu_percent는 직전 표본과의 CPU 시간 차 / 벽시계 차 x 100이다(코어 하나 기준이라 100을 넘을 수 있다).
    첫 표본은 비교할 직전이 없어 cpu_percent가 None이다.
    """

    def __init__(self, pid: int) -> None:
        self._pid = pid
        self._k: Any = None
        self._handle: Any = None
        self._prev: Optional[tuple] = None     # (now_ns, cpu_ns)
        self.error: Optional[str] = None

    def _open(self) -> bool:
        if self._handle:
            return True
        try:
            if self._k is None:
                self._k = _load_kernel32()
            if self._k is None:
                self.error = 'not windows'
                return False
            h = self._k.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, int(self._pid))
        except (OSError, ValueError, AttributeError) as exc:
            self.error = f'api error: {exc}'
            return False
        if not h:
            self.error = f'OpenProcess failed (winerror {ctypes.get_last_error()})'
            return False
        self._handle = h
        self._prev = None
        return True

    def close(self) -> None:
        if self._handle and self._k is not None:
            self._k.CloseHandle(self._handle)
        self._handle = None

    def sample(self, now_ns: int) -> Optional[dict]:
        if not self._open():
            return None
        k, h = self._k, self._handle
        code = wintypes.DWORD()
        if not k.GetExitCodeProcess(h, ctypes.byref(code)) or code.value != _STILL_ACTIVE:
            self.error = 'process exited'
            self.close()
            return None
        created, exited, kernel, user = _FILETIME(), _FILETIME(), _FILETIME(), _FILETIME()
        cpu_percent = None
        if k.GetProcessTimes(h, ctypes.byref(created), ctypes.byref(exited), ctypes.byref(kernel),
                             ctypes.byref(user)):
            cpu_ns = (kernel.ticks() + user.ticks()) * 100
            if self._prev is not None and now_ns > self._prev[0]:
                cpu_percent = round((cpu_ns - self._prev[1]) / (now_ns - self._prev[0]) * 100.0, 2)
            self._prev = (now_ns, cpu_ns)
        mem = _PROCESS_MEMORY_COUNTERS_EX()
        mem.cb = ctypes.sizeof(mem)
        rss_mb = private_mb = None
        if k.K32GetProcessMemoryInfo(h, ctypes.byref(mem), mem.cb):
            rss_mb = round(mem.WorkingSetSize / _MB, 2)
            private_mb = round(mem.PrivateUsage / _MB, 2)
        count = wintypes.DWORD()
        handles = count.value if k.GetProcessHandleCount(h, ctypes.byref(count)) else None
        return {'cpu_percent': cpu_percent, 'rss_mb': rss_mb, 'private_mb': private_mb, 'handles': handles}


def parse_gpu_line(line: str) -> Optional[dict]:
    """nvidia-smi 한 줄('37, 4265') -> {'gpu_percent', 'vram_mb'}. [N/A] 칸은 None. 형식이 틀리면 None."""
    parts = [p.strip() for p in line.strip().split(',')]
    if len(parts) != 2:
        return None
    vals = []
    for p in parts:
        if p.upper() in ('[N/A]', 'N/A', 'NA'):
            vals.append(None)
            continue
        try:
            v = float(p)
        except ValueError:
            return None
        if v != v or v < 0 or v == float('inf'):
            return None
        vals.append(v)
    if vals[0] is None and vals[1] is None:
        return None
    return {'gpu_percent': vals[0], 'vram_mb': vals[1]}


class GpuSampler:
    """nvidia-smi를 -l 1로 띄워 최신 GPU 값을 보관한다.

    값은 GPU 전체의 사용률과 VRAM 사용량이다. 게임 프로세스별 값이 아니다(다른 프로그램의 사용량이 섞인다).
    GPU가 여러 개면 마지막에 읽은 줄의 값이 남는다. 실행할 수 없으면 값은 None이고 perf_missing을 한 번 낸다.
    threaded=False면 스레드를 만들지 않고 시험이 pump()나 feed_line()을 직접 부른다.
    """

    QUERY = ['--query-gpu=utilization.gpu,memory.used', '--format=csv,noheader,nounits', '-l', '1']

    def __init__(self, popen: Any = subprocess.Popen, emit: Optional[Emit] = None, exe: str = 'nvidia-smi',
                 threaded: bool = True) -> None:
        self._popen = popen
        self._emit = emit or null_emit
        self._exe = exe
        self._threaded = threaded
        self._lock = threading.Lock()
        self._latest: Optional[dict] = None
        self._proc: Any = None
        self._thread: Optional[threading.Thread] = None
        self._stopping = False
        self._fail_sent = False

    def start(self) -> bool:
        if self._proc is not None:
            return True
        try:
            proc = self._popen(
                [self._exe] + self.QUERY, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, text=True, encoding='utf-8', errors='replace', bufsize=1,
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
            self._thread = threading.Thread(target=self.pump, name='gpu-sampler', daemon=True)
            self._thread.start()
        return True

    def stop(self) -> None:
        self._stopping = True
        proc = self._proc
        if proc is not None:
            try:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=2.0)
            except (OSError, subprocess.TimeoutExpired):
                pass
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    def pump(self) -> None:
        """stdout을 끝까지 읽는다. 끝났는데 우리가 끈 게 아니면 값을 버리고 알린다."""
        stream = getattr(self._proc, 'stdout', None)
        if stream is not None:
            try:
                for line in iter(stream.readline, ''):
                    self.feed_line(line)
            except (OSError, ValueError):
                pass
        if not self._stopping:
            with self._lock:
                self._latest = None
            self._fail('nvidia-smi output ended')

    def feed_line(self, line: str) -> None:
        parsed = parse_gpu_line(line)
        if parsed is not None:
            with self._lock:
                self._latest = parsed

    def latest(self) -> Optional[dict]:
        with self._lock:
            return dict(self._latest) if self._latest else None

    def _fail(self, reason: str) -> None:
        if self._fail_sent:
            return
        self._fail_sent = True
        self._emit(SRC, 'perf_missing', {'metric': 'gpu', 'reason': reason})


class SysmonSource:
    """hz 주기로 perf_sys를 낸다. 못 얻은 값은 None이다.

    프로세스 표본을 못 얻으면 perf_missing(metric 'process')을 한 번 내고(다시 얻으면 다음 실패에 또 낸다),
    perf_sys는 계속 낸다. step()은 스레드 없이 한 번 표본을 낸다(시험과 스레드 둘 다 쓴다).
    """

    def __init__(self, pid: int, emit: Emit, clock: Clock, hz: float = 1.0,
                 process_sampler: Optional[ProcessSampler] = None,
                 gpu_sampler: Optional[GpuSampler] = None) -> None:
        self._emit = emit
        self._clock = clock
        self._period = 1.0 / hz if hz > 0 else 1.0
        self._proc = process_sampler if process_sampler is not None else ProcessSampler(pid)
        self._gpu = gpu_sampler if gpu_sampler is not None else GpuSampler(emit=emit)
        self._missing_sent = False
        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._thread is not None:
            return
        self._gpu.start()
        self._thread = threading.Thread(target=self._loop, name='sysmon', daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._gpu.stop()
        close = getattr(self._proc, 'close', None)
        if close is not None:
            close()

    def _loop(self) -> None:
        while not self._stop_evt.is_set():
            self.step()
            self._stop_evt.wait(self._period)

    def step(self) -> None:
        try:
            proc = self._proc.sample(self._clock())
        except Exception:      # 표본 하나가 수집 전체를 죽이지 않게
            proc = None
        if proc is None:
            if not self._missing_sent:
                self._missing_sent = True
                reason = getattr(self._proc, 'error', None) or 'process sample unavailable'
                self._emit(SRC, 'perf_missing', {'metric': 'process', 'reason': reason})
        else:
            self._missing_sent = False
        proc = proc or {}
        gpu = self._gpu.latest() or {}
        self._emit(SRC, 'perf_sys', {
            'cpu_percent': proc.get('cpu_percent'), 'rss_mb': proc.get('rss_mb'),
            'private_mb': proc.get('private_mb'), 'handles': proc.get('handles'),
            'gpu_percent': gpu.get('gpu_percent'), 'vram_mb': gpu.get('vram_mb')})
