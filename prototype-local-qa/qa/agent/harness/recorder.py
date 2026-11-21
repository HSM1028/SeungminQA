"""프레임 기록기: 최신 프레임을 일정 주기로 JPEG로 저장하고 디스크 상한을 지킨다.

파일 이름은 `<t_ns 19자리>_<frame_id>.jpg`라서 이름만으로 시각순 정렬과 구간 검색이 된다.
"""
from __future__ import annotations

import os
import re
import threading
from collections import deque
from pathlib import Path
from typing import Optional

from agent.contracts import Clock, Emit, Frame, FrameSource, default_clock, null_emit

_NAME_RE = re.compile(r'^(\d{19})_(\d+)\.jpg$')


def frame_name(t_ns: int, frame_id: int) -> str:
    return f'{t_ns:019d}_{frame_id}.jpg'


def _parse(path: Path) -> Optional[tuple[int, int]]:
    """파일 이름에서 (t_ns, frame_id)를 읽는다. 형식이 다르면 None."""
    m = _NAME_RE.match(path.name)
    return (int(m.group(1)), int(m.group(2))) if m else None


def list_frames(frames_dir, t0_ns: int, t1_ns: int) -> list[Path]:
    """폴더에서 t0_ns..t1_ns(양끝 포함)에 찍힌 프레임을 시각순으로 찾는다. 폴더가 없으면 빈 목록."""
    d = Path(frames_dir)
    if not d.is_dir():
        return []
    found = []
    for p in d.glob('*.jpg'):
        key = _parse(p)
        if key is not None and t0_ns <= key[0] <= t1_ns:
            found.append((key, p))
    found.sort(key=lambda kp: kp[0])
    return [p for _, p in found]


class FrameRecorder:
    """step()마다 최신 프레임을 보고 저장할지 정한다. start()가 스레드로 step()을 반복한다."""

    def __init__(self, source: FrameSource, out_dir, clock: Clock = default_clock,
                 emit: Emit = null_emit, hz: float = 10, max_bytes: int = 2_000_000_000,
                 quality: int = 80) -> None:
        if hz <= 0:
            raise ValueError('hz must be positive')
        self._source = source
        self._clock = clock
        self._emit = emit
        self._period_ns = int(1e9 / hz)
        self._max_bytes = max_bytes
        self._quality = quality
        self.frames_dir = Path(out_dir) / 'frames'
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._last_id: Optional[int] = None
        self._last_save_ns: Optional[int] = None
        self._saved = 0
        self._deleted = 0
        self._errors = 0
        # 이미 폴더에 있던 파일도 상한 계산에 넣는다.
        self._files: deque[tuple[Path, int]] = deque()
        self._bytes = 0
        existing = []
        for p in self.frames_dir.glob('*.jpg'):
            key = _parse(p)
            if key is not None:
                existing.append((key, p))
        for _, p in sorted(existing, key=lambda kp: kp[0]):
            size = p.stat().st_size
            self._files.append((p, size))
            self._bytes += size
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------ 저장

    def step(self) -> Optional[Path]:
        """저장했으면 경로를, 아니면 None을 준다."""
        with self._lock:
            frame = self._source.latest()
            if frame is None or frame.frame_id == self._last_id:
                return None
            now = self._clock()
            if self._last_save_ns is not None and now - self._last_save_ns < self._period_ns:
                return None
            self._last_id = frame.frame_id  # 실패한 프레임을 되풀이해 시도하지 않는다
            try:
                path, size = self._write(frame)
            except Exception as exc:
                self._errors += 1
                self._emit('recorder', 'capture_error',
                           {'error': f'recorder: {type(exc).__name__}: {exc}'})
                return None
            self._last_save_ns = now
            self._saved += 1
            self._files.append((path, size))
            self._bytes += size
            self._evict()
            return path

    def _write(self, frame: Frame) -> tuple[Path, int]:
        import numpy as np
        from PIL import Image
        path = self.frames_dir / frame_name(frame.t_ns, frame.frame_id)
        tmp = path.with_name(path.name + '.tmp')  # 쓰는 도중의 파일이 목록에 보이지 않게 한다
        try:
            Image.fromarray(np.ascontiguousarray(frame.image)).save(
                tmp, format='JPEG', quality=self._quality)
            os.replace(tmp, path)
        except Exception:
            try:
                tmp.unlink()
            except OSError:
                pass
            raise
        return path, path.stat().st_size

    def _evict(self) -> None:
        """총량이 상한을 넘으면 가장 오래된 것부터 지운다. 방금 저장한 것은 남긴다."""
        while self._bytes > self._max_bytes and len(self._files) > 1:
            path, size = self._files.popleft()
            self._bytes -= size
            try:
                path.unlink()
            except FileNotFoundError:
                continue
            except OSError:
                self._errors += 1
                continue
            self._deleted += 1

    # ------------------------------------------------------------ 조회

    def frames_between(self, t0_ns: int, t1_ns: int) -> list[Path]:
        """t0_ns..t1_ns의 프레임. 이미 지워진 것은 뺀다."""
        with self._lock:
            paths = [p for p, _ in self._files]
        found = []
        for p in paths:
            key = _parse(p)
            if key is not None and t0_ns <= key[0] <= t1_ns and p.exists():
                found.append((key, p))
        found.sort(key=lambda kp: kp[0])
        return [p for _, p in found]

    def stats(self) -> dict:
        with self._lock:
            return {'saved': self._saved, 'bytes': self._bytes,
                    'deleted': self._deleted, 'errors': self._errors}

    # ------------------------------------------------------------ 스레드

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name='frame-recorder', daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        t = self._thread
        if t is not None:
            t.join(timeout=2.0)
        self._thread = None

    def _run(self) -> None:
        wait = min(max(self._period_ns / 4e9, 0.005), 0.05)
        while not self._stop.is_set():
            try:
                self.step()
            except Exception:
                with self._lock:
                    self._errors += 1
            self._stop.wait(wait)
