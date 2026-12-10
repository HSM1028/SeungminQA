"""글자 읽기. Tesseract 실행 파일을 하위 프로세스로 부른다(파이썬 바인딩 없음).

느린 지각 스레드에서만 부른다. BT 틱 안에서 부르지 않는다.
"""
from __future__ import annotations

from collections import OrderedDict
import ctypes
import glob
import hashlib
import io
import os
import shutil
import subprocess
import threading
from typing import Any, Callable, Optional, Sequence, Union

import numpy as np
from PIL import Image

DEFAULT_EXE = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
_NO_WINDOW = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
_DLL_DIRS: dict[str, Any] = {}
_LIB_CACHE: dict[str, Any] = {}
_LIB_LOCK = threading.Lock()


def _parse_tess_vars(config: Sequence[str]) -> Optional[list[tuple[str, str]]]:
    """Parse ['-c', 'k=v', ...] into pairs; return None if unsupported flags are present."""
    pairs: list[tuple[str, str]] = []
    i = 0
    items = list(config)
    while i < len(items):
        if items[i] == '-c' and i + 1 < len(items) and '=' in items[i + 1]:
            k, v = items[i + 1].split('=', 1)
            pairs.append((k, v))
            i += 2
        else:
            return None
    return pairs


def _load_libtesseract(exe: str):
    """Load libtesseract-5.dll (sibling of tesseract.exe) once via ctypes, or return None."""
    tess_dir = os.path.dirname(os.path.abspath(exe))
    if not os.path.isdir(tess_dir):
        return None
    tessdata = os.path.join(tess_dir, 'tessdata')
    if not os.path.isdir(tessdata):
        return None
    with _LIB_LOCK:
        if tess_dir in _LIB_CACHE:
            return _LIB_CACHE[tess_dir]
        cands = [os.path.join(tess_dir, 'libtesseract-5.dll')]
        cands.extend(sorted(glob.glob(os.path.join(tess_dir, 'libtesseract-*.dll'))))
        dll_path = next((p for p in cands if os.path.isfile(p)), None)
        if dll_path is None:
            _LIB_CACHE[tess_dir] = None
            return None
        try:
            if hasattr(os, 'add_dll_directory') and tess_dir not in _DLL_DIRS:
                _DLL_DIRS[tess_dir] = os.add_dll_directory(tess_dir)
            lib = ctypes.CDLL(dll_path)
            lib.TessBaseAPICreate.restype = ctypes.c_void_p
            lib.TessBaseAPIInit3.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
            lib.TessBaseAPIInit3.restype = ctypes.c_int
            lib.TessBaseAPISetPageSegMode.argtypes = [ctypes.c_void_p, ctypes.c_int]
            lib.TessBaseAPISetVariable.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
            lib.TessBaseAPISetImage.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ]
            lib.TessBaseAPISetSourceResolution.argtypes = [ctypes.c_void_p, ctypes.c_int]
            lib.TessBaseAPIGetUTF8Text.argtypes = [ctypes.c_void_p]
            lib.TessBaseAPIGetUTF8Text.restype = ctypes.c_void_p
            lib.TessDeleteText.argtypes = [ctypes.c_void_p]
            lib.TessBaseAPIDelete.argtypes = [ctypes.c_void_p]
            result = (lib, tessdata)
        except Exception:
            result = None
        _LIB_CACHE[tess_dir] = result
        return result


class _InProcTesseract:
    """Persistent in-process TessBaseAPI instance (~2 ms/call vs ~103 ms subprocess spawn)."""

    def __init__(self, lib: Any, tessdata: str, lang: str, psm: int, vars_kv: list[tuple[str, str]]) -> None:
        self._lib = lib
        self._api = lib.TessBaseAPICreate()
        if not self._api:
            raise RuntimeError('TessBaseAPICreate returned null')
        rc = int(lib.TessBaseAPIInit3(self._api, tessdata.encode('utf-8'), lang.encode('utf-8')))
        if rc != 0:
            lib.TessBaseAPIDelete(self._api)
            self._api = None
            raise RuntimeError(f'TessBaseAPIInit3 failed: {rc}')
        lib.TessBaseAPISetPageSegMode(self._api, int(psm))
        has_debug = any(k == 'debug_file' for k, _ in vars_kv)
        if not has_debug:
            lib.TessBaseAPISetVariable(self._api, b'debug_file', os.devnull.encode('utf-8'))
        for k, v in vars_kv:
            lib.TessBaseAPISetVariable(self._api, k.encode('utf-8'), v.encode('utf-8'))

    def read(self, img: np.ndarray) -> str:
        arr = np.ascontiguousarray(img, dtype=np.uint8)
        if arr.ndim == 2:
            h, w = arr.shape
            bpp = 1
        elif arr.ndim == 3 and arr.shape[2] in (1, 3, 4):
            h, w, bpp = arr.shape
            if bpp == 4:
                arr = np.ascontiguousarray(arr[..., :3], dtype=np.uint8)
                bpp = 3
        else:
            raise ValueError(f'unsupported image shape: {arr.shape}')
        if not self._api:
            raise RuntimeError('TessBaseAPI is closed')
        if h <= 0 or w <= 0:
            return ''
        self._lib.TessBaseAPISetImage(self._api, arr.ctypes.data, int(w), int(h), int(bpp), int(arr.strides[0]))
        self._lib.TessBaseAPISetSourceResolution(self._api, 70)
        ptr = self._lib.TessBaseAPIGetUTF8Text(self._api)
        if not ptr:
            return ''
        try:
            return ctypes.string_at(ptr).decode('utf-8', errors='replace').strip()
        finally:
            self._lib.TessDeleteText(ptr)

    def close(self) -> None:
        api = self._api
        if api:
            self._api = None
            try:
                self._lib.TessBaseAPIDelete(api)
            except Exception:
                pass

    def __del__(self) -> None:
        self.close()


class OcrUnavailable(Exception):
    """Tesseract 실행 파일을 찾지 못했다."""


def find_tesseract(exe: Optional[str] = None) -> str:
    """exe → PATH의 tesseract → 기본 설치 경로 순으로 찾는다. 없으면 OcrUnavailable."""
    if exe:
        return exe
    found = shutil.which('tesseract')
    if found:
        return found
    if os.path.isfile(DEFAULT_EXE):
        return DEFAULT_EXE
    raise OcrUnavailable('tesseract 실행 파일을 찾을 수 없음')


def _encode_png(image: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(image, dtype=np.uint8)).save(buf, format='PNG')
    return buf.getvalue()


class TesseractOcr:
    """read(image) -> 글자. image는 (H, W, 3) uint8 RGB(회색조 2차원도 받는다).

    시간 초과·0이 아닌 종료 코드·실행 오류는 빈 문자열을 주고 errors를 올린다.
    preprocess가 참이면 읽기 전에 prepare()를 거친다(기본은 하지 않는다. 부르는 쪽이 정한다).
    config는 명령줄 끝에 그대로 붙는 인자다(예: ['-c', 'tessedit_char_whitelist=0123456789M']).
    """

    def __init__(self, exe: Optional[str] = None, lang: str = 'eng', psm: int = 7,
                 timeout_s: float = 3.0, run: Callable[..., Any] = subprocess.run,
                 preprocess: bool = False, config: Sequence[str] = ()) -> None:
        self.exe = find_tesseract(exe)
        self.lang = lang
        self.psm = psm
        self.timeout_s = timeout_s
        self.preprocess = preprocess
        self.config = [str(c) for c in config]
        self._run = run
        self._use_inproc = (run is subprocess.run) and (os.environ.get('QA_OCR_INPROC', '1').strip() != '0')
        self._inproc_init_done = False
        self._inproc: Optional[_InProcTesseract] = None
        self._inproc_lock = threading.Lock()
        self._cache: OrderedDict[tuple[tuple[int, ...], bytes], str] = OrderedDict()
        self._cache_max = 8
        self.errors = 0
        self.last_error: Optional[str] = None

    def _get_inproc(self) -> Optional[_InProcTesseract]:
        if not self._use_inproc:
            return None
        if self._inproc_init_done:
            return self._inproc
        self._inproc_init_done = True
        vars_kv = _parse_tess_vars(self.config)
        if vars_kv is None:
            return None
        loaded = _load_libtesseract(self.exe)
        if loaded is None:
            return None
        try:
            self._inproc = _InProcTesseract(loaded[0], loaded[1], self.lang, self.psm, vars_kv)
        except Exception:
            self._inproc = None
        return self._inproc

    def close(self) -> None:
        with self._inproc_lock:
            if self._inproc is not None:
                self._inproc.close()
                self._inproc = None

    def _command(self) -> list[str]:
        return [self.exe, 'stdin', 'stdout', '--psm', str(self.psm), '-l', self.lang, *self.config]

    def _fail(self, why: str) -> str:
        self.errors += 1
        self.last_error = why
        return ''

    def read(self, image: np.ndarray) -> str:
        try:
            proc_img = prepare(image) if self.preprocess else np.asarray(image, dtype=np.uint8)
        except Exception as ex:
            return self._fail(f'{type(ex).__name__}: {ex}')
        return self.read_prepared(proc_img)

    def read_prepared(self, proc_img: np.ndarray) -> str:
        proc_img = np.asarray(proc_img, dtype=np.uint8)
        if self._use_inproc:
            with self._inproc_lock:
                key = (tuple(proc_img.shape), hashlib.blake2b(np.ascontiguousarray(proc_img).tobytes(), digest_size=16).digest())
                cached = self._cache.get(key)
                if cached is not None:
                    self._cache.move_to_end(key)
                    return cached
                eng = self._get_inproc()
                if eng is not None:
                    try:
                        text = eng.read(proc_img)
                        self._cache[key] = text
                        if len(self._cache) > self._cache_max:
                            self._cache.popitem(last=False)
                        return text
                    except ValueError as ex:
                        return self._fail(f'{type(ex).__name__}: {ex}')
                    except Exception:
                        eng.close()
                        self._inproc = None
        try:
            png = _encode_png(proc_img)
            done = self._run(self._command(), input=png, capture_output=True,
                             timeout=self.timeout_s, creationflags=_NO_WINDOW)
        except subprocess.TimeoutExpired:
            return self._fail('timeout')
        except Exception as ex:
            return self._fail(f'{type(ex).__name__}: {ex}')
        if done.returncode != 0:
            return self._fail(f'exit code {done.returncode}')
        out = done.stdout
        if isinstance(out, (bytes, bytearray)):
            out = bytes(out).decode('utf-8', errors='replace')
        text = str(out or '').strip()
        if self._use_inproc:
            with self._inproc_lock:
                self._cache[key] = text
                if len(self._cache) > self._cache_max:
                    self._cache.popitem(last=False)
        return text


def prepare(image: np.ndarray, scale: int = 2, invert: Union[bool, str] = 'auto') -> np.ndarray:
    """OCR 전처리. 회색조로 바꾸고 scale배 확대한다. 결과는 (H*scale, W*scale) uint8.

    invert='auto'면 평균 밝기가 중간보다 어두울 때(어두운 바탕에 흰 글자) 뒤집는다.
    """
    a = np.asarray(image)
    if a.ndim == 3:
        gray = a[..., :3].astype(np.float32) @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    else:
        gray = a.astype(np.float32)
    gray = np.clip(gray, 0, 255)
    flip = bool(gray.mean() < 128) if invert == 'auto' else bool(invert)
    if flip:
        gray = 255.0 - gray
    img = Image.fromarray(gray.astype(np.uint8))
    if scale > 1:
        img = img.resize((img.width * scale, img.height * scale), Image.Resampling.LANCZOS)
    return np.asarray(img, dtype=np.uint8)


def prepare_bright_strokes(image: np.ndarray, *, ksize: int = 9, scale: int = 2) -> Optional[np.ndarray]:
    """Isolate thin bright HUD strokes via morphological white top-hat so large bright occluders
    (e.g. arms, lamps, sky inside the ROI) do not turn into black blotches under inversion."""
    try:
        import cv2
    except Exception:
        return None
    a = np.asarray(image)
    if a.ndim < 2 or a.shape[0] < 8 or a.shape[1] < 16:
        return None
    if a.ndim == 3 and a.shape[2] >= 3:
        gray = cv2.cvtColor(np.ascontiguousarray(a[..., :3], dtype=np.uint8), cv2.COLOR_RGB2GRAY)
    else:
        gray = np.ascontiguousarray(a[..., 0] if a.ndim == 3 else a, dtype=np.uint8)
    k = max(3, int(ksize) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    norm = np.clip((tophat.astype(np.float32) - 25.0) * (255.0 / 160.0), 0.0, 255.0).astype(np.uint8)
    inv = 255 - norm
    s = max(1, int(scale))
    if s > 1:
        inv = cv2.resize(inv, (inv.shape[1] * s, inv.shape[0] * s), interpolation=cv2.INTER_CUBIC)
    return np.ascontiguousarray(inv, dtype=np.uint8)


# ---------------------------------------------------------------- 글자 비교

def normalize(text: str) -> str:
    """소문자, 앞뒤 공백 제거, 연속 공백 하나로."""
    return ' '.join(str(text).lower().split())


def matches(text: str, pattern: str) -> bool:
    """정규화한 글자에 정규화한 pattern이 들어 있는가. 빈 pattern은 거짓."""
    p = normalize(pattern)
    return bool(p) and p in normalize(text)


def _edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def fuzzy(text: str, pattern: str, max_edits: int = 1) -> bool:
    """OCR 오독을 견디는 짧은 문구 비교. text 안에 pattern과 편집 거리 max_edits 이하인 구간이 있는가.

    구간은 낱말 경계(영숫자가 아닌 글자나 양 끝)에서 시작하고 끝나야 한다.
    "terminal off"가 "terminal on"과 맞는 오탐을 막는다. 짧은 문구는 허용 오차를 줄인다(길이 // 4).
    """
    t, p = normalize(text), normalize(pattern)
    if not p:
        return False
    if p in t:
        return True
    edits = min(max_edits, len(p) // 4)
    if edits <= 0:
        return False
    starts = [i for i in range(len(t)) if i == 0 or not t[i - 1].isalnum()]
    ends = [j for j in range(1, len(t) + 1) if j == len(t) or not t[j].isalnum()]
    for i in starts:
        for j in ends:
            if j <= i or abs((j - i) - len(p)) > edits:
                continue
            if _edit_distance(t[i:j], p) <= edits:
                return True
    return False
