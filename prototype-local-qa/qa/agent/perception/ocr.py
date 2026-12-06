"""글자 읽기. Tesseract 실행 파일을 하위 프로세스로 부른다(파이썬 바인딩 없음).

느린 지각 스레드에서만 부른다. BT 틱 안에서 부르지 않는다.
"""
from __future__ import annotations

import io
import os
import shutil
import subprocess
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence, Union

import numpy as np
from PIL import Image

DEFAULT_EXE = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
_NO_WINDOW = getattr(subprocess, 'CREATE_NO_WINDOW', 0)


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


@dataclass(frozen=True)
class Word:
    """read_words가 돌려주는 낱말 하나. conf는 Tesseract 신뢰도(0~100), 위치는 읽은 그림 안 픽셀."""
    text: str
    conf: float
    x0: float
    y0: float
    x1: float
    y1: float


def parse_tsv(text: str) -> list[Word]:
    """`tesseract ... tsv` 출력을 Word 목록으로. 머리줄·구조 행(conf<0)·빈 글자·깨진 줄은 버린다."""
    words: list[Word] = []
    for line in str(text or '').splitlines():
        cols = line.split('\t', 11)
        if len(cols) < 12 or cols[0] == 'level':
            continue
        try:
            conf = float(cols[10])
            left, top, width, height = (float(c) for c in cols[6:10])
        except ValueError:
            continue
        word = cols[11].strip()
        if conf < 0 or not word:
            continue
        words.append(Word(word, conf, left, top, left + width, top + height))
    return words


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
        self.errors = 0
        self.last_error: Optional[str] = None

    def _command(self) -> list[str]:
        return [self.exe, 'stdin', 'stdout', '--psm', str(self.psm), '-l', self.lang, *self.config]

    def _fail(self, why: str) -> str:
        self.errors += 1
        self.last_error = why
        return ''

    def read(self, image: np.ndarray) -> str:
        try:
            png = _encode_png(prepare(image) if self.preprocess else image)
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
        return str(out or '').strip()

    def read_words(self, image: np.ndarray, psm: int = 6) -> list[Word]:
        """낱말·신뢰도·위치를 읽는다(`tesseract stdin stdout --psm N ... tsv`). 위치는 image 안 픽셀.

        빈 결과·시간 초과·0이 아닌 종료 코드·실행 오류는 빈 목록을 주고 errors를 올린다(빈 결과는 오류 아님).
        preprocess가 참이면 prepare()를 거쳐 읽고 위치는 원래 image 픽셀로 되돌린다.
        """
        try:
            src = np.asarray(image)
            sent = prepare(src) if self.preprocess else src
            scale = (sent.shape[1] / src.shape[1]) if sent.shape[1] != src.shape[1] else 1.0
            png = _encode_png(sent)
            cmd = [self.exe, 'stdin', 'stdout', '--psm', str(psm), '-l', self.lang, *self.config, 'tsv']
            done = self._run(cmd, input=png, capture_output=True,
                             timeout=self.timeout_s, creationflags=_NO_WINDOW)
        except subprocess.TimeoutExpired:
            self._fail('timeout')
            return []
        except Exception as ex:
            self._fail(f'{type(ex).__name__}: {ex}')
            return []
        if done.returncode != 0:
            self._fail(f'exit code {done.returncode}')
            return []
        out = done.stdout
        if isinstance(out, (bytes, bytearray)):
            out = bytes(out).decode('utf-8', errors='replace')
        words = parse_tsv(str(out or ''))
        if scale != 1.0:
            words = [Word(w.text, w.conf, w.x0 / scale, w.y0 / scale, w.x1 / scale, w.y1 / scale) for w in words]
        return words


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
