"""로컬 SLM(LM Studio) 클라이언트. 로컬 모델만 쓴다는 것이 선이다.

요청 본문 만들기(build_body)와 응답 해석(parse_response)은 네트워크 없는 순수 함수다.
"""
from __future__ import annotations

import base64
import http.client
import io
import json
import threading
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Optional, Protocol

MAX_RESPONSE_BYTES = 128 * 1024
"""응답 크기 상한(128 KiB)."""

MAX_IMAGE_SIZE = (1280, 720)
"""이미지는 이 크기 안으로 줄여 보낸다."""

JPEG_QUALITY = 80
"""JPEG 인코딩 품질(E1d: 90 -> 80)."""

LOOPBACK_HOSTS = ('127.0.0.1', 'localhost')


class SlmError(Exception):
    """SLM 호출·응답이 쓸 수 없을 때."""


class SlmClient(Protocol):
    def ask(self, system: str, text: str, schema: dict, image: Any = None, max_tokens: int = 256) -> dict:
        """닫힌 스키마로 묻고 JSON 객체(dict)를 받는다. 실패는 SlmError."""


def encode_image(image: Any, max_size: tuple[int, int] = MAX_IMAGE_SIZE,
                 quality: int = JPEG_QUALITY) -> str:
    """numpy(H,W,3 uint8 RGB) 또는 PIL Image를 max_size 이하 JPEG data URL로 바꾼다."""
    from PIL import Image
    try:
        if isinstance(image, Image.Image):
            im = image.copy()
        else:
            import numpy as np
            arr = np.asarray(image)
            if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8 or arr.shape[0] < 1 or arr.shape[1] < 1:
                raise SlmError('image must be uint8 array of shape (H, W, 3)')
            im = Image.fromarray(arr, 'RGB')
        im.thumbnail(max_size)
        buf = io.BytesIO()
        im.convert('RGB').save(buf, format='JPEG', quality=int(quality))
    except SlmError:
        raise
    except Exception as ex:
        raise SlmError(f'image encode failed: {type(ex).__name__}: {ex}') from ex
    return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode('ascii')


def build_body(model: str, system: str, text: str, schema: dict,
               image: Any = None, max_tokens: int = 256, *,
               max_image_size: Optional[tuple[int, int]] = None) -> dict:
    """OpenAI 호환 chat/completions 요청 본문. image가 None이면 텍스트만."""
    if image is None:
        user: Any = text
    else:
        url = encode_image(image) if max_image_size is None else encode_image(image, max_size=max_image_size)
        user = [{'type': 'text', 'text': text},
                {'type': 'image_url', 'image_url': {'url': url}}]
    return {
        'model': model,
        'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}],
        'temperature': 0,
        'max_tokens': max_tokens,
        'stream': False,
        'reasoning_effort': 'none',
        'response_format': {'type': 'json_schema',
                            'json_schema': {'name': 'answer', 'strict': True, 'schema': schema}},
    }


def parse_response(raw: bytes) -> dict:
    """응답 바이트에서 모델이 낸 JSON 객체를 꺼낸다. 형식이 다르거나 너무 크면 SlmError."""
    if len(raw) > MAX_RESPONSE_BYTES:
        raise SlmError('response too large')
    try:
        content = json.loads(raw)['choices'][0]['message']['content']
    except (ValueError, KeyError, IndexError, TypeError) as ex:
        raise SlmError(f'unexpected response format: {type(ex).__name__}') from ex
    if not isinstance(content, str):
        raise SlmError('response content is not text')
    try:
        data = json.loads(content)
    except ValueError as ex:
        raise SlmError('response content is not JSON') from ex
    if not isinstance(data, dict):
        raise SlmError('response JSON is not an object')
    return data


def _opener() -> urllib.request.OpenerDirector:
    """프록시를 쓰지 않고 리다이렉트를 따르지 않는다."""
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs):
            return None
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())


_DEFAULT_OPENER = _opener


def check_loopback(base_url: str) -> str:
    """loopback의 http 주소만 허용한다. 끝 슬래시를 뗀 주소를 돌려준다."""
    try:
        parts = urllib.parse.urlsplit(base_url)
        host = parts.hostname
        parts.port  # 잘못된 포트는 여기서 ValueError
    except ValueError as ex:
        raise SlmError(f'invalid base_url: {ex}') from ex
    if parts.scheme != 'http' or host not in LOOPBACK_HOSTS:
        raise SlmError('base_url must be http on loopback (127.0.0.1 or localhost)')
    if parts.query or parts.fragment:
        raise SlmError('base_url must not have query or fragment')
    return base_url.rstrip('/')


def resolve_loaded_model(base_url: str = 'http://127.0.0.1:1234', default: str = 'qwen3.5-4b',
                         timeout_s: float = 0.8) -> str:
    """Query loopback LM Studio for an already-loaded VLM/chat model.

    Prefers ``/api/v0/models`` (which exposes ``state == 'loaded'`` and ``type``) so an unloaded
    default on disk does not trigger accidental JIT co-loading alongside a larger loaded model.
    Falls back to ``/v1/models`` for generic OpenAI-compatible servers.
    """
    try:
        root = check_loopback(base_url)
    except SlmError:
        return default
    opener = _opener()
    # 1. LM Studio native /api/v0/models carries exact load state & modality.
    try:
        req = urllib.request.Request(root + '/api/v0/models')
        with opener.open(req, timeout=timeout_s) as resp:
            raw = resp.read(MAX_RESPONSE_BYTES)
        items = json.loads(raw).get('data') or []
        loaded_vlm: list[str] = []
        loaded_chat: list[str] = []
        for x in items:
            if not isinstance(x, dict) or x.get('state') != 'loaded':
                continue
            mid = x.get('id')
            if not isinstance(mid, str) or not mid:
                continue
            mtype = str(x.get('type') or '').lower()
            if mtype == 'embeddings' or 'embed' in mid.lower():
                continue
            if mtype == 'vlm':
                loaded_vlm.append(mid)
            else:
                loaded_chat.append(mid)
        loaded = loaded_vlm + loaded_chat
        if loaded:
            return default if default in loaded else loaded[0]
    except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError, TypeError):
        pass
    # 2. Fallback: generic OpenAI-compatible /v1/models (no load-state field).
    try:
        req = urllib.request.Request(root + '/v1/models')
        with opener.open(req, timeout=timeout_s) as resp:
            raw = resp.read(MAX_RESPONSE_BYTES)
        items = json.loads(raw).get('data') or []
        ids = [str(x['id']) for x in items if isinstance(x, dict) and isinstance(x.get('id'), str) and x['id']]
    except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError, TypeError):
        return default
    if default in ids:
        return default
    chat = [m for m in ids if 'embed' not in m.lower()]
    return chat[0] if chat else default


class LmStudioClient:
    """LM Studio의 OpenAI 호환 서버에 strict json_schema로 묻는다(loopback HTTP/1.1 keep-alive)."""

    def __init__(self, base_url: str = 'http://127.0.0.1:1234', model: str = 'qwen3.5-4b',
                 timeout_s: float = 5.0, max_image_size: Optional[tuple[int, int]] = None) -> None:
        self.base_url = check_loopback(base_url)
        parts = urllib.parse.urlsplit(self.base_url)
        self._host = parts.hostname or '127.0.0.1'
        self._port = parts.port or 80
        self._path = (parts.path.rstrip('/') if parts.path else '') + '/v1/chat/completions'
        self.model = model
        self.timeout_s = timeout_s
        self.max_image_size = max_image_size
        self._conn: Optional[http.client.HTTPConnection] = None
        self._conn_lock = threading.Lock()

    def close(self) -> None:
        with self._conn_lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = None

    def _post_keepalive(self, payload: bytes) -> bytes:
        headers = {
            'Content-Type': 'application/json',
            'Content-Length': str(len(payload)),
            'Connection': 'keep-alive',
        }
        with self._conn_lock:
            for attempt in range(2):
                reused = self._conn is not None
                conn = self._conn
                if conn is None:
                    conn = http.client.HTTPConnection(self._host, self._port, timeout=self.timeout_s)
                    self._conn = conn
                else:
                    conn.timeout = self.timeout_s
                    if conn.sock is not None:
                        conn.sock.settimeout(self.timeout_s)
                try:
                    conn.request('POST', self._path, body=payload, headers=headers)
                    resp = conn.getresponse()
                    raw = resp.read(MAX_RESPONSE_BYTES + 1)
                    if resp.status != 200 or resp.will_close or len(raw) > MAX_RESPONSE_BYTES or not resp.isclosed():
                        conn.close()
                        self._conn = None
                    if resp.status != 200:
                        raise SlmError(f'request failed: HTTP {resp.status}')
                    return raw
                except SlmError:
                    raise
                except (http.client.RemoteDisconnected, ConnectionResetError, ConnectionAbortedError, BrokenPipeError) as ex:
                    try:
                        conn.close()
                    except Exception:
                        pass
                    self._conn = None
                    if reused and attempt == 0:
                        continue
                    raise SlmError(f'request failed: {type(ex).__name__}: {ex}') from ex
                except (http.client.HTTPException, OSError, ValueError) as ex:
                    try:
                        conn.close()
                    except Exception:
                        pass
                    self._conn = None
                    raise SlmError(f'request failed: {type(ex).__name__}: {ex}') from ex
        raise SlmError('request failed: exhausted retries')

    def ask(self, system: str, text: str, schema: dict, image: Any = None, max_tokens: int = 256) -> dict:
        body = build_body(self.model, system, text, schema, image, max_tokens,
                          max_image_size=self.max_image_size)
        payload = json.dumps(body).encode('utf-8')
        if _opener is not _DEFAULT_OPENER:
            request = urllib.request.Request(
                self.base_url + '/v1/chat/completions', data=payload,
                headers={'Content-Type': 'application/json'})
            try:
                with _opener().open(request, timeout=self.timeout_s) as response:
                    raw = response.read(MAX_RESPONSE_BYTES + 1)
            except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError) as ex:
                raise SlmError(f'request failed: {type(ex).__name__}: {ex}') from ex
            return parse_response(raw)
        return parse_response(self._post_keepalive(payload))
