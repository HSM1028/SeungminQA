"""로컬 SLM(LM Studio) 클라이언트. 로컬 모델만 쓴다는 것이 선이다.

요청 본문 만들기(build_body)와 응답 해석(parse_response)은 네트워크 없는 순수 함수다.
"""
from __future__ import annotations

import base64
import http.client
import io
import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Protocol

MAX_RESPONSE_BYTES = 128 * 1024
"""응답 크기 상한(128 KiB)."""

MAX_IMAGE_SIZE = (1280, 720)
"""이미지는 이 크기 안으로 줄여 보낸다."""

LOOPBACK_HOSTS = ('127.0.0.1', 'localhost')


class SlmError(Exception):
    """SLM 호출·응답이 쓸 수 없을 때."""


class SlmClient(Protocol):
    def ask(self, system: str, text: str, schema: dict, image: Any = None, max_tokens: int = 256) -> dict:
        """닫힌 스키마로 묻고 JSON 객체(dict)를 받는다. 실패는 SlmError."""


def encode_image(image: Any) -> str:
    """numpy(H,W,3 uint8 RGB) 또는 PIL Image를 1280x720 이하 JPEG data URL로 바꾼다."""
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
        im.thumbnail(MAX_IMAGE_SIZE)
        buf = io.BytesIO()
        im.convert('RGB').save(buf, format='JPEG', quality=90)
    except SlmError:
        raise
    except Exception as ex:
        raise SlmError(f'image encode failed: {type(ex).__name__}: {ex}') from ex
    return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode('ascii')


def build_body(model: str, system: str, text: str, schema: dict,
               image: Any = None, max_tokens: int = 256) -> dict:
    """OpenAI 호환 chat/completions 요청 본문. image가 None이면 텍스트만."""
    if image is None:
        user: Any = text
    else:
        user = [{'type': 'text', 'text': text},
                {'type': 'image_url', 'image_url': {'url': encode_image(image)}}]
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


class LmStudioClient:
    """LM Studio의 OpenAI 호환 서버에 strict json_schema로 묻는다."""

    def __init__(self, base_url: str = 'http://127.0.0.1:1234', model: str = 'qwen3.5-4b',
                 timeout_s: float = 5.0) -> None:
        self.base_url = check_loopback(base_url)
        self.model = model
        self.timeout_s = timeout_s

    def ask(self, system: str, text: str, schema: dict, image: Any = None, max_tokens: int = 256) -> dict:
        body = build_body(self.model, system, text, schema, image, max_tokens)
        request = urllib.request.Request(
            self.base_url + '/v1/chat/completions', data=json.dumps(body).encode('utf-8'),
            headers={'Content-Type': 'application/json'})
        try:
            with _opener().open(request, timeout=self.timeout_s) as response:
                raw = response.read(MAX_RESPONSE_BYTES + 1)
        except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError) as ex:
            raise SlmError(f'request failed: {type(ex).__name__}: {ex}') from ex
        return parse_response(raw)
