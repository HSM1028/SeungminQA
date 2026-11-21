"""LmStudioClient 시험. 네트워크 없이 build_body, parse_response, 가짜 opener로 확인한다."""
import base64
import io
import json
import unittest
import urllib.error
from unittest import mock

import numpy as np
from PIL import Image

from agent.slm import client as C
from agent.slm.client import LmStudioClient, SlmError, build_body, parse_response

SCHEMA = {'type': 'object', 'additionalProperties': False, 'required': ['state'],
          'properties': {'state': {'type': 'string', 'enum': ['a', 'b']}}}


def decode_data_url(url: str) -> Image.Image:
    prefix = 'data:image/jpeg;base64,'
    assert url.startswith(prefix)
    return Image.open(io.BytesIO(base64.b64decode(url[len(prefix):])))


def raw_reply(content) -> bytes:
    return json.dumps({'choices': [{'message': {'content': content}}]}).encode()


class LoopbackTest(unittest.TestCase):
    def test_loopback_accepted(self):
        for url in ('http://127.0.0.1:1234', 'http://localhost:1234', 'http://localhost', 'http://127.0.0.1:1234/'):
            with self.subTest(url=url):
                LmStudioClient(base_url=url)

    def test_default_is_loopback(self):
        self.assertEqual(LmStudioClient().base_url, 'http://127.0.0.1:1234')

    def test_trailing_slash_removed(self):
        self.assertEqual(LmStudioClient(base_url='http://localhost:1234/').base_url, 'http://localhost:1234')

    def test_non_loopback_rejected(self):
        for url in ('http://192.168.0.5:1234', 'http://example.com', 'https://127.0.0.1:1234',
                    'http://127.0.0.1.evil.com', 'http://127.0.0.1@evil.com', 'http://[::1]:1234',
                    'http://0.0.0.0:1234', 'file:///etc/passwd', 'http://127.0.0.1:99999', '', '127.0.0.1:1234',
                    'http://127.0.0.1:1234/?x=1'):
            with self.subTest(url=url):
                with self.assertRaises(SlmError):
                    LmStudioClient(base_url=url)


class BuildBodyTest(unittest.TestCase):
    def test_text_only(self):
        body = build_body('m', 'sys', 'hello', SCHEMA, None, 99)
        self.assertEqual(body['model'], 'm')
        self.assertEqual(body['temperature'], 0)
        self.assertIs(body['stream'], False)
        self.assertEqual(body['max_tokens'], 99)
        self.assertEqual(body['messages'], [{'role': 'system', 'content': 'sys'},
                                            {'role': 'user', 'content': 'hello'}])
        rf = body['response_format']
        self.assertEqual(rf['type'], 'json_schema')
        self.assertIs(rf['json_schema']['strict'], True)
        self.assertEqual(rf['json_schema']['schema'], SCHEMA)
        json.dumps(body)

    def test_with_numpy_image(self):
        img = np.zeros((1000, 2000, 3), dtype=np.uint8)
        body = build_body('m', 'sys', 'look', SCHEMA, img)
        content = body['messages'][1]['content']
        self.assertEqual(content[0], {'type': 'text', 'text': 'look'})
        self.assertEqual(content[1]['type'], 'image_url')
        im = decode_data_url(content[1]['image_url']['url'])
        self.assertEqual(im.format, 'JPEG')
        self.assertLessEqual(im.width, 1280)
        self.assertLessEqual(im.height, 720)
        self.assertEqual(im.size, (1280, 640))

    def test_small_image_not_enlarged(self):
        im = decode_data_url(C.encode_image(np.zeros((90, 160, 3), dtype=np.uint8)))
        self.assertEqual(im.size, (160, 90))

    def test_with_pil_image_does_not_mutate(self):
        src = Image.new('RGB', (2560, 1440), (10, 20, 30))
        im = decode_data_url(C.encode_image(src))
        self.assertEqual(im.size, (1280, 720))
        self.assertEqual(src.size, (2560, 1440))

    def test_bad_image_rejected(self):
        for bad in (np.zeros((10, 10), dtype=np.uint8), np.zeros((10, 10, 4), dtype=np.uint8),
                    np.zeros((10, 10, 3), dtype=np.float32), 'not an image'):
            with self.subTest(bad=type(bad).__name__):
                with self.assertRaises(SlmError):
                    build_body('m', 's', 't', SCHEMA, bad)


class ParseResponseTest(unittest.TestCase):
    def test_ok(self):
        self.assertEqual(parse_response(raw_reply('{"state": "a"}')), {'state': 'a'})

    def test_not_json(self):
        with self.assertRaises(SlmError):
            parse_response(b'<html>nope</html>')

    def test_wrong_shape(self):
        for raw in (b'{}', b'{"choices": []}', b'{"choices": [{}]}', b'{"choices": [{"message": {}}]}',
                    b'[]', b'null', b'{"choices": [1]}'):
            with self.subTest(raw=raw):
                with self.assertRaises(SlmError):
                    parse_response(raw)

    def test_content_not_json(self):
        with self.assertRaises(SlmError):
            parse_response(raw_reply('state is a'))

    def test_content_not_object(self):
        for content in ('["a"]', '"a"', '3', 'null'):
            with self.subTest(content=content):
                with self.assertRaises(SlmError):
                    parse_response(raw_reply(content))

    def test_content_not_text(self):
        with self.assertRaises(SlmError):
            parse_response(raw_reply({'state': 'a'}))

    def test_size_limit(self):
        self.assertEqual(C.MAX_RESPONSE_BYTES, 128 * 1024)
        pad = ' ' * (C.MAX_RESPONSE_BYTES + 1)
        with self.assertRaises(SlmError):
            parse_response(raw_reply('{"state": "a"}') + pad.encode())
        # 상한 이하이면 통과한다.
        raw = raw_reply('{"state": "a"}')
        self.assertEqual(parse_response(raw + b' ' * (C.MAX_RESPONSE_BYTES - len(raw))), {'state': 'a'})


class FakeResponse:
    def __init__(self, data: bytes):
        self.data = data
        self.read_sizes = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, n=-1):
        self.read_sizes.append(n)
        return self.data if n < 0 else self.data[:n]


class FakeOpener:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.requests = []

    def open(self, request, timeout=None):
        self.requests.append((request, timeout))
        if self.error:
            raise self.error
        return self.response


class AskTest(unittest.TestCase):
    def ask_with(self, opener, **kw):
        with mock.patch.object(C, '_opener', return_value=opener):
            return LmStudioClient(**kw).ask('sys', 'text', SCHEMA)

    def test_request_shape_and_result(self):
        resp = FakeResponse(raw_reply('{"state": "b"}'))
        opener = FakeOpener(resp)
        out = self.ask_with(opener, timeout_s=3.0)
        self.assertEqual(out, {'state': 'b'})
        request, timeout = opener.requests[0]
        self.assertEqual(request.full_url, 'http://127.0.0.1:1234/v1/chat/completions')
        self.assertEqual(timeout, 3.0)
        body = json.loads(request.data)
        self.assertEqual(body['model'], 'qwen3.5-4b')
        self.assertIs(body['response_format']['json_schema']['strict'], True)
        self.assertEqual(resp.read_sizes, [C.MAX_RESPONSE_BYTES + 1])

    def test_oversized_response_rejected(self):
        opener = FakeOpener(FakeResponse(b'x' * (C.MAX_RESPONSE_BYTES * 2)))
        with self.assertRaises(SlmError):
            self.ask_with(opener)

    def test_network_errors_become_slm_error(self):
        for err in (urllib.error.URLError('refused'), TimeoutError('slow'), ConnectionResetError('reset'),
                    urllib.error.HTTPError('http://x', 302, 'redirect', {}, None)):
            with self.subTest(err=type(err).__name__):
                with self.assertRaises(SlmError):
                    self.ask_with(FakeOpener(error=err))

    def test_real_opener_has_no_proxy_and_no_redirect(self):
        opener = C._opener()
        names = {type(h).__name__ for h in opener.handlers}
        # ProxyHandler({})는 처리할 것이 없어 opener에 등록되지 않는다. 프록시가 하나도 없어야 한다.
        for handler in opener.handlers:
            self.assertFalse(getattr(handler, 'proxies', None))
        self.assertIn('NoRedirect', names)
        redirect = next(h for h in opener.handlers if type(h).__name__ == 'NoRedirect')
        self.assertIsNone(redirect.redirect_request(None, None, 302, 'Found', {}, 'http://evil.com'))


if __name__ == '__main__':
    unittest.main()
