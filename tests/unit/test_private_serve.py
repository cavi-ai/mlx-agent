import http.client
import json
import os
import socket
import threading
import unittest
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from tempfile import TemporaryDirectory

from mlx_agent.private_serve import private_server_class, guarded_handler, PRIVATE_PROTOCOL


class PrivateServingTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory(prefix='mlx-private-test-', dir='/tmp')
        self.addCleanup(self.temp.cleanup)
        self.path = str(Path(self.temp.name) / 'worker.sock')
        self.listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.listener.bind(self.path)
        self.listener.listen()
        self.addCleanup(self.listener.close)
        self.calls = []
        calls = self.calls

        class InferenceHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                calls.append(body)
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps(body).encode())

        handler = guarded_handler(InferenceHandler, '/local/model', max_tokens=32)
        server_type = private_server_class(os.dup(self.listener.fileno()))
        self.server = server_type(('127.0.0.1', 0), handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.thread.join, 2)
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def request(self, method='POST', path='/v1/chat/completions', body=None, headers=None):
        values = {'Host': '127.0.0.1', 'Content-Type': 'application/json', 'Connection': 'close'}
        values.update(headers or {})
        payload = json.dumps(body if body is not None else {'messages': []}).encode() if method == 'POST' else b''
        if method == 'POST':
            values['Content-Length'] = str(len(payload))
        lines = [f'{method} {path} HTTP/1.1'] + [f'{name}: {value}' for name, value in values.items()]
        frame = ('\r\n'.join(lines) + '\r\n\r\n').encode() + payload
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
            connection.settimeout(3)
            connection.connect(self.path)
            # Header refusals can close immediately. Queue the complete small
            # request before reading so a later body write cannot race the close.
            connection.sendall(frame)
            with http.client.HTTPResponse(connection) as response:
                response.begin()
                return response.status, response.getheader('X-MLX-Agent-Transport'), response.read()

    def test_inherited_listener_and_fixed_model_are_enforced(self):
        self.assertEqual(self.server.socket.family, socket.AF_UNIX)
        status, protocol, body = self.request(body={'messages': [], 'model': 'default_model', 'max_tokens': 1000})
        self.assertEqual((status, protocol), (200, PRIVATE_PROTOCOL))
        self.assertEqual(json.loads(body)['model'], '/local/model')
        self.assertEqual(json.loads(body)['max_tokens'], 32)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.request('GET', '/_mlx/private')[0], 200)
        self.assertEqual(self.request('GET', '/v1/models')[0], 200)
        self.assertEqual(len(self.calls), 1)

    def test_browser_headers_and_invalid_models_never_reach_inference(self):
        for headers in ({'Host': 'attacker.invalid'}, {'Origin': 'https://attacker.invalid'},
                        {'Origin': 'null'}, {'Origin': ''}):
            self.assertEqual(self.request(headers=headers)[0], 403)
        for body in ({'model': 'another/model', 'messages': []},
                     {'adapter_path': '/another/adapter', 'messages': []},
                     {'draft_model': 'another/model', 'messages': []},
                     {'messages': [{'role': 'user', 'content': [{'type': 'image_url', 'image_url': 'https://outside.invalid'}]}]},
                     {'messages': [], 'stream': 'true'}, {'messages': [], 'max_tokens': True}):
            self.assertEqual(self.request(body=body)[0], 400)
        self.assertEqual(self.request(headers={'Content-Type': 'text/plain'})[0], 415)
        self.assertEqual(self.request(path='/v1/completions')[0], 404)
        self.assertEqual(self.request('OPTIONS')[0], 405)
        self.assertEqual(self.calls, [])

    def test_duplicate_headers_and_body_framing_are_rejected(self):
        for headers in ([('Host', 'attacker.invalid')], [('Content-Length', '2')], [('Transfer-Encoding', 'chunked')]):
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
                connection.settimeout(3)
                connection.connect(self.path)
                lines = ['POST /v1/chat/completions HTTP/1.1', 'Host: 127.0.0.1',
                         'Content-Type: application/json', 'Content-Length: 2']
                lines.extend(f'{name}: {value}' for name, value in headers)
                # A rejecting server may close immediately after the headers;
                # send the small complete frame before waiting for its reply.
                connection.sendall(('\r\n'.join(lines) + '\r\n\r\n{}').encode())
                response = http.client.HTTPResponse(connection)
                self.addCleanup(response.close)
                response.begin()
                self.assertIn(response.status, (400, 403))
                response.read()
        self.assertEqual(self.calls, [])

    def test_tcp_descriptor_is_refused(self):
        with socket.socket() as tcp:
            tcp.bind(('127.0.0.1', 0))
            tcp.listen()
            with self.assertRaises(ValueError):
                private_server_class(os.dup(tcp.fileno()))


class RuntimeHookTests(unittest.TestCase):
    def test_factory_receives_private_listener_when_run_drops_outer_classes(self):
        import sys
        import types
        from unittest.mock import patch
        from mlx_agent.private_serve import run_runtime

        seen = []
        runtime = types.ModuleType('mlx_lm.server')
        runtime.APIHandler = BaseHTTPRequestHandler
        def factory(host, port, generator, server_class=None, handler_class=None):
            self.assertIsNotNone(server_class, 'the actual factory did not receive the private server')
            self.assertIsNotNone(handler_class, 'the actual factory did not receive the guarded handler')
            server = server_class((host, port), handler_class)
            try:
                seen.append((server.socket.family, handler_class is not runtime.APIHandler,
                             issubclass(handler_class, runtime.APIHandler)))
            finally:
                server.server_close()
        def run(host, port, provider, server_class=None, handler_class=None):
            return runtime._run_http_server(host, port, provider)
        def main():
            runtime.run('127.0.0.1', 0, object())
        runtime.run, runtime._run_http_server, runtime.main = run, factory, main
        package = types.ModuleType('mlx_lm')
        package.server = runtime
        with TemporaryDirectory(prefix='mlx-private-hook-', dir='/tmp') as directory:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
                listener.bind(str(Path(directory) / 'sock'))
                listener.listen()
                with patch.dict(sys.modules, {'mlx_lm': package, 'mlx_lm.server': runtime}):
                    run_runtime(directory, os.dup(listener.fileno()), [])
        self.assertEqual(seen, [(socket.AF_UNIX, True, True)])
        self.assertIs(runtime.run, run)
        self.assertIs(runtime._run_http_server, factory)

    def test_incompatible_factory_is_rejected_before_runtime_main(self):
        import sys
        import types
        from unittest.mock import patch
        from mlx_agent.private_serve import run_runtime

        runtime = types.ModuleType('mlx_lm.server')
        runtime.APIHandler = BaseHTTPRequestHandler
        def run(host, port, provider, server_class=None, handler_class=None):
            raise AssertionError('run must not be reached')
        def factory(host, port, provider):
            raise AssertionError('factory must not be reached')
        def main():
            raise AssertionError('main must not be reached')
        runtime.run, runtime._run_http_server, runtime.main = run, factory, main
        package = types.ModuleType('mlx_lm')
        package.server = runtime
        with TemporaryDirectory(prefix='mlx-private-hook-', dir='/tmp') as directory:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
                listener.bind(str(Path(directory) / 'sock'))
                listener.listen()
                with patch.dict(sys.modules, {'mlx_lm': package, 'mlx_lm.server': runtime}):
                    with self.assertRaises(ValueError):
                        run_runtime(directory, os.dup(listener.fileno()), [])
        self.assertIs(runtime.run, run)
        self.assertIs(runtime._run_http_server, factory)

    def test_factory_overrides_positional_classes_and_restores_after_error(self):
        import sys
        import types
        from unittest.mock import patch
        from mlx_agent.private_serve import run_runtime

        runtime = types.ModuleType('mlx_lm.server')
        runtime.APIHandler = BaseHTTPRequestHandler
        seen = []
        def factory(host, port, provider, server_class=None, handler_class=None):
            instance = server_class((host, port), handler_class)
            try:
                seen.append((instance.socket.family, issubclass(handler_class, runtime.APIHandler)))
            finally:
                instance.server_close()
        def run(host, port, provider):
            runtime._run_http_server(host, port, provider, object, object)
        def main():
            runtime.run('127.0.0.1', 0, object())
            raise RuntimeError('stop')
        runtime.run, runtime._run_http_server, runtime.main = run, factory, main
        package = types.ModuleType('mlx_lm')
        package.server = runtime
        with TemporaryDirectory(prefix='mlx-private-hook-', dir='/tmp') as directory:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
                listener.bind(str(Path(directory) / 'sock'))
                listener.listen()
                with patch.dict(sys.modules, {'mlx_lm': package, 'mlx_lm.server': runtime}):
                    with self.assertRaisesRegex(RuntimeError, 'stop'):
                        run_runtime(directory, os.dup(listener.fileno()), [])
        self.assertEqual(seen, [(socket.AF_UNIX, True)])
        self.assertIs(runtime.run, run)
        self.assertIs(runtime._run_http_server, factory)

    def test_older_runtime_without_factory_retains_run_hook(self):
        import sys
        import types
        from unittest.mock import patch
        from mlx_agent.private_serve import run_runtime

        runtime = types.ModuleType('mlx_lm.server')
        runtime.APIHandler = BaseHTTPRequestHandler
        seen = []
        def run(host, port, provider, server_class=None, handler_class=None):
            instance = server_class((host, port), handler_class)
            try:
                seen.append((instance.socket.family, issubclass(handler_class, runtime.APIHandler)))
            finally:
                instance.server_close()
        def main():
            runtime.run('127.0.0.1', 0, object())
        runtime.run, runtime.main = run, main
        package = types.ModuleType('mlx_lm')
        package.server = runtime
        with TemporaryDirectory(prefix='mlx-private-hook-', dir='/tmp') as directory:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
                listener.bind(str(Path(directory) / 'sock'))
                listener.listen()
                with patch.dict(sys.modules, {'mlx_lm': package, 'mlx_lm.server': runtime}):
                    run_runtime(directory, os.dup(listener.fileno()), [])
        self.assertEqual(seen, [(socket.AF_UNIX, True)])
        self.assertIs(runtime.run, run)

    def test_private_server_class_closes_adopted_listener_on_init_failure(self):
        from unittest.mock import patch
        from mlx_agent.private_serve import private_server_class

        with TemporaryDirectory(prefix='mlx-private-close-', dir='/tmp') as directory:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
                listener.bind(str(Path(directory) / 'sock'))
                listener.listen()
                server_cls = private_server_class(os.dup(listener.fileno()))
                self.assertIsNotNone(server_cls._adopted_listener)
                with patch('mlx_agent.private_serve.BaseServer.__init__', side_effect=RuntimeError('boom')):
                    with self.assertRaises(RuntimeError):
                        server_cls(('127.0.0.1', 0), BaseHTTPRequestHandler)
                self.assertIsNone(server_cls._adopted_listener)

    def test_install_private_fast_paths_caches_bpe_tokenmap_and_collapses_thinking_off_tail(self):
        import sys
        import types
        from unittest.mock import patch
        from mlx_agent.private_serve import _install_private_fast_paths

        class CountingVocab(dict):
            def __init__(self, mapping):
                super().__init__(mapping)
                self.items_calls = 0

            def items(self):
                self.items_calls += 1
                return super().items()

        class FakeBPEStreamingDetokenizer:
            def __init__(self, tokenizer):
                self.clean_spaces = tokenizer.clean_up_tokenization_spaces
                self.tokenmap = [None] * len(tokenizer.vocab)
                for value, tokenid in tokenizer.vocab.items():
                    self.tokenmap[tokenid] = value
                self.reset()
                self.make_byte_decoder()

            def reset(self):
                self.offset = 0
                self.text = ''
                self.tokens = []

            def make_byte_decoder(self):
                self.byte_decoder_ready = True

        class FakeTokenizer:
            def __init__(self, mapping):
                self.clean_up_tokenization_spaces = True
                self.vocab = CountingVocab(mapping)

        class FakeResponseGenerator:
            def __init__(self, cli_args):
                self.model_provider = types.SimpleNamespace(cli_args=cli_args)

            def _tokenize(self, tokenizer, request, args):
                if request.messages[0]['role'] == 'system':
                    return ([1, 2, 3, 4], [[1, 2], [3], [4]], ['system', 'user', 'assistant'], 'normal')
                return ([3, 4], [[3], [4]], ['user', 'assistant'], 'normal')

        orig_init = FakeBPEStreamingDetokenizer.__init__
        orig_tok = FakeResponseGenerator._tokenize
        tok_mod = types.ModuleType('mlx_lm.tokenizer_utils')
        tok_mod.BPEStreamingDetokenizer = FakeBPEStreamingDetokenizer
        srv_mod = types.ModuleType('mlx_lm.server')
        srv_mod.ResponseGenerator = FakeResponseGenerator
        pkg_mod = types.ModuleType('mlx_lm')
        pkg_mod.tokenizer_utils = tok_mod
        pkg_mod.server = srv_mod

        with patch.dict(sys.modules, {'mlx_lm': pkg_mod, 'mlx_lm.tokenizer_utils': tok_mod, 'mlx_lm.server': srv_mod}):
            restore_standard = _install_private_fast_paths(srv_mod)
            try:
                self.assertIs(FakeResponseGenerator._tokenize, orig_tok)
                self.assertIsNot(FakeBPEStreamingDetokenizer.__init__, orig_init)
            finally:
                restore_standard()

            restore = _install_private_fast_paths(srv_mod, system_prefix_only=True)
            try:
                tok_obj = FakeTokenizer({'a': 0, 'b': 1})
                d1 = FakeBPEStreamingDetokenizer(tok_obj)
                d2 = FakeBPEStreamingDetokenizer(tok_obj)
                self.assertEqual(tok_obj.vocab.items_calls, 1)
                d1.tokens.append(0)
                d1.text = 'a'
                d1.offset = 1
                self.assertEqual((d2.tokens, d2.text, d2.offset), ([], '', 0))
                self.assertEqual((d1.tokenmap, d2.tokenmap, d2.clean_spaces, d2.byte_decoder_ready), (['a', 'b'], ['a', 'b'], True, True))

                rg_default = FakeResponseGenerator(types.SimpleNamespace(chat_template_args={}))
                req_user = types.SimpleNamespace(request_type='chat', messages=[{'role': 'user', 'content': 'hi'}])
                req_sys = types.SimpleNamespace(
                    request_type='chat',
                    messages=[{'role': 'system', 'content': 'sys'}, {'role': 'user', 'content': 'hi'}],
                )
                # enable_thinking=False via request args collapses user+assistant tail while keeping system separate
                p_off = rg_default._tokenize(tok_obj, req_user, types.SimpleNamespace(chat_template_kwargs={'enable_thinking': False}))
                self.assertEqual((p_off[1], p_off[2]), ([[3, 4]], ['user']))
                p_sys = rg_default._tokenize(tok_obj, req_sys, types.SimpleNamespace(chat_template_kwargs={'enable_thinking': False}))
                self.assertEqual((p_sys[1], p_sys[2]), ([[1, 2], [3, 4]], ['system', 'user']))
                # cli_args default enable_thinking=False also collapses when request omits override
                rg_cli = FakeResponseGenerator(types.SimpleNamespace(chat_template_args={'enable_thinking': False}))
                p_cli = rg_cli._tokenize(tok_obj, req_user, types.SimpleNamespace(chat_template_kwargs=None))
                self.assertEqual((p_cli[1], p_cli[2]), ([[3, 4]], ['user']))
                # enable_thinking=True or omitted leaves assistant tail intact
                p_on = rg_cli._tokenize(tok_obj, req_user, types.SimpleNamespace(chat_template_kwargs={'enable_thinking': True}))
                self.assertEqual((p_on[1], p_on[2]), ([[3], [4]], ['user', 'assistant']))
                p_omit = rg_default._tokenize(tok_obj, req_user, types.SimpleNamespace(chat_template_kwargs=None))
                self.assertEqual((p_omit[1], p_omit[2]), ([[3], [4]], ['user', 'assistant']))
            finally:
                restore()

        self.assertIs(FakeBPEStreamingDetokenizer.__init__, orig_init)
        self.assertIs(FakeResponseGenerator._tokenize, orig_tok)
        _ = FakeBPEStreamingDetokenizer(tok_obj)
        self.assertEqual(tok_obj.vocab.items_calls, 2)
