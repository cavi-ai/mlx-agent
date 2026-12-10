"""Loopback HTTP interface for typed model jobs and model residency controls."""
import argparse
import base64
import json
import hashlib
import os
from pathlib import Path
import signal
import struct
import sys
import threading
import time

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mlx_agent.admission_queue import caller_key
from mlx_agent.http_relay import BodyFramingError, read_bounded_body
from mlx_agent.jit_serve import GatewayError, GatewayHandler, GatewayServer, MAX_BODY, model_aliases
from mlx_agent.task_contracts import TaskError
from mlx_agent.task_runtime import task_result
from mlx_agent.task_serving import TaskModelWorker
from mlx_agent import task_kinds

EMBEDDING_BATCH = 128
EMBEDDING_FIELDS = frozenset(('model', 'input', 'encoding_format', 'dimensions', 'user'))
SYSTEMONE_FIELDS = frozenset(('model', 'state', 'questions'))


class TaskHandler(GatewayHandler):
    def _settled(self, identifier, failure, message):
        """The result of a submitted job once it has settled."""
        controller = self.server.controller
        controller.wait_task(identifier)
        record = controller.record(identifier)
        if record['state'] != 'succeeded':
            error = record.get('error') or {}
            raise GatewayError(503, error.get('code', failure), error.get('message', message))
        outcome = task_result(identifier, controller.store.root)
        result = outcome['result']
        if result is None:
            result = json.loads(Path(outcome['artifact']['path']).read_bytes())
        return result

    def _systemone(self, body):
        """TypeSafe System One decisions: typed questions about one state, answered synchronously."""
        config = self.server.config
        if 'classification' not in config['task_kinds']:
            raise GatewayError(404, 'not_found', 'This endpoint does not serve decisions.')
        if set(body) - SYSTEMONE_FIELDS:
            raise GatewayError(400, 'invalid_request', 'Decisions take a model, a state and questions.')
        if not isinstance(body.get('model'), str) or body['model'] not in model_aliases(config):
            raise GatewayError(404, 'model_not_found', 'This endpoint serves a different model.')
        started = time.monotonic()
        identifier = self.server.controller.submit({'kind': 'classification', 'parameters': {
            'state': body.get('state'), 'questions': body.get('questions')}}, caller=caller_key(self.headers))['id']
        result = self._settled(identifier, 'decision_failed', 'The decision job did not finish.')
        return {'model': body['model'], 'answers': result['answers'], 'usage': result.get('usage'),
                'latency_ms': round((time.monotonic() - started) * 1000, 1)}

    def _embeddings(self, body):
        config, controller = self.server.config, self.server.controller
        if 'embedding' not in config['task_kinds']:
            raise GatewayError(404, 'not_found', 'This endpoint does not serve text embeddings.')
        texts = [body.get('input')] if isinstance(body.get('input'), str) else body.get('input')
        dimensions = body.get('dimensions')
        if (set(body) - EMBEDDING_FIELDS or not isinstance(texts, list) or not texts
                or any(not isinstance(text, str) for text in texts)
                or body.get('encoding_format', 'float') not in ('float', 'base64')
                or dimensions is not None and (type(dimensions) is not int or dimensions < 1)):
            raise GatewayError(400, 'invalid_request', 'Embeddings take text input with float or base64 encoding.')
        if not isinstance(body.get('model'), str) or body['model'] not in model_aliases(config):
            raise GatewayError(404, 'model_not_found', 'This endpoint serves a different model.')
        vectors = []
        caller = caller_key(self.headers)
        for start in range(0, len(texts), EMBEDDING_BATCH):
            identifier = controller.submit({'kind': 'embedding', 'parameters': {
                'input': texts[start:start + EMBEDDING_BATCH], 'max_length': 8192}}, caller=caller)['id']
            result = self._settled(identifier, 'embedding_failed', 'The embedding job did not finish.')
            vectors.extend(result['embeddings'])
        if dimensions is not None and dimensions != len(vectors[0]):
            raise GatewayError(400, 'unsupported_dimensions',
                               'This model returns {0}-dimensional embeddings.'.format(len(vectors[0])))
        encode = body.get('encoding_format') == 'base64'
        return {'object': 'list', 'model': body['model'], 'data': [{'object': 'embedding', 'index': index,
            'embedding': base64.b64encode(struct.pack('<%df' % len(vector), *vector)).decode() if encode else vector}
            for index, vector in enumerate(vectors)]}

    def _artifact(self, identifier, name):
        record = self.server.controller.record(identifier)
        outcome = task_result(identifier, self.server.controller.store.root)
        if name == 'result':
            reference, filename, content_type = outcome['artifact'], 'result.json', 'application/json'
        elif name == 'output' and task_kinds.get(record['kind']).output:
            result = outcome['result']
            if result is None:
                result = json.loads(Path(outcome['artifact']['path']).read_bytes())
            reference = result['output_artifact']
            filename = task_kinds.get(record['kind']).output
            content_type = {'.wav': 'audio/wav', '.png': 'image/png', '.mp4': 'video/mp4', '.glb': 'model/gltf-binary'}[Path(filename).suffix]
        else:
            raise GatewayError(404, 'not_found', 'No artifact with that name.')
        path = self.server.controller.store.artifact_path(identifier, filename)
        descriptor = os.open(path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0))
        with os.fdopen(descriptor, 'rb') as stream:
            digest = hashlib.sha256()
            size = 0
            for chunk in iter(lambda: stream.read(65536), b''):
                digest.update(chunk)
                size += len(chunk)
            if size != reference['bytes'] or digest.hexdigest() != reference['sha256']:
                raise TaskError('artifact_changed', 'The saved task artifact changed.')
            stream.seek(0)
            self.send_response(200)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(size))
            self.send_header('Connection', 'close')
            self.end_headers()
            self.close_connection = True
            for chunk in iter(lambda: stream.read(65536), b''):
                self.wfile.write(chunk)

    def do_GET(self):
        try:
            self._guard(control=self.path == '/_mlx/status')
            controller = self.server.controller
            if self.path == '/_mlx/status':
                self._json(200, controller.status())
            elif self.path == '/v1/models':
                self._json(200, {'object': 'list', 'data': [{'id': self.server.config['model'], 'object': 'model',
                    'task_kinds': self.server.config['task_kinds'], 'api': '/v1/tasks'}]})
            elif self.path.startswith('/v1/tasks/'):
                parts = self.path.split('/')
                identifier = parts[3]
                controller.record(identifier)
                if len(parts) == 4:
                    record, headers = controller.record_with_queue(identifier)
                    self._json(200, record, headers=headers)
                elif len(parts) == 6 and parts[4] == 'artifacts':
                    self._artifact(identifier, parts[5])
                elif len(parts) == 5 and parts[4] == 'result':
                    self._json(200, task_result(identifier, controller.store.root))
                else:
                    raise GatewayError(404, 'not_found', 'Unknown task endpoint.')
            else:
                raise GatewayError(404, 'not_found', 'Unknown endpoint.')
        except (GatewayError, TaskError) as error:
            self._error(error if isinstance(error, GatewayError) else GatewayError(404, error.code, str(error)))

    def do_POST(self):
        try:
            self._guard(control=self.path in ('/_mlx/unload', '/_mlx/policy', '/_mlx/cache'))
            try:
                raw = read_bounded_body(self.headers, self.rfile, 1024 * 1024)
            except BodyFramingError as error:
                raise GatewayError(error.status, error.code, str(error)) from None
            try:
                body = json.loads(raw) if raw else {}
                if not isinstance(body, dict):
                    raise ValueError()
            except (ValueError, UnicodeError):
                raise GatewayError(400, 'invalid_body', 'Expected a JSON object of at most 1 MiB.') from None
            if self._dispatch_control(body):
                return
            controller = self.server.controller
            if self.path == '/v1/tasks':
                record = controller.submit(body, caller=caller_key(self.headers))
                enriched = dict(record, queue=controller.queue_metadata(record['id']))
                self._json(202, enriched, headers=controller.queue_headers(record['id']))
            elif self.path == '/v1/embeddings':
                self._json(200, self._embeddings(body))
            elif self.path == '/v1/systemone':
                self._json(200, self._systemone(body))
            elif self.path.startswith('/v1/tasks/') and self.path.endswith('/cancel'):
                parts = self.path.split('/')
                if len(parts) != 5 or body:
                    raise GatewayError(400, 'invalid_request', 'Cancel requires an empty object and a task ID.')
                self._json(200, controller.cancel_task(parts[3]))
            else:
                raise GatewayError(404, 'not_found', 'Unknown inference endpoint.')
        except (GatewayError, TaskError) as error:
            self._error(error if isinstance(error, GatewayError) else GatewayError(400, error.code, str(error)))
        except OSError:
            self._error(GatewayError(503, 'task_unavailable', 'The local model job could not be started.'))


class TaskServer(GatewayServer):
    def __init__(self, address, config):
        super().__init__(address, config)
        self.RequestHandlerClass = TaskHandler
        self.controller = TaskModelWorker(config)
        self.job_lock = threading.Lock()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    path = Path(args.config)
    if path.is_symlink():
        raise ValueError('Refusing a symbolic-link endpoint configuration.')
    config = json.loads(path.read_text())
    if args.model != config['model'] or args.port != config['port']:
        raise ValueError('Endpoint configuration identity changed.')
    from mlx_agent.model_serving import adopt_gateway
    claim = adopt_gateway(config)
    server = None
    try:
        server = TaskServer(('127.0.0.1', args.port), config)
        server.controller.resident.model_serving_claim = claim
        server.controller._persist()
    except BaseException as failure:
        if server is not None:
            server.server_close()
        try:
            claim.cancel_unstarted_gateway()
        except Exception as cleanup_error:
            failure.add_note('Model ownership cleanup failed: ' + str(cleanup_error))
        raise
    if not config.get('model_serving_claim'):
        from mlx_agent.model_serving import mark_foreground_ready
        mark_foreground_ready(claim)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: threading.Thread(target=server.shutdown, daemon=True).start())
    try:
        server.serve_forever()
    finally:
        server.controller.close()
        server.server_close()
        claim.release()


if __name__ == '__main__':
    main()
