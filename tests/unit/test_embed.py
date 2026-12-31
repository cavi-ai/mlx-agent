import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from mlx_agent import embed
from mlx_agent.task_contracts import validate_request, TaskError


class EmbedTests(unittest.TestCase):
    def test_typed_request_requires_bounded_nonempty_text_batch(self):
        request = {'schema': 'task-request/2', 'kind': 'embedding', 'model_path': '/models/local',
                   'parameters': {'input': ['hello', 'world']}}
        self.assertEqual(validate_request(request), request)
        for value in ([], [''], 'hello', [True], ['a'] * 129):
            with self.subTest(value=repr(value)[:60]), self.assertRaises(TaskError):
                validate_request(dict(request, parameters={'input': value}))

    def test_embedding_result_rejects_nonfinite_and_wrong_batch(self):
        for vectors in ([[float('nan')]], [[1], [2]], [[]], [[1, 2], [3]]):
            with self.subTest(vectors=vectors), self.assertRaises(ValueError):
                embed.validate_vectors(vectors, 1)
        self.assertEqual(embed.validate_vectors([[1, 2.0]], 1), [[1.0, 2.0]])

    def test_hyphenated_embedding_architecture_matches_the_backend(self):
        from mlx_agent.backends import load_manifests, with_ports
        from mlx_agent.task_serving import resolve_model
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory).resolve()
            (model / 'config.json').write_text('{"model_type":"xlm-roberta"}')
            request = model / 'request.json'
            request.write_text('{"input":["hello"]}')
            manifest = load_manifests()['mlx-embeddings']
            manifests = {'mlx-embeddings': manifest}
            registries = {'mlx-embeddings': {'installed': True, 'registry': with_ports(manifest['registry'], manifest)}}
            with patch('mlx_agent.embed.is_installed', return_value=True):
                plan = embed.plan_embed(str(model), str(request), manifests=manifests, registries=registries)
            self.assertEqual(plan['backend'], 'mlx-embeddings')
            self.assertEqual(plan['count'], 1)
            self.assertEqual(resolve_model(model, manifests, registries, capture=False)[0], ['embedding'])

    def test_convert_embed_cli_envelope_and_validation(self):
        import io
        from contextlib import redirect_stdout
        from mlx_agent.cli import main

        with tempfile.TemporaryDirectory() as directory:
            req = Path(directory) / 'req.json'
            req.write_text('{"input":["hello"]}')
            arguments = ['convert', 'embed', '--path', directory, '--request', str(req)]
            buf = io.StringIO()
            human = io.StringIO()
            with (patch('mlx_agent.embed.plan_embed', return_value={'backend': 'mlx-embeddings', 'count': 1}) as planner,
                  patch('mlx_agent.compute.admitted_run', return_value={
                      'schema': 'embed/1', 'embeddings': [[1.0, 2.0]], 'dimensions': 2,
                  }) as runner):
                with redirect_stdout(buf):
                    self.assertEqual(main([*arguments, '--json']), 0)
                planner.assert_called_once_with(directory, str(req))
                runner.assert_called_once()
                with redirect_stdout(human):
                    self.assertEqual(main(arguments), 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload['operation'], 'convert-embed')
            self.assertEqual(payload['data']['dimensions'], 2)
            self.assertEqual(payload['data']['embeddings'], [[1.0, 2.0]])
            self.assertEqual(json.loads(human.getvalue()), [[1.0, 2.0]])

            for extra in (['--timeout', '0'], []):
                err_buf = io.StringIO()
                missing = str(Path(directory) / 'missing.json')
                with redirect_stdout(err_buf):
                    bad_code = main(['convert', 'embed', '--path', directory, '--request', missing, *extra, '--json'])
                self.assertEqual(bad_code, 2)
                self.assertEqual(json.loads(err_buf.getvalue())['status'], 'error')

    def test_convert_embed_reports_bad_request_files(self):
        import io
        from contextlib import redirect_stdout
        from mlx_agent.cli import main

        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory)
            (model / 'config.json').write_text('{"model_type":"xlm-roberta"}')
            request = model / 'request.json'
            arguments = ['convert', 'embed', '--path', directory, '--request', str(request), '--json']
            for content, expected in ((None, 'request_not_found'), ('[', 'invalid_request'),
                                      ('null', 'invalid_request'), ('{"input":[]}', 'invalid_request')):
                with self.subTest(content=content):
                    if content is not None:
                        request.write_text(content)
                    stdout = io.StringIO()
                    with redirect_stdout(stdout):
                        self.assertEqual(main(arguments), 2)
                    self.assertEqual(json.loads(stdout.getvalue())['error']['code'], expected)
