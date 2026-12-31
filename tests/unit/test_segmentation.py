"""Contracts for local image-segmentation tasks."""

import importlib.util
import unittest
from pathlib import Path

from mlx_agent.task_contracts import TaskError
from mlx_agent.task_kinds import get, validate_parameters


class SegmentationTests(unittest.TestCase):
    def test_control_keeps_torch_telemetry_after_segmentation(self):
        import io
        import json
        import sys
        from types import SimpleNamespace
        from unittest.mock import patch

        from mlx_agent import resident_worker

        class Output(io.BytesIO):
            def close(self):
                pass

        requests = [{'runner': 'segment_runner', 'arguments': []},
                    {'control': 'cache', 'policy': {}, 'reclaim': None}]
        input_stream = SimpleNamespace(buffer=io.BytesIO(b''.join(json.dumps(x).encode() + b'\n' for x in requests)))
        output = Output()
        cache = SimpleNamespace(desired={'cache_reclaim': 'none'}, configure=lambda *x: None,
                                apply_limit=lambda **x: None, snapshot=dict)
        model_cache = SimpleNamespace(loaded=lambda: True, statistics=dict)
        frameworks = []
        def capture(stats, framework):
            frameworks.append(framework)
            return {}
        with (patch.object(sys, 'argv', ['worker', '--response-fd', '7', '--model', '/tmp/model']),
              patch.object(sys, 'stdin', input_stream), patch.object(resident_worker.os, 'fdopen', return_value=output),
              patch.object(resident_worker.threading.Thread, 'start'),
              patch.object(resident_worker, 'AllocatorCache', return_value=cache),
              patch.object(resident_worker, 'runner_model_cache', model_cache),
              patch.object(resident_worker.importlib, 'import_module', return_value=SimpleNamespace(main=lambda args: 0)),
              patch.object(resident_worker.worker_telemetry, 'capture', side_effect=capture)):
            resident_worker.main()
        self.assertEqual(frameworks, ['torch', 'torch'])

    def test_worker_applies_torch_grant_without_mlx(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        from mlx_agent.resident_worker import apply_memory_limit
        values = []
        torch = SimpleNamespace(backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)),
                                mps=SimpleNamespace(recommended_max_memory=lambda: 1000,
                                                    set_per_process_memory_fraction=values.append))
        with patch('mlx_agent.resident_worker.importlib.import_module', return_value=torch):
            apply_memory_limit('segment_runner', 500)
            with self.assertRaises(ValueError):
                apply_memory_limit('segment_runner', 2001)
        self.assertEqual(values, [0.5])

    def test_requires_valid_box_points_and_threshold(self):
        kind = get('image_segmentation')
        value = {'image_path': '/tmp/image.png', 'box': [1, 2, 3, 4], 'mask_threshold': 0.0}
        self.assertEqual(validate_parameters(kind, value), value)
        for change in ({'box': [1, 2, 1, 4]}, {'mask_threshold': float('nan')},
                       {'points': [[1, 2]], 'labels': []}, {'labels': [2], 'points': [[1, 2]]}):
            with self.subTest(change=change), self.assertRaises(TaskError):
                validate_parameters(kind, dict(value, **change))

    def test_runner_digests_the_image_without_reading_it_all_at_once(self):
        import sys
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from unittest.mock import patch

        from mlx_agent.resources.ports.sam2 import segment

        with TemporaryDirectory() as directory:
            source = Path(directory) / 'input.png'
            source.write_bytes(b'image data')
            # Stop at decoding so this check needs neither Pillow nor Torch.
            def stop_at_decode(path):
                self.assertEqual(path, source)
                raise ValueError('reached image decoding')

            pillow = SimpleNamespace(Image=SimpleNamespace(open=stop_at_decode), ImageOps=None)
            with (patch.dict(sys.modules, {'PIL': pillow, 'torch': SimpleNamespace()}),
                  patch.object(Path, 'read_bytes', side_effect=AssertionError('unbounded file read')),
                  self.assertRaisesRegex(ValueError, 'reached image decoding')):
                segment.generate((None, None, [], {}), source, source.with_name('mask.png'),
                                 [0, 0, 1, 1], [], [], 0.0)

    def test_loader_rejects_non_video_extras_and_missing_weights(self):
        path = Path(__file__).parents[2] / 'src/mlx_agent/resources/ports/sam2/segment/__init__.py'
        spec = importlib.util.spec_from_file_location('segment_port', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        empty = {'missing_keys': [], 'unexpected_keys': [], 'mismatched_keys': [], 'error_msgs': []}
        self.assertEqual(module.validate_loading(dict(empty, unexpected_keys=['memory_encoder.foo'])), ['memory_encoder.foo'])
        with self.assertRaises(ValueError):
            module.validate_loading({})
        for info in ({'missing_keys': ['vision_encoder.foo']}, {'unexpected_keys': ['vision_encoder.foo']},
                     {'mismatched_keys': ['foo']}, {'error_msgs': ['error']}):
            with self.subTest(info=info), self.assertRaises(ValueError):
                module.validate_loading(dict(empty, **info))
        self.assertEqual(module.validate_checkpoint_keys({'image.weight'}, {'image.weight', 'memory_encoder.foo'}),
                         ['memory_encoder.foo'])
        for keys in ({'memory_encoder.foo'}, {'image.weight', 'unknown.weight'},
                     {'image.weight', 'no_object_pointer_bogus'}):
            with self.subTest(keys=keys), self.assertRaises(ValueError):
                module.validate_checkpoint_keys({'image.weight'}, keys)

    def test_mask_write_does_not_overwrite_a_file_created_during_inference(self):
        import sys
        from contextlib import nullcontext
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from unittest.mock import patch

        from mlx_agent.resources.ports.sam2 import segment

        class Processor:
            def __call__(self, **kwargs):
                return {'original_sizes': [(1, 1)]}

            def post_process_masks(self, *args, **kwargs):
                return [self]

            shape = (1, 1, 1, 1)

            def __getitem__(self, indices):
                return SimpleNamespace(to=lambda **kwargs: SimpleNamespace(numpy=lambda: 1))

        with TemporaryDirectory() as directory:
            source = Path(directory) / 'image.png'
            source.write_bytes(b'image')
            output = source.with_name('mask.png')

            def model(**kwargs):
                score = SimpleNamespace(cpu=lambda: 1)
                return SimpleNamespace(pred_masks=SimpleNamespace(cpu=lambda: None),
                                       iou_scores=SimpleNamespace(reshape=lambda *args: [score]))

            def model_with_late_output(**kwargs):
                output.write_bytes(b'existing file')
                return model(**kwargs)

            image = SimpleNamespace(size=(1, 1), convert=lambda mode: image)
            pillow = SimpleNamespace(
                Image=SimpleNamespace(open=lambda path: nullcontext(image), fromarray=lambda *args, **kwargs: image),
                ImageOps=SimpleNamespace(exif_transpose=lambda original: original),
            )
            image.save = lambda path, format: Path(path).write_bytes(b'generated mask')
            torch = SimpleNamespace(inference_mode=nullcontext, uint8=0,
                                    mps=SimpleNamespace(current_allocated_memory=lambda: 0))
            available = source.with_name('available.png')
            with patch.dict(sys.modules, {'PIL': pillow, 'torch': torch}):
                with self.assertRaises(FileExistsError):
                    segment.generate((model_with_late_output, Processor(), [], {}), source, output,
                                     [0, 0, 1, 1], [], [], 0.0)
                result = segment.generate((model, Processor(), [], {}), source, available, [0, 0, 1, 1], [], [], 0.0)
            self.assertEqual(output.read_bytes(), b'existing file')
            self.assertEqual(result['path'], str(available))
            self.assertEqual(available.read_bytes(), b'generated mask')
            self.assertCountEqual(Path(directory).iterdir(), [source, output, available])

    def test_convert_segment_rejects_invalid_output_and_null_prompts(self):
        import io
        import json
        from contextlib import redirect_stdout
        from tempfile import TemporaryDirectory

        from mlx_agent.cli import main

        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'config.json').write_text('{"model_type":"sam2"}')
            source = root / 'image.png'
            source.touch()
            loop = root / 'loop.png'
            loop.symlink_to(loop.name)
            arguments = ['convert', 'segment', '--path', directory, '--image', str(source),
                         '--box', '[0,0,1,1]', '--json']
            for args, message in (
                (['--out', 'mask.png'], 'absolute .png'),
                (['--out', str(root / 'mask.jpg')], 'absolute .png'),
                (['--out', str(loop)], 'new absolute .png'),
                (['--out', str(root / 'mask.png'), '--points', 'null', '--labels', 'null'], 'must be paired'),
            ):
                with self.subTest(args=args):
                    stdout = io.StringIO()
                    with redirect_stdout(stdout):
                        self.assertEqual(main([*arguments, *args]), 2)
                    error = json.loads(stdout.getvalue())['error']
                    self.assertEqual(error['code'], 'invalid_arguments')
                    self.assertIn(message, error['message'])

    def test_convert_segment_cli_envelope_and_validation(self):
        import io
        import json
        from contextlib import redirect_stdout
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        from mlx_agent.cli import main

        with TemporaryDirectory() as directory:
            out_path = str(Path(directory) / 'mask.png')
            buf = io.StringIO()
            with (patch('mlx_agent.segment.plan_segment', return_value={'backend': 'sam2', 'out': out_path}) as planner,
                  patch('mlx_agent.compute.admitted_run', return_value={'schema': 'segment/1', 'path': out_path}) as runner,
                  redirect_stdout(buf)):
                code = main([
                    'convert', 'segment',
                    '--path', directory,
                    '--image', str(Path(directory) / 'in.png'),
                    '--out', out_path,
                    '--box', '[0, 0, 10, 10]',
                    '--points', '[[2, 3]]',
                    '--labels', '[1]',
                    '--mask-threshold', '0.5',
                    '--json',
                ])
            self.assertEqual(code, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload['operation'], 'convert-segment')
            self.assertEqual(payload['data']['path'], out_path)
            planner.assert_called_once()
            self.assertEqual(planner.call_args.args[1], {
                'box': [0, 0, 10, 10],
                'points': [[2, 3]],
                'labels': [1],
                'mask_threshold': 0.5,
            })
            runner.assert_called_once()

            for bad_args in (
                ['--box', 'not-json'],
                ['--box', '[10, 0, 5, 10]'],
                ['--box', '[0, 0, 10, 10]', '--points', '[[1, 2]]', '--labels', '[]'],
                ['--box', '[0, 0, 10, 10]', '--points', 'bad'],
                ['--box', '[0, 0, 10, 10]', '--timeout', '0'],
            ):
                err_buf = io.StringIO()
                with redirect_stdout(err_buf):
                    bad_code = main([
                        'convert', 'segment',
                        '--path', directory,
                        '--image', str(Path(directory) / 'in.png'),
                        '--out', out_path,
                        *bad_args,
                        '--json',
                    ])
                self.assertEqual(bad_code, 2)
                self.assertEqual(json.loads(err_buf.getvalue())['status'], 'error')
