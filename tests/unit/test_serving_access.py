import hashlib
import json
import os
import secrets
import subprocess
import sys
import time
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from mlx_agent.front_door import FrontDoorError, key_configuration
from mlx_agent.serve import plan_start, load_recipes, ServeError
from mlx_agent.serving_access import create_access_key, read_access_key


class ServingKeyCliTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name).resolve() / 'router.key'

    def command(self, action, *args, data=b'', success=True):
        script = Path(__file__).resolve().parents[2] / 'scripts' / 'mlx-agent'
        call = subprocess.run(
            [sys.executable, str(script), 'serve', 'key', action,
             '--api-key-file', str(self.path), '--json', *args],
            input=data, capture_output=True, timeout=10,
        )
        self.assertEqual(call.returncode, 0 if success else 2, call.stderr)
        if data.strip():
            self.assertNotIn(data.strip(), call.stdout + call.stderr)
        if self.path.is_file():
            self.assertNotIn(self.path.read_bytes().strip(), call.stdout + call.stderr)
        result = json.loads(call.stdout)
        self.assertEqual(result['status'], 'ok' if success else 'error')
        return result['data'] if success else result['error']

    def test_create_and_verify_a_private_router_key_without_printing_it(self):
        created = self.command('create')
        key = self.path.read_bytes().strip()
        self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)
        digest = hashlib.sha256(key).hexdigest()
        self.assertEqual(created, {'api_key_file': str(self.path), 'api_key_sha256': digest})
        self.assertEqual(self.command('inspect', '--expected-sha256', digest), created)
        router = key_configuration(str(self.path), None)
        self.assertEqual(router['access_key_sha256'], digest)
        self.assertEqual(key_configuration(None, digest), {'api_key_sha256': digest})
        self.assertNotIn(key.decode(), str(router))
        self.command('inspect', '--expected-sha256', '0' * 64, success=False)
        self.path.chmod(0o640)
        self.command('inspect', success=False)
        with self.assertRaises(FrontDoorError):
            key_configuration(str(self.path), None)

    def test_router_requires_one_explicit_source(self):
        for file, digest in ((None, None), ('', None), ('/missing', 'a' * 64)):
            with self.subTest(file=file), self.assertRaises(FrontDoorError):
                key_configuration(file, digest)

    def test_import_checks_the_digest_before_publication_and_never_replaces_a_key(self):
        secret = secrets.token_urlsafe(32).encode("ascii")
        digest = hashlib.sha256(secret).hexdigest()
        self.command('import', '--expected-sha256', '0' * 64, data=secret, success=False)
        self.assertFalse(self.path.exists())
        imported = self.command('import', '--expected-sha256', digest, data=secret + b'\n')
        self.assertEqual(imported['api_key_sha256'], digest)
        self.command('create', success=False)
        self.command('import', data=b'different' * 6, success=False)
        self.assertEqual(read_access_key(self.path), (secret.decode(), digest))
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_refuses_invalid_input_and_dangling_links(self):
        for data in (b'', b'too-short', b'x' * 64 + b'\n' + b'y' * 64, b'x' * 513):
            with self.subTest(length=len(data)):
                self.command('import', data=data, success=False)
                self.assertFalse(self.path.exists())
        target = self.path.with_name('elsewhere.key')
        self.path.symlink_to(target)
        self.command('create', success=False)
        self.assertTrue(self.path.is_symlink())
        self.assertFalse(target.exists())


class ServingAccessTests(unittest.TestCase):
    def test_spawn_reaps_an_exited_owned_child_and_closes_parent_log(self):
        from mlx_agent.serve import _default_spawn, _pid_alive
        with TemporaryDirectory() as folder, warnings.catch_warnings(record=True) as observed:
            warnings.simplefilter('always', ResourceWarning)
            pid = _default_spawn([sys.executable, '-c', 'pass'], str(Path(folder) / 'worker.log'))
            try:
                deadline = time.monotonic() + 3
                while _pid_alive(pid) and time.monotonic() < deadline:
                    time.sleep(.01)
                self.assertFalse(_pid_alive(pid), 'an exited owned child still appears alive')
                self.assertFalse([w for w in observed if issubclass(w.category, ResourceWarning)])
            finally:
                try:
                    os.waitpid(pid, 0)
                except ChildProcessError:
                    pass

    def test_key_requires_owned_private_file_and_reviewed_digest(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'access-key'
            path.write_text('a' * 64 + '\n')
            path.chmod(0o600)
            key, digest = read_access_key(str(path))
            self.assertEqual(key, 'a' * 64)
            self.assertEqual(digest, hashlib.sha256(key.encode()).hexdigest())
            path.chmod(0o644)
            with self.assertRaises(ValueError):
                read_access_key(str(path))
            path.chmod(0o600)
            link = Path(folder) / 'link'
            link.symlink_to(path)
            with self.assertRaises((ValueError, OSError)):
                read_access_key(str(link))
            path.write_text('b' * 64)
            with self.assertRaises(ValueError):
                read_access_key(str(path), digest)

    def test_protected_plan_binds_key_and_worker_without_retaining_credentials(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            model = root / 'model'
            model.mkdir()
            (model / 'config.json').write_text('{}')
            (model / 'model.safetensors').write_bytes(b'fixture')
            key = root / 'access-key'
            digest = create_access_key(key)
            args = dict(repo=None, runtime='mlx_lm', recipes=load_recipes(), path=str(model),
                        jit=True, api_key_file=str(key), receipts_dir=str(root))
            plan = plan_start(**args)
            self.assertIn('private_worker', plan)
            self.assertEqual(plan['readiness'], 'http://127.0.0.1:8080/_mlx/status')
            self.assertEqual(plan['api_key_sha256'], digest)
            self.assertEqual(key_configuration(key, None)['access_key_sha256'], digest)
            self.assertNotIn(key.read_text().strip(), str(plan))
            key.write_text('different-key-for-local-inference-0123456789')
            self.assertNotEqual(plan_start(**args)['preview_hash'], plan['preview_hash'])
            with self.assertRaises(ServeError):
                plan_start(**dict(args, jit=False))
            accelerated = plan_start(**dict(args, prompt_lookup=True))
            self.assertNotIn('private_worker', accelerated)
            self.assertEqual(accelerated['api_key_sha256'], plan_start(**args)['api_key_sha256'])
