import errno
import hashlib
import json
import os
import subprocess
import sys
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from mlx_agent.service_registry import MAX_INDEX_FILES, MAX_ROOTS, register_receipts, registered_roots, discover_services, live_receipt_roots


class ServiceRegistryTests(unittest.TestCase):
    def _claimed_roots(self, folder, count):
        from mlx_agent import model_serving

        roots = self._routing_roots(folder, count)
        state = model_serving.state_root()
        model_serving._state_dir(state)
        identities = {}
        birth = "Thu Dec  3 01:02:03 2026"
        for i, root in enumerate(roots):
            path = root / ".mlx-agent-receipts" / "serve" / f"{8100 + i}.json"
            receipt = json.loads(path.read_text())
            receipt.update(model_artifact=str(root), process_started_at=birth)
            path.write_text(json.dumps(receipt))
            identities[receipt["pid"]] = birth + " " + " ".join(receipt["argv"])
            key = hashlib.sha256(str(root).encode()).hexdigest()
            model_serving._write_claims(state, key, [{
                "kind": "service", "state": "active", "ready": True, "generation": key,
                "pid": receipt["pid"], "birth": birth, "receipt_path": str(path),
                "service": {"port": receipt["port"], "runtime": "tasks", "auth_required": False},
            }])
        return roots, identities

    def test_claims_get_a_fresh_identity_batch_and_reject_changed_owners(self):
        from mlx_agent import model_serving

        batches = []

        def observe(pids, **kwargs):
            batches.append(sorted(pids))
            if len(batches) == 1:
                return rows
            changed = dict(rows)
            changed[1201] = rows[1201].replace("2026", "2027")
            changed[1202] = rows[1202].replace("example/model", "another/model")
            path = roots[3] / ".mlx-agent-receipts/serve/8103.json"
            digest = hashlib.sha256(b"changed receipt").hexdigest()
            path.write_text(json.dumps(dict(json.loads(path.read_text()), api_key_sha256=digest)))
            key = hashlib.sha256(str(roots[4]).encode()).hexdigest()
            state = model_serving.state_root()
            claims = model_serving._read_claims(state, key)
            claims[0]["generation"] = "b" * 64
            model_serving._write_claims(state, key, claims)
            return changed

        with TemporaryDirectory() as folder, patch.dict(os.environ, XDG_STATE_HOME=folder), \
             patch("mlx_agent.serve.os.kill", return_value=None), \
             patch("mlx_agent.process_table.identities", side_effect=observe):
            roots, rows = self._claimed_roots(folder, 5)
            result = discover_services(roots, process_roots=[])
        self.assertEqual(batches, [sorted(rows), sorted(rows)])
        self.assertEqual(result["errors"], [])
        healthy, *stale = result["services"]
        self.assertEqual(healthy["endpoint"]["state"], "ready")
        generation = hashlib.sha256(str(roots[0]).encode()).hexdigest()
        self.assertEqual(healthy["service_id"], hashlib.sha256(generation.encode()).hexdigest())
        for entry in stale:
            self.assertIsNone(entry["service_id"])
            self.assertNotIn("endpoint", entry)

    def test_incomplete_claim_batch_retries_missing_pid_within_deadline(self):
        with TemporaryDirectory() as folder, patch.dict(os.environ, XDG_STATE_HOME=folder), \
             patch("mlx_agent.serve.os.kill", return_value=None), \
             patch("time.monotonic", return_value=100) as clock:
            roots, rows = self._claimed_roots(folder, 2)

            def partial(*args, **kwargs):
                if batch.call_count == 1:
                    return rows
                clock.return_value = 107.5
                return {1200: rows[1200]}

            def retry(args, **kwargs):
                value = ("Thu Dec  3 01:02:03 2026" if args[-1] == "lstart=" else
                         "python --model example/model --port 8101")
                return subprocess.CompletedProcess(args, 0, value)

            with patch("mlx_agent.process_table.identities", side_effect=partial) as batch, \
                 patch("mlx_agent.serve.subprocess.run", side_effect=retry) as fallback:
                found = discover_services(roots, process_roots=[])
            self.assertEqual([row["endpoint"]["state"] for row in found["services"]], ["ready", "ready"])
            self.assertEqual([call.args[0][2] for call in fallback.call_args_list], ["1201", "1201"])
            self.assertEqual([call.kwargs["timeout"] for call in fallback.call_args_list], [0.5, 0.5])

    def test_slow_claim_read_leaves_time_to_verify_collected_owners(self):
        from mlx_agent import model_serving

        receipt_source = model_serving._receipt_source
        with TemporaryDirectory() as folder, patch.dict(os.environ, XDG_STATE_HOME=folder), \
             patch("mlx_agent.serve.os.kill", return_value=None), \
             patch("time.monotonic", return_value=100) as clock:
            roots, rows = self._claimed_roots(folder, 3)

            def read(item):
                if item["pid"] == 1201:
                    clock.return_value = 107.5
                if item["pid"] == 1202:
                    clock.return_value = 108
                return receipt_source(item)

            with patch.object(model_serving, "_receipt_source", side_effect=read), \
                 patch("mlx_agent.process_table.identities", return_value=rows) as observe:
                found = discover_services(roots, process_roots=[])

        self.assertEqual([item["service_id"] is not None for item in found["services"]],
                         [True, True, False])
        self.assertEqual([error["source"] for error in found["errors"]], [str(roots[2])])
        self.assertEqual(observe.call_args.kwargs["timeout"], 0.5)

    def test_claim_verification_cannot_run_past_the_inventory_deadline(self):
        with TemporaryDirectory() as folder, patch.dict(os.environ, XDG_STATE_HOME=folder), \
             patch("mlx_agent.serve.os.kill", return_value=None), \
             patch("time.monotonic", return_value=100) as clock:
            roots, rows = self._claimed_roots(folder, 1)

            def observe(*args, **kwargs):
                if observe_batch.call_count == 2:
                    clock.return_value = 108
                    return {}
                return rows

            with patch("mlx_agent.process_table.identities", side_effect=observe) as observe_batch, \
                 patch("mlx_agent.serve.subprocess.run") as fallback:
                found = discover_services(roots, process_roots=[])
            fallback.assert_not_called()
            self.assertIsNone(found["services"][0]["service_id"])
            self.assertIn("deadline", found["errors"][0]["message"])

    def test_live_scan_reports_only_real_overflow_and_keeps_complete_locations(self):
        def row(i):
            config = f"/root-{i}/.mlx-agent-receipts/serve/1.jit-config.json"
            return f"{1000 + i} {os.getuid()} python /engine/mlx_agent/task_serve.py --config {config}\n"

        rows = "".join(row(i) for i in range(MAX_ROOTS)) + row(0)
        errors = []
        roots = live_receipt_roots(rows, errors)
        self.assertEqual(len(roots), MAX_ROOTS)
        self.assertEqual(errors, [])
        self.assertEqual(live_receipt_roots(rows + row(MAX_ROOTS), errors), roots)
        self.assertIn("limit", errors[0]["message"])

    def test_live_gateway_scan_reports_truncated_process_output(self):
        command = f"1000 {os.getuid()} python /engine/mlx_agent/jit_serve.py --config "
        first = command + "/a/.mlx-agent-receipts/serve/1.jit-config.json\n"
        second = command + "/b/.mlx-agent-receipts/serve/1.jit-config.json"
        for bound, limit in [("MAX_PROCESS_ROWS", 1), ("MAX_PROCESS_CHARS", len(first + second))]:
            with self.subTest(bound=bound), patch("mlx_agent.service_registry." + bound, limit):
                errors = []
                self.assertEqual(live_receipt_roots(first, errors), ["/a"])
                self.assertEqual(errors, [])
                self.assertEqual(live_receipt_roots(first + second + ".invalid\n", errors), ["/a"])
                self.assertEqual(len(errors), 1)
                self.assertIn("scan limit", errors[0]["message"])

    def test_task_selection_uses_verified_receipt_without_polling_gateways(self):
        from mlx_agent import served

        with TemporaryDirectory() as folder, patch.dict(os.environ, XDG_STATE_HOME=folder), \
             patch('mlx_agent.service_registry.live_receipt_roots', return_value=[]), \
             patch('mlx_agent.serve._jit_control', return_value={'model_state': 'loaded'}) as control:
            root, = self._routing_roots(folder, 1)
            register_receipts(root)
            receipt = root / '.mlx-agent-receipts/serve/8100.json'
            row = json.loads(receipt.read_text())
            row.update(pid=os.getpid(), jit=True, path=str(root), task_kinds=['speak'])
            row['argv'].extend(['--config', str(receipt.with_name('8100.jit-config.json'))])
            receipt.write_text(json.dumps(row))
            start = 'Thu Dec  3 01:02:03 2026 '
            identity = {row['pid']: start + ' '.join(row['argv'])}
            with patch('mlx_agent.process_table.identities', return_value=identity):
                self.assertEqual(served.endpoint(root, 'speak')['port'], 8100)
                self.assertIsNone(served.endpoint(root, 'transcribe'))
                self.assertIsNone(served.endpoint(folder, 'speak'))
                identity[row['pid']] = start + 'python unrelated.py'
                self.assertIsNone(served.endpoint(root, 'speak'))
            control.assert_not_called()

    def test_admission_checks_legacy_ownership_without_polling_the_gateway(self):
        from mlx_agent import model_serving

        with TemporaryDirectory() as folder, patch.dict(os.environ, XDG_STATE_HOME=folder), \
             patch('mlx_agent.service_registry.live_receipt_roots', return_value=[]), \
             patch('mlx_agent.serve.os.kill', return_value=None), \
             patch('mlx_agent.serve._jit_control', return_value={'model_state': 'loaded'}) as control:
            root, = self._routing_roots(folder, 1)
            register_receipts(root)
            directory = root / '.mlx-agent-receipts/serve'
            receipt = directory / '8100.json'
            row = json.loads(receipt.read_text())
            birth = 'Thu Dec  3 01:02:03 2026'
            config_path = directory / '8100.jit-config.json'
            row['argv'].extend(['--config', str(config_path)])
            row.update(jit=True, process_started_at=birth, model_artifact=str(root))
            receipt.write_text(json.dumps(row))
            config = {'local_path': str(root), 'control_token': 'a' * 32, 'worker_argv': row['argv']}
            config_path.write_text(json.dumps(config))
            identity = {row['pid']: birth + ' ' + ' '.join(row['argv'])}
            with patch('mlx_agent.process_table.identities', return_value=identity):
                service, = discover_services()['services']
                self.assertEqual(service['model_state'], 'loaded')
                control.reset_mock()
                with self.assertRaises(model_serving.ModelServingError) as duplicate:
                    model_serving.acquire(str(root))
                self.assertEqual(duplicate.exception.code, 'model_already_served')
                endpoint, = duplicate.exception.data['existing_services']
                self.assertEqual(endpoint['service_id'], service['service_id'])
                other = Path(folder) / 'other'
                other.mkdir()
                model_serving.acquire(str(other)).release()
                control.assert_not_called()
                digest = hashlib.sha256(b'test').hexdigest()
                receipt.write_text(json.dumps(dict(row, api_key_sha256=digest)))
                config_path.write_text(json.dumps(dict(config, access_key_sha256=digest)))
                with self.assertRaises(model_serving.ModelServingError) as protected:
                    model_serving.acquire(str(root))
                self.assertEqual(protected.exception.code, 'model_already_served')
                self.assertTrue(protected.exception.data['existing_services'][0]['auth_required'])
                receipt.write_text(json.dumps(row))
                for change in ({'api_key_sha256': hashlib.sha256(b'changed').hexdigest()},
                               {'access_key_file': 'missing-digest'}, {'local_path': str(other)}):
                    with self.subTest(change=change):
                        config_path.write_text(json.dumps(dict(config, **change)))
                        with self.assertRaises(model_serving.ModelServingError) as mismatch:
                            model_serving.acquire(str(root))
                        self.assertEqual(mismatch.exception.code, 'model_serving_state_unknown')
                control.assert_not_called()

    def test_inventory_batches_across_directories_and_keeps_local_status_fields(self):
        batches = []
        birth = "Thu Dec  3 01:02:03 2026"

        def observe(pids, **kwargs):
            batches.append(sorted(pids))
            return {pid: f"{birth} python --model example/model --port {8100 + pid - 1200}" for pid in pids}

        with TemporaryDirectory() as folder, patch("mlx_agent.serve.MAX_RECEIPTS", 2), \
             patch("mlx_agent.serve.os.kill", return_value=None), \
             patch("mlx_agent.process_table.identities", side_effect=observe):
            roots = self._routing_roots(folder, 3)
            found = discover_services(roots, registry=roots[0] / "index", process_roots=[])
        self.assertEqual(batches, [[1200, 1201], [1202]])
        self.assertEqual(found["errors"], [])
        self.assertEqual([row["receipts_dir"] for row in found["services"]], list(map(str, roots)))
        self.assertEqual([row["port"] for row in found["services"]], [8100, 8101, 8102])
        for row in found["services"]:
            self.assertTrue(row["alive"] and row["argv_match"])
            self.assertEqual(row["process_started_at"], birth)

    def test_inventory_reports_invalid_pid_without_losing_valid_receipts(self):
        with TemporaryDirectory() as folder:
            root, = self._routing_roots(folder, 1)
            directory = root / ".mlx-agent-receipts" / "serve"
            receipt = json.loads((directory / "8100.json").read_text())
            for port, pid in enumerate((2**80, 0, -9), start=8101):
                (directory / f"{port}.json").write_text(json.dumps(dict(receipt, port=port, pid=pid)))
            found = discover_services([root], registry=root / "index", process_roots=[])
        self.assertEqual([row["port"] for row in found["services"]], [8100])
        self.assertEqual({error["source"] for error in found["errors"]}, {str(root)})
        self.assertTrue(all("PID" in error["message"] for error in found["errors"]))

    def test_inventory_retries_only_missing_process_and_refreshes_between_scans(self):
        birth = "Thu Dec  3 01:02:03 2026"
        command = "python --model example/model --port "
        rows = {1200: birth + " " + command + "8100"}
        with TemporaryDirectory() as folder, patch("mlx_agent.serve.os.kill", return_value=None), \
             patch("mlx_agent.process_table.identities", return_value=rows) as batch, \
             patch("mlx_agent.serve.subprocess.run") as fallback:
            roots = self._routing_roots(folder, 2)
            fallback.side_effect = [subprocess.CompletedProcess([], 0, value) for value in (command + "8101", birth)]
            first = discover_services(roots, registry=roots[0] / "index", process_roots=[])
            self.assertTrue(all(row["argv_match"] for row in first["services"]))
            self.assertEqual([call.args[0][2] for call in fallback.call_args_list], ["1201", "1201"])
            rows[1201] = birth + " unrelated process"
            second = discover_services(roots, registry=roots[0] / "index", process_roots=[])
        self.assertEqual(batch.call_count, 2)
        self.assertEqual([row["argv_match"] for row in second["services"]], [True, False])

    def test_inventory_limits_count_real_receipts_and_bound_unrelated_files(self):
        with TemporaryDirectory() as folder, patch("mlx_agent.serve.MAX_RECEIPTS", 1):
            root, = self._routing_roots(folder, 1)
            directory = root / ".mlx-agent-receipts" / "serve"
            options = dict(registry=root / "index", process_roots=[])
            (directory / "other.json").write_text("{}")
            self.assertEqual(discover_services([root], **options)["errors"], [])
            second = directory / "8101.json"
            second.write_text((directory / "8100.json").read_text())
            found = discover_services([root], **options)
            self.assertEqual(len(found["services"]), 1)
            self.assertIn("receipt limit", found["errors"][0]["message"])
            for i in range(9):
                (directory / f"{i}.log").touch()
            limited = discover_services([root], **options)
            self.assertIn("scan limit", limited["errors"][0]["message"])

    def test_inventory_reserves_verification_time_when_a_directory_is_slow(self):
        from mlx_agent import serve

        read = serve._read_receipt

        def slow_read(path, **kwargs):
            if roots[1] in path.parents:
                clock.return_value += 7
            return read(path, **kwargs)

        observed = {1200: "Mon Nov 23 08:00:00 2026 python --model example/model --port 8100",
                    1201: "Mon Nov 23 08:00:00 2026 python --model example/model --port 8101"}
        with TemporaryDirectory() as folder, patch("time.monotonic", return_value=100) as clock, \
             patch.object(serve, "_read_receipt", side_effect=slow_read), \
             patch("mlx_agent.serve.os.kill", return_value=None), \
             patch("mlx_agent.process_table.identities", return_value=observed) as identities:
            roots = self._routing_roots(folder, 2)
            directory = roots[1] / ".mlx-agent-receipts" / "serve"
            (directory / "8102.json").write_text((directory / "8101.json").read_text())
            found = discover_services(roots, registry=roots[0] / "index", process_roots=[])
        self.assertEqual([row["port"] for row in found["services"]], [8100, 8101])
        self.assertEqual([error["source"] for error in found["errors"]], [str(roots[1])])
        self.assertEqual(identities.call_args.kwargs["timeout"], 1)

    def test_routing_discovery_checks_receipt_identity_in_one_batch_without_status(self):
        birth = "Mon Nov 23 08:00:00 2026"
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            receipts = root / ".mlx-agent-receipts" / "serve"
            receipts.mkdir(parents=True)
            for port, pid in ((8091, 1234), (8092, 1235), (8093, 1236)):
                config = str(receipts / f"{port}.jit-config.json")
                argv = ["python", "/repo/mlx_agent/jit_serve.py", "--model", "/models/chat",
                        "--port", str(port), "--config", config]
                (receipts / f"{port}.json").write_text(json.dumps(
                    {"kind": "serve", "pid": pid, "argv": argv, "port": port, "repo": None,
                     "path": "/models/chat", "runtime": "mlx_lm", "jit": True,
                     "process_started_at": birth}))

            def observe(pids, **kwargs):
                self.assertCountEqual(list(pids), [1234, 1235, 1236])
                return {1234: f'{birth} python /repo/mlx_agent/jit_serve.py --model /models/chat --port 8091'
                              f' --config {receipts / "8091.jit-config.json"}',
                        1235: f'Mon Nov 23 09:00:00 2026 python /repo/mlx_agent/jit_serve.py --model /models/chat'
                              f' --port 8092 --config {receipts / "8092.jit-config.json"}',
                        1236: f'{birth} python /repo/mlx_agent/jit_serve.py --model /models/chat --port 80930'
                              f' --config {receipts / "8093.jit-config.json"}'}

            with patch("mlx_agent.serve._pid_alive", return_value=True), \
                 patch("mlx_agent.process_table.identities", side_effect=observe) as batch, \
                 patch("mlx_agent.serve._jit_control") as control:
                found = discover_services([root], registry=root / "index", process_roots=[], routing_only=True)
            batch.assert_called_once()
            control.assert_not_called()
            self.assertEqual(found["errors"], [])
            self.assertEqual([entry["port"] for entry in found["services"]], [8091])

    def _routing_roots(self, folder, count):
        roots = [Path(folder).resolve() / str(i) for i in range(count)]
        for i, root in enumerate(roots):
            receipts = root / ".mlx-agent-receipts" / "serve"
            receipts.mkdir(parents=True)
            port = 8100 + i
            (receipts / f"{port}.json").write_text(json.dumps({
                "kind": "serve", "runtime": "tasks", "pid": 1200 + i, "port": port,
                "repo": "example/model", "argv": ["python", "--model", "example/model", "--port", str(port)],
            }))
        return roots

    def test_routing_batches_across_roots_without_exceeding_the_receipt_limit(self):
        batches = []

        def observe(pids, **kwargs):
            batches.append(list(pids))
            return {pid: f"Mon Nov 23 08:00:00 2026 python --model example/model --port {8100 + (pid - 1200)}"
                    for pid in batches[-1]}

        with TemporaryDirectory() as folder, patch("mlx_agent.serve.MAX_RECEIPTS", 2), \
             patch("mlx_agent.serve._pid_alive", return_value=True), \
             patch("mlx_agent.process_table.identities", side_effect=observe):
            roots = self._routing_roots(folder, 3)
            found = discover_services(roots, registry=roots[0] / "index", process_roots=[], routing_only=True)
        self.assertEqual(batches, [[1200, 1201], [1202]])
        self.assertEqual(found["errors"], [])
        self.assertEqual([r["port"] for r in found["services"]], [8100, 8101, 8102])
        self.assertTrue(all(r["process_started_at"] == "Mon Nov 23 08:00:00 2026" for r in found["services"]))

    def test_failed_routing_batch_isolates_bad_sources_and_keeps_verified_routes(self):
        def observe(pids, **kwargs):
            if 1201 in pids:
                raise OSError("process unavailable")
            return {1200: "Mon Nov 23 08:00:00 2026 python --model example/model --port 8100"}

        with TemporaryDirectory() as folder, patch("mlx_agent.serve._pid_alive", return_value=True), \
             patch("mlx_agent.process_table.identities", side_effect=observe):
            roots = self._routing_roots(folder, 2)
            missing = roots[0] / "missing"
            found = discover_services([*roots, missing], registry=roots[0] / "index", process_roots=[], routing_only=True)
        self.assertEqual([r["port"] for r in found["services"]], [8100])
        self.assertCountEqual([e["source"] for e in found["errors"]], [str(roots[1]), str(missing)])

    def test_routing_retries_share_the_original_discovery_deadline(self):
        def timeout(pids, **kwargs):
            clock.return_value += 8
            raise subprocess.TimeoutExpired("ps", kwargs["timeout"])

        with TemporaryDirectory() as folder, patch("mlx_agent.serve._pid_alive", return_value=True), \
             patch("time.monotonic", return_value=100) as clock, \
             patch("mlx_agent.process_table.identities", side_effect=timeout) as batch:
            roots = self._routing_roots(folder, 2)
            found = discover_services(roots, registry=roots[0] / "index", process_roots=[], routing_only=True)
        batch.assert_called_once()
        self.assertEqual(found["services"], [])
        self.assertCountEqual([e["source"] for e in found["errors"]], list(map(str, roots)))

    def test_slow_receipt_directory_leaves_time_to_verify_other_routes(self):
        from mlx_agent import serve

        read_receipt = serve._read_receipt

        def read(path):
            if roots[1] in path.parents:
                clock.return_value += 7
            return read_receipt(path)

        observed = {1200: "Mon Nov 23 08:00:00 2026 python --model example/model --port 8100"}
        with TemporaryDirectory() as folder, patch("time.monotonic", return_value=100) as clock, \
             patch.object(serve, "_read_receipt", side_effect=read), \
             patch.object(serve, "_pid_alive", return_value=True), \
             patch("mlx_agent.process_table.identities", return_value=observed) as identities:
            roots = self._routing_roots(folder, 2)
            directory = roots[1] / ".mlx-agent-receipts" / "serve"
            (directory / "8102.json").write_text((directory / "8101.json").read_text())
            found = discover_services(roots, registry=roots[0] / "index", process_roots=[], routing_only=True)

        self.assertEqual([r["port"] for r in found["services"]], [8100])
        self.assertEqual([e["source"] for e in found["errors"]], [str(roots[1])])
        self.assertEqual(identities.call_args.kwargs["timeout"], 1)

    def test_malformed_routing_receipts_do_not_interrupt_identity_checks(self):
        from mlx_agent.serve import routing_receipts

        def observe(pids, **kwargs):
            self.assertCountEqual(pids, [1200, 1201])
            return {1200: "Mon Nov 23 08:00:00 2026 python --model example/model --port 8100",
                    1201: "Mon Nov 23 08:00:00 2026 python --model example/model --port 8101"}

        with TemporaryDirectory() as folder, patch("mlx_agent.serve._pid_alive", return_value=True), \
             patch("mlx_agent.process_table.identities", side_effect=observe):
            root, = self._routing_roots(folder, 1)
            directory = root / ".mlx-agent-receipts" / "serve"
            receipt = json.loads((directory / "8100.json").read_text())
            (directory / "8101.json").write_text(json.dumps(dict(
                receipt, pid=1201, port=8101, jit=True, argv=["python", "--config"])))
            (directory / "8102.json").write_text(json.dumps(dict(receipt, pid=2**80, port=8102)))
            routes = routing_receipts(root, time.monotonic() + 5)
        self.assertEqual([r["port"] for r in routes], [8100])

    def test_enumeration_stops_after_bounded_entries_even_for_non_json(self):
        from mlx_agent import service_registry as registry_module

        with TemporaryDirectory() as folder:
            index = Path(folder) / 'index'
            index.mkdir()
            for i in range(MAX_INDEX_FILES + 5):
                (index / f'{i:04d}.other').touch()
            real = os.scandir
            counts = []

            class Limited:
                def __init__(self, path):
                    self.iterator = real(path)
                    self.count = 0

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    self.iterator.close()
                    counts.append(self.count)

                def __iter__(self):
                    return self

                def __next__(self):
                    self.count += 1
                    if self.count > MAX_INDEX_FILES + 1:
                        raise AssertionError('unbounded enumeration')
                    return next(self.iterator)

            with patch.object(registry_module.os, 'scandir', side_effect=Limited):
                result = discover_services(registry=index, process_roots=[], inspect=lambda _: [])
            self.assertTrue(result['errors'])
            self.assertLessEqual(max(counts), MAX_INDEX_FILES + 1)

    def test_registration_survives_concurrent_stale_prune(self):
        import threading
        from mlx_agent import service_registry as registry_module
        from mlx_agent.transactions import ConcurrentTransactionError, _target_locks

        with TemporaryDirectory() as folder:
            root = Path(folder)
            index = root / 'index'
            target = root / 'target'
            target.mkdir()
            register_receipts(target, index)
            target.rmdir()
            hit, proceed, started = threading.Event(), threading.Event(), threading.Event()
            real_unlink = os.unlink

            def delayed(path, *args, **kwargs):
                if str(path).endswith('.json') and not hit.is_set():
                    hit.set()
                    if not proceed.wait(5):
                        raise TimeoutError('stale prune was not released')
                return real_unlink(path, *args, **kwargs)

            def register_again():
                started.set()
                register_receipts(target, index)

            other = root / 'other'
            other.mkdir()
            with patch.object(registry_module.os, 'unlink', delayed):
                with ThreadPoolExecutor(max_workers=2) as pool:
                    first = pool.submit(register_receipts, other, index)
                    try:
                        self.assertTrue(hit.wait(5))
                        with self.assertRaises(ConcurrentTransactionError):
                            with _target_locks([index]):
                                pass
                        target.mkdir()
                        second = pool.submit(register_again)
                        self.assertTrue(started.wait(5))
                    finally:
                        proceed.set()
                    first.result()
                    second.result()
            self.assertIn(str(target.resolve()), registered_roots(index))

    def test_non_object_records_are_errors_without_aborting_discovery(self):
        for value in ([], None, 17, 'record'):
            with self.subTest(value=value), TemporaryDirectory() as folder:
                registry = Path(folder) / 'registry'; registry.mkdir()
                (registry / 'bad.json').write_text(json.dumps(value))
                result = discover_services(registry=registry, process_roots=[], inspect=lambda _: [])
                self.assertEqual(result['services'], [])
                self.assertEqual(len(result['errors']), 1)

    @unittest.skipUnless(hasattr(os, 'mkfifo'), 'requires named pipes')
    def test_registry_fifo_is_rejected_without_blocking(self):
        with TemporaryDirectory() as folder:
            registry = Path(folder) / 'registry'; registry.mkdir()
            os.mkfifo(registry / 'fifo.json')
            code = "from mlx_agent.service_registry import discover_services; import sys; r=discover_services(registry=sys.argv[1], process_roots=[]); assert len(r['errors']) == 1"
            subprocess.run([sys.executable, '-c', code, str(registry)], timeout=3, check=True)

    def test_live_gateway_arguments_preserve_spaces(self):
        with TemporaryDirectory(prefix='service space ') as folder:
            config = str(Path(folder) / '.mlx-agent-receipts/serve/19081.jit-config.json')
            process = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)',
                                        '/fixture/src/mlx_agent/jit_serve.py', '--config', config])
            try:
                self.assertIn(folder, live_receipt_roots())
            finally:
                process.terminate(); process.wait(timeout=5)

    @unittest.skipUnless(sys.platform == 'darwin', 'Native gateway discovery uses libproc.')
    def test_native_discovery_recognizes_only_live_gateway_arguments_without_ps(self):
        with TemporaryDirectory(prefix='gateway space ') as folder:
            script = '/fixture/mlx_agent/task_serve.py'
            config = str(Path(folder) / '.mlx-agent-receipts/serve/19082.jit-config.json')
            child = subprocess.Popen([sys.executable, '-c', 'import sys; sys.stdin.read()', script, '--config', config],
                                     stdin=subprocess.PIPE, start_new_session=True)
            # Isolate the scan from other applications that might require a ps fallback.
            with patch('mlx_agent.process_table.darwin_user_pids', return_value=[child.pid]), \
                 patch('mlx_agent.service_registry.subprocess.run', side_effect=FileNotFoundError('no ps')):
                errors = []
                try:
                    self.assertEqual(live_receipt_roots(errors=errors), [folder])
                finally:
                    child.communicate(timeout=5)
                self.assertEqual(live_receipt_roots(errors=errors), [])
                self.assertFalse(errors)

    @patch('mlx_agent.process_table.darwin_argument_buffer', bytearray)
    @patch('sys.platform', 'darwin')
    def test_native_scan_rechecks_owner_and_never_uses_over_budget_arguments(self):
        def argv(root):
            return b'python\0/app/mlx_agent/jit_serve.py\0--config\0/' + root + b'/.mlx-agent-receipts/serve/1.jit-config.json\0'

        commands = {1: argv(b'first'), 2: argv(b'next')}
        with patch('mlx_agent.process_table.darwin_user_pids', return_value=[1, 2]), \
             patch('mlx_agent.process_table.darwin_arguments', side_effect=lambda pid, _: commands[pid]):
            with patch('mlx_agent.process_table.darwin_process_uid', side_effect=[os.getuid(), os.getuid() + 1]):
                errors = []
                self.assertEqual(live_receipt_roots(errors=errors), ['/first'])
                self.assertFalse(errors)
            for bound, limit in [('MAX_PROCESS_ROWS', 1), ('MAX_PROCESS_CHARS', len(commands[1]))]:
                with self.subTest(bound=bound), patch('mlx_agent.service_registry.' + bound, limit), \
                     patch('mlx_agent.process_table.darwin_process_uid', return_value=os.getuid()):
                    errors = []
                    self.assertEqual(live_receipt_roots(errors=errors), ['/first'])
                    self.assertEqual(len(errors), 1)
                    self.assertIn('scan limit', errors[0]['message'])

    @patch('mlx_agent.process_table.darwin_argument_buffer', bytearray)
    @patch('sys.platform', 'darwin')
    def test_unreadable_live_process_and_failed_fallback_preserve_prior_gateways(self):
        command = b'python\0/app/mlx_agent/jit_serve.py\0--config\0/good/.mlx-agent-receipts/serve/1.jit-config.json\0'
        with patch('mlx_agent.process_table.darwin_user_pids', return_value=[1, 2]), \
             patch('mlx_agent.process_table.darwin_arguments', side_effect=[command, PermissionError()]), \
             patch('mlx_agent.process_table.darwin_process_uid', return_value=os.getuid()), \
             patch('subprocess.run', side_effect=OSError('fallback unavailable')):
            errors = []
            self.assertEqual(live_receipt_roots(errors=errors), ['/good'])
            self.assertEqual(errors, [{'source': 'local processes', 'message': 'fallback unavailable'}])

    @patch('mlx_agent.process_table.darwin_argument_buffer', bytearray)
    def test_unavailable_native_scan_falls_back_only_within_remaining_budget(self):
        config = '/legacy/.mlx-agent-receipts/serve/1.jit-config.json'
        argv = ['python', '/engine/mlx_agent/task_serve.py', '--config', config]
        output = f"42 {os.getuid()} {' '.join(argv)}\n"
        for elapsed in (1.5, 2.0):
            with self.subTest(elapsed=elapsed), patch('sys.platform', 'darwin'), \
                 patch('mlx_agent.process_table.darwin_user_pids', side_effect=PermissionError()), \
                 patch('mlx_agent.service_registry.time.monotonic', side_effect=[0, elapsed, elapsed]), \
                 patch('mlx_agent.service_registry._process_arguments', return_value=argv), \
                 patch('subprocess.run', return_value=subprocess.CompletedProcess([], 0, output)) as run:
                errors = []
                found = live_receipt_roots(errors=errors)
                if elapsed < 2:
                    self.assertEqual(found, ['/legacy'])
                    self.assertFalse(errors)
                    self.assertEqual(run.call_args.kwargs['timeout'], 2 - elapsed)
                else:
                    run.assert_not_called()
                    self.assertEqual(found, [])
                    self.assertIn('timed out', errors[0]['message'])


    def test_independent_roots_survive_concurrent_registration(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            registry = root / 'registry'
            roots = [root / str(index) for index in range(12)]
            for item in roots:
                item.mkdir()
            with ThreadPoolExecutor(max_workers=4) as workers:
                list(workers.map(lambda item: register_receipts(item, registry), roots))
            self.assertEqual(set(registered_roots(registry)), {str(item.resolve()) for item in roots})
            register_receipts(roots[0], registry)
            self.assertEqual(len(registered_roots(registry)), len(roots))

    def test_registration_reopens_lock_after_concurrent_creation(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            registry = root / 'registry'
            open_file = os.open
            raced_locks = []

            def peer_creates_lock(path, flags, mode=0o777, *, dir_fd=None):
                if isinstance(path, str) and path.startswith('.mlx-agent-wire-') and flags & os.O_CREAT:
                    os.close(open_file(path, flags | os.O_EXCL, mode, dir_fd=dir_fd))
                    raced_locks.append(path)
                    raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), path)
                return open_file(path, flags, mode, dir_fd=dir_fd)

            with patch.object(os, 'open', side_effect=peer_creates_lock):
                register_receipts(root, registry)

            self.assertEqual(len(raced_locks), 1)
            self.assertEqual(registered_roots(registry), [str(root.resolve())])

    def test_corrupt_and_symlinked_records_are_reported_without_becoming_roots(self):
        with TemporaryDirectory() as folder:
            registry = Path(folder) / 'registry'
            register_receipts(folder, registry)
            (registry / 'bad.json').write_text('{bad')
            (registry / 'link.json').symlink_to(next(registry.glob('*.json')))
            result = discover_services(registry=registry, process_roots=[], inspect=lambda root: [])
            self.assertEqual(len(result['errors']), 2)
            self.assertEqual(result['schema_version'], 1)
            self.assertEqual(result['services'], [])
            self.assertTrue(result['capabilities']['scoped_watch'])

    def test_symlinked_directories_are_refused(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'real').mkdir()
            (root / 'link').symlink_to(root / 'real', target_is_directory=True)
            with self.assertRaises(ValueError):
                register_receipts(folder, root / 'link')

    def test_missing_registered_root_does_not_hide_healthy_services_but_active_roots_fail_closed(self):
        with TemporaryDirectory() as folder:
            root = Path(folder); registry = root / 'registry'; old = root / 'old'; good = root / 'good'
            old.mkdir(); good.mkdir(); register_receipts(old, registry); register_receipts(good, registry)
            old.rmdir()
            def inspect(path):
                return [{'receipt': str(Path(path) / '.mlx-agent-receipts/serve/1.json'), 'alive': False, 'argv_match': False}]
            result = discover_services(registry=registry, process_roots=[], inspect=inspect)
            self.assertEqual(len(result['services']), 1)
            self.assertEqual(result['errors'], [])
            self.assertEqual(len(discover_services([str(old)], registry=registry, process_roots=[], inspect=inspect)['errors']), 1)
            self.assertEqual(len(discover_services(registry=registry, process_roots=[str(old)], inspect=inspect)['errors']), 1)

    def test_duplicate_roots_are_inspected_once_and_ownership_is_preserved(self):
        with TemporaryDirectory() as folder:
            registry = Path(folder) / 'registry'
            register_receipts(folder, registry)
            calls = []
            def inspect(root):
                calls.append(root)
                return [{'receipt': str(Path(root) / '.mlx-agent-receipts/serve/9000.json'),
                         'port': 9000, 'pid': 42, 'alive': True, 'argv_match': True, 'jit': True, 'model_state': 'unloaded'}]
            result = discover_services([folder], registry=registry, process_roots=[folder], inspect=inspect)
            self.assertEqual(len(calls), 1)
            service = result['services'][0]
            self.assertEqual(service['receipts_dir'], str(Path(folder).resolve()))
            self.assertEqual(service['model_state'], 'unloaded')
            self.assertTrue(service['argv_match'])
            self.assertIn('service_id', service)

    def test_a_failed_source_does_not_erase_healthy_services(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            good, bad = root / 'good', root / 'bad'
            good.mkdir(); bad.mkdir()
            def inspect(path):
                if Path(path).name == 'bad':
                    raise PermissionError('unavailable')
                return [{'receipt': str(good / '.mlx-agent-receipts/serve/1.json'), 'alive': False, 'argv_match': False}]
            result = discover_services([str(bad), str(good)], registry=root / 'missing', process_roots=[], inspect=inspect)
            self.assertEqual(len(result['services']), 1)
            self.assertFalse(result['services'][0]['alive'])
            self.assertEqual(len(result['errors']), 1)

    def test_process_discovery_uses_only_current_users_gateway_config_path(self):
        path = '/models/service/.mlx-agent-receipts/serve/19080.jit-config.json'
        rows = f'42 {os.getuid()} python /engine/src/mlx_agent/jit_serve.py --config {path}\n'
        rows += f'43 {os.getuid()+1} python /engine/src/mlx_agent/jit_serve.py --config /other/.mlx-agent-receipts/serve/1.jit-config.json\n'
        rows += f'44 {os.getuid()} python random.py --config /ignored/.mlx-agent-receipts/serve/1.jit-config.json\n'
        self.assertEqual(live_receipt_roots(rows), ['/models/service'])

    def test_stale_registrations_above_max_roots_do_not_trigger_limit_error(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            registry = root / 'registry'
            registry.mkdir()
            live = []
            for index in range(MAX_ROOTS):
                item = root / f'live-{index:02d}'
                item.mkdir()
                live.append(str(item.resolve()))
                (registry / f'z-live-{index:02d}.json').write_text(json.dumps({
                    'schema_version': 1, 'receipts_dir': str(item),
                }))
            for index in range(15):
                stale = root / f'stale-{index:02d}'
                (registry / f'a-stale-{index:02d}.json').write_text(json.dumps({
                    'schema_version': 1, 'receipts_dir': str(stale),
                }))
            inspected = []
            result = discover_services(
                registry=registry,
                process_roots=[],
                inspect=lambda path: inspected.append(path) or [],
            )
            self.assertEqual(result['errors'], [])
            self.assertEqual(set(inspected), set(live))
            self.assertEqual(len(inspected), MAX_ROOTS)

    def test_more_than_max_roots_existing_directories_emits_limit_error_and_caps(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            registry = root / 'registry'
            for index in range(MAX_ROOTS + 3):
                item = root / f'live-{index:02d}'
                item.mkdir()
                register_receipts(item, registry)
            inspected = []
            result = discover_services(
                registry=registry,
                process_roots=[],
                inspect=lambda path: inspected.append(path) or [],
            )
            self.assertEqual(len(inspected), MAX_ROOTS)
            self.assertEqual(
                result['errors'],
                [{'source': str(registry), 'message': 'Service location limit reached.'}],
            )

    def test_exceeding_max_index_files_scan_bound_emits_limit_error(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            registry = root / 'registry'
            registry.mkdir()
            for index in range(MAX_INDEX_FILES + 2):
                stale = root / f'stale-{index:03d}'
                (registry / f'{index:04d}.json').write_text(json.dumps({
                    'schema_version': 1, 'receipts_dir': str(stale),
                }))
            result = discover_services(registry=registry, process_roots=[], inspect=lambda _: [])
            self.assertEqual(result['services'], [])
            self.assertEqual(
                result['errors'],
                [{'source': str(registry), 'message': 'Service location limit reached.'}],
            )

    def test_register_receipts_prunes_stale_registrations_and_preserves_live_and_unsafe(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            registry = root / 'registry'
            live_a = root / 'live-a'
            live_b = root / 'live-b'
            stale = root / 'stale'
            live_a.mkdir()
            live_b.mkdir()
            stale.mkdir()

            register_receipts(live_a, registry)
            register_receipts(stale, registry)
            stale_files = set(registry.glob('*.json'))
            stale.rmdir()

            corrupt = registry / 'corrupt.json'
            corrupt.write_text('{bad')
            link = registry / 'link.json'
            link.symlink_to(next(iter(stale_files)))

            register_receipts(live_b, registry)

            self.assertEqual(set(registered_roots(registry)), {str(live_a.resolve()), str(live_b.resolve())})
            # Stale regular registration was pruned; corrupt file and symlink were left untouched.
            self.assertTrue(corrupt.exists())
            self.assertTrue(link.is_symlink())
            remaining_records = [
                json.loads(item.read_text())['receipts_dir']
                for item in registry.glob('*.json')
                if not item.is_symlink() and item.name != 'corrupt.json'
            ]
            self.assertEqual(set(remaining_records), {str(live_a.resolve()), str(live_b.resolve())})

    def test_live_receipt_roots_discovers_task_serve_processes(self):
        uid = os.getuid()
        rows = (
            f"101 {uid} python3 /opt/mlx_agent/jit_serve.py --config /a/.mlx-agent-receipts/serve/x.jit-config.json\n"
            f"102 {uid} python3 /opt/mlx_agent/task_serve.py --config /b/.mlx-agent-receipts/serve/y.jit-config.json\n"
        )
        self.assertEqual(live_receipt_roots(process_rows=rows), ['/a', '/b'])

    def test_prune_stale_registrations_fsyncs_only_on_unlink_and_prunes_enotdir(self):
        import tempfile
        from unittest.mock import patch
        from mlx_agent.service_registry import _prune_stale_registrations, discover_services

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            registry = root / 'registry'
            live = root / 'live'
            replaced = root / 'replaced' / 'nested'
            live.mkdir()
            replaced.mkdir(parents=True)
            register_receipts(live, registry)
            register_receipts(replaced, registry)

            # No-op prune should not call fsync.
            with patch('mlx_agent.service_registry.os.fsync', wraps=os.fsync) as fsync_spy:
                _prune_stale_registrations(registry)
                self.assertEqual(fsync_spy.call_count, 0)

            # Replace ancestor directory with a regular file (ENOTDIR) -> pruned with fsync.
            replaced.rmdir()
            (root / 'replaced').rmdir()
            (root / 'replaced').write_text('now-a-file', encoding='utf-8')

            with patch('mlx_agent.service_registry.os.fsync', wraps=os.fsync) as fsync_spy:
                _prune_stale_registrations(registry)
                self.assertEqual(fsync_spy.call_count, 1)

            self.assertEqual(registered_roots(registry), [str(live.resolve())])

            # Symlinked registration root must still surface an error in discover_services.
            symlink_root = root / 'sym'
            target_dir = root / 'target'
            target_dir.mkdir()
            symlink_root.mkdir()
            register_receipts(symlink_root, registry)
            symlink_root.rmdir()
            symlink_root.symlink_to(target_dir, target_is_directory=True)
            result = discover_services(registry=registry, process_roots=[], inspect=lambda _r: [])
            self.assertTrue(any('refusing unsafe directory component' in err['message'] for err in result['errors']))
