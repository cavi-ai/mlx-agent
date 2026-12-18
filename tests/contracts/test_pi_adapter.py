import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from mlx_agent.installer import Installer
from mlx_agent.providers import ProviderRegistry, detect_providers


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = Path("extensions/mlx-agent")
MODEL = "pi-smoke-chat"
SMOKE_KEY = "!synthetic-pi-smoke-key"


class PiAdapterTests(unittest.TestCase):
    def test_registry_uses_the_pi_profile_override_and_project_extension_root(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            registry = ProviderRegistry(ROOT / "plugin.json", home=root / "home")
            default = registry.definitions()["pi"]
            self.assertEqual(root / "home/.pi/agent" / PACKAGE, default.user_root)
            self.assertEqual(Path(".pi") / PACKAGE, default.project_root)
            self.assertEqual(("pi",), default.detect_commands)
            self.assertEqual(("provider", ""), (default.invocation_kind, default.invocation_prefix))

            custom = ProviderRegistry(ROOT / "plugin.json", home=root / "home", pi_agent_dir=root / "profile")
            self.assertEqual(root / "profile" / PACKAGE, custom.definitions()["pi"].user_root)
            self.assertEqual(default.project_root, custom.definitions()["pi"].project_root)

    def test_installer_owns_the_extension_and_runtime_in_both_scopes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            project = root / "project"
            project.mkdir()
            profile = root / "profile"
            registry = ProviderRegistry(ROOT / "plugin.json", home=root / "home", pi_agent_dir=profile)
            installer = Installer(registry, project_root=project)
            for scope, config in (("user", profile), ("project", project / ".pi")):
                with self.subTest(scope=scope):
                    config.mkdir(parents=True)
                    settings = config / "settings.json"
                    settings.write_text('{"quietStartup":true}\n', encoding="utf-8")
                    package = config / PACKAGE
                    plan = installer.plan("install", ["pi"], scope, project)
                    self.assertEqual("applied", installer.execute(plan, plan.preview["preview_hash"]).status)
                    self.assertEqual((ROOT / "providers/pi/index.ts").read_bytes(), (package / "index.ts").read_bytes())
                    self.assertTrue((package / "src/mlx_agent/opencode_provider.py").is_file())
                    self.assertEqual([], list(config.glob("skills/**/SKILL.md")))

                    update = installer.plan("update", ["pi"], scope, project)
                    self.assertEqual("noop", installer.execute(update, update.preview["preview_hash"]).status)
                    remove = installer.plan("uninstall", ["pi"], scope, project)
                    self.assertEqual("rolled_back", installer.execute(remove, remove.preview["preview_hash"]).status)
                    self.assertEqual([], [path for path in package.rglob("*") if path.is_file()])
                    self.assertEqual('{"quietStartup":true}\n', settings.read_text(encoding="utf-8"))


@unittest.skipUnless(os.environ.get("MLX_AGENT_PI_SMOKE") == "1", "requires opt-in and an installed Pi CLI")
class PiNativeSmokeTests(unittest.TestCase):
    def test_pi_can_select_mlx_agent_without_skills_in_each_scope(self):
        pi = shutil.which("pi")
        self.assertIsNotNone(pi, "Pi smoke requires the installed pi CLI on PATH")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            home = root / "home"
            project = root / "project"
            profile = root / "profile"
            home.mkdir()
            project.mkdir()
            # Keep Pi's secondary ~/.agents search and all credentials outside this run.
            env = {"PATH": os.environ["PATH"], "HOME": str(home), "PI_CODING_AGENT_DIR": str(profile), "PI_OFFLINE": "1"}
            registry = ProviderRegistry(ROOT / "plugin.json", home=home, pi_agent_dir=profile)
            detection = detect_providers([registry.definitions()["pi"]], env)[0]
            self.assertEqual("native-visible", detection.state, detection)
            print(f"Pi CLI {detection.version}", flush=True)
            with ThreadingHTTPServer(("127.0.0.1", 0), SmokeFrontDoor) as server:
                worker = threading.Thread(target=server.serve_forever, daemon=True)
                worker.start()
                try:
                    env["MLX_AGENT_FRONT_DOOR_URL"] = f"http://127.0.0.1:{server.server_port}/v1"
                    env["MLX_AGENT_FRONT_DOOR_KEY"] = SMOKE_KEY
                    self._verify_scopes(pi, project, env)
                finally:
                    server.shutdown()
                    worker.join(timeout=5)

    def _verify_scopes(self, pi, project, env):
        for scope in ("user", "project"):
            with self.subTest(scope=scope):
                self._apply("install", scope, "applied", project, env)
                listing = self._run_pi(pi, project, env, ["--list-models", "mlx-agent"])
                self.assertRegex(listing, rf"(?m)^mlx-agent\s+{MODEL}\s")
                response = self._run_pi(pi, project, env, [
                    "--provider", "mlx-agent", "--model", MODEL, "--no-tools", "--mode", "json",
                    "-p", "Reply with the smoke marker.",
                ])
                events = [json.loads(line) for line in response.splitlines() if line.startswith("{")]
                assistant_text = [part["text"] for event in events if event.get("type") == "message_end"
                                  for part in event["message"]["content"]
                                  if part.get("type") == "text" and event["message"]["role"] == "assistant"]
                self.assertEqual(["pi-provider-smoke-ok"], assistant_text)
                self.assertNotIn(SMOKE_KEY, response)
                self._apply("uninstall", scope, "rolled_back", project, env)
                self.assertNotIn(MODEL, self._run_pi(pi, project, env, ["--list-models", "mlx-agent"]))
                print(f"Pi {scope} scope: selected mlx-agent/{MODEL}, streamed chat, and verified removal", flush=True)

    def _apply(self, action, scope, expected_status, project, env):
        argv = [sys.executable, str(ROOT / "scripts/mlx-agent"), action, "pi", "--scope", scope, "--json"]
        preview = subprocess.run(argv + ["--dry-run"], cwd=project, env=env, text=True, capture_output=True, timeout=30)
        self.assertEqual(0, preview.returncode, preview.stdout + preview.stderr)
        preview_hash = json.loads(preview.stdout)["data"]["preview"]["preview_hash"]
        receipt = subprocess.run(
            argv + ["--confirm", "--preview-hash", preview_hash],
            cwd=project, env=env, text=True, capture_output=True, timeout=30,
        )
        self.assertEqual(0, receipt.returncode, receipt.stdout + receipt.stderr)
        self.assertEqual(expected_status, json.loads(receipt.stdout)["data"]["result"]["status"])

    def _run_pi(self, pi, project, env, arguments):
        argv = [pi, "--no-session", "--no-skills", "--no-context-files", "--approve", *arguments]
        result = subprocess.run(argv, cwd=project, env=env, stdin=subprocess.DEVNULL, text=True, capture_output=True, timeout=35)
        print(result.stdout, end="")
        print(result.stderr, end="", file=sys.stderr)
        self.assertEqual(0, result.returncode, result.stderr)
        return result.stdout

class SmokeFrontDoor(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/v1/models" or self.headers.get("Authorization") != f"Bearer {SMOKE_KEY}":
            self.send_error(401)
            return
        body = json.dumps({"object": "list", "data": [{"object": "model", "owned_by": "mlx-agent", "id": MODEL}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path != "/v1/chat/completions" or self.headers.get("Authorization") != f"Bearer {SMOKE_KEY}":
            self.send_error(401)
            return
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if payload.get("model") != MODEL or payload.get("stream") is not True:
            self.send_error(400)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for delta, reason in (({"role": "assistant", "content": "pi-provider-smoke-ok"}, None), ({}, "stop")):
            chunk = {"id": "smoke", "object": "chat.completion.chunk", "created": 0, "model": MODEL,
                     "choices": [{"index": 0, "delta": delta, "finish_reason": reason}]}
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")
