"""Record the actual trainer exit without inferring success from a folder."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlx_agent.atomicio import write_text_atomic

TRAINING_TIMEOUT_SECONDS = 86400


def training_command_matches(receipt, command):
    from .serve import _argv_matches

    if not command:
        return False
    if receipt.get("runner") == "training_runner":
        result_path = receipt.get("result_path")
        if not result_path or f"training_runner.py --result {result_path} --start-fd " not in command:
            return False
    base = receipt.get("base_identity")
    model = (base.get("path") if isinstance(base, dict) else None) or receipt["repo"]
    return _argv_matches({"argv": receipt["argv"], "path": model}, command, require_port=False)


def launch_training(receipt, root, filename, spawn, write_receipt, compute_lease):
    """Publish ownership and the receipt before allowing a native trainer to run."""
    def publish(pid):
        receipt["pid"] = pid
        if compute_lease is not None:
            compute_lease.handoff(pid, process_group=True)
        if write_receipt(root, receipt, filename) is False:
            raise OSError("Training receipt could not be committed.")

    if spawn is not None:
        publish(spawn(receipt["argv"], receipt["log_path"]))
    else:
        from mlx_agent.serve import _default_spawn
        # A closed pipe without a byte means launch failed or the parent died.
        read_fd, write_fd = os.pipe()
        try:
            argv = [sys.executable, str(Path(__file__).resolve()), "--result", receipt["result_path"],
                    "--start-fd", str(read_fd), "--", *receipt["argv"]]
            try:
                pid = _default_spawn(argv, receipt["log_path"], pass_fds=(read_fd,))
            finally:
                os.close(read_fd)
            publish(pid)
            os.write(write_fd, b"1")
        finally:
            os.close(write_fd)
    return {"status": "started", "receipt": receipt, "receipt_path": str((root / filename).absolute())}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--start-fd", type=int)
    parser.add_argument("--timeout", type=float, default=TRAINING_TIMEOUT_SECONDS)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    arguments = parser.parse_args(argv)
    command = arguments.command[1:] if arguments.command[:1] == ["--"] else arguments.command
    if not command:
        parser.error("training command is required")
    if arguments.start_fd is not None:
        with os.fdopen(arguments.start_fd, "rb", buffering=0) as gate:
            if gate.read(1) != b"1":
                return 125
    try:
        code = subprocess.run(command, timeout=arguments.timeout).returncode
        result = {"schema_version": "training-exit/1", "exit_code": code}
    except subprocess.TimeoutExpired:
        code = 124
        result = {
            "schema_version": "training-exit/1",
            "exit_code": code,
            "error": "training command timed out after {0}s".format(arguments.timeout),
        }
    except OSError as error:
        code = 127
        result = {"schema_version": "training-exit/1", "exit_code": code, "error": str(error)}
    write_text_atomic(arguments.result, json.dumps(result))
    return code

if __name__ == "__main__":
    raise SystemExit(main())
