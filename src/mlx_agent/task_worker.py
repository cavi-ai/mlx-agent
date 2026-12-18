"""Internal process entry points for the engine-owned inference lifecycle."""

import argparse
from pathlib import Path

from .inference_runner import TaskExecutionInterrupted, task_execution_termination
from .task_runtime import execute, supervise


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--role", choices=("supervisor", "execute"), required=True)
    parser.add_argument("--id", required=True)
    parser.add_argument("--state-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.role == "supervisor":
        return supervise(args.id, args.state_dir)
    try:
        with task_execution_termination():
            return execute(args.id, args.state_dir)
    except TaskExecutionInterrupted:
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
