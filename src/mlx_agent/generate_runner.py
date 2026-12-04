"""Run inside an image backend's environment: load one converted model, render one prompt to a PNG, print JSON."""

import argparse
import importlib
import json
import sys
import time
from pathlib import Path

if __package__:
    from .runner_model_cache import load_model
    from .task_progress import PROGRESS_NAME, TaskProgress
else:
    from runner_model_cache import load_model
    from task_progress import PROGRESS_NAME, TaskProgress


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--module", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--image", action="append", default=[])
    parser.add_argument("--task-progress", action="store_true", help=argparse.SUPPRESS)
    arguments = parser.parse_args(argv)

    port = importlib.import_module(arguments.module)
    options = {}
    if arguments.image:
        try:
            options["images"] = port.prepare_references(arguments.image)
        except ValueError as error:
            print(json.dumps({"error": "invalid_arguments", "detail": str(error)}), flush=True)
            return 3
    started = time.time()
    model = load_model(port.load, arguments.model)
    load_seconds = time.time() - started
    if arguments.task_progress and arguments.module == "mflux.mlx_agent_ports.qwen_image_21":
        options["progress"] = TaskProgress(Path(arguments.out).with_name(PROGRESS_NAME))
    result = port.generate(
        model, arguments.prompt, arguments.out, width=arguments.width, height=arguments.height,
        steps=arguments.steps, seed=arguments.seed, **options,
    )
    if arguments.image:
        result["images"] = arguments.image
    result["load_seconds"] = round(load_seconds, 3)
    print(json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
