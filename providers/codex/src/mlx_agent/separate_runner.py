"""Run inside an audio backend's environment: split one mix into a stem and the rest, print JSON."""

import argparse
import importlib
import inspect
import json
import sys
import time

if __package__:
    from .runner_model_cache import load_model
else:
    from runner_model_cache import load_model


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("module", "model", "audio", "out"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--rest", default=None)
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--anchors", default=None, type=json.loads)
    parser.add_argument("--skip-stem", action="store_true")
    arguments = parser.parse_args(argv)
    if arguments.skip_stem and arguments.rest is None:
        raise ValueError("--skip-stem requires --rest.")
    port = importlib.import_module(arguments.module)
    started = time.monotonic()
    model = load_model(port.load, arguments.model)
    loaded = time.monotonic()
    options = {}
    if arguments.prompt is not None:
        options["prompt"] = arguments.prompt
    if arguments.anchors is not None:
        options["anchors"] = arguments.anchors
    if arguments.skip_stem:
        params = inspect.signature(port.generate).parameters
        if "skip_stem" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            options["skip_stem"] = True
    result = port.generate(model, arguments.audio, arguments.out, arguments.rest, **options)
    result["load_seconds"] = round(loaded - started, 3)
    result["seconds"] = round(time.monotonic() - started, 3)
    print(json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
