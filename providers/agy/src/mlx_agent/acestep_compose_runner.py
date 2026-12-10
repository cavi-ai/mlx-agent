"""Run inside the isolated ACE-Step backend: format a caption and lyrics with the ACE-Step planner, print JSON.

The planner loads from a private folder of links to its files; the network is closed.
"""

import argparse
import atexit
import json
import os
from pathlib import Path
import socket
import tempfile
import time

if __package__:
    from . import runner_model_cache
    from .acestep_runner import link_folder, offline, planned
else:
    import runner_model_cache
    from acestep_runner import link_folder, offline, planned


class _ComposeBundle:
    def __init__(self, planner, checkpoints, staging, persistent):
        self.planner = planner
        self.checkpoints = checkpoints
        self.directory = staging.name
        self._staging = staging
        self.persistent = persistent

    def cleanup(self):
        if not self.persistent and self._staging is not None:
            self._staging.cleanup()
            self._staging = None


def _load_compose_bundle(planner_path_str):
    from acestep.llm_inference import LLMHandler

    planner_path = Path(planner_path_str)
    persistent = runner_model_cache.enabled()
    staging = tempfile.TemporaryDirectory(prefix="mlx-agent-acestep-")
    try:
        checkpoints = Path(staging.name) / "checkpoints"
        checkpoints.mkdir()
        link_folder(planner_path, checkpoints / planner_path.name)
        os.environ.update(ACESTEP_CHECKPOINTS_DIR=str(checkpoints), ACESTEP_PROJECT_ROOT=staging.name)
        planner = LLMHandler()
        status, ok = planner.initialize(checkpoint_dir=str(checkpoints), lm_model_path=planner_path.name,
                                        backend="mlx", device="mps")
        if not ok:
            raise RuntimeError("The ACE-Step planner did not load: {0}".format(status))
    except BaseException:
        staging.cleanup()
        raise
    if persistent:
        atexit.register(staging.cleanup)
    return _ComposeBundle(planner, checkpoints, staging, persistent)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("planner", "caption", "lyrics"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--temperature", type=float, required=True)
    parser.add_argument("--bpm", type=int)
    parser.add_argument("--duration", type=int)
    parser.add_argument("--key")
    parser.add_argument("--time-signature", type=int)
    parser.add_argument("--language")
    args = parser.parse_args(argv)
    planner_path = Path(args.planner)
    socket.socket.connect = offline
    socket.create_connection = offline
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
    from acestep.inference import format_sample

    # The planner's decoding is bound to every value given; it chooses the rest.
    bound = {"bpm": args.bpm, "duration": args.duration, "keyscale": args.key,
             "timesignature": str(args.time_signature) if args.time_signature else None, "language": args.language}
    started = time.perf_counter()
    bundle = runner_model_cache.load_model(_load_compose_bundle, str(planner_path))
    try:
        os.environ.update(ACESTEP_CHECKPOINTS_DIR=str(bundle.checkpoints), ACESTEP_PROJECT_ROOT=bundle.directory)
        load_seconds = time.perf_counter() - started
        started = time.perf_counter()
        result = format_sample(bundle.planner, args.caption, args.lyrics,
                               user_metadata={name: value for name, value in bound.items() if value is not None} or None,
                               temperature=args.temperature)
        seconds = time.perf_counter() - started
    finally:
        bundle.cleanup()
    if not result.success:
        raise RuntimeError("The ACE-Step planner returned no plan: {0}".format(result.error or result.status_message))
    metadata = {"bpm": result.bpm, "keyscale": result.keyscale, "duration": result.duration,
                "timesignature": result.timesignature, "language": result.language}
    print(json.dumps(dict(planned(metadata, result.caption, True), lyrics=result.lyrics, seconds=seconds,
                          load_seconds=load_seconds)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
