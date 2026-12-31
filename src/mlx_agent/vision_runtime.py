"""Isolated MLX-VLM server with source-bound image feature reuse and model prompt layouts."""
import argparse
import hashlib
import importlib.metadata
import inspect
import json
import logging
import os
from pathlib import Path
import shutil
import sys

if __package__:
    from ._vision_cache import MAX_BYTES, MAX_ENTRIES
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from _vision_cache import MAX_BYTES, MAX_ENTRIES

VERSIONS = {"mlx": "0.32.4", "mlx-metal": "0.32.4", "mlx-lm": "0.32.2", "mlx-vlm": "0.8.0",
            "numpy": "2.5.3", "transformers": "5.25.0"}
UPSTREAM_SOURCES = {
    "server/generation.py": "b081479dff45da6bb36d7b3c07c15acf43f2f1fbbf76010c962d83f19381a740",
    "models/qwen3_vl/qwen3_vl.py": "40f3550f88a81090c29345c201b0c9cfc2c6e328b711f98fd496e3fe67389d66",
    "models/qwen3_vl/vision.py": "9885d83cf85e037a88f8364817007094a82b5941d49e909d2d9fe11b5e03bf6c",
    "models/qwen3_vl/processing_qwen3_vl.py": "bbd3c89872bef5741865ba8397aad184466cdf5a36d84c0b0a48cc5bb5f5fb5d",
    "models/qwen3_vl_moe/qwen3_vl_moe.py": "54829b31b7cea65716d4a6e0a69edcf9e0294feb7435f0ac17373e524c9b397c",
    "models/qwen3_vl_moe/vision.py": "592d63b17d2f9d0a15171de43c9aa79b1a2dab04678a2d0f5d58c69891e7461f",
}
MOONDREAM3_PROCESSOR_SOURCE = "models/moondream3/processing_moondream3.py"
# Moondream3 query layout from its config: the query prefix tokens, then the answer id that ends the prompt.
MOONDREAM3_QUERY = [1, 15381, 2]
MOONDREAM3_ANSWER = 3
MOONDREAM3_IMAGE_TOKENS = 729


def _environment(executable):
    resolved = shutil.which(executable)
    if resolved is None:
        return None, None
    entry = Path(resolved).absolute()
    python = entry.with_name("python")
    prefix = entry.parent.parent
    try:
        with entry.open("rb") as handle:
            shebang = handle.readline(4096)
            executable_path = os.fsencode(python)
            if shebang == b"#!/bin/sh\n":
                # pip uses a shell trampoline for paths with spaces or long shebangs.
                quoted_path = b'"' + executable_path + b'"' if b" " in executable_path else executable_path
                launcher_matches = (
                    handle.readline(4096) == b"'''exec' " + quoted_path + b' "$0" "$@"\n'
                    and handle.readline(4096) == b"' '''\n"
                )
            else:
                launcher_matches = shebang.strip() == b"#!" + executable_path
        sites = list((prefix/"lib").glob("python3.*/site-packages"))
        if (entry.name == "mlx_vlm.server" and python.is_file() and (prefix/"pyvenv.cfg").is_file()
                and launcher_matches and len(sites) == 1):
            return python, sites[0]
    except (OSError, UnicodeError):
        pass
    return None, None


def interpreter(executable):
    python, _ = _environment(executable)
    return str(python) if python is not None else None


def identity(executable):
    """Read installed metadata and source bytes without executing the backend."""
    python, site = _environment(executable)
    versions = dict.fromkeys(VERSIONS)
    runtime_sources = {}
    if site is not None:
        package = site / "mlx_vlm"
        try:
            for distribution in importlib.metadata.distributions(path=[str(site)]):
                name = (distribution.metadata.get("Name") or "").lower().replace("_", "-")
                if name in versions:
                    versions[name] = distribution.version
            runtime_sources = {name: hashlib.sha256((package / name).read_bytes()).hexdigest()
                               for name in UPSTREAM_SOURCES
                               if (package / name).is_file()}
        except (OSError, ValueError, UnicodeError):
            runtime_sources = {}
        processor = package / MOONDREAM3_PROCESSOR_SOURCE
        try:
            if processor.is_file():
                runtime_sources[MOONDREAM3_PROCESSOR_SOURCE] = hashlib.sha256(processor.read_bytes()).hexdigest()
        except (OSError, ValueError, UnicodeError):
            pass
    root = Path(__file__).resolve().parent
    facts = {"name": "vision-features-v1", "runtime_executable": str(executable),
             "runtime_python": str(python) if python is not None else None,
             "versions": versions, "runtime_sources": runtime_sources,
             "sources": {name: hashlib.sha256((root/name).read_bytes()).hexdigest()
                         for name in ("vision_runtime.py", "_vision_cache.py")},
             "max_bytes": MAX_BYTES, "max_entries": MAX_ENTRIES}
    facts["fingerprint"] = hashlib.sha256(json.dumps(facts, sort_keys=True).encode()).hexdigest()
    return facts


def available(evidence):
    sources = evidence["runtime_sources"]
    return bool(evidence["runtime_python"] and evidence["versions"] == VERSIONS
                and all(sources.get(name) == digest for name, digest in UPSTREAM_SOURCES.items()))


def moondream3_input_ids(tokenizer, prompt, image):
    """BOS, the image positions when there is an image, the query prefix, the question and the answer id."""
    return ([0] + [0] * (MOONDREAM3_IMAGE_TOKENS if image else 0) + MOONDREAM3_QUERY
            + list(tokenizer.encode(prompt, add_special_tokens=False)) + [MOONDREAM3_ANSWER])


def moondream3_rows(tokenizer, prompts, image):
    """Left-padded input id and attention mask rows in Moondream3's query layout."""
    rows = [moondream3_input_ids(tokenizer, text, image) for text in ([prompts] if isinstance(prompts, str) else prompts)]
    width = max(len(row) for row in rows)
    return ([[0] * (width - len(row)) + row for row in rows],
            [[0] * (width - len(row)) + [1] * len(row) for row in rows])


def moondream3_inputs(prepare):
    """Wrap MLX-VLM input preparation so text-only and image requests use Moondream3's query layout."""
    signature = inspect.signature(prepare)

    def prepare_inputs(processor, *args, **kwargs):
        inputs = prepare(processor, *args, **kwargs)
        module = sys.modules.get("mlx_vlm.models.moondream3.processing_moondream3")
        processor_type = getattr(module, "Moondream3Processor", None)
        if processor_type is None or not isinstance(processor, processor_type):
            return inputs
        arguments = signature.bind(processor, *args, **kwargs).arguments
        prompts, images = arguments.get("prompts"), arguments.get("images")
        if prompts is None:
            return inputs
        import mlx.core as mx
        image = images is not None and (not hasattr(images, "__len__") or len(images) > 0)
        ids, mask = moondream3_rows(getattr(processor, "tokenizer", processor), prompts, image)
        inputs["input_ids"] = mx.array(ids, dtype=getattr(inputs.get("input_ids"), "dtype", mx.int32))
        inputs["attention_mask"] = mx.array(mask, dtype=mx.int32)
        return inputs

    return prepare_inputs


def install_moondream3_query():
    """Bind every loaded and later MLX-VLM import of prepare_inputs to the Moondream3 layout; returns the undo."""
    from mlx_vlm import utils
    original = utils.prepare_inputs
    wrapped = moondream3_inputs(original)
    bound = [module for module in list(sys.modules.values())
             if getattr(module, "__name__", "").startswith("mlx_vlm") and getattr(module, "prepare_inputs", None) is original]
    for module in bound:
        module.prepare_inputs = wrapped

    def restore():
        for module in bound:
            module.prepare_inputs = original

    return restore


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--runtime-executable", required=True)
    parser.add_argument("--expected-vision-fingerprint", required=True)
    parser.add_argument("--feature-cache", action="store_true")
    parser.add_argument("--prompt-format", choices=("moondream3",))
    args, remaining = parser.parse_known_args(argv)
    evidence = identity(args.runtime_executable)
    if evidence["fingerprint"] != args.expected_vision_fingerprint:
        parser.error("Vision runtime source or dependencies changed; review a fresh serve preview.")
    from mlx_vlm import server
    from mlx_vlm.server import generation

    original = generation.load
    if args.feature_cache and sys.platform == "darwin" and available(evidence):
        if __package__:
            from ._vision_cache import apply
        else:
            from _vision_cache import apply

        def load(*load_args, **kwargs):
            model, processor = original(*load_args, **kwargs)
            adapter = kwargs.get("adapter_path", load_args[1] if len(load_args) > 1 else None)
            enabled = not adapter and apply(model)
            logging.getLogger(__name__).info("Vision feature cache: enabled=%s", enabled)
            return model, processor

        generation.load = load
    elif args.feature_cache:
        logging.getLogger(__name__).warning("Vision feature reuse unavailable; using native MLX-VLM.")
    restore = install_moondream3_query() if args.prompt_format == "moondream3" else None
    previous = sys.argv
    try:
        sys.argv = [previous[0]] + remaining
        server.main()
    finally:
        sys.argv = previous
        generation.load = original
        if restore is not None:
            restore()


if __name__ == "__main__":
    main()
