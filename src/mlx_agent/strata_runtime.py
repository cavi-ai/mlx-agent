"""Optional Strata serving for explicitly prepared local GGUF profiles."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import re
import runpy
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path

ENGINE_REVISION = "94817fd011fb90d49a66d68c802a8d80bfe2d859"
HTTP_REVISION = "296b59d2f73c8f04a805df29c2fa97655adace78"
_PREVIOUS_REVISIONS = ("ac0523f51c9935805904de889747d2b4ce011516", "a0116b2782a5b82622358c04a06496485d12b2d6")
_METAL_BUILD = "0.1.94"
MODEL_MARKER = "strata-model.json"
INSTALL_MARKER = "installed.json"
_FIRST = re.compile(r"Qwen3\.8-Flash-Next-GSQ-RCO-(Q2_0|IQ3_S)-00001-of-00002\.gguf")
# Names, shapes, BF16 dtypes and byte sizes of the supported 31-tensor head.
_MTP_LAYOUT = "c533cc874cc6c8723eeaa55a615de1c5703b1f6639f455455c9eaa04b3590783"
# GGUF block layouts implemented by the pinned engine. No tensor data is loaded here.
_BLOCKS = {0: (1, 4), 1: (1, 2), 30: (1, 2), 2: (32, 18), 6: (32, 22), 8: (32, 34),
           11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210),
           20: (32, 18), 23: (256, 136), 42: (64, 18), 16: (256, 66), 17: (256, 74),
           18: (256, 98), 21: (256, 110), 22: (256, 82), 29: (256, 56)}


class StrataError(RuntimeError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code
        self.remediation = "Install Strata Terminal and its Metal engine, then select a prepared local GGUF profile."


def runtime_root():
    return Path(os.environ.get("MLX_AGENT_STRATA_ROOT", Path.home() / ".cache/mlx-agent/strata")).expanduser().absolute()


def engine_launcher(root):
    root = Path(root).absolute()
    program = "import sys; sys.path.insert(0, " + repr(str(root / "engine")) + "); from strata_mlx.serve import main; main()"
    return "#!/bin/sh\nexec " + shlex.quote(str(root / "engine/.venv/bin/python")) + " -c " + shlex.quote(program) + ' "$@"\n'


def _json(path):
    if path.is_symlink() or path.stat().st_size > 1024 * 1024:
        raise ValueError("Unsafe or oversized metadata file")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Metadata must be an object")
    return value


def source_digest(root):
    root = Path(root)
    digest = hashlib.sha256()
    paths = []
    for folder in ("engine/strata_mlx", "http/serve", "http/tools"):
        directory = root / folder
        if directory.is_symlink():
            raise ValueError("Runtime source directories must not be links")
        paths.extend(directory.rglob("*.py"))
    paths.append(root / "engine/uv.lock")
    paths.append(root / "strata-mlx")
    for path in sorted(paths):
        if not path.exists():
            continue
        if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
            raise ValueError("Runtime source must remain inside its installation")
        digest.update(str(path.relative_to(root)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _metal_fingerprint(root, exe):
    if not exe.is_absolute() or not exe.is_file() or not os.access(exe, os.X_OK):
        raise ValueError("The verified Strata Metal executable is unavailable.")
    manifest = exe.with_name("engine-component.json")
    digest = hashlib.sha256()
    digest.update(str(exe).encode())
    digest.update(manifest.read_bytes())
    sources = [root / "bin/strata", root / "strata.py", root / "VERSION"]
    for name in ("serve", "strata_control", "tools", "third_party"):
        sources.extend((root / name).rglob("*.py"))
    for path in sorted(sources):
        digest.update(str(path.relative_to(root)).encode() + b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _metal_runtime(root, expected_fingerprint, reviewed_engine):
    python = root / "python/bin/python3"
    if expected_fingerprint is not None:
        try:
            matches = reviewed_engine is not None and _metal_fingerprint(root, Path(reviewed_engine)) == expected_fingerprint
        except (OSError, ValueError):
            matches = False
        if not matches:
            raise StrataError("preview_stale", "The Strata runtime changed after the serving preview.")
    if ((root / "VERSION").read_text().strip() != _METAL_BUILD
            or not os.access(python, os.X_OK) or not os.access(root / "bin/strata", os.X_OK)
            or not all((root / name).is_file() for name in ("strata.py", "serve/server.py", "tools/iq_pack.py", "tools/mtp_pack.py"))):
        raise ValueError("Strata Terminal must provide Control build " + _METAL_BUILD + ".")
    result = subprocess.run(
        [str(python), "-E", "-s", "-B", str(root / "strata.py"), "components", "engine", "--full", "--output", "json"],
        env={**os.environ, "STRATA_NO_ACQUIRE": "1"},
        stdin=subprocess.DEVNULL, capture_output=True, check=True, text=True, timeout=20,
    )
    report = json.loads(result.stdout)
    engine = report.get("engine") if isinstance(report, dict) else None
    if (not isinstance(engine, dict) or report.get("ok") is not True or report.get("usable") is not True
            or engine.get("signed") is not True
            or engine.get("version") != _METAL_BUILD or engine.get("platform") != "macos-arm64"
            or engine.get("backend") != "metal"):
        raise ValueError("Install the signed Strata Metal engine build " + _METAL_BUILD + ".")
    exe = Path(engine["exe"])
    return {"root": str(root), "python": str(python), "engine": str(exe),
            "fingerprint": _metal_fingerprint(root, exe), "metal": True}


def _terminal_root():
    for executable in (shutil.which("strata"), Path.home() / ".local/bin/strata"):
        if not executable or not Path(executable).is_file():
            continue
        launcher = Path(executable).resolve()
        root = launcher.parent.parent
        if (launcher == root / "bin/strata" and (root / "VERSION").is_file()
                and (root / "strata.py").is_file() and (root / "python/bin/python3").is_file()):
            return root
    return None


def installed_runtime(root=None, *, expected_fingerprint=None, reviewed_engine=None):
    try:
        if root is None and "MLX_AGENT_STRATA_ROOT" not in os.environ:
            root = _terminal_root()
        root = Path(root).absolute() if root is not None else runtime_root()
        if (root / "VERSION").is_file():
            return _metal_runtime(root, expected_fingerprint, reviewed_engine)
        marker = _json(root / INSTALL_MARKER)
        python = root / "engine/.venv/bin/python"
        engine = root / "strata-mlx"
        required = (root / "engine/strata_mlx/serve.py", root / "http/serve/server.py", root / "http/tools/strata_tokenizer.py")
        if ((marker.get("engine_revision"), marker.get("http_revision")) not in
                ((ENGINE_REVISION, HTTP_REVISION), _PREVIOUS_REVISIONS)
                or not python.is_file() or not engine.is_file() or engine.is_symlink() or not os.access(engine, os.X_OK)
                or engine.read_text() != engine_launcher(root) or not all(p.is_file() for p in required)
                or marker.get("source_sha256") != source_digest(root)):
            raise ValueError("Missing, modified or incompatible Strata installation")
        return {"root": str(root.absolute()), "python": str(python.absolute()), "engine": str(engine.absolute()),
                "fingerprint": marker["source_sha256"], "engine_revision": marker["engine_revision"],
                "http_revision": marker["http_revision"]}
    except subprocess.SubprocessError as error:
        raise StrataError("strata_not_installed", "Could not verify the installed Strata Metal engine.") from error
    except (OSError, ValueError, TypeError, KeyError) as error:
        raise StrataError("strata_not_installed", str(error)) from error


def _local(root, name, directory=False):
    if not isinstance(name, str) or not name or Path(name).is_absolute() or any(p in ("", ".", "..") for p in name.split("/")):
        raise ValueError("Profile paths must be relative and remain inside the model directory")
    path = root / name
    for parent in (path, *path.parents):
        if parent == root:
            break
        if parent.is_symlink():
            raise ValueError("Profile paths must not contain symbolic links")
    if not path.resolve().is_relative_to(root.resolve()) or not (path.is_dir() if directory else path.is_file()):
        raise FileNotFoundError("Missing profile asset: " + name)
    return path


def file_identity(path):
    stat = path.stat()
    with path.open("rb") as handle:
        header = hashlib.sha256(handle.read(8 << 20)).hexdigest()
    return {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns, "device": stat.st_dev, "inode": stat.st_ino, "header_sha256": header}


def _mtp_parameter_bytes(tensors, metadata):
    """Final float16/4-bit storage in both supported native loaders; unknown layouts stay raw."""
    if not isinstance(metadata, dict):
        return None
    dimensions = {"embedding_length": 2560, "expert_count": 512,
                  "expert_feed_forward_length": 640, "hyper_connection.count": 4}
    if any(type(metadata.get("qwen4exp." + key)) is not int
           or metadata["qwen4exp." + key] != value for key, value in dimensions.items()):
        return None
    if not isinstance(tensors, list) or len(tensors) != 31:
        return None
    layout = []
    for tensor in tensors:
        if not isinstance(tensor, dict):
            return None
        shape = tensor.get("shape")
        if (not isinstance(tensor.get("name"), str) or tensor.get("dtype") != "BF16"
                or not isinstance(shape, list) or not 1 <= len(shape) <= 3
                or any(type(n) is not int or n <= 0 for n in shape)
                or type(tensor.get("bytes")) is not int or tensor["bytes"] != math.prod(shape) * 2):
            return None
        if ".mlp.experts." in tensor["name"]:
            if len(shape) != 3 or shape[-1] % 64 or (tensor["name"].endswith("gate_up_proj") and shape[1] % 2):
                return None
        layout.append({key: tensor[key] for key in ("name", "dtype", "shape", "bytes")})
    if len({item["name"] for item in layout}) != 31:
        return None
    encoded = json.dumps(sorted(layout, key=lambda item: item["name"]), sort_keys=True, separators=(",", ":"))
    if hashlib.sha256(encoded.encode()).hexdigest() != _MTP_LAYOUT:
        return None
    total = 0
    for tensor in layout:
        if ".mlp.experts." in tensor["name"]:
            count = math.prod(tensor["shape"])
            # Four-bit weights, plus one float16 scale and bias per group of 64.
            total += count // 8 * 4 + count // 64 * 4
        else:
            total += tensor["bytes"]
    return total


def _mtp_savings(model, speculation):
    raw, packed = model.get("mtp_bytes", 0), model.get("mtp_parameter_bytes")
    if speculation and type(raw) is int and type(packed) is int and 0 < packed <= raw:
        return raw - packed
    return 0


def read_model(path):
    root = Path(path).expanduser().absolute()
    try:
        if root.is_symlink():
            raise ValueError("The model profile directory must not be a symbolic link")
        config = _json(root / "config.json")
        if config.get("serving_runtime") != "strata" or config.get("model_type") != "qwen4_exp":
            raise StrataError("strata_model_required", "Strata requires a prepared Qwen3.8-Flash-Next GGUF profile; MLX VQ weights are not supported.")
        profile = _json(root / MODEL_MARKER)
        if set(profile) != {"schema_version", "gguf", "mtp"} or type(profile["schema_version"]) is not int or profile["schema_version"] != 1:
            raise ValueError("Unsupported Strata model profile")
        first = _local(root, profile["gguf"])
        if not _FIRST.fullmatch(first.name):
            raise ValueError("Only the tested Q2_0 and IQ3_S Qwen3.8-Flash-Next GGUF pairs are supported")
        second = _local(root, str(first.relative_to(root)).replace("00001-of-00002", "00002-of-00002"))
        from mlx_agent.gguf import read_gguf_header
        for index, weight in enumerate((first, second)):
            header = read_gguf_header(weight)
            if index == 0:
                text_metadata = header["metadata"]
            architecture = header["metadata"].get("general.architecture")
            if architecture != "qwen4exp" and not (index == 1 and architecture is None and header["tensor_count"] == 1):
                raise ValueError("GGUF architecture is not Qwen3.8-Flash-Next")
        assets = [root / "config.json", root / MODEL_MARKER, first, second]
        tokenizer = _local(root, "tokenizer", directory=True)
        for name in ("vocab.json", "merges.txt", "token_type.json", "chat_template.jinja"):
            assets.append(_local(root, "tokenizer/" + name))
        mtp = None
        mtp_bytes = 0
        mtp_parameter_bytes = 0
        if profile["mtp"] is not None:
            mtp = _local(root, profile["mtp"], directory=True)
            manifest_path = _local(root, str(mtp.relative_to(root) / "mtp-manifest.json"))
            if manifest_path.stat().st_size > 1024 * 1024:
                raise ValueError("Oversized MTP manifest")
            tensors = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not isinstance(tensors, list) or len(tensors) != 31:
                raise ValueError("A complete, verified MTP head is required")
            assets.append(mtp / "mtp-manifest.json")
            for tensor in tensors:
                if not isinstance(tensor, dict) or not re.fullmatch(r"[0-9a-f]{64}", str(tensor.get("sha256", ""))):
                    raise ValueError("MTP tensor verification metadata is missing")
                location = _local(root, str(mtp.relative_to(root) / tensor["file"]))
                if location.stat().st_size != tensor["bytes"]:
                    raise ValueError("MTP tensor size changed")
                mtp_bytes += location.stat().st_size
                assets.append(location)
            mtp_parameter_bytes = _mtp_parameter_bytes(tensors, text_metadata) or mtp_bytes
        identities = {str(asset.relative_to(root)): file_identity(asset) for asset in assets}
        fingerprint = hashlib.sha256(json.dumps(identities, sort_keys=True).encode()).hexdigest()
        # The second shard is the on-disk n-gram lookup table, not resident
        # weights. Bound dense expansion by 20%, retain the full MTP file
        # sizes, and reserve the pinned engine's 5 GB working allowance plus
        # its 30 KB/token float16 cache allowance at the configured capacity.
        memory_estimate = math.ceil(first.stat().st_size * 1.2 + mtp_bytes + 5e9 + 131072 * 30000)
        return {"root": str(root), "gguf": str(first), "ple_gguf": str(second),
                "tokenizer": str(tokenizer), "mtp": str(mtp) if mtp else None,
                "quantization": "GSQ-RCO " + _FIRST.fullmatch(first.name).group(1),
                "mtp_bytes": mtp_bytes,
                "mtp_parameter_bytes": mtp_parameter_bytes,
                "fingerprint": fingerprint, "weight_bytes": first.stat().st_size + second.stat().st_size,
                "memory_estimate_bytes": memory_estimate}
    except StrataError:
        raise
    except FileNotFoundError as error:
        raise StrataError("strata_model_incomplete", str(error)) from error
    except (OSError, ValueError, TypeError, KeyError) as error:
        raise StrataError("strata_model_invalid", str(error)) from error


def _validate_context(context_tokens):
    if type(context_tokens) is not int or not 512 <= context_tokens <= 131072:
        raise StrataError("invalid_arguments", "Strata context must be an integer from 512 to 131072 tokens.")


def memory_estimate(model, expert_memory_gb=None, context_tokens=131072, speculation=False):
    """Conservative resident estimate for the reviewed paging budget and context."""
    _validate_context(context_tokens)
    if expert_memory_gb is None:
        unused_draft = 0 if speculation else model.get("mtp_bytes", 0)
        return model["memory_estimate_bytes"] - unused_draft - 131072 * 30000 + context_tokens * 30000
    if (type(expert_memory_gb) not in (int, float) or not math.isfinite(expert_memory_gb)
            or not 0.5 <= expert_memory_gb <= 64):
        raise StrataError("invalid_arguments", "Expert memory must be a finite number from 0.5 to 64 GB.")
    fixed, experts = _memory_parts(model, context_tokens, speculation)
    steady = fixed - _mtp_savings(model, speculation) + min(experts, expert_memory_gb * 1e9)
    return math.ceil(max(steady, fixed + min(experts, 500_000_000)))


def _memory_parts(model, context_tokens, speculation):
    from mlx_agent.gguf import GGUFError, read_gguf_header
    try:
        header = read_gguf_header(model["gguf"], include_tensors=True)
        experts = dense = floats = 0
        file_bytes = Path(model["gguf"]).stat().st_size
        for tensor in header["tensors"]:
            block, size = _BLOCKS[tensor["type"]]
            count = math.prod(tensor["shape"])
            byte_count = count // block * size
            if count % block or header["tensor_data_offset"] + tensor["offset"] + byte_count > file_bytes:
                raise ValueError("Tensor data exceeds its GGUF file")
            if tensor["name"].endswith("_exps.weight"):
                experts += byte_count
            else:
                dense += byte_count
                if tensor["type"] == 14 and tensor["name"] != "output.weight":
                    floats += count * 2
        if not experts or not dense:
            raise ValueError("Expert and dense tensor sizes are required")
        mtp_bytes = model.get("mtp_bytes", 0) if speculation else 0
        # Count dense expansion, Q6_K prompt copies, full draft files, runtime
        # working memory and context cache. The n-gram companion remains on disk.
        return math.ceil(dense * 2 + floats + mtp_bytes + 5e9 + context_tokens * 30000), experts
    except (GGUFError, OSError, ValueError, KeyError) as error:
        raise StrataError("strata_memory_unknown", "Cannot estimate paged Strata memory: " + str(error)) from error


def memory_growth_allowance(model, context_tokens=131072, cache_capacity_gb=None, speculation=False):
    """Reserve runtime, context and expert-cache capacity not measured in the worker."""
    _validate_context(context_tokens)
    if cache_capacity_gb is not None and (type(cache_capacity_gb) not in (int,float)
            or not math.isfinite(cache_capacity_gb) or not 0 <= cache_capacity_gb <= 64):
        raise StrataError('invalid_arguments','Invalid expert-cache growth allowance.')
    _, experts = _memory_parts(model,context_tokens,speculation)
    growth = experts if cache_capacity_gb is None else min(experts,cache_capacity_gb*1e9)
    return math.ceil(5e9 + context_tokens*30000 + growth)


def memory_allocation(model, budget_gb, context_tokens=131072, speculation=False):
    """Resolve an estimated total allowance without changing native expert selection."""
    if type(budget_gb) not in (int, float) or not math.isfinite(budget_gb) or not 1 <= budget_gb <= 1024:
        raise StrataError("invalid_arguments", "Model memory budget must be a finite value from 1 to 1024 GB.")
    _validate_context(context_tokens)
    fixed, experts = _memory_parts(model, context_tokens, speculation)
    whole = fixed + experts
    budget = math.floor(budget_gb * 1e9)
    if whole <= budget:
        cap, estimate, mode = None, whole, "resident"
    else:
        # Native paging loads the head before populating the expert cache. Keep
        # the raw startup floor and resident threshold, then size the paged
        # cache beside the packed head. The 5 GB working allowance is retained.
        startup_floor = fixed + min(experts, 500_000_000)
        if budget < startup_floor:
            raise StrataError("memory_budget_too_small", "Model memory budget cannot hold fixed weights, context and the minimum expert cache.")
        fixed -= _mtp_savings(model, speculation)
        remaining = budget - fixed
        # Round down before converting to native decimal GB; never overspend on rounding.
        cap = max(.5, min(64, remaining // 1_000_000 / 1000))
        estimate, mode = math.ceil(max(fixed + min(experts, cap * 1e9), startup_floor)), "paged"
    return {"budget_bytes": budget, "estimated_resident_bytes": estimate,
            "expert_memory_gb": cap, "mode": mode}


def resolve_decoding(model, speculation=False, decoding=None):
    if type(speculation) is not bool or (decoding is not None and decoding not in ("plain", "lookup", "mtp")):
        raise StrataError("invalid_arguments", "Strata decoding must be plain, lookup or mtp.")
    if decoding is not None and speculation:
        raise StrataError("invalid_arguments", "Choose a decoding mode or legacy speculation, not both.")
    if decoding == "mtp" and not model.get("mtp"):
        raise StrataError("strata_draft_required", "MTP decoding requires prepared local draft-head assets.")
    if decoding is not None:
        return decoding
    if speculation:
        return "mtp" if model.get("mtp") else "lookup"
    return "plain"


def frontend_config(model, runtime, speculation=False, expert_memory_gb=None, context_tokens=131072,
                    memory_budget_gb=None, decoding=None):
    mode = resolve_decoding(model, speculation, decoding)
    speculation = mode == "mtp"
    if memory_budget_gb is not None:
        if expert_memory_gb is not None:
            raise StrataError("invalid_arguments", "Choose a total model memory budget or an expert budget.")
        expert_memory_gb = memory_allocation(model, memory_budget_gb, context_tokens, speculation)["expert_memory_gb"]
    else:
        memory_estimate(model, expert_memory_gb, context_tokens, speculation)
    metal = runtime.get("metal")
    args = ["--native", model["gguf"]]
    if not metal:
        args += ["--dtype", "float16"]
    # The Metal native pack requires a window of at least two even with no draft head.
    window = 4 if speculation else (2 if metal else 1)
    args += ["--spec", str(window),
            "--suffix-draft", "1" if mode == "lookup" else "0", "--max-context", str(context_tokens)]
    if not metal and expert_memory_gb is not None:
        args += ["--expert-memory", str(expert_memory_gb)]
    args += ["--conversation-cache-mib", "0"]
    args += (["--ple-gguf", model["ple_gguf"], "--prefill", "auto"] if metal
             else ["--keep-awake", "0", "--wired", "off"])
    if speculation and model["mtp"]:
        args += ["--mtp", model["mtp"]]
    config = {"exe": runtime["engine"], "args": args, "cwd": runtime["root"], "tokenizer": model["tokenizer"],
            "model_name": model["root"], "host": "127.0.0.1", "open_browser": False, "prevent_sleep": False,
            "sampling": {"temperature": 0.0}, "engine_silence_s": 900}
    if metal:
        engine_env = {"STRATA_METAL_WIRE_ARENA": "0", "STRATA_METAL_KEEPALIVE_MS": "0",
                      "STRATA_METAL_CONTIG": "0", "STRATA_METAL_F16": "1",
                      "STRATA_METAL_STREAM": "0" if expert_memory_gb is None else "1"}
        if expert_memory_gb is not None:
            engine_env["STRATA_METAL_ARENA_GB"] = str(expert_memory_gb)
        config.update(backend="metal", env=engine_env, drafting="manual", draft_costs=False)
    return config


def _prepare_metal_model(source, runtime, model, config, directory):
    python = [runtime["python"], "-E", "-s", "-B"]
    tools = source / "tools"
    env = {**os.environ, "STRATA_EXIT_WITH_PARENT": "1"}
    pack = directory / "pack"
    subprocess.run([*python, str(tools / "iq_pack.py"), "--gguf", model["gguf"],
                    "--out", str(pack), "--skip-experts"], env=env, stdin=subprocess.DEVNULL,
                   check=True, timeout=180)
    args = config["args"]
    args += ["--pack", str(pack)]
    if "--mtp" in args:
        # The Metal engine expects the packed GGUF next to its draft runtime directory.
        draft_runtime = directory / "draft"
        draft_runtime.mkdir()
        subprocess.run([*python, str(tools / "mtp_pack.py"), "--src", model["mtp"],
                        "--out", str(directory / "mtp-q2_0.gguf")], env=env, stdin=subprocess.DEVNULL,
                       check=True, timeout=600)
        args[args.index("--mtp") + 1] = str(draft_runtime)


def _metal_startup_signals(stack):
    stopping = False

    def terminate(signum, _frame):
        nonlocal stopping
        if not stopping:
            stopping = True
            raise SystemExit(128 + signum)

    previous = signal.signal(signal.SIGTERM, terminate)
    stack.callback(signal.signal, signal.SIGTERM, previous)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--runtime-root", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--host", choices=["127.0.0.1"], default="127.0.0.1")
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--speculation", choices=["on", "off"], default="off")
    parser.add_argument("--decoding", choices=["plain", "lookup", "mtp"])
    parser.add_argument("--expert-memory-gb", type=float)
    parser.add_argument("--memory-budget-gb", type=float)
    parser.add_argument("--context-tokens", type=int, default=131072)
    parser.add_argument("--expected-model-fingerprint", required=True)
    parser.add_argument("--expected-runtime-fingerprint", required=True)
    parser.add_argument("--reviewed-metal-engine")
    args = parser.parse_args()
    runtime = installed_runtime(args.runtime_root, expected_fingerprint=args.expected_runtime_fingerprint,
                                reviewed_engine=args.reviewed_metal_engine)
    model = read_model(args.model)
    if model["fingerprint"] != args.expected_model_fingerprint or runtime["fingerprint"] != args.expected_runtime_fingerprint:
        raise StrataError("preview_stale", "The model assets or Strata runtime changed after the serving preview.")
    os.environ.update(MLX_AGENT_STRATA_ROOT=runtime["root"], HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", MLX_ENABLE_TF32="0")
    # The only config reaching the frontend is constructed here; model files cannot supply code or commands.
    config = frontend_config(model, runtime, args.speculation == "on" if args.decoding is None else False,
                             args.expert_memory_gb, args.context_tokens, args.memory_budget_gb, args.decoding)
    source = Path(runtime["root"])
    if runtime.get("metal"):
        os.environ["STRATA_NO_ACQUIRE"] = "1"
    else:
        source /= "http"
    sys.path[:0] = [str(source), str(source / "tools")]
    with ExitStack() as startup:
        if runtime.get("metal"):
            # The frontend replaces this handler when it takes over shutdown.
            _metal_startup_signals(startup)
        directory = startup.enter_context(tempfile.TemporaryDirectory(prefix="mlx-agent-strata-"))
        location = Path(directory) / "server.json"
        if runtime.get("metal"):
            _prepare_metal_model(source, runtime, model, config, Path(directory))
        location.write_text(json.dumps(config), encoding="utf-8")
        location.chmod(0o600)
        location.with_name("server.shared-settings.json").write_text(json.dumps({"max_tokens": args.max_tokens}), encoding="utf-8")
        sys.argv = ["strata-server", "--engine", "strata", "--config", str(location), "--host", "127.0.0.1", "--port", str(args.port)]
        if runtime.get("metal"):
            sys.argv.append("--offline")
        engine_log = Path(directory) / "engine.log"
        config["log"] = str(engine_log)
        location.write_text(json.dumps(config), encoding="utf-8")
        try:
            runpy.run_path(str(source / "serve/server.py"), run_name="__main__")
        finally:
            if engine_log.is_file():
                with engine_log.open("rb") as handle:
                    handle.seek(max(0, engine_log.stat().st_size - 65536))
                    print(handle.read().decode("utf-8", errors="replace"), file=sys.stderr)
    return 0


def plan_contribution(local_path, has_path, adapter_path, strata_speculation, strata_decoding,
                      strata_context_tokens, strata_expert_memory_gb, memory_policy, runtime_executable):
    """Strata's part of a serving plan. Raises StrataError; the caller maps it."""
    # This file is also executed by path, so the package import stays inside the function.
    from .serving_plan import Contribution
    if not has_path or adapter_path is not None or type(strata_speculation) is not bool:
        raise StrataError("strata_model_required", "Strata requires a local GGUF profile without a LoRA adapter.")
    model = read_model(local_path)
    context = 131072 if strata_context_tokens is None else strata_context_tokens
    decoding = resolve_decoding(model, strata_speculation, strata_decoding)
    uses_draft = decoding == "mtp"
    budget = (memory_policy or {}).get("model_memory_budget_gb")
    allocation = None
    if budget is not None:
        if strata_expert_memory_gb is not None:
            raise StrataError("invalid_arguments", "Choose a total model memory budget or an expert budget.")
        allocation = memory_allocation(model, budget, context, uses_draft)
        memory_bytes = allocation["estimated_resident_bytes"]
    else:
        memory_bytes = memory_estimate(model, strata_expert_memory_gb, context, uses_draft)
    runtime = installed_runtime()
    if runtime_executable is not None and runtime_executable != runtime["python"]:
        raise StrataError("strata_not_installed", "The reviewed Strata executable changed.")
    argv = ["--runtime-root", runtime["root"], "--speculation", "on" if strata_speculation else "off",
            "--decoding", decoding, "--context-tokens", str(context),
            "--expected-model-fingerprint", model["fingerprint"],
            "--expected-runtime-fingerprint", runtime["fingerprint"]]
    if runtime.get("metal"):
        argv += ["--reviewed-metal-engine", runtime["engine"]]
    if strata_expert_memory_gb is not None:
        argv += ["--expert-memory-gb", str(strata_expert_memory_gb)]
    if allocation is not None:
        argv += ["--memory-budget-gb", str(budget)]
    if allocation is not None:
        capacity = 0 if allocation["mode"] == "resident" else allocation["expert_memory_gb"]
    else:
        capacity = strata_expert_memory_gb
    try:
        growth = memory_growth_allowance(model, context, capacity, uses_draft)
    except StrataError:
        growth = None
    fields = {"strata_model_fingerprint": model["fingerprint"], "strata_runtime_fingerprint": runtime["fingerprint"],
              "weight_format": "gguf", "weight_quantization": model["quantization"], "weights_preserved": True,
              "strata_speculation": strata_speculation, "strata_decoding": decoding,
              "strata_expert_memory_gb": strata_expert_memory_gb, "strata_context_tokens": context,
              "strata_memory_estimate_bytes": memory_bytes, "readiness_deadline": 900}
    if growth is not None:
        fields["strata_memory_growth_bytes"] = growth
    if allocation is not None:
        fields["strata_memory_allocation"] = allocation
    return Contribution(argv, {"executable": runtime["python"]}, fields)


if __name__ == "__main__":
    # The Strata interpreter gets this package alone, never the installing environment's site-packages.
    _package = Path(__file__).resolve().parent
    _spec = importlib.util.spec_from_file_location(
        "mlx_agent", _package / "__init__.py", submodule_search_locations=[str(_package)])
    sys.modules["mlx_agent"] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules["mlx_agent"])
    raise SystemExit(main())
