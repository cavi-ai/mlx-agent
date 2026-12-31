"""Convert command runners. Argparse stays in cli.py."""

import json
from pathlib import Path

from .contracts import ResultEnvelope
from .envelopes import _emit_serve_result


def run_convert(arguments):
    from .compute import ComputeBusy, admitted_run
    from .convert import ConvertError, plan_convert, plan_gguf_convert, start_convert, status_convert
    from .decide import plan_decide, run_decide
    from .describe import plan_describe, run_describe
    from .embed import plan_embed, run_embed
    from .generate import plan_generate, run_generate
    from .gguf import GGUFError
    from .inference_runner import InferenceError
    from .music import plan_music, run_music
    from .compose import plan_compose, run_compose
    from .segment import SegmentError, plan_segment, run_segment
    from .separate import plan_separate, run_separate
    from .serve import default_model_present
    from .speak import plan_speak, run_speak
    from .transcribe import plan_transcribe, run_transcribe
    from .video import plan_video, run_video
    from .mesh import plan_mesh, run_mesh
    from .residency import MemoryAdmissionError
    operation = "convert-{0}".format(arguments.convert_command)

    def served_or_local(verb, runner, plan, out):
        # A typed endpoint that already holds this model runs the job; the model never loads twice.
        from . import served
        kind, parameters = served.request(verb, arguments)
        service = served.endpoint(arguments.path, kind)
        if service is not None:
            return served.run(service, kind, parameters, None if out is None else str(Path(out).expanduser()),
                              arguments.timeout)
        return admitted_run(verb, runner, plan, timeout=arguments.timeout)

    try:
        if arguments.convert_command == "status":
            entries = status_convert(arguments.receipts_dir)
            return _emit_serve_result(
                ResultEnvelope.ok(operation, {"jobs": entries}), arguments.json,
                human=_convert_status_human(entries),
            )
        if arguments.convert_command == "transcribe":
            if not 1 <= arguments.timeout <= 3600:
                raise ValueError("--timeout must be 1..3600 seconds")
            plan = plan_transcribe(arguments.path, arguments.audio, language=arguments.language, words=arguments.words)
            result = admitted_run("transcribe", run_transcribe, plan, timeout=arguments.timeout)
            human = result["text"]
            if arguments.words and not arguments.json:
                lines = ["{start:.3f}s - {end:.3f}s  {word}".format(**word) for word in result["words"]]
                human = "\n".join(([human] if human else []) + lines)
            return _emit_serve_result(
                ResultEnvelope.ok(operation, result), arguments.json, human=human,
            )
        if arguments.convert_command == "separate":
            if not 1 <= arguments.timeout <= 7200:
                raise ValueError("--timeout must be 1..7200 seconds")
            anchors = None
            if arguments.anchors is not None:
                anchors = json.loads(arguments.anchors)
                if anchors is None:
                    raise ValueError("--anchors must be a JSON array of signed time spans.")
            plan = plan_separate(arguments.path, arguments.audio, arguments.out, rest=arguments.rest,
                                 prompt=arguments.prompt, anchors=anchors)
            result = admitted_run("separate", run_separate, plan, timeout=arguments.timeout)
            return _emit_serve_result(
                ResultEnvelope.ok(operation, result), arguments.json, human=result["path"],
            )
        if arguments.convert_command == "decide":
            if not 1 <= arguments.timeout <= 3600:
                raise ValueError("--timeout must be 1..3600 seconds")
            result = admitted_run("decide", run_decide, plan_decide(arguments.path, arguments.request), timeout=arguments.timeout)
            return _emit_serve_result(
                ResultEnvelope.ok(operation, result), arguments.json, human=json.dumps(result["answers"], indent=2),
            )
        if arguments.convert_command == "embed":
            if not 1 <= arguments.timeout <= 3600:
                raise ValueError("--timeout must be 1..3600 seconds")
            result = admitted_run("embed", run_embed, plan_embed(arguments.path, arguments.request), timeout=arguments.timeout)
            return _emit_serve_result(
                ResultEnvelope.ok(operation, result), arguments.json,
                human=None if arguments.json else json.dumps(result["embeddings"], indent=2),
            )
        if arguments.convert_command == "segment":
            if not 1 <= arguments.timeout <= 3600:
                raise ValueError("--timeout must be 1..3600 seconds")
            output = Path(arguments.out).expanduser()
            if not output.is_absolute() or output.suffix.lower() != ".png" or output.is_symlink():
                raise SegmentError("invalid_arguments", "--out must be a new absolute .png path.",
                                   "Choose an unused .png filename in an existing directory.")
            from .task_kinds import _validate_segmentation
            from .task_contracts import TaskError
            try:
                box = json.loads(arguments.box)
                points = json.loads(arguments.points) if arguments.points is not None else None
                labels = json.loads(arguments.labels) if arguments.labels is not None else None
            except ValueError as error:
                raise SegmentError("invalid_arguments", "Invalid JSON coordinate input: {0}".format(error),
                                   "Pass JSON coordinates such as --box '[0,0,100,100]'.") from error
            params = {
                "image_path": str(Path(arguments.image).expanduser().absolute()),
                "box": box,
                "mask_threshold": arguments.mask_threshold,
            }
            if arguments.points is not None:
                params["points"] = points
            if arguments.labels is not None:
                params["labels"] = labels
            try:
                _validate_segmentation(params)
            except TaskError as error:
                raise SegmentError("invalid_arguments", str(error),
                                   "Pass JSON coordinates such as --box '[0,0,100,100]' with paired binary labels.") from error
            plan_params = {key: value for key, value in params.items() if key != "image_path"}
            plan = plan_segment(arguments.path, plan_params, str(output), arguments.image, output.parent)
            result = admitted_run("segment", run_segment, plan, timeout=arguments.timeout)
            return _emit_serve_result(
                ResultEnvelope.ok(operation, result), arguments.json, human=result["path"],
            )
        if arguments.convert_command == "generate":
            if not 1 <= arguments.timeout <= 7200:
                raise ValueError("--timeout must be 1..7200 seconds")
            plan = plan_generate(arguments.path, arguments.prompt, arguments.out, width=arguments.width,
                                 height=arguments.height, steps=arguments.steps, seed=arguments.seed,
                                 images=arguments.image)
            if arguments.image:
                # Served endpoints take no reference images, so a referenced render runs in its own process.
                result = admitted_run("generate", run_generate, plan, timeout=arguments.timeout)
            else:
                result = served_or_local("generate", run_generate, plan, arguments.out)
            return _emit_serve_result(ResultEnvelope.ok(operation, result), arguments.json, human=result["path"])
        if arguments.convert_command == "music":
            if not 1 <= arguments.timeout <= 14400:
                raise ValueError("--timeout must be 1..14400 seconds")
            plan = plan_music(arguments.path, arguments.caption, arguments.lyrics, arguments.out,
                              duration=arguments.duration, steps=arguments.steps, seed=arguments.seed,
                              bpm=arguments.bpm, time_signature=arguments.time_signature, reference=arguments.reference,
                              key=arguments.key, keep_caption=arguments.keep_caption, task=arguments.task,
                              source=arguments.source, cover_strength=arguments.cover_strength,
                              repaint_start=arguments.repaint_start, repaint_end=arguments.repaint_end,
                              tracks=arguments.track, guidance=arguments.guidance, shift=arguments.shift,
                              planner_mode=arguments.planner_mode, planner_temp=arguments.planner_temp)
            if arguments.task != "text2music":
                # Served endpoints take text2music jobs only, so a cover, repaint or complete runs in its own process.
                result = admitted_run("music", run_music, plan, timeout=arguments.timeout)
            else:
                result = served_or_local("music", run_music, plan, arguments.out)
            return _emit_serve_result(ResultEnvelope.ok(operation, result), arguments.json, human=result["path"])
        if arguments.convert_command == "compose":
            if not 1 <= arguments.timeout <= 3600:
                raise ValueError("--timeout must be 1..3600 seconds")
            plan = plan_compose(arguments.path, arguments.caption, arguments.lyrics, bpm=arguments.bpm,
                                duration=arguments.duration, key=arguments.key,
                                time_signature=arguments.time_signature, language=arguments.language,
                                temperature=arguments.temperature)
            result = admitted_run("compose", run_compose, plan, timeout=arguments.timeout)
            return _emit_serve_result(ResultEnvelope.ok(operation, result), arguments.json, human=result["caption"])
        if arguments.convert_command == "speak":
            if not 1 <= arguments.timeout <= 7200:
                raise ValueError("--timeout must be 1..7200 seconds")
            plan = plan_speak(arguments.path, arguments.text, arguments.out, voice=arguments.voice,
                              speed=arguments.speed, lang_code=arguments.lang_code)
            result = served_or_local("speak", run_speak, plan, arguments.out)
            return _emit_serve_result(ResultEnvelope.ok(operation, result), arguments.json, human=result["path"])
        if arguments.convert_command == "describe":
            if not 1 <= arguments.timeout <= 7200:
                raise ValueError("--timeout must be 1..7200 seconds")
            plan = plan_describe(arguments.path, arguments.prompt, image=arguments.image, video=arguments.video,
                                 max_tokens=arguments.max_tokens, temperature=arguments.temperature,
                                 fps=arguments.fps, max_pixels=arguments.max_pixels)
            if plan["input"]["kind"] == "text":
                # Served endpoints take image and video tasks; a text prompt runs locally.
                result = admitted_run("describe", run_describe, plan, timeout=arguments.timeout)
            else:
                result = served_or_local("describe", run_describe, plan, None)
            return _emit_serve_result(ResultEnvelope.ok(operation, result), arguments.json, human=result["text"])
        if arguments.convert_command == "mesh":
            if not 1 <= arguments.timeout <= 14400:
                raise ValueError("--timeout must be 1..14400 seconds")
            plan = plan_mesh(arguments.path, arguments.image, arguments.out, steps=arguments.steps,
                             seed=arguments.seed, resolution=arguments.resolution, guidance=arguments.guidance,
                             max_faces=arguments.max_faces, denoiser_cache=arguments.denoiser_cache,
                             cache_memory_mib=arguments.cache_memory_mib, views=arguments.view,
                             guide=arguments.guide, bbox=arguments.bbox)
            result = served_or_local("mesh", run_mesh, plan, arguments.out)
            return _emit_serve_result(ResultEnvelope.ok(operation, result), arguments.json, human=result["path"])
        if arguments.convert_command == "video":
            if not 1 <= arguments.timeout <= 14400:
                raise ValueError("--timeout must be 1..14400 seconds")
            plan = plan_video(arguments.path, arguments.prompt, arguments.out, width=arguments.width,
                              height=arguments.height, frames=arguments.frames, fps=arguments.fps,
                              steps=arguments.steps, seed=arguments.seed,
                              denoiser_cache=arguments.denoiser_cache, cache_memory_mib=arguments.cache_memory_mib,
                              image=arguments.image, audio=arguments.audio, audio_start=arguments.audio_start)
            result = served_or_local("video", run_video, plan, arguments.out)
            return _emit_serve_result(ResultEnvelope.ok(operation, result), arguments.json, human=result["path"])
        if arguments.convert_command == "scan":
            report = _convert_scan(arguments)
            return _emit_serve_result(
                ResultEnvelope.ok(operation, report), arguments.json,
                human=_convert_scan_human(report, arguments.pending_only),
            )
        if arguments.gguf:
            if arguments.source_path is not None:
                raise ConvertError("invalid_arguments", "--source-path is only valid with --repo.", "Pass the GGUF source through --gguf.")
            if arguments.backend not in (None, "mlx-lm"):
                raise ConvertError(
                    "invalid_arguments",
                    "GGUF conversion always uses the built-in mlx-lm backend.",
                    "Drop --backend when converting a GGUF file.",
                )
            plan = plan_gguf_convert(
                arguments.gguf, q_bits=arguments.q_bits, out=arguments.out, projector=arguments.projector,
                require_projector=arguments.require_projector, fetch_receipt=arguments.fetch_receipt,
                dependency_fetch_receipts=arguments.dependency_fetch_receipt, require_completion=arguments.require_completion,
            )
        else:
            plan = plan_convert(arguments.repo, q_bits=arguments.q_bits, out=arguments.out,
                                backend=arguments.backend, model_type=arguments.model_type,
                                subfolder=arguments.subfolder, hf_cache=arguments.hf_cache,
                                source_path=arguments.source_path, fetch_receipt=arguments.fetch_receipt, downloads_dir=arguments.downloads_dir,
                                dependency_fetch_receipts=arguments.dependency_fetch_receipt,
                                require_completion=arguments.require_completion)
            if arguments.projector or arguments.require_projector:
                raise ConvertError("invalid_arguments", "Projector selection is only valid with --gguf.", "Use the GGUF conversion source.")
        if not arguments.confirm:
            result = ResultEnvelope.ok(
                operation, {"plan": plan, "requires_confirmation": True}
            )
            if arguments.json:
                print(json.dumps(result.to_dict(), indent=2))
            else:
                print("Convert plan [{0}]: {1} -> {2} ({3}bit)".format(
                    plan["source"]["kind"], plan["repo"], plan["out"], plan["q_bits"]
                ))
                print("  argv: {0}".format(" ".join(plan["argv"])))
                if isinstance(plan.get("quantization_advisory"), dict):
                    adv = plan["quantization_advisory"]
                    if adv.get("message"):
                        print("  warning: {0}".format(adv["message"]))
                    if adv.get("recommendation"):
                        print("  advice: {0}".format(adv["recommendation"]))
                print("  preview_hash: {0}".format(plan["preview_hash"]))
                print("Confirmation required: rerun with --confirm --preview-hash PREVIEW_HASH.")
            return 2
        from .compute import guarded_start
        outcome = guarded_start('convert', start_convert,
            plan,
            receipts_dir=arguments.receipts_dir,
            confirm=True,
            preview_hash=arguments.preview_hash,
            attempt_id=arguments.attempt_id,
            model_present=None if arguments.gguf else default_model_present(arguments.hf_cache),
        )
        receipt = outcome["receipt"]
        return _emit_serve_result(
            ResultEnvelope.ok(operation, outcome), arguments.json,
            human="convert started: {0} -> {1} (pid {2})\n  log: {3}".format(
                receipt["repo"], receipt["out"], receipt["pid"], receipt["log_path"]
            ),
        )
    except ComputeBusy as error:
        result = ResultEnvelope.fail(operation, "compute_busy", str(error), "Stop the owning model operation before retrying.")
    except MemoryAdmissionError as error:
        result = ResultEnvelope.fail(operation, error.code, str(error),
                                     "Retry after a running model job finishes or an idle model unloads.",
                                     data={"memory": error.details})
    except (ConvertError, GGUFError, InferenceError) as error:
        result = ResultEnvelope.fail(operation, error.code, str(error), error.remediation)
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        result = ResultEnvelope.fail(
            operation,
            "convert_failed",
            str(error),
            "Correct the convert arguments or receipt state, then retry.",
        )
    if arguments.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        payload = result.to_dict()["error"]
        print("convert failed [{0}]: {1}\nremediation: {2}".format(
            payload["code"], payload["message"], payload["remediation"]
        ))
    return 2


def _convert_scan(arguments):
    from .gguf import MAX_SCAN_FILES
    from .local_status import scan
    report = scan(
        _scan_roots(arguments),
        mlx_roots=arguments.mlx_roots or (),
        receipts=_scan_receipts(arguments),
        signature=not arguments.no_signature,
        limit=arguments.limit or MAX_SCAN_FILES,
        compare_assets=arguments.compare_assets,
        asset_exclude_roots=arguments.asset_exclude_root,
    )
    if arguments.pending_only:
        report = dict(report, models=[
            item for item in report["models"] if item["status"] == "pending"
        ])
    from .splash_runtime import annotate_support
    annotate_support(report["outputs"])
    return report


def _scan_roots(arguments, *, allow_empty=False):
    from .convert import ConvertError
    from .gguf import default_gguf_roots
    roots = arguments.gguf_roots if arguments.gguf_roots is not None else (
        [] if arguments.mlx_roots is not None else default_gguf_roots())
    if not allow_empty and not roots and not arguments.mlx_roots:
        raise ConvertError(
            "no_scan_roots",
            "No model roots were given and none of the well-known GGUF directories exist.",
            "Pass --gguf-root PATH or --mlx-root PATH for each model directory.",
        )
    return roots


def _scan_receipts(arguments):
    from .convert import load_receipts
    return load_receipts(arguments.receipts_dir)


def _human_bytes(count):
    value = float(count)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return "{0:.1f}{1}".format(value, unit)
        value /= 1024
    return "{0:.1f}TB".format(value)


def _convert_scan_human(report, pending_only=False):
    totals = report["totals"]
    lines = ["GGUF inventory: {0} files, {1} pending, {2} converted ({3})".format(
        totals["gguf"], totals["pending"], totals["converted"], _human_bytes(totals["bytes"])
    )]
    for item in report["models"]:
        if item["status"] == "shard":
            continue
        if pending_only and item["status"] != "pending":
            continue
        lines.append("  [{0}] {1}  {2} {3} {4}".format(
            item["status"], item["name"], item.get("architecture") or "?",
            item.get("quantization") or "?", _human_bytes(item["bytes"]),
        ))
    if totals["unreadable"]:
        lines.append("  {0} file(s) had unreadable headers.".format(totals["unreadable"]))
    ollama = report.get("ollama") or []
    if ollama:
        lines.append("Ollama models: {0} ({1})".format(len(ollama), _human_bytes(sum(item["bytes"] for item in ollama))))
        for item in ollama:
            lines.append("  {0}  {1} {2} {3}".format(
                item["name"], item["format"], item["quantization"], _human_bytes(item["bytes"]),
            ))
    duplicates = report["duplicates"]
    if duplicates:
        lines.append("Duplicates ({0} reclaimable):".format(
            _human_bytes(totals["reclaimable_bytes"])
        ))
        for group in duplicates:
            if group["kind"] == "exact":
                description = "identical model files" if group.get("verification") == "full_sha256" else "same model and quantization"
                lines.append("  {0}, keep {1}".format(description, group["keep"]))
                for path in group["redundant"]:
                    lines.append("    redundant: {0}".format(path))
            else:
                lines.append("  same model at {0}:".format("/".join(group["quantizations"])))
                for path in group["members"]:
                    lines.append("    variant: {0}".format(path))
    return "\n".join(lines)


def _convert_status_human(entries):
    if not entries:
        return "No convert receipts."
    lines = []
    for entry in entries:
        lines.append("  {0} ({1}bit) -> {2}: {3}".format(
            entry["repo"], entry["q_bits"], entry["out"], entry["state"]
        ))
    return "Convert jobs:\n" + "\n".join(lines)
