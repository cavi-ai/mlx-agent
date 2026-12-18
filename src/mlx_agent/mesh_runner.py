"""Evaluate one converted image-to-mesh model inside its backend environment."""

import argparse
import importlib
import json
import time

if __package__:
    from .runner_model_cache import load_model
else:
    from runner_model_cache import load_model


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("module", "model", "image", "out"):
        parser.add_argument("--" + name, required=True)
    for name in ("steps", "seed", "resolution", "max-faces"):
        parser.add_argument("--" + name, type=int, required=True)
    parser.add_argument("--guidance", type=float, required=True)
    parser.add_argument('--denoiser-cache', choices=('off','adaptive'), default='off')
    parser.add_argument('--cache-memory-mib', type=int, default=256)
    parser.add_argument("--view", action="append", default=[])
    parser.add_argument("--guide")
    parser.add_argument("--bbox", type=float, nargs=3)
    for name in ("ss-steps", "slat-steps", "tex-steps"):
        parser.add_argument("--" + name, type=int, default=None)
    for name in ("ss-guidance", "slat-guidance", "tex-guidance"):
        parser.add_argument("--" + name, type=float, default=None)
    parser.add_argument("--no-texture", action="store_true")
    parser.add_argument("--decimate-aggression", type=int, default=None)
    args = parser.parse_args(argv)
    port = importlib.import_module(args.module)
    started = time.monotonic()
    model = load_model(port.load, args.model)
    prepare = getattr(port, "prepare", None)
    if prepare is not None:
        if args.no_texture:
            prepare(model, args.resolution, textured=False, evict_unused=True)
        else:
            prepare(model, args.resolution)
    load_seconds = time.monotonic() - started
    extra = {}
    if args.view:
        extra["views"] = args.view
    if args.guide:
        extra["guide"] = args.guide
    if args.bbox:
        extra["bbox"] = args.bbox
    if args.denoiser_cache != "off":
        extra["denoiser_cache"] = args.denoiser_cache
        extra["cache_memory_mib"] = args.cache_memory_mib
    for name in ("ss_steps", "slat_steps", "tex_steps", "ss_guidance", "slat_guidance",
                 "tex_guidance", "decimate_aggression"):
        value = getattr(args, name)
        if value is not None:
            extra[name] = value
    if args.no_texture:
        extra["textured"] = False
    result = port.generate(model, args.image, args.out, steps=args.steps, seed=args.seed,
                           resolution=args.resolution, guidance=args.guidance,
                           max_faces=args.max_faces, **extra)
    result["load_seconds"] = round(load_seconds, 3)
    result["stage_seconds"] = {"load": result["load_seconds"], **result["stage_seconds"]}
    print(json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
