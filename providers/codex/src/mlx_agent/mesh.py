"""Run a local image-to-mesh model through its isolated MLX backend."""

import json
import math
import struct
import subprocess
from pathlib import Path

from .backends import backend_python, is_installed, load_manifests, load_registries, lookup
from .inference_runner import InferenceError, RunnerContract, invoke
from .media_settings import supports_adaptive_reuse, supports_per_stage_controls

MESH_SCHEMA = "mesh/1"
DEFAULT_TIMEOUT_SECONDS = 3600
MESH_RUNNER = Path(__file__).with_name("mesh_runner.py")


class MeshError(InferenceError):
    """A mesh failure safe to surface in a result envelope."""


RESOLUTIONS = (32, 64, 128, 256, 512)
DEFAULTS = {"steps": 50, "resolution": 512, "guidance": 7.0}
MAX_FACES_RANGE = (1000, 10_000_000)
RESOLUTION_RANGE = (16, 4096)
DECIMATE_AGGRESSION_RANGE = (1, 10)
# The smallest bbox side keeps at least two voxels of the 32³ sparse structure.
MAX_BOX_RATIO = 16
# A centered GLB stores half of each extent as a float32 coordinate.
MIN_BOX_SIZE = 2**-148
MAX_BOX_SIZE = 2 * float.fromhex("0x1.fffffep127")


def validate_bbox(bbox, guide=None):
    """Check bounding-box constraints that do not depend on the selected model."""
    if (guide is not None or not isinstance(bbox, (list, tuple)) or len(bbox) != 3
            or any(type(size) not in (int, float) or not size > 0 for size in bbox)
            or max(bbox) > MAX_BOX_RATIO * min(bbox)):
        raise ValueError("--bbox takes three positive sizes, at most {0} times apart, without --guide.".format(MAX_BOX_RATIO))
    if not MIN_BOX_SIZE <= min(bbox) <= max(bbox) <= MAX_BOX_SIZE:
        raise ValueError("--bbox sizes must fit centered float32 GLB coordinates.")


def _settings(config):
    """A converted model's own mesh resolutions and defaults (its config ``mesh`` block), else the octree ones."""
    mesh = config.get("mesh") if isinstance(config.get("mesh"), dict) else {}
    resolutions = mesh.get("resolutions", RESOLUTIONS)
    if not isinstance(resolutions, (list, tuple)) or not resolutions or not all(
        type(value) is int and RESOLUTION_RANGE[0] <= value <= RESOLUTION_RANGE[1] for value in resolutions
    ):
        raise MeshError("model_unreadable", "The model config lists invalid mesh resolutions.", "Convert the model again.")
    # Optional cascade settings: the token cap of the high-resolution flow and the lowest level it drops to.
    for key, low, high in (("max_tokens", 1, 2**31 - 1), ("cascade_floor", *RESOLUTION_RANGE)):
        if key in mesh and (type(mesh[key]) is not int or not low <= mesh[key] <= high):
            raise MeshError("model_unreadable", "The model config mesh {0} must be an integer {1}..{2}.".format(
                key, low, high), "Set mesh.{0} in the model's config.json.".format(key))
    return tuple(resolutions), {key: mesh.get(key, value) for key, value in DEFAULTS.items()}


def _choices(values):
    values = [str(value) for value in values]
    return values[0] if len(values) == 1 else "{0} or {1}".format(", ".join(values[:-1]), values[-1])


def plan_mesh(model_path, image, out, steps=None, seed=42, resolution=None, guidance=None, max_faces=500_000,
              manifests=None, registries=None, root=None, denoiser_cache='off', cache_memory_mib=256, views=(),
              guide=None, bbox=None, ss_steps=None, slat_steps=None, tex_steps=None,
              ss_guidance=None, slat_guidance=None, tex_guidance=None, no_texture=False, decimate_aggression=None):
    """The backend run for one image, plus TRELLIS.2's extra ``views``, ``guide`` mesh and ``bbox`` sizes; unset
    steps, resolution and guidance take the model's own defaults."""
    model, image, target = (Path(value).expanduser().absolute() for value in (model_path, image, out))
    views = [Path(value).expanduser().absolute() for value in views]
    guide = None if guide is None else Path(guide).expanduser().absolute()
    try:
        config = json.loads((model / "config.json").read_text())
    except (OSError, ValueError) as error:
        raise MeshError("model_unreadable", "No readable converted model config.", "Pass --path to the converted model directory.") from error
    if not isinstance(config, dict):
        raise MeshError("model_unreadable", "Model config must be an object.", "Select a converted model.")
    resolutions, defaults = _settings(config)
    steps = defaults["steps"] if steps is None else steps
    resolution = defaults["resolution"] if resolution is None else resolution
    guidance = defaults["guidance"] if guidance is None else guidance
    if not image.is_file() or image.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
        raise MeshError("invalid_arguments", "--image must be an existing PNG, JPEG or WebP file.", "Select an input image.")
    if type(no_texture) is not bool:
        raise MeshError("invalid_arguments", "--no-texture must be a boolean.", "Pass --no-texture or omit it.")
    if (views or guide is not None or bbox is not None) and config.get("model_type") != "trellis2":
        raise MeshError("invalid_arguments", "--view, --guide and --bbox require a TRELLIS.2 model.",
                        "Drop them for this model.")
    has_stage_controls = (any(value is not None for value in (ss_steps, slat_steps, tex_steps,
                                                             ss_guidance, slat_guidance, tex_guidance,
                                                             decimate_aggression))
                          or no_texture)
    if has_stage_controls and not supports_per_stage_controls(config):
        raise MeshError("invalid_arguments",
                        "Per-stage steps/guidance, --no-texture and --decimate-aggression require a TRELLIS.2 model.",
                        "Drop them for this model.")
    if bbox is not None:
        try:
            validate_bbox(bbox, guide)
        except ValueError as error:
            raise MeshError("invalid_arguments", str(error), "Use --bbox 0.6 0.6 1.2.") from error
    if any(not view.is_file() or view.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp") for view in views):
        raise MeshError("invalid_arguments", "--view must be an existing PNG, JPEG or WebP file.", "Select the view images.")
    if guide is not None and (not guide.is_file() or guide.suffix.lower() != ".glb"):
        raise MeshError("invalid_arguments", "--guide must be an existing .glb file.", "Export the guide mesh as GLB.")
    if target.suffix.lower() != ".glb" or target.exists() or target.is_symlink() or not target.parent.is_dir():
        raise MeshError("invalid_arguments", "--out must be a new .glb path in an existing directory.", "Choose a new output path.")
    if type(steps) is not int or not 1 <= steps <= 100 or type(seed) is not int or not 0 <= seed < 2**32:
        raise MeshError("invalid_arguments", "Steps must be 1..100 and seed 0..4294967295.", "Use --steps 50 --seed 42.")
    for flag, value in (("--ss-steps", ss_steps), ("--slat-steps", slat_steps), ("--tex-steps", tex_steps)):
        if value is not None and (type(value) is not int or not 1 <= value <= 100):
            raise MeshError("invalid_arguments", "{0} must be an integer 1..100.".format(flag),
                            "Use {0} 12.".format(flag))
    for flag, value in (("--ss-guidance", ss_guidance), ("--slat-guidance", slat_guidance),
                        ("--tex-guidance", tex_guidance)):
        if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or not 1 <= value <= 20):
            raise MeshError("invalid_arguments", "{0} must be finite and between 1 and 20.".format(flag),
                            "Use {0} 7.5.".format(flag))
    if decimate_aggression is not None and (
        type(decimate_aggression) is not int
        or not DECIMATE_AGGRESSION_RANGE[0] <= decimate_aggression <= DECIMATE_AGGRESSION_RANGE[1]
    ):
        raise MeshError("invalid_arguments", "Decimate aggression must be 1..10.", "Use --decimate-aggression 3.")
    active_steps = [steps]
    if guide is None and ss_steps is not None:
        active_steps.append(ss_steps)
    if slat_steps is not None:
        active_steps.append(slat_steps)
    if not no_texture and tex_steps is not None:
        active_steps.append(tex_steps)
    if len(views) >= min(active_steps):
        raise MeshError("invalid_arguments", "Each image conditions one sampler step in turn; use fewer views than steps.",
                        "Raise --steps or drop views.")
    if type(resolution) is not int or resolution not in resolutions:
        raise MeshError("invalid_arguments", "Resolution must be {0}.".format(_choices(resolutions)),
                        "Use --resolution {0}.".format(defaults["resolution"]))
    if type(max_faces) is not int or not MAX_FACES_RANGE[0] <= max_faces <= MAX_FACES_RANGE[1]:
        raise MeshError("invalid_arguments", "Max faces must be 1000..10000000.", "Use --max-faces 500000.")
    if type(guidance) not in (int, float) or not math.isfinite(guidance) or not 1 <= guidance <= 20:
        raise MeshError("invalid_arguments", "Guidance must be finite and between 1 and 20.", "Use --guidance 7.")
    if denoiser_cache not in ('off','adaptive'):
        raise MeshError('invalid_arguments', 'Denoiser cache must be off or adaptive.', 'Use --denoiser-cache adaptive.')
    if type(cache_memory_mib) is not int or not 8 <= cache_memory_mib <= 4096:
        raise MeshError('invalid_arguments', 'Cache memory must be 8..4096 MiB.', 'Use --cache-memory-mib 256.')
    if denoiser_cache == 'adaptive' and not supports_adaptive_reuse(config, 'mesh_generation'):
        raise MeshError('invalid_arguments', 'Adaptive mesh denoiser caching requires TripoSG.', 'Use --denoiser-cache off for this model.')
    manifests = load_manifests() if manifests is None else manifests
    registries = load_registries(manifests, root) if registries is None else registries
    hits = [hit for hit in lookup(config.get("model_type"), manifests, registries) if hit["category"] == "mesh_generation"]
    if not hits:
        raise MeshError("not_mesh_model", "No mesh-generation backend implements this model.", "Convert a supported image-to-3D model first.")
    manifest = manifests[hits[0]["backend"]]
    if not is_installed(manifest, root):
        raise MeshError("backend_not_installed", "The mesh backend is not installed.", "Install it with mlx-agent backend install " + manifest["id"] + ".")
    argv = [str(backend_python(manifest, root)), str(MESH_RUNNER), "--module", hits[0]["module"],
            "--model", str(model), "--image", str(image), "--out", str(target), "--steps", str(steps),
            "--seed", str(seed), "--resolution", str(resolution), "--guidance", str(guidance),
            "--max-faces", str(max_faces)]
    if denoiser_cache == 'adaptive':
        argv += ['--denoiser-cache',denoiser_cache,'--cache-memory-mib',str(cache_memory_mib)]
    for view in views:
        argv += ["--view", str(view)]
    if guide is not None:
        argv += ["--guide", str(guide)]
    if bbox is not None:
        argv += ["--bbox", *(str(float(size)) for size in bbox)]
    for flag, value in (("--ss-steps", ss_steps), ("--slat-steps", slat_steps), ("--tex-steps", tex_steps),
                        ("--ss-guidance", ss_guidance), ("--slat-guidance", slat_guidance),
                        ("--tex-guidance", tex_guidance), ("--decimate-aggression", decimate_aggression)):
        if value is not None:
            argv += [flag, str(value)]
    if no_texture:
        argv.append("--no-texture")
    return {"backend": manifest["id"], "model": str(model), "out": str(target), "argv": argv}


CONTRACT = RunnerContract(
    verb="mesh", error=MeshError, accept=lambda value, plan: value.get("path") == plan["out"],
    action="generate the mesh", remediation="Check the model and input image, or use a lower resolution.",
    activity="Mesh generation", timeout_remediation="Use fewer steps or a lower resolution.",
)


def validate_glb(path):
    """Check the owned output's GLB container before publishing its artifact."""
    output = Path(path)
    try:
        if output.is_symlink():
            raise ValueError("A mesh output cannot be a symbolic link")
        with output.open("rb") as stream:
            header = stream.read(12)
        magic, version, length = struct.unpack("<III", header)
        if output.is_symlink() or magic != 0x46546C67 or version != 2 or length < 28 or length != output.stat().st_size:
            raise ValueError("Invalid GLB header")
    except (OSError, ValueError, struct.error) as error:
        raise MeshError("mesh_failed", "The backend did not write a valid GLB file.", "Retry with a new output path.") from error


def run_mesh(plan, manifests=None, root=None, timeout=DEFAULT_TIMEOUT_SECONDS, runner=subprocess.run):
    result = invoke(plan, CONTRACT, manifests, root, timeout, runner)
    validate_glb(plan["out"])
    return dict(result, schema=MESH_SCHEMA, backend=plan["backend"], model=plan["model"])
