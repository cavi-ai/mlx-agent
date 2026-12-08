"""Render one prompt to an MP4 with a converted LTX-2.3 directory through mlx-video's distilled pipeline.

An optional first-frame image conditions the video (image-to-video) and an optional audio file drives
it (audio-to-video: the audio latents stay fixed, so mouths and motion follow the sound, and the MP4
carries that audio). The port passes the Gemma attention mask as booleans: the package's additive
bfloat16 mask turns fully padded rows into NaN at 1024 tokens on MLX 0.32, which decodes every frame
black. The port joins the audio itself, within MUX_SECONDS: the package's ffmpeg call has no time
limit.
"""

from __future__ import annotations

import contextlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from unittest import mock

REQUIRED = ("transformer", "text_projections", "vae/encoder", "vae/decoder", "audio_vae", "vocoder", "text_encoder",
            "tokenizer")
MUX_SECONDS = 60


class Model:
    """A converted LTX-2.3 directory: its path and parsed config.json."""

    def __init__(self, path: Path, config: dict):
        self.path = path
        self.config = config
        self.retain_weights = False
        self.components = {}


def load(path) -> Model:
    directory = Path(path).expanduser()
    try:
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError("no readable config.json in {0}: {1}".format(directory, error)) from error
    if not isinstance(config, dict) or config.get("model_type") != "ltx2":
        raise ValueError("{0} is not a converted LTX-2.3 directory".format(directory))
    missing = [name for name in REQUIRED if not (directory / name).is_dir()]
    if not (directory / str(config.get("spatial_upscaler", ""))).is_file():
        missing.append("spatial upscaler")
    if missing:
        raise ValueError("{0} is not a complete converted LTX-2.3 model; missing {1}".format(directory, ", ".join(missing)))
    return Model(directory, config)


def _boolean_mask(self, seq_len, attention_mask, dtype):
    import mlx.core as mx

    causal = mx.tril(mx.ones((seq_len, seq_len), dtype=mx.bool_))
    if attention_mask is None:
        return causal[None, None, :, :]
    return (causal[None, :, :] & attention_mask.astype(mx.bool_)[:, None, :])[:, None, :, :]


def _cache_key(arguments, keywords):
    return repr((arguments, tuple(sorted(keywords.items()))))


def _cached(model, name, key):
    if not model.retain_weights:
        return None
    retained = model.components.get(name)
    if retained is not None and retained[0] == key:
        return retained[1]
    return None


def _remember(model, name, key, value):
    if model.retain_weights:
        model.components[name] = (key, value)


def _wrap_loader(model, name, function):
    """Return a cached call of a pipeline loader. The original is restored by the caller."""

    def wrapper(*arguments, **keywords):
        key = _cache_key(arguments, keywords)
        retained = _cached(model, name, key)
        if retained is not None:
            return retained
        value = function(*arguments, **keywords)
        _remember(model, name, key, value)
        return value

    return wrapper


def _wrap_text_encoder_load(model, function):
    """Restore the loaded MLX module state and encoder attributes on a cache hit."""

    def wrapper(self, *arguments, **keywords):
        key = _cache_key(arguments, keywords)
        retained = _cached(model, "text_encoder", key)
        if retained is not None:
            if retained is not self:
                dict.clear(self)
                dict.update(self, retained)
                self.__dict__.clear()
                self.__dict__.update(retained.__dict__)
            return None
        function(self, *arguments, **keywords)
        _remember(model, "text_encoder", key, self)
        return None

    return wrapper


def _install(stack, owner, name, wrapper):
    original = owner.__dict__[name]
    setattr(owner, name, wrapper)
    stack.callback(setattr, owner, name, original)


def _pixel_std(frames) -> float:
    import numpy as np

    total = squares = 0.0
    for frame in frames:
        values = frame.astype(np.float64)
        total += float(values.sum())
        squares += float((values * values).sum())
    count = float(frames.size)
    mean = total / count
    return max(squares / count - mean * mean, 0.0) ** 0.5


def add_audio(video_path, audio_path, output_path) -> bool:
    """Write ``output_path`` as the video with the audio as AAC; False when ffmpeg fails or runs past MUX_SECONDS.

    The fast AAC coder is one pass. ffmpeg's default coder can search without end on near-silent audio.
    """
    command = ["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", str(video_path), "-i", str(audio_path),
               "-c:v", "copy", "-c:a", "aac", "-aac_coder", "fast", "-shortest", str(output_path)]
    try:
        subprocess.run(command, check=True, stdin=subprocess.DEVNULL, capture_output=True, timeout=MUX_SECONDS)
    except (OSError, subprocess.SubprocessError) as error:
        detail = (getattr(error, "stderr", None) or b"").decode(errors="replace").strip()[-400:]
        print("ffmpeg did not add the audio: {0} {1}".format(error, detail).strip(), file=sys.stderr)
        return False
    return True


def generate(model: Model, prompt: str, out: str, width: int = 768, height: int = 512, frames: int = 97,
             fps: int = 24, steps: int = 8, seed: int = 42, image: str | None = None, audio: str | None = None,
             audio_start: float = 0.0) -> dict:
    """Render one video to ``out`` (MP4); returns its dimensions, timing, memory, and pixel spread."""
    import mlx.core as mx
    from mlx_video.models.ltx_2 import generate as ltx
    from mlx_video.models.ltx_2.audio_vae import AudioEncoder
    from mlx_video.models.ltx_2.text_encoder import LanguageModel, LTX2TextEncoder

    muxed = {}

    def checked_mux(video_path, audio_path, output_path):
        muxed["ok"] = add_audio(video_path, audio_path, output_path)
        return muxed["ok"]

    Path(out).parent.mkdir(parents=True, exist_ok=True)
    mx.reset_peak_memory()
    started = time.time()
    with contextlib.ExitStack() as stack:
        scratch = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="ltx2-")))
        stack.enter_context(mock.patch.object(LanguageModel, "_create_causal_mask_with_padding", _boolean_mask))
        stack.enter_context(mock.patch.object(ltx, "mux_video_audio", checked_mux))
        stack.enter_context(contextlib.redirect_stdout(sys.stderr))
        _install(stack, ltx.LTXModel, "from_pretrained", _wrap_loader(model, "transformer", ltx.LTXModel.from_pretrained))
        _install(stack, ltx.VideoEncoder, "from_pretrained", _wrap_loader(model, "video_encoder", ltx.VideoEncoder.from_pretrained))
        _install(stack, ltx.VideoDecoder, "from_pretrained", _wrap_loader(model, "video_decoder", ltx.VideoDecoder.from_pretrained))
        _install(stack, ltx, "load_upsampler", _wrap_loader(model, "upsampler", ltx.load_upsampler))
        _install(stack, ltx, "load_audio_decoder", _wrap_loader(model, "audio_decoder", ltx.load_audio_decoder))
        _install(stack, ltx, "load_vocoder_model", _wrap_loader(model, "vocoder", ltx.load_vocoder_model))
        _install(stack, AudioEncoder, "from_pretrained", _wrap_loader(model, "audio_encoder", AudioEncoder.from_pretrained))
        _install(stack, LTX2TextEncoder, "load", _wrap_text_encoder_load(model, LTX2TextEncoder.load))
        result = ltx.generate_video(
            model_repo=str(model.path), text_encoder_repo=str(model.path / "text_encoder"), prompt=prompt,
            pipeline=ltx.PipelineType.DISTILLED, height=height, width=width, num_frames=frames,
            num_inference_steps=steps, seed=seed, fps=fps, output_path=out, verbose=False,
            image=image, audio_file=audio, audio_start_time=audio_start,
            output_audio_path=str(scratch / "audio.wav") if audio else None,
            spatial_upscaler=model.config["spatial_upscaler"],
        )
    total = time.time() - started
    video = result[0] if isinstance(result, tuple) else result
    if video is None or len(video) == 0:
        raise RuntimeError("the pipeline produced no video")
    if audio and not muxed.get("ok"):
        Path(out).unlink(missing_ok=True)
        raise RuntimeError("ffmpeg could not add the audio to the video")
    count = int(video.shape[0])
    return {
        "path": str(out), "width": int(video.shape[2]), "height": int(video.shape[1]), "frames": count,
        "fps": fps, "duration_seconds": round(count / fps, 3), "steps": steps, "seed": seed,
        "seconds": round(total, 3), "load_seconds": 0.0, "seconds_per_frame": round(total / count, 3),
        "peak_memory_gb": round(mx.get_peak_memory() / 1e9, 3), "pixel_std": round(_pixel_std(video), 3),
    }
