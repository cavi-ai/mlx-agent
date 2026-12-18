"""Separate the sound a text prompt names from a mix with a SAM-Audio checkpoint on mlx-audio's model.

The T5 text encoder the checkpoint's config names is read from the folder of that name beside the
checkpoint, so nothing is fetched.
"""

import dataclasses
import importlib
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np


def _stems():
    """The Mel-Band-RoFormer port's staged, non-replacing WAV writer, installed beside this port."""
    package = __name__.rpartition(".")[0]
    return importlib.import_module(package + ".mel_band_roformer" if package else "mel_band_roformer")


def text_encoder_folder(path):
    folder = Path(path)
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    name = config["text_encoder"]["name"]
    encoder = folder.parent / name
    missing = [file for file in ("config.json", "model.safetensors") if not (encoder / file).is_file()]
    if missing:
        raise FileNotFoundError(
            "SAM-Audio reads its {0} text encoder from {1}, which lacks {2}; place that model folder beside "
            "the checkpoint.".format(name, encoder, ", ".join(missing))
        )
    return encoder


def _t5(folder):
    """T5 encoder weights from a local folder, configured as mlx-audio configures its hub copy."""
    import mlx.core as mx
    from mlx_audio.sts.models.sam_audio.text_encoder import T5Config, T5Encoder

    values = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    defaults = T5Config(is_gated_act=False, dense_act_fn="relu")
    config = T5Config(**{field.name: values.get(field.name, getattr(defaults, field.name))
                         for field in dataclasses.fields(T5Config)})
    model = T5Encoder(config)
    model.load_weights(list(T5Encoder.sanitize(mx.load(str(folder / "model.safetensors"))).items()))
    mx.eval(model.parameters())
    model.eval()
    return model


def _checkpoint_weights(folder):
    import mlx.core as mx

    shards = sorted(folder.glob("*.safetensors"))
    if shards:
        weights = {}
        for shard in shards:
            weights.update(mx.load(str(shard)))
        return weights

    checkpoint = folder / "checkpoint.pt"
    if checkpoint.is_file():
        import torch

        weights = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
        return {name: mx.array(tensor.numpy()) for name, tensor in weights.items()}

    raise FileNotFoundError("No SAM-Audio weights in {0}; expected safetensors or checkpoint.pt.".format(folder))


def load(path):
    folder = Path(path)
    encoder = text_encoder_folder(folder)
    import mlx.core as mx
    import transformers
    from mlx_audio.sts.models.sam_audio import SAMAudio, SAMAudioConfig

    config = SAMAudioConfig.from_dict(json.loads((folder / "config.json").read_text(encoding="utf-8")))
    weights = _checkpoint_weights(folder)
    model = SAMAudio(config)
    # mlx-audio's from_pretrained can return a partially initialized model without a warning.
    model.load_weights(list(model.sanitize(weights).items()), strict=True)
    mx.eval(model.parameters())
    model = model.post_load_hook(folder)
    model.text_encoder.tokenizer = transformers.AutoTokenizer.from_pretrained(str(encoder), local_files_only=True)
    model.text_encoder.model = _t5(encoder)
    model.eval()
    return model


def fit(samples, length):
    """A [1, length] row: the decoder's output trimmed or zero-padded to the mix length."""
    row = np.asarray(samples, dtype=np.float32).reshape(1, -1)[:, :length]
    return np.pad(row, ((0, 0), (0, length - row.shape[1])))


def _anchor_options(model, anchors, length, rate):
    """Use the backend's frame grid. Its multi-chunk path drops anchor arguments."""
    import mlx.core as mx

    if length > 10 * rate:
        raise ValueError("For timed SAM-Audio, crop the input to at most 10 seconds.")
    if any(end > length / rate for _, _, end in anchors):
        raise ValueError("An anchor ends beyond the decoded audio.")
    frames = model.audio_codec.wav_idx_to_feature_idx(length)
    ids, alignment = model.processor.process_anchors(
        [anchors], mx.ones((1, frames), dtype=mx.bool_), batch_size=1,
    )
    # Slots 0 and 1 are the null and padding tokens. Reject a span that
    # vanished at codec resolution instead of returning an untimed result.
    occupied = set(np.asarray(alignment).ravel().tolist())
    if any(slot not in occupied for slot in range(2, len(anchors) + 2)):
        raise ValueError("An anchor covers no codec frames. Widen it or move it earlier.")
    return {"anchor_ids": ids, "anchor_alignment": alignment, "chunk_seconds": 10.0}


def generate(model, audio, out, rest=None, prompt=None, skip_stem=False, anchors=None):
    import mlx.core as mx
    from mlx_audio.audio_io import read

    if not prompt:
        raise ValueError("SAM-Audio separates the sound a prompt names; pass a prompt.")
    if skip_stem and not rest:
        raise ValueError("skip_stem requires a rest output path.")
    rate = int(model.sample_rate)
    samples, _ = read(audio, always_2d=True, dtype="float32", sample_rate=rate)
    length, channels = samples.shape
    options = _anchor_options(model, anchors, length, rate) if anchors is not None else {}
    target_channels = []
    residual_channels = []
    for channel in range(channels):
        mono = np.ascontiguousarray(samples[:, channel:channel + 1].T)[None]
        result = model.separate_long(mx.array(mono), [prompt], **options)
        if not skip_stem:
            target_channels.append(fit(np.array(result.target[0].astype(mx.float32)), length))
        if rest:
            residual_channels.append(fit(np.array(result.residual[0].astype(mx.float32)), length))
    target = np.vstack(target_channels) if not skip_stem else None
    residual = np.vstack(residual_channels) if rest else None
    stems = _stems()
    with ExitStack() as stack:
        staged_target = stems._stage_stem(stack, out, target, rate) if not skip_stem else None
        staged_rest = stems._stage_stem(stack, rest, residual, rate) if rest else None
        identity = stems._publish_stem(staged_target, out) if staged_target is not None else None
        if staged_rest is not None:
            try:
                stems._publish_stem(staged_rest, rest)
            except OSError:
                if identity is not None:
                    stems._remove_owned_stem(out, identity)
                raise
    value = {"path": out, "prompt": prompt, "sample_rate": rate, "audio_seconds": round(length / rate, 3)}
    if anchors is not None:
        value["anchors"] = anchors
    if rest:
        value["rest"] = rest
    return value
