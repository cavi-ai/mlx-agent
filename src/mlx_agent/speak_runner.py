"""Run inside a speech backend's environment: load one converted TTS model, synthesize one text to a WAV, print JSON."""

import argparse
from contextlib import ExitStack
import inspect
import json
import re
import sys
import time
import wave

if __package__:
    from .runner_model_cache import load_model
else:
    from runner_model_cache import load_model

DEFAULT_MAX_CHUNK_CHARS = 2000
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?。！？])\s+")


def chunk_sentences(text, max_chars=DEFAULT_MAX_CHUNK_CHARS):
    """Group paragraphs and sentences into chunks of at most max_chars characters."""
    if len(text) <= max_chars:
        return [text]
    sentences = []
    for paragraph in re.split(r"\n+", text.strip()):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        for sentence in _SENTENCE_SPLIT.split(paragraph):
            sentence = sentence.strip()
            if sentence:
                sentences.append(sentence)
    if not sentences:
        return [text]
    chunks = []
    current = ""
    for sentence in sentences:
        if len(sentence) > max_chars:
            raise ValueError("A single sentence exceeds the {0}-character chunk limit.".format(max_chars))
        candidate = sentence if not current else current + " " + sentence
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = sentence
    if current:
        chunks.append(current)
    return chunks


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-type", required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--speed", type=float, required=True)
    parser.add_argument("--voice", default=None)
    parser.add_argument("--lang-code", default=None)
    parser.add_argument("--ref-audio", default=None)
    parser.add_argument("--ref-text", default=None)
    parser.add_argument("--instruct", default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-chunk-chars", type=int, default=DEFAULT_MAX_CHUNK_CHARS)
    arguments = parser.parse_args(argv)

    with ExitStack() as stack:
        if arguments.model_type == "kokoro":
            if __package__:
                from .kokoro_runtime import kokoro_data_directory
            else:
                from kokoro_runtime import kokoro_data_directory
            stack.enter_context(kokoro_data_directory())
        return _synthesize(arguments)


def _synthesize(arguments):

    import mlx.core as mx
    import numpy as np
    from mlx_audio.tts.utils import load

    started = time.time()
    model = load_model(load, arguments.model, model_type=arguments.model_type)
    load_seconds = time.time() - started

    base_kwargs = {"speed": arguments.speed, "verbose": False}
    if arguments.voice is not None:
        base_kwargs["voice"] = arguments.voice
    if arguments.lang_code is not None:
        base_kwargs["lang_code"] = arguments.lang_code

    params = inspect.signature(model.generate).parameters
    accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    optional = (
        ("ref_audio", arguments.ref_audio),
        ("ref_text", arguments.ref_text),
        ("instruct", arguments.instruct),
        ("temperature", arguments.temperature),
        ("top_p", arguments.top_p),
        ("seed", arguments.seed),
    )
    for name, value in optional:
        if value is not None and (accepts_kwargs or name in params):
            base_kwargs[name] = value

    if arguments.seed is not None and hasattr(mx, "random") and callable(getattr(mx.random, "seed", None)):
        mx.random.seed(arguments.seed)

    text_chunks = chunk_sentences(arguments.text, max_chars=arguments.max_chunk_chars)
    mx.reset_peak_memory()
    started = time.time()
    chunks = []
    sample_rate = getattr(model, "sample_rate", None)
    for segment_text in text_chunks:
        for result in model.generate(text=segment_text, **base_kwargs):
            chunks.append(np.asarray(result.audio, dtype=np.float32).reshape(-1))
            sample_rate = getattr(result, "sample_rate", None) or sample_rate
    seconds = time.time() - started
    peak_memory_gb = mx.get_peak_memory() / 1e9

    if not chunks or not sample_rate:
        raise RuntimeError("the model produced no audio")
    samples = np.concatenate(chunks)
    if samples.size == 0:
        raise RuntimeError("the model produced no audio")
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
    with open(arguments.out, "xb") as handle:
        writer = wave.open(handle, "wb")
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(int(sample_rate))
        writer.writeframes(pcm.tobytes())
        writer.close()

    audio_seconds = int(pcm.size) / int(sample_rate)
    print(json.dumps({
        "path": arguments.out,
        "sample_rate": int(sample_rate),
        "audio_seconds": round(audio_seconds, 3),
        "seconds": round(seconds, 3),
        "load_seconds": round(load_seconds, 3),
        "real_time_factor": round(seconds / audio_seconds, 4),
        "peak_memory_gb": round(peak_memory_gb, 3),
    }), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
