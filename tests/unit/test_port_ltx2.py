"""The bundled LTX-2.3 port: a render's audio join ends at its time limit."""

import contextlib
import importlib.util
import io
import os
import subprocess
import sys
import time
import types
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from mlx_agent.backends import PORTS_DIR

PORT = PORTS_DIR / "ltx-video" / "ltx2" / "ltx2.py"


def load_port():
    spec = importlib.util.spec_from_file_location("ltx2_port_fixture", PORT)
    port = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(port)
    return port


def loader(name):
    return type(name, (), {"from_pretrained": classmethod(lambda cls, *arguments, **keywords: object())})


def package():
    """Stand-ins for the mlx-video modules the port imports. The render ends the way the package's does: it
    writes the picture, then joins the audio with an ffmpeg call that has no time limit."""
    ltx = types.ModuleType("mlx_video.models.ltx_2.generate")
    ltx.LTXModel, ltx.VideoEncoder, ltx.VideoDecoder = loader("LTXModel"), loader("VideoEncoder"), loader("VideoDecoder")
    ltx.load_upsampler = ltx.load_audio_decoder = ltx.load_vocoder_model = lambda *arguments, **keywords: object()
    ltx.PipelineType = types.SimpleNamespace(DISTILLED="distilled")

    def mux_video_audio(video_path, audio_path, output_path):
        command = ["ffmpeg", "-y", "-i", str(video_path), "-i", str(audio_path), str(output_path)]
        return subprocess.run(command, capture_output=True).returncode == 0

    class Video:
        shape = (2, 4, 6)

        def __len__(self):
            return 2

    def generate_video(**options):
        output = Path(options["output_path"])
        picture = output.with_suffix(".temp.mp4")
        picture.write_bytes(b"picture")
        if ltx.mux_video_audio(picture, Path(options["output_audio_path"]), output):
            picture.unlink()
        else:
            picture.rename(output)
        return (Video(),)

    ltx.mux_video_audio = mux_video_audio
    ltx.generate_video = generate_video

    class LanguageModel:
        def _create_causal_mask_with_padding(self, *arguments, **keywords):
            return None

    class LTX2TextEncoder:
        def load(self, *arguments, **keywords):
            return None

    text = types.ModuleType("mlx_video.models.ltx_2.text_encoder")
    text.LanguageModel, text.LTX2TextEncoder = LanguageModel, LTX2TextEncoder
    audio = types.ModuleType("mlx_video.models.ltx_2.audio_vae")
    audio.AudioEncoder = loader("AudioEncoder")
    models = types.ModuleType("mlx_video.models.ltx_2")
    models.generate = ltx
    core = types.SimpleNamespace(reset_peak_memory=lambda: None, get_peak_memory=lambda: 0)
    return {"mlx": types.SimpleNamespace(core=core), "mlx.core": core, "mlx_video": types.ModuleType("mlx_video"),
            "mlx_video.models": types.ModuleType("mlx_video.models"), "mlx_video.models.ltx_2": models,
            "mlx_video.models.ltx_2.generate": ltx, "mlx_video.models.ltx_2.text_encoder": text,
            "mlx_video.models.ltx_2.audio_vae": audio}


@unittest.skipIf(sys.platform == "win32", "the stand-in ffmpeg is a shell script")
class LTXAudioJoinTests(unittest.TestCase):
    def test_a_render_whose_audio_join_does_not_end_fails_at_the_limit_and_leaves_no_ffmpeg(self):
        port = load_port()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            tools = root / "bin"
            tools.mkdir()
            ffmpeg = tools / "ffmpeg"
            ffmpeg.write_text('#!/bin/sh\necho $$ > "$0.pid"\nexec sleep 30\n', encoding="utf-8")
            ffmpeg.chmod(0o755)
            song = root / "song.wav"
            song.write_bytes(b"RIFF")
            out = root / "shot.mp4"
            model = port.Model(root, {"spatial_upscaler": "upscaler.safetensors"})
            path = str(tools) + os.pathsep + os.environ.get("PATH", "")
            started = time.monotonic()
            with mock.patch.dict(sys.modules, package()), mock.patch.dict(os.environ, {"PATH": path}), \
                    mock.patch.object(port, "MUX_SECONDS", 1, create=True), \
                    mock.patch.object(port, "_pixel_std", return_value=0), \
                    contextlib.redirect_stderr(io.StringIO()), \
                    self.assertRaisesRegex(RuntimeError, "could not add the audio"):
                port.generate(model, "a shot", str(out), audio=str(song))
            self.assertLess(time.monotonic() - started, 15)
            self.assertFalse(out.exists())
            with self.assertRaises(ProcessLookupError):
                os.kill(int((tools / "ffmpeg.pid").read_text(encoding="utf-8")), 0)


if __name__ == "__main__":
    unittest.main()
