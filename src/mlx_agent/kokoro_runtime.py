"""Keep packaged Kokoro phonemizer data below eSpeak's path-length limit."""

import atexit
from contextlib import contextmanager
import os
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__:
    from . import runner_model_cache
else:
    import runner_model_cache

_resident_directory = None
_resident_target = None
_atexit_registered = False


def _cleanup_resident_directory():
    global _resident_directory, _resident_target
    directory = _resident_directory
    _resident_directory = None
    _resident_target = None
    if directory is not None:
        directory.cleanup()


def _ensure_resident_directory(data):
    global _resident_directory, _resident_target, _atexit_registered
    resolved = data.resolve()
    if (_resident_directory is not None
            and _resident_target == resolved
            and (Path(_resident_directory.name) / "espeak-ng-data").is_symlink()):
        return _resident_directory.name
    _cleanup_resident_directory()
    directory = TemporaryDirectory(prefix="mlx-espeak-", dir="/tmp")
    (Path(directory.name) / "espeak-ng-data").symlink_to(data, target_is_directory=True)
    _resident_directory = directory
    _resident_target = resolved
    if not _atexit_registered:
        atexit.register(_cleanup_resident_directory)
        _atexit_registered = True
    return directory.name


@contextmanager
def kokoro_data_directory():
    import espeakng_loader

    data = Path(espeakng_loader.get_data_path())
    # eSpeak's native path buffer is 160 bytes. A private directory under the
    # system's short temporary root avoids resolving a long venv path in C.
    if runner_model_cache.enabled():
        os.environ["ESPEAK_DATA_PATH"] = _ensure_resident_directory(data)
        yield
        return
    previous = os.environ.get("ESPEAK_DATA_PATH")
    with TemporaryDirectory(prefix="mlx-espeak-", dir="/tmp") as directory:
        (Path(directory) / "espeak-ng-data").symlink_to(data, target_is_directory=True)
        os.environ["ESPEAK_DATA_PATH"] = directory
        try:
            yield
        finally:
            if previous is None:
                os.environ.pop("ESPEAK_DATA_PATH", None)
            else:
                os.environ["ESPEAK_DATA_PATH"] = previous


def check_english():
    with kokoro_data_directory():
        import en_core_web_sm  # noqa: F401 -- require the installed pipeline before Misaki can download it
        from misaki import en, espeak

        g2p = en.G2P(trf=False, british=False, fallback=espeak.EspeakFallback(british=False))
        phonemes, _ = g2p("A local speech test.")
        if not phonemes:
            raise RuntimeError("The English phonemizer produced no phonemes")


if __name__ == "__main__":
    check_english()
