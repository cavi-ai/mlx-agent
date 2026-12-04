"""Best-effort live image progress kept apart from durable task records."""

import json
import math
import os
import stat
import tempfile
import time
from pathlib import Path

PROGRESS_NAME = "progress.json"
SCHEMA = "task-progress/1"
MAX_BYTES = 256
UPDATE_INTERVAL = 0.5
_FIELDS = {"schema", "phase", "completed_steps", "total_steps", "elapsed_seconds"}


def read_progress(path):
    try:
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        with os.fdopen(os.open(path, flags), "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
                return None
            raw = stream.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            return None
        value = json.loads(raw)
        if not isinstance(value, dict) or set(value) != _FIELDS or value["schema"] != SCHEMA:
            return None
        phase, completed, total, elapsed = (value[key] for key in
                                            ("phase", "completed_steps", "total_steps", "elapsed_seconds"))
        if (phase in ("generating", "finalizing") and type(completed) is int and type(total) is int
                and 0 <= completed <= total and 1 <= total <= 100 and (phase != "finalizing" or completed == total)
                and type(elapsed) in (int, float) and math.isfinite(elapsed) and elapsed >= 0):
            return value
    except (OSError, ValueError, OverflowError):
        pass
    return None


class TaskProgress:
    def __init__(self, path):
        self.path = path
        self.started = time.monotonic()
        self.last_update = None
        self.disabled = False

    def __call__(self, completed, total, *, finalizing=False):
        if self.disabled:
            return
        now = time.monotonic()
        if not finalizing and self.last_update is not None and now - self.last_update < UPDATE_INTERVAL:
            return
        value = {"schema": SCHEMA, "phase": "finalizing" if finalizing else "generating",
                 "completed_steps": completed, "total_steps": total,
                 "elapsed_seconds": round(now - self.started, 3)}
        temporary = None
        try:
            # Keep temporary files outside the job directory scanned by storage accounting.
            with tempfile.NamedTemporaryFile(dir=self.path.parent.parent,
                                             prefix=".progress-" + self.path.parent.name + "-", delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(json.dumps(value, separators=(",", ":")).encode())
            os.replace(temporary, self.path)
            self.last_update = now
        except OSError:
            self.disabled = True
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass
