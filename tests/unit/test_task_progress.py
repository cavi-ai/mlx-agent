import stat
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from mlx_agent.task_progress import PROGRESS_NAME, TaskProgress, read_progress


class TaskProgressTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        directory = self.root / "task"
        directory.mkdir(mode=0o700)
        self.path = directory / PROGRESS_NAME

    def test_updates_are_private_and_rate_limited_except_for_finalizing(self):
        with patch("mlx_agent.task_progress.time.monotonic", side_effect=[10, 10, 10.1, 10.6, 10.7]):
            publish = TaskProgress(self.path)
            publish(0, 3)
            initial = read_progress(self.path)
            self.assertEqual((initial["completed_steps"], initial["elapsed_seconds"]), (0, 0))
            self.assertEqual(stat.S_IMODE(self.path.stat().st_mode), 0o600)
            publish(1, 3)
            self.assertEqual(read_progress(self.path), initial)
            publish(2, 3)
            recent = read_progress(self.path)
            self.assertEqual((recent["completed_steps"], recent["elapsed_seconds"]), (2, 0.6))
            publish(3, 3, finalizing=True)
        final = read_progress(self.path)
        self.assertEqual((final["phase"], final["completed_steps"], final["elapsed_seconds"]), ("finalizing", 3, 0.7))
        self.assertEqual(list(self.root.glob(".progress-*")), [])

    def test_failed_publication_preserves_the_last_complete_snapshot(self):
        publish = TaskProgress(self.path)
        publish(0, 2)
        initial = read_progress(self.path)
        with patch("mlx_agent.task_progress.os.replace", side_effect=OSError("unavailable")) as replace:
            publish(2, 2, finalizing=True)
            publish(2, 2, finalizing=True)
        replace.assert_called_once()
        self.assertEqual(read_progress(self.path), initial)
        self.assertEqual(list(self.root.glob(".progress-*")), [])
