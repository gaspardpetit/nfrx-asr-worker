import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path


class RotatingLogSupervisorTests(unittest.TestCase):
    def test_flushes_output_while_child_is_running(self) -> None:
        script = Path(__file__).parents[1] / "scripts" / "run-with-rotating-logs.py"
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            stdout_log = directory / "stdout.log"
            process = subprocess.Popen(
                [
                    sys.executable,
                    str(script),
                    "--stdout-log",
                    str(stdout_log),
                    "--stderr-log",
                    str(directory / "stderr.log"),
                    "--",
                    sys.executable,
                    "-u",
                    "-c",
                    "import time; print('ready'); time.sleep(2)",
                ]
            )
            try:
                deadline = time.monotonic() + 1.5
                while time.monotonic() < deadline:
                    if stdout_log.exists() and "ready" in stdout_log.read_text():
                        break
                    time.sleep(0.05)
                else:
                    self.fail("output was not flushed while the child was running")
                self.assertIsNone(process.poll())
            finally:
                process.terminate()
                process.wait(timeout=5)

    def test_bounds_bursty_stdout_and_stderr(self) -> None:
        script = Path(__file__).parents[1] / "scripts" / "run-with-rotating-logs.py"
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            stdout_log = directory / "stdout.log"
            stderr_log = directory / "stderr.log"
            producer = (
                "import sys; "
                "[(print('o' * 80), print('e' * 80, file=sys.stderr)) for _ in range(100)]"
            )
            subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--stdout-log",
                    str(stdout_log),
                    "--stderr-log",
                    str(stderr_log),
                    "--max-bytes",
                    "1024",
                    "--backups",
                    "2",
                    "--",
                    sys.executable,
                    "-c",
                    producer,
                ],
                check=True,
            )
            for stem in ("stdout.log", "stderr.log"):
                logs = sorted(directory.glob(f"{stem}*"))
                self.assertEqual(len(logs), 3)
                self.assertTrue(all(log.stat().st_size <= 1024 for log in logs))


if __name__ == "__main__":
    unittest.main()
