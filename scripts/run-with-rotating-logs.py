#!/usr/bin/env python3
"""Run a command while rotating its stdout and stderr by size."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
from typing import BinaryIO


class RotatingSink:
    def __init__(self, path: Path, max_bytes: int, backups: int) -> None:
        self.path = path
        self.max_bytes = max_bytes
        self.backups = backups
        path.parent.mkdir(parents=True, exist_ok=True)
        self.stream: BinaryIO = path.open("ab", buffering=0)
        self.size = path.stat().st_size

    def _rotate(self) -> None:
        self.stream.close()
        oldest = self.path.with_name(f"{self.path.name}.{self.backups}")
        oldest.unlink(missing_ok=True)
        for index in range(self.backups - 1, 0, -1):
            source = self.path.with_name(f"{self.path.name}.{index}")
            if source.exists():
                source.replace(self.path.with_name(f"{self.path.name}.{index + 1}"))
        if self.path.exists():
            self.path.replace(self.path.with_name(f"{self.path.name}.1"))
        self.stream = self.path.open("ab", buffering=0)
        self.size = 0

    def write(self, chunk: bytes) -> None:
        if not chunk:
            return
        remaining = memoryview(chunk)
        while remaining:
            if self.size >= self.max_bytes:
                self._rotate()
            writable = min(len(remaining), self.max_bytes - self.size)
            self.stream.write(remaining[:writable])
            self.size += writable
            remaining = remaining[writable:]

    def close(self) -> None:
        self.stream.close()


def pump(source: BinaryIO, sink: RotatingSink) -> None:
    try:
        read_available = getattr(source, "read1", source.read)
        while chunk := read_available(65536):
            sink.write(chunk)
    finally:
        sink.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stdout-log", required=True, type=Path)
    parser.add_argument("--stderr-log", required=True, type=Path)
    parser.add_argument("--max-bytes", type=int, default=50 * 1024 * 1024)
    parser.add_argument("--backups", type=int, default=5)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        raise SystemExit("a command is required after --")
    if args.max_bytes < 1 or args.backups < 1:
        raise SystemExit("--max-bytes and --backups must be positive")
    if args.stdout_log.resolve() == args.stderr_log.resolve():
        raise SystemExit("stdout and stderr logs must be distinct")

    child: subprocess.Popen[bytes] | None = None

    def forward(signum: int, _frame: object) -> None:
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signum)

    signal.signal(signal.SIGTERM, forward)
    signal.signal(signal.SIGINT, forward)
    signal.signal(signal.SIGHUP, forward)

    child = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    assert child.stdout is not None and child.stderr is not None
    stdout_thread = threading.Thread(
        target=pump,
        args=(child.stdout, RotatingSink(args.stdout_log, args.max_bytes, args.backups)),
        name="stdout-log-pump",
    )
    stderr_thread = threading.Thread(
        target=pump,
        args=(child.stderr, RotatingSink(args.stderr_log, args.max_bytes, args.backups)),
        name="stderr-log-pump",
    )
    stdout_thread.start()
    stderr_thread.start()
    return_code = child.wait()
    stdout_thread.join()
    stderr_thread.join()
    return return_code if return_code >= 0 else 128 - return_code


if __name__ == "__main__":
    sys.exit(main())
