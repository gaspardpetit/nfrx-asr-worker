#!/usr/bin/env python3
"""Render a secret-free macOS LaunchDaemon plist for an ASR worker."""

from __future__ import annotations

import argparse
import getpass
import os
from pathlib import Path
import plistlib
import pwd
import sys


DATA_ROOT = Path("/Volumes/Data")
DEFAULT_REPO = DATA_ROOT / "code/github/nfrx-asr-worker"


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--label", default="com.l3ia.lavery.nfrx-asr-worker")
    p.add_argument("--user", default=getpass.getuser())
    p.add_argument("--group", default="staff")
    p.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    p.add_argument("--config", type=Path)
    p.add_argument("--log-dir", type=Path)
    p.add_argument("--log-max-mb", type=int, default=50)
    p.add_argument("--log-backups", type=int, default=5)
    p.add_argument("--concurrency", type=int, default=4)
    return p


def main() -> int:
    args = parser().parse_args()
    if args.concurrency < 1 or args.log_max_mb < 1 or args.log_backups < 1:
        raise SystemExit("concurrency and log limits must be positive")
    try:
        home = Path(pwd.getpwnam(args.user).pw_dir)
    except KeyError:
        raise SystemExit(f"unknown service user: {args.user}") from None

    repo = args.repo.resolve()
    config = (args.config or repo / "config.yaml").resolve()
    log_dir = (args.log_dir or DATA_ROOT / "logs" / args.label).resolve()
    environment = {
        "HOME": str(home),
        "PATH": "/opt/homebrew/opt/ffmpeg@7/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin",
        "TRANSCRIBE_CONFIG": str(config),
        "NFRX_CONCURRENCY": str(args.concurrency),
        "HF_HUB_CACHE": str(DATA_ROOT / "cache/huggingface/hub"),
        # Verbatim's model cache currently reads the legacy variable name.
        "HUGGINGFACE_HUB_CACHE": str(DATA_ROOT / "cache/huggingface/hub"),
        "HF_XET_CACHE": str(DATA_ROOT / "cache/huggingface/xet"),
        "HF_ASSETS_CACHE": str(DATA_ROOT / "cache/huggingface/assets"),
        "TORCH_HOME": str(DATA_ROOT / "cache/torch"),
        "UV_CACHE_DIR": str(DATA_ROOT / "cache/uv"),
    }
    document = {
        "Label": args.label,
        "WorkingDirectory": str(repo),
        "EnvironmentVariables": environment,
        "ProgramArguments": [
            "/usr/bin/python3",
            str(repo / "scripts/run-with-rotating-logs.py"),
            "--stdout-log",
            str(log_dir / "launchd.stdout.log"),
            "--stderr-log",
            str(log_dir / "launchd.stderr.log"),
            "--max-bytes",
            str(args.log_max_mb * 1024 * 1024),
            "--backups",
            str(args.log_backups),
            "--",
            "/usr/bin/make",
            "run",
        ],
        "UserName": args.user,
        "GroupName": args.group,
        "StandardOutPath": "/dev/null",
        "StandardErrorPath": "/dev/null",
        "KeepAlive": {
            "SuccessfulExit": False,
            "PathState": {str(DATA_ROOT): True},
        },
        "ThrottleInterval": 30,
        "ExitTimeOut": 30,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as stream:
        plistlib.dump(document, stream, sort_keys=False)
    os.chmod(args.output, 0o644)
    print(args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
