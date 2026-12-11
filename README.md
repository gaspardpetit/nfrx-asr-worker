# This project is replaced by https://github.com/gaspardpetit/nfrx-workers/

# nfrx-asr-worker

ASR transcribe worker for NFRX using Verbatim, plus in-worker speaker embeddings for chunk reconciliation.

## Quick start on Apple silicon

Prerequisites are Python 3.11, `uv`, FFmpeg 7, libsndfile, and PortAudio. With Homebrew:

```sh
brew install python@3.11 uv ffmpeg@7 libsndfile portaudio
```

Prepare the Data-volume caches and local configuration, fill in the local credential, install the locked environment, and verify it:

```sh
./scripts/prepare-macos.sh
${EDITOR:-vi} .env
make install
make test
make verify-macos
```

Run the existing environment without resolving or installing dependencies:

```sh
make run
```

`requirements-macos-arm64.lock` captures the complete Python 3.11 deployment environment, including PyTorch 2.15.0, TorchAudio 2.11.1, SpeechBrain 1.1.2, and pinned Verbatim and Senko Git commits. `make install` is an explicit provisioning or update action. `make run` never installs, resolves, or updates packages and is safe for launchd restarts without network access.

Build a fresh virtual environment when migrating an existing Python 3.10 checkout. Stage and test it separately before replacing the service environment. For Homebrew FFmpeg 7, include `/opt/homebrew/opt/ffmpeg@7/bin` on PATH. The macOS run recipe supplies the matching library directory to TorchCodec.

Regenerate the platform lock only as part of a tested dependency update: build and test the candidate environment, freeze it with `uv pip freeze --exclude-editable --strict --python .venv/bin/python`, retain `-e .` for this project, and review the full diff before deployment.

## LaunchDaemon deployment

Render a secret-free plist using host-specific paths and the intended process concurrency:

```sh
./scripts/render-launchd.py \
  --output /tmp/com.l3ia.lavery.nfrx-asr-worker.plist \
  --user "$(id -un)" \
  --concurrency 4
plutil -lint /tmp/com.l3ia.lavery.nfrx-asr-worker.plist
```

Review the rendered file before installing it. Installing under `/Library/LaunchDaemons`, setting root ownership, and bootstrapping or restarting the service are separate administrative actions. The renderer never embeds NFRX or Hugging Face credentials; the worker reads those from its protected local `.env` file.

Use one daemon with `worker.concurrency`/`NFRX_CONCURRENCY` by default. If operational isolation requires multiple processes, render each with a unique `--label` and `--log-dir`, and budget memory and total concurrency deliberately.

The rendered service runs through `scripts/run-with-rotating-logs.py`. By default, stdout and stderr rotate at 50 MiB with five archives per stream. Override this deliberately with `--log-max-mb` and `--log-backups` when rendering. Rotation occurs in the supervising process because launchd-owned `StandardOutPath`/`StandardErrorPath` descriptors are not safely rotated by merely renaming their files.

The plist sends Hugging Face, Torch, and uv caches to `/Volumes/Data/cache`. LaunchDaemons do not read shell startup files, so these variables must remain in the service definition. Do not copy a large existing cache blindly: select the ASR model snapshots needed by this deployment, verify them, and migrate or reacquire them as an explicit storage operation.

`config.example.yaml` is safe to commit and copy to the ignored `config.yaml`. `.env.example` documents secret names; the real `.env` is ignored and should be mode `0600`.

Notes:
- Override backend selection with `worker.backend`, `ASR_BACKEND`, or `--backend` using `verbatim`.
- The worker runs `worker.concurrency` jobs concurrently in one process; default is `4`, configurable via `worker.concurrency`, `NFRX_CONCURRENCY`, or `--concurrency`.
- Speaker embeddings are part of the default stack and are built incrementally from resolved utterance audio ranges using SpeechBrain ECAPA so later chunks can be matched back to earlier speakers.
- `config.yaml` follows Verbatim’s CLI schema for transcription/formatting, plus `worker`/`auth` sections for NFRX.
- Diarization (pyannote) requires a Hugging Face token (`HUGGINGFACE_TOKEN`) and FFmpeg shared libs for torchcodec.
- If you see torchcodec/FFmpeg errors, install FFmpeg 4-7 and set `FFMPEG_DLL_DIR` (Windows) or add `ffmpeg` to PATH.
- Settings read from environment variables, then overridden by `.env` (if present). `config.yaml` can override both.
- The default output is `jsonl`, with one JSON object per line containing `speaker`, `start`, `end`, and `text`. Use `output.formats: [txt]` for raw text or include `json` for a single JSON payload.
- Overlap reconciliation uses both segment timing and normalized Levenshtein text similarity; see `tests/test_chunk_alignment.py` for the covered merge cases.
- Set `worker.strategy: "fast"` to use faster-whisper for single-speaker/no-diarization cases.
- Set `LOG_LEVEL=DEBUG` (or `worker.log_level` in config) for verbose tracing.
