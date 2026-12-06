PYTHON ?= 3.11
ASR_LOCK ?= requirements-macos-arm64.lock
FFMPEG_VERSION ?= 7.1.1
FFMPEG_DIR ?= .ffmpeg
UNAME_S := $(shell uname -s)

ifeq ($(UNAME_S),Darwin)
FFMPEG_LIB_DIR ?= $(wildcard /opt/homebrew/opt/ffmpeg@7/lib)
endif

install:
	@test -x .venv/bin/python || uv venv --python $(PYTHON) .venv
	uv pip sync --python .venv/bin/python $(ASR_LOCK)

install-verbatim: install

install-cpu: install
	uv pip install --python $(PYTHON) torch==2.8.0+cpu torchvision==0.23.0+cpu torchaudio==2.8.0+cpu --index-url https://download.pytorch.org/whl/cpu --reinstall
	@echo "Note: if diarization fails with torchcodec/FFmpeg errors, install FFmpeg 4-7 and set FFMPEG_DLL_DIR (Windows) or add ffmpeg to PATH."

install-cuda: install
	uv pip install --python $(PYTHON) torch==2.8.0+cu126 torchvision==0.23.0+cu126 torchaudio==2.8.0+cu126 --index-url https://download.pytorch.org/whl/cu126 --reinstall
	@echo "Note: if diarization fails with torchcodec/FFmpeg errors, install FFmpeg 4-7 and set FFMPEG_DLL_DIR (Windows) or add ffmpeg to PATH."

.PHONY: install install-verbatim install-cpu install-cuda run test verify-macos
run:
	@test -x .venv/bin/transcribe-worker || { echo "Missing locked environment; run 'make install' during provisioning." >&2; exit 1; }
	$(if $(FFMPEG_LIB_DIR),DYLD_FALLBACK_LIBRARY_PATH="$(FFMPEG_LIB_DIR)$${DYLD_FALLBACK_LIBRARY_PATH:+:$$DYLD_FALLBACK_LIBRARY_PATH}") \
	ASR_BACKEND=verbatim \
	WHISPER_DEVICE=mps \
	VERBATIM_DEVICE=mps \
	VERBATIM_TRANSCRIBER_BACKEND=qwen \
	VERBATIM_ASR_BACKEND=qwen \
	VERBATIM_LANGUAGE_IDENTIFIER_BACKEND=mms \
	VERBATIM_LANGUAGE_BACKEND=mms \
	VERBATIM_MMS_LID_MODEL_SIZE=facebook/mms-lid-126 \
	VERBATIM_LANGUAGE_MODEL=facebook/mms-lid-126 \
	DIARIZATION_STRATEGY=senko \
	VERBATIM_DIARIZE=senko \
	.venv/bin/transcribe-worker

test:
	.venv/bin/python -m unittest discover -s tests -v

verify-macos:
	./scripts/verify-macos.sh

# Auto-fix with Ruff (format + quick fixes)
.PHONY: fix
fix:
	ruff format .
	ruff check --fix --select I .
	ruff check --fix nfrx transcribe
