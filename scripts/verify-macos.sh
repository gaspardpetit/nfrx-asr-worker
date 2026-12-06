#!/bin/sh
set -eu

data_root=${DATA_ROOT:-/Volumes/Data}
repo_root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
failed=0

check_command() {
  if command -v "$1" >/dev/null 2>&1; then
    printf 'ok   command: %s\n' "$1"
  else
    printf 'FAIL command missing: %s\n' "$1" >&2
    failed=1
  fi
}

check_path() {
  if [ -e "$1" ]; then
    printf 'ok   path: %s\n' "$1"
  else
    printf 'FAIL path missing: %s\n' "$1" >&2
    failed=1
  fi
}

check_command uv
check_command ffmpeg
check_command plutil
check_path "$data_root"
check_path "$repo_root/.venv/bin/transcribe-worker"
check_path "$repo_root/requirements-macos-arm64.lock"
check_path "$repo_root/config.yaml"
check_path "$repo_root/.env"

for path in \
  "$data_root/cache/huggingface/hub" \
  "$data_root/cache/huggingface/xet" \
  "$data_root/cache/huggingface/assets" \
  "$data_root/cache/torch" \
  "$data_root/cache/uv"
do
  check_path "$path"
done

if [ -f "$repo_root/.env" ] && grep -q 'replace-with-local' "$repo_root/.env"; then
  echo "FAIL .env still contains a credential placeholder" >&2
  failed=1
fi

for plist in /Library/LaunchDaemons/com.l3ia.lavery.nfrx-asr-worker*.plist
do
  [ -e "$plist" ] || continue
  if plutil -lint "$plist" >/dev/null; then
    printf 'ok   plist: %s\n' "$plist"
  else
    printf 'FAIL invalid plist: %s\n' "$plist" >&2
    failed=1
  fi
  for key in HF_HUB_CACHE HUGGINGFACE_HUB_CACHE HF_XET_CACHE HF_ASSETS_CACHE TORCH_HOME UV_CACHE_DIR; do
    if ! plutil -extract EnvironmentVariables."$key" raw "$plist" >/dev/null 2>&1; then
      printf 'FAIL %s lacks %s\n' "$plist" "$key" >&2
      failed=1
    fi
  done
  program_arguments=$(plutil -extract ProgramArguments json -o - "$plist" 2>/dev/null || true)
  case "$program_arguments" in
    *run-with-rotating-logs.py*) printf 'ok   rotating logs: %s\n' "$plist" ;;
    *) printf 'FAIL %s does not use the rotating-log supervisor\n' "$plist" >&2; failed=1 ;;
  esac
done

exit "$failed"
