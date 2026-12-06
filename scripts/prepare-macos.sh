#!/bin/sh
set -eu

data_root=${DATA_ROOT:-/Volumes/Data}
repo_root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
service_user=${SERVICE_USER:-$(id -un)}
service_group=${SERVICE_GROUP:-staff}

if [ ! -d "$data_root" ]; then
  echo "Data volume is not mounted at $data_root" >&2
  exit 1
fi

for path in \
  "$data_root/cache/huggingface/hub" \
  "$data_root/cache/huggingface/xet" \
  "$data_root/cache/huggingface/assets" \
  "$data_root/cache/torch" \
  "$data_root/cache/uv" \
  "$data_root/logs/com.l3ia.lavery.nfrx-asr-worker"
do
  install -d -m 0755 -o "$service_user" -g "$service_group" "$path"
done

if [ ! -e "$repo_root/config.yaml" ]; then
  install -m 0644 "$repo_root/config.example.yaml" "$repo_root/config.yaml"
  echo "Created config.yaml from the safe example."
fi

if [ ! -e "$repo_root/.env" ]; then
  install -m 0600 "$repo_root/.env.example" "$repo_root/.env"
  echo "Created .env; replace its credential placeholder before starting the worker."
fi

echo "Prepared ASR directories and local configuration; no daemon was installed or restarted."
