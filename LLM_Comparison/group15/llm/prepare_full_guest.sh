#!/usr/bin/env bash
set -euo pipefail
# Run from the transferred bundle directory on an already-authorized VM.
cd -- "$(dirname -- "$0")"
bundle="$(pwd)/${ECE_REMOTE_BUNDLE:-llm_rescoring_bundle.tar.gz}"
base="${ECE_REMOTE_BASE:-.remote/work}"
mkdir -p "$base"
tar --no-same-owner --no-same-permissions -xzf "$bundle" -C "$base"
cd "$base/llm"
mkdir -p results/full_validation/logs
echo '=== Fresh guest runtime ==='
python3 --version
df -h .
if ! python3 -m venv .remote-venv-probe >results/full_validation/logs/venv_probe.log 2>&1; then
  sudo -n apt-get update -qq
  sudo -n apt-get install -y --no-install-recommends python3.10-venv
fi
if python3 - <<'PY'
import importlib.metadata as m
print(m.version('torch'), m.version('torch-xla'))
PY
then
  bash setup_remote_env.sh inherit
else
  bash setup_remote_env.sh install-xla28
fi
# Optional persistent storage must be configured explicitly; no course mount assumed.
if [[ -n "${ECE_PERSISTENT_MOUNT:-}" ]]; then
  if ! mountpoint -q "$ECE_PERSISTENT_MOUNT"; then
    echo 'Configured persistent storage is not mounted.' >&2
    exit 3
  fi
fi
mkdir -p "${ECE_REMOTE_BACKUP:-.remote/backup}"
echo "WORK_ROOT=$base/llm"
