#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
source ./tpu_environment.sh
export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_TELEMETRY=1
export HF_HUB_DISABLE_XET=1
python_bin="${GROUP15_PYTHON:-.remote/venv/bin/python}"
mkdir -p results/full_validation/logs
"$python_bin" -m pip freeze > results/full_validation/logs/requirements_freeze.txt
df -h . > results/full_validation/logs/guest_disk.txt
"$python_bin" -u full_validation_driver.py \
  --backup-root "${ECE_REMOTE_BACKUP:-.remote/backup}" --max-seconds 6000
