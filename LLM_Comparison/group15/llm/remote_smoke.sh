#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
mkdir -p results/cloud_logs
source ./tpu_environment.sh
export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_TELEMETRY=1
export HF_HUB_DISABLE_XET=1
python_bin="${GROUP15_PYTHON:-python3}"
trap 'code=$?; printf "exit_code=%s\n" "$code" > results/cloud_logs/smoke_exit_status.txt' EXIT
date -u '+%Y-%m-%dT%H:%M:%SZ' > results/cloud_logs/started_utc.txt
"$python_bin" -m pip freeze > results/cloud_logs/requirements_freeze.txt
"$python_bin" -u device_preflight.py --device xla --output results/device_preflight_xla.json \
  2>&1 | tee results/cloud_logs/device_preflight.log
"$python_bin" -u score_candidates.py qwen inputs/candidates.json results/qwen_scores.jsonl \
  --device xla --precision bfloat16 --batch-size 2 --max-trials 3 \
  2>&1 | tee results/cloud_logs/qwen_smoke.log
"$python_bin" -u summarize_smoke.py 2>&1 | tee results/cloud_logs/summary.log
date -u '+%Y-%m-%dT%H:%M:%SZ' > results/cloud_logs/completed_utc.txt
