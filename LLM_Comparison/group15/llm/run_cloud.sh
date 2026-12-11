#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"

# Execute only on an already-running machine. This script never creates a session.
# Store a backup in a configured directory and retrieve results before stopping compute.
mode="${1:-preflight}"
device="${2:-xla}"
mkdir -p results
if [[ "$device" == xla ]]; then source ./tpu_environment.sh; fi

case "$mode" in
  preflight)
    python device_preflight.py --device "$device" --output "results/device_preflight_${device}.json"
    ;;
  smoke)
    python score_candidates.py qwen inputs/candidates.json results/qwen_scores.jsonl \
      --device "$device" --precision bfloat16 --batch-size 2 --max-trials 3
    ;;
  qwen|opt)
    python score_candidates.py "$mode" inputs/candidates.json "results/${mode}_scores.jsonl" \
      --device "$device" --precision bfloat16 --batch-size 2
    ;;
  analyze)
    caches=()
    for name in qwen opt; do
      [[ ! -f "results/${name}_scores.jsonl" ]] || caches+=("results/${name}_scores.jsonl")
    done
    python analyze_results.py inputs/candidates.json --split prepared/split.json \
      --scores "${caches[@]}" --output-dir results/comparison
    ;;
  *) echo 'Usage: bash run_cloud.sh {preflight|smoke|qwen|opt|analyze} [xla|cuda|cpu|mps]' >&2; exit 2 ;;
esac
