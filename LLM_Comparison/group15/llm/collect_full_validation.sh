#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
host="${1:?Pass the existing course SSH alias}"
mkdir -p results/full_validation/remote
# Use the VM local disk as the definitive copy after the job exits.
scp -o BatchMode=yes -o ConnectTimeout=20 -r \
  "$host:${ECE_REMOTE_RESULTS:-llm/results/full_validation}/." results/full_validation/remote/
echo 'Retrieved full-validation outputs into group15/llm/results/full_validation/remote'
