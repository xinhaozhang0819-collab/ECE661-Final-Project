#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
host="${1:?Pass the existing course SSH host alias}"
mkdir -p results/cloud_smoke/remote
# Copy only experiment outputs, never the guest's credential or home directories.
scp -o BatchMode=yes -o ConnectTimeout=20 -r \
  "$host:${ECE_REMOTE_RESULTS:-llm/results}/." results/cloud_smoke/remote/
echo 'Retrieved smoke results into group15/llm/results/cloud_smoke/remote'
