#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
mkdir -p results/full_validation/logs
pid_file=results/full_validation/driver.pid
if [[ -f "$pid_file" ]]; then
  pid=$(cat "$pid_file")
  if [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null; then
    echo "Driver already running: $pid"
    exit 0
  fi
  echo 'Previous driver receipt exists; inspect status before relaunching.' >&2
  exit 2
fi
nohup timeout 6500 bash remote_full_validation.sh \
  > results/full_validation/logs/orchestrator.log 2>&1 < /dev/null &
pid=$!
printf '%s\n' "$pid" > "$pid_file"
echo "Launched full-validation driver PID=$pid"
