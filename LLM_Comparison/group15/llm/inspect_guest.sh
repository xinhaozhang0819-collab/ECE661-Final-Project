#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
echo '=== Guest system ==='
uname -srm
date -u '+%Y-%m-%dT%H:%M:%SZ'
command -v python3 || true
command -v python || true
python3 --version
echo '=== Persistent directory ==='
storage="${ECE_PERSISTENT_MOUNT:-.}"
if [[ -d "$storage" ]]; then
  df -h "$storage"
  test -w "$storage" && echo 'group_mount_writable=true'
else
  echo 'group_mount_present=false'
fi
echo '=== Python package versions (no environment dump) ==='
python3 - <<'PY'
import importlib.metadata as m
import sys
print('executable:', sys.executable)
for name in ['torch', 'torch-xla', 'libtpu', 'transformers', 'accelerate', 'numpy']:
    try:
        print(name, m.version(name))
    except m.PackageNotFoundError:
        print(name, 'not-installed')
PY
echo '=== Optional preinstalled runtimes ==='
for path in "${GROUP15_PYTHON:-python3}" .remote/venv/bin/python; do
  if [[ -x "$path" ]]; then echo "$path"; fi
done
echo '=== Memory ==='
free -h
