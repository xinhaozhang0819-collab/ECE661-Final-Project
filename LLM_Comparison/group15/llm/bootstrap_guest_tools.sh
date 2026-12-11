#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
echo '=== Available XLA 2.8 Python wheels ==='
python3 - <<'PY'
import json, urllib.request
with urllib.request.urlopen('https://pypi.org/pypi/torch-xla/2.8.0/json', timeout=30) as r:
    files = json.load(r)['urls']
print('\n'.join(x['filename'] for x in files))
PY
echo '=== Installing Ubuntu venv support ==='
sudo -n apt-get update -qq
sudo -n apt-get install -y --no-install-recommends python3.10-venv
echo '=== Re-extracting without unsupported object-store timestamps ==='
destination="${ECE_REMOTE_BASE:-.remote/work}"
mkdir -p "$destination"
tar --touch --no-same-owner --no-same-permissions -xzf "${ECE_REMOTE_BUNDLE:-llm_rescoring_bundle.tar.gz}" -C "$destination"
