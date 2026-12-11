#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
mkdir -p results/cloud_logs
runtime="${ECE_REMOTE_RUNTIME:-.remote/venv}"
mkdir -p "$(dirname -- "$runtime")"
mode="${1:-inherit}"

if [[ "$mode" == inherit ]]; then
  python3 - <<'PY'
import importlib.metadata as m
torch, xla = m.version('torch'), m.version('torch-xla')
print('Preserving image runtime:', torch, xla)
if torch.split('.')[:2] != xla.split('.')[:2]:
    raise SystemExit('Image torch/XLA major.minor mismatch; inspect before changing packages')
PY
  python3 -m venv --system-site-packages "$runtime"
elif [[ "$mode" == install-xla28 ]]; then
  # Only use after inspecting a guest with no existing accelerator runtime.
  # Keep a matched stable CPU PyTorch/XLA pair; avoid pulling CUDA wheels on TPU.
  python3 -m venv "$runtime"
  "$runtime/bin/python" -m pip install 'torch==2.8.0' --index-url https://download.pytorch.org/whl/cpu
  "$runtime/bin/python" -m pip install 'torch_xla[tpu]==2.8.0' \
    -f https://storage.googleapis.com/libtpu-releases/index.html
else
  echo 'Expected inherit or install-xla28' >&2
  exit 2
fi

"$runtime/bin/python" -m pip install 'transformers==4.57.6' 'accelerate==1.15.0' 'safetensors>=0.4' 'numpy>=1.26'
"$runtime/bin/python" - <<'PY'
import importlib.metadata as m
for name in ['torch','torch-xla','libtpu','transformers','accelerate','numpy']:
    print(name, m.version(name))
PY
printf '%s\n' "$runtime/bin/python" > results/cloud_logs/python_path.txt
"$runtime/bin/python" -m pip freeze > results/cloud_logs/requirements_after_setup.txt
