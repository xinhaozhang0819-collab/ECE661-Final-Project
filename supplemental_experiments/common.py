"""Shared paths, provenance and deterministic sampling for supplemental experiments."""
from pathlib import Path
import csv
import hashlib
import importlib.util
import json
import platform
import sys
from datetime import datetime, timezone

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "runtime/python_packages"))
from project_paths import configure_project_environment
configure_project_environment(PROJECT)
LLM = PROJECT / "LLM_Comparison/group15/llm"
sys.path.insert(0, str(LLM))
from experiment_common import atomic_json, trial_id, sha256


def device_for(name):
    import torch
    if name == "auto":
        name = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    if name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable in this process. Use the original local MPS kernel or allow native GPU access.")
    return torch.device(name)


def sync(device):
    import torch
    if device.type == "mps": torch.mps.synchronize()
    elif device.type == "cuda": torch.cuda.synchronize(device)


def memory(device):
    import torch
    import psutil
    result = {"process_rss_mib": psutil.Process().memory_info().rss / 2**20}
    if device.type == "mps":
        result.update(mps_driver_sample_mib=torch.mps.driver_allocated_memory()/2**20,
                      mps_tensor_sample_mib=torch.mps.current_allocated_memory()/2**20)
    elif device.type == "cuda":
        result["cuda_peak_allocated_mib"] = torch.cuda.max_memory_allocated(device)/2**20
    return result


def release(device):
    import gc, torch
    gc.collect()
    if device.type == "mps": torch.mps.empty_cache()
    elif device.type == "cuda": torch.cuda.empty_cache()


def provenance():
    import torch
    return {"python":sys.version, "torch":torch.__version__, "platform":platform.platform(),
            "machine":platform.machine(), "cpu_threads":torch.get_num_threads(),
            "sources":{f.name:sha256(f) for f in Path(__file__).parent.glob("*.py")}}


def csv_write(path, rows):
    if not rows: return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def output_dir(kind, device, override=None):
    if override:
        out = (PROJECT / override).resolve()
    else:
        out = Path(__file__).parent / "results" / f"{kind}_{device.type}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    if not out.is_relative_to(PROJECT):
        raise ValueError("All supplemental outputs must stay inside ECE Final Project.")
    out.mkdir(parents=True,exist_ok=True)
    return out


def register(kind, out):
    atomic_json(Path(__file__).parent / "results" / f"latest_{kind}.json",
                {"directory":str(out.relative_to(PROJECT)),"completed_utc":datetime.now(timezone.utc).isoformat()})


def length_sample(rows, count, length):
    """Spread deterministic quantiles over input lengths, including both extremes."""
    import numpy as np
    rows=sorted(rows,key=lambda r:(length(r),trial_id(r)))
    if count<3 or count>len(rows): raise ValueError("Choose between 3 and the available trial count.")
    indices=np.rint(np.linspace(0,len(rows)-1,count)).astype(int)
    selected=[rows[i] for i in indices]
    assert len({trial_id(r) for r in selected})==count
    return selected


def import_tcn():
    path=PROJECT/"TCN/tcn_experiment.py"
    spec=importlib.util.spec_from_file_location("supplement_tcn_experiment",path)
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    return module
