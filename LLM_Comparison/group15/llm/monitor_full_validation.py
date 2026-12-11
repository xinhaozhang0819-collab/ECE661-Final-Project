"""Run via SSH stdin with system Python; read progress without loading ML libraries."""
from datetime import datetime, timezone
import json
from pathlib import Path
import os

base = Path(__file__).resolve().parent if "__file__" in globals() and __file__ != "<stdin>" else Path.cwd()
root = base / os.environ.get("ECE_REMOTE_RESULTS", "results/full_validation")
result = {"checked_utc": datetime.now(timezone.utc).isoformat()}
status = root / "driver_status.json"
if status.exists():
    result["driver"] = json.loads(status.read_text())
for method in ["opt", "qwen"]:
    path = root / f"scores/{method}_scores.jsonl"
    if path.exists():
        rows = []
        for line in path.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                break
        seconds = sum(r["timing"]["scoring_seconds_excluding_warmup"] for r in rows)
        result[method] = {"saved_trials": len(rows), "candidates_scored": sum(len(r["neural_scores"]) for r in rows),
                          "scoring_seconds": seconds, "mean_scoring_ms": seconds*1000/len(rows) if rows else None}
stage = result.get("driver", {}).get("current_stage")
if stage and (root / f"logs/{stage}.log").exists():
    result["latest_stage_log"] = (root / f"logs/{stage}.log").read_text(errors="replace").splitlines()[-3:]
log = root / "logs/orchestrator.log"
if log.exists():
    result["orchestrator_tail"] = log.read_text(errors="replace").splitlines()[-5:]
print(json.dumps(result, indent=2))
