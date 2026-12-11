"""Run OPT and Qwen on the frozen validation set and back up progress.

Execute from a local VM disk, not directly on GCS FUSE. Score/log snapshots are
copied periodically to the persistent group mount. No credentials or model
weights are copied, and this program never provisions compute.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from experiment_common import atomic_json, sha256


def backup_outputs(source, destination):
    destination.mkdir(parents=True, exist_ok=True)
    count = 0
    for src in source.rglob("*"):
        if not src.is_file() or src.suffix not in {".json", ".jsonl", ".csv", ".log", ".txt", ".png"}:
            continue
        data = src.read_bytes()
        if src.suffix == ".jsonl" and data and not data.endswith(b"\n"):
            # Keep only complete records if the worker is in the middle of a write.
            data = data[:data.rfind(b"\n")+1]
        target = destination / src.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_suffix(target.suffix + ".uploading")
        temp.write_bytes(data)
        temp.replace(target)
        count += 1
    return count


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backup-root", type=Path, required=True)
    p.add_argument("--max-seconds", type=int, default=6000)
    args = p.parse_args()
    root = Path(__file__).resolve().parent
    out = root / "results/full_validation"
    logs = out / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    if out.resolve() == args.backup_root.resolve() or out.resolve() in args.backup_root.resolve().parents:
        raise ValueError("Persistent backup must be outside the local working results directory")
    start = time.monotonic()
    revisions = json.loads((root / "inputs/model_revisions.json").read_text())
    status = {"started_utc": datetime.now(timezone.utc).isoformat(), "state": "starting",
              "max_seconds": args.max_seconds, "source_sha256": sha256(root / "score_candidates.py"),
              "candidate_sha256": sha256(root / "inputs/candidates.json"),
              "split_sha256": sha256(root / "prepared/split.json"), "stages": []}
    atomic_json(out / "driver_status.json", status)
    env = os.environ.copy()
    env.update(PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false", HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_XET="1")

    def save():
        atomic_json(out / "driver_status.json", status)
        return backup_outputs(out, args.backup_root)

    def run_stage(name, command):
        status.update(state="running", current_stage=name)
        save()
        print(f"STAGE {name} started {datetime.now(timezone.utc).isoformat()}", flush=True)
        stage_start = time.monotonic()
        last_backup, last_line = stage_start, None
        log = logs / f"{name}.log"
        with log.open("a", encoding="utf-8") as stream:
            stream.write("\nCOMMAND " + json.dumps(command) + "\n")
            stream.flush()
            process = subprocess.Popen(command, cwd=root, env=env, stdout=stream, stderr=subprocess.STDOUT)
            while process.poll() is None:
                time.sleep(5)
                text = log.read_text(encoding="utf-8", errors="replace").splitlines()
                line = text[-1] if text else ""
                if line and line != last_line:
                    print(f"{name}: {line}", flush=True)
                    last_line = line
                if time.monotonic()-start > args.max_seconds:
                    process.terminate()
                    try:
                        process.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                    raise TimeoutError("Full-validation run reached the reserved-window safety limit")
                if time.monotonic()-last_backup >= 60:
                    files = save()
                    last_backup = time.monotonic()
                    print(f"CHECKPOINT {name}: {files} files backed up", flush=True)
        record = {"stage": name, "return_code": process.returncode, "wall_seconds": time.monotonic()-stage_start,
                  "finished_utc": datetime.now(timezone.utc).isoformat()}
        status["stages"].append(record)
        with (out / "stage_history.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(record)+"\n")
        save()
        print(f"STAGE {name} finished return_code={process.returncode} wall_seconds={record['wall_seconds']:.1f}", flush=True)
        if process.returncode:
            raise RuntimeError(f"Stage {name} failed; inspect {log}")

    try:
        run_stage("device_preflight", [sys.executable, "-u", "device_preflight.py", "--device", "xla",
                                      "--output", str(out / "device_preflight_xla.json")])
        # OPT runs first to expose fit/runtime problems before the smaller model.
        for method in ["opt", "qwen"]:
            run_stage(method, [sys.executable, "-u", "score_candidates.py", method, "inputs/candidates.json",
                str(out / "scores" / f"{method}_scores.jsonl"), "--device", "xla", "--precision", "bfloat16", "--batch-size", "2",
                "--revision", revisions[method]])
        run_stage("analysis", [sys.executable, "-u", "analyze_results.py", "inputs/candidates.json",
            "--split", "prepared/split.json", "--scores", str(out / "scores/qwen_scores.jsonl"),
            str(out / "scores/opt_scores.jsonl"), "--output-dir", str(out / "comparison")])
        status.update(state="complete", completed_utc=datetime.now(timezone.utc).isoformat(),
                      elapsed_seconds=time.monotonic()-start)
        save()
        print("FULL VALIDATION COMPLETE", flush=True)
    except BaseException as error:
        status.update(state="failed", error=f"{type(error).__name__}: {error}", elapsed_seconds=time.monotonic()-start)
        save()
        raise


if __name__ == "__main__":
    main()
