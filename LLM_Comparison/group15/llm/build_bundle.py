"""Build an allowlisted rescoring bundle; excludes keys, logins and model weights."""
from pathlib import Path
import shutil
import tarfile

from experiment_common import atomic_json, sha256

HERE = Path(__file__).resolve().parent


def main():
    inputs = HERE / "inputs"
    inputs.mkdir(exist_ok=True)
    source = HERE.parents[2] / "onegram_reranking_1426/candidates.json"
    destination = inputs / "candidates.json"
    if source.is_file():
        shutil.copyfile(source, destination)
    elif not destination.is_file():
        raise FileNotFoundError("Restore the frozen project-relative candidates.json first")
    files = [HERE / n for n in ["experiment_common.py", "score_candidates.py", "analyze_results.py",
        "device_preflight.py", "requirements.txt", "run_cloud.sh", "README.md", "experiment_plan.json",
        "summarize_smoke.py", "remote_smoke.sh", "inspect_guest.sh", "setup_remote_env.sh", "tpu_environment.sh",
        "full_validation_driver.py", "remote_full_validation.sh"]]
    files += [inputs / "candidates.json", HERE / "prepared/split.json", HERE / "prepared/audit.json"]
    if (inputs / "model_revisions.json").exists():
        files.append(inputs / "model_revisions.json")
    archive = HERE / "llm_rescoring_bundle.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for path in files:
            tar.add(path, arcname="llm/" + path.relative_to(HERE).as_posix(), recursive=False)
    atomic_json(HERE / "results/setup/bundle_manifest.json", {
        "archive": archive.name, "archive_sha256": sha256(archive), "bytes": archive.stat().st_size,
        "files": [{"path": p.relative_to(HERE).as_posix(), "sha256": sha256(p)} for p in files],
        "omitted": ["course credentials", "SSH keys", "pretrained model weights", "training checkpoints", "raw neural recordings"],
        "not_uploaded": True})
    print("Prepared", archive, archive.stat().st_size, "bytes; not uploaded")


if __name__ == "__main__":
    main()
