"""Verify complete retrieved score caches and recompute the reported WER."""
import json
import math
from pathlib import Path

from analyze_results import evaluate
from experiment_common import MODELS, atomic_json, load_candidates, sha256, trial_id


def main():
    root = Path(__file__).resolve().parent
    out = root / "results/full_validation"
    remote = out / "remote"
    frozen = load_candidates(root / "inputs/candidates.json")
    split = json.loads((root / "prepared/split.json").read_text())
    revisions = json.loads((root / "inputs/model_revisions.json").read_text())
    driver = json.loads((remote / "driver_status.json").read_text())
    assert driver["state"] == "complete", "Driver did not finish"
    assert all(s["return_code"] == 0 for s in driver["stages"])
    expected_ids = [trial_id(r) for r in frozen["trials"]]
    assert len(expected_ids) == 1426
    total_candidates = sum(len(r["candidates"]) for r in frozen["trials"])
    assert total_candidates == 14133
    input_hash = sha256(root / "inputs/candidates.json")
    assert split["candidate_sha256"] == input_hash
    assert driver["split_sha256"] == sha256(root / "prepared/split.json")
    caches, metadatas = {}, {}
    for method in ["qwen", "opt"]:
        file = remote / f"scores/{method}_scores.jsonl"
        cached = [json.loads(line) for line in file.read_text().splitlines() if line.strip()]
        metadata = json.loads(file.with_suffix(".metadata.json").read_text())
        config = metadata["configuration"]
        assert [r["trial_id"] for r in cached] == expected_ids
        assert config["candidate_sha256"] == input_hash
        assert config["implementation_sha256"] == sha256(root / "score_candidates.py")
        assert config["model"] == MODELS[method] and metadata["resolved_model_revision"] == revisions[method]
        assert config["device_type"] == "xla" and config["precision"] == "bfloat16" and config["batch_size"] == 2
        assert sum(len(r["neural_scores"]) for r in cached) == total_candidates
        for r, source in zip(cached, frozen["trials"]):
            assert len(r["neural_scores"]) == len(source["candidates"])
            assert all(math.isfinite(x) for x in r["neural_scores"])
        assert metadata["device_placement"]["parameters_before_placement"] == metadata["parameter_count"]
        assert metadata["device_placement"]["input_output_tied_after"] is True
        runs = [json.loads(line) for line in file.with_suffix(".runs.jsonl").read_text().splitlines()]
        assert runs[-1]["complete"] is True
        caches[method] = {r["trial_id"]: r for r in cached}
        metadatas[method] = metadata
    configs = [m["configuration"] for m in metadatas.values()]
    for key in ["device_type", "precision", "batch_size", "buckets", "text_case", "start_token", "append_eos", "torch", "transformers", "runtime_topology"]:
        assert configs[0][key] == configs[1][key], f"Comparison differs on {key}"
    report = json.loads((remote / "comparison/comparison.json").read_text())
    dev = [r for r in frozen["trials"] if split["assignments"][trial_id(r)] == "development"]
    val = [r for r in frozen["trials"] if split["assignments"][trial_id(r)] == "evaluation"]
    assert len(dev) == 266 and len(val) == 1160
    assert len(report["rows"]) == 9
    for row in report["rows"]:
        scores = caches.get(row["method"])
        actual = evaluate(val, frozen["summary"]["acoustic_scale"], row["alpha"], scores, row["top_k"])
        for key in ["trials", "reference_words", "word_edits", "wer", "oracle_wer"]:
            assert row[key] == actual[key], f"Report mismatch: {row['method']} {key}"
        sweep = report["development_alpha_sweeps"][f"{row['method']}/top{row['top_k']}"]
        for point in sweep:
            actual_dev = evaluate(dev, frozen["summary"]["acoustic_scale"], point["alpha"], scores, row["top_k"])
            assert actual_dev["wer"] == point["wer"]
        best = min(sweep, key=lambda x: (x["wer"], x["alpha"]))
        assert row["alpha"] == best["alpha"]
    result = {"passed": True, "scored_trials_per_model": 1426, "candidate_scores_per_model": 14133,
              "development_trials": 266, "evaluation_trials": 1160, "comparison_rows_recomputed": 9,
              "all_scores_finite": True, "same_precision_batch_candidates_and_source": True,
              "model_revisions_verified": revisions, "source_sha256": sha256(root / "score_candidates.py"),
              "alpha_selection_recomputed_from_development_only": True}
    atomic_json(out / "local_verification.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
