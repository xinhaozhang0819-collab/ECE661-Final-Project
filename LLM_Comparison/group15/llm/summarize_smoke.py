"""Summarize exactly three real Qwen smoke trials, never a full benchmark."""
import argparse
import json
import math
from pathlib import Path

from experiment_common import atomic_json, choose, load_candidates, normalize, sha256, trial_id, word_edits


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidates", type=Path, default=Path("inputs/candidates.json"))
    p.add_argument("--scores", type=Path, default=Path("results/qwen_scores.jsonl"))
    p.add_argument("--output", type=Path, default=Path("results/qwen_smoke_summary.json"))
    args = p.parse_args()
    frozen = load_candidates(args.candidates)
    metadata = json.loads(args.scores.with_suffix(".metadata.json").read_text())
    if metadata["configuration"]["candidate_sha256"] != sha256(args.candidates):
        raise ValueError("Candidate hash changed")
    scored = [json.loads(line) for line in args.scores.read_text().splitlines() if line.strip()]
    rows = frozen["trials"][:3]
    if [r["trial_id"] for r in scored] != [trial_id(r) for r in rows]:
        raise ValueError("Smoke must contain exactly the first three frozen trials")
    summary_rows = []
    errors = baseline_errors = words = 0
    for row, cached in zip(rows, scored):
        scores = cached["neural_scores"]
        if len(scores) != len(row["candidates"]) or not all(math.isfinite(x) for x in scores):
            raise ValueError("Missing/nonfinite candidate likelihoods")
        baseline, _ = choose(row, frozen["summary"]["acoustic_scale"])
        predicted, rank = choose(row, frozen["summary"]["acoustic_scale"], .55, scores)
        reference = normalize(row["reference_text"]).split()
        nerrors = word_edits(reference, normalize(predicted).split())
        base_errors = word_edits(reference, normalize(baseline).split())
        words += len(reference)
        errors += nerrors
        baseline_errors += base_errors
        summary_rows.append({"trial_id": trial_id(row), "reference": row["reference_text"],
            "no_neural_prediction": baseline, "qwen_prediction": predicted, "selected_rank": rank,
            "candidates_scored": len(scores), "word_edits": nerrors, "reference_words": len(reference),
            "timing": cached["timing"], "memory": cached["memory"]})
    runs_path = args.scores.with_suffix(".runs.jsonl")
    runs = [json.loads(line) for line in runs_path.read_text().splitlines()] if runs_path.exists() else []
    result = {"passed": True, "experiment": "three-trial Qwen pretrained device smoke",
        "not_a_benchmark": True, "alpha": .55, "alpha_note": "Untuned teammate default for smoke only",
        "trials": len(rows), "candidates_scored": sum(len(r["neural_scores"]) for r in scored),
        "candidate_sha256": sha256(args.candidates), "device": metadata["configuration"]["device_type"],
        "precision": metadata["configuration"]["precision"],
        "model_revision": metadata["resolved_model_revision"], "parameter_storage_mib": metadata["parameter_storage_mib"],
        "parameter_count": metadata["parameter_count"], "device_placement": metadata.get("device_placement"),
        "qwen_smoke_wer": errors/words, "no_neural_smoke_wer": baseline_errors/words,
        "reference_words": words, "total_warmup_compile_seconds": sum(r["timing"]["warmup_compile_seconds"] for r in scored),
        "total_scoring_seconds_excluding_warmup": sum(r["timing"]["scoring_seconds_excluding_warmup"] for r in scored),
        "load_runs": runs, "trial_details": summary_rows}
    atomic_json(args.output, result)
    print(json.dumps({k: v for k, v in result.items() if k != "trial_details"}, indent=2))


if __name__ == "__main__":
    main()
