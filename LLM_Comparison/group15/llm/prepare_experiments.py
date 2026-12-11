"""Audit supplied artifacts and prepare local inputs; never launch cloud compute."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from experiment_common import atomic_json, choose, load_candidates, normalize, sha256, trial_id, word_edits

HERE = Path(__file__).resolve().parent


def make_split(rows):
    # Entire recording blocks stay together. This is an LM development split of
    # the existing validation set, not an independent neural-model test set.
    groups = sorted({(r["session"], int(r["block"])) for r in rows})
    ranked = sorted(groups, key=lambda g: hashlib.sha256(
        f"ece661-jason-lm-v1/{g[0]}/{g[1]}".encode()).hexdigest())
    dev_groups = set(ranked[:max(1, round(len(groups)*0.2))])
    assignments = {trial_id(r): "development" if (r["session"], int(r["block"])) in dev_groups
                   else "evaluation" for r in rows}
    if len(set(assignments.values())) != 2:
        raise ValueError("Need both development and evaluation blocks")
    return {"name": "lm_validation_blocks_v1", "seed": "ece661-jason-lm-v1",
            "unit": "session/block", "development_fraction_of_blocks": 0.2,
            "caveat": "Subsets of official validation, already used in neural model selection; not an independent test set.",
            "assignments": assignments}


def candidate_audit(frozen, assignments):
    scale = frozen["summary"]["acoustic_scale"]
    results = {}
    for subset in ["all", "development", "evaluation"]:
        rows = [r for r in frozen["trials"] if subset == "all" or assignments[trial_id(r)] == subset]
        words = sum(len(normalize(r["reference_text"]).split()) for r in rows)
        errors = oracle = ties = 0
        for row in rows:
            ref = normalize(row["reference_text"]).split()
            prediction, _ = choose(row, scale)
            errors += word_edits(ref, normalize(prediction).split())
            oracle += min((word_edits(ref, normalize(c["text"]).split()) for c in row["candidates"]), default=len(ref))
            scores = [scale*c["acoustic_score"]+c["ngram_score"] for c in row["candidates"]]
            ties += bool(scores) and len(set(scores)) == 1
        results[subset] = {"trials": len(rows), "reference_words": words,
            "no_neural_word_edits": errors, "no_neural_wer": errors/words,
            "oracle_word_edits": oracle, "oracle_wer": oracle/words,
            "empty_lists": sum(not r["candidates"] for r in rows),
            "all_baseline_scores_tied": ties,
            "candidate_count_histogram": dict(sorted(Counter(len(r["candidates"]) for r in rows).items()))}
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-dir", type=Path, default=HERE.parents[2])
    p.add_argument("--output-dir", type=Path, default=HERE / "results/input_audit")
    args = p.parse_args()
    project, out = args.project_dir.resolve(), args.output_dir.resolve()
    group = project / "onegram_reranking_1426"
    tcn_dir = project / "TCN"
    out.mkdir(parents=True, exist_ok=True)
    candidate_path = group / "candidates.json"
    frozen = load_candidates(candidate_path)
    refs = json.loads((group / "validation_trials.json").read_text(encoding="utf-8"))
    expected = [(trial_id(r), r["reference_text"]) for r in refs["trials"]]
    if [(trial_id(r), r["reference_text"]) for r in frozen["trials"]] != expected:
        raise ValueError("Candidate trial order or references differ from supplied GRU validation")
    # Use project-local TCN exports; do not extract or duplicate a training ZIP.
    names = ["tcn_experiment.py", "comparison.json", "run_manifest.json", "results_report.txt",
             "validation_trials_tcn.json", "tcn_logits.npz", "preflight_checks.json"]
    for name in names:
        if not (tcn_dir / name).is_file():
            raise FileNotFoundError(tcn_dir / name)
    tcn = json.loads((tcn_dir / "validation_trials_tcn.json").read_text(encoding="utf-8"))
    if [(trial_id(r), r["reference_text"]) for r in tcn["trials"]] != expected:
        raise ValueError("TCN trial order or references differ from GRU")
    # Verify original phoneme ordering, offsets and finite logits without pickle.
    import numpy as np
    checks = {}
    for name, path, rows in [("gru", group / "gru_logits.npz", refs["trials"]),
                              ("tcn", tcn_dir / "tcn_logits.npz", tcn["trials"])]:
        with np.load(path, allow_pickle=False) as data:
            logits, offsets, phones = data["logits"], data["offsets"], data["phonemes"]
            if offsets.shape != (len(rows)+1,) or offsets[0] != 0 or offsets[-1] != len(logits):
                raise ValueError(f"Invalid offsets in {name}")
            if not np.array_equal(np.diff(offsets), [r["logits_length"] for r in rows]):
                raise ValueError(f"Trial lengths differ in {name}")
            if logits.shape[1] != 41 or not np.isfinite(logits).all() or phones[0] != "BLANK" or phones[-1].strip() != "|":
                raise ValueError(f"Invalid raw phoneme logits in {name}")
            checks[name] = {"shape": list(logits.shape), "dtype": str(logits.dtype), "trial_order_verified": True}
    candidate_hash = sha256(candidate_path)
    split = make_split(refs["trials"])
    split["candidate_sha256"] = candidate_hash
    atomic_json(out / "split.json", split)
    audit = {"candidate_sha256": candidate_hash, "generator": frozen["summary"],
             "subsets": candidate_audit(frozen, split["assignments"]), "logit_checks": checks,
             "scope": "Local neural-export and frozen-candidate audit; TCN rescoring is outside the separate LM comparison."}
    atomic_json(out / "audit.json", audit)
    files = [candidate_path, group / "validation_trials.json", group / "gru_logits.npz"] + [tcn_dir / n for n in names]
    atomic_json(out / "input_manifest.json", {"files": [{"path": str(f.relative_to(project)), "sha256": sha256(f), "bytes": f.stat().st_size} for f in files],
        "split_sha256": sha256(out / "split.json"), "source": "project-local GRU and TCN exports"})
    print(json.dumps(audit["subsets"], indent=2))
    print("Verified GRU/TCN logits and trial IDs. Prepared files:", out)


if __name__ == "__main__":
    main()
