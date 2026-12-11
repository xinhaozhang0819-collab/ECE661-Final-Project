"""Rerank cached scores, tune on development blocks, evaluate remaining blocks."""
import argparse
import csv
import json
import time
from pathlib import Path

from experiment_common import atomic_json, choose, load_candidates, normalize, sha256, trial_id, word_edits


def evaluate(rows, scale, alpha, scores, top_k):
    errors = words = oracle = 0
    for row in rows:
        ref = normalize(row["reference_text"]).split()
        lm = scores[trial_id(row)]["neural_scores"] if scores is not None else None
        prediction, _ = choose(row, scale, alpha, lm, top_k)
        errors += word_edits(ref, normalize(prediction).split())
        oracle += min((word_edits(ref, normalize(c["text"]).split()) for c in row["candidates"][:top_k]), default=len(ref))
        words += len(ref)
    return {"trials": len(rows), "word_edits": errors, "reference_words": words,
            "wer": errors/words if words else None, "oracle_wer": oracle/words if words else None}


def percentile(values, fraction):
    if not values:
        return None
    values = sorted(values)
    at = (len(values)-1)*fraction
    lower = int(at)
    upper = min(lower+1, len(values)-1)
    return values[lower]+(values[upper]-values[lower])*(at-lower)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidates", type=Path)
    p.add_argument("--split", type=Path, required=True)
    p.add_argument("--scores", type=Path, nargs="*", default=[])
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--top-k", type=int, nargs="+", default=[1, 5, 10])
    p.add_argument("--alphas", type=float, nargs="+", default=[i/10 for i in range(11)])
    args = p.parse_args()
    if min(args.top_k) < 1 or any(a < 0 or a > 1 for a in args.alphas):
        p.error("top-K must be positive; alpha must be between 0 and 1")
    frozen = load_candidates(args.candidates)
    split = json.loads(args.split.read_text(encoding="utf-8"))
    if split["candidate_sha256"] != sha256(args.candidates):
        raise ValueError("Split manifest belongs to a different candidate file")
    assignments = split["assignments"]
    subsets = {s: [r for r in frozen["trials"] if assignments[trial_id(r)] == s]
               for s in ["development", "evaluation"]}
    expected = {trial_id(r): len(r["candidates"]) for r in frozen["trials"]}
    scale = frozen["summary"]["acoustic_scale"]
    methods = {"no_neural": (None, None)}
    for path in args.scores:
        meta = json.loads(path.with_suffix(".metadata.json").read_text(encoding="utf-8"))
        if meta["configuration"]["candidate_sha256"] != sha256(args.candidates):
            raise ValueError("Neural cache belongs to different candidates")
        cached = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        scores = {r["trial_id"]: r for r in cached}
        if len(scores) != len(cached) or set(scores) != set(expected):
            raise ValueError("Need exactly one score record for every trial; smoke/partial caches cannot be evaluated")
        if any(len(scores[k]["neural_scores"]) != n for k, n in expected.items()):
            raise ValueError("Candidate count differs from cached scores")
        method = meta["configuration"]["method"]
        if method in methods:
            raise ValueError("Multiple caches for one method; use separate report directories")
        methods[method] = (scores, meta)
    table, predictions, sweeps = [], [], {}
    for name, (scores, meta) in methods.items():
        for k in args.top_k:
            trials = []
            for alpha in ([0.0] if scores is None else sorted(set(args.alphas))):
                metrics = evaluate(subsets["development"], scale, alpha, scores, k)
                trials.append({"alpha": alpha, **metrics})
            best = min(trials, key=lambda r: (r["wer"], r["alpha"]))
            sweeps[f"{name}/top{k}"] = trials
            result = evaluate(subsets["evaluation"], scale, best["alpha"], scores, k)
            row = {"method": name, "top_k": k, "alpha": best["alpha"], "dev_wer": best["wer"], **result}
            # Same-host CPU selection timing; reference edit distance is outside
            # this region. Add cached tokenization/forward time for neural methods.
            selection_times, combined_times = [], []
            for r in subsets["evaluation"]:
                lm = scores[trial_id(r)]["neural_scores"] if scores is not None else None
                measured = []
                for _ in range(3):
                    start = time.perf_counter_ns()
                    choose(r, scale, best["alpha"], lm, k)
                    measured.append((time.perf_counter_ns()-start)/1e6)
                selection = percentile(measured, .5)
                selection_times.append(selection)
                neural_time = scores[trial_id(r)]["timing"]["scoring_seconds_excluding_warmup"]*1000 if scores is not None else 0.0
                combined_times.append(selection+neural_time)
            row.update(candidate_selection_cpu_ms_p50=percentile(selection_times, .5),
                       candidate_selection_cpu_ms_p95=percentile(selection_times, .95),
                       reranking_ms_p50=percentile(combined_times, .5), reranking_ms_p95=percentile(combined_times, .95))
            if scores is not None:
                times = [scores[trial_id(r)]["timing"]["scoring_seconds_excluding_warmup"]*1000 for r in subsets["evaluation"]]
                row.update(score_all_candidates_ms_p50=percentile(times, .5),
                    score_all_candidates_ms_p95=percentile(times, .95),
                    warmup_compile_seconds=sum(r["timing"]["warmup_compile_seconds"] for r in scores.values()),
                    parameter_storage_mib=meta["parameter_storage_mib"],
                    device=meta["configuration"]["device_type"], precision=meta["configuration"]["precision"])
                cuda_peaks = [r["memory"]["cuda_peak_allocated_mib"] for r in scores.values() if "cuda_peak_allocated_mib" in r["memory"]]
                row["cuda_peak_allocated_mib"] = max(cuda_peaks) if cuda_peaks else None
                xla_peaks = [r["memory"]["xla_runtime_peak_used_mib"] for r in scores.values() if "xla_runtime_peak_used_mib" in r["memory"]]
                row["xla_runtime_peak_used_mib"] = max(xla_peaks) if xla_peaks else None
            else:
                row.update(parameter_storage_mib=0.0, device="cpu", precision=None)
            table.append(row)
            for r in subsets["evaluation"]:
                lm = scores[trial_id(r)]["neural_scores"] if scores else None
                prediction, rank = choose(r, scale, best["alpha"], lm, k)
                predictions.append({"method": name, "top_k": k, "alpha": best["alpha"],
                    "trial_id": trial_id(r), "reference": r["reference_text"], "prediction": prediction, "rank": rank})
    report = {"candidate_sha256": sha256(args.candidates), "split_sha256": sha256(args.split),
        "rows": table, "development_alpha_sweeps": sweeps,
        "limitations": [split["caveat"], "Top-K is an accuracy analysis of frozen generator order; all-candidate cache timing does not measure top-K speedups.",
            "Candidate generation, model loading and compilation are excluded from steady scoring latency.",
            "Rescoring alpha is selected on development blocks only; no acoustic-scale retuning here.",
            "No-neural is acoustic + n-gram, not raw phoneme greedy decoding."]}
    report["limitations"].append("Combined reranking latency adds separately measured host selection to cached tokenization/forward time; selection uses the median of three repeats. This is not an end-to-end replay measurement.")
    atomic_json(args.output_dir / "comparison.json", report)
    atomic_json(args.output_dir / "predictions.json", predictions)
    fields = list(dict.fromkeys(k for row in table for k in row))
    with (args.output_dir / "comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(table)
    print(json.dumps(table, indent=2))


if __name__ == "__main__":
    main()
