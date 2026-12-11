"""Create local tables, a figure, and a paired block-bootstrap summary from verified results."""
import csv
import json
import os
from pathlib import Path

from experiment_common import atomic_json, load_candidates, normalize, trial_id, word_edits
from analyze_results import evaluate


def csv_file(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    root = Path(__file__).resolve().parent
    os.environ.setdefault("MPLCONFIGDIR", str(root / "cache/matplotlib"))
    (root / "cache/matplotlib").mkdir(parents=True, exist_ok=True)
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = root / "results/full_validation"
    remote = out / "remote"
    verification = json.loads((out / "local_verification.json").read_text())
    if not verification["passed"]:
        raise ValueError("Results have not passed local verification")
    comparison = json.loads((remote / "comparison/comparison.json").read_text())
    primary = [r for r in comparison["rows"] if r["top_k"] == 10]
    methods = ["no_neural", "qwen", "opt"]
    primary.sort(key=lambda r: methods.index(r["method"]))
    frozen = load_candidates(root / "inputs/candidates.json")
    split = json.loads((root / "prepared/split.json").read_text())
    predictions = json.loads((remote / "comparison/predictions.json").read_text())
    scores, metadata = {}, {}
    for method in ["qwen", "opt"]:
        path = remote / f"scores/{method}_scores.jsonl"
        scores[method] = {r["trial_id"]: r for r in map(json.loads, path.read_text().splitlines())}
        metadata[method] = json.loads(path.with_suffix(".metadata.json").read_text())
    descriptive = []
    for row in primary:
        metric = evaluate(frozen["trials"], frozen["summary"]["acoustic_scale"], row["alpha"], scores.get(row["method"]), 10)
        descriptive.append({"method": row["method"], "alpha_development_selected": row["alpha"], **metric,
                            "scope": "all official validation including LM development; descriptive only"})
    csv_file(out / "all_validation_descriptive.csv", descriptive)
    csv_file(out / "primary_comparison.csv", primary)
    # Resample complete recording blocks, pairing all methods on identical blocks.
    reference_by_id = {trial_id(r): r for r in frozen["trials"]}
    eval_rows = [r for r in frozen["trials"] if split["assignments"][trial_id(r)] == "evaluation"]
    blocks = sorted({(r["session"], int(r["block"])) for r in eval_rows})
    index = {b: i for i, b in enumerate(blocks)}
    words = np.zeros(len(blocks), dtype=np.int64)
    errors = np.zeros((3, len(blocks)), dtype=np.int64)
    for r in eval_rows:
        words[index[(r["session"], int(r["block"]))]] += len(normalize(r["reference_text"]).split())
    for pred in predictions:
        if pred["top_k"] != 10:
            continue
        r = reference_by_id[pred["trial_id"]]
        b = index[(r["session"], int(r["block"]))]
        errors[methods.index(pred["method"]), b] += word_edits(normalize(r["reference_text"]).split(), normalize(pred["prediction"]).split())
    for i, row in enumerate(primary):
        if int(errors[i].sum()) != row["word_edits"] or int(words.sum()) != row["reference_words"]:
            raise ValueError("Prediction-level edits disagree with primary comparison")
    rng = np.random.default_rng(661)
    draws = rng.integers(0, len(blocks), size=(2000, len(blocks)))
    denominators = words[draws].sum(1)
    resampled = np.stack([e[draws].sum(1)/denominators for e in errors])
    delta = resampled[1]-resampled[2]
    bootstrap = {"unit": "session/block", "blocks": len(blocks), "replicates": 2000, "seed": 661,
        "scope": "Conditional on these validation blocks and fixed development-selected weights; not population/clinical generalization",
        "qwen_minus_opt_wer": primary[1]["wer"]-primary[2]["wer"],
        "qwen_minus_opt_wer_ci95": np.quantile(delta, [.025, .975]).tolist(),
        "method_wer_ci95": {m: np.quantile(resampled[i], [.025, .975]).tolist() for i, m in enumerate(methods)}}
    atomic_json(out / "paired_block_bootstrap.json", bootstrap)
    timing = []
    for method in ["qwen", "opt"]:
        cached = list(scores[method].values())
        path = remote / f"scores/{method}_scores.runs.jsonl"
        runs = list(map(json.loads, path.read_text().splitlines()))
        timing.append({"method": method, "trials": len(cached),
            "parameter_count": metadata[method]["parameter_count"],
            "parameter_storage_mib": metadata[method]["parameter_storage_mib"],
            "total_scoring_seconds_excluding_warmup": sum(r["timing"]["scoring_seconds_excluding_warmup"] for r in cached),
            "total_warmup_compile_seconds": sum(r["timing"]["warmup_compile_seconds"] for r in cached),
            "model_load_seconds_all_invocations": sum(r["load_seconds"] for r in runs),
            "xla_runtime_peak_used_mib": max(r["memory"].get("xla_runtime_peak_used_mib", 0) for r in cached),
            "maximum_sampled_xla_current_used_mib": max(r["memory"]["xla_memory_sample"]["bytes_used"] for r in cached)/2**20,
            "maximum_host_process_peak_rss_mib": max(r["memory"]["process_peak_rss_mib"] for r in cached)})
    csv_file(out / "timing_memory_summary.csv", timing)
    labels = ["No neural", "Qwen 0.5B", "OPT 6.7B"]
    colors = ["#74839A", "#26868C", "#C87C36"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    values = [r["wer"]*100 for r in primary]
    axes[0].bar(labels, values, color=colors)
    axes[0].axhline(primary[0]["oracle_wer"]*100, color="#444444", linestyle="--", linewidth=1, label="Top-10 oracle")
    axes[0].set_ylabel("Word error rate (%)")
    axes[0].set_ylim(0, max(values)+7)
    axes[0].legend(frameon=False, fontsize=8)
    for i, val in enumerate(values): axes[0].text(i, val+.5, f"{val:.2f}%", ha="center", fontsize=9)
    latency = [r["reranking_ms_p50"] for r in primary]
    axes[1].bar(labels, latency, color=colors)
    axes[1].set_yscale("log")
    axes[1].set_ylabel("Median reranking time (ms, log scale)")
    axes[1].set_ylim(min(latency)*.4, max(latency)*3)
    for i, val in enumerate(latency): axes[1].text(i, val*1.15, f"{val:.3g}", ha="center", fontsize=9)
    memory = [r["parameter_storage_mib"]/1024 for r in primary]
    axes[2].bar(labels, memory, color=colors)
    axes[2].set_ylabel("LM parameter storage (GiB)")
    for i, val in enumerate(memory): axes[2].text(i, val+max(memory)*.02, f"{val:.2f}", ha="center", fontsize=9)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", labelsize=9)
    fig.suptitle("Fixed top-10 candidates: 1,160 evaluation trials; 266 development trials", fontsize=12)
    fig.savefig(out / "validation_comparison.png", dpi=180)
    plt.close(fig)
    state_path = out / "session_status.json"
    session = json.loads(state_path.read_text())["session"] if state_path.exists() else {}
    report = {"status": "validation_complete_locally_verified", "scored_trials_per_model": 1426,
        "candidate_scores_per_model": 14133, "development_trials": 266, "evaluation_trials": 1160,
        "candidate_generator": frozen["summary"], "primary_top10_evaluation": primary,
        "all_validation_descriptive": descriptive, "timing_memory": timing, "paired_block_bootstrap": bootstrap,
        "same_precision": "bfloat16", "same_batch_size": 2, "same_device": "one v6e-1 TPU",
        "reservation_hours": 2, "reservation_usd": 2.70, "session": session,
        "model_revisions": {k: m["resolved_model_revision"] for k, m in metadata.items()},
        "limitations": comparison["limitations"] + [
            "Only the supplied GRU/1-gram frozen candidates were rescored. TCN candidates and original 5-gram reproduction are outside this run.",
            "XLA runtime memory peak includes loading/warmup and transient weight placement; parameter storage is separate."]}
    atomic_json(out / "final_report.json", report)
    print(json.dumps(primary, indent=2))


if __name__ == "__main__":
    main()
