# Supplemental experiments

All paths are relative to the enclosing ECE Final Project. No Codex workspace, API, cloud reservation, model training or candidate regeneration is required. The existing local Qwen/OPT snapshots are stored as independent files under `models/`, not symlinks to a global cache. `models/manifest.json` records their original revisions.

## Run actual measurements

Use the original local environment with PyTorch, Transformers, Accelerate, NumPy, h5py, SciPy, PyYAML, psutil and plotting/notebook packages. The missing editdistance wheel was installed into `runtime/python_packages/` inside this project.

From the project root:

```bash
python run_project.py supplemental_experiments/replay_benchmark.py --device mps --trials 30 --repeats 2
python run_project.py supplemental_experiments/topk_benchmark.py --device mps --precision bfloat16 --trials 30 --repeats 3
python run_project.py supplemental_experiments/make_figures.py
```

Each default benchmark creates a new timestamped output directory under `supplemental_experiments/results/`. Completed-run markers select what the notebook displays. The Top-K script supports resuming the same configuration with `--output-dir <existing-project-relative-directory>`; it reloads models but skips already recorded timing tasks. Do not run the benchmarks concurrently on the same accelerator.

`supplemental_validation.ipynb` is a read-only results viewer. Run All reads saved measurements; it does not rerun benchmarks.

## Causal replay

Thirty deterministic length quantiles include shortest/longest validation inputs and short/medium/long groups. Both released GRU and trained TCN use FP32, batch 1, the same 4-frame arrivals, and two repeats. The GRU implementation caches Gaussian history, overlapping input patches, and recurrent hidden state. GRU state is initialized using its trained h0 and reset between trials. TCN uses its existing cached convolutions. Full/stream output parity is checked on every measured trial; preflight checks additionally use chunk sizes 1,4,17,51 and future-input perturbation.

Times include raw chunk transfer, preprocessing, cached forward and synchronization. The replay simulates an arrival queue without sleeping. Report both compute-over-interval and queued deadline-miss fractions, p95 latency, total compute/signal ratio, and the 440 ms input-window wait (480 ms to the first chunk-aligned output). This is neural-stage feasibility, not a complete real-time text decoder.

## Top-K

The original candidate order and original development-selected alpha for each model/K remain fixed. The full 1160-trial evaluation WER is independently recomputed from the original BF16 TPU caches. Thirty shared evaluation trials with ten candidates are selected by candidate length for timing. K=1,5,10 are actually scored anew with the original scoring functions, same local immutable model revisions, BF16, batch 2, bucket sizes 32/64/128/256, and three repeats. K order is deterministically shuffled within each trial/repeat. All needed buckets are warmed first; recorded timed calls must have zero warmup. Actual scoring wall time includes tokenization, padding, transfers, forward, score transfer and final selection. The summary aggregates the median repeat time per trial.

Cached full-set WER and new MPS timing are explicitly separate measurement scopes. The original TPU comparison is not overwritten. Sample fresh-versus-cached selection agreement and score deltas are exported. Memory counters, if present, are labeled as samples; they are not total-system peaks.

## Files

- `replay_benchmark.py`, `topk_benchmark.py`: actual benchmark code.
- `common.py`: project-local paths, provenance, deterministic sampling and I/O.
- `make_figures.py`: plots saved results only.
- `results/replay_*/`: manifest, cache/causality checks, per-chunk/per-trial CSV, grouped comparison.
- `results/topk_*/`: manifest, actual forward timing JSONL including fresh scores, full-set WER, summary, load/warmup metadata.
- `results/latest_replay.json`, `latest_topk.json`: pointers to completed runs, using project-relative paths.

## Completed local run

`results/replay_mps_30/` contains the completed 30-trial, two-repeat matched GRU/TCN replay. `results/topk_mps_30/` contains all 810 timing records (30 trials x 3 methods x 3 K values x 3 repeats) and the nine full-evaluation accuracy rows. `results/verification.json` independently verifies completeness and aggregate calculations. `results/environment.json` records the local package versions and hardware. `verify_supplemental.py` reruns these checks without loading models.

One TCN chunk exceeded its arrival deadline in the completed replay; that observation is retained in the trace and summary. The model's small p95 compute time does not imply zero worst-case misses. All measured replay greedy predictions matched their full-trial counterparts.
