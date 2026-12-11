# ECE Final Project

Portable code, frozen candidates, cached LM scores and verified experiment results. Large neural data, logits and trained weights are deliberately excluded. Start with [DATA_SETUP.md](DATA_SETUP.md) for what runs immediately and how to restore external artifacts.

## Locations

| Path | Purpose |
| --- | --- |
| `third_party/nejm-brain-to-text/` | Unmodified upstream subset, metadata CSV and 1-gram TLG/word assets. `SOURCE.json` records the pinned source commit and file hashes. |
| `hdf5_data_final/` | Existing neural dataset. The second copy is not used. |
| `t15_pretrained_rnn_baseline/checkpoint/` | Existing official GRU checkpoint and configuration. |
| `onegram_reranking_1426/` | Existing GRU logits, validation metadata and canonical candidates. |
| `TCN/` | TCN code, trained weights and saved comparison results. |
| `LLM_Comparison/group15/llm/` | Formal language comparison code and saved results. Its frozen `inputs/candidates.json` matches the canonical candidate file. |
| `results/gru_training_checks/` | New GRU smoke-test runs; no outputs go to a Codex workspace. |
| `cache/` | New Hugging Face/PyTorch downloads, plotting cache and temporary files. Existing global model caches are not copied or deleted. |

## Local use

Install the supported PyTorch for your environment, then `python -m pip install -r requirements.txt`. Large-artifact-dependent commands require the inputs listed in DATA_SETUP.md.

Use the existing Python/Jupyter environment with the required packages installed. Launch Jupyter from this folder, then open the candidate notebook or the executed LLM comparison notebook. Notebooks also search their enclosing folders. If the notebook kernel starts elsewhere, set `ECE_PROJECT_ROOT` to the moved project's root before running its setup cell.

For scripts, use the project-local launcher from this directory:

```bash
python run_project.py LLM_Comparison/group15/llm/verify_full_validation.py
python run_project.py LLM_Comparison/group15/llm/prepare_experiments.py
```

The first command verifies existing scores and does not run either language model. The second audits the local GRU/TCN exports and writes to `LLM_Comparison/group15/llm/results/input_audit/`, leaving the historical `prepared/` records intact.

`run_project.py` makes relative arguments relative to this project root and puts runtime caches here. Use it for future `score_candidates.py` runs as well; Hugging Face model identifiers still refer to downloadable external pretrained models. Python packages and CUDA/MPS runtimes remain installed in your selected environment.

`onegram_local_mps_check.ipynb` retains its existing behavior: reuse GRU exports, generate candidates on MPS, then stop after saving `candidates.json`. It does not run the LMs. Running all its cells regenerates the candidate file, so merely inspecting saved results does not require Run All.

The TCN module's `run(data_dir, baseline_dir, directory, cfg)` still takes explicit directories. Pass paths under this project, and select a **new** output subfolder for any future training run to keep existing results intact. TCN training still requires CUDA; path migration does not convert it to MPS.

## Preserved experiment provenance

Saved metrics, logits, candidate lists, model scores, source snapshots, source hashes and historical cloud-session logs are unchanged. Old paths in historical logs describe where the original run happened; they are not active dependencies. Cloud provisioning/SSH scripts describe the earlier course TPU environment and are not entry points for local Mac execution. Use the local launcher and notebooks above for ongoing work.

The original formal `score_candidates.py` is byte-for-byte unchanged so its recorded implementation hash still verifies. `onegram_rerank_worker.py` is the earlier worker, not the formal comparison implementation.

## Source attribution

Official GRU, data helpers and graph assets: Neuroprosthetics-Lab/nejm-brain-to-text, commit `980a5b7e96392210edf976d76bdb5d15d2e0e62b`. Upstream README and language-model license are included in `third_party/`. The dataset and official checkpoint are the existing Dryad release, not newly generated files.

## Supplemental causal replay and Top-K measurements

See `supplemental_experiments/README.md` and `supplemental_validation.ipynb`. New benchmark code and all outputs live under `supplemental_experiments/`. The local Qwen and OPT snapshots have now been copied into `models/` as independent files at the original pinned revisions; no global model cache is needed by the supplemental benchmarks. Their model weights remain excluded from Git.

## Portable paths and GitHub handoff

Active experiment code resolves inputs and outputs relative to this repository or
its own script directory. Start Jupyter from the repository; no named Desktop,
Codex workspace, Drive folder or course mount is required. System executable
locations, URLs and paths recorded in historical results are not data dependencies.
Cloud helpers use script-local `.remote/` defaults; an ephemeral backup is not a
persistent storage guarantee. Set the relevant `ECE_REMOTE_*` directory options
for your already-running machine. No cloud helper is run by the upload process.

`TCN/ECE661_TCN_vs_GRU.ipynb` now reads the existing flat `TCN/` original run and
uses `TCN/run_20261209_matched_c855/` for the wider run. The complete wider run is now imported locally; its small audit/results files
are included in the GitHub handoff. Large binary artifacts remain external.
See `DATA_SETUP.md` for excluded datasets, weights and logits. The GitHub upload
folder is a compact code/results handoff, not a self-contained training dataset.

## Parameter-matched TCN update

`TCN/run_20261209_matched_c855/` adds the 855-channel capacity-matched experiment.
`TCN/neural_comparison.csv` uses the three-model clean T4 benchmark. All three
PERs were independently verified from the complete local saved logits. GitHub-only
users can recompute saved-sequence PER with
`python TCN/verify_saved_per.py --metadata-only`. See `TCN/neural_verification.json`
for the verification scope and DATA_SETUP.md for restoring large artifacts.
