# Data and model artifacts (not included in GitHub upload)

All locations below are relative to the repository root. Keep `.ece_project_root`.
No original workstation, Codex workspace, Drive folder name or course mount is needed.
Move or clone the folder anywhere; start Jupyter with this folder as its working
directory. `ECE_PROJECT_ROOT` is an optional override. No large downloads occur
when inspecting saved notebook outputs or verifying cached language results.

## Available without raw recordings or model weights

- Frozen GRU / 1-gram candidates: `onegram_reranking_1426/candidates.json`.
- Reference/phoneme records: `onegram_reranking_1426/validation_trials.json`
  and `TCN/validation_trials_tcn.json`.
- Formal LM code/results: `LLM_Comparison/group15/llm/`.
- Replay and actual Top-K timing records: `supplemental_experiments/results/`.
- Original upstream helper subset and 1-gram graph: `third_party/nejm-brain-to-text/`.

From the repository root, with a supported PyTorch installed:

```bash
python -m pip install -r requirements.txt
python run_project.py LLM_Comparison/group15/llm/verify_full_validation.py
python run_project.py supplemental_experiments/verify_supplemental.py
python -m unittest discover -s LLM_Comparison/group15/llm/tests -v
```

These commands check saved comparisons and implementation invariants. They do not
rerun training, download full pretrained models, contact cloud compute, or establish
that latency will match on a different machine. The LM caches, candidates, split,
core scoring implementation and saved measurements are preserved byte for byte.

## To rerun neural inference, training, or candidate generation

Get the public processed neural data and released GRU checkpoint from:
https://doi.org/10.5061/dryad.dncjsxm85

Place extracted artifacts as follows:

```text
hdf5_data_final/<session>/data_train.hdf5
hdf5_data_final/<session>/data_val.hdf5
t15_pretrained_rnn_baseline/checkpoint/args.yaml
t15_pretrained_rnn_baseline/checkpoint/best_checkpoint
```

The TCN notebook can instead extract `t15_copyTask_neuralData.zip` and
`t15_pretrained_rnn_baseline.zip` from the repository root into `cache/tcn_runtime/`.
Training requires a compatible CUDA runtime; changing paths does not add MPS
support to the training notebook. In Colab, upload/clone the repository and change
into its root before running. External Drive storage can be exposed under a
project-relative symlink or configured by editing the single DATA_SOURCE value.

To replay the original trained TCN, restore `TCN/tcn_inference_weights.pt` from the
teammate handoff. This project-trained artifact is not provided by Dryad. For
resuming training, also restore the matching best/last checkpoint from that run.
Do not mix weights and manifests from different model widths.

To independently decode saved logits with `TCN/verify_saved_per.py`, restore:

```text
onegram_reranking_1426/gru_logits.npz
TCN/tcn_logits.npz
TCN/run_20261209_matched_c855/tcn_logits.npz
TCN/run_20261209_matched_c855/validation_trials_tcn.json
```

## Wider TCN availability and verification

The complete 855-channel experiment has now been imported into the local project.
The GitHub folder includes its small configuration, validation predictions,
training history/curve, preflight checks, clean inference benchmark, checkpoint
PER audits and the project-relative audit script under
`TCN/run_20261209_matched_c855/`. The larger trained weights, logits and resumable
checkpoints remain separate; see EXTERNAL_ARTIFACTS.json for byte counts/hashes.

All three local saved-logit archives were independently decoded: GRU 10.19%,
192-channel TCN 22.76%, and 855-channel TCN 73.42% PER, on identical 1,426-trial
references. The wider weights strictly load into the supplied architecture and
contain 44,321,531 parameters. Saved GPU timing measurements were checked for
consistency but not rerun. The training-sample checkpoint audit is a supplied GPU
run record, not a fresh local GPU evaluation.

From the repository root, without weights or logits:

```bash
python TCN/verify_saved_per.py --metadata-only
```

This recomputes edit distances from saved phoneme predictions; it does not verify
that logits produce those predictions. Restore the NPZ files and omit
`--metadata-only` for the stronger saved-logit check. `TCN/neural_comparison.csv`
uses the clean inference benchmark for all three models. Do not mix these
baseline-subtracted memory measurements with the earlier per-run peak counters.

## To rerun actual Top-K model timing

`LLM_Comparison/group15/llm/inputs/model_revisions.json` pins the Qwen and OPT
revisions. Download the matching full Hugging Face snapshots into `models/qwen/`
and `models/opt/`, respectively, retaining their config/tokenizer files and weights.
`models/manifest.json` records the original local snapshot revisions. The large
snapshots are excluded from Git. Model IDs are `Qwen/Qwen2.5-0.5B` and
`facebook/opt-6.7b`. Consult the original supplemental README for the measured
configuration. Inspecting saved timing records requires no model snapshots.

## Path and provenance scope

Active code contains no personal filesystem roots or fixed cloud data directories.
System commands (for example the shell interpreter and null device), external
model identifiers and URLs are not repository data paths. Saved notebook outputs,
JSON metadata and immutable run snapshots may describe the historical machine;
those strings are provenance, not dependencies. Historical backups and document
build tools are intentionally not part of this upload.

## Upload

Extract `GitHub_Upload.zip`, then upload the CONTENTS of the `GitHub_Upload/`
folder to your repository root. Include the hidden `.ece_project_root` and
`.gitignore` files (Git is the simplest way to include hidden files). Do not upload
the ZIP itself as your source repository. All included files are below 20 MiB;
large recordings/checkpoints/logits belong in separate artifact storage or Releases.
The manifest lists exactly what is included. Poster/report drafts, credentials,
cloud-account provisioning tools, caches, virtual environments and backup folders
are deliberately omitted. Upstream attribution/licenses are retained under
`third_party/`; no new license is asserted for the team's own code.
