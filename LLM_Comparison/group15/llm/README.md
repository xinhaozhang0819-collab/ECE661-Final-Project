# Language-model comparison

Location: `LLM_Comparison/group15/llm/`, relative to the repository root.
The formal comparison uses frozen GRU / 1-gram candidates for all three methods.
Models were not fine-tuned. Development weights were selected on 266 trials;
WER was evaluated on the other 1,160 trials from the existing official validation
set. This is not an independent test-set or clinical result.

## Recheck saved results (no full model download or cloud session)

From the repository root:

```bash
python run_project.py LLM_Comparison/group15/llm/verify_full_validation.py
python -m unittest discover -s LLM_Comparison/group15/llm/tests -v
```

Open `validation_comparison.ipynb` to view the completed comparison. Its setup
searches enclosing directories for `.ece_project_root`. The notebook does not
train models. Source snapshots and recorded hashes preserve the implementation
used for the completed run; do not alter score caches to match new code.

## Primary saved comparison

| Method | Evaluation WER | Median reranking ms | LM parameter storage MiB |
| --- | ---: | ---: | ---: |
| No neural rescoring | 43.7215% | 0.00407 | 0 |
| Qwen2.5-0.5B | 32.2446% | 207.13365 | 942.29272 |
| OPT-6.7B | 32.0234% | 197.54845 | 12,700.03125 |

Neural timing: one v6e-1 TPU, BF16, batch 2. No-neural selection uses the host
CPU. Timing excludes candidate generation, loading, compilation and persistence.
Parameter storage is separate from accelerator runtime memory and host RAM.
The measured implementations do not establish that a smaller model is intrinsically
faster. Qwen used substantially less parameter storage but was slightly slower
in this TPU configuration. Top-K accuracy and actual local MPS timing are in
`../../../supplemental_experiments/`, with their scopes labeled separately.

## Core files

- `score_candidates.py`: fixed-revision pretrained scoring, padding, tying and cache validation.
- `experiment_common.py`: normalization, word edits and candidate score interpolation.
- `analyze_results.py`: development-only alpha selection and evaluation.
- `verify_full_validation.py`: rechecks all 1,426 cached trial scores and nine comparison rows.
- `finalize_validation.py`: regenerates tables, figure and paired block bootstrap.
- `inputs/`: frozen candidates and pinned revisions; `prepared/split.json`: fixed block split.
- `results/full_validation/remote/scores/`: the complete model likelihood caches.
- `results/full_validation/remote/comparison/`: WER and selected sentences.
- `results/full_validation/`: primary tables, report and measurement summaries.

The interpolation is `0.325 * acoustic + (1-alpha) * ngram + alpha * neural`.
Every model scores the same existing candidates; reference text is never passed
to a language model. Empty candidate lists remain in the WER denominator.
No-neural means acoustic + n-gram scores, not phoneme-greedy decoding.

## Rerun scoring or remote execution

See the root `DATA_SETUP.md` for dependencies and external artifacts. To run on
an existing machine, use `run_cloud.sh` from this directory. It never reserves
compute. Remote helpers use script-relative `.remote/` locations and optional
`ECE_REMOTE_*` directory configuration; a local backup is not inherently persistent.
No credentials are included. TPU topology setup is for the original single-chip
v6e-1 measurement; adapt it before using other hardware. Accelerator runtime
installation is separate from the general Python requirements.

`prepare_experiments.py` audits raw GRU/TCN exports and therefore requires the
excluded NPZ artifacts. The wider-TCN run directory remains missing locally;
it is not needed to verify this separate frozen-GRU language comparison.
