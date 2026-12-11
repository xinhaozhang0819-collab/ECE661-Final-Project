"""Build a read-only, locally reproducible notebook for the complete comparison."""
from pathlib import Path
import nbformat as n

root = Path(__file__).resolve().parent
nb = n.v4.new_notebook()
md, code = n.v4.new_markdown_cell, n.v4.new_code_cell
nb.cells = [
    md("""# Qwen versus OPT: fixed-candidate validation comparison

Both pretrained models rescore the same 1-gram candidate lists generated from the released GRU. All **1,426 trials / 14,133 candidates per model** are scored. The primary accuracy comparison uses **1,160 evaluation trials**, after selecting each model's interpolation weight on **266 development trials**, with recording blocks kept together.

This notebook reads completed, verified results. It does not train models, download checkpoints, call an API, or start compute. These are subsets of the official validation set, which was already used for neural model selection; they are not an untouched system test."""),
    code("""from pathlib import Path
import json
import os
import pandas as pd
from IPython.display import display, Image

# Locate the enclosing project, including when this notebook starts in a subfolder.
import os
from pathlib import Path
import sys
_starts = [Path.cwd()]
if os.environ.get("ECE_PROJECT_ROOT"):
    _starts.insert(0, Path(os.environ["ECE_PROJECT_ROOT"]).expanduser())
project_dir = next((p for start in _starts for p in [start, *start.parents]
                    if (p / ".ece_project_root").is_file()), None)
if project_dir is None:
    raise RuntimeError("Open the notebook from ECE Final Project, or set ECE_PROJECT_ROOT.")
sys.path.insert(0, str(project_dir))
from project_paths import configure_project_environment
configure_project_environment(project_dir)

ROOT = project_dir / "LLM_Comparison/group15/llm"
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'cache/matplotlib'))
import matplotlib.pyplot as plt
OUT = ROOT / 'results/full_validation'
if not (OUT / 'final_report.json').exists():
    raise RuntimeError('The full validation run must finish and pass local verification first.')
report = json.loads((OUT / 'final_report.json').read_text())
verification = json.loads((OUT / 'local_verification.json').read_text())
assert verification['passed']
primary = pd.read_csv(OUT / 'primary_comparison.csv')
print('Model revisions:', report['model_revisions'])
print('Session state:', report['session'].get('state'))
print('Estimated compute cost:', report['session'].get('est_cost_usd'))"""),
    md("""## Primary top-10 comparison

WER is total word edits divided by total reference words. Ten empty candidate lists remain in the full dataset; nine fall in the evaluation subset. No-neural means acoustic plus 1-gram selection. It still uses the shared candidate generator.

Reranking latency combines cached tokenization/forward duration with separately measured candidate selection on the TPU host. Loading, XLA warmup/compilation, JSON persistence, neural decoding and candidate generation are excluded. Parameter storage counts LM weights only; it is distinct from runtime peak memory."""),
    code("""table = primary[['method','alpha','trials','reference_words','wer','reranking_ms_p50','reranking_ms_p95','parameter_storage_mib','xla_runtime_peak_used_mib']].copy()
table['WER (%)'] = table.pop('wer') * 100
display(table.round(4))
display(Image(filename=str((OUT / 'validation_comparison.png').resolve())))"""),
    md("""## Development-only weight selection

For each model and list size, choose alpha from the fixed grid 0.0, 0.1, ..., 1.0 using development WER only. The acoustic scale remains the supplied 0.325. Scores use `acoustic_scale * acoustic + (1-alpha) * ngram + alpha * neural`.

Text is lowercased. Each model uses its own BOS token (EOS fallback), sums text-token log likelihoods, and appends no terminal EOS. Model-specific tokenization means the useful interpolation weights can differ."""),
    code("""details = json.loads((OUT / 'remote/comparison/comparison.json').read_text())
fig, ax = plt.subplots(figsize=(7, 3.5))
for method in ['qwen', 'opt']:
    points = pd.DataFrame(details['development_alpha_sweeps'][f'{method}/top10'])
    ax.plot(points['alpha'], points['wer']*100, marker='o', label=method)
    alpha = float(primary.loc[primary.method == method, 'alpha'].iloc[0])
    best = points.loc[points.alpha == alpha].iloc[0]
    ax.scatter([alpha], [best.wer*100], s=90, facecolors='none', edgecolors='black')
ax.set(xlabel='Alpha', ylabel='Development WER (%)', title='Selected weights use development blocks only')
ax.legend(); ax.grid(alpha=.2)
display(fig); plt.close(fig)"""),
    md("""## Candidate-list size

Top-1/5/10 retain the frozen generator order. These are accuracy comparisons reusing complete score caches. Repeating all-candidate timings beside different K does not establish a lower-K latency speedup. The oracle chooses the lowest-error candidate using the reference and is a diagnostic lower bound, not a usable decoder."""),
    code("""all_k = pd.read_csv(OUT / 'remote/comparison/comparison.csv')
display(all_k[['method','top_k','alpha','wer','oracle_wer']].assign(wer=lambda x:x.wer*100, oracle_wer=lambda x:x.oracle_wer*100).round(3))"""),
    md("""## Complete official-validation set: descriptive only

The following uses all 1,426 trials, including those used to choose alpha. It is provided to match the denominator of the teammates' original baseline export. Use the primary 1,160-trial comparison for the development/evaluation separation."""),
    code("display(pd.read_csv(OUT / 'all_validation_descriptive.csv'))"),
    md("""## Runtime, memory, and paired uncertainty

Both models use one v6e-1 TPU, bfloat16, batch size two and the same padded 32-token input width. XLA's runtime peak counter includes model loading, warmup and transient placement allocations. Host peak RSS is a separate CPU-memory measurement. Tied input/output embeddings are restored after moving the models to XLA.

The paired bootstrap resamples entire evaluation recording blocks, using the same sampled blocks for both methods. Its interval is conditional on these validation data and fixed selected weights. A negative Qwen-minus-OPT difference favors Qwen."""),
    code("""display(pd.read_csv(OUT / 'timing_memory_summary.csv'))
bootstrap = json.loads((OUT / 'paired_block_bootstrap.json').read_text())
print('Qwen minus OPT WER difference (percentage points):', 100*bootstrap['qwen_minus_opt_wer'])
print('Paired block bootstrap 95% interval (percentage points):', [100*x for x in bootstrap['qwen_minus_opt_wer_ci95']])
print('Blocks:', bootstrap['blocks'], 'replicates:', bootstrap['replicates'])"""),
    md("## First eight Qwen/OPT disagreements sorted by trial ID"),
    code("""predictions = pd.DataFrame(json.loads((OUT / 'remote/comparison/predictions.json').read_text()))
p = predictions[predictions.top_k == 10]
wide = p.pivot(index='trial_id', columns='method', values='prediction')
refs = p.drop_duplicates('trial_id').set_index('trial_id')['reference']
wide = wide.join(refs)
display(wide[wide.qwen != wide.opt].sort_index().head(8))"""),
    md("""## Scope and provenance

This comparison isolates neural rescoring on the supplied GRU/1-gram lists. It does not reproduce the paper's full 5-gram multistage system, evaluate TCN candidates, or measure end-to-end causal replay. Candidate generation can impose a high WER floor regardless of rescorer quality. Model revisions, source/input hashes, complete per-candidate scores, selected predictions and cloud lifecycle records are saved alongside the tables."""),
    code("""display(pd.Series(verification))
for limitation in report['limitations']:
    print('-', limitation)""")
]
nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
               "language_info": {"name": "python"}}
n.validate(nb)
n.write(nb, root / "validation_comparison.ipynb")
print(root / "validation_comparison.ipynb")
