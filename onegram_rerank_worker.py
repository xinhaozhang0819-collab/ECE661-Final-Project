"""Score a frozen 1-gram candidate list and evaluate one reranking method."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from time import perf_counter

import torch

MODEL_IDS = {"qwen": "Qwen/Qwen2.5-0.5B", "opt": "facebook/opt-6.7b"}


def word_edits(reference, prediction):
    previous = list(range(len(prediction) + 1))
    for row, ref_word in enumerate(reference, 1):
        current = [row]
        for column, pred_word in enumerate(prediction, 1):
            current.append(min(
                previous[column] + 1,
                current[-1] + 1,
                previous[column - 1] + (ref_word != pred_word),
            ))
        previous = current
    return previous[-1]


@torch.inference_mode()
def score_texts(model, tokenizer, texts, device, batch_size):
    start = tokenizer.bos_token_id
    if start is None:
        start = tokenizer.eos_token_id
    if start is None:
        raise ValueError("The tokenizer needs a BOS or EOS token to score the first word.")
    pad = tokenizer.pad_token_id
    if pad is None:
        pad = start
    encoded = tokenizer([text.lower() for text in texts], add_special_tokens=False)["input_ids"]
    if any(not ids for ids in encoded):
        raise ValueError("A nonempty candidate must produce at least one token.")

    scores = []
    for offset in range(0, len(encoded), batch_size):
        batch = [[start] + ids for ids in encoded[offset:offset + batch_size]]
        width = max(map(len, batch))
        input_ids = torch.tensor(
            [ids + [pad] * (width - len(ids)) for ids in batch], device=device,
        )
        attention_mask = torch.tensor(
            [[1] * len(ids) + [0] * (width - len(ids)) for ids in batch], device=device,
        )
        logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
        log_probs = logits[:, :-1].float().log_softmax(dim=-1)
        token_scores = log_probs.gather(-1, input_ids[:, 1:, None]).squeeze(-1)
        token_scores = token_scores.masked_fill(attention_mask[:, 1:] == 0, 0.0)
        scores.extend(token_scores.sum(dim=-1).tolist())
    return scores


def load_model(method, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id = MODEL_IDS[method]
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.float16,
        device_map={"": str(device)},
        low_cpu_mem_usage=True,
        attn_implementation="eager",
        use_safetensors=method == "qwen",
    )
    return model.eval(), tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("no_neural", "qwen", "opt"))
    parser.add_argument("candidates", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--alpha", type=float, default=0.55)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--expected-trials", type=int, required=True)
    args = parser.parse_args()
    if not 0 <= args.alpha <= 1 or args.batch_size < 1:
        parser.error("Use 0 <= alpha <= 1 and a positive batch size.")

    project = next((p for p in Path(__file__).resolve().parents
                    if (p / ".ece_project_root").is_file()), None)
    if project is None:
        raise RuntimeError("Run this worker inside ECE Final Project.")
    sys.path.insert(0, str(project))
    from project_paths import configure_project_environment
    configure_project_environment(project)
    repo = project / "third_party/nejm-brain-to-text"
    sys.path.insert(0, str(repo / "model_training"))
    from evaluate_model_helpers import remove_punctuation

    if not args.candidates.is_absolute():
        args.candidates = project / args.candidates
    if not args.output.is_absolute():
        args.output = project / args.output
    payload = args.candidates.read_bytes()
    frozen = json.loads(payload)
    trials = frozen["trials"]
    trial_ids = {(row["session"], row["block"], row["trial"]) for row in trials}
    if len(trials) != args.expected_trials or len(trial_ids) != args.expected_trials:
        raise ValueError(f"Expected exactly {args.expected_trials} distinct validation trial IDs.")
    acoustic_scale = frozen["summary"]["acoustic_scale"]
    neural = args.method in MODEL_IDS
    alpha = args.alpha if neural else 0.0

    model_id = MODEL_IDS.get(args.method)
    load_seconds = None
    memory_samples = []
    if neural:
        if not torch.backends.mps.is_available():
            raise RuntimeError("Use the local Mac Jupyter kernel with MPS available.")
        device = torch.device("mps")
        print(f"Loading {model_id} on MPS in float16...", flush=True)
        start = perf_counter()
        model, tokenizer = load_model(args.method, device)
        torch.mps.synchronize()
        load_seconds = perf_counter() - start
        memory_samples.append(torch.mps.driver_allocated_memory())
        print(f"Model ready in {load_seconds:.2f} s.", flush=True)

    results = []
    for index, row in enumerate(trials):
        candidates = row["candidates"]
        start = perf_counter()
        if neural and candidates:
            lm_scores = score_texts(
                model, tokenizer, [item["text"] for item in candidates], device, args.batch_size,
            )
            torch.mps.synchronize()
            memory_samples.append(torch.mps.driver_allocated_memory())
        else:
            lm_scores = [0.0] * len(candidates)

        scores = [
            acoustic_scale * item["acoustic_score"]
            + (1.0 - alpha) * item["ngram_score"]
            + alpha * lm_score
            for item, lm_score in zip(candidates, lm_scores)
        ]
        if not all(math.isfinite(score) for score in scores):
            raise ValueError(f"Nonfinite score for trial {row['trial']}.")
        selected = max(range(len(scores)), key=scores.__getitem__) if scores else None
        prediction = candidates[selected]["text"] if selected is not None else ""
        elapsed = perf_counter() - start
        reference_words = remove_punctuation(row["reference_text"]).split()
        predicted_words = remove_punctuation(prediction).split()
        results.append({
            **{key: row[key] for key in ("session", "block", "trial", "reference_text")},
            "prediction": prediction,
            "selected_candidate_rank": selected + 1 if selected is not None else None,
            "neural_scores": lm_scores if neural else None,
            "word_edits": word_edits(reference_words, predicted_words),
            "reference_words": len(reference_words),
            "selection_seconds": elapsed,
        })
        if (index + 1) % 50 == 0 or index + 1 == len(trials):
            print(f"{args.method}: {index + 1}/{len(trials)} trials", flush=True)

    word_count = sum(row["reference_words"] for row in results)
    errors = sum(row["word_edits"] for row in results)
    summary = {
        "method": args.method,
        "model": model_id,
        "candidate_sha256": hashlib.sha256(payload).hexdigest(),
        "trials": len(trials),
        "trials_without_candidates": sum(row["selected_candidate_rank"] is None for row in results),
        "word_edits": errors,
        "reference_words": word_count,
        "wer": errors / word_count,
        "acoustic_scale": acoustic_scale,
        "alpha": alpha,
        "scoring_device": "mps" if neural else "cpu",
        "precision": "float16" if neural else None,
        "candidate_batch_size": args.batch_size if neural else None,
        "lm_text_case": "lowercase" if neural else None,
        "load_seconds": load_seconds,
        "total_selection_seconds": sum(row["selection_seconds"] for row in results),
        "max_sampled_mps_driver_mib": max(memory_samples) / 2**20 if memory_samples else None,
    }
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps({"summary": summary, "trials": results}, indent=2, allow_nan=False))
    temporary.replace(args.output)
    print(f"{args.method}: WER {summary['wer']:.2%}. Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
