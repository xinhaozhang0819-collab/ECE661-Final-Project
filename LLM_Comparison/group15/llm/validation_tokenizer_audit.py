"""Check both full candidate tokenizations and record immutable model revisions."""
import json
from pathlib import Path

from experiment_common import MODELS, atomic_json, load_candidates, sha256, trial_id


def main():
    from transformers import AutoTokenizer
    from huggingface_hub import HfApi
    root = Path(__file__).resolve().parent
    frozen = load_candidates(root / "inputs/candidates.json")
    records = [(trial_id(r), c["text"].lower()) for r in frozen["trials"] for c in r["candidates"]]
    report = {"candidate_sha256": sha256(root / "inputs/candidates.json"),
              "trials": len(frozen["trials"]), "candidates": len(records), "models": {}}
    for method, model in MODELS.items():
        revision = HfApi().model_info(model, token=False).sha
        tokenizer = AutoTokenizer.from_pretrained(model, revision=revision, trust_remote_code=False,
                                                  token=False, cache_dir=root / "cache/tokenizers")
        encoded = tokenizer([s for _, s in records], add_special_tokens=False)["input_ids"]
        lengths = [len(x)+1 for x in encoded]
        if not all(encoded):
            raise ValueError("Empty token sequence")
        if max(lengths) > 256:
            raise ValueError(f"{model}: candidate exceeds configured buckets")
        histogram = {str(b): sum(next(v for v in [32, 64, 128, 256] if v >= length) == b for length in lengths)
                     for b in [32, 64, 128, 256]}
        report["models"][method] = {"model": model, "revision": revision,
            "minimum_input_tokens": min(lengths), "maximum_input_tokens": max(lengths),
            "candidate_bucket_histogram": histogram, "bos_token_id": tokenizer.bos_token_id,
            "eos_token_id": tokenizer.eos_token_id, "pad_token_id": tokenizer.pad_token_id}
    atomic_json(root / "results/full_validation/tokenizer_audit.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
