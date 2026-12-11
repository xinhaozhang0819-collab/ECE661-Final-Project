"""Check Qwen token/bucket conventions locally, downloading tokenizer files only."""
from pathlib import Path
import json

from experiment_common import atomic_json, load_candidates, sha256


def main():
    from transformers import AutoTokenizer
    root = Path(__file__).resolve().parent
    source = root / "inputs/candidates.json"
    frozen = load_candidates(source)
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B", trust_remote_code=False,
        token=False, cache_dir=root / "cache/tokenizers")
    texts = [c["text"].lower() for r in frozen["trials"][:3] for c in r["candidates"]]
    tokens = tokenizer(texts, add_special_tokens=False)["input_ids"]
    lengths = [1 + len(ids) for ids in tokens]
    result = {"model": "Qwen/Qwen2.5-0.5B", "candidate_sha256": sha256(source),
        "trials": 3, "candidate_count": len(texts), "bos_token_id": tokenizer.bos_token_id,
        "eos_token_id": tokenizer.eos_token_id, "pad_token_id": tokenizer.pad_token_id,
        "actual_start_token_id": tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id,
        "minimum_input_tokens_including_start": min(lengths), "maximum_input_tokens_including_start": max(lengths),
        "fits_smallest_32_token_bucket": max(lengths) <= 32,
        "all_candidates_tokenize_nonempty": all(tokens),
        "model_weights_downloaded": False, "model_forward_executed": False}
    atomic_json(root / "results/cloud_smoke/tokenizer_preflight.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
