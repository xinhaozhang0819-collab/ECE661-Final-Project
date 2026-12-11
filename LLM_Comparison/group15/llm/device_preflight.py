"""Exercise the selected accelerator with a tiny randomly initialized causal LM.

No pretrained download, course credentials or compute provisioning. Passing is
necessary but not sufficient for the full pretrained models to fit or run.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

from experiment_common import atomic_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=["cpu", "cuda", "mps", "xla"], default="xla")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, OPTConfig, Qwen2Config
    from score_candidates import get_device, pack_batch, sync, token_likelihoods, memory_info
    device = get_device(args.device)
    dtype = torch.float32 if device.type == "cpu" else torch.bfloat16
    configs = [OPTConfig(vocab_size=32, hidden_size=16, ffn_dim=32, num_hidden_layers=1,
                        num_attention_heads=2, max_position_embeddings=64, word_embed_proj_dim=16),
               Qwen2Config(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                           num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=64)]
    checks = []
    for config in configs:
        torch.manual_seed(661)
        config._attn_implementation = "eager"
        model = AutoModelForCausalLM.from_config(config).eval().to(dtype=dtype)
        ids, mask = pack_batch([[4, 5, 6], [7, 8]], 1, 0, 2, 16)
        with torch.inference_mode():
            reference = token_likelihoods(model(input_ids=ids, attention_mask=mask, use_cache=False).logits, ids, mask)
            model = model.to(device)
            ids, mask = ids.to(device), mask.to(device)
            sync(device)
            start = perf_counter()
            scored = token_likelihoods(model(input_ids=ids, attention_mask=mask, use_cache=False).logits, ids, mask)
            sync(device)
            scored = scored.cpu()
            elapsed = perf_counter()-start
            if not torch.isfinite(scored).all():
                raise RuntimeError("Nonfinite accelerator scores")
            torch.testing.assert_close(reference.float(), scored.float(), atol=.15, rtol=.03)
            checks.append({"model_type": config.model_type, "first_forward_seconds": elapsed,
                           "cpu_device_score_max_error": float((reference-scored).abs().max()),
                           "memory": memory_info(device)})
        del model
    report = {"device": str(device), "torch": torch.__version__, "checks": checks, "passed": True,
              "scope": "Tiny random architectures only; not trained accuracy or full-model memory validation"}
    atomic_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
