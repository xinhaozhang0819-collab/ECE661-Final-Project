"""Check whether device placement preserves the pretrained model's tied weights."""
from pathlib import Path
import json

from experiment_common import atomic_json


def main():
    import torch
    from transformers import AutoModelForCausalLM
    from score_candidates import get_device, sync
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True, attn_implementation="eager", trust_remote_code=False).eval()
    def inspect():
        return {"parameter_count": sum(p.numel() for p in model.parameters()),
                "input_output_same_parameter": model.get_input_embeddings().weight is model.get_output_embeddings().weight}
    result = {"config_tie_word_embeddings": model.config.tie_word_embeddings, "before_device_move": inspect()}
    device = get_device("xla")
    model = model.to(device)
    sync(device)
    result["after_device_move"] = inspect()
    if model.config.tie_word_embeddings:
        model.tie_weights()
    sync(device)
    result["after_restoring_ties"] = inspect()
    atomic_json(Path("results/weight_tying_check.json"), result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
