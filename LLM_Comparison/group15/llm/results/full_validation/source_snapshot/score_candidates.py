"""Cache pretrained LM likelihoods on frozen candidates. No training or cloud launch.

Default text/BOS/EOS conventions match the teammate's worker: lowercase, start
with BOS (EOS fallback), score all text tokens, no terminal EOS. References are
never sent to the model. Static buckets bound XLA compilations.
"""
import argparse
import hashlib
import json
import math
import os
import platform
from pathlib import Path
from time import perf_counter

from experiment_common import MODELS, atomic_json, load_candidates, sha256, trial_id


def get_device(name):
    import torch
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "xla":
        import torch_xla
        return torch_xla.device()
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but unavailable")
    return torch.device(name)


def sync(device):
    if device.type == "xla":
        import torch_xla
        torch_xla.sync(wait=True)
    elif device.type == "cuda":
        import torch
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        import torch
        torch.mps.synchronize()


def memory_info(device):
    """Retain raw device counters and identify a peak only when the API exposes it."""
    import torch
    values = {}
    if device.type == "cuda":
        values["cuda_peak_allocated_mib"] = torch.cuda.max_memory_allocated(device)/2**20
    elif device.type == "mps":
        values["mps_driver_sample_mib"] = torch.mps.driver_allocated_memory()/2**20
    elif device.type == "xla":
        try:
            import torch_xla.core.xla_model as xm
            info = xm.get_memory_info(device)
            values["xla_memory_sample"] = info
            if "peak_bytes_used" in info:
                values["xla_runtime_peak_used_mib"] = info["peak_bytes_used"]/2**20
        except (AttributeError, RuntimeError, TypeError):
            values["xla_memory_sample"] = None
    try:
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        values["process_peak_rss_mib"] = rss/(2**20 if platform.system() == "Darwin" else 1024)
    except ImportError:
        values["process_peak_rss_mib"] = None
    return values


def place_model(model, device):
    """Preserve pretrained tied embeddings across XLA parameter conversion."""
    before = sum(p.numel() for p in model.parameters())
    tied_before = model.get_input_embeddings().weight is model.get_output_embeddings().weight
    model = model.to(device)
    moved_count = sum(p.numel() for p in model.parameters())
    if getattr(model.config, "tie_word_embeddings", False):
        model.tie_weights()
    tied_after = model.get_input_embeddings().weight is model.get_output_embeddings().weight
    after = sum(p.numel() for p in model.parameters())
    if before != after or (tied_before and not tied_after):
        raise RuntimeError("Device placement changed the pretrained parameter-sharing structure")
    return model, {"parameters_before_placement": before,
                   "parameters_after_move_before_retying": moved_count,
                   "parameters_after_placement": after,
                   "input_output_tied_before": tied_before, "input_output_tied_after": tied_after}


def pack_batch(token_lists, start_id, pad_id, batch_size, width):
    """Pad the batch dimension as well as time, avoiding XLA tail recompilation."""
    import torch
    if not token_lists or len(token_lists) > batch_size:
        raise ValueError("Invalid batch length")
    inputs, masks = [], []
    for ids in token_lists:
        seq = [start_id] + ids
        if len(seq) > width:
            raise ValueError("Candidate exceeds bucket; refusing silent truncation")
        inputs.append(seq + [pad_id]*(width-len(seq)))
        masks.append([1]*len(seq) + [0]*(width-len(seq)))
    for _ in range(batch_size-len(inputs)):
        # Dummy rows contribute no returned score.
        inputs.append([start_id] + [pad_id]*(width-1))
        masks.append([1] + [0]*(width-1))
    return torch.tensor(inputs, dtype=torch.long), torch.tensor(masks, dtype=torch.long)


def token_likelihoods(logits, ids, attention_mask):
    """Shift targets once and exclude padding, including EOS-valued padding."""
    import torch
    log_probs = torch.log_softmax(logits[:, :-1].float(), dim=-1)
    scores = log_probs.gather(-1, ids[:, 1:, None]).squeeze(-1)
    return scores.masked_fill(attention_mask[:, 1:] == 0, 0).sum(-1)


class Scorer:
    def __init__(self, model, tokenizer, device, batch_size, buckets, warmups=2):
        self.model, self.tokenizer, self.device = model, tokenizer, device
        self.batch_size, self.buckets, self.warmups = batch_size, sorted(set(buckets)), warmups
        self.start_id = tokenizer.bos_token_id
        if self.start_id is None:
            self.start_id = tokenizer.eos_token_id
        if self.start_id is None:
            raise ValueError("Tokenizer needs BOS or EOS")
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else self.start_id
        self.warmed = set()

    def score(self, texts):
        import torch
        start = perf_counter()
        encoded = self.tokenizer([t.lower() for t in texts], add_special_tokens=False)["input_ids"]
        tokenization_seconds = perf_counter()-start
        if any(not ids for ids in encoded):
            raise ValueError("A candidate produced zero tokens")
        scores, warmup_seconds, compute_seconds = [], 0.0, 0.0
        # XLA cannot set version counters on some pretrained RoPE inference
        # tensors. no_grad disables autograd while preserving normal tensor
        # semantics, unlike inference_mode, and supports these pretrained buffers.
        with torch.no_grad():
            for offset in range(0, len(encoded), self.batch_size):
                batch = encoded[offset:offset+self.batch_size]
                length = max(len(t)+1 for t in batch)
                width = next((b for b in self.buckets if b >= length), None)
                context_limit = getattr(self.model.config, "max_position_embeddings", None)
                if width is None or (context_limit and width > context_limit):
                    raise ValueError(f"Need bucket >= {length} within model context; no truncation performed")
                ids, mask = pack_batch(batch, self.start_id, self.pad_id, self.batch_size, width)

                def forward():
                    x, m = ids.to(self.device), mask.to(self.device)
                    output = self.model(input_ids=x, attention_mask=m, use_cache=False)
                    return token_likelihoods(output.logits, x, m)

                if width not in self.warmed:
                    sync(self.device)
                    t = perf_counter()
                    for _ in range(self.warmups):
                        values = forward()
                        sync(self.device)
                        values.cpu()  # force host transfer before ending warmup
                    warmup_seconds += perf_counter()-t
                    self.warmed.add(width)
                sync(self.device)
                t = perf_counter()
                values = forward()
                sync(self.device)
                values = values.cpu().tolist()
                compute_seconds += perf_counter()-t
                scores.extend(values[:len(batch)])
        return scores, {"tokenization_seconds": tokenization_seconds,
                        "warmup_compile_seconds": warmup_seconds,
                        "inference_seconds": compute_seconds,
                        "scoring_seconds_excluding_warmup": tokenization_seconds+compute_seconds,
                        "text_tokens": sum(map(len, encoded))}


def main():
    import torch
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("method", choices=sorted(MODELS))
    p.add_argument("candidates", type=Path)
    p.add_argument("output", type=Path, help="Append-only trial score JSONL; supports exact-configuration resume")
    p.add_argument("--device", choices=["auto", "cpu", "cuda", "mps", "xla"], default="auto")
    p.add_argument("--precision", choices=["float32", "float16", "bfloat16"], default="bfloat16")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--buckets", type=int, nargs="+", default=[32, 64, 128, 256])
    p.add_argument("--max-trials", type=int, help="Smoke run only; rerun without this flag to resume all trials")
    p.add_argument("--warmups", type=int, default=2)
    p.add_argument("--revision", default="main", help="Use immutable HF commit for strict reproducibility")
    args = p.parse_args()
    if args.batch_size < 1 or min(args.buckets) < 2 or args.warmups < 1 or (args.max_trials is not None and args.max_trials < 1):
        p.error("Invalid batch size, buckets, max-trials or warmups")
    frozen = load_candidates(args.candidates)
    device = get_device(args.device)
    from transformers import AutoTokenizer, AutoModelForCausalLM, __version__ as transformers_version
    torch.manual_seed(661)
    candidate_hash = sha256(args.candidates)
    config = {"candidate_sha256": candidate_hash, "method": args.method, "model": MODELS[args.method],
              "revision": args.revision, "device_type": device.type, "precision": args.precision,
              "batch_size": args.batch_size, "buckets": sorted(set(args.buckets)), "warmups": args.warmups,
              "text_case": "lowercase", "start_token": "BOS with EOS fallback", "append_eos": False,
              "torch": torch.__version__, "transformers": transformers_version,
              "implementation_sha256": sha256(Path(__file__))}
    if device.type == "xla":
        config["runtime_topology"] = {k: os.environ.get(k) for k in ["PJRT_DEVICE", "TPU_SKIP_MDS_QUERY",
            "TPU_ACCELERATOR_TYPE", "TPU_VISIBLE_CHIPS", "TPU_PROCESS_BOUNDS", "TPU_CHIPS_PER_PROCESS_BOUNDS",
            "CLOUD_TPU_TASK_ID", "TPU_WORKER_HOSTNAMES"]}
    signature = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    meta_path = args.output.with_suffix(".metadata.json")
    run_log_path = args.output.with_suffix(".runs.jsonl")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    old = json.loads(meta_path.read_text()) if meta_path.exists() else None
    if old and old["signature"] != signature:
        raise ValueError("Resume configuration changed; use a different output file")
    if args.output.exists() and not old:
        raise ValueError("Score cache has no metadata; refusing ambiguous resume")
    rows_by_id = {trial_id(r): r for r in frozen["trials"]}
    completed = set()
    if args.output.exists():
        for line in args.output.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            ident = row["trial_id"]
            if ident in completed or ident not in rows_by_id or len(row["neural_scores"]) != len(rows_by_id[ident]["candidates"]):
                raise ValueError("Invalid or duplicate cached trial")
            completed.add(ident)
    todo = frozen["trials"][:args.max_trials]
    todo = [r for r in todo if trial_id(r) not in completed]
    if not todo:
        print("Requested trials already scored; no model loaded.")
        return
    print(f"Loading {MODELS[args.method]} on {device} ({args.precision}); {len(todo)} pending trials", flush=True)
    t = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODELS[args.method], revision=args.revision, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(MODELS[args.method], revision=args.revision,
        torch_dtype=getattr(torch, args.precision), low_cpu_mem_usage=True,
        attn_implementation="eager", trust_remote_code=False).eval()
    model, placement = place_model(model, device)
    sync(device)
    load_seconds = perf_counter()-t
    revision = getattr(model.config, "_commit_hash", None)
    if old and old.get("resolved_model_revision") != revision:
        raise ValueError("HF revision changed since previous run; pin the recorded commit")
    metadata = {"signature": signature, "configuration": config, "resolved_model_revision": revision,
                "python": platform.python_version(), "parameter_count": sum(p.numel() for p in model.parameters()),
                "parameter_storage_mib": sum(p.numel()*p.element_size() for p in model.parameters())/2**20,
                "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
                "expected_trials": len(frozen["trials"]), "device_placement": placement,
                "memory_note": "CUDA peak resets before scoring. XLA peak_bytes_used, when available, is the runtime process high-water mark including load/warmup; other device values are samples. RSS is host memory."}
    atomic_json(meta_path, metadata)
    scorer = Scorer(model, tokenizer, device, args.batch_size, args.buckets, args.warmups)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with args.output.open("a", encoding="utf-8") as f:
        for i, row in enumerate(todo, 1):
            texts = [c["text"] for c in row["candidates"]]
            if texts:
                scores, timing = scorer.score(texts)
            else:
                scores, timing = [], {"tokenization_seconds": 0.0, "warmup_compile_seconds": 0.0,
                    "inference_seconds": 0.0, "scoring_seconds_excluding_warmup": 0.0, "text_tokens": 0}
            if not all(math.isfinite(s) for s in scores):
                raise ValueError("Nonfinite LM scores")
            result = {"trial_id": trial_id(row), "neural_scores": scores, "timing": timing, "memory": memory_info(device)}
            f.write(json.dumps(result, allow_nan=False)+"\n")
            f.flush()
            completed.add(trial_id(row))
            if i % 25 == 0 or i == len(todo):
                print(f"{args.method}: {len(completed)}/{len(frozen['trials'])} saved", flush=True)
    with run_log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"load_seconds": load_seconds, "new_trials": len(todo),
            "complete": len(completed) == len(frozen["trials"]), "buckets_warmed": sorted(scorer.warmed)})+"\n")


if __name__ == "__main__":
    main()
