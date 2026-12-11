"""Scoring/alignment checks; no downloaded models or cloud use."""
import ast
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from experiment_common import choose, normalize, trial_id
from prepare_experiments import make_split


class ScoringTests(unittest.TestCase):
    def test_backup_drops_only_incomplete_jsonl_tail(self):
        import tempfile
        from full_validation_driver import backup_outputs
        scratch = HERE / "tests/tmp"
        scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as folder:
            root = Path(folder)
            source, target = root / "source", root / "backup"
            source.mkdir()
            payload = b'{"complete": true}\n{"partial":'
            (source / "scores.jsonl").write_bytes(payload)
            (source / "weights.bin").write_bytes(b"must not copy weights")
            backup_outputs(source, target)
            self.assertEqual((target / "scores.jsonl").read_bytes(), b'{"complete": true}\n')
            self.assertEqual((source / "scores.jsonl").read_bytes(), payload)
            self.assertFalse((target / "weights.bin").exists())

    def test_device_placement_restores_tied_weights(self):
        import torch
        from types import SimpleNamespace
        from score_candidates import place_model

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(tie_word_embeddings=True)
                self.emb = torch.nn.Embedding(8, 4)
                self.out = torch.nn.Linear(4, 8, bias=False)
                self.tie_weights()
            def get_input_embeddings(self): return self.emb
            def get_output_embeddings(self): return self.out
            def tie_weights(self): self.out.weight = self.emb.weight
            def to(self, device):
                super().to(device)
                # Reproduce the alias loss observed on the actual XLA move.
                self.out.weight = torch.nn.Parameter(self.emb.weight.detach().clone())
                return self

        model, report = place_model(Model(), torch.device("cpu"))
        self.assertEqual(report["parameters_before_placement"], 32)
        self.assertEqual(report["parameters_after_move_before_retying"], 64)
        self.assertEqual(report["parameters_after_placement"], 32)
        self.assertIs(model.emb.weight, model.out.weight)

    def test_normalizer_matches_reference(self):
        import re
        path = HERE.parents[1] / "nejm-brain-to-text/model_training/evaluate_model_helpers.py"
        original = next(n for n in ast.parse(path.read_text()).body
                        if isinstance(n, ast.FunctionDef) and n.name == "remove_punctuation")
        namespace = {"re": re}
        exec(compile(ast.Module(body=[original], type_ignores=[]), str(path), "exec"), namespace)
        for text in ["Hello, WORLD!", "'That--is a test'", "a- b  123", "we 're done.", ""]:
            self.assertEqual(normalize(text), namespace["remove_punctuation"](text))

    def test_selection_empty_ties_and_interpolation(self):
        row = {"candidates": [{"text": "a", "acoustic_score": -2, "ngram_score": -2},
                              {"text": "b", "acoustic_score": -2, "ngram_score": -2}]}
        self.assertEqual(choose(row, .325), ("a", 1))
        self.assertEqual(choose(row, .325, .5, [-10, -1]), ("b", 2))
        self.assertEqual(choose(row, .325, .5, [-10, -1], 1), ("a", 1))
        self.assertEqual(choose({"candidates": []}, .325), ("", None))
        with self.assertRaises(ValueError):
            choose(row, .325, .5, [0.0])

    def test_development_blocks_do_not_leak(self):
        rows = [{"session": "day", "block": b, "trial": t} for b in range(10) for t in range(3)]
        one = make_split(rows)["assignments"]
        self.assertEqual(one, make_split(list(reversed(rows)))["assignments"])
        for b in range(10):
            self.assertEqual(len({one[trial_id(r)] for r in rows if r["block"] == b}), 1)

    def test_shift_padding_and_static_tail_batch(self):
        import torch
        from score_candidates import pack_batch, token_likelihoods
        ids, mask = pack_batch([[2, 3], [4]], 1, 0, 3, 8)
        self.assertEqual(tuple(ids.shape), (3, 8))
        logits = torch.randn(3, 8, 8)
        scores = token_likelihoods(logits, ids, mask)
        expected = logits[0, :2].log_softmax(-1)[torch.arange(2), torch.tensor([2, 3])].sum()
        torch.testing.assert_close(scores[0], expected)
        self.assertEqual(float(scores[2]), 0.0)
        altered = logits.clone()
        altered[:, 3:] = 1000*torch.randn_like(altered[:, 3:])
        torch.testing.assert_close(scores, token_likelihoods(altered, ids, mask))
        with self.assertRaises(ValueError):
            pack_batch([[2]*10], 1, 0, 2, 8)

    def test_actual_tiny_model_batch_parity(self):
        import torch
        from transformers import OPTConfig, OPTForCausalLM, Qwen2Config, Qwen2ForCausalLM
        from score_candidates import pack_batch, token_likelihoods
        configs = [(OPTForCausalLM, OPTConfig(vocab_size=24, hidden_size=16, ffn_dim=32,
                     num_hidden_layers=1, num_attention_heads=2, word_embed_proj_dim=16)),
                   (Qwen2ForCausalLM, Qwen2Config(vocab_size=24, hidden_size=16, intermediate_size=32,
                     num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2))]
        for cls, config in configs:
            with self.subTest(model=cls.__name__), torch.inference_mode():
                config._attn_implementation = "eager"
                model = cls(config).eval()
                ids, mask = pack_batch([[2, 3], [4]], 1, 0, 2, 16)
                actual = token_likelihoods(model(input_ids=ids, attention_mask=mask).logits, ids, mask)
                for i, tokens in enumerate([[2, 3], [4]]):
                    one, attention = pack_batch([tokens], 1, 0, 1, 8)
                    expected = token_likelihoods(model(input_ids=one, attention_mask=attention).logits, one, attention)
                    torch.testing.assert_close(actual[i], expected[0], atol=1e-5, rtol=1e-5)

    def test_analysis_tunes_only_on_development(self):
        import contextlib
        import io
        import json
        import tempfile
        from unittest.mock import patch
        from experiment_common import atomic_json, sha256
        from analyze_results import main
        scratch = HERE / "tests/tmp"
        scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as folder:
            root = Path(folder)
            rows = [{"session": "s", "block": b, "trial": 0, "reference_text": ref,
                     "candidates": [{"text": "a", "acoustic_score": 0, "ngram_score": -10},
                                    {"text": "b", "acoustic_score": 0, "ngram_score": 0}]} for b, ref in [(1, "a"), (2, "b")]]
            candidates = root / "candidates.json"
            atomic_json(candidates, {"summary": {"acoustic_scale": .325}, "trials": rows})
            split = root / "split.json"
            atomic_json(split, {"candidate_sha256": sha256(candidates), "caveat": "synthetic test only",
                               "assignments": {"s/1/0": "development", "s/2/0": "evaluation"}})
            cache = root / "scores.jsonl"
            records = [{"trial_id": trial_id(r), "neural_scores": [0, -10], "memory": {},
                        "timing": {"scoring_seconds_excluding_warmup": 0, "warmup_compile_seconds": 0}} for r in rows]
            cache.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
            atomic_json(cache.with_suffix(".metadata.json"), {"configuration": {
                "candidate_sha256": sha256(candidates), "method": "qwen", "device_type": "cpu", "precision": "float32"},
                "parameter_storage_mib": 0})
            argv = ["analyze", str(candidates), "--split", str(split), "--scores", str(cache),
                    "--output-dir", str(root / "report"), "--top-k", "2", "--alphas", "0", "1"]
            with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
                main()
            report = json.loads((root / "report/comparison.json").read_text())
            qwen = next(r for r in report["rows"] if r["method"] == "qwen")
            self.assertEqual(qwen["alpha"], 1.0)
            self.assertEqual(qwen["dev_wer"], 0.0)
            self.assertEqual(qwen["wer"], 1.0)  # evaluation cannot choose a better alpha


if __name__ == "__main__":
    unittest.main()
