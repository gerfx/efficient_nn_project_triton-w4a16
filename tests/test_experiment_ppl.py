"""Numerical checks for causal shift, target coverage, and PPL resume."""

import copy
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from experiments.data import Corpus, hash_tokens
from experiments.ppl import evaluate_ppl, score_windows, window_nll

PROTOCOL = {"run_fingerprint": "a" * 64, "variant": "bf16", "backend": "torch"}
OLD_THREADS = None


def setUpModule():
    global OLD_THREADS
    OLD_THREADS = torch.get_num_threads()
    torch.set_num_threads(1)


def tearDownModule():
    torch.set_num_threads(OLD_THREADS)


def synthetic_corpus(tokens):
    tensor = torch.tensor(tokens, dtype=torch.long)
    return Corpus(tensor, {
        "schema_version": 1, "source": {"kind": "synthetic"},
        "tokenizer": {"id": "synthetic"}, "preprocessing": {"kind": "synthetic"},
        "token_count": len(tokens), "token_sha256": hash_tokens(tensor),
    })


class ToyLanguageModel(nn.Module):
    def __init__(self, vocab=7, uniform=False):
        super().__init__()
        self.register_buffer("anchor", torch.tensor(0.0))
        self.vocab, self.uniform = vocab, uniform
        self.calls, self.fail_at = 0, None

    def forward(self, input_ids, use_cache, return_dict):
        if self.training or torch.is_grad_enabled() or use_cache or not return_dict:
            raise AssertionError("Evaluation must disable training, gradients and KV cache")
        self.calls += 1
        if self.calls == self.fail_at:
            raise RuntimeError("Interrupted forward")
        center = (input_ids.cumsum(-1) + torch.arange(input_ids.shape[1])) % self.vocab
        logits = -(torch.arange(self.vocab) - center[..., None]).abs().float() * 0.7
        if self.uniform:
            logits.zero_()
        return SimpleNamespace(logits=logits)


class WindowTests(unittest.TestCase):
    def test_targets_are_covered_once_for_many_boundaries(self):
        for count in range(2, 40):
            for context in range(2, 13):
                for stride in range(1, context):
                    windows = score_windows(count, context, stride)
                    covered = [target for w in windows for target in range(w.first_target, w.end)]
                    self.assertEqual(covered, list(range(1, count)))
                    self.assertTrue(all(w.begin < w.first_target < w.end <= count for w in windows))
                    self.assertTrue(all(w.end - w.begin <= context for w in windows))

    def test_expected_full_wikitext_window_count(self):
        windows = score_windows(289077, 2048, 1024)
        self.assertEqual(len(windows), 282)
        self.assertEqual(sum(w.target_count for w in windows), 289076)

    def test_invalid_window_parameters(self):
        for args in ((1, 8, 4), (10, 1, 1), (10, 8, 8), (10, 8, 0), (True, 8, 4)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                score_windows(*args)


class PerplexityTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.corpus = synthetic_corpus([0, 1, 3, 2, 6, 4, 1, 0, 5, 3, 2, 4, 6])

    def evaluate(self, model=None, path="ppl.json", **changes):
        settings = {
            "context": 6, "stride": 3, "checkpoint_path": self.root / path,
            "protocol": PROTOCOL, "loss_chunk_size": 2, "progress": False,
        }
        settings.update(changes)
        return evaluate_ppl(model if model is not None else ToyLanguageModel(), self.corpus, **settings)

    def test_uniform_distribution_has_ppl_equal_to_vocabulary_size(self):
        result = self.evaluate(ToyLanguageModel(uniform=True))
        self.assertAlmostEqual(result["ppl"], 7.0, places=5)
        self.assertEqual(result["num_scored_tokens"], 12)
        self.assertTrue(result["completed_selected_corpus"])
        self.assertFalse(result["is_full_wikitext2_test"])

    def test_nonuniform_causal_shift_and_overlap_match_manual_nll(self):
        tokens = self.corpus.tokens.tolist()
        expected = 0.0
        # Each pair gives a target position and the beginning of its context window.
        targets = [(j, 0) for j in range(1, 6)] + [(j, 3) for j in range(6, 9)]
        targets += [(j, 6) for j in range(9, 12)] + [(12, 9)]
        for target, begin in targets:
            prediction_position = target - begin - 1
            center = (sum(tokens[begin:target]) + prediction_position) % 7
            logits = [-abs(v - center) * 0.7 for v in range(7)]
            expected += math.log(sum(math.exp(value) for value in logits)) - logits[tokens[target]]
        result = self.evaluate()
        self.assertAlmostEqual(result["sum_nll"], expected, places=5)
        self.assertAlmostEqual(result["ppl"], math.exp(expected / 12), places=5)
        self.assertEqual([w["num_scored_tokens"] for w in result["windows"]], [5, 3, 3, 1])

    def test_loss_chunk_size_preserves_nll(self):
        first = self.evaluate(path="small.json", loss_chunk_size=1)
        second = self.evaluate(path="large.json", loss_chunk_size=64)
        self.assertAlmostEqual(first["sum_nll"], second["sum_nll"], places=7)

    def test_interrupted_resume_matches_fresh_and_completed_resume_is_idempotent(self):
        model = ToyLanguageModel()
        partial = self.evaluate(model, max_new_windows=2)
        self.assertEqual(partial["status"], "partial")
        resumed = self.evaluate(model)
        fresh = self.evaluate(path="fresh.json")
        self.assertEqual(resumed["sum_nll"], fresh["sum_nll"])
        self.assertEqual(resumed["num_scored_tokens"], fresh["num_scored_tokens"])
        calls = model.calls
        repeated = self.evaluate(model)
        self.assertEqual(model.calls, calls)
        self.assertEqual(repeated, resumed)

    def test_failed_forward_preserves_previous_checkpoint(self):
        model = ToyLanguageModel()
        model.fail_at = 2
        with self.assertRaisesRegex(RuntimeError, "Interrupted"):
            self.evaluate(model)
        saved = json.loads((self.root / "ppl.json").read_text())
        self.assertEqual(saved["next_window"], 1)
        model.fail_at = None
        resumed = self.evaluate(model)
        fresh = self.evaluate(path="fresh.json")
        self.assertEqual(resumed["sum_nll"], fresh["sum_nll"])

    def test_changed_protocol_tokens_and_backend_are_rejected(self):
        self.evaluate(max_new_windows=1)
        for changes in (
            {"stride": 2}, {"loss_chunk_size": 3},
            {"protocol": dict(PROTOCOL, backend="triton")},
            {"protocol": dict(PROTOCOL, variant="int4")},
            {"protocol": dict(PROTOCOL, run_fingerprint="b" * 64)},
        ):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, "different"):
                self.evaluate(**changes)
        self.corpus = synthetic_corpus([1, 1, 3, 2, 6, 4, 1, 0, 5, 3, 2, 4, 6])
        with self.assertRaisesRegex(ValueError, "different"):
            self.evaluate()

    def test_corrupted_checkpoint_is_rejected(self):
        self.evaluate(max_new_windows=1)
        original = json.loads((self.root / "ppl.json").read_text())
        for field, value in (("next_window", True), ("num_scored_tokens", 4), ("sum_nll", -1.0)):
            altered = copy.deepcopy(original)
            altered[field] = value
            (self.root / "ppl.json").write_text(json.dumps(altered))
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.evaluate()
        altered = copy.deepcopy(original)
        altered["windows"][0]["first_target"] = 0
        (self.root / "ppl.json").write_text(json.dumps(altered))
        with self.assertRaises(ValueError):
            self.evaluate()

    def test_token_limit_is_reported_as_partial_corpus(self):
        result = self.evaluate(max_tokens=8)
        self.assertEqual(result["num_scored_tokens"], 7)
        self.assertEqual(result["selected_token_count"], 8)
        self.assertEqual(result["full_corpus_token_count"], 13)
        self.assertTrue(result["completed_selected_corpus"])
        self.assertFalse(result["is_full_wikitext2_test"])

    def test_explicit_run_identity_and_backend_are_required(self):
        for protocol in ({}, dict(PROTOCOL, backend=""), dict(PROTOCOL, run_fingerprint="main")):
            with self.subTest(protocol=protocol), self.assertRaises(ValueError):
                self.evaluate(protocol=protocol)

    def test_nonfinite_logits_are_rejected_without_checkpoint(self):
        model = ToyLanguageModel()

        def invalid_forward(**kwargs):
            length = kwargs["input_ids"].shape[1]
            return SimpleNamespace(logits=torch.full((1, length, 7), float("nan")))

        model.forward = invalid_forward
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            self.evaluate(model)
        self.assertFalse((self.root / "ppl.json").exists())

    def test_tiny_random_llama_resume_matches_fresh(self):
        from transformers import LlamaConfig, LlamaForCausalLM

        torch.manual_seed(42)
        config = LlamaConfig(
            vocab_size=7, hidden_size=16, intermediate_size=32,
            num_hidden_layers=1, num_attention_heads=2,
            num_key_value_heads=1, tie_word_embeddings=True,
        )
        model = LlamaForCausalLM(config).eval()
        partial = self.evaluate(model, max_new_windows=1)
        self.assertEqual(partial["status"], "partial")
        resumed = self.evaluate(model)
        fresh = self.evaluate(model, path="fresh.json")
        self.assertEqual(resumed["sum_nll"], fresh["sum_nll"])
        self.assertEqual(resumed["num_scored_tokens"], 12)

    def test_invalid_local_target_is_rejected(self):
        with self.assertRaises(ValueError):
            window_nll(ToyLanguageModel().eval(), self.corpus.tokens[None], 0)


if __name__ == "__main__":
    unittest.main()
