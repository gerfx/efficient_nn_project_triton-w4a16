"""CPU checks for model inventory, A100 guards, and measurement bookkeeping."""

import copy
import json
import tempfile
import unittest
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from torch import nn

from experiments.common import load_config
from experiments.data import Corpus, hash_tokens
from experiments.model import (
    _check_logits, _measure_forward, _validate_model, _validate_wikitext,
    a100_environment, benchmark_model, inference_math, inventory_model,
    load_bf16_baseline, model_storage, speed_cases,
)

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = {"run_fingerprint": "a" * 64, "variant": "bf16", "backend": "torch"}


def small_config():
    config = load_config(ROOT / "configs" / "smoke.json")
    config["model_speed"].update(sequence_lengths=[4, 8], windows_per_length=2, warmup=2, repeats=3)
    return config


def make_corpus(config, count=32):
    tokens = torch.arange(count, dtype=torch.long) % 31
    return Corpus(tokens, {
        "schema_version": 1, "token_count": count, "token_sha256": hash_tokens(tokens),
        "source": {
            "kind": "wikitext",
            **{key: config["dataset"][key] for key in ("id", "revision", "config", "split")},
        },
        "tokenizer": {key: config["model"][key] for key in ("id", "revision")},
        "preprocessing": {
            "join_separator": "\n\n", "add_special_tokens": False,
            "prepend_bos_if_available": True, "token_encoding": "int64_little_endian",
        },
    })


class SharedModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(11, 4)
        self.lm_head = nn.Linear(4, 11, bias=False)
        self.lm_head.weight = self.embedding.weight
        self.register_buffer("weight_view", self.embedding.weight.detach()[:2])
        self.register_buffer("codes", torch.zeros(3, dtype=torch.int8))

    def get_input_embeddings(self):
        return self.embedding

    def get_output_embeddings(self):
        return self.lm_head


def tiny_llama():
    from transformers import LlamaConfig, LlamaForCausalLM

    config = LlamaConfig(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, tie_word_embeddings=True,
        use_cache=False,
    )
    config._attn_implementation = "sdpa"
    return LlamaForCausalLM(config).eval()


@contextmanager
def cuda_fixture(name="NVIDIA A100-SXM4-80GB", major=8, native_bf16=True):
    properties = SimpleNamespace(
        name=name, major=major, minor=0, total_memory=80 * 1024**3, uuid="fixture-uuid",
    )
    with (
        patch("torch.version.cuda", "12.6"),
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.device_count", return_value=2),
        patch("torch.cuda.device", side_effect=lambda device: nullcontext()),
        patch("torch.cuda.get_device_properties", return_value=properties),
        patch("torch.cuda.is_bf16_supported", return_value=native_bf16) as support,
    ):
        yield support


class InventoryTests(unittest.TestCase):
    def test_linear_inventory_includes_tied_head(self):
        report = inventory_model(SharedModel())
        self.assertEqual(report["linear_count"], 1)
        self.assertEqual(report["weight_shapes"][0]["layers"], ["lm_head"])
        self.assertEqual(report["linear_layers"][0]["n"], 11)
        self.assertTrue(report["embedding_lm_head_shared"])
        self.assertTrue(report["linear_layers"][0]["shares_input_embedding"])

    def test_storage_counts_aliases_views_and_integer_buffers(self):
        model = SharedModel()
        report = model_storage(model)
        expected = model.embedding.weight.untyped_storage().nbytes() + model.codes.nbytes
        self.assertEqual(report["unique_storage_bytes"], expected)
        self.assertEqual(report["unique_storage_count"], 2)
        self.assertEqual(report["storage_bytes_by_device"], {"cpu": expected})
        self.assertGreater(report["logical_tensor_bytes_with_aliases"], expected)
        aliases = report["storages"][0]["tensors"]
        self.assertIn("parameter:embedding.weight", aliases)
        self.assertIn("parameter:lm_head.weight", aliases)
        self.assertIn("buffer:weight_view", aliases)

    def test_meta_inventory_is_supported_but_storage_is_rejected(self):
        with torch.device("meta"):
            model = SharedModel()
        self.assertTrue(inventory_model(model)["embedding_lm_head_shared"])
        with self.assertRaisesRegex(ValueError, "materialized"):
            model_storage(model)

    def test_tiny_llama_inventory_and_bf16_forward(self):
        model = tiny_llama().to(torch.bfloat16)
        inventory = inventory_model(model)
        self.assertEqual(inventory["linear_count"], 8)
        self.assertTrue(inventory["embedding_lm_head_shared"])
        _validate_model(model, torch.device("cpu"), "sdpa", dense_bf16=True)
        ids = torch.tensor([[1, 2, 3]])
        with torch.inference_mode():
            output = model(input_ids=ids, use_cache=False, return_dict=True)
        self.assertTrue(_check_logits(output, ids, 32)["finite"])

    def test_dense_baseline_rejects_broken_tied_storage(self):
        model = tiny_llama().to(torch.bfloat16)
        model.lm_head.weight = nn.Parameter(model.lm_head.weight.detach().clone())
        with self.assertRaisesRegex(ValueError, "shared"):
            _validate_model(model, torch.device("cpu"), "sdpa", dense_bf16=True)

    def test_float32_baseline_and_wrong_attention_are_rejected(self):
        model = tiny_llama()
        with self.assertRaisesRegex(ValueError, "BF16"):
            _validate_model(model, torch.device("cpu"), "sdpa", dense_bf16=True)
        with self.assertRaisesRegex(ValueError, "attention"):
            _validate_model(model, torch.device("cpu"), "eager", dense_bf16=False)


class A100Tests(unittest.TestCase):
    def test_native_bf16_and_selected_device_are_recorded(self):
        with cuda_fixture() as support:
            environment = a100_environment("cuda:1")
        self.assertEqual(environment["device"], "cuda:1")
        self.assertEqual(environment["compute_capability"], [8, 0])
        self.assertEqual(environment["total_memory_bytes"], 80 * 1024**3)
        support.assert_called_once_with(including_emulation=False)

    def test_other_gpus_and_emulated_bf16_are_rejected(self):
        for name, major, native in (
            ("Tesla T4", 7, False), ("NVIDIA H100", 9, True),
            ("NVIDIA A100-SXM4-80GB", 8, False),
        ):
            with self.subTest(name=name), cuda_fixture(name, major, native), self.assertRaises(RuntimeError):
                a100_environment("cuda:0")

    def test_cpu_and_missing_device_index_are_rejected(self):
        for device in ("cpu", "cuda"):
            with self.subTest(device=device), self.assertRaises(ValueError):
                a100_environment(device)

    def test_loader_checks_gpu_before_loading_weights(self):
        with (
            patch("torch.cuda.is_available", return_value=False),
            patch("transformers.AutoModelForCausalLM.from_pretrained") as loader,
            self.assertRaisesRegex(RuntimeError, "CUDA"),
        ):
            load_bf16_baseline(small_config())
        loader.assert_not_called()

    def test_loader_pins_revision_bf16_attention_and_safetensors(self):
        config = small_config()
        model = MagicMock()
        model.config = SimpleNamespace(_commit_hash=config["model"]["revision"], use_cache=True)
        model.to.return_value = model
        model.eval.return_value = model
        with (
            patch("experiments.model.a100_environment"),
            patch("experiments.model._validate_model") as validate,
            patch("transformers.AutoModelForCausalLM.from_pretrained", return_value=(model, {})) as loader,
        ):
            self.assertIs(load_bf16_baseline(config, local_files_only=True), model)
        kwargs = loader.call_args.kwargs
        self.assertEqual(kwargs["revision"], config["model"]["revision"])
        self.assertIs(kwargs["torch_dtype"], torch.bfloat16)
        self.assertEqual(kwargs["attn_implementation"], "sdpa")
        self.assertIs(kwargs["use_safetensors"], True)
        self.assertIs(kwargs["trust_remote_code"], False)
        self.assertIs(kwargs["local_files_only"], True)
        self.assertNotIn("device_map", kwargs)
        self.assertIs(model.config.use_cache, False)
        model.to.assert_called_once_with(torch.device("cuda:0"))
        validate.assert_called_once()

    def test_missing_weights_and_wrong_revision_are_rejected(self):
        config = small_config()
        for revision, loading in (
            (config["model"]["revision"], {"missing_keys": ["lm_head.weight"]}),
            ("b" * 40, {}),
        ):
            model = MagicMock()
            model.config = SimpleNamespace(_commit_hash=revision)
            with (
                self.subTest(revision=revision),
                patch("experiments.model.a100_environment"),
                patch("transformers.AutoModelForCausalLM.from_pretrained", return_value=(model, loading)),
                self.assertRaises(ValueError),
            ):
                load_bf16_baseline(config)
            model.to.assert_not_called()


class WorkloadTests(unittest.TestCase):
    def test_fixed_windows_and_input_hashes(self):
        config = small_config()
        corpus = make_corpus(config)
        cases = speed_cases(corpus, config)
        self.assertEqual([case["begin_token"] for case in cases], [0, 4, 0, 8])
        for case in cases:
            ids = corpus.tokens[case["begin_token"]:case["end_token"]]
            self.assertEqual(case["input_token_sha256"], hash_tokens(ids))
            self.assertEqual(ids.numel(), case["sequence_length"])

    def test_insufficient_tokens_are_not_silently_truncated(self):
        with self.assertRaisesRegex(ValueError, "too short"):
            speed_cases(make_corpus(small_config(), count=12), small_config())

    def test_wrong_dataset_tokenizer_and_preprocessing_are_rejected(self):
        config = small_config()
        original = make_corpus(config)
        for group, key, value in (
            ("source", "kind", "synthetic"), ("source", "revision", "b" * 40),
            ("tokenizer", "revision", "b" * 40), ("preprocessing", "add_special_tokens", True),
        ):
            metadata = copy.deepcopy(original.metadata)
            metadata[group][key] = value
            with self.subTest(group=group, key=key), self.assertRaises(ValueError):
                _validate_wikitext(Corpus(original.tokens, metadata), config)

    def test_cpu_does_not_produce_a_performance_report(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "model.json"
            with patch("torch.cuda.is_available", return_value=False), self.assertRaises(RuntimeError):
                benchmark_model(
                    tiny_llama(), make_corpus(small_config()), small_config(),
                    protocol=PROTOCOL, output_path=output,
                )
            self.assertFalse(output.exists())

    def test_existing_speed_report_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "model.json"
            output.write_text("existing report", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                benchmark_model(
                    tiny_llama(), make_corpus(small_config()), small_config(),
                    protocol=PROTOCOL, output_path=output,
                )
            self.assertEqual(output.read_text(), "existing report")

    def test_report_saves_completed_cases_when_a_later_measurement_fails(self):
        config = small_config()
        model = tiny_llama()
        timings = {"samples_ms": [1.0], "median_ms": 1.0}
        original_to = torch.Tensor.to

        def cpu_inputs(tensor, *args, **kwargs):
            if args and isinstance(args[0], torch.device) and args[0].type == "cuda":
                return tensor
            return original_to(tensor, *args, **kwargs)

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "model.json"
            with (
                patch("experiments.model.a100_environment", return_value={"gpu": "mock"}),
                patch("experiments.model._validate_model"),
                patch("torch.cuda.device", side_effect=lambda device: nullcontext()),
                patch.object(torch.Tensor, "to", cpu_inputs),
                patch("experiments.model._check_logits", return_value={"finite": True}),
                patch("experiments.model._measure_forward", side_effect=[timings, RuntimeError("interrupted")]),
                self.assertRaisesRegex(RuntimeError, "interrupted"),
            ):
                benchmark_model(model, make_corpus(config), config, protocol=PROTOCOL, output_path=output)
            saved = json.loads(output.read_text())
            self.assertEqual(saved["status"], "failed")
            self.assertEqual(len(saved["cases"]), 1)
            self.assertEqual(saved["expected_cases"], 4)
            self.assertEqual(saved["error"]["type"], "RuntimeError")

    def test_logits_shape_dtype_and_finiteness_are_checked(self):
        ids = torch.tensor([[1, 2]])
        for logits in (
            torch.zeros((1, 1, 4), dtype=torch.bfloat16),
            torch.zeros((1, 2, 4)),
            torch.full((1, 2, 4), float("nan"), dtype=torch.bfloat16),
        ):
            with self.subTest(shape=logits.shape), self.assertRaises(ValueError):
                _check_logits(SimpleNamespace(logits=logits), ids, 4)


class TimingTests(unittest.TestCase):
    def test_math_flags_are_restored_after_failure(self):
        flags = torch.backends.cuda.matmul
        before = flags.allow_tf32, flags.allow_bf16_reduced_precision_reduction
        with self.assertRaisesRegex(RuntimeError, "stop"):
            with inference_math():
                self.assertFalse(flags.allow_tf32)
                self.assertFalse(flags.allow_bf16_reduced_precision_reduction)
                raise RuntimeError("stop")
        self.assertEqual((flags.allow_tf32, flags.allow_bf16_reduced_precision_reduction), before)

    def test_cpu_timings_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "CUDA"):
            _measure_forward(None, torch.tensor([[1, 2]]), warmup=1, repeats=1)

    def test_mocked_events_exclude_warmup_and_release_outputs_before_peak_reset(self):
        log, live, durations = [], [0], iter([1.0, 2.0, 3.0])

        class Output:
            def __init__(self):
                if live[0]:
                    raise AssertionError("Previous output is still live")
                live[0] += 1

            def __del__(self):
                live[0] -= 1

        class Model:
            config = SimpleNamespace(vocab_size=4)

            def __call__(self, **kwargs):
                if torch.is_grad_enabled() or kwargs["use_cache"] or not kwargs["return_dict"]:
                    raise AssertionError("Invalid inference mode")
                log.append("forward")
                return Output()

        class Event:
            def __init__(self, enable_timing):
                if not enable_timing:
                    raise AssertionError("Event timing is disabled")

            def record(self):
                log.append("record")

            def synchronize(self):
                log.append("event_sync")

            def elapsed_time(self, other):
                log.append("elapsed")
                return next(durations)

        def reset(device):
            self.assertEqual(live[0], 0)
            log.append("reset_peak")

        def check(*args):
            log.append("check_logits")

        ids = SimpleNamespace(device=torch.device("cuda:1"), numel=lambda: 4)
        before = dict(allocated_bytes=100, reserved_bytes=200, peak_allocated_bytes=100, peak_reserved_bytes=200)
        after = dict(allocated_bytes=100, reserved_bytes=200, peak_allocated_bytes=140, peak_reserved_bytes=220)
        with (
            patch("torch.cuda.device", side_effect=lambda device: nullcontext()) as selected,
            patch("torch.cuda.Event", Event),
            patch("torch.cuda.synchronize"),
            patch("torch.cuda.reset_peak_memory_stats", side_effect=reset),
            patch("experiments.model._cuda_memory", side_effect=[before, after]),
            patch("experiments.model._check_logits", new=check),
        ):
            result = _measure_forward(Model(), ids, warmup=2, repeats=3)
        selected.assert_called_once_with(torch.device("cuda:1"))
        self.assertEqual(result["samples_ms"], [1.0, 2.0, 3.0])
        self.assertEqual(result["median_ms"], 2.0)
        self.assertEqual(result["input_tokens_per_second"], 2000.0)
        self.assertEqual(result["memory"]["peak_incremental_allocated_bytes"], 40)
        self.assertEqual(log[:log.index("reset_peak")].count("forward"), 2)
        self.assertEqual(log[log.index("reset_peak"):].count("forward"), 3)
        self.assertEqual(live[0], 0)


if __name__ == "__main__":
    unittest.main()
