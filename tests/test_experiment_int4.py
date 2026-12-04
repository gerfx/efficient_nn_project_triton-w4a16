"""CPU checks for native-backend dispatch, complete conversion and rejection paths."""

import copy
import importlib.util
import sys
import tempfile
import unittest
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, patch

import torch
from torch import nn

from experiments.common import load_config
from experiments.int4 import _kernel_inputs, audit_model, check_backend, convert_model
from experiments.model import _storage_key, inventory_model, model_storage
from w4a16 import matmul_ref, quantize_ref

ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def cpu_integration():
    # Load the unchanged integration with a CPU quantizer substitute confined to this test.
    quantizer = ModuleType("w4a16.quantize")
    quantizer.quantize = Mock(side_effect=quantize_ref)
    spec = importlib.util.spec_from_file_location(
        "_integration_under_test", ROOT / "llama_int4_reference/int4_llama.py",
    )
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"w4a16.quantize": quantizer}):
        spec.loader.exec_module(module)
    module.matmul = matmul_ref
    with patch("experiments.int4._integration", return_value=(module.QuantizedLinear, module.quantize_llama)):
        yield module, quantizer.quantize


class ConversionTests(unittest.TestCase):
    def setUp(self):
        from transformers import LlamaConfig, LlamaForCausalLM

        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous)
        torch.manual_seed(42)
        model_config = LlamaConfig(
            vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
            num_attention_heads=2, num_key_value_heads=1, use_cache=False, tie_word_embeddings=True,
        )
        self.model = LlamaForCausalLM(model_config).to(torch.bfloat16).eval()
        self.config = load_config(ROOT / "configs/smoke.json")
        self.config["device"] = "cpu"
        self.model.config._attn_implementation = self.config["model"]["attention_backend"]

    def test_real_integration_converts_every_linear_and_preserves_embedding(self):
        embedding = self.model.get_input_embeddings().weight
        original = embedding.clone()
        before_bytes = model_storage(self.model)["unique_storage_bytes"]
        with cpu_integration() as (module, quantizer):
            report = convert_model(self.model, self.config)
            self.assertEqual(quantizer.call_count, 15)
            self.assertTrue(all(call.args[0].dtype == torch.float16 for call in quantizer.call_args_list))
            self.assertEqual(report["converted_count"], 15)
            self.assertEqual(report["linear_count_after"], 0)
            self.assertIn("lm_head", {row["name"] for row in report["layers"]})
            self.assertEqual(report["excluded_linear_layers"], [])
            self.assertEqual(report["unique_model_storage_bytes_before"], before_bytes)
            self.assertEqual(report["unique_model_storage_bytes_after"], model_storage(self.model)["unique_storage_bytes"])
            self.assertEqual(report["total_linear_weight_bytes"], report["payload_bytes"] + report["scales_bytes"])
            self.assertEqual(report["logical_linear_weight_bytes_before"], 2 * sum(r["n"] * r["k"] for r in report["layers"]))
            self.assertTrue(torch.equal(embedding, original))
            self.assertIs(embedding, self.model.get_input_embeddings().weight)
            self.assertIsInstance(self.model.lm_head, module.QuantizedLinear)
            self.assertEqual(self.model.lm_head.scales.dtype, torch.float16)
            self.assertFalse(any(isinstance(layer, nn.Linear) for layer in self.model.modules()))
            with torch.inference_mode():
                logits = self.model(torch.tensor([[1, 2, 3]]), use_cache=False).logits
            self.assertEqual(logits.shape, (1, 3, 32))
            self.assertTrue(torch.isfinite(logits).all())

    def test_unexpected_linear_fails_before_mutating_model(self):
        self.model.extra = nn.Linear(16, 16, bias=False).to(torch.bfloat16)
        with cpu_integration() as (_, quantizer), self.assertRaisesRegex(ValueError, "inventory"):
            convert_model(self.model, self.config)
        quantizer.assert_not_called()

    def test_backend_and_buffer_corruption_are_rejected(self):
        for corruption in ("reference", "scale_dtype", "dense_weight", "missing_head"):
            model = copy.deepcopy(self.model)
            before = inventory_model(model)
            key = _storage_key(model.get_input_embeddings().weight)
            with self.subTest(corruption=corruption), cpu_integration():
                convert_model(model, self.config)
                if corruption == "reference":
                    model.lm_head.backend = "reference"
                elif corruption == "scale_dtype":
                    model.lm_head.scales = model.lm_head.scales.bfloat16()
                elif corruption == "dense_weight":
                    model.lm_head.weight = nn.Parameter(torch.ones(32, 16, dtype=torch.bfloat16))
                else:
                    model.lm_head = nn.Linear(16, 32, bias=False).to(torch.bfloat16)
                with self.assertRaises(ValueError):
                    audit_model(model, before, key)

    def test_incomplete_replacement_list_is_rejected(self):
        with cpu_integration() as (module, _):
            convert = module.quantize_llama
            with patch.object(module, "quantize_llama", side_effect=lambda *a, **k: convert(*a, **k)[:-1]):
                with patch("experiments.int4._integration", side_effect=lambda: (module.QuantizedLinear, module.quantize_llama)):
                    with self.assertRaisesRegex(ValueError, "incomplete"):
                        convert_model(self.model, self.config)


class BackendCheckTests(unittest.TestCase):
    def test_cpu_is_rejected_before_quantizer_import(self):
        config = load_config(ROOT / "configs/smoke.json")
        with tempfile.TemporaryDirectory() as directory, self.assertRaisesRegex(RuntimeError, "CUDA"):
            check_backend(config, run_fingerprint="a" * 64, output_path=Path(directory) / "check.json")

    def test_kernel_cases_cover_rounding_zeros_tiny_values_and_padding(self):
        cases = dict(_kernel_inputs(torch.device("cpu"), 42))
        self.assertEqual(len(cases), 6)
        self.assertEqual(cases["zeros"].shape, (3, 129))
        self.assertEqual(cases["small_values"][0, 0].item(), 2**-24)
        self.assertTrue((cases["ties_to_even"] == .5).any())
        self.assertEqual({source.shape[1] for source in cases.values()}, {127, 128, 129, 256})

    def test_acceptance_report_records_failure_without_changing_tolerances(self):
        from experiments.workflow import read_json

        config = load_config(ROOT / "configs/smoke.json")
        config["device"] = "cpu"
        stub = ModuleType("w4a16.quantize")
        stub.quantize = Mock(side_effect=quantize_ref)
        for corrupt in (False, True):
            with self.subTest(corrupt=corrupt), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "check.json"
                def multiply(x, weights):
                    output = matmul_ref(x, weights)
                    return output + 1 if corrupt else output
                with (
                    patch.dict(sys.modules, {"w4a16.quantize": stub}),
                    patch("experiments.int4.a100_environment", return_value={"fixture": True}),
                    patch("experiments.int4.matmul", side_effect=multiply),
                    patch("experiments.int4.torch.cuda.device", return_value=nullcontext()),
                    patch("experiments.int4.torch.autocast", return_value=nullcontext()),
                ):
                    if corrupt:
                        with self.assertRaises(AssertionError):
                            check_backend(config, run_fingerprint="a" * 64, output_path=path)
                    else:
                        check_backend(config, run_fingerprint="a" * 64, output_path=path)
                report = read_json(path)
                self.assertEqual((report["matmul_atol"], report["matmul_rtol"]), (.01, .01))
                self.assertEqual(report["status"], "failed" if corrupt else "complete")
                if not corrupt:
                    self.assertEqual(len(report["cases"]), 6)
                    self.assertEqual(sum(len(row["matmuls"]) for row in report["cases"]), 12)


if __name__ == "__main__":
    unittest.main()

