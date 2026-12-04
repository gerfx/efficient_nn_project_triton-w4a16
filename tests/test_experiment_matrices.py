"""CPU checks for matrix coverage, report integrity, and benchmark reuse."""

import json
import math
import sys
import tempfile
import unittest
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock, patch

import torch

from benchmarks import matmul as benchmark
from experiments.common import load_config
from experiments.matrices import (
    _error_metrics, _sample_graph_operation, _selected_measurements,
    _validate_native_case, benchmark_matrices, matrix_plan, storage_breakdown,
)
from w4a16 import Int4Weights, matmul_ref, quantize_ref
from w4a16._config import load_tuning_report

ROOT = Path(__file__).resolve().parents[1]
FINGERPRINT = "a" * 64


def fixture_inventory(config):
    names = ("q_proj", "k_proj", "gate_proj", "down_proj", "lm_head")
    rows = [
        {"name": name, "n": n, "k": k}
        for name, (_, n, k) in zip(names, benchmark.MODEL_SHAPES, strict=True)
    ]
    return {
        "model": {key: config["model"][key] for key in ("id", "revision")},
        "inventory": {"linear_layers": rows, "linear_count": len(rows), "unique_shape_count": len(rows)},
    }


def fixture_case(label, x, weights, original, rep_ms):
    m, k = x.shape
    n = weights.packed.shape[0]
    selected = benchmark._config_record(benchmark.DEFAULT_CONFIG)
    return {
        "layers": label, "m": m, "n": n, "k": k, "matmul_flops": 2 * m * n * k,
        "bf16_weight_bytes": original.nbytes,
        "int4_weight_bytes": weights.packed.nbytes + weights.scales.nbytes,
        "status": "ok", "selected_config": selected,
        "candidates": [{"config": selected, "status": "verified"}],
        "bf16_timings": {"p20_ms": 0.9, "median_ms": 1.0, "p80_ms": 1.1},
        "selected_timings": {"p20_ms": 1.9, "median_ms": 2.0, "p80_ms": 2.1},
        "speedup_vs_bf16": 0.5,
    }


@contextmanager
def triton_fixture(samples=None):
    triton = ModuleType("triton")
    triton.__path__ = []
    triton.__version__ = "3.4.0"
    testing = ModuleType("triton.testing")
    testing.do_bench_cudagraph = MagicMock(return_value=samples)
    triton.testing = testing
    with patch.dict(sys.modules, {"triton": triton, "triton.testing": testing}):
        yield testing.do_bench_cudagraph


@contextmanager
def worker_fixture(config):
    generator_type, randn, prepare = torch.Generator, torch.randn, benchmark._prepare_weights

    def cpu_randn(*args, **kwargs):
        return randn(*args, **dict(kwargs, device="cpu"))

    def cpu_weights(n, k, device, generator, keep_original):
        return prepare(n, k, torch.device("cpu"), generator, keep_original)

    def selected(x, weights, original, case, rep_ms, index):
        return {
            "m": case["m"], "n": case["n"], "k": case["k"],
            "storage": storage_breakdown(weights),
            "timings": {"bf16": {"samples_ms": [1.0]}, "int4": {"samples_ms": [2.0]}},
        }

    with (
        triton_fixture(),
        patch("experiments.matrices.a100_environment", return_value={
            "device": config["device"], "gpu": "A100 fixture", "compute_capability": [8, 0],
            "torch": str(torch.__version__), "cuda_build": "12.6",
        }),
        patch("experiments.matrices.load_matrix_inventory", return_value=fixture_inventory(config)),
        patch("torch.version.cuda", "12.6"),
        patch("torch.cuda.device", side_effect=lambda device: nullcontext()),
        patch("torch.Generator", side_effect=lambda device: generator_type(device="cpu")),
        patch("torch.randn", side_effect=cpu_randn),
        patch.object(benchmark, "_prepare_weights", side_effect=cpu_weights) as prepared,
        patch.object(benchmark, "_driver_version", return_value="fixture"),
        patch.object(benchmark, "_benchmark_case", side_effect=fixture_case) as tuned,
        patch("experiments.matrices._selected_measurements", side_effect=selected) as measured,
    ):
        yield prepared, tuned, measured


class MatrixPlanTests(unittest.TestCase):
    def test_full_covers_all_shapes_at_required_m_values(self):
        config = load_config(ROOT / "configs/full.json")
        plan = matrix_plan(config, fixture_inventory(config))
        self.assertEqual(len(plan), 15)
        self.assertEqual(
            {(row["m"], row["n"], row["k"]) for row in plan},
            {(m, n, k) for _, n, k in benchmark.MODEL_SHAPES for m in (128, 512, 2048)},
        )
        self.assertEqual([row["layers"] for row in plan[-3:]], ["lm_head"] * 3)

    def test_smoke_matches_existing_short_case(self):
        config = load_config(ROOT / "configs/smoke.json")
        self.assertEqual(
            matrix_plan(config, fixture_inventory(config)),
            [{"layers": "smoke", "m": 1, "n": 47, "k": 129}],
        )

    def test_additional_model_shapes_are_included(self):
        config = load_config(ROOT / "configs/full.json")
        inventory = fixture_inventory(config)
        inventory["inventory"]["linear_layers"].append({"name": "extra_proj", "n": 16, "k": 32})
        inventory["inventory"].update(linear_count=6, unique_shape_count=6)
        plan = matrix_plan(config, inventory)
        self.assertEqual(len(plan), 18)
        self.assertEqual({row["m"] for row in plan if row["n"] == 16}, {128, 512, 2048})

    def test_missing_head_shapes_or_revision_are_rejected(self):
        config = load_config(ROOT / "configs/full.json")
        for change in ("head", "shape", "revision"):
            inventory = fixture_inventory(config)
            if change == "revision":
                inventory["model"]["revision"] = "b" * 40
            else:
                position = -1 if change == "head" else 0
                inventory["inventory"]["linear_layers"].pop(position)
                inventory["inventory"].update(linear_count=4, unique_shape_count=4)
            with self.subTest(change=change), self.assertRaises(ValueError):
                matrix_plan(config, inventory)

    def test_duplicate_layers_and_missing_required_m_are_rejected(self):
        config = load_config(ROOT / "configs/full.json")
        inventory = fixture_inventory(config)
        inventory["inventory"]["linear_layers"][1]["name"] = "q_proj"
        with self.assertRaises(ValueError):
            matrix_plan(config, inventory)
        with patch.object(benchmark, "MODEL_M_VALUES", (128, 512)), self.assertRaisesRegex(ValueError, "M="):
            matrix_plan(config, fixture_inventory(config))


class StorageAndErrorTests(unittest.TestCase):
    def test_aligned_payload_and_metadata_are_separate(self):
        result = storage_breakdown(quantize_ref(torch.zeros((3, 128), dtype=torch.float16)))
        self.assertEqual(result["payload_bytes"], 192)
        self.assertEqual(result["scales_bytes"], 6)
        self.assertEqual(result["group_padding_bytes"], 0)
        self.assertEqual(result["payload_compression"], 4.0)
        self.assertAlmostEqual(result["total_compression"], 768 / 198)

    def test_odd_k_padding_is_not_counted_as_useful_payload(self):
        result = storage_breakdown(quantize_ref(torch.zeros((3, 129), dtype=torch.float16)))
        self.assertEqual(result["padded_k"], 256)
        self.assertEqual(result["payload_bytes"], 384)
        self.assertEqual(result["minimum_row_packed_bytes"], 195)
        self.assertEqual(result["group_padding_bytes"], 189)
        self.assertEqual(result["row_tail_padding_nibbles"], 3)
        self.assertEqual(result["total_bytes"], 396)

    def test_error_metrics_cover_chunk_boundaries(self):
        expected = torch.ones((2, benchmark.ROW_CHUNK + 1))
        actual = expected.clone()
        actual[:, -1] += 2
        result = _error_metrics(actual, expected)
        self.assertEqual(result["max_abs"], 2.0)
        self.assertAlmostEqual(result["rmse"], math.sqrt(8 / expected.numel()))
        self.assertAlmostEqual(result["relative_l2"], math.sqrt(8 / expected.numel()))

    def test_zero_reference_has_explicit_relative_error(self):
        zeros = torch.zeros((2, 3))
        self.assertEqual(_error_metrics(zeros, zeros)["relative_l2"], 0.0)
        self.assertIsNone(_error_metrics(torch.ones_like(zeros), zeros)["relative_l2"])

    def test_nan_and_mismatched_errors_are_rejected(self):
        with self.assertRaises(ValueError):
            _error_metrics(torch.zeros((1, 2)), torch.zeros((1, 3)))
        with self.assertRaises(ValueError):
            _error_metrics(torch.tensor([[float("nan")]]), torch.zeros((1, 1)))


class NativeReportTests(unittest.TestCase):
    def test_saved_a100_cases_pass_schema_checks_without_gpu_execution(self):
        report = json.loads((ROOT / "results/a100-matmul.json").read_text())
        for case in report["cases"]:
            _validate_native_case(case, {key: case[key] for key in ("m", "n", "k")})
        self.assertEqual(len(report["cases"]), 15)

    def test_failed_untimed_or_inconsistent_cases_are_rejected(self):
        config = load_config(ROOT / "configs/smoke.json")
        expected = matrix_plan(config, fixture_inventory(config))[0]
        weights, original = benchmark._prepare_weights(47, 129, "cpu", torch.Generator().manual_seed(1), True)
        case = fixture_case("smoke", torch.zeros((1, 129), dtype=torch.bfloat16), weights, original, 20)
        changes = (
            {"status": "failed"}, {"m": 2}, {"bf16_timings": {}},
            {"selected_config": {}}, {"speedup_vs_bf16": 0.6}, {"candidates": []},
        )
        for change in changes:
            with self.subTest(change=change), self.assertRaises(ValueError):
                _validate_native_case(dict(case, **change), expected)


class GraphSamplingTests(unittest.TestCase):
    def test_all_graph_samples_are_requested_and_preserved(self):
        operation = MagicMock()
        device = torch.device("cuda:1")
        with (
            triton_fixture([3.0, 1.0, 2.0]) as sampler,
            patch("torch.cuda.device", side_effect=lambda selected: nullcontext()) as context,
            patch("torch.cuda.synchronize") as synchronize,
        ):
            result = _sample_graph_operation(operation, device, 20)
        sampler.assert_called_once_with(operation, rep=20, return_mode="all")
        context.assert_called_once_with(device)
        synchronize.assert_called_once_with(device)
        operation.assert_called_once()
        self.assertEqual(result["samples_ms"], [3.0, 1.0, 2.0])
        self.assertEqual(result["median_ms"], 2.0)
        self.assertEqual(result["sample_semantics"], "mean_ms_per_gemm_per_graph_replay")

    def test_invalid_or_scalar_samples_are_rejected(self):
        for samples in ([], 1.0, [0.0], [float("nan")], [True]):
            with (
                self.subTest(samples=samples), triton_fixture(samples),
                patch("torch.cuda.device", side_effect=lambda device: nullcontext()),
                patch("torch.cuda.synchronize"), self.assertRaises(ValueError),
            ):
                _sample_graph_operation(lambda: None, torch.device("cuda:0"), 20)

    def test_selected_kernel_sampling_preserves_config_and_preallocated_output(self):
        weights = quantize_ref(torch.linspace(-1, 1, 129).half().repeat(3, 1))
        original = torch.linspace(-1, 1, 129).repeat(3, 1).to(torch.bfloat16)
        x = (torch.arange(258).reshape(2, 129) % 7).to(torch.bfloat16)
        case = fixture_case("test", x, weights, original, 20)
        launched, operations = [], []

        def launch(x, packed, scales, out, config):
            launched.append(config)
            out.copy_(matmul_ref(x, Int4Weights(packed, scales, x.shape[1], 128)))

        def sample(operation, device, rep_ms):
            operations.append(operation)
            operation()
            value = 1.0 if operation.func is torch.mm else 2.0
            return {"samples_ms": [value], "median_ms": value}

        module = ModuleType("w4a16._triton")
        module.launch_matmul = launch
        with (
            patch.dict(sys.modules, {"w4a16._triton": module}),
            patch("experiments.matrices._sample_graph_operation", side_effect=sample),
        ):
            result = _selected_measurements(x, weights, original, case, 20, 0)
        self.assertEqual(result["measurement_order"], ["bf16", "int4"])
        self.assertEqual(result["speedup_vs_bf16"], 0.5)
        self.assertEqual(result["kernel_vs_dequantized_error"]["max_abs"], 0.0)
        self.assertGreater(result["dequantized_vs_bf16_baseline_error"]["max_abs"], 0.0)
        self.assertIs(operations[0].keywords["out"], operations[1].args[3])
        self.assertTrue(all(config == benchmark.DEFAULT_CONFIG for config in launched))


class MatrixWorkerTests(unittest.TestCase):
    def test_cpu_guard_runs_before_metadata_or_weight_loading(self):
        config = load_config(ROOT / "configs/smoke.json")
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "matrices"
            with (
                patch("experiments.matrices.a100_environment", side_effect=RuntimeError("A100 required")),
                patch("experiments.matrices.load_matrix_inventory") as inventory,
                self.assertRaisesRegex(RuntimeError, "A100"),
            ):
                benchmark_matrices(config, run_fingerprint=FINGERPRINT, output_directory=output)
            inventory.assert_not_called()
            self.assertFalse(output.exists())

    def test_success_reuses_existing_tuner_and_publishes_compatible_report(self):
        config = load_config(ROOT / "configs/smoke.json")
        config["device"] = "cuda:1"
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "matrices"
            with worker_fixture(config) as (prepared, tuned, measured):
                report = benchmark_matrices(config, run_fingerprint=FINGERPRINT, output_directory=output)
            self.assertEqual(report["status"], "complete")
            self.assertEqual(len(report["benchmark_report"]["cases"]), 1)
            self.assertEqual(len(report["measurements"]), 1)
            self.assertEqual(report["benchmark_report"]["parameters"]["quantizer_implementation"], "pytorch_reference")
            self.assertEqual(prepared.call_count, 1)
            self.assertEqual(tuned.call_count, 1)
            self.assertEqual(measured.call_count, 1)
            environment, configs = load_tuning_report(output / "matmul.json")
            self.assertEqual(environment["device"], "cuda:1")
            self.assertEqual(configs[(1, 47, 129)], benchmark.DEFAULT_CONFIG)
            saved = json.loads((output / "matrix_run.json").read_text())
            self.assertEqual(saved, report)

    def test_failed_native_case_is_saved_without_publishing_tuning_file(self):
        config = load_config(ROOT / "configs/smoke.json")
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "matrices"
            with worker_fixture(config) as (_, tuned, measured):
                def fail(*args):
                    return dict(fixture_case(*args), status="failed")
                tuned.side_effect = fail
                with self.assertRaises(ValueError):
                    benchmark_matrices(config, run_fingerprint=FINGERPRINT, output_directory=output)
            saved = json.loads((output / "matrix_run.json").read_text())
            self.assertEqual(saved["status"], "failed")
            self.assertEqual(saved["benchmark_report"]["cases"][0]["status"], "failed")
            measured.assert_not_called()
            self.assertFalse((output / "matmul.json").exists())

    def test_supplement_failure_retains_completed_cases(self):
        config = load_config(ROOT / "configs/smoke.json")
        plan = matrix_plan(config, fixture_inventory(config))
        plan.append(dict(plan[0], m=2))
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "matrices"
            with worker_fixture(config) as (_, _, measured), patch("experiments.matrices.matrix_plan", return_value=plan):
                selected = measured.side_effect
                def interrupt(*args):
                    if args[-1] == 1:
                        raise RuntimeError("interrupted")
                    return selected(*args)
                measured.side_effect = interrupt
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    benchmark_matrices(config, run_fingerprint=FINGERPRINT, output_directory=output)
            saved = json.loads((output / "matrix_run.json").read_text())
            self.assertEqual(saved["status"], "failed")
            self.assertEqual(len(saved["benchmark_report"]["cases"]), 2)
            self.assertEqual(len(saved["measurements"]), 1)
            self.assertFalse((output / "matmul.json").exists())

    def test_existing_directory_and_invalid_identity_are_rejected(self):
        config = load_config(ROOT / "configs/smoke.json")
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileExistsError):
                benchmark_matrices(config, run_fingerprint=FINGERPRINT, output_directory=Path(directory))
            with self.assertRaises(ValueError):
                benchmark_matrices(config, run_fingerprint="main", output_directory=Path(directory) / "new")


if __name__ == "__main__":
    unittest.main()
