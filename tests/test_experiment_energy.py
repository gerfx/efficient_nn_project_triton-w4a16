"""CPU checks for energy provenance, raw NVML windows and stage orchestration."""

import copy
import csv
import hashlib
import json
import statistics
import sys
import tempfile
import unittest
import zipfile
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import torch

from benchmarks import energy as native_energy
from benchmarks import matmul
from experiments.common import atomic_json, canonical_hash, load_config
from experiments.energy import benchmark_energy, validate_matrix_source
from experiments.matrices import matrix_plan
from experiments.summarize import _energy_rows, archive_run, summarize_run
from experiments.worker import _save_result, run_stage
from experiments.workflow import execute_run, read_json, result_identity
from test_experiment_matrices import fixture_inventory
from test_experiment_workflow import ENVIRONMENT, GPU, RunFixture
from w4a16 import Int4Weights, matmul_ref

ROOT = Path(__file__).resolve().parents[1]
FINGERPRINT = "a" * 64
ENERGY_GPU = {**GPU, "triton": "3.4.0", "cuda": "12.6"}


def matrix_fixture(config, fingerprint=FINGERPRINT):
    inventory = fixture_inventory(config)
    plan = matrix_plan(config, inventory)
    cases, measurements = [], []
    selected = matmul._config_record(matmul.DEFAULT_CONFIG)
    for row in plan:
        n, k = row["n"], row["k"]
        groups = (k + 127) // 128
        total = n * groups * 66
        cases.append({
            **row, "status": "ok", "selected_config": selected,
            "candidates": [{"status": "verified", "config": selected}],
            "bf16_timings": {"p20_ms": 1.0, "median_ms": 1.0, "p80_ms": 1.0},
            "selected_timings": {"p20_ms": 2.0, "median_ms": 2.0, "p80_ms": 2.0},
            "speedup_vs_bf16": .5, "int4_weight_bytes": total,
        })
        measurements.append({
            **row, "selected_config": selected,
            "timings": {"bf16": {"samples_ms": [1.0], "median_ms": 1.0},
                        "int4": {"samples_ms": [2.0], "median_ms": 2.0}},
            "speedup_vs_bf16": .5,
            "storage": {"payload_bytes": n * groups * 64, "scales_bytes": n * groups * 2,
                        "total_bytes": total, "total_compression": 2 * n * k / total},
            "kernel_vs_dequantized_error": {"max_abs": 0.0},
            "dequantized_vs_bf16_baseline_error": {"max_abs": .1},
        })
    native = {
        "schema_version": 1, "environment": dict(ENERGY_GPU),
        "parameters": {"verify_only": False, "seed": config["seed"],
                       "smoke": config["matmul"]["smoke"], "rep_ms": config["matmul"]["rep_ms"]},
        "cases": cases,
    }
    return {
        "schema_version": 1, "status": "complete", "run_fingerprint": fingerprint,
        "config_sha256": canonical_hash(config), "profile": config["profile"],
        "expected_cases": plan, "model_inventory": inventory,
        "benchmark_report": native, "measurements": measurements, "fixture": True,
    }


def window(start=1000, delta=2000, count=None):
    return native_energy._window_metrics(
        native_energy._Sample(0, start), native_energy._Sample(2_000_000_000, start + delta), count,
    )


def measured_case(x, original, selected, repeats, reverse_first):
    pairs, counter = [], 1000
    for repeat in range(repeats):
        order = ["int4", "bf16"] if (repeat + reverse_first) % 2 else ["bf16", "int4"]
        pair = {"order": order}
        for variant in order:
            delta = 4000 if variant == "int4" else 2000
            pair[variant] = window(counter, delta, 100)
            counter += delta + 100
        pairs.append(pair)
    metrics = ("board_joules_per_gemm", "board_watts", "wall_ms_per_gemm")
    summary = {variant: {key: statistics.median(pair[variant][key] for pair in pairs)
                         for key in metrics} for variant in ("bf16", "int4")}
    summary["int4_over_bf16_joules_per_gemm"] = 2.0
    return {
        "m": x.shape[0], "n": original.shape[0], "k": x.shape[1],
        "int4_config": matmul._config_record(selected),
        "gemms_per_graph": {"bf16": 10, "int4": 5}, "pairs": pairs, "median": summary,
    }


def energy_fixture(config, matrix):
    cases = []
    for index, row in enumerate(matrix["expected_cases"]):
        # Shape-only objects avoid allocating full Llama matrices in export fixtures.
        class Shape:
            def __init__(self, shape):
                self.shape = shape
        cases.append(measured_case(Shape((row["m"], row["k"])), Shape((row["n"], row["k"])),
                                   matmul.DEFAULT_CONFIG, config["energy"]["repeats"], index % 2))
    return {
        "schema_version": 1, "status": "complete", "run_fingerprint": matrix["run_fingerprint"],
        "config_sha256": canonical_hash(config), "profile": config["profile"],
        "matrix_report_sha256": canonical_hash(matrix),
        "tuning_report_sha256": canonical_hash(matrix["benchmark_report"]),
        "expected_cases": matrix["expected_cases"], "fixture": True,
        "benchmark_report": {
            "environment": {**ENERGY_GPU, "cuda_uuid_verified": True},
            "parameters": {
                "seed": config["seed"], "smoke": config["matmul"]["smoke"],
                "seconds_per_window": config["energy"]["seconds"], "paired_repeats": config["energy"]["repeats"],
                "weight_source": "synthetic_fp16", "quantizer_implementation": "pytorch_reference",
                "allow_tf32": False, "allow_bf16_reduced_precision_reduction": False,
            },
            "method": {
                "counter": "nvmlDeviceGetTotalEnergyConsumption", "scope": "gross_gpu_board_energy",
                "idle_subtracted": False, "workload": "paired_cuda_graph_matmul_with_preallocated_output",
            },
            "idle_before": window(), "idle_after": window(), "cases": cases,
        },
    }


@contextmanager
def adapter_fixture(config):
    generator_type, randn, prepare = torch.Generator, torch.randn, matmul._prepare_weights
    triton = ModuleType("triton")
    triton.__version__ = "3.4.0"
    kernel = ModuleType("w4a16._triton")

    def launch(x, packed, scales, out, selected):
        out.copy_(matmul_ref(x, Int4Weights(packed, scales, x.shape[1], 128)))
    kernel.launch_matmul = launch

    @contextmanager
    def counter(*args):
        yield 0, lambda: native_energy._Sample(0, 1000)

    def measure(sample, x, weights, original, selected, seconds, repeats, reverse_first):
        return measured_case(x, original, selected, repeats, reverse_first)

    with (
        patch.dict(sys.modules, {"triton": triton, "w4a16._triton": kernel}),
        patch("experiments.energy.a100_environment", return_value=dict(ENERGY_GPU)),
        patch("torch.version.cuda", "12.6"),
        patch("torch.cuda.device", side_effect=lambda device: nullcontext()),
        patch("torch.Generator", side_effect=lambda device: generator_type(device="cpu")),
        patch("torch.randn", side_effect=lambda *a, **k: randn(*a, **dict(k, device="cpu"))),
        patch.object(matmul, "_prepare_weights", side_effect=lambda n, k, device, generator, keep_original:
                     prepare(n, k, torch.device("cpu"), generator, keep_original)) as prepared,
        patch.object(native_energy, "_nvml_counter", side_effect=counter) as nvml,
        patch.object(native_energy, "_idle", side_effect=lambda *a: window()),
        patch.object(native_energy, "_measure_case", side_effect=measure) as measured,
    ):
        yield prepared, nvml, measured


class EnergyReportTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config(ROOT / "configs/smoke.json")
        self.matrix = matrix_fixture(self.config)
        self.report = energy_fixture(self.config, self.matrix)
        self.manifest = {"run_fingerprint": FINGERPRINT, "config_sha256": canonical_hash(self.config)}

    def test_smoke_uses_small_matrix_case_and_full_has_all_15_pairs(self):
        self.assertEqual(validate_matrix_source(self.config, FINGERPRINT, self.matrix, self.matrix["benchmark_report"]),
                         [{"layers": "smoke", "m": 1, "n": 47, "k": 129}])
        config = load_config(ROOT / "configs/full.json")
        matrix = matrix_fixture(config)
        plan = validate_matrix_source(config, FINGERPRINT, matrix, matrix["benchmark_report"])
        self.assertEqual(len(plan), 15)
        rows = _energy_rows(energy_fixture(config, matrix), config, {
            "run_fingerprint": FINGERPRINT, "config_sha256": canonical_hash(config),
        }, matrix)
        self.assertEqual(len(rows), 15)

    def test_energy_is_recomputed_from_raw_counter_windows(self):
        rows = _energy_rows(self.report, self.config, self.manifest, self.matrix)
        self.assertEqual(rows[0]["bf16_board_joules_per_gemm"], .02)
        self.assertEqual(rows[0]["int4_board_joules_per_gemm"], .04)
        self.assertEqual(rows[0]["int4_over_bf16_joules_per_gemm"], 2.0)
        self.assertEqual(rows[0]["scope"], "gross_gpu_board_energy")

    def test_wrong_counter_counts_medians_scope_order_and_gpu_are_rejected(self):
        mutations = (
            lambda r: r["benchmark_report"]["cases"][0]["pairs"][0]["bf16"].update(energy_end_mj=1000),
            lambda r: r["benchmark_report"]["cases"][0]["pairs"][0]["bf16"].update(gemms=101),
            lambda r: r["benchmark_report"]["cases"][0]["median"]["bf16"].update(board_watts=100),
            lambda r: r["benchmark_report"]["method"].update(idle_subtracted=True),
            lambda r: r["benchmark_report"]["cases"][0]["pairs"][0].update(order=["int4", "bf16"]),
            lambda r: r["benchmark_report"]["environment"].update(cuda_uuid="GPU-other"),
            lambda r: r["benchmark_report"]["cases"][0]["int4_config"].update(block_m=16),
        )
        for index, mutate in enumerate(mutations):
            report = copy.deepcopy(self.report)
            mutate(report)
            with self.subTest(index=index), self.assertRaises(ValueError):
                _energy_rows(report, self.config, self.manifest, self.matrix)

    def test_wrong_source_and_incomplete_tuning_are_rejected(self):
        for field in ("status", "config_sha256"):
            matrix = copy.deepcopy(self.matrix)
            matrix[field] = "wrong"
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_matrix_source(self.config, FINGERPRINT, matrix, matrix["benchmark_report"])
        tuning = copy.deepcopy(self.matrix["benchmark_report"])
        tuning["cases"] = []
        with self.assertRaises(ValueError):
            validate_matrix_source(self.config, FINGERPRINT, self.matrix, tuning)

    def test_complete_report_requires_full_coverage(self):
        self.report["benchmark_report"]["cases"] = []
        with self.assertRaises(ValueError):
            _energy_rows(self.report, self.config, self.manifest, self.matrix)
        self.report["status"] = "failed"
        self.report["benchmark_report"]["environment"].pop("cuda_uuid_verified")
        self.assertEqual(_energy_rows(self.report, self.config, self.manifest, self.matrix), [])


class EnergyAdapterTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config(ROOT / "configs/smoke.json")
        self.matrix = matrix_fixture(self.config)
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        atomic_json(self.root / "matrix.json", self.matrix)
        atomic_json(self.root / "tuning.json", self.matrix["benchmark_report"])

    def run_adapter(self):
        return benchmark_energy(
            self.config, run_fingerprint=FINGERPRINT, matrix_report_path=self.root / "matrix.json",
            tuning_path=self.root / "tuning.json", output_path=self.root / "energy.json",
        )

    def test_native_counter_and_measurement_are_reused_without_retuning(self):
        with adapter_fixture(self.config) as (prepared, counter, measure):
            report = self.run_adapter()
        self.assertEqual(report["status"], "complete")
        self.assertEqual(prepared.call_count, 1)
        self.assertEqual(measure.call_count, 1)
        self.assertEqual(counter.call_args.args, (GPU["cuda_uuid"], None))
        self.assertEqual(measure.call_args.args[1].shape, (1, 129))
        self.assertEqual(measure.call_args.args[3].shape, (47, 129))
        self.assertEqual(measure.call_args.kwargs["reverse_first"], 0)
        self.assertEqual(read_json(self.root / "energy.json"), report)
        with adapter_fixture(self.config), self.assertRaises(FileExistsError):
            self.run_adapter()

    def test_cuda_guard_prevents_nvml_access(self):
        with patch("experiments.energy.a100_environment", side_effect=RuntimeError("A100 required")):
            with patch.object(native_energy, "_nvml_counter") as counter, self.assertRaises(RuntimeError):
                self.run_adapter()
        counter.assert_not_called()
        self.assertFalse((self.root / "energy.json").exists())

    def test_gpu_mismatch_stops_before_nvml(self):
        with adapter_fixture(self.config) as (_, counter, _):
            with patch("experiments.energy.a100_environment", return_value={**ENERGY_GPU, "cuda_uuid": "GPU-other"}):
                with self.assertRaisesRegex(ValueError, "runtime differ"):
                    self.run_adapter()
            counter.assert_not_called()

    def test_failed_counter_retains_exportable_diagnostics(self):
        with adapter_fixture(self.config) as (_, counter, _):
            counter.side_effect = RuntimeError("counter unavailable")
            with self.assertRaisesRegex(RuntimeError, "counter unavailable"):
                self.run_adapter()
        report = read_json(self.root / "energy.json")
        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["benchmark_report"]["cases"], [])
        self.assertEqual(_energy_rows(report, self.config, {
            "run_fingerprint": FINGERPRINT, "config_sha256": canonical_hash(self.config),
        }, self.matrix), [])

    def test_invalid_native_measurement_is_retained_as_rejected_case(self):
        with adapter_fixture(self.config) as (_, _, measure):
            original = measure.side_effect
            def corrupt(*args, **kwargs):
                case = original(*args, **kwargs)
                case["pairs"][0]["bf16"]["gemms"] = 101
                return case
            measure.side_effect = corrupt
            with self.assertRaises(ValueError):
                self.run_adapter()
        report = read_json(self.root / "energy.json")
        self.assertEqual(report["status"], "failed")
        self.assertIn("rejected_case", report)
        self.assertEqual(report["benchmark_report"]["cases"], [])


class EnergyWorkflowTests(RunFixture):
    def energy_child(self, command, log):
        stage = command[command.index("--stage") + 1]
        entry = read_json(self.run / "status.json")["stages"][stage]
        attempt = entry["attempts"][-1]
        artifact = self.run / attempt["artifact_dir"]
        artifact.mkdir(parents=True)
        matrix = matrix_fixture(self.config, self.manifest["run_fingerprint"])
        result = {
            "schema_version": 1, **result_identity(self.manifest), "stage": stage,
            "attempt": attempt["number"], "status": "complete", "artifacts": {},
        }
        if stage == "matrices":
            atomic_json(artifact / "matrix.json", matrix)
            atomic_json(artifact / "tuning.json", matrix["benchmark_report"])
            result["artifacts"].update(matrices="matrix.json", tuning="tuning.json")
        else:
            atomic_json(artifact / "energy.json", energy_fixture(self.config, matrix))
            result["artifacts"]["energy"] = "energy.json"
        _save_result(artifact, result)
        log.write_text("fixture energy worker", encoding="utf-8")
        return 0

    def execute_energy(self, resume=False):
        with (
            patch("experiments.workflow.capture_source", return_value=self.source),
            patch("experiments.workflow.capture_environment", return_value=ENVIRONMENT),
            patch("experiments.workflow._run_child", side_effect=self.energy_child) as child,
        ):
            state, code = execute_run(self.run, stages=["energy"], resume=resume)
        return state, code, child

    def test_dependency_resume_csv_plot_and_archive(self):
        state, code, child = self.execute_energy()
        self.assertEqual(code, 0)
        self.assertEqual([call.args[0][call.args[0].index("--stage") + 1] for call in child.call_args_list],
                         ["matrices", "energy"])
        self.assertEqual(state["stages"]["data"]["status"], "pending")
        _, code, child = self.execute_energy(resume=True)
        self.assertEqual(code, 0)
        child.assert_not_called()
        summary = summarize_run(self.run, plots=True)
        self.assertEqual(summary["energy_cases"], 1)
        with (self.run / "summary/energy_windows.csv").open(newline="", encoding="utf-8") as file:
            self.assertEqual(len(list(csv.DictReader(file))), 6)
        from PIL import Image
        with Image.open(self.run / "summary/matrix_energy.png") as image:
            image.verify()
        archive = archive_run(self.run, plots=False)
        with zipfile.ZipFile(archive) as zipped:
            prefix = self.run.name + "/"
            hashes = json.loads(zipped.read(prefix + "archive_manifest.json"))["files"]
            self.assertTrue(any("energy.json" in name for name in hashes))
            for name, digest in hashes.items():
                self.assertEqual(hashlib.sha256(zipped.read(prefix + name)).hexdigest(), digest)

    def test_failed_matrices_block_energy_worker(self):
        def fail(command, log):
            self.energy_child(command, log)
            state = read_json(self.run / "status.json")
            attempt = state["stages"]["matrices"]["attempts"][-1]
            artifact = self.run / attempt["artifact_dir"]
            result = read_json(artifact / "result.json")
            result["status"] = "failed"
            _save_result(artifact, result)
            return 1
        with (
            patch("experiments.workflow.capture_source", return_value=self.source),
            patch("experiments.workflow.capture_environment", return_value=ENVIRONMENT),
            patch("experiments.workflow._run_child", side_effect=fail) as child,
        ):
            state, code = execute_run(self.run, stages=["energy"])
        self.assertEqual(code, 1)
        self.assertEqual(child.call_count, 1)
        self.assertEqual(state["stages"]["energy"]["status"], "failed")
        self.assertEqual(state["stages"]["energy"]["attempts"], [])

    def test_worker_connects_matrix_artifacts_to_adapter(self):
        state, _, _ = self.execute_energy()
        previous = state["stages"]["energy"]["attempts"][-1]
        entry = state["stages"]["energy"]
        entry["attempts"].append({
            "number": 2, "artifact_dir": "artifacts/energy/attempt-0002",
            "log": "logs/energy-0002.log", "status": "running",
        })
        entry["status"] = "running"
        atomic_json(self.run / "status.json", state)
        def adapter(config, *, run_fingerprint, matrix_report_path, tuning_path, output_path):
            matrix = read_json(matrix_report_path)
            self.assertEqual(read_json(tuning_path), matrix["benchmark_report"])
            atomic_json(output_path, energy_fixture(config, matrix))
        with (
            patch("experiments.workflow.capture_source", return_value=self.source),
            patch("experiments.workflow.capture_environment", return_value=ENVIRONMENT),
            patch("experiments.energy.benchmark_energy", side_effect=adapter) as measure,
        ):
            code = run_stage(self.run, "energy", 2, previous=previous["artifact_dir"])
        self.assertEqual(code, 0)
        measure.assert_called_once()
        result = read_json(self.run / "artifacts/energy/attempt-0002/result.json")
        self.assertEqual(result["backend"], "benchmarks.energy_nvml_cuda_graph")


if __name__ == "__main__":
    unittest.main()

