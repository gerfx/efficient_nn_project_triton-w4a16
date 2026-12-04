"""Matrix board-energy measurements using the existing NVML benchmark."""

from __future__ import annotations

import hashlib
import platform
import re
from datetime import datetime, timezone
from itertools import groupby
from pathlib import Path

import torch

from benchmarks import energy as benchmark
from benchmarks import matmul
from w4a16._config import load_tuning_report

from .common import atomic_json, canonical_hash, validate_config
from .matrices import _validate_native_case, matrix_plan
from .model import a100_environment, inference_math
from .workflow import read_json


def validate_matrix_source(config: dict, run_fingerprint: str, matrix_report: dict, tuning: dict) -> list[dict]:
    from .summarize import _matrix_rows

    if matrix_report.get("status") != "complete":
        raise ValueError("Energy requires a completed matrix experiment")
    if canonical_hash(tuning) != canonical_hash(matrix_report["benchmark_report"]):
        raise ValueError("Tuning file differs from the verified matrix experiment")
    manifest = {"run_fingerprint": run_fingerprint, "config_sha256": canonical_hash(config)}
    _matrix_rows(matrix_report, config, manifest)
    plan = matrix_plan(config, matrix_report["model_inventory"])
    if plan != matrix_report["expected_cases"]:
        raise ValueError("Energy case coverage differs from the configured matrix plan")
    if len(tuning["cases"]) != len(plan):
        raise ValueError("Matrix tuning case coverage is incomplete")
    for case, expected in zip(tuning["cases"], plan, strict=True):
        _validate_native_case(case, expected)
    return plan


@torch.inference_mode()
def benchmark_energy(
    config: dict, *, run_fingerprint: str, matrix_report_path: Path,
    tuning_path: Path, output_path: Path,
) -> dict:
    validate_config(config)
    if not config["energy"]["enabled"]:
        raise ValueError("Energy is disabled in this protocol")
    if not isinstance(run_fingerprint, str) or not re.fullmatch(r"[0-9a-f]{64}", run_fingerprint):
        raise ValueError("A current run fingerprint is required")
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(f"Energy report already exists: {output_path}")
    environment = a100_environment(config["device"])
    matrix_report, tuning = read_json(matrix_report_path), read_json(tuning_path)
    plan = validate_matrix_source(config, run_fingerprint, matrix_report, tuning)
    import triton

    environment.update(
        triton=triton.__version__, cuda=torch.version.cuda,
        platform=platform.platform(), python=platform.python_version(),
    )
    reference_environment, configs = load_tuning_report(Path(tuning_path))
    for key in ("gpu", "cuda_uuid", "device", "compute_capability", "torch", "triton", "cuda"):
        if not environment.get(key) or reference_environment.get(key) != environment[key]:
            raise ValueError(f"Energy and matrix GPU/runtime differ: {key}")
    if any((row["m"], row["n"], row["k"]) not in configs for row in plan):
        raise ValueError("Energy requires verified configurations for every matrix case")
    native = {
        "schema_version": 1, "environment": environment,
        "parameters": {
            "seed": config["seed"], "smoke": config["matmul"]["smoke"],
            "seconds_per_window": config["energy"]["seconds"],
            "paired_repeats": config["energy"]["repeats"],
            "weight_source": "synthetic_fp16", "quantizer_implementation": "pytorch_reference",
            "allow_tf32": False, "allow_bf16_reduced_precision_reduction": False,
        },
        "method": {
            "counter": "nvmlDeviceGetTotalEnergyConsumption",
            "scope": "gross_gpu_board_energy", "idle_subtracted": False,
            "workload": "paired_cuda_graph_matmul_with_preallocated_output",
            "excluded": "quantization, correctness checks, compilation, capture, calibration and warmup",
            "limitations": "includes idle draw and other board activity; not process, system or full-model energy",
        },
        "cases": [],
    }
    report = {
        "schema_version": 1, "status": "partial", "run_fingerprint": run_fingerprint,
        "config_sha256": canonical_hash(config), "profile": config["profile"],
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark_sha256": hashlib.sha256(Path(benchmark.__file__).read_bytes()).hexdigest(),
        "matrix_report_sha256": canonical_hash(matrix_report),
        "tuning_report_sha256": canonical_hash(tuning),
        "expected_cases": plan, "benchmark_report": native,
    }
    atomic_json(output_path, report)
    try:
        from w4a16._triton import launch_matmul
        from .summarize import _energy_rows

        device = torch.device(config["device"])
        with torch.cuda.device(device), inference_math(), torch.autocast(device_type="cuda", enabled=False):
            with benchmark._nvml_counter(environment["cuda_uuid"], None) as (index, sample):
                environment.update(nvml_index=index, cuda_uuid_verified=True)
                native["idle_before"] = benchmark._idle(sample, config["energy"]["seconds"])
                atomic_json(output_path, report)
                generator = torch.Generator(device=device).manual_seed(config["seed"])
                for (n, k), group in groupby(plan, key=lambda row: (row["n"], row["k"])):
                    weights, original = matmul._prepare_weights(n, k, device, generator, keep_original=True)
                    for expected in group:
                        report["active_case"] = expected
                        atomic_json(output_path, report)
                        x = torch.randn((expected["m"], k), dtype=torch.bfloat16, device=device, generator=generator)
                        selected = configs[(expected["m"], n, k)]
                        out = x.new_empty((expected["m"], n))
                        launch_matmul(x, weights.packed, weights.scales, out, selected)
                        matmul._assert_output(out, matmul._reference_output(x, weights))
                        del out
                        case = benchmark._measure_case(
                            sample, x, weights, original, selected,
                            config["energy"]["seconds"], config["energy"]["repeats"],
                            reverse_first=len(native["cases"]) % 2,
                        )
                        native["cases"].append({"layers": expected["layers"], **case})
                        del x
                        report.pop("active_case", None)
                        try:
                            _energy_rows(report, config, {
                                "run_fingerprint": run_fingerprint, "config_sha256": canonical_hash(config),
                            }, matrix_report)
                        except (ValueError, KeyError, TypeError):
                            report["rejected_case"] = native["cases"].pop()
                            raise
                        atomic_json(output_path, report)
                    del weights, original
                native["idle_after"] = benchmark._idle(sample, config["energy"]["seconds"])
        report["status"] = "complete"
        _energy_rows(report, config, {
            "run_fingerprint": run_fingerprint, "config_sha256": canonical_hash(config),
        }, matrix_report)
    except Exception as error:
        report.update(status="failed", error={"type": type(error).__name__, "message": str(error)})
        atomic_json(output_path, report)
        raise
    atomic_json(output_path, report)
    return report

