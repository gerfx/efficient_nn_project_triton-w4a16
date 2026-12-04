"""A100 matrix experiments using the existing W4A16 benchmark and tuner."""

from __future__ import annotations

import hashlib
import math
import platform
import re
import statistics
from collections import defaultdict
from datetime import datetime, timezone
from functools import partial
from itertools import groupby
from pathlib import Path

import torch

from benchmarks import matmul as benchmark
from w4a16.reference import Int4Weights, _validate_weights

from .common import atomic_json, canonical_hash, validate_config
from .model import a100_environment, inference_math, inventory_model


def load_matrix_inventory(config: dict, *, local_files_only: bool = False) -> dict:
    """Inspect the pinned model configuration without loading pretrained weights."""
    validate_config(config)
    from transformers import AutoConfig, LlamaForCausalLM

    architecture = AutoConfig.from_pretrained(
        config["model"]["id"], revision=config["model"]["revision"],
        trust_remote_code=False, local_files_only=local_files_only,
    )
    if (
        architecture.model_type != "llama"
        or getattr(architecture, "_commit_hash", None) != config["model"]["revision"]
    ):
        raise ValueError("Model configuration does not match the pinned Llama revision")
    architecture._attn_implementation = config["model"]["attention_backend"]
    with torch.device("meta"):
        model = LlamaForCausalLM(architecture)
    model = model.to(dtype=torch.bfloat16)
    return {
        "model": {
            "id": config["model"]["id"], "revision": config["model"]["revision"],
            "config_sha256": canonical_hash(architecture.to_dict()),
        },
        "inventory": inventory_model(model),
    }


def matrix_plan(config: dict, model_inventory: dict) -> list[dict]:
    validate_config(config)
    if any(model_inventory.get("model", {}).get(key) != config["model"][key] for key in ("id", "revision")):
        raise ValueError("Matrix inventory does not match the configured model revision")
    inventory = model_inventory.get("inventory", {})
    rows = inventory.get("linear_layers")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Matrix inventory must contain all Linear layers")
    groups, names = defaultdict(list), set()
    for row in rows:
        name, n, k = row.get("name"), row.get("n"), row.get("k")
        if (
            not isinstance(name, str) or not name or name in names
            or type(n) is not int or type(k) is not int or n < 1 or k < 1
        ):
            raise ValueError("Invalid or duplicate layer in matrix inventory")
        names.add(name)
        groups[n, k].append(name)
    if (
        inventory.get("linear_count") != len(rows)
        or inventory.get("unique_shape_count") != len(groups) or "lm_head" not in names
    ):
        raise ValueError("Incomplete matrix inventory, including lm_head")
    required = {(n, k) for _, n, k in benchmark.MODEL_SHAPES}
    if not required.issubset(groups):
        raise ValueError(f"Matrix inventory is missing required shapes: {sorted(required - groups.keys())}")
    if config["matmul"]["smoke"]:
        return [{"layers": "smoke", "m": 1, "n": 47, "k": 129}]
    m_values = benchmark.MODEL_M_VALUES
    if not {128, 512, 2048}.issubset(m_values) or len(m_values) != len(set(m_values)):
        raise ValueError("Matrix benchmark must include M=128/512/2048 without duplicates")
    shapes = list(benchmark.MODEL_SHAPES)
    shapes.extend((groups[n, k][0], n, k) for n, k in sorted(groups.keys() - required))
    return [
        {"layers": label, "m": m, "n": n, "k": k}
        for label, n, k in shapes for m in m_values
    ]


def storage_breakdown(weights: Int4Weights) -> dict:
    _validate_weights(weights)
    n, k = weights.packed.shape[0], weights.in_features
    payload, scales = weights.packed.nbytes, weights.scales.nbytes
    minimum_payload = n * ((k + 1) // 2)
    baseline = 2 * n * k
    return {
        "group_size": weights.group_size, "original_k": k,
        "padded_k": weights.packed.shape[1] * 2,
        "payload_dtype": str(weights.packed.dtype), "scale_dtype": str(weights.scales.dtype),
        "payload_bytes": payload, "scales_bytes": scales, "total_bytes": payload + scales,
        "minimum_row_packed_bytes": minimum_payload,
        "group_padding_bytes": payload - minimum_payload,
        "row_tail_padding_nibbles": n * (k % 2),
        "bf16_weight_bytes": baseline,
        "payload_compression": baseline / payload,
        "total_compression": baseline / (payload + scales),
    }


def _error_metrics(actual: torch.Tensor, expected: torch.Tensor) -> dict:
    if actual.ndim != 2 or actual.shape != expected.shape or actual.numel() == 0:
        raise ValueError("Error metrics require nonempty matrices with matching shapes")
    squared_errors, squared_references, maxima = [], [], []
    for begin in range(0, actual.shape[1], benchmark.ROW_CHUNK):
        part = actual[:, begin:begin + benchmark.ROW_CHUNK].float()
        reference = expected[:, begin:begin + benchmark.ROW_CHUNK].float()
        delta = part - reference
        if not torch.isfinite(delta).all().item() or not torch.isfinite(reference).all().item():
            raise ValueError("Matrix errors contain NaN or Inf")
        squared_errors.append(float(delta.double().square().sum().item()))
        squared_references.append(float(reference.double().square().sum().item()))
        maxima.append(float(delta.abs().max().item()))
    squared_error, squared_reference = math.fsum(squared_errors), math.fsum(squared_references)
    return {
        "max_abs": max(maxima), "rmse": math.sqrt(squared_error / actual.numel()),
        "relative_l2": (
            math.sqrt(squared_error / squared_reference) if squared_reference
            else (0.0 if squared_error == 0 else None)
        ),
        "element_count": actual.numel(),
    }


def _validate_native_case(case: dict, expected: dict) -> None:
    if case.get("status") != "ok" or any(case.get(key) != expected[key] for key in ("m", "n", "k")):
        raise ValueError(f"Matrix benchmark failed or returned a different case: {expected}")
    config = case.get("selected_config", {})
    selected = tuple(config.get(key) for key in benchmark.CONFIG_FIELDS)
    if selected not in benchmark.TUNING_CONFIGS:
        raise ValueError("Matrix benchmark selected an unknown launch configuration")
    candidates = case.get("candidates", [])
    if (
        any(candidate.get("status") == "incorrect" for candidate in candidates)
        or not any(candidate.get("status") == "verified" and candidate.get("config") == config for candidate in candidates)
    ):
        raise ValueError("Selected launch configuration has not passed verification")
    for key in ("bf16_timings", "selected_timings"):
        timings = case.get(key, {})
        values = [timings.get(name) for name in ("p20_ms", "median_ms", "p80_ms")]
        if (
            any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0 for value in values)
            or values != sorted(values)
        ):
            raise ValueError("Matrix benchmark did not return valid timed quantiles")
    speedup = case.get("speedup_vs_bf16")
    expected_speedup = case["bf16_timings"]["median_ms"] / case["selected_timings"]["median_ms"]
    if type(speedup) not in (int, float) or not math.isclose(speedup, expected_speedup, rel_tol=1e-12):
        raise ValueError("Matrix benchmark speedup is inconsistent with its latencies")


def _sample_graph_operation(operation, device: torch.device, rep_ms: int) -> dict:
    from triton.testing import do_bench_cudagraph

    with torch.cuda.device(device):
        operation()
        torch.cuda.synchronize(device)
        raw = do_bench_cudagraph(operation, rep=rep_ms, return_mode="all")
    if not isinstance(raw, (list, tuple)) or not raw or any(
        type(value) not in (int, float) or not math.isfinite(value) or value <= 0 for value in raw
    ):
        raise ValueError("Triton must return a nonempty list of positive finite graph samples")
    samples = [float(value) for value in raw]
    return {
        "samples_ms": samples, "median_ms": statistics.median(samples),
        "min_ms": min(samples), "max_ms": max(samples),
        "stdev_ms": statistics.stdev(samples) if len(samples) > 1 else 0.0,
        "sample_semantics": "mean_ms_per_gemm_per_graph_replay",
    }


@torch.inference_mode()
def _selected_measurements(x, weights, original, case: dict, rep_ms: int, index: int) -> dict:
    from w4a16._triton import launch_matmul

    selected = tuple(case["selected_config"][key] for key in benchmark.CONFIG_FIELDS)
    reference = benchmark._reference_output(x, weights)
    out = torch.empty_like(reference)
    operation = partial(launch_matmul, x, weights.packed, weights.scales, out, selected)
    operation()
    benchmark._assert_output(out, reference)
    kernel_error = _error_metrics(out, reference)
    torch.mm(x, original.T, out=out)
    quantization_error = _error_metrics(reference, out)
    del reference
    operations = {"bf16": partial(torch.mm, x, original.T, out=out), "int4": operation}
    order = ("bf16", "int4") if index % 2 == 0 else ("int4", "bf16")
    timings = {name: _sample_graph_operation(operations[name], x.device, rep_ms) for name in order}
    return {
        "m": x.shape[0], "n": weights.packed.shape[0], "k": weights.in_features,
        "selected_config": case["selected_config"], "measurement_order": list(order),
        "timing": "cuda_graph_preallocated_output", "timings": timings,
        "speedup_vs_bf16": timings["bf16"]["median_ms"] / timings["int4"]["median_ms"],
        "kernel_vs_dequantized_error": kernel_error,
        "dequantized_vs_bf16_baseline_error": quantization_error,
        "storage": storage_breakdown(weights),
    }


@torch.inference_mode()
def benchmark_matrices(
    config: dict, *, run_fingerprint: str, output_directory: Path,
    local_files_only: bool = False,
) -> dict:
    validate_config(config)
    if not isinstance(run_fingerprint, str) or not re.fullmatch(r"[0-9a-f]{64}", run_fingerprint):
        raise ValueError("A current run fingerprint is required")
    output_directory = Path(output_directory)
    if output_directory.exists():
        raise FileExistsError(f"Matrix experiment directory already exists: {output_directory}")
    device = torch.device(config["device"])
    environment = a100_environment(device)
    model_inventory = load_matrix_inventory(config, local_files_only=local_files_only)
    plan = matrix_plan(config, model_inventory)
    import triton

    native = {
        "schema_version": benchmark.REPORT_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            **environment, "platform": platform.platform(), "python": platform.python_version(),
            "triton": triton.__version__, "cuda": torch.version.cuda, "driver": benchmark._driver_version(),
        },
        "parameters": {
            "seed": config["seed"], "rep_ms": config["matmul"]["rep_ms"],
            "smoke": config["matmul"]["smoke"], "verify_only": False,
            "weight_source": "synthetic_fp16", "quantizer": "w4a16.quantize_ref",
            "quantizer_implementation": "pytorch_reference",
            "activation_dtype": "torch.bfloat16", "baseline_weight_dtype": "torch.bfloat16",
            "quantizer_input_dtype": "torch.float16", "timing": "cuda_graph",
            "allow_tf32": False, "allow_bf16_reduced_precision_reduction": False,
            "atol": benchmark.ATOL, "rtol": benchmark.RTOL,
            "minimum_improvement": benchmark.MIN_IMPROVEMENT,
            "default_config": benchmark._config_record(benchmark.DEFAULT_CONFIG),
        },
        "cases": [],
    }
    report = {
        "schema_version": 1, "status": "partial", "run_fingerprint": run_fingerprint,
        "config_sha256": canonical_hash(config), "profile": config["profile"],
        "benchmark_sha256": hashlib.sha256(Path(benchmark.__file__).read_bytes()).hexdigest(),
        "model_inventory": model_inventory, "expected_cases": plan,
        "benchmark_report": native, "measurements": [],
    }
    output_directory.mkdir(parents=True, exist_ok=False)
    report_path = output_directory / "matrix_run.json"
    atomic_json(report_path, report)
    try:
        with torch.cuda.device(device), inference_math(), torch.autocast(device_type="cuda", enabled=False):
            generator = torch.Generator(device=device).manual_seed(config["seed"])
            for (n, k), group in groupby(plan, key=lambda row: (row["n"], row["k"])):
                weights, original = benchmark._prepare_weights(n, k, device, generator, keep_original=True)
                for expected in group:
                    x = torch.randn(
                        (expected["m"], k), dtype=torch.bfloat16, device=device, generator=generator,
                    )
                    case = benchmark._benchmark_case(
                        expected["layers"], x, weights, original, config["matmul"]["rep_ms"],
                    )
                    native["cases"].append(case)
                    atomic_json(report_path, report)
                    _validate_native_case(case, expected)
                    if (
                        case.get("bf16_weight_bytes") != original.nbytes
                        or case.get("int4_weight_bytes") != weights.packed.nbytes + weights.scales.nbytes
                    ):
                        raise ValueError("Benchmark storage counts do not match the measured tensors")
                    measured = _selected_measurements(
                        x, weights, original, case, config["matmul"]["rep_ms"],
                        len(report["measurements"]),
                    )
                    report["measurements"].append(measured)
                    del x
                    atomic_json(report_path, report)
                del weights, original
        if len(native["cases"]) != len(plan) or len(report["measurements"]) != len(plan):
            raise ValueError("Matrix experiment did not complete every planned pair")
        atomic_json(output_directory / "matmul.json", native)
        report["status"] = "complete"
    except Exception as error:
        report.update(status="failed", error={"type": type(error).__name__, "message": str(error)})
        atomic_json(report_path, report)
        raise
    atomic_json(report_path, report)
    return report
