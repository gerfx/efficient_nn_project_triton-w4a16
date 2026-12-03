import argparse
import json
import platform
import subprocess
from collections.abc import Callable
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import torch

from w4a16 import Int4Weights, dequantize_ref, quantize_ref
from w4a16._config import CONFIG_FIELDS, DEFAULT_CONFIG, REPORT_VERSION, TUNING_CONFIGS
from w4a16.reference import GROUP_SIZE


MODEL_SHAPES = (
    ("q_proj/o_proj", 2048, 2048),
    ("k_proj/v_proj", 512, 2048),
    ("gate_proj/up_proj", 8192, 2048),
    ("down_proj", 2048, 8192),
    ("lm_head", 128256, 2048),
)
MODEL_M_VALUES = (128, 512, 2048)
ROW_CHUNK = 1024
ATOL = 0.01
RTOL = 0.01
MIN_IMPROVEMENT = 0.05


def _prepare_weights(n, k, device, generator, keep_original):
    groups = (k + GROUP_SIZE - 1) // GROUP_SIZE
    packed = torch.empty((n, groups * GROUP_SIZE // 2), dtype=torch.int8, device=device)
    scales = torch.empty((n, groups), dtype=torch.float16, device=device)
    original = torch.empty((n, k), dtype=torch.bfloat16, device=device) if keep_original else None

    for start in range(0, n, ROW_CHUNK):
        stop = min(start + ROW_CHUNK, n)
        rows = torch.randn((stop - start, k), dtype=torch.float16, device=device, generator=generator)
        rows_int4 = quantize_ref(rows, group_size=GROUP_SIZE)
        packed[start:stop].copy_(rows_int4.packed)
        scales[start:stop].copy_(rows_int4.scales)
        if original is not None:
            original[start:stop].copy_(rows)

    return Int4Weights(packed, scales, k, GROUP_SIZE), original


def _reference_output(x, weights):
    n = weights.packed.shape[0]
    output = x.new_empty((x.shape[0], n))
    for start in range(0, n, ROW_CHUNK):
        stop = min(start + ROW_CHUNK, n)
        rows = Int4Weights(
            weights.packed[start:stop], weights.scales[start:stop], weights.in_features, weights.group_size
        )
        restored = dequantize_ref(rows).to(torch.bfloat16)
        torch.mm(x, restored.T, out=output[:, start:stop])
    return output


def _assert_output(actual, expected):
    for start in range(0, expected.shape[1], ROW_CHUNK):
        stop = min(start + ROW_CHUNK, expected.shape[1])
        try:
            torch.testing.assert_close(actual[:, start:stop], expected[:, start:stop], atol=ATOL, rtol=RTOL)
        except AssertionError as error:
            raise AssertionError(f"Output columns {start} through {stop - 1}: {error}") from error


def _config_record(config):
    return dict(zip(CONFIG_FIELDS, config, strict=True))


def _timings(operation: Callable, rep_ms: int) -> dict[str, float]:
    from triton.testing import do_bench_cudagraph

    operation()
    torch.cuda.synchronize()
    p20, median, p80 = do_bench_cudagraph(operation, rep=rep_ms, quantiles=(0.2, 0.5, 0.8))
    return {"p20_ms": p20, "median_ms": median, "p80_ms": p80}


def _benchmark_case(layer_names, x, weights, original, rep_ms):
    from triton import OutOfResources

    from w4a16._triton import launch_matmul

    m, k = x.shape
    n = weights.packed.shape[0]
    expected = _reference_output(x, weights)
    out = torch.empty_like(expected)
    candidates = []
    runnable = []
    for config in TUNING_CONFIGS:
        candidate = {"config": _config_record(config), "status": "verified"}
        candidates.append(candidate)
        operation = partial(launch_matmul, x, weights.packed, weights.scales, out, config)
        try:
            out.fill_(float("nan"))
            operation()
            _assert_output(out, expected)
        except OutOfResources as error:
            candidate.update(status="unsupported", error=str(error))
        except AssertionError as error:
            candidate.update(status="incorrect", error=str(error))
        else:
            runnable.append((candidate, operation))
    del expected

    default_config = _config_record(DEFAULT_CONFIG)
    default = next((entry for entry in runnable if entry[0]["config"] == default_config), None)
    failed = default is None or any(candidate["status"] == "incorrect" for candidate in candidates)
    result = {
        "layers": layer_names,
        "m": m,
        "n": n,
        "k": k,
        "matmul_flops": 2 * m * n * k,
        "bf16_weight_bytes": 2 * n * k,
        "int4_weight_bytes": weights.packed.nbytes + weights.scales.nbytes,
        "status": "failed" if failed else "ok",
        "candidates": candidates,
    }
    if original is None or default is None:
        return result

    baseline = _timings(partial(torch.mm, x, original.T, out=out), rep_ms)
    for candidate, operation in runnable:
        candidate["timings"] = _timings(operation, rep_ms)

    default_candidate, default_operation = default
    best_candidate, best_operation = min(runnable, key=lambda entry: entry[0]["timings"]["median_ms"])
    selected = default_candidate
    if best_candidate is not default_candidate:
        # Reverse the relative order on remeasurement to reduce order effects.
        best_candidate["confirmation"] = _timings(best_operation, rep_ms)
        default_candidate["confirmation"] = _timings(default_operation, rep_ms)
        if all(
            best_candidate[round_name]["median_ms"]
            <= default_candidate[round_name]["median_ms"] * (1 - MIN_IMPROVEMENT)
            for round_name in ("timings", "confirmation")
        ):
            selected = best_candidate

    selected_timings = selected.get("confirmation", selected["timings"])
    result.update(
        bf16_timings=baseline,
        selected_config=selected["config"],
        selected_timings=selected_timings,
        speedup_vs_bf16=baseline["median_ms"] / selected_timings["median_ms"],
    )
    return result


def _driver_version():
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return next(iter(result.stdout.splitlines()), None)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/matmul.json"))
    parser.add_argument("--device", default="cuda:0", help="PyTorch CUDA device, e.g. cuda:1")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rep-ms", type=int, default=20, help="Target repetition time per CUDA graph")
    parser.add_argument("--smoke", action="store_true", help="Run only the short M=1, N=47, K=129 case")
    parser.add_argument("--verify-only", action="store_true", help="Check candidates without timing them")
    args = parser.parse_args()
    if args.rep_ms <= 0:
        parser.error("--rep-ms must be positive")
    try:
        device = torch.device(args.device)
    except RuntimeError as error:
        parser.error(str(error))
    if device.type != "cuda" or torch.version.cuda is None or not torch.cuda.is_available():
        parser.error("An NVIDIA CUDA device is required")
    if device.index is not None and device.index >= torch.cuda.device_count():
        parser.error(f"CUDA device {device} does not exist")

    import triton

    shapes = (("smoke", 47, 129),) if args.smoke else MODEL_SHAPES
    m_values = (1,) if args.smoke else MODEL_M_VALUES
    with torch.cuda.device(device), torch.inference_mode():
        gpu = torch.cuda.get_device_properties(device)
        if gpu.major < 8 or not torch.cuda.is_bf16_supported():
            parser.error("An NVIDIA Ampere or newer GPU with BF16 support is required")

        generator = torch.Generator(device=device).manual_seed(args.seed)
        report = {
            "schema_version": REPORT_VERSION,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "environment": {
                "platform": platform.platform(),
                "python": platform.python_version(),
                "torch": torch.__version__,
                "triton": triton.__version__,
                "cuda": torch.version.cuda,
                "driver": _driver_version(),
                "gpu": gpu.name,
                "device": str(device),
                "compute_capability": [gpu.major, gpu.minor],
                "total_memory_bytes": gpu.total_memory,
            },
            "parameters": {
                "seed": args.seed,
                "rep_ms": args.rep_ms,
                "smoke": args.smoke,
                "verify_only": args.verify_only,
                "weight_source": "synthetic_fp16",
                "timing": "cuda_graph",
                "allow_bf16_reduced_precision_reduction": False,
                "atol": ATOL,
                "rtol": RTOL,
                "minimum_improvement": MIN_IMPROVEMENT,
                "default_config": _config_record(DEFAULT_CONFIG),
            },
            "cases": [],
        }
        backend = torch.backends.cuda.matmul
        previous_setting = backend.allow_bf16_reduced_precision_reduction
        backend.allow_bf16_reduced_precision_reduction = False
        try:
            for layer_names, n, k in shapes:
                weights, original = _prepare_weights(n, k, device, generator, not args.verify_only)
                for m in m_values:
                    print(f"{layer_names}: M={m}, N={n}, K={k}", flush=True)
                    x = torch.randn((m, k), dtype=torch.bfloat16, device=device, generator=generator)
                    report["cases"].append(_benchmark_case(layer_names, x, weights, original, args.rep_ms))
                del weights, original
        finally:
            backend.allow_bf16_reduced_precision_reduction = previous_setting

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Results written to {args.output}")
    return int(any(case["status"] == "failed" for case in report["cases"]))


if __name__ == "__main__":
    raise SystemExit(main())
