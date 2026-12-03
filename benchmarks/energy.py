"""Compare gross GPU board energy for BF16 and INT4 matmul on NVIDIA CUDA."""

import argparse
import ctypes as ct
import json
import math
import platform
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from statistics import median
from uuid import UUID

import torch

from benchmarks.matmul import MODEL_M_VALUES, MODEL_SHAPES, _config_record, _driver_version, _prepare_weights, _timings
from w4a16._config import DEFAULT_CONFIG, load_tuning_report


@dataclass(frozen=True)
class _Sample:
    time_ns: int
    energy_mj: int


def _gpu_uuid(value) -> str | None:
    if value is None:
        return None
    try:
        if isinstance(value, bytes) and len(value) == 16:
            return f"GPU-{UUID(bytes=value)}"
        return f"GPU-{UUID(str(value).removeprefix('GPU-'))}"
    except ValueError:
        return None


@contextmanager
def _nvml_counter(
    cuda_uuid: str | None, requested_index: int | None
) -> Iterator[tuple[int, Callable[[], _Sample]]]:
    library = ct.CDLL("libnvidia-ml.so.1")
    error_string = library.nvmlErrorString
    error_string.argtypes = [ct.c_int]
    error_string.restype = ct.c_char_p

    def bind(name, *argtypes):
        function = getattr(library, name)
        function.argtypes = argtypes
        function.restype = ct.c_int

        def checked(*args):
            status = function(*args)
            if status != 0:
                detail = error_string(status).decode(errors="replace")
                raise RuntimeError(f"{name} failed ({status}): {detail}")

        return checked

    initialize = bind("nvmlInit_v2")
    shutdown = bind("nvmlShutdown")
    handle = ct.c_void_p()
    initialize()
    try:
        if requested_index is not None:
            by_index = bind("nvmlDeviceGetHandleByIndex_v2", ct.c_uint, ct.POINTER(ct.c_void_p))
            by_index(requested_index, ct.byref(handle))
        elif cuda_uuid is not None:
            by_uuid = bind("nvmlDeviceGetHandleByUUID", ct.c_char_p, ct.POINTER(ct.c_void_p))
            by_uuid(cuda_uuid.encode(), ct.byref(handle))
        else:
            raise RuntimeError("CUDA device UUID unavailable. Use --nvml-index for the matching board.")

        uuid_buffer = ct.create_string_buffer(96)
        get_uuid = bind("nvmlDeviceGetUUID", ct.c_void_p, ct.POINTER(ct.c_char), ct.c_uint)
        get_uuid(handle, uuid_buffer, len(uuid_buffer))
        nvml_uuid = uuid_buffer.value.decode()
        if cuda_uuid is not None and cuda_uuid.lower() != nvml_uuid.lower():
            raise RuntimeError(f"NVML board {nvml_uuid} does not match CUDA device {cuda_uuid}")
        index = ct.c_uint()
        get_index = bind("nvmlDeviceGetIndex", ct.c_void_p, ct.POINTER(ct.c_uint))
        get_index(handle, ct.byref(index))
        get_energy = bind("nvmlDeviceGetTotalEnergyConsumption", ct.c_void_p, ct.POINTER(ct.c_ulonglong))

        def sample() -> _Sample:
            counter = ct.c_ulonglong()
            started = time.perf_counter_ns()
            get_energy(handle, ct.byref(counter))
            finished = time.perf_counter_ns()
            return _Sample((started + finished) // 2, counter.value)

        yield index.value, sample
    finally:
        shutdown()


@dataclass(frozen=True)
class _GraphWork:
    graph: torch.cuda.CUDAGraph
    operations_per_replay: int
    replays_per_batch: int

    def run_for(self, seconds: float) -> int:
        stream = torch.cuda.current_stream()
        deadline = time.perf_counter() + seconds
        replays = 0
        while replays == 0 or time.perf_counter() < deadline:
            for _ in range(self.replays_per_batch):
                self.graph.replay()
            stream.synchronize()
            replays += self.replays_per_batch
        return replays * self.operations_per_replay


def _capture(operation: Callable) -> _GraphWork:
    median_ms = _timings(operation, rep_ms=3)["median_ms"]
    if median_ms <= 0:
        raise RuntimeError("CUDA Graph calibration returned a nonpositive latency")
    operations = max(1, min(256, round(4 / median_ms)))
    replays = max(1, min(8, round(20 / (operations * median_ms))))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(operations):
            operation()
    graph.replay()
    torch.cuda.synchronize()
    return _GraphWork(graph, operations, replays)


def _window_metrics(start: _Sample, end: _Sample, count: int | None = None) -> dict:
    seconds = (end.time_ns - start.time_ns) / 1e9
    joules = (end.energy_mj - start.energy_mj) / 1000
    if seconds <= 0 or joules <= 0:
        raise RuntimeError("NVML energy counter did not advance. Try a longer window or check the GPU.")
    result = {
        "energy_start_mj": start.energy_mj,
        "energy_end_mj": end.energy_mj,
        "elapsed_seconds": seconds,
        "board_joules": joules,
        "board_watts": joules / seconds,
    }
    if count is not None:
        result.update(gemms=count, board_joules_per_gemm=joules / count, wall_ms_per_gemm=seconds * 1000 / count)
    return result


def _idle(sample, seconds):
    torch.cuda.synchronize()
    time.sleep(0.3)
    start = sample()
    time.sleep(seconds)
    return _window_metrics(start, sample())


def _measure_case(sample, x, weights, original, config, seconds, repeats, reverse_first):
    from w4a16._triton import launch_matmul

    m, k = x.shape
    n = original.shape[0]
    out = x.new_empty((m, n))
    work = {
        "bf16": _capture(partial(torch.mm, x, original.T, out=out)),
        "int4": _capture(partial(launch_matmul, x, weights.packed, weights.scales, out, config)),
    }
    pairs = []
    for repeat in range(repeats):
        order = ("int4", "bf16") if (repeat + reverse_first) % 2 else ("bf16", "int4")
        pair = {"order": order}
        for name in order:
            work[name].run_for(0.1)
            start = sample()
            count = work[name].run_for(seconds)
            pair[name] = _window_metrics(start, sample(), count)
        pairs.append(pair)

    metrics = ("board_joules_per_gemm", "board_watts", "wall_ms_per_gemm")
    summary = {
        name: {key: median(pair[name][key] for pair in pairs) for key in metrics}
        for name in work
    }
    summary["int4_over_bf16_joules_per_gemm"] = median(
        pair["int4"]["board_joules_per_gemm"] / pair["bf16"]["board_joules_per_gemm"]
        for pair in pairs
    )
    return {
        "m": m,
        "n": n,
        "k": k,
        "int4_config": _config_record(config),
        "gemms_per_graph": {name: job.operations_per_replay for name, job in work.items()},
        "pairs": pairs,
        "median": summary,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tuning-file", type=Path, help="Use verified INT4 configurations from a matmul report")
    parser.add_argument("--output", type=Path, default=Path("results/energy.json"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--nvml-index", type=int, help="Explicit NVML board index if CUDA UUID is unavailable")
    parser.add_argument("--seconds", type=float, default=2.0, help="Target duration per measured window")
    parser.add_argument("--repeats", type=int, default=3, help="Number of paired measurement windows per shape")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--smoke", action="store_true", help="Run only the first model shape at M=128")
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or args.seconds <= 0 or args.repeats <= 0:
        parser.error("--seconds and --repeats must be positive")
    if args.nvml_index is not None and args.nvml_index < 0:
        parser.error("--nvml-index must be nonnegative")
    try:
        device = torch.device(args.device)
    except RuntimeError as error:
        parser.error(str(error))
    if device.type != "cuda" or torch.version.cuda is None or not torch.cuda.is_available():
        parser.error("An NVIDIA CUDA device is required")
    if device.index is not None and device.index >= torch.cuda.device_count():
        parser.error(f"CUDA device {device} does not exist")

    import triton

    shapes = MODEL_SHAPES[:1] if args.smoke else MODEL_SHAPES
    m_values = MODEL_M_VALUES[:1] if args.smoke else MODEL_M_VALUES
    with torch.cuda.device(device), torch.inference_mode():
        gpu = torch.cuda.get_device_properties(device)
        if gpu.major < 8 or not torch.cuda.is_bf16_supported():
            parser.error("An NVIDIA Ampere or newer GPU with BF16 support is required")
        environment = {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "triton": triton.__version__,
            "cuda": torch.version.cuda,
            "driver": _driver_version(),
            "gpu": gpu.name,
            "compute_capability": [gpu.major, gpu.minor],
            "total_memory_bytes": gpu.total_memory,
            "device": f"cuda:{torch.cuda.current_device()}",
        }
        keys = ("gpu", "compute_capability", "torch", "triton", "cuda")
        if args.tuning_file:
            reference_environment, configs = load_tuning_report(args.tuning_file)
            if any(reference_environment.get(key) != environment[key] for key in keys):
                parser.error("Tuning report GPU and software versions do not match the current runtime")
            missing = [(m, n, k) for _, n, k in shapes for m in m_values if (m, n, k) not in configs]
            if missing:
                parser.error(f"Tuning report does not include verified configurations for {missing}")
        else:
            configs = {}

        report = {
            "schema_version": 1,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "environment": environment,
            "parameters": {
                "tuning_file": str(args.tuning_file) if args.tuning_file else None,
                "seconds_per_window": args.seconds,
                "paired_repeats": args.repeats,
                "seed": args.seed,
                "smoke": args.smoke,
                "weight_source": "synthetic_fp16",
                "allow_bf16_reduced_precision_reduction": False,
            },
            "method": {
                "counter": "nvmlDeviceGetTotalEnergyConsumption",
                "scope": "gross energy of the NVML board, including its idle draw and other activity",
                "idle_subtracted": False,
                "window": "wall time between cumulative mJ readings, with synchronized CUDA graph replays",
                "workload": "matching matrix shapes, shared BF16 input and preallocated BF16 output",
                "excluded": "compilation, quantization, CUDA graph capture, calibration and per-window warmup",
                "limitations": "shared board activity affects readings; GPU telemetry is not process or system energy",
            },
            "cases": [],
        }
        backend = torch.backends.cuda.matmul
        previous_setting = backend.allow_bf16_reduced_precision_reduction
        backend.allow_bf16_reduced_precision_reduction = False
        try:
            cuda_uuid = _gpu_uuid(getattr(gpu, "uuid", None))
            with _nvml_counter(cuda_uuid, args.nvml_index) as (nvml_index, sample):
                environment.update(nvml_index=nvml_index, cuda_uuid_verified=cuda_uuid is not None)
                report["idle_before"] = _idle(sample, args.seconds)
                generator = torch.Generator(device=device).manual_seed(args.seed)
                for layer_names, n, k in shapes:
                    weights, original = _prepare_weights(n, k, device, generator, keep_original=True)
                    for m in m_values:
                        print(f"{layer_names}: M={m}, N={n}, K={k}", flush=True)
                        x = torch.randn((m, k), dtype=torch.bfloat16, device=device, generator=generator)
                        config = configs.get((m, n, k), DEFAULT_CONFIG)
                        case = _measure_case(
                            sample, x, weights, original, config, args.seconds, args.repeats,
                            reverse_first=len(report["cases"]) % 2,
                        )
                        report["cases"].append({"layers": layer_names, **case})
                    del weights, original
                report["idle_after"] = _idle(sample, args.seconds)
        except (OSError, AttributeError) as error:
            parser.error(f"NVML or CUDA support unavailable: {error}")
        finally:
            backend.allow_bf16_reduced_precision_reduction = previous_setting

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Results written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
