"""Dependency and device checks before allocating pretrained model weights."""

from __future__ import annotations

import importlib
import importlib.metadata
import platform
import sys
from pathlib import Path

from .common import capture_environment, validate_config

ROOT = Path(__file__).resolve().parents[1]
MODULES = {
    "torch": "torch", "triton": "triton", "transformers": "transformers",
    "datasets": "datasets", "accelerate": "accelerate", "safetensors": "safetensors",
    "numpy": "numpy", "huggingface_hub": "huggingface_hub", "tokenizers": "tokenizers",
    "matplotlib": "matplotlib",
}


def check_environment(config: dict, *, stages: list[str], gpu: bool, plots: bool = True) -> dict:
    validate_config(config)
    stages = list(stages)
    allowed = {"data", "matrices", *config["variants"], *(["energy"] if config["energy"]["enabled"] else [])}
    if not stages or len(stages) != len(set(stages)) or any(stage not in allowed for stage in stages):
        raise ValueError("Select unique configured stages")
    if "energy" in stages and "matrices" not in stages:
        stages.insert(0, "matrices")
    if any(stage in stages for stage in ("bf16", "int4")) and "data" not in stages:
        stages.insert(0, "data")
    gpu = gpu or any(stage != "data" for stage in stages)
    required = {"torch", "numpy"}
    if set(stages) & {"data", "bf16", "int4", "matrices"}:
        required |= {"transformers", "huggingface_hub", "safetensors", "tokenizers"}
    if set(stages) & {"data", "bf16", "int4"}:
        required.add("datasets")
    if set(stages) & {"bf16", "int4"}:
        required.add("accelerate")
    if gpu:
        required.add("triton")
    if plots:
        required.add("matplotlib")
    expected = {}
    for line in (ROOT / "requirements-experiments.txt").read_text(encoding="utf-8").splitlines():
        if "==" in line:
            name, version = line.strip().split("==")
            expected[name] = version
    if gpu:
        expected.update(torch="2.8.0", triton="3.4.0")
    checks = []

    def record(name, function):
        try:
            detail = function()
            checks.append({"name": name, "status": "passed", "detail": detail})
            return detail
        except Exception as error:
            checks.append({"name": name, "status": "failed", "error": {
                "type": type(error).__name__, "message": str(error),
            }})
            return None

    def version(name):
        actual = importlib.metadata.version(name)
        if name in expected and actual.split("+")[0] != expected[name]:
            raise RuntimeError(f"{name}=={expected[name]} is required; found {actual}")
        return actual

    for name in sorted(required):
        record(f"version:{name}", lambda name=name: version(name))
        record(f"import:{name}", lambda name=name: getattr(importlib.import_module(MODULES[name]), "__version__", "imported"))

    def source():
        from .common import capture_source
        captured = capture_source(ROOT)
        return {"commit": captured["commit"], "source_sha256": captured["source_sha256"]}

    record("source", source)
    gpu_info = None
    if gpu:
        def runtime():
            if sys.version_info[:2] != (3, 12) or platform.system() != "Linux":
                raise RuntimeError("The fixed A100 runtime requires Linux and Python 3.12")
            from .model import a100_environment
            environment = a100_environment(config["device"])
            if environment["cuda_build"] != "12.6":
                raise RuntimeError("The fixed A100 runtime requires Torch built for CUDA 12.6")
            if not environment["cuda_uuid"]:
                raise RuntimeError("CUDA GPU UUID is required to match the measurement board")
            return environment
        gpu_info = record("a100_runtime", runtime)
        if gpu_info is not None:
            def kernels():
                from w4a16.quantize import quantize
                from w4a16._triton import launch_matmul
                from llama_int4_reference.int4_llama import quantize_llama
                return [function.__module__ + "." + function.__name__ for function in (quantize, launch_matmul, quantize_llama)]
            record("native_backend_imports", kernels)
            if "energy" in stages:
                def counter():
                    from benchmarks.energy import _nvml_counter
                    with _nvml_counter(gpu_info["cuda_uuid"], None) as (index, sample):
                        value = sample()
                        if value.energy_mj < 0:
                            raise RuntimeError("NVML returned a negative cumulative energy counter")
                        return {"nvml_index": index, "cuda_uuid": gpu_info["cuda_uuid"], "counter_available": True}
                record("nvml_counter", counter)
    return {
        "schema_version": 1, "status": "failed" if any(row["status"] == "failed" for row in checks) else "passed",
        "profile": config["profile"], "stages": stages, "gpu_requested": gpu, "checks": checks,
        "gpu": gpu_info, "environment": capture_environment(),
        "scope": "imports, pinned versions, source identity and optional A100/NVML access; no model or kernel execution",
    }
