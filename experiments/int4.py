"""Acceptance checks and experiment adapter for the native Llama INT4 backend."""

from __future__ import annotations

import torch
from torch import nn

from .common import atomic_json
from .model import _same_storage, _storage_key, _validate_model, a100_environment, inference_math, inventory_model, model_storage
from w4a16 import Int4Weights, matmul, matmul_ref, quantize_ref
from w4a16.reference import GROUP_SIZE, _validate_weights


def _integration():
    from llama_int4_reference.int4_llama import QuantizedLinear, quantize_llama
    return QuantizedLinear, quantize_llama


def _kernel_inputs(device: torch.device, seed: int):
    generator = torch.Generator(device=device).manual_seed(seed)
    yield "zeros", torch.zeros((3, 129), dtype=torch.float16, device=device)
    rounding = torch.zeros((1, 128), dtype=torch.float16, device=device)
    rounding[0, :10] = torch.tensor(
        [-7, -3.5, -2.5, -1.5, -.5, .5, 1.5, 2.5, 3.5, 7],
        dtype=torch.float16, device=device,
    )
    yield "ties_to_even", rounding
    yield "small_values", torch.full((2, 129), 2**-24, dtype=torch.float16, device=device)
    for n, k in ((7, 127), (5, 129), (3, 256)):
        yield f"random_{n}x{k}", torch.randn(
            (n, k), dtype=torch.float16, device=device, generator=generator,
        )


@torch.inference_mode()
def check_backend(config: dict, *, run_fingerprint: str, output_path) -> dict:
    """Check actual CUDA kernels before loading pretrained model weights."""
    environment = a100_environment(config["device"])
    from w4a16.quantize import quantize
    from benchmarks.matmul import ATOL, RTOL

    report = {
        "schema_version": 1, "status": "partial", "run_fingerprint": run_fingerprint,
        "environment": environment, "seed": config["seed"],
        "quantizer": "w4a16.quantize.quantize", "matmul": "w4a16.matmul",
        "packed_equality": "bitwise", "scales_equality": "bitwise",
        "matmul_atol": ATOL, "matmul_rtol": RTOL, "cases": [],
    }
    atomic_json(output_path, report)
    try:
        device = torch.device(config["device"])
        generator = torch.Generator(device=device).manual_seed(config["seed"] + 1)
        with torch.cuda.device(device), inference_math(), torch.autocast(device_type="cuda", enabled=False):
            for name, source in _kernel_inputs(device, config["seed"]):
                row = {"name": name, "shape": list(source.shape), "status": "partial", "matmuls": []}
                report["cases"].append(row)
                atomic_json(output_path, report)
                actual, expected = quantize(source), quantize_ref(source)
                _validate_weights(actual)
                if actual.group_size != GROUP_SIZE or actual.in_features != source.shape[1]:
                    raise ValueError("Quantizer returned an incompatible format")
                if not torch.equal(actual.packed, expected.packed) or not torch.equal(actual.scales, expected.scales):
                    raise ValueError(f"Triton quantization differs from the reference: {name}")
                row.update(packed_equal=True, scales_equal=True)
                for m in (1, 17):
                    x = torch.randn((m, source.shape[1]), device=device, dtype=torch.bfloat16, generator=generator)
                    y, reference = matmul(x, actual), matmul_ref(x, expected)
                    if y.dtype != torch.bfloat16 or y.device != device or y.shape != reference.shape:
                        raise ValueError("Triton matmul returned an incompatible output")
                    torch.testing.assert_close(y, reference, atol=ATOL, rtol=RTOL)
                    row["matmuls"].append({
                        "m": m, "max_abs": (y.float() - reference.float()).abs().max().item(),
                        "status": "passed",
                    })
                row["status"] = "passed"
                atomic_json(output_path, report)
        report["status"] = "complete"
    except Exception as error:
        report.update(status="failed", error={"type": type(error).__name__, "message": str(error)})
        atomic_json(output_path, report)
        raise
    atomic_json(output_path, report)
    return report


def _expected_names(model) -> set[str]:
    names = {"lm_head"}
    for index in range(len(model.model.layers)):
        for group, projections in (
            ("self_attn", ("q_proj", "k_proj", "v_proj", "o_proj")),
            ("mlp", ("gate_proj", "up_proj", "down_proj")),
        ):
            names.update(f"model.layers.{index}.{group}.{name}" for name in projections)
    return names


def audit_model(model, before: dict, embedding_key: tuple) -> list[dict]:
    """Reject missing layers, reference backends and retained dense projections."""
    QuantizedLinear, _ = _integration()
    expected = {row["name"]: row for row in before["linear_layers"]}
    converted = {name: layer for name, layer in model.named_modules() if isinstance(layer, QuantizedLinear)}
    if set(converted) != set(expected) or any(isinstance(layer, nn.Linear) for layer in model.modules()):
        raise ValueError("INT4 conversion must cover every Linear, including lm_head")
    embedding = model.get_input_embeddings().weight
    if embedding.dtype != torch.bfloat16 or _storage_key(embedding) != embedding_key:
        raise ValueError("Conversion must preserve the original BF16 embedding")
    rows = []
    for name, layer in converted.items():
        original = expected[name]
        if layer.backend != "triton" or layer.group_size != GROUP_SIZE:
            raise ValueError(f"Native Triton groupwise backend is required: {name}")
        if (layer.out_features, layer.in_features) != (original["n"], original["k"]):
            raise ValueError(f"Converted layer shape changed: {name}")
        weights = Int4Weights(layer.packed_weight, layer.scales, layer.in_features, layer.group_size)
        _validate_weights(weights)
        buffers = dict(layer.named_buffers())
        expected_buffers = {"packed_weight", "scales"} | ({"bias"} if original["bias"] else set())
        if set(buffers) != expected_buffers or list(layer.parameters()) or hasattr(layer, "weight"):
            raise ValueError(f"Converted layer retains unexpected tensors: {name}")
        if layer.packed_weight.device != embedding.device or not all(t.is_contiguous() for t in buffers.values()):
            raise ValueError(f"Converted buffers have an invalid device or layout: {name}")
        if not (torch.isfinite(layer.scales).all() & (layer.scales > 0).all()).item():
            raise ValueError(f"Invalid quantization scales: {name}")
        if _same_storage(layer.packed_weight, embedding) or _same_storage(layer.scales, embedding):
            raise ValueError(f"INT4 buffers must be separate from the embedding: {name}")
        if original["bias"] and (layer.bias.dtype != torch.bfloat16 or layer.bias.shape != (original["n"],)):
            raise ValueError(f"Converted bias does not match the BF16 layer: {name}")
        rows.append({
            "name": name, "n": layer.out_features, "k": layer.in_features,
            "backend": layer.backend, "group_size": layer.group_size,
            "packed_dtype": str(layer.packed_weight.dtype), "scales_dtype": str(layer.scales.dtype),
            "packed_shape": list(layer.packed_weight.shape), "scales_shape": list(layer.scales.shape),
            "payload_bytes": layer.packed_weight.nbytes, "scales_bytes": layer.scales.nbytes,
        })
    if any(t.dtype != torch.bfloat16 for t in model.parameters()):
        raise ValueError("Unquantized parameters must remain BF16")
    return rows


@torch.no_grad()
def convert_model(model, config: dict) -> dict:
    """Convert the loaded BF16 baseline in-place using the participant integration."""
    device = torch.device(config["device"])
    _validate_model(model, device, config["model"]["attention_backend"], dense_bf16=True)
    before = inventory_model(model)
    if {row["name"] for row in before["linear_layers"]} != _expected_names(model):
        raise ValueError("Model Linear inventory differs from the supported Llama integration")
    before_storage = model_storage(model)["unique_storage_bytes"]
    embedding_key = _storage_key(model.get_input_embeddings().weight)
    _, quantize_llama = _integration()
    replaced = quantize_llama(model, backend="triton", quantize_lm_head=True)
    expected = {row["name"] for row in before["linear_layers"]}
    if len(replaced) != len(expected) or set(replaced) != expected:
        raise ValueError("Integration returned incomplete or duplicate replacement names")
    rows = audit_model(model, before, embedding_key)
    _validate_model(model, device, config["model"]["attention_backend"], dense_bf16=False)
    model.eval()
    payload = sum(row["payload_bytes"] for row in rows)
    scales = sum(row["scales_bytes"] for row in rows)
    dense_linear = sum(2 * row["n"] * row["k"] for row in rows)
    return {
        "schema_version": 1, "status": "complete", "backend": "triton",
        "quantizer": "w4a16.quantize.quantize", "matmul": "w4a16.matmul",
        "source_weight_dtype": "torch.bfloat16", "quantizer_input_dtype": "torch.float16",
        "activation_dtype": "torch.bfloat16", "quantize_lm_head": True,
        "embedding_preserved": True, "lm_head_separate_int4_copy": True,
        "linear_count_before": before["linear_count"], "linear_count_after": 0,
        "converted_count": len(rows), "excluded_linear_layers": [], "layers": rows,
        "dense_inventory": before,
        "logical_linear_weight_bytes_before": dense_linear,
        "payload_bytes": payload, "scales_bytes": scales, "total_linear_weight_bytes": payload + scales,
        "payload_compression": dense_linear / payload,
        "linear_compression_including_scales": dense_linear / (payload + scales),
        "unique_model_storage_bytes_before": before_storage,
        "unique_model_storage_bytes_after": model_storage(model)["unique_storage_bytes"],
        "preparation_excluded_from_forward_measurements": True,
    }

