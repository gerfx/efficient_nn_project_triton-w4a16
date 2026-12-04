"""BF16 loading, model inventory, and A100 forward measurements."""

from __future__ import annotations

import gc
import math
import re
import statistics
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from uuid import UUID

import torch
from torch import nn

from .common import atomic_json, canonical_hash, validate_config
from .data import Corpus, hash_tokens


def a100_environment(device: str | torch.device) -> dict:
    device = torch.device(device)
    if device.type != "cuda" or device.index is None:
        raise ValueError("An explicit CUDA device is required, e.g. cuda:0")
    if torch.version.cuda is None or not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; final model measurements require an A100")
    if device.index >= torch.cuda.device_count():
        raise ValueError(f"CUDA device does not exist: {device}")
    with torch.cuda.device(device):
        gpu = torch.cuda.get_device_properties(device)
        if not re.search(r"\bA100\b", gpu.name) or (gpu.major, gpu.minor) < (8, 0):
            raise RuntimeError("Final model measurements require an NVIDIA A100")
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError("Native BF16 support is required")
    value = getattr(gpu, "uuid", None)
    try:
        identifier = UUID(bytes=value) if isinstance(value, bytes) and len(value) == 16 else UUID(str(value).removeprefix("GPU-"))
        cuda_uuid = f"GPU-{identifier}"
    except (ValueError, TypeError):
        cuda_uuid = None
    return {
        "device": str(device), "gpu": gpu.name,
        "compute_capability": [gpu.major, gpu.minor],
        "total_memory_bytes": gpu.total_memory,
        "cuda_uuid": cuda_uuid,
        "torch": str(torch.__version__), "cuda_build": torch.version.cuda,
        "native_bf16": True,
    }


def _validate_model(model, device: torch.device, attention: str, *, dense_bf16: bool) -> None:
    if getattr(model.config, "model_type", None) != "llama":
        raise ValueError("A Llama causal language model is required")
    if getattr(model.config, "_attn_implementation", None) != attention:
        raise ValueError("Loaded attention backend does not match the protocol")
    if model.config.use_cache is not False:
        raise ValueError("Model configuration must disable KV cache")
    parameters = list(model.parameters())
    if not parameters:
        raise ValueError("Model has no parameters")
    for tensor in parameters + list(model.buffers()):
        if tensor.device != device:
            raise ValueError("All model parameters and buffers must be on the selected CUDA device")
    if dense_bf16 and any(tensor.dtype != torch.bfloat16 for tensor in parameters):
        raise ValueError("The dense baseline must have BF16 parameters")
    if dense_bf16 and getattr(model.config, "tie_word_embeddings", False):
        if not _same_storage(model.get_input_embeddings().weight, model.get_output_embeddings().weight):
            raise ValueError("The dense baseline must preserve shared embedding and lm_head storage")


def load_bf16_baseline(config: dict, *, local_files_only: bool = False):
    validate_config(config)
    device = torch.device(config["device"])
    a100_environment(device)
    from transformers import AutoModelForCausalLM

    model, loading = AutoModelForCausalLM.from_pretrained(
        config["model"]["id"], revision=config["model"]["revision"],
        torch_dtype=torch.bfloat16, attn_implementation=config["model"]["attention_backend"],
        low_cpu_mem_usage=True, use_safetensors=True, trust_remote_code=False,
        local_files_only=local_files_only, output_loading_info=True,
    )
    if any(loading.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"Pretrained checkpoint did not load exactly: {loading}")
    revision = getattr(model.config, "_commit_hash", None)
    if revision != config["model"]["revision"]:
        raise ValueError("Loaded model revision does not match the pinned revision")
    model.config.use_cache = False
    model = model.to(device).eval()
    _validate_model(
        model, device, config["model"]["attention_backend"], dense_bf16=True,
    )
    return model


def _storage_key(tensor: torch.Tensor) -> tuple:
    if tensor.is_meta or tensor.layout != torch.strided:
        raise ValueError("Storage accounting requires materialized strided tensors")
    storage = tensor.untyped_storage()
    return str(tensor.device), storage.data_ptr(), storage.nbytes()


def _same_storage(first: torch.Tensor, second: torch.Tensor) -> bool:
    if first is second:
        return True
    if first.is_meta or second.is_meta:
        return False
    return _storage_key(first) == _storage_key(second)


def inventory_model(model) -> dict:
    embedding = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    output = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    embedding_weight = getattr(embedding, "weight", None)
    output_weight = getattr(output, "weight", None)
    shared = (
        _same_storage(embedding_weight, output_weight)
        if embedding_weight is not None and output_weight is not None else None
    )
    rows, shapes = [], defaultdict(list)
    for name, layer in model.named_modules():
        if isinstance(layer, nn.Linear):
            n, k = layer.weight.shape
            rows.append({
                "name": name, "n": n, "k": k, "dtype": str(layer.weight.dtype),
                "device": str(layer.weight.device), "bias": layer.bias is not None,
                "shares_input_embedding": (
                    _same_storage(layer.weight, embedding_weight) if embedding_weight is not None else None
                ),
            })
            shapes[n, k].append(name)
    return {
        "linear_count": len(rows), "unique_shape_count": len(shapes),
        "linear_layers": rows,
        "weight_shapes": [
            {"n": n, "k": k, "layer_count": len(names), "layers": names}
            for (n, k), names in sorted(shapes.items())
        ],
        "embedding_lm_head_shared": shared,
    }


def model_storage(model) -> dict:
    storages, tensors, by_device = {}, [], defaultdict(int)
    named = [
        ("parameter", model.named_parameters(remove_duplicate=False)),
        ("buffer", model.named_buffers(remove_duplicate=False)),
    ]
    for kind, entries in named:
        for name, tensor in entries:
            key = _storage_key(tensor)
            if key not in storages:
                storages[key] = {
                    "storage_id": len(storages), "bytes": tensor.untyped_storage().nbytes(),
                    "device": str(tensor.device), "tensors": [],
                }
                by_device[str(tensor.device)] += storages[key]["bytes"]
            entry = storages[key]
            entry["tensors"].append(f"{kind}:{name}")
            tensors.append({
                "name": name, "kind": kind, "shape": list(tensor.shape),
                "dtype": str(tensor.dtype), "logical_bytes": tensor.numel() * tensor.element_size(),
                "storage_id": entry["storage_id"],
            })
    total = sum(entry["bytes"] for entry in storages.values())
    return {
        "unique_storage_bytes": total, "unique_storage_mib": total / 1024**2,
        "unique_storage_count": len(storages), "storage_bytes_by_device": dict(by_device),
        "logical_tensor_bytes_with_aliases": sum(entry["logical_bytes"] for entry in tensors),
        "storages": list(storages.values()), "tensors": tensors,
    }


def speed_cases(corpus: Corpus, config: dict) -> list[dict]:
    validate_config(config)
    corpus.validate()
    settings, cases = config["model_speed"], []
    for length in settings["sequence_lengths"]:
        if length * settings["windows_per_length"] > corpus.tokens.numel():
            raise ValueError(f"Corpus is too short for the requested {length}-token speed windows")
        for window in range(settings["windows_per_length"]):
            begin, end = window * length, (window + 1) * length
            cases.append({
                "sequence_length": length, "window": window, "begin_token": begin, "end_token": end,
                "input_token_sha256": hash_tokens(corpus.tokens[begin:end]),
            })
    return cases


def _validate_wikitext(corpus: Corpus, config: dict) -> None:
    corpus.validate()
    source, tokenizer, preprocessing = (
        corpus.metadata["source"], corpus.metadata["tokenizer"], corpus.metadata["preprocessing"]
    )
    if source.get("kind") != "wikitext" or any(
        source.get(key) != config["dataset"][key] for key in ("id", "revision", "config", "split")
    ):
        raise ValueError("Model speed requires WikiText-2 from the configured revision")
    if any(tokenizer.get(key) != config["model"][key] for key in ("id", "revision")):
        raise ValueError("Corpus tokenizer does not match the pinned model")
    expected = {
        "join_separator": "\n\n", "add_special_tokens": False, "prepend_bos_if_available": True,
        "token_encoding": "int64_little_endian",
    }
    if any(preprocessing.get(key) != value for key, value in expected.items()):
        raise ValueError("Corpus preprocessing does not match the protocol")


@contextmanager
def inference_math():
    matmul = torch.backends.cuda.matmul
    previous = matmul.allow_tf32, matmul.allow_bf16_reduced_precision_reduction
    try:
        matmul.allow_tf32 = False
        matmul.allow_bf16_reduced_precision_reduction = False
        yield
    finally:
        matmul.allow_tf32, matmul.allow_bf16_reduced_precision_reduction = previous


def _check_logits(outputs, input_ids: torch.Tensor, vocab_size: int) -> dict:
    logits = outputs.logits
    if logits.shape != (*input_ids.shape, vocab_size):
        raise ValueError("Forward must return full logits for every input token")
    if logits.device != input_ids.device or logits.dtype != torch.bfloat16:
        raise ValueError("Forward logits must be BF16 on the selected CUDA device")
    if not torch.isfinite(logits).all().item():
        raise ValueError("Forward produced NaN or Inf")
    return {"logits_shape": list(logits.shape), "logits_dtype": str(logits.dtype), "finite": True}


def _cuda_memory(device: torch.device) -> dict:
    return {
        "allocated_bytes": torch.cuda.memory_allocated(device),
        "reserved_bytes": torch.cuda.memory_reserved(device),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
    }


@torch.inference_mode()
def _measure_forward(model, input_ids: torch.Tensor, *, warmup: int, repeats: int) -> dict:
    if input_ids.device.type != "cuda":
        raise ValueError("Forward timings require CUDA inputs")
    if type(warmup) is not int or warmup < 1 or type(repeats) is not int or repeats < 1:
        raise ValueError("Warmup and repeats must be positive integers")
    device = input_ids.device
    with torch.cuda.device(device), torch.autocast(device_type="cuda", enabled=False):
        for index in range(warmup):
            outputs = model(input_ids=input_ids, use_cache=False, return_dict=True)
            if index == warmup - 1:
                _check_logits(outputs, input_ids, model.config.vocab_size)
            del outputs
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        end.record()
        end.synchronize()
        gc.collect()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        before = _cuda_memory(device)
        samples = []
        for _ in range(repeats):
            start.record()
            outputs = model(input_ids=input_ids, use_cache=False, return_dict=True)
            end.record()
            end.synchronize()
            elapsed = float(start.elapsed_time(end))
            del outputs
            if not math.isfinite(elapsed) or elapsed <= 0:
                raise ValueError("CUDA events returned a nonpositive or nonfinite latency")
            samples.append(elapsed)
        torch.cuda.synchronize(device)
        after = _cuda_memory(device)
    median = statistics.median(samples)
    return {
        "timing": "cuda_events", "samples_ms": samples, "median_ms": median,
        "min_ms": min(samples), "max_ms": max(samples),
        "stdev_ms": statistics.stdev(samples) if len(samples) > 1 else 0.0,
        "input_tokens_per_second": input_ids.numel() * 1000 / median,
        "memory": {
            "allocated_before_bytes": before["allocated_bytes"],
            "reserved_before_bytes": before["reserved_bytes"],
            "allocated_after_bytes": after["allocated_bytes"],
            "reserved_after_bytes": after["reserved_bytes"],
            "peak_allocated_bytes": after["peak_allocated_bytes"],
            "peak_reserved_bytes": after["peak_reserved_bytes"],
            "peak_incremental_allocated_bytes": after["peak_allocated_bytes"] - before["allocated_bytes"],
        },
    }


@torch.inference_mode()
def benchmark_model(model, corpus: Corpus, config: dict, *, protocol: dict, output_path: Path) -> dict:
    """Measure an already loaded model in a worker containing only this variant."""
    validate_config(config)
    _validate_wikitext(corpus, config)
    cases = speed_cases(corpus, config)
    if (
        not isinstance(protocol, dict)
        or not isinstance(protocol.get("run_fingerprint"), str)
        or not re.fullmatch(r"[0-9a-f]{64}", protocol["run_fingerprint"])
        or protocol.get("variant") not in config["variants"]
        or not isinstance(protocol.get("backend"), str) or not protocol["backend"].strip()
    ):
        raise ValueError("An explicit run fingerprint, configured variant and backend are required")
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(f"Model speed report already exists: {output_path}")
    device = torch.device(config["device"])
    environment = a100_environment(device)
    _validate_model(
        model, device, config["model"]["attention_backend"], dense_bf16=protocol["variant"] == "bf16",
    )
    if corpus.tokens.max().item() >= model.config.vocab_size:
        raise ValueError("Corpus contains token IDs outside the model vocabulary")
    model.eval()
    report = {
        "schema_version": 1, "status": "partial", "protocol": protocol,
        "config_sha256": canonical_hash(config), "profile": config["profile"],
        "environment": environment, "corpus": corpus.metadata,
        "model_class": f"{type(model).__module__}.{type(model).__qualname__}",
        "workload": {
            "name": "forward_full_logits_without_loss", "batch_size": 1, "use_cache": False,
            "attention_backend": config["model"]["attention_backend"], "dtype": "torch.bfloat16",
            "autocast": False, "allow_tf32": False,
            "allow_bf16_reduced_precision_reduction": False,
            "memory_scope": "pytorch_allocator_model_inputs_outputs_temporaries",
            **config["model_speed"],
        },
        "inventory": inventory_model(model), "storage": model_storage(model),
        "expected_cases": len(cases), "cases": [],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(output_path, report)
    try:
        with torch.cuda.device(device), inference_math(), torch.autocast(device_type="cuda", enabled=False):
            check_ids = corpus.tokens[:min(16, corpus.tokens.numel())].unsqueeze(0).to(device)
            outputs = model(input_ids=check_ids, use_cache=False, return_dict=True)
            report["forward_check"] = _check_logits(outputs, check_ids, model.config.vocab_size)
            del outputs, check_ids
            for case in cases:
                ids = corpus.tokens[case["begin_token"]:case["end_token"]].unsqueeze(0).to(device)
                timings = _measure_forward(
                    model, ids, warmup=config["model_speed"]["warmup"],
                    repeats=config["model_speed"]["repeats"],
                )
                del ids
                report["cases"].append({**case, **timings})
                atomic_json(output_path, report)
        report["status"] = "complete"
    except Exception as error:
        report.update(status="failed", error={"type": type(error).__name__, "message": str(error)})
        atomic_json(output_path, report)
        raise
    atomic_json(output_path, report)
    return report
