"""Llama integration for the repository's groupwise W4A16 format."""
from __future__ import annotations

import torch
from torch import nn
from w4a16 import Int4Weights, matmul, matmul_ref, quantize_ref
from w4a16.quantize import quantize


class QuantizedLinear(nn.Module):
    def __init__(self, weights: Int4Weights, bias: torch.Tensor | None, backend: str):
        super().__init__()
        self.register_buffer("packed_weight", weights.packed)
        self.register_buffer("scales", weights.scales)
        self.register_buffer("bias", bias.detach().clone() if bias is not None else None)
        self.in_features = weights.in_features
        self.out_features = weights.packed.shape[0]
        self.group_size = weights.group_size
        self.backend = backend

    @classmethod
    @torch.no_grad()
    def from_linear(cls, layer: nn.Linear, backend: str = "triton") -> QuantizedLinear:
        weight_fp16 = layer.weight.detach().to(torch.float16)
        if not torch.isfinite(weight_fp16).all().item():
            raise ValueError("weight contains non-finite values after conversion to FP16")
        weights = quantize(weight_fp16) if backend == "triton" else quantize_ref(weight_fp16)
        return cls(weights, layer.bias, backend)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype != torch.bfloat16:
            raise ValueError("QuantizedLinear requires BF16 activations")
        original_shape = x.shape[:-1]
        weights = Int4Weights(self.packed_weight, self.scales, self.in_features, self.group_size)
        fn = matmul if self.backend == "triton" else matmul_ref
        result = fn(x.reshape(-1, self.in_features), weights).reshape(*original_shape, self.out_features)
        return result + self.bias.to(result.dtype) if self.bias is not None else result


@torch.no_grad()
def quantize_llama(model: nn.Module, *, backend: str = "triton", quantize_lm_head: bool = True) -> list[str]:
    """Convert a Hugging Face Llama causal LM in-place; return replaced names.

    lm_head gets a separate INT4 copy; a tied embedding remains in BF16.
    The reference backend is for correctness checks, not speed measurements.
    """
    if backend not in {"triton", "reference"}:
        raise ValueError("backend must be 'triton' or 'reference'")
    if getattr(getattr(model, "config", None), "model_type", None) != "llama":
        raise ValueError("expected a Hugging Face Llama model")
    if not hasattr(model, "model") or not hasattr(model.model, "layers"):
        raise ValueError("expected a Llama causal language model")
    targets = []
    for i, block in enumerate(model.model.layers):
        for group, projections in (("self_attn", ("q_proj", "k_proj", "v_proj", "o_proj")),
                                   ("mlp", ("gate_proj", "up_proj", "down_proj"))):
            parent = getattr(block, group)
            targets.extend((f"model.layers.{i}.{group}.{name}", parent, name) for name in projections)
    if quantize_lm_head:
        targets.append(("lm_head", model, "lm_head"))
    for name, parent, attr in targets:
        if not isinstance(getattr(parent, attr), nn.Linear):
            raise TypeError(f"{name} is not an nn.Linear; model may already be converted")
    for _, parent, attr in targets:
        setattr(parent, attr, QuantizedLinear.from_linear(getattr(parent, attr), backend))
    return [name for name, _, _ in targets]
