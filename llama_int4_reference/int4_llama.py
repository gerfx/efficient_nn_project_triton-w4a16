"""Reference INT4 weight format and Llama conversion.

The reference matmul dequantizes weights and is intended for correctness, not
performance. A fused implementation can be passed as ``matmul`` to conversion.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class QuantizedWeight:
    # [out_features, ceil(in_features / 2)], low nibble first.
    packed: torch.Tensor
    # One FP32 scale per output row, shape [out_features, 1].
    scales: torch.Tensor
    in_features: int


@torch.no_grad()
def quantize_weight(weight: torch.Tensor) -> QuantizedWeight:
    """Symmetric per-output-channel quantization to signed INT4 [-7, 7].

    Returns packed uint8 values, FP32 row scales, and the original column
    count. Each signed value is stored as a two's-complement 4-bit nibble;
    an odd last column is padded with a zero high nibble. Zero rows use scale 1.
    The packed payload is 4x smaller than FP16 for even widths; scales and
    padding add overhead. This PyTorch implementation is the format reference.
    """
    if weight.ndim != 2 or not weight.is_floating_point():
        raise ValueError("weight must be a floating-point 2D tensor")
    if weight.shape[1] == 0:
        raise ValueError("weight must have at least one column")
    w = weight.float()
    if not torch.isfinite(w).all():
        raise ValueError("weight must contain only finite values")
    scales = w.abs().amax(dim=1, keepdim=True) / 7.0
    scales = torch.where(scales == 0, torch.ones_like(scales), scales)
    q = torch.round(w / scales).clamp(-7, 7).to(torch.int8)
    if q.shape[1] % 2:
        q = F.pad(q, (0, 1))
    nibbles = q.to(torch.int16).bitwise_and(15).to(torch.uint8)
    packed = nibbles[:, 0::2] | (nibbles[:, 1::2] << 4)
    return QuantizedWeight(packed.contiguous(), scales.contiguous(), weight.shape[1])


def dequantize_weight(weight: QuantizedWeight, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Restore [out_features, in_features] weights from the reference format."""
    p = weight.packed
    low = (p & 15).to(torch.int16)
    high = (p >> 4).to(torch.int16)
    q = torch.stack((low, high), dim=-1).reshape(p.shape[0], -1)
    q = torch.where(q >= 8, q - 16, q)[:, :weight.in_features]
    return (q.float() * weight.scales).to(dtype)


# Contract: x [..., in_features], packed UINT8, scales FP32, in_features ->
# output [..., out_features], on the same device and with x.dtype.
Matmul = Callable[[torch.Tensor, torch.Tensor, torch.Tensor, int], torch.Tensor]


def reference_matmul(x: torch.Tensor, packed: torch.Tensor, scales: torch.Tensor, in_features: int) -> torch.Tensor:
    w = dequantize_weight(QuantizedWeight(packed, scales, in_features), x.dtype)
    return F.linear(x, w)


class QuantizedLinear(nn.Module):
    def __init__(self, weight: QuantizedWeight, bias: torch.Tensor | None = None, matmul: Matmul = reference_matmul):
        super().__init__()
        self.in_features = weight.in_features
        self.out_features = weight.packed.shape[0]
        self.register_buffer("packed_weight", weight.packed)
        self.register_buffer("scales", weight.scales)
        self.register_buffer("bias", bias.detach().clone() if bias is not None else None)
        self.matmul = matmul

    @classmethod
    def from_linear(cls, layer: nn.Linear, matmul: Matmul = reference_matmul) -> QuantizedLinear:
        return cls(quantize_weight(layer.weight), layer.bias, matmul)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.matmul(x, self.packed_weight, self.scales, self.in_features)
        return y + self.bias.to(y.dtype) if self.bias is not None else y


def quantize_llama(model: nn.Module, *, matmul: Matmul = reference_matmul) -> list[str]:
    """Replace decoder attention/MLP projections in-place; return their names.

    Embeddings, normalization, and lm_head remain unchanged. The explicit
    allowlist avoids quantizing unrelated Linear modules or a tied lm_head.
    """
    if getattr(getattr(model, "config", None), "model_type", None) != "llama":
        raise ValueError("expected a Hugging Face Llama model")
    backbone = getattr(model, "model", model)
    if not hasattr(backbone, "layers"):
        raise ValueError("Llama decoder layers not found")
    names = []
    for i, block in enumerate(backbone.layers):
        for group, projections in (("self_attn", ("q_proj", "k_proj", "v_proj", "o_proj")),
                                   ("mlp", ("gate_proj", "up_proj", "down_proj"))):
            parent = getattr(block, group)
            for name in projections:
                layer = getattr(parent, name)
                if not isinstance(layer, nn.Linear):
                    raise TypeError(f"layers.{i}.{group}.{name} is not an nn.Linear")
                setattr(parent, name, QuantizedLinear.from_linear(layer, matmul))
                prefix = "model." if backbone is not model else ""
                names.append(f"{prefix}layers.{i}.{group}.{name}")
    return names
