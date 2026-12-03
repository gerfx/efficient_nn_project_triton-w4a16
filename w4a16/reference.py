from dataclasses import dataclass

import torch
import torch.nn.functional as F


GROUP_SIZE = 128


@dataclass
class Int4Weights:
    packed: torch.Tensor
    scales: torch.Tensor
    in_features: int
    group_size: int


def _validate_weights(weights: Int4Weights) -> None:
    if not isinstance(weights, Int4Weights):
        raise ValueError("weights must be an Int4Weights instance")
    k = weights.in_features
    group_size = weights.group_size
    if type(k) is not int or k <= 0:
        raise ValueError("weights.in_features must be a positive integer")
    if type(group_size) is not int or group_size <= 0 or group_size % 2:
        raise ValueError("weights.group_size must be a positive even integer")

    packed, scales = weights.packed, weights.scales
    if not isinstance(packed, torch.Tensor) or not isinstance(scales, torch.Tensor):
        raise ValueError("packed and scales must be tensors")
    if packed.ndim != 2 or packed.dtype != torch.int8 or packed.layout != torch.strided:
        raise ValueError("packed must be a strided 2D INT8 tensor")
    if scales.ndim != 2 or scales.dtype != torch.float16 or scales.layout != torch.strided:
        raise ValueError("scales must be a strided 2D FP16 tensor")
    if packed.device != scales.device:
        raise ValueError("packed and scales must be on the same device")

    n = packed.shape[0]
    groups = (k + group_size - 1) // group_size
    if n == 0 or packed.shape[1] != groups * (group_size // 2):
        raise ValueError("packed must have shape [N, K_padded / 2] with N > 0")
    if scales.shape != (n, groups):
        raise ValueError("scales must have shape [N, K_padded / group_size]")


def _validate_input(x: torch.Tensor, weights: Int4Weights) -> None:
    if x.ndim != 2 or x.dtype != torch.bfloat16 or x.layout != torch.strided:
        raise ValueError("x must be a strided BF16 matrix [M, K]")
    if x.shape[0] == 0 or x.shape[1] != weights.in_features:
        raise ValueError("x must have M > 0 and K equal to weights.in_features")
    if x.device != weights.packed.device:
        raise ValueError("x, packed and scales must be on the same device")


@torch.no_grad()
def quantize_ref(w: torch.Tensor, group_size: int = GROUP_SIZE) -> Int4Weights:
    if w.ndim != 2 or w.dtype != torch.float16 or w.layout != torch.strided:
        raise ValueError("w must be a strided FP16 matrix [N, K]")
    if type(group_size) is not int or group_size <= 0 or group_size % 2:
        raise ValueError("group_size must be a positive even integer")
    if min(w.shape) == 0 or not torch.isfinite(w).all().item():
        raise ValueError("w must be nonempty and contain only finite values")

    n, k = w.shape
    k_padded = ((k + group_size - 1) // group_size) * group_size
    padded = F.pad(w.float(), (0, k_padded - k))
    groups = padded.reshape(n, -1, group_size)

    amax = groups.abs().amax(dim=-1)
    min_scale = torch.finfo(torch.float16).tiny
    scale_fp32 = torch.where(amax == 0, 1.0, (amax / 7).clamp_min(min_scale))
    scales = scale_fp32.to(torch.float16)
    q = torch.round(groups / scales.float().unsqueeze(-1))
    codes = q.clamp(-7, 7).to(torch.int16).reshape(n, k_padded) & 15
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).to(torch.uint8).view(torch.int8)

    return Int4Weights(packed.contiguous(), scales.contiguous(), k, group_size)


@torch.no_grad()
def dequantize_ref(weights: Int4Weights) -> torch.Tensor:
    """Restore FP32 weights in shape [N, K], trimming the storage padding."""
    _validate_weights(weights)
    return _dequantize(weights)


def _dequantize(weights: Int4Weights) -> torch.Tensor:
    packed = weights.packed.to(torch.int16)
    low = packed & 15
    high = (packed >> 4) & 15
    codes = torch.stack((low, high), dim=-1).reshape(packed.shape[0], -1, weights.group_size)
    q = (codes ^ 8) - 8
    restored = q.float() * weights.scales.float().unsqueeze(-1)
    return restored.flatten(1)[:, :weights.in_features].contiguous()


@torch.no_grad()
def matmul_ref(x: torch.Tensor, weights: Int4Weights) -> torch.Tensor:
    """Multiply by the BF16-rounded restored weights using PyTorch."""
    _validate_weights(weights)
    _validate_input(x, weights)
    w = _dequantize(weights).to(torch.bfloat16)
    with torch.autocast(device_type=x.device.type, enabled=False):
        return x @ w.T
