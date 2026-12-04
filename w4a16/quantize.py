"""Triton FP16 -> packed groupwise INT4 compatible with w4a16.matmul."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from .reference import GROUP_SIZE, Int4Weights


@triton.jit
def _quantize_kernel(w, packed, scales, K: tl.constexpr, GROUPS: tl.constexpr, GROUP_SIZE: tl.constexpr):
    row = tl.program_id(0)
    group = tl.program_id(1)
    lane = tl.arange(0, GROUP_SIZE)
    col = group * GROUP_SIZE + lane
    value = tl.load(w + row * K + col, col < K, 0).to(tl.float32)
    maximum = tl.max(tl.abs(value), 0)
    scale = tl.where(maximum == 0, 1.0, tl.maximum(maximum / 7.0, 0.00006103515625)).to(tl.float16)
    tl.store(scales + row * GROUPS + group, scale)
    rounded = libdevice.nearbyint(libdevice.div_rn(value, scale.to(tl.float32)))
    code = tl.minimum(tl.maximum(rounded, -7.0), 7.0).to(tl.int32) & 15
    byte_lane = tl.arange(0, GROUP_SIZE // 2)
    low = tl.gather(code, 2 * byte_lane, 0)
    high = tl.gather(code, 2 * byte_lane + 1, 0)
    tl.store(packed + row * GROUPS * (GROUP_SIZE // 2) + group * (GROUP_SIZE // 2) + byte_lane,
             (low | (high << 4)).to(tl.int8))


@torch.no_grad()
def quantize(w: torch.Tensor) -> Int4Weights:
    """Quantize finite CUDA FP16 [N,K] into the repository's Int4Weights.

    Groups of 128 are padded with zeros, signed codes use two's complement,
    and FP16 scales are per group. Returns packed int8 [N,64*ceil(K/128)],
    FP16 scales [N,ceil(K/128)], original K and group_size=128.
    """
    if w.ndim != 2 or w.dtype != torch.float16 or w.layout != torch.strided:
        raise ValueError("w must be a strided FP16 matrix [N, K]")
    if w.device.type != "cuda" or torch.version.cuda is None:
        raise ValueError("Triton quantization requires NVIDIA CUDA")
    if min(w.shape) == 0 or not torch.isfinite(w).all().item():
        raise ValueError("w must be nonempty and contain only finite values")
    n, k = w.shape
    groups = triton.cdiv(k, GROUP_SIZE)
    packed = torch.empty((n, groups * (GROUP_SIZE // 2)), dtype=torch.int8, device=w.device)
    scales = torch.empty((n, groups), dtype=torch.float16, device=w.device)
    with torch.cuda.device(w.device):
        _quantize_kernel[(n, groups)](w.contiguous(), packed, scales, k, groups, GROUP_SIZE)
    return Int4Weights(packed, scales, k, GROUP_SIZE)
