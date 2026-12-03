import os
from pathlib import Path

import torch
import triton
import triton.language as tl

from ._config import DEFAULT_CONFIG, LaunchConfig, load_tuning_report
from .reference import GROUP_SIZE


def select_config(device: torch.device, m: int, n: int, k: int) -> LaunchConfig:
    path = os.environ.get("W4A16_TUNING_FILE")
    if not path:
        return DEFAULT_CONFIG

    environment, configs = load_tuning_report(Path(path))
    gpu = torch.cuda.get_device_properties(device)
    if (
        environment["gpu"] == gpu.name
        and environment["compute_capability"] == [gpu.major, gpu.minor]
        and environment["torch"] == torch.__version__
        and environment["triton"] == triton.__version__
        and environment["cuda"] == torch.version.cuda
    ):
        return configs.get((m, n, k), DEFAULT_CONFIG)
    return DEFAULT_CONFIG


@triton.jit
def _matmul_kernel(
    x_ptr, packed_ptr, scales_ptr, out_ptr, m, n, k,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    GROUP: tl.constexpr,
):
    tl.static_assert(GROUP % BLOCK_K == 0)
    tiles_n = tl.cdiv(n, BLOCK_N)
    pid = tl.program_id(0)
    rows_m = (pid // tiles_n * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    rows_n = (pid % tiles_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    lanes_k = tl.arange(0, BLOCK_K)
    lanes_bytes = tl.arange(0, BLOCK_K // 2)

    groups = tl.cdiv(k, GROUP)
    packed_width = groups * (GROUP // 2)
    used_bytes = tl.cdiv(k, 2)
    x_rows = x_ptr + rows_m[:, None] * k
    packed_rows = packed_ptr + rows_n[:, None] * packed_width
    scale_rows = scales_ptr + rows_n * groups
    valid_m = rows_m < m
    valid_n = rows_n < n

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for tile_k in range(tl.cdiv(k, BLOCK_K)):
        start = tile_k * BLOCK_K
        cols_k = start + lanes_k
        cols_bytes = start // 2 + lanes_bytes
        x = tl.load(x_rows + cols_k[None, :], valid_m[:, None] & (cols_k[None, :] < k), 0)
        packed = tl.load(
            packed_rows + cols_bytes[None, :], valid_n[:, None] & (cols_bytes[None, :] < used_bytes), 0
        ).to(tl.int32)
        codes = tl.interleave(packed & 15, (packed >> 4) & 15)
        q = ((codes ^ 8) - 8).to(tl.float32)
        # A K tile always lies within one group, so one scale per row is sufficient.
        scale = tl.load(scale_rows + start // GROUP, valid_n, 0).to(tl.float32)
        w = (q * scale[:, None]).to(tl.bfloat16)
        acc = tl.dot(x, tl.trans(w), acc)

    out_offsets = rows_m[:, None] * n + rows_n[None, :]
    tl.store(out_ptr + out_offsets, acc.to(tl.bfloat16), valid_m[:, None] & valid_n[None, :])


def launch_matmul(
    x: torch.Tensor,
    packed: torch.Tensor,
    scales: torch.Tensor,
    out: torch.Tensor,
    config: LaunchConfig,
) -> None:
    m, k = x.shape
    n = packed.shape[0]
    block_m, block_n, block_k, num_warps, num_stages = config
    grid = (triton.cdiv(m, block_m) * triton.cdiv(n, block_n),)
    with torch.cuda.device(x.device):
        _matmul_kernel[grid](
            x, packed, scales, out, m, n, k, block_m, block_n, block_k, GROUP_SIZE,
            num_warps=num_warps, num_stages=num_stages,
        )
