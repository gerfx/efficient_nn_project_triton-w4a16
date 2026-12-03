import torch

from .reference import GROUP_SIZE, Int4Weights, _validate_input, _validate_weights


@torch.no_grad()
def matmul(x_bf16: torch.Tensor, weights: Int4Weights) -> torch.Tensor:
    _validate_weights(weights)
    _validate_input(x_bf16, weights)
    if weights.group_size != GROUP_SIZE:
        raise ValueError(f"Triton matmul requires group_size={GROUP_SIZE}")
    if x_bf16.device.type != "cuda":
        raise ValueError("Triton matmul requires NVIDIA CUDA tensors")
    if torch.version.cuda is None or torch.cuda.get_device_capability(x_bf16.device) < (8, 0):
        raise RuntimeError("Triton matmul requires NVIDIA compute capability 8.0 or newer")

    from ._triton import launch_matmul, select_config

    m, k = x_bf16.shape
    n = weights.packed.shape[0]
    config = select_config(x_bf16.device, m, n, k)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x_bf16.device)
    launch_matmul(
        x_bf16.contiguous(),
        weights.packed.contiguous(),
        weights.scales.contiguous(),
        out,
        config,
    )
    return out
