# W4A16 Triton Matmul

Computes `X[M,K] @ W[N,K].T` with BF16 activations and packed INT4 weights for Llama 3.2 1B layer shapes. The output is BF16.

Requires Linux, Python 3.12, and an NVIDIA GPU with compute capability 8.0+.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install torch==2.8.0 triton==3.4.0 --index-url https://download.pytorch.org/whl/cu126
```

```python
from w4a16 import matmul, quantize_ref

weights = quantize_ref(w_fp16)
y = matmul(x_bf16, weights)
```

Both inputs must be on the same CUDA device. [`Int4Weights`](w4a16/reference.py#L10) stores `int8 [N, 64G]` bytes and `float16 [N, G]` scales, where `G = ceil(K/128)`. Use signed codes `-7..7`, low nibble first, with zero padding. See the [reference packer](w4a16/reference.py#L55) for scale and rounding rules.

```bash
python -m unittest discover -s tests -v
python -m benchmarks.matmul --output results/matmul.json
python -m benchmarks.energy --tuning-file results/matmul.json
```

A100 reports cover [latency and tuned configs](results/a100-matmul.json) and [GPU board energy](results/a100-energy.json). Set `W4A16_TUNING_FILE=results/a100-matmul.json` to reuse matching configs.

For the compatible Triton quantizer and Llama integration, see [Llama INT4 integration](llama_int4_reference/README.md).
