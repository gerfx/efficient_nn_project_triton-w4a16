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


## Experiment protocols

The experiment package is being developed separately from the kernels. The
current command prepares a run directory; it does not load a model, evaluate
perplexity, or execute GPU benchmarks. Preparation requires Python 3.12 and Git,
but no Python packages outside the standard library.

From the repository root:

```bash
python -m experiments.run prepare --config configs/smoke.json --run-id a100-smoke-01
python -m unittest discover -s tests -p test_experiment_protocol.py -v
```

Preparation writes three files under `results/<run_id>/`:

- `config.json`: the validated protocol, including pinned model and dataset revisions.
- `environment.json`: Python, available package versions, and GPU information from
  `nvidia-smi`, when available. Missing packages are recorded as null.
- `manifest.json`: UTC creation time, commit, branch, staged and unstaged changes,
  nonignored untracked paths, per-file hashes, and the run fingerprint.

Existing run directories are rejected. Generated run directories are ignored by
Git; the existing A100 matrix and energy reports remain tracked. The manifest
contains file hashes and change lists, not source-file copies or environment
variable dumps. Save or commit the source version used for a measurement as well
as its results; hashes alone cannot reconstruct uncommitted code.

| Setting | Smoke | Full |
|---|---|---|
| Matrix benchmark | Existing M=1, N=47, K=129 case | Five layer shapes at M=128/512/2048 |
| Model speed | One 128-token window | Four windows at each length 128/512/2048 |
| Model warmup / measured repeats | 5 / 5 | 10 / 20 |
| PPL context / stride | 128 / 64 | 2048 / 1024 |
| PPL token limit | 256 | Complete WikiText-2 test |

Both profiles specify BF16 and INT4 variants with identical data preprocessing:
join text rows with two newlines, disable automatic special tokens, and prepend
one BOS token if the tokenizer provides it. Model speed uses forward with full
logits, batch 1, no loss, and no KV cache. Warmup counts and repeat counts are
initial settings to validate on the target GPU before final measurements.

The configurations describe intended experiments. The fused INT4 model backend
is not yet connected. Full-model INT4 measurements require compatible integration
with the kernel format. Energy measurement is disabled by default; the existing
matrix energy benchmark remains available as a separate command above.
