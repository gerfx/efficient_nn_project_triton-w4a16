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


## WikiText-2 data and perplexity

`experiments.data` loads the tokenizer and dataset at the revisions in the
configuration, without loading model weights. Text rows, including empty rows,
are joined with two newlines. Automatic special tokens are disabled; one BOS
token is prepended if available. The complete sequence stays on CPU.

The corpus metadata records the revisions, preprocessing, row and token counts,
and SHA-256 hashes of the text and token IDs. Token hashes use little-endian
int64 bytes. Dataset cache paths must contain the pinned revision; a different
cached version is rejected, including when Datasets falls back in offline mode.

`save_corpus(corpus, directory)` writes `tokens.pt` and `corpus.json` to a new
directory. `load_corpus(directory)` loads tensors with `weights_only=True` and
verifies their count and hash. Existing corpus directories are not overwritten.

`experiments.ppl.evaluate_ppl` accepts an already loaded model, a corpus, and an
explicit run identity. It does not load or convert models or select a backend.
The model must match the current run manifest, pinned revision, dtype and backend.
The run fingerprint supplied by a model worker must represent the current source,
configuration and environment.

```python
from experiments.ppl import evaluate_ppl

# model, corpus, config and manifest are inputs provided by the model worker.
result = evaluate_ppl(
    model, corpus, **config["ppl"],
    checkpoint_path=run_directory / "bf16" / "ppl_checkpoint.json",
    protocol={
        "run_fingerprint": manifest["run_fingerprint"],
        "variant": "bf16",
        "backend": "torch",
    },
)
```

Evaluation uses inference mode, eval mode, batch 1, and no KV cache. Logits at
position j-1 predict target j. Overlapping context is excluded from subsequent
window losses, so every target after the first token is scored exactly once.
Cross-entropy uses FP32 logits in chunks and FP64 summation. Perplexity is
`exp(sum_nll / num_scored_tokens)`, rather than the average of window perplexities.

A checkpoint is saved after every completed window. Resume checks the run
fingerprint, backend, variant, corpus, selected tokens, evaluator source, window
settings, model class, parameter dtypes, device and Torch version. Window records
and NLL/token aggregates are validated before continuing. A failed forward leaves
the preceding checkpoint intact. `max_new_windows` can stop evaluation after a
small number of additional windows without changing the protocol.

`completed_selected_corpus` describes completion of the selected token sequence.
`is_full_wikitext2_test` is true only after completing the entire test sequence.
Synthetic inputs and token-limited smoke runs are never reported as full test PPL.
`compute_and_loss_seconds` includes forward and loss computation; it is separate
from forward latency measurements.

With the pinned sources and preprocessing, the cached corpus contains 289077
tokens. The full profile covers 289076 targets in 282 windows. CPU checks verify
the real cached text/token hashes and interrupted/resumed evaluation on a tiny
random Llama. These checks do not constitute a full pretrained Llama or A100 run.

The data/evaluator modules require PyTorch and NumPy. Loading WikiText-2 also
requires Datasets and Transformers. Numerical and preprocessing checks:

```bash
python -m unittest discover -s tests -p "test_experiment*.py" -v
```


## BF16 model baseline on A100

`experiments.model.load_bf16_baseline(config)` loads the pinned safetensors
checkpoint in BF16 with the configured attention backend. It rejects missing or
unexpected weights, a different revision, non-BF16 parameters, and broken shared
embedding/lm_head storage when the model configuration requires tied weights.
The model uses one explicit CUDA device, eval mode, and no KV cache or CPU offload.
Loading requires Transformers, Accelerate and Safetensors in the GPU environment.

`a100_environment` checks the selected device before loading large weights.
Model performance measurements require an NVIDIA A100 with native BF16 support.
CPU execution and other GPU models are rejected by this measurement path.
The selected CUDA device, GPU name, UUID, compute capability, total memory,
Torch version and CUDA build are included in the speed report.

`inventory_model(model)` lists every `nn.Linear`, including `lm_head`, groups
weight shapes, and records sharing with the input embedding. It can inspect a
meta model for shapes. `model_storage(model)` requires materialized tensors and
counts unique parameter/buffer storages, including integer buffers and aliases.
Storage byte totals and allocator memory measurements are separate quantities.

From a model worker with a validated current manifest and matching corpus:

```python
from experiments.model import benchmark_model, load_bf16_baseline

model = load_bf16_baseline(config)
report = benchmark_model(
    model, corpus, config,
    protocol={
        "run_fingerprint": manifest["run_fingerprint"],
        "variant": "bf16",
        "backend": "torch",
    },
    output_path=run_directory / "bf16" / "model.json",
)
```

The full profile uses four fixed WikiText-2 windows at each length 128/512/2048,
for 12 cases. Every case records its token range and input hash. Inputs must use
the pinned dataset/tokenizer revisions and preprocessing; synthetic inputs and
insufficient corpus lengths are rejected. Each workload is forward with full
logits, batch 1, without loss, KV cache or autocast.

Every shape is warmed up before measurement. The last warmup output is checked
for shape, BF16 dtype and finite values. CUDA events are initialized before the
measured loop. Loading, tokenization, input transfers, compilation and warmup
are excluded from the recorded steady-state samples. Reports preserve individual
latencies, median/min/max, sample standard deviation, and input tokens per second.
TF32 and reduced-precision BF16 matmul reduction are disabled within the
measurement context; previous settings are restored afterwards.

Peak memory statistics are reset after warmup and output release. Reports include
allocated/reserved bytes before and after the timed loop, peak allocated/reserved
bytes, and the incremental allocated peak above the model-plus-input baseline.
These are PyTorch allocator statistics for the process, not total board VRAM.
The allocator cache is retained between repetitions. Run each model variant in
a separate process on the same A100 for the final comparison.

`model.json` is updated after each completed case. It retains completed cases
and error information if a later measurement fails. Existing report files are
not overwritten by a new benchmark invocation. CPU tests cover storage aliases,
BF16 tiny-Llama forward, device guards, and mocked CUDA event/memory bookkeeping.
Real CUDA event timings and allocator measurements still require the A100 smoke
run; no A100 model performance results have been produced by the CPU checks.
