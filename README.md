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


## Docker

See [DOCKER.md](DOCKER.md) for a Linux/amd64 image, local CPU checks, A100/NVML
requirements, persistent cache/results and smoke/full commands. The container
uses the same experiment package; native execution remains available.

```bash
docker build --platform linux/amd64 -t w4a16:a100 .
docker run --rm w4a16:a100 check --config configs/smoke.json --stages data --no-plots
```

## A100 execution package

See [RUNNING.md](RUNNING.md) for the complete smoke → full sequence, fixed
environment, resume and returned archives. The recommended `launch` command
checks the environment and attempts archiving on preflight, experiment or
plotting failure. A source ZIP includes SOURCE.json and runs without Git history.

```bash
python -m pip install -r requirements-a100.txt
python -B -m experiments.run launch --config configs/smoke.json --run-id a100-smoke-01
python -B -m experiments.run launch --config configs/full.json --run-id a100-full-01 --smoke-run results/a100-smoke-01
```

Full GPU launch requires a completed smoke run with matching code and environment.
Low-level prepare/execute/export commands remain available for individual stages.

## Experiment protocols

The experiment package provides run preparation, isolated stage execution and
validated result export. Preparation requires Python 3.12 and either a Git checkout or the included
SOURCE.json distribution manifest, but no Python packages outside the standard library. GPU stages require the dependencies and
A100 environment described below.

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

The configurations describe intended experiments. The runner connects the
compatible Triton Llama integration in llama_int4_reference for INT4 model
measurements. GPU acceptance and the full BF16/INT4 comparison still require
an A100 run. Both profiles include matrix board-energy measurement after the
verified matrix benchmark. The standalone energy command remains available.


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


## Matrix experiments

`experiments.matrices.benchmark_matrices` uses the existing
`benchmarks.matmul._prepare_weights` and `_benchmark_case` functions. Candidate
verification, launch configurations, selection and confirmation remain in the
original benchmark. The experiment adapter does not replace the tuner or kernels.

`load_matrix_inventory` reads the pinned model configuration and builds a BF16
meta model to list Linear shapes, without loading pretrained weights.
`matrix_plan` validates the model revision and inventory, including `lm_head`.
The full plan includes every actual model shape at M=128/512/2048, adding cases
for any additional shapes. Missing required shapes are rejected. The pinned
Llama configuration yields 15 pairs; smoke uses the existing M=1, N=47, K=129 case.

From a matrix worker with a validated current run manifest:

```python
from experiments.matrices import benchmark_matrices

report = benchmark_matrices(
    config,
    run_fingerprint=manifest["run_fingerprint"],
    output_directory=run_directory / "matrices",
)
```

The stage requires an A100 with native BF16. It records the device, GPU/software
environment, configuration and benchmark source hashes, model inventory, seed,
and expected cases. An existing output directory is rejected.

The existing benchmark generates synthetic FP16 weights. The baseline stores
those values in BF16; INT4 weights are prepared by the existing
PyTorch `quantize_ref`. Inputs are shared BF16 matrices. This preparation path
is labelled `pytorch_reference` and does not implement a Triton quantization kernel.

After the existing tuner selects a verified configuration, a separate pass
collects all CUDA Graph samples for that configuration and the BF16 baseline.
Both operations reuse a preallocated output; their order alternates across
cases. Selection is unchanged by the additional measurements. The original
tuning quantiles and the later sampling statistics remain separate in the report.

The sampling API is
[Triton 3.4 do_bench_cudagraph](https://github.com/triton-lang/triton/blob/v3.4.0/python/triton/testing.py#L55-L117)
with `return_mode="all"`. Each sample represents the duration of a graph replay
divided by the number of GEMMs captured in that graph. Reports retain the samples,
median/min/max, sample standard deviation and BF16/INT4 speedup. These timings
cover preallocated graph operations; Python wrapper and full-model latency have
different measurement scopes.

Checks outside the timer record two distinct errors:

- Selected kernel against multiplication with BF16-rounded dequantized weights.
- Dequantized-weight multiplication against the BF16 baseline, including baseline
  rounding from the synthetic FP16 source.

Error summaries include maximum absolute error, RMSE and relative L2 error.
The original benchmark tolerances remain unchanged. Reference weights are
dequantized in chunks during validation, outside the measured INT4 operation.

Storage metadata separates packed payload, scales, minimum row-packed bytes,
group padding bytes and unused tail nibbles for odd K. Payload and total
compression ratios are reported separately. Total storage includes scales;
fourfold payload compression does not imply fourfold total or full-model savings.

The output directory contains:

- `matrix_run.json`: run metadata, the complete returned benchmark records,
  additional samples, errors and storage breakdown. It is updated after each
  completed tuning/measurement step; failures retain diagnostics and prior cases.
- `matmul.json`: the native-format tuning report, written only after every planned
  case and additional check succeeds. It is compatible with `W4A16_TUNING_FILE`
  and `benchmarks.energy --tuning-file`.

CPU tests cover plan completeness, padding, error metrics, graph sampling API
calls, report compatibility, failure retention and overwrite protection. Stored
A100 cases are checked as data; they are not rerun by these tests. Actual matrix
timings and CUDA Graph compatibility require the A100 smoke run.


## Unified A100 run

Install the GPU stack above and the direct model/data/plotting dependencies:

```bash
python -m pip install -r requirements-experiments.txt
python -B -m experiments.run check --config configs/smoke.json --gpu
python -B -m experiments.run prepare --config configs/smoke.json --run-id a100-smoke-01
python -B -m experiments.run execute --run-dir results/a100-smoke-01
```

The default stage order is data, matrices, BF16, INT4, then matrix energy. Every stage runs in a
new Python process; model variants are never held in the same process. The INT4
stage explicitly uses the native Triton quantizer and fused matmul through
`llama_int4_reference.int4_llama.quantize_llama`. An acceptance or conversion
failure records `failed` and stops that model worker. Independent stages can
be selected explicitly:

```bash
python -B -m experiments.run execute --run-dir results/a100-smoke-01 --resume --stages data matrices bf16
```

For a full run, prepare configs/full.json with a new run ID after the A100 smoke check.
Use a new run directory for a fresh invocation. If execution state already
exists, pass `--resume`. The runner validates saved metadata and the current
source/configuration/environment before execution and again in each worker.
Completed stages are skipped. A new attempt directory retains failed/partial
attempts. A model attempt can reuse its validated completed speed report and
continue the PPL checkpoint without repeating speed or matrix measurements.

```bash
python -B -m experiments.run execute --run-dir results/a100-smoke-01 --resume
python -B -m experiments.run status --run-dir results/a100-smoke-01
python -B -m experiments.run summarize --run-dir results/a100-smoke-01
python -B -m experiments.run archive --run-dir results/a100-smoke-01
```

Exit codes describe the selected stages: 0 means all selected stages completed;
1 means failure; 2 means partial results or an unavailable stage. Overall run
status still includes every configured stage, including pending stages.
Use `--max-new-ppl-windows N` to intentionally stop after N additional PPL
windows, then resume without changing the protocol. `--local-files-only` uses
existing pinned caches. Data-only preparation is supported on CPU.

Results include:

- `status.json`: planned stages, attempts, return codes, options and durations.
- `logs/`: combined worker stdout/stderr for every attempt.
- `artifacts/<stage>/attempt-XXXX/`: stage metadata, worker PID, file hashes,
  raw measurements, model/data information and checkpoints.
- `summary/`: validated JSON, CSV tables and available plots. Missing metrics
  produce no fabricated comparison rows or placeholder plots.
- `archive_manifest.json`: SHA-256 checksums of the files included in the ZIP.

Model comparison checks the same identified GPU, runtime, workload and input
windows. Quality checks context/stride, dtype/device, NLL aggregation, target
coverage and completion flags. A partial/smoke corpus is labelled in the PPL
table and plot. A single completed model never produces an INT4 comparison.

`summarize` and `archive` inspect the stored run and can be used after copying
results to another machine. They do not require the current machine to match
the measurement environment. `--no-plots` exports JSON/CSV without Matplotlib.
Execution/export locks prevent concurrent changes to one run directory.

Run directories inside the repository must be ignored by Git. Archives default
to `results/<run_id>.zip`; existing archives are preserved, so select a new
`--output` after a resumed run. The ZIP includes all raw attempts and logs. Source files and pretrained weights
are kept separately. Keep the recorded source commit and any uncommitted changes
alongside the archive.

Environment metadata includes installed distribution versions and selected CUDA
controls, rather than a complete environment-variable dump. Notebook source
hashing includes computational cell contents and tags, while ignoring outputs,
execution counters and the tagged launch-parameter cell. Configuration and
launch options record parameter values. Changing profile, run ID or resume does
not invalidate computational source identity; changing other code does.

The direct dependency versions were checked in the local CPU test environment.
Torch 2.8.0/CUDA 12.6 and Triton 3.4.0 follow the existing A100 matrix runtime;
the combined full-model environment still needs the A100 smoke check. Dependency
changes require a new prepared run.

## INT4 model acceptance

The INT4 worker first checks six small FP16 weight matrices on the selected
A100: zeros, rounding ties, small values, aligned dimensions and padding.
Packed INT8 weights and FP16 scales must match `quantize_ref` bitwise.
Twelve BF16 matmuls (M=1 and M=17) are compared with the dequantized reference
using the existing matrix benchmark tolerances, atol=0.01 and rtol=0.01.
These are acceptance checks, separate from the required full matrix benchmarks.
The worker writes `backend_check.json`, including diagnostics on a kernel failure,
before loading pretrained model weights.

The same pinned BF16 checkpoint is then converted in-place using
`backend="triton", quantize_lm_head=True`. Source weights are explicitly
converted to FP16 for the quantizer. The adapter verifies every original Linear
was replaced, including lm_head (113 layers for the pinned 1B architecture).
It checks the packed format, buffer dtypes, shapes, positive finite scales,
and the absence of dense Linear weights. The original BF16 embedding is retained;
lm_head receives a separate INT4 copy. The converted model is not cast to BF16
again, preserving FP16 scales.

`conversion.json` records replaced layer names, the original dense inventory,
payload/scales sizes and unique model storage before/after conversion. Linear
compression includes metadata and padding; it is separate from total model
storage and measured peak VRAM. A tied BF16 embedding remains part of model memory.
The conversion hash is included in both speed and PPL protocols and checked
when resuming or exporting completed results.

Quantization and acceptance are outside forward timing. After preparation,
both model workers release unused allocator cache once, before forward checks
and warmup. Timing repeats do not clear the cache. Resuming INT4 rechecks the
backend and reconstructs the model; a matching completed speed report can then
be reused while PPL continues.

There is no automatic reference fallback for model measurements. CPU tests
exercise the unchanged integration with explicit test substitutes for GPU
operations; they do not establish Triton correctness or A100 performance.
The combined A100 environment and pretrained 1B model still require a smoke run.

The matrix stage retains the original benchmark and its PyTorch reference
weight preparation, labelled `quantizer_implementation=pytorch_reference`.
The native Triton quantizer is exercised by INT4 acceptance and model conversion;
matrix timings measure the existing fused matmul rather than quantization.

Model matmul uses the native default launch configuration unless
`W4A16_TUNING_FILE` is set before preparing the run. The path and file SHA-256
are recorded in environment identity; changing the file requires a new run.
The native selector uses compatible report entries and falls back to defaults
for other shapes or environments. A report produced later within the same
prepared run is not automatically applied to the model.

## A100 notebook

Open `notebooks/a100_run.ipynb` from the repository checkout and run cells in
order. Set the profile, run ID and optional resume flag in its parameter cell.
It calls the same CLI and creates a timestamped ZIP for return. Installation
is disabled by default; enabling it targets Linux/Python 3.12. Colab download
is optional. The source notebook is stored without outputs.

Local validation executed every notebook cell in data-only offline CPU mode
using the pinned cached WikiText-2. GPU stages, model weights and CUDA timings
were not executed by that check. The full profile and final BF16/INT4 comparison
must be run on the same A100.

## Matrix board energy

Both smoke and full profiles enable the energy stage. Selecting only energy
automatically adds matrices as its dependency; a failed matrix stage blocks
energy while independent model stages can continue.

```bash
python -B -m experiments.run execute --run-dir results/a100-smoke-01 --resume --stages energy
```

The adapter reuses NVML counter, CUDA graph capture and paired-window measurement
from `benchmarks.energy`, without modifying the original benchmark. It uses
exactly the completed matrix plan and its verified INT4 configurations:
smoke M=1/N=47/K=129, full all five weight shapes at M=128/512/2048.
GPU UUID, CUDA device, runtime, matrix report identity, seed and configuration
are checked. Weights and inputs are regenerated in the same seeded order as
matrices, using the explicitly labelled PyTorch reference weight preparation.
A fresh correctness check uses the original matrix tolerances before energy
measurement. Quantization, correctness checks, JIT, capture and calibration are
outside measured windows.

Measurements use the cumulative NVML board-energy counter, alternating BF16/INT4
order across repeats and cases. Default windows are two seconds, with three
paired repeats per case. Idle telemetry is recorded before and after the cases.
Energy values include idle draw and other activity on the same board; they are
not process, system or full-model energy, and idle energy is not subtracted.
Use an otherwise idle A100. NVML requires Linux and a matching board UUID;
missing counters or a non-advancing counter cause a recorded failed stage.

The worker saves `energy.json` incrementally after completed cases, retaining
the active case and error on failure. Resuming a failed energy attempt preserves
its files and starts a fresh measurement attempt; a completed attempt is reused.
Summary export validates raw counter deltas, durations, operation counts,
measurement order, medians and ratios. It writes:

- `summary/matrix_energy.csv`: median board joules/GEMM, watts and wall ms/GEMM.
- `summary/energy_windows.csv`: individual paired windows and raw mJ counters.
- `summary/matrix_energy.png`: gross board mJ/GEMM for BF16 and INT4.
- The result archive includes raw energy attempts, logs and file checksums.

Local CPU tests check adapter dispatch, result validation, failure handling and
export using explicit substitutes for CUDA/NVML. Actual board-energy measurements
require the A100 run.

## Source distribution

```bash
python -B -m experiments.run bundle --output /path/outside/checkout/a100-source.zip
```

The source archive contains tracked and nonignored untracked project source files
and SOURCE.json with base commit, source fingerprint and file checksums. Git
history, environments, caches and generated run directories are excluded.
The command rejects unexpected source entries and never overwrites an archive.
A distribution preserves the exact source snapshot, including uncommitted files.
Create a new source archive after changing code. Result archives are separate.
