# A100 experiment execution

Run from the extracted source directory on Linux with Python 3.12 and an NVIDIA
A100. Initial model and dataset downloads require Internet access and sufficient
disk space. Keep Hugging Face caches outside the source directory. Use an
otherwise idle GPU for timing and board-energy measurements.

Docker users can follow [DOCKER.md](DOCKER.md) instead of installing Python
dependencies on the host. Native and container experiments use the same CLI.

## Install the fixed environment

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-a100.txt
```

The package uses Torch 2.8.0+cu126, Triton 3.4.0 and pinned direct dependencies.
A compatible NVIDIA driver is required. The source archive includes SOURCE.json
with base commit, file hashes and any uncommitted changes, so Git installation
and Git history are not required. Preserve SOURCE.json.

## Short acceptance run

```bash
python -B -m experiments.run launch --config configs/smoke.json --run-id a100-smoke-01
```

This checks dependency versions/imports, A100 native BF16, CUDA build and NVML
board access, then runs data, small matrix timings, BF16 and native INT4 model
forward/PPL, and matrix energy. The INT4 worker checks the actual quantizer and
matmul before loading model weights. All 113 Linear layers, including lm_head,
are converted for the pinned 1B model.

Exit 0 means the selected stages completed. Inspect the printed launch result
and require every configured smoke stage to be complete before full.
Exit 1 is failure, 2 partial results, 130 interruption.

Each prepared invocation attempts to save results/<run-id>-<timestamp>.zip,
including failed preflight reports and experiment logs. If validation or plotting
fails, a separately marked diagnostic ZIP contains raw files and checksums;
its metrics are unvalidated. Return the ZIP for inspection on failure.

## Full measurements after successful smoke

Use the same code, environment and A100, with a new run ID:

```bash
python -B -m experiments.run launch --config configs/full.json --run-id a100-full-01 --smoke-run results/a100-smoke-01
```

The launcher checks the smoke source/environment and completed stage artifacts.
The full profile covers all 15 matrix cases, four WikiText-2 speed windows at
each of 128/512/2048 tokens, full WikiText-2 test PPL at context 2048/stride 1024,
memory and paired matrix energy. Both models run in separate processes.

Matrix weights are prepared by the existing PyTorch reference; model conversion
uses the native Triton quantizer. Matrix timings select verified launch configs.
Model matmul uses its native default config unless W4A16_TUNING_FILE was set
before preparing the run. Do not change that file during a run. Newly generated
matrix configs are not automatically applied to the model.

Energy is gross GPU board energy for matrices, including idle draw and other
board activity. It is not full-model, process or system energy.

## Resume without repeating completed stages

```bash
python -B -m experiments.run launch --config configs/smoke.json --run-id a100-smoke-01 --resume
python -B -m experiments.run launch --config configs/full.json --run-id a100-full-01 --smoke-run results/a100-smoke-01 --resume
```

Do not change source, dependencies, device or configuration between attempts.
Finished stages are reused. Model PPL resumes its checkpoint after reconstructing
the same model; validated completed speed measurements are reused. Failed energy
starts a fresh attempt and retains the previous files. --local-files-only uses
existing pinned caches. --no-plots omits PNG generation. --max-new-ppl-windows N
intentionally stops PPL after N new windows for testing resume.

## Notebook

Open notebooks/a100_run.ipynb and run cells in order. Set REPO to the extracted
directory if necessary. Start with PROFILE="smoke", RUN_ID="a100-smoke-01".
For full use PROFILE="full", RUN_ID="a100-full-01",
SMOKE_RUN=REPO / "results" / "a100-smoke-01". Set RESUME=True to continue.

Launch-parameter cell values are recorded through configuration and launch
options; changing profile/run ID/resume does not change computational source
identity. Other notebook code, Python code and configuration files remain hashed.
Installation is disabled by default. Notebook calls fresh CLI processes and
shows the returned archive even when an experiment fails. AUTO_DOWNLOAD supports
Colab; otherwise use the displayed file link or Files panel.

## Return results

Return the smoke and full ZIP archives. They contain protocol/environment/source
identity, preflight reports, all attempt logs and raw measurements, PPL
checkpoints, available CSV/PNG summaries and file checksums. No model weights or
source checkout are copied into result archives. Save the original source bundle
alongside the results.

Keep the run directory if the runtime is interrupted or storage/archiving fails.
The run ID must be new unless --resume is supplied. Concurrent execution or
export of the same run is blocked by a lock.
