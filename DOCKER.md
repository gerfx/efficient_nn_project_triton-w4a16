# Docker execution

The image packages the existing CLI with Linux/Python 3.12, Torch 2.8.0+cu126,
Triton 3.4.0 and the pinned model/data dependencies. CUDA base image is pinned by
digest. Build tools and Python headers support Triton launcher compilation.
Model weights, Hugging Face caches, Git history and generated runs are excluded.

## Build on Docker Desktop or Linux

Use Linux containers and the linux/amd64 platform:

```bash
docker build --platform linux/amd64 -t w4a16:a100 .
```

The build downloads the CUDA-enabled Python packages and can require several GB
of disk space. It does not execute GPU kernels or download pretrained weights.

SOURCE.json is generated inside the image from the copied source files.
When an existing source distribution contains SOURCE.json, its provenance is
preserved. For a build from a checkout, --build-arg SOURCE_COMMIT=<full-git-sha>
optionally records the base revision. Without it, commit is null and exact file
hashes identify the source; a clean Git revision is not claimed.

## Local checks without a GPU

```bash
docker run --rm w4a16:a100 --help
docker run --rm w4a16:a100 check --config configs/smoke.json --stages data --no-plots
docker run --rm --entrypoint python w4a16:a100 -B -m unittest discover -s tests -p "test_experiment*.py" -q
```

These check the packaged CLI, imports and CPU test paths. They do not establish
A100 kernel correctness, speed or board-energy access.

## A100 host requirements

The GPU host needs Docker, a compatible NVIDIA driver and NVIDIA Container
Toolkit configured for Docker. The image uses compute,utility driver capabilities
for CUDA, nvidia-smi and NVML. No privileged container is required.

- [Docker GPU access](https://docs.docker.com/engine/containers/gpu/)
- [NVIDIA driver capabilities](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/docker-specialized.html)

Check device and NVML access before smoke:

```bash
docker run --rm --gpus all w4a16:a100 check --config configs/smoke.json --gpu
```

## Persist cache and experiment results

Mount separate host directories at /cache and /outputs. Keep the image source
at /app unchanged. Always pass --output-root /outputs to a launch whose results
must survive --rm. The examples below use Linux host paths.

```bash
mkdir -p results/docker "$HOME/.cache/w4a16"

docker run --rm --gpus all \
  --mount "type=bind,source=$PWD/results/docker,target=/outputs" \
  --mount "type=bind,source=$HOME/.cache/w4a16,target=/cache" \
  w4a16:a100 launch --config configs/smoke.json \
  --run-id a100-smoke-01 --output-root /outputs

docker run --rm --gpus all \
  --mount "type=bind,source=$PWD/results/docker,target=/outputs" \
  --mount "type=bind,source=$HOME/.cache/w4a16,target=/cache" \
  w4a16:a100 launch --config configs/full.json \
  --run-id a100-full-01 --output-root /outputs \
  --smoke-run /outputs/a100-smoke-01
```

Use the same image, mounts, GPU and environment for both runs. Add --resume with
the same run ID to continue. The host results/docker directory receives run
directories and ZIP archives. Images run as root by default; on Linux, adding
--user "$(id -u):$(id -g)" uses host ownership when both mounted directories are
writable by that user.

For PowerShell, create the output/cache directories first and pass absolute
Windows source paths in --mount. Do not mount the checkout over /app.
Environment differences between a native run and a container run are recorded;
do not mix them into one baseline/INT4 comparison. Full GPU container launch
requires a completed container smoke run.

Docker is an additional reproduction path. Existing native experiments can
continue independently. A short A100 container smoke is sufficient to check GPU
integration; repeating all final measurements in Docker is optional.

## Transfer without a registry

The repository contains everything needed to build the same application image.
Alternatively, transfer a locally built image as a tar archive:

```bash
docker save -o w4a16-a100.tar w4a16:a100
docker load -i w4a16-a100.tar
```

The image archive is large and should be stored outside the repository. No image
publication is required. After changing code, rebuild the image and use new run
IDs. Source snapshots and prepared runs identify their exact versions.
