# syntax=docker/dockerfile:1
FROM nvidia/cuda:12.6.3-base-ubuntu24.04@sha256:c87e78933f4c16e3272123bf2f75537306596d0fbaa395a29696a22786e5ee0e

ARG DEBIAN_FRONTEND=noninteractive
ARG SOURCE_COMMIT=""

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    HF_HOME=/cache/huggingface \
    TRITON_CACHE_DIR=/cache/triton \
    MPLCONFIGDIR=/cache/matplotlib \
    XDG_CACHE_HOME=/cache \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates python3.12 python3.12-venv python3.12-dev build-essential libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && python3.12 -m venv /opt/venv

COPY requirements-a100.txt requirements-experiments.txt /tmp/requirements/
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install -r /tmp/requirements/requirements-a100.txt \
    && python -m pip check

WORKDIR /app
COPY . /app/
RUN python -B -m experiments.bundle --image-manifest /app --commit "$SOURCE_COMMIT" \
    && mkdir -p /app/results /outputs /cache/huggingface /cache/triton /cache/matplotlib

LABEL org.opencontainers.image.title="W4A16 experiments" \
      org.opencontainers.image.description="Llama BF16 and native Triton INT4 experiments" \
      org.opencontainers.image.revision="$SOURCE_COMMIT"

ENTRYPOINT ["python", "-B", "-m", "experiments.run"]
CMD ["--help"]
