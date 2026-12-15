# syntax=docker/dockerfile:1.7
#
# gpu: CUDA 13 runtime matching the PyPI torch 2.15 wheels (cu13); the default (last) stage.
# cpu: CPU-only torch for laptops and CI. It trains real models, slowly.
# Both run as the unprivileged user 10001.

FROM python:3.13.17-slim-trixie@sha256:d98cc29d3266e535dd9da1099688d9cb3ca4753813571e071763d17725460962 AS cpu
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/home/grad/.cache/huggingface \
    HF_HUB_DISABLE_PROGRESS_BARS=1
RUN useradd --create-home --uid 10001 grad \
    && install -d -o 10001 -g 10001 /home/grad/.cache/huggingface
WORKDIR /app
COPY requirements-cpu.lock requirements-mps.lock ./
RUN pip install --no-cache-dir --require-hashes --no-deps -r requirements-cpu.lock
COPY pyproject.toml README.md ./
COPY grad_trainer ./grad_trainer
RUN pip install --no-cache-dir --no-deps .
USER 10001:10001
# Dataset jobs read Parquet in place over presigned URLs (DuckDB httpfs, pinned to the
# duckdb version); without it they download the files instead.
RUN python -c "import duckdb; duckdb.connect().install_extension('httpfs')"
CMD ["grad-trainer"]

FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016 AS rocm
ENV GRAD_TRAINER_DEVICE=rocm GRAD_WORKER_KINDS=train,trainer PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/home/grad/.cache/huggingface \
    HF_HUB_DISABLE_PROGRESS_BARS=1
RUN useradd --create-home --uid 10001 grad \
    && install -d -o 10001 -g 10001 /home/grad/.cache/huggingface
WORKDIR /app
COPY requirements-rocm.lock ./
RUN pip install --no-cache-dir --require-hashes --no-deps -r requirements-rocm.lock
RUN apt-get update -qq && apt-get install -y --no-install-recommends libatomic1 libnuma1 libdrm2 libgomp1 && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml README.md ./
COPY grad_trainer ./grad_trainer
RUN pip install --no-cache-dir --no-deps .
USER 10001:10001
RUN python -c "import torch, grad_trainer.worker, transformers, peft; assert torch.version.hip"
CMD ["grad-trainer"]

FROM nvidia/cuda:13.4.3-runtime-ubuntu24.04@sha256:f58bd7a0701fae3a2160f22e1d451b77b349bd9ef83dad76f5529aa413c149a8 AS gpu
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH=/opt/venv/bin:$PATH \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    HF_HOME=/home/grad/.cache/huggingface \
    TRITON_CACHE_DIR=/home/grad/.cache/huggingface/triton \
    GRAD_VLLM_PYTHON=/opt/vllm-venv/bin/python \
    VLLM_CACHE_ROOT=/home/grad/.cache/vllm \
    FLASHINFER_WORKSPACE_DIR=/home/grad/.cache/flashinfer \
    VLLM_NO_USAGE_STATS=1 \
    DO_NOT_TRACK=1 \
    HF_HUB_DISABLE_PROGRESS_BARS=1
# gcc/g++ and the Python headers: Triton compiles fla-core's kernels (Qwen3.5+) and vLLM/FlashInfer
# JIT kernels at first use; caches sit in /home/grad/.cache (persisted on the hf-cache volume).
# vLLM lives in /opt/vllm-venv (Path 2) because vllm==0.34.0 pins torch==2.14.0, transformers<5.23,
# numpy<2.5 and pulls tilelang, which conflicts with fla-core==0.6.0 on Qwen3.5+.
RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-venv python3-dev gcc g++ libc6-dev ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv /opt/venv \
    && python3 -m venv /opt/vllm-venv \
    && useradd --create-home --uid 10001 grad \
    && install -d -o 10001 -g 10001 /home/grad/.cache/huggingface /home/grad/.cache/vllm /home/grad/.cache/flashinfer
WORKDIR /app
COPY requirements-gpu.lock ./
RUN pip install --no-cache-dir --require-hashes --no-deps -r requirements-gpu.lock
COPY requirements-vllm.lock ./
RUN /opt/vllm-venv/bin/pip install --no-cache-dir --require-hashes --no-deps -r requirements-vllm.lock
COPY pyproject.toml README.md ./
COPY grad_trainer ./grad_trainer
RUN pip install --no-cache-dir --no-deps .
USER 10001:10001
# Dataset jobs read Parquet in place over presigned URLs (DuckDB httpfs, pinned to the
# duckdb version); without it they download the files instead.
RUN python -c "import duckdb; duckdb.connect().install_extension('httpfs')"
CMD ["grad-trainer"]
