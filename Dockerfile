# syntax=docker/dockerfile:1
#
# Unofficial, self-maintained Docker image for FreeToken — FlashML's "edge-native
# Mixture-of-Experts (MoE) serving engine" for local LLM inference.
# Upstream: https://github.com/FlashML-org/FreeToken
# Maintainer: yoolen  ·  Docker Hub: yoolen/freetoken
#
# TRUST MODEL
#   Built ONLY from FreeToken's OFFICIAL GitHub release wheels, at pinned versions,
#   from URLs verified to resolve before each build. The install mirrors upstream's
#   own install.sh:
#     - a fresh uv virtualenv on Python 3.12 (matches the cp312 wheel tag)
#     - torch 2.14 (the cu130 build) via the PyTorch cu130 index
#     - flashinfer-python / -cubin / -jit-cache pinned together to one version
#     - the prebuilt freetoken kernel-cache wheel
#   No CUDA toolkit and no nvidia/cuda base image: FreeToken compiles its kernels at
#   runtime via NVRTC from pip, and FlashInfer ships prebuilt cubin + jit-cache wheels.
#   (Caveat: the MoE offload kernels are Triton-based and Triton compiles a host C helper
#    at runtime, so a C compiler (build-essential, see apt-get below) is still required.)
#   The NVIDIA driver is supplied by the host at runtime (nvidia container runtime).
#
# USAGE
#   docker run --gpus all \
#     -e FREETOKEN_MODEL=/models/Qwen4-35B-A3B \
#     -v /path/to/models:/models \
#     -p 1919:1919 \
#     yoolen/freetoken:v0.2.5
#   Then point any OpenAI/Anthropic client at http://<host>:1919/v1
#
# Rebuilt automatically when FlashML publishes a new FreeToken release —
# see .github/workflows/build.yml.

FROM python:3.12-slim

# Pinned FreeToken version + the flashinfer version its [accel] extra expects.
# CI overrides FT_VERSION per release; the defaults are the latest verified build.
ARG FT_VERSION=0.2.5
ARG FLASHINFER_VERSION=0.6.18.post1
ARG PYTHON_TAG=cp312

ENV FT_VERSION=${FT_VERSION} \
    FLASHINFER_VERSION=${FLASHINFER_VERSION} \
    PYTHON_TAG=${PYTHON_TAG} \
    FT_HOME=/opt/freetoken

# libgomp1: OpenMP runtime torch needs. curl: the healthcheck. ca-certificates: HTTPS.
# build-essential: host C compiler (gcc). FreeToken's MoE expert-offload kernels are
#   Triton-based, and Triton compiles a C helper (CudaUtils) at runtime. slim ships no
#   compiler, so MoE models died at startup ("Failed to find C compiler"); dense models
#   never hit this path. Do not remove: Triton needs it on first kernel launch.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl ca-certificates build-essential \
    && rm -rf /var/lib/apt/lists/*

# uv — the fast resolver upstream's install.sh uses to lay down the venv.
RUN pip install --no-cache-dir uv

# Install FreeToken (+accel), the flashinfer trio, and the kernel-cache wheel into a
# fresh managed venv. Mirrors install.sh: --index-strategy unsafe-best-match plus the
# cu130 / flashinfer extra indexes. Wheel URLs are built from FT_VERSION.
RUN set -eux; \
    RT_WHL="https://github.com/FlashML-org/FreeToken/releases/download/v${FT_VERSION}/freetoken-${FT_VERSION}-${PYTHON_TAG}-${PYTHON_TAG}-manylinux_2_27_x86_64.whl"; \
    KC_WHL="https://github.com/FlashML-org/FreeToken/releases/download/v${FT_VERSION}/freetoken_kernel_cache-${FT_VERSION}%2Bcu130-py3-none-linux_x86_64.whl"; \
    VENV="${FT_HOME}/venv"; \
    uv venv "$VENV" --python 3.12 --clear; \
    uv pip install --python "$VENV" \
        "${RT_WHL}[accel]" \
        "flashinfer-python==${FLASHINFER_VERSION}" \
        "flashinfer-cubin==${FLASHINFER_VERSION}" \
        "flashinfer-jit-cache==${FLASHINFER_VERSION}" \
        "${KC_WHL}" \
        --index-strategy unsafe-best-match \
        --extra-index-url https://download.pytorch.org/whl/cu130 \
        --extra-index-url https://flashinfer.ai/whl \
        --extra-index-url https://flashinfer.ai/whl/cu130; \
    test -x "${VENV}/bin/ft"

# Put the venv's binaries (ft, ...) on PATH.
ENV PATH="/opt/freetoken/venv/bin:${PATH}"

COPY entrypoint.sh /usr/local/bin/freetoken-entrypoint
RUN chmod +x /usr/local/bin/freetoken-entrypoint

# FreeToken serves the OpenAI + Anthropic APIs on 1919 by default.
EXPOSE 1919

# /health requires no auth and reports load progress. Generous start period because a
# large MoE checkpoint can take several minutes to load before it is ready to serve.
HEALTHCHECK --interval=30s --timeout=5s --start-period=300s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${FREETOKEN_PORT:-1919}/health" || exit 1

ENTRYPOINT ["/usr/local/bin/freetoken-entrypoint"]
