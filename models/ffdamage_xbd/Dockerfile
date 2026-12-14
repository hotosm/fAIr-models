ARG FAIR_PY_OPS_VERSION=0.3.41

# Builder stage: training + batch dependencies (GPU torch; the wheels bundle the CUDA runtime, CPU fallback in CI).
FROM ghcr.io/astral-sh/uv:0.11.8-python3.13-trixie-slim AS builder
ENV UV_SYSTEM_PYTHON=1 UV_LINK_MODE=copy
ARG FAIR_PY_OPS_VERSION
# Model code: the ffdamage package, pinned to a release tag.
ARG FFDAMAGE_REPO=https://github.com/MikyLanfra/ffdamage.git
ARG FFDAMAGE_REF=v0.1.1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential libgdal-dev git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# torch pinned to the version the ffdamage + adapter step tests passed with (2.9.1, cu126 wheels).
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install \
    --extra-index-url https://download.pytorch.org/whl/cu126 \
    --index-strategy unsafe-best-match \
    "torch==2.9.1"
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install \
    onnx==1.23.2 \
    transformers==4.56.2 \
    "ffdamage[train,export] @ git+${FFDAMAGE_REPO}@${FFDAMAGE_REF}" \
    "fair-py-ops[k8s,serve]==${FAIR_PY_OPS_VERSION}"

# Runtime stage: minimal training/batch image.
FROM python:3.13.13-slim-trixie AS runtime
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libexpat1 libgdal36 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /usr/local/lib/python3.13/site-packages /usr/local/lib/python3.13/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

COPY models/ffdamage_xbd models/ffdamage_xbd
COPY models/conftest.py models/conftest.py
COPY models/test_integration.py models/test_integration.py

ENTRYPOINT ["/usr/local/bin/python"]

# Test stage: pytest extras for CI.
FROM runtime AS test
ARG FAIR_PY_OPS_VERSION
COPY --from=ghcr.io/astral-sh/uv:0.11.8 /uv /usr/local/bin/uv
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system "fair-py-ops[test]==${FAIR_PY_OPS_VERSION}"

# Inference builder: distroless-ready CPU venv (ONNX serving, no torch).
FROM ghcr.io/astral-sh/uv:0.11.8-trixie-slim AS inference-builder
ENV UV_PYTHON_INSTALL_DIR=/python UV_PYTHON_PREFERENCE=only-managed
ARG FAIR_PY_OPS_VERSION
ARG FFDAMAGE_REPO=https://github.com/MikyLanfra/ffdamage.git
ARG FFDAMAGE_REF=v0.1.1
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*
RUN uv python install 3.13
WORKDIR /app
RUN --mount=type=cache,target=/python/.cache/uv \
    uv venv && uv pip install \
    "fair-py-ops[serve]==${FAIR_PY_OPS_VERSION}" \
    onnxruntime==1.28.0 \
    "ffdamage[serve] @ git+${FFDAMAGE_REPO}@${FFDAMAGE_REF}"
COPY models/ffdamage_xbd/predict.py /app/models/ffdamage_xbd/predict.py

# Inference stage: distroless live-serving runtime.
FROM gcr.io/distroless/python3-debian12:nonroot AS inference
WORKDIR /app
COPY --from=inference-builder /python /python
COPY --from=inference-builder /app/.venv /app/.venv
COPY --from=inference-builder /app/models /app/models
ENV PATH="/app/.venv/bin:$PATH" PYTHONPATH=/app
EXPOSE 8080
ENTRYPOINT ["/app/.venv/bin/python", "-m", "uvicorn"]
CMD ["fair.serve.base:create_app", "--factory", "--host", "0.0.0.0", "--port", "8080"]
