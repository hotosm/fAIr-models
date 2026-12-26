ARG FAIR_PY_OPS_VERSION=0.8.3
# Model code: the ss-hot package of the Omdena seagrass team, pinned to a commit.
ARG SS_HOT_REPO=https://github.com/OmdenaAI/HOTOSM-fAIr-Seagrass.git
ARG SS_HOT_REF=929642a4b0138e1ce8f76ab5914350a3c718dc17

# Builder stage: training and batch dependencies (torch from PyPI is the CUDA build on linux/amd64).
FROM ghcr.io/astral-sh/uv:0.11.8-python3.13-trixie-slim AS builder
ENV UV_SYSTEM_PYTHON=1 UV_LINK_MODE=copy
ARG FAIR_PY_OPS_VERSION
ARG SS_HOT_REPO
ARG SS_HOT_REF
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --no-sources \
    "fair-py-ops[k8s,serve]==${FAIR_PY_OPS_VERSION}" \
    "ss-hot[train] @ git+${SS_HOT_REPO}@${SS_HOT_REF}" \
    torch==2.15.0 \
    timm==1.0.32 \
    onnx==1.22.0 \
    numpy==2.4.2 \
    pillow==12.1.1 \
    pyproj==3.7.2 \
    rasterio==1.5.1

# Runtime stage: training and batch inference image.
FROM python:3.13.13-slim-trixie AS runtime
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libexpat1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /usr/local/lib/python3.13/site-packages /usr/local/lib/python3.13/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

COPY models/seagrass_convnextv2_upernet models/seagrass_convnextv2_upernet
COPY models/conftest.py models/conftest.py
COPY models/test_integration.py models/test_integration.py

ENTRYPOINT ["/usr/local/bin/python"]

# Test stage: pytest extras for CI.
FROM runtime AS test
ARG FAIR_PY_OPS_VERSION
COPY --from=ghcr.io/astral-sh/uv:0.11.8 /uv /usr/local/bin/uv
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system "fair-py-ops[test]==${FAIR_PY_OPS_VERSION}"

# Inference builder: CPU serving venv for the distroless stage (ss-hot without its train extra: no torch, no timm).
FROM ghcr.io/astral-sh/uv:0.11.8-trixie-slim AS inference-builder
ENV UV_PYTHON_INSTALL_DIR=/python UV_PYTHON_PREFERENCE=only-managed
ARG FAIR_PY_OPS_VERSION
ARG SS_HOT_REPO
ARG SS_HOT_REF
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*
RUN uv python install 3.13
WORKDIR /app
RUN --mount=type=cache,target=/python/.cache/uv \
    uv venv && uv pip install --no-sources \
    "fair-py-ops[serve]==${FAIR_PY_OPS_VERSION}" \
    "ss-hot @ git+${SS_HOT_REPO}@${SS_HOT_REF}" \
    onnxruntime==1.28.0 \
    numpy==2.4.2 \
    pillow==12.1.1 \
    pyproj==3.7.2 \
    rasterio==1.5.1
COPY models/__init__.py /app/models/__init__.py
COPY models/seagrass_convnextv2_upernet/__init__.py models/seagrass_convnextv2_upernet/predict.py \
    /app/models/seagrass_convnextv2_upernet/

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
