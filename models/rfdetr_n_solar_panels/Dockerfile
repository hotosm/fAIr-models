# One fair-solar release for every stage: training, the ONNX export and serving must share the library's
# preprocessing and decoding. FAIR_SOLAR_REF is a tag of the library repository.
ARG FAIR_SOLAR_REF=v0.1.0
ARG FAIR_PY_OPS_VERSION=0.6.0

# Builder stage: training + batch dependencies.
# CUDA torch wheels bundle the runtime, so the image fine-tunes on GPU nodes (the driver comes from the device
# plugin) and falls back to CPU in CI.
FROM ghcr.io/astral-sh/uv:0.11.8-python3.13-trixie-slim AS builder
ENV UV_SYSTEM_PYTHON=1 UV_LINK_MODE=copy
ARG FAIR_PY_OPS_VERSION

# git is for uv's fair-solar checkout; it stays in the builder stages.
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates git \
    && rm -rf /var/lib/apt/lists/*

# fair-solar[train] pins torch and torchvision with ==; these are the CUDA builds of those pins.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install \
    --extra-index-url https://download.pytorch.org/whl/cu126 \
    --index-strategy unsafe-best-match \
    torch==2.14.1 torchvision==0.29.1
# rfdetr[train] pins the pre-release torch-hungarian==0.1.0rc0; uv accepts a pre-release only when a direct
# requirement names it explicitly, so it is repeated here. FAIR_SOLAR_REF is declared here so a ref change keeps
# the cached apt and torch layers.
ARG FAIR_SOLAR_REF
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --no-sources \
    "fair-solar[train] @ git+https://github.com/OmdenaAI/HOTOSM-fAIr-Solar-Panels@${FAIR_SOLAR_REF}" \
    torch-hungarian==0.1.0rc0 \
    onnxruntime==1.28.0 \
    "fair-py-ops[k8s,serve]==${FAIR_PY_OPS_VERSION}"

# Runtime stage: minimal training/batch image.
FROM python:3.13.13-slim-trixie AS runtime
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libexpat1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /usr/local/lib/python3.13/site-packages /usr/local/lib/python3.13/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

COPY models/rfdetr_n_solar_panels models/rfdetr_n_solar_panels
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
# fair-solar without extras is its serving core: numpy and rasterio.
FROM ghcr.io/astral-sh/uv:0.11.8-trixie-slim AS inference-builder
ENV UV_PYTHON_INSTALL_DIR=/python UV_PYTHON_PREFERENCE=only-managed
ARG FAIR_PY_OPS_VERSION
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates git \
    && rm -rf /var/lib/apt/lists/*
RUN uv python install 3.13
WORKDIR /app
ARG FAIR_SOLAR_REF
RUN --mount=type=cache,target=/python/.cache/uv \
    uv venv && uv pip install --no-sources \
    "fair-py-ops[serve]==${FAIR_PY_OPS_VERSION}" \
    onnxruntime==1.28.0 \
    numpy==2.5.5 \
    rasterio==1.4.3 \
    "fair-solar @ git+https://github.com/OmdenaAI/HOTOSM-fAIr-Solar-Panels@${FAIR_SOLAR_REF}"
COPY models/rfdetr_n_solar_panels/predict.py /app/models/rfdetr_n_solar_panels/predict.py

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
