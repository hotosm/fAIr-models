ARG FAIR_PY_OPS_VERSION=0.3.41

# Builder stage: training + batch dependencies.
# build-essential is for psutil 5.9.8 (via zenml), which has no arm64 wheel and compiles from source on arm64 builds.
FROM ghcr.io/astral-sh/uv:0.11.8-python3.13-trixie-slim AS builder
ENV UV_SYSTEM_PYTHON=1 UV_LINK_MODE=copy

RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

ARG FAIR_PY_OPS_VERSION
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --no-sources \
    torch==2.14.1 \
    transformers==5.17.0 \
    onnx==1.23.2 \
    onnxruntime==1.28.0 \
    rasterio==1.4.4 \
    opencv-python-headless==5.0.0.93 \
    shapely==2.1.2 \
    affine==2.4.0 \
    optuna==5.1.0 \
    "fair-py-ops[k8s,serve]==${FAIR_PY_OPS_VERSION}"

FROM python:3.13.13-slim-trixie AS runtime
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libexpat1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /usr/local/lib/python3.13/site-packages /usr/local/lib/python3.13/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

COPY models/lundai_convnext_buildings models/lundai_convnext_buildings
COPY models/conftest.py models/conftest.py
COPY models/test_integration.py models/test_integration.py

ENTRYPOINT ["/usr/local/bin/python"]

# Test stage: pytest extras for CI.
FROM runtime AS test
COPY --from=ghcr.io/astral-sh/uv:0.11.8 /uv /usr/local/bin/uv
ARG FAIR_PY_OPS_VERSION
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system "fair-py-ops[test]==${FAIR_PY_OPS_VERSION}"

# Inference builder: distroless-ready venv. The inference path (predict -> data, post, outlines) needs no torch.
FROM ghcr.io/astral-sh/uv:0.11.8-trixie-slim AS inference-builder
ENV UV_PYTHON_INSTALL_DIR=/python UV_PYTHON_PREFERENCE=only-managed
RUN uv python install 3.13
WORKDIR /app
ARG FAIR_PY_OPS_VERSION
RUN --mount=type=cache,target=/python/.cache/uv \
    uv venv && uv pip install --no-sources \
    "fair-py-ops[serve]==${FAIR_PY_OPS_VERSION}" \
    onnxruntime==1.28.0 \
    rasterio==1.4.4 \
    opencv-python-headless==5.0.0.93 \
    shapely==2.1.2 \
    affine==2.4.0
COPY models/__init__.py /app/models/__init__.py
COPY models/lundai_convnext_buildings /app/models/lundai_convnext_buildings
RUN rm -rf /app/models/lundai_convnext_buildings/tests /app/models/lundai_convnext_buildings/scripts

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
