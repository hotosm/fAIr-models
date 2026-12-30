ARG FAIR_PY_OPS_VERSION=0.6.0

# Builder stage: training + batch dependencies.
# build-essential is for psutil (via zenml), which has no arm64 wheel and compiles from source on arm64 builds.
FROM ghcr.io/astral-sh/uv:0.11.8-python3.13-trixie-slim AS builder
ENV UV_SYSTEM_PYTHON=1 UV_LINK_MODE=copy

RUN apt-get update && apt-get install -y --no-install-recommends build-essential git \
    && rm -rf /var/lib/apt/lists/*

ARG DINOV3_REF=6876159a11b4df116f30f667f8c9888617df0751
ARG FAIR_PY_OPS_VERSION
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --no-sources \
    torch==2.14.1 \
    onnx==1.23.2 \
    onnxruntime==1.28.0 \
    rasterio==1.4.4 \
    shapely==2.1.2 \
    affine==2.4.0 \
    scipy==1.16.3 \
    "fair-py-ops[k8s,serve]==${FAIR_PY_OPS_VERSION}" \
    && uv pip install "dinov3 @ git+https://github.com/facebookresearch/dinov3@${DINOV3_REF}"

FROM python:3.13.13-slim-trixie AS runtime
WORKDIR /app

# Triton JIT-compiles a small CUDA helper C extension on first GPU use, so the
# training runtime needs a C/C++ compiler and libc headers even though the
# builder stage had them.
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ libc6-dev libexpat1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /usr/local/lib/python3.13/site-packages /usr/local/lib/python3.13/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

COPY models/__init__.py models/__init__.py
COPY models/dinov3_vits16_natural_water models/dinov3_vits16_natural_water
COPY models/conftest.py models/conftest.py
COPY models/test_integration.py models/test_integration.py

ENTRYPOINT ["/usr/local/bin/python"]

# Test stage: pytest extras for CI.
FROM runtime AS test
COPY --from=ghcr.io/astral-sh/uv:0.11.8 /uv /usr/local/bin/uv
ARG FAIR_PY_OPS_VERSION
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system "fair-py-ops[test]==${FAIR_PY_OPS_VERSION}"

# Inference builder: distroless-ready venv. The inference path (predict -> data) needs no torch.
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
    shapely==2.1.2 \
    affine==2.4.0 \
    scipy==1.16.3
COPY models/__init__.py /app/models/__init__.py
COPY models/dinov3_vits16_natural_water/__init__.py /app/models/dinov3_vits16_natural_water/__init__.py
COPY models/dinov3_vits16_natural_water/predict.py /app/models/dinov3_vits16_natural_water/predict.py
COPY models/dinov3_vits16_natural_water/data.py /app/models/dinov3_vits16_natural_water/data.py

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
