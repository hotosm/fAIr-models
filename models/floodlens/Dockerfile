ARG FAIR_PY_OPS_VERSION=0.8.3
FROM ghcr.io/astral-sh/uv:python3.13-trixie-slim AS builder
ARG FAIR_PY_OPS_VERSION
ENV UV_SYSTEM_PYTHON=1 UV_LINK_MODE=copy
RUN apt-get update && apt-get install -y --no-install-recommends build-essential && rm -rf /var/lib/apt/lists/*
RUN uv pip install "fair-py-ops[k8s,serve]==${FAIR_PY_OPS_VERSION}" \
    numpy==2.5.5 \
    rasterio==1.4.3 \
    onnxruntime==1.28.0 \
    torch==2.16.0 \
    torchvision==0.29.2 \
    segmentation-models-pytorch==0.6.0 \
    onnx==1.24.0 \
    geopandas==1.2.1 \
    pyarrow==26.0.1
FROM python:3.13-slim-trixie AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends libexpat1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY --from=builder /usr/local/lib/python3.13/site-packages /usr/local/lib/python3.13/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin
COPY models/floodlens models/floodlens
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
ENTRYPOINT ["/usr/local/bin/python"]
FROM runtime AS test
ARG FAIR_PY_OPS_VERSION
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
RUN uv pip install --system "fair-py-ops[test]==${FAIR_PY_OPS_VERSION}"
COPY models/conftest.py models/test_integration.py models/
FROM ghcr.io/astral-sh/uv:trixie-slim AS inference-builder
ARG FAIR_PY_OPS_VERSION
ENV UV_PYTHON_INSTALL_DIR=/python UV_PYTHON_PREFERENCE=only-managed UV_LINK_MODE=copy
RUN uv python install 3.13
WORKDIR /app
RUN uv venv && uv pip install "fair-py-ops[serve]==${FAIR_PY_OPS_VERSION}" \
    numpy==2.5.5 \
    rasterio==1.4.3 \
    onnxruntime==1.28.0
COPY models/floodlens/__init__.py models/floodlens/predict.py /app/models/floodlens/
FROM gcr.io/distroless/python3-debian12:nonroot AS inference
WORKDIR /app
COPY --from=inference-builder /python /python
COPY --from=inference-builder /app/.venv /app/.venv
COPY --from=inference-builder /app/models /app/models
ENV PATH="/app/.venv/bin:$PATH" PYTHONPATH=/app
EXPOSE 8080
ENTRYPOINT ["/app/.venv/bin/python","-m","uvicorn"]
CMD ["fair.serve.base:create_app","--factory","--host","0.0.0.0","--port","8080"]
