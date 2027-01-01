ARG FAIR_PY_OPS_VERSION=0.11.0

FROM python:3.12-slim-bookworm AS builder
COPY --from=ghcr.io/astral-sh/uv:0.6.14 /uv /usr/local/bin/uv
ENV UV_SYSTEM_PYTHON=1 UV_LINK_MODE=copy
RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*
ARG FAIR_PY_OPS_VERSION
COPY models/open_ground_unet_resnet34/requirements.txt /tmp/requirements.txt
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install -r /tmp/requirements.txt "fair-py-ops[k8s,serve]==${FAIR_PY_OPS_VERSION}"

FROM python:3.12-slim-bookworm AS runtime
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libexpat1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=builder /usr/local/lib/python3.12/site-packages /usr/local/lib/python3.12/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin
COPY models/open_ground_unet_resnet34 models/open_ground_unet_resnet34
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
ENTRYPOINT ["/usr/local/bin/python"]

FROM runtime AS test
COPY --from=ghcr.io/astral-sh/uv:0.6.14 /uv /usr/local/bin/uv
ARG FAIR_PY_OPS_VERSION
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system "fair-py-ops[test]==${FAIR_PY_OPS_VERSION}"

FROM python:3.12-slim-bookworm AS inference-builder
COPY --from=ghcr.io/astral-sh/uv:0.6.14 /uv /usr/local/bin/uv
ENV UV_PYTHON_INSTALL_DIR=/python UV_PYTHON_PREFERENCE=only-managed
RUN uv python install 3.12
WORKDIR /app
ARG FAIR_PY_OPS_VERSION
RUN --mount=type=cache,target=/python/.cache/uv \
    uv venv && uv pip install "fair-py-ops[serve]==${FAIR_PY_OPS_VERSION}" \
    numpy==2.5.4 onnxruntime==1.28.0 rasterio==1.5.2 scipy==1.18.1 pyproj==3.8.0 shapely==2.2.0
COPY models/open_ground_unet_resnet34/__init__.py models/open_ground_unet_resnet34/predict.py \
    /app/models/open_ground_unet_resnet34/
COPY models/open_ground_unet_resnet34/core/__init__.py models/open_ground_unet_resnet34/core/config.py \
    models/open_ground_unet_resnet34/core/schema.json models/open_ground_unet_resnet34/core/postprocess.py \
    /app/models/open_ground_unet_resnet34/core/

FROM gcr.io/distroless/python3-debian12:nonroot AS inference
WORKDIR /app
COPY --from=inference-builder /python /python
COPY --from=inference-builder /app/.venv /app/.venv
COPY --from=inference-builder /app/models /app/models
ENV PATH="/app/.venv/bin:$PATH" PYTHONPATH=/app
EXPOSE 8080
ENTRYPOINT ["/app/.venv/bin/python", "-m", "uvicorn"]
CMD ["fair.serve.base:create_app", "--factory", "--host", "0.0.0.0", "--port", "8080"]
