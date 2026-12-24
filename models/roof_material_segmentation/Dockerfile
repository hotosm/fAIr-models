ARG FAIR_PY_OPS_VERSION=0.8.2
ARG DINOV3_REF=6876159a11b4df116f30f667f8c9888617df0751

# build-essential is for psutil 5.9.8 (via zenml), which has no arm64 wheel and compiles from source on arm64 builds.
FROM ghcr.io/astral-sh/uv:0.11.8-python3.13-trixie-slim AS builder
ENV UV_SYSTEM_PYTHON=1 UV_LINK_MODE=copy

RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

ARG FAIR_PY_OPS_VERSION
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --no-sources \
    torch==2.14.0 \
    torchvision==0.29.2 \
    terratorch==1.2.14 \
    onnx==1.23.2 \
    onnxscript==0.7.2 \
    onnxruntime==1.28.0 \
    rasterio==1.4.4 \
    geopandas==1.2.1 \
    shapely==2.1.2 \
    scipy==1.18.1 \
    affine==2.4.0 \
    "fair-py-ops[k8s,serve]==${FAIR_PY_OPS_VERSION}"

# terratorch loads the DINOv3 code with torch.hub; bake a pinned copy so no pod downloads it.
ARG DINOV3_REF
ADD https://github.com/facebookresearch/dinov3/archive/${DINOV3_REF}.tar.gz /tmp/dinov3.tar.gz
RUN mkdir -p /opt/torch/hub/facebookresearch_dinov3_main \
    && tar -xzf /tmp/dinov3.tar.gz --strip-components=1 -C /opt/torch/hub/facebookresearch_dinov3_main

FROM python:3.13.13-slim-trixie AS runtime
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libexpat1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /usr/local/lib/python3.13/site-packages /usr/local/lib/python3.13/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin
COPY --from=builder /opt/torch /opt/torch

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TORCH_HOME=/opt/torch

COPY models/roof_material_segmentation models/roof_material_segmentation
COPY models/conftest.py models/conftest.py
COPY models/test_integration.py models/test_integration.py

ENTRYPOINT ["/usr/local/bin/python"]

FROM runtime AS test
COPY --from=ghcr.io/astral-sh/uv:0.11.8 /uv /usr/local/bin/uv
ARG FAIR_PY_OPS_VERSION
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system "fair-py-ops[test]==${FAIR_PY_OPS_VERSION}"

# The inference path needs no torch.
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
    geopandas==1.2.1 \
    shapely==2.1.2 \
    scipy==1.18.1 \
    affine==2.4.0
COPY models/__init__.py /app/models/__init__.py
COPY models/roof_material_segmentation/__init__.py models/roof_material_segmentation/predict.py \
    models/roof_material_segmentation/data.py models/roof_material_segmentation/vectorize.py \
    models/roof_material_segmentation/LICENSE-DINOv3.md /app/models/roof_material_segmentation/

FROM gcr.io/distroless/python3-debian12:nonroot AS inference
WORKDIR /app
COPY --from=inference-builder /python /python
COPY --from=inference-builder /app/.venv /app/.venv
COPY --from=inference-builder /app/models /app/models
ENV PATH="/app/.venv/bin:$PATH" PYTHONPATH=/app
EXPOSE 8080
ENTRYPOINT ["/app/.venv/bin/python", "-m", "uvicorn"]
CMD ["fair.serve.base:create_app", "--factory", "--host", "0.0.0.0", "--port", "8080"]
