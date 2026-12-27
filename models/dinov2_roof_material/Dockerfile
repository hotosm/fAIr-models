ARG FAIR_PY_OPS_VERSION=0.8.3
# Tag or commit of the fair-rooftop library, for training and serving alike.
# v0.2.1 is commit 4a5f21930979198161c73bc24826e0b07dac746c.
ARG FAIR_ROOFTOP_REF=v0.2.1

# Builder stage: training + batch dependencies.
FROM ghcr.io/astral-sh/uv:0.11.8-python3.13-trixie-slim AS builder
ENV UV_SYSTEM_PYTHON=1 UV_LINK_MODE=copy

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential git \
    && rm -rf /var/lib/apt/lists/*

ARG FAIR_ROOFTOP_REF
ARG FAIR_PY_OPS_VERSION
# --no-sources: the library's own uv settings point torch to the CPU build.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --no-sources \
    "fair-rooftop[train] @ git+https://github.com/OmdenaAI/HOTOSM-fAIr-RoofTop@${FAIR_ROOFTOP_REF}" \
    "fair-py-ops[k8s,serve]==${FAIR_PY_OPS_VERSION}"

FROM python:3.13.13-slim-trixie AS runtime
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libexpat1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /usr/local/lib/python3.13/site-packages /usr/local/lib/python3.13/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

COPY models/dinov2_roof_material models/dinov2_roof_material
COPY models/conftest.py models/conftest.py
COPY models/test_integration.py models/test_integration.py

ENTRYPOINT ["/usr/local/bin/python"]

# Test stage: pytest extras for CI.
FROM runtime AS test
COPY --from=ghcr.io/astral-sh/uv:0.11.8 /uv /usr/local/bin/uv
ARG FAIR_PY_OPS_VERSION
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system "fair-py-ops[test]==${FAIR_PY_OPS_VERSION}"

# Inference builder: distroless-ready venv. The library's base install is its serving core, without torch.
FROM ghcr.io/astral-sh/uv:0.11.8-trixie-slim AS inference-builder
ENV UV_PYTHON_INSTALL_DIR=/python UV_PYTHON_PREFERENCE=only-managed
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*
RUN uv python install 3.13
WORKDIR /app
ARG FAIR_ROOFTOP_REF
ARG FAIR_PY_OPS_VERSION
RUN --mount=type=cache,target=/python/.cache/uv \
    uv venv && uv pip install --no-sources \
    "fair-rooftop @ git+https://github.com/OmdenaAI/HOTOSM-fAIr-RoofTop@${FAIR_ROOFTOP_REF}" \
    "fair-py-ops[serve]==${FAIR_PY_OPS_VERSION}" \
    onnxruntime==1.28.0
COPY models/dinov2_roof_material/predict.py /app/models/dinov2_roof_material/predict.py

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
