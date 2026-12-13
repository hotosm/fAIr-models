# fAIr-models

[![codecov](https://codecov.io/gh/hotosm/fAIr-models/branch/develop/graph/badge.svg)](https://codecov.io/gh/hotosm/fAIr-models)

> [!WARNING]
> This Repo is going through heavy changes , Kindly expect develop branch to change !

Model registry and ML pipeline orchestration for [fAIr](https://github.com/hotosm/fAIr).

**`fair-py-ops`** is the Python package for building [ZenML](https://zenml.io/) pipelines, validating [STAC](https://stacspec.org/) items, and testing locally. `models/` holds the base models, one directory each.

## Quick Start

Prerequisites: Docker, [uv](https://docs.astral.sh/uv/), [just](https://just.systems/).

```bash
git clone https://github.com/hotosm/fAIr-models.git
cd fAIr-models
just setup
just build
just example
```

`just setup` installs Python deps, brings up the full stack via Docker Compose (Postgres, MinIO, STAC, MLflow and ZenML), and registers the ZenML stack. `just build` builds the model Docker images that the local_docker orchestrator runs each pipeline step in. `just example` runs all example pipelines end-to-end.

| Service         | URL                     | Credentials                 |
| --------------- | ----------------------- | --------------------------- |
| ZenML dashboard | <http://localhost:8080> | `default` / (empty)         |
| MLflow          | <http://localhost:5000> | none                        |
| STAC API        | <http://localhost:8082> | none                        |
| MinIO console   | <http://localhost:9001> | `minioadmin` / `minioadmin` |

See [Getting Started](docs/getting-started.md) for the full guide. For Kubernetes parity or production deploys, see [`infra/README.md`](infra/README.md).

## Documentation

- [Getting Started](docs/getting-started.md): installation and running the examples
- [Architecture](docs/architecture.md): STAC catalog structure, flows, identity model, infrastructure
- [Contributing a Model](docs/contributing/model.md): guide for adding base models to fAIr
- [API Reference](docs/reference/index.md): Python package documentation
- [Changelog](docs/changelog.md): release history

## Examples

Reference implementations demonstrate the full workflow:

| Example             | Task                  | Model                                       | Run                                              |
| ------------------- | --------------------- | ------------------------------------------- | ------------------------------------------------ |
| Building footprints | Instance segmentation | DINOv3 ConvNeXt-T + vector field (PyTorch)  | `just example lundai_convnext_buildings`         |
| Solid waste grid    | Semantic segmentation | YOLO26x classifier (ultralytics)            | `just example yolo_swag_waste_grid_segmentation` |
| Building damage     | Semantic segmentation | DINOv3 ViT-S/16 siamese + UperNet (PyTorch) | `just example dinov3_damage`                     |

## Commands

Run `just` to see all recipes.

| Command         | Purpose                                                            |
| --------------- | ------------------------------------------------------------------ |
| `just setup`    | Install dependencies, start the stack and register the ZenML stack |
| `just example`  | Run the example pipeline of every trainable model                  |
| `just down`     | Stop the stack and keep its data                                   |
| `just up`       | Restart the stack after `just down`                                |
| `just tear`     | Remove the stack, its volumes and local ZenML state                |
| `just lint`     | Run `ruff` check and format, then `ty`                             |
| `just test`     | Run `pytest`                                                       |
| `just validate` | Validate STAC items and model pipelines                            |
| `just docs`     | Serve the documentation locally                                    |
| `just commit`   | Run the pre-commit hooks and commitizen                            |

## Key Concepts

| Concept            | Description                                                                                                                                    |
| ------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| **Base model**     | Reusable ML blueprint (weights, code, Docker image, STAC item)                                                                                 |
| **Local model**    | Finetuned model produced by ZenML pipeline on user data                                                                                        |
| **STAC catalog**   | Model/dataset registry with [MLM](https://github.com/stac-extensions/mlm) and [Version](https://github.com/stac-extensions/version) extensions |
| **ZenML pipeline** | Orchestrated training and inference workflows                                                                                                  |

[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/hotosm/fAIr-models)
