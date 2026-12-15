# fAIr-models

[![codecov](https://codecov.io/gh/hotosm/fAIr-models/branch/develop/graph/badge.svg)](https://codecov.io/gh/hotosm/fAIr-models)

Model registry and ML pipeline orchestration for [fAIr](https://github.com/hotosm/fAIr).

`fair-py-ops` is the Python package for building [ZenML](https://zenml.io/) pipelines, validating [STAC](https://stacspec.org/) items, and testing locally. `models/` holds the base models, one directory each.

## Quick start

Prerequisites: Docker, [uv](https://docs.astral.sh/uv/), [just](https://just.systems/).

```bash
git clone https://github.com/hotosm/fAIr-models.git
cd fAIr-models
just setup
just build dinov3_convnext_buildings
just example dinov3_convnext_buildings
```

`just setup` installs Python deps, brings up the full stack via Docker Compose (Postgres, MinIO, STAC, MLflow and ZenML), and registers the ZenML stack. `just build` builds the model's Docker image, and `just example` runs that image end to end: register, fine-tune, promote and predict.

| Service         | URL                     | Credentials                 |
| --------------- | ----------------------- | --------------------------- |
| ZenML dashboard | <http://localhost:8080> | `default` / (empty)         |
| MLflow          | <http://localhost:5000> | none                        |
| STAC API        | <http://localhost:8082> | none                        |
| MinIO console   | <http://localhost:9001> | `minioadmin` / `minioadmin` |

See [Getting started](docs/getting-started.md) for the full guide. For Kubernetes parity or production deploys, see [`infra/README.md`](infra/README.md).

## Documentation

- [Getting started](docs/getting-started.md): installation and running the examples
- [Architecture](docs/architecture.md): STAC catalog structure, flows, identity model, infrastructure
- [Contributing](CONTRIBUTING.md): how to contribute, and [Contributing a model](docs/contributing/model.md) for adding a base model
- [API reference](docs/reference/index.md): Python package documentation
- [Changelog](docs/changelog.md): release history

## Models

`models/` holds four reference models; [Reference implementations](docs/contributing/model.md#reference-implementations) says what each is the example for.

## Commands

Run `just` to list the recipes; [Getting started](docs/getting-started.md#development-commands) describes them.

## Key concepts

| Concept        | Description                                                                                                                                    |
| -------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| Base model     | Reusable ML blueprint (weights, code, Docker image, STAC item)                                                                                 |
| Local model    | Fine-tuned model produced by ZenML pipeline on user data                                                                                       |
| STAC catalog   | Model/dataset registry with [MLM](https://github.com/stac-extensions/mlm) and [Version](https://github.com/stac-extensions/version) extensions |
| ZenML pipeline | Orchestrated training and inference workflows                                                                                                  |

[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/hotosm/fAIr-models)
