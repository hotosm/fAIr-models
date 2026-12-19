---
icon: lucide/rocket
---

# Getting started

Set up the local stack and run a model's full flow: register, fine-tune, promote and predict.

## Prerequisites

Docker, [uv](https://docs.astral.sh/uv/), [just](https://just.systems/) and `git`.

## Installation

=== ":lucide-laptop: Develop fAIr-models"

    ```bash
    git clone https://github.com/hotosm/fAIr-models.git
    cd fAIr-models
    just setup
    ```

    `just setup` installs the Python dependencies with `uv`, starts Postgres, MinIO, STAC, MLflow
    and ZenML with Docker Compose, and registers the `compose` ZenML stack as active.

=== ":lucide-package: Use as a library"

    ```bash
    uv add "fair-py-ops[pipeline]"
    ```

    The `pipeline` extra brings ZenML and MLflow, which `FairClient`, the pipelines and the `fair`
    commands that register, train or read the catalog need; the `k8s` and `test` extras include
    it. Model serving images install `fair-py-ops[serve]` without them.

## Run a model

```bash
just build dinov3_convnext_buildings
just example dinov3_convnext_buildings
```

`just build` builds the model's image, which the `local_docker` orchestrator runs each step in.
`just example` runs the flow on the model's sample. Any model in
[Reference implementations](contributing/model.md#reference-implementations) works the same way;
without a model, `just build` builds every model and `just example` runs every trainable one.

When it finishes:

| What                              | Where                                                        |
| --------------------------------- | ------------------------------------------------------------ |
| ZenML pipelines, steps, artifacts | <http://localhost:8080> (login: `default` / empty)           |
| STAC collections                  | <http://localhost:8082/collections>                          |
| MLflow runs                       | <http://localhost:5000>                                      |
| MinIO objects                     | <http://localhost:9001> (login: `minioadmin` / `minioadmin`) |
| Trained weights                   | `artifacts/`                                                 |

## Project structure

- `fair/` is the `fair-py-ops` package: STAC code in `stac/`, data helpers in `utils/` and ZenML code in `zenml/`.
- `models/` holds base model contributions, one subdirectory per model.
- `examples/` holds the example pipeline runner for the models under `models/`.
- `infra/` holds the local compose stack (`infra/compose/`) and the Kubernetes deployment ([Kubernetes dev stack](development/k8s.md)).
- `stacks/compose.yaml` is the ZenML stack definition for the compose stack.
- `tests/` holds the pytest suite.

## Development commands

| Command           | Purpose                                                            |
| ----------------- | ------------------------------------------------------------------ |
| `just setup`      | Install dependencies, start the stack and register the ZenML stack |
| `just build`      | Build the model images; `just build <model>` builds one            |
| `just example`    | Run the example pipeline of every trainable model, or of one       |
| `just serve`      | Serve a model's inference image on `:8090`                         |
| `just test-serve` | After `just example`, serve a model and call `POST /predict`       |
| `just try`        | Put a base and fine-tuned model in a local fAIr try-now            |
| `just down`       | Stop the stack and keep its data                                   |
| `just up`         | Restart the stack after `just down`                                |
| `just tear`       | Remove the stack, its volumes and local ZenML state                |
| `just lint`       | Run `ruff` check and format, then `ty`                             |
| `just test`       | Run `pytest`                                                       |
| `just validate`   | Validate STAC items and model pipelines                            |
| `just docs`       | Serve the documentation locally                                    |
| `just commit`     | Run the pre-commit hooks and commitizen                            |

## Next steps

- Read the [Architecture](architecture.md) overview.
- [Contribute a model](contributing/model.md).
- Run the [Kubernetes dev stack](development/k8s.md) to test against a cluster.
