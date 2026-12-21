---
icon: lucide/container
---

# Kubernetes dev stack

A local kind cluster that runs the fAIr-models services with the ZenML Kubernetes orchestrator, helmfile-managed charts and in-cluster networking. CI runs the same stack in `test-model.yml`. For everyday development, use the Docker Compose stack from [Getting started](../getting-started.md).

## Quickstart

!!! info "Prerequisites"

    [kind](https://kind.sigs.k8s.io/), `kubectl`, `helm`,
    [helmfile](https://helmfile.readthedocs.io/),
    Docker Engine (Linux) or [colima](https://github.com/abiosoft/colima) (macOS),
    the [helm-diff](https://github.com/databus23/helm-diff) plugin, `uv` and `just`.

Source: [`infra/`](https://github.com/hotosm/fAIr-models/tree/develop/infra)

Pull the port-forward image as described in [`infra/README.md`](https://github.com/hotosm/fAIr-models/blob/develop/infra/README.md#prerequisites). Install the Python dependencies in the repo root with `uv sync --extra k8s --extra serve --extra bundle`. Stop the Compose stack with `just down` in the repo root if it is running, because both stacks use the same ports. Then run these recipes in `infra/`:

| Command       | Purpose                                                                   |
| ------------- | ------------------------------------------------------------------------- |
| `just up`     | Create the cluster if missing, apply the helmfile and start port-forwards |
| `just status` | Show cluster and pod health                                               |
| `just down`   | Stop the port-forwards and keep the cluster                               |
| `just tear`   | Delete the cluster                                                        |

The `k8s` stack's artifact store points at `minio.fair.svc:9000`, so resolve the in-cluster names to the host once, as CI does:

```bash
echo "127.0.0.1 minio.fair.svc zenml.fair.svc mlflow.fair.svc stac.fair.svc" | sudo tee -a /etc/hosts
```

After `just up`, return to the repo root, register and activate the `k8s` ZenML stack (Kubernetes orchestrator, in-cluster MinIO and MLflow), and run an example pipeline against the cluster:

```bash
cd ..
uv run zenml init
infra/scripts/register-k8s-stack.sh
FAIR_LABEL_DOMAIN=fair FAIR_FORCE_CPU=1 FAIR_TRAINING_MEMORY_REQUEST=4Gi FAIR_TRAINING_MEMORY_LIMIT=5Gi just example dinov3_convnext_buildings
```

These values match CI; [Label domain](#label-domain) explains `FAIR_LABEL_DOMAIN`.

### Verifying results

!!! success "After the pipeline completes"

    | What | URL |
    | --- | --- |
    | ZenML dashboard (pipelines, steps, artifacts) | <http://localhost:8080> (login: `default` / empty password) |
    | STAC collections (registered & promoted models) | <http://localhost:8082/collections> |
    | MLflow experiments (training metrics, model registry) | <http://localhost:5000> |
    | MinIO browser (raw S3 objects) | <http://localhost:9001> (login: `minioadmin` / `minioadmin`) |

## Architecture

All services run in namespace `fair` on a kind cluster.

```text title="Cluster topology (namespace: fair)"
postgres (PG 17 + PostGIS)           zenml (ghcr.io/hotosm/fair/zenml-postgres:0.94.2)
  DBs: zenml, fair_models, mlflow      Official Helm chart, OCI registry
        |                               |
        +--- stac-fastapi-pgstac        +--- mlflow (community-charts/mlflow)
        |    eoapi-k8s chart                 PG backend + S3 artifacts
        |                               |
        +--- minio (s3://fair-data, s3://mlflow, s3://zenml)
```

??? note "Port-forwards (managed by `just up` / `just down`)"

    | Service | Local | Cluster |
    | --- | --- | --- |
    | ZenML | localhost:8080 | zenml.fair.svc:80 |
    | STAC API | localhost:8082 | stac-stac.fair.svc:8080 |
    | MinIO API | localhost:9000 | minio.fair.svc:9000 |
    | MinIO Console | localhost:9001 | minio-console.fair.svc:9001 |
    | MLflow | localhost:5000 | mlflow.fair.svc:80 |
    | Postgres | localhost:5432 | postgres.fair.svc:5432 |

## Configuration

### Label domain

`fair/zenml/config.py` schedules training and offline prediction pods with a node selector and a
`NoSchedule` toleration on `<FAIR_LABEL_DOMAIN>/training` or `<FAIR_LABEL_DOMAIN>/inference`.
`FAIR_LABEL_DOMAIN` defaults to `fair.dev`.
`infra/kind-config.yaml` labels the single kind node `fair/training` and `fair/inference`, so set
`FAIR_LABEL_DOMAIN=fair` against the kind stack, as the CI workflows do. The node doesn't carry taints, so it accepts any pod.
On any other cluster, set `FAIR_LABEL_DOMAIN` to the domain of the ML node pool's labels.

### Predict domain

`FAIR_PREDICT_DOMAIN` is the public DNS domain Knative serves models on. `fair basemodel register` health-checks it and records it as the `mlm:inference-endpoint` asset. Leave it unset for local work that isn't exposed publicly.

??? abstract "Decisions"

    The dev stack runs on kind. kind is a CNCF certified
    conformant Kubernetes installer that runs its nodes as Docker containers ([kind](https://kind.sigs.k8s.io/)).

    One PostgreSQL holds three databases, because ZenML, pgstac and MLflow all need Postgres.
    One StatefulSet creates them with init SQL (databases `zenml`, `fair_models` and `mlflow`).

    MLflow tracks experiments. It is Apache-2.0 licensed, stores runs in Postgres (`infra/values/mlflow.yaml.gotmpl`),
    deploys with the `community-charts/mlflow` Helm chart, and ZenML supports it through `--flavor=mlflow`.

    STAC runs on eoAPI. Dev uses the upstream eoAPI chart from
    `https://devseed.com/eoapi-k8s/` (`eoapi/eoapi`, pinned to `0.12.2` in
    `infra/helmfile.yaml.gotmpl`) with `external-plaintext` DB.

    ZenML runs a patched server image, `ghcr.io/hotosm/fair/zenml-postgres`
    ([source](https://github.com/hotosm/fAIr/tree/develop/infra/zenml)), that replaces MySQL-only
    types (`MEDIUMTEXT`) with Postgres equivalents. On the client, a `.pth` startup hook
    (`fair/_patch_zenml.py`) adds the `POSTGRESQL` enum variant to
    `ServerDatabaseType` at interpreter startup, before any ZenML import.

    STAC writes go through the `StacBackend` Protocol. `FairClient` picks the backend from its `stac_api_url`
    and `dsn` arguments, which `examples/run.py` reads from `FAIR_STAC_API_URL` and `FAIR_DSN`. Setting both
    selects `PgStacBackend` (pgstac via pypgstac), `stac_api_url` alone selects `StacApiBackend`, and leaving `stac_api_url` unset
    selects `StacCatalogManager`, which writes local JSON files.

    `PgStacBackend` writes to pgstac directly and reads through the STAC API over HTTP, so the API
    must serve at the root path (see [Known issues](#known-issues)).

    GPU scheduling comes from the item's `mlm:accelerator` fields; see
    [Assets](../contributing/model-item.md#assets). A GPU job needs a GPU node pool with that
    workload's label.

## Registering a base model

Registering a base model deploys its Knative service first. `<item>` is `models/<model>/stac-item.json`:

| Command                            | Purpose                                          |
| ---------------------------------- | ------------------------------------------------ |
| `fair basemodel pin <item>`        | Pin image tags to digests                        |
| `fair basemodel register <item>`   | Deploy the Knative service and register the item |
| `fair knative status <model-name>` | Show the service status                          |
| `fair knative reconcile --prune`   | Match services to active STAC base models        |

With a STAC API, `fair basemodel register` pins the `mlm:training`,
`mlm:inference` and `batch-inference` images to digests. When the cluster runs
Knative Serving, it deploys the service and checks `https://<model>.predict.$FAIR_PREDICT_DOMAIN/health`.
Registration fails unless the check returns 200. If `FAIR_PREDICT_DOMAIN` is unset and the item
lacks an `mlm:inference-endpoint` asset, the check is skipped. `fair knative register` only deploys the service.

Set `FAIR_KNATIVE_TAG` (for example, to `staging`) to serve the model at
`https://<tag>-<model>.predict.$FAIR_PREDICT_DOMAIN` without changing the live
route.

## Known issues

!!! bug "eoAPI root_path"

    The chart's
    [deployment template](https://github.com/developmentseed/eoapi-k8s/blob/main/charts/eoapi/templates/services/stac/deployment.yaml)
    injects `--root-path={{ .Values.stac.ingress.path }}` (defaults to `/stac`) into
    the uvicorn command when an ingress class is set. Dev values set
    `stac.overrideRootPath: ""` which removes the argument, so reads through the STAC API
    work over direct port-forwarding.

## References

!!! quote "Further reading"

    - [ZenML Postgres patch](https://github.com/hotosm/fAIr/tree/develop/infra/zenml)
    - [ZenML K8s Orchestrator](https://docs.zenml.io/stack-components/orchestrators/kubernetes)
    - [pypgstac](https://stac-utils.github.io/pgstac/pypgstac/)
    - [eoAPI-k8s](https://github.com/developmentseed/eoapi-k8s)
    - [community-charts/mlflow](https://github.com/community-charts/helm-charts/tree/main/charts/mlflow)
    - [kind](https://kind.sigs.k8s.io/)
