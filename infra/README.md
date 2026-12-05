# fAIr Infrastructure

A local `kind` cluster running the fAIr-models services (Postgres and PostGIS, MinIO, STAC,
MLflow, ZenML) from one helmfile and one justfile. The CI workflows `test-model.yml` and
`k8s-integration.yml` run the same stack.

## Layout

| Path                   | Holds                                         |
| ---------------------- | --------------------------------------------- |
| `helmfile.yaml.gotmpl` | Chart releases                                |
| `helmfile.lock`        | Pinned chart versions                         |
| `justfile`, `recipes/` | Commands                                      |
| `kind-config.yaml`     | The local cluster and its node labels         |
| `ports.conf`           | Port-forwards to the host                     |
| `environments/`        | Values for the `dev` environment              |
| `values/`              | Chart values                                  |
| `manifests/`           | The Postgres StatefulSet                      |
| `scripts/`             | ZenML token and stack registration helpers    |
| `compose/`             | The Docker Compose stack used by `just setup` |
| `cli/`                 | The image that runs the port-forwards         |

## Prerequisites

Docker, `kind`, `kubectl`, `helm` with the [helm-diff](https://github.com/databus23/helm-diff) plugin, `helmfile`, `uv` and `just`.

`just up` runs its port-forwards in the `fair-dev-cli:latest` image. Pull and tag it once, as CI does:

```bash
docker pull ghcr.io/hotosm/fair-models/fair-dev-cli:latest
docker tag ghcr.io/hotosm/fair-models/fair-dev-cli:latest fair-dev-cli:latest
```

## Commands

| Command       | Purpose                                                                   |
| ------------- | ------------------------------------------------------------------------- |
| `just up`     | Create the cluster if missing, apply the helmfile and start port-forwards |
| `just urls`   | Show the service URLs                                                     |
| `just status` | Show cluster and pod health                                               |
| `just down`   | Stop the port-forwards and keep the cluster                               |
| `just tear`   | Delete the cluster                                                        |

See [Kubernetes Dev Stack](../docs/development/k8s.md) for running pipelines against it.
