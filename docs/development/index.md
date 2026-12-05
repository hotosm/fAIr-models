---
icon: lucide/wrench
---

# Development

The default dev stack is Docker Compose. See [Getting Started](../getting-started.md):

| Command        | Purpose                                                              |
| -------------- | -------------------------------------------------------------------- |
| `just setup`   | Sync dependencies, start Docker Compose and register the ZenML stack |
| `just build`   | Build model images for the `local_docker` orchestrator               |
| `just example` | Run the example pipeline of every trainable model                    |

To run pipelines on Kubernetes (kind cluster and helmfile), see [Kubernetes Dev Stack](k8s.md).
