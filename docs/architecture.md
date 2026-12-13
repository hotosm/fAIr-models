---
icon: lucide/blocks
---

# Architecture

<img width="4488" height="2904" alt="fAIr-models architecture diagram" src="https://github.com/user-attachments/assets/d4d60045-df45-41f2-ac87-edf7dfa1461f" />

## STAC Catalog Structure

!!! info "Three collections, all items use [MLM Extension](https://github.com/stac-extensions/mlm) and [Version Extension](https://github.com/stac-extensions/version)"

```text title="Catalog hierarchy"
Catalog: fair-models
|
+-- Collection: base-models
|     Model blueprints contributed via PR.
|     Each item = complete model card (weights, code, Docker, MLM spec).
|     Versioned by contributors, registered via CLI utility.
|     |
|     +-- Item: lundai-convnext-buildings (v1)            category: instance-segmentation
|     +-- Item: yolo_swag_waste_grid_segmentation (v1)    category: semantic-segmentation
|     +-- Item: dinov3-damage (v2)                        category: semantic-segmentation
|
+-- Collection: local-models
|     Finetuned models produced by ZenML pipelines.
|     Only promoted (production) versions appear here.
|     |
|     +-- Item: lundai-convnext-buildings-finetuned-banepa-v2   (production)
|     +-- Item: lundai-convnext-buildings-finetuned-banepa-v1   (deprecated: true)
|     +-- Item: yolo-swag-waste-grid-segmentation-finetuned-banepa-v1   (production)
|
+-- Collection: datasets
      Training data registered via fAIr UI/backend.
      |
      +-- Item: buildings-banepa-semantic-segmentation    category: semantic-segmentation
      +-- Item: buildings-banepa-object-detection         category: object-detection
```

??? note "What STAC Items Contain"

    Standard STAC/MLM fields are used wherever possible. A small set of
    `fair:*` fields fills gaps where MLM doesn't define an equivalent:
    `fair:metrics_spec` (evaluation metrics vocabulary),
    `fair:split_spec` (train/val split strategy), and
    `fair:hyperparameters_spec` (hyperparameter types, ranges, descriptions).

    ### Base model item

    See [`models/lundai_convnext_buildings/stac-item.json`](https://github.com/hotosm/fAIr-models/tree/develop/models/lundai_convnext_buildings/stac-item.json) for a complete example.
    Every base model under `models/` follows this structure.

    Key properties: `mlm:name`, `mlm:architecture`, `mlm:tasks`, `mlm:framework`,
    `mlm:input` (with `pre_processing_function`), `mlm:output` (with `post_processing_function`
    and `classification:classes`), `mlm:hyperparameters`, `keywords`,
    `fair:metrics_spec`, `fair:split_spec`, `fair:hyperparameters_spec`.

    Key assets: `checkpoint` (torch weights, HTTPS URL), `model` (ONNX, optional for base models),
    `source-code` (with `mlm:entrypoint`), `mlm:training` / `mlm:inference` (Docker image OCI references;
    `mlm:training` is optional, and a base model without it is inference-only).

    The `mlm:entrypoint` tells the backend which Python function to call.
    `pre_processing_function` / `post_processing_function` are standard MLM
    Processing Expression fields.

    ### Local model item

    Same MLM fields as base model, plus:

    - `derived_from` link pointing to the base model item
    - `derived_from` link pointing to the dataset item used for training
    - `checkpoint` asset (torch weights) and `model` asset (ONNX) pointing to S3 finetuned artifacts
    - Runtime assets reference the same Docker image as parent base model
    - Version Extension: `version`, `deprecated`, `predecessor-version` / `successor-version` links
    - `mlm:hyperparameters` reflects the actual training params used

    ### Dataset item

    Label and file extensions. Properties: `label:type`, `label:tasks`, `label:classes`, `keywords`.
    Assets: `chips-<input>` (image directory per input), `labels` (GeoJSON). With `bundle_hrefs`
    from `fair.bundle.write_bundle` (needs `fair-py-ops[bundle]` and `tippecanoe`), it also has
    `labels_parquet`, `tiles_parquet` (one row per chip), `labels_pmtiles` and, for web-mercator
    tile chips, `imagery_pmtiles` (`imagery_pmtiles_<input>` per input). Each PMTiles asset is
    also a `rel: pmtiles` [Web Map Link](https://github.com/stac-extensions/web-map-links). With
    `write_bundle(..., min_zoom=...)`, the PMTiles also cover the zooms from it up to the chips' zoom, so maps show the
    dataset when zoomed out.

## Tagging and Classification

| Concept             | Standard field                                               | Example values                              |
| ------------------- | ------------------------------------------------------------ | ------------------------------------------- |
| ML task             | `mlm:tasks`                                                  | `semantic-segmentation`, `object-detection` |
| Feature type tags   | `keywords` (STAC core)                                       | `building`, `road`, `tree`                  |
| Output geometry     | `keywords` (STAC core)                                       | `polygon`, `line`, `point`                  |
| Output classes      | `classification:classes`                                     | `{name: "building", value: 1}`              |
| Dataset label type  | `label:type` (Label ext)                                     | `vector`, `raster`                          |
| Dataset label task  | `label:tasks` (Label ext)                                    | `segmentation`, `detection`                 |
| Pre/post processing | `pre_processing_function` / `post_processing_function` (MLM) | Python entrypoint                           |

## Compatibility Validation

!!! warning

    The backend validates that a base model and dataset are compatible before
    triggering finetuning. Validation is based on matching `keywords` and
    `mlm:tasks` / `label:tasks` between the model and dataset STAC items.

## Flows

![fAIr-models workflow](workflows/userflow.jpg)

### 1. Base Model Registration (PR workflow)

```mermaid
flowchart TD
    A[Model Developer] -->|Prepares PR| B[fAIr-Models GitHub]
    B -->|CI: build, validate, test| C{Review}
    C -->|Merge| D[Post-merge CLI / CI]
    D --> E[Build + push Docker image]
    D --> F[Upload weights to S3]
    D --> G[Register STAC item in base-models]
    G --> H[STAC: base-models/model-name v1]
```

### 2. Finetuning (ZenML pipeline)

```mermaid
flowchart TD
    A[User picks base model + dataset] --> B[fAIr Backend]
    B -->|Read STAC items| C[Validate compatibility]
    C --> D[Generate ZenML YAML config]
    D --> E[ZenML Pipeline in model Docker]
    E --> F[split_dataset]
    F --> G[train_model]
    G --> H[evaluate_model]
    G --> I[export_onnx]
    G --> J[ZenML Model Control Plane]
    H --> J
    I --> J
```

### 3. Promotion to STAC

```mermaid
flowchart TD
    A[User picks best version] --> B[fAIr Backend]
    B --> C[ZenML: set stage = production]
    B --> D[StacCatalogManager]
    D --> E[Build STAC MLM item]
    D --> F[Deprecate previous version]
    D --> G[Add Version Extension links]
    E --> H[STAC: local-models/model-v3 production]
```

| ZenML action          | STAC effect                     |
| --------------------- | ------------------------------- |
| Promote to production | Create item, deprecate previous |
| Archive version       | Set `deprecated: true` on item  |
| Delete version        | Remove item from collection     |
| Delete model          | Remove all items and clean up   |

### 4. Inference

Works for both base models and local models. The STAC item always has enough
information to run inference: model weights, inference runtime, input/output spec.

## Identity Model

| Concept          | Example                                         | ZenML                       | STAC                                                 |
| ---------------- | ----------------------------------------------- | --------------------------- | ---------------------------------------------------- |
| Base model       | `lundai-convnext-buildings`                     | Not registered in ZenML     | Item in `base-models`                                |
| Finetuned model  | `lundai-convnext-buildings-finetuned-banepa`    | ZenML Model (many versions) | Item(s) in `local-models`                            |
| Specific version | `lundai-convnext-buildings-finetuned-banepa` v2 | ZenML Model Version 2       | Item `lundai-convnext-buildings-finetuned-banepa-v2` |
| Dataset          | `buildings-banepa-semantic-segmentation`        | Not registered in ZenML     | Item in `datasets`                                   |

## Infrastructure

| Component              | Compose stack             |
| ---------------------- | ------------------------- |
| **STAC Catalog**       | stac-fastapi and pgstac   |
| **ZenML**              | ZenML Server (PostgreSQL) |
| **Orchestrator**       | `local_docker`            |
| **Artifact Store**     | MinIO (S3)                |
| **Experiment Tracker** | MLflow                    |
| **Container Registry** | local Docker images       |

??? abstract "Architecture Decisions"

    1. STAC is the model registry. `FairClient` publishes items to it through a `StacBackend`, outside the ZenML stack.
    2. A STAC item is a self-sufficient source of truth. It contains everything needed to run training or inference.
    3. Finetuned models share their parent's pipeline code. Only the weights differ between base and local models.
    4. Standard fields come first. Items use `mlm:tasks`, `keywords`, `classification:classes` and other MLM/STAC fields, and use `fair:*` only where MLM doesn't define an equivalent (metrics vocabulary, split strategy, hyperparameter spec).
    5. Training and inference are configured in YAML. Every run is driven by a generated config logged as a ZenML artifact.
    6. Dispatch uses MLM Processing Expressions. `pre_processing_function` / `post_processing_function` point to Python entrypoints.
    7. Every model must export `training_pipeline` and `inference_pipeline` as `@pipeline`-decorated functions.

## References

### STAC Extensions

- [STAC MLM Extension v1.5.1](https://github.com/stac-extensions/mlm)
- [MLM Best Practices](https://github.com/stac-extensions/mlm/blob/main/best-practices.md)
- [STAC Version Extension v1.2.0](https://github.com/stac-extensions/version)
- [STAC Classification Extension](https://github.com/stac-extensions/classification)
- [STAC Label Extension](https://github.com/stac-extensions/label)

### ZenML

- [ZenML Model Control Plane](https://docs.zenml.io/concepts/models)
- [ZenML Stacks](https://docs.zenml.io/stacks)

### fAIr Ecosystem

- [fAIr](https://github.com/hotosm/fAIr)
- [fAIr-utilities](https://github.com/hotosm/fAIr-utilities)
- [fAIr-predictor](https://github.com/hotosm/fairpredictor)
