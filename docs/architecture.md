---
icon: lucide/blocks
---

# Architecture

<img width="4488" height="2904" alt="fAIr-models architecture diagram" src="https://github.com/user-attachments/assets/d4d60045-df45-41f2-ac87-edf7dfa1461f" />

## STAC catalog structure

The catalog has four collections. Model items use the [MLM extension](https://github.com/stac-extensions/mlm), dataset items the [Label extension](https://github.com/stac-extensions/label), and both use the [Version extension](https://github.com/stac-extensions/version).

```text title="Catalog hierarchy"
Catalog: fair-models
|
+-- Collection: base-models
|     Model blueprints contributed via PR.
|     Each item = complete model card (weights, code, Docker, MLM spec).
|     Versioned by contributors, registered via CLI utility.
|     |
|     +-- Item: dinov3_convnext_buildings (v1)            category: instance-segmentation
|     +-- Item: yolo_swag_waste_grid_segmentation (v1)    category: semantic-segmentation
|     +-- Item: chesapeake-rsc-v2 (v1)                    category: semantic-segmentation
|     +-- Item: dinov3-damage (v2)                        category: semantic-segmentation
|
+-- Collection: local-models
|     Fine-tuned models produced by ZenML pipelines.
|     Only promoted versions appear here. Item IDs are ZenML model version UUIDs.
|     |
|     +-- Item: <model version UUID>   (version 2)
|     +-- Item: <model version UUID>   (version 1, deprecated: true)
|
+-- Collection: datasets
|     Training data registered via fAIr UI/backend.
|     |
|     +-- Item: buildings-banepa                          category: semantic-segmentation
|     +-- Item: buildings-banepa-object-detection         category: object-detection
|
+-- Collection: predictions
      Features detected by a model, published by fAIr users. Unpublishing removes the item.
      |
      +-- Item: prediction-<id>
```

## What STAC items contain

Standard STAC and MLM fields come first; `fair:*` fields fill the gaps MLM leaves.
[Model STAC item](contributing/model-item.md) lists them.

### Base model item

[`models/dinov3_convnext_buildings/stac-item.json`](https://github.com/hotosm/fAIr-models/tree/develop/models/dinov3_convnext_buildings/stac-item.json)
is a complete example, and every base model under `models/` follows it.

The `source-code` asset's `mlm:entrypoint` names the model's pipeline module and prediction
function. Offline prediction runs the `inference_pipeline` from that module, and live serving
imports `predict` from the package's `predict` module. `pre_processing_function` and
`post_processing_function` are MLM processing expressions.

### Local model item

The same MLM fields as the base model, plus:

- `derived_from` links to the base model item and to the dataset item used for training
- `checkpoint` and `model` assets pointing to the fine-tuned files in S3
- runtime assets with the same images as the base model
- `version`, `deprecated` and `predecessor-version` / `successor-version` links
- `mlm:hyperparameters` with the parameters the training used

### Dataset item

Properties: `label:type`, `label:tasks`, `label:classes`, `keywords`.
Assets: `chips-<input>` (image directory per input), `labels` (GeoJSON).

`fair.bundle.write_bundle` (needs `fair-py-ops[bundle]` and `tippecanoe`) writes the files that
`bundle_hrefs` adds as assets:

| Asset                                                             | Content                                                              |
| ----------------------------------------------------------------- | -------------------------------------------------------------------- |
| `labels_parquet`                                                  | Labels (GeoParquet)                                                  |
| `tiles_parquet`                                                   | One row per chip of the first input                                  |
| `labels_pmtiles`                                                  | Labels as vector tiles                                               |
| `imagery_pmtiles` (`imagery_pmtiles_<input>` with several inputs) | Imagery, for 8-bit RGB chips that are web-mercator tiles at one zoom |
| `imagery` (`imagery_<input>` with several inputs)                 | One Cloud Optimized GeoTIFF per input, with `imagery_format="cog"`   |
| `thumbnail`                                                       | Labels on 3 by 2 chips of the first input (WebP), if it has PMTiles  |

The COG holds WebP tiles, one per chip, with overviews. Tiles without a chip are transparent and are not stored.
`imagery_format="cog"` raises `ValueError` unless the chips are:

- 8-bit RGB, with or without an alpha band
- distinct web-mercator tiles at one zoom
- square, of one size and with a width divisible by 16
- within a grid of 4,000,000 tiles (about 2,000 by 2,000), empty tiles included

`min_zoom` extends the PMTiles from `min_zoom` up to the chips' zoom, so maps show the dataset when zoomed out. Each
PMTiles asset is also a `rel: pmtiles` [Web Map Link](https://github.com/stac-extensions/web-map-links).

For chips named after web tiles, the item's `gsd` is the ground resolution in metres per pixel,
when `chip_size` or `bundle_hrefs` is set.

- The first input's chips asset has `proj:shape`, the chip size in pixels, when `chip_size` is set, or when `bundle_hrefs`
  is set and the chips are named after web tiles.
- An item at most 0.25 degrees wide and tall has `fair:location`: the `country` and `country_code` of the city nearest its
  centre, and that city as `name` when it is within 10 km.

Three `DatasetItemParams` fields add metadata:

- `label_count` sets `table:row_count` on `labels_parquet`
- `label_overviews` sets `label:overviews` (labels per class)
- `page_url` adds `sci:citation`

For each `imagery_hrefs` tile URL on `api.imagery.hotosm.org` or `tiles.imagery.hotosm.org`
(OpenAerialMap), the item has a `rel: derived_from` link to that imagery's STAC item, which holds
its provider, date and license.

## Tagging and classification

| Concept             | Standard field                                               | Example values                              |
| ------------------- | ------------------------------------------------------------ | ------------------------------------------- |
| ML task             | `mlm:tasks`                                                  | `semantic-segmentation`, `object-detection` |
| Feature type tags   | `keywords` (STAC core)                                       | `building`, `road`, `tree`                  |
| Output geometry     | `keywords` (STAC core)                                       | `polygon`, `line`, `point`                  |
| Output classes      | `classification:classes`                                     | `{name: "building", value: 1}`              |
| Dataset label type  | `label:type` (Label ext)                                     | `vector`, `raster`                          |
| Dataset label task  | `label:tasks` (Label ext)                                    | `segmentation`, `detection`                 |
| Pre/post processing | `pre_processing_function` / `post_processing_function` (MLM) | Python entrypoint                           |

## Compatibility validation

Before a fine-tune starts, the backend checks that the base model and the dataset share a keyword,
that their `mlm:tasks` and `label:tasks` match, that the label geometry is one the model trains on,
and that the dataset has chips for each model input.

## Flows

![fAIr-models workflow](workflows/userflow.jpg)

### Base model registration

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

### Fine-tuning

```mermaid
flowchart TD
    A[User picks base model + dataset] --> B[fAIr Backend]
    B -->|Read STAC items| C[Validate compatibility]
    C --> D[Generate ZenML YAML config]
    D --> E[ZenML Pipeline in model Docker]
    E --> F[split_dataset]
    F --> G[train_model]
    F --> H
    G --> H[evaluate_model]
    G --> I[export_onnx]
    G --> J[ZenML Model Control Plane]
    H --> J
    I --> J
```

### Promotion

```mermaid
flowchart TD
    A[User picks best version] --> B[fAIr Backend]
    B --> C[ZenML: set stage = production]
    B --> D[StacBackend]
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

### Prediction

Prediction works on base and local models. A STAC item holds what a prediction needs: the weights,
the inference runtime and the input and output spec.

## Identity model

| Concept          | Example                                      | ZenML                | STAC                         |
| ---------------- | -------------------------------------------- | -------------------- | ---------------------------- |
| Base model       | `dinov3_convnext_buildings`                  | None                 | Item in `base-models`        |
| Fine-tuned model | `dinov3_convnext_buildings-finetuned-sample` | Model, many versions | Item(s) in `local-models`    |
| Specific version | version 2 of the fine-tuned model            | Model version 2      | Item with the version's UUID |
| Dataset          | `buildings-banepa`                           | None                 | Item in `datasets`           |

## Infrastructure

| Component          | Compose stack             |
| ------------------ | ------------------------- |
| STAC catalog       | stac-fastapi and pgstac   |
| ZenML              | ZenML Server (PostgreSQL) |
| Orchestrator       | `local_docker`            |
| Artifact store     | MinIO (S3)                |
| Experiment tracker | MLflow                    |
| Container registry | local Docker images       |

??? abstract "Architecture decisions"

    1. STAC is the model registry. `FairClient` publishes items to it through a `StacBackend`, outside the ZenML stack.
    2. A STAC item is a self-sufficient source of truth. It contains everything needed to run training or inference.
    3. Fine-tuned models share their parent's pipeline code. Only the weights differ between base and local models.
    4. Standard fields come first. Items use `mlm:tasks`, `keywords`, `classification:classes` and other MLM and STAC fields, and use `fair:*` only where MLM doesn't define an equivalent.
    5. Training and inference are configured in YAML. Every run is driven by a generated config logged as a ZenML artifact.
    6. Dispatch uses MLM Processing Expressions. `pre_processing_function` / `post_processing_function` point to Python entrypoints.
    7. Every model exports `inference_pipeline`, and a trainable model also `training_pipeline`, as `@pipeline` functions.

## References

### STAC extensions

- [STAC MLM Extension v1.5.1](https://github.com/stac-extensions/mlm)
- [MLM Best Practices](https://github.com/stac-extensions/mlm/blob/main/best-practices.md)
- [STAC Version Extension v1.2.0](https://github.com/stac-extensions/version)
- [STAC Classification Extension](https://github.com/stac-extensions/classification)
- [STAC Label Extension](https://github.com/stac-extensions/label)

### ZenML

- [ZenML Model Control Plane](https://docs.zenml.io/concepts/models)
- [ZenML Stacks](https://docs.zenml.io/stacks)

### fAIr ecosystem

- [fAIr](https://github.com/hotosm/fAIr)
- [fAIr-utilities](https://github.com/hotosm/fAIr-utilities)
- [fAIr-predictor](https://github.com/hotosm/fairpredictor)
