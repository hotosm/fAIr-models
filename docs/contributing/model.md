---
icon: lucide/box
---

# Contributing a Model

Guide for contributing a base model to fAIr. A base model is a reusable ML
blueprint that users can finetune on their own datasets through the fAIr
platform.

## Reference Implementations

| Model                  | Task                  | Architecture                               | Directory                                                                                                                                  |
| ---------------------- | --------------------- | ------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------ |
| LundAI buildings       | Instance segmentation | DINOv3 ConvNeXt-T + vector field (PyTorch) | [`models/lundai_convnext_buildings/`](https://github.com/hotosm/fAIr-models/tree/develop/models/lundai_convnext_buildings)                 |
| YOLO SWAG waste grid   | Semantic segmentation | YOLO26x classifier (ultralytics)           | [`models/yolo_swag_waste_grid_segmentation/`](https://github.com/hotosm/fAIr-models/tree/develop/models/yolo_swag_waste_grid_segmentation) |
| dinov3-damage          | Semantic segmentation | ViT-S/16 siamese + UperNet (PyTorch)       | [`models/dinov3_damage/`](https://github.com/hotosm/fAIr-models/tree/develop/models/dinov3_damage)                                         |
| ChesapeakeRSC v2 roads | Semantic segmentation | U-Net with ResNet-18 encoder (PyTorch)     | [`models/chesapeake_rsc_v2/`](https://github.com/hotosm/fAIr-models/tree/develop/models/chesapeake_rsc_v2)                                 |

## Model Scope

fAIr targets feature extraction from **very high resolution (VHR) aerial and
satellite imagery**. Input is RGB only, typically at 30 cm ground sample distance (GSD) or finer.
All imagery is sourced from [OpenAerialMap](https://openaerialmap.org/).

### Supported Tasks

| Task                  | STAC value              | Label mapping    | Typical output                      |
| --------------------- | ----------------------- | ---------------- | ----------------------------------- |
| Semantic segmentation | `semantic-segmentation` | `segmentation`   | polygons                            |
| Instance segmentation | `instance-segmentation` | `segmentation`   | polygons                            |
| Object detection      | `object-detection`      | `detection`      | boxes or polygons                   |
| Classification        | `classification`        | `classification` | existing geometries with attributes |

`mlm:tasks` must use one or more of these exact values. CI rejects
anything else.

### Supported Feature Categories

fAIr is a humanitarian mapping platform. Models should prioritise features
that support disaster response, infrastructure mapping, and environmental
monitoring. Core categories:

| Keyword    | Examples                                                                                   |
| ---------- | ------------------------------------------------------------------------------------------ |
| `building` | Residential, commercial, industrial footprints; damaged vs. undamaged assessment           |
| `road`     | Highway classification (primary, secondary, tertiary); paved vs. unpaved surface detection |
| `tree`     | Individual canopy, tree cover areas                                                        |
| `water`    | Rivers, lakes, ponds, reservoirs                                                           |

Other OpenStreetMap feature categories (`landuse`, `bridge`, etc.) are
welcome as long as they are compatible with the platform's RGB input and
vector output constraints. The vocabulary in
[`keywords.json`](https://github.com/hotosm/fAIr-models/blob/develop/fair/schemas/keywords.json)
is set to `*`, so any keyword validates and introducing one doesn't need a PR.
A model and the dataset it trains on must still share at least one keyword.

### Input Requirements

!!! danger "RGB only"

    All models receive **3-band RGB GeoTIFF chips** as input. The platform does
    **not** accept non-RGB inputs (e.g. multispectral, SAR, DEM).

| Field           | Value                                           |
| --------------- | ----------------------------------------------- |
| Bands           | `red`, `green`, `blue` (3 channels, RGB)        |
| Shape           | `[-1, 3, H, W]` where H and W are the chip size |
| Dimension order | `["batch", "bands", "height", "width"]`         |

Models must normalize the uint8 pixel values (0-255) in
their `preprocess` function.

Each image a model reads is one `mlm:input`, named with lowercase letters,
digits, `_` or `-`: `image` for a single image, `post` and `pre` for a pair.
A dataset holds each input's chips in the asset `chips-<input name>`, and the
pipelines receive `dataset_chips` and `input_images` as `{input name: path}`.
MLM's [Model Input Object](https://github.com/stac-extensions/mlm/blob/v1.5.1/README.md#model-input-object)
doesn't define a field for an optional input. A prediction may leave out an
input marked `"fair:optional": true`: `input_images` then lacks it, and
`predict` must work without it. The first input is always required.
Each input's `description` labels its imagery tab in the fAIr picker, so keep
it to a few words; the map swipe shows input names.

### Output Requirements

fAIr only supports **vector output**. The model's final output must be
GeoJSON geometries of one of these types:

| Geometry type | Keyword   | Typical task                      |
| ------------- | --------- | --------------------------------- |
| `Polygon`     | `polygon` | Building footprints, land parcels |
| `LineString`  | `line`    | Roads, waterways                  |
| `Point`       | `point`   | Tree detection, POI extraction    |

`stac-item.json` must declare exactly which geometry type the model
produces via the `keywords` array. CI enforces that at least one of `polygon`,
`line`, or `point` is present.

Raster-only output (e.g. raw segmentation masks without vectorization) is
acceptable as an intermediate step, but the `post_processing_function` must
ultimately convert to one of the supported geometry types for downstream
consumption.

Each prediction feature carries properties the STAC item declares, using MLM
[data variables](https://github.com/stac-extensions/mlm#data-variables). Add a
second `mlm:output` entry for the post-processed features with a `variables`
list, a `result.dim_order` of `["batch", "variables"]`, and the
`classification:classes` of the predicted features. Describe each variable in
`cube:variables` and the features in a `geometry` dimension of
`cube:dimensions`, and list the
[datacube extension](https://github.com/stac-extensions/datacube) in
`stac_extensions`. The class variable holds the class `value` and declares
those values in its `values` list. Every model also declares a `confidence`
variable with an `extent` of `[0, 1]`. Declare every property the features
carry, and leave out properties that repeat the class, such as a class name.

The output's `result.data_type` is one type for the whole row. When the
variables differ in type, give each variable its own `data_type` in
`cube:variables` and read types from there. A variable holding text omits
`data_type` and lists its allowed text in `values`.

```json title="Prediction variables in stac-item.json"
"cube:dimensions": {
  "features": { "type": "geometry", "bbox": [-180, -90, 180, 90], "geometry_types": ["Polygon"] }
},
"cube:variables": {
  "class": { "dimensions": ["features"], "type": "data", "values": [1], "data_type": "uint8" },
  "confidence": { "dimensions": ["features"], "type": "data", "extent": [0, 1], "data_type": "float32" }
}
```

The integration test fails when a prediction feature misses a declared
variable or carries an undeclared class value. The fAIr frontend colours
predictions by `color_hint`, builds the legend from class titles, and shows the
declared variables on hover.

### Sample Dataset

Each trainable model ships a small sample in `models/<your_model>/sample/`
that CI trains and predicts on. Build it from the model's
[`fair:preview`](#fairpreview):

```bash
uv run --extra serve --extra bundle fair dataset build \
  --from-preview models/your_model/stac-item.json \
  --out models/your_model/sample
```

Labels come from OSM, filtered by the model classes'
[`fair:osm_tags`](#fairosm_tags). To use other labels, add `--labels
labels.geojson --labels-license <SPDX>`; each feature names its class in a
`class` property, such as `"class": "waste"`. Labels with the class in other
properties take `--class-property`, comma-separated for several, such as
`building,destroyed:building`; each feature needs at least one.
`fair dataset build --help` lists the other options.

The folder holds `stac-item.json`, one Cloud Optimized GeoTIFF per input named
after it (`image.tif`, or `pre.tif` and `post.tif`) and `labels.parquet`
(GeoParquet). Fill in `description` and `label:description` in the item, then
commit the folder with the model. `fair.sample.unpack_sample` writes it out as the
layout pipelines read: `chips-<input>/` folders of `OAM-<x>-<y>-<z>.tif` chips and
`labels/labels.geojson`.

`just validate` checks the sample. It fails when the sample is missing, over
5 MiB, holds fewer than 25 chips per input (the number CI times `predict` on, see
[CI Checks](#ci-checks)), fails STAC validation, doesn't match the model's inputs
or has labels outside the model's classes.

## Prerequisites

A contribution needs:

- A working ML model for geospatial feature extraction (buildings, roads, trees, etc.)
- Pretrained weights that are publicly downloadable or distributable
- Familiarity with Docker and Python packaging

## License

!!! danger "Required: License"

    The model **must** use one of these licenses:

    | License | SPDX identifier |
    | --- | --- |
    | GNU AGPL v3 | `AGPL-3.0-only` |
    | MIT | `MIT` |
    | Apache 2.0 | `Apache-2.0` |
    | BSD 3-Clause | `BSD-3-Clause` |
    | Creative Commons Attribution 4.0 | `CC-BY-4.0` |
    | Creative Commons Attribution-ShareAlike 4.0 | `CC-BY-SA-4.0` |
    | Creative Commons Attribution-NonCommercial 4.0 | `CC-BY-NC-4.0` |
    | Creative Commons Attribution-NonCommercial-ShareAlike 4.0 | `CC-BY-NC-SA-4.0` |
    | Creative Commons Zero 1.0 | `CC0-1.0` |
    | Open Data Commons Open Database License 1.0 | `ODbL-1.0` |
    | Any other license, linked with `rel: license` | `other` |

    The license is declared in `stac-item.json` under `properties.license`.
    For a license outside this list, set `other` and add a `license` link to
    its text. CI rejects any other value. Local models fine-tuned from a model
    carry its `license`.

## Directory Structure

Create a subdirectory under `models/` named after the model (lowercase,
underscores for spaces, must be a valid Python package name):

```text title="Model directory structure"
models/your_model/
  pipeline.py          # ZenML pipeline with training + inference
  predict.py           # predict, preprocess and postprocess, without ZenML
  Dockerfile           # Self-contained runtime environment
  stac-item.json       # STAC MLM item (model metadata)
  README.md            # Model overview, limitations, citation
  sample/              # Sample dataset for CI (trainable models)
  tests/
    conftest.py        # generate_toy_dataset fixture
    test_steps.py      # Step-level tests
```

## pipeline.py

`pipeline.py` must export two `@pipeline`-decorated
functions that the platform discovers and dispatches automatically (one for a
[prediction-only model](#prediction-only-models)).

### Required Exports

The signatures are the contract, so use these exact argument names.

CI AST-parses `pipeline.py` and `tests/test_steps.py` (via
`fair/utils/model_validator.py`) and fails when any of these names are missing:

| Export                                                                              | Kind        | CI check                           |
| ----------------------------------------------------------------------------------- | ----------- | ---------------------------------- |
| `training_pipeline`                                                                 | `@pipeline` | AST check in `pipeline.py`         |
| `inference_pipeline`                                                                | `@pipeline` | AST check in `pipeline.py`         |
| `split_dataset`                                                                     | `@step`     | AST check in `pipeline.py`         |
| `test_split_dataset`, `test_train_model`, `test_evaluate_model`, `test_export_onnx` | functions   | AST check in `tests/test_steps.py` |

### Prediction-only models

A model with an ONNX file and without training code can be contributed for
predictions only. Its `stac-item.json` omits `mlm:training` and may omit
`checkpoint`, `fair:metrics_spec` and `fair:split_spec`; the `model` asset
(the ONNX file) and `mlm:inference` are required. Such a model cannot be
finetuned: the platform refuses training requests for it.

Live predictions run in the `inference` image. Batch predictions run as a ZenML
pipeline, which needs the full toolchain image built from the Dockerfile `runtime`
target (CI builds that target for every model); reference it in a
`batch-inference` asset with the role `mlm:inference-runtime`. Without that asset
the model serves live predictions only.

CI checks less for these models: `pipeline.py` needs `inference_pipeline`, and
`tests/test_steps.py` needs `test_run_inference`. The image build workflow builds
the `test`, `runtime` and `inference` targets and smoke-tests the `inference`
image, and the single-model training workflow is skipped.

The following are wired by convention or referenced from the STAC item, so their
names must match what the STAC item and serving runtime reference. CI checks that
`predict.py` exposes `predict`; it doesn't check `preprocess` or `postprocess`:

| Export        | Kind     | Wired to                                         |
| ------------- | -------- | ------------------------------------------------ |
| `preprocess`  | function | `mlm:input[].pre_processing_function`            |
| `postprocess` | function | `mlm:output[].post_processing_function`          |
| `predict`     | function | Live HTTP serving and batch `run_inference` step |

These three live in `predict.py`, and `pipeline.py` imports them from it. Live
serving imports `predict.py` alone, from an image with `fair-py-ops[serve]`,
which leaves out ZenML and mlflow. So `predict.py`, and every module of the model
it imports, must not import `zenml`, `mlflow`, `fair.zenml` or `fair.client`.
`scripts/validate_model.py` checks this. Helpers that training and prediction
share go in their own module, such as `grid.py` in
`yolo_swag_waste_grid_segmentation`.

```python title="pipeline.py contract"
from typing import Annotated, Any
from zenml import pipeline, step

from .predict import postprocess, predict, preprocess

@pipeline
def training_pipeline(
    base_model_weights: str,
    dataset_chips: dict[str, str],
    dataset_labels: str,
    num_classes: int,
    hyperparameters: dict[str, Any],
) -> None: ...

@pipeline
def inference_pipeline(
    model_uri: str,
    input_images: dict[str, str],
    inference_params: dict[str, Any] | None = None,
) -> None: ...

@step
def split_dataset(
    dataset_chips: dict[str, str],
    dataset_labels: str,
    hyperparameters: dict[str, Any],
) -> Annotated[dict[str, Any], "split_info"]: ...

```

```python title="predict.py contract"
from typing import Any

def preprocess(image_path: Any) -> Any: ...
def postprocess(raw_output: Any) -> Any: ...

def predict(
    session: Any,
    input_images: dict[str, str],
    params: dict[str, Any],
) -> dict[str, Any]: ...
```

### Training flow

```mermaid
flowchart LR
    A[split_dataset] -->|split_info| B[train_model]
    A -->|split_info| C[evaluate_model]
    B -->|trained_model| C
    B -->|trained_model| D[export_onnx]
    C -.->|metrics| E([ZenML + MLflow])
    D -.->|onnx path| E
```

| Step             | Purpose                                                 |
| ---------------- | ------------------------------------------------------- |
| `split_dataset`  | Split data, log metadata, return `split_info`           |
| `train_model`    | Train on **train split only**                           |
| `evaluate_model` | Evaluate on **val split only**, log metrics             |
| `export_onnx`    | Export ONNX, validate with `onnx.checker.check_model()` |

The `split_info` dict returned by `split_dataset` is passed as a dependency
to both `train_model` and `evaluate_model`. This dependency orders the steps and makes both
steps reconstruct the same split.

!!! warning "Train on train, evaluate on val"

    Evaluating on training data produces inflated metrics that do not
    reflect real-world performance. Always use `split_info` to reconstruct
    the same split deterministically in both steps.

!!! tip "Instrumentation"

    Wrap `train_model` with `fair.zenml.instrumentation.mlflow_training_context`
    to auto-log params and metrics to MLflow, and use `zenml.log_metadata()`
    to attach metadata to the ZenML model version.

!!! example "Assembling training_pipeline"

    ```python
    @pipeline
    def training_pipeline(
        base_model_weights: str,
        dataset_chips: dict[str, str],
        dataset_labels: str,
        num_classes: int,
        hyperparameters: dict[str, Any],
    ) -> None:
        split_info = split_dataset(dataset_chips, dataset_labels, hyperparameters)
        trained = train_model(
            dataset_chips, dataset_labels, base_model_weights,
            hyperparameters, split_info, num_classes,
        )
        evaluate_model(
            trained, dataset_chips, dataset_labels,
            hyperparameters, split_info, base_model_weights, num_classes,
        )
        export_onnx(trained_model=trained, hyperparameters=hyperparameters)
    ```

#### split_dataset

Single source of truth for how data is divided into train/val. Read
`val_ratio`, and `split_seed` where declared, from `hyperparameters`, run the model's splitting
strategy, log metadata, and return a `split_info` dict for downstream
steps. CI enforces its presence via AST parsing.

```python
@step
def split_dataset(
    dataset_chips: dict[str, str],
    dataset_labels: str,
    hyperparameters: dict[str, Any],
) -> Annotated[dict[str, Any], "split_info"]:
    val_ratio = hyperparameters.get("val_ratio", 0.2)
    seed = hyperparameters.get("split_seed", 42)

    train, val = my_split_logic(dataset_chips["image"], dataset_labels, val_ratio, seed)

    split_info = {
        "strategy": "random",
        "val_ratio": val_ratio,
        "seed": seed,
        "train_count": len(train),
        "val_count": len(val),
        "train_chip_names": [chip.name for chip in train],
        "val_chip_names": [chip.name for chip in val],
        "description": "...",
    }
    log_metadata(metadata={"fair/split": split_info})
    return split_info
```

`split_info` contains the keys below.

| Key                                  | Type   | Description                                                                                                                                                           |
| ------------------------------------ | ------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `strategy`                           | string | `"random"`, `"spatial"`, or custom                                                                                                                                    |
| `val_ratio`                          | float  | Actual validation ratio used                                                                                                                                          |
| `seed`                               | int    | Random seed for reproducibility                                                                                                                                       |
| `train_count`                        | int    | Number of training samples                                                                                                                                            |
| `val_count`                          | int    | Number of validation samples                                                                                                                                          |
| `description`                        | string | Human-readable explanation                                                                                                                                            |
| `train_chip_names`, `val_chip_names` | list   | Chip file names in each split, ending in the tile's `x-y-z` (zoom last), for example `OAM-24134-13734-15.tif`. Required unless `split_areas` gives that split.        |
| `test_chip_names`                    | list   | Optional. Chip file names in the test split                                                                                                                           |
| `split_areas`                        | dict   | GeoJSON geometries in EPSG:4326 keyed `train`, `val`, `test`; overrides the chip names for that split. Use it when the model splits something other than whole chips. |

Promotion publishes each split's area as one feature of the local model's
`splits` asset, a GeoJSON FeatureCollection. The area is the split's
`split_areas` geometry or the union of its chip tiles. Each feature carries
`ml-aoi:split` (`train`, `validate` or `test`), a field
[ML-AOI v0.2.0](https://github.com/stac-extensions/ml-aoi/tree/v0.2.0) defines on items.
Promotion fails if `split_info` lacks a train or a val area, if a chip name
doesn't end in a valid x-y-z tile, if a `split_areas` geometry is invalid or
falls outside EPSG:4326 bounds, or if any two areas overlap. Areas may share
edges.

`split_dataset` logs `split_info` as `fair/split` metadata, and promotion
publishes it on the local model item as `fair:split`, without the chip names
and `split_areas`.

#### train_model

Build (or load) the model from `base_model_weights`, loop over the
**train split only** (reconstructed from `split_info`), and return the
trained model. Wrap the loop in `mlflow_training_context` so params and
per-epoch metrics land in MLflow automatically.

```python
@step
def train_model(
    dataset_chips: dict[str, str],
    dataset_labels: str,
    base_model_weights: str,
    hyperparameters: dict[str, Any],
    split_info: dict[str, Any],
    num_classes: int,
) -> Annotated[Any, "trained_model"]:
    with mlflow_training_context(hyperparameters, ...):
        model = build_model(base_model_weights, num_classes)
        train_loader = build_loader(
            dataset_chips["image"], dataset_labels, split_info, split="train"
        )
        for epoch in range(hyperparameters["epochs"]):
            loss = run_epoch(model, train_loader)
            mlflow.log_metric("train_loss", loss, step=epoch)
    return model.cpu()
```

Must:

- Read only the **train** portion implied by `split_info`
- Apply `freeze_encoder`, `max_grad_norm`, `scheduler`, etc. from `hyperparameters`
- Return the trained model, as an in-memory object or as checkpoint bytes

#### evaluate_model

Reconstruct the **val split** deterministically from `split_info`, run
inference, compute task-appropriate metrics, and publish them so the
platform can copy them onto the promoted local model STAC item.

```python
@step
def evaluate_model(
    trained_model: Any,
    dataset_chips: dict[str, str],
    dataset_labels: str,
    hyperparameters: dict[str, Any],
    split_info: dict[str, Any],
    base_model_weights: str,
    num_classes: int,
) -> Annotated[dict[str, Any], "metrics"]:
    val_loader = build_loader(
        dataset_chips["image"], dataset_labels, split_info, split="val"
    )
    metrics = compute_metrics(trained_model, val_loader)
    log_evaluation_results(metrics)
    log_baseline_metrics(compute_metrics(build_model(base_model_weights, num_classes), val_loader))
    return metrics
```

The step also scores `base_model_weights` on the same val split and logs the
result with `fair.zenml.metrics.log_baseline_metrics`. Publishing copies it
to the local model as `fair:baseline_metrics`, so users can see how much the
fine-tuning changed each metric. It must include every key in `fair:metrics_spec`.

!!! warning "Metric keys must match `fair:metrics_spec`"

    The keys this step returns are the keys the platform copies onto the
    promoted STAC item. They must match the entries declared in
    `fair:metrics_spec`. For per-class IoU, use the names from
    `classification:classes` (e.g. `iou_building`), not numeric indices
    like `iou_class_0`. Publishing fails when a key declared in
    `fair:metrics_spec` is missing from the returned metrics.

#### export_onnx

Export the trained model to ONNX for downstream inference runtimes and
validate the result with `onnx.checker.check_model()`. CI relies on a
valid ONNX file being produced by this step.

```python
@step
def export_onnx(
    trained_model: Any,
    hyperparameters: dict[str, Any],
) -> Annotated[bytes, "onnx_model"]:
    chip_size = hyperparameters.get("chip_size", 256)
    dummy = torch.randn(1, 3, chip_size, chip_size)
    _, path = tempfile.mkstemp(suffix=".onnx")
    try:
        torch.onnx.export(
            trained_model.cpu().eval(),
            (dummy,),
            path,
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
            opset_version=18,
        )
        onnx.checker.check_model(path)
        return Path(path).read_bytes()
    finally:
        Path(path).unlink(missing_ok=True)
```

!!! danger "Return bytes, not a path string"

    `export_onnx` must return `Annotated[bytes, "onnx_model"]`. ZenML's
    default `str` materializer persists the path string itself, not the
    file it points to. Returning bytes ensures the ONNX file content is
    stored in the artifact store.

#### Tuned inference parameters (optional)

A step may return `Annotated[dict[str, Any], "recommended_inference_params"]`:
inference parameters fitted to the user's data, keyed without the `inference.`
prefix. Promotion writes each value into the local model's `mlm:hyperparameters`
as `inference.<key>`, so it becomes that model's default. Promotion fails when
`inference.<key>` isn't in the base model's `mlm:hyperparameters`, or when the
value breaks the key's `fair:hyperparameters_spec` entry. Without this artifact,
the local model keeps the base model's inference defaults.

??? info "Auto-injected training parameters"

    The platform injects these into `training_pipeline` from the STAC
    items. The pipeline signature must accept them; don't declare
    them in `mlm:hyperparameters`.

    | Parameter | Source |
    |---|---|
    | `model_name` | User input (ZenML model name) |
    | `base_model_id` | Base model STAC item ID |
    | `dataset_id` | Dataset STAC item ID |
    | `num_classes` | `len(classification:classes)` |
    | `class_names` | `classification:classes[].name` |
    | `chip_size` | `mlm:input[0].input.shape[-1]` |
    | `dataset_chips` | `{input name: chips href}` for each `mlm:input`, from the dataset's `chips-<input name>` assets |
    | `dataset_labels` | Dataset `labels` asset href |

### Inference flow

Inference runs on ONNX via a single `predict(session, input_images, params)`
function, where `input_images` maps each `mlm:input` name that has imagery to a directory of
that input's chips. The same function powers three paths:

| Path                     | Entrypoint                                                     | Runtime                         |
| ------------------------ | -------------------------------------------------------------- | ------------------------------- |
| Live HTTP serving        | Knative service, `fair/serve/base.py` routes `POST /predict`   | distroless image, scale-to-zero |
| Batch (`client.predict`) | `inference_pipeline`, its `run_inference` step, `predict(...)` | ZenML image                     |
| Local / test             | Direct call to `predict(...)` with a stubbed ONNX session      | any                             |

A live request gives `imagery` as `{input name: template URL}`, or `image_uri`
for the `image` input. Batch predictions take per-request `params`, each an
`inference.` key of `mlm:hyperparameters` with a `fair:hyperparameters_spec` entry.

### Serving a model

Registering a base model deploys its Knative service first. `<item>` is `models/<model>/stac-item.json`:

| Command                            | Purpose                                          |
| ---------------------------------- | ------------------------------------------------ |
| `fair basemodel pin <item>`        | Pin image tags to digests                        |
| `fair basemodel register <item>`   | Deploy the Knative service and register the item |
| `fair knative status <model-name>` | Show the service status                          |
| `fair knative reconcile --prune`   | Match services to active STAC base models        |

With a STAC API, `fair basemodel register` pins the `mlm:training` and
`mlm:inference` images to digests. When the cluster is reachable, it deploys the
service and checks `https://<model>.predict.$FAIR_PREDICT_DOMAIN/health`.
Publication requires a 200 response. If `FAIR_PREDICT_DOMAIN` is unset, the
check is skipped. `fair knative register` only deploys the service.

Set `FAIR_KNATIVE_TAG` (for example, to `staging`) to serve the model at
`https://<tag>-<model>.predict.$FAIR_PREDICT_DOMAIN` without changing the live
route.

These item properties set the resources of one serving pod. Unset ones take the
defaults below, from
[`knative-service.yaml`](https://github.com/hotosm/fAIr-models/blob/develop/fair/infra/knative-service.yaml);
a template set by `FAIR_KNATIVE_TEMPLATE` replaces the defaults.
Offline prediction pods on CPU read the same four `fair:cpu_*` and `fair:memory_*`
properties. When they are unset, the pods request 1Gi of memory, limit it to 2Gi
and don't set CPU. GPU pods ignore these properties.

| Property              | Default | Sets                                                                                                   |
| --------------------- | ------- | ------------------------------------------------------------------------------------------------------ |
| `fair:cpu_request`    | `500m`  | CPU reserved for the pod; needs `fair:cpu_limit`                                                       |
| `fair:cpu_limit`      | `2`     | CPU the pod may use, `100m` to `4`; below `500m`, also set `fair:cpu_request` no higher than it        |
| `fair:memory_request` | `1Gi`   | Memory reserved for the pod, in `Gi`; needs `fair:memory_limit`                                        |
| `fair:memory_limit`   | `3Gi`   | Memory the pod may use, `0.5Gi` to `16Gi`; needs `fair:memory_request`                                 |
| `fair:min_scale`      | `0`     | Pods kept running when idle; `1` keeps one pod warm                                                    |
| `fair:node_pool`      | unset   | Value of the node label named by `FAIR_KNATIVE_NODE_SELECTOR_KEY`; ignored when that variable is unset |

A pod whose requests exceed every node's free CPU or memory
[stays Pending](https://kubernetes.io/docs/concepts/configuration/manage-resources-containers/#my-pods-are-pending-with-event-message-failedscheduling),
so keep requests small and raise a limit only when `predict` needs it.

=== "inference_pipeline"

    ```python
    @step
    def run_inference(
        model_uri: str,
        input_images: dict[str, str],
        inference_params: dict[str, Any],
    ) -> Annotated[dict[str, Any], "predictions"]:
        from fair.serve.base import load_session
        session = load_session(model_uri)
        return predict(session, input_images, inference_params)

    @pipeline
    def inference_pipeline(
        model_uri: str,
        input_images: dict[str, str],
        inference_params: dict[str, Any] | None = None,
    ) -> None:
        run_inference(
            model_uri=model_uri,
            input_images=input_images,
            inference_params=inference_params or {},
        )
    ```

=== "predict"

    ```python
    def predict(
        session: onnxruntime.InferenceSession,
        input_images: dict[str, str],
        params: dict[str, Any],
    ) -> dict[str, Any]:
        # 1. Iterate over image files in input_images["image"]
        # 2. For each: preprocess, run session, decode
        # 3. Return {"type": "FeatureCollection", "features": [...]}
        ...
    ```

The `predict` function always returns a GeoJSON FeatureCollection. Valid
`params` keys and whether they are required are declared in
`mlm:hyperparameters` using the `inference.` prefix (see
[Hyperparameters](#hyperparameters) below).

### Pre/post processing & weights

Three module-level helpers are referenced from the STAC item by dotted
path. Keep their bodies small. They should only wrap the model's existing ML
code.

=== "preprocess"

    Turn a chip path into a model-ready tensor. Referenced from
    `mlm:input[].pre_processing_function`.

    ```python
    def preprocess(image_path: Any, chip_size: int) -> Any:
        # 1. open RGB GeoTIFF
        # 2. normalize uint8 → float32 in [0, 1]
        # 3. resize to (chip_size, chip_size) if needed
        tensor = ...
        return tensor
    ```

=== "postprocess"

    Convert raw model output to decoded predictions (labels / masks /
    boxes). Referenced from `mlm:output[].post_processing_function`.

    ```python
    def postprocess(raw_output: Any) -> Any:
        # threshold / NMS / decode however your task needs
        return predictions
    ```

=== "\_download_checkpoint"

    Download the checkpoint from its HTTPS URL to a local temp file.
    All checkpoint hrefs must be direct HTTPS URLs; framework enums
    and short names are not supported.

    ```python
    def _download_checkpoint(url: str) -> Path:
        from upath import UPath

        local = Path(tempfile.mkdtemp()) / UPath(url).name
        local.write_bytes(UPath(url).read_bytes())
        return local
    ```

!!! info "Data resolution"

    Training data lives in S3 (prod) or the local filesystem (dev). Use
    `fair.utils.data.resolve_directory` and `fair.utils.data.resolve_path`.
    Both return local `Path` objects transparently. **Never hardcode
    paths. Never bake data into Docker images.**

## Dockerfile

The Dockerfile must be self-contained and use five named stages:

```mermaid
flowchart LR
    A[builder<br/>uv pip install deps] --> B[runtime<br/>framework + fair-py-ops]
    B --> C[test<br/>+ fair-py-ops test extras]
    B -.->|pushed to registry| D([ghcr.io])
    C -.->|used by CI| E([pytest])
```

| Stage               | Purpose                                                                                               |
| ------------------- | ----------------------------------------------------------------------------------------------------- |
| `builder`           | Install and compile all training/batch dependencies                                                   |
| `runtime`           | Production training and batch image (ML framework and fair-py-ops)                                    |
| `test`              | Extends `runtime` with `fair-py-ops[test]` (pytest and zenml[server]) for CI                          |
| `inference-builder` | Build the serving virtualenv (`fair-py-ops[serve]` and model inference libs) for the distroless stage |
| `inference`         | Distroless ONNX serving image (`fair-py-ops[serve]` only)                                             |

The `inference` stage uses a two-step distroless build (the `inference-builder`
venv copied into `gcr.io/distroless/python3-debian12:nonroot`) so live serving cold
starts and image sizes stay small. It installs only `fair-py-ops[serve]` plus
the model's inference-specific libs (rasterio, pyproj, numpy, Pillow, etc.)
and copies `predict.py` and the modules it imports into `/app/models/{name}/`. It sets
`ENTRYPOINT ["/app/.venv/bin/python", "-m", "uvicorn"]` with
`CMD ["fair.serve.base:create_app", "--factory", "--host", "0.0.0.0", "--port", "8080"]`.

Requirements:

1. Use `uv pip install` in the builder (not bare `pip`)
2. Set `ARG FAIR_PY_OPS_VERSION=<version>` above the first `FROM`. Each stage that installs fair-py-ops repeats the bare `ARG FAIR_PY_OPS_VERSION` and installs `fair-py-ops[<extras>]==${FAIR_PY_OPS_VERSION}`, so a release bump changes one line
3. The `builder` installs `fair-py-ops[k8s,serve]`, the `test` stage `fair-py-ops[test]` via `uv pip install --system`, and the `inference-builder` `fair-py-ops[serve]`
4. Set `ENTRYPOINT ["/usr/local/bin/python"]`
5. Never install test dependencies in the `runtime` stage

CI builds `--target test` to run tests, then pushes the `runtime` and `inference` images.

See any existing model Dockerfile (e.g. `models/lundai_convnext_buildings/Dockerfile`)
for the full pattern.

## Testing

Each model needs a `tests/` directory with at least these two files:

- `conftest.py`: for a trainable model, a `create_toy_data(root)` helper, which `models/test_integration.py` calls to build toy chips and labels, and a session-scoped `generate_toy_dataset` fixture that wraps it.
- `test_steps.py`: `test_split_dataset`, `test_train_model`, `test_evaluate_model` and `test_export_onnx` for a trainable model, or `test_run_inference` for a prediction-only model. `fair/utils/model_validator.py` enforces these.

The shared `models/conftest.py` provides `toy_chips`, `toy_labels` and `base_hyperparameters`, built on `generate_toy_dataset`. The model's `conftest.py` can add its own fixtures.

=== "conftest.py"

    ```python title="tests/conftest.py (skeletal)"
    import pytest

    def create_toy_data(root):
        chips_dir = root / "chips"
        labels_dir = root / "labels"
        make_toy_chips(chips_dir, count=4)
        make_toy_labels(labels_dir, count=4)
        return {
            "chips": str(chips_dir),
            "labels": str(labels_dir),
            "dataset_stac_item": build_toy_dataset_item(chips_dir, labels_dir),
        }

    @pytest.fixture(scope="session")
    def generate_toy_dataset(tmp_path_factory):
        return create_toy_data(tmp_path_factory.mktemp("toy"))
    ```

=== "test_steps.py"

    ```python title="tests/test_steps.py (skeletal)"
    from models.your_model.pipeline import (
        split_dataset, train_model, evaluate_model, export_onnx,
    )

    def test_split_dataset(generate_toy_dataset, base_hyperparameters):
        info = split_dataset.entrypoint(
            {"image": generate_toy_dataset["chips"]},
            generate_toy_dataset["labels"],
            base_hyperparameters,
        )
        assert info["train_count"] > 0 and info["val_count"] > 0

    def test_train_model(generate_toy_dataset, base_hyperparameters):
        ...  # run train_model.entrypoint on the toy split, assert non-null output

    def test_evaluate_model(...): ...
    def test_export_onnx(...): ...
    ```

See `models/lundai_convnext_buildings/tests/` and
`models/yolo_swag_waste_grid_segmentation/tests/` for complete working examples.

Run the tests locally with `just example <your_model>`, which exercises the
full register, finetune, promote and predict path against the local compose
stack. CI re-runs `tests/test_steps.py` and `models/test_integration.py`
inside the model's Docker image (see [CI Checks](#ci-checks)).

### Trying a model in fAIr

`just try` puts the base and fine-tuned models in a local fAIr try-now page. It needs Docker, `git`,
`uv` and `just`. It is tested on Linux only.

| Command                | Purpose                                                                                        |
| ---------------------- | ---------------------------------------------------------------------------------------------- |
| `just try <model>`     | Try a model folder under `models/`                                                             |
| `just try <PR number>` | Try the model a pull request changes. Its code gets the Docker socket, so read the diff first. |

It starts fAIr with Docker Compose, builds and serves the model images, registers the base model,
fine-tunes it on the sample and publishes the result. A run ends by printing the try-now URL and both model names.

1. Open `http://localhost:8000/try-fair`. fAIr signs in automatically with its development token.
2. Switch to Advanced mode and pick the base model.
3. Move the map to an area and click Map, then repeat with the fine-tuned model.

![fAIr try-now in Advanced mode with a model selected](images/try-advanced.jpg)

A fine-tune on the sample only shows that the pipeline runs. To compare the two models, pass your own
labels and imagery with the `--labels` and `--imagery` options. A model with several inputs takes
`--imagery name=URL` once per `mlm:input` name it has imagery for, for example `--imagery 'pre=...' --imagery 'post=...'`.
`just try --help` lists the other options.

## stac-item.json

The STAC item is the model's metadata card. It follows the
[STAC MLM Extension v1.5.1](https://github.com/stac-extensions/mlm) and is
validated by CI against the platform's requirements schema.

??? note "Required Extensions"

    ```json
    "stac_extensions": [
        "https://stac-extensions.github.io/mlm/v1.5.1/schema.json",
        "https://stac-extensions.github.io/version/v1.2.0/schema.json",
        "https://stac-extensions.github.io/classification/v2.0.0/schema.json",
        "https://stac-extensions.github.io/file/v2.1.0/schema.json",
        "https://stac-extensions.github.io/raster/v1.1.0/schema.json"
    ]
    ```

### Required Properties

| Property                | Type     | Description                                                                                            |
| ----------------------- | -------- | ------------------------------------------------------------------------------------------------------ |
| `title`                 | string   | Human-readable model name (shown in catalog UI)                                                        |
| `description`           | string   | One-paragraph summary of the model and its intended use                                                |
| `mlm:name`              | string   | Model identifier (matches directory name)                                                              |
| `mlm:architecture`      | string   | Architecture name (e.g. `UNet`, `YOLOv8`)                                                              |
| `mlm:tasks`             | string[] | One or more of: `semantic-segmentation`, `instance-segmentation`, `object-detection`, `classification` |
| `mlm:framework`         | string   | `PyTorch`, `TensorFlow`, or `scikit-learn`                                                             |
| `mlm:framework_version` | string   | Framework version                                                                                      |
| `mlm:pretrained`        | boolean  | Whether pretrained weights are used                                                                    |
| `mlm:input`             | object[] | Input specification with `pre_processing_function`                                                     |
| `mlm:output`            | object[] | Output specification with `post_processing_function` and `classification:classes`                      |
| `mlm:hyperparameters`   | object   | Default training hyperparameters                                                                       |
| `keywords`              | string[] | Feature tags, task and output geometry type                                                            |
| `version`               | string   | Semantic version (start with `"1"`)                                                                    |
| `license`               | string   | SPDX license identifier, or `other` with a `license` link                                              |
| `providers`             | object[] | Organisations behind the model, each with `name` and `roles`                                           |
| `fair:metrics_spec`     | object[] | Evaluation metrics vocabulary, required with `mlm:training` (see below)                                |
| `fair:split_spec`       | object   | Train/val split specification, required with `mlm:training` (see below)                                |

Optionally, set `mlm:pretrained_source` to the origin of the pretrained weights: a URL to the
paper/dataset/checkpoint, or a descriptive string when a canonical URL doesn't exist.

Optionally, set [`gsd`](https://github.com/radiantearth/stac-spec/blob/master/commons/common-metadata.md#gsd)
to the ground resolution, in metres per pixel, of the imagery the model trained on. If it varies, use
the most common value. fAIr shows it as the model's resolution. A local model takes `gsd` from its
training dataset. fair-py-ops sets the dataset's `gsd` at registration from its chip size and the
first chip's file name, which must end in an `x-y-z` web tile, such as `OAM-1234-5678-19.tif`.
Without both, the dataset and its local models don't get a `gsd`.

### fair:metrics_spec

The MLM extension does not define evaluation metrics semantics. `fair:metrics_spec`
fills this gap by declaring the meaning and storage location of each evaluation
metric the model produces during `evaluate_model`. Users need `fair:metrics_spec` to understand
what `"accuracy"` means (pixel accuracy? per-class? mean IoU?).

Each entry must declare:

| Field         | Type   | Description                                                                               |
| ------------- | ------ | ----------------------------------------------------------------------------------------- |
| `key`         | string | Key in the local model's `fair:metrics`, as `evaluate_model` returns it (e.g. `accuracy`) |
| `name`        | string | Human-readable metric name                                                                |
| `description` | string | Precise definition including averaging strategy                                           |

=== "Building segmentation"

    ```json title="fair:metrics_spec (dinov3s_buildings)"
    "fair:metrics_spec": [
        {"key": "pixel_iou", "name": "Pixel IoU", "description": "Building-class pixel IoU on the val split: sum of intersection pixels divided by sum of union pixels across all val chips."},
        {"key": "instance_precision", "name": "Instance Precision @ IoU>0.5", "description": "Fraction of predicted building instances that match a ground-truth instance at IoU>0.5 (panoptic-style matching via torchmetrics)."},
        {"key": "instance_recall", "name": "Instance Recall @ IoU>0.5", "description": "Fraction of ground-truth building instances matched by a prediction at IoU>0.5."},
        {"key": "instance_f1", "name": "Instance F1 @ IoU>0.5", "description": "Harmonic mean of instance precision and recall, micro-averaged across the val split."},
        {"key": "pred_avg_vertices", "name": "Predicted polygon avg vertices", "description": "Mean exterior vertex count across all predicted polygons after DP+MBR-safe regularisation, measured in each polygon's local UTM zone."},
        {"key": "pred_orthogonality", "name": "Predicted polygon orthogonality", "description": "Mean per-polygon fraction of edges within 5 degrees of the minimum-rotated-rectangle dominant axis. 1.0 = perfectly rectangular, near 0 = jagged/free-form."}
    ]
    ```

=== "Waste grid"

    ```json title="fair:metrics_spec (yolo_swag_waste_grid_segmentation)"
    "fair:metrics_spec": [
        {"key": "accuracy", "name": "Accuracy", "description": "Fraction of correctly classified grid cells across all classes in the evaluation dataset"},
        {"key": "waste_precision", "name": "Waste Precision", "description": "Fraction of grid cells predicted as waste that are labelled waste in the evaluation dataset"},
        {"key": "waste_recall", "name": "Waste Recall", "description": "Fraction of grid cells labelled waste in the evaluation dataset that are predicted as waste"},
        {"key": "waste_f1", "name": "Waste F1", "description": "Harmonic mean of waste precision and waste recall"}
    ]
    ```

When `evaluate_model` logs metrics via `log_metadata(infer_model=True)`, the platform
copies those values to the promoted local model STAC item. Class IoU keys use the
`classification:classes` names, e.g. `iou_background`, `iou_building` (not numeric
indices like `iou_class_0`).

!!! tip "Polygon outputs: also report object-level (cartographic) quality"

    For models whose `keywords` include `polygon` (segmentation and detection
    that emit building/road footprints), pixel IoU and box mAP alone do not
    capture cartographic quality. fAIr cares about how usable the predicted
    polygons are as map features: shape fidelity, boundary alignment, and
    one-to-one object matching against ground truth.

    Run [`polymetrics`](https://pypi.org/project/polymetrics/) on the
    prediction GeoJSON against a held-out reference and include the results
    in the PR:

    ```bash
    uvx polymetrics truth.geojson pred.geojson
    ```

    Use one of these reference datasets so results are comparable across
    contributions:

    - The **test split** of [`hotosm/vhr-building-segmentation`](https://huggingface.co/datasets/hotosm/vhr-building-segmentation)
      on Hugging Face (recommended for building models). Run inference over
      the test fraction only and score against its labels.

### fair:split_spec

The `fair:split_spec` property declares how the model expects training data
to be split into train and validation sets. `fair:split_spec` is **required** on a
trainable base model's item. CI validates its presence and structure.

| Field           | Type   | Description                                        |
| --------------- | ------ | -------------------------------------------------- |
| `strategy`      | string | Split strategy: `"random"`, `"spatial"`, or custom |
| `default_ratio` | float  | Recommended validation ratio (0 < ratio < 1)       |
| `seed`          | int    | Default random seed for reproducibility            |
| `description`   | string | Explanation of how the split works for this model  |

The split strategy depends on the task type:

| Task           | Strategy  | Description                                                                    |
| -------------- | --------- | ------------------------------------------------------------------------------ |
| Classification | `random`  | Seeded shuffle of sorted filenames, split at ratio boundary                    |
| Segmentation   | `spatial` | `RandomGeoSampler` for train, `GridGeoSampler` for val (non-overlapping tiles) |
| Detection      | `random`  | Last N% of sorted image IDs held out for validation                            |

=== "Spatial block"

    ```json title="fair:split_spec (dinov3s_buildings)"
    "fair:split_spec": {
        "strategy": "spatial",
        "default_ratio": 0.2,
        "seed": 42,
        "block_size": 4,
        "description": "Spatial block split on OAM-x-y-z tile coords: chips grouped into (x // block_size, y // block_size) blocks, whole blocks assigned to train or val. Non-OAM filenames fall back to a seeded random split."
    }
    ```

=== "Grid stratified"

    ```json title="fair:split_spec (yolo_swag_waste_grid_segmentation)"
    "fair:split_spec": {
        "strategy": "grid_5m_stratified_grouped",
        "default_ratio": 0.1,
        "seed": 42,
        "description": "Mosaic chips and build a 5 m x 5 m grid. Cells from each waste polygon and each background polygon remain in one split."
    }
    ```

Contributors can define custom split strategies as long as they document the
approach in `description` and implement the corresponding `split_dataset`
step. `val_ratio`, and `split_seed` where the model declares it, let users
override the defaults at finetuning time.

### fair:preview

The `fair:preview` object carries the standardized preview metadata the
try-now page uses to center the map, pick a zoom, and load the right imagery.
Set it to the place and imagery where the model performs best;
`fair dataset build --from-preview` builds the [sample dataset](#sample-dataset)
there.

| Field            | Type    | Description                                             |
| ---------------- | ------- | ------------------------------------------------------- |
| `center`         | float[] | Map center as `[lon, lat]`                              |
| `zoom`           | object  | `recommended`, `min` and `max` zoom levels              |
| `imagery`        | object  | Tile source: `url`, `type`, `name`, `attribution`       |
| `pre_imagery`    | object  | Tile source for a `pre` input, same fields as `imagery` |
| `bbox`           | float[] | Optional bounding box `[minx, miny, maxx, maxy]`        |
| `thumbnail_href` | string  | Optional URL to a static preview image                  |
| `place`          | object  | Optional `name`, `country`, `country_code`              |

```json title="fair:preview (dinov3s_buildings)"
"fair:preview": {
    "center": [-13.23723, 8.47532],
    "zoom": {"recommended": 19, "min": 14, "max": 22},
    "imagery": {
        "url": "https://tiles.openaerialmap.org/.../{z}/{x}/{y}",
        "type": "tms",
        "name": "OpenAerialMap - Freetown",
        "attribution": "OpenAerialMap"
    },
    "place": {"name": "Freetown", "country": "Sierra Leone", "country_code": "SL"}
}
```

### Keywords

The `keywords` array must include:

| Keyword  | Rule                                                                         |
| -------- | ---------------------------------------------------------------------------- |
| Feature  | At least one, such as `building`, `road`, `tree`, `water` or `landuse`       |
| Task     | At least one, matching the `mlm:tasks` values                                |
| Geometry | Exactly one of `polygon`, `line` or `point`, the geometry the model predicts |

Example: `["building", "semantic-segmentation", "polygon"]`

### fair:label_geometry_types

The geometry keyword is the geometry the model predicts and, by default, the
only label geometry it accepts. A model that trains on more label geometries
lists all of them, its keyword included, in `fair:label_geometry_types`.
Datasets with any other geometry fail the compatibility check that runs when a
fine-tune starts and in `just validate`.
[MLM](https://github.com/stac-extensions/mlm#task-enum) and the
[Label extension](https://github.com/stac-extensions/label) don't define a
field for the label geometry a model accepts.

```json title="fair:label_geometry_types (deepforest_tree)"
"keywords": ["tree", "object-detection", "polygon"],
"fair:label_geometry_types": ["point", "polygon"]
```

### mlm:total_parameters and fair:flops

Every base model's item states the size and compute cost of its `model` asset:

| Property               | Type    | Value                                                                                |
| ---------------------- | ------- | ------------------------------------------------------------------------------------ |
| `mlm:total_parameters` | integer | Number of floating-point weights in the ONNX model's initializers                    |
| `fair:flops`           | integer | FLOPs (2 x MACs) of the first ONNX run `predict` makes on the sample, batch included |

[MLM v1.5.1](https://github.com/stac-extensions/mlm/blob/v1.5.1/README.md#item-properties-and-collection-fields)
defines `mlm:total_parameters` and doesn't define a compute-cost field, so FLOPs go in
`fair:flops`. For a trainable model, CI measures both on the `model` asset and
fails on a mismatch ([CI Checks](#ci-checks)); the job summary prints the
measured values to copy in. A local model item copies both from its base model.

### fair:osm_tags

Datasets keep their source labels: OSM tags, or a `class` property in user-supplied
labels. When a fine-tune starts, fAIr sets `label` on each label to the `value`
of its matching class, taken from the first `mlm:output` with
`classification:classes`. The pipeline reads `label` from `dataset_labels`.

A label matches a class through the class's `fair:osm_tags`, or when a label
property's value equals the class `name`. `["*"]` accepts any value of the
tag.

```json title="fair:osm_tags (dinov3s_buildings)"
"classification:classes": [
  { "name": "background", "value": 0 },
  { "name": "building", "value": 1, "fair:osm_tags": { "building": ["*"] } }
]
```

When a dataset class matches nothing, the fine-tune stops and lists the classes
on both sides. Map them with `class_map`: each key is a dataset class as
`property=value`, from the dataset's `label:classes`, and each value is a model
class `name`. For example
`fair model train ... --class-map '{"roof=iron": "metal_sheet"}'`. The
[Classification extension](https://github.com/stac-extensions/classification#class-object)
doesn't define a field that links a class to OSM tags.

### Hyperparameters

The `mlm:hyperparameters` object in the STAC item declares default values
for **both** training and inference. Keys are **prefixed** so the platform
can route them to the right path:

| Prefix       | Goes to                                                                                          |
| ------------ | ------------------------------------------------------------------------------------------------ |
| `training.`  | `training_pipeline` (after `fair.params.training_params()` strips the prefix)                    |
| `inference.` | `predict(..., params=...)` and live HTTP `POST /predict` body (`fair.params.inference_params()`) |

When users finetune the model, the platform reads these defaults and
merges any user overrides into a generated YAML config (via
`fair.zenml.config.generate_training_config`). The platform then passes the YAML config
to the model's `training_pipeline`.

Example:

```json
"mlm:hyperparameters": {
    "training.epochs": 5,
    "training.batch_size": 4,
    "training.learning_rate": 0.0001,
    "inference.confidence_threshold": 0.5
}
```

Validation requires these keys in a base model's `mlm:hyperparameters`:

| Key                              | Purpose                                                                  |
| -------------------------------- | ------------------------------------------------------------------------ |
| `training.epochs`                | Training epochs, for a trainable model                                   |
| `training.batch_size`            | Training batch size, for a trainable model                               |
| `training.learning_rate`         | Optimizer learning rate, for a trainable model                           |
| `inference.confidence_threshold` | Minimum score to keep a prediction; its spec entry needs `min` and `max` |

`fair:hyperparameters_spec` holds at most 10 entries.

fAIr chips are 256 x 256; each model handles any internal resize to its native ONNX
input size inside `preprocess`.

`training_pipeline` receives all hyperparameters as a single
`hyperparameters: dict[str, Any]` argument. Each step reads values with
`hyperparameters.get("epochs", ...)` and applies defaults locally.
Validation is declared in the STAC item under `fair:hyperparameters_spec`,
**not** in the Python signature.

Each entry in `fair:hyperparameters_spec` declares:

| Field         | Description                                                    |
| ------------- | -------------------------------------------------------------- |
| `key`         | Hyperparameter name, must also appear in `mlm:hyperparameters` |
| `type`        | One of `int`, `float`, `str`, `bool`                           |
| `default`     | Default value                                                  |
| `min` / `max` | Bounds for numeric types                                       |
| `values`      | Allowed values for `str` with a fixed choice set               |
| `description` | Short human-readable explanation                               |

```json title="fair:hyperparameters_spec (excerpt)"
"fair:hyperparameters_spec": [
    {"key": "epochs", "type": "int", "default": 5, "min": 1, "max": 500, "description": "..."},
    {"key": "learning_rate", "type": "float", "default": 0.001, "min": 1e-5, "max": 1.0, "description": "..."},
    {"key": "scheduler", "type": "str", "default": "cosine", "values": ["cosine", "none"], "description": "..."}
]
```

The platform uses this spec to render the finetuning form, validate user
overrides at submission time, and populate the YAML config passed to
`training_pipeline`.

Declare `val_ratio`. The other split parameters are recommended, unless the
training framework manages them (for example Ultralytics):

| Parameter       | Required    | Description                                               |
| --------------- | ----------- | --------------------------------------------------------- |
| `val_ratio`     | Yes         | Fraction of data held out for validation (default 0.2)    |
| `split_seed`    | Recommended | Random seed for reproducible train/val split (default 42) |
| `scheduler`     | Recommended | LR scheduler: `"cosine"` or `"none"`                      |
| `max_grad_norm` | Recommended | Maximum gradient norm for clipping                        |

See the reference models under `models/` for working
`fair:hyperparameters_spec` and `mlm:hyperparameters` blocks.

The platform auto-extracts `chip_size` from `mlm:input[0].input.shape[-1]`
and `num_classes` from `classification:classes` length, so those don't need
to be duplicated in `mlm:hyperparameters` unless the model's defaults differ.

Each entry in `mlm:input` must declare exactly 3 RGB bands
(`shape: [-1, 3, H, W]`, `dim_order: [batch, bands, height, width]`,
`data_type: float32`) and a `pre_processing_function` pointing to the model's
`preprocess` entrypoint (`models.your_model.pipeline:preprocess`).

Each entry in `mlm:output` must declare `result` (shape, dim_order,
data_type), `classification:classes` (one entry per output class with
`name` and `value`), and a `post_processing_function` pointing to the model's
`postprocess` entrypoint.

=== "Building segmentation"

    ```json title="mlm:input / mlm:output (dinov3s_buildings)"
    "mlm:input": [{
        "name": "image",
        "bands": [{"name": "red"}, {"name": "green"}, {"name": "blue"}],
        "input": {
            "shape": [-1, 3, 256, 256],
            "dim_order": ["batch", "bands", "height", "width"],
            "data_type": "float32"
        },
        "pre_processing_function": {
            "format": "python",
            "expression": "models.dinov3s_buildings.pipeline:preprocess"
        }
    }],
    "mlm:output": [{
        "name": "segmentation logits",
        "tasks": ["semantic-segmentation"],
        "result": {
            "shape": [-1, 3, 256, 256],
            "dim_order": ["batch", "channel", "height", "width"],
            "data_type": "float32"
        },
        "classification:classes": [
            {"name": "background", "value": 0, "description": "Non-building pixels"},
            {"name": "building", "value": 1, "description": "Building footprints"}
        ],
        "post_processing_function": {
            "format": "python",
            "expression": "models.dinov3s_buildings.pipeline:postprocess"
        },
        "bands": []
    }]
    ```

=== "Waste grid"

    ```json title="mlm:input / mlm:output (yolo_swag_waste_grid_segmentation)"
    "mlm:input": [{
        "name": "image",
        "bands": [{"name": "red"}, {"name": "green"}, {"name": "blue"}],
        "input": {
            "shape": [-1, 3, 128, 128],
            "dim_order": ["batch", "bands", "height", "width"],
            "data_type": "float32"
        },
        "pre_processing_function": {
            "format": "python",
            "expression": "models.yolo_swag_waste_grid_segmentation.pipeline:preprocess"
        }
    }],
    "mlm:output": [{
        "name": "waste-segmentation",
        "tasks": ["semantic-segmentation"],
        "result": {
            "shape": [-1, 2],
            "dim_order": ["batch", "class"],
            "data_type": "float32"
        },
        "classification:classes": [
            {"name": "background", "value": 0},
            {"name": "waste", "value": 1}
        ],
        "post_processing_function": {
            "format": "python",
            "expression": "models.yolo_swag_waste_grid_segmentation.pipeline:postprocess"
        },
        "bands": []
    }]
    ```

### Required Assets

| Asset key       | Purpose                                                     | Required fields                                              |
| --------------- | ----------------------------------------------------------- | ------------------------------------------------------------ |
| `checkpoint`    | Pretrained torch weights (HTTPS URL)                        | `mlm:artifact_type` (e.g. `torch.save`)                      |
| `model`         | ONNX model _(required for trainable and local models)_      | `mlm:artifact_type`: `onnx`                                  |
| `source-code`   | Link to model source code (git URL)                         | `mlm:entrypoint` (e.g. `models.your_model.pipeline:predict`) |
| `mlm:training`  | Training Docker image _(optional, omit for inference-only)_ | `href` = Docker image reference                              |
| `mlm:inference` | Inference Docker image                                      | `href` = Docker image reference                              |
| `readme`        | Model documentation (README.md)                             | _(none)_                                                     |

??? example "Concrete assets block"

    ```json title="stac-item.json (assets excerpt)"
    "assets": {
        "checkpoint": {
            "href": "https://huggingface.co/kshitijrajsharma/dinov3-hot-buildings/resolve/main/dinov3s_upernet_hot.ckpt",
            "type": "application/octet-stream; framework=pytorch",
            "title": "Pretrained Lightning checkpoint (decoder fine-tuned on HOT VHR)",
            "roles": ["mlm:model", "mlm:weights"],
            "mlm:artifact_type": "torch.save"
        },
        "source-code": {
            "href": "https://github.com/hotosm/fAIr-models/tree/develop/models/dinov3s_buildings",
            "type": "text/html",
            "roles": ["code"],
            "mlm:entrypoint": "models.dinov3s_buildings.pipeline:run_inference"
        },
        "mlm:training": {
            "href": "ghcr.io/hotosm/fair-models/dinov3s_buildings:dev",
            "type": "application/vnd.oci.image.index.v1+json",
            "title": "Training runtime image",
            "roles": ["mlm:training-runtime"],
            "mlm:accelerator": "cuda",
            "mlm:accelerator_count": 1
        },
        "mlm:inference": {
            "href": "ghcr.io/hotosm/fair-models/dinov3s_buildings:dev-inference",
            "type": "application/vnd.oci.image.index.v1+json",
            "title": "Inference runtime image",
            "roles": ["mlm:inference-runtime"],
            "mlm:accelerator": "amd64"
        },
        "readme": {
            "href": "https://raw.githubusercontent.com/hotosm/fAIr-models/refs/heads/develop/models/dinov3s_buildings/README.md",
            "type": "text/markdown",
            "title": "Model README",
            "roles": ["metadata"]
        }
    }
    ```

Each runtime asset declares its hardware with `mlm:accelerator` and `mlm:accelerator_count`
([MLM allows these on an asset](https://github.com/stac-extensions/mlm#item-properties-and-collection-fields)).
Training reads `mlm:training`, offline prediction reads `mlm:inference`, each falling back to
the item-level fields. Try-now serving ignores these fields.

The `checkpoint` asset `href` **must** be a direct HTTPS URL pointing to
the pretrained weights file (e.g. a HuggingFace commit-pinned URL, a GitHub
release URL, or a PyTorch download URL). Framework weight enums, short names,
and local paths are not accepted. CI validates that the URL is accessible
via an HTTP HEAD check.

!!! info "Asset mirroring to S3"

    When `upload_artifacts=True`, the platform mirrors the checkpoint (and
    optional ONNX model) from the upstream URL to the artifact store at a
    deterministic path, then updates the STAC item href to the mirrored URL.

The `readme` asset `href` must be an **absolute URL** to the raw file
(e.g. `https://raw.githubusercontent.com/hotosm/fAIr-models/refs/heads/develop/models/your_model/README.md`).
Relative paths such as `./README.md` are not accessible from deployed STAC
catalogs and will be flagged by validation.

The `source-code` asset `href` must point to the git repository (or tree URL)
where the model's source code lives. CI validates the `href`, and the model's catalog page
displays it.

### cite-as Link

If the model or its pretrained weights come from a published paper, add a
`cite-as` link under `links[]` pointing to the canonical DOI (preferred)
or arXiv URL. This link is displayed in the catalog UI.

```json title="stac-item.json (links excerpt)"
"links": [
    {
        "rel": "cite-as",
        "href": "https://doi.org/10.48550/arXiv.1505.04597",
        "title": "U-Net: Convolutional Networks for Biomedical Image Segmentation"
    }
]
```

## README.md

Every model **must** include a `README.md` in its directory. The README is the
human-readable documentation for the model. It covers context that the STAC
MLM item cannot express.

The README is referenced as a `readme` asset in `stac-item.json` with an
**absolute raw GitHub URL** (see [Required Assets](#required-assets) above).
Validation checks that the README file exists locally and that the asset is
present in the STAC item.

### What to include

| Section               | Content                                                                    |
| --------------------- | -------------------------------------------------------------------------- |
| **Overview**          | One-paragraph summary: what the model does, target geography, intended use |
| **Architecture**      | Model type, backbone, input/output shapes, key design choices              |
| **Pretrained source** | Training dataset, paper reference, data license                            |
| **Limitations**       | Known failure modes, geographic bias, resolution constraints               |
| **Usage**             | How to run training/inference locally, example commands                    |
| **Citation**          | BibTeX or reference if the model or weights come from published work       |
| **License**           | License name (must match `properties.license` in `stac-item.json`)         |

Keep it concise. The STAC item already captures hyperparameters, input/output
specs, and keywords. The README is for everything else.

!!! warning "Prose only"

    Do **not** paste `pipeline.py` snippets, training loops, or config
    examples into the README. Code in two places drifts out of sync. The
    reference models and this contributing guide are the source of truth
    for code; the README is for prose: what, why, limitations, citation.

## PR Checklist

Before opening a PR, make sure:

=== "Files"

    - [ ] `models/your_model/` includes `pipeline.py`, `predict.py`, `Dockerfile`, `stac-item.json`, and `README.md`
    - [ ] `README.md` explains the model clearly enough for another developer to use it
    - [ ] `README.md` contains prose only
    - [ ] A trainable model ships `sample/`, built with `fair dataset build --from-preview`
    - [ ] A trainable model's PR description gives one area to compare a fine-tune with the
          base model: a link to a labels GeoJSON whose features name their class in a `class`
          property, or in properties the description names (see
          [Sample Dataset](#sample-dataset)), a TMS URL with `{z}/{x}/{y}` for
          each model input (for example pre and post imagery), and the zoom to train and predict
          at. Pick an area the base model didn't train on, with every object the model detects
          labelled.

=== "Pipeline"

    - [ ] `pipeline.py` exports `training_pipeline` and `inference_pipeline` as `@pipeline`
    - [ ] `pipeline.py` exports `split_dataset` as `@step`
    - [ ] `predict.py` exports `preprocess`, `postprocess`, and `predict`, and imports nothing from ZenML or mlflow
    - [ ] `train_model` reads the **train** split only; `evaluate_model` reads the **val** split only

=== "Docker"

    - [ ] `Dockerfile` has five stages: `builder`, `runtime`, `test`, `inference-builder`, and `inference` (distroless)
    - [ ] `ARG FAIR_PY_OPS_VERSION=<version>` sits above the first `FROM`, and each stage that installs fair-py-ops repeats the bare `ARG FAIR_PY_OPS_VERSION`
    - [ ] `runtime` stage doesn't contain test dependencies
    - [ ] `inference` stage installs only `fair-py-ops[serve]` and model-specific serving libs
    - [ ] `ENTRYPOINT` is `["/usr/local/bin/python"]` for runtime/test
    - [ ] `inference` stage sets `ENTRYPOINT ["/app/.venv/bin/python", "-m", "uvicorn"]` and `CMD ["fair.serve.base:create_app", "--factory", "--host", "0.0.0.0", "--port", "8080"]`

=== "Tests"

    - [ ] `tests/conftest.py` defines a `create_toy_data(root)` helper plus a `generate_toy_dataset` fixture returning `{"chips", "labels", "dataset_stac_item"}`
    - [ ] `tests/test_steps.py` defines `test_split_dataset`, `test_train_model`, `test_evaluate_model`, `test_export_onnx`
    - [ ] `just example <your_model>` runs cleanly end-to-end against the local compose stack

=== "STAC"

    - [ ] `stac-item.json` declares `fair:metrics_spec`, `fair:split_spec`, and `fair:hyperparameters_spec`
    - [ ] `keywords` includes a feature tag, a task value, and exactly one geometry type
    - [ ] Classes trained from OSM labels declare `fair:osm_tags`
    - [ ] `license` is a supported SPDX identifier, or `other` with a `license` link
    - [ ] `just validate` passes for the model and STAC item

## CI Checks

Four workflows run on a model PR. The diagram shows the steps of `build-model-images.yml`.

```mermaid
flowchart TB
    D[build-model-images.yml] --> D1[docker build --target test]
    D1 --> D2[pytest models/name/tests/]
    D2 --> D3[pytest models/test_integration.py -m slow]
    D3 --> D4[docker build --target runtime → push dev tag]
    D4 --> D5["docker build --target inference"]
    D5 --> D6[smoke-test inference image<br/>base + finetuned ONNX]
    D6 --> D8["benchmark predict on 25 sample chips (trainable)<br/>flags a median over 120 s"]
    D8 --> D7[push dev-inference tag]
```

1. [style.yml](https://github.com/hotosm/fAIr-models/blob/develop/.github/workflows/style.yml) runs the style checks and core tests: `ruff check`, `ruff format --diff`, `ty check`, and `pytest` with coverage reporting on the `fair/` package.
2. [validate-stac.yml](https://github.com/hotosm/fAIr-models/blob/develop/.github/workflows/validate-stac.yml) validates STAC items and models. It runs `just validate`, which calls `scripts/validate_stac_items.py` (pystac and fAIr schema: `fair:metrics_spec`, `fair:split_spec`, MLM fields, assets, keywords including a geometry type, a supported license, and the sample dataset of a trainable model) and `scripts/validate_model.py` (AST checks for `training_pipeline`/`inference_pipeline` `@pipeline`, `split_dataset` `@step`, and the four required `tests/test_steps.py` functions).
3. [build-model-images.yml](https://github.com/hotosm/fAIr-models/blob/develop/.github/workflows/build-model-images.yml) builds and tests in Docker. It builds `--target test`, runs `pytest models/<name>/tests/`, then runs `pytest models/test_integration.py -m slow`, builds `--target runtime`, pushes the runtime image as `dev` (`:latest` and `:v<version>` on the default branch; pull requests from forks don't push), builds `--target inference`, smoke-tests it against the Banepa OAM bbox with baseline and finetuned ONNX, and pushes the inference image as `dev-inference`. For a trainable model, before that push, it times the base model's `predict` on the 25 chips nearest the centre of `sample/`, in a container capped at `fair:cpu_limit` and `fair:memory_limit` (default 2 CPU, 3Gi). The job summary lists the median of 3 runs, forward passes, parameters and FLOPs per pass. A median over 120 s is flagged in the summary. The job fails on a failed run, a `sample/` with fewer than 25 chips, a model whose FLOPs onnx-opcounter can't count, or an item whose `mlm:total_parameters` or `fair:flops` is missing or differs from the measured value.
4. [test-model.yml](https://github.com/hotosm/fAIr-models/blob/develop/.github/workflows/test-model.yml) runs the kind-cluster end-to-end test for a trainable model when the PR changes one model directory. When a PR changes several, the `resolve` job fails, and a maintainer starts the workflow by hand with the model name and the PR number. It starts a kind cluster with the full helmfile stack (ZenML, MLflow, STAC, MinIO) and runs `just example <model>` and `scripts/test_serve.py` against the model. It is the per-PR counterpart of [`k8s-integration.yml`](https://github.com/hotosm/fAIr-models/blob/develop/.github/workflows/k8s-integration.yml), which runs only when started manually.

All checks must pass before the PR is reviewed.

## Local Development

Once the model directory is in place (`models/<your_model>/{Dockerfile,pipeline.py,predict.py,stac-item.json,README.md}`), run the full contributor loop from the repo root:

| Command                        | Purpose                                                                                              |
| ------------------------------ | ---------------------------------------------------------------------------------------------------- |
| `just setup`                   | Install dependencies, start the compose stack and register the ZenML stack                           |
| `just validate`                | Validate STAC items and model pipelines (AST and schema)                                             |
| `just test`                    | Run the `fair/` unit tests                                                                           |
| `just build <your_model>`      | Build the model's training image (`--target runtime`)                                                |
| `just example <your_model>`    | Register, finetune, promote and predict with the Docker orchestrator                                 |
| `just test-serve <your_model>` | After `just example`, start the inference container and call `POST /predict` against the OAM imagery |

If `just setup` reports the stack is already up from a previous session, skip it. `just up` / `just down` start and stop the compose services without destroying volumes; `just tear` is the destructive reset.

When all of these commands return cleanly, the model is ready for a PR. CI re-runs the same `--target test` and `--target runtime` builds plus the inference smoke test against the same OAM bbox (see [`.github/workflows/build-model-images.yml`](https://github.com/hotosm/fAIr-models/blob/develop/.github/workflows/build-model-images.yml)), and runs the kind-cluster end-to-end test in [`.github/workflows/test-model.yml`](https://github.com/hotosm/fAIr-models/blob/develop/.github/workflows/test-model.yml).

## Reference

- [STAC MLM Extension v1.5.1](https://github.com/stac-extensions/mlm): MLM fields spec
- [MLM Best Practices](https://github.com/stac-extensions/mlm/blob/main/best-practices.md)
- [LundAI buildings model](https://github.com/hotosm/fAIr-models/tree/develop/models/lundai_convnext_buildings): building segmentation reference
- [YOLO SWAG waste grid model](https://github.com/hotosm/fAIr-models/tree/develop/models/yolo_swag_waste_grid_segmentation): waste grid segmentation reference
- [dinov3-damage model](https://github.com/hotosm/fAIr-models/tree/develop/models/dinov3_damage): building damage reference, with pre and post imagery inputs
- [ChesapeakeRSC v2 model](https://github.com/hotosm/fAIr-models/tree/develop/models/chesapeake_rsc_v2): road centerline reference
- [LundAI buildings STAC item](https://github.com/hotosm/fAIr-models/blob/develop/models/lundai_convnext_buildings/stac-item.json): STAC item template
