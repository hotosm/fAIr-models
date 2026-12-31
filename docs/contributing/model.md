---
icon: lucide/box
---

# Contributing a model

This guide takes a base model from a folder to a pull request, so fAIr users can fine-tune it on
labels from their own area. [Definitions](https://hotosm.github.io/fAIr/overview/definitions/)
explains base and local models; [Model STAC item](model-item.md) is the reference for
`stac-item.json`.

## Reference implementations

Copy the model closest to your task, and keep its file, step and test names.

| Model                     | Use it as the example for           | Directory                                                                                                                                  |
| ------------------------- | ----------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
| DINOv3 ConvNeXt buildings | Building outlines (instances)       | [`models/dinov3_convnext_buildings/`](https://github.com/hotosm/fAIr-models/tree/develop/models/dinov3_convnext_buildings)                 |
| YOLO SWAG waste grid      | Grid classification of waste        | [`models/yolo_swag_waste_grid_segmentation/`](https://github.com/hotosm/fAIr-models/tree/develop/models/yolo_swag_waste_grid_segmentation) |
| DINOv3 damage             | Building damage, pre and post input | [`models/dinov3_damage/`](https://github.com/hotosm/fAIr-models/tree/develop/models/dinov3_damage)                                         |
| ChesapeakeRSC v2 roads    | Road centerlines                    | [`models/chesapeake_rsc_v2/`](https://github.com/hotosm/fAIr-models/tree/develop/models/chesapeake_rsc_v2)                                 |

## Model scope

fAIr maps features from RGB imagery on [OpenAerialMap](https://openaerialmap.org/). A model fits
fAIr when it:

- reads 3-band RGB chips, the 256 x 256 pixel tiles fAIr cuts from the imagery; fAIr doesn't take
  multispectral, SAR or elevation inputs yet
- does semantic segmentation, instance segmentation, object detection or classification
- returns GeoJSON polygons, lines or points
- maps a feature that helps humanitarian mapping, such as buildings, roads, trees or water
- has pretrained weights anyone can download
- uses a [supported license](model-item.md#license)

## Directory structure

Create a model directory under `models/`, named as a Python package: lowercase, with underscores.

```text
models/your_model/
  __init__.py
  pipeline.py
  predict.py
  Dockerfile
  Dockerfile.dockerignore
  stac-item.json
  README.md
  sample/
  tests/
    conftest.py
    test_steps.py
```

`pipeline.py` holds the [ZenML](https://docs.zenml.io/) pipelines that fAIr runs to fine-tune the
model and to predict offline. `predict.py` holds `predict`, `preprocess` and `postprocess`, which
also serve live predictions. `sample/` is the [sample dataset](#sample-dataset) of a trainable model.

## pipeline.py and predict.py

### Required exports

`just validate` fails when one of these is missing:

| Export                                                                              | Kind        | File                  |
| ----------------------------------------------------------------------------------- | ----------- | --------------------- |
| `training_pipeline`, `inference_pipeline`                                           | `@pipeline` | `pipeline.py`         |
| `split_dataset`                                                                     | `@step`     | `pipeline.py`         |
| `predict`                                                                           | function    | `predict.py`          |
| `test_split_dataset`, `test_train_model`, `test_evaluate_model`, `test_export_onnx` | functions   | `tests/test_steps.py` |

A [prediction-only model](#prediction-only-models) needs only `inference_pipeline`, `predict` and
`test_run_inference`.

Live serving imports `models.<name>.predict` from an image without ZenML or MLflow. So
`predict.py`, and every module of the model it imports, imports nothing from `zenml`, `mlflow`,
`fair.zenml` or `fair.client`, and `just validate` checks this. Put helpers that training and
prediction share in their own module, such as `grid.py` in the waste model. `pipeline.py`
re-exports `predict`, `preprocess` and `postprocess` from `predict.py`:

```python
from .predict import postprocess as postprocess
from .predict import predict as predict
from .predict import preprocess as preprocess
```

`predict` takes an ONNX session, the chips of each input and the inference parameters, and returns
a GeoJSON FeatureCollection:

```python title="predict.py"
def predict(session: Any, input_images: dict[str, str], params: dict[str, Any]) -> dict[str, Any]: ...
def preprocess(image_path: Any) -> Any: ...
def postprocess(raw_output: Any) -> Any: ...
```

The pipelines receive `dataset_chips`, which maps each input name to a folder of
`OAM-<x>-<y>-<z>.tif` chips, and `dataset_labels`, the labels GeoJSON or the folder holding it.
Open both with `fair.utils.data.resolve_path` or `resolve_directory`, which download from S3 when
needed and return a local `Path`.

### Training flow

```mermaid
flowchart TB
    A[split_dataset] -->|split_info| B[train_model]
    A -->|split_info| C[evaluate_model]
    B -->|trained_model_artifact| C
    B -->|trained_model_artifact| D[export_onnx]
    C -.->|metrics| E([ZenML + MLflow])
    D -.->|onnx_model| E
```

Promotion publishes a fine-tuned run to the catalog as a local model. It fails without the step
outputs `split_info`, `trained_model_artifact` and `onnx_model`, or without the `fair/split`
metadata that `split_dataset` logs.

```python title="training_pipeline"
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
        trained_model=trained, dataset_chips=dataset_chips, dataset_labels=dataset_labels,
        hyperparameters=hyperparameters, split_info=split_info,
        base_model_weights=base_model_weights,
    )
    export_onnx(trained_model=trained)
```

??? info "Parameters fAIr fills in"

    fAIr passes these from the STAC items; don't declare them in `mlm:hyperparameters`.

    | Parameter | Passed to | Source |
    |---|---|---|
    | `base_model_weights` | `training_pipeline` | Base model `checkpoint` asset href |
    | `dataset_chips` | `training_pipeline` | `{input name: chips href}` from the dataset's `chips-<input name>` assets |
    | `dataset_labels` | `training_pipeline` | Dataset `labels` asset href |
    | `num_classes` | `training_pipeline` | `len(classification:classes)` of the first `mlm:output` |
    | `model_name` | `train_model` step | ZenML model name |
    | `base_model_id` | `train_model` step | Base model STAC item ID |
    | `dataset_id` | `train_model` step | Dataset STAC item ID |
    | `class_names` | `evaluate_model` step | `classification:classes[].name` of the first `mlm:output` |

#### split_dataset

Read `val_ratio`, `test_ratio` and `split_seed` from `hyperparameters`, split the chips, log the
result as `fair/split` metadata and return it.
[Split so test sits apart from training](#split-so-test-sits-apart-from-training) explains
`spatial_split`.

```python
from fair.stac.splits import spatial_split


@step
def split_dataset(
    dataset_chips: dict[str, str],
    dataset_labels: str,
    hyperparameters: dict[str, Any],
) -> Annotated[dict[str, Any], "split_info"]:
    split_info = spatial_split(
        [chip.name for chip in chip_paths(dataset_chips["image"])],
        hyperparameters.get("val_ratio", 0.2),
        hyperparameters.get("test_ratio", 0.1),
        hyperparameters.get("split_seed", 42),
        labels=dataset_labels,
    )
    log_metadata(metadata={"fair/split": split_info})
    return split_info
```

| Key                                      | Description                                                                                                                                   |
| ---------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------- |
| `strategy`                               | `spatial` from `spatial_split`, or a name of your own for your own split                                                                      |
| `val_ratio`, `test_ratio`, `seed`        | The ratios, and the seed `spatial_split` kept, which can differ from `split_seed` because it tries several                                    |
| `train_count`, `val_count`, `test_count` | Number of samples in each split                                                                                                               |
| `description`                            | How the split works                                                                                                                           |
| `train_chip_names`, `val_chip_names`     | Chip file names in each split, ending in the tile's `x-y-z`, such as `OAM-24134-13734-15.tif`; required unless `split_areas` gives that split |
| `test_chip_names`                        | Chip file names in the test split, unless `split_areas` gives it. Review requires it; promotion doesn't                                       |
| `split_areas`                            | GeoJSON geometries in EPSG:4326 keyed `train`, `val`, `test`, for a model that splits something other than whole chips                        |

`spatial_split` also records `gap_tiles`, `tries`, `min_piece`, the `block_size` it ended on,
`left_out_count` and, when it has labels, each class's share of labels in each split
(`class_shares`).

Promotion publishes each split's area, its `split_areas` geometry or the union of its chip tiles,
in the local model's `splits` asset, tagged with
[`ml-aoi:split`](https://github.com/stac-extensions/ml-aoi/tree/v0.2.0). It fails when the train or
val split lacks an area, a chip name doesn't end in a valid `x-y-z` tile, a geometry is invalid, or
two areas overlap. Areas may share an edge.

#### train_model

Fit on the train split, score the val split after each epoch, and return the best checkpoint as
bytes. `mlflow_training_context` logs the parameters and per-epoch metrics to MLflow.

```python
@step(output_materializers={"trained_model_artifact": CheckpointBytesMaterializer})
def train_model(
    dataset_chips: dict[str, str],
    dataset_labels: str,
    base_model_weights: str,
    hyperparameters: dict[str, Any],
    split_info: dict[str, Any],
    num_classes: int,
    model_name: str | None = None,
    base_model_id: str | None = None,
    dataset_id: str | None = None,
) -> Annotated[bytes, "trained_model_artifact"]:
    model = load_model(resolve_path(base_model_weights))
    train_loader = build_loader(dataset_chips["image"], dataset_labels, split_info, split="train")
    val_loader = build_loader(dataset_chips["image"], dataset_labels, split_info, split="val")
    best_score, best_weights = score(model, val_loader), checkpoint_bytes(model)
    train_losses, val_losses = [], []
    with mlflow_training_context(hyperparameters, model_name, base_model_id, dataset_id):
        for epoch in range(hyperparameters.get("epochs", 10)):
            train_losses.append(run_epoch(model, train_loader))
            val_losses.append(val_loss(model, val_loader))
            mlflow.log_metric("train_loss", train_losses[-1], step=epoch)
            if (epoch_score := score(model, val_loader)) > best_score:
                best_score, best_weights = epoch_score, checkpoint_bytes(model)
    log_loss_history(train_losses, val_losses)
    return best_weights
```

`chip_paths`, `load_model`, `build_loader`, `run_epoch`, `val_loss`, `score` and `checkpoint_bytes`
stand for the model's own code. `CheckpointBytesMaterializer` is in `fair.zenml.materializers`,
`mlflow_training_context` in `fair.zenml.instrumentation` and `log_loss_history` in
`fair.zenml.metrics`.

`log_loss_history` is required: promotion turns it into the local model's `training-metrics` asset,
which fAIr draws as the loss chart in the model details, and CI's integration test fails a
trainable model whose promoted fine-tune lacks it.

#### evaluate_model

`train_model` picks its checkpoint on val, so a val score favors the fine-tune. `evaluate_model`
scores the test split, then scores `base_model_weights` on the same split
and logs that with `fair.zenml.metrics.log_baseline_metrics`. The baseline is required:
promotion fails without it, and fAIr shows each score's change from it.

```python
@step
def evaluate_model(
    trained_model: bytes,
    dataset_chips: dict[str, str],
    dataset_labels: str,
    hyperparameters: dict[str, Any],
    split_info: dict[str, Any],
    base_model_weights: str,
    class_names: list[str] | None = None,
) -> Annotated[dict[str, Any], "metrics"]:
    loader = build_loader(dataset_chips["image"], dataset_labels, split_info, split="test")
    metrics = compute_metrics(load_model(io.BytesIO(trained_model)), loader)
    log_evaluation_results(metrics)
    log_baseline_metrics(compute_metrics(load_model(resolve_path(base_model_weights)), loader))
    return metrics
```

Score what `predict` returns: objects for polygons and points, length within a buffer for lines,
and per-class precision, recall and F1 for classes. Pixel IoU is secondary. The
[evaluation page](https://hotosm.github.io/fAIr/overview/evaluation/) explains the object-level and
per-class metrics.
Both sets of metrics use the keys in [`fair:metrics_spec`](model-item.md#fairmetrics_spec), with
per-class keys named after `classification:classes`, such as `road_iou`. Promotion fails when a
declared key is missing.

A test split of a few blocks gives a score that moves with the blocks in it
([Spread of the score](../decisions/0001-spatial-test-split.md#spread-of-the-score)). Count what
each metric is built from per test chip, then log the interval with
`fair.stac.splits.block_intervals` and `fair.zenml.metrics.log_metric_intervals`:

```python
fine, base = chip_counts(model, loader), chip_counts(base_model, loader)
log_metric_intervals(block_intervals(fine, metrics_from_counts, split_info["block_size"], baseline_counts=base))
```

`chip_counts` and `metrics_from_counts` stand for the model's own code: the first returns
`{chip name: {"tp": 3, ...}}`, the second turns summed counts into the metrics, and raises
`ZeroDivisionError` or `ValueError` when they can't be scored. Promotion publishes the result as
`fair:metrics_interval`, and works without it.

#### export_onnx

Export the trained model to [ONNX](https://onnx.ai/), check it, and return the file as bytes.
ZenML's default `str` materializer stores only a path string, so the file is lost; `just validate`
fails when `train_model` or `export_onnx` declares a bare `-> str` return.

```python
@step(output_materializers={"onnx_model": ONNXMaterializer})
def export_onnx(trained_model: bytes) -> Annotated[bytes, "onnx_model"]:
    dummy = torch.randn(1, 3, 256, 256)
    _, path = tempfile.mkstemp(suffix=".onnx")
    try:
        torch.onnx.export(
            load_model(io.BytesIO(trained_model)).eval(),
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

#### Tuned inference parameters (optional)

A step may return `Annotated[dict[str, Any], "recommended_inference_params"]`: inference
parameters fitted to the user's data, keyed without the `inference.` prefix. Fit them on the train
split and return them only when they beat the defaults on val, as the DINOv3 ConvNeXt buildings model's
`tune_postprocess` step does. Promotion writes each value to the local model's
`mlm:hyperparameters` as `inference.<key>`, so it becomes that model's default. Promotion fails
when the key isn't in the base model's `mlm:hyperparameters` or the value breaks its
`fair:hyperparameters_spec` entry.

### Inference flow

Every prediction calls `predict` on the ONNX model. `input_images` maps each `mlm:input` name to a
folder of that input's chips. Three paths call it:

| Path                                      | Entrypoint                                                                                                                                                                    | Image                  |
| ----------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------- |
| Live serving (try-now)                    | [Knative](https://knative.dev/) service; `fair/serve/base.py` serves `POST /predict`, and answers a request repeated within an hour on the same pod without calling `predict` | distroless `inference` |
| Offline prediction (`FairClient.predict`) | `inference_pipeline`, its `run_inference` step, then `predict`                                                                                                                | `runtime`              |
| Tests                                     | `predict` with a stubbed ONNX session                                                                                                                                         | `test`                 |

`inference_pipeline` has one step, `run_inference`, that loads the session with
`fair.serve.base.load_session(model_uri)` and returns
`fair.inference.predict_in_blocks(predict, session, input_images, inference_params)`, which calls `predict`
on overlapping blocks of `OAM-x-y-z.tif` tiles and merges the features so each comes back once. When
none of the inputs holds such tiles, for example a folder with one GeoTIFF, `predict` gets one call with the
original inputs.

Live serving also passes `bbox`, the requested area, when `predict` takes a `bbox` keyword. The
`inference.` keys in `mlm:hyperparameters` declare the `params` it accepts. Admins deploy the
Knative service with `fair basemodel register`
([Registering a base model](../development/k8s.md#registering-a-base-model)), sized by the item's
[serving resources](model-item.md#serving-resources).

### Preprocess and postprocess

The STAC item points at `models.<name>.pipeline:preprocess` and `:postprocess`, which resolve
through the re-export in `pipeline.py`. Keep them thin wrappers over the model's code. The damage
model's, from `models/dinov3_damage/predict.py`:

```python
def preprocess(image_path: Any) -> Any:
    import numpy as np
    import rasterio
    from dda.config import DINOV3_MEAN, DINOV3_STD

    with rasterio.open(image_path) as src:
        rgb = src.read([1, 2, 3]).transpose(1, 2, 0)
    mean = np.asarray(DINOV3_MEAN, dtype=np.float32).reshape(3, 1, 1)
    std = np.asarray(DINOV3_STD, dtype=np.float32).reshape(3, 1, 1)
    return ((rgb.transpose(2, 0, 1).astype(np.float32) / 255.0 - mean) / std)[np.newaxis, ...]


def postprocess(damage_logits: Any) -> Any:
    import numpy as np

    return np.asarray(damage_logits).argmax(axis=1).astype(np.uint8)
```

## Designing for fine-tuning

fAIr users fine-tune on small datasets. The
[training data guide](https://hotosm.github.io/fAIr/guides/training-data/#how-much-data) says a
fine-tune can start smaller than a full training dataset: about 100 to 200 labeled image tiles
for a buildings model. Choose defaults that work on data that small, so a user gets a better
model in a new place without tuning anything.

### Expose few hyperparameters

Expose only the training keys a user may need, such as `training.epochs`,
`training.learning_rate` and `training.val_ratio`, and the `inference.` keys a user can judge on
the map, such as `inference.confidence_threshold`. [Hyperparameters](model-item.md#hyperparameters)
gives the limit. The pipeline fixes every other setting.

### Choose defaults on small areas

Fine-tune the base model on a few small areas it didn't train on, and keep the defaults that score
best on their validation splits, for example with [Optuna](https://optuna.org/). Ship the result
as fixed defaults: a search inside `train_model` multiplies every fine-tune's cost by the number
of trials.

### Keep the best checkpoint

Score the validation split after each epoch and keep the best weights. If every epoch scores at or below
the base weights, return the base weights, as the [train_model](#train_model) example does.

### Protect the pretrained weights

On small data, freeze the encoder or give it a lower learning rate than the decoder. Small batches
give noisy batch norm statistics, so put batch norm layers back in eval mode after every
`model.train()` call.

```python
optimizer = torch.optim.AdamW(
    [
        {"params": model.encoder.parameters(), "lr": learning_rate / 10},
        {"params": model.decoder.parameters(), "lr": learning_rate},
    ]
)
model.train()
for layer in model.encoder.modules():
    if isinstance(layer, torch.nn.BatchNorm2d):
        layer.eval()
```

### Split so test sits apart from training

Neighboring tiles look alike, so a random split scores the model on near copies of its training
tiles. `fair.stac.splits.spatial_split` puts whole blocks of tiles in test, then in validation, and
leaves out a gap around test. Given `labels` (GeoJSON in EPSG:4326), it also leaves out every chip
touching a label that reaches into test and balances label classes across the splits. Its docstring
lists the options, and
[Score models on a spatial test split](../decisions/0001-spatial-test-split.md) gives the reasons.
It raises a `ValueError` when the dataset is too small to split; with validation 0.2 and test 0.1
it needs about 20 to 25 chips. `spatial_split` is optional: a split of your own works if test
stays apart from train and validation, with a gap around test. A model that splits something
other than chips gives `split_areas` with the same separation; promotion doesn't check the gap.

[![Drone imagery with roads drawn in black and tiles tinted red, blue and yellow, hatched around the yellow blocks](../decisions/images/spatial-split-roads-stellenbosch.webp){ width="520" }](../decisions/images/spatial-split-roads-stellenbosch.webp)

The default split of a roads dataset in Kayamandi, Stellenbosch: test is yellow, validation blue,
train red, and hatched tiles are left out. The decision record shows eight more datasets. Imagery:
[Integrated Aerial Systems](https://api.imagery.hotosm.org/stac/collections/openaerialmap/items/6939920491e1cc75b4a05d2b),
[CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/), via OpenAerialMap, tinted. Roads: © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), [ODbL](https://opendatacommons.org/licenses/odbl/).

On a small dataset, train less: [protect the pretrained weights](#protect-the-pretrained-weights),
take fewer epochs and [keep the best checkpoint](#keep-the-best-checkpoint).

## Weights

Publish the base model's checkpoint and its ONNX export at public URLs pinned to a commit, and
point the `checkpoint` and `model` assets at them. The DINOv3 ConvNeXt buildings model builds both
files with
[`scripts/build_checkpoint.py`](https://github.com/hotosm/fAIr-models/blob/develop/models/dinov3_convnext_buildings/scripts/build_checkpoint.py).
Pin all other assets and links outside this repository to a commit too, such as `splits`, datasets
and the fine-tune example, wherever the host allows.

## Dockerfile

The Dockerfile has five named stages:

| Stage               | Purpose                                                                                                                                                                      |
| ------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `builder`           | Install and compile the training and offline-prediction dependencies                                                                                                         |
| `runtime`           | Training and offline-prediction image, with the ML framework and fair-py-ops                                                                                                 |
| `test`              | `runtime` plus `fair-py-ops[test]`, for the model tests                                                                                                                      |
| `inference-builder` | A uv-managed Python and the serving virtualenv: `fair-py-ops[serve]` and the inference libs                                                                                  |
| `inference`         | Distroless ONNX serving image with the `inference-builder` virtualenv, without ZenML, MLflow or torch, and `predict.py` with the modules it imports in `/app/models/<name>/` |

The stages follow these rules:

- install with `uv pip install`
- `ARG FAIR_PY_OPS_VERSION=<version>` sits above the first `FROM`; each stage that installs
  fair-py-ops repeats the bare `ARG FAIR_PY_OPS_VERSION` and installs
  `fair-py-ops[<extras>]==${FAIR_PY_OPS_VERSION}`, so a release bump changes one line. To check
  a release before the bump, run `build-model-images.yml` by hand with `fair_py_ops_version`:
  it builds and tests every model with that release and doesn't push the images
- `builder` installs `fair-py-ops[k8s,serve]`, `test` installs `fair-py-ops[test]` with
  `uv pip install --system`, and `inference-builder` installs `fair-py-ops[serve]`; `k8s` and
  `test` include `pipeline`, which brings ZenML and MLflow
- `runtime` sets `ENTRYPOINT ["/usr/local/bin/python"]` and doesn't install test dependencies
- `inference` sets `ENTRYPOINT ["/app/.venv/bin/python", "-m", "uvicorn"]` and
  `CMD ["fair.serve.base:create_app", "--factory", "--host", "0.0.0.0", "--port", "8080"]`

`Dockerfile.dockerignore` keeps `sample/`, artifacts and caches out of the build context.
[`models/dinov3_convnext_buildings/Dockerfile`](https://github.com/hotosm/fAIr-models/blob/develop/models/dinov3_convnext_buildings/Dockerfile)
shows the full pattern.

## stac-item.json

Start from the
[DINOv3 ConvNeXt buildings item](https://github.com/hotosm/fAIr-models/blob/develop/models/dinov3_convnext_buildings/stac-item.json),
and follow [Model STAC item](model-item.md) for each field.

## README.md

`README.md` covers, in prose, what the STAC item can't express. Leave code out of it.

| Section           | Content                                                                                                                                                                     |
| ----------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Overview          | What the model does, where it was trained, intended use                                                                                                                     |
| Architecture      | Model type, backbone, input and output shapes                                                                                                                               |
| Pretrained source | Training dataset, paper, data license                                                                                                                                       |
| Accuracy          | The scores, the dataset and split they come from, whether that split was kept out of training and model selection, the imagery resolution and the inference parameters used |
| Limitations       | Known failure modes, geographic bias, resolution limits                                                                                                                     |
| Usage             | How to fine-tune and run the model                                                                                                                                          |
| Citation          | BibTeX, when the model or weights come from published work                                                                                                                  |
| License           | Matches `license` in `stac-item.json`                                                                                                                                       |

## Sample dataset

A trainable model ships a small sample in `models/your_model/sample/` that CI trains and predicts
on. Build it at the model's [`fair:preview`](model-item.md#fairpreview):

```bash
uv run --extra serve --extra bundle fair dataset build \
  --from-preview models/your_model/stac-item.json \
  --out models/your_model/sample
```

Labels come from OSM, filtered by the classes' [`fair:osm_tags`](model-item.md#fairosm_tags).
The default source is HOT's [Raw Data API](https://github.com/hotosm/raw-data-api);
`--osm-engine postpass` reads from [Postpass](https://wiki.openstreetmap.org/wiki/Postpass). To
use your own labels, give each feature its class in a `class` property, such as
`"class": "waste"`, and add the labels and their license:

```bash
uv run --extra serve --extra bundle fair dataset build \
  --from-preview models/your_model/stac-item.json \
  --out models/your_model/sample \
  --labels labels.geojson --labels-license CC-BY-4.0
```

When the class is in other properties, name them, comma-separated, with
`--class-property building,destroyed:building`. `fair dataset build --help` lists the other
options.

The folder holds `stac-item.json`, one Cloud Optimized GeoTIFF per input named after it
(`image.tif`, or `pre.tif` and `post.tif`) and `labels.parquet`. Fill in `description` and
`label:description` in the item, then commit the folder with the model.

`just validate` fails when the sample is missing, is over 5 MiB, fails STAC validation, doesn't
match the model's inputs, or has labels outside the model's classes.

## Testing

`tests/` holds two files:

- `conftest.py`: for a trainable model, `create_toy_data(root)`, which builds toy chips and labels
  for `models/test_integration.py`, and a session-scoped `generate_toy_dataset` fixture that wraps
  it
- `test_steps.py`: the test functions in [Required exports](#required-exports), which call each
  step's `.entrypoint` on the toy data

Copy them from
[`models/dinov3_convnext_buildings/tests/`](https://github.com/hotosm/fAIr-models/tree/develop/models/dinov3_convnext_buildings/tests).
The shared `models/conftest.py` adds `toy_chips`, `toy_labels` and `base_hyperparameters`.

Run the tests in the model's `test` image, as CI does:

```bash
docker build -f models/your_model/Dockerfile --target test -t your_model:test .
docker run --rm --entrypoint "" -e FAIR_FORCE_CPU=1 -v "$PWD:/workspace" -w /workspace \
  your_model:test python -m pytest -o addopts='' models/your_model/tests --model-dir=models/your_model
```

Then run the full flow on the local stack, started with `just setup`:

```bash
just build your_model
just example your_model
just test-serve your_model
```

`just build` builds the `runtime` image. `just example` runs that image: it registers the model,
fine-tunes it on `sample/`, promotes the result and predicts. `just test-serve` starts the
inference image and calls `POST /predict`.

For a model whose `keywords` include `polygon`, score the predicted polygons against held-out
labels with [`polymetrics`](https://pypi.org/project/polymetrics/) and add the result to the PR.
For buildings, use the test split of
[`hotosm/vhr-building-segmentation`](https://huggingface.co/datasets/hotosm/vhr-building-segmentation).

```bash
uvx polymetrics truth.geojson pred.geojson
```

## Trying a model in fAIr

For a trainable model, `just try` puts the base and fine-tuned models in a local fAIr
[try-now](https://hotosm.github.io/fAIr/overview/definitions/) page. It needs Docker, `git`, `uv`
and `just`, and is tested on Linux only. Run `just down` first: fAIr's stack uses the same ports
(5000, 8080, 8082, 9000 and 9001).

| Command                | Purpose                                                                                         |
| ---------------------- | ----------------------------------------------------------------------------------------------- |
| `just try <model>`     | Try a model directory under `models/`                                                           |
| `just try <PR number>` | Try the model a pull request changes. Its code gets your Docker socket, so read the diff first. |

It starts fAIr with Docker Compose, gets the model images, registers the base model, fine-tunes
it and publishes the result. It pulls the images CI published when they match the model's files,
and builds them otherwise or with `--build`. Without `--labels` it fine-tunes on the item's
[fine-tune example](model-item.md#fine-tune-example); `--sample` fine-tunes on `sample/`, which
only shows that the pipeline runs. The run ends by printing the try-now URL and both model names.

1. Open `http://localhost:8000/try-fair`. fAIr signs in with its development token.
2. Switch to Advanced mode and pick the base model.
3. Move the map to an area and click Map, then repeat with the fine-tuned model.

[![DINOv3 ConvNeXt buildings base model in try-now: 574 buildings detected over its Banepa preview at zoom 19](images/try-advanced.jpg)](images/try-advanced.jpg)

To fine-tune on another area, pass its labels, a tile URL per input and optionally a zoom, which
defaults to the `fair:preview` recommended zoom. Each label's
`class` property names one of the model's classes; `--class-property` reads another property.

```bash
just try your_model --labels labels.geojson --imagery '<tile URL with {z}/{x}/{y}>' --zoom 19
```

The [DINOv3 damage README](https://github.com/hotosm/fAIr-models/blob/develop/models/dinov3_damage/README.md#usage)
shows the command with pre and post imagery.

To read the scores, open the model picker, pick the fine-tuned model and click View details.
"Accuracy" lists each metric in `fair:metrics_spec` with the fine-tuned score and its change from
the base model's score on the same split. "Data splits" maps the train, validation and test areas.

[![Model details of a fine-tuned DINOv3 ConvNeXt buildings model, with each score and its change from the base model](images/try-details-scores.jpg){ width="520" }](images/try-details-scores.jpg)

When Docker has the NVIDIA runtime, `just try` fine-tunes on the GPU. To stay on the CPU, set
`PIPELINE_STEP_RUNTIME=runc` in a copy of fAIr's
[`env_example`](https://github.com/hotosm/fAIr/blob/develop/env_example) and pass it with
`--env-file`. fAIr reads the setting only when it first creates its stack, so to switch, remove the
stack with `docker compose -p fair -f ~/.cache/fair-try/fair/docker-compose.yml down -v`, which also
deletes its models and datasets.

## Prediction-only models

A model with an ONNX file and without training code serves predictions only, and fAIr refuses training
requests for it. Compared with a trainable model:

- `stac-item.json` omits `mlm:training` and may omit `checkpoint`, `fair:metrics_spec` and
  `fair:split_spec`
- for offline prediction, it adds a `batch-inference` asset with the role `mlm:inference-runtime`,
  pointing to its `runtime` image; without it, the model serves live predictions only
- `pipeline.py` needs only `inference_pipeline`, `predict.py` still holds `predict`, and
  `tests/test_steps.py` needs only `test_run_inference`
- it doesn't need `sample/`; `just example`, `just test-serve` and `just try` don't apply, and CI
  skips the training workflow

## PR checklist

Fill in the
[pull request template](https://github.com/hotosm/fAIr-models/blob/develop/.github/pull_request_template.md).
[CI checks](#ci-checks) lists what CI verifies; check these by hand:

- [ ] The pull request changes one model directory
- [ ] `README.md` explains the model to another developer, with its accuracy as in [README.md](#readmemd)
- [ ] `split_dataset` keeps neighboring samples in one split
- [ ] `evaluate_model` scores a test split that doesn't touch train or val
- [ ] `evaluate_model` logs the base model's scores on the same split
- [ ] Classes trained from OSM labels declare `fair:osm_tags`
- [ ] Weights and all other assets and links outside this repository are pinned to a commit where the host allows
- [ ] Try-now returns within 60 seconds, cold start excluded, at every zoom and parameter value it allows, on 2 CPUs and 3 GiB; CI times only the minimum zoom with the default parameters
- [ ] A trainable model's fine-tune beats the base model on its fine-tune example ([`just try`](#trying-a-model-in-fair), View details)

## CI checks

Four workflows run on a model pull request.

| Workflow                                                                                                                | Runs                                                                                                  | Fails when                                                                                                                                                                                                                                    |
| ----------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [style.yml](https://github.com/hotosm/fAIr-models/blob/develop/.github/workflows/style.yml)                             | `ruff` and `ty` on the repository, `pytest` with coverage for the `fair` package, and a package build | a check fails                                                                                                                                                                                                                                 |
| [`validate-stac.yml`](https://github.com/hotosm/fAIr-models/blob/develop/.github/workflows/validate-stac.yml)           | `just validate`                                                                                       | an item, the sample, a [required export](#required-exports), an import in `predict.py` or a test name is wrong                                                                                                                                |
| [`build-model-images.yml`](https://github.com/hotosm/fAIr-models/blob/develop/.github/workflows/build-model-images.yml) | the model's tests, the image builds and a smoke test of the inference image                           | a test, an image build or the smoke test fails                                                                                                                                                                                                |
| [`test-model.yml`](https://github.com/hotosm/fAIr-models/blob/develop/.github/workflows/test-model.yml)                 | `just example` and `scripts/test_serve.py` on a kind cluster, for a trainable model                   | either fails; the PR changes more than one model directory, or only files directly under `models/`; the model directory lacks `Dockerfile`, `pipeline.py` or `stac-item.json`; or `mlm:training` isn't the model's `:latest` image on ghcr.io |

The smoke test predicts with the base model's ONNX file on the 5 x 5 tiles of a try-now request at the
`fair:preview` center and recommended zoom, on the preview imagery. For a trainable model, `build-model-images.yml` also:

- runs `models/test_integration.py`, and smoke-tests the fine-tuned ONNX file it exports
- times `predict` with the default parameters on the 5 x 5 tiles of a try-now request at the `fair:preview` center and
  minimum zoom, on 2 CPUs and 3 GiB, and fails when the median of 3 runs after a warm-up is over
  60 seconds
- fails when `mlm:training` declares `mlm:accelerator: cuda` and the training image's torch is CPU-only
- fails when onnx-opcounter can't count the model's FLOPs, or when `mlm:total_parameters` or
  `fair:flops` is missing or differs from the measured value

When a pull request changes several model directories, a maintainer starts `test-model.yml` by
hand with the model name and the PR number.

## Preview on staging

A maintainer's `under-review` label builds a pull request's `pr-<N>` images. The `preview` label
also registers its models on [staging](https://stage.ai.hotosm.org) as `<id>-pr-<N>` and
fine-tunes the trainable ones. Each fine-tune's dataset and fine-tuned model are public. A bot
comment on the pull request links each base model on staging and includes the run log with the
scores. The pull request shows a `staging` deployment that links to the run. Staging runs the
pull request's model code, so read the diff before adding the label. Removing the `preview` label
or closing the pull request archives its base models on staging and hides their fine-tuned models
from other users. The datasets stay public.
