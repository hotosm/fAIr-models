---
icon: lucide/file-json
---

# Model STAC item

`models/<model>/stac-item.json` is the model's metadata card. It follows the STAC Machine Learning
Model ([MLM](https://github.com/stac-extensions/mlm)) extension v1.5.1, and `just validate` checks
it against the [base model schema](../schemas.md#base-model). Start from the
[DINOv3 ConvNeXt buildings item](https://github.com/hotosm/fAIr-models/blob/develop/models/dinov3_convnext_buildings/stac-item.json).

??? note "Required extensions"

    ```json
    "stac_extensions": [
        "https://stac-extensions.github.io/mlm/v1.5.1/schema.json",
        "https://stac-extensions.github.io/version/v1.2.0/schema.json",
        "https://stac-extensions.github.io/classification/v2.0.0/schema.json",
        "https://stac-extensions.github.io/file/v2.1.0/schema.json",
        "https://stac-extensions.github.io/raster/v1.1.0/schema.json",
        "https://stac-extensions.github.io/datacube/v2.3.0/schema.json",
        "https://hotosm.github.io/fAIr-models/schemas/v1.0.0/base-model/schema.json"
    ]
    ```

## Required properties

| Property                               | Description                                                                                            |
| -------------------------------------- | ------------------------------------------------------------------------------------------------------ |
| `title` (string)                       | Model name shown in fAIr                                                                               |
| `description` (string)                 | One paragraph on the model and its intended use                                                        |
| `mlm:name` (string)                    | The model directory name with `-` for `_`; the serving service is named after it                       |
| `mlm:architecture` (string)            | Architecture name, such as `UNet`                                                                      |
| `mlm:tasks` (string[])                 | One or more [task values](#mlmtasks)                                                                   |
| `mlm:framework` (string)               | `PyTorch`, `TensorFlow` or `scikit-learn`                                                              |
| `mlm:framework_version` (string)       | Framework version                                                                                      |
| `mlm:pretrained` (boolean)             | Whether pretrained weights are used                                                                    |
| `mlm:input` (object[])                 | The images the model reads (see [mlm:input and mlm:output](#mlminput-and-mlmoutput))                   |
| `mlm:output` (object[])                | What the model returns, with `classification:classes`                                                  |
| `mlm:hyperparameters` (object)         | Training and inference defaults (see [Hyperparameters](#hyperparameters))                              |
| `fair:hyperparameters_spec` (object[]) | Type, default and description of every hyperparameter                                                  |
| `fair:preview` (object)                | Where try-now opens the map (see [fair:preview](#fairpreview))                                         |
| `keywords` (string[])                  | Feature, task and output geometry (see [Keywords](#keywords))                                          |
| `version` (string)                     | Model version, starting at `"1"`; images are tagged `v<version>`                                       |
| `license` (string)                     | SPDX identifier (see [License](#license))                                                              |
| `providers` (object[])                 | Organizations behind the model, each with `name` and `roles`                                           |
| `fair:metrics_spec` (object[])         | With `mlm:training`: the metrics `evaluate_model` returns (see [fair:metrics_spec](#fairmetrics_spec)) |
| `fair:split_spec` (object)             | With `mlm:training`: how the data is split (see [fair:split_spec](#fairsplit_spec))                    |

Two more properties:

- `mlm:pretrained_source`, required for a trainable model when `mlm:pretrained` is true: the data the model was pretrained on, as a dataset name, or a URL and a
  short description. Weight files belong in the `checkpoint` and `model` assets.
- [`gsd`](https://github.com/radiantearth/stac-spec/blob/master/commons/common-metadata.md#gsd): the
  ground resolution, in meters per pixel, of the imagery the model trained on; if it varies, the
  most common value. fAIr shows it as the model's resolution. A local model takes `gsd` from its
  dataset's chips.

[Schemas](../schemas.md#fair-fields) lists the gaps in MLM that the `fair:` fields fill.

## License

`license` is the license of the `checkpoint` and `model` files, one of `AGPL-3.0-only`, `MIT`,
`Apache-2.0`, `BSD-3-Clause`, `CC-BY-4.0`, `CC-BY-SA-4.0`, `CC-BY-NC-4.0`, `CC-BY-NC-SA-4.0`,
`CC0-1.0`, `ODbL-1.0` or `other`. When several licenses apply, use `other` and add a `license`
link to each. A local model carries its base model's `license`.

## fair:metrics_spec

`fair:metrics_spec` defines each metric [`evaluate_model`](model.md#evaluate_model) returns, so
readers know what a score measures. Each entry has a `key`, as `evaluate_model` returns it, a
`name`, and a `description` that gives the definition, unit, match rule and the split scored.

```json title="fair:metrics_spec (dinov3_convnext_buildings, excerpt)"
"fair:metrics_spec": [
    {
        "key": "pixel_iou",
        "name": "Pixel IoU",
        "description": "Building pixel IoU over the test chips: predicted building pixels against labelled ones."
    },
    {
        "key": "instance_f1",
        "name": "Instance F1 @ IoU>0.5",
        "description": "Harmonic mean of instance precision and recall."
    }
]
```

## Base model scores and splits

A trainable base item needs `fair:metrics` with a held-out score for every `fair:metrics_spec` key,
a `splits` asset with train, validate and test areas, and a [fine-tune example](#fine-tune-example);
`just validate` fails without them. It can also carry `fair:split` with the
dataset's `train_count`, `val_count` and `test_count`. fAIr lists each declared score under
"Accuracy" in the model details. When `fair:split` has a `test_count`, fAIr labels the scores as
measured on the test split, so report test-split scores; otherwise it labels them as validation
scores.

The `splits` asset, of type `application/geo+json`, is a FeatureCollection whose features each
carry an `ml-aoi:split` property of `train`, `validate` or `test`. It can live in this repository, linked by its raw URL on `develop`, as
the [chesapeake_rsc_v2 splits](https://github.com/hotosm/fAIr-models/blob/develop/models/chesapeake_rsc_v2/splits.geojson) do.
fAIr draws it as the "Data splits" map. The
[dinov3_damage item](https://github.com/hotosm/fAIr-models/blob/develop/models/dinov3_damage/stac-item.json)
has one.

## Fine-tune example

A trainable base item links one fine-tune area outside its `train` split:

```json
{
  "rel": "fair:finetune-example",
  "href": "https://huggingface.co/datasets/hotosm/fAIr-guru-td-buildings/raw/ab31a2cb91c3ab4084a94697cbc15622a6095a65/stac/project-50793/project-50793.json",
  "type": "application/geo+json"
}
```

The link points to a STAC item in the format of the
[fAIr Open Mapping Gurus datasets](https://huggingface.co/datasets/hotosm/fAIr-guru-stac): link a
Guru item when one fits the model, or add `finetune-example.json` beside the item. The item needs:

| Field                               | Content                                                                                               |
| ----------------------------------- | ----------------------------------------------------------------------------------------------------- |
| `geometry`                          | The area its labels cover                                                                             |
| `stac_extensions`                   | The [Label extension](https://github.com/stac-extensions/label)                                       |
| `label:properties`, `label:classes` | The label property and its classes, each matching a model class by its `fair:osm_tags` or its name    |
| `dataset:zoom`                      | The zoom `just try` reads the imagery at                                                              |
| `labels` asset                      | The GeoJSON labels                                                                                    |
| `xyz` link                          | The imagery tile URL; for a model with several inputs, one link per input, titled with the input name |

The [dinov3_damage example](https://github.com/hotosm/fAIr-models/blob/develop/models/dinov3_damage/finetune-example.json)
has two inputs. A file this repository holds is linked by its raw URL on `develop`
(`https://raw.githubusercontent.com/hotosm/fAIr-models/refs/heads/develop/models/<model>/...`);
`just validate` and `just try` read such URLs from the checkout, so a pull request can add the file.

When an example class doesn't match a model class by tag or name, map it on the link with
`fair:class_map`, which takes the same `"property=value": "model class"` pairs as fAIr's training
`class_map`, as in the
[dinov3_convnext_buildings item](https://github.com/hotosm/fAIr-models/blob/develop/models/dinov3_convnext_buildings/stac-item.json).

## fair:split_spec

`fair:split_spec` tells readers how [`split_dataset`](model.md#split_dataset) splits the data.
fAIr shows `strategy` under "Fine-tuning split" in the model details, with `description` in its
tooltip. It has `strategy` (`spatial`, or a name of your own for a split `spatial_split` can't make), `default_ratio`, `seed`
and `description`. Set `default_ratio` to the default of `training.val_ratio` and `seed` to the first seed the split tries.

```json title="fair:split_spec (dinov3_convnext_buildings)"
"fair:split_spec": {
    "strategy": "spatial",
    "default_ratio": 0.2,
    "seed": 42,
    "description": "Neighboring tiles stay together: whole blocks of tiles are set aside for testing, then for validation, and the rest train the model. ..."
}
```

## fair:preview

`fair:preview` sets where [try-now](https://hotosm.github.io/fAIr/overview/definitions/) opens the
map, at which zoom and on which imagery. Set it to a place where the model works well;
`fair dataset build --from-preview` builds the [sample dataset](model.md#sample-dataset) there.

| Field            | Description                                                                  |
| ---------------- | ---------------------------------------------------------------------------- |
| `center`         | Map center as `[lon, lat]`                                                   |
| `zoom`           | `recommended`, `min` and `max` zoom levels, with `min <= recommended <= max` |
| `imagery`        | Tile source: `url`, `type`, `name`, `attribution`                            |
| `pre_imagery`    | Tile source for a `pre` input, with the same fields                          |
| `bbox`           | Optional bounding box `[minx, miny, maxx, maxy]`                             |
| `thumbnail_href` | Optional URL to a static preview image                                       |
| `place`          | Optional `name`, `country`, `country_code`                                   |

```json title="fair:preview (dinov3_convnext_buildings)"
"fair:preview": {
    "center": [-13.2372, 8.4753],
    "zoom": {"recommended": 19, "min": 19, "max": 21},
    "imagery": {
        "url": "https://api.imagery.hotosm.org/raster/collections/openaerialmap/items/69075f1de47603686de24fe8/tiles/WebMercatorQuad/{z}/{x}/{y}?assets=visual",
        "type": "tms",
        "name": "OpenAerialMap - Freetown",
        "attribution": "OpenAerialMap"
    },
    "place": {"name": "Freetown", "country": "Sierra Leone", "country_code": "SL"}
}
```

Set `zoom.recommended` to the zoom whose resolution is closest to the model's `gsd`. At zoom z, one
pixel covers 156543 x cos(latitude) / 2^z meters: about 0.30 m at zoom 19 and 0.04 m at zoom 22 on
the equator. Set `min` and `max` to the zooms you checked the model on. Try-now must return within
60 seconds at each of them, cold start excluded; [CI](model.md#ci-checks) times `min`. Pick preview
imagery at least as fine as `gsd`. The waste model (`gsd` 0.037) opens at zoom 22; at zoom 19 it
flags rooftops and streets as waste
([README](https://github.com/hotosm/fAIr-models/blob/develop/models/yolo_swag_waste_grid_segmentation/README.md)).

Try-now predicts on a 5 by 5 grid of tiles at the chosen zoom, so each zoom step quarters the area:
about 380 m across at zoom 19 and 48 m at zoom 22 on the equator. Its Resolution presets Low, Mid
and High are zoom 18, 19 and 20, and a preset outside `min` to `max` is disabled. The model opens
at `recommended`, on its preset when there is one. The Confidence presets set
`inference.confidence_threshold` to 0.25, 0.5 or 0.75. A model whose default falls between
presets, such as the buildings model's 0.68, opens with the nearest preset selected.

[![Try-now Parameters panel with the Resolution and Confidence presets of DINOv3 ConvNeXt buildings](images/try-parameters.jpg){ width="300" }](images/try-parameters.jpg)

## mlm:tasks

`mlm:tasks` takes one or more of these values. A dataset fits the model when its `label:tasks`
include the matching label task.

| `mlm:tasks` value       | Dataset `label:tasks` | Typical output                      |
| ----------------------- | --------------------- | ----------------------------------- |
| `semantic-segmentation` | `segmentation`        | polygons                            |
| `instance-segmentation` | `segmentation`        | polygons                            |
| `object-detection`      | `detection`           | boxes or polygons                   |
| `classification`        | `classification`      | existing geometries with attributes |

## Keywords

`keywords` holds at least one feature, such as `building`, `road`, `tree` or `water`; at least one
task, matching `mlm:tasks`; and exactly one geometry, the one `predict` returns. For example
`["building", "semantic-segmentation", "polygon"]`. `just validate` doesn't check these rules, but
the integration test fails on a prediction with another geometry.

| Geometry  | GeoJSON geometry                |
| --------- | ------------------------------- |
| `polygon` | `Polygon`, `MultiPolygon`       |
| `line`    | `LineString`, `MultiLineString` |
| `point`   | `Point`, `MultiPoint`           |

Feature keywords are free text, so a new one doesn't need a pull request. A model and a dataset it
trains on share at least one keyword.

## fair:label_geometry_types

By default a model trains only on labels of its geometry keyword. A model that trains on more
label geometries lists all of them, its keyword included, in `fair:label_geometry_types`. A
dataset lists the geometries of its labels in its own keywords, and one dataset can hold several,
such as tree points and tree group polygons. A dataset with a geometry the model doesn't list fails
the compatibility check, which runs when a fine-tune starts and when `just validate` checks the
sample.

```json title="A tree detector that also trains on points"
"keywords": ["tree", "object-detection", "polygon"],
"fair:label_geometry_types": ["point", "polygon"]
```

## mlm:total_parameters and fair:flops

| Property               | Value                                                                                                                                                        |
| ---------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `mlm:total_parameters` | Number of floating-point weights in the ONNX model's initializers                                                                                            |
| `fair:flops`           | Floating-point operations (twice the multiply-accumulate count) of the first ONNX session run that `predict` makes on the try-now tiles, for the whole batch |

For a trainable model, CI measures both on the `model` asset and fails on a mismatch. The first
CI run fails and prints the exact measured values in the log of the benchmark step of
`build-model-images.yml`; copy them in.

## fair:osm_tags

`fair:osm_tags` on a class lists the OSM tags whose labels belong to it. `["*"]` accepts any value
of the tag. A label also matches a class when one of its properties equals the class `name`.

```json title="fair:osm_tags (dinov3_convnext_buildings)"
"classification:classes": [
    {"name": "background", "value": 0},
    {
        "name": "building",
        "value": 1,
        "fair:osm_tags": {"building": ["*"]}
    }
]
```

When a fine-tune starts, fAIr sets `label` on each label to the `value` of its class, from the
first `mlm:output` with `classification:classes`, and the pipeline reads `label`. When a dataset
class matches nothing, the fine-tune stops and lists the classes on both sides. Map them with
`class_map`, from a dataset class as `property=value` to a model class `name`, such as
`fair model train ... --class-map '{"roof=iron": "metal_sheet"}'`. A label can also map to a class
marked `"nodata": true`, by name or with `class_map`. fAIr sets `label` to that class's `value`, and
the pipeline decides what to do with those labels, such as leaving their pixels out of the loss.

fAIr treats an inference hyperparameter of type `str` whose key ends in `_geojson_uri` as a GeoJSON
input. Unless the user supplies a GeoJSON, fAIr fills it with the OSM features matching the tags
of all classes. To fetch a different set, set `fair:osm_tags` on that entry in
`fair:hyperparameters_spec`. It replaces the class tags, so list every tag, as
[dinov3_damage](https://github.com/hotosm/fAIr-models/blob/develop/models/dinov3_damage/stac-item.json)
does with `building`, `damaged:building` and `destroyed:building`.

## Hyperparameters

`mlm:hyperparameters` holds the defaults. Keys starting `training.` go to `training_pipeline`
without the prefix, as one `hyperparameters` dict; keys starting `inference.` go to `predict` as
`params`. fAIr merges a user's overrides into these defaults. Training drops overrides that
`fair:hyperparameters_spec` doesn't declare, and prediction rejects them.

```json title="mlm:hyperparameters (dinov3_convnext_buildings)"
"mlm:hyperparameters": {
    "training.epochs": 50,
    "training.early_stop_patience": 10,
    "training.samples_per_epoch": 48,
    "training.batch_size": 8,
    "training.learning_rate": 0.0002,
    "training.val_ratio": 0.2,
    "training.tune_postprocess_trials": 15,
    "inference.confidence_threshold": 0.68,
    "inference.outlines": "regular"
}
```

A trainable model needs `training.epochs`, `training.batch_size` and `training.learning_rate`, and
every model needs `inference.confidence_threshold`. Also declare `training.val_ratio`. Declare
`training.split_seed` only to let users change the seed; a pipeline may fix it, as the DINOv3 ConvNeXt
buildings model does.

`fair:hyperparameters_spec` holds at most 10 entries, one for every key in `mlm:hyperparameters`.
Each has a `key` without the prefix, a `type` (`int`, `float`, `str` or `bool`), a `default` and a
`description`, plus `min` and `max` for numbers or `values` for a fixed set of strings.
`confidence_threshold` needs `min` and `max`. fAIr builds the fine-tuning form from the spec and
checks overrides against it.

```json title="fair:hyperparameters_spec (dinov3_convnext_buildings, excerpt)"
"fair:hyperparameters_spec": [
    {
        "key": "learning_rate",
        "type": "float",
        "default": 0.0002,
        "min": 1e-07,
        "max": 1.0,
        "description": "AdamW learning rate for the output head. ..."
    },
    {
        "key": "outlines",
        "type": "str",
        "default": "regular",
        "values": ["regular", "regular-fill", "pixel"],
        "description": "'regular' gives square walls and round huts. ..."
    }
]
```

[Expose few hyperparameters](model.md#expose-few-hyperparameters) says which keys to expose.

## mlm:input and mlm:output

Each `mlm:input` entry describes one image the model reads:

| Field                     | Value                                                                                     |
| ------------------------- | ----------------------------------------------------------------------------------------- |
| `name`                    | Lowercase letters, digits, `_` or `-`: `image` for one image, `pre` and `post` for a pair |
| `bands`                   | `red`, `green`, `blue`                                                                    |
| `input.shape`             | `[-1, 3, H, W]`, or a fixed batch of 1, where H and W are the size `preprocess` produces  |
| `input.dim_order`         | `["batch", "bands", "height", "width"]`                                                   |
| `input.data_type`         | `float32`                                                                                 |
| `pre_processing_function` | `models.<model>.pipeline:preprocess`                                                      |
| `description`             | Optional; a few words that label the input's imagery tab in fAIr                          |
| `fair:optional`           | Optional; `true` when a prediction may leave the input out                                |

Chips are 256 x 256 pixels. A model turns them into its input size in `preprocess` or `predict`,
by resizing them or by joining neighboring chips into windows. A dataset holds each input's chips
in the asset `chips-<input name>`. The first input is always required; when a prediction leaves
out an optional one, `input_images` lacks it and `predict` works without it.

fAIr takes vector output only: a raw mask can be an intermediate step, but `predict` returns
GeoJSON features of the geometry in [Keywords](#keywords). Give the post-processed features their
own `mlm:output` entry with a `variables` list, a `result.dim_order` of `["batch", "variables"]`
and the `classification:classes` of the predicted features, as the
[DINOv3 ConvNeXt buildings item](https://github.com/hotosm/fAIr-models/blob/develop/models/dinov3_convnext_buildings/stac-item.json)
does. Each output's `post_processing_function` is `models.<model>.pipeline:postprocess`.

Describe each feature property as a variable in `cube:variables`, and the features as a
`geometry` dimension in `cube:dimensions`. The class variable lists the class values in `values`.
Every model declares a `confidence` variable with an `extent` of `[0, 1]`. Give each variable its
own `data_type` when they differ; a text variable omits `data_type` and lists its allowed text in
`values`. Leave out properties that repeat the class, such as a class name.

```json title="cube:dimensions and cube:variables (dinov3_convnext_buildings)"
"cube:dimensions": {
    "features": {
        "type": "geometry",
        "bbox": [-180, -90, 180, 90],
        "geometry_types": ["Polygon"],
        "reference_system": 4326
    }
},
"cube:variables": {
    "class": {
        "dimensions": ["features"],
        "type": "data",
        "values": [1],
        "data_type": "uint8"
    },
    "confidence": {
        "dimensions": ["features"],
        "type": "data",
        "extent": [0, 1],
        "data_type": "float32"
    }
}
```

The integration test fails when a prediction feature misses a declared variable or carries an
undeclared class value. fAIr colors each class by its optional `color_hint`, such as `E53935`,
builds the legend from class titles, and shows the variables on hover.

## Serving resources

These properties size one serving pod. Unset ones take the defaults from
[`knative-service.yaml`](https://github.com/hotosm/fAIr-models/blob/develop/fair/infra/knative-service.yaml),
and a template set by `FAIR_KNATIVE_TEMPLATE` replaces those defaults.

| Property              | Default | Sets                                                                                                   |
| --------------------- | ------- | ------------------------------------------------------------------------------------------------------ |
| `fair:cpu_request`    | `500m`  | CPU reserved for the pod; needs `fair:cpu_limit`                                                       |
| `fair:cpu_limit`      | `2`     | CPU the pod may use, `100m` to `4`; below `500m`, also set `fair:cpu_request` no higher than it        |
| `fair:memory_request` | `1Gi`   | Memory reserved for the pod, in `Gi`; needs `fair:memory_limit`                                        |
| `fair:memory_limit`   | `3Gi`   | Memory the pod may use, `0.5Gi` to `16Gi`; needs `fair:memory_request`                                 |
| `fair:min_scale`      | `0`     | Pods kept running when idle; `1` keeps one pod warm                                                    |
| `fair:node_pool`      | unset   | Value of the node label named by `FAIR_KNATIVE_NODE_SELECTOR_KEY`; ignored when that variable is unset |

Offline prediction pods on CPU read the same `fair:cpu_*` and `fair:memory_*` properties, and
otherwise request 1Gi of memory, limit it to 2Gi, and don't set a CPU request or limit. A pod whose requests exceed every
node's free CPU or memory
[stays Pending](https://kubernetes.io/docs/concepts/configuration/manage-resources-containers/#my-pods-are-pending-with-event-message-failedscheduling),
so keep requests small.

## Assets

| Asset key         | Required  | Holds                                                                                          | Fields                                               |
| ----------------- | --------- | ---------------------------------------------------------------------------------------------- | ---------------------------------------------------- |
| `model`           | yes       | ONNX model                                                                                     | `mlm:artifact_type`: `onnx`                          |
| `source-code`     | yes       | Link to the model directory on GitHub                                                          | `mlm:entrypoint`                                     |
| `mlm:inference`   | yes       | Inference image                                                                                | `href` = image reference                             |
| `checkpoint`      | trainable | Pretrained weights                                                                             | `mlm:artifact_type`, such as `torch.save`            |
| `mlm:training`    | trainable | Training image                                                                                 | `href` = `ghcr.io/hotosm/fair-models/<model>:latest` |
| `batch-inference` | no        | Offline prediction image of a [prediction-only model](model.md#prediction-only-models)         | `href` = image reference                             |
| `readme`          | no        | The README, recommended                                                                        | absolute URL to the raw file                         |
| `splits`          | trainable | Train, validate and test areas ([Base model scores and splits](#base-model-scores-and-splits)) | `type` = `application/geo+json`                      |

The `checkpoint` and `model` `href` values are direct HTTP(S) URLs to the files (see
[Weights](model.md#weights)). Validation rejects any other `href`, such as
`ResNet18_Weights.DEFAULT` or a local path, and sends a HEAD request to each URL.

The `source-code` asset's `mlm:entrypoint` names a function in the model package, such as
`models.dinov3_convnext_buildings.pipeline:run_inference`. Deploying the serving service needs it:
the service imports `predict` from the `predict` module of that package.

The `readme` `href` is an absolute URL, such as
`https://raw.githubusercontent.com/hotosm/fAIr-models/refs/heads/develop/models/dinov3_convnext_buildings/README.md`,
because a relative path doesn't resolve in a deployed catalog.

Each runtime asset declares its hardware with `mlm:accelerator` and `mlm:accelerator_count`
([MLM allows these on an asset](https://github.com/stac-extensions/mlm#item-properties-and-collection-fields)).
Training reads `mlm:training` and offline prediction reads `mlm:inference`, each falling back to
the item-level fields. Live serving ignores them.

## cite-as link

When the model or its weights come from a published paper, add a `cite-as` link to its DOI, or
its arXiv URL.

```json
"links": [
    {
        "rel": "cite-as",
        "href": "https://doi.org/10.48550/arXiv.1505.04597",
        "title": "U-Net: Convolutional Networks for Biomedical Image Segmentation"
    }
]
```
