---
icon: lucide/file-json
---

# STAC extension schemas

fAIr defines three STAC extensions on top of MLM, Label, Version and Classification.

Each schema follows the [STAC Extension](https://stac-extensions.github.io/) pattern: a JSON Schema with a `$id` matching its published URL, a `stac_extensions` check, required properties, and field definitions.

## Base model

Extends the [MLM Extension](https://stac-extensions.github.io/mlm/v1.5.1/schema.json) with training pipeline metadata: metrics spec, split spec, hyperparameter bounds, and runtime container references.

| Field               | Value                                                                                                                                                                                                                                                                                                                                                                     |
| ------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Schema file         | [`fair/schemas/v1.0.0/base-model/schema.json`](https://github.com/hotosm/fAIr-models/blob/develop/fair/schemas/v1.0.0/base-model/schema.json)                                                                                                                                                                                                                             |
| Required properties | `title`, `description`, `mlm:name`, `mlm:architecture`, `mlm:tasks`, `mlm:framework`, `mlm:framework_version`, `mlm:pretrained`, `mlm:input`, `mlm:output`, `mlm:hyperparameters`, `keywords`, `version`, `license`, `providers`, `fair:preview` (with `zoom.recommended`, `zoom.min` and `zoom.max`); `fair:metrics_spec` and `fair:split_spec` only with `mlm:training` |
| Hyperparameter spec | `fair:hyperparameters_spec`, which `just validate` requires with `mlm:hyperparameters`: a type, default and description for every key, and optional bounds (see [Hyperparameters](contributing/model-item.md#hyperparameters))                                                                                                                                            |
| Required assets     | `source-code`, `mlm:inference` and `model`; `checkpoint` with `mlm:training`                                                                                                                                                                                                                                                                                              |
| Optional assets     | `mlm:training` (a base model without it is prediction-only); `splits`, an `application/geo+json` file of train, validate and test areas (see [Base model scores and splits](contributing/model-item.md#base-model-scores-and-splits)); `just validate` requires `splits` with `mlm:training`                                                                              |

### fair: fields

MLM and the other extensions don't define these, so fAIr adds them:

- `fair:metrics_spec`: what each metric means
- `fair:split_spec`: how the data is split
- `fair:hyperparameters_spec`: the type, default and bounds of each hyperparameter
- `fair:label_geometry_types`: the label geometries a model trains on
- `fair:flops`: the compute cost of a prediction
- `fair:osm_tags`: the OSM tags that belong to a class, or that a `*_geojson_uri` input fetches by default ([Classification](https://github.com/stac-extensions/classification#class-object) doesn't define one)
- `fair:optional`: an input a prediction may leave out ([MLM input](https://github.com/stac-extensions/mlm/blob/v1.5.1/README.md#model-input-object) doesn't define one)
- `fair:finetune-example`: a link relation, set in `links`, to a STAC item with the Label extension that describes a labeled area the base model can be fine-tuned on. MLM uses `derived_from` for the data a model was trained, validated and tested on ([MLM best practices](https://github.com/stac-extensions/mlm/blob/v1.5.1/best-practices.md)), and the `example` relation of the deprecated [Example Links](https://github.com/stac-extensions/example-links) extension links to code, so neither covers it

[Model STAC item](contributing/model-item.md) documents every field.

## Dataset

Extends the [Label Extension](https://stac-extensions.github.io/label/v1.0.1/schema.json) with fAIr training data metadata: user attribution, chip counts, and download archives.

| Field               | Value                                                                                                                                   |
| ------------------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| Schema file         | [`fair/schemas/v1.0.0/dataset/schema.json`](https://github.com/hotosm/fAIr-models/blob/develop/fair/schemas/v1.0.0/dataset/schema.json) |
| Required properties | `title`, `description`, `label:type`, `label:tasks`, `label:classes`, `keywords`, `fair:user_id`, `version`, `deprecated`, `providers`  |
| Required assets     | `labels`; chips go in `chips-<input name>`                                                                                              |

The chips of one tile carry the same filename in every input, and the imagery of each input is linked with `rel` `source` and the title `Imagery for input <input name>`. A dataset whose chips are a single `chips` asset gives them to the `image` input of a model with one input.

### How labels are encoded

Labels keep their source form. The [Label Extension](https://github.com/stac-extensions/label)
defines `label:properties` as "the names of the property field(s) in each `Feature` of the label
asset's `FeatureCollection` that contains the classes", so the item names those properties and the
values found:

```json
"label:type": "vector",
"label:properties": ["building"],
"label:classes": [{"name": "building", "classes": ["house", "yes"]}]
```

OSM labels keep their `tags`, with each matched tag key, such as `building`, copied beside them.
Your own labels carry a `class` property. When a fine-tune starts, fAIr writes the matching model
class `value` to `label` in the copy the pipeline reads; see
[fair:osm_tags](contributing/model-item.md#fairosm_tags). `label:properties` is `null` for `label:type: "raster"`, per the
extension.

## Local model

Extends the base model schema with training provenance: links to the base model and dataset, evaluation metrics, training duration, and ZenML artifact references.

| Field               | Value                                                                                                                                                                                                                                                                        |
| ------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Schema file         | [`fair/schemas/v1.1.0/local-model/schema.json`](https://github.com/hotosm/fAIr-models/blob/develop/fair/schemas/v1.1.0/local-model/schema.json)                                                                                                                              |
| Required properties | `title`, `description`, `mlm:name`, `mlm:architecture`, `mlm:tasks`, `mlm:framework`, `mlm:framework_version`, `mlm:pretrained`, `mlm:pretrained_source`, `mlm:input`, `mlm:output`, `mlm:hyperparameters`, `keywords`, `version`, `deprecated`, `fair:user_id`, `providers` |
| Required assets     | `model`, `checkpoint`, `source-code`, `splits`                                                                                                                                                                                                                               |

Items that reference [`v1.0.0`](https://github.com/hotosm/fAIr-models/blob/develop/fair/schemas/v1.0.0/local-model/schema.json) don't need the `splits` asset.

## Versioning and IDs

Each item type follows the [STAC Version Extension](https://github.com/stac-extensions/version).

### IDs

| Type        | ID                       | How determined                                                          |
| ----------- | ------------------------ | ----------------------------------------------------------------------- |
| Base model  | Slug                     | `item_id` from the STAC JSON file (such as `dinov3_convnext_buildings`) |
| Dataset     | Slug                     | `_slugify(title)` or `item_id` from the STAC JSON file                  |
| Local model | ZenML model version UUID | Unique per user/training run, passed as `item_id` on promotion          |

Local models use UUIDs because the same base model and dataset pair can produce different fine-tuned models across users and training runs.

### Version lifecycle

All three types use the `version` property (string, starting at `"1"`).

Base models and datasets follow the same pattern:

1. On first register: `version: "1"`, item ID is the slug (such as `dinov3_convnext_buildings`)
2. On re-register: previous item is archived as `{slug}-v{N}` with `deprecated: true`, new item keeps the original slug with `version: "{N+1}"`
3. Archived items link to their successor via `successor-version`; the active item links back via `predecessor-version`

Base models match on `mlm:name`, datasets match on `title` to find previous active versions.

Local models get their version from ZenML's model version number. Promoting a new version deprecates the previous local model item and links it to its successor.

### Version links

All items use links from the [Version Extension](https://stac-extensions.github.io/version/v1.2.0/schema.json):

| Link relation         | Direction           | Present on                  |
| --------------------- | ------------------- | --------------------------- |
| `predecessor-version` | current -> previous | Items with version > 1      |
| `successor-version`   | old -> new          | Archived (deprecated) items |

In a STAC API catalog, links between its items are stored relative to the catalog root, for example
`collections/datasets/items/<id>`. stac-fastapi-pgstac resolves them against the URL each request
used, so the same item links correctly from inside the stack and from its public address.

### Example

After registering a dataset three times:

| Item ID               | Version | Deprecated | Links                       |
| --------------------- | ------- | ---------- | --------------------------- |
| `buildings-banepa-v1` | 1       | true       | `successor-version` -> v2   |
| `buildings-banepa-v2` | 2       | true       | `successor-version` -> v3   |
| `buildings-banepa`    | 3       | false      | `predecessor-version` -> v2 |

## Timestamps

| Property  | Set by                      | Purpose                                |
| --------- | --------------------------- | -------------------------------------- |
| `created` | Builder (on first creation) | When the STAC item was first published |
| `updated` | Backend (on every publish)  | When the item was last modified        |

## Validation

Schemas are registered into PySTAC's `JsonSchemaSTACValidator.schema_cache` at runtime so `item.validate()` resolves them without network access:

```python
from fair.stac.validators import validate_item
import pystac

item = pystac.Item.from_file("models/dinov3_convnext_buildings/stac-item.json")
errors = validate_item(item)
```
