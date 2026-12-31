# ffdamage-xbd

Footprint-free building damage detection from a single post-event satellite image.

## What it does

The model looks at one post-event RGB image and returns one point per building it finds. No building footprints and no
pre-event image are needed. Each point carries a `confidence` (how sure the model is that a building is there) and
`p_damaged`, the probability that the building is damaged. Damage is binary: `class` is 2 (damaged) when `p_damaged`
reaches the damage threshold (0.5 by default) and 1 (undamaged) otherwise. The output is a GeoJSON FeatureCollection
of Points in EPSG:4326 with the properties `class`, `confidence` and `p_damaged`.

The network is a DINOv3 ConvNeXt-L encoder with LoRA adapters (rank 16), a CenterNet-style point head at stride 8 and a
damage head. Large images are processed in overlapping windows, and each point is kept from the core of one window only.
The model code lives in the `ffdamage` package; this directory is a thin fAIr adapter over it. The training image
installs the package from a pinned git tag.

## Imagery

The model was trained on satellite imagery at about 0.5 m ground sampling distance. Chips are resampled internally to
that resolution, so OpenAerialMap chips up to zoom 19 are accepted. Zoom 18 is recommended at mid latitudes, where one
pixel is close to 0.5 m. The base model is not trained on drone imagery; for drone mosaics, fine-tune a local model
with `gsd_m` set to the drone resolution (see Fine-tuning). At drone resolution (0.2 m or finer) a large
roof can give several points, so points that the confidence map joins without a dip between them are merged. Georeferenced
RGB GeoTIFF chips are mosaicked before prediction.

### Raw images (drone frames)

Inputs do not have to be GeoTIFFs. A directory of raw JPEG/PNG/TIFF images is read as raw frames when it contains an
`images.json` file: a JSON object keyed by image file name, whose value for each image holds the fields below.

- `gsd_m` (required, or the `input_gsd_m` parameter as fallback): native metres per pixel of the image, e.g. flight
  height above ground divided by the focal length in pixels.
- `split` (required for training): `train`, `val` or `test`, and all three must be used. Raw frames are not map tiles,
  so the pipeline takes these splits as given: choose test images that don't overlap or adjoin the training or validation images on
  the ground.
- `corners` (optional): lon/lat of the pixel corners (0, 0), (W, 0), (W, H), (0, H). Predictions are then placed on
  the map with a flat-ground homography; without corners their geometry is null and only `px`/`py`
  locate them.

Each image is resampled to the model resolution and cut into 1024 px windows with 128 px overlap. Labels for raw
frames are polygons or points in image pixel coordinates (x right, y down) with an `image` property naming the file
and a damage class as described under Dataset. Every predicted point carries `image`, `px` and `py` (native pixels).

## Dataset

A dataset for this model carries post-event RGB chips and building labels, polygons or points (a point trains as a
10 m square around it). Every label belongs to one of the two classes, `undamaged` or `damaged`: name it in a `class`
property, or map the dataset's own classes with `class_map` (for example `{"damage=yes": "damaged"}`). OSM building
tags say nothing about damage, so no class declares `fair:osm_tags`; a plain OSM building dataset needs a `class_map`
and then trains every building as that class. No pre-event imagery and no damage severity levels are used.

The preview area is the edge of the Eaton fire burn in Altadena (see [Example: Eaton fire](#example-eaton-fire)). The CI
sample in `sample/` covers Bidur (Trishuli) in Nuwakot, Nepal, on the Vantor post-flood
composite of the 2026 Nepal floods. Its labels come from HOT's HDX dataset `hot_flood_npl_buildings_damage`: damaged
buildings are the ones OSM mappers tagged as destroyed or damaged and HOT manually validated; undamaged ones are
footprints HOT's AI layer scored as showing no visible damage, which nobody has checked by hand. Many destroyed
buildings were swept away, so their footprints now cover mud or riverbed: the model then has to flag a location
rather than a visible building.

## Fine-tuning

The default fine-tune (`lora_rank` 0) keeps the encoder frozen and trains the pyramid projections and heads on the
user's labels; it runs on CPU. With `lora_rank` > 0, LoRA adapters of that rank are added to the frozen encoder and
trained too, which is where most of the gain on a new domain comes from; it needs a GPU. `lora_rank` 16 with
`gsd_m` 0.1 on raw drone frames reproduces the drone model (about 3,000 frames, a few hours on one L40S). The export
merges the adapters, so the ONNX model has the same size and speed as the base. `gsd_m` (default 0.5) sets the resolution
chips are resampled to during fine-tuning. The local model stores it in its ONNX metadata and predicts at the same
resolution, so a model fine-tuned on drone mosaics with `gsd_m` around 0.1 keeps working at that resolution. Chips are split with
`fair.stac.splits.spatial_split`: whole blocks of tiles go to test and validation, with a one-tile gap around test.
`evaluate_model` reports building recall, damaged recall, precision, duplicates per building and inspections per
damaged building found on the test split, at the score cutoff that maximises F1 on the validation split
(`score_threshold`), for the fine-tuned model and, as baseline metrics, for the base model on the same split. When the
test labels contain no damaged building, damaged recall is reported as 0 and says nothing about the model.

`epochs` 0 skips training: the base model is exported unchanged (at the given `gsd_m`) and the labels are used only to
evaluate it and to set the cutoffs below. This is the cheapest way to adapt the model to a new event.

## Cutoffs

Two cutoffs decide what a mapper sees: `confidence_threshold` (is there a building) and `damage_threshold` (is it
damaged). The base model's defaults, .306 and .5, were chosen on xBD and are not tuned for any other event. After
training (or with `epochs` 0), the `tune_cutoffs` step fits both on the user's labels and returns them as
`recommended_inference_params`, which become the local model's default inference settings:

- `confidence_threshold`: the cutoff that maximises building F1.
- `damage_threshold`: the highest cutoff on `p_damaged` that still flags `damage_recall_target` (default .8) of the
  labelled damaged buildings. The default .5 is kept when fewer than 20 damaged buildings are labelled, or when the
  detector finds too few of them to reach the target, since chasing it would flag almost every building. A cutoff below
  .5 is also limited to 3 inspections per damaged building found (or the cost at .5, if that is higher).

The cutoffs are fitted on the validation split, or on all labels when `epochs` is 0. The step logs damaged recall
and inspections per damaged building found at the chosen cutoffs, and whether the target was reached; read the two
together, since a low damage cutoff buys recall by flagging intact buildings. Buildings labelled without a damage class
are left out of that cost. The recall target holds on the labels used to fit it, not as a guarantee on the rest of the area: labels a mapper picked by hand (often the obvious damage) give an optimistic
cutoff. For a cutoff that can be trusted on a new event, label a random sample of the area, ideally 100 or more
predicted points, rather than hand-picked buildings.

`damage_weight` (default 0, off) ranks damaged-looking buildings higher: the confidence s becomes
s (1 + w p) / (1 + w), with p the damage probability. With w = 0.5 the same number of points covers more damaged
buildings, at more inspections per damaged building found. Set it when fine-tuning (or with `epochs` 0), so that
`confidence_threshold` is refitted to the new score; changing it only at prediction time changes the number of points.

## Example: Eaton fire

A check on one event outside xBD, the Eaton fire in Los Angeles (January 2025), with CAL FIRE ground inspections as
damage labels and a Maxar scene from OpenAerialMap (0.31 m). Training, validation and test are separate strips of the
city (93, 38 and 124 chips). The test chips hold 1,277 damaged and 1,508 undamaged buildings, where a building cut by a
chip edge counts once per chip. Except in the first row, the cutoffs are the ones `tune_cutoffs` fitted.

| Model                           | Damaged recall | Undamaged buildings flagged | Inspections per damaged building found |
| ------------------------------- | -------------- | --------------------------- | -------------------------------------- |
| Base, default cutoffs           | 0.55           | 4.9 %                       | 1.19                                   |
| Base, `epochs` 0 (cutoffs only) | 0.68           | 6.4 %                       | 1.40                                   |
| Fine-tuned, `lora_rank` 0       | 0.77           | 17.1 %                      | 1.65                                   |
| Fine-tuned, `lora_rank` 16      | 0.77           | 0.3 %                       | 1.18                                   |

With `damage_weight` 0.5 and `damage_threshold` 0.5, damaged recall goes from 0.75 to 0.79 (`lora_rank` 0) and from 0.79
to 0.83 (`lora_rank` 16), and inspections per damaged building found from 1.30 to 1.46 and from 1.24 to 1.43. The base
model gains nothing from it here.

This is one fire, one training run per row, and a test area next to the training area. It shows what fine-tuning can add
on a new event, not what to expect elsewhere.

## Limits

- Damage is binary. There are no severity levels.
- Recall has a ceiling on some events and building types: buildings the detector does not find cannot be flagged, and no
  cutoff on `p_damaged` recovers them.
- The model was trained on xBD disasters only. Performance on other events, regions, sensors or imagery dates is not
  characterised. Check a sample before relying on the output.
- Post-event only: damage is judged from appearance after the event, without a pre-event reference.
- Duplicate points on large or fragmented buildings and points on parts of buildings occur; the test metrics
  report duplicates per building so the cost can be judged.
- CPU cost, measured with ONNX Runtime on a 2-4 core budget (int8 model, 245 MB): 3.2 s per 1024 x 1024 window on 2
  threads and 1.7 s on 4, about 12 s per km2 at 0.5 m on 2 cores; peak memory stayed under 3 GB. The int8 model
  matches fp32 on xBD test (building recall .71, precision .78, damage AUROC .98 for both). These numbers come from an
  EPFL cluster node, not the HOT cluster. In the inference container capped at 2 CPUs and 8 GB (laptop, 2 ONNX
  Runtime threads), a 1175 x 1332 px chip took 13 s (3.25 s per window) with a peak memory of 1.7 GB.

## License

The adapter code is AGPL-3.0-only, as is the rest of this repository. The checkpoint is trained on xBD, whose terms
are CC BY-NC-SA 4.0, and its encoder is initialised from Meta's DINOv3 ConvNeXt-L weights, which are covered by the
DINOv3 License. The STAC item therefore declares `other` and links both licences, as dinov3_damage does; local models
fine-tuned from it inherit them.

## Citation

- DINOv3: Siméoni et al., 2025, https://arxiv.org/abs/2508.10104
- xBD: Gupta et al., 2019, https://arxiv.org/abs/1911.09296
