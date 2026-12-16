# dinov3-damage

Grades each building footprint as `no-damage`, `minor-damage`, `major-damage` or `destroyed` from post-event RGB imagery, compared with pre-event imagery when it is given. It is meant for a first damage map after a disaster, for mappers to review and correct in OpenStreetMap. It isn't meant for decisions about a single building without that review. It needs post-event imagery of about 0.5 m per pixel (zoom 18). Pre-event imagery of the same area is optional for prediction and required for fine-tuning. It is trained on 19 fires, floods, storms, earthquakes, tsunamis and volcanic eruptions, 11 of them in the United States. The weights and the sample imagery are for non-commercial use only (see [License](#license)).

![The base model on the sample area in the Trishuli valley, Nepal: buildings on the debris flow and along the river graded destroyed in red, most others no-damage in green, some intact roofs graded minor-damage in yellow, a few major-damage in orange](https://huggingface.co/hotosm/earthquake-damage-assessment-model/resolve/main/images/trishuli-prediction.jpg)

The base model on the sample area. Imagery: Vantor, CC BY-NC 4.0, from OpenAerialMap. Footprints: © OpenStreetMap contributors.

## Architecture

A frozen DINOv3 ViT-S/16 encoder runs a siamese pass over both images, a UperNet decoder fuses them, and two heads predict building localization and damage on the xBD Joint Damage Scale. Each footprint gets the class at the 80th percentile of its pixels' expected severity, rounded. Its confidence is the mean probability of that class over its pixels. The model has 32.5M parameters and needs 255 GFLOPs per 512 px window. Training, inference and pooling come from the [dda](https://github.com/hotosm/dda) package; this directory connects them to fAIr.

The model takes two inputs: `post`, the post-event RGB chips (dataset asset `chips-post`), and `pre`, the optional pre-event chips of the same tiles (`chips-pre`). Without `pre`, the post chips stand in for it, as in training, where each pair has a 30% chance per step of its pre image being replaced by the post image. Both are scaled to 0 to 1 and normalized with the ImageNet mean and standard deviation, and are not stretched or color corrected. Prediction mosaics the chips of each input, reprojects the pre mosaic onto the post grid and slides a 512 px window with a 384 px stride over the area. The output is a GeoJSON `FeatureCollection` of footprint polygons in EPSG:4326 with `damage_class`, `confidence` and `osm_id`.

## Pretrained source

The encoder is Meta's DINOv3 ViT-S/16, pretrained on LVD-1689M web images. The decoder and heads are trained on [xBD](https://xview2.org/dataset), 6,177 training, 933 validation and 933 test image pairs from 19 disasters. xBD is CC BY-NC-SA 4.0. The weights and the split map are on the [model card](https://huggingface.co/hotosm/earthquake-damage-assessment-model).

![xBD image pairs per event and split: socal-fire has the most with 1,403; ten events appear in all three splits and nine only in train](https://huggingface.co/hotosm/earthquake-damage-assessment-model/resolve/main/images/xbd-splits.png)

## Training on fAIr

A dataset for this model carries `chips-post`, `chips-pre` and polygon labels; fine-tuning needs both images. A label matches a class by its name (`no-damage`, `minor-damage`, `major-damage`, `destroyed`) or by OpenStreetMap tag: `building=*` maps to `no-damage` and `destroyed:building=*` to `destroyed`. Map other tags with `class_map`, described in [fair:osm_tags](https://hotosm.github.io/fAIr-models/contributing/model-item/#fairosm_tags). `split_dataset` groups chips into 2 x 2 tile blocks, one 512 px window each. It keeps the blocks that touch a label and assigns whole blocks to train or validation, stratified by the damage classes each block holds. `train_model` tunes only the localization and damage heads, keeps the epoch with the best validation destroyed F1 and returns the base checkpoint when no epoch beats it. Training stops after `early_stop_patience` epochs without a gain; the defaults are in the item's `fair:hyperparameters_spec`.

## Prediction

`buildings_geojson_uri` is the `https://` URL of a GeoJSON of the footprints to grade; left empty, the model grades the OpenStreetMap `building=*`, `damaged:building=*` and `destroyed:building=*` footprints in the area. `confidence_threshold` drops buildings below that confidence and keeps no-data buildings. A footprint with less than 90% of its pixels imaged in post, and in pre when it is given, comes back as `no-data` (class -1) with a null confidence.

## Accuracy

On the 933 xBD test pairs, kept out of training and model selection and scored per building pixel over 512 px windows, the base model has a damage macro F1 of 0.755, a harmonic damage F1 (the xBD damage score) of 0.712 and a destroyed F1 of 0.868. The test split shares disaster events with the training data, so expect lower scores on a new event. These scores are with pre imagery; accuracy without it isn't measured.

![Per-class F1 on the xBD test split: no-damage 0.94 for ViT-S/16 and 0.95 for ViT-L/16, minor-damage 0.50 and 0.52, major-damage 0.71 and 0.74, destroyed 0.87 and 0.88](https://huggingface.co/hotosm/earthquake-damage-assessment-model/resolve/main/images/per-class-f1.png)

The figure also shows the larger ViT-L/16 checkpoint from the model card, which fAIr doesn't serve and which was trained on a different split.

OSM labels hold only standing and destroyed buildings, so a minor or major prediction adds a class with F1 0 to the macro F1. Judge a fine-tune on OSM labels by destroyed F1.

A fine-tune on 788 OSM-labeled buildings in the Trishuli valley, about 4 km south-southwest of the sample, beat the base model on validation destroyed F1. The table counts the 297 of those buildings in its validation chips. Those chips also select the epoch, so the fine-tuned column is optimistic. The fine-tuned model grades 2 fewer buildings destroyed but stops grading most intact buildings minor or major.

|                                          | base      | fine-tuned |
| ---------------------------------------- | --------- | ---------- |
| grade matches OSM label                  | 189 (64%) | 283 (95%)  |
| destroyed graded destroyed (of 49)       | 45        | 43         |
| no-damage graded minor or major (of 248) | 103       | 7          |

![fAIr try-now on the fine-tune area: fine-tuned model left of the slider, base model right](https://huggingface.co/hotosm/earthquake-damage-assessment-model/resolve/main/images/try-compare.jpg)

Imagery: Vantor, CC BY-NC 4.0, from OpenAerialMap. Footprints: © OpenStreetMap contributors.

## Limitations

Minor and major damage are the weakest classes; treat them as a prompt for a closer look. On a new event the base model tends to grade intact buildings as minor or major damage (103 of 248 in the fine-tune area above); a fine-tune on labeled buildings of the event reduces this.

Most of the training data and 775 of the 933 test image pairs come from the United States, so expect lower accuracy on other building types and landscapes.

With pre imagery the model grades the difference between the two images, so a pre and post pair from different sensors or seasons can read as damage on intact buildings.

Cloud and haze in either image can be graded as damage, because the model doesn't have a cloud class. Pick cloud-free imagery for both dates.

Pre imagery, when given, must be aligned with post closely enough that a footprint covers the same building in both. The model reprojects the pre image onto the post grid at its georeferenced position and doesn't correct an offset between them.

With few labels or cloudy imagery a fine-tune may not beat the base model; training then returns the base checkpoint.

## Usage

`just try` runs the model in a local fAIr: it registers the base model, builds a dataset, fine-tunes and publishes the local model for try-now. With the fine-tune area above:

```bash
curl -LO https://huggingface.co/datasets/kshitijrajsharma/share/resolve/main/dinov3_damage/trishuli_finetune_labels.geojson
just try dinov3_damage --labels=trishuli_finetune_labels.geojson \
  --imagery='pre=https://api.imagery.hotosm.org/raster/collections/openaerialmap/tiles/WebMercatorQuad/{z}/{x}/{y}?assets=visual&ids=6a92f09910691da75dd828c3' \
  --imagery='post=https://api.imagery.hotosm.org/raster/collections/openaerialmap/tiles/WebMercatorQuad/{z}/{x}/{y}?assets=visual&ids=6a9fc8629626406760102f7d'
```

Stop the local stack with `just down` first; [Trying a model in fAIr](https://hotosm.github.io/fAIr-models/contributing/model/#trying-a-model-in-fair) lists what it needs. When it finishes, open http://localhost:8000/try-fair, switch to Advanced mode and pick the base or the fine-tuned model. `just try --help` lists the other options.

## Citation

```bibtex
@article{gupta2019xbd,
  title   = {xBD: A Dataset for Assessing Building Damage from Satellite Imagery},
  author  = {Gupta, Ritwik and Hosfelt, Richard and Sajeev, Sandra and Patel, Nirav and Goodman, Bryce and Doshi, Jigar and Heim, Eric and Choset, Howie and Gaston, Matthew},
  journal = {arXiv preprint arXiv:1911.09296},
  year    = {2019}
}

@article{simeoni2025dinov3,
  title   = {DINOv3},
  author  = {Sim{\'e}oni, Oriane and Vo, Huy V. and Seitzer, Maximilian and Baldassarre, Federico and Oquab, Maxime and others},
  journal = {arXiv preprint arXiv:2508.10104},
  year    = {2025}
}
```

## License

The pipeline code is AGPL-3.0-only. The pretrained checkpoint, trained on xBD, is CC BY-NC-SA 4.0 per its [model card](https://huggingface.co/hotosm/earthquake-damage-assessment-model#license). The checkpoint and the ONNX model contain Meta's DINOv3 ViT-S/16 encoder weights under the [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md). The STAC item declares `other` with links to both licenses, and local models fine-tuned from it inherit both links.
