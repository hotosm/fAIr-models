# dinov3-damage

Building damage grading from pre-event and post-event RGB imagery. A frozen DINOv3 ViT-S/16 encoder runs a siamese pass over both images, a UperNet decoder fuses them, and two heads predict building localization and damage on the xBD Joint Damage Scale. Each building footprint gets one class and the mean probability of that class over its pixels. Training, inference and pooling come from the [dda](https://github.com/hotosm/dda) package; this directory connects them to fAIr.

## Inputs and output

The model takes two inputs: `post`, the post-event RGB chips (dataset asset `chips-post`), and `pre`, the pre-event chips of the same tiles (`chips-pre`). Both are scaled to 0 to 1 and normalized with the ImageNet mean and standard deviation, and are not stretched or color corrected. Prediction mosaics the chips of each input, reprojects the pre mosaic onto the post grid and slides a 512 px window with a 384 px stride over the area. The output is a GeoJSON `FeatureCollection` of footprint polygons in EPSG:4326 with `damage_class`, `confidence` and `osm_id`.

## Training on fAIr

A dataset for this model carries `chips-post`, `chips-pre` and polygon labels whose class is one of `no-damage`, `minor-damage`, `major-damage` or `destroyed`. By default the item maps OpenStreetMap `building=*` to no damage and `destroyed:building=*` to destroyed; pass `class_map` at training to map an activation's own tags. `split_dataset` groups chips into 2 x 2 tile blocks, one 512 px window each. It keeps the blocks that touch a label and assigns whole blocks to train or val, stratified by the damage classes each block holds. `train_model` tunes only the localization and damage heads, keeps the epoch with the best val destroyed F1 and returns the base checkpoint when no epoch beats it. Training stops after `early_stop_patience` epochs without a val destroyed F1 gain; the defaults are in the item's `fair:hyperparameters_spec`.

## Prediction

`buildings_geojson_uri` names a GeoJSON of the footprints to grade; left empty, the model grades the OpenStreetMap `building=*` and `destroyed:building=*` footprints in the area. `confidence_threshold` drops buildings below that confidence and keeps no-data buildings. A footprint with less than 90% of its pixels imaged in both pre and post comes back as `no-data` (class -1) with a null confidence.

## Accuracy

The xBD test split has 933 image pairs, kept out of training and model selection. Scored per building pixel over 512 px windows, the base model has a damage macro F1 of 0.755 and a harmonic damage F1 (the xBD damage score) of 0.712. Per class, F1 is 0.94 for no damage, 0.50 for minor damage, 0.71 for major damage and 0.87 for destroyed ([model card](https://huggingface.co/hotosm/earthquake-damage-assessment-model#vit-s16-checkpoint)).

The test split shares disaster events with the training data, so expect lower scores on a new event.

OSM labels hold only standing and destroyed buildings, so any minor or major prediction adds that class to the macro F1 with an F1 of 0; judge a fine-tune on OSM labels by destroyed F1.

## Size and compute

The model has 32.5M parameters and needs 255 GFLOPs per 512 px window.

## Limitations

Minor and major damage are the weakest classes; treat them as a prompt for a closer look.

The model grades the difference between the two images, so a pre and post pair from different sensors or seasons can read as damage on intact buildings.

Cloud and haze in either image can be graded as damage, because the model doesn't have a cloud class. Pick imagery with a clear view of both dates.

Pre and post imagery must be aligned closely enough that a footprint covers the same building in both. The model reprojects the pre image onto the post grid at its georeferenced position and doesn't correct an offset between them.

A fine-tune on a small or cloudy area can fail to beat the base model.

## License

The pipeline code is AGPL-3.0-only. The pretrained checkpoint, trained on xBD, is CC BY-NC-SA 4.0 per its [model card](https://huggingface.co/hotosm/earthquake-damage-assessment-model#vit-s16-checkpoint). The checkpoint and the ONNX model contain Meta's DINOv3 ViT-S/16 encoder weights under the [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md). The STAC item declares `other` with links to both licenses, and local models fine-tuned from it inherit both links.
