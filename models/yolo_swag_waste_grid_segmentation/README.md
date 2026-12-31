# YOLO Solid Waste Grid Segmentation (SWAG)

## Overview

SWAG screens georeferenced, very-high-resolution RGB aerial or UAV imagery for visible, openly dumped solid waste. It classifies square grid cells as `waste` or `background` and returns the cells as GeoJSON for review. The pretrained model covers urban and peri-urban settings from 60 globally distributed OpenAerialMap scenes; fine-tune it before use in a geography or imagery setting that is not well represented by that data.

## Pretrained source

The pretrained weights, labels, and preparation utilities come from the [YOLO Solid Waste Assessment on Grids source repository](https://github.com/GIScience/solid-waste-detection-for-fAIr). Its training data comprises 60 OpenAerialMap scenes; the source repository is released under the MIT License. The model is based on the accompanying [SWAG preprint](https://doi.org/10.48550/arXiv.2605.02316). Review the licence of each source image before reusing training imagery.

The source repository reports a top-1 test accuracy of 91.32% ± 3.16%. This is the mean ± standard deviation over 10 scene-held-out cross-validation folds, each keeping all tiles of a scene in one split. Fine-tuning reports test-split accuracy and waste precision, recall and F1 for the fine-tuned and base models.

## Training coverage and examples

The pretrained SWAG dataset covers geographically diverse OpenAerialMap scenes. The map below shows the source training-scene distribution.

[![World map of SWAG training-scene locations](https://raw.githubusercontent.com/GIScience/solid-waste-detection-for-fAIr/3ce37841325d3c118268342970ac005431540f9a/data/images/Overview.png)](https://github.com/GIScience/solid-waste-detection-for-fAIr/blob/dc826f335b5403ed8161f0b6f5656e89aae9b2b8/data/images/Overview.png)

The following examples show 5 m grid-cell waste overlays in different settings. Select an image to view it at full size.

| Riverbank setting                                                                                                                                                                                                                                                                                                                       | Open-site setting                                                                                                                                                                                                                                                                                                     | Built-up setting                                                                                                                                                                                                                                                                                                                             |
| --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [![Waste grid cells along a riverbank](https://raw.githubusercontent.com/GIScience/solid-waste-detection-for-fAIr/dc826f335b5403ed8161f0b6f5656e89aae9b2b8/data/images/example_senegal.png)](https://github.com/GIScience/solid-waste-detection-for-fAIr/blob/dc826f335b5403ed8161f0b6f5656e89aae9b2b8/data/images/example_senegal.png) | [![Waste grid cells at an open site](https://raw.githubusercontent.com/GIScience/solid-waste-detection-for-fAIr/dc826f335b5403ed8161f0b6f5656e89aae9b2b8/data/images/example.png)](https://github.com/GIScience/solid-waste-detection-for-fAIr/blob/dc826f335b5403ed8161f0b6f5656e89aae9b2b8/data/images/example.png) | [![Waste grid cells in a built-up area](https://raw.githubusercontent.com/GIScience/solid-waste-detection-for-fAIr/dc826f335b5403ed8161f0b6f5656e89aae9b2b8/data/images/example_buildings.png)](https://github.com/GIScience/solid-waste-detection-for-fAIr/blob/dc826f335b5403ed8161f0b6f5656e89aae9b2b8/data/images/example_buildings.png) |

Images are from the [SWAG source repository](https://github.com/GIScience/solid-waste-detection-for-fAIr) and are pinned to its source commit for reproducibility.

## Architecture

SWAG is a two-class YOLO26x classifier. The published ONNX model accepts one RGB grid cell as a `1 × 3 × 128 × 128` `float32` tensor and returns `1 × 2` class scores for `background` and `waste`. The pipeline creates the spatial grid before classification and restores the grid-cell geometry in the GeoJSON output.

Fine-tuning starts with a mosaic of the supplied imagery and a GeoJSON or GeoPackage label file. Features with `label = 1` mark waste and are required. Features with `label = 0` mark reviewed background and are optional. A cell is labelled `waste` when at least 80% of its area is covered by a waste label, and `background` when a background label covers the same share (`waste_overlap_threshold`, default 0.8). When the background labels don't fill any cell to that share, the pipeline samples up to one background cell per waste cell at random from cells below the waste threshold with at most 20% nodata. Chips outside test that touch a polygon reaching into test are left out; train and validation can share a polygon.

### Labeling guidance

- **Define the positive class consistently.** Label only exposed, openly dumped waste that forms a clearly defined, densely covered area: visible waste should cover about 80% or more of the area being labelled. Do not label sparse, ambiguous, or mostly occluded material as a waste pile.
- **Prioritise variety and spatial coverage.** Select waste piles with varied appearance, material, size, and setting, and distribute them as evenly as practical across the training area. Train, validation, and test are whole blocks of chips, and each cell takes the split of the chip holding its centre, so spread waste across the area: a block without waste adds none to its split. Chips outside test that touch a polygon reaching into test are left out, so label large piles in parts.
- **Handle very large piles selectively.** You may label smaller, representative parts of a very large pile. The pipeline converts the selected geometry into 5 m × 5 m training cells.
- **Adapt the overlap threshold for very small piles.** The default `waste_overlap_threshold` is `0.8`, so a waste polygon must cover at least 80% of a 5 m grid cell for that cell to become a positive training example. If the imagery contains many genuine but very small piles, lowering this hyperparameter can retain more useful positive cells. Treat lowering the threshold as a deliberate local-data choice: a lower threshold also makes each positive cell less visually pure.
- **Add reviewed background polygons.** `label = 0` background polygons take part in the split like waste: keep them small, as chips touching one that reaches into test are left out. Without them, the pipeline samples background cells at random, which can include unlabelled waste. Include representative hard negatives (visually noisy vegetation, rubble, beaches, mosaic or patterned ground surfaces, bright water-reflection artefacts, building materials, and clothes laid out to dry) along with ordinary clean background. Do not mass-label unreviewed cells.

The [extra-large checkpoint](https://raw.githubusercontent.com/GIScience/solid-waste-detection-for-fAIr/9f62fd1e4de6905a38620c195a6e62bcef280956/data/checkpoint/checkpoint_v1_extra_large.pt) is the pinned base model used by this pipeline.

### Model size

| Measure                   | Value                                                                                                       |
| ------------------------- | ----------------------------------------------------------------------------------------------------------- |
| Parameters                | 28.33 M                                                                                                     |
| Compute                   | 2.21 GMACs (about 4.41 GFLOPs, counting one multiply-add as two FLOPs) per cell                             |
| Inference input           | fixed batch-1 `float32` tensor of `1 × 3 × 128 × 128`; inference runs one cell at a time                    |
| CPU inference             | about 11.7 ms per cell                                                                                      |
| Memory and benchmark host | about 381 MiB memory usage after model warm-up; Intel Core Ultra 7 255H (16 logical CPUs), CPU ONNX Runtime |

## Intended use

SWAG screens urban and peri-urban areas of georeferenced, very-high-resolution RGB aerial or UAV imagery for visible, openly dumped solid waste, and shows where a reviewer should look more closely. Fine-tune it with local labels when the imagery or the appearance of waste differs from the training data.

Each output feature is one 5 m × 5 m grid cell by default (`cell_size_m` can change this size):

| Output part  | Meaning                                                                                        |
| ------------ | ---------------------------------------------------------------------------------------------- |
| Geometry     | The geographic extent of the grid cell in WGS84, not the boundary of a waste pile.             |
| `confidence` | The model's estimated probability, from 0 to 1, that the cell contains the target waste class. |

SWAG does not identify waste material types, trace exact pile boundaries, or estimate waste mass or volume.

## Limitations

- Results depend on image quality, ground sampling distance, illumination, occlusion, and whether local waste appearance resembles the OAM training scenes. Local fine-tuning is recommended before operational use in a new geography or sensor setting.
- The fixed grid trades boundary detail for consistent area coverage. A positive cell can include both waste and non-waste land, and small piles can be missed when they do not cover the configured threshold of a cell.
- Tile zoom is not a fixed ground resolution: metres per pixel vary with latitude, and an OAM service can resample imagery beyond its native resolution. The serving runtime accepts zoom 14 to 24. Check the source imagery's native ground sampling distance and the number of native pixels per cell before relying on a prediction.
- A fine-tune's test blocks come from the same imagery as its training blocks, separated by a gap, so its test accuracy says less about another scene.
- Predictions should be reviewed by a domain expert before publication, enforcement, or resource-allocation decisions.

## Usage

### Zoom level

The model was trained on imagery of about 0.04 m per pixel (`gsd` 0.037), which is zoom 22 near the equator. At coarser zooms it flags rooftops and streets as waste: at the Old Fadama preview, the base model marks about 44% of cells as waste at zoom 19 and mostly the scrap yard at zoom 22. Use the finest zoom the imagery supports. The try-now preview opens at zoom 22 and allows zoom 21 to 22. Each zoom level down covers four times the ground per request, and so four times the cells. On 2 CPUs at the default 5 m cell size, the model takes about 6 s on a try-now request at zoom 22 and 15 to 30 s at zoom 21. Zoom 20 takes 52 to 91 s, so the preview leaves it out.

### Training parameters

| Parameter                 | Default | Use                                                                                                                                            |
| ------------------------- | ------: | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| `epochs`                  |    `20` | Number of fine-tuning passes through the training data.                                                                                        |
| `batch_size`              |     `4` | Number of cells per training update; increase it only when GPU memory permits. It does not affect inference.                                   |
| `learning_rate`           | `0.001` | Optimizer step size; reduce it when fine-tuning becomes unstable.                                                                              |
| `val_ratio`               |   `0.1` | Target fraction of chips reserved for validation, in whole blocks.                                                                             |
| `test_ratio`              |   `0.1` | Target fraction of chips reserved for final evaluation, in whole blocks.                                                                       |
| `waste_overlap_threshold` |   `0.8` | Minimum waste-label coverage required for a 5 m cell to become a positive training example. Lower it when many small waste piles are labelled. |

`optimizer` (`AdamW`), `scheduler` (`cosine`), `weight_decay` (`0.0001`), and `freeze_layers` (`10`) are fixed defaults in `pipeline.py`. Training cells default to 5 m; the fine-tune form doesn't show the cell size.

### Inference parameters

| Parameter              | Default | Use                                                                                                                     |
| ---------------------- | ------: | ----------------------------------------------------------------------------------------------------------------------- |
| `confidence_threshold` |   `0.7` | Required threshold for assigning `waste`: raise it to reduce false positives, or lower it to find more candidate cells. |
| `cell_size_m`          |   `5.0` | Edge length of an inference grid cell in metres, from 5 to 10. Larger cells need fewer model calls.                     |

## Citation

If you use this model or its pretrained weights, cite [_Open-access model for detecting openly dumped dispersed municipal solid waste from crowdsourced UAV imagery in Sub-Saharan Africa_](https://doi.org/10.1016/j.compenvurbsys.2026.102517).

A citation of the source repository release, [_Global YOLO SWAG_](https://zenodo.org/records/21874456), is welcome.

## License

The weights are a fine-tune of an Ultralytics YOLO26x model. Ultralytics states that "All Ultralytics YOLO trained models fall under the AGPL-3.0 License by default" ([Ultralytics licensing](https://www.ultralytics.com/license)), so the weights are released under [AGPL-3.0-only](https://spdx.org/licenses/AGPL-3.0-only.html). The data-preparation code, labels and scripts in the [source repository](https://github.com/GIScience/solid-waste-detection-for-fAIr) are MIT-licensed by the GIScience Research Group and HeiGIT.
