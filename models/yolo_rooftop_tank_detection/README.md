# YOLO Rooftop Tank Detection

## Overview

This model detects rooftop water tanks in georeferenced, very-high-resolution RGB aerial imagery and returns one box polygon per tank as GeoJSON. Rooftop tanks are a proxy for household water storage and for informal water supply in dense cities, which makes them useful for water, sanitation and hygiene (WASH) planning, and their positions help to confirm building footprints. The pretrained weights were trained on OpenAerialMap imagery of two cities: Kathmandu, Nepal (zoom 21) and Dhaka, Bangladesh (zoom 22). Kathmandu makes up most of the training data. Fine-tune the model before using it in other cities or on other imagery.

## Published weights

| File | Use |
| ---- | --- |
| `yolo26s_512_final_best.pt` | Ultralytics checkpoint, for fine-tuning or for inference with PyTorch. |
| `yolo26s_512_final_best.onnx` | ONNX export of the same checkpoint, for serving with ONNX Runtime. |

Both files are the best-epoch checkpoint of one training run, hosted at [ranjan-stha/yolo_rooftop_tank_detection](https://huggingface.co/ranjan-stha/yolo_rooftop_tank_detection). The ONNX model has a fixed input of `1 × 3 × 512 × 512` (batch 1, no dynamic axes). fAIr chips are 256 × 256, and the pipeline upscales each chip 2× before inference, as was done in training; boxes are scaled back to chip pixels. It has one class, `0: rooftop_tank`, and outputs raw predictions without non-maximum suppression (see [Architecture](#architecture)).

## Pretrained source

The base is the COCO-pretrained [YOLO26s](https://github.com/ultralytics/ultralytics) detector (9.5 M parameters) from Ultralytics. It was fine-tuned on 1,133 tiles (256 px, upscaled to 512 px) of OpenAerialMap imagery served through the HOT imagery tile server, with 1,884 labelled rooftop tanks:

| Source | Zoom | Train images / tanks / negatives | Val images / tanks / negatives | Test images / tanks / negatives |
| ------ | ---: | -------------------------------: | -----------------------------: | ------------------------------: |
| Kathmandu, Nepal | 21 | 646 / 1,164 / 227 | 193 / 287 / 89 | 100 / 195 / 32 |
| Dhaka, Bangladesh | 22 | 134 / 161 / 22 | 30 / 41 / 4 | 30 / 36 / 4 |
| **Total** | | **780 / 1,325 / 249** | **223 / 328 / 93** | **130 / 231 / 36** |

Negatives are tiles with no tank: 378 of the tiles (33 %) are kept as negative examples; the empty Kathmandu train tiles were screened by eye and only verified-empty tiles were kept. Each source keeps its own spatial train, validation and test split, so no tile appears in more than one split. Kathmandu labels were produced with EdgeTAM-assisted annotation as rotated boxes. Each label is clipped to its tile and converted to an axis-aligned box; boxes with less than 30 % of their area on a tile are dropped.

## Architecture

YOLO26s is a single-stage, anchor-free detector with one class, `rooftop_tank`. The published ONNX model accepts one RGB chip, upscaled to 512 px, as a `1 × 3 × 512 × 512` `float32` tensor scaled to [0, 1] and returns a `1 × 5 × N` tensor: for each of the N candidate positions, a box centre, width and height in model-input pixels followed by the tank score. Confidence filtering, non-maximum suppression and georeferencing run in the pipeline, so the serving image needs only ONNX Runtime and no deep-learning framework.

Fine-tuning reads a mosaic of OAM chips named `OAM-<x>-<y>-<z>.tif` and a GeoJSON or GeoPackage label file with polygon features. Chips are grouped into spatial blocks of 8 × 8 tiles, and whole blocks go to the train, validation or test split, so neighbouring tiles and tanks cut at a tile border never straddle two splits. A dataset too small to fill every split at that block size is split with smaller blocks. Train chips without any label are set aside, because in the original data they were more often missed labels than true empty roofs; validation and test keep them. The validation split drives early stopping and the choice of the best epoch, and the reported metrics come from the held-out test split.

Training runs at image size 512, so each 256 px chip is upscaled 2×: most Kathmandu tanks are only about 20 px wide on a zoom-21 chip, and the larger input gives the detector a finer feature grid. Training uses horizontal and vertical flips and mosaic augmentation, no rotation, because rotating an axis-aligned box inflates it, and a scale augmentation of ±20 % instead of the Ultralytics default ±50 %, which would shrink small tanks to about 10 px.

### Labeling guidance

- Draw a tight rotated box or polygon around each visible tank; the pipeline converts it to an axis-aligned box.
- Label every tank on every tile you include. Unlabelled tanks in validation and test count as false positives and lower the reported precision.
- Prefer many small, spread-out areas over one large area, so the spatial split can fill all three splits.

## Performance

The pretrained weights come from epoch 70 of a 100-epoch run (patience 30). Training used image size 512, batch size 16, scale augmentation 0.2 and a cosine learning-rate schedule. On the validation split, the best epoch reached precision 0.896, recall 0.868, mAP50 0.885 and mAP50-95 0.561.

Results on the held-out test split, overall and by source:

| Test subset | Images | Tanks | Precision | Recall | F1 | mAP50 | mAP50-95 |
| ----------- | -----: | ----: | --------: | -----: | -: | ----: | -------: |
| **All** | 130 | 231 | 0.912 | 0.899 | 0.905 | 0.934 | 0.575 |
| Kathmandu | 100 | 195 | 0.900 | 0.878 | 0.889 | 0.929 | 0.578 |
| Dhaka | 30 | 36 | 0.955 | 0.944 | 0.950 | 0.976 | 0.587 |

The test split was never used to select a checkpoint, and the test scores are at or above validation, so there is no sign of overfitting to validation. Compared with the same model trained at image size 256 on this dataset, the 512 run raises test mAP50 from 0.927 to 0.934 and mAP50-95 from 0.519 to 0.575. mAP50-95 stays well below mAP50 because most tanks are about 20 px wide, so being off by one or two pixels already fails the stricter IoU thresholds. The Dhaka test subset has only 36 tanks, so its scores carry wide uncertainty.

### Fine-tuning on a new area

Fine-tuned with the default training parameters on 81 labelled zoom-21 tiles of Meru, Kenya, an area the base model never saw, with 36 validation tiles, the model beats the base model on 34 test tiles (53 tanks):

| Model | Precision | Recall | mAP50 | mAP50-95 |
| ----- | --------: | -----: | ----: | -------: |
| Base | 0.684 | 0.604 | 0.592 | 0.385 |
| Fine-tuned | 0.697 | 0.774 | 0.801 | 0.460 |

Only 17 of the test tiles contain tanks, so the scores carry wide uncertainty. At the default confidence of 0.25, the fine-tuned model finds more tanks (43 against 36) but also marks more cars and dark roofs as tanks: 53 boxes against 17 on 315 other tiles without labels.

[`finetune-example.json`](finetune-example.json), which `just try` fine-tunes on, covers a smaller part of this area, and its results are mixed: mAP50 went from 0.919 to 0.938 on one split and from 0.642 to 0.601 on another. The likely reason is the limited dataset size: these splits leave only 28 to 45 labelled training tiles, against 81 above. More labeling shall be required for a reliable gain.

### Model size

- **Parameters:** 9.5 M (fused); about 13.3 GFLOPs per 512 × 512 input
- **Inference input:** fixed batch-1 `float32` tensor of `1 × 3 × 512 × 512`
- **Output:** `1 × 5 × 5376`
- **File size:** 19 MB (`.pt`), 36 MB (`.onnx`)
- **CPU inference:** about 26 ms per chip with ONNX Runtime, 54 ms with PyTorch (Intel Core i7-11800H)

## Intended use

**Target:** water storage tanks on building roofs in georeferenced, very-high-resolution RGB aerial or UAV imagery, at zoom 21–22 (about 7 cm and 3 cm per pixel at Kathmandu's latitude). The model is intended to map tanks across a neighbourhood for review, not to make decisions about individual households without that review.

Each output feature is one detected tank:

| Output part  | Meaning                                                                    |
| ------------ | -------------------------------------------------------------------------- |
| Geometry     | The axis-aligned bounding box of the tank in WGS84, not its exact outline. |
| `confidence` | The detection score, from 0 to 1.                                          |

The model does not identify tank material, volume or whether a tank holds water.

## Limitations

- **Few areas, mostly one city.** The training imagery covers two cities, and Kathmandu, from a single OpenAerialMap scene, supplies about 83 % of the training images. Performance on other cities, roof types, sensors or lighting is unknown; fine-tune with local labels first.
- **Label quality.** Most Kathmandu labels were generated with EdgeTAM assistance. A spot check found tiles with visible but unlabelled tanks, so some reported false positives are probably real tanks, and precision and mAP are likely underestimated.
- **Axis-aligned boxes.** Most source labels are rotated boxes, but the model predicts axis-aligned boxes, which are larger than the tank for rotated tanks. A rotated-box (OBB) variant scored higher in an early test and is a candidate for a later version.
- **Tile borders.** Each chip is predicted on its own, so a tank cut by a chip border can appear as two partial boxes.
- **Resolution.** The model was trained on zoom-21 Kathmandu and zoom-22 Dhaka imagery. Coarser imagery makes tanks a few pixels wide, and they are then missed.
- **Slower than a 256 px model.** Upscaling to 512 costs about four times the compute per chip.

## Usage

### Zoom level

Use zoom 21 or 22. Most of the training data is zoom 21 (Kathmandu); the zoom-22 Dhaka test tiles scored highest. Coarser zoom levels are not recommended.

### Training parameters

| Parameter                | Default  | Use                                                                                                  |
| ------------------------ | -------: | ---------------------------------------------------------------------------------------------------- |
| `epochs`                 |     `50` | Maximum fine-tuning epochs; training stops earlier when validation mAP stops improving (30 epochs). |
| `batch_size`             |     `16` | Chips per training batch; lower it if GPU memory runs out.                                           |
| `learning_rate`          |   `0.01` | Initial learning rate; it only applies when `optimizer` is not `auto`.                               |
| `optimizer`              |   `auto` | Ultralytics chooses the optimizer and learning rate from the dataset size.                           |
| `freeze_layers`          |      `0` | Number of first layers to freeze; `10` freezes the backbone, which helps with very small datasets.   |
| `val_ratio`              |    `0.2` | Target share of chips, in whole spatial blocks, used for validation and early stopping.              |
| `test_ratio`             |    `0.1` | Target share of chips held out for the final metrics; `0` reports metrics on validation.             |

`split_seed` (`42`) is also configurable. Weight decay (`0.0005`), the cosine learning-rate schedule and the early-stopping patience (30 epochs) are fixed, and at most 300 boxes are kept per chip.

### Inference parameters

| Parameter              | Default | Use                                                                          |
| ---------------------- | ------: | ---------------------------------------------------------------------------- |
| `confidence_threshold` |  `0.25` | Minimum detection score; raise it to cut false positives.                    |
| `iou_threshold`        |   `0.5` | Overlap above which boxes in one chip are merged by non-maximum suppression. |

## Citation

If you use this model, cite [Ultralytics YOLO26](https://github.com/ultralytics/ultralytics) and credit the OpenAerialMap imagery contributors.

## License

The model is released under the [GNU Affero General Public License v3.0](https://spdx.org/licenses/AGPL-3.0-only.html), the license of the Ultralytics YOLO26 code and weights it is derived from. The imagery is from OpenAerialMap; review the licence of the source scene before reusing it.
