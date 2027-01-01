# Hurricane Melissa local fine-tuning experiment

Fine-tuning raised validation water IoU by about 0.33 percentage points. All three checkpoints made identical decisions on the annotated test pixels. This run provides no evidence of improved held-out performance.

## Results

| Model | Selected epoch | Validation water IoU | Change in percentage points | Local test water IoU | Local test water F1 |
|---|---:|---:|---:|---:|---:|
| M1_S2 baseline | 0 | 94.8644% | 0 | 99.9994% | 99.9997% |
| Frozen encoder | 10 | 95.1999% | +0.3356 | 99.9994% | 99.9997% |
| Full network | 1 | 95.1891% | +0.3247 | 99.9994% | 99.9997% |

The frozen encoder run had the highest validation water IoU. Its decoder and segmentation head were trainable. Its validation advantage over full fine-tuning was just 0.0109 percentage points. The original M1_S2 checkpoint remains the release model.

## What the scores cover

All scores pool annotated pixels within each subset. Water is 1, non-water is 0 and ignored pixels are 255. Unannotated pixels contribute neither loss nor metrics.

| Subset | Retained tiles | Tiles with both labels | Water pixels | Non-water pixels |
|---|---:|---:|---:|---:|
| Training | 37 | 5 | 70,851 | 1,657,432 |
| Validation | 5 | 0 | 40,034 | 21,398 |
| Local test | 10 | 1 | 357,108 | 42,150 |

Each model correctly classified 357,106 water pixels and 42,150 non-water pixels. There were two false negatives and zero false positives. Nine test tiles had only water annotations. Tile image-148801-235342-19.tif contained all reference non-water pixels and only two reference water pixels. Every model missed both, giving 0% water IoU on that tile. Neither this two-pixel result nor the pooled score establishes shoreline accuracy. Predictions outside annotated regions may differ.

Melissa contributed to base checkpoint selection. The CSV value independent_test means held out from this local adaptation experiment only. The adjacent blocks have no separation buffer. Spain and Cyclone Emnati remain the separate cross-event evaluation. The earlier Melissa experiment with 100 training, 64 validation and 200 evaluation chips used another sampling design.

## How the strict split was built

The local Step 14 wrapper read 64 RGB PNG tiles from the zoom-19 XYZ grid and wrote 256 × 256 GeoTIFFs with EPSG:3857 bounds derived from XYZ coordinates. It preserved the RGB grid. It projected the original 31 GeoJSON polygons to the same CRS and counted rasterized coverage.

For each tile the block key is (floor(x / 4), floor(y / 4)). Blocks (37198, 58835) and (37198, 58836) were allocated to validation, and (37199, 58835) and (37200, 58835) to local testing. Remaining blocks were allocated to training. These allocations used label coverage before training. The wrapper discarded entire features with rasterized pixels in multiple subsets. The zero-based indices 3, 11, 17 and 29 refer to the original feature order in melissa-labels.geojson (SHA-256 c9789b78e07e70f92f2315bdb2ed9053ffd59c9d104035b3e0b48c0ba6b7a7f2). The filtered input had 27 polygons. Twelve tiles lacked retained labels and were excluded. Preserve the original example labels.

The wrapper used the training and evaluation functions in pipeline.py with local substitutes for orchestration and logging. The default pipeline split assigns 50 training and 14 validation tiles before filtering. It does not recreate this strict experiment. The recorded val_ratio of 0.2 did not control strict assignments. This run did not test deployed fAIr orchestration.

Both runs started from M1_S2 and used AdamW for 10 epochs with batch size 8 and seed 42. The decoder learning rate was 0.0001. The trainable encoder rate was 0.00001 in the full run. Batch normalization running statistics stayed fixed. Checkpoint selection maximized validation water IoU including epoch zero. The experiment reported 100% PyTorch and ONNX class agreement on the ten test tiles for each selected adapted model.

## Visual comparisons

Each figure shows the RGB image, manual annotations and predictions from the base model, frozen encoder and full network. Blue marks predicted water. Orange marks false positives and magenta marks false negatives within labelled areas. Grey in the reference panel marks pixels excluded from scoring.

**Figure 1.** This tile contains all 42,150 labelled non-water pixels in the local test and only two labelled water pixels. All three models missed those two pixels. The tiny error region can be difficult to see at this scale.

![Mixed tile with two labelled water pixels](finetune_visual_01.png)

**Figure 9.** The shoreline is visible in the image, but only water was labelled. The score cannot tell us whether the models classified the adjacent land correctly.

![Shoreline with water-only reference coverage](finetune_visual_09.png)

### All ten held-out tiles

The [figure index](finetune_visual_index.csv) records the source tile names and the reason for the display order. Select a figure to view it at full resolution.

| Figure | XYZ at zoom 19 (x, y) | Labelled water pixels | Labelled non-water pixels |
|---|---|---:|---:|
| [01](finetune_visual_01.png) | 148801, 235342 | 2 | 42,150 |
| [02](finetune_visual_02.png) | 148796, 235342 | 12,831 | 0 |
| [03](finetune_visual_03.png) | 148797, 235342 | 46,973 | 0 |
| [04](finetune_visual_04.png) | 148797, 235343 | 1,262 | 0 |
| [05](finetune_visual_05.png) | 148798, 235342 | 57,678 | 0 |
| [06](finetune_visual_06.png) | 148798, 235343 | 54,863 | 0 |
| [07](finetune_visual_07.png) | 148799, 235342 | 63,015 | 0 |
| [08](finetune_visual_08.png) | 148799, 235343 | 52,471 | 0 |
| [09](finetune_visual_09.png) | 148800, 235342 | 41,393 | 0 |
| [10](finetune_visual_10.png) | 148800, 235343 | 26,620 | 0 |

Imagery © Maxar Technologies, Maxar Open Data Program, Hurricane Melissa, Jamaica, 2 November 2025. [Source tile 10400100AF9F8800](https://maxar-opendata.s3.amazonaws.com/events/Hurricane-Melissa-Oct-2025/ard/18/033113202322/2025-11-02/10400100AF9F8800-visual.tif) · [Collection licence, CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). C-Earth Intelligence cropped and reprojected the imagery into tiles and added manual annotations and model prediction overlays.

## Evidence

- [Model comparison](finetune_comparison.csv) includes validation and local test results. Metrics are fractions, deltas are percentage points and blank cells indicate unavailable values.
- [Tile assignments](finetune_split.csv) includes excluded tiles.
- [Test counts by tile](finetune_per_tile_metrics.csv) covers all three checkpoints.
- [Epoch history](finetune_history.csv) records the validation scores used for selection.
- [Configuration](finetune_config.json) records hyperparameters, split details and hashes.
