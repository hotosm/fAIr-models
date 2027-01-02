# U-Net ResNet34 Surface Water Segmentation

## Overview

This model segments surface water bodies—primarily ponds and similar standing water features—in high-resolution RGB aerial imagery from OpenAerialMap. It produces georeferenced GeoJSON water polygons with per-polygon confidence scores and pixel area counts, designed for humanitarian mapping workflows in fAIr where mappers can use the base model directly or fine-tune it on local water labels.

The base checkpoint was trained on 68 manually curated OpenAerialMap orthomosaics spanning multiple countries and coordinate reference systems. Rivers and canals are only represented where present in the training labels.

## Architecture

The model is a U-Net semantic segmentation network with a ResNet34 encoder implemented via `segmentation-models-pytorch`.

- Input: 3-band RGB imagery normalized with ImageNet channel statistics, shaped `(batch, 3, 256, 256)` (`float32`).
- Output: a single raw logit channel shaped `(batch, 1, 256, 256)` (`float32`).
- Post-processing: sliding-window inference with a stride of 128 pixels and 2D Hann-window blending across overlapping tiles, followed by sigmoid probability conversion, binary thresholding at `confidence_threshold`, connected-component filtering by `min_polygon_px`, and polygonization to EPSG:4326 GeoJSON.
- Size: 24,426,865 parameters in the exported ONNX graph (BatchNorm folded into convolutions; 24,436,369 in PyTorch) and 125.2 GFLOPs per forward pass at batch size 8 (`[8, 3, 256, 256]`).

## Pretrained source

- Encoder: ResNet34 initialized with ImageNet pretrained weights from `segmentation-models-pytorch`.
- Decoder and full model training: 68 OpenAerialMap orthomosaics paired with polygon water masks and GDAL dataset validity masks, cut into 175,175 overlapping `256 × 256` chips (stride 192, balanced with up to 1:1 negative-to-positive chips per orthomosaic). All chips from a given source orthomosaic stay in the same split to prevent chip leakage.
  - Training split: 54 orthomosaics, 150,956 chips (76,621 positive, 74,335 negative).
  - Validation split: 14 orthomosaics, 24,219 chips (12,426 positive, 11,793 negative).
  - Held-out test area: 1 unseen OpenAerialMap orthomosaic in Kusatsu, Shiga, Japan (`kusatsu20200101opendataDT68308`, CC-BY 4.0, ~74 km from the nearest training image), recorded in `splits.geojson` and used for `finetune-example.json`.
- Loss and optimization: validity-mask-aware binary cross-entropy plus soft Dice loss, excluding pixels outside each orthomosaic's valid imagery footprint. Trained with AdamW at learning rate 0.0001, batch size 8, seed 42, for 5 epochs; the best checkpoint was saved at epoch 1.
- Source imagery resolution: native ground sample distance ranges from 0.017 m to 0.225 m across the 68 orthomosaics (median 0.050 m, interquartile range 0.041–0.075 m).

## Accuracy

The published base weights (`best.pth`, epoch 1) achieved the following pixel-level scores on the 14 held-out validation orthomosaics (24,219 chips), excluding invalid nodata pixels and using a sigmoid threshold of 0.5:

| Metric | Score |
| --- | --- |
| Pixel Dice | 0.8428 |
| Pixel IoU | 0.7283 |
| Water precision | 0.8189 |
| Water recall | 0.8681 |
| Pixel accuracy | 0.8654 |
| Validation loss | 0.9806 |

These scores were computed on the validation split used for checkpoint selection rather than a separate locked test split. Later epochs showed validation overfitting (by epoch 5, validation Dice dropped to 0.7193 and validation loss rose to 1.1484). Object-level polygon metrics have not yet been published for the base checkpoint.

As a separate unseen-area check on the Kusatsu (Lake Biwa) test orthomosaic (`kusatsu20200101opendataDT68308`, 42 zoom-19 tiles, `pixel_dice` threshold 0.5), the base ONNX model achieved Pixel Dice 0.9125, Pixel IoU 0.8391, Precision 0.9666, Recall 0.8641, and Pixel Accuracy 0.9313.

Fine-tuning on the committed Kusatsu example (`finetune-example.json`, 10 epochs with default hyperparameters on Apple Silicon MPS) improved over the base checkpoint on the held-out spatial validation block:

- With default `split_seed=42, block_size=4` (`train=33, val=9`, mostly open lake water): Pixel Dice `0.9761` → `0.9997` (`+0.0236`), Pixel IoU `0.9534` → `0.9994` (`+0.0460`), Precision `1.0000` → `0.9994` (`-0.0006`), Recall `0.9534` → `1.0000` (`+0.0466`), Pixel Accuracy `0.9534` → `0.9994` (`+0.0460`).
- With `split_seed=1, block_size=4` (`train=30, val=12`, mixed shoreline block with 9% water pixels): Pixel Dice `0.6832` → `0.7559` (`+0.0728`), Pixel IoU `0.5188` → `0.6076` (`+0.0888`), Precision `0.6806` → `0.7620` (`+0.0814`), Recall `0.6857` → `0.7499` (`+0.0642`), Pixel Accuracy `0.9225` → `0.9410` (`+0.0185`).

## Limitations

- **Validation vs. test evaluation**: no separate test split was held out during initial training, so reported metrics reflect checkpoint-selection validation performance.
- **Early overfitting risk on small data**: fine-tuning uses a lower learning rate on the encoder (one tenth of the decoder rate) and keeps encoder batch-normalization layers in evaluation mode, and always keeps the base weights if no fine-tuning epoch improves validation Dice.
- **Imagery resolution**: training imagery was very high resolution (0.017–0.225 m/px, median 0.05 m/px). Performance may degrade on coarser imagery or at zoom levels far from z18.
- **Water-type coverage**: standing water bodies and ponds are the primary target. Narrow streams, rivers, flooded vegetation, algae-covered ponds, dark building shadows, and wet roads can cause missed detections or false positives.
- **Label sensitivity**: fine-tuning assumes polygon labels in a declared CRS with water mapped to the positive class and relies on accurate GeoTIFF dataset masks to exclude nodata edges.

## Usage

In fAIr, deploy the base model for live or offline inference using the default `confidence_threshold` of 0.5, or fine-tune it on project-specific OpenAerialMap chips and GeoJSON water polygons. When fine-tuning, neighboring tiles are grouped into spatial blocks (`block_size`, default 4) so validation blocks stay spatially separated from training blocks; if the initial random validation block contains no labeled water pixels, `split_dataset` swaps to a shuffled block that does so validation metrics remain meaningful.

The model's `sample/` dataset contains 36 zoom-18 RGB chips over St Petersburg with OpenStreetMap `natural=water` labels for pipeline verification only (that orthomosaic is part of the base model's training split). `finetune-example.json` and `finetune-labels.geojson` point to the unseen Kusatsu (Lake Biwa) shoreline area at zoom 19.

## Citation

If you use this model or architecture, please cite the underlying U-Net and ResNet papers:

Ronneberger, O., Fischer, P., and Brox, T. (2015). U-Net: Convolutional Networks for Biomedical Image Segmentation. arXiv:1505.04597.

He, K., Zhang, X., Ren, S., and Sun, J. (2015). Deep Residual Learning for Image Recognition. arXiv:1512.03385.

## License

Apache-2.0, matching the `license` field in `stac-item.json`. OpenAerialMap imagery and OpenStreetMap labels used in training or sample data remain subject to their respective source licenses (including ODbL-1.0 for OpenStreetMap data).
