# rfdetr-n-solar-panels

## Overview

Detects rooftop solar panels in very high resolution RGB aerial imagery and returns one box polygon per panel or panel array. The
base weights are an RF-DETR Nano (384 px) fine-tuned on the Freetown (Sierra Leone) split of the HOT
[`fAIr-guru-td-solar`](https://huggingface.co/datasets/hotosm/fAIr-guru-td-solar) dataset: OpenAerialMap zoom-21 chips (about 7 cm per
pixel) with OSM solar generator ways turned into boxes. The model predicts axis-aligned boxes, which fAIr exports as rectangular polygons.
The model, the comparison with other detectors and the evaluation reports come from the Omdena x HOT solar panel challenge
([OmdenaAI/HOTOSM-fAIr-Solar-Panels](https://github.com/OmdenaAI/HOTOSM-fAIr-Solar-Panels)).

## Architecture

- [RF-DETR](https://github.com/roboflow/rf-detr) Nano: a DINOv2-small windowed backbone, a lightweight deformable-attention transformer
  decoder with 300 object queries, one class (`solar_panel`). The torch checkpoint holds 30.1 million parameters, including the
  encoder proposal heads that only the training losses use; the ONNX graph that serves predictions counts 26.8 million
  (`mlm:total_parameters`, as CI measures it on the exported graph).
- The ONNX graph (`rfdetr` exporter, opset 17, static batch 1) takes `input`, a float32 `1 x 3 x 384 x 384` ImageNet-normalised RGB chip,
  and returns `dets` (`1 x 300 x 4`, normalised `cx, cy, w, h`) and `labels` (`1 x 300 x 2`, raw logits; column 0 is the solar-panel
  class, column 1 RF-DETR's unused no-object slot).
- Pre- and post-processing live in `inference.py` and need numpy and rasterio only, so the inference image carries no torch: bilinear
  resize of the chip to 384 px (half-pixel centres, no antialiasing, as torchvision does), `/255`, ImageNet normalisation; then per-query
  sigmoid, the `max_detections` best query/class pairs, the solar-panel class above `confidence_threshold` (strictly greater), boxes clipped
  to the chip and georeferenced through the chip's affine transform to EPSG:4326. The step tests check both halves against `rfdetr`'s own
  exported-runtime helpers on random inputs, so the serving path cannot drift from the training stack.
- DETR queries do not produce duplicate boxes, so there is no non-maximum suppression: the confidence threshold is the one knob against
  false positives.
- Chips are read with rasterio; a chip without a CRS falls back to the Web Mercator tile frame of its `OAM-<x>-<y>-<z>` name. Any chip size
  is accepted and resized to 384 px.
- Features carry `class` (always 1) and `confidence`.

## Pretrained source

The base checkpoint and its ONNX export are hosted at
[`HeidiAhmed/rfdetr-n-solar-panels`](https://huggingface.co/HeidiAhmed/rfdetr-n-solar-panels) (the STAC item pins the commit and the
SHA-256 of both files). It starts from Roboflow's COCO-pretrained RF-DETR Nano weights (Apache-2.0) and was trained on the Freetown train
split only; the validation split made every choice (epoch, confidence threshold) and the test split was read once.

Recipe of the published weights: 40-epoch cosine schedule with EMA and early stopping on the EMA validation mAP (patience 10, stopped after
12 epochs), batch 4 with 4 accumulation steps, AdamW, seed 0, multi-scale training, horizontal and vertical flips, and an online zoom
degradation (each epoch every tile is downsampled by 2, 4 or 8 and resized back, so the model also learned what zoom 20, 19 and 18
imagery looks like).

Freetown test split (960 tiles, 383 with panels, 657 boxes), confidence 0.5 chosen on the validation split, IoU 0.5. Zoom 20 to 18 are the
same tiles degraded by 2, 4 and 8:

| Zoom        | AP50  | F1    | Precision | Recall |
| ----------- | ----- | ----- | --------- | ------ |
| 21 (native) | 0.894 | 0.802 | 0.80      | 0.80   |
| 20          | 0.897 | 0.801 | 0.80      | 0.80   |
| 19          | 0.864 | 0.772 | 0.82      | 0.73   |
| 18          | 0.714 | 0.603 | 0.81      | 0.48   |

False positives on the 577 empty test tiles at zoom 21: 14.6 per km². Recall on panels under 16 px is 0.31; almost all of those are panels
cut by the tile edge. On an area never seen in training (Kakuma, Kenya, 5 cm per pixel, mean of three splits) the zero-shot AP50 is 0.753
and F1 0.705; after fine-tuning 10 epochs at learning rate 2e-5 on 150 to 170 labelled tiles, AP50 0.947 and F1 0.925. Those two numbers
are the reason for the fine-tuning defaults below.

## Training

Finetuning continues from the base weights through `rfdetr`'s own trainer (AdamW, step schedule, EMA, Hungarian matching losses), so a
fAIr fine-tune is the same recipe that produced the base weights, minus the zoom degradation and the vertical flips. The pipeline converts the fAIr dataset to the
Roboflow COCO layout `rfdetr` expects in a temporary directory: label polygons are projected into each chip, cut to the chip and boxed; a box
is kept when both sides are at least 3 px (the Freetown conversion rule). Unlabelled chips stay in both splits, where they count against
precision. The best checkpoint by validation mAP (EMA or regular weights) is returned, with run-specific paths removed from its `args`, and
can be loaded with `torch.load(..., weights_only=True)` or passed back as `base_model_weights`.

Defaults: 10 epochs, batch 4 with 4 accumulation steps (effective 16), learning rate 2e-5 (encoder 1.5x), weight decay 1e-4, EMA on,
multi-scale on, horizontal flips on, no early stopping. `samples_per_epoch` caps the train chips written to the COCO set (labelled chips first) for
smoke runs. Every hyperparameter, its range and meaning is declared in the STAC item.

The train and validation chips are split in spatial blocks of 4 x 4 OAM tiles, because neighbouring chips share rooftops and panels cut at
chip borders. A chip whose name is not `OAM-<x>-<y>-<z>` is rejected. Reported metrics are box precision, recall and F1 at IoU 0.5 with
the inference confidence threshold, plus AP50, on the validation split, measured through the exported ONNX and the same decoding that
serves predictions. The base checkpoint is scored the same way on the same chips and recorded as the baseline, so a fine-tuned model
shows how much each metric moved.

## Resources

The serving target is 2 vCPU and 4 GiB (`fair:cpu_limit`, `fair:memory_limit`; 1 GiB requested). One ONNX pass of the base model is
32 GFLOPs (`fair:flops`). Measured with ONNX Runtime 1.28 on an Intel Core i5-12450H laptop CPU, idle, through this package's `predict`
(read, resize, run, decode, georeference), 64 sample chips of 256 px, three passes:

| ONNX threads | Median per chip | p90    | Range          | 64 chips |
| ------------ | --------------- | ------ | -------------- | -------- |
| 2 (target)   | 297 ms          | 332 ms | 263 to 473 ms  | 19.1 s   |
| 1            | 597 ms          | 674 ms | 496 to 947 ms  | 38.6 s   |

The CI benchmark (`scripts/benchmark_inference.py`, 25 central sample chips, median of 3) takes 7.2 s on the same machine at 2 threads,
against a budget of 120 s. Peak resident memory of the process was 348 MB with the 114 MB graph loaded, so the pod fits its request
with room. A real 2-vCPU pod
on shared cloud cores will run slower than an idle laptop core; expect a few hundred milliseconds per chip and under a minute for a
100-chip request. Training wants a GPU (the STAC item requests one; a fine-tune of a few hundred chips takes minutes on a Tesla T4).
CI sets `FAIR_FORCE_CPU=1`, which also disables rfdetr's CUDA-only fused optimizer.

## Limitations

- Trained on one city at one ground resolution. Zero-shot accuracy elsewhere is lower (Kakuma: F1 0.705 against 0.802 at home) and a few
  dozen labelled tiles of the new area recover most of it.
- Zoom 21 and 20 give full accuracy, zoom 19 a small loss; at zoom 18 recall halves and only large arrays are found. The degradation used in
  training and evaluation is synthetic (downsampling of zoom 21 tiles), not real coarse imagery.
- Panels cut by the tile edge (under about 16 px) are mostly missed.
- Boxes, not outlines: the output is an axis-aligned box per panel array.
- One training seed; the seed noise of this model family is about 0.01 AP50 and 0.05 F1 at native zoom.
- The fAIr fine-tune does not apply the zoom degradation of the base run (fine-tuned weights are tuned to the zoom of the training
  chips) nor its vertical flips.

## Usage

The model follows the standard fAIr flow described in the contributing guide: register the base model, register a dataset with solar-panel
polygon labels (OSM `generator:source=solar`), finetune, promote and predict. The STAC item declares every training and inference
hyperparameter with its default and range. `sample/` holds a 64-chip Freetown test-split window built with `fair dataset build --from-preview`
for CI and for a first fine-tune; the model never trained on these tiles, and the base weights score precision 0.93, recall 0.93, F1 0.93
and AP50 0.95 against the window's 27 OSM boxes at the default threshold.

## Citation

Robinson, I. et al. (2025). RF-DETR: Neural Architecture Search for Real-Time Detection Transformers. https://arxiv.org/abs/2511.09554

## License

Apache-2.0 (weights, provisional pending confirmation by HOT; RF-DETR code and COCO base weights are Apache-2.0). Training imagery:
OpenAerialMap, CC-BY-4.0. Training labels: OpenStreetMap, ODbL-1.0.
