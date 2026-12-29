# rfdetr-n-solar-panels

Detects rooftop solar panels in very high resolution RGB aerial imagery and returns one box polygon per panel or
panel array, for mappers to review and add to OpenStreetMap as `generator:source=solar`. It needs imagery of about
7 cm per pixel (zoom 21; zoom 20 gives the same accuracy, zoom 19 a small loss, zoom 18 finds only large arrays). The
base weights are trained on Freetown, Sierra Leone, only, so expect lower accuracy elsewhere until a fine-tune on a
few dozen labelled tiles of the new area (see [Accuracy](#accuracy)). The model code lives in the Apache-2.0
[`fair_solar`](https://github.com/OmdenaAI/HOTOSM-fAIr-Solar-Panels) library; this directory connects it to fAIr.

## Architecture

[RF-DETR](https://github.com/roboflow/rf-detr) Nano: a DINOv2-small windowed backbone, a lightweight
deformable-attention transformer decoder with 300 object queries and one class, `solar_panel`. The ONNX graph that
serves predictions has 26.8M parameters and needs 32 GFLOPs per 384 px chip (the torch checkpoint holds 30.1M, with
the encoder proposal heads that only the training losses use). The graph takes `input`, a float32 1 x 3 x 384 x 384
ImageNet-normalised RGB chip, and returns `dets` (1 x 300 x 4, normalised `cx, cy, w, h`) and `labels` (1 x 300 x 2
raw logits; column 0 is the solar-panel class, column 1 RF-DETR's unused no-object slot).

Pre- and post-processing need numpy and rasterio only, so the inference image carries no torch: bilinear resize of
the chip to 384 px, `/255`, ImageNet normalisation; then per-query sigmoid, the `max_detections` best queries, those
above `confidence_threshold`, boxes clipped to the chip and georeferenced through the chip's transform to EPSG:4326.
DETR queries don't produce duplicate boxes, so there is no non-maximum suppression. `predict.py` holds `predict`,
`preprocess` and `postprocess` and imports nothing from ZenML; `pipeline.py` imports them from it and adds the steps.
Both container images install `fair_solar` from GitHub at one release tag, the `FAIR_SOLAR_REF` argument of the
Dockerfile (`v0.1.1`).

## Pretrained source

The base checkpoint and its ONNX export are on
[`HeidiAhmed/rfdetr-n-solar-panels`](https://huggingface.co/HeidiAhmed/rfdetr-n-solar-panels); the STAC item pins the
commit and the SHA-256 of both files. They start from Roboflow's COCO-pretrained RF-DETR Nano weights (Apache-2.0)
and were fine-tuned on the Freetown train split of
[`hotosm/fAIr-guru-td-solar`](https://huggingface.co/datasets/hotosm/fAIr-guru-td-solar): OpenAerialMap zoom-21
chips with OSM solar generator ways turned into boxes. The validation split made every choice (epoch, confidence
threshold) and the test split was read once. The library README has the recipe.

## Training on fAIr

A dataset for this model carries `chips-image` (OAM-x-y-z chips of one zoom) and polygon labels; a label matches
the class by OpenStreetMap tag `generator:source=solar`. `split_dataset` groups chips into 4 x 4 tile blocks and
assigns whole blocks to train or validation, because neighbouring chips share rooftops and panels cut at chip
borders; a chip whose name is not `OAM-<x>-<y>-<z>` is rejected. `train_model` projects the label polygons into each
chip, boxes them (both sides at least 3 px), writes the COCO layout `rfdetr` expects and continues from the base
weights with `rfdetr`'s own trainer (AdamW, EMA, Hungarian matching losses), so a fine-tune is the recipe that
produced the base weights. Unlabelled chips stay in both splits, where they count against precision. The best epoch
by validation AP50 is returned. `evaluate_model` reports box precision, recall and F1 at IoU 0.5 with the inference
confidence threshold, counts pooled over the validation chips (micro-averaged), plus AP50 of the single class,
measured through the exported ONNX; it scores the base checkpoint the same way and logs it as the baseline.
The training step also logs per-epoch train and validation losses from RF-DETR's metrics file for the loss chart.

The item declares ten hyperparameters with defaults and ranges: epochs 10, batch size 4, learning rate 2e-5
(encoder 1.5x), validation ratio 0.2, split block 4 tiles, no early stopping, `samples_per_epoch` 0 (every train
chip; a cap keeps labelled chips first, for smoke runs), confidence threshold 0.5 and 300 detections per chip. The
library fixes the rest: 4 gradient accumulation steps (effective batch 16), weight decay 1e-4, split seed 42, EMA,
horizontal flips, multi-scale. Training wants a GPU (the item requests one; a few hundred chips take minutes on a
Tesla T4). CI sets `FAIR_FORCE_CPU=1`, which also disables rfdetr's CUDA-only fused optimizer.

## Prediction

`confidence_threshold` (default 0.5) is the one knob against false positives: lower it to 0.3 on an area the model
has not been fine-tuned on, where its confidence is lower. `max_detections` (default 300) caps the boxes per chip.
Features carry `class` (always 1) and `confidence`, the sigmoid score rounded to 4 decimals. The serving target is
2 vCPU and 4 GiB (`fair:cpu_limit`, `fair:memory_limit`). On an idle Intel Core i5-12450H laptop at 2 ONNX threads
`predict` takes 297 ms per 256 px chip (p90 332 ms), 19 s for the 64 sample chips, with 348 MB peak resident memory;
expect a few hundred milliseconds per chip on shared cloud cores.

## Accuracy

On the Freetown test split at the native zoom 21 (960 tiles, 657 boxes, confidence 0.5, IoU 0.5) the base weights
reach AP50 0.894, F1 0.802, precision 0.80 and recall 0.80; zoom 20 gives the same, zoom 19 F1 0.772 and zoom 18
F1 0.603 with half the recall. False positives on the 577 empty test tiles: 14.6 per km². Recall on panels under
16 px is 0.31; almost all of those are panels cut by the tile edge. The library README has the full table. The
STAC item carries these test scores as `fair:metrics`, the split sizes (8657 train, 935 validation and 960 test
tiles) as `fair:split`, and the tiles of each split as its `splits` asset, so fAIr shows the base scores and the
split map in the model details.

`sample/` is an 8 x 8 zoom-21 tile window of the Freetown test split, built with `fair dataset build
--from-preview` from the item's `fair:preview` (OpenAerialMap imagery of Freetown and the OSM `generator:source=solar`
polygons mapped on it): 64 chips, 27 boxes, 1.5 MB. The model never trained on these tiles. The base weights score
precision 0.926, recall 0.926, F1 0.926 and AP50 0.945 on them at the default confidence, so the preview shows what
the model does on imagery like its training data.

What a fine-tune adds on an area the model has never seen, measured on the Kakuma refugee camp, Kenya (5 cm per
pixel, project annotations, mean of three spatial splits), with the pipeline's default hyperparameters (10 epochs,
learning rate 2e-5, 150 to 170 labelled tiles):

| Kakuma, IoU 0.5        | base (zero-shot) | fine-tuned |
| ---------------------- | ---------------- | ---------- |
| AP50                   | 0.753            | 0.947      |
| F1 at confidence 0.5   | 0.705            | 0.925      |

Those two runs set the fine-tuning defaults. CI fine-tunes on the sample on CPU, which shows the steps run, not what
a fine-tune reaches.

## Limitations

Trained on one city at one ground resolution: on a new area the base model finds the large arrays and misses many
small single panels, with low confidence on the ones it finds; a few dozen labelled tiles of the area recover most of
it. Zoom 21 and 20 give full accuracy, zoom 19 a small loss, and at zoom 18 only large arrays are found; the zoom
degradation used in training and evaluation is synthetic (downsampled zoom-21 tiles), not real coarse imagery.

Boxes are axis-aligned, so a panel array set at an angle to the tile gets a box larger than itself, and two arrays
on one roof can merge into one box. Panels cut by a chip edge are the hardest case: a panel smaller than 16 px in
the chip is found less than a third of the time. Blue tarpaulins, skylights and water tanks on dark roofs are the
usual false positives.

Imagery must be georeferenced at the panel scale: OAM flights of the same place are offset from each other by one
to three metres, more than a panel, so labels drawn on one flight don't fit another. A fine-tune on labels that
don't fit the imagery trains on noise.

## Usage

`just try` runs the model in a local fAIr: it registers the base model, fine-tunes on the linked Kakuma example and
publishes the local model for try-now:

```bash
just try rfdetr_n_solar_panels
```

It needs Docker and is tested on Linux only. When it finishes, open http://localhost:8000/try-fair, switch to
Advanced mode and pick the base or the fine-tuned model. The preview opens over Freetown; move the map to Kakuma to
compare the two models on the example imagery. Use `--sample` to fine-tune on the 64-chip Freetown sample as a pipeline
smoke test, or pass `--labels` and `--imagery` for another area. `just try --help` lists the other options.

## Citation

```bibtex
@article{robinson2025rfdetr,
  title   = {RF-DETR: Neural Architecture Search for Real-Time Detection Transformers},
  author  = {Robinson, Isaac and Robicheaux, Peter and Popov, Matvei and Ramanan, Deva and Peri, Neehar},
  journal = {arXiv preprint arXiv:2511.09554},
  year    = {2025}
}
```

## License

Apache-2.0, as the STAC item declares: the weights, the `fair_solar` library, and the RF-DETR code and COCO base
weights they build on are all Apache-2.0. The pipeline glue in this directory is AGPL-3.0-only, the licence of this
repository. Training imagery: OpenAerialMap, CC-BY 4.0. Training labels and the sample labels: © OpenStreetMap
contributors, ODbL-1.0.
