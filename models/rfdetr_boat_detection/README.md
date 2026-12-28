# Boat Detection (RF-DETR)

## Overview

This model finds boats in RGB drone imagery and returns one box polygon per boat, with a confidence
score. It is meant for mapping boats on beaches, at landing sites and in near-shore water. It reads
imagery at 0.15 m per pixel, OpenAerialMap zoom 20.

It was fine-tuned on drone imagery of Pemba Island, Tanzania, and of coasts in West Africa, the Bay
of Bengal, the Caribbean, South America, South-East Asia and the South Pacific. It serves
predictions only: fAIr can't fine-tune it.

## Architecture

- Model: [RF-DETR](https://github.com/roboflow/rf-detr) Base, a detection transformer with a DINOv2
  backbone, fine-tuned for one class, boat. 26.8 million parameters in the ONNX file.
- ONNX input: one window of 1 x 3 x 560 x 560 float32, RGB scaled to 0 to 1 and normalised with the
  ImageNet mean (0.485, 0.456, 0.406) and standard deviation (0.229, 0.224, 0.225).
- ONNX outputs: `dets`, 1 x 300 x 4, the centre x, centre y, width and height of each query's box as
  fractions of the window; `labels`, 1 x 300 x 2, two class logits per query. A box's score is the
  sigmoid of a logit, and both logits count as boat. The graph has no non-maximum suppression.
- Prediction: the 256 px tiles are joined into one image by their tile index, resampled to the
  training resolution (0.1493 m per pixel in the tiles' projection; zoom 20 tiles need no resampling)
  and cut into 512 px windows that overlap by 128 px. Each window is resized to 560 px (bilinear,
  without antialiasing), as in training. The 300 best (query, class) pairs of each window are kept,
  those below `confidence_threshold` are dropped, and boxes from all windows go through
  non-maximum suppression at IoU 0.5. Missing tiles and images smaller than a window are filled
  with grey (114), as the training chips were padded.
- Output: WGS84 polygons, each with `class` 1 (boat) and `confidence`.

## Pretrained source

The fine-tune started from the pretrained RF-DETR Base checkpoint that the `rfdetr` package
downloads (`rf-detr-base.pth`), and trained for 60 epochs at 560 px.

Training data, version 1: 1,671 chips of 512 x 512 px at 0.1493 m per pixel, with 4,360 boat boxes.

| Part         | Chips | Imagery                                                             | Boxes |
| ------------ | ----: | ------------------------------------------------------------------- | ----: |
| Pemba Island |   981 | 65 OpenAerialMap drone scenes from 2016 to 2018, 0.067 to 0.082 m, read as zoom 20 tiles | 1,889 |
| Other coasts |   690 | 140 drone images in 25 five-degree cells, warped to local UTM at 0.1493 m | 2,471 |

A box was kept in a chip when at least 30% of it lies inside the chip, so a boat cut by a chip edge
can count in two chips. Chips without boats are in both parts: on Pemba, tiles that two or more
MapSwipe volunteers marked as boat-free; on the other coasts, up to half as many boat-free chips
as chips with boats per image.

The training data is not published with this model. Its licenses are in [Data license](#data-license).

Paper: RF-DETR: Neural Architecture Search for Real-Time Detection Transformers, ICLR 2026,
[arXiv:2511.09554](https://arxiv.org/abs/2511.09554).

## Accuracy

Scores on the test split, 245 chips with 614 boats, at the default `confidence_threshold` of 0.4337.
A predicted box is correct when it overlaps a labelled box, not matched before, with IoU at least
0.5. AP50 is the 101-point interpolated average precision at IoU 0.5. Each 512 px chip is scored on
its own, at 0.1493 m per pixel.

| Test set     | Chips | Boats |  AP50 | Precision | Recall |    F1 |
| ------------ | ----: | ----: | ----: | --------: | -----: | ----: |
| All          |   245 |   614 | 0.787 |     0.847 |  0.774 | 0.809 |
| Pemba Island |   109 |   298 | 0.850 |     0.910 |  0.812 | 0.858 |
| Other coasts |   136 |   316 | 0.745 |     0.790 |  0.737 | 0.763 |

The test split was kept out of training and of model selection:

- It holds whole areas of about 2.4 km (zoom 14 tiles): 9 fixed areas on Pemba, and on the other
  coasts about 15% (at most 25%) of each five-degree cell's boxes, in whole areas. A cell with one
  area stays in training.
- The model trained on all other chips; its checkpoint was picked on part of the training chips,
  and `confidence_threshold` is the score with the best F1 in five-fold cross-validation on the
  training chips. The test split was scored once.
- The test areas lie on Pemba and in 13 of the 25 cells of the other coasts, all of which also hold
  training areas, and 7 of the 140 images of the other coasts have areas on both sides of the split.
  The scores therefore measure new places in regions the model trained on, not new regions.

The ONNX file gives the same test scores as the PyTorch checkpoint within 0.001: AP50 0.7865 against
0.7872 and F1 0.8088 against 0.8085.

## Limitations

- Trained on drone imagery only, at 0.1493 m per pixel. Its performance on satellite imagery, on
  coarser or finer drone imagery, inland, and on coasts outside the regions above was not measured.
- `fair:preview` allows zoom 20 only, the one resolution that was tested. Other zooms are resampled
  to 0.1493 m per pixel first, which doesn't add detail: at zoom 19 and below small boats get few
  pixels.
- A zoom 20 tile pixel covers 0.1493 m x cos(latitude) on the ground: 0.140 m at 20° and 0.114 m at
  40° latitude. Prediction doesn't correct for latitude, so boats far from the equator look larger
  than in the training chips of the other coasts, which were warped to 0.1493 m on the ground.
- Boxes are axis-aligned, not rotated to the boat. Boats that touch or are moored side by side can
  merge into one box, because boxes that overlap with IoU over 0.5 are merged.
- Inputs must be 8-bit RGB. Black no-data pixels aren't masked.
- Pemba Island, one drone campaign, holds 42% of the training boxes; on the other coasts F1 is
  about 0.1 lower.

## Usage

The model is prediction-only, so there is no fine-tuning, `sample/` or fine-tune example.

- Try-now: pick the model in fAIr, open it at its Pemba Island preview, and map at the High
  resolution preset (zoom 20). Lower `confidence_threshold` to find more boats, at the cost of more
  false alarms.
- Offline prediction over a large area: fAIr's offline prediction runs `inference_pipeline` in the
  `batch-inference` image, block by block over the OpenAerialMap tiles of the area.

## Citation

When you use the model, cite RF-DETR, [arXiv:2511.09554](https://arxiv.org/abs/2511.09554); the
RF-DETR repository's README gives the BibTeX entry.

OPEN: citation of this boat model and its data.

## License

The weights, the `model` asset, are licensed under Apache-2.0, as `license` in `stac-item.json`
says. They were fine-tuned from RF-DETR Base, which ships in the Apache-2.0 `rfdetr` package. The
code in this directory is AGPL-3.0-only, as is the rest of this repository.

## Data license

| Data                                       | License                                                                       |
| ------------------------------------------ | ----------------------------------------------------------------------------- |
| Pemba Island boat labels                   | CC BY 4.0. OPEN: credit wording                                               |
| Pemba Island imagery, 65 OpenAerialMap scenes | CC BY 4.0, as each scene's OpenAerialMap metadata states                  |
| Pemba Island boat-free tiles (MapSwipe answers) | OPEN: license; MapSwipe asks users of its data to credit the MapSwipe contributors |
| Labels on the other coasts                 | OPEN: license being confirmed; drawn on the drone imagery below               |
| Drone imagery of the other coasts          | OPEN: license of each scene being confirmed                                   |

The license of the weights doesn't depend on the data licenses above. Anyone who republishes the
training data must follow them.
