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
downloads (`rf-detr-base.pth`), and trained for 60 epochs at 560 px. That checkpoint was pretrained
on Microsoft COCO: `rfdetr` downloads `rf-detr-base.pth` from `rf-detr-base-coco.pth`
([`model_weights.py`](https://github.com/roboflow/rf-detr/blob/17eac33a7a259a7d1ba59622a6417e15e3b80bdd/src/rfdetr/assets/model_weights.py),
the same at tag 1.13.0). Its backbone is DINOv2, as the
[RF-DETR README](https://github.com/roboflow/rf-detr/blob/17eac33a7a259a7d1ba59622a6417e15e3b80bdd/README.md)
states ([DINOv2 paper, arXiv:2304.07193](https://arxiv.org/abs/2304.07193)).

Data, version 2: 1,544 chips of 512 x 512 px at 0.1493 m per pixel, with 4,285 boat boxes. These
counts include the test split (213 chips, 529 boxes; see [Accuracy](#accuracy)); the model trained on
the other 1,331 chips, with 3,756 boxes.

| Part, train + test | Chips | Imagery                                                                                  | Boxes |
| ------------------ | ----: | ---------------------------------------------------------------------------------------- | ----: |
| Pemba Island       |   981 | 65 OpenAerialMap drone scenes from 2016 to 2018, 0.067 to 0.082 m, read as zoom 20 tiles | 1,933 |
| Other coasts       |   563 | 112 drone images in 20 five-degree cells, warped to local UTM at 0.1493 m                | 2,352 |

All imagery is CC BY 4.0 on OpenAerialMap. Version 1 of the data also held 28 images of the other
coasts that OpenAerialMap lists under another license or that couldn't be matched to an
OpenAerialMap scene; version 2 leaves out every chip cut from them, in training and test.

Expert reviewers checked labels, each on their own, at the boxes where an earlier version of
this model (trained on version 1, at its own threshold) and the labels disagreed: on the test split,
every model box without a label and every label the model missed; on the training chips, the 300
highest-scoring model boxes without a label in cross-validation. Only changes the reviewers agreed
on were applied: a box added where they all saw a boat, a label removed where they all saw none, or a
label's box moved. Items the reviewers answered differently keep their labels. Training chips, never
test chips, also got boxes that only one reviewer added, unless the box's size lies outside the
0.5th to 99.5th percentile of the version 1 labels or the box sits on grey no-data fill. An added
box is left out when it overlaps a box already on the chip with IoU at least 0.5, or when at least
70% of the smaller of the two boxes lies inside the other.

A box was kept in a chip when at least 30% of it lies inside the chip, so a boat cut by a chip edge
can count in two chips. Chips without boats are in both parts: on Pemba, tiles that two or more
MapSwipe volunteers marked as boat-free; on the other coasts, up to half as many boat-free chips
as chips with boats per image.

The training data is not published with this model. Its licenses are in [Data license](#data-license).

Paper: RF-DETR: Neural Architecture Search for Real-Time Detection Transformers, ICLR 2026,
[arXiv:2511.09554](https://arxiv.org/abs/2511.09554).

## Accuracy

Scores on the test split, 213 chips with 529 boats, at the default `confidence_threshold` of 0.3908.
A predicted box is correct when it overlaps a labelled box, not matched before, with IoU at least
0.5. AP50 is the 101-point interpolated average precision at IoU 0.5. Each 512 px chip is scored on
its own, at 0.1493 m per pixel.

| Test set     | Chips | Boats |  AP50 | Precision | Recall |    F1 |
| ------------ | ----: | ----: | ----: | --------: | -----: | ----: |
| All          |   213 |   529 | 0.893 |     0.890 |  0.870 | 0.880 |
| Pemba Island |   109 |   296 | 0.905 |     0.936 |  0.885 | 0.910 |
| Other coasts |   104 |   233 | 0.878 |     0.835 |  0.850 | 0.843 |

The test split was kept out of training and of model selection:

- It holds whole areas of about 2.4 km (zoom 14 tiles): 9 fixed areas on Pemba, and on the other
  coasts about 15% (at most 25%) of each five-degree cell's boxes, in whole areas. A cell with one
  area stays in training.
- The model trained on all other chips; its checkpoint was picked on part of the training chips,
  and `confidence_threshold` is the score with the best F1 in five-fold cross-validation on the
  training chips. The test split was scored once.
- The test areas lie on Pemba and in 10 of the 20 cells of the other coasts, all of which also hold
  training areas, and 6 of the 112 images of the other coasts have areas on both sides of the split.
  The scores therefore measure new places in regions the model trained on, not new regions.

The ONNX file gives the same test scores as the PyTorch checkpoint to four decimals: AP50 0.8928
and F1 0.8795 for both.

On the original labels of the same 213 test chips, before the expert reviewers' changes (536
boxes), the model scores AP50 0.822 and F1 0.832 at the same `confidence_threshold`: 0.886 and
0.896 on Pemba Island, 0.753 and 0.754 on the other coasts. On the same chips, no measurable
difference was found between this model and the earlier version trained on version 1 of the data,
with either set of labels: in a paired bootstrap over chips (2,000 resamples, each model at its own
threshold), the 95% intervals of the AP50 and F1 differences include zero.

## Limitations

- Trained on drone imagery only, at 0.1493 m per pixel. Its performance on satellite imagery, on
  coarser or finer drone imagery, inland, and on coasts outside the regions above was not measured.
- `fair:preview` allows zoom 20 only, the one resolution that was tested. Other zooms are resampled
  to 0.1493 m per pixel first, which doesn't add detail: at zoom 19 and below small boats get few
  pixels.
- The model reads drone imagery as fAIr serves it: web map tiles in Web Mercator (EPSG:3857). A
  zoom 20 tile pixel covers 0.1493 m x cos(latitude) on the ground: 0.140 m at 20° and 0.114 m at
  40° latitude. Prediction doesn't correct for latitude, so boats far from the equator look larger
  than in the training chips of the other coasts, which were warped to 0.1493 m on the ground.
- Boxes are axis-aligned, not rotated to the boat. Boats that touch or are moored side by side can
  merge into one box, because boxes that overlap with IoU over 0.5 are merged.
- Inputs must be 8-bit RGB. Black no-data pixels aren't masked.
- Pemba Island, one drone campaign, holds 44% of the boxes the model trained on (1,637 of 3,756,
  test split not counted); on the other coasts F1 is about 0.07 lower.
- The reviewers checked test labels only where an earlier version of this model and the labels
  disagreed. Labels that model agreed with, and boats that both missed, were not re-checked.

## Usage

The model is prediction-only, so there is no fine-tuning, `sample/` or fine-tune example.

- Try-now: pick the model in fAIr, open it at its Pemba Island preview, and map at the High
  resolution preset (zoom 20), the only zoom `fair:preview` allows. The default
  `confidence_threshold` falls between the Confidence presets, so try-now opens on the nearest one,
  0.5. Lower it to find more boats, at the cost of more false alarms.
- Offline prediction over a large area: fAIr's offline prediction runs `inference_pipeline` in the
  `batch-inference` image, block by block over the OpenAerialMap tiles of the area.

### Try-now time

Try-now returns in about 6 s, cold start excluded, at zoom 20 and at each Confidence preset (0.25,
0.5 and 0.75), on 2 CPUs and 3 GiB: well within the 60 s limit. This was measured in the
`inference` container capped at 2 CPUs and 3 GiB on a host with 4 CPUs, on the 5 x 5 zoom 20 tiles
of a try-now request at the Pemba Island preview: 9 model windows of 1 x 3 x 560 x 560, 87.0 GFLOPs
each. A warm container took 6.2 to 6.6 s per request, tile download included; a fresh container
took 10.3 to 11.2 s, ONNX session load included; `predict` alone took 5.2 to 5.9 s. The threshold
doesn't change the number of windows. Peak memory stayed under 790 MiB.

## Citation

When you use the model, cite the RF-DETR paper. This entry follows the paper's
[arXiv record](https://arxiv.org/abs/2511.09554):

```bibtex
@misc{robinson2025rfdetr,
  title         = {RF-DETR: Neural Architecture Search for Real-Time Detection Transformers},
  author        = {Robinson, Isaac and Robicheaux, Peter and Popov, Matvei and Ramanan, Deva and Peri, Neehar},
  year          = {2025},
  eprint        = {2511.09554},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2511.09554},
  note          = {Accepted to the International Conference on Learning Representations (ICLR) 2026}
}
```

To cite this boat model and its labels:

```bibtex
@misc{firsake2026rfdetrboats,
  title        = {RF-DETR Base boat detector for drone imagery},
  author       = {Firsake, Steve and Shituku, Erick Mulama and Ng'ang'a, Lawrence Eric},
  year         = {2026},
  howpublished = {Hugging Face},
  url          = {https://huggingface.co/panoramicgeospatial/rfdetr-boat-detection}
}
```

## Credits

- Boat labels: Erick Mulama Shituku and Lawrence Eric Ng'ang'a.
- Model: Steve Firsake.

## License

The weights, the `model` asset, are licensed under Apache-2.0, as `license` in `stac-item.json`
says. They were fine-tuned from RF-DETR Base, which ships in the Apache-2.0 `rfdetr` package. The
code in this directory is AGPL-3.0-only, as is the rest of this repository.

## Data license

| Data                                            | License                                                                                          |
| ----------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| Pemba Island boat labels                        | CC BY 4.0; credit as in [Credits](#credits)                                                      |
| Pemba Island imagery, 65 OpenAerialMap scenes   | CC BY 4.0, as each scene's OpenAerialMap metadata states                                         |
| Pemba Island boat-free tiles (MapSwipe answers) | Creative Commons Attribution, no version stated; credit the MapSwipe contributors (quoted below) |
| Labels on the other coasts                      | CC BY 4.0; drawn on the drone imagery below                                                      |
| Drone imagery of the other coasts, 112 images   | CC BY 4.0, as each scene's OpenAerialMap metadata states                                         |

MapSwipe's [data page](https://mapswipe.org/en/data/) (read 2026-12-28) says: "MapSwipe data is released
under a "liberal" non-reciprocal license (Creative Commons Attribution). This only requires that
users acknowledge the source. You can do whatever you want with the data, just make sure to credit
the MapSwipe contributors". It names no version of the license.

Anyone who republishes the training data must follow the licenses above.
