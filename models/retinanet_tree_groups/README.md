# retinanet-tree-groups

## Overview

Finds single trees and groups of trees in very high resolution RGB aerial imagery and returns one box polygon per tree
(class 1, `tree`) and per tree group (class 2, `tree_group`). Besides single crowns it marks clusters of trees that
OpenStreetMap maps as one `natural=tree_group` area, and each tree says whether its centre lies inside a detected group.
The weights were fine-tuned on HOT's trees and tree groups in Freetown, Sierra Leone, with each tree's crown box redrawn
on the imagery, on OpenAerialMap imagery at zoom 19 to 21 (about 30 to 7.5 cm per pixel). They can be used directly on
OAM chips or fine-tuned on a mapper's own OSM tree labels. The model code, preprocessing, sliding-window prediction,
fine-tuning and scoring live in the MIT-licensed [`fair_trees`](https://github.com/OmdenaAI/HOTOSM-fAIr-Trees) library;
this directory connects that library to fAIr.

## Architecture

- torchvision RetinaNet with a ResNet-50 body and FPN, two classes (tree, tree_group). The pack trains it with torch
  2.11.0, with BatchNorm statistics frozen.
- The ONNX graph takes RGB windows in [0, 1] as `image` (float32, batch x 3 x H x W) and returns candidate boxes: `boxes`
  (x1, y1, x2, y2 in input pixels), `scores` (0 to 1) and `labels` (1 tree, 2 tree_group). Normalisation, padding, the
  network, the sigmoid, the best 1,000 candidates per class and pyramid level, and box decoding are inside. The
  confidence filter, NMS, merging across windows and georeferencing to EPSG:4326 run in `fair_trees` with numpy, so
  prediction needs ONNX Runtime and no torch. Fine-tunes are exported from the same module that scores them.
- Prediction stitches the chips into a mosaic and slides windows over it: 60 m windows for trees and 120 m windows for
  tree groups. The window sizes are read from the model file's metadata, where the published model and every fine-tune
  made by this pack carry 60 m and 120 m; they are not a setting. Windows are cut at that fixed ground size from each
  chip's GSD (ground sample distance), scaled to [0, 1] and resized (bilinear) so the short side is 800 px and the long
  side at most 1333 px; the graph then normalises them with the ImageNet mean and std and zero-pads them to a multiple
  of 32. The network therefore sees about 7.5 cm per pixel in tree windows and 15 cm in group windows whatever the imagery resolution,
  and a window costs the same at every zoom.
- Each window side that borders another window has a narrow edge band, 2% of the window side (1.2 m for trees, 2.4 m
  for groups). Tree boxes reaching into it are dropped, and tree-group boxes reaching into it are combined with boxes
  from other windows by the `overlap` rule (a cut box joins boxes from other windows that cover more than half of the
  smaller box; fixed, not a setting). Sides with no neighbouring window keep their boxes. The band is the `edge_band`
  setting: at the default overlap neighbouring tree windows share 7.5 m, and the library's own band of 5% would drop
  most tree boxes lying across that strip. A tree box lying across a seam can be dropped by both windows when it is
  wider than (window overlap - 2 x edge band) x 60 m: about 5.1 m at the defaults (0.125 and 0.02), and 1.5 m at
  overlap 0.125 with a band of 0.05.
- Each feature carries `class`, `confidence` and `in_group`. `confidence` is the sigmoid score of the box's class,
  rounded to 4 decimals; a tree group joined across windows carries the highest score of its parts. `in_group` is
  true on a tree whose box centre lies inside a tree-group box predicted on the same chips, false on other trees, and
  null on tree groups. In live predictions it is set before the result is cut to the requested area, so a tree can say
  `true` while its group's centre lies outside the area and the group is not returned.
- Both container images take `fair_trees` from its GitHub repository at the library's `v0.3.1` release tag, the
  `FAIR_TREES_REF` argument of the Dockerfile. A library change reaches fAIr only after that argument moves to a newer
  release.

## Pretrained source

The base model is release `v0.3.0` of
[`OmarHelmy/retinanet-tree-groups`](https://huggingface.co/OmarHelmy/retinanet-tree-groups/tree/v0.3.0) on Hugging Face:
`best.pt` is the checkpoint that fine-tuning starts from and `model.onnx` serves predictions. The STAC item pins both by
the commit of that release and by checksum. The weights are those of `v0.2.0`; `v0.3.0` only moves box decoding into
`model.onnx`. The model card describes three training steps. The weights start from
DeepForest's `NEON.pt` tree-crown RetinaNet
([`weecology/deepforest-tree`](https://huggingface.co/weecology/deepforest-tree)). They were fine-tuned on
NeonTreeEvaluation and OAM-TCD ([`restor/tcd`](https://huggingface.co/datasets/restor/tcd) and
[`restor/tcd-nc`](https://huggingface.co/datasets/restor/tcd-nc)), and the result was blended as 30% of these weights
and 70% of the starting weights; the card calls this blend the joint base. The joint base was then fine-tuned for 10
epochs on HOT's Freetown trees and tree groups
([`hotosm/fAIr-guru-td-trees`](https://huggingface.co/datasets/hotosm/fAIr-guru-td-trees) v0.1.0, OpenStreetMap
`natural=tree` points and `natural=tree_group` polygons) with the backbone frozen and random crops of 30 to 80 m; the
best epoch on validation, epoch 5, is the published model.

The tree boxes of that fine-tune are not squares of the OSM `diameter_crown` tag, which are often smaller than the crown
and off its centre. The crown box of each of the 95,602 HOT tree points was redrawn on a 20 m image crop. An agentic
annotation tool drew the boxes by a written protocol, and each box edge was then shifted by one fixed correction fitted
on 46 crowns that a person had measured by hand. 91,901 trees got a box; 2,663 that could not be judged or stand in
continuous canopy are masked, and 1,038 points with no tree under them were dropped. The tree-group polygons were not
changed. Release `v0.1.0` of the weights was trained on the tag squares.

## Accuracy

The scores below are F1 on HOT's Freetown trees and tree groups, with trees scored against the redrawn crown boxes, at
zoom 20 (about 15 cm per pixel) only: zoom 19 and 21 imagery was used in training but not scored. Predicted and labelled
boxes are matched one-to-one (Hungarian matching) and a pair counts when its IoU is above 0.4. Scores reported at
another IoU, such as 0.5, are not directly comparable. Predicted tree boxes whose centre lies inside a labelled
tree-group polygon are left out of the scores. The test part, about 8.0 km² of Freetown, was held out from training and
from picking thresholds; the validation part covers about 5.9 km².

| Setting                                                                           | Val trees | Val tree groups | Test trees | Test tree groups |
| --------------------------------------------------------------------------------- | --------- | --------------- | ---------- | ---------------- |
| fAIr defaults: confidence 0.175 for both classes, overlap 0.125, merge `overlap`  | 0.723     | 0.483           | 0.685      | 0.330            |
| Model card: confidence 0.2 trees and 0.175 groups, overlap 0.5, merge `drop_edge` | 0.750     | 0.484           | 0.732      | 0.312            |

At the fAIr defaults, precision and recall for each split are as follows. The item's `fair:metrics` holds the test rows.

| Split      | Class       | Precision | Recall | F1    | Labelled boxes |
| ---------- | ----------- | --------- | ------ | ----- | -------------- |
| Validation | Trees       | 0.726     | 0.720  | 0.723 | 11,492         |
| Validation | Tree groups | 0.458     | 0.510  | 0.483 | 1,831          |
| Test       | Trees       | 0.617     | 0.771  | 0.685 | 10,010         |
| Test       | Tree groups | 0.230     | 0.579  | 0.330 | 779            |

fAIr serves this pack at the first setting, with the pack's edge band of 2%, so the first row of the first table is the
one that describes predictions on fAIr. The model card quotes its second row: the per-class thresholds picked on
validation, with the library's own defaults for window overlap, edge band (5%) and group merge (`drop_edge` drops
tree-group boxes cut by a window edge). The fAIr setting gives less tree F1 and a little more tree-group F1 on test, and
the card's setting needs two to three times its window passes. The default overlap was chosen for serving cost: at
overlap 0.25, with the same threshold, band and merge, tree recall is higher (0.764 against 0.720 on validation, 0.821
against 0.771 on test) for about a third more window passes.

Trees are also scored against the dataset's original OpenStreetMap points, on the same test part at the fAIr defaults:

| Split | Class | Point precision | Point recall | Point F1 | Labelled points |
| ----- | ----- | --------------- | ------------ | -------- | --------------- |
| Test  | Trees | 0.550           | 0.773        | 0.643    | 10,340          |

From the highest confidence down, each tree box claims the nearest free point it covers. Nothing is left out: a box on a
tree that has no point, or inside a mapped tree group, counts as false. The size of a box is not judged. The 10,340
points are all of the dataset's test points; 136 of them lie inside tree groups and have no redrawn box.

The train, validation and test boxes were drawn the same way, so the box scores say how well the model reproduces such
boxes.

`splits.geojson` maps the areas the weights were trained, validated and tested on, one feature per dataset and split.
Each feature holds the footprints of the images themselves, with touching ones merged and coordinates rounded to 6
decimals:

| Dataset                     | Train        | Validation  | Test        | Counted in    |
| --------------------------- | ------------ | ----------- | ----------- | ------------- |
| `hotosm/fAIr-guru-td-trees` | 38,705 tiles | 4,158 tiles | 5,627 tiles | Zoom-20 tiles |
| OAM-TCD                     | 3,338 images | 850 images  | not mapped  | Its own tiles |
| NeonTreeEvaluation          | 7 images     | 9 images    | not mapped  | Its rasters   |

- The test area is Freetown only, because the scores above were measured there and nowhere else. The other two datasets
  also have test images, which the joint base was not trained on; they are not mapped because no score is published for
  them here.
- The Freetown counts are the ones the item gives in `fair:split`. Its areas come from the dataset's STAC tiles table
  (v0.1.0 and v0.1.1 assign every tile to the same split).
- The square holes in the Freetown areas, about 340 to 680 m wide, and the gap at the test area's eastern edge are
  Tasking Manager task squares that were never validated, so the dataset has no tiles there. The 16 much smaller holes,
  of 1 to 6 tiles, are not: they lie in validated tasks and are mostly water or bare ground.
- The Freetown test area shares a border with the train area, with no gap between them: that is the dataset's own
  split. About 7% of the test area lies within 76 m of a training tile.
- OAM-TCD and NeonTreeEvaluation trained the joint base (see Pretrained source). OAM-TCD's validation part is its fold 0,
  held out from training; 100 of these images, with the 9 of NeonTreeEvaluation, picked the best epoch. Ten of the 850
  overlap a training image, as the dataset's folds do. 218 images of the other folds were more than 80% masked, so they
  were not used and are not mapped.
- Of the NeonTreeEvaluation training rasters, only the zoom-19 and zoom-20 tiles that were used are mapped: tiles within
  1 km of its evaluation plots were left out.
- The data that DeepForest trained `NEON.pt` on is not mapped, because its model card does not list the locations.

The fine-tune example, `finetune-example.json`, is a rectangle of 17 x 11 zoom-20 tiles, about 650 x 420 m, in Nungwi,
Zanzibar, on OpenAerialMap drone imagery by the Commission for Lands, Revolutionary Government of Zanzibar
(CC-BY-4.0). Its labels, `finetune-labels.geojson`, are the 484 OpenStreetMap `natural=tree` points inside the
rectangle ((c) OpenStreetMap contributors, ODbL-1.0), taken from an OSM download of Nungwi's trees. None of them has a
`diameter_crown`, so a fine-tune sizes them with per-tree crowns: 40 take the box of the base model's detection on them
and the other 444 get a square of the median matched crown, 6.2 m. The base model did not train there: the area lies
outside the Freetown data, the nearest OAM-TCD image used is about 5 km away, and the NEON sites of NeonTreeEvaluation
are in the United States. The rectangle was chosen where most trees stand apart, so its scores say nothing about
overgrown land. By our count about half of the trees visible there are not in OSM, so a correct box can count as a false
positive.

## Limitations

- The scores under Accuracy come from one city, Freetown, at one zoom, 20. They say nothing about other cities, sensors,
  seasons or zoom levels. Imagery coarser than 2 m per pixel is refused, and imagery coarser than about 0.62 m per
  pixel, coarser than training saw, is predicted with a warning.
- Tree groups are much weaker than trees (test F1 0.330 against 0.685 at the fAIr defaults). Most OSM tree data maps
  single trees only, so a mapper's fine-tune seldom has group labels to learn from.
- Overgrown land, where bushes and small trees have grown into one another, is a weak spot. In three such places in
  Nungwi, Zanzibar, the base model's boxes at the fAIr defaults covered 5 of 293 OSM tree points. Fine-tuning on Nungwi
  helped, but still found only about 3 in 10 of the points without a separate crown, against almost 8 in 10 of those
  with one. Such trees are also hard to confirm by eye. Other regions were not checked for this.
- Boxes are approximate. The model draws axis-aligned boxes, not crown outlines. In a fAIr dataset an OSM tree is a
  point, so its label box is a square of its `diameter_crown` tag; without one, the point is masked or given a
  per-tree crown (see Usage). The base model learned redrawn crown boxes, which are often larger than the tag squares
  and off the point, so a fine-tune's box scores, measured against these label boxes, can come out lower than the
  scores above. The point scores (see Usage) don't depend on the size of a box.
- One training run with one seed stands behind the scores, and the redrawn boxes were not checked against crowns
  measured in the field beyond the 46 used for the edge correction.
- Outside labelled tree-group polygons, every chip of a fAIr dataset counts as fully mapped: a tree there that the
  labels miss is background in training and a false positive in the scores. Inside a labelled tree-group polygon, tree
  predictions are not penalised in training, and the box scores leave out both tree labels and tree predictions (a box
  counts as inside when its centre is). With per-tree crowns (see Usage), the base model's detections scoring at least
  0.175 that overlap no label are left out of training and of the box scores too; a tree that the labels miss and the
  base model scores lower is learned as background. The point scores leave nothing out.
- A fine-tune has one confidence threshold for both classes. One fitted on tree labels alone also moves which tree
  groups are shown.
- The weights are for non-commercial use only (CC-BY-NC-4.0), and so are models fine-tuned from them.
- Sliding windows are slow on CPU. In the inference image limited to 2 CPUs and 3 GiB of memory (fAIr's default serving
  limits), a try-now preview (5 by 5 tiles at zoom 20) made 20 forward passes in about 31 s, about 1.5 s per window
  including the library's filtering and merging, and 29 passes in about 43 s at the largest overlap, 0.4; this was
  measured on a laptop, not on fAIr's servers. At the default overlap, an area
  of 6 by 6 tiles at zoom 20 (about 230 m square) needs 34 windows, so live predictions suit small areas; larger areas
  belong in batch predictions. Each prediction stitches its chips into mosaics, and the bounding rectangles of those
  mosaics may add up to at most 268,435,456 pixels (16,384 x 16,384).
- Training requests a GPU. Each training crop is cut at a random ground size of 30 to 80 m, measured from the chip's GSD, and
  resized to 800 px on its short side, so memory per crop is high. On a T4 (15 GiB), the defaults peak at about 1.3 GiB of GPU
  memory, `trainable_layers` 5 at about 4.7 GiB, and `batch_size` 12 with `trainable_layers` 5 at about 12 GiB. CPU-only
  training (`FAIR_FORCE_CPU`) within the 2.5 GiB training memory limit fits only the defaults: they peaked at 2.35 GiB,
  and `batch_size` 8 or `trainable_layers` 5 ran out of memory.

## Usage

On fAIr this pack is used like the other trainable models (see the contributing guide): a mapper registers a dataset
of OAM chips and OSM tree labels, fine-tunes this base model on it, promotes the result and predicts with it. Defaults
and allowed ranges of every setting are in the STAC item's hyperparameter list.

Chips must be square 8-bit RGB GeoTIFFs named `OAM-{x}-{y}-{z}.tif`, as fAIr's tile download names them. Chips with
other names are not read, and a folder that holds only chips with other names is an error.

The item maps OSM `natural=tree` to class 1 and `natural=tree_group` to class 2 (`fair:osm_tags`); fAIr matches a
dataset's classes to these tags, or to the class names, and writes the class value to each label's `label` before
training. Labels are read as follows. A feature's OSM `natural` tag decides its class when it is `tree` or
`tree_group`; otherwise the `label` number does (1 tree, 2 tree_group, missing means tree). A tree point becomes a
square crown with the side given by its `diameter_crown` tag in metres (values such as "3", "3m" or "3,5 m"; above 30 m
counts as missing). Tree points without a usable diameter are handled per labels file: when at least half of the
file's tree points have one, the others are masked (left out of training and scoring); otherwise they get per-tree
crowns (see below). A tree polygon becomes one box per polygon part, and a tree_group polygon one box around all of
its parts. Tree_group points and lines are skipped.

The item accepts point and polygon labels (`fair:label_geometry_types`), and one dataset can hold both, so a mapper can
fine-tune on tree points and tree-group polygons together. A dataset with only points trains trees; one with only
polygons trains tree groups and any trees mapped as areas. A dataset that contains lines is refused before training.

The sample dataset that CI trains and predicts on, in `sample/`, is one COG, `image.tif`, of 64 zoom-20 chips of
Freetown (about 300 m square), and `labels.parquet` with the 191 OSM `natural=tree` points on them, all with a
`diameter_crown`. A fine-tune on it trains trees only. The imagery is the OpenAerialMap image "Freetown Urban with
Sensitive Areas Blurred" by DroneTM (CC-BY 4.0), and the labels are (c) OpenStreetMap contributors (ODbL-1.0).

The image and area come from `fair dataset build --from-preview`. The labels are the OSM points of that area from an
earlier download, passed with `--labels`, `--labels-license ODbL-1.0` and `--class-property natural`; the `tags` column,
which holds `diameter_crown`, was added to `labels.parquet` from the same file, because `--labels` keeps only the class
property. To rebuild the sample from the OSM API instead, run the command below; without `--geometry-type point` it asks for the
area's tree-group polygons too.

```
uv run --extra serve --extra bundle fair dataset build --from-preview models/retinanet_tree_groups/stac-item.json \
  --out models/retinanet_tree_groups/sample --geometry-type point
```

Fine-tuning splits the chips in three with fAIr's `spatial_split`: whole blocks of tiles are held out for testing, then
for validation, and the rest train the model. The chips around the test blocks (two tiles at zoom 20, about 76 m), and
chips that share a labelled feature with one, are left out of all three. About 10% of the chips go to the test part and
`val_ratio` of them, 20% by default, to validation. In an area of 100 to 200 chips the gap often costs about a fifth of
the chips (38 of 187 in the Nungwi example) and sometimes up to a third. An area of fewer than about 25 to 35 zoom-20
chips can be refused as too small.

Training starts from the `v0.3.0` checkpoint and by default trains only the FPN and the detection heads
(`trainable_layers` 0, as the HOT fine-tune did), with SGD at learning rate 0.001 and a cosine schedule, for up to 10
epochs. It records a validation loss each epoch and stops after 3 epochs without a validation F1 improvement. It keeps
the best epoch, or the base weights when no epoch scores above them on validation; every score change is then 0, unless
the threshold below moved. Each epoch draws random crops 30 to 80 m wide, one per train chip.
Matching of predictions to labels uses Hungarian assignment on pairs with IoU above 0.4, which keeps the most pairs.
Inside tree-group polygons training never tells the model "no tree", but labelled trees there still train as trees;
box scoring leaves out both the tree labels and the tree predictions there. A dataset that labels only one class (for
example single trees without groups) trains that class, and the model keeps the base model's detection of the other.
Data whose labels fall on no train chip is refused before training, with a message to check that the labels cover the
chips' area.

The trained model then gets its own confidence threshold. Nineteen values from 0.05 to 0.5 are scored on the train chips
by mean F1 over the labelled classes, and the best one is kept only if it also beats 0.175 on the validation chips. It
becomes the default of the fine-tuned model on fAIr. When the tree points had no size, trees are fitted on the point
score below instead of the box score.

Per-tree crowns turn on only when fewer than half of the tree points have a usable diameter. Training then first sizes
the points without one by the start model's own detections over the train, validation and test chips. A start-model
detection scoring at least 0.2 that covers exactly one point gives that point its own box, if the box is 3 to 9 m.
Other points get a square of the median matched crown size, clamped to 3 to 9 m; this needs at least 10 matches on the
train chips, otherwise the square is 4 m. Detections scoring at least 0.175, the base model's default threshold, that
overlap no label become ignore zones: their pixels are blacked out in training and boxes there are not scored. Weaker
detections with no label are learned as background. In Nungwi, a fine-tune on OSM tree points sized this way was level
on point F1 with a fine-tune on crown boxes drawn by an agentic annotation tool, but 0.061 behind on box F1 (0.596
against 0.657, from 0.389 for the base model); that run made ignore zones from a score of 0.1. The box scores of such a
run, for the fine-tune and the base model alike, are measured against these sized labels and ignore zones. Both come
from the base model's own detections, so the box scores favour the base model: its visible boxes away from every label
can't count as false positives. This also holds for the validation scores that a fine-tune has to beat. The point
scores use the original points and no ignore zones, so they don't have this bias.

The training settings, with their defaults and allowed ranges, are:

| Key                | Default | Range           |
| ------------------ | ------- | --------------- |
| `epochs`           | 10      | 1 to 100        |
| `batch_size`       | 4       | 1 to 12         |
| `learning_rate`    | 0.001   | 0.000001 to 0.1 |
| `val_ratio`        | 0.2     | 0.05 to 0.5     |
| `trainable_layers` | 0       | 0 to 5          |
| `patience`         | 3       | 1 to 10         |

The reported metrics are measured on the test chips, with IoU above 0.4, the default window overlap and edge band and the
fixed `overlap` group merge. A fine-tune is scored at its own confidence threshold and the base model at 0.175, so each
is scored as fAIr serves it:

- Box scores: precision, recall and F1 for each class. `test_trees` and `test_tree_groups` give the number of labelled
  boxes each class's scores rest on; 0 means that class was not scored, and its scores read 0.
- Point scores: `point_precision_tree`, `point_recall_tree` and `point_f1_tree` compare the predicted tree boxes with the
  mapped tree points. From the highest confidence down, each box claims the nearest free point it covers. A box that
  claims none is a false positive and a point that no box claims is missed. Nothing is left out: boxes on trees the
  labels miss, and inside tree-group polygons, count too. A tree mapped as an area counts at the centre of its bounding
  box.

Prediction takes three parameters. `confidence_threshold` (default 0.175, or a fine-tune's own; 0 to 1) keeps the boxes
scoring above it, for trees and tree groups alike; a value the caller sends, including 0, always wins. `window_overlap`
(default 0.125, 0 to 0.4) is the overlap of neighbouring windows as a share of the window side; 0.25 needs about a
third more window passes than the default on a large area. `edge_band` (default 0.02, 0 to 0.06) is the share of the
window side at a seam where tree boxes are dropped and group boxes merged. fAIr checks these ranges when it builds a
request. The library itself refuses, with an error that names the parameter, a threshold outside 0 to 1 and an overlap
outside 0 to 0.5, but accepts any band from 0 to just under 0.5. Other parameters are dropped, so predictions use the
merge settings the metrics were scored with. This pack always hands the library one threshold: the one in the request,
else 0.175. The threshold stored in a model file is not used on fAIr; a fine-tune's own one is in its STAC item, and
its model file holds the same value. Live predictions keep only the boxes whose centre lies in the requested area;
batch predictions keep every box on the given chips. Live predictions accept chips of several zoom levels and predict
each zoom separately.

Batch (offline) prediction runs over blocks of 16 x 16 tiles, one block at a time, and neighbouring blocks share 4
tiles (about 150 m at zoom 20), which is wider than a 120 m group window at zoom 19 and 20 but not at zoom 21 (about
75 m). Its tiles must share one zoom. A merged tree group wider than the 4-tile overlap can be cut at a block edge;
each block keeps or drops its piece by that piece's own representative point, so such a group can come out split, twice
or missing.

## Citation

- DeepForest: Weinstein et al. 2020, DeepForest: A Python package for RGB deep learning tree crown delineation.
  https://doi.org/10.1111/2041-210X.13472
- OAM-TCD: Veitch-Michaelis et al. 2024, OAM-TCD: A globally diverse dataset of high-resolution tree cover maps.
  https://arxiv.org/abs/2407.11743
- NeonTreeEvaluation: Weinstein et al., Zenodo. https://doi.org/10.5281/zenodo.5914554
- RetinaNet: Lin et al. 2017, Focal Loss for Dense Object Detection. https://arxiv.org/abs/1708.02002
- `fair_trees` and the weights: Omdena, [HOTOSM-fAIr-Trees](https://github.com/OmdenaAI/HOTOSM-fAIr-Trees) and
  [`OmarHelmy/retinanet-tree-groups`](https://huggingface.co/OmarHelmy/retinanet-tree-groups/tree/v0.3.0).

## License

This directory's code is licensed AGPL-3.0-only, the licence of the whole fAIr-models repository. It calls the
`fair_trees` library, which is MIT. The weights are [CC-BY-NC-4.0](https://creativecommons.org/licenses/by-nc/4.0/),
non-commercial use only: about 6% of the OAM-TCD tiles used to train the joint base (see Pretrained source) come from
`restor/tcd-nc`, which is CC-BY-NC-4.0. The STAC item declares `CC-BY-NC-4.0`, which models fine-tuned from it inherit.

Attribution:

- HOT tree labels: (c) OpenStreetMap contributors, [ODbL-1.0](https://www.openstreetmap.org/copyright). Imagery of
  `hotosm/fAIr-guru-td-trees`: OpenAerialMap, [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/), contributors of
  the Open Imagery Network.
- OAM-TCD: Restor, `restor/tcd` (CC-BY-4.0) and `restor/tcd-nc` (CC-BY-NC-4.0).
- NeonTreeEvaluation: Weinstein et al. (CC-BY-4.0).
- DeepForest `NEON.pt`: Weecology, `weecology/deepforest-tree` (MIT).
