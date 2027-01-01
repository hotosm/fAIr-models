# DINOv3 ConvNeXt buildings

Building footprints from very high resolution RGB aerial imagery. The model is a frozen DINOv3 ConvNeXt-T encoder with a light
decoder (2.9 M trained parameters) on top of its features. For each building it predicts the interior, the perimeter and a
vector field that points to the building's center. Following the vectors separates touching buildings. Small, uncertain
buildings are kept or dropped by a rule fitted in training. Each building is then outlined with straight, square walls. The
output is GeoJSON polygons in EPSG:4326, one per building, each with a confidence score.

## Summary

|           |                                                                                                         |
| --------- | ------------------------------------------------------------------------------------------------------- |
| Task      | Building footprint extraction (instance segmentation)                                                   |
| Input     | 3-band RGB GeoTIFF chips (VHR) at any zoom, resampled internally to z19 (~30 cm at the equator)         |
| Output    | GeoJSON `FeatureCollection` of `Polygon` features in EPSG:4326, each with `class` and `confidence`      |
| Coverage  | Global, with the decoder trained on z19 tiles from HOT Tasking Manager projects with cleaned OSM labels |
| Use cases | Building inventories from OAM imagery, especially dense areas where buildings touch                     |
| License   | Code and decoder under Apache-2.0, included DINOv3 encoder weights under the DINOv3 License             |

## Architecture

- **Encoder** (frozen): `facebook/dinov3-convnext-tiny-pretrain-lvd1689m` sees the 256 px window, and all four of its stages
  feed the decoder. The encoder is used as published, without fine-tuning.
- **Decoder**: the four feature maps are normalized with parameter-free BatchNorms and fused, deepest first, then upsampled
  with skips from the image. The decoder outputs four maps at the input resolution: the building interior, the building
  perimeter, and the x and y components of the unit vector to the building's center. For inference, the ONNX graph enlarges
  these maps bilinearly to 512 px.
- **Instances**: a pixel is a building pixel if it is above `confidence_threshold` on the interior map. A pixel above
  `border_threshold` on the perimeter map also counts if it lies within 2 px of such an interior pixel. Every building pixel
  follows the vector field for a fixed number of steps, and pixels whose paths end in the same place form one building. A
  watershed seeded at those end points then fills in the pixels whose paths got stuck. Touching buildings come apart because
  their vectors point in different directions, so the method doesn't need distance maps or distance-transform seeds.
- **Keep rule**: a building of up to `keep_max_area_px` pixels is kept only if a logistic regression accepts it. The
  regression uses five features of the building: the mean interior probability in the ring around it, its highest and mean
  interior probability, its mean vector length and its mean perimeter probability. The rule was fitted on training tiles at
  the end of the training run, and it removes most of the small false positives that a plain minimum area lets through.
- **Outlines** (`outlines`): the default, `regular`, simplifies each building's sub-pixel outline together with its
  neighbours as one coverage and squares the walls to the building's axis. Round huts become ellipses or circles. Overlaps
  are removed, larger buildings first. `regular-fill` adds a second pass that completes corners dented by a tree or a shadow,
  and gives the published polygons. `pixel` gives the pixel outlines, simplified by one pixel.
- **Inference**: the model runs on sliding 256 px windows (stride 192), blended with a Gaussian weight. Chips are mosaicked
  first, so a building that crosses a chip edge comes out whole.

## Pretraining

LundAI Society designed the model (the decoder, the vector-field instances and the regular outlines),
cleaned the training data and trained the decoder, which it named `v1.1-a`. The weights are in
[hotosm/dinov3-convnext-buidlings](https://huggingface.co/hotosm/dinov3-convnext-buidlings/tree/91a43f8eee9c5c0932b84af14add0633e56ec308):
`training/decoder.pt` is the decoder, and `model.pt` and `model.onnx` add the encoder. The decoder was trained on
[LundAISociety/hot-dataset](https://huggingface.co/datasets/LundAISociety/hot-dataset) v1.1, which has z19 OAM tiles from HOT
Tasking Manager projects with cleaned OSM labels. Cleaning realigned misaligned labels, removed nested and duplicate polygons
and dropped empty tiles. Only the decoder was trained, on top of the frozen ConvNeXt-T, with random shifts, scaling, rotation
and mirroring. The loss is soft BCE + dice on the interior and the perimeter, plus squared error on the vector, weighted
1 : 2 : 4. The default inference settings, including the keep rule, come from a sweep on the training run's tiles
(`training/postprocess.json`).

## Results

### Validation and held-out test

The numbers come from [LundAISociety/hot-metrics](https://huggingface.co/datasets/LundAISociety/hot-metrics)
(`models/v1.1-a/results/v1.1.json`), which scores every model on the same tiles of hot-dataset v1.1, each with its own
published settings. PQ is panoptic quality on instances matched at IoU > 0.5. Precision and recall use the same matches.
Pixel IoU is computed on the output polygons. The ranges are 80% intervals from 1000 resamples of projects and their tiles.
Held-out is validation and test together. The model v1.1-a was trained on the train split only.

| Split      | Tiles | PQ v1.1-a           | Precision | Recall | Pixel IoU | PQ HOT dinov3s-buildings |
| ---------- | ----: | ------------------- | --------: | -----: | --------: | -----------------------: |
| Validation |   580 | 0.601 (0.594-0.612) |     0.801 |  0.692 |     0.798 |                    0.483 |
| Test       |  1204 | 0.485 (0.466-0.515) |     0.685 |  0.553 |     0.784 |                    0.328 |
| Held-out   |  1784 | 0.539 (0.527-0.554) |     0.739 |  0.617 |     0.790 |                    0.399 |
| All        | 46968 | 0.564 (0.556-0.573) |     0.766 |  0.658 |     0.765 |                    0.401 |

HOT dinov3s-buildings is fAIr's
[`dinov3s_buildings`](https://github.com/hotosm/fAIr-models/tree/develop/archive/dinov3s_buildings).

## How to use

### Live inference

The inference container exposes `POST /predict` on port 8080. It takes a TMS URL, a bounding box and a zoom. The ONNX model is
the `model` asset of `stac-item.json`. Tiles at any zoom are resampled to z19. Each returned feature has `properties.class = 1`
and `properties.confidence`, the mean interior probability over the building.

### Fine-tuning

Provide a directory of RGB OAM chips and one `labels.geojson` of OSM building polygons, then run `training_pipeline`. The
targets (interior, perimeter, vectors) are rasterized from the polygons, so the labels don't need a special format. The pipeline
returns a fine-tuned ONNX model and val metrics: pixel IoU, and instance precision, recall, F1 and panoptic quality at
IoU 0.5.

The base model covers a wide range of imagery, so try it without fine-tuning first and fine-tune where its results
fall short. Every training step runs the frozen encoder, so a CUDA GPU is recommended. A GPU is used when present, and
`FAIR_FORCE_CPU=1` keeps training on the CPU.

To try it locally, run `just setup` and `just build dinov3_convnext_buildings`, then
`FAIR_CI=1 just example dinov3_convnext_buildings`. This registers the model and its sample dataset (`sample/`), runs a short
fine-tune, promotes the model and predicts.

- **What trains**: the decoder (2.91 M parameters). Its output head learns at the learning rate and the rest of the
  decoder at a tenth of it. The encoder stays frozen. See [How much of the decoder to train](#how-much-of-the-decoder-to-train).
- **Data**: the train chips are cut into 256 px windows at z19. Each epoch draws `samples_per_epoch` windows (default 512)
  with replacement, in batches of `batch_size` (default 8). Each batch is randomly flipped and rotated by multiples of 90°,
  and the vector targets are turned to match.
- **Targets**: the same as for v1.1-a, drawn on the 256 px maps. The perimeter falls from 1 on the outline to 0 at 1 px from
  it. The interior is the part of the building that is at least 0.5 px inside its outline and not on the perimeter.
- **Loss**: fine-tuning uses the same loss as the base model (see [Pretraining](#pretraining)) plus L2 regularization toward
  the base model weights (base-L2): 3e-3 times
  the sum of the squared changes to the decoder's weights. The val loss leaves it out.
- **Optimizer**: AdamW with weight decay 1e-4 (toward zero). The default learning rate is 2e-4 with a cosine decay to 0
  over `epochs` (default 50).
- **Checkpoint**: the val loss is computed for the base model before training and again after every epoch. The decoder with the
  lowest val loss is kept, so a fine-tune never ends worse on val than the base model.
- **Early stopping**: training stops once the val loss has not improved for `early_stop_patience` epochs (default 10; 0
  turns it off).
- **Inference parameters**: after training, Optuna fits `confidence_threshold` to the train chips in
  `tune_postprocess_trials` trials (default 15), with a small penalty for moving away from the default. The run saves the
  fitted value as its `recommended_inference_params` artifact if it scores a higher PQ than the default on the val chips,
  and the default if it does not. Promotion makes the saved value the fine-tuned model's default `confidence_threshold`.
  Set `tune_postprocess_trials` to 0 to turn tuning off.
- **Defaults**: the learning rate (2e-4) and base-L2 strength (3e-3) come from the Bayesian optimization shown below. A
  fine-tune can change the learning rate; base-L2 is fixed. The search ran for head-only training on the `v1.1`
  checkpoint and wasn't repeated for decoder training.

#### Hyperparameter testing

Using Bayesian optimization we tested 50 learning-rate and L2 combinations on four held-out projects using the
`v1.1` checkpoint, which has a DINOv3 ViT-L/16 encoder. Each combination was evaluated at 50, 100 and 200 target polygons per project. Each project was scored on
the remaining evaluation tiles. The optimized metric was mean PQ over the projects with each polygon budget assigned its own
BO task.

The plots show the fitted multi-task Gaussian process mean (left; 1 task per plot) and the best measured mean project PQ
through each iteration of Bayesian optimization (right). The markers identify the best measured setting, the highest
predicted mean and the setting with the highest lower bound of the pointwise 95% posterior interval.

![Bayesian optimization with 50 polygons per project](plots/best-pq-p50.png)

![Bayesian optimization with 100 polygons per project](plots/best-pq-p100.png)

![Bayesian optimization with 200 polygons per project](plots/best-pq-p200.png)

#### How much of the decoder to train

At the recommended learning rate and base-L2 coefficient we compared four decoder depths using the same starting weights,
seed, project splits, source replay and checkpoint selection rule. Each entry is mean project PQ from one fine-tune per
project at that depth and budget. The extra layers are the last one or two convolutions on the main path of the decoder's
final upsampling block.

| Trainable layers      | 50 polygons | 100 polygons | 200 polygons |
| --------------------- | ----------: | -----------: | -----------: |
| Output head           |     0.53848 |  **0.54070** |  **0.54108** |
| Head + 1 convolution  |     0.53825 |      0.53738 |      0.54035 |
| Head + 2 convolutions | **0.53910** |      0.53648 |      0.53798 |
| Whole decoder         |     0.53305 |      0.52533 |      0.51928 |

Head-only training scored highest at 100 and 200 polygons. At 50 polygons, adding two convolutions gained about 0.0006 PQ
over the head alone, which is likely a fluke. Training the whole decoder at the full learning rate scored lowest at every
budget.

#### Fine-tune example

A fine-tune on fAIr with the default hyperparameters used OSM buildings from the [KYC Nairobi Mapping dataset](https://huggingface.co/datasets/hotosm/fAIr-guru-td-buildings/raw/v0.4.1/stac/project-50793/project-50793.json) (Tasking Manager project 50793,
Kenya). `fair.stac.splits.spatial_split` gave 331 train, 99 validation and 57 test chips, and left out 54 chips: those
in the gap around the test blocks and those touching a building that reaches into test. Both models were scored on the
test chips with the default inference parameters. A predicted building matches a labelled one at IoU > 0.5. The interval
is the 95% block jackknife interval of the change; the 6 test blocks form 3 groups of touching blocks ([method](https://github.com/hotosm/fAIr-models/blob/develop/docs/decisions/0001-spatial-test-split.md#spread-of-the-score)).

| Metric             | Base model | Fine-tuned | Change | 95% interval of the change |
| ------------------ | ---------: | ---------: | -----: | -------------------------- |
| Instance F1        |      0.517 |      0.589 | +0.072 | -0.122 to +0.265           |
| Instance precision |      0.609 |      0.699 | +0.090 | +0.058 to +0.122           |
| Instance recall    |      0.449 |      0.509 | +0.059 | -0.225 to +0.344           |
| Panoptic quality   |      0.417 |      0.474 | +0.057 | -0.104 to +0.218           |
| Pixel IoU          |      0.641 |      0.774 | +0.133 | -0.157 to +0.424           |

Only the precision interval excludes zero. The other changes can't be told from zero on this test set.

#### Tuning the inference parameters

Tuning was tested on four Tasking Manager projects that are in neither hot-dataset v1.1 nor
hotosm/vhr-building-segmentation, using the base model without fine-tuning. Each project's pool of at most 1000
buildings was split into train and val by `split_dataset`, and PQ was scored on the project's other tiles. These runs
tuned `confidence_threshold`, `border_threshold`, `flow_steps` and `flow_min_px` together. The pipeline tunes
`confidence_threshold` alone. That was not measured on these projects. The oracle tunes on those test tiles directly and
shows the most the four parameters can gain.

| Project                                 | Default | Tuned | Oracle |
| --------------------------------------- | ------: | ----: | -----: |
| 38946 (Burundi, camp, blurry satellite) |   0.499 | 0.512 |  0.514 |
| 4605 (Bangladesh, Rohingya camp, drone) |   0.449 | 0.449 |  0.463 |
| 7519 (Liberia, dense market, drone)     |   0.489 | 0.489 |  0.493 |
| 8697 (Malawi, satellite)                |   0.535 | 0.535 |  0.545 |

In these runs tuning helped on the blurry satellite imagery and kept the defaults elsewhere, so the defaults are close
to the best values. The four-parameter search took 1-3 minutes on CPU.

### Inference parameters

The defaults are the published settings of v1.1-a from `postprocess.json`, except `outlines` (see [Settings](#settings)).
`postprocess.json` measures pixels on the network's 256 px maps. The parameters here use the 512 px maps that
post-processing works on. Lengths here are therefore doubled, and areas are four times larger. fAIr's forms and batch
predictions accept `confidence_threshold` and `outlines`. A direct `POST /predict` to the inference container accepts every
parameter in the table, in `params`.
A fine-tuned model's default `confidence_threshold` is the value kept by tuning after training (see [Fine-tuning](#fine-tuning)).

| Parameter              |   Default | Meaning                                                                                |
| ---------------------- | --------: | -------------------------------------------------------------------------------------- |
| `confidence_threshold` |      0.68 | Interior probability that counts as building                                           |
| `border_threshold`     |      0.01 | Perimeter probability that counts as building within 2 px of the interior              |
| `flow_steps`           |       104 | How many pixels a pixel may travel along the vectors                                   |
| `flow_min_px`          |        12 | How many pixels' paths must end in the same place to make a building                   |
| `min_area_px`          |        24 | Minimum building size (one pixel is ~0.022 m² at the equator)                          |
| `keep_max_area_px`     |       600 | Largest building size checked by the keep rule (0 keeps them all)                      |
| `outlines`             | `regular` | `regular`, `regular-fill` (corner fill) or `pixel` (pixel outlines simplified by 1 px) |
| `sliding_stride`       |       192 | Pixels between 256 px windows (256 is plain tiling and the fastest)                    |

The keep rule's coefficients are fixed from training and are not inference parameters.

### Settings

Post-processing (vector flow and outlines) takes most of the inference time. Two parameters trade this time against accuracy:
`outlines`, which every prediction path accepts, and `flow_steps`, which only a direct `POST /predict` accepts. The tables
change one at a time, with everything else at the published settings. These figures are from the v1.1-a
speed benchmarks. PQ is measured on the same 50 validation tiles of hot-dataset v1.1. Times are in ms per z19 tile for Python
post-processing on one CPU thread, without the network, measured on those 50 tiles and on 10 dense Banepa tiles. With 50
tiles, PQ differences under ~0.005 are noise.

Flow steps (`flow_steps`, measured with `regular-fill` outlines):

| Preset              | `flow_steps` | PQ val | ms post, val | ms post, Banepa |
| ------------------- | -----------: | -----: | -----------: | --------------: |
| published (default) |          104 | 0.5874 |        119.6 |           184.9 |
| safe                |           48 | 0.5876 |        105.9 |           159.4 |
| balanced            |           24 | 0.5893 |         99.2 |           145.4 |
| fast                |           16 | 0.5840 |         94.2 |           135.5 |

PQ is flat from 24 to 104 steps and starts to drop at 16. Re-tuning the other settings for each step count did not help.

Outlines (`outlines`, measured with 104 flow steps, which add ~38 ms of flow on top):

| `outlines`          | PQ val | ms outlines | Polygons                                                |
| ------------------- | -----: | ----------: | ------------------------------------------------------- |
| `regular` (default) | 0.5821 |        35.7 | square walls, round huts, corners left as found         |
| `regular-fill`      | 0.5874 |        81.4 | as `regular`, with dented corners completed (published) |
| `pixel`             | 0.5887 |         5.8 | pixel outline simplified by 1 px, walls not squared     |

PQ scores the overlap with the labels, so `pixel` scores as well as the regular outlines even though its polygons look less
like buildings on a map. For the published polygons, set `outlines` to `regular-fill`. In a direct `POST /predict`, `flow_steps` 24
runs faster and keeps the square walls. The fastest combination is `flow_steps` 16 with `outlines` set to `pixel` and
`sliding_stride` set to 256.

Setting `sliding_stride` to 256 runs one window per tile, without overlap. In the v1.1-a in-browser benchmark this
cut the time per tile by 27%. It also changes the outputs, and its PQ was not measured for v1.1-a.

## Compute footprint

|                                                |                         |
| ---------------------------------------------- | ----------------------: |
| Total parameters                               |                   ~31 M |
| Decoder (trained in v1.1-a and in fine-tuning) |                  2.91 M |
| Frozen encoder                                 |     27.8 M (ConvNeXt-T) |
| Checkpoint / ONNX size                         |             123 MB each |
| CPU time per z19 tile, network                 |   96 ms (2 threads, M4) |
| CPU time per z19 tile, post                    | ~145 ms (`regular`, M4) |

The CPU times were measured with ONNX Runtime 1.28 on an Apple M4 with 2 threads and one window per tile (`sliding_stride` 256), on 10 dense Banepa
z19 tiles with ~47 buildings each. With `regular` outlines and one window per tile, a tile takes about 240 ms in total, against 182 ms for HOT
dinov3s-buildings. Post-processing time grows with the number of buildings and depends on the settings. The tables under
[Settings](#settings) give it for each setting. The fastest combination given there took about 35 ms of post-processing per
tile, measured on a loaded machine, so this figure is an upper bound. The inference pod requests 2 GiB of memory.

## Limitations

- **Speed**: post-processing is pure Python (NumPy, Shapely, OpenCV) and takes most of the time. See [Settings](#settings).
- **Resolution**: everything runs at z19. Sharper imagery is downsampled, so detail finer than ~30 cm is lost. Coarser imagery
  is upsampled, which cannot add detail that the imagery lacks.
- **Imagery**: RGB only. SAR, multispectral and grayscale imagery are out of range.
- **Shapes**: walls are squared to one direction, and round huts become an ellipse or a circle. Other shapes, such as curved
  walls, are approximated.
- **Frozen encoder**: fine-tuning changes only the decoder, so it cannot adapt the encoder's features to new imagery.
- **Labels**: the OSM labels are cleaned but imperfect. Buildings that mappers often skip, such as sheds and buildings under
  trees, are found less reliably.

## Citation

- Siméoni et al., _DINOv3_, 2025. [arXiv:2508.10104](https://arxiv.org/abs/2508.10104)
- LundAI Society, _dinov3-convnext-buildings_ (decoder v1.1-a), published by HOT.
  [huggingface.co/hotosm/dinov3-convnext-buidlings](https://huggingface.co/hotosm/dinov3-convnext-buidlings/tree/91a43f8eee9c5c0932b84af14add0633e56ec308)

## License

The code and decoder weights are under Apache-2.0. The checkpoint and ONNX model also include the DINOv3 ConvNeXt-T encoder
weights, which are under Meta's [DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license/). Users
must follow both. The STAC item declares the license as `other`, with links to both licenses. The training data,
hot-dataset v1.1, is under CC-BY-4.0.
