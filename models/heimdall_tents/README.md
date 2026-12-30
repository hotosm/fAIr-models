# Heimdall Research tent segmentation

Heimdall segments visible tent fabric in overhead RGB imagery. It gives mappers candidate outlines to inspect against the source image. A connected roof can cover several tents. A vehicle, awning or rigid roof can also produce a detection. Do not use the polygons to infer occupancy, population or shelter needs.

## Use with fAIr

On a configured local fAIr stack with access to the checkpoint and ONNX assets declared in [the model item](stac-item.json), run these commands from the repository root.

```sh
just build heimdall_tents
just example heimdall_tents
just test-serve heimdall_tents
```

The first command builds the runtime. The example exercises registration, fine-tuning, promotion and prediction on a packed sample. The last command checks the registered inference service. Inspect the polygons on imagery, especially near chip edges and in dense rows.

## Architecture and prediction

A ResNet18 U-Net trained from scratch and a segmentation head on a frozen DINOv2 Small encoder each predict a tent probability per pixel. The base model averages the two probabilities. The DINOv2 branch adds five pixels of reflection padding on each side and crops the restored output to the original extent.

The ONNX model takes one 256 × 256 RGB chip. Divide unsigned 8-bit values by 255, subtract the RGB means `[0.485, 0.456, 0.406]` and divide by `[0.229, 0.224, 0.225]`. Supply float32 in channel-first order with shape `[1, 3, 256, 256]`. The output contains log probabilities for background and tent, in that order, with shape `[1, 2, 256, 256]`. Apply softmax over channels to recover probabilities.

The fAIr service uses CPU ONNX Runtime. At its defaults it groups pixels with tent probability ≥ 0.50 using four-way connectivity, drops components smaller than 50 pixels and returns WGS84 GeoJSON. Each feature has `class` 1 and a `confidence` equal to the mean tent probability over the component. The 50-pixel filter applies to polygons. Small tents may disappear at coarser resolutions.

## Training data

The base model used 44 supervised chips from six scenes in Haiti, Indonesia and Malawi. Four chips from Hatay, Türkiye, informed development. Training imagery comes from OpenAerialMap contributors under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The training pairs and development masks are excluded from this distribution.

Meta pretrained [DINOv2 Small](https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056) on LVD-142M. This is the encoder pretraining source. Apache-2.0 covers the encoder weights. The project has not established a single license for the underlying corpus or ruled out geographic overlap with pretraining.

[Split regions](splits.geojson) generalize locations to 10-degree cells for privacy. Only small parts of those cells were sampled. The model item's world extent describes the coordinate domain. A global evaluation would require additional evidence.

## Fine-tuning

Every training target uses `1` for tent fabric, `0` for known background and `255` for unknown. Exclude unknown pixels from the loss and metric denominators. Keep complete objects and their identifiers when preparing polygon references.

### Packed software example

The [Zeeburg sample](sample/stac-item.json) contains a 5 × 5 mosaic at zoom 20. Of 25 chips, only two contain supervision. W1 is in the 15 western training chips. E1 is in the five eastern validation chips. Five intervening chips form a fully ignored buffer. Across the mosaic, 876 pixels are tent, 3,769 are known background and 1,633,755 are unknown.

The owner reviewed the two AI-assisted outlines and their marked surroundings on the original imagery. That review does not cover the complete mosaic or its WebP encoding. Both examples have been used in development. Use this sample to exercise the software only.

### Registered datasets

Provide 256 × 256 uint8 RGB chips at one XYZ zoom in EPSG:4326 or EPSG:3857. Supply WGS84 polygons with `class` set to `tent` or an explicit class map. Record the source, imagery and label permissions and area of review in the catalog.

Leave `licensed_complete_grid` false for partial coverage. Set it to true only for a registered dataset with permission to train and exhaustive tent labels on every valid pixel of every downloaded chip, including its margins. In that mode the loader treats all other valid pixels as background. Invalid pixels remain unknown. Neither demonstration area has exhaustive coverage.

The spatial split leaves at least one full line of tiles between training and validation. Both active sides require tent and background pixels. The loader checks for objects crossing splits and duplicate imagery on opposing sides. Check site and event separation separately. The training budget is at most 200 chip visits across all epochs.

### Checkpoint selection and evaluation

For the packed sample and registered complete grids, only the DINOv2 segmentation head updates. The validation loss averages each supervised chip's cross-entropy plus foreground soft Dice loss with smoothing 1. The base is epoch zero. Each subsequent epoch replaces the current choice only on a strictly lower loss. If none improves on the base, the original checkpoint bytes are returned.

The evaluation step logs base and selected pixel IoU, Dice and recall on the test split when supplied, otherwise on validation. Reusing validation for selection limits what its score establishes. Polygon scoring needs complete, uniquely identified references and matching coverage evidence. When that evidence is unavailable, a missing object score means the evaluator abstained.

Promotion requires all three pixel metrics for both models. The linked example also requires eligible tent instances and logs paired polygon precision, recall and F1. These additional keys are defined in `heimdall:conditional_metrics` because the same base item covers semantic-only datasets. The Accuracy panel may show only the mandatory metrics. Use the evaluation logs for the full polygon comparison.

### Linked fine-tuning example

[De Grift, Nijmegen](finetune-example.json) uses [tent polygons](finetune-labels.geojson) with `class` set to `tent`. The [coverage profile](finetune-profile.json) binds the eight zoom-20 tiles, delivered images, reviewed areas, ignore masks and split. Use the packed sample unchanged. To reproduce the linked example, run `just try heimdall_tents` on a configured fAIr stack using the default settings. The linked data must match the published profile, including delivery encoding and georeferencing. A mismatch stops the run. The registered complete-grid option remains off for this example.

The linked method freezes both branches. A 1,873-parameter correction uses normalized RGB and both probability maps at the original resolution. The training procedure gives equal weight to each tent region and the vehicle region. AdamW takes 24 updates at a learning rate of 0.003 with seed 42. The original development comparison selected this endpoint by a strict increase in pooled polygon F1. Subsequent runs reproduce that fixed endpoint and report the observed scores, including any regression. They do not choose a checkpoint from the western block again. The base checkpoint and ONNX files remain the starting model.

The original delivery used Rasterio 1.4.4. A second delivery from a macOS arm64 replay, recorded in [finetune-delivery-150.json](finetune-delivery-150.json), uses the same PDOK source JPEGs georeferenced with Rasterio 1.5.0 / GDAL 3.12.1, then read locally with the training image’s pinned Rasterio 1.4.4. The recompressed JPEGs and decoded RGB values differ. The model accepts only an entire recognized set of eight files with the original sidecars, geometry, coverage, masks and split. The second set adds its manifest digest to the split and training provenance. The Nijmegen scores below describe only the original delivery. Any evaluation on the second delivery must be reported separately.

For this linked example, training exports ONNX once and verifies logits and threshold decisions on a fitting chip before opening the comparison chips. The checkpoint carries that exact graph as a byte tensor, adding about 132 MiB. The export worker verifies the training record, model state and ONNX digest before returning those bytes. It rejects missing or changed artifacts. Re-exporting a legacy linked checkpoint without the sealed graph is unsupported. The base and ordinary head-training paths keep their existing exporter.

## Accuracy and limitations

The adapted model matched 9 of 12 tents at an independent site in Biddinghuizen, compared with 6 for the base. These local comparisons measure segmentation quality. They do not establish that an end-to-end fAIr deployment has reproduced the results.

The primary measure was pooled polygon F1. Both models used a tent probability threshold of 0.50 inclusive, four-way connectivity and a minimum of 50 pixels per polygon. Polymetrics 0.2.2 matched polygons one-to-one within each chip at IoU ≥ 0.50 in EPSG:3857. The evaluation excluded entire predictions touching a chip edge or unknown area. All reference tents were eligible. Pixel metrics used only known pixels before the polygon size filter.

| Local development · Nijmegen | Base | Adapted |
| --- | ---: | ---: |
| **Polygon F1** | **44.44%** | **66.67%** |
| Polygon precision | 50.00% | 75.00% |
| Polygon recall | 40.00% | 60.00% |
| True positives / false positives / misses | 2 / 2 / 3 | 3 / 1 / 2 |
| Excluded / total predictions | 11 / 15 | 18 / 22 |
| Pixel IoU | 76.00% | 84.82% |
| Pixel Dice | 86.36% | 91.78% |
| Pixel recall | 82.18% | 89.58% |
| Pixel TP / FP / FN / TN | 7,614 / 754 / 1,651 / 16,153 | 8,300 / 521 / 965 / 16,386 |

Nijmegen supplied 14 training tents and a vehicle control on four eastern tiles. Two fully ignored tiles separated them from five western tents. The five were held out of fitting and used to select the checkpoint. Both arms used the same georeferenced, JPEG-recompressed RGB imagery. The local comparison covered 26,172 known pixels and excluded 104,900 unknown pixels.

| Independent evaluation · Biddinghuizen | Base | Adapted |
| --- | ---: | ---: |
| **Polygon F1** | **57.14%** | **75.00%** |
| Polygon precision | 66.67% | 75.00% |
| Polygon recall | 50.00% | 75.00% |
| True positives / false positives / misses | 6 / 3 / 6 | 9 / 3 / 3 |
| Excluded / total predictions | 40 / 49 | 59 / 71 |
| Mean IoU of matched polygons | 69.01% | 66.61% |
| Pixel IoU | 59.64% | 61.67% |
| Pixel Dice | 74.72% | 76.29% |
| Pixel recall | 69.97% | 73.36% |
| Pixel TP / FP / FN / TN | 13,490 / 3,337 / 5,791 / 69,377 | 14,145 / 3,655 / 5,136 / 69,059 |

At Biddinghuizen the two fixed ONNX models ran once on the same five original-grid chips. All 12 tents were eligible. The site played no role in fitting or checkpoint choice. The adapted model matched three more tents and produced 318 more false-positive pixels. Both models detected a tent on the vehicle-only chip. Mean overlap fell across the different sets of matched objects. The comparison covered 91,995 known pixels and excluded 235,685 unknown pixels.

**Most predicted polygons were excluded at both sites.** Precision applies only to the remaining predictions. Excluded predictions may include errors. One independent site with 12 tents provides limited evidence about other locations, resolutions or shelter types.

### Dutch imagery and annotation rights

© Samenwerkingsverband Beeldmateriaal via PDOK, [2024_orthoHR](https://www.pdok.nl/-/nu-hoge-resolutie-luchtfoto-2024-bij-pdok), [beeldmateriaal.nl](https://www.beeldmateriaal.nl/dataroom), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Source tiles were cropped, georeferenced and annotated. Nijmegen delivery recompressed the JPEGs. Biddinghuizen retained the original decoded RGB values.

Heimdall Research used AI-assisted tracing. The project owner verified the 31 visible outlines and the remaining tent-free portions of 16 marked areas, including three vehicle controls, on the corrected source images. The review excludes unmarked pixels and does not extend to the recompressed images. The linked example includes only Nijmegen G01–G19 and their marked areas, including G-N1. The additional parking control G-N2 and Biddinghuizen references are excluded. Heimdall Research licenses the specified outlines and reviewed-area masks under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) to the extent of rights it controls.

### Base model on a retail display

The original ONNX model was evaluated on one 256 × 256 Bavarian DOP20 crop from 2025 at 0.20 m per pixel. The crop was outside supervised fitting and model selection. The project owner attested to review of the AI-assisted reference after evaluation. The scene contains display tents. It provides little evidence about emergency sites or other image resolutions.

At a tent probability threshold of 0.50, 35,359 known pixels gave **61.77% IoU, 76.36% Dice and 87.62% recall**. All 14 annotated shapes contributed. Of the known pixels, 3,092 were true positives, 1,477 false positives, 437 false negatives and 30,353 true negatives. The other 30,177 pixels were ignored.

**Primary polygon F1 was 0%.** The primary rule excluded whole objects touching unknown pixels. It excluded 13 of 14 references and 14 of 16 predictions. Neither remaining prediction matched the sole eligible reference. This example illustrates how merging nearby tents can undermine object counts even when much of the fabric is detected.

| Ignore rule | References | Predictions | TP | FP | FN | Precision | Recall | F1 | Mean IoU of matches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Primary, any contact | 1 | 2 | 0 | 2 | 1 | 0% | 0% | 0% | Undefined |
| Sensitivity, overlap above 10⁻⁸ m² | 14 | 3 | 1 | 2 | 13 | 33.33% | 7.14% | 11.76% | 56.59% |

Both rules exclude whole objects touching the image edge. Matching used one-to-one Hungarian assignment in polymetrics 0.2.2 at IoU ≥ 0.50 in EPSG:3857. The sensitivity analysis changes only the ignore rule.

See [the base evaluation record](evaluation.json) for the retail results.

## Licenses and attribution

The integration uses [AGPL-3.0-only](LICENSE). The model item specifies [Apache-2.0](LICENSE-Apache-2.0.txt) for the model files. The two Zeeburg annotations and their marked areas have a separate CC BY 4.0 grant limited to rights the contributor controls. Zeeburg imagery was mosaicked and WebP-encoded. Retain the credits and indicate changes. See [NOTICE](NOTICE) and [dependencies](DEPENDENCIES.md).

## Citation

Oquab et al. (2023), [DINOv2: Learning Robust Visual Features without Supervision](https://arxiv.org/abs/2304.07193), section 3.

```bibtex
@misc{oquab2023dinov2,
  author = {Oquab, Maxime and others},
  title = {{DINOv2}: Learning Robust Visual Features without Supervision},
  year = {2023},
  eprint = {2304.07193},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = {https://arxiv.org/abs/2304.07193}
}
```
