# FloodLens — RGB water segmentation

FloodLens maps visible surface water in high-resolution RGB imagery. Humanitarian mappers can use its predictions to identify areas for review after a flood. The water class includes permanent water and new inundation. Compare predictions with a pre-event reference to identify potential flooding.

FloodLens was developed using sub-metre RGB satellite imagery from the Maxar Open Data Program, covering 13 disaster events across multiple geographical regions between 2022 and 2025. An **event** refers to a distinct disaster occurrence, such as a flood, hurricane, cyclone or typhoon, associated with a specific geographical area and time period. One source imagery tile was selected per event, from which water and non-water areas were manually annotated.

The resulting dataset comprised 34,825 image–label pairs of 256 × 256 pixels. The dataset was partitioned by event, with **nine events used for training, two for validation and two for independent testing**. Training was used to learn model parameters, validation to select the best-performing checkpoint, and independent testing to assess performance on previously unseen events. This event-based partitioning reduces spatial data leakage and supports an assessment of the model's ability to generalise across different geographical and environmental conditions.

**FloodLens v1.0.0** · U-Net with ResNet34 · Checkpoint `M1_S2`, epoch 27

**[Download the model weights](https://huggingface.co/cearthintelligence/FloodLens)** · [ONNX for inference](https://huggingface.co/cearthintelligence/FloodLens/resolve/8aa0a637cb85ec12c6ed58a48d10014e7af5591b/floodlens.onnx) and [PyTorch for fine-tuning](https://huggingface.co/cearthintelligence/FloodLens/resolve/8aa0a637cb85ec12c6ed58a48d10014e7af5591b/floodlens.pth). The [export report](docs/export_report.json) lists their SHA-256 checksums.

[Usage guide](docs/USAGE.md) · [Dataset register](docs/DATA_REGISTER.md) · [Melissa experiment](docs/melissa/README.md) · [Local fAIr integration](docs/LOCAL_INTEGRATION.md)

## Evaluation at a glance

Water intersection over union (IoU) measures the overlap between predicted and reference water, divided by their union. All scores below use annotated pixels only.

|Evaluation|Water IoU|What the score measures|
|-|-:|-|
|Independent test|**96.43%**|Equal average across Spain and Cyclone Emnati|
|Leave-one-event-out evaluation|**82.39%**|Equal average across nine held-out training events|
|Independent test chips with both classes labelled|**73.94%**|Pooled score on eight chips, all from Cyclone Emnati|

**Boundary coverage is limited.** Only eight of 2,625 independent test chips contain both labelled classes. Review shorelines, canals and other uncertain areas against the source imagery.

## Running FloodLens

From the repository root, use a dedicated Python 3.13 environment and install the inference dependencies below. Place the release ONNX file in `weights/` and georeferenced 256 × 256 RGB uint8 GeoTIFFs with the `.tif` extension in `local_area/chips/`.

```bash
python -m pip install numpy==2.5.5 rasterio==1.4.3 onnxruntime==1.28.0
python -m models.floodlens.infer --model weights/floodlens.onnx --images local_area/chips --out predictions
```

The local CPU wrapper writes aligned GeoTIFFs to `predictions/masks/` and WGS84 water polygons to `predictions/water.geojson`. Each chip is processed separately. Dissolve adjoining polygons if a single water body crosses chip boundaries. Polygon confidence is the mean water softmax score over the polygon. It has not been calibrated as a probability.

|Example|Purpose|Inputs|
|-|-|-|
|[Hurricane Ian](sample/stac-item.json)|Check inference and data handling at a training location|Sample imagery and revised vector labels in `sample/`|
|[Hurricane Melissa](finetune-example.json)|Demonstrate local adaptation at a validation location|64 RGB XYZ tiles on [Hugging Face](https://huggingface.co/datasets/cearthintelligence/FloodLens-Examples/tree/60725ef988439a69a6a2f29d219995ec17142a96/melissa/19) and [31 reviewed polygons](melissa-labels.geojson)|

The [25 Ian preview tiles](https://huggingface.co/datasets/cearthintelligence/FloodLens-Examples/tree/60725ef988439a69a6a2f29d219995ec17142a96/preview/19) and [64 Melissa fine-tuning tiles](https://huggingface.co/datasets/cearthintelligence/FloodLens-Examples/tree/60725ef988439a69a6a2f29d219995ec17142a96/melissa/19) are hosted on Hugging Face. Imagery © Maxar Technologies, [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). C-Earth Intelligence cropped, reprojected and tiled the imagery.

Neither example is an independent test of the base model. The Melissa PNGs encode location through their XYZ paths. The separate Melissa adaptation experiment reconstructed their EPSG:3857 bounds and wrote georeferenced GeoTIFFs without further resampling.

## Architecture and preprocessing

The U-Net uses an ImageNet-initialised ResNet34 encoder, skip connections and a two-class decoder. The source imagery has a 0.305176 m grid spacing. Resampling for the XYZ examples changes the grid spacing. Preprocessing divides RGB values by 255 and normalises each channel using ImageNet means (0.485, 0.456, 0.406) and standard deviations (0.229, 0.224, 0.225). The network returns two logits per pixel. The reported base-model pixel evaluations use argmax.

|Meaning|Original exported label|Training target|
|-|-:|-:|
|Water|1|1|
|Non-water|2|0|
|Unlabelled|0|255, ignored|

The output raster uses 1 for water, 0 for non-water and 255 for invalid input pixels. Training and evaluation exclude unlabelled pixels. In particular, an unlabelled area is not evidence of dry land.

## Training and model selection

The team digitised water and non-water polygons on Maxar Open Data imagery from 13 events. Of 34,912 exported chip pairs, 87 contained no labelled pixels. The remaining 34,825 pairs were split by event. See the [event footprints](splits.geojson).

|Split|Events|Chips|Role|
|-|-:|-:|-|
|Training|9|23,805|Fit model weights|
|Validation|2|8,395|Select checkpoints using Hurricane Melissa and Pakistan|
|Locked test|2|2,625|Evaluate the selected model on Spain and Cyclone Emnati|

Training included 12,660 chips labelled only as non-water, 10,755 labelled only as water and 390 containing both labels. A chip may contain additional features outside annotated areas. The [dataset register](docs/DATA_REGISTER.md) identifies the source imagery and annotation method.

The team compared three sampling strategies. S1 shuffled uniformly without replacement. S2 sampled with replacement, drawing 90% with equal event weighting and 10% uniformly from mixed-labelled chips. S3 distributed the mixed-chip component equally across events with mixed labels.

The selected U-Net used S2 and an ImageNet encoder supplied through `segmentation_models_pytorch`. Training used AdamW with encoder learning rate 0.0001, decoder learning rate 0.0005, weight decay 0.0001, batch size 16 and gradient clipping at 1. The loss weighted cross-entropy and symmetric Dice equally. Augmentations included rotations, flips, brightness and contrast changes. Training used mixed precision and evaluation used FP32.

The team selected epoch 27 using mean water IoU across the two validation events. Neither event supplied gradient updates during base training. [Validation results](docs/base_validation_report.json) were 96.684% event-average water IoU and 89.242% mean water IoU on mixed-labelled chips across events.

## Independent test

The selected checkpoint was evaluated once without test-based tuning. Spain contributed 752 chips and Cyclone Emnati contributed 1,873. Annotations covered 59,363,298 pixels, or 34.51% of test-chip pixels. The event average gives each event equal weight. Pooled metrics combine pixel counts across events, so Emnati contributes most of the reference water pixels.

|Metric|Spain|Cyclone Emnati|Event average|Pooled|
|-|-:|-:|-:|-:|
|Water IoU|93.49%|99.37%|96.43%|98.98%|
|Non-water IoU|98.87%|98.78%|98.82%|98.82%|
|Mean IoU|96.18%|99.07%|97.63%|98.90%|
|Water F1|96.63%|99.68%|98.16%|99.49%|
|Water precision|99.96%|99.48%|99.72%|99.51%|
|Water recall|93.52%|99.89%|96.70%|99.47%|
|Accuracy|99.03%|99.58%|99.30%|99.45%|

The pooled counts were 31,778,132 true positives, 27,259,228 true negatives, 157,532 false positives and 168,406 false negatives. See the [test report](docs/independent_test_test_report.json), [subgroup metrics](docs/independent_test_event_and_subgroup_metrics.csv) and [confusion matrix](docs/independent_test_confusion_matrix.png).

### Water boundaries and polygons

Only eight test chips (0.30%) contained both labels. All came from Emnati. On these chips water IoU was 73.94%, non-water IoU 53.86%, water F1 85.02%, precision 73.95% and recall 99.99%. Three had water IoU below 35%, including one at 1.96%. Some false positives occurred on annotated agricultural or vegetated land.

A separate ONNX polygon check used the eight mixed chips plus 25 water-only and 25 non-water-only chips per event. Clipping predictions to labelled regions gave 93.99% area IoU across those 108 chips and 73.94% on mixed chips. The reference polygons came from raster masks. Overlapping chips can count the same ground more than once. These results cannot establish whole-scene shoreline accuracy or object matching.

### Runtime

On an NVIDIA RTX 4000 Ada, the evaluation took 5.88 seconds of synchronized forward computation and 64.37 seconds for the full pass at batch size 16 in FP32. Peak GPU allocation was about 497 MiB. The timing excludes model loading and figure generation.

## Performance across events

The team trained each architecture on eight of the nine training events and evaluated it on the remaining event, rotating through all nine. Each run started from ImageNet weights and used the same two validation events for checkpoint selection. The 27 runs used seed 42, BF16 training and FP32 evaluation. Spain and Emnati remained locked during selection.

|Metric, event-macro|U-Net|DeepLabV3+|SegFormer B2|
|-|-:|-:|-:|
|Water IoU|82.39%|79.46%|79.70%|
|Worst event IoU|61.89%|43.28%|49.73%|
|Event IoU SD|14.28%|20.29%|19.95%|
|Water F1|89.73%|87.18%|87.43%|
|Precision|94.56%|94.90%|95.42%|
|Recall|87.11%|83.43%|83.65%|
|Mixed-labelled chip IoU|74.24%|73.02%|70.87%|

U-Net had the highest mean and worst-event water IoU and the lowest variation across events. The release uses the checkpoint trained on all nine training events. See the [evaluation protocol](docs/loeo_protocol.json), [architecture comparison](docs/loeo_architecture_summary.csv) and [individual folds](docs/loeo_fold_summary.csv).

## Fine-tuning

For [local adaptation](docs/USAGE.md#3-fine-tune-locally-with-geojson-labels), supply georeferenced RGB chips and reviewed water and non-water polygons in GeoJSON. The command assigns whole chips to spatial groups. You can also define training, validation and optional test regions in GeoJSON. Run `--prepare-only` to inspect the split before training.

The fAIr adapter in `pipeline.py` accepts georeferenced chips and vector labels. Its default setting freezes the encoder and updates the decoder and head. Full fine-tuning uses one tenth of the decoder learning rate for the encoder. Both modes retain the original weights if validation water IoU never improves.

### Hurricane Melissa adaptation experiment

On the 64-tile Melissa example, freezing the encoder improved validation water IoU by 0.34 percentage points. Full fine-tuning improved it by 0.32 points. All three checkpoints produced the same confusion counts on the labelled local test pixels. The release retains the original `M1_S2` weights.

|Model|Selected epoch|Validation water IoU|Local test water IoU|
|-|-:|-:|-:|
|Original `M1_S2`|0|94.8644%|99.9994%|
|Frozen encoder|10|95.1999%|99.9994%|
|Full fine-tuning|1|95.1891%|99.9994%|

The default pipeline assigns 50 tiles to training and 14 to validation before filtering. For the experiment above, a separate local wrapper assigned whole 4 × 4 XYZ blocks to three subsets. It removed four polygons crossing subset boundaries and excluded 12 tiles with no remaining annotations. Of the 52 retained tiles, 37 were used for training, five for checkpoint selection and ten for local testing. Adjacent blocks had no separation buffer. Running the default split will produce a different evaluation.

Nine local test tiles had only water annotations. The [only tile with both labels](docs/melissa/finetune_visual_01.png) had 42,150 labelled non-water pixels and just two labelled water pixels. All three models missed those two pixels. The near-perfect pooled score tells us little about shoreline accuracy.

The experiment used a local wrapper with substitutes for orchestration and logging. See the [ten tile comparisons, split details and training records](docs/melissa/README.md). The [local fAIr integration check](docs/LOCAL_INTEGRATION.md) used a separate one-epoch run.

### Earlier adaptation experiment — Melissa and Pakistan

A separate experiment used 100 training, 64 validation and 200 evaluation chips per event in distinct blocks. These scores use different samples from the 64-tile example above. Both events informed base checkpoint selection, so these experiments measure adaptation within familiar events.

|Event|Base water IoU|Frozen encoder|Full fine-tuning|Full − base|
|-|-:|-:|-:|-:|
|Melissa|92.66%|92.66%|96.15%|+3.49 pp|
|Pakistan|97.31%|97.01%|97.20%|−0.11 pp|

For Melissa the frozen run retained the base weights. Full adaptation improved the overall water score, while IoU on its six mixed evaluation chips remained 96.35%. On Pakistan the base model had the highest overall IoU. Compare held-out results before adopting adapted weights.

## Local fAIr integration

On 25 December 2026, the team registered the base model, built the Melissa dataset, ran one epoch of fine-tuning with batch size 2 and published the resulting model to a local STAC catalogue. Both ONNX models returned GeoJSON through `POST /predict` for the same 64 tiles at zoom 19 and a confidence threshold of 0.50.

On the 14 validation tiles, water IoU increased from 98.0960% to 98.1489% (+0.0529 percentage points) and water F1 rose from 99.0389% to 99.0658%. This run used 50 training tiles and selected the checkpoint on the same validation split. Four reviewed polygons span the split boundary. See the [paired scores and limitations](docs/LOCAL_INTEGRATION.md#validation-results).

![Melissa RGB imagery and reviewed labels above the base and fine-tuned water predictions](docs/melissa_comparison.png)

*Hurricane Melissa, Jamaica, 2 November 2025. Blue indicates water. Yellow indicates reviewed non-water. Unshaded areas in the reference panel are unlabelled. The base model returned 44 features and the fine-tuned model returned 38. Polygon counts can change as features split or merge. This comparison reuses the fine-tuning area and cannot establish an accuracy gain.*

The test used staged metadata, locally served weights, a Docker logging workaround and a local PROJJSON schema cache. The pinned base model appeared in API results under `other`. The Try fAIr picker did not offer that category, so interactive prediction remains unverified. See the [integration record](docs/LOCAL_INTEGRATION.md) for test conditions and outstanding checks.

## Hurricane Ian inference example

![Hurricane Ian RGB imagery, reviewed annotations, predicted water and agreement on labelled pixels](docs/ian_comparison.png)

*Hurricane Ian, Florida, 30 September 2022. Local ONNX inference on 25 contiguous chips from a training event. The agreement panel excludes unlabelled pixels.*

FloodLens delineated several channels but missed part of the narrow, dark canal near the right side of the image. Some roadside surfaces were classified as water. Shifting the chip grid changed some predictions, but the central gap persisted. Inspect narrow channels across chip boundaries before treating a break in predicted water as a real interruption.

## Limitations

Only 390 of the 23,805 training chips contain both annotated classes. In leave-one-event-out evaluation, U-Net scored zero water IoU on 99 of those 390 chips. It missed substantial areas of water in Brazil and Texas and overpredicted water in Libya. Mixed-chip performance was also poor in South Africa.

Inspect turbid water, shadows, vegetation and ambiguous boundaries carefully. RGB imagery cannot reliably show water under opaque clouds, vegetation or structures. Performance at other resolutions and under different sensor conditions remains uncertain. Use the output as a mapping aid and verify any operational flood boundary independently.

## Model files and export checks

|File|Role|Measurement|
|-|-|-|
|`floodlens.pth`|M1_S2 PyTorch state dictionary for fine-tuning|24,436,514 PyTorch parameters|
|`floodlens.onnx`|Inference graph, opset 18|24,427,010 floating-point initializer elements|

The counts use different conventions. The ONNX estimate for one 256 × 256 RGB input is 15,672,606,720 floating-point operations, counting two operations per multiply–accumulate. The [export report](docs/export_report.json) lists file sizes, SHA-256 checksums and software versions. The PyTorch checksum matches the checkpoint in the independent test report.

PyTorch and ONNX Runtime returned identical class predictions on deterministic FP32 CPU inputs at batch sizes 1 and 4. The maximum absolute logit difference was 0.00001717. A [separate real-image comparison](docs/real_image_onnx_parity.csv) also reported identical class predictions across 27 samples, three per training event, with a maximum absolute difference of 0.00001955. That CSV does not record the model hashes. Agreement between formats measures export consistency.



## Credits and licensing

C-Earth Intelligence Sdn. Bhd. developed FloodLens for the Humanitarian OpenStreetMap Team (HOT) fAIr initiative.

- **Imagery and figures.** Both examples use imagery © Maxar Technologies from the [Maxar Open Data Program](https://registry.opendata.aws/maxar-open-data/) under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The team cropped, reprojected and tiled the imagery and added annotation and prediction overlays. See the [source register](docs/DATA_REGISTER.md) for acquisition dates and catalogue links.
- **Model weights.** C-Earth Intelligence Sdn. Bhd. releases the ONNX and PyTorch weights under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Code.** See the host repository licence.

Suggested attribution for the weights — FloodLens v1.0.0 (M1_S2), C-Earth Intelligence Sdn. Bhd., [Hugging Face](https://huggingface.co/cearthintelligence/FloodLens), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

### Architecture references

* Ronneberger, Fischer and Brox (2015). [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597).
* He, Zhang, Ren and Sun (2016). [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385).
