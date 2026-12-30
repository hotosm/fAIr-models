# ltdetr-pothole

Finds potholes on roads in nadir drone orthophotos and returns one axis-aligned box polygon per pothole. It is meant for mapping road surface damage from drone surveys, as a first pass for mappers to review. It needs imagery of about 2 cm per pixel, which drone surveys give and satellite imagery does not. The model was trained on drone orthophotos of road corridors in Gandaki Province, Nepal.

## Architecture

LT-DETR from [LightlyTrain](https://github.com/lightly-ai/lightly-train) 0.18.2: a DINOv3 ConvNeXt-Tiny backbone, kept frozen, with an RT-DETRv2 decoder that proposes 300 boxes per window. Training, inference and ONNX export come from the [pothole-detr](https://github.com/Ashmeeradahal/pothole-detr) package; this directory connects them to fAIr.

The model reads one input, `image`, the RGB chips (dataset asset `chips`). Prediction mosaics the chips of an area, resamples the mosaic to 2 cm per pixel (chips in EPSG:4326 are warped to Web Mercator first, and Web Mercator is corrected for latitude), and slides a 1024 px window with a 768 px stride over it. Pixel values are scaled to 0 to 1 without mean and standard deviation normalisation. The ONNX model takes `images` of shape `[batch, 3, 1024, 1024]` and returns `logits` `[batch, 300, 1]` and `boxes` `[batch, 300, 4]`, the boxes as normalised centre x, centre y, width and height. A box is kept by the one window whose central part holds its centre, so a pothole in the overlap of two windows comes back once. The output is a GeoJSON `FeatureCollection` of box polygons in EPSG:4326 with `class` (1, pothole) and `confidence`, the sigmoid of the box's logit.

## Pretrained source

The backbone is Meta's DINOv3 ConvNeXt-Tiny, pretrained on the LVD-1689M web images, and the decoder starts from LightlyTrain's COCO checkpoint `dinov3/convnext-tiny-ltdetr-coco`. The decoder was then trained on the pothole class of [Road surface damage in Nepal](https://huggingface.co/datasets/ashmeera/roadsurfacenepal) at revision `d9cf03f7f38079d24c16a93111880c152d05226b`: drone orthophotos from OpenAerialMap of roads in Baglung, Kaski and Myagdi districts, cut into 2048 px chips at 1 cm per pixel and resized to 1024 px for training. The dataset, labels and imagery are CC BY 4.0.

The orthophotos are split into five road groups. These weights trained on three of them (Kanthekhola, Kudule and Baglung, Pokhara), kept the epoch with the best mAP at IoU 0.25 on a fourth (Bihukot), and were tested on the fifth (Tatopani and the Pokhara Baglung Highway). The `splits` asset maps the three splits.

## Training on fAIr

A dataset for this model carries `chips` and polygon labels of the class `pothole`; each label becomes its axis-aligned bounding box. `split_dataset` groups chips into 8 x 8 tile blocks by their `OAM-x-y-z` names, leaves out the blocks that touch no label, takes the labelled blocks nearest one drawn at random with `split_seed` as one validation stretch, and gives the rest to train except the blocks bordering validation, so the two never share an edge. `train_model` mosaics each block at 2 cm, cuts it into 1024 px windows and fine-tunes the decoder with the backbone frozen and an effective batch of 32 windows, so `batch_size` has to divide 32. The fine-tuned weights are blended halfway back towards the base checkpoint, following WiSE-FT ([Wortsman et al. 2022](https://arxiv.org/abs/2109.01903)), and `train_model` returns the base checkpoint unless the blend scores a higher validation F2. The defaults are in the item's `fair:hyperparameters_spec`. A fine-tuned model's scores are measured on its validation blocks at the threshold with the best F2 there, so they read higher than a test score would.

## Accuracy

Scores on the test group, which was kept out of training and of epoch selection. Boxes match one to one at IoU 0.25 (COCO evaluation), and the confidence threshold, 0.307, is the one with the best F2 on the validation group.

| Split                                    | Chips | F2    | Precision | Recall | mAP at IoU 0.25 |
| ---------------------------------------- | ----- | ----- | --------- | ------ | --------------- |
| Test (Tatopani, Pokhara Baglung Highway) | 380   | 0.705 | 0.608     | 0.734  | 0.731           |

Across all five road groups, each tested once by a model trained without it, the mean F2 is 0.652 (0.621 to 0.705) and the mean mAP at IoU 0.25 is 0.668. The chips overlap by half, so a pothole can be counted in more than one chip. `pothole-detr train` reproduces the five-fold scores; GPU training is not bit-exact, so a rerun lands close to them but not exactly on them.

The threshold that suits a road differs: across the five groups the validation thresholds range from 0.22 to 0.35.

## Limitations

The model needs imagery close to 2 cm per pixel. Coarser imagery is enlarged before detection and holds less detail than the training chips. It was checked at zoom 22 only, about 3.3 cm per pixel at 28 degrees north. Chips coarser than 5.6 cm per pixel, the coarsest imagery in the training data, stop training and prediction with an error; at 28 degrees north that is zoom 21 and below.

Manholes and drain covers can look like potholes from above and can be detected as potholes.

The training data covers a few roads in Gandaki Province, Nepal, on sealed and gravel surfaces. Expect lower accuracy on other road surfaces, other regions and other cameras.

With few labels a fine-tune may not beat the base model; training then returns the base checkpoint.

## Usage

`just try ltdetr_pothole` runs the model in a local fAIr: it registers the base model, fine-tunes it on the item's fine-tune example and publishes the local model for try-now. To fine-tune on another road, pass a GeoJSON of pothole polygons with `--labels` and the OpenAerialMap tile URL of its orthophoto with `--imagery`. [Trying a model in fAIr](https://hotosm.github.io/fAIr-models/contributing/model/#trying-a-model-in-fair) lists what it needs. When it finishes, open http://localhost:8000/try-fair, switch to Advanced mode and pick the base or the fine-tuned model. `confidence_threshold` drops boxes below that confidence.

## Citation

```bibtex
@misc{dahal_2026_roadsurfacenepal,
  title     = {Road surface damage in Nepal},
  author    = {Dahal, Ashmeera},
  year      = {2026},
  publisher = {Hugging Face},
  url       = {https://huggingface.co/datasets/ashmeera/roadsurfacenepal}
}

@article{simeoni2025dinov3,
  title   = {DINOv3},
  author  = {Sim{\'e}oni, Oriane and Vo, Huy V. and Seitzer, Maximilian and Baldassarre, Federico and Oquab, Maxime and others},
  journal = {arXiv preprint arXiv:2508.10104},
  year    = {2025}
}
```

## License

The pipeline code is AGPL-3.0-only. The checkpoint and the ONNX model are released under AGPL-3.0, and they contain Meta's DINOv3 ConvNeXt-Tiny weights under the [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md). The STAC item declares `other` with links to both licences, and local models fine-tuned from it inherit both links. The training data is CC BY 4.0.
