# dinov3s-buildings (archived)

Building footprint segmentation for very high resolution RGB aerial imagery. A frozen DINOv3-ViT-S/16 encoder feeds a UperNet decoder.

## Summary

| Field    | Value                                                                                                                                                                  |
| -------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Task     | Building footprint extraction                                                                                                                                          |
| Input    | 3-band RGB GeoTIFF chips, about 30 cm per pixel                                                                                                                        |
| Output   | GeoJSON `FeatureCollection` of `Polygon` features in EPSG:4326, each with `class` and `confidence`                                                                     |
| Training | [hotosm/vhr-building-segmentation](https://huggingface.co/datasets/hotosm/vhr-building-segmentation), about 37k of its 57,890 training chips after dropping empty ones |
| Size     | 51 M parameters, 220 MB ONNX                                                                                                                                           |
| License  | DINOv3 License                                                                                                                                                         |

## Prediction

The inference container exposes `POST /predict`:

```text
{
  "model_uri": "https://huggingface.co/kshitijrajsharma/dinov3-hot-buildings/resolve/main/dinov3s_buildings.onnx",
  "imagery": {"image": "https://tiles.openaerialmap.org/.../{z}/{x}/{y}"},
  "bbox": [west, south, east, north],
  "zoom": 19,
  "params": {"confidence_threshold": 0.4371}
}
```

It fetches the tiles for the bbox and runs sliding-window inference over 256 x 256 windows. `confidence` is the mean building probability over the polygon.

| Parameter                   | Default | Meaning                                                                    |
| --------------------------- | ------: | -------------------------------------------------------------------------- |
| `confidence_threshold`      |  0.4371 | Mask probability at or above which a pixel counts as building              |
| `simplify_m`                |  0.9626 | Douglas-Peucker tolerance in metres (EPSG:3857)                            |
| `regularize_area_threshold` |  0.4949 | Minimum polygon area over its minimum bounding rectangle area for squaring |
| `regularize_overlap_tol_m2` |  3.9251 | Maximum overlap with neighbours allowed when squaring a polygon            |
| `min_area_m2`               |  2.6465 | Polygons below this area are dropped                                       |
| `seed_min_distance`         |       6 | Minimum pixel distance between watershed seeds                             |

Other parameters and their ranges are in `fair:hyperparameters_spec` in `stac-item.json`. The defaults come from an Optuna search over the training dataset (`dinov3_hot.tune`), scored with [polymetrics](https://github.com/kshitijrajsharma/polymetrics).

## Architecture

| Component      | Detail                                                                                                                        |
| -------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| Encoder        | DINOv3-ViT-S/16 ([arXiv:2508.10104](https://arxiv.org/abs/2508.10104)), LVD1689M, frozen; features from blocks 2, 5, 8 and 11 |
| Neck           | terratorch `LearnedInterpolateToPyramidal`, a 4-level feature pyramid                                                         |
| Decoder        | terratorch `UperNetDecoder`, 512 channels                                                                                     |
| Main head      | 1 x 1 convolution to mask, boundary and signed-distance channels                                                              |
| Auxiliary head | FCN head on block 2, used in training only and dropped from the ONNX                                                          |

## Training

The decoder and heads were trained on hotosm/vhr-building-segmentation with the encoder frozen. The loss combines BCE and Dice on the mask, BCE on a 2-pixel boundary band and Huber on the signed distance map. The recipe is in [dinov3-hot-ablation](https://github.com/kshitijrajsharma/dinov3-hot-ablation).

## Fine-tuning on fAIr

`train_model` fine-tunes the decoder and heads on RGB chips and a GeoJSON of building polygons, with the encoder frozen. If the fine-tune does not beat the pretrained decoder, the pretrained checkpoint is kept. Defaults: 15 epochs, learning rate 5e-5, weight decay 0.01.

`split_dataset` groups chips named `OAM-{x}-{y}-{z}.tif` into blocks of 4 x 4 tiles and assigns whole blocks to train or val. Other names fall back to a seeded random split.

After training, `tune_postprocess` runs a 30-trial Optuna search over the prediction parameters on the val chips.

## Evaluation

| Test set                                                             | Pixel IoU | Instance precision | Instance recall | Instance F1 |
| -------------------------------------------------------------------- | --------: | -----------------: | --------------: | ----------: |
| hotosm/vhr-building-segmentation test split, 7236 chips              |     0.428 |              0.154 |           0.300 |       0.204 |
| Banepa, Nepal, base model, 2720 OSM buildings                        |     0.495 |              0.354 |           0.261 |       0.300 |
| Banepa after fine-tuning on 102 chips, 15 epochs, learning rate 1e-4 |     0.604 |              0.394 |           0.295 |       0.337 |

A predicted instance counts as a match above IoU 0.5 with a labelled instance.

## License

The ONNX model contains Meta's DINOv3-ViT-S/16 weights under the [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md), and models fine-tuned from it are distributed under the same license. The pipeline code is AGPL-3.0-only. The decoder, training recipe and post-processing come from [dinov3-hot-ablation](https://github.com/kshitijrajsharma/dinov3-hot-ablation) under Apache-2.0.
