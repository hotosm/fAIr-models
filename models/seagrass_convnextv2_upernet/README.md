# Seagrass UPerNet (ConvNeXt V2-Tiny)

## Overview

The model maps seagrass meadows in shallow, clear water from RGB drone imagery. Seagrass stores carbon, shelters fish
and protects coasts, yet most meadows are missing from maps, including OpenStreetMap. The model helps mappers trace them:
it outputs seagrass polygons that a mapper reviews before adding them to OpenStreetMap as `seamark:type=seagrass`.

It is a binary model. Everything that is not seagrass, such as sand, rock, coral, algae or deep water, is background.
The released weights learnt seagrass from drone surveys of the Norwegian coast and have not seen fAIr imagery. They are a
starting point: fine-tune them on labels from the site you want to map, and the fine-tuned model then maps the rest of
that site.

## Summary

|           |                                                                                                               |
| --------- | ------------------------------------------------------------------------------------------------------------- |
| Task      | Seagrass segmentation (semantic segmentation, one class)                                                      |
| Input     | 3-band RGB drone chips at zoom 21 to 23, used at 1.84 cm per pixel (zoom 23 near the equator)                 |
| Output    | GeoJSON `FeatureCollection` of `Polygon` features in EPSG:4326, each with `class`, `confidence` and `area_m2` |
| Coverage  | Trained on temperate eelgrass in Norway; fine-tune before mapping elsewhere                                   |
| Use cases | Mapping seagrass meadows from OpenAerialMap drone imagery for OpenStreetMap                                   |
| License   | Weights under CC-BY-NC-4.0                                                                                    |

## Architecture

The model is a UPerNet decoder on a ConvNeXt V2-Tiny encoder, 37.1 M parameters in all. It reads RGB windows of
256 × 256 pixels and returns the probability that each pixel is seagrass.

The model works at one ground resolution, 1.84 cm per pixel. A zoom-23 chip is used as it is, and a zoom-22 or zoom-21
chip is enlarged to that resolution first. At zoom 20 and coarser the seagrass texture is lost, so the model returns no
polygons there.

The pixels at or above the confidence threshold become seagrass. Their outlines are cleaned of specks and small holes,
polygons under the minimum area are dropped, and the outlines are simplified. Each polygon carries its class (1, seagrass),
a confidence (the mean seagrass probability inside it) and its area in square metres. Polygons are traced per chip, so a
meadow that crosses a chip border comes back as two polygons.

## Pretrained source

The weights were trained on [MASSIMAL](https://doi.org/10.11582/2025.00041), hyperspectral drone imagery of the Norwegian
coast with annotated habitat classes, under CC BY 4.0. Four surveys with eelgrass were used: Olbergholmen 2021 and 2023
(Larvik), Juvika 2022 and Sandsund 2021 (Bodø), seen by the model as RGB at 1.85 cm per pixel. Seagrass is the target, and
the other annotated classes (sand, rockweed, other algae, mussels, deep water) are background. The encoder starts from the
ConvNeXt V2 ImageNet weights. No fAIr image or label was used to train the released weights. The training and validation
images were split by image, and images of one site overlap, so the validation images share much of their ground with
training. Validation was used only to choose the training epoch; the scores under Accuracy come from separate fAIr test chips.

The `splits` asset maps the MASSIMAL training and validation images in Norway and the fAIr test chips near Hera,
Timor-Leste.

## Accuracy

All scores are seagrass pixel scores on zoom-23 drone imagery (about 1.84 cm per pixel) near Hera, Timor-Leste, from
fAIr projects 55908, 55910 and 55911 in
[hotosm/vhr-seagrass-segmentation](https://huggingface.co/datasets/hotosm/vhr-seagrass-segmentation). None of these chips
was used to train the released weights or to select them.

**Base model, without fine-tuning.** On the 409 test chips, at the default confidence threshold of 0.1, precision is
0.629, recall 0.678, F1 0.652 and IoU 0.484. These are the `fair:metrics` of the STAC item. The test chips are 60%
seagrass, so the base model carries only a weak seagrass signal to Timor-Leste. Fine-tune it before mapping a new site.

**Fine-tuned on 100 fAIr chips.** With fAIr's default settings (frozen encoder, 10 epochs), test F1 rose from 0.652 to
0.80–0.82. Training the whole network gave 0.83–0.84, at the cost of longer training. These are two runs each, on two
different sets of 100 training chips.

**Fine-tuned on project 55910.** A model fine-tuned on the whole of project 55910 (about 1,450 chips) was scored on the
108 chips of project 55911, which it never saw. fAIr's threshold step, which picks the confidence threshold from the
training chips after fine-tuning, chooses 0.55 for this model. At 0.55, seagrass IoU is 0.751 and background IoU 0.429, against 0.754 and 0.156 at
the base default of 0.1. The tuned threshold keeps almost all the seagrass and leaves the sand patches out.

## Compute footprint

|                                             |                          |
| ------------------------------------------- | -----------------------: |
| Parameters                                  |                   37.1 M |
| FLOPs per batch of four 256 px windows      |                  154.5 G |
| ONNX model / checkpoint size                |             ~148 MB each |
| Try-now, 5 × 5 tiles at zoom 22 near Hera   | 17 s on 2 CPUs and 3 GiB |
| CPU time per window at the model resolution |     ~0.17 s (2 threads) |

A zoom-23 tile near the equator is one window. A zoom-22 tile is enlarged to four windows, and a zoom-21 tile to sixteen,
so coarser zooms cost more per tile. Try-now runs at zoom 22. Fine-tuning runs on a CPU, and a CUDA GPU makes it much
faster.

## Limitations

- **Training area**: the released weights have seen only Norwegian temperate eelgrass, from a hyperspectral camera rebuilt
  as RGB. Without fine-tuning they miss much of the seagrass on tropical imagery.
- **Resolution**: the model needs drone imagery at zoom 21 or finer. Satellite imagery is far too coarse.
- **Water and light**: expect lower accuracy in turbid or deep water, under sun glint and waves, and where dense algae or
  dark rock look like seagrass.
- **Labels**: MASSIMAL labels are coarse, and seagrass there is hard to tell from other vegetation.
- **Chip borders**: a meadow that crosses a chip border comes back as separate polygons.
- **Small datasets**: a fine-tune on a few dozen chips learns little, and the threshold fitted to so few chips can be
  unreliable.
- **Review**: mappers should check every polygon before adding it to OpenStreetMap.

## Usage

**Try it.** Open the model's try-now page in fAIr to see its predictions on drone imagery near Hera. The base model has
not seen this area, so expect a rough first result.

**Prepare labels.** OpenStreetMap has few seagrass polygons, so a fine-tuning dataset usually brings its own: polygons with
`class` set to `seagrass`, or tagged `seamark:type=seagrass`. Label every meadow inside the chosen area, because unlabelled
seagrass counts as background. Use zoom-23 drone imagery when you can.

**Fine-tune.** By default fAIr trains the decoder and keeps the encoder frozen, which suits a new site with few labels.
Set `freeze_encoder` to false to train the whole network when you have more labels and time. You can also change
`epochs`, `batch_size`, `learning_rate` and `val_ratio`. fAIr holds out whole blocks of 4 × 4 tiles for validation, so a
dataset needs chips in at least two blocks. After training, fAIr picks the confidence threshold that works best on your
training chips and keeps it if it also beats the default on the validation chips. It then reports seagrass IoU, F1,
precision and recall for the fine-tuned and the base model.

**Predict.** Three inference parameters shape the polygons:

| Parameter              | Default | Range     | Meaning                                                               |
| ---------------------- | ------: | --------- | --------------------------------------------------------------------- |
| `confidence_threshold` |     0.1 | 0 to 1    | Seagrass probability from which a pixel is seagrass                   |
| `min_area_m2`          |    0.25 | 0 to 10   | Smallest polygon kept, in square metres                               |
| `simplify_m`           |    0.06 | 0 to 0.25 | How far a simplified outline may move from the pixel edges, in metres |

A fine-tuned model's default `confidence_threshold` is the one fAIr picked after training.

## Citation

```bibtex
@inproceedings{woo2023convnextv2,
  title     = {{ConvNeXt V2}: Co-designing and Scaling ConvNets with Masked Autoencoders},
  author    = {Woo, Sanghyun and Debnath, Shoubhik and Hu, Ronghang and Chen, Xinlei and Liu, Zhuang and Kweon, In So and Xie, Saining},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2023}
}

@inproceedings{xiao2018upernet,
  title     = {Unified Perceptual Parsing for Scene Understanding},
  author    = {Xiao, Tete and Liu, Yingcheng and Zhou, Bolei and Jiang, Yuning and Sun, Jian},
  booktitle = {Proceedings of the European Conference on Computer Vision (ECCV)},
  year      = {2018}
}

@misc{massimal2025,
  title     = {{MASSIMAL} hyperspectral and annotation dataset},
  author    = {Skjelvareid, M. H. and others},
  publisher = {NIRD Research Data Archive},
  year      = {2025},
  doi       = {10.11582/2025.00041}
}
```

## License

The weights are released under CC-BY-NC-4.0, the `license` of the STAC item, because the ConvNeXt V2 ImageNet weights
they start from are CC-BY-NC-4.0. The code in this folder is part of fAIr-models and uses AGPL-3.0-only. It installs the
model code from the `ss-hot` package of [OmdenaAI/HOTOSM-fAIr-Seagrass](https://github.com/OmdenaAI/HOTOSM-fAIr-Seagrass/tree/v0.2.1),
under MIT. The training data, MASSIMAL, is CC BY 4.0. The evaluation and sample imagery is CC BY 4.0 (OpenAerialMap), and
its labels are ODbL-1.0.
