# DINOv3 Roof Material Segmentation

## Overview

This model maps roof materials in very high resolution RGB aerial imagery, inside building footprints. It returns GeoJSON polygons for cgi (corrugated galvanised iron), concrete, tile, thatch and other roofs, each with a class value and a confidence. It was trained on hand-labelled roofs and is intended for reviewed humanitarian mapping and local fine-tuning.

## Architecture

A frozen DINOv3 ViT-S/16 encoder feeds a learned multiscale neck and a UperNet decoder. The input is a normalised RGB chip of 3 x 256 x 256 and the output is six class logits (non-roof and the five roof materials) at the same size. The building footprints are rasterised, fused into the decoder features and used to clip the output polygons. The exported model has 51,389,939 parameters, including the frozen encoder, and about 119.5 billion floating-point operations per chip. Serving needs no PyTorch.

## Pretrained source

The encoder weights are DINOv3, pretrained by Meta on the LVD-1689M web image dataset and distributed under the DINOv3 License. The roof decoder was trained on aerial imagery with roof materials labelled by hand. That imagery, its labels and footprints are not published with this package, and no data license is declared for them.

## Accuracy

The area was divided into five spatial folds. The released model was trained on three of them, and these scores come from a fourth, the test fold, as 205 chips at the native resolution of about 4 cm per pixel. The test fold was not used in training or to choose the checkpoint. Earlier design comparisons did use all five folds, so treat the scores as somewhat optimistic. Surveyed building footprints were supplied. The confidence threshold was 0.5, with no minimum area and no simplification, and chips were scored one by one.

| Class    | Pixel IoU | Precision | Recall |   F1 |
| -------- | --------: | --------: | -----: | ---: |
| cgi      |      0.78 |      0.92 |   0.84 | 0.88 |
| concrete |      0.77 |      0.83 |   0.90 | 0.87 |
| tile     |      0.62 |      0.79 |   0.74 | 0.77 |
| other    |      0.35 |      0.50 |   0.55 | 0.52 |

Mean IoU over these four classes is 0.63 and pixel accuracy is 0.86. Matching whole polygons of the same class at an IoU above 0.5 gives precision 0.42, recall 0.49 and F1 0.45. Predictions that touch no labelled roof are left out of that count, because unlabelled roofs have not been reviewed. The thatch scores of zero mean there was no thatch to score. The non-roof IoU of zero comes from the labels covering roofs only, so it says nothing about how well the model finds non-roof.

On OpenAerialMap imagery of Banepa, Nepal (not used in training), the release model matched the OpenStreetMap roof:material tag on 82% of 39 buildings at zoom 20, 81% of 37 at zoom 21 and 89% of 36 at zoom 22, with footprints from OpenStreetMap. These are small samples with cgi and concrete roofs only. At zoom 19 (about 30 cm per pixel) it labelled most concrete roofs as cgi and matched 44% of 1,371 buildings, so use zoom 20 or finer.

## Limitations

Use imagery of about 3 to 15 cm per pixel. Thatch was in neither the training nor the test folds, so do not rely on the model to find it. Tile and other roofs have far fewer examples than cgi and concrete. The test scores come from one town, and transfer to other places is largely unproven. Chips are predicted one by one and polygons of the same class are then joined across chip edges. A roof still splits where two chips disagree on its material, and touching roofs of one material form one polygon. Footprints that are inaccurate or missing cut off or drop real roofs. Confidence is a mean class probability, not a calibrated chance of being right.

## Usage

Fine-tuning takes RGB chips and roof material labels. Whole blocks of tiles are held out for validation, the decoder is trained while the encoder stays frozen, the best checkpoint is kept, and the result is exported to ONNX. The label outlines serve as footprints in training and evaluation, so those scores assume footprints as good as the labels.

For prediction, give the footprints as an https URL of a GeoJSON file or as GeoJSON text. Left empty, the model uses the OpenStreetMap buildings over the imagery from HOT's Raw Data API, so results depend on how completely buildings are mapped there. An area with no mapped building returns no polygons. The confidence threshold, minimum area and simplification tolerance can be adjusted.

## Citation

Cite the encoder: Siméoni et al., "DINOv3", 2025, https://arxiv.org/abs/2508.10104.

```bibtex
@article{simeoni2025dinov3,
  title   = {DINOv3},
  author  = {Sim{\'e}oni, Oriane and others},
  journal = {arXiv preprint arXiv:2508.10104},
  year    = {2025}
}
```

## License

The weights derive from DINOv3 and are subject to the DINOv3 License, recorded as `other` in the STAC item. The license text is in LICENSE-DINOv3.md and must ship with this package and with any weights derived from it.
