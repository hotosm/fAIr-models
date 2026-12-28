# Mosquito Breeding Site Detection

## Overview

What the model does, where it was trained, intended use

## Architecture

Model type, backbone, input and output shapes

## Pretrained source

Training dataset, paper, data license

## Accuracy

The scores, the dataset and split they come from, whether that split was kept out of training and model selection, the imagery resolution and the inference parameters used

### Group matching

Predictions and labels are matched as groups. A box counts as matched if boxes of the same class cover at least 30 %
of its area, and a pile therefore scores the same whether it is labeled as one box or object by object. This is more
lenient than one-to-one matching (e.g., mAP50) and leads to higher scores, which should only be used to compare a
fine-tuned model with the base model.

## Limitations

Known failure modes, geographic bias, resolution limits

## Usage

How to fine-tune and run the model

### Labels for fine-tuning

Every visible object of the three classes (tires, waste, water tanks) needs a label on every chip. The training treats
everything unlabeled as background, so a visible object without a label teaches the model to ignore its class. Chips
that show none of the classes need no label and are used as background examples.

## Citation

BibTeX, when the model or weights come from published work

## License

Matches `license` in `stac-item.json`
