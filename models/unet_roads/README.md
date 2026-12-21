# Road Surface (U-Net)

## Overview

unet-roads maps roads in very high resolution RGB aerial and satellite imagery and returns the road surface as polygons. It targets under-mapped areas in low and middle income countries, where drone and satellite imagery on OpenAerialMap is available but the road network is incomplete. Mappers review the predicted road polygons in fAIr and use the ones they confirm to add or correct roads in OpenStreetMap. The model is a base model: it is meant to be fine-tuned in fAIr on local labels before it is relied on in a new area, and it fine-tunes directly on OpenStreetMap highway centrelines.

## Architecture

A U-Net with a ResNet34 encoder (segmentation-models-pytorch, 24.4 million parameters, 15.7 GFLOPs per chip) predicts a single road probability channel for each 256 by 256 chip. fAIr chips are read as 3-band RGB and scaled to the 0 to 1 range. At prediction time the probability maps of all chips in a request are pasted into one mosaic, thresholded and vectorised, so a road comes out as one polygon across chip edges. The polygons are simplified with Douglas-Peucker and filtered by geodesic area, and each one carries a confidence equal to the mean road probability over its pixels. Training labels are burned into masks on the chip grid: polygon labels as drawn, and line or point labels buffered to a configurable road width. The loss is the sum of binary cross-entropy and Dice. Augmentation is random flips and right-angle rotations, plus random zoom and colour jitter (brightness, contrast, saturation, gamma, channel shift, noise), so the model learns road shape rather than the colours of one imagery source. The validation split holds out blocks of four by four neighbouring tiles so a road never runs across train and validation.

When fAIr fine-tunes the model, the encoder learns at a tenth of the decoder's learning rate and keeps its batch norm statistics, the validation split is scored after every epoch, and the weights that score best on it are kept. The base weights count as the first candidate, so a fine-tune on data too small or too noisy to help returns the base model rather than a worse one. Users tune the epochs, batch size, learning rate, validation ratio, road width and whether colour augmentation is on; the split seed, block size and metric tolerance are fixed.

## Pretrained source

The encoder starts from ImageNet weights. The released checkpoint was trained in two stages on chips at zoom 19 (about 0.3 m per pixel). The base stage used SpaceNet 3 road centrelines over Khartoum (2,798 chips) and Paris (5,846 chips), licensed CC-BY-SA-4.0, for 14 epochs. The fine-tuning stage ran 8 epochs on OpenAerialMap drone imagery (CC-BY-4.0) with OpenStreetMap highways (ODbL-1.0) over Mafalala in Maputo (90 chips), Freetown (81 chips) and Dar es Salaam (81 chips), mixed with 30 percent of the base chips. All of these labels are centrelines, buffered to 6 m to form the training masks, so the predicted surface is about that wide regardless of the real road width. Because OpenStreetMap misses roads in the drone areas, background pixels of the drone sets were weighted 0.3 in the cross-entropy term. The checkpoint with the best mean validation relaxed F1 over the five datasets was kept.

## Accuracy

The model reports four metrics: road pixel IoU, and relaxed precision, recall and F1, which compare the centrelines of the predicted and labelled road masks and count a match within three model pixels (about 0.9 m at zoom 19). Every score below uses the default confidence threshold of 0.5 on chips at zoom 19.

The training data was split by whole blocks of four by four tiles into train (7,099 chips), validation (848) and test (949); the `splits` asset maps the three areas. The checkpoint was selected on the mean validation relaxed F1, so the validation blocks took part in model selection. The test blocks were not used for training, but they were part of the same validation pool during training, so they influenced which epoch was kept; they were never used to tune anything else. On the 919 SpaceNet 3 test chips (Khartoum and Paris together), the released checkpoint reaches road IoU 0.54, relaxed precision 0.26, relaxed recall 0.28 and relaxed F1 0.27. By city it reaches IoU 0.52 and relaxed F1 0.42 on the 314 Khartoum test chips and IoU 0.57 and relaxed F1 0.19 on the 605 Paris test chips, where the dense network of narrow streets gives many short centreline segments that the 0.9 m tolerance rarely matches. The drone test blocks are too small to score (2 to 16 chips each), and OpenStreetMap misses roads there, so their figures are not reported.

For that reason the road masks were also reviewed by eye, chip by chip, by one reviewer who looked at the predicted mask and the centreline traced from it, and marked each chip as correct, partial, missed, invented road or correctly empty. Counting correct chips fully and partial chips as half, among chips that contain a road, the score was 80 percent on a deliberately hard sample of 60 Khartoum validation chips, 78 percent on the 90 Mafalala chips (most of which were in the fine-tuning set) and 69 percent on 120 chips of Banepa, Nepal, drone imagery the model never saw in training. Chips with an invented road were 3 percent in Khartoum, 6 percent in Banepa and 13 percent in Mafalala. An earlier checkpoint trained on Khartoum alone scored 13 percent on the same Banepa chips, which is the gain from adding Paris, the colour and zoom augmentation and the drone fine-tuning.

The fine-tune example linked from the STAC item is central Banepa: OpenStreetMap highways over OpenAerialMap drone imagery, outside the training area. Fine-tuned on it with the default hyperparameters (200 training and 56 validation chips, 10 epochs), the model went from road IoU 0.35 to 0.46 and from relaxed F1 0.42 to 0.51 on the validation blocks, mostly through recall (0.35 to 0.48).

## Limitations

The model is strongest on paved roads and wide unpaved streets. Without local fine-tuning it still misses narrow footpaths between terraced fields, tracks under tree canopy and lanes in deep shadow. Its most common false positives on drone imagery are long metal roofs and plot boundaries. Because it was trained on centrelines buffered to a fixed width, the polygons mark where a road runs but are not a measurement of its width, and the pixel IoU partly measures that width assumption. It was trained on a small set of geographies (Khartoum, Paris, Maputo, Freetown, Dar es Salaam), and performance elsewhere should be checked before use. The reference labels of the drone sets are incomplete, so the automatic metrics there are a lower bound, and the visual review was done by a single reviewer. Every polygon carries the same class: the model does not separate paved from unpaved roads or roads from footpaths. It sees RGB only and expects chips at roughly 30 cm per pixel; coarser imagery loses narrow roads. For very large requests the mosaic is skipped and polygons are vectorised chip by chip, which splits a road at chip edges.

## Usage

Register the model with fAIr from its STAC item, then fine-tune it on a dataset of OpenStreetMap highways (line labels) or road surface polygons over OpenAerialMap chips built with the fAIr dataset tools; the sample dataset shipped in `sample/` (64 Banepa chips with OpenStreetMap highways) shows the expected layout, and `finetune-example.json` points at a larger Banepa area to fine-tune on. After promotion, run prediction on new chips through the fAIr client or the inference service. The confidence threshold, minimum polygon area and simplification tolerance can be tuned per request. Colour and zoom augmentation is on by default during fine-tuning and can be switched off.

## Citation

Ronneberger, O., Fischer, P. and Brox, T. (2015). U-Net: Convolutional Networks for Biomedical Image Segmentation. MICCAI 2015.

Van Etten, A., Lindenbaum, D. and Bacastow, T. M. (2018). SpaceNet: A Remote Sensing Dataset and Challenge Series. arXiv:1807.01232.

Road labels for the fine-tuning stage, the sample dataset and the fine-tune example are copyright OpenStreetMap contributors.

## License

CC-BY-SA-4.0. The checkpoint is derived from SpaceNet 3 data (CC-BY-SA-4.0), OpenStreetMap data (ODbL-1.0) and OpenAerialMap imagery (CC-BY-4.0).
