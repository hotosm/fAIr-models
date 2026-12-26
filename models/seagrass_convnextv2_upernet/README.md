# Seagrass UPerNet (ConvNeXt V2-Tiny)

This model maps seagrass meadows in shallow, clear water from RGB drone imagery. It outputs WGS84 polygons that mappers review before they are added to OpenStreetMap. The released weights were trained only on the MASSIMAL hyperspectral drone dataset from Norway, rebuilt as RGB, and have not seen fAIr imagery: they are a starting point to fine-tune on a site's own labels. It is a binary model: everything that is not seagrass, such as sand, rock, coral, algae or deep water, is background.

## Architecture

The model has a UPerNet decoder on a ConvNeXt V2-Tiny encoder (timm `convnextv2_tiny.fcmae_ft_in22k_in1k`), with 37.1 M parameters. The pyramid pooling scales are 1, 2, 4 and 8, so the graph exports to ONNX for a fixed 256 × 256 window. The ONNX graph takes RGB windows in [0, 1] and returns one seagrass probability per pixel. ImageNet normalisation and the sigmoid are inside the graph.

The model code (preprocessing, the network, training, evaluation, ONNX export and the postprocess) is in the `ss-hot` package of the Omdena seagrass team, [OmdenaAI/HOTOSM-fAIr-Seagrass](https://github.com/OmdenaAI/HOTOSM-fAIr-Seagrass/tree/929642a4b0138e1ce8f76ab5914350a3c718dc17), which the Dockerfile installs pinned to that commit. This folder holds the fAIr pipeline, `predict` and the STAC item.

The model works at one ground resolution, 1.84 cm per pixel, which is a zoom-23 tile at the latitude of Timor-Leste. A zoom-23 chip is used as it is. A zoom-22 or zoom-21 chip is upscaled to 1.84 cm and cut into 256 px windows, and the window probabilities are stitched back together. Seagrass texture is lost at zoom 20 and coarser: training refuses those chips, and a prediction there returns no polygons. Live prediction (try-now) uses the finest zoom the fAIr service allows: zoom-23 tiles are used as they are, and zoom-22 tiles are upscaled by two.

The postprocess thresholds the probability (0.1 by default, see below). It removes specks and fills small gaps with an opening and a closing, traces the pixel edges, drops polygons under 0.25 m², fills holes under 0.25 m² and simplifies the outlines. Each polygon carries its class (1), a confidence (the mean seagrass probability over the polygon) and its geodesic area in square metres. Polygons are traced per chip, so a meadow that crosses a chip border comes back as two polygons.

## Training data and results

The weights were trained on [MASSIMAL](https://doi.org/10.11582/2025.00041), hyperspectral drone imagery of the Norwegian coast with annotated habitat classes. Four surveys with seagrass (eelgrass) were used: Olbergholmen 2021 and 2023 (Larvik), Juvika 2022 and Sandsund 2021 (Bodø). Each image was turned into RGB from the radiance bands nearest 640, 550 and 460 nm, resampled to 1.8455 cm and cut into 256 px tiles. Each tile's colour was standardised per channel and given the mean and spread of a fAIr training chip, because the absolute colours of the two sources do not match; no fAIr image or label was used otherwise. Seagrass is class 1, the other annotated classes (sand, rockweed, other algae, mussels, deep water) are background, and unannotated pixels and the generic `Algae` class are ignored. The tiles were split by source image: 1,193 training and 376 validation tiles. Images of one site were flown over much the same ground, so the training and validation areas overlap and the MASSIMAL validation IoU below is optimistic; the Hera test chips behind `fair:metrics` are separate from both. Training started from the ImageNet encoder weights, trained the whole network with a batch of 16 and AdamW, and kept the epoch with the best MASSIMAL validation IoU (epoch 12, IoU 0.701 at 0.5).

The model was then scored, without any fAIr training, on the zoom-23 build of [hotosm/vhr-seagrass-segmentation](https://huggingface.co/datasets/hotosm/vhr-seagrass-segmentation): drone chips from three flights near Hera, Timor-Leste (fAIr projects 55908, 55910 and 55911), with 363 validation and 409 test chips. The threshold was chosen on those validation chips from 0.1 to 0.9 in steps of 0.1. The best was 0.1 (F1 0.712, IoU 0.552), the lowest value tried, so a lower one may be slightly better. At 0.1 on the test chips, pixel precision is 0.629, recall 0.678, F1 0.652 and IoU 0.484. At 0.5 they are 0.734, 0.232, 0.352 and 0.214. The test chips are 60.3% seagrass, so calling every pixel seagrass would already give F1 0.753. The model therefore carries a weak seagrass signal to Timor-Leste, but it is not usable there without fine-tuning. For reference, the same network trained from ImageNet on the 2,217 fAIr training chips reaches test F1 0.856, and MASSIMAL then the fAIr chips reaches 0.855.

With fAIr's default settings (frozen encoder, 10 epochs), fine-tuning on 100 fAIr chips raised test F1 from 0.652 to 0.80–0.82. Training the whole network instead (`freeze_encoder: false`, `learning_rate: 5e-5`, up to 60 epochs; the best epochs were 23 and 28) gave 0.83–0.84, but takes longer. These are two runs each, on two different sets of 100 training chips, with the threshold chosen on the validation chips. After fine-tuning, raise `confidence_threshold`: a fine-tuned model is much more confident, and 0.2 to 0.4 worked better than the 0.1 default.

The base model's scores in the STAC item (`fair:metrics`) are these zero-shot test scores at threshold 0.1, on chips kept out of training and of model selection. The `splits` asset maps the MASSIMAL train and validation images in Norway and the fAIr test chips near Hera. The fine-tune example (`finetune-example.json`) is Tasking Manager project 55910 from [hotosm/fAIr-guru-td-seagrass](https://huggingface.co/datasets/hotosm/fAIr-guru-td-seagrass) v0.1.1, a Hera flight outside the base model's training data. Six of its features are GeometryCollections of a polygon and a stray line, so the example links a copy of the labels that keeps only their polygons.

Fine-tuning in fAIr freezes the encoder by default and trains only the decoder. This keeps what the encoder has learnt when a new site has few labels. Set `freeze_encoder` to false to train the whole network. Users can also change `epochs`, `batch_size`, `learning_rate` and `val_ratio`; the pipeline fixes the other training settings (50 warm-up steps, a cosine schedule, gradient clipping at 1.0 and early stopping after 5 epochs without a better validation IoU). The training split holds out whole blocks of 4 × 4 OAM tiles, so a dataset needs chips in at least two blocks. Evaluation reports seagrass pixel IoU, F1, precision and recall at the confidence threshold, on the test split when there is one and otherwise on validation, for both the fine-tuned and the base model.

## Labels

OpenStreetMap has few seagrass polygons, and none in Timor-Leste at the time of writing. A fine-tuning dataset therefore usually comes with its own labels: polygons whose `class` property is `seagrass`, or that carry `seamark:type=seagrass`. Label every meadow inside the chips, because unlabelled seagrass counts as background. The committed sample covers 25 zoom-23 chips near Hera that are fully inside the fAIr labels; the released weights never trained on them.

## Limitations

The released weights have seen only Norwegian temperate eelgrass, imaged by a hyperspectral camera whose RGB was rebuilt, not an RGB drone photo. Without fine-tuning they miss most seagrass on Timor-Leste imagery (recall 0.232 at threshold 0.5), so fine-tune on labels from the site before mapping. MASSIMAL labels are coarse, and seagrass there is hard to tell from other vegetation. Expect lower accuracy in turbid or deep water, under sun glint and waves, and where dense algae or dark rock look like seagrass. Satellite imagery is far too coarse for this model. Mappers should review every polygon before adding it to OpenStreetMap.

## Usage

Follow the [fAIr contribution guide](https://hotosm.github.io/fAIr-models/contributing/model/) for the commands to build, fine-tune, serve and try the model. The inference parameters are `confidence_threshold`, `min_area_m2` and `simplify_m`.

## Licensing

The weights are released under CC-BY-NC-4.0, because the ConvNeXt V2 ImageNet weights they start from are CC-BY-NC-4.0. The code in this folder is part of fAIr-models and uses AGPL-3.0-only; the `ss-hot` package it installs uses MIT. The training data, MASSIMAL, is CC BY 4.0. The evaluation and sample imagery is CC BY 4.0 (OpenAerialMap) and its labels are ODbL-1.0.

Inference uses ONNX Runtime (MIT), NumPy, Pillow, pyproj and Rasterio (BSD-style licences). Training adds PyTorch (BSD-3-Clause), timm (Apache-2.0) and ONNX (Apache-2.0).

## Citation

Sanghyun Woo, Shoubhik Debnath, Ronghang Hu, Xinlei Chen, Zhuang Liu, In So Kweon and Saining Xie. [ConvNeXt V2: Co-designing and Scaling ConvNets with Masked Autoencoders](https://arxiv.org/abs/2301.00808), CVPR 2023.

Tete Xiao, Yingcheng Liu, Bolei Zhou, Yuning Jiang and Jian Sun. [Unified Perceptual Parsing for Scene Understanding](https://arxiv.org/abs/1807.10221), ECCV 2018.

M. H. Skjelvareid et al. MASSIMAL hyperspectral and annotation dataset. NIRD Research Data Archive, [doi:10.11582/2025.00041](https://doi.org/10.11582/2025.00041), CC BY 4.0.
