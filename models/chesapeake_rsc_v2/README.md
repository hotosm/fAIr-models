# ChesapeakeRSC v2 roads

ChesapeakeRSC v2 extracts road centerlines from RGB aerial imagery, including roads obscured by tree canopy. It uses a U-Net with a ResNet-18 encoder trained on 0.6 m NAIP imagery in the U.S. Mid-Atlantic.

The [MIT-licensed weights](https://huggingface.co/isaaccorley/chesapeakersc-v2) score 79.0% road pixel F1 (82.6% precision, 75.6% recall) on 11,345 test chips from held-out counties. The model card reports no IoU; the item's 65.3% road IoU is computed from that F1 as F1 / (2 - F1), which assumes the card pools pixels over all test chips. The [CC0 dataset](https://huggingface.co/datasets/isaaccorley/chesapeakersc-v2) provides the chip schema, manifests, and county splits.

## Inference

The pipeline resamples georeferenced uint8 RGB chips to approximately 0.6 m, divides pixel values by 255, and predicts road probabilities in 512 × 512 windows with 50% Hann overlap. It traces probability ridges with a 0.08 floor and drops connected road networks shorter than 10 m (`min_road_length_m`). Output is WGS84 GeoJSON LineStrings with class 1 and a confidence value equal to the mean smoothed road probability along the centerline before simplification.

Send north-up chips with a shared CRS in one request to connect roads across tile seams. Requests support up to 16 million pixels at 0.6 m. CPU inference uses ONNX Runtime.

## Fine-tuning

Fine-tuning starts from the RGB checkpoint and accepts same-zoom OAM-named chips with WGS84 road labels. Polygons rasterize directly. Centerlines use a configurable road width of 4 m by default. Labels should cover all roads in each chip because unlabeled pixels count as background.

The split holds out whole spatial blocks for validation and test, with a gap around the test blocks. Fine-tuning keeps the weights with the highest validation road F1 and returns the base weights unless an epoch beats them. Evaluation scores the fine-tuned and base weights on the test blocks and reports road pixel F1 and IoU at 0.08, the default inference threshold. These scores are not comparable with the figures in the base model card. The pipeline exports the fine-tuned model to ONNX. The training image uses CUDA PyTorch and trains on the CPU when no GPU is available. The committed sample holds OSM `highway=*` labels over OpenAerialMap imagery of Banepa, Nepal; the unit tests use synthetic chips.

Follow the [fAIr contribution guide](https://hotosm.github.io/fAIr-models/contributing/model/) for installation, training, and serving commands.

## Limitations

Validate predictions for new regions and imagery sources. Canopy and junctions can produce missed roads or false connections. Mappers should review centerlines before adding them to OpenStreetMap or using them for routing.

## Licensing

Weights and model code use MIT. The dataset is CC0-1.0. The fAIr runtime uses AGPL-3.0-only.

Inference dependencies are pinned in requirements-inference.txt. ONNX Runtime and geomltoolkits use MIT. NumPy, SciPy, scikit-image, Rasterio, and Shapely use BSD-3-Clause. Training adds PyTorch and torchvision (BSD-3-Clause), segmentation-models-pytorch (MIT), and ONNX (Apache-2.0). fAIr also uses ZenML and MLflow (Apache-2.0).

## Citation

Caleb Robinson, Isaac Corley, Anthony Ortiz, Rahul Dodhia, Juan M. Lavista Ferres, and Peyman Najafirad. [Seeing the Roads Through the Trees](https://arxiv.org/abs/2401.06762), 2024.
