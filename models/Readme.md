# Base models

Each subdirectory is one base model contribution. Users fine-tune a base model on
their own datasets in fAIr.

| Model                                                                     | Task                    | Architecture                                | Source                                                                                 | Example                                          |
| ------------------------------------------------------------------------- | ----------------------- | ------------------------------------------- | -------------------------------------------------------------------------------------- | ------------------------------------------------ |
| [`dinov3_convnext_buildings`](dinov3_convnext_buildings/)                 | Instance segmentation   | DINOv3 ConvNeXt-T + vector field (PyTorch)  | [LundAISociety/hot-dataset](https://huggingface.co/datasets/LundAISociety/hot-dataset) | `just example dinov3_convnext_buildings`         |
| [`yolo_swag_waste_grid_segmentation`](yolo_swag_waste_grid_segmentation/) | Semantic segmentation   | YOLO26x classifier (ultralytics)            | [SWAG](https://github.com/GIScience/solid-waste-detection-for-fAIr)                    | `just example yolo_swag_waste_grid_segmentation` |
| [`yolo_rooftop_tank_detection`](yolo_rooftop_tank_detection/)             | Object detection        | YOLO26s detector (ultralytics)              | [Weights](https://huggingface.co/ranjan-stha/yolo_rooftop_tank_detection)              | `just example yolo_rooftop_tank_detection`       |
| [`dinov3_damage`](dinov3_damage/)                                         | Building damage grading | DINOv3 ViT-S/16 siamese + UperNet (PyTorch) | [xBD](https://arxiv.org/abs/1911.09296)                                                | `just example dinov3_damage`                     |
| [`chesapeake_rsc_v2`](chesapeake_rsc_v2/)                                 | Road centerlines        | U-Net with ResNet-18 encoder (PyTorch)      | [ChesapeakeRSC v2](https://huggingface.co/isaaccorley/chesapeakersc-v2)                | `just example chesapeake_rsc_v2`                 |

## Contributing

See [Contributing a model](../docs/contributing/model.md) for the full guide on
adding a new base model.
