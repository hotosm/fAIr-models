# Base Models

Each subdirectory is one base model contribution. A base model is a reusable ML
blueprint that users finetune on their own datasets through the fAIr platform.

| Model                                                                     | Task                                             | Architecture                                | Source                                                                                                    | Example                                          |
| ------------------------------------------------------------------------- | ------------------------------------------------ | ------------------------------------------- | --------------------------------------------------------------------------------------------------------- | ------------------------------------------------ |
| [`dinov3s_buildings`](dinov3s_buildings/)                                 | Semantic segmentation                            | DINOv3 ViT-S/16 + UperNet (PyTorch)         | HOT VHR Building Segmentation                                                                             | `just example dinov3s_buildings`                 |
| [`lundai_convnext_buildings`](lundai_convnext_buildings/)                 | Instance segmentation                            | DINOv3 ConvNeXt-T + vector field (PyTorch)  | [LundAISociety/hot-dataset](https://huggingface.co/datasets/LundAISociety/hot-dataset)                    | `just example lundai_convnext_buildings`         |
| [`yolo_swag_waste_grid_segmentation`](yolo_swag_waste_grid_segmentation/) | Semantic segmentation                            | YOLO26x classifier (ultralytics)            | [SWAG](https://github.com/GIScience/solid-waste-detection-for-fAIr)                                       | `just example yolo_swag_waste_grid_segmentation` |
| [`dinov3_damage`](dinov3_damage/)                                         | Building damage from pre- and post-event imagery | DINOv3 ViT-L/16 siamese + UperNet (PyTorch) | [xBD](https://arxiv.org/abs/1911.09296)                                                                   | Needs a pre-event image; see its README          |
| [`deepforest_tree`](deepforest_tree/)                                     | Tree crown detection                             | RetinaNet ResNet-50 FPN (PyTorch)           | [NEON_OAM](https://huggingface.co/AbdelrahmanU3/NEON_OAM), DeepForest fine-tuned on OAM chips of Freetown | `just example deepforest_tree`                   |
| [`chesapeake_rsc_v2`](chesapeake_rsc_v2/)                                 | Road centerlines                                 | U-Net with ResNet-18 encoder (PyTorch)      | [ChesapeakeRSC v2](https://huggingface.co/isaaccorley/chesapeakersc-v2)                                   | `just example chesapeake_rsc_v2`                 |
| [`unet_tree_segmentation`](unet_tree_segmentation/)                       | Tree crown segmentation, prediction only         | U-Net (PyTorch)                             | HOT Open Mapping Hub West and Northern Africa, OAM imagery of Freetown                                    | `just serve unet_tree_segmentation`              |

## Contributing

See [Contributing a Model](../docs/contributing/model.md) for the full guide on
adding a new base model.
