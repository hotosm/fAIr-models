# Software and model references

Heimdall Research. The accompanying source retains the GNU Affero General Public License, version 3. See LICENSE. The demonstration sample and model binaries have separate terms. See NOTICE.

- [HOT fAIr-models](https://github.com/hotosm/fAIr-models/tree/a650b5242df63b7b75e1037c0d71c06a172c8b48) provides the model contract. The Dockerfile uses fair-py-ops 0.8.3 for serving and pipeline orchestration.
- [DINOv2 Small](https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056) by Meta, Apache-2.0. See Oquab et al., [DINOv2: Learning Robust Visual Features without Supervision](https://arxiv.org/abs/2304.07193). The encoder implementation uses Hugging Face Transformers.
- The ResNet18 U-Net uses [segmentation_models.pytorch](https://github.com/qubvel-org/segmentation_models.pytorch), timm, PyTorch and torchvision. The ResNet branch was initialized without pretrained weights.
- ONNX and ONNX Runtime provide graph serialization and inference. Rasterio, affine, Shapely and pyproj support geospatial operations. Polygon evaluation uses polymetrics and GeoPandas. The experimental coverage reader uses SciPy morphology and distance transforms.

The Dockerfile records the direct build requirements. Upstream packages retain their respective licenses. See NOTICE for the separate terms covering model files, demonstration imagery and labels.

## Pretraining data

The DINOv2 Small encoder was pretrained on LVD-142M, described in section 3 of [Oquab et al., DINOv2](https://arxiv.org/abs/2304.07193). This identifies the encoder pretraining corpus only. The project trained its segmentation head separately and initialized the ResNet branch randomly. The encoder license does not grant rights to the underlying images or to the combined model.
