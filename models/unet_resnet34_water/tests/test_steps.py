"""Tests for the ResNet34 U-Net water model's fAIr pipeline steps."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
import rasterio
import segmentation_models_pytorch as smp
import torch
from rasterio.transform import from_origin

from fair.stac.inputs import IMAGE_INPUT
from models.unet_resnet34_water import decode, pipeline


@pytest.fixture(scope="module")
def base_weights(tmp_path_factory):
    """Create a valid, randomly initialised checkpoint matching this model."""
    path = tmp_path_factory.mktemp("water-model") / "base.pth"
    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=3,
        classes=1,
        activation=None,
    )
    torch.save({"model_state_dict": model.state_dict()}, path)
    return str(path)


def _dataset(chips: Path) -> dict[str, str]:
    return {IMAGE_INPUT: str(chips)}


def test_split_dataset(toy_chips, toy_labels):
    result = pipeline.split_dataset.entrypoint(
        _dataset(toy_chips),
        str(toy_labels),
        {"val_ratio": 0.25, "split_seed": 17, "block_size": 1},
    )

    assert result["strategy"] == "spatial_block"
    assert result["train_count"] > 0
    assert result["val_count"] > 0
    assert set(result["train_chip_names"]).isdisjoint(result["val_chip_names"])
    assert result["train_count"] == len(result["train_chip_names"])
    assert result["val_count"] == len(result["val_chip_names"])


def test_train_model(toy_chips, toy_labels, base_weights):
    split = pipeline.split_dataset.entrypoint(
        _dataset(toy_chips),
        str(toy_labels),
        {"val_ratio": 0.25, "split_seed": 17, "block_size": 1},
    )
    result = pipeline.train_model.entrypoint(
        _dataset(toy_chips),
        str(toy_labels),
        base_weights,
        {
            "epochs": 1,
            "batch_size": 1,
            "samples_per_epoch": 1,
            "workers": 0,
            "freeze_encoder": True,
            "scheduler": "none",
        },
        split,
        2,
    )

    assert isinstance(result, bytes)
    checkpoint = torch.load(io.BytesIO(result), map_location="cpu", weights_only=False)
    assert "model_state_dict" in checkpoint


def test_evaluate_model(toy_chips, toy_labels, base_weights):
    split = pipeline.split_dataset.entrypoint(
        _dataset(toy_chips),
        str(toy_labels),
        {"val_ratio": 0.25, "split_seed": 17, "block_size": 1},
    )
    # Evaluation accepts the same checkpoint-byte representation returned by train_model.
    result = pipeline.train_model.entrypoint(
        _dataset(toy_chips),
        str(toy_labels),
        base_weights,
        {
            "epochs": 1,
            "batch_size": 1,
            "samples_per_epoch": 1,
            "workers": 0,
            "freeze_encoder": True,
            "scheduler": "none",
        },
        split,
        2,
    )
    metrics = pipeline.evaluate_model.entrypoint(
        result,
        _dataset(toy_chips),
        str(toy_labels),
        {"batch_size": 1, "workers": 0},
        split,
        base_weights,
        2,
    )

    for key in ("loss", "dice", "iou", "precision", "recall", "accuracy"):
        assert key in metrics
        assert np.isfinite(metrics[key])


def test_export_onnx(toy_chips, toy_labels, base_weights):
    split = pipeline.split_dataset.entrypoint(
        _dataset(toy_chips),
        str(toy_labels),
        {"val_ratio": 0.25, "split_seed": 17, "block_size": 1},
    )
    checkpoint = pipeline.train_model.entrypoint(
        _dataset(toy_chips),
        str(toy_labels),
        base_weights,
        {
            "epochs": 1,
            "batch_size": 1,
            "samples_per_epoch": 1,
            "workers": 0,
            "freeze_encoder": True,
            "scheduler": "none",
        },
        split,
        2,
    )
    onnx_bytes = pipeline.export_onnx.entrypoint(checkpoint, {"chip_size": 256}, 2)

    import onnx

    model = onnx.load_model_from_string(onnx_bytes)
    onnx.checker.check_model(model)
    assert model.graph.input[0].name == "image"
    assert model.graph.output[0].name == "water_logits"


def test_run_inference_predicts_water_polygons(tmp_path, monkeypatch):
    """Exercise real water decoding and polygonization with a deterministic ONNX-like session."""

    class Input:
        name = "image"

    class Session:
        def get_inputs(self):
            return [Input()]

        def run(self, _outputs, feed):
            batch = feed["image"]
            logits = np.full((len(batch), 1, 256, 256), -10.0, dtype=np.float32)
            logits[:, :, 80:120, 80:120] = 10.0
            return [logits]

    image_path = tmp_path / "OAM-1-1-19.tif"
    profile = {
        "driver": "GTiff",
        "height": 256,
        "width": 256,
        "count": 3,
        "dtype": "uint8",
        "crs": "EPSG:32644",
        "transform": from_origin(500000, 2000000, 0.05, 0.05),
    }
    with rasterio.open(image_path, "w", **profile) as dst:
        dst.write(np.full((3, 256, 256), 120, dtype=np.uint8))

    result = pipeline.predict(
        Session(),
        {IMAGE_INPUT: str(tmp_path)},
        {"confidence_threshold": 0.5, "min_polygon_px": 4, "stride": 128, "batch_size": 1},
    )

    assert result["type"] == "FeatureCollection"
    assert len(result["features"]) == 1
    properties = result["features"][0]["properties"]
    assert properties["class_name"] == "water"
    assert 0.0 <= properties["confidence"] <= 1.0
    assert properties["area_pixels"] >= 4


def test_decode_logits_rejects_multiple_images():
    with pytest.raises(ValueError, match="one image"):
        decode.decode_logits(np.zeros((2, 1, 256, 256), dtype=np.float32))
