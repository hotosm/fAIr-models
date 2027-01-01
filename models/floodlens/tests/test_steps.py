"""Draft adapter tests — run inside the target fAIr test image."""

import io

import numpy as np
import pytest

from models.floodlens import predict as pred


@pytest.fixture(scope="function")
def trained_fixture(generate_toy_dataset, tmp_path_factory):
    import segmentation_models_pytorch as smp
    import torch

    from models.floodlens import pipeline as p

    chips, labels = generate_toy_dataset
    tmp = tmp_path_factory.mktemp("weights")
    ck = tmp / "base.pth"
    torch.save(
        smp.Unet(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=2).state_dict(),
        ck,
    )
    hp = {
        "epochs": 1,
        "batch_size": 2,
        "val_ratio": 0.5,
        "learning_rate": 1e-4,
        "freeze_encoder": True,
    }
    split = p.split_dataset.entrypoint(chips, labels, hp)
    trained = p.train_model.entrypoint(chips, labels, str(ck), hp, split, 2)
    return chips, labels, ck, hp, split, trained


def test_split_dataset(generate_toy_dataset):
    from models.floodlens.pipeline import split_dataset

    chips, labels = generate_toy_dataset
    s = split_dataset.entrypoint(chips, labels, {"val_ratio": 0.5})
    assert s["train_count"] and s["val_count"]
    assert not set(s["train_chip_names"]) & set(s["val_chip_names"])


def test_train_model(trained_fixture):
    from models.floodlens.pipeline import load_model

    assert load_model(io.BytesIO(trained_fixture[-1])) is not None


def test_evaluate_model(trained_fixture):
    from models.floodlens.pipeline import evaluate_model

    chips, labels, ck, hp, split, trained = trained_fixture
    r = evaluate_model.entrypoint(trained, chips, labels, hp, split, str(ck))
    assert 0 <= r["water_iou"] <= 1


def test_export_onnx(trained_fixture):
    import onnx

    from models.floodlens.pipeline import export_onnx

    onnx.checker.check_model(onnx.load_model_from_string(export_onnx.entrypoint(trained_fixture[-1])))


def test_predict(generate_toy_dataset):
    chips, _ = generate_toy_dataset

    class Session:
        def get_inputs(self):
            return [type("Input", (), {"name": "input"})()]

        def run(self, outputs, inputs):
            x = np.zeros((1, 2, 256, 256), np.float32)
            x[:, 1, :, :128] = 4
            x[:, 0, :, 128:] = 4
            return [x]

    fc = pred.predict(Session(), chips, {})
    assert fc["type"] == "FeatureCollection" and len(fc["features"]) == 2
    assert all(f["properties"]["class"] == 1 and 0 < f["properties"]["confidence"] <= 1 for f in fc["features"])
