"""Real ONNX export and runtime checks, without downloaded weights."""

import io
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch
from shapely.geometry import box

from models.roof_material_segmentation.network import RoofNet
from models.roof_material_segmentation.pipeline import CLASS_VALUES, MODEL_NAME, export_onnx


def test_export_onnx() -> None:
    torch.manual_seed(7)
    torch.set_num_threads(2)
    model = RoofNet(ckpt_path=None)
    model.train()
    assert not model.backbone.training
    assert not any(p.requires_grad for p in model.backbone.parameters())
    assert model.parameter_count() > model.parameter_count(trainable_only=True) > 0
    metadata = {
        "model_id": MODEL_NAME,
        "class_set": list(CLASS_VALUES),
        "weight_provenance": {"source_url": "random-init", "licence": "test", "sha256": None},
    }
    buffer = io.BytesIO()
    torch.save({"state_dict": model.state_dict(), "metadata": metadata}, buffer)
    exported = export_onnx.entrypoint(buffer.getvalue())
    options = ort.SessionOptions()  # ty: ignore[possibly-missing-attribute]
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(exported, sess_options=options, providers=["CPUExecutionProvider"])
    assert metadata.keys() <= session.get_modelmeta().custom_metadata_map.keys()
    inputs = {
        "image": np.zeros((1, 3, 256, 256), dtype=np.float32),
        "footprint": np.zeros((1, 1, 256, 256), dtype=np.float32),
        "has_footprint": np.zeros(1, dtype=np.float32),
    }
    output = np.asarray(session.run(["logits"], inputs)[0])
    assert output.shape == (1, 6, 256, 256)
    model.eval()
    with torch.no_grad():
        expected = model(*(torch.from_numpy(inputs[k]) for k in ("image", "footprint", "has_footprint"))).numpy()
    np.testing.assert_allclose(output, expected, atol=2e-4, rtol=2e-4)
    inputs["has_footprint"][:] = 1
    output = np.asarray(session.run(["logits"], inputs)[0])
    assert output.shape == (1, 6, 256, 256)
    assert (output.argmax(axis=1) == 0).all()


def test_split_dataset(generate_toy_dataset, monkeypatch) -> None:
    from models.roof_material_segmentation import pipeline as module

    calls = []
    monkeypatch.setattr(module, "log_metadata", lambda **kwargs: calls.append(kwargs))
    info = module.split_dataset.entrypoint(
        {"image": generate_toy_dataset["chips"]},
        generate_toy_dataset["labels"],
        {"block_size": 1},
    )
    assert info["strategy"] == "spatial" and info["seed"] == 42
    assert info["train_count"] == 2 and info["val_count"] == 1
    assert calls == [{"metadata": {"fair/split": info}}]
    repeat = module.split_dataset.entrypoint(
        {"image": generate_toy_dataset["chips"]}, generate_toy_dataset["labels"], {"block_size": 1}
    )
    assert repeat == info
    assert set(info["train_chip_names"]).isdisjoint(info["val_chip_names"])
    np.testing.assert_allclose(info["norm_mean"], [0.485, 0.456, 0.406])
    np.testing.assert_allclose(info["norm_std"], [0.229, 0.224, 0.225])


def _base_checkpoint(tmp_path) -> str:
    from models.roof_material_segmentation.training import model_metadata

    from .test_training import TinyNet

    path = tmp_path / "roof.pt"
    torch.manual_seed(7)
    torch.save({"state_dict": TinyNet().state_dict(), "metadata": model_metadata()}, path)
    return str(path)


def _patch(monkeypatch):
    from models.roof_material_segmentation import network, pipeline

    from .test_training import TinyNet

    monkeypatch.setattr(network, "RoofNet", TinyNet)
    monkeypatch.setattr(pipeline, "_inside_step", lambda: False)
    return pipeline


def _read(checkpoint: bytes) -> dict:
    return torch.load(io.BytesIO(checkpoint), weights_only=True)


SPLIT = {"train_chip_names": ["OAM-0-0-20.tif"], "val_chip_names": ["OAM-1-0-20.tif"]}


def test_train_model(generate_toy_dataset, tmp_path, monkeypatch) -> None:
    pipeline = _patch(monkeypatch)
    base = _base_checkpoint(tmp_path)
    for unlabelled in (False, True):
        params = {
            "device": "cpu",
            "epochs": 2,
            "batch_size": 1,
            "learning_rate": 0.01,
            "unlabelled_as_non_roof": unlabelled,
            "scheduler": "none",
        }
        runs = [
            _read(
                pipeline.train_model.entrypoint(
                    {"image": generate_toy_dataset["chips"]}, generate_toy_dataset["labels"], base, params, SPLIT, 6
                )
            )
            for _ in range(2)
        ]
        summary = runs[0]["training_summary"]
        assert summary["loss_history"] == runs[1]["training_summary"]["loss_history"]
        assert summary["loss_history"][1] < summary["loss_history"][0]
        assert len(summary["val_loss_history"]) == 2
        assert 0 <= summary["best_epoch"] <= 2
        assert runs[0]["metadata"]["model_id"] == MODEL_NAME
        assert runs[0]["metadata"]["weight_provenance"][-1]["sha256"]


def test_evaluate_model(generate_toy_dataset, tmp_path, monkeypatch) -> None:
    pipeline = _patch(monkeypatch)
    base = _base_checkpoint(tmp_path)
    with open(base, "rb") as stream:
        trained = stream.read()
    result = pipeline.evaluate_model.entrypoint(
        trained,
        {"image": generate_toy_dataset["chips"]},
        generate_toy_dataset["labels"],
        {},
        SPLIT,
        base,
    )
    spec = json.loads((Path(__file__).parents[1] / "stac-item.json").read_text())["properties"]["fair:metrics_spec"]
    assert {m["key"] for m in spec} == result.keys() - {"classes_absent"}
    assert all(0 <= value <= 1 for key, value in result.items() if key != "classes_absent")


def test_match_objects() -> None:
    from models.roof_material_segmentation.metrics import match_objects

    reference = [(1, box(0, 0, 10, 10)), (2, box(20, 0, 30, 10))]
    predicted = [(1, box(0, 0, 10, 8)), (1, box(0, 0, 10, 9)), (1, box(20, 0, 30, 10)), (2, box(27, 0, 37, 10))]
    assert match_objects(predicted, reference) == 1


def test_base_weights_must_load(tmp_path, monkeypatch) -> None:
    pipeline = _patch(monkeypatch)
    base = _base_checkpoint(tmp_path)
    fetched = []

    def download(href):
        fetched.append(href)
        return Path(base)

    monkeypatch.setattr(pipeline, "resolve_path", download)
    pipeline._load_model("https://example.org/roof.pt")
    assert fetched == ["https://example.org/roof.pt"]
    monkeypatch.undo()
    pipeline = _patch(monkeypatch)
    for source in ("", str(tmp_path / "missing.pt")):
        with pytest.raises((ValueError, FileNotFoundError)):
            pipeline._load_model(source)
    state = _read(Path(base).read_bytes())
    state["state_dict"].popitem()
    torch.save(state, base)
    with pytest.raises(RuntimeError, match="Missing key"):
        pipeline._load_model(base)


def test_training_chips_use_label_outlines_as_footprints(generate_toy_dataset) -> None:
    from models.roof_material_segmentation.data import ChipDirDataset

    for train in (False, True):
        data = ChipDirDataset(generate_toy_dataset["chips"], generate_toy_dataset["labels"], train=train)
        for index in range(len(data)):
            item = data[index]
            labelled = item["target"] != 255
            assert item["has_footprint"] == 1 and labelled.any()
            # Same pixels as the labels, also after rotation and flip.
            assert torch.equal(item["footprint"][0] == 1, labelled)
