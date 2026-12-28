"""Real combined step entry points and ONNX parity, with synthetic labels."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
from onnxruntime import SessionOptions

from models.heimdall_tents import pipeline as module
from models.heimdall_tents.fusion_model import file_sha, pack_checkpoint, unpack_checkpoint
from models.heimdall_tents.model.core import preprocess_rgb
from models.heimdall_tents.train_combined import checkpoint_hash, masked_loss


@pytest.fixture(autouse=True)
def local_metadata_only(monkeypatch, tmp_path):
    # .entrypoint bypasses StepContext. Replace metadata sinks, never computation.
    import fair.zenml.metrics as metrics

    sink = []
    monkeypatch.setattr(module, "log_metadata", lambda **kwargs: sink.append(kwargs))
    monkeypatch.setattr(metrics, "log_metadata", lambda **kwargs: sink.append(kwargs))
    monkeypatch.setattr(
        metrics, "get_step_context", lambda: SimpleNamespace(pipeline_run=SimpleNamespace(id="synthetic-step-contract"))
    )
    import mlflow
    from mlflow import end_run

    mlflow.set_tracking_uri("sqlite:///" + str(tmp_path / "mlflow.db"))
    yield sink
    if mlflow.active_run():
        end_run()


@pytest.fixture
def inputs(generate_toy_dataset, base_model_weights):
    hp = {
        "epochs": 1,
        "batch_size": 1,
        "learning_rate": 1e-5,
        "seed": 42,
        "val_ratio": 0.5,
        "split_seed": 42,
        "base_checkpoint_sha256": file_sha(base_model_weights),
    }
    chips = {"image": str(generate_toy_dataset["chips"])}
    labels = str(generate_toy_dataset["labels"])
    split = module.split_dataset.entrypoint(chips, labels, hp)
    return chips, labels, hp, split


@pytest.fixture(scope="session")
def trained_bytes(generate_toy_dataset, base_model_weights):
    # Fixture computes the real fit without a decorated orchestration context.
    from models.heimdall_tents.train_combined import fit

    model, _ = unpack_checkpoint(base_model_weights.read_bytes())
    hp = {"epochs": 1, "batch_size": 1, "learning_rate": 1e-5, "seed": 42, "val_ratio": 0.5, "split_seed": 42}
    chips = {"image": str(generate_toy_dataset["chips"])}
    labels = str(generate_toy_dataset["labels"])
    split = module.split_plan(chips, labels, hp)
    model, record = fit(model, module.chip_paths(chips), Path(labels), split, hp)
    return pack_checkpoint(model, training_record=record)


def test_split_dataset(inputs, local_metadata_only):
    _chips, _labels, _hp, split = inputs
    assert split["train_count"] == split["val_count"] == 2 and not split["test_count"]
    assert split["strategy"] == "disconnected_xyz_components_no_event_metadata"
    assert local_metadata_only[-1]["metadata"]["fair/split"] == split
    for names in (split["train_chip_names"], split["val_chip_names"]):
        xs = sorted(int(Path(n).stem.split("-")[1]) for n in names)
        assert xs[1] - xs[0] == 1


def test_train_model(inputs, base_model_weights, local_metadata_only):
    chips, labels, hp, split = inputs
    before = file_sha(base_model_weights)
    original, _ = unpack_checkpoint(base_model_weights.read_bytes())
    frozen = {k: checkpoint_hash(getattr(original, k)) for k in ["original", "encoder"]}
    old_head = checkpoint_hash(original.head)
    del original
    encoded = module.train_model.entrypoint(chips, labels, str(base_model_weights), hp, split)
    model, receipt = unpack_checkpoint(encoded)
    record = next(
        x["metadata"]["heimdall/training_record"]
        for x in local_metadata_only
        if "heimdall/training_record" in x.get("metadata", {})
    )
    assert record["updates"] == 2 and set(record["train_visits"]) == set(split["train_chip_names"])
    assert not set(record["train_visits"]) & set(split["val_chip_names"])
    assert len(record["losses"]) == len(record["val_losses"]) == hp["epochs"]
    expected = int(record["val_losses"][0] < record["base_val_loss"])
    assert record["selected_epoch"] == expected
    if expected:
        assert record["head_changed"] and checkpoint_hash(model.head) != old_head
        assert receipt["training_record"] == record
    else:
        assert not record["head_changed"] and checkpoint_hash(model.head) == old_head
        assert encoded == base_model_weights.read_bytes()
    assert all(checkpoint_hash(getattr(model, k)) == v for k, v in frozen.items())
    assert file_sha(base_model_weights) == before and record["config_sha256"]
    assert record["checkpoint_selection"] == "minimum_mean_masked_validation_loss"


def test_evaluate_model(inputs, trained_bytes, base_model_weights, local_metadata_only):
    chips, labels, hp, split = inputs
    metrics = module.evaluate_model.entrypoint(trained_bytes, chips, labels, hp, split, str(base_model_weights))
    assert set(metrics) == {"tent_iou", "tent_dice", "tent_recall"} and all(0 <= v <= 1 for v in metrics.values())
    evidence = next(
        m["metadata"]["heimdall/evaluation"]
        for m in local_metadata_only
        if "heimdall/evaluation" in m.get("metadata", {})
    )
    assert evidence["split"] == "val" and sum(evidence["counts"].values()) == 2 * (256 * 256 - 256 * 32)
    assert any("fair/baseline_metrics" in m.get("metadata", {}) for m in local_metadata_only)


def test_export_onnx(trained_bytes):
    model, _ = unpack_checkpoint(trained_bytes)
    encoded = module.export_onnx.entrypoint(trained_bytes)
    graph = onnx.load_from_string(encoded)
    onnx.checker.check_model(graph)
    options = SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(encoded, sess_options=options, providers=["CPUExecutionProvider"])
    x = preprocess_rgb(np.random.default_rng(42).integers(0, 256, (256, 256, 3), dtype=np.uint8))[None]
    with torch.inference_mode():
        expected = model(torch.from_numpy(x)).numpy()
    actual = session.run(None, {"image": x})[0]
    assert isinstance(actual, np.ndarray) and isinstance(expected, np.ndarray)
    assert actual.dtype == expected.dtype == np.float32
    assert session.get_inputs()[0].shape == [1, 3, 256, 256]
    np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), atol=1e-4, rtol=1e-4)
    assert np.array_equal(actual.argmax(1), expected.argmax(1))


def test_split_tamper_refused(inputs, base_model_weights):
    chips, labels, hp, split = inputs
    bad = dict(split)
    bad["train_chip_names"] = split["val_chip_names"]
    with pytest.raises(ValueError, match="split changed"):
        module.train_model.entrypoint(chips, labels, str(base_model_weights), hp, bad)


def test_changed_base_refused(inputs, base_model_weights):
    chips, labels, hp, split = inputs
    hp["base_checkpoint_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="fingerprint"):
        module.train_model.entrypoint(chips, labels, str(base_model_weights), hp, split)


def test_ignore_loss_has_no_gradient():
    z = torch.zeros((1, 2, 4, 4), requires_grad=True)
    y = torch.zeros((1, 4, 4), dtype=torch.long)
    y[:, 1, 1] = 1
    y[:, 0] = 255
    masked_loss(z, y).backward()
    assert torch.all(z.grad[:, :, 0] == 0)
    assert z.grad[0, 1, 1, 1] < 0 and z.grad[0, 1, 2, 2] > 0
    with pytest.raises(ValueError):
        masked_loss(z, torch.full_like(y, 255))


def test_two_chip_batch_uses_accumulation(inputs, base_model_weights, local_metadata_only):
    chips, labels, hp, split = inputs
    hp["batch_size"] = 2
    encoded = module.train_model.entrypoint(chips, labels, str(base_model_weights), hp, split)
    record = next(
        x["metadata"]["heimdall/training_record"]
        for x in local_metadata_only
        if "heimdall/training_record" in x.get("metadata", {})
    )
    assert record["updates"] == 1 and len(record["train_visits"]) == 2
    assert set(record["train_visits"]) == set(split["train_chip_names"])
    assert record["frozen_branches_unchanged"]
    assert record["head_changed"] == (record["val_losses"][0] < record["base_val_loss"])
    assert (encoded == base_model_weights.read_bytes()) == (record["selected_epoch"] == 0)


def test_no_tent_reference_does_not_create_perfect_iou(tmp_path, monkeypatch):
    import rasterio
    from rasterio.transform import from_origin

    from models.heimdall_tents.train_combined import score

    p = tmp_path / "OAM-0-0-20.tif"
    with rasterio.open(
        p,
        "w",
        driver="GTiff",
        width=256,
        height=256,
        count=3,
        dtype="uint8",
        crs="EPSG:4326",
        transform=from_origin(0, 1, 0.001, 0.001),
    ) as f:
        f.write(np.zeros((3, 256, 256), np.uint8))
    labels = tmp_path / "labels.geojson"
    labels.write_text(json.dumps({"type": "FeatureCollection", "features": []}))

    from models.heimdall_tents import coverage_adapter as ca

    monkeypatch.setattr(ca, "COMPLETE", frozenset({(ca.digest(labels.read_bytes()), ca.roster([p]))}))
    ca.preflight([p], labels, {})

    class Background(torch.nn.Module):
        def forward(self, x):
            z = x.new_zeros((1, 2, 256, 256))
            z[:, 0] = 8
            return z

    metrics, counts = score(Background(), [p], labels, [p.name])
    assert counts == {"tn": 65536, "fp": 0, "fn": 0, "tp": 0}
    assert metrics == {"tent_iou": 0.0, "tent_dice": 0.0, "tent_recall": 0.0}
