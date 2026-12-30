"""Step tests for yolo-rooftop-tank-detection.

Each test runs the real @step entrypoint against toy OAM chips + rotated-box labels. Base weights are a
random-init YOLO26n, so the tests are offline; accuracy is not under test. Telemetry sinks (zenml/mlflow) are
no-ops via models/conftest.py.
"""

from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest


def _split(toy_chips: Path, toy_labels: Path, hyperparameters: dict[str, Any]) -> dict[str, Any]:
    from models.yolo_rooftop_tank_detection.pipeline import split_dataset

    return split_dataset.entrypoint(
        dataset_chips={"image": str(toy_chips)},
        dataset_labels=str(toy_labels),
        hyperparameters=hyperparameters,
    )


def test_split_dataset(toy_chips: Path, toy_labels: Path, step_hyperparameters: dict[str, Any]) -> None:
    info = _split(toy_chips, toy_labels, step_hyperparameters)

    assert info["strategy"] == "spatial"
    assert 0 < info["val_ratio"] < 1
    assert info["train_count"] > 0
    assert info["val_count"] > 0
    assert info["test_count"] > 0
    assert info["train_count"] + info["val_count"] + info["test_count"] == len(list(toy_chips.glob("*.tif")))
    assert info["train_boxes"] == 3 * info["train_count"]
    train, val, test = (set(info[f"{s}_chip_names"]) for s in ("train", "val", "test"))
    assert train.isdisjoint(val) and train.isdisjoint(test) and val.isdisjoint(test)
    assert _split(toy_chips, toy_labels, step_hyperparameters) == info


def test_split_dataset_rejects_non_oam_names(tmp_path: Path, toy_labels: Path) -> None:
    from models.yolo_rooftop_tank_detection.pipeline import split_dataset

    (tmp_path / "chip_0.tif").write_bytes(b"")
    with pytest.raises(ValueError, match="OAM-<x>-<y>-<z>"):
        split_dataset.entrypoint(
            dataset_chips={"image": str(tmp_path)}, dataset_labels=str(toy_labels), hyperparameters={}
        )


def test_spatial_block_split_shrinks_blocks_for_small_datasets() -> None:
    from models.yolo_rooftop_tank_detection.pipeline import spatial_block_split

    names = [f"OAM-{100 + x}-{200 + y}-22.tif" for x in range(4) for y in range(4)]  # one 8x8 block
    splits, block_size = spatial_block_split(names, val_ratio=0.2, test_ratio=0.1, seed=42, block_size=8)

    assert block_size < 8
    assert all(splits[s] for s in ("train", "val", "test"))
    assert sorted(name for split in splits.values() for name in split) == sorted(names)


def test_read_labels_rejects_multiple_files(tmp_path: Path, toy_labels: Path) -> None:
    from models.yolo_rooftop_tank_detection.pipeline import _read_labels

    content = (toy_labels / "labels.geojson").read_text()
    for name in ("area_a.geojson", "area_b.geojson"):
        (tmp_path / name).write_text(content)
    with pytest.raises(ValueError, match=r"found 2: area_a\.geojson, area_b\.geojson"):
        _read_labels(str(tmp_path))


def test_chip_boxes_clip_and_normalise(toy_chips: Path, toy_labels: Path) -> None:
    from models.yolo_rooftop_tank_detection.pipeline import _read_labels, chip_boxes
    from models.yolo_rooftop_tank_detection.tests.conftest import TANK_CENTRES_PX, TANK_PX

    chip = sorted(toy_chips.glob("*.tif"))[0]
    boxes = sorted(chip_boxes(chip, _read_labels(str(toy_labels)), min_visibility=0.3))
    expected = sorted((cx / 256, cy / 256, TANK_PX / 256, TANK_PX / 256) for cx, cy in TANK_CENTRES_PX)
    assert np.allclose(boxes, expected, atol=2 / 256)


def test_train_model(
    toy_chips: Path, toy_labels: Path, base_weights: str, step_hyperparameters: dict[str, Any]
) -> None:
    from models.yolo_rooftop_tank_detection.pipeline import _restore_checkpoint, train_model

    split_info = _split(toy_chips, toy_labels, step_hyperparameters)
    model_bytes = train_model.entrypoint(
        dataset_chips={"image": str(toy_chips)},
        dataset_labels=str(toy_labels),
        base_model_weights=base_weights,
        hyperparameters=step_hyperparameters,
        split_info=split_info,
        num_classes=1,
    )

    assert isinstance(model_bytes, bytes) and model_bytes
    model = _restore_checkpoint(model_bytes)
    assert model.task == "detect"
    assert model.names == {0: "rooftop_tank"}


def test_train_model_requires_single_class(
    toy_chips: Path, toy_labels: Path, base_weights: str, step_hyperparameters: dict[str, Any]
) -> None:
    from models.yolo_rooftop_tank_detection.pipeline import train_model

    with pytest.raises(ValueError, match="single-class"):
        train_model.entrypoint(
            dataset_chips={"image": str(toy_chips)},
            dataset_labels=str(toy_labels),
            base_model_weights=base_weights,
            hyperparameters=step_hyperparameters,
            split_info=_split(toy_chips, toy_labels, step_hyperparameters),
            num_classes=2,
        )


def test_evaluate_model(
    toy_chips: Path, toy_labels: Path, base_weights: str, step_hyperparameters: dict[str, Any]
) -> None:
    from models.yolo_rooftop_tank_detection import pipeline
    from models.yolo_rooftop_tank_detection.pipeline import evaluate_model, train_model

    split_info = _split(toy_chips, toy_labels, step_hyperparameters)
    model_bytes = train_model.entrypoint(
        dataset_chips={"image": str(toy_chips)},
        dataset_labels=str(toy_labels),
        base_model_weights=base_weights,
        hyperparameters=step_hyperparameters,
        split_info=split_info,
        num_classes=1,
    )
    with (
        patch.object(pipeline, "log_baseline_metrics") as log_baseline,
        patch.object(pipeline, "_restore_checkpoint", wraps=pipeline._restore_checkpoint) as restore,
    ):
        metrics = evaluate_model.entrypoint(
            trained_model=model_bytes,
            dataset_chips={"image": str(toy_chips)},
            dataset_labels=str(toy_labels),
            hyperparameters=step_hyperparameters,
            split_info=split_info,
            base_model_weights=base_weights,
        )

    assert set(metrics) == {"precision", "recall", "map50", "map50_95"}
    assert all(0.0 <= value <= 1.0 for value in metrics.values())
    assert set(log_baseline.call_args.args[0]) == set(metrics)
    assert [call.args[0] for call in restore.call_args_list] == [model_bytes, Path(base_weights)]


def test_export_onnx(base_weights: str, step_hyperparameters: dict[str, Any]) -> None:
    import onnx
    import onnxruntime as ort

    from models.yolo_rooftop_tank_detection.pipeline import export_onnx, postprocess

    onnx_bytes = export_onnx.entrypoint(
        trained_model=Path(base_weights).read_bytes(), hyperparameters=step_hyperparameters
    )

    assert isinstance(onnx_bytes, bytes)
    onnx.checker.check_model(onnx.load_from_string(onnx_bytes))
    session = ort.InferenceSession(onnx_bytes, providers=["CPUExecutionProvider"])
    size = step_hyperparameters["chip_size"]
    assert session.get_inputs()[0].shape == [1, 3, size, size]
    raw = np.asarray(
        session.run(None, {session.get_inputs()[0].name: np.zeros((1, 3, size, size), dtype=np.float32)})[0]
    )
    num_classes = 80  # COCO head of the random-init base
    anchors = sum((size // stride) ** 2 for stride in (8, 16, 32))
    assert raw.shape == (1, 4 + num_classes, anchors)  # the raw head postprocess reads, not the NMS-free one
    assert isinstance(postprocess(raw, confidence_threshold=0.0), list)
