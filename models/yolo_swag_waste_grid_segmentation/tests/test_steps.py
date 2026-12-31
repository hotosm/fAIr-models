"""High-level tests for the four waste-grid pipeline stages.

The toy data is deliberately easy: bright grid cells are waste and dark cells
are background.  Together, these tests describe the normal pipeline flow:
split data, train a classifier, evaluate it, then export and use it.
"""

from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
from shapely.geometry import shape

from fair.stac.splits import split_areas


def test_split_dataset(
    toy_chips: Path,
    toy_labels: Path,
    base_hyperparameters: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Split the labelled grid cells into train, validation, and test folders."""
    import tempfile

    from models.yolo_swag_waste_grid_segmentation.pipeline import CLASS_NAMES, split_dataset

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    info = split_dataset.entrypoint(
        dataset_chips={"image": str(toy_chips)},
        dataset_labels=str(toy_labels),
        hyperparameters=base_hyperparameters,
    )

    assert info["strategy"] == "spatial"
    assert info["train_count"] > 0
    assert info["val_count"] > 0
    assert info["test_count"] > 0
    yolo_dir = Path(info["_yolo_dir"])
    for split in ("train", "val", "test"):
        for class_name in CLASS_NAMES:
            assert list((yolo_dir / split / class_name).glob("cell_*.png"))

    train_cells = {image.stem for image in (yolo_dir / "train").rglob("cell_*.png")}
    val_cells = {image.stem for image in (yolo_dir / "val").rglob("cell_*.png")}
    test_cells = {image.stem for image in (yolo_dir / "test").rglob("cell_*.png")}
    assert train_cells.isdisjoint(val_cells)
    assert train_cells.isdisjoint(test_cells)
    assert val_cells.isdisjoint(test_cells)
    assert not list(tmp_path.glob("yolo_cls_mosaic_*"))
    areas = {f["properties"]["ml-aoi:split"]: shape(f["geometry"]) for f in split_areas(info)["features"]}
    assert sorted(areas) == ["test", "train", "validate"]
    assert not areas["test"].intersects(areas["train"]) and not areas["test"].intersects(areas["validate"])


def test_split_dataset_says_why_a_split_has_no_cells(
    toy_chips: Path,
    toy_labels: Path,
    base_hyperparameters: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Labels much smaller than a cell leave a split empty; the error names the cell size, not a missing folder."""
    from models.yolo_swag_waste_grid_segmentation import pipeline

    empty = {name: 0 for name in pipeline.CLASS_NAMES}
    monkeypatch.setattr(
        pipeline,
        "_prepare_yolo_classification_dataset",
        lambda *args, **kwargs: (tmp_path, {"background": 0, "waste": 1}, empty, empty),
    )
    with pytest.raises(ValueError, match=r"val, test split at cell_size_m=5 "):
        pipeline.split_dataset.entrypoint(
            dataset_chips={"image": str(toy_chips)},
            dataset_labels=str(toy_labels),
            hyperparameters=base_hyperparameters,
        )


def test_split_dataset_names_each_cell_by_the_chip_whose_split_it_took(
    toy_chips: Path,
    toy_labels: Path,
    base_hyperparameters: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tempfile

    from fair.stac.splits import chip_tile
    from models.yolo_swag_waste_grid_segmentation.pipeline import cell_chip, split_dataset

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    info = split_dataset.entrypoint(
        dataset_chips={"image": str(toy_chips)},
        dataset_labels=str(toy_labels),
        hyperparameters=base_hyperparameters,
    )

    yolo_dir = Path(info["_yolo_dir"])
    for split in ("train", "val", "test"):
        chips = {"-".join(map(str, chip_tile(name))) for name in info[f"{split}_chip_names"]}
        cells = {cell_chip(image) for image in (yolo_dir / split).rglob("cell_*.png")}
        assert cells and cells <= chips


def test_split_dataset_reads_geopackage_labels_in_another_crs(
    toy_chips: Path,
    toy_labels: Path,
    base_hyperparameters: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tempfile

    import geopandas as gpd

    from models.yolo_swag_waste_grid_segmentation.pipeline import resolve_label_file, split_dataset

    labels_dir = tmp_path / "labels"
    labels_dir.mkdir()
    gpd.read_file(resolve_label_file(str(toy_labels))).to_crs("EPSG:3857").to_file(labels_dir / "labels.gpkg")
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    info = split_dataset.entrypoint(
        dataset_chips={"image": str(toy_chips)},
        dataset_labels=str(labels_dir),
        hyperparameters=base_hyperparameters,
    )

    assert info["class_shares"]


def test_train_model(
    toy_chips: Path,
    toy_labels: Path,
    base_hyperparameters: dict[str, Any],
    pretrained_weights: str,
) -> None:
    """Train from the public checkpoint and return a reloadable classifier."""
    from models.yolo_swag_waste_grid_segmentation.pipeline import (
        CLASS_NAMES,
        _restore_checkpoint,
        split_dataset,
        train_model,
    )

    split_info = split_dataset.entrypoint(
        dataset_chips={"image": str(toy_chips)},
        dataset_labels=str(toy_labels),
        hyperparameters=base_hyperparameters,
    )
    model_bytes = train_model.entrypoint(
        dataset_chips={"image": str(toy_chips)},
        dataset_labels=str(toy_labels),
        base_model_weights=pretrained_weights,
        hyperparameters=base_hyperparameters,
        split_info=split_info,
        num_classes=len(CLASS_NAMES),
    )

    assert model_bytes
    model = _restore_checkpoint(model_bytes)
    assert model.task == "classify"
    assert [model.names[index] for index in range(len(CLASS_NAMES))] == list(CLASS_NAMES)


def test_evaluate_model(
    toy_chips: Path,
    toy_labels: Path,
    base_hyperparameters: dict[str, Any],
    pretrained_weights: str,
) -> None:
    """Evaluate a valid classifier and return its accuracy metric."""
    from models.yolo_swag_waste_grid_segmentation.pipeline import evaluate_model, split_dataset

    split_info = split_dataset.entrypoint(
        dataset_chips={"image": str(toy_chips)},
        dataset_labels=str(toy_labels),
        hyperparameters=base_hyperparameters,
    )
    from models.yolo_swag_waste_grid_segmentation import pipeline

    with (
        patch.object(pipeline, "log_baseline_metrics") as log_baseline,
        patch.object(pipeline, "log_metric_intervals") as log_intervals,
        patch.object(pipeline, "block_intervals", wraps=pipeline.block_intervals) as intervals,
        patch.object(pipeline, "_restore_checkpoint", wraps=pipeline._restore_checkpoint) as restore,
    ):
        metrics = evaluate_model.entrypoint(
            trained_model=Path(pretrained_weights).read_bytes(),
            dataset_chips={"image": str(toy_chips)},
            dataset_labels=str(toy_labels),
            hyperparameters=base_hyperparameters,
            split_info=split_info,
            base_model_weights=pretrained_weights,
        )

    assert set(metrics) == {"accuracy", "waste_precision", "waste_recall", "waste_f1"}
    assert all(0.0 <= value <= 1.0 for value in metrics.values())
    assert log_baseline.call_args.args[0] == metrics
    assert isinstance(restore.call_args_list[0].args[0], bytes)
    assert Path(restore.call_args_list[1].args[0]).read_bytes() == Path(pretrained_weights).read_bytes()
    counts, scores, block_size, baseline_counts = intervals.call_args.args
    assert block_size == split_info["block_size"]
    assert sum(chip["total"] for chip in counts.values()) == split_info["test_count"]
    assert set(baseline_counts) == set(counts)
    summed = {key: sum(chip[key] for chip in counts.values()) for key in next(iter(counts.values()))}
    assert scores(summed) == metrics
    # The toy test split is one group of touching blocks, which gives no interval.
    logged = log_intervals.call_args.args[0]
    assert (logged["groups"], logged["metrics"]) == (1, {})


def test_export_onnx(
    pretrained_weights: str,
) -> None:
    """Export the public classifier and use its ONNX session for grid predictions."""
    import onnx
    import onnxruntime as ort

    from models.yolo_swag_waste_grid_segmentation.pipeline import export_onnx

    onnx_bytes = export_onnx.entrypoint(trained_model=Path(pretrained_weights).read_bytes())

    assert onnx_bytes
    model = onnx.load_from_string(onnx_bytes)
    assert len(model.graph.input) == 1
    assert len(model.graph.output) == 1

    session = ort.InferenceSession(onnx_bytes, providers=["CPUExecutionProvider"])
    output = session.run(
        None,
        {session.get_inputs()[0].name: np.zeros((1, 3, 128, 128), dtype=np.float32)},
    )[0]
    assert isinstance(output, np.ndarray)
    assert output.shape == (1, 2)
    assert np.isfinite(output).all()


def test_load_labels_rejects_labels_without_a_label_column(tmp_path: Path) -> None:
    import json

    import pytest

    from models.yolo_swag_waste_grid_segmentation.pipeline import load_labels

    ring = [[0.0, 0.0], [0.001, 0.0], [0.001, 0.001], [0.0, 0.0]]
    feature = {
        "type": "Feature",
        "properties": {"class": "waste"},
        "geometry": {"type": "Polygon", "coordinates": [ring]},
    }
    labels = tmp_path / "labels.geojson"
    labels.write_text(json.dumps({"type": "FeatureCollection", "features": [feature]}))

    with pytest.raises(ValueError, match="no `label` column"):
        load_labels(labels, "EPSG:3857")


def test_waste_scores_read_the_confusion_matrix_as_predicted_by_true() -> None:
    from models.yolo_swag_waste_grid_segmentation.pipeline import waste_scores

    # Rows are predicted classes, columns true classes: 6 true waste cells, 4 predicted waste cells, 3 correct.
    confusion = np.array([[10, 3], [1, 3]])

    scores = waste_scores(confusion)

    assert scores == pytest.approx({"waste_precision": 0.75, "waste_recall": 0.5, "waste_f1": 0.6})


def test_chip_counts_summed_give_the_scores_of_the_whole_test_split(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from models.yolo_swag_waste_grid_segmentation.pipeline import (
        CLASS_NAMES,
        chip_counts,
        count_scores,
        waste_scores,
    )

    # (chip, true class, predicted class) for each test cell, over three chips.
    cells = [
        ("10-20-22", "waste", "waste"),
        ("10-20-22", "waste", "background"),
        ("10-20-22", "background", "background"),
        ("11-20-22", "waste", "waste"),
        ("11-20-22", "background", "waste"),
        ("11-20-22", "background", "background"),
        ("12-21-22", "waste", "background"),
        ("12-21-22", "background", "background"),
        ("12-21-22", "waste", "waste"),
        ("12-21-22", "background", "background"),
    ]
    predicted_by_path = {}
    for index, (chip, actual, predicted) in enumerate(cells):
        path = tmp_path / "test" / actual / f"cell_{index:08d}_{chip}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        predicted_by_path[str(path)] = CLASS_NAMES.index(predicted)

    def predict(sources: list[str], **_: Any) -> list[SimpleNamespace]:
        return [
            SimpleNamespace(path=source, probs=SimpleNamespace(top1=predicted_by_path[source])) for source in sources
        ]

    counts = chip_counts(SimpleNamespace(predict=predict), tmp_path / "test", 128)

    assert sorted(counts) == ["10-20-22", "11-20-22", "12-21-22"]
    summed = {key: sum(chip[key] for chip in counts.values()) for key in counts["10-20-22"]}
    confusion = np.zeros((2, 2))
    for _, actual, predicted in cells:
        confusion[CLASS_NAMES.index(predicted), CLASS_NAMES.index(actual)] += 1
    accuracy = sum(actual == predicted for _, actual, predicted in cells) / len(cells)
    assert count_scores(summed) == pytest.approx({"accuracy": accuracy, **waste_scores(confusion)})
    assert count_scores(summed) == pytest.approx(
        {"accuracy": 0.7, "waste_precision": 0.75, "waste_recall": 0.6, "waste_f1": 2 / 3}
    )


def test_waste_scores_are_zero_when_no_cell_is_predicted_waste() -> None:
    from models.yolo_swag_waste_grid_segmentation.pipeline import waste_scores

    assert waste_scores(np.array([[10, 3], [0, 0]])) == {"waste_precision": 0.0, "waste_recall": 0.0, "waste_f1": 0.0}


def test_waste_scores_fail_without_waste_cells_in_the_test_split() -> None:
    from models.yolo_swag_waste_grid_segmentation.pipeline import waste_scores

    with pytest.raises(ValueError, match="no waste cells"):
        waste_scores(np.array([[10, 0], [2, 0]]))


def test_loss_history_without_a_results_file_fails(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from models.yolo_swag_waste_grid_segmentation.pipeline import _log_yolo_loss_history

    with pytest.raises(FileNotFoundError, match="no loss history"):
        _log_yolo_loss_history(SimpleNamespace(trainer=SimpleNamespace(save_dir=tmp_path)))


def test_loss_history_without_loss_columns_fails(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from models.yolo_swag_waste_grid_segmentation.pipeline import _log_yolo_loss_history

    (tmp_path / "results.csv").write_text("epoch, metrics/accuracy_top1\n1, 0.9\n")

    with pytest.raises(ValueError, match="no train/loss and val/loss columns"):
        _log_yolo_loss_history(SimpleNamespace(trainer=SimpleNamespace(save_dir=tmp_path)))


def test_loss_history_without_epochs_fails(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from models.yolo_swag_waste_grid_segmentation.pipeline import _log_yolo_loss_history

    (tmp_path / "results.csv").write_text("epoch, train/loss, val/loss\n")

    with pytest.raises(ValueError, match="has no epochs"):
        _log_yolo_loss_history(SimpleNamespace(trainer=SimpleNamespace(save_dir=tmp_path)))


def test_run_inference_predicts_a_large_area_block_by_block(block_tile_counts) -> None:
    from models.yolo_swag_waste_grid_segmentation import pipeline

    assert block_tile_counts(pipeline, "image") == [256, 96, 96, 36]
