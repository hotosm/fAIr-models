"""Step tests for ltdetr-pothole on toy z22 chips. The base checkpoint is an LT-DETR with a randomly initialised
DINOv3 ConvNeXt-Tiny backbone, trained here for one step, so nothing is downloaded."""

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from fair.params import training_params

TRAINING_HYPERPARAMETERS = training_params(
    json.loads((Path(__file__).parents[1] / "stac-item.json").read_text())["properties"]["mlm:hyperparameters"]
)
QUICK = {**TRAINING_HYPERPARAMETERS, "epochs": 1, "batch_size": 2}
METRICS = {"f2", "precision", "recall", "map25"}
RANDOM_MODEL = "dinov3/convnext-tiny-notpretrained-ltdetr"


@pytest.fixture(scope="session")
def pretrained_weights(tmp_path_factory: pytest.TempPathFactory, toy_chips: Path, toy_labels: Path) -> str:
    import lightly_train
    from pothole_detr.config import load
    from pothole_detr.data import label_boxes, polygon_rings, read_image
    from pothole_detr.finetune import write_coco

    config = load()
    root = tmp_path_factory.mktemp("weights")
    image = read_image(sorted(toy_chips.glob("OAM-*.tif"))[:1], config.tiling)
    sources = [(image, label_boxes(polygon_rings(toy_labels / "labels.geojson"), image))]
    annotations = write_coco(sources, root / "coco", config.tiling, config.evaluation.min_visible)
    split = {"annotations": str(annotations), "images": str(annotations.parent / "images")}
    lightly_train.train_object_detection(
        out=root / "run",
        data={"format": "coco", "train": split, "val": split},
        model=RANDOM_MODEL,
        steps=1,
        batch_size=1,
        transform_args={"image_size": (config.tiling.window, config.tiling.window)},
        # A one-step run leaves the default flat-cosine schedule no cosine phase.
        model_args={"scheduler_name": "linear"},
        overwrite=True,
    )
    return str(root / "run" / "exported_models" / "exported_last.pt")


@pytest.fixture
def split_info(toy_chips: Path, toy_labels: Path) -> dict[str, Any]:
    from models.ltdetr_pothole.pipeline import split_dataset

    return split_dataset.entrypoint(
        dataset_chips={"image": str(toy_chips)},
        dataset_labels=str(toy_labels),
        hyperparameters=TRAINING_HYPERPARAMETERS,
    )


def _block_x(name: str) -> int:
    return int(name.split("-")[1]) // 8


def test_split_dataset(split_info: dict[str, Any]) -> None:
    """Validation is one tile block, with at least one block of ground between it and every train chip."""
    train, val = split_info["train_chip_names"], split_info["val_chip_names"]
    assert (split_info["train_count"], split_info["val_count"]) == (len(train), len(val))
    assert len(val) == 1 and train
    assert all(abs(_block_x(name) - _block_x(val[0])) > 1 for name in train)
    assert split_info["strategy"] == "spatial"


def test_split_dataset_keeps_each_tile_block_in_one_split_and_skips_unlabelled_blocks(
    tmp_path: Path, toy_chips: Path, toy_labels: Path
) -> None:
    from models.ltdetr_pothole.pipeline import split_dataset

    for chip in toy_chips.glob("OAM-*.tif"):
        _, x, y, zoom = chip.stem.split("-")
        for dx in (0, 7):
            (tmp_path / f"OAM-{int(x) + dx}-{y}-{zoom}.tif").touch()
    unlabelled = {f"OAM-{x}-0-22.tif" for x in (0, 1)}
    for name in unlabelled:
        (tmp_path / name).touch()

    info = split_dataset.entrypoint(
        dataset_chips={"image": str(tmp_path)},
        dataset_labels=str(toy_labels),
        hyperparameters={**TRAINING_HYPERPARAMETERS, "val_ratio": 0.4},
    )

    val_blocks = {_block_x(name) for name in info["val_chip_names"]}
    assert info["val_count"] == 2 * len(val_blocks) == 4
    assert max(val_blocks) - min(val_blocks) == 1
    assert all(_block_x(name) not in val_blocks for name in info["train_chip_names"])
    assert unlabelled.isdisjoint(info["train_chip_names"] + info["val_chip_names"])


def test_split_dataset_rejects_a_val_ratio_that_leaves_no_train_block(toy_chips: Path, toy_labels: Path) -> None:
    from models.ltdetr_pothole.pipeline import split_dataset

    with pytest.raises(ValueError, match="no labelled block for train"):
        split_dataset.entrypoint(
            dataset_chips={"image": str(toy_chips)},
            dataset_labels=str(toy_labels),
            hyperparameters={**TRAINING_HYPERPARAMETERS, "val_ratio": 0.84},
        )


def test_split_dataset_rejects_labels_of_another_class(tmp_path: Path, toy_chips: Path, toy_labels: Path) -> None:
    from models.ltdetr_pothole.pipeline import split_dataset

    labels = json.loads((toy_labels / "labels.geojson").read_text())
    labels["features"][0]["properties"]["label"] = 0
    (tmp_path / "labels.geojson").write_text(json.dumps(labels))
    with pytest.raises(ValueError, match="label=1"):
        split_dataset.entrypoint(
            dataset_chips={"image": str(toy_chips)},
            dataset_labels=str(tmp_path),
            hyperparameters=TRAINING_HYPERPARAMETERS,
        )


def test_train_model(
    monkeypatch: pytest.MonkeyPatch,
    toy_chips: Path,
    toy_labels: Path,
    pretrained_weights: str,
    split_info: dict[str, Any],
    tmp_path: Path,
) -> None:
    import lightly_train

    from models.ltdetr_pothole import pipeline

    history = []
    monkeypatch.setattr(pipeline, "log_loss_history", lambda train, val: history.append((train, val)))
    checkpoint = pipeline.train_model.entrypoint(
        dataset_chips={"image": str(toy_chips)},
        dataset_labels=str(toy_labels),
        base_model_weights=pretrained_weights,
        hyperparameters=QUICK,
        split_info=split_info,
        num_classes=1,
    )

    (tmp_path / "model.pt").write_bytes(checkpoint)
    assert lightly_train.load_model(str(tmp_path / "model.pt"), device="cpu") is not None
    [(train_losses, val_losses)] = history
    assert train_losses and val_losses
    assert all(loss > 0 for loss in train_losses + val_losses)


@pytest.mark.parametrize(("kept", "reverted"), [("base", True), ("tuned", False)])
def test_train_model_ships_the_base_checkpoint_only_when_fine_tuning_does_not_improve_val_f2(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    toy_chips: Path,
    toy_labels: Path,
    split_info: dict[str, Any],
    kept: str,
    reverted: bool,
) -> None:
    from pothole_detr import finetune as tuning

    from models.ltdetr_pothole import pipeline

    base, tuned = tmp_path / "base.pt", tmp_path / "tuned.pt"
    base.write_bytes(b"base")
    tuned.write_bytes(b"tuned")
    settings = []

    def fake_finetune(base_path: Path, train: Path, val: Path, out: Path, chosen: Any) -> tuple[Path, Any]:
        settings.append(chosen)
        assert json.loads(train.read_text())["annotations"] and json.loads(val.read_text())["annotations"]
        return (base_path if kept == "base" else tuned), tuning.Scores(0.5, 0.5, 0.5, 0.3, 0.5)

    logged: list[dict[str, Any]] = []
    monkeypatch.setattr(tuning, "finetune", fake_finetune)
    monkeypatch.setattr(tuning, "loss_history", lambda run: ([1.0], [1.0]))
    monkeypatch.setattr(pipeline, "log_metadata", lambda metadata: logged.append(metadata))

    checkpoint = pipeline.train_model.entrypoint(
        dataset_chips={"image": str(toy_chips)},
        dataset_labels=str(toy_labels),
        base_model_weights=str(base),
        hyperparameters=TRAINING_HYPERPARAMETERS,
        split_info=split_info,
        num_classes=1,
    )

    assert checkpoint == kept.encode()
    assert ({"fair/finetune_reverted_to_baseline": True} in logged) == reverted
    [chosen] = settings
    assert chosen.finetune.batch_size * chosen.finetune.accumulation == 32
    assert chosen.finetune.num_workers == 0


def test_train_model_rejects_a_class_count_other_than_one(
    toy_chips: Path, toy_labels: Path, split_info: dict[str, Any]
) -> None:
    from models.ltdetr_pothole.pipeline import train_model

    with pytest.raises(ValueError, match="num_classes=2"):
        train_model.entrypoint(
            dataset_chips={"image": str(toy_chips)},
            dataset_labels=str(toy_labels),
            base_model_weights="unused.pt",
            hyperparameters=QUICK,
            split_info=split_info,
            num_classes=2,
        )


def test_train_model_rejects_a_batch_size_that_does_not_divide_32(
    toy_chips: Path, toy_labels: Path, split_info: dict[str, Any]
) -> None:
    from models.ltdetr_pothole.pipeline import train_model

    with pytest.raises(ValueError, match="must divide 32"):
        train_model.entrypoint(
            dataset_chips={"image": str(toy_chips)},
            dataset_labels=str(toy_labels),
            base_model_weights="unused.pt",
            hyperparameters={**QUICK, "batch_size": 3},
            split_info=split_info,
            num_classes=1,
        )


def test_evaluate_model(pretrained_weights: str, toy_chips: Path, toy_labels: Path, split_info: dict[str, Any]) -> None:
    from pothole_detr import finetune as tuning

    from models.ltdetr_pothole.pipeline import evaluate_model

    with (
        patch("models.ltdetr_pothole.pipeline.log_baseline_metrics") as log_baseline,
        patch.object(tuning, "evaluate", wraps=tuning.evaluate) as evaluate,
    ):
        metrics = evaluate_model.entrypoint(
            trained_model=Path(pretrained_weights).read_bytes(),
            dataset_chips={"image": str(toy_chips)},
            dataset_labels=str(toy_labels),
            hyperparameters=QUICK,
            split_info=split_info,
            base_model_weights=pretrained_weights,
        )

    assert set(metrics) == set(log_baseline.call_args.args[0]) == METRICS
    assert all(0.0 <= value <= 1.0 for value in metrics.values())
    assert [Path(call.args[0]) == Path(pretrained_weights) for call in evaluate.call_args_list] == [False, True]


def test_export_onnx(pretrained_weights: str) -> None:
    import numpy as np
    import onnx
    import onnxruntime

    from models.ltdetr_pothole.pipeline import export_onnx

    onnx_bytes = export_onnx.entrypoint(trained_model=Path(pretrained_weights).read_bytes())

    graph = onnx.load_from_string(onnx_bytes).graph
    assert [node.name for node in graph.input] == ["images"]
    assert [node.name for node in graph.output] == ["logits", "boxes"]
    session = onnxruntime.InferenceSession(onnx_bytes, providers=["CPUExecutionProvider"])
    logits, boxes = session.run(None, {"images": np.zeros((1, 3, 1024, 1024), dtype=np.float32)})
    assert (np.asarray(logits).shape, np.asarray(boxes).shape) == ((1, 300, 1), (1, 300, 4))


def test_run_inference_predicts_a_large_area_block_by_block(block_tile_counts) -> None:
    from models.ltdetr_pothole import pipeline

    assert block_tile_counts(pipeline, "image") == [256, 96, 96, 36]
