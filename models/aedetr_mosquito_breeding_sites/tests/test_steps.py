import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import geopandas as gpd
import mercantile
import numpy as np
import pytest
from onnxruntime import InferenceSession
from shapely.geometry import box

from models.aedetr_mosquito_breeding_sites import finetune, pipeline
from models.aedetr_mosquito_breeding_sites.finetune import create_model, load_best_epoch
from models.aedetr_mosquito_breeding_sites.predict import CLASS_NAMES


@pytest.fixture()
def dataset(toy_chips: Path, toy_labels: Path) -> dict[str, Any]:
    return {"dataset_chips": {"image": str(toy_chips)}, "dataset_labels": str(toy_labels)}


def blocks_of(chip_names: list[str]) -> set[tuple[int, int]]:
    tiles = [name.split("-") for name in chip_names]
    return {(int(x) // 4, int(y) // 4) for _, x, y, _ in tiles}


def test_split_dataset(dataset: dict[str, Any], toy_chips: Path, base_hyperparameters: dict[str, Any]) -> None:
    split_info = pipeline.split_dataset.entrypoint(**dataset, hyperparameters=base_hyperparameters)

    splits = [split_info[f"{split}_chip_names"] for split in ("train", "val", "test")]
    assert all(splits)
    names = [name for split in splits for name in split]
    assert sorted(names) == sorted(path.name for path in toy_chips.iterdir())
    assert sum(len(blocks_of(split)) for split in splits) == len(blocks_of(names))


def test_split_dataset_uses_the_connected_area_with_the_most_even_classes(tmp_path: Path) -> None:
    # A row of tile blocks with one chip each. Only blocks 11 to 13 hold one of the five tires and water tanks each.
    block_labels = [0, 0, 0, 0, 2, 2, 2, 2, None, None, None, 0, None, 2, None]
    for i in range(len(block_labels)):
        (tmp_path / f"OAM-{i * 4}-0-19.tif").touch()
    tiles = [box(*mercantile.bounds(i * 4, 0, 19)) for i in range(len(block_labels))]
    labels = gpd.GeoDataFrame({"label": block_labels}, geometry=tiles, crs=4326).dropna().astype({"label": int})
    labels.to_file(tmp_path / "labels.geojson")

    split_info = pipeline.split_dataset.entrypoint(
        {"image": str(tmp_path)}, str(tmp_path), {"val_ratio": 0.2, "test_ratio": 0.1}
    )

    assert sorted(split_info["val_chip_names"]) == ["OAM-44-0-19.tif", "OAM-48-0-19.tif", "OAM-52-0-19.tif"]
    assert split_info["train_count"] == 10


def test_split_dataset_leaves_a_gap_around_test(tmp_path: Path) -> None:
    # A row of five tile blocks with four chips each, all with a tire.
    tiles = [mercantile.Tile(x, 0, 19) for x in range(20)]
    for tile in tiles:
        (tmp_path / f"OAM-{tile.x}-{tile.y}-{tile.z}.tif").touch()
    labels = gpd.GeoDataFrame(
        {"label": [0] * len(tiles)}, geometry=[box(*mercantile.bounds(tile)) for tile in tiles], crs=4326
    )
    labels.to_file(tmp_path / "labels.geojson")

    def distance_to_test(gap_tiles: int) -> int:
        split_info = pipeline.split_dataset.entrypoint(
            {"image": str(tmp_path)}, str(tmp_path), {"gap_tiles": gap_tiles}
        )
        others = split_info["train_chip_names"] + split_info["val_chip_names"]
        test_columns, other_columns = (
            [int(name.split("-")[1]) for name in names] for names in (split_info["test_chip_names"], others)
        )
        return min(abs(test - other) for test in test_columns for other in other_columns)

    assert distance_to_test(0) == 1
    assert distance_to_test(2) == 3


def test_train_model(dataset: dict[str, Any], pretrained_weights: str) -> None:
    hyperparameters = {"epochs": 1, "batch_size": 1}
    split_info = pipeline.split_dataset.entrypoint(**dataset, hyperparameters=hyperparameters)
    trained_model = pipeline.train_model.entrypoint(
        **dataset,
        base_model_weights=pretrained_weights,
        hyperparameters=hyperparameters,
        split_info=split_info,
        num_classes=len(CLASS_NAMES),
    )

    assert trained_model.model_config.num_classes == len(CLASS_NAMES)


@pytest.mark.parametrize("freeze_backbone", [True, False])
def test_finetune_freezes_only_the_backbone(
    dataset: dict[str, Any], pretrained_weights: str, tmp_path: Path, freeze_backbone: bool
) -> None:
    split_info = pipeline.split_dataset.entrypoint(**dataset, hyperparameters={})
    chips_dir, labels_dir = Path(dataset["dataset_chips"]["image"]), Path(dataset["dataset_labels"])
    pipeline.prepare_dataset(chips_dir, labels_dir, split_info, tmp_path / "dataset")
    hyperparameters = {"epochs": 1, "batch_size": 1, "warmup_epochs": 0, "freeze_backbone": freeze_backbone}

    weights = Path(pretrained_weights)
    model = finetune.finetune(weights, tmp_path / "dataset", tmp_path / "out", hyperparameters, seed=42)

    base = dict(create_model(weights).model.model.named_parameters())
    changed = {name for name, value in model.model.model.named_parameters() if not value.equal(base[name])}
    assert any("backbone.0.encoder" in name for name in changed) == (not freeze_backbone)
    assert any("transformer.decoder" in name for name in changed)


@pytest.mark.parametrize(("base_f1", "expected_bias"), [(0.5, 2.0), (0.9, 0.0)])
def test_load_best_epoch(tmp_path: Path, pretrained_weights: str, monkeypatch, base_f1, expected_bias) -> None:
    import torch

    model = create_model(Path(pretrained_weights))
    network = model.model.model
    base_bias = network.class_embed.bias.detach().clone()
    for epoch, bias in enumerate([1.0, 2.0, 3.0]):
        state = {f"module.model.{key}": value for key, value in network.state_dict().items()}
        state["module.model.class_embed.bias"] = base_bias + bias
        callbacks = {"RFDETREMACallback": {"average_model_state_dict": state}}
        torch.save({"callbacks": callbacks}, tmp_path / f"checkpoint_{epoch}.ckpt")
    f1_by_bias = {0.0: base_f1, 1.0: 0.6, 2.0: 0.8, 3.0: 0.7}
    bias_of = lambda model: round((model.model.model.class_embed.bias - base_bias).mean().item(), 2)  # noqa: E731
    monkeypatch.setattr(finetune, "predict_split", lambda model, val_dir: bias_of(model))
    monkeypatch.setattr(finetune, "find_threshold", lambda bias: {"f1": f1_by_bias[bias]})

    f1 = load_best_epoch(model, Path(pretrained_weights), tmp_path, tmp_path)

    assert f1 == {"base": base_f1, "epoch_1": 0.6, "epoch_2": 0.8, "epoch_3": 0.7}
    assert bias_of(model) == expected_bias


def test_evaluate_model(dataset: dict[str, Any], base_hyperparameters: dict[str, Any], pretrained_weights: str) -> None:
    split_info = pipeline.split_dataset.entrypoint(**dataset, hyperparameters=base_hyperparameters)
    metrics = pipeline.evaluate_model.entrypoint(
        **dataset,
        trained_model=create_model(Path(pretrained_weights)),
        hyperparameters=base_hyperparameters,
        split_info=split_info,
        base_model_weights=pretrained_weights,
        recommended_inference_params={},
    )

    stac_item = json.loads(Path(pipeline.__file__).with_name("stac-item.json").read_text())
    assert set(metrics) == {entry["key"] for entry in stac_item["properties"]["fair:metrics_spec"]}


def test_tune_threshold_recommends_only_a_better_threshold(dataset: dict[str, Any], monkeypatch) -> None:
    label = SimpleNamespace(xyxy=np.array([[0, 0, 10, 10]]), class_id=np.array([2]))
    detections = SimpleNamespace(
        xyxy=np.array([[0, 0, 10, 10], [50, 50, 60, 60]]), class_id=np.array([2, 2]), confidence=np.array([0.62, 0.42])
    )
    monkeypatch.setattr(pipeline, "predict_split", lambda model, split_dir: [(detections, label)])
    split_info = pipeline.split_dataset.entrypoint(**dataset, hyperparameters={})

    def recommend(default: float) -> dict[str, Any]:
        hyperparameters = {"confidence_threshold": default}
        return pipeline.tune_threshold.entrypoint(
            None, **dataset, hyperparameters=hyperparameters, split_info=split_info
        )

    assert recommend(0.25) == {"confidence_threshold": 0.6}
    assert recommend(0.5) == {}


def test_export_onnx(pretrained_weights: str) -> None:
    onnx_model = pipeline.export_onnx.entrypoint(trained_model=create_model(Path(pretrained_weights)))

    session = InferenceSession(onnx_model)
    boxes, logits = session.run(None, {"input": np.zeros((2, 3, 640, 640), dtype=np.float32)})
    assert np.asarray(boxes).shape == (2, 300, 4)
    assert np.asarray(logits).shape == (2, 300, len(CLASS_NAMES) + 1)


def test_run_inference_predicts_a_large_area_block_by_block(block_tile_counts) -> None:
    assert block_tile_counts(pipeline, "image") == [256, 96, 96, 36]
