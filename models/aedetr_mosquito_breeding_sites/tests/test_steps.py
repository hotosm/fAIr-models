from pathlib import Path
from typing import Any

import pytest

from models.aedetr_mosquito_breeding_sites import pipeline
from models.aedetr_mosquito_breeding_sites.predict import CLASS_NAMES


@pytest.fixture()
def dataset(toy_chips: Path, toy_labels: Path) -> dict[str, Any]:
    return {"dataset_chips": {"image": str(toy_chips)}, "dataset_labels": str(toy_labels)}


def test_split_dataset(dataset: dict[str, Any], base_hyperparameters: dict[str, Any]) -> None:
    split_info = pipeline.split_dataset.entrypoint(**dataset, hyperparameters=base_hyperparameters)

    assert split_info["train_count"] > 0
    assert split_info["val_count"] > 0
    assert set(split_info["train_chip_names"]).isdisjoint(split_info["val_chip_names"])


def test_train_model(dataset: dict[str, Any], base_hyperparameters: dict[str, Any], pretrained_weights: str) -> None:
    split_info = pipeline.split_dataset.entrypoint(**dataset, hyperparameters=base_hyperparameters)
    trained_model = pipeline.train_model.entrypoint(
        **dataset,
        base_model_weights=pretrained_weights,
        hyperparameters=base_hyperparameters,
        split_info=split_info,
        num_classes=len(CLASS_NAMES),
    )

    assert trained_model  # TODO: check that the checkpoint loads


def test_evaluate_model(dataset: dict[str, Any], base_hyperparameters: dict[str, Any], pretrained_weights: str) -> None:
    split_info = pipeline.split_dataset.entrypoint(**dataset, hyperparameters=base_hyperparameters)
    metrics = pipeline.evaluate_model.entrypoint(
        **dataset,
        trained_model=Path(pretrained_weights).read_bytes(),
        hyperparameters=base_hyperparameters,
        split_info=split_info,
        base_model_weights=pretrained_weights,
    )

    assert metrics  # TODO: check the keys of fair:metrics_spec


def test_export_onnx(pretrained_weights: str) -> None:
    onnx_model = pipeline.export_onnx.entrypoint(trained_model=Path(pretrained_weights).read_bytes())

    assert onnx_model  # TODO: run the ONNX model and check the output shape


def test_run_inference_predicts_a_large_area_block_by_block(block_tile_counts) -> None:
    assert block_tile_counts(pipeline, "image") == [256, 96, 96, 36]
