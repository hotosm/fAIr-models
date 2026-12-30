"""Step tests for dinov3-damage on toy pre/post chips; the base checkpoint and encoder come from Hugging Face."""

import io
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from fair.params import training_params
from models.dinov3_damage.pipeline import DAMAGE_CLASS_COUNT

TRAINING_HYPERPARAMETERS = training_params(
    json.loads((Path(__file__).parents[1] / "stac-item.json").read_text())["properties"]["mlm:hyperparameters"]
)


@pytest.fixture(scope="session")
def pretrained_weights() -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id="hotosm/earthquake-damage-assessment-model", filename="model_vits16.ckpt")


@pytest.fixture
def split_info(toy_chips: Path, toy_labels: Path) -> dict[str, Any]:
    from models.dinov3_damage.pipeline import split_dataset

    return split_dataset.entrypoint(
        dataset_chips={"post": str(toy_chips)},
        dataset_labels=str(toy_labels),
        hyperparameters={**TRAINING_HYPERPARAMETERS, "val_ratio": 0.3},
    )


def test_split_dataset(split_info: dict[str, Any]) -> None:
    names = [split_info[f"{key}_chip_names"] for key in ("train", "val", "test")]
    assert [split_info[f"{key}_count"] for key in ("train", "val", "test")] == list(map(len, names))
    assert all(names) and len(set().union(*names)) == sum(map(len, names))


def test_split_dataset_keeps_each_tile_block_in_one_split_and_skips_unlabelled_blocks(
    tmp_path: Path, toy_chips: Path, toy_labels: Path
) -> None:
    from dda.pipeline.chip_windows import parse_chip_name

    from models.dinov3_damage.pipeline import split_dataset

    for chip in toy_chips.glob("OAM-*.tif"):
        x, y, zoom = parse_chip_name(chip.name)
        for dx in (0, 1):
            for dy in (0, 1):
                (tmp_path / f"OAM-{x + dx}-{y + dy}-{zoom}.tif").touch()
    unlabelled = {f"OAM-{x}-{y}-18.tif" for x in (10, 11) for y in (40, 41)}
    for name in unlabelled:
        (tmp_path / name).touch()
    info = split_dataset.entrypoint(
        dataset_chips={"post": str(tmp_path)},
        dataset_labels=str(toy_labels),
        hyperparameters={**TRAINING_HYPERPARAMETERS, "val_ratio": 0.3},
    )

    blocks = {
        key: {int(name.split("-")[1]) // 2 for name in info[f"{key}_chip_names"]} for key in ("train", "val", "test")
    }
    assert all(info[f"{key}_count"] == 4 * len(blocks[key]) for key in blocks)
    assert not (blocks["train"] & blocks["val"] or blocks["train"] & blocks["test"] or blocks["val"] & blocks["test"])
    assert unlabelled.isdisjoint(info["train_chip_names"] + info["val_chip_names"] + info["test_chip_names"])


def test_split_dataset_rejects_labels_outside_epsg_4326(tmp_path: Path, toy_chips: Path, toy_labels: Path) -> None:
    import geopandas as gpd

    from models.dinov3_damage.pipeline import split_dataset

    gpd.read_file(next(toy_labels.glob("*.geojson"))).to_crs(3857).to_file(tmp_path / "labels.geojson")
    with pytest.raises(ValueError, match="EPSG:4326"):
        split_dataset.entrypoint(
            dataset_chips={"post": str(toy_chips)},
            dataset_labels=str(tmp_path),
            hyperparameters=TRAINING_HYPERPARAMETERS,
        )


@pytest.mark.parametrize("seed", range(10))
def test_split_dataset_puts_each_damage_class_in_every_split(toy_chips: Path, toy_labels: Path, seed: int) -> None:
    import geopandas as gpd
    import mercantile
    from dda.pipeline.chip_windows import parse_chip_name
    from shapely.geometry import box

    from models.dinov3_damage.pipeline import split_dataset

    info = split_dataset.entrypoint(
        dataset_chips={"post": str(toy_chips)},
        dataset_labels=str(toy_labels),
        hyperparameters={**TRAINING_HYPERPARAMETERS, "val_ratio": 0.3, "split_seed": seed},
    )
    labels = gpd.read_file(next(toy_labels.glob("*.geojson")))

    def classes(chip_names: list[str]) -> set[int]:
        tiles = [box(*mercantile.bounds(*parse_chip_name(name))) for name in chip_names]
        return {int(row.label) for row in labels.itertuples() if any(tile.contains(row.geometry) for tile in tiles)}

    assert classes(info["train_chip_names"]) == classes(info["val_chip_names"]) == {0, 3}
    assert classes(info["test_chip_names"]) == {0, 3}


def test_train_model(
    toy_chips: Path, toy_labels: Path, toy_pre_chips: Path, pretrained_weights: str, split_info: dict[str, Any]
) -> None:
    import torch

    from models.dinov3_damage.pipeline import train_model

    checkpoint = train_model.entrypoint(
        dataset_chips={"post": str(toy_chips), "pre": str(toy_pre_chips)},
        dataset_labels=str(toy_labels),
        base_model_weights=pretrained_weights,
        hyperparameters={**TRAINING_HYPERPARAMETERS, "epochs": 1, "batch_size": 2},
        split_info=split_info,
        num_classes=DAMAGE_CLASS_COUNT,
    )
    state = torch.load(io.BytesIO(checkpoint), map_location="cpu", weights_only=False)
    assert any(key.startswith("net.dmg_head") for key in state["state_dict"])


def test_train_model_logs_train_and_val_loss_per_epoch(
    monkeypatch: pytest.MonkeyPatch,
    toy_chips: Path,
    toy_labels: Path,
    toy_pre_chips: Path,
    pretrained_weights: str,
    split_info: dict[str, Any],
) -> None:
    from models.dinov3_damage import pipeline

    history = []
    monkeypatch.setattr(pipeline, "log_loss_history", lambda train, val: history.append((train, val)))
    pipeline.train_model.entrypoint(
        dataset_chips={"post": str(toy_chips), "pre": str(toy_pre_chips)},
        dataset_labels=str(toy_labels),
        base_model_weights=pretrained_weights,
        hyperparameters={**TRAINING_HYPERPARAMETERS, "epochs": 2, "batch_size": 2, "early_stop_patience": 5},
        split_info=split_info,
        num_classes=DAMAGE_CLASS_COUNT,
    )
    [(train_losses, val_losses)] = history
    assert len(train_losses) == len(val_losses) == 2
    assert all(loss > 0 for loss in train_losses + val_losses)


def test_train_model_rejects_a_class_count_other_than_four(
    toy_chips: Path, toy_labels: Path, toy_pre_chips: Path, split_info: dict[str, Any]
) -> None:
    from models.dinov3_damage.pipeline import train_model

    with pytest.raises(ValueError, match="num_classes=2"):
        train_model.entrypoint(
            dataset_chips={"post": str(toy_chips), "pre": str(toy_pre_chips)},
            dataset_labels=str(toy_labels),
            base_model_weights="unused.ckpt",
            hyperparameters={**TRAINING_HYPERPARAMETERS, "epochs": 1},
            split_info=split_info,
            num_classes=2,
        )


@pytest.mark.parametrize(("delta", "ships"), [(-0.1, "pretrained"), (0.1, "fine-tuned")])
def test_train_model_ships_the_fine_tuned_checkpoint_only_when_val_f1_improves(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    toy_chips: Path,
    toy_labels: Path,
    toy_pre_chips: Path,
    split_info: dict[str, Any],
    delta: float,
    ships: str,
) -> None:
    from types import SimpleNamespace

    from dda.pipeline import fewshot_damage

    from models.dinov3_damage.pipeline import train_model

    pretrained, fine_tuned = tmp_path / "pretrained.ckpt", tmp_path / "fine-tuned.ckpt"
    pretrained.write_bytes(b"pretrained")
    fine_tuned.write_bytes(b"fine-tuned")
    result = SimpleNamespace(delta=delta, best_ckpt=fine_tuned, to_dict=dict)
    calls = []

    def fit(train_windows: object, val_windows: object, out_dir: Path, **kwargs: object) -> SimpleNamespace:
        calls.append(kwargs)
        (out_dir / "lightning" / "version_0").mkdir(parents=True)
        (out_dir / "lightning" / "version_0" / "metrics.csv").write_text(
            "epoch,train/loss_epoch,val/loss\n0,,0.5\n0,0.6,\n"
        )
        return result

    monkeypatch.setattr(fewshot_damage, "fit_damage_windows", fit)

    checkpoint = train_model.entrypoint(
        dataset_chips={"post": str(toy_chips), "pre": str(toy_pre_chips)},
        dataset_labels=str(toy_labels),
        base_model_weights=str(pretrained),
        hyperparameters={**TRAINING_HYPERPARAMETERS, "epochs": 1},
        split_info=split_info,
        num_classes=DAMAGE_CLASS_COUNT,
    )

    assert checkpoint == ships.encode()
    assert calls[0]["monitor"] == "destroyed_f1"


def test_preprocess_normalises_each_band_with_the_dinov3_mean_and_std(toy_chips: Path, tmp_path: Path) -> None:
    import numpy as np
    import rasterio
    from dda.config import DINOV3_MEAN, DINOV3_STD

    from models.dinov3_damage.pipeline import preprocess

    with rasterio.open(next(toy_chips.glob("OAM-*.tif"))) as src:
        profile = src.profile
    values = (255, 128, 0)
    bands = [np.full((profile["height"], profile["width"]), v, dtype=profile["dtype"]) for v in values]
    chip = tmp_path / "bands.tif"
    with rasterio.open(chip, "w", **{**profile, "count": 3}) as dst:
        dst.write(np.stack(bands))
    tensor = preprocess(chip)

    assert tensor.shape == (1, 3, 256, 256)
    assert tensor.dtype == np.float32
    for channel, (value, mean, std) in enumerate(zip(values, DINOV3_MEAN, DINOV3_STD, strict=True)):
        np.testing.assert_allclose(tensor[0, channel], (value / 255 - mean) / std, atol=1e-5)


def test_training_windows_hold_the_chip_pixels_unchanged_at_its_tile_offset(
    toy_chips: Path, toy_labels: Path, toy_pre_chips: Path, split_info: dict[str, Any]
) -> None:
    import numpy as np
    import rasterio
    from dda.pipeline.chip_windows import parse_chip_name

    from models.dinov3_damage.pipeline import _damage_windows

    name = split_info["train_chip_names"][0]
    windows = _damage_windows({"post": str(toy_chips), "pre": str(toy_pre_chips)}, str(toy_labels), [name])
    with rasterio.open(toy_chips / name) as src:
        chip = src.read([1, 2, 3])

    x, y, _ = parse_chip_name(name)
    top, left = (y % 2) * chip.shape[1], (x % 2) * chip.shape[2]
    assert np.array_equal(windows[0]["post"][:, top : top + chip.shape[1], left : left + chip.shape[2]], chip)


def test_test_windows_keep_their_block_name_when_an_earlier_block_is_dropped(
    toy_chips: Path, toy_labels: Path, toy_pre_chips: Path, tmp_path: Path
) -> None:
    import shutil

    import mercantile
    import numpy as np
    import rasterio
    from dda.pipeline.chip_windows import parse_chip_name

    from models.dinov3_damage.pipeline import _keyed_damage_windows

    pre = shutil.copytree(toy_pre_chips, tmp_path / "pre")
    names = sorted(path.name for path in toy_chips.glob("OAM-*.tif"))[:3]
    # A blank pre chip leaves the first block's labels unimaged, so dda drops that window.
    with rasterio.open(pre / names[0], "r+") as dst:
        dst.write(np.zeros((3, dst.height, dst.width), dtype=np.uint8))

    windows = _keyed_damage_windows({"post": str(toy_chips), "pre": str(pre)}, str(toy_labels), names)

    parents = [mercantile.parent(*parse_chip_name(name)) for name in names]
    assert list(windows) == [f"OAM-{tile.x}-{tile.y}-{tile.z}.tif" for tile in parents[1:]]
    for name, window in zip(names[1:], windows.values(), strict=True):
        with rasterio.open(toy_chips / name) as src:
            chip = src.read([1, 2, 3])
        x, y, _ = parse_chip_name(name)
        top, left = (y % 2) * chip.shape[1], (x % 2) * chip.shape[2]
        assert np.array_equal(window["post"][:, top : top + chip.shape[1], left : left + chip.shape[2]], chip)


def test_evaluate_model(
    pretrained_weights: str, toy_chips: Path, toy_labels: Path, toy_pre_chips: Path, split_info: dict[str, Any]
) -> None:
    from dda.pipeline.fewshot_damage import evaluate_damage_windows

    from models.dinov3_damage import pipeline
    from models.dinov3_damage.pipeline import _damage_windows, evaluate_model

    with (
        patch("models.dinov3_damage.pipeline.log_baseline_metrics") as log_baseline,
        patch("models.dinov3_damage.pipeline.log_metric_intervals") as log_intervals,
        patch.object(pipeline, "_window_counts", wraps=pipeline._window_counts) as window_counts,
        patch.object(pipeline, "block_intervals", wraps=pipeline.block_intervals) as block_intervals,
    ):
        metrics = evaluate_model.entrypoint(
            trained_model=Path(pretrained_weights).read_bytes(),
            dataset_chips={"post": str(toy_chips), "pre": str(toy_pre_chips)},
            dataset_labels=str(toy_labels),
            hyperparameters={**TRAINING_HYPERPARAMETERS, "batch_size": 2},
            split_info=split_info,
            base_model_weights=pretrained_weights,
        )
    windows = _damage_windows(
        {"post": str(toy_chips), "pre": str(toy_pre_chips)}, str(toy_labels), split_info["test_chip_names"]
    )
    assert metrics == evaluate_damage_windows(windows, Path(pretrained_weights), batch_size=2)
    assert log_baseline.call_args.args[0] == metrics
    assert [Path(call.args[1]) == Path(pretrained_weights) for call in window_counts.call_args_list] == [False, True]
    # The toy test split is one group of touching blocks, which gives no interval.
    [intervals] = log_intervals.call_args.args
    assert (intervals["groups"], intervals["metrics"]) == (1, {})
    assert intervals["block_size"] == split_info["block_size"]
    counts, scores, _ = block_intervals.call_args.args
    base = block_intervals.call_args.kwargs["baseline_counts"]
    assert set(counts) == set(base)
    assert scores(pipeline.sum_counts(counts)) == scores(pipeline.sum_counts(base)) == metrics


def test_export_onnx(pretrained_weights: str) -> None:
    import onnx

    from models.dinov3_damage.pipeline import export_onnx

    onnx_bytes = export_onnx.entrypoint(trained_model=Path(pretrained_weights).read_bytes(), hyperparameters={})
    graph = onnx.load_from_string(onnx_bytes).graph
    assert [node.name for node in graph.input] == ["post", "pre"]
    assert [node.name for node in graph.output] == ["damage_logits"]


def test_run_inference_predicts_a_large_area_block_by_block(block_tile_counts) -> None:
    from models.dinov3_damage import pipeline

    assert block_tile_counts(pipeline, "post") == [256, 96, 96, 36]


def test_run_inference_downloads_the_footprints_once_for_every_block(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import urllib.request

    from models.dinov3_damage import pipeline

    for x in range(17):
        (tmp_path / f"OAM-{x}-0-19.tif").write_bytes(b"")
    uri = "https://example.org/buildings.geojson"
    opened: list[str] = []
    footprints: list[bytes] = []
    monkeypatch.setattr("fair.serve.base.load_session", lambda _uri: None)
    monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout: opened.append(url) or io.BytesIO(b"{}"))

    def record(_session: Any, _images: dict[str, str], _params: dict[str, Any], buildings_path: Path | None = None):
        assert buildings_path is not None
        footprints.append(buildings_path.read_bytes())
        return {"type": "FeatureCollection", "features": []}

    monkeypatch.setattr(pipeline, "predict", record)

    pipeline.run_inference.entrypoint("model.onnx", {"post": str(tmp_path)}, {"buildings_geojson_uri": uri})

    assert opened == [uri]
    assert footprints == [b"{}", b"{}"]


@pytest.mark.parametrize("uri", ["http://example.org/buildings.geojson", "s3://bucket/buildings.geojson"])
def test_run_inference_rejects_a_footprints_uri_before_downloading_it(
    uri: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import urllib.request

    from models.dinov3_damage import pipeline

    opened: list[str] = []
    monkeypatch.setattr("fair.serve.base.load_session", lambda _uri: None)
    monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout: opened.append(url))

    with pytest.raises(ValueError, match="https://"):
        pipeline.run_inference.entrypoint("model.onnx", {"post": str(tmp_path)}, {"buildings_geojson_uri": uri})
    assert opened == []
