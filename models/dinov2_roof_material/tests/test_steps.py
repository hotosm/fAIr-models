"""Step tests for dinov2-roof-material on toy chips; the base checkpoint comes from Hugging Face."""

import dataclasses
import io
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest

from fair.params import inference_params, training_params
from fair.utils.data import resolve_path

ITEM = json.loads((Path(__file__).parents[1] / "stac-item.json").read_text())
TRAINING_HYPERPARAMETERS = training_params(ITEM["properties"]["mlm:hyperparameters"])
INFERENCE_PARAMS = inference_params(ITEM["properties"]["mlm:hyperparameters"])
TILE_WIDTH = 360 / 2**19  # degrees of longitude, at the zoom of the toy chips


class _MetalSession:
    """Logits that call every roof metal."""

    def run(self, _outputs: list[str], feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        count = len(feeds["image"])
        cls_logits = np.zeros((count, 6), dtype=np.float32)
        cls_logits[:, 0] = 5.0
        return [cls_logits, np.zeros((count, 6, 16, 16), dtype=np.float32)]


@pytest.fixture(scope="session")
def base_weights() -> str:
    return str(resolve_path(ITEM["assets"]["checkpoint"]["href"]))


@pytest.fixture
def dataset(toy_chips: Path, toy_labels: Path) -> dict[str, Any]:
    return {"dataset_chips": {"image": str(toy_chips)}, "dataset_labels": str(toy_labels)}


@pytest.fixture
def split_info(dataset: dict[str, Any]) -> dict[str, Any]:
    from models.dinov2_roof_material.pipeline import split_dataset

    return split_dataset.entrypoint(**dataset, hyperparameters=TRAINING_HYPERPARAMETERS)


@pytest.fixture
def small_epochs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Real training on a few roofs per epoch, where the library's recipe draws 1000."""
    from fair_rooftop import train

    run = train.train
    monkeypatch.setattr(
        train, "train", lambda config, *args: run(dataclasses.replace(config, samples_per_epoch=4), *args)
    )


@pytest.fixture
def stub_finetune(monkeypatch: pytest.MonkeyPatch) -> Callable[[int], Mock]:
    """Replaces the library's `finetune` by one that reports the given best epoch."""
    from fair_rooftop import train

    def install(best_epoch: int) -> Mock:
        def finetune(_train_cache: Any, _val_cache: Any, _init_from: Path, out_dir: Path, **_settings: Any) -> Any:
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "best.pt").write_bytes(b"best")
            return train.TrainResult(best_epoch, 0.5, 2, train_losses=[0.9, 0.8], val_losses=[0.7, 0.6])

        stub = Mock(side_effect=finetune)
        monkeypatch.setattr(train, "finetune", stub)
        return stub

    return install


def _moved_east(feature: dict[str, Any], tiles: float, **properties: Any) -> dict[str, Any]:
    ring = [[lon + tiles * TILE_WIDTH, lat] for lon, lat in feature["geometry"]["coordinates"][0]]
    return {
        **feature,
        "properties": {**feature["properties"], **properties},
        "geometry": {"type": "Polygon", "coordinates": [ring]},
    }


def _write_labels(folder: Path, features: list[dict[str, Any]]) -> str:
    folder.mkdir(exist_ok=True)
    (folder / "labels.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": features}))
    return str(folder)


def test_split_dataset(wide_toy_dataset: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    from models.dinov2_roof_material import pipeline

    log_metadata = Mock()
    monkeypatch.setattr(pipeline, "log_metadata", log_metadata)

    info = pipeline.split_dataset.entrypoint(
        dataset_chips={"image": str(wide_toy_dataset["chips"])},
        dataset_labels=str(wide_toy_dataset["labels"]),
        hyperparameters=TRAINING_HYPERPARAMETERS,
    )

    train, val = info["train_chip_names"], info["val_chip_names"]
    assert set(train).isdisjoint(val)
    assert sorted(train + val) == sorted(path.name for path in wide_toy_dataset["chips"].iterdir())
    blocks = [{int(name.split("-")[1]) // 2 for name in names} for names in (train, val)]
    assert blocks[0].isdisjoint(blocks[1])
    assert (info["train_count"], info["val_count"]) == (len(train), len(val))
    assert 0 < len(val) < len(train)
    assert (info["strategy"], info["val_ratio"], info["seed"]) == ("spatial", 0.2, 42)
    log_metadata.assert_called_once_with(metadata={"fair/split": info})


def _unknown_class(features: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [_moved_east(feature, 0, label=6) for feature in features]


def _off_the_chips(features: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [_moved_east(feature, 100) for feature in features]


def _in_one_block(features: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return features[:1]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (_unknown_class, r"building 1 has label 6; use one of 0 \(metal\)"),
        (_off_the_chips, "no labelled roof lies on the chips .*: label roofs inside this area"),
        (_in_one_block, "none can be held out for validation: label a larger area"),
    ],
)
def test_split_dataset_tells_the_mapper_what_is_wrong_with_the_labels(
    dataset: dict[str, Any], toy_labels: Path, tmp_path: Path, change: Callable[..., Any], message: str
) -> None:
    from models.dinov2_roof_material.pipeline import split_dataset

    features = json.loads((toy_labels / "labels.geojson").read_text())["features"]
    labels = _write_labels(tmp_path, change(features))

    with pytest.raises(ValueError, match=message):
        split_dataset.entrypoint(**{**dataset, "dataset_labels": labels}, hyperparameters=TRAINING_HYPERPARAMETERS)


def test_split_dataset_refuses_zoom_18_chips(dataset: dict[str, Any], tmp_path: Path) -> None:
    from models.dinov2_roof_material.pipeline import split_dataset

    (tmp_path / "OAM-160704-141760-18.tif").touch()

    with pytest.raises(ValueError, match=r"zoom 18 is not supported; use chips of one of the zooms \(19, 20\)"):
        split_dataset.entrypoint(
            **{**dataset, "dataset_chips": {"image": str(tmp_path)}}, hyperparameters=TRAINING_HYPERPARAMETERS
        )


@pytest.mark.parametrize("names", [[], ["a.geojson", "b.geojson"]])
def test_split_dataset_needs_one_labels_file(dataset: dict[str, Any], tmp_path: Path, names: list[str]) -> None:
    from models.dinov2_roof_material.pipeline import split_dataset

    for name in names:
        (tmp_path / name).touch()

    with pytest.raises(ValueError, match=f"expected one labels GeoJSON in .*, found {len(names)}"):
        split_dataset.entrypoint(
            **{**dataset, "dataset_labels": str(tmp_path)}, hyperparameters=TRAINING_HYPERPARAMETERS
        )


def test_every_training_setting_reaches_the_library(
    dataset: dict[str, Any], stub_finetune: Callable[[int], Mock], monkeypatch: pytest.MonkeyPatch
) -> None:
    from fair_rooftop import area

    from models.dinov2_roof_material.pipeline import split_dataset, train_model

    # Not the defaults, so a value written into the pipeline shows.
    settings = {key: value * 2 for key, value in TRAINING_HYPERPARAMETERS.items()}
    split_chips = Mock(wraps=area.split_chips)
    monkeypatch.setattr(area, "split_chips", split_chips)
    finetune = stub_finetune(0)

    split_info = split_dataset.entrypoint(**dataset, hyperparameters=settings)
    train_model.entrypoint(
        **dataset, base_model_weights="base.pt", hyperparameters=settings, split_info=split_info, num_classes=6
    )

    _, _, val_ratio, split_seed = split_chips.call_args.args
    training_seed = finetune.call_args.kwargs["seed"]
    assert {**finetune.call_args.kwargs, "val_ratio": val_ratio} == {**settings, "seed": training_seed}
    assert split_info["val_ratio"] == val_ratio
    assert split_info["seed"] == split_seed == training_seed


@pytest.mark.usefixtures("small_epochs")
def test_train_model(
    dataset: dict[str, Any], split_info: dict[str, Any], base_weights: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch

    from models.dinov2_roof_material import pipeline

    log_loss_history = Mock()
    monkeypatch.setattr(pipeline, "log_loss_history", log_loss_history)

    checkpoint = pipeline.train_model.entrypoint(
        **dataset,
        base_model_weights=base_weights,
        hyperparameters={**TRAINING_HYPERPARAMETERS, "epochs": 2, "batch_size": 2},
        split_info=split_info,
        num_classes=6,
    )

    state = torch.load(io.BytesIO(checkpoint), map_location="cpu", weights_only=True)
    assert state["model"].keys() == torch.load(base_weights, map_location="cpu", weights_only=True)["model"].keys()
    [(train_losses, val_losses)] = [call.args for call in log_loss_history.call_args_list]
    assert len(train_losses) == len(val_losses) == 2
    assert np.isfinite(train_losses + val_losses).all()


@pytest.mark.parametrize(("best_epoch", "reverted"), [(-1, True), (0, False)])
def test_train_model_records_when_no_epoch_beats_the_base_model(
    dataset: dict[str, Any],
    split_info: dict[str, Any],
    stub_finetune: Callable[[int], Mock],
    monkeypatch: pytest.MonkeyPatch,
    best_epoch: int,
    reverted: bool,
) -> None:
    from models.dinov2_roof_material import pipeline

    log_metadata = Mock()
    monkeypatch.setattr(pipeline, "log_metadata", log_metadata)
    stub_finetune(best_epoch)

    checkpoint = pipeline.train_model.entrypoint(
        **dataset,
        base_model_weights="base.pt",
        hyperparameters=TRAINING_HYPERPARAMETERS,
        split_info=split_info,
        num_classes=6,
    )

    assert checkpoint == b"best"
    logged = [call.kwargs["metadata"] for call in log_metadata.call_args_list]
    assert logged == ([{"fair/finetune_reverted_to_baseline": True}] if reverted else [])


def test_train_model_leaves_out_roofs_too_near_the_validation_chips(
    dataset: dict[str, Any],
    split_info: dict[str, Any],
    stub_finetune: Callable[[int], Mock],
    toy_labels: Path,
    tmp_path: Path,
) -> None:
    from models.dinov2_roof_material.pipeline import train_model

    features = json.loads((toy_labels / "labels.geojson").read_text())["features"]
    west_is_train = min(split_info["train_chip_names"]) < min(split_info["val_chip_names"])
    train_roof, val_roof = features if west_is_train else reversed(features)
    near_val = _moved_east(train_roof, 0.35 if west_is_train else -0.35, osm_id=1)
    labels = _write_labels(tmp_path, [train_roof, val_roof, near_val])
    finetune = stub_finetune(0)

    train_model.entrypoint(
        **{**dataset, "dataset_labels": labels},
        base_model_weights="base.pt",
        hyperparameters=TRAINING_HYPERPARAMETERS,
        split_info=split_info,
        num_classes=6,
    )

    train_cache, val_cache, *_ = finetune.call_args.args
    assert [roof["osm_id"] for roof in train_cache.roofs] == [train_roof["properties"]["osm_id"]]
    assert [roof["osm_id"] for roof in val_cache.roofs] == [val_roof["properties"]["osm_id"]]


def test_train_model_rejects_another_number_of_classes(dataset: dict[str, Any], split_info: dict[str, Any]) -> None:
    from models.dinov2_roof_material.pipeline import train_model

    with pytest.raises(ValueError, match="num_classes=2"):
        train_model.entrypoint(
            **dataset,
            base_model_weights="unused.pt",
            hyperparameters=TRAINING_HYPERPARAMETERS,
            split_info=split_info,
            num_classes=2,
        )


def test_evaluate_model(
    dataset: dict[str, Any], split_info: dict[str, Any], base_weights: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fair_rooftop import train

    from models.dinov2_roof_material import pipeline

    calls = []
    score = train.score_checkpoint

    def score_checkpoint(checkpoint: Path, cache: Any) -> dict[str, float]:
        calls.append((Path(checkpoint), cache))
        # Both checkpoints are the same file here, so the number of the call tells their scores apart.
        return {**score(checkpoint, cache), "call": len(calls)}

    log_evaluation, log_baseline = Mock(), Mock()
    monkeypatch.setattr(train, "score_checkpoint", score_checkpoint)
    monkeypatch.setattr(pipeline, "log_evaluation_results", log_evaluation)
    monkeypatch.setattr(pipeline, "log_baseline_metrics", log_baseline)

    metrics = pipeline.evaluate_model.entrypoint(
        trained_model=Path(base_weights).read_bytes(),
        **dataset,
        split_info=split_info,
        base_model_weights=base_weights,
    )

    (tuned, tuned_cache), (base, base_cache) = calls
    assert (tuned == Path(base_weights), base == Path(base_weights)) == (False, True)
    assert tuned_cache is base_cache
    assert tuned_cache.n_roofs == 1
    assert {"accuracy", "macro_f1"} < set(metrics)
    assert all(0.0 <= metrics[key] <= 1.0 for key in metrics.keys() - {"call"})
    assert metrics["call"] == 1
    log_evaluation.assert_called_once_with(metrics)
    log_baseline.assert_called_once_with({**metrics, "call": 2})


def test_export_onnx(base_weights: str, toy_chips: Path, toy_labels: Path) -> None:
    import onnxruntime

    from models.dinov2_roof_material.pipeline import export_onnx, predict

    onnx_bytes = export_onnx.entrypoint(trained_model=Path(base_weights).read_bytes())

    session = onnxruntime.InferenceSession(onnx_bytes, providers=["CPUExecutionProvider"])
    assert [node.name for node in session.get_inputs()] == ["image"]
    assert [node.name for node in session.get_outputs()] == ["cls_logits", "token_logits"]
    params = {**INFERENCE_PARAMS, "confidence_threshold": 0.0}
    result = predict(session, {"image": str(toy_chips)}, params, buildings_path=toy_labels / "labels.geojson")
    assert len(result["features"]) == 2


@pytest.mark.parametrize("uri", ["", "https://example.com/footprints.geojson"])
def test_run_inference_fetches_the_footprints_once_and_returns_each_building_once(
    wide_toy_dataset: dict[str, Any], monkeypatch: pytest.MonkeyPatch, uri: str
) -> None:
    from models.dinov2_roof_material.pipeline import run_inference

    buildings = json.loads((wide_toy_dataset["labels"] / "labels.geojson").read_text())["features"]
    # Blocks of 16 tiles start 14 apart, so the first hands over to the second between tiles 14 and 15.
    buildings += [_moved_east(buildings[14], shift, osm_id=osm_id) for shift, osm_id in ((0.49, 1), (0.51, 2))]
    footprints = json.dumps({"type": "FeatureCollection", "features": buildings}).encode()
    fetched = []

    def fetch_osm(
        _engine: str, _tags: Any, _geometry_types: list[str], _area: Any, target: Path, *, timeout_s: float
    ) -> Path:
        fetched.append(("", timeout_s))
        target.write_bytes(footprints)
        return target

    def urlopen(url: str, timeout: float) -> io.BytesIO:
        fetched.append((url, timeout))
        return io.BytesIO(footprints)

    monkeypatch.setattr("fair.osm.fetch_osm", fetch_osm)
    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    monkeypatch.setattr("fair.serve.base.load_session", lambda _uri: _MetalSession())

    result = run_inference.entrypoint(
        "model.onnx", {"image": str(wide_toy_dataset["chips"])}, {**INFERENCE_PARAMS, "buildings_geojson_uri": uri}
    )

    assert fetched == [(uri, 600)]
    by_id = {building["properties"]["osm_id"]: building["geometry"] for building in buildings}
    assert sorted(feature["properties"]["osm_id"] for feature in result["features"]) == sorted(by_id)
    assert all(feature["geometry"] == by_id[feature["properties"]["osm_id"]] for feature in result["features"])


def test_run_inference_rejects_a_footprints_uri_before_loading_the_model(
    toy_chips: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from models.dinov2_roof_material.pipeline import run_inference

    load_session = Mock()
    monkeypatch.setattr("fair.serve.base.load_session", load_session)

    with pytest.raises(ValueError, match="buildings_geojson_uri must be an https:// URL"):
        run_inference.entrypoint(
            "model.onnx",
            {"image": str(toy_chips)},
            {**INFERENCE_PARAMS, "buildings_geojson_uri": "http://example.com/footprints.geojson"},
        )
    load_session.assert_not_called()
