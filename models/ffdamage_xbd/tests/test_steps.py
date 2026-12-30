"""Step tests for ffdamage-xbd on toy OAM-like chips + GeoJSON labels, with a tiny random model as base weights
(nothing is downloaded). Telemetry sinks (zenml/mlflow) are no-ops via models/conftest.py."""

import json
from pathlib import Path
from typing import Any

import pytest

TINY_HP = {"epochs": 1, "batch_size": 2, "chip_size": 64}


@pytest.fixture(scope="session")
def tiny_weights(tmp_path_factory: pytest.TempPathFactory) -> str:
    from ffdamage.checkpoint import save_full
    from ffdamage.model import build_model, tiny_backbone_dir

    root = tmp_path_factory.mktemp("tiny_base")
    (root / "backbone").mkdir()
    backbone = tiny_backbone_dir(root / "backbone")
    model = build_model({"out": 32, "lora_rank": 4, "topk": 30}, backbone)
    path = root / "base.pt"
    save_full(model, str(path), {"gsd_m": 0.5, "score_threshold": 0.3, "source_run": "tiny-random"})
    return str(path)


def _split(toy_chips: Path, toy_labels: Path, hp: dict[str, Any]) -> dict[str, Any]:
    from models.ffdamage_xbd.pipeline import split_dataset

    return split_dataset.entrypoint(
        dataset_chips={"image": str(toy_chips)},
        dataset_labels=str(toy_labels),
        hyperparameters=hp,
    )


def _train(toy_chips: Path, toy_labels: Path, hp: dict[str, Any], weights: str, info: dict[str, Any]) -> Any:
    from models.ffdamage_xbd.pipeline import train_model

    return train_model.entrypoint(
        dataset_chips={"image": str(toy_chips)},
        dataset_labels=str(toy_labels),
        base_model_weights=weights,
        hyperparameters=hp,
        split_info=info,
        num_classes=2,
    )


def test_split_dataset(toy_chips: Path, toy_labels: Path, base_hyperparameters: dict[str, Any]) -> None:
    info = _split(toy_chips, toy_labels, base_hyperparameters)
    assert info["strategy"] == "spatial"
    names = info["train_chip_names"] + info["val_chip_names"] + info["test_chip_names"]
    assert min(info["train_count"], info["val_count"], info["test_count"]) > 0
    assert len(set(names)) == len(names) and set(names) <= {p.name for p in toy_chips.glob("*.tif")}
    assert info == _split(toy_chips, toy_labels, base_hyperparameters)


def test_train_model(
    toy_chips: Path, toy_labels: Path, base_hyperparameters: dict[str, Any], tiny_weights: str
) -> None:
    hp = {**base_hyperparameters, **TINY_HP}
    info = _split(toy_chips, toy_labels, hp)
    model = _train(toy_chips, toy_labels, hp, tiny_weights, info)
    assert model is not None
    assert hasattr(model, "parameters")
    assert next(model.parameters()).device.type == "cpu"
    assert model.ffdamage_meta["gsd_m"] == 0.5  # base model GSD when gsd_m is not set


def test_train_model_gsd(
    toy_chips: Path, toy_labels: Path, base_hyperparameters: dict[str, Any], tiny_weights: str
) -> None:
    """A local model fine-tuned at another resolution (drone) keeps it, and export writes it into the ONNX metadata."""
    import onnx

    from models.ffdamage_xbd.pipeline import GSD_METADATA_KEY, export_onnx

    hp = {**base_hyperparameters, **TINY_HP, "gsd_m": 0.25}
    info = _split(toy_chips, toy_labels, hp)
    model = _train(toy_chips, toy_labels, hp, tiny_weights, info)
    assert model.ffdamage_meta["gsd_m"] == 0.25
    loaded = onnx.load_from_string(export_onnx.entrypoint(trained_model=model, hyperparameters=hp))
    assert {p.key: p.value for p in loaded.metadata_props}[GSD_METADATA_KEY] == "0.25"


def test_evaluate_model(
    toy_chips: Path,
    toy_labels: Path,
    base_hyperparameters: dict[str, Any],
    tiny_weights: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from models.ffdamage_xbd import pipeline
    from models.ffdamage_xbd.pipeline import evaluate_model

    intervals: list[dict[str, Any]] = []
    monkeypatch.setattr(pipeline, "log_metric_intervals", intervals.append)
    hp = {**base_hyperparameters, **TINY_HP}
    info = _split(toy_chips, toy_labels, hp)
    model = _train(toy_chips, toy_labels, hp, tiny_weights, info)
    metrics = evaluate_model.entrypoint(
        trained_model=model,
        dataset_chips={"image": str(toy_chips)},
        dataset_labels=str(toy_labels),
        hyperparameters=hp,
        split_info=info,
        base_model_weights=tiny_weights,
        num_classes=2,
    )
    assert set(metrics) >= {
        "building_recall",
        "damaged_recall",
        "precision",
        "duplicates_per_building",
        "inspections_per_damaged",
        "score_threshold",
    }
    for key in ("building_recall", "damaged_recall", "precision", "score_threshold"):
        assert 0.0 <= metrics[key] <= 1.0
    assert metrics["duplicates_per_building"] >= 0.0
    assert metrics["inspections_per_damaged"] >= 0.0
    [logged] = intervals
    assert logged["block_size"] == info["block_size"]
    assert set(logged["metrics"]) == set(logged["change"]) == set(metrics) - {"score_threshold"}
    assert all(low <= high for low, high in logged["metrics"].values())


def test_chip_counts_add_up_to_building_metrics() -> None:
    """Counts summed over chips give the values of ffdamage's building_metrics on all chips at once."""
    import pandas as pd
    from ffdamage.metrics import building_metrics

    from fair.stac.splits import sum_counts
    from models.ffdamage_xbd.pipeline import _chip_counts, metrics_from_counts

    def square(x: float, y: float) -> str:
        return f"POLYGON (({x} {y}, {x + 10} {y}, {x + 10} {y + 10}, {x} {y + 10}, {x} {y}))"

    a, b, c = "OAM-10-20-18", "OAM-11-20-18", "OAM-12-20-18"
    images = pd.DataFrame({"image_id": [a, b, c], "gsd": 0.5})
    gt = pd.DataFrame.from_records(
        [
            (a, 0, 1.0, square(10, 10), 15, 15),
            (a, 0, 0.0, square(50, 50), 55, 55),
            (a, -1, float("nan"), square(90, 90), 95, 95),  # ignored building
            (b, 0, 1.0, square(10, 10), 15, 15),
            (b, 0, float("nan"), square(50, 50), 55, 55),
        ],
        columns=["image_id", "damage", "damaged", "wkt", "px", "py"],
    )
    pred = pd.DataFrame.from_records(
        [
            (a, 0.9, 0.8, 15, 15),  # damaged building found
            (a, 0.7, 0.6, 16, 16),  # duplicate
            (a, 0.8, 0.9, 95, 95),  # on the ignored building
            (a, 0.6, 0.1, 200, 200),  # phantom
            (a, 0.1, 0.9, 55, 55),  # below the cutoff
            (b, 0.9, 0.3, 15, 15),  # damaged building found, not flagged
            (b, 0.5, 0.7, 55, 55),
            (b, 0.95, 0.9, 200, 200),  # phantom
        ],
        columns=["image_id", "score", "p_damaged", "px", "py"],
    )
    names = [f"{i}.tif" for i in (a, b, c)]
    counts = _chip_counts(pred, gt, images, 0.5, 0.4, names)
    assert set(counts) == set(names) and set(counts[names[2]].values()) == {0}
    expected = building_metrics(pred, gt, images, 0.4, damage_threshold=0.5)
    assert expected["n_duplicate"] and expected["n_phantom"] and expected["n_ignored"]
    assert metrics_from_counts(sum_counts(counts)) == {
        "building_recall": expected["recall"],
        "damaged_recall": expected["damaged_recall"],
        "precision": expected["precision"],
        "duplicates_per_building": expected["duplicates_per_gt"],
        "inspections_per_damaged": expected["inspections_per_damaged"],
    }


def test_export_onnx(
    toy_chips: Path, toy_labels: Path, base_hyperparameters: dict[str, Any], tiny_weights: str
) -> None:
    import onnx
    from ffdamage.checkpoint import load_full

    from models.ffdamage_xbd.pipeline import export_onnx

    model, _ = load_full(tiny_weights)
    onnx_bytes = export_onnx.entrypoint(trained_model=model, hyperparameters={**base_hyperparameters, **TINY_HP})
    assert isinstance(onnx_bytes, bytes)
    loaded = onnx.load_from_string(onnx_bytes)
    assert [i.name for i in loaded.graph.input] == ["image"]
    assert [o.name for o in loaded.graph.output] == ["heat", "offset", "damage"]


@pytest.fixture(scope="session")
def tiny_merged_weights(tmp_path_factory: pytest.TempPathFactory, tiny_weights: str) -> str:
    """Like the shipped checkpoint: LoRA merged into the encoder (rank 0)."""
    from ffdamage.checkpoint import load_full, save_full
    from ffdamage.lora import merge_lora

    model, meta = load_full(tiny_weights)
    path = tmp_path_factory.mktemp("tiny_merged") / "base.pt"
    save_full(merge_lora(model), str(path), meta)
    return str(path)


def test_train_model_lora(
    toy_chips: Path, toy_labels: Path, base_hyperparameters: dict[str, Any], tiny_merged_weights: str
) -> None:
    """lora_rank > 0 adds adapters to the merged encoder, trains them, and the export merges them back."""
    import onnx
    import torch
    from ffdamage.checkpoint import load_full
    from ffdamage.model.backbone import LoRALinear

    from models.ffdamage_xbd.pipeline import export_onnx

    hp = {**base_hyperparameters, **TINY_HP, "lora_rank": 2}
    info = _split(toy_chips, toy_labels, hp)
    model = _train(toy_chips, toy_labels, hp, tiny_merged_weights, info)
    lora = [m for m in model.modules() if isinstance(m, LoRALinear)]
    assert lora and any(float(m.lora_B.abs().sum()) > 0 for m in lora)
    base, _ = load_full(tiny_merged_weights)
    b = dict(base.named_parameters())
    for n, p in model.named_parameters():  # encoder base weights untouched
        if n.startswith("backbone.vit.") and "lora_" not in n:
            assert torch.equal(p.detach().cpu(), b[n.replace(".base.", ".")].detach().cpu()), n
    loaded = onnx.load_from_string(export_onnx.entrypoint(trained_model=model, hyperparameters=hp))
    assert [o.name for o in loaded.graph.output] == ["heat", "offset", "damage"]


@pytest.fixture(scope="session")
def toy_frames(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """Raw (non-georeferenced) frames + images.json (native GSD, split, corners for one) + pixel-space labels."""
    import json

    import numpy as np
    from PIL import Image

    root = tmp_path_factory.mktemp("toy_frames")
    images, feats, meta = root / "images", [], {}
    images.mkdir()
    rng = np.random.default_rng(0)
    for k in range(4):
        name = f"DJI_{k:04d}.JPG"
        arr = rng.integers(0, 80, (96, 128, 3), dtype=np.uint8)
        x0, y0 = 20 + 10 * k, 30
        arr[y0 : y0 + 24, x0 : x0 + 24] = 230
        Image.fromarray(arr).save(images / name, quality=95)
        ring = [[x0, y0], [x0 + 24, y0], [x0 + 24, y0 + 24], [x0, y0 + 24], [x0, y0]]
        feats.append(
            {
                "type": "Feature",
                "properties": {"image": name, "damaged": k % 2 == 0},
                "geometry": {"type": "Polygon", "coordinates": [ring]},
            }
        )
        meta[name] = {"gsd_m": 0.25, "split": {2: "test", 3: "val"}.get(k, "train")}
    meta["DJI_0000.JPG"]["corners"] = [[85.0, 28.0], [85.0003, 28.0], [85.0003, 27.9998], [85.0, 27.9998]]
    (images / "images.json").write_text(json.dumps(meta))
    labels = root / "labels.geojson"
    labels.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    return images, labels


def test_frames_pipeline(
    toy_frames: tuple[Path, Path],
    base_hyperparameters: dict[str, Any],
    tiny_merged_weights: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Raw-frame dataset: predefined split from images.json, LoRA training, evaluation and frame prediction."""
    import onnxruntime as ort

    from models.ffdamage_xbd import pipeline
    from models.ffdamage_xbd.pipeline import evaluate_model, export_onnx, predict

    intervals: list[dict[str, Any]] = []
    monkeypatch.setattr(pipeline, "log_metric_intervals", intervals.append)
    images, labels = toy_frames
    hp = {**base_hyperparameters, **TINY_HP, "gsd_m": 0.5, "lora_rank": 2}
    info = _split(images, labels, hp)
    assert info["strategy"] == "predefined"
    assert info["val_chip_names"] == ["DJI_0003.JPG"] and info["test_chip_names"] == ["DJI_0002.JPG"]
    assert len(info["train_chip_names"]) == 2
    model = _train(images, labels, hp, tiny_merged_weights, info)
    assert model.ffdamage_meta["gsd_m"] == 0.5
    metrics = evaluate_model.entrypoint(
        trained_model=model,
        dataset_chips={"image": str(images)},
        dataset_labels=str(labels),
        hyperparameters=hp,
        split_info=info,
        base_model_weights=tiny_merged_weights,
        num_classes=2,
    )
    assert 0.0 <= metrics["building_recall"] <= 1.0
    assert intervals == []  # windows of raw frames are not x-y-z tiles
    session = ort.InferenceSession(export_onnx.entrypoint(trained_model=model, hyperparameters=hp))
    fc = predict(session, {"image": str(images)}, {"confidence_threshold": 0.0, "window": 64, "overlap": 0})
    assert fc["type"] == "FeatureCollection" and fc["features"]
    props = fc["features"][0]["properties"]
    assert {"class", "confidence", "p_damaged", "image", "px", "py"} <= set(props)
    by_image = {f["properties"]["image"] for f in fc["features"]}
    assert by_image <= {f"DJI_{k:04d}.JPG" for k in range(4)}
    for f in fc["features"]:
        p = f["properties"]
        assert 0 <= p["px"] <= 128 and 0 <= p["py"] <= 96
        if p["image"] == "DJI_0000.JPG":
            x, y = f["geometry"]["coordinates"]
            assert 84.99 < x < 85.01 and 27.99 < y < 28.01
        else:
            assert f["geometry"] is None
    from fair.stac.validators import validate_predictions_geojson

    assert validate_predictions_geojson(fc) == []


def test_frames_without_a_test_split_are_refused(
    toy_frames: tuple[Path, Path], base_hyperparameters: dict[str, Any], tmp_path: Path
) -> None:
    images, labels = toy_frames
    for frame in images.iterdir():
        (tmp_path / frame.name).symlink_to(frame)
    meta = json.loads((images / "images.json").read_text())
    (tmp_path / "images.json").unlink()
    (tmp_path / "images.json").write_text(json.dumps({k: {**v, "split": "train"} for k, v in meta.items()}))
    with pytest.raises(ValueError, match="train, val or test"):
        _split(tmp_path, labels, base_hyperparameters)


def test_training_labels(tmp_path: Path) -> None:
    """fAIr's class value in `label` becomes `damaged`; point labels become 10 m squares (degrees; pixels on frames)."""
    import json

    from models.ffdamage_xbd.pipeline import _training_labels

    feats = [
        {
            "type": "Feature",
            "properties": {"class": "damaged", "label": 2},
            "geometry": {"type": "Point", "coordinates": [85.0, 28.0]},
        },
        {
            "type": "Feature",
            "properties": {"class": "undamaged", "label": 1},
            "geometry": {"type": "Polygon", "coordinates": [[[85, 28], [85.0001, 28], [85.0001, 28.0001], [85, 28]]]},
        },
        {
            "type": "Feature",
            "properties": {"damaged": None},
            "geometry": {"type": "Polygon", "coordinates": [[[85, 28], [85.0001, 28], [85.0001, 28.0001], [85, 28]]]},
        },
    ]
    src = tmp_path / "labels.geojson"
    src.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    out = json.loads(_training_labels(src, None).read_text())["features"]
    assert [f["properties"].get("damaged") for f in out] == [True, False, None]
    (ring,) = out[0]["geometry"]["coordinates"][0]
    xs, ys = [p[0] for p in ring], [p[1] for p in ring]
    assert (max(ys) - min(ys)) * 110_574 == pytest.approx(10.0, rel=1e-6)
    assert (max(xs) - min(xs)) * 111_320 * 0.8829475928589269 == pytest.approx(10.0, rel=1e-6)  # cos 28 deg

    frame = [
        {
            "type": "Feature",
            "properties": {"image": "a.jpg", "label": 1},
            "geometry": {"type": "Point", "coordinates": [100.0, 50.0]},
        }
    ]
    src.write_text(json.dumps({"type": "FeatureCollection", "features": frame}))
    (ring,) = json.loads(_training_labels(src, {"a.jpg": {"gsd_m": 0.05}}).read_text())["features"][0]["geometry"][
        "coordinates"
    ][0]
    assert max(p[0] for p in ring) - min(p[0] for p in ring) == pytest.approx(200.0)  # 10 m / 0.05 m per px
    with pytest.raises(ValueError, match="gsd_m"):
        _training_labels(src, {})


def test_tune_cutoffs(
    toy_chips: Path, toy_labels: Path, base_hyperparameters: dict[str, Any], tiny_weights: str
) -> None:
    """Recommended values are inference keys within their spec ranges; with fewer than MIN_DAMAGED_FOR_CUTOFF damaged
    labels damage_threshold keeps its default (absent from the recommendation)."""
    from models.ffdamage_xbd.pipeline import tune_cutoffs

    hp = {**base_hyperparameters, **TINY_HP}
    info = _split(toy_chips, toy_labels, hp)
    model = _train(toy_chips, toy_labels, hp, tiny_weights, info)
    params = tune_cutoffs.entrypoint(
        trained_model=model,
        dataset_chips={"image": str(toy_chips)},
        dataset_labels=str(toy_labels),
        hyperparameters=hp,
        split_info=info,
    )
    assert set(params) <= {"confidence_threshold", "damage_threshold", "damage_weight"}
    assert "damage_threshold" not in params  # 24 toy buildings, 12 damaged at most
    for value in params.values():
        assert 0.0 <= value <= 1.0


def test_calibrate_only(
    toy_chips: Path, toy_labels: Path, base_hyperparameters: dict[str, Any], tiny_weights: str
) -> None:
    """epochs = 0 returns the base weights unchanged, with the requested GSD in the meta."""
    import torch
    from ffdamage.checkpoint import load_full

    hp = {**base_hyperparameters, **TINY_HP, "epochs": 0, "gsd_m": 0.25}
    info = _split(toy_chips, toy_labels, hp)
    model = _train(toy_chips, toy_labels, hp, tiny_weights, info)
    base, _ = load_full(tiny_weights)
    for (n, p), (_, q) in zip(model.state_dict().items(), base.state_dict().items(), strict=True):
        assert torch.equal(p.cpu(), q.cpu()), n
    assert model.ffdamage_meta["gsd_m"] == 0.25


def test_tune_cutoffs_damage_weight(
    toy_chips: Path, toy_labels: Path, base_hyperparameters: dict[str, Any], tiny_weights: str
) -> None:
    """The recommended cutoff comes with the damage weight of the score it was fitted on."""
    import numpy as np

    from models.ffdamage_xbd.pipeline import _predict_split, tune_cutoffs

    hp = {**base_hyperparameters, **TINY_HP, "epochs": 0}
    info = _split(toy_chips, toy_labels, hp)
    model = _train(toy_chips, toy_labels, hp, tiny_weights, info)
    chips = {"image": str(toy_chips)}
    names = info["val_chip_names"]
    raw = _predict_split(model, chips, str(toy_labels), names, hp)[0]
    weighted = _predict_split(model, chips, str(toy_labels), names, {**hp, "damage_weight": 0.5})[0]
    np.testing.assert_allclose(weighted.score, raw.score * (1 + 0.5 * raw.p_damaged) / 1.5, rtol=1e-5)
    params = tune_cutoffs.entrypoint(
        trained_model=model,
        dataset_chips=chips,
        dataset_labels=str(toy_labels),
        hyperparameters={**hp, "damage_weight": 0.5},
        split_info=info,
    )
    assert params["damage_weight"] == 0.5


def test_damage_cutoff() -> None:
    """Highest cutoff reaching the recall target, within the cost limit; target out of reach or too few -> default."""
    from models.ffdamage_xbd.pipeline import MIN_DAMAGED_FOR_CUTOFF, damage_cutoff

    n = 40
    p_found = [0.9] * 20 + [0.6] * 10 + [0.2] * 6  # 36 of 40 damaged found
    cutoff, info = damage_cutoff(p_found, n, 0.75, p_found)  # needs 30 -> the 30th highest is 0.6
    assert cutoff == 0.6 and info["target_reached"] and info["damaged_recall"] == 0.75
    cutoff, info = damage_cutoff(p_found, n, 0.95, p_found)  # needs 38 > 36 found -> default, not "flag everything"
    assert cutoff is None and info["kept_default"] and not info["target_reached"]
    assert info["recall_ceiling"] == 0.9 and info["damaged_recall"] == 0.75
    assert damage_cutoff([0.123456] * 30, n, 0.5, [0.123456] * 30)[0] == 0.1234  # floored: boundary stays flagged
    assert damage_cutoff([0.9] * 5, MIN_DAMAGED_FOR_CUTOFF - 1, 0.8, [0.9] * 5)[0] is None
    assert damage_cutoff([0.9] * 30, n, 0.0, [0.9] * 30)[0] is None


def test_damage_cutoff_cost_limit() -> None:
    """Below the default, the cutoff stops where inspections per damaged building found pass the limit."""
    from models.ffdamage_xbd.pipeline import damage_cutoff

    found = [0.9] * 20 + [0.3] * 5 + [0.1] * 10
    alerts = [*found, *[0.15] * 100]  # 135 alerts at 0.1 for 35 damaged: 3.9 per damaged building
    cutoff, info = damage_cutoff(found, 40, 0.8, alerts)
    assert cutoff == 0.3 and info["capped_by_cost"] and not info["target_reached"]
    assert info["inspections_per_damaged"] == 1.0
    cutoff, info = damage_cutoff(found, 40, 0.8, alerts, max_inspections=4)
    assert cutoff == 0.1 and info["target_reached"] and not info["capped_by_cost"]
    # damage so rare that the default already costs more than the limit: the default's cost is the limit
    cutoff, _ = damage_cutoff(found, 40, 0.8, [*alerts, *[0.95] * 200])
    assert cutoff == 0.1


def test_saddle_default_follows_resolution() -> None:
    from models.ffdamage_xbd.predict import saddle_threshold

    assert saddle_threshold({}) == 0.0 and saddle_threshold({"gsd_m": 0.5}) == 0.0
    assert saddle_threshold({"gsd_m": 0.1}) == 0.5
    assert saddle_threshold({"gsd_m": 0.1, "saddle_threshold": 0.0}) == 0.0


def test_predict_module_imports_no_zenml() -> None:
    """Live serving imports predict.py alone (no ZenML / mlflow); it re-exports through pipeline.py."""
    import ast

    import models.ffdamage_xbd.pipeline as pipeline
    import models.ffdamage_xbd.predict as serving

    src = Path(serving.__file__).read_text()
    names = {a.name for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Import) for a in n.names}
    names |= {n.module or "" for n in ast.walk(ast.parse(src)) if isinstance(n, ast.ImportFrom)}
    assert not {
        m for m in names if m.split(".")[0] in {"zenml", "mlflow"} or m.startswith(("fair.zenml", "fair.client"))
    }
    assert pipeline.predict is serving.predict


def test_run_inference_predicts_a_large_area_block_by_block(block_tile_counts) -> None:
    from models.ffdamage_xbd import pipeline

    assert block_tile_counts(pipeline, "image") == [256, 96, 96, 36]


def test_run_inference_sends_raw_frames_to_predict_in_one_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json

    from models.ffdamage_xbd import pipeline

    (tmp_path / "images.json").write_text(json.dumps({"frame.jpg": {"gsd_m": 0.1}}))
    (tmp_path / "frame.jpg").write_bytes(b"")
    calls: list[dict[str, str]] = []
    monkeypatch.setattr("fair.serve.base.load_session", lambda _uri: None)
    monkeypatch.setattr(
        pipeline,
        "predict",
        lambda _session, images, _params: calls.append(images) or {"type": "FeatureCollection", "features": []},
    )

    pipeline.run_inference.entrypoint("model.onnx", {"image": str(tmp_path)}, {})

    assert calls == [{"image": str(tmp_path)}]
