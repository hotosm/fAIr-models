"""Synthetic grids exercise the ordinary fAIr label-to-split contract without model weights."""

import json
from pathlib import Path

import mercantile
import numpy as np
import pystac
import pytest
import rasterio
from rasterio.transform import from_bounds
from shapely.geometry import box, mapping, shape

from fair.client import FairClient
from fair.stac.splits import chip_tile, split_areas
from fair.stac.validators import validate_compatibility, validate_hyperparameters
from fair.zenml.config import generate_training_config
from models.heimdall_tents import pipeline
from models.heimdall_tents.fair_data import label_features, read_chip
from models.heimdall_tents.tests.conftest import create_toy_data


@pytest.fixture
def registered(tmp_path):
    # Replace the integration toy grid and labels with a contiguous, independently generated grid.
    base = pystac.Item.from_file(str(Path(__file__).parents[1] / "stac-item.json"))
    fixture = create_toy_data(tmp_path)
    dataset = pystac.Item.from_file(str(fixture["dataset_stac_item"]))
    dataset.id = "synthetic-registered-grid"
    root = tmp_path / "registered"
    root.mkdir()
    dataset.assets["chips-image"].href = str(root)
    rows = []
    for i in range(5):
        t = mercantile.Tile(2000 + i, 1800, 12)
        w, s, e, n = mercantile.bounds(t)
        poly = box(w + (e - w) * 0.2, s + (n - s) * 0.3, w + (e - w) * 0.6, s + (n - s) * 0.7)
        rows.append(
            {"type": "Feature", "geometry": mapping(poly), "properties": {"class": "tent", "instance_id": str(i)}}
        )
        with rasterio.open(
            root / f"OAM-{t.x}-{t.y}-{t.z}.tif",
            "w",
            driver="GTiff",
            width=256,
            height=256,
            count=3,
            dtype="uint8",
            crs="EPSG:4326",
            transform=from_bounds(w, s, e, n, 256, 256),
            nodata=0,
        ) as f:
            data = np.full((3, 256, 256), 30 + i, np.uint8)
            data[:, 0, :] = 0
            f.write(data)
    dataset.bbox = [mercantile.bounds(2000, 1800, 12).west, s, e, n]
    dataset.geometry = mapping(box(*dataset.bbox))
    original = fixture["labels"] / "labels.geojson"
    original.write_text(json.dumps({"type": "FeatureCollection", "features": rows}))
    assert dataset.properties["license"] == "CC0-1.0"
    assert validate_compatibility(base, dataset) == []
    override = {"licensed_complete_grid": True}
    assert not validate_hyperparameters(override, base)
    labels = FairClient()._adapt_labels(base, dataset, "unit", None, tmp_path / "config")
    config = generate_training_config(base, dataset, "unit", override, labels_href=labels)
    assert config["steps"]["train_model"]["parameters"]["dataset_id"] == dataset.id
    params = config["parameters"]
    assert params["num_classes"] == 2 and params["hyperparameters"]["licensed_complete_grid"] is True
    return params["dataset_chips"], labels, params["hyperparameters"]


def test_real_adaptation_and_split(registered):
    chips, labels, hp = registered
    info = pipeline.split_dataset.entrypoint(chips, labels, hp)
    assert info == pipeline.split_plan(*registered)
    assert (info["train_count"], info["excluded_count"], info["val_count"], info["test_count"]) == (3, 1, 1, 0)
    assert len(info["input_sha256"]) == 64
    train, val = [shape(f["geometry"]) for f in split_areas(info)["features"]]
    assert train.disjoint(val) and train.distance(val) > 0
    fs = label_features(Path(labels), licensed_complete_grid=True)
    _, mask = read_chip(Path(chips["image"]) / info["val_chip_names"][0], fs)
    assert set(np.unique(mask)) == {0, 1, 255} and np.all(mask[0] == 255)
    with pytest.raises(ValueError):
        pipeline.split_plan(chips, labels, dict(hp, licensed_complete_grid=False))
    with pytest.raises(ValueError, match="conflicting"):
        pipeline.split_plan(chips, labels, dict(hp, licensed_complete_grid="true"))
    with pytest.raises(ValueError, match="conflicting"):
        pipeline.split_plan(chips, labels, dict(hp, ci_proposal_only=True))


@pytest.mark.parametrize(
    "kind", ["crossing", "repeated_id", "partial", "invalid_label", "outside", "invalid_geometry", "ignore"]
)
def test_reject_unsafe_labels(registered, kind):
    _, labels, _ = registered
    p = Path(labels) / "labels.geojson"
    data = json.loads(p.read_bytes())
    rows = data["features"]
    if kind == "crossing":
        rows[0]["geometry"] = mapping(shape(rows[0]["geometry"]).union(shape(rows[-1]["geometry"])).envelope)
    if kind == "repeated_id":
        rows[0]["properties"]["instance_id"] = rows[-1]["properties"]["instance_id"]
    if kind == "partial":
        rows[0]["properties"]["coverage_v1"] = {}
    if kind == "ignore":
        rows[0]["properties"]["ignore"] = True
    if kind == "invalid_label":
        rows[0]["properties"]["label"] = True
    if kind == "outside":
        rows[0]["geometry"] = mapping(box(10, 10, 11, 11))
    if kind == "invalid_geometry":
        w, s, e, n = shape(rows[0]["geometry"]).bounds
        rows[0]["geometry"]["coordinates"] = [[[w, s], [e, n], [w, n], [e, s], [w, s]]]
    p.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        pipeline.split_plan(*registered)


def test_reject_tamper_and_duplicate_imagery(registered):
    chips, labels, hp = registered
    root = Path(chips["image"])
    info = pipeline.split_plan(*registered)
    p = root / info["val_chip_names"][0]
    train = root / info["train_chip_names"][0]
    with rasterio.open(p, "r+") as f:
        rgb = f.read()
        rgb[0, 22, 22] += 1
        f.write(rgb)
    with pytest.raises(ValueError, match="split changed"):
        pipeline.verify_split(chips, labels, hp, info)
    with rasterio.open(p, "r+") as f, rasterio.open(train) as src:
        f.write(src.read())
    with pytest.raises(ValueError, match="Identical imagery"):
        pipeline.split_plan(*registered)
    with rasterio.open(p, "r+") as f:
        bounds = mercantile.bounds(chip_tile(train.name))
        f.transform = from_bounds(bounds.west, bounds.south, bounds.east, bounds.north, 256, 256)
    with pytest.raises(ValueError, match="XYZ location"):
        pipeline.split_plan(*registered)


def test_reject_small_grids(registered):
    from models.heimdall_tents.registered_data import registered_split

    chips, labels, hp = registered
    paths = sorted(Path(chips["image"]).glob("*.tif"))
    with pytest.raises(ValueError, match="tile gap"):
        registered_split(paths[:2], labels, hp)
    with pytest.raises(ValueError, match="distinct"):
        registered_split([*paths, paths[0]], labels, hp)


def test_user_training_requires_registered_id(registered):
    chips, labels, hp = registered
    split = pipeline.split_plan(*registered)
    with pytest.raises(ValueError, match="registered fAIr dataset ID"):
        pipeline.train_model.entrypoint(chips, labels, "unused", hp, split)


def test_demo_cannot_be_reinterpreted_as_complete(registered):
    from models.heimdall_tents.ci_zeeburg import BOUNDS
    from models.heimdall_tents.coverage_adapter import DEMO_BOUNDS
    from models.heimdall_tents.registered_data import registered_split

    _, labels, hp = registered
    item = json.loads((Path(__file__).parents[1] / "sample/stac-item.json").read_text())
    assert tuple(item["bbox"]) == BOUNDS
    for footprint in (DEMO_BOUNDS, BOUNDS):
        paths = [Path(f"OAM-{t.x}-{t.y}-{t.z}.tif") for t in mercantile.tiles(*footprint, 20)]
        with pytest.raises(ValueError, match="partial demonstration"):
            registered_split(paths, labels, hp)


def test_accepted_grid_reaches_training_step(registered, tmp_path, monkeypatch):
    """Keep actual split verification and data resolution. Replace only checkpoint I/O and fitting."""
    import hashlib
    import sys
    from types import SimpleNamespace
    from unittest.mock import Mock

    chips, labels, hp = registered
    base = tmp_path / "synthetic.bin"
    base.write_bytes(b"unchanged")
    hp["base_checkpoint_sha256"] = hashlib.sha256(base.read_bytes()).hexdigest()
    split = pipeline.split_dataset.entrypoint(*registered)
    model = object()
    loader = SimpleNamespace(
        file_sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest(),
        unpack_checkpoint=lambda data: (model, {}),
        pack_checkpoint=Mock(side_effect=AssertionError("unexpected repack")),
    )
    fake = Mock(return_value=(model, {"losses": [1.0], "val_losses": [1.0], "selected_epoch": 0}))
    monkeypatch.setitem(sys.modules, "models.heimdall_tents.fusion_model", loader)
    monkeypatch.setitem(sys.modules, "models.heimdall_tents.train_combined", SimpleNamespace(fit=fake))
    monkeypatch.setattr(pipeline, "log_loss_history", Mock())
    result = pipeline.train_model.entrypoint(
        chips, labels, str(base), hp, split, dataset_id="synthetic-registered-grid"
    )
    fake.assert_called_once_with(model, sorted(Path(chips["image"]).glob("*.tif")), Path(labels), split, hp)
    assert result == b"unchanged"


def test_projected_grid_and_missing_support(registered):
    chips, labels, hp = registered
    root = Path(chips["image"])
    for p in root.glob("*.tif"):
        bounds = mercantile.xy_bounds(chip_tile(p.name))
        with rasterio.open(p, "r+") as f:
            f.crs = "EPSG:3857"
            f.transform = from_bounds(bounds.left, bounds.bottom, bounds.right, bounds.top, 256, 256)
    info = pipeline.split_plan(*registered)
    assert info["val_count"] == 1
    p = Path(labels) / "labels.geojson"
    data = json.loads(p.read_bytes())
    val_id = str(chip_tile(info["val_chip_names"][0]).x - 2000)
    data["features"] = [f for f in data["features"] if f["properties"]["instance_id"] != val_id]
    p.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="tent and background"):
        pipeline.split_plan(chips, labels, hp)
