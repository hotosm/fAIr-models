import json

import pytest
import rasterio

from fair.stac.label_classes import adapt_features
from models.heimdall_tents import pipeline
from models.heimdall_tents.tests.conftest import create_toy_data


def test_pinned_complete_fixture_rejects_changed_pixels(tmp_path):
    from pathlib import Path

    fixture = create_toy_data(tmp_path)
    model = json.loads((Path(__file__).parents[1] / "stac-item.json").read_text())
    dataset = json.loads(fixture["dataset_stac_item"].read_text())
    labels = fixture["labels"] / "labels.geojson"
    doc = json.loads(labels.read_text())
    doc["features"] = adapt_features(doc["features"], dataset["properties"], model["properties"])
    labels.write_text(json.dumps(doc, separators=(",", ":")))
    chips = {"image": str(fixture["chips"])}
    hp = {k[9:]: v for k, v in model["properties"]["mlm:hyperparameters"].items() if k.startswith("training.")}
    split = pipeline.split_plan(chips, str(labels.parent), hp)
    assert split["train_count"] == split["val_count"] == 2
    with rasterio.open(next(fixture["chips"].glob("*.tif")), "r+") as ds:
        rgb = ds.read()
        rgb[0, 0, 0] += 1
        ds.write(rgb)
    with pytest.raises(ValueError, match="Synthetic data mismatch"):
        pipeline.split_plan(chips, str(labels.parent), hp)


def test_packed_sample_declares_polygon_geometry(tmp_path):
    from pathlib import Path

    import pystac

    from fair.sample import unpack_sample
    from fair.stac.validators import validate_compatibility

    root = Path(__file__).parents[1]
    model = pystac.Item.from_file(str(root / "stac-item.json"))
    sample = pystac.Item.from_file(str(unpack_sample(root / "sample/stac-item.json", tmp_path)))
    assert sample.properties["fair:geometry_type"] == "polygon"
    assert "polygon" in sample.properties["keywords"]
    assert validate_compatibility(model, sample) == []


def test_zeeburg_checks_decoded_tiles_and_coverage(tmp_path):
    from pathlib import Path

    import pystac
    from affine import Affine

    from fair.client import FairClient
    from fair.sample import unpack_sample
    from models.heimdall_tents import ci_zeeburg as ci
    from models.heimdall_tents.coverage_adapter import preflight, roster
    from models.heimdall_tents.fair_data import label_features, read_chip

    root = Path(__file__).parents[1]
    base = pystac.Item.from_file(str(root / "stac-item.json"))
    sample = pystac.Item.from_file(str(unpack_sample(root / "sample/stac-item.json", tmp_path)))
    sample.make_asset_hrefs_absolute()
    labels = Path(FairClient()._adapt_labels(base, sample, "unit", None, tmp_path / "cfg"))
    hp = {k[9:]: v for k, v in base.properties["mlm:hyperparameters"].items() if k.startswith("training.")}
    chips = {"image": sample.assets["chips-image"].href}
    paths = pipeline.chip_paths(chips)
    before = pipeline.split_plan(chips, str(labels), hp)
    assert [before[k + "_count"] for k in ("train", "excluded", "val")] == [15, 5, 5]
    for role in ("train", "val"):
        assert ci.supervised(before, hp, role) == [ci.SUPPORTED[role]]

    # Both outlines have edges through pixel centers. The two rounding errors
    # cancel in a pooled count, so check each approved target separately.
    features = label_features(labels)
    for role, edge, value, positives, known in (
        ("train", (165, 130), 0, 393, 2244),
        ("val", (153, 135), 1, 483, 2401),
    ):
        _, target = read_chip(Path(chips["image"]) / ci.SUPPORTED[role], features)
        assert target[edge] == value
        assert (target == 1).sum() == positives
        assert (target != 255).sum() == known

    # Even a fully ignored buffer tile must retain its exact RGB values and grid.
    tile = Path(chips["image"]) / before["excluded_chip_names"][0]
    original = roster(paths)
    with rasterio.open(tile) as src:
        profile, data = src.profile.copy(), src.read()
    with rasterio.open(tile, "w", **dict(profile, compress="deflate")) as dst:
        dst.write(data)
    assert roster(paths) != original
    assert pipeline.split_plan(chips, str(labels), hp) == before

    with pytest.raises(ValueError, match="Duplicate chip"):
        preflight(paths + paths[:1], labels, hp)
    with pytest.raises(ValueError, match="coverage roster"):
        preflight(paths[:-1], labels, hp)
    with pytest.raises(ValueError, match="coverage mode"):
        preflight(paths, labels, dict(hp, coverage_sha256="0" * 64))

    altered = tmp_path / "altered.geojson"
    doc = json.loads((labels / "labels.geojson").read_text())
    doc["features"][0]["properties"]["label"] = 255
    altered.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match=r"Wrong Zeeburg labels|Missing or wrong fixture pin"):
        preflight(paths, altered, hp)
    with pytest.raises(ValueError, match="sidecar"):
        preflight(paths, labels, dict(hp, instance_review_sha256="0" * 64))

    data[0, 0, 0] ^= 1
    with rasterio.open(tile, "r+") as dst:
        dst.write(data)
    with pytest.raises(ValueError, match="decoded RGB"):
        pipeline.verify_split(chips, str(labels), hp, before)
    data[0, 0, 0] ^= 1
    with rasterio.open(tile, "r+") as dst:
        dst.write(data)
        dst.nodata = 0
    with pytest.raises(ValueError, match="validity"):
        preflight(paths, labels, hp)
    with rasterio.open(tile, "w", **dict(profile, transform=profile["transform"] * Affine.translation(1, 0))) as dst:
        dst.write(data)
    with pytest.raises(ValueError, match="grid mismatch"):
        preflight(paths, labels, hp)
