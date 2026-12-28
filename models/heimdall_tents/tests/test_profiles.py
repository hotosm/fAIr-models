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
