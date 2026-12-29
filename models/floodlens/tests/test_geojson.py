"""Spatial input checks for the standalone command."""

import json
import shutil

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_bounds

from models.floodlens.finetune import Chips, prepare


def polygon(x0, x1, field, value, y0=0, y1=1):
    return {
        "type": "Feature",
        "properties": {field: value},
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]],
        },
    }


def write_geo(path, features):
    path.write_text(json.dumps({"type": "FeatureCollection", "features": features}))
    return path


@pytest.fixture
def site(tmp_path):
    images = tmp_path / "chips"
    images.mkdir()
    labels = []
    areas = []
    for x, key in enumerate(("train", "validation", "test")):
        with rasterio.open(
            images / f"{x}.tif",
            "w",
            driver="GTiff",
            width=256,
            height=256,
            count=3,
            dtype="uint8",
            crs="EPSG:4326",
            transform=from_bounds(x, 0, x + 1, 1, 256, 256),
        ) as dst:
            dst.write(np.full((3, 256, 256), 128, dtype=np.uint8))
            valid = np.full((256, 256), 255, dtype=np.uint8)
            valid[0, :] = 0
            dst.write_mask(valid)
        labels.extend(
            [
                polygon(x, x + 0.25, "class", "water"),
                polygon(x + 0.25, x + 0.5, "class", "non-water"),
            ]
        )
        areas.append(polygon(x, x + 1, "split", key))
    return (
        images,
        write_geo(tmp_path / "labels.geojson", labels),
        write_geo(tmp_path / "regions.geojson", areas),
    )


def test_spatial_inputs(site):
    groups, summary, geo = prepare(*site)
    assert summary["chips"] == {"train": 1, "validation": 1, "test": 1}
    assert len(json.loads(geo)["features"]) == 3
    rgb, mask = Chips(groups["train"])[0]
    assert rgb.shape == (3, 256, 256)
    assert (mask[0] == 255).all() and (mask[1, :64] == 1).all()
    assert (mask[1, 64:128] == 0).all() and (mask[:, 128:] == 255).all()


def test_default_and_crossing(site):
    images, labels, _ = site
    features = json.loads(labels.read_text())["features"]
    write_geo(labels, [*features, polygon(1.9, 2.1, "class", "water")])
    _, summary, geo = prepare(images, labels)
    assert summary["excluded_crossing_features_zero_based"] == [6]
    assert summary["chips"] == {"train": 2, "validation": 1}
    assert geo == prepare(images, labels)[2]


def test_overlap(site):
    images, labels, regions = site
    shutil.copyfile(images / "0.tif", images / "duplicate.tif")
    with pytest.raises(ValueError, match="Overlapping chip"):
        prepare(images, labels, regions)


def test_bad_regions(site):
    images, labels, regions = site
    write_geo(
        regions,
        [polygon(0, 1.1, "split", "train"), polygon(1, 3, "split", "validation")],
    )
    with pytest.raises(ValueError, match="regions overlap"):
        prepare(images, labels, regions)


def test_conflicting_classes(site):
    images, labels, regions = site
    features = json.loads(labels.read_text())["features"]
    write_geo(labels, [*features, polygon(0, 0.2, "class", "non-water")])
    with pytest.raises(ValueError, match="Conflicting"):
        prepare(images, labels, regions)


def test_local_cli(site, tmp_path, monkeypatch):
    import sys

    import segmentation_models_pytorch as smp
    import torch

    from models.floodlens.finetune import main

    images, labels, regions = site
    weights = tmp_path / "base.pth"
    output = tmp_path / "result"
    model = smp.Unet(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=2)
    torch.save(model.state_dict(), weights)
    del model
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "finetune",
            "--images",
            str(images),
            "--labels",
            str(labels),
            "--regions",
            str(regions),
            "--weights",
            str(weights),
            "--out",
            str(output),
            "--epochs",
            "1",
            "--batch-size",
            "1",
        ],
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    main()
    report = json.loads((output / "metrics.json").read_text())
    assert len(report["history"]) == 1
    assert report["baseline_test"]["water_iou"] is not None
    assert report["fine_tuned_test"]["water_iou"] is not None
    assert (output / "fine_tuned.pth").stat().st_size > 0
