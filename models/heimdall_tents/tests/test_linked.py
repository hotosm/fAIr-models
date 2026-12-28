"""Ensure the linked example and CI sample remain distinct without opening imagery."""

import json
from pathlib import Path

import numpy as np
import pytest
from affine import Affine
from rasterio.features import rasterize

from models.heimdall_tents import ci_zeeburg, grouped, reviewed
from models.heimdall_tents.registry import BOUNDS, NIJMEGEN, REGISTRY

HERE = Path(__file__).resolve().parents[1]


def load_item(name):
    return json.loads((HERE / name).read_text())


def defaults():
    return {
        k[9:]: v
        for k, v in load_item("stac-item.json")["properties"]["mlm:hyperparameters"].items()
        if k.startswith("training.")
    }


def test_sparse_release_separate_from_sample():
    hp = defaults()
    item = load_item("finetune-example.json")
    preview = load_item("stac-item.json")["properties"]["fair:preview"]
    assert tuple(preview["bbox"]) == tuple(item["bbox"]) == BOUNDS
    assert preview["imagery"]["url"] == next(v["href"] for v in item["links"] if v["rel"] == "xyz")
    assert tuple(load_item("sample/stac-item.json")["bbox"]) == ci_zeeburg.BOUNDS != BOUNDS
    assert hp["coverage_sha256"] == REGISTRY and ci_zeeburg.enabled(hp)
    assert reviewed.registry()["nijmegen_profile"] == NIJMEGEN
    with pytest.raises(ValueError):
        reviewed.profile({**hp, "coverage_sha256": ci_zeeburg.PIN})
    with pytest.raises(ValueError):
        reviewed.profile({**hp, "licensed_complete_grid": True})


def test_sparse_vectors_and_known_masks():
    p = reviewed.profile(defaults())
    labels = load_item("finetune-labels.geojson")["features"]
    original = {f["properties"]["instance_id"]: reviewed.key(f["geometry"]) for f in labels}
    assert len(original) == len(labels) == 19
    ids = {}
    counts = {role: np.zeros(3, dtype=np.int64) for role in ["train", "excluded", "val"]}
    for row in p["chips"].values():
        grid = Affine(*row["affine"])
        labels_here = [w for w in row["windows"] if w["kind"] == "tent"]
        for w in labels_here:
            assert w["id"] not in ids
            ids[w["id"]] = reviewed.key(w["geometry"])
        entries = [(w["geometry"], 1) for w in labels_here] + [(g, 255) for g in row["ignore"]]
        y = rasterize(entries, out_shape=(256, 256), transform=grid, dtype="uint8")
        assert reviewed.digest(y.tobytes()) == row["mask"]
        regions = grouped.assign(row, grid, None, y)["windows"]
        assert sum(int(region.sum()) for _, region in regions) == int((y != 255).sum())
        counts[row["role"]] += np.array([(y == v).sum() for v in (1, 0, 255)])
    assert ids == original
    assert counts["train"].tolist() == [24312, 46515, 191317]
    assert counts["excluded"].tolist() == [0, 0, 131072]
    assert counts["val"].tolist() == [9265, 16907, 104900]
