"""Synthetic fixtures; not a release sample or human-reviewed dataset."""

import json
import math
import os
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_bounds


@pytest.fixture(scope="session")
def base_model_weights(tmp_path_factory):
    """Use a real, pinned checkpoint when injected. Otherwise build a toy network for step tests."""
    import torch

    from models.heimdall_tents.fusion_model import CombinedTentModel, file_sha, pack_checkpoint

    supplied = os.environ.get("HEIMDALL_TEST_BASE_CHECKPOINT")
    if supplied is not None:
        checkpoint = Path(supplied)
        if not checkpoint.is_file() or file_sha(checkpoint) != (
            "818860cb48affd2d31ab4340c7d4d41f492d40689f28372f9bd846517a34c35a"
        ):
            pytest.fail("Supplied checkpoint is missing or has the wrong SHA-256")
        return checkpoint
    if "HEIMDALL_TEST_PARENT_ONNX" in os.environ:
        pytest.fail("Explicit parent graph injection requires the matching checkpoint")

    # Same two branches and full DINOv2 Small dimensions. No pretrained or release tensors.
    config = {
        "image_size": 518,
        "patch_size": 14,
        "num_channels": 3,
        "hidden_size": 384,
        "num_hidden_layers": 12,
        "num_attention_heads": 6,
        "mlp_ratio": 4,
        "layer_norm_eps": 1e-6,
        "hidden_act": "gelu",
        "qkv_bias": True,
        "use_swiglu_ffn": False,
    }
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        network = CombinedTentModel(config)
    network.lineage = {"kind": "synthetic_unit_test_only", "seed": 42, "release_eligible": False}
    checkpoint = tmp_path_factory.mktemp("synthetic-weights") / "toy.pt"
    checkpoint.write_bytes(pack_checkpoint(network))
    return checkpoint


def create_toy_data(root, include_ignore=False):
    root = Path(root)
    chips = root / "chips"
    labels = root / "labels"
    chips.mkdir()
    labels.mkdir()
    features = []
    z = 19

    def lon(x):
        return x / (2**z) * 360 - 180

    def lat(y):
        return math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / (2**z)))))

    for delta in [0, 1, 16, 17]:
        x = 262144 + delta
        y = 262144
        west, east = lon(x), lon(x + 1)
        north, south = lat(y), lat(y + 1)
        rgb = np.full((3, 256, 256), 45, np.uint8)
        rgb[:, 80:160, 72:152] = 220
        with rasterio.open(
            chips / f"OAM-{x}-{y}-{z}.tif",
            "w",
            driver="GTiff",
            width=256,
            height=256,
            count=3,
            dtype="uint8",
            crs="EPSG:4326",
            transform=from_bounds(west, south, east, north, 256, 256),
        ) as f:
            f.write(rgb)

        def polygon(c0, r0, c1, r1, west=west, east=east, north=north, south=south):
            w = west + (east - west) * c0 / 256
            e = west + (east - west) * c1 / 256
            n = north + (south - north) * r0 / 256
            s = north + (south - north) * r1 / 256
            return {"type": "Polygon", "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]]}

        features.append(
            {"type": "Feature", "properties": {"label": 1, "class": "tent"}, "geometry": polygon(72, 80, 152, 160)}
        )
        if include_ignore:
            features.append({"type": "Feature", "properties": {"label": 255}, "geometry": polygon(0, 0, 256, 32)})
    (labels / "labels.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": features}))
    west = lon(262144)
    east = lon(262162)
    north = lat(262144)
    south = lat(262145)
    geometry = {
        "type": "Polygon",
        "coordinates": [[[west, south], [east, south], [east, north], [west, north], [west, south]]],
    }
    stac = {
        "type": "Feature",
        "stac_version": "1.1.0",
        "id": "heimdall-synthetic-contract-fixture",
        "geometry": geometry,
        "bbox": [west, south, east, north],
        "stac_extensions": ["https://stac-extensions.github.io/label/v1.0.1/schema.json"],
        "properties": {
            "datetime": "2026-01-01T00:00:00Z",
            "title": "Synthetic integration fixture",
            "description": "Artificial pixels and polygons for software integration only",
            "label:type": "vector",
            "label:tasks": ["segmentation"],
            "label:properties": ["class"],
            "label:classes": [{"name": "class", "classes": ["tent"]}],
            "label:description": "Synthetic tent rectangles",
            "keywords": ["tent", "polygon"],
            "license": "CC0-1.0",
            "version": "1",
            "fair:user_id": "test",
            "providers": [{"name": "Heimdall Research", "roles": ["producer"]}],
        },
        "assets": {
            "chips-image": {"href": str(chips), "type": "image/tiff", "roles": ["data"]},
            "labels": {"href": str(labels), "type": "application/geo+json", "roles": ["labels"]},
        },
        "links": [],
    }
    item = root / "dataset-stac-item.json"
    item.write_text(json.dumps(stac, indent=2) + "\n")
    return {"chips": chips, "labels": labels, "dataset_stac_item": item}


@pytest.fixture(scope="session")
def generate_toy_dataset(tmp_path_factory):
    from models.heimdall_tents import coverage_adapter as ca

    data = create_toy_data(tmp_path_factory.mktemp("combined-synthetic"), include_ignore=True)
    paths = sorted(Path(data["chips"]).glob("*.tif"))
    expected = np.zeros((256, 256), dtype=np.uint8)
    expected[:32, :] = 255
    expected[80:160, 72:152] = 1
    identity = (ca.digest(ca.label_file(data["labels"]).read_bytes()), ca.roster(paths))
    assert len(paths) == 4 and not ca.EXPLICIT_TARGETS
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(ca.EXPLICIT_TARGETS, identity, {p.name: ca.digest(expected.tobytes()) for p in paths})
        yield data
