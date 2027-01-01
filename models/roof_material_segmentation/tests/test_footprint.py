"""Spatial input and provenance regression checks."""

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import LineString, Polygon, box

from models.roof_material_segmentation.data import (
    prepare_footprints,
    validate_inputs,
)
from models.roof_material_segmentation.network import load_state_dict_recorded, record_provenance


def write_image(path: Path, **kwargs: Any) -> Path:
    options = dict(
        driver="GTiff",
        width=4,
        height=4,
        count=3,
        dtype="uint8",
        crs="EPSG:3857",
        transform=from_origin(0, 0.4, 0.1, 0.1),
    )
    options.update(kwargs)
    with rasterio.open(path, "w", **options):
        pass
    return path


def footprints(*geometries: object, crs: str | None = "EPSG:3857") -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(geometry=list(geometries), crs=crs)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"crs": None}, "CRS"),
        ({"count": 4}, "3 bands"),
        ({"dtype": "uint16"}, "uint8"),
    ],
)
def test_invalid_image(tmp_path: Path, options: dict[str, Any], message: str) -> None:
    with (
        rasterio.open(write_image(tmp_path / "image.tif", **options)) as image,
        pytest.raises(ValueError, match=message),
    ):
        validate_inputs(image)


def test_footprints_need_a_crs() -> None:
    with pytest.raises(ValueError, match="CRS"):
        prepare_footprints(footprints(box(0, 0, 0.2, 0.2), crs=None))


def test_invalid_footprints_are_repaired_not_rejected() -> None:
    """Self-intersecting geometries are repaired; lines and empty ones are dropped."""
    bowtie = Polygon([(1, 1), (5, 5), (5, 1), (1, 5)])
    square = Polygon([(6, 6), (9, 6), (9, 9), (6, 9)])
    with pytest.warns(UserWarning):
        result = prepare_footprints(footprints(bowtie, LineString([(0, 0), (2, 2)]), Polygon(), square))
    assert len(result) == 2 and result.geometry.is_valid.all()


def test_resolution_warning(tmp_path: Path) -> None:
    with (
        rasterio.open(write_image(tmp_path / "image.tif", transform=from_origin(0, 4, 1, 1))) as image,
        pytest.warns(UserWarning, match="4 to 30 cm"),
    ):
        validate_inputs(image)


def test_provenance_and_loading(tmp_path: Path) -> None:
    import torch

    path = tmp_path / "weights"
    path.write_bytes(b"weights")
    assert record_provenance("local-source", "test-licence", path) == {
        "source_url": "local-source",
        "licence": "test-licence",
        "sha256": hashlib.sha256(b"weights").hexdigest(),
    }
    module = torch.nn.Linear(2, 3)
    state = {"weight": torch.ones(3, 2), "bias": torch.zeros(4), "foreign": torch.ones(1)}
    assert load_state_dict_recorded(module, state) == {
        "loaded": ["weight"],
        "skipped": ["bias", "foreign"],
    }
    assert torch.equal(module.weight, state["weight"])


class FakeSession:
    """Predict tile everywhere so footprint constraints cannot pass vacuously."""

    def __init__(self) -> None:
        self.calls: list[dict[str, np.ndarray]] = []

    def get_inputs(self) -> list[Any]:
        from types import SimpleNamespace

        return [SimpleNamespace(name=n) for n in ("image", "footprint", "has_footprint")]

    def get_outputs(self) -> list[Any]:
        from types import SimpleNamespace

        return [SimpleNamespace(name="logits")]

    def get_modelmeta(self) -> Any:
        from types import SimpleNamespace

        return SimpleNamespace(custom_metadata_map={"model_id": "test", "class_set": "[]", "weight_provenance": "{}"})

    def run(self, outputs: list[str], inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
        assert outputs == ["logits"]
        self.calls.append(inputs)
        logits = np.zeros((1, 6, 256, 256), dtype=np.float32)
        logits[:, 3] = 10
        return [logits]


def test_predict_footprints(generate_toy_dataset, tmp_path) -> None:
    from shapely.geometry import shape

    from models.roof_material_segmentation.pipeline import predict

    chips = {"image": generate_toy_dataset["chips"]}
    supplied = footprints(box(20, 2, 30, 12))
    path = tmp_path / "spanning.geojson"
    supplied.to_file(path)
    session = FakeSession()
    features = predict(session, chips, {"footprints_geojson_uri": path.read_text()})["features"]
    assert all(call["has_footprint"].item() == 1 for call in session.calls)
    assert session.calls[0]["footprint"].any() and session.calls[1]["footprint"].any()
    assert not session.calls[2]["footprint"].any()
    assert len(features) == 1
    polygons = gpd.GeoSeries([shape(f["geometry"]) for f in features], crs=4326).to_crs(3857)
    assert all(g.difference(supplied.geometry.union_all().buffer(1e-8)).is_empty for g in polygons)
    assert polygons.area.sum() == pytest.approx(100)
    assert all(f["properties"]["class"] == 3 for f in features)
    inline = supplied.to_crs(4326).to_json()
    assert len(predict(FakeSession(), chips, {"footprints_geojson_uri": inline})["features"]) == 1
    supplied.geometry = [box(100, 100, 110, 110)]
    supplied.to_file(path)
    assert predict(FakeSession(), chips, {"footprints_geojson_uri": path.read_text()})["features"] == []


@pytest.mark.parametrize(
    "params",
    [{}, {"footprints_geojson_uri": ""}, {"footprints_geojson_uri": " \t\n"}, {"footprints_geojson_uri": None}],
)
def test_predict_without_footprints_uses_openstreetmap(generate_toy_dataset, monkeypatch, params) -> None:
    import importlib

    module = importlib.import_module("models.roof_material_segmentation.predict")
    queries, found = [], Path(generate_toy_dataset["footprints"]).read_text()

    def fake_fetch(engine, tags, geometry_type, area, target, **kwargs):
        queries.append((engine, tags, geometry_type, area["type"]))
        target.write_text(found)
        return target

    monkeypatch.setattr(module, "fetch_osm", fake_fetch)
    chips = {"image": generate_toy_dataset["chips"]}
    supplied = module.predict(
        FakeSession(), chips, {"footprints_geojson_uri": Path(generate_toy_dataset["footprints"]).read_text()}
    )
    assert not queries
    assert module.predict(FakeSession(), chips, params) == supplied
    assert len(queries) == 1
    assert queries[0][:3] == ("raw-data", {"building": ["*"]}, "polygon")
    found = '{"type":"FeatureCollection","features":[]}'
    assert module.predict(FakeSession(), chips, params)["features"] == []


def test_predict_rejects_empty_footprints(generate_toy_dataset) -> None:
    from models.roof_material_segmentation.pipeline import predict

    empty = '{"type":"FeatureCollection","features":[]}'
    with pytest.raises(ValueError, match="contain at least one polygon"):
        predict(FakeSession(), {"image": generate_toy_dataset["chips"]}, {"footprints_geojson_uri": empty})


def test_predict_bad_footprints_and_metadata(generate_toy_dataset, monkeypatch) -> None:
    import importlib
    from types import SimpleNamespace

    module = importlib.import_module("models.roof_material_segmentation.predict")

    chips = {"image": generate_toy_dataset["chips"]}
    monkeypatch.setattr(module, "parse_footprints", lambda text: footprints(box(0, 0, 1, 1), crs=None))
    with pytest.raises(ValueError, match="CRS"):
        module.predict(FakeSession(), chips, {"footprints_geojson_uri": "{}"})
    session = FakeSession()
    monkeypatch.setattr(session, "get_modelmeta", lambda: SimpleNamespace(custom_metadata_map={}))
    with pytest.raises(ValueError, match="metadata missing"):
        module.predict(session, chips, {})


def test_apply_footprint_clip() -> None:
    import torch

    from models.roof_material_segmentation.network import apply_footprint_clip

    logits = torch.randn(2, 6, 4, 4)
    footprint = torch.zeros(2, 1, 4, 4)
    footprint[:, :, :2] = 1
    result = apply_footprint_clip(logits, footprint, torch.tensor([1.0, 0.0]))
    assert torch.equal(result[1], logits[1])
    assert torch.equal(result[0, :, :2], logits[0, :, :2])
    assert (result[0].argmax(0)[2:] == 0).all()
    assert (result[0, 0, 2:] == 30).all()
    assert (result[0, 1:, 2:] == -30).all()


def test_explicit_missing_crs() -> None:
    from models.roof_material_segmentation.data import parse_footprints

    with pytest.raises(ValueError, match="CRS"):
        parse_footprints(json.dumps({"type": "FeatureCollection", "features": [], "crs": None}))


def test_predict_url_prepares_once(generate_toy_dataset, monkeypatch) -> None:
    import importlib
    from io import BytesIO

    module = importlib.import_module("models.roof_material_segmentation.predict")

    text = Path(generate_toy_dataset["footprints"]).read_bytes()
    calls = []
    prepare = module.prepare_footprints

    def fake_urlopen(url: str, timeout: int) -> BytesIO:
        assert url == "https://example.test/footprints" and timeout == 30
        return BytesIO(text)

    def prepare_once(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        calls.append(gdf)
        return prepare(gdf)

    monkeypatch.setattr(module, "urlopen", fake_urlopen)
    monkeypatch.setattr(module, "prepare_footprints", prepare_once)
    result = module.predict(
        FakeSession(),
        {"image": generate_toy_dataset["chips"]},
        {"footprints_geojson_uri": "https://example.test/footprints"},
    )
    assert len(calls) == 1
    assert len(result["features"]) == 3


@pytest.mark.parametrize("source", ["/etc/passwd", "file:///etc/passwd", "http://169.254.169.254/latest"])
def test_footprints_refuse_local_and_plain_http_sources(source, generate_toy_dataset, monkeypatch) -> None:
    from models.roof_material_segmentation import predict as module

    monkeypatch.setattr(module, "check_model_metadata", lambda session: None)
    with pytest.raises(ValueError, match="https:// URL or GeoJSON text"):
        module.predict(None, {"image": generate_toy_dataset["chips"]}, {"footprints_geojson_uri": source})


def test_predict_downloads_remote_chip_folders(generate_toy_dataset, monkeypatch) -> None:
    from models.roof_material_segmentation import predict as module

    asked = []

    def download(source, pattern):
        asked.append(source)
        return Path(generate_toy_dataset["chips"])

    monkeypatch.setattr(module, "check_model_metadata", lambda session: None)
    monkeypatch.setattr(module, "resolve_directory", download)
    footprints = Path(generate_toy_dataset["footprints"]).read_text()
    result = module.predict(FakeSession(), {"image": "s3://bucket/chips"}, {"footprints_geojson_uri": footprints})
    assert asked == ["s3://bucket/chips"] and result["features"]


def test_osm_lookup_skips_chip_sidecars(generate_toy_dataset, tmp_path, monkeypatch) -> None:
    from models.roof_material_segmentation import predict as module

    chips = tmp_path / "chips"
    shutil.copytree(generate_toy_dataset["chips"], chips)
    (chips / "OAM-0-0-20.tif.aux.xml").write_text("<PAMDataset />")
    queried = []

    def fake_fetch(source, tags, geometry, area, target, timeout_s):
        queried.append(area)
        Path(target).write_text(json.dumps({"type": "FeatureCollection", "features": []}))

    monkeypatch.setattr(module, "check_model_metadata", lambda session: None)
    monkeypatch.setattr(module, "fetch_osm", fake_fetch)
    assert module.predict(FakeSession(), {"image": str(chips)}, {})["features"] == []
    assert len(queried) == 1
