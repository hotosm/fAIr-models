"""Local check of the platform serving app with a real random-init ONNX (no Docker, no network)."""

import asyncio
from pathlib import Path
from typing import Any

import geopandas as gpd
import pytest
import torch
from shapely.geometry import shape

from models.roof_material_segmentation.network import RoofNet
from models.roof_material_segmentation.pipeline import CLASS_VALUES, MODEL_NAME, export_onnx_bytes

pytest.importorskip("starlette")
pytest.importorskip("httpx")


@pytest.fixture(scope="module")
def onnx_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    torch.manual_seed(3)
    metadata = {
        "model_id": MODEL_NAME,
        "class_set": list(CLASS_VALUES),
        "weight_provenance": {"source_url": "random-init", "licence": "test", "sha256": None},
    }
    path = tmp_path_factory.mktemp("onnx") / "model.onnx"
    path.write_bytes(export_onnx_bytes(RoofNet(ckpt_path=None), metadata))
    return path


def _client(monkeypatch: pytest.MonkeyPatch, chips: str):
    from httpx import ASGITransport, AsyncClient

    import fair.serve.base as base

    async def fake_fetch(imagery: dict[str, str], bbox: list[float], zoom: int, out_dir: str) -> dict[str, str]:
        return {name: chips for name in imagery}

    monkeypatch.setattr(base, "_fetch_chips", fake_fetch)
    monkeypatch.setenv(base.MODEL_MODULE_ENV, "models.roof_material_segmentation.pipeline")
    return AsyncClient(transport=ASGITransport(app=base.create_app()), base_url="http://testserver")


def _request(onnx_file: Path, params: dict[str, Any]) -> dict[str, Any]:
    return {
        "model_uri": str(onnx_file),
        "image_uri": "http://example.invalid/{z}/{x}/{y}",
        "bbox": [0.0, 0.0, 0.001, 0.001],
        "zoom": 20,
        "params": params,
    }


def test_live_predict_footprints(
    generate_toy_dataset: dict[str, Any], onnx_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib

    def no_buildings(engine, tags, geometry_type, area, target, **kwargs):
        target.write_text('{"type":"FeatureCollection","features":[]}')
        return target

    monkeypatch.setattr(importlib.import_module("models.roof_material_segmentation.predict"), "fetch_osm", no_buildings)

    async def check_http() -> None:
        async with _client(monkeypatch, generate_toy_dataset["chips"]) as client:
            unmapped = await client.post("/predict", json=_request(onnx_file, {"confidence_threshold": 0.0}))
            assert unmapped.status_code == 200, unmapped.text
            assert unmapped.json()["features"] == []

            footprints = gpd.read_file(generate_toy_dataset["footprints"]).to_crs(4326)
            inline = footprints.to_json()
            clipped = await client.post(
                "/predict", json=_request(onnx_file, {"confidence_threshold": 0.0, "footprints_geojson_uri": inline})
            )
            assert clipped.status_code == 200, clipped.text
            union = footprints.geometry.union_all().buffer(1e-9)
            for feature in clipped.json()["features"]:
                assert set(feature["properties"]) == {"class", "confidence"}
                assert 0.0 <= feature["properties"]["confidence"] <= 1.0
                assert union.contains(shape(feature["geometry"]))

    asyncio.run(check_http())
