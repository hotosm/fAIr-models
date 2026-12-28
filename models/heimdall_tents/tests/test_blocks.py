"""Offline polygon ownership on a synthetic OAM grid."""

from pathlib import Path

import mercantile
from shapely.geometry import box, mapping, shape

from models.heimdall_tents import pipeline


def test_run_inference_predicts_a_large_area_block_by_block(block_tile_counts):
    assert block_tile_counts(pipeline, "image") == [256, 96, 96, 36]


def test_polygon_crossing_four_blocks_is_kept_once(tmp_path, monkeypatch):
    for x in range(20):
        for y in range(20):
            (tmp_path / f"OAM-{x}-{y}-19.tif").touch()
    west, south, east, north = mercantile.bounds(15, 15, 19)
    dx, dy = (east - west) / 4, (north - south) / 4
    polygon = box(west - dx, north - dy, west + dx, north + dy)
    sizes = []

    def record(_session, images, _params):
        paths = list(Path(images["image"]).iterdir())
        sizes.append(len(paths))
        assert all((Path(images["image"]) / f"OAM-{x}-{y}-19.tif").exists() for x in [14, 15] for y in [14, 15])
        feature = {"type": "Feature", "geometry": mapping(polygon), "properties": {"class": 1}}
        return {"type": "FeatureCollection", "features": [feature]}

    monkeypatch.setattr("fair.serve.base.load_session", lambda _uri: None)
    monkeypatch.setattr(pipeline, "predict", record)
    result = pipeline.run_inference.entrypoint("model.onnx", {"image": str(tmp_path)}, {})
    assert sizes == [256, 96, 96, 36]
    assert len(result["features"]) == 1
    assert shape(result["features"][0]["geometry"]).equals(polygon)
