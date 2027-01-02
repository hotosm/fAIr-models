"""Serve-path tests: label burning, mask post-processing and end-to-end polygon predictions."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import rasterio

from .conftest import CHIP_PIXELS, ROAD_HALF_WIDTH_PX
from .test_steps import _split, _train


def _session(dataset: dict[str, Any]) -> Any:
    from onnxruntime import InferenceSession

    from models.unet_roads.pipeline import export_onnx

    onnx_bytes = export_onnx.entrypoint(_train(dataset, _split(dataset)))
    return InferenceSession(onnx_bytes, providers=["CPUExecutionProvider"])


def test_postprocess_returns_binary_mask() -> None:
    from models.unet_roads.predict import postprocess

    logits = np.array([[[-4.0, 4.0], [0.5, -0.5]]])
    assert postprocess(logits).tolist() == [[0, 1], [1, 0]]
    # sigmoid(4) is 0.98 and sigmoid(0.5) is 0.62, so a 0.9 threshold keeps only the first.
    assert postprocess(logits, {"confidence_threshold": 0.9}).tolist() == [[0, 1], [0, 0]]


def test_preprocess_scales_the_chip(generate_toy_dataset: dict[str, Any]) -> None:
    from models.unet_roads.predict import MODEL_INPUT_SIZE, preprocess

    chip = sorted(Path(generate_toy_dataset["chips"]).glob("*.tif"))[0]
    batch = preprocess(chip)
    assert batch.shape == (1, 3, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE)
    assert batch.dtype == np.float32
    assert batch.min() >= 0.0 and batch.max() <= 1.0


def test_pipeline_reexports_the_serving_functions() -> None:
    from models.unet_roads import pipeline, predict

    assert pipeline.predict is predict.predict
    assert pipeline.preprocess is predict.preprocess
    assert pipeline.postprocess is predict.postprocess


def test_road_mask_burns_polygons_as_drawn(generate_toy_dataset: dict[str, Any]) -> None:
    from models.unet_roads.pipeline import _label_geometries, _road_mask
    from models.unet_roads.predict import MODEL_INPUT_SIZE

    roads = _label_geometries(str(generate_toy_dataset["labels"]))
    chip = sorted(Path(generate_toy_dataset["chips"]).glob("*.tif"))[0]
    with rasterio.open(chip) as src:
        # A large road width must not widen polygon labels.
        mask = _road_mask(src, roads, road_width_m=30.0)

    road_rows = np.flatnonzero(mask.any(axis=1))
    expected_rows = 2 * ROAD_HALF_WIDTH_PX * MODEL_INPUT_SIZE // CHIP_PIXELS
    assert abs(len(road_rows) - expected_rows) <= 2
    assert mask[road_rows].all()


def test_road_mask_buffers_line_labels(generate_toy_dataset: dict[str, Any], tmp_path: Path) -> None:
    from models.unet_roads.pipeline import _label_geometries, _road_mask

    chip = sorted(Path(generate_toy_dataset["chips"]).glob("*.tif"))[0]
    with rasterio.open(chip) as src:
        west, south, east, north = src.bounds
        centre = (south + north) / 2
        line = {
            "type": "Feature",
            "properties": {},
            "geometry": {"type": "LineString", "coordinates": [[west, centre], [east, centre]]},
        }
        (tmp_path / "labels.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [line]}))
        roads = _label_geometries(str(tmp_path))
        narrow = _road_mask(src, roads, road_width_m=2.0)
        wide = _road_mask(src, roads, road_width_m=8.0)

    assert 0 < narrow.sum() < wide.sum()


def test_predict_returns_road_polygons(generate_toy_dataset: dict[str, Any]) -> None:
    from models.unet_roads.predict import predict

    params = {"confidence_threshold": 0.0, "min_area_m2": 0.0}
    result = predict(_session(generate_toy_dataset), {"image": str(generate_toy_dataset["chips"])}, params)

    assert result["type"] == "FeatureCollection"
    assert result["features"]
    assert {f["geometry"]["type"] for f in result["features"]} <= {"Polygon", "MultiPolygon"}
    for f in result["features"]:
        assert f["properties"]["class"] == 1
        assert 0.0 <= f["properties"]["confidence"] <= 1.0
        assert set(f["properties"]) == {"class", "confidence"}


def test_predict_merges_chips_into_one_polygon(generate_toy_dataset: dict[str, Any]) -> None:
    from models.unet_roads.predict import predict

    # At threshold zero every pixel is road: the four adjacent chips must come out as a single polygon.
    params = {"confidence_threshold": 0.0, "min_area_m2": 0.0}
    result = predict(_session(generate_toy_dataset), {"image": str(generate_toy_dataset["chips"])}, params)

    assert len(result["features"]) == 1


def test_predict_drops_polygons_below_min_area(generate_toy_dataset: dict[str, Any]) -> None:
    from models.unet_roads.predict import predict

    params = {"confidence_threshold": 0.0, "min_area_m2": 1e9}
    result = predict(_session(generate_toy_dataset), {"image": str(generate_toy_dataset["chips"])}, params)

    assert result["features"] == []


def _write_tile(path: Path, x: int, y: int, zoom: int, value: int) -> None:
    """A uniform RGB chip georeferenced in EPSG:4326 like the tiles fAIr downloads (one bounds per tile)."""
    import mercantile
    from rasterio.crs import CRS
    from rasterio.transform import from_bounds

    b = mercantile.bounds(x, y, zoom)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=CHIP_PIXELS,
        height=CHIP_PIXELS,
        count=3,
        dtype="uint8",
        crs=CRS.from_epsg(4326),
        transform=from_bounds(b.west, b.south, b.east, b.north, CHIP_PIXELS, CHIP_PIXELS),
    ) as dst:
        dst.write(np.full((3, CHIP_PIXELS, CHIP_PIXELS), value, dtype=np.uint8))


def test_chip_grids_put_tile_rows_of_different_pixel_height_on_one_grid(tmp_path: Path) -> None:
    from models.unet_roads.predict import MODEL_INPUT_SIZE, _chip_grids

    # In EPSG:4326 the pixel height of a Web Mercator tile changes with its row; the grid must not split on it.
    paths = []
    for x, y in ((386683, 220231), (386684, 220231), (386683, 220232), (386684, 220232)):
        paths.append(tmp_path / f"OAM-{x}-{y}-19.tif")
        _write_tile(paths[-1], x, y, 19, 40)
    with rasterio.open(paths[0]) as first, rasterio.open(paths[2]) as below:
        assert first.transform.e != below.transform.e

    grids = _chip_grids(paths)

    assert len(grids) == 1
    placed = {(c["row"], c["col"]) for c in grids[0]["chips"]}
    assert placed == {(0, 0), (0, MODEL_INPUT_SIZE), (MODEL_INPUT_SIZE, 0), (MODEL_INPUT_SIZE, MODEL_INPUT_SIZE)}
    assert (grids[0]["height"], grids[0]["width"]) == (2 * MODEL_INPUT_SIZE, 2 * MODEL_INPUT_SIZE)


def test_predict_merges_tile_rows_into_one_polygon(generate_toy_dataset: dict[str, Any], tmp_path: Path) -> None:
    from models.unet_roads.predict import predict

    for x, y in ((386683, 220231), (386684, 220231), (386683, 220232), (386684, 220232)):
        _write_tile(tmp_path / f"OAM-{x}-{y}-19.tif", x, y, 19, 200)
    # At threshold zero every covered pixel is road: four real tiles in two rows must give one polygon.
    result = predict(
        _session(generate_toy_dataset), {"image": str(tmp_path)}, {"confidence_threshold": 0.0, "min_area_m2": 0.0}
    )

    assert len(result["features"]) == 1


def test_window_weights_sum_to_one_at_the_stride() -> None:
    from models.unet_roads.predict import MODEL_INPUT_SIZE, WINDOW_STRIDE, _window_starts, _window_weights

    size, stride = MODEL_INPUT_SIZE, WINDOW_STRIDE
    total = np.zeros((size + 2 * stride, size + 2 * stride), dtype=np.float32)
    weights = _window_weights(size)
    for wy in range(0, 2 * stride + 1, stride):
        for wx in range(0, 2 * stride + 1, stride):
            total[wy : wy + size, wx : wx + size] += weights
    # Away from the mosaic edge, the overlapping windows blend to a flat weight.
    assert np.allclose(total[stride : stride + size, stride : stride + size], 1.0, atol=1e-5)
    assert _window_starts(size) == [0]
    assert _window_starts(size + 10) == [0, 10]
    assert _window_starts(3 * size)[-1] == 2 * size


def test_clean_mask_bridges_gaps_fills_holes_and_drops_specks() -> None:
    from models.unet_roads.predict import _clean_mask

    pixel_m = 0.3
    mask = np.zeros((100, 200), dtype=bool)
    mask[40:60, :] = True  # a 6 m wide road
    mask[40:60, 100:103] = False  # a 0.9 m gap across it
    mask[48:52, 20:24] = False  # a 1.4 m2 hole in it
    mask[5:8, 5:8] = True  # a 0.8 m2 speck

    cleaned = _clean_mask(mask, pixel_m, min_area_m2=150.0)

    # The gap is bridged (the closing may leave a notch at the two road edges), the hole is filled, the speck is
    # gone and the road keeps its width elsewhere.
    assert cleaned[42:58, 100:103].all()
    assert cleaned[48:52, 20:24].all()
    assert not cleaned[5:8, 5:8].any()
    assert cleaned[40:60, :95].all() and cleaned[40:60, 108:].all()
    assert not cleaned[:38].any() and not cleaned[62:].any()
