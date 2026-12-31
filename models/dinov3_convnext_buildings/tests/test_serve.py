"""Serve tests: the real mosaic, sliding windows and post-processing, with a stub ONNX session that draws the
maps a good model would: the bright pixels are building, and their vectors point at the centre of their bright patch."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest
import rasterio
import shapely
from rasterio.warp import transform_bounds

from models.dinov3_convnext_buildings import data
from models.dinov3_convnext_buildings.predict import postprocess, predict, preprocess


def stub_maps(window: np.ndarray) -> np.ndarray:
    """One normalised window (3, 256, 256) -> maps (4, 512, 512) in [0, 1]: interior, no perimeter, vectors."""
    rgb = window.transpose(1, 2, 0) * np.asarray(data.STD) + np.asarray(data.MEAN)
    bright = cv2.resize((rgb.mean(-1) > 0.6).astype(np.uint8), (512, 512), interpolation=cv2.INTER_NEAREST)
    count, ids, _, centres = cv2.connectedComponentsWithStats(bright)
    rows, cols = np.mgrid[:512, :512].astype(np.float32)
    maps = np.zeros((4, 512, 512), np.float32)
    maps[2:] = 0.5
    for i in range(1, count):
        inside = ids == i
        dx, dy = centres[i][0] - cols[inside], centres[i][1] - rows[inside]
        norm = np.maximum(np.hypot(dx, dy), 1e-6)
        maps[0][inside] = 1
        maps[2][inside] = (dx / norm + 1) / 2
        maps[3][inside] = (dy / norm + 1) / 2
    return maps


class StubSession:
    def get_inputs(self) -> list[Any]:
        return [SimpleNamespace(name="image", shape=["batch", 3, 256, 256])]

    def run(self, _outputs: list[str] | None, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        return [np.stack([stub_maps(w) for w in feeds["image"]])]


def test_predict_returns_feature_collection(toy_chips: Path) -> None:
    result = predict(StubSession(), {"image": str(toy_chips)}, {})

    assert result["type"] == "FeatureCollection"
    assert len(result["features"]) == 72  # 3 buildings in each of the 24 chips
    with rasterio.open(sorted(toy_chips.iterdir())[0]) as src:
        first_chip = shapely.box(*transform_bounds(src.crs, "EPSG:4326", *src.bounds))
    in_first = 0
    for feature in result["features"]:
        assert feature["properties"]["class"] == 1
        assert 0.0 <= feature["properties"]["confidence"] <= 1.0
        geometry = shapely.geometry.shape(feature["geometry"])
        assert geometry.geom_type == "Polygon" and geometry.is_valid
        in_first += first_chip.contains(geometry)
    assert in_first == 3


def test_predict_threshold_and_empty(toy_chips: Path, tmp_path: Path) -> None:
    assert predict(StubSession(), {"image": str(toy_chips)}, {"confidence_threshold": 1.01})["features"] == []
    assert predict(StubSession(), {"image": str(tmp_path)}, {}) == {"type": "FeatureCollection", "features": []}


def test_postprocess(toy_chips: Path) -> None:
    x = preprocess(sorted(toy_chips.iterdir())[0])
    assert x.dtype == np.float32 and x.shape == (1, 3, 256, 256)
    maps = stub_maps(x[0])
    found = postprocess(maps)
    assert len(found) == 3
    for polygon, score in found:
        assert polygon.area > 1000  # px of the 512 px maps; each building is about 140 x 120
        assert score == pytest.approx(1.0, abs=0.01)


def small_building_maps() -> np.ndarray:
    """uint8 maps (4, 64, 64) with one 15 x 15 px building, its vectors pointing at its centre."""
    maps = np.zeros((4, 64, 64), np.float32)
    maps[2:] = 0.5
    rows, cols = np.mgrid[:64, :64].astype(np.float32)
    inside = (rows >= 20) & (rows < 35) & (cols >= 20) & (cols < 35)
    dx, dy = 27 - cols[inside], 27 - rows[inside]
    norm = np.maximum(np.hypot(dx, dy), 1e-6)
    maps[0][inside] = 0.95
    maps[2][inside] = (dx / norm + 1) / 2
    maps[3][inside] = (dy / norm + 1) / 2
    return np.rint(maps * 255).astype(np.uint8)


def test_keep_rule_decides_small_buildings() -> None:
    """A building under keep_max_area_px is kept only if the keep rule says so; keep_max_area_px 0 turns it off."""
    from models.dinov3_convnext_buildings import outlines, post

    maps = small_building_maps()
    assert outlines.instance_map(maps, **post.Settings().flow()).max() == 1  # a clear building passes the fitted rule
    reject = post.Settings.from_params({"keep_bias": -100})
    assert outlines.instance_map(maps, **reject.flow()).max() == 0
    off = post.Settings.from_params({"keep_bias": -100, "keep_max_area_px": 0})
    assert outlines.instance_map(maps, **off.flow()).max() == 1


def test_perimeter_joins_the_building_only_next_to_its_interior() -> None:
    """A perimeter pixel above border_threshold is building within 2 px of the interior, and not farther away."""
    from models.dinov3_convnext_buildings import outlines, post

    maps = small_building_maps()
    settings = post.Settings.from_params({"keep_max_area_px": 0})
    alone = int((outlines.instance_map(maps, **settings.flow()) > 0).sum())
    maps[1, 19, 20:35] = 255  # a perimeter row touching the building's top edge
    maps[1, 5, 20:35] = 255  # and one far from it
    found = outlines.instance_map(maps, **settings.flow())
    assert found[19, 20:35].all() and not found[5].any()
    assert int((found > 0).sum()) == alone + 15


@pytest.mark.parametrize("shift", [(0, 6), (6, 0)])  # its middle in both blocks, and in neither
def test_a_building_on_a_seam_comes_out_once(shift: tuple[int, int], monkeypatch: pytest.MonkeyPatch) -> None:
    """The blocks on both sides of a seam outline the building a few px apart; it comes out once."""
    from affine import Affine

    from models.dinov3_convnext_buildings import post

    def vectorise(_maps: np.ndarray, transform: Affine, _settings: post.Settings) -> list[tuple[Any, float]]:
        x = post.BLOCK - 23 + shift[transform.c > 0]
        return [(shapely.box(x, 10, x + 40, 50), 0.9), (shapely.box(x + 40, 10, x + 80, 40), 0.8)]

    monkeypatch.setattr(post, "predict_maps", lambda *_: np.zeros((4, 1, 1), np.uint8))
    monkeypatch.setattr(post, "vectorise", vectorise)
    image = data.Image(np.zeros((64, post.BLOCK + 256, 3), np.uint8), Affine.identity(), data.WGS84)
    monkeypatch.setattr(post, "transform_geom", lambda _src, _dst, geometry: geometry)

    found = [shapely.geometry.shape(f["geometry"]) for f in post.predict_image(lambda x: x, image, post.Settings())]

    assert len(found) == 2 and found[0].intersection(found[1]).area == 0
    assert all(p.area > 1000 for p in found)
