from __future__ import annotations

import math
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import mercantile
import pytest
from shapely import union_all
from shapely.geometry import LineString, box, mapping, shape

from fair.inference import predict_in_blocks

ZOOM = 20
X0, Y0 = 524000, 507800


def grid(columns: int, rows: int) -> list[tuple[int, int]]:
    return [(x, y) for x in range(X0, X0 + columns) for y in range(Y0, Y0 + rows)]


def write_tiles(directory: Path, tiles: Iterable[tuple[int, int]], zoom: int = ZOOM) -> str:
    directory.mkdir(parents=True, exist_ok=True)
    for x, y in tiles:
        (directory / f"OAM-{x}-{y}-{zoom}.tif").write_bytes(b"")
        (directory / f"OAM-{x}-{y}-{zoom}.tif.aux.xml").write_bytes(b"")
    return str(directory)


def tile_box(x: int, y: int) -> Any:
    b = mercantile.bounds(x, y, ZOOM)
    return box(b.west, b.south, b.east, b.north)


def feature(geometry: Any, properties: dict[str, Any]) -> dict[str, Any]:
    return {"type": "Feature", "geometry": mapping(geometry), "properties": properties}


class FakeModel:
    def __init__(self, road: Any = None) -> None:
        self.calls: list[dict[str, set[tuple[int, int]]]] = []
        self.sidecars: list[bool] = []
        self.road = road

    def __call__(self, session: Any, input_images: dict[str, str], params: dict[str, Any]) -> dict[str, Any]:
        keys = {}
        for name, directory in input_images.items():
            tifs = list(Path(directory).glob("OAM-*.tif"))
            keys[name] = {(int(p.stem.split("-")[1]), int(p.stem.split("-")[2])) for p in tifs}
            self.sidecars.append(all(Path(f"{p}.aux.xml").exists() for p in tifs))
        self.calls.append(keys)
        tiles = next(iter(keys.values()))
        features = []
        for x, y in tiles:
            area = tile_box(x, y)
            features.append(feature(area.centroid, {"tile": [x, y]}))
            (ax, ay), (bx, by) = area.centroid.coords[0], tile_box(x + 1, y + 1).centroid.coords[0]
            features.append(feature(box(ax, by, bx, ay), {"corner": [x, y]}))
        if self.road is not None and tiles:
            piece = self.road.intersection(union_all([tile_box(x, y) for x, y in tiles]))
            if not piece.is_empty:
                features.append(feature(piece, {"road": 1}))
        return {"type": "FeatureCollection", "features": features}


def returned(result: dict[str, Any], key: str) -> list[tuple[int, int]]:
    return sorted(tuple(f["properties"][key]) for f in result["features"] if key in f["properties"])


def test_every_object_comes_back_once_across_blocks(tmp_path: Path) -> None:
    model = FakeModel()
    tiles = grid(44, 33)
    result = predict_in_blocks(model, None, {"image": write_tiles(tmp_path / "image", tiles)}, {})

    assert returned(result, "tile") == sorted(tiles)
    assert returned(result, "corner") == sorted(tiles)
    assert len(model.calls) == 3 * 3


def test_a_sparse_area_keeps_every_object_once(tmp_path: Path) -> None:
    tiles = [(x, y) for x, y in grid(40, 40) if not (x >= X0 + 20 and y < Y0 + 20)]
    result = predict_in_blocks(FakeModel(), None, {"image": write_tiles(tmp_path / "image", tiles)}, {})

    assert returned(result, "tile") == sorted(tiles)


def test_no_call_gets_more_than_one_block_and_each_gets_the_sidecars(tmp_path: Path) -> None:
    model = FakeModel()
    predict_in_blocks(model, None, {"image": write_tiles(tmp_path / "image", grid(40, 40))}, {}, 8, 6)

    assert max(len(call["image"]) for call in model.calls) == 8 * 8
    assert all(model.sidecars)


def test_a_line_across_blocks_comes_back_as_lines_end_to_end(tmp_path: Path) -> None:
    corner = mercantile.ul(X0 + 15, Y0 + 15, ZOOM)
    start, end = tile_box(X0 + 2, Y0 + 2).centroid, tile_box(X0 + 37, Y0 + 37).centroid
    road = LineString([start.coords[0], (corner.lng, corner.lat), end.coords[0]])
    result = predict_in_blocks(FakeModel(road), None, {"image": write_tiles(tmp_path / "image", grid(40, 40))}, {})

    pieces = [shape(f["geometry"]) for f in result["features"] if "road" in f["properties"]]
    assert len(pieces) > 1
    assert {piece.geom_type for piece in pieces} <= {"LineString", "MultiLineString"}
    assert math.isclose(sum(piece.length for piece in pieces), road.length, rel_tol=1e-9)
    assert math.isclose(union_all(pieces).length, road.length, rel_tol=1e-9)


def test_an_area_of_one_block_is_one_call_with_the_original_inputs(tmp_path: Path) -> None:
    calls = []

    def predict(session: Any, input_images: dict[str, str], params: dict[str, Any]) -> dict[str, Any]:
        calls.append(input_images)
        return {"type": "FeatureCollection", "features": [], "extra": 1}

    images = {"image": write_tiles(tmp_path / "image", grid(16, 16))}
    assert predict_in_blocks(predict, None, images, {}) == {"type": "FeatureCollection", "features": [], "extra": 1}
    assert calls == [images]


def test_every_input_gets_the_same_tiles(tmp_path: Path) -> None:
    model = FakeModel()
    tiles = grid(30, 30)
    images = {"post": write_tiles(tmp_path / "post", tiles), "pre": write_tiles(tmp_path / "pre", tiles)}
    predict_in_blocks(model, None, images, {})

    assert len(model.calls) == 4
    assert all(call["post"] == call["pre"] for call in model.calls)


def test_inputs_covering_different_tiles_are_rejected(tmp_path: Path) -> None:
    images = {"post": write_tiles(tmp_path / "post", grid(30, 30)), "pre": write_tiles(tmp_path / "pre", grid(20, 30))}
    with pytest.raises(ValueError, match="same tiles"):
        predict_in_blocks(FakeModel(), None, images, {})


def test_inputs_without_tiles_are_one_call_with_the_original_inputs(tmp_path: Path) -> None:
    calls = []

    def predict(session: Any, input_images: dict[str, str], params: dict[str, Any]) -> dict[str, Any]:
        calls.append(input_images)
        return {"type": "FeatureCollection", "features": [], "extra": 1}

    (tmp_path / "image").mkdir()
    (tmp_path / "image" / "image.tif").write_bytes(b"")
    images = {"image": str(tmp_path / "image")}
    assert predict_in_blocks(predict, None, images, {}) == {"type": "FeatureCollection", "features": [], "extra": 1}
    assert calls == [images]


def test_tiled_and_untiled_inputs_together_are_rejected(tmp_path: Path) -> None:
    (tmp_path / "post").mkdir()
    (tmp_path / "post" / "image.tif").write_bytes(b"")
    images = {"post": str(tmp_path / "post"), "pre": write_tiles(tmp_path / "pre", grid(20, 20))}
    with pytest.raises(ValueError, match="same tiles"):
        predict_in_blocks(FakeModel(), None, images, {})


def test_tiles_of_mixed_zooms_are_rejected(tmp_path: Path) -> None:
    directory = write_tiles(tmp_path / "image", grid(20, 20))
    write_tiles(tmp_path / "image", [(5, 5)], zoom=4)
    with pytest.raises(ValueError, match="one zoom"):
        predict_in_blocks(FakeModel(), None, {"image": directory}, {})


@pytest.mark.parametrize("stride", [0, 17])
def test_stride_must_fit_the_block(tmp_path: Path, stride: int) -> None:
    with pytest.raises(ValueError, match="stride"):
        predict_in_blocks(FakeModel(), None, {"image": write_tiles(tmp_path / "image", grid(20, 20))}, {}, 16, stride)
