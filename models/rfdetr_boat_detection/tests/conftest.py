"""Toy OAM tiles and a toy ONNX model with the RF-DETR export's input and output contract."""

from pathlib import Path

import mercantile
import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_bounds

TILE_PIXELS = 256
ZOOM = 20
X0, Y0 = 639748, 539900  # a zoom 20 tile on the coast of Pemba Island, Tanzania
QUERIES = 300
# The toy model's one confident query: a box centred in the window, 0.1 of its width and 0.2 of its height.
BOX_CXCYWH = (0.5, 0.5, 0.1, 0.2)
BOX_LOGIT = 3.0  # sigmoid(3.0) = 0.9526
OTHER_LOGIT = -10.0


def write_tile(path: Path, x: int, y: int, zoom: int = ZOOM) -> None:
    """A grey OAM-x-y-z tile in EPSG:3857, georeferenced to its tile bounds."""
    west, south, east, north = mercantile.xy_bounds(x, y, zoom)
    with rasterio.open(
        path / f"OAM-{x}-{y}-{zoom}.tif",
        "w",
        driver="GTiff",
        width=TILE_PIXELS,
        height=TILE_PIXELS,
        count=3,
        dtype="uint8",
        crs=CRS.from_epsg(3857),
        transform=from_bounds(west, south, east, north, TILE_PIXELS, TILE_PIXELS),
    ) as dst:
        dst.write(np.full((3, TILE_PIXELS, TILE_PIXELS), 128, dtype=np.uint8))


@pytest.fixture
def two_by_two_tiles(tmp_path: Path) -> Path:
    """Four zoom 20 tiles that join into one 512 px model window."""
    chips = tmp_path / "chips"
    chips.mkdir()
    for x in (X0, X0 + 1):
        for y in (Y0, Y0 + 1):
            write_tile(chips, x, y)
    return chips


@pytest.fixture
def toy_model(tmp_path: Path) -> Path:
    """(1, 3, 560, 560) -> `dets` (1, 300, 4) and `labels` (1, 300, 2) that score one box, whatever the input."""
    import onnx
    from onnx import TensorProto, helper

    dets = np.tile(np.asarray(BOX_CXCYWH, dtype=np.float32), (1, QUERIES, 1))
    labels = np.full((1, QUERIES, 2), OTHER_LOGIT, dtype=np.float32)
    labels[0, 0, 1] = BOX_LOGIT
    graph = helper.make_graph(
        [
            # The outputs ignore the pixels but stay connected to the input, as a real graph's do.
            helper.make_node("ReduceMean", ["input"], ["mean"], keepdims=0),
            helper.make_node("Mul", ["mean", "zero"], ["nothing"]),
            helper.make_node("Add", ["dets_value", "nothing"], ["dets"]),
            helper.make_node("Add", ["labels_value", "nothing"], ["labels"]),
        ],
        "toy_rfdetr",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 560, 560])],
        [
            helper.make_tensor_value_info("dets", TensorProto.FLOAT, [1, QUERIES, 4]),
            helper.make_tensor_value_info("labels", TensorProto.FLOAT, [1, QUERIES, 2]),
        ],
        [
            helper.make_tensor("zero", TensorProto.FLOAT, [], [0.0]),
            onnx.numpy_helper.from_array(dets, "dets_value"),
            onnx.numpy_helper.from_array(labels, "labels_value"),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10)
    onnx.checker.check_model(model)
    path = tmp_path / "toy.onnx"
    onnx.save(model, path)
    return path
