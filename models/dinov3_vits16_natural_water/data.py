"""Chips and labels. Serving imports this module (through predict.py), so it needs no torch and nothing from ZenML."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from affine import Affine
from rasterio.crs import CRS
from scipy import ndimage

CHIP = 256  # px of the model's input
MEAN = (0.485, 0.456, 0.406)  # ImageNet statistics, as the DINOv3 encoder expects
STD = (0.229, 0.224, 0.225)
NODATA_SUM = 3  # a pixel whose R + G + B is at most this is nodata (black fill outside the imagery)
WGS84 = CRS.from_epsg(4326)


@dataclass
class Chip:
    rgb: np.ndarray  # (H, W, 3) uint8
    transform: Affine  # pixel (col, row) -> the CRS
    crs: CRS


def chip_paths(directory: Path) -> list[Path]:
    return sorted(p for p in Path(directory).iterdir() if p.suffix.lower() in (".tif", ".tiff"))


def read(path: Path) -> Chip:
    with rasterio.open(path) as src:
        if src.crs is None:
            raise ValueError(f"{Path(path).name}: not georeferenced")
        return Chip(np.ascontiguousarray(np.moveaxis(src.read([1, 2, 3]), 0, -1)), src.transform, src.crs)


def valid_mask(rgb: np.ndarray) -> np.ndarray:
    """True where the chip has imagery (not black nodata fill)."""
    return rgb.astype(np.int32).sum(axis=-1) > NODATA_SUM


def regions(mask: np.ndarray, min_area_px: int) -> np.ndarray:
    """Connected water regions of one chip as integer ids; 0 is background and regions under `min_area_px`."""
    ids, n = ndimage.label(mask)
    small = np.bincount(ids.ravel(), minlength=n + 1) < min_area_px
    ids[small[ids]] = 0
    return ids


def normalise(rgb: np.ndarray) -> np.ndarray:
    """uint8 (H, W, 3) or float (H, W, 3) in [0, 1] -> ImageNet-normalised float32 (3, H, W)."""
    x = rgb.astype(np.float32)
    if rgb.dtype == np.uint8:
        x = x / 255.0
    x = (x - np.asarray(MEAN, np.float32)) / np.asarray(STD, np.float32)
    return np.ascontiguousarray(x.transpose(2, 0, 1))


def labels_file(directory: Path) -> Path:
    files = sorted(Path(directory).glob("*.geojson"))
    if not files:
        raise FileNotFoundError(f"no .geojson in {directory}")
    return files[0]


def read_labels(path: Path) -> list[dict[str, Any]]:
    """The water polygons of a GeoJSON in lon/lat (fAIr's labels are EPSG:4326), as GeoJSON geometries."""
    features = json.loads(Path(path).read_text()).get("features", [])
    return [
        f["geometry"] for f in features if f.get("geometry") and f["geometry"]["type"] in ("Polygon", "MultiPolygon")
    ]


class Labels:
    """The label polygons with a spatial index, rasterised per chip."""

    def __init__(self, geometries: list[dict[str, Any]]) -> None:
        import shapely

        self.geometries = geometries
        self.shapes = [shapely.geometry.shape(g) for g in geometries]
        self.tree = shapely.STRtree(self.shapes)

    def mask(self, chip: Chip) -> np.ndarray:
        """Boolean water mask in the chip's pixels: the labels that touch it, burnt in its CRS."""
        import shapely
        from rasterio.features import rasterize
        from rasterio.transform import array_bounds
        from rasterio.warp import transform_bounds, transform_geom

        h, w, _ = chip.rgb.shape
        west, south, east, north = array_bounds(h, w, chip.transform)
        box = shapely.box(*transform_bounds(chip.crs, WGS84, west, south, east, north))
        near = [self.geometries[i] for i in self.tree.query(box)]
        if not near:
            return np.zeros((h, w), bool)
        shapes = [(transform_geom(WGS84, chip.crs, g), 1) for g in near]
        return rasterize(shapes, out_shape=(h, w), transform=chip.transform, fill=0, dtype="uint8").astype(bool)
