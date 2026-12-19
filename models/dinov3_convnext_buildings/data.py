"""Chips and labels: georeferenced RGB images resampled to the ground resolution of the z19 tiles the model was
trained on, and the labels in their pixels."""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import rasterio
import shapely
from affine import Affine
from rasterio.crs import CRS
from rasterio.warp import transform as warp_points
from rasterio.warp import transform_bounds

Z19_M = 2 * math.pi * 6378137 / (256 * 2**19)  # m per px of a z19 tile at the equator; times cos(latitude) elsewhere
SAME_GSD = 0.02  # an image within 2% of the model's resolution is used as it is
WGS84 = CRS.from_epsg(4326)
CHIP = 256  # px of the model's input
MEAN = (0.485, 0.456, 0.406)  # ImageNet statistics, as the DINOv3 encoder expects
STD = (0.229, 0.224, 0.225)


@dataclass
class Image:
    rgb: np.ndarray  # (H, W, 3) uint8
    transform: Affine  # pixel (col, row) -> the CRS
    crs: CRS


def chip_paths(directory: Path) -> list[Path]:
    return sorted(p for p in Path(directory).iterdir() if p.suffix.lower() in (".tif", ".tiff"))


def read(path: Path) -> Image:
    with rasterio.open(path) as src:
        if src.crs is None:
            raise ValueError(f"{path.name}: not georeferenced")
        return Image(np.moveaxis(src.read([1, 2, 3]), 0, -1), src.transform, src.crs)


def mosaic(paths: list[Path]) -> Image:
    """The chips as one image (rasterio.merge); they must share a CRS, as the chips of one tile source do."""
    from rasterio.merge import merge

    if len(paths) == 1:
        return read(paths[0])
    sources = [rasterio.open(p) for p in paths]
    try:
        if len({s.crs for s in sources}) > 1:
            raise ValueError("the chips are in different CRSs")
        array, transform = merge(sources, indexes=[1, 2, 3], nodata=0)
        return Image(np.ascontiguousarray(np.moveaxis(array, 0, -1)), transform, sources[0].crs)
    finally:
        for s in sources:
            s.close()


def ground_gsd(image: Image) -> tuple[float, float]:
    """Metres per pixel on the ground at the image's centre, and its latitude."""
    h, w, _ = image.rgb.shape
    t = image.transform
    (lon0, lon1), (lat0, lat1) = warp_points(
        image.crs, WGS84, *zip(t * (w / 2, h / 2), t * (w / 2 + 1, h / 2), strict=True)
    )
    return 6378137 * math.hypot(
        math.radians(lon1 - lon0) * math.cos(math.radians(lat0)), math.radians(lat1 - lat0)
    ), lat0


def at_model_gsd(image: Image) -> Image:
    """The image resampled to the ground resolution of a z19 tile at its latitude."""
    gsd, lat = ground_gsd(image)
    scale = gsd / (Z19_M * math.cos(math.radians(lat)))
    if abs(scale - 1) < SAME_GSD:
        return image
    h, w, _ = image.rgb.shape
    size = (max(round(w * scale), 1), max(round(h * scale), 1))
    rgb = cv2.resize(image.rgb, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LANCZOS4)
    return Image(rgb, image.transform * Affine.scale(w / size[0], h / size[1]), image.crs)


def starts(n: int, stride: int) -> list[int]:
    """Window starts along a side of n >= CHIP px: every `stride`, and the last one flush with the end."""
    s = list(range(0, n - CHIP + 1, stride))
    return s if s[-1] + CHIP == n else [*s, n - CHIP]


def padded(rgb: np.ndarray) -> np.ndarray:
    """The image padded with black to at least CHIP x CHIP."""
    h, w, _ = rgb.shape
    if h >= CHIP and w >= CHIP:
        return rgb
    out = np.zeros((max(h, CHIP), max(w, CHIP), 3), np.uint8)
    out[:h, :w] = rgb
    return out


def normalise(rgb: np.ndarray) -> np.ndarray:
    """uint8 (B, H, W, 3) -> ImageNet-normalised float32 (B, 3, H, W), the model's input."""
    x = rgb.astype(np.float32) / 255
    x = (x - np.asarray(MEAN, np.float32)) / np.asarray(STD, np.float32)
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2))


def labels_file(directory: Path) -> Path:
    files = sorted(Path(directory).glob("*.geojson"))
    if not files:
        raise FileNotFoundError(f"no .geojson in {directory}")
    return files[0]


def read_labels(path: Path) -> np.ndarray:
    """The building polygons of a GeoJSON in lon/lat (fAIr's labels are EPSG:4326)."""
    features = json.loads(Path(path).read_text()).get("features", [])
    geometries = shapely.from_geojson([json.dumps(f["geometry"]) for f in features if f.get("geometry")])
    return np.asarray([g for g in np.atleast_1d(geometries) if g is not None and not g.is_empty], dtype=object)


class Labels:
    def __init__(self, polygons: np.ndarray) -> None:
        self.polygons = polygons
        self.tree = shapely.STRtree(polygons)

    def in_pixels(self, image: Image, scale: float) -> np.ndarray:
        """The labels that touch `image`, in its pixels times `scale` (x right, y down)."""
        h, w, _ = image.rgb.shape
        t = image.transform
        x0, y0 = t * (0, 0)
        x1, y1 = t * (w, h)
        box = shapely.box(*transform_bounds(image.crs, WGS84, min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)))
        near = self.polygons[self.tree.query(box)]
        if not len(near):
            return near
        inverse = ~t

        def to_pixels(coords: np.ndarray) -> np.ndarray:
            xs, ys = warp_points(WGS84, image.crs, coords[:, 0], coords[:, 1])
            col, row = inverse * (np.asarray(xs), np.asarray(ys))
            return np.column_stack([col, row]) * scale

        return shapely.transform(near, to_pixels)
