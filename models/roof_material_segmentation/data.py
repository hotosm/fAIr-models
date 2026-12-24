"""Roof classes and spatial input preparation."""

from __future__ import annotations

import json
import re
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any

import geopandas as gpd
import numpy as np
import rasterio
import rasterio.enums
import rasterio.windows
import shapely
from affine import Affine
from pyproj import CRS, Geod, Transformer
from rasterio.features import rasterize
from rasterio.io import DatasetReader
from shapely import make_valid
from shapely.geometry import MultiPolygon, box, shape

if TYPE_CHECKING:
    import torch

NON_ROOF, CGI, CONCRETE, TILE, THATCH, OTHER, IGNORE = 0, 1, 2, 3, 4, 5, 255
CLASS_NAMES = {0: "non-roof", 1: "cgi", 2: "concrete", 3: "tile", 4: "thatch", 5: "other", 255: "ignore"}
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


def parse_footprints(text: str) -> gpd.GeoDataFrame:
    """Parse GeoJSON; RFC 7946 GeoJSON defaults to WGS84."""
    try:
        collection = json.loads(text)
    except json.JSONDecodeError:
        text = re.sub(r'"(?:\\.|[^"\\])*"|\bnan\b', lambda m: "null" if m[0] == "nan" else m[0], text)
        collection = json.loads(text)
    crs_info = collection.get("crs", {"properties": {"name": "EPSG:4326"}})
    crs = (crs_info or {}).get("properties", {}).get("name")
    if not crs:
        raise ValueError("Footprints must have a CRS")
    records = []
    for feature in collection["features"]:
        props = feature.get("properties") or {}
        identifier = props.get("build_id")
        if identifier is None:
            identifier = props.get("xid")
        records.append({"id": identifier, "geometry": shape(feature["geometry"]) if feature.get("geometry") else None})
    return gpd.GeoDataFrame(records, columns=["id", "geometry"], geometry="geometry", crs=crs)


def _polygonal(geometry):
    """Repair a geometry and keep only its polygon parts (None if none remain)."""
    if geometry is None or geometry.is_empty:
        return None
    if not geometry.is_valid:
        geometry = make_valid(geometry)
    if geometry.geom_type in ("Polygon", "MultiPolygon"):
        return None if geometry.is_empty else geometry
    parts = [g for g in getattr(geometry, "geoms", []) if g.geom_type in ("Polygon", "MultiPolygon")]
    parts = [p for part in parts for p in (part.geoms if part.geom_type == "MultiPolygon" else [part])]
    parts = [p for p in parts if not p.is_empty]
    return MultiPolygon(parts) if parts else None


def validate_inputs(image: DatasetReader) -> None:
    """Require georeferenced uint8 RGB and warn outside the supported resolution."""
    if image.count != 3 or any(dtype != "uint8" for dtype in image.dtypes):
        raise ValueError("Image must have exactly 3 bands of uint8 RGB data")
    if image.crs is None:
        raise ValueError("Image must have a CRS")
    crs = CRS(image.crs)
    if crs.is_projected:
        resolution = [abs(v) * crs.axis_info[0].unit_conversion_factor for v in image.res]
    else:
        transform = Transformer.from_crs(crs, 4326, always_xy=True)
        x, y = image.width / 2, image.height / 2
        points = [transform.transform(*(image.transform * pixel)) for pixel in [(x, y), (x + 1, y), (x, y + 1)]]
        geod = Geod(ellps="WGS84")
        resolution = [abs(geod.inv(*points[0], *point)[2]) for point in points[1:]]
    if any(v < 0.04 - 1e-9 or v > 0.30 + 1e-9 for v in resolution):
        warnings.warn("Image resolution outside supported 4 to 30 cm range", stacklevel=2)


def prepare_footprints(footprints: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Require a CRS, repair geometries and retain polygon parts."""
    if footprints.crs is None:
        raise ValueError("Footprints must have a CRS")
    footprints = footprints[[k for k in ("id", "geometry") if k in footprints]].copy()
    repaired = []
    for geometry in footprints.geometry:
        fixed = _polygonal(geometry)
        if fixed is None:
            warnings.warn("Dropping footprint with no polygon geometry", stacklevel=2)
        elif geometry is not None and not geometry.is_valid:
            warnings.warn("Repaired invalid footprint geometry", stacklevel=2)
        repaired.append(fixed)
    footprints.geometry = gpd.GeoSeries(repaired, index=footprints.index, crs=footprints.crs)
    return footprints[footprints.geometry.notna()]


def load_annotations(path_or_gdf: str | Path | gpd.GeoDataFrame, on_overlap: str = "raise") -> gpd.GeoDataFrame:
    """Load class polygons from a `label` (platform) or `class` column.

    Overlap drop keeps the first polygon and drops later conflicting ones in source order.
    The dropped count is in the returned attrs.
    """
    if on_overlap not in {"raise", "drop"}:
        raise ValueError("on_overlap must be raise or drop")
    labels = path_or_gdf.copy() if isinstance(path_or_gdf, gpd.GeoDataFrame) else gpd.read_file(path_or_gdf)
    if labels.crs is None:
        raise ValueError("Labels must have a CRS")
    if "label" in labels:
        labels["class"] = labels["label"]
    if "class" not in labels:
        raise ValueError("Labels need a `label` or `class` column")
    labels = labels.loc[labels["class"].isin(range(6)), ["class", "geometry"]].reset_index(drop=True)
    labels["class"] = labels["class"].astype(int)
    labels.geometry = labels.geometry.map(_polygonal)
    labels = labels.loc[labels.geometry.notna()].reset_index(drop=True)
    geographic = labels.to_crs(4326)
    dropped: set[int] = set()
    for i, row in geographic.iterrows():
        if i in dropped:
            continue
        for j in sorted(geographic.sindex.query(row.geometry, predicate="intersects")):
            if j <= i or j in dropped or row["class"] == geographic.iloc[j]["class"]:
                continue
            if row.geometry.intersection(geographic.iloc[j].geometry).area > 2e-14:
                if on_overlap == "raise":
                    raise ValueError(f"Cross-class overlap between labels {i} and {j}")
                dropped.add(int(j))
    labels = gpd.GeoDataFrame(labels.drop(index=sorted(dropped)).reset_index(drop=True))
    grid = 1e-8 if labels.crs.is_geographic else 1e-3
    labels.geometry = gpd.GeoSeries(shapely.set_precision(labels.geometry.array, grid), labels.index, labels.crs)
    labels.geometry = labels.geometry.map(_polygonal)
    labels = labels.loc[labels.geometry.notna()].reset_index(drop=True)
    labels.attrs["overlap_parts_dropped"] = len(dropped)
    return labels


def rasterize_targets(
    shape: tuple[int, int],
    transform: Affine,
    labels: gpd.GeoDataFrame,
    footprint_mask: np.ndarray,
    has_footprint: bool,
    unlabelled_as_non_roof: bool = False,
) -> np.ndarray:
    """Burn labelled classes and preserve unknown roof pixels as ignore."""
    fill = IGNORE if has_footprint or not unlabelled_as_non_roof else NON_ROOF
    target = np.full(shape, fill, dtype=np.uint8)
    if not labels.empty:
        rasterize(
            ((row.geometry, row["class"]) for _, row in labels.iterrows()),
            out=target,
            transform=transform,
        )
    if has_footprint:
        target[footprint_mask == 0] = NON_ROOF
    return target


def spatial_split_chips(
    names: list[str],
    val_ratio: float = 0.2,
    seed: int = 42,
    block_size: int = 4,
) -> tuple[list[str], list[str]]:
    """Shuffle whole OAM tile blocks into validation, returning train and val names."""
    if not 0 < val_ratio < 1 or not isinstance(block_size, int) or block_size < 1:
        raise ValueError("val_ratio must be in (0, 1) and block_size a positive integer")
    if len(set(names)) != len(names):
        raise ValueError("Duplicate chip names")
    blocks: dict[tuple[int, int], list[str]] = {}
    zooms = set()
    for name in sorted(names):
        match = re.fullmatch(r"OAM-(\d+)-(\d+)-(\d+)\.tiff?", name, re.IGNORECASE)
        if match is None:
            raise ValueError(f"Invalid OAM chip name: {name}")
        x, y, z = map(int, match.groups())
        zooms.add(z)
        blocks.setdefault((x // block_size, y // block_size), []).append(name)
    if len(zooms) > 1:
        raise ValueError("Spatial split requires chips at one zoom level")
    if len(blocks) < 2:
        raise ValueError("Spatial split requires at least two blocks")
    keys = sorted(blocks)
    np.random.default_rng(seed).shuffle(keys)
    val = []
    for key in keys[:-1]:
        if len(val) >= len(names) * val_ratio:
            break
        val.extend(blocks[key])
    selected = set(val)
    return sorted(set(names) - selected), sorted(val)


class ChipDirDataset:
    """Platform RGB chips and class polygons; the label outlines stand in for building footprints."""

    def __init__(
        self,
        directory: str | Path,
        labels: str | Path,
        names: list[str] | None = None,
        train: bool = False,
        seed: int = 42,
        unlabelled_as_non_roof: bool = False,
    ) -> None:
        self.directory = Path(directory)
        self.names = names if names is not None else sorted(p.name for p in self.directory.glob("OAM-*.tif*"))
        self.labels = load_annotations(labels, on_overlap="drop")
        if dropped := self.labels.attrs["overlap_parts_dropped"]:
            warnings.warn(f"Dropped {dropped} labels that overlap a label of another class", stacklevel=2)
        self.train = train
        self.rng = np.random.default_rng(seed)
        self.unlabelled_as_non_roof = unlabelled_as_non_roof

    def __len__(self) -> int:
        return len(self.names)

    def footprints(self, crs: Any, bounds: Any) -> gpd.GeoDataFrame:
        """Roof outlines in one chip. The platform supplies none, and labels carry no class into this mask."""
        labels = self.labels.to_crs(crs)
        labels = labels.iloc[labels.sindex.query(bounds, predicate="intersects")].copy()
        labels.geometry = labels.geometry.intersection(bounds)
        return labels.loc[~labels.geometry.is_empty]

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        import torch

        with rasterio.open(self.directory / self.names[index]) as image:
            validate_inputs(image)
            rgb = image.read([1, 2, 3], out_shape=(3, 256, 256)).astype(np.float32) / 255
            transform = image.transform * Affine.scale(image.width / 256, image.height / 256)
            labels = self.labels.to_crs(image.crs)
            bounds = box(*image.bounds)
            labels = labels.iloc[labels.sindex.query(bounds, predicate="intersects")]
            outlines = self.footprints(image.crs, bounds).geometry
        mask = np.zeros((256, 256), dtype=np.float32)
        target = rasterize_targets(mask.shape, transform, labels, mask, False, self.unlabelled_as_non_roof)
        if len(outlines):
            mask = rasterize([(g, 1) for g in outlines], out_shape=mask.shape, transform=transform, dtype="float32")
        if self.train:
            turns = int(self.rng.integers(4))
            rgb, target, mask = np.rot90(rgb, turns, (1, 2)), np.rot90(target, turns), np.rot90(mask, turns)
            if self.rng.random() < 0.5:
                rgb, target, mask = rgb[:, :, ::-1], target[:, ::-1], mask[:, ::-1]
        return {
            "image": torch.from_numpy(np.ascontiguousarray((rgb - IMAGENET_MEAN) / IMAGENET_STD)),
            "footprint": torch.from_numpy(np.ascontiguousarray(mask[None])),
            "has_footprint": torch.tensor(1.0),
            "target": torch.from_numpy(np.ascontiguousarray(target, dtype=np.int64)),
        }
