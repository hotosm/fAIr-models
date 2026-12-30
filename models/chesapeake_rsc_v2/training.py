"""Spatial holdout, road-label rasterization, and checkpoint helpers."""

import io
import json
from pathlib import Path

import numpy as np
import rasterio
import segmentation_models_pytorch as smp
import torch
from rasterio.features import rasterize
from rasterio.warp import transform_geom
from shapely.geometry import shape
from torch.nn.functional import pad
from torch.utils.data import Dataset

from fair.utils.data import resolve_directory, resolve_path

from .imagery import chip_paths, local_metric_crs, padded_size, read_chip

IGNORE = 255


class RoadChips(Dataset):
    def __init__(self, href: str, labels: str, names: list[str], road_width_m: float) -> None:
        selected = set(names)
        self.paths = [p for p in chip_paths(href) if p.name in selected]
        if len(self.paths) != len(selected):
            raise ValueError("Chip inventory changed after the split")
        path = resolve_path(labels) if labels.endswith(".geojson") else resolve_directory(labels, "*.geojson")
        files = [path] if path.is_file() else sorted(path.rglob("*.geojson"))
        if not files:
            raise FileNotFoundError(f"No GeoJSON labels at {labels}")
        self.geometries = []
        self.road_width_m = road_width_m
        for file in files:
            for feature in json.loads(file.read_text())["features"]:
                if not feature.get("geometry"):
                    continue
                geometry = shape(feature["geometry"])
                if geometry.geom_type not in {"LineString", "MultiLineString", "Polygon", "MultiPolygon"}:
                    raise ValueError(f"Unsupported road label geometry: {geometry.geom_type}")
                if not geometry.is_empty:
                    self.geometries.append(geometry)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        with rasterio.open(self.paths[index]) as src:
            rgb, valid, transform = read_chip(src)
            metric_crs = local_metric_crs(src.bounds, src.crs)
            geoms = []
            for geom in self.geometries:
                if "LineString" in geom.geom_type:
                    metric = shape(transform_geom("EPSG:4326", metric_crs, geom))
                    geom = metric.buffer(self.road_width_m / 2)
                    geoms.append(transform_geom(metric_crs, src.crs, geom))
                else:
                    geoms.append(transform_geom("EPSG:4326", src.crs, geom))
            target = (
                rasterize(geoms, out_shape=valid.shape, transform=transform, dtype="uint8")
                if geoms
                else np.zeros(valid.shape, dtype=np.uint8)
            )
        target[~valid] = IGNORE
        return torch.from_numpy(rgb), torch.from_numpy(target).long()


def collate(samples: list[tuple[torch.Tensor, torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor]:
    height = padded_size(max(mask.shape[0] for _, mask in samples))
    width = padded_size(max(mask.shape[1] for _, mask in samples))
    images, masks = [], []
    for rgb, target in samples:
        h, w = target.shape
        padding = (0, width - w, 0, height - h)
        images.append(pad(rgb, padding))
        masks.append(pad(target, padding, value=IGNORE))
    return torch.stack(images), torch.stack(masks)


def load_model(checkpoint: Path | io.BytesIO) -> torch.nn.Module:
    model = smp.Unet(encoder_name="resnet18", encoder_weights=None, in_channels=3, classes=2)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model
