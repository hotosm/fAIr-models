import json
import random
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.features import rasterize
from shapely import transform
from shapely.geometry import box, shape
from shapely.strtree import STRtree

from ..predict import chip_paths, preprocess
from .augmentation import augment_training_pair, augmentation_settings
from .config import CLASS_NAMES, IGNORE, MEAN, STD


def validate_split(info):
    names = []
    for split in ("train", "val", "test"):
        selected = info.get(f"{split}_chip_names")
        if not isinstance(selected, list) or not selected or len(set(selected)) != len(selected):
            raise ValueError(f"The {split} split must contain unique chip names")
        names.append(set(selected))
    if any(names[i] & names[j] for i in range(3) for j in range(i + 1, 3)):
        raise ValueError("Training, validation, and test chips must be disjoint")


def load_labels(path):
    path = Path(path)
    if path.is_dir():
        candidates = sorted(path.glob("*.geojson"))
        if len(candidates) != 1:
            raise ValueError("Expected one labels GeoJSON in the labels directory")
        path = candidates[0]
    collection = json.loads(path.read_text(encoding="utf-8"))
    if collection.get("type") != "FeatureCollection":
        raise ValueError("Labels must be an EPSG:4326 GeoJSON FeatureCollection")
    legacy_crs = collection.get("crs", {}).get("properties", {}).get("name", "")
    if legacy_crs and not legacy_crs.endswith(("4326", "CRS84")):
        raise ValueError("Reproject labels to EPSG:4326 before training")
    geometries, classes = [], []
    for feature in collection["features"]:
        props = feature.get("properties") or {}
        value = props.get("label", props.get("class"))
        if isinstance(value, str) and value in CLASS_NAMES:
            value = CLASS_NAMES.index(value)
        if isinstance(value, bool) or not isinstance(value, int) or value not in range(len(CLASS_NAMES)):
            raise ValueError(f"Unknown label class: {value!r}")
        geometry = shape(feature["geometry"])
        if geometry.geom_type not in ("Polygon", "MultiPolygon") or geometry.is_empty or not geometry.is_valid:
            raise ValueError("Labels must be valid, nonempty polygons")
        if not box(-180, -90, 180, 90).covers(geometry):
            raise ValueError("Labels must use longitude/latitude coordinates")
        geometries.append(geometry)
        classes.append(value)
    if not geometries:
        raise ValueError("No labels found")
    return geometries, classes


class ChipDataset:
    def __init__(self, chips, labels, names, augment=False, augmentation_config=None):
        paths = {p.name: p for p in chip_paths(chips)}
        if not names or len(set(names)) != len(names) or set(names) - paths.keys():
            raise ValueError("Split contains missing, duplicate, or no chips")
        self.paths = [paths[name] for name in names]
        self.geometries, self.classes = load_labels(labels)
        self.tree = STRtree(self.geometries)
        self.augment = augment
        self.augmentation_config = (
            augmentation_settings(augmentation_config) if augmentation_config is not None else None
        )

    def __len__(self):
        return len(self.paths)

    def mask(self, path):
        with rasterio.open(path) as source:
            if source.shape != (256, 256) or source.crs is None:
                raise ValueError("Training expects georeferenced 256 x 256 chips")
            to_wgs84 = Transformer.from_crs(source.crs, 4326, always_xy=True).transform
            footprint = transform(box(*source.bounds), to_wgs84, interleaved=False)
            indices = self.tree.query(footprint, predicate="intersects")
            to_image = Transformer.from_crs(4326, source.crs, always_xy=True).transform
            target = np.full(source.shape, IGNORE, dtype=np.uint8)
            for class_id in sorted({self.classes[i] for i in indices}):
                geometries = [
                    (transform(self.geometries[i], to_image, interleaved=False), 1)
                    for i in indices
                    if self.classes[i] == class_id
                ]
                covered = rasterize(
                    geometries,
                    out_shape=source.shape,
                    transform=source.transform,
                    dtype="uint8",
                ).astype(bool)
                if np.any(covered & (target != IGNORE)):
                    raise ValueError(f"Conflicting class labels in {path.name}")
                target[covered] = class_id
            # Unlabeled pixels stay ignored: zero is candidate ground, not background.
            target[~np.all(source.read_masks([1, 2, 3]) > 0, axis=0)] = IGNORE
            return target

    def __getitem__(self, index):
        import torch

        path = self.paths[index]
        image, target = preprocess(path)[0], self.mask(path)
        if self.augment and self.augmentation_config is not None:
            # preprocess above validates the package's RGB, uint8 and native-size contract.
            with rasterio.open(path) as source:
                rgb = source.read([1, 2, 3]).transpose(1, 2, 0)
            rgb, target = augment_training_pair(rgb, target, self.augmentation_config)
            image = rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
            image = (image - np.asarray(MEAN, dtype=np.float32)[:, None, None]) / np.asarray(STD, dtype=np.float32)[
                :, None, None
            ]
        elif self.augment:
            k = random.randrange(4)
            image, target = np.rot90(image, k, axes=(1, 2)), np.rot90(target, k)
            if random.random() < 0.5:
                image, target = image[:, :, ::-1], target[:, ::-1]
            if random.random() < 0.5:
                image, target = image[:, ::-1], target[::-1]
        return torch.from_numpy(image.copy()), torch.from_numpy(target.copy()).long()
