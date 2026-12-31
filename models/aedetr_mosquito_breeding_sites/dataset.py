"""Training data for the mosquito breeding site model: splits the fAIr chips and writes them as a COCO dataset."""

import json
import logging
from collections import Counter, defaultdict
from math import dist, sqrt
from pathlib import Path
from typing import Any

import mercantile
from PIL import Image

from fair.stac.splits import chip_tile

from .predict import CLASS_NAMES, JOIN_CHIPS_FROM_ZOOM, Window, join_chips, read_window, window_bounds

logger = logging.getLogger(__name__)


def load_labels(labels_dir: Path) -> Any:
    import geopandas as gpd

    [labels_file] = labels_dir.glob("*.geojson")
    return gpd.read_file(labels_file)


def group_chips_by_block(chips_dir: Path) -> dict[mercantile.Tile, list[str]]:
    """Group chip names by the tile two zoom levels up, a block of 4 x 4 chips."""
    chips = defaultdict(list)
    for path in sorted(chips_dir.glob("OAM-*.tif")):
        tile = chip_tile(path.name)
        chips[mercantile.parent(tile, zoom=tile.z - 2)].append(path.name)
    return chips


def find_classes_per_block(labels: Any, block_zoom: int) -> dict[mercantile.Tile, set[int]]:
    classes = defaultdict(set)
    for point, class_id in zip(labels.representative_point(), labels["label"], strict=True):
        classes[mercantile.tile(point.x, point.y, block_zoom)].add(class_id)
    return classes


def split_blocks(
    blocks: list[mercantile.Tile], classes: dict[mercantile.Tile, set[int]], val_ratio: float
) -> tuple[list[mercantile.Tile], list[mercantile.Tile]]:
    """Use a block and its nearest neighbors for val, where they hold the most even share of each class."""
    val_count = max(1, round(val_ratio * len(blocks)))
    blobs = [sorted(blocks, key=lambda block: dist(block, center))[:val_count] for center in blocks]
    totals = Counter(class_id for block in blocks for class_id in classes[block])

    def imbalance(blob: list[mercantile.Tile]) -> float:
        counts = Counter(class_id for block in blob for class_id in classes[block])
        return sum(abs(counts[class_id] / total - val_ratio) for class_id, total in totals.items())

    val = min(blobs, key=imbalance)
    train = [block for block in blocks if block not in val]
    if not train:
        raise ValueError(f"val_ratio={val_ratio} leaves no train chips, got {len(blocks)} tile block(s)")
    return train, val


def leave_gap(chip_names: list[str], test_chip_names: list[str], gap_tiles: int) -> list[str]:
    """Leave out the chips with fewer than `gap_tiles` tiles between them and the test chips."""
    reach = range(-gap_tiles, gap_tiles + 1)
    test_tiles = [chip_tile(name) for name in test_chip_names]
    gap = {(tile.x + dx, tile.y + dy) for tile in test_tiles for dx in reach for dy in reach}
    return [name for name in chip_names if chip_tile(name)[:2] not in gap]


def find_windows(chips: dict[mercantile.Tile, Path], split: str, single_chips: bool = False) -> list[Window]:
    """The images of a split: single chips below zoom 22, and 2 x 2 windows from there on.

    Validation and test only use windows with all chips in the split, and cover each chip once. Training also gets the
    shifted windows, incomplete windows for chips that are in no complete one, and, with `single_chips`, the single
    chips."""
    single = join_chips(chips, size=1)
    if min(chips).z < JOIN_CHIPS_FROM_ZOOM:
        return single
    windows = join_chips(chips, size=2)
    complete = [window for window in windows if all(tile in chips for row in window for tile in row)]
    if split != "train":
        return [window for window in complete if window[0][0].x % 2 == 0]
    left_over = set(chips) - {tile for window in complete for row in window for tile in row}
    incomplete = [w for w in windows if w[0][0].x % 2 == 0 and any(tile in left_over for row in w for tile in row)]
    return (single if single_chips else []) + complete + incomplete


def find_boxes(window: Window, labels: Any, size: int) -> list[tuple[int, list[float]]]:
    west, south, east, north = window_bounds(window)
    scale_x, scale_y = size / (east - west), size / (north - south)
    visible = labels.clip((west, south, east, north))
    in_pixels = visible.geometry.affine_transform([scale_x, 0, 0, -scale_y, -west * scale_x, north * scale_y])

    boxes = []
    for class_id, (left, top, right, bottom) in zip(visible["label"], in_pixels.bounds.values.tolist(), strict=True):
        width, height = right - left, bottom - top
        if width >= 1 and height >= 1:  # skip labels that only touch the edge
            boxes.append((class_id, [left, top, width, height]))
    return boxes


def repeat_rare_classes(boxes: dict[Window, list]) -> list[Window]:
    classes = {window: {class_id for class_id, _ in found} for window, found in boxes.items()}
    images = Counter(class_id for found in classes.values() for class_id in found)
    repeats = {class_id: round(sqrt(max(images.values()) / n)) for class_id, n in images.items()}
    return [window for window in classes for _ in range(max((repeats[c] for c in classes[window]), default=1))]


def limit_backgrounds(samples: list[Window], boxes: dict, image_paths: dict[Window, Path], max_share: float) -> list:
    """Limit images without labels to `max_share` of all images, spread over the area. Black images go first."""
    backgrounds = [window for window in samples if not boxes[window]]
    if len(backgrounds) <= max_share * len(samples):
        return samples
    limit = int(max_share / (1 - max_share) * (len(samples) - len(backgrounds)))
    backgrounds = [window for window in backgrounds if Image.open(image_paths[window]).getbbox()]
    if len(backgrounds) > limit:
        backgrounds = [backgrounds[i * len(backgrounds) // limit] for i in range(limit)]
    kept = set(backgrounds)
    return [window for window in samples if boxes[window] or window in kept]


def write_image(window: Window, chips: dict[mercantile.Tile, Path], split_dir: Path) -> dict[str, Any]:
    """Write the window as PNG and return its COCO image entry, without an id."""
    image = read_window(window, chips)
    x, y, zoom = window[0][0]
    file_name = f"{x}-{y}-{zoom}-{len(window)}.png"
    image.save(split_dir / file_name)
    return {"file_name": file_name, "width": image.width, "height": image.height}


def build_coco(samples: list[Window], images: dict, boxes: dict) -> dict[str, Any]:
    coco = {
        "images": [{"id": image_id, **images[window]} for image_id, window in enumerate(samples)],
        "annotations": [],
        "categories": [{"id": class_id, "name": name} for class_id, name in enumerate(CLASS_NAMES)],
    }
    for image_id, window in enumerate(samples):
        for class_id, bbox in boxes[window]:
            annotation = {"image_id": image_id, "category_id": class_id, "bbox": bbox, "area": bbox[2] * bbox[3]}
            coco["annotations"].append({"id": len(coco["annotations"]) + 1, "iscrowd": 0, **annotation})
    return coco


def prepare_dataset(
    chips_dir: Path,
    labels_dir: Path,
    split_info: dict[str, Any],
    out_dir: Path,
    single_chips: bool = False,
    max_background_share: float = 1.0,
) -> None:
    import shapely

    labels = load_labels(labels_dir)
    chip_names = {
        "train": split_info["train_chip_names"],
        "valid": split_info["val_chip_names"],
        "test": split_info["test_chip_names"],
    }
    for split, names in chip_names.items():
        chips = {chip_tile(name): chips_dir / name for name in names}
        windows = find_windows(chips, split, single_chips)
        if not windows:
            raise ValueError(f"The {split} split has no complete 2 x 2 chips, got {len(chips)} chips")

        split_dir = out_dir / split
        split_dir.mkdir(parents=True)
        images = {window: write_image(window, chips, split_dir) for window in windows}
        # Missing chips are black in the image, so their labels are left out.
        visible = labels.clip(shapely.union_all([shapely.box(*mercantile.bounds(tile)) for tile in chips]))
        boxes = {window: find_boxes(window, visible, images[window]["width"]) for window in windows}
        samples = windows
        if split == "train":
            image_paths = {window: split_dir / image["file_name"] for window, image in images.items()}
            samples = limit_backgrounds(repeat_rare_classes(boxes), boxes, image_paths, max_background_share)
            if not samples:
                raise ValueError(f"{max_background_share=} leaves no train images, as none has a label")
        (split_dir / "_annotations.coco.json").write_text(json.dumps(build_coco(samples, images, boxes)))

        found = [{class_id for class_id, _ in boxes[window]} for window in samples]
        per_class = {name: sum(class_id in ids for ids in found) for class_id, name in enumerate(CLASS_NAMES)}
        logger.info("%s: %d images, %d without labels, per class %s", split, len(found), found.count(set()), per_class)
