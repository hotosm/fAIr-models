"""OAM chip names and Web Mercator tile geometry (standard library only).

fAIr names every chip after its XYZ tile, `OAM-<x>-<y>-<z>.tif`. The tile numbers give the spatial block a chip
belongs to for the train/validation split and, for a chip saved without georeferencing, its position on the map.
"""

from __future__ import annotations

import math
import random
import re
from pathlib import Path

TILE_NAME_RE = re.compile(r"(\d+)-(\d+)-(\d+)\.(tif|tiff|png|jpg|jpeg)$", re.IGNORECASE)
CHIP_SUFFIXES = frozenset({".tif", ".tiff", ".png", ".jpg", ".jpeg"})
WEB_MERCATOR_WIDTH_M = 40075016.68558  # width of the zoom-0 tile at the equator
WEB_MERCATOR_ORIGIN_M = WEB_MERCATOR_WIDTH_M / 2


def chip_paths(chips_dir: Path) -> list[Path]:
    """Chip files of a directory in name order (GeoTIFF first in practice; PNG and JPEG are accepted)."""
    return sorted(path for path in Path(chips_dir).iterdir() if path.suffix.lower() in CHIP_SUFFIXES)


def parse_tile(name: str) -> tuple[int, int, int]:
    """`(x, y, z)` from a chip file name ending in `<x>-<y>-<z>.<ext>`; anything else raises `ValueError`."""
    match = TILE_NAME_RE.search(Path(name).name)
    if match is None:
        raise ValueError(f"chip name {name!r} does not end in <x>-<y>-<z>.<ext> (expected OAM-<x>-<y>-<z>.tif)")
    x, y, z = (int(match.group(i)) for i in (1, 2, 3))
    if z > 30 or x >= 2**z or y >= 2**z:
        raise ValueError(f"chip name {name!r}: tile ({x}, {y}) is outside the zoom-{z} grid")
    return x, y, z


def tile_transform(name: str, width: int, height: int) -> tuple[float, float, float, float, float, float]:
    """Affine `(a, b, c, d, e, f)` of the chip in EPSG:3857 (north-up), from its tile numbers."""
    x, y, z = parse_tile(name)
    size = WEB_MERCATOR_WIDTH_M / 2**z
    left = -WEB_MERCATOR_ORIGIN_M + x * size
    top = WEB_MERCATOR_ORIGIN_M - y * size
    return (size / width, 0.0, left, 0.0, -size / height, top)


def tile_gsd_m(name: str, width: int) -> float:
    """Ground size of one chip pixel in metres at the latitude of the tile centre."""
    _, y, z = parse_tile(name)
    lat = math.atan(math.sinh(math.pi * (1 - 2 * (y + 0.5) / 2**z)))
    return WEB_MERCATOR_WIDTH_M * math.cos(lat) / 2**z / width


def spatial_split(names: list[str], val_ratio: float, seed: int, block_size: int) -> tuple[list[str], list[str]]:
    """Whole `block_size` x `block_size` tile blocks go to train or validation, because neighbouring chips share panels.

    Blocks are shuffled with `seed` and added to validation until `val_ratio` of the chips is reached; the last block
    always stays in train. Raises `ValueError` for a name without tile numbers or when there are fewer than two blocks.
    """
    blocks: dict[tuple[int, int, int], list[str]] = {}
    for name in names:
        x, y, z = parse_tile(name)
        blocks.setdefault((x // block_size, y // block_size, z), []).append(name)
    if len(blocks) < 2:
        raise ValueError(
            f"need chips from at least two {block_size}x{block_size}-tile blocks to split, found {len(blocks)}"
        )
    order = sorted(blocks)
    random.Random(seed).shuffle(order)
    target = max(1, round(val_ratio * len(names)))
    val: list[str] = []
    for key in order[:-1]:
        if len(val) >= target:
            break
        val.extend(blocks[key])
    train = sorted(set(names) - set(val))
    return train, sorted(val)
