import json
import math
import random
import re
from collections import Counter
from collections.abc import Callable, Mapping
from itertools import combinations
from pathlib import Path
from typing import Any

from fair.stac.constants import LABEL_CLASS_PROPERTY

# split_info key prefix and its ML-AOI value: https://github.com/stac-extensions/ml-aoi/tree/v0.2.0
ML_AOI_SPLITS = {"train": "train", "val": "validate", "test": "test"}
TILE_SUFFIX = re.compile(r"(\d+)-(\d+)-(\d+)$")


def chip_tile(name: str) -> Any:
    import mercantile

    error = f"Chip {name} does not end in a valid x-y-z tile; give split_areas instead"
    match = TILE_SUFFIX.search(Path(name).stem)
    if not match:
        raise ValueError(error)
    x, y, z = map(int, match.groups())
    if not (0 <= x < 2**z and 0 <= y < 2**z):
        raise ValueError(error)
    return mercantile.Tile(x, y, z)


def _label_features(labels: str, class_property: str) -> list[tuple[Any, Any]]:
    from shapely.geometry import shape

    from fair.utils.data import resolve_directory, resolve_path

    path = resolve_path(labels) if labels.endswith(".geojson") else resolve_directory(labels, "*.geojson")
    files = [path] if path.is_file() else sorted(path.rglob("*.geojson"))
    features = [feature for file in files for feature in json.loads(file.read_text())["features"]]
    return [(shape(f["geometry"]), (f.get("properties") or {}).get(class_property)) for f in features if f["geometry"]]


def _take_blocks(
    keys: list[tuple[int, int, int]],
    blocks: dict[tuple[int, int, int], list[str]],
    classes: dict[str, Counter[str]],
    chip_target: float,
    share: float,
) -> list[str]:
    # After the iterative stratification of Sechidis et al. 2011 (https://doi.org/10.1007/978-3-642-23808-6_10),
    # with blocks as the examples: serve the class held by the fewest blocks left.
    counts = {key: sum((classes[name] for name in blocks[key]), Counter()) for key in keys}
    total = sum(counts.values(), Counter())
    need = {label: share * count for label, count in total.items()}

    def change(key: tuple[int, int, int]) -> float:
        return sum((abs(need[c] - n) - abs(need[c])) / total[c] for c, n in counts[key].items())

    taken: list[str] = []
    while keys and len(taken) < chip_target:
        better = [key for key in keys if change(key) < 0]
        if better:
            holders = Counter(label for key in keys for label in counts[key])
            label = min({c for key in better for c in counts[key]}, key=lambda c: (holders[c], c))
            key = [key for key in better if counts[key][label]][-1]
        else:
            key = min(reversed(keys), key=change)
        keys.remove(key)
        need.update({c: need[c] - n for c, n in counts[key].items()})
        taken += blocks[key]
    return taken


def _pieces(names: list[str], tiles: dict[str, Any]) -> list[list[str]]:
    where = {tuple(tiles[name]): name for name in names}
    left, pieces = set(names), []
    while left:
        stack, piece = [left.pop()], []
        while stack:
            name = stack.pop()
            piece.append(name)
            x, y, z = tiles[name]
            for near in (where.get((x + dx, y + dy, z)) for dx in (-1, 0, 1) for dy in (-1, 0, 1)):
                if near in left:
                    left.remove(near)
                    stack.append(near)
        pieces.append(piece)
    return pieces


def _class_shares(classes: dict[str, Counter[str]], *splits: list[str]) -> dict[str, list[float]]:
    counts = [sum((classes[name] for name in split), Counter()) for split in splits]
    total = sum(counts, Counter())
    return {label: [round(count[label] / total[label], 3) for count in counts] for label in sorted(total)}


def spatial_split(
    chip_names: list[str],
    val_ratio: float,
    test_ratio: float,
    seed: int,
    block_size: int | None = None,
    labels: str | None = None,
    class_property: str = LABEL_CLASS_PROPERTY,
    gap_tiles: int | None = None,
    stratify: bool = True,
    tries: int = 10,
    min_piece: int | None = None,
    min_train_share: float = 0.5,
) -> dict[str, Any]:
    """Split x-y-z tile chips into train, val and test, and return `split_info`.

    Whole blocks of `block_size` x `block_size` tiles go to test, then to val; the block side halves
    while a split is under its floor or test would hold over twice `test_ratio`. Chips within
    `gap_tiles` tiles of test, and chips touching a label that reaches into test, are left out.
    Unset, `block_size` is 4 and `gap_tiles` 1 at zoom 19, scaled with zoom to keep about 300 m and
    76 m at the equator. `labels` is GeoJSON in EPSG:4326; with `stratify`, blocks are taken so each
    `class_property` value lands in each split in about its share of the chips kept. A block with
    fewer than `min_piece` chips is never taken for test or val, a group of touching test chips that
    small goes back to the pool, and such a val group goes to train, so neither holds scattered
    fragments. Unset, `min_piece` is 4 from zoom 19 up and 1 below, where one chip already spans
    about 150 m. Of `tries` seeds from `seed`, the best class balance is kept, and the most train
    chips break ties within 0.01. Raises ValueError when every try leaves test under half `test_ratio` of
    all chips or of the label-chip pairs, or val under half `val_ratio` or train under
    `min_train_share` of the chips kept.
    """
    if not (val_ratio > 0 and test_ratio > 0 and val_ratio + test_ratio < 1):
        raise ValueError("val_ratio and test_ratio must be above 0 and sum below 1")
    import mercantile
    from shapely import STRtree
    from shapely.geometry import box

    tiles = {name: chip_tile(name) for name in chip_names}
    if len({tile.z for tile in tiles.values()}) > 1:
        raise ValueError("Chips span several zooms; split one zoom at a time")
    scale = 2.0 ** (next(iter(tiles.values())).z - 19) if tiles else 1.0
    block_size = max(1, round(4 * scale)) if block_size is None else block_size
    gap_tiles = max(1, round(scale)) if gap_tiles is None else gap_tiles
    piece = (4 if scale >= 1 else 1) if min_piece is None else min_piece
    if min(block_size, tries, piece) < 1 or gap_tiles < 0:
        raise ValueError("block_size, tries and min_piece must be at least 1, and gap_tiles at least 0")
    features = _label_features(labels, class_property) if labels else []
    boxes = {name: box(*mercantile.bounds(tile)) for name, tile in tiles.items()}
    tree = STRtree([geometry for geometry, _ in features])
    touching = {name: tree.query(boxes[name], predicate="intersects") for name in tiles}
    if labels and not any(len(found) for found in touching.values()):
        raise ValueError(f"No label in {labels} touches a chip; labels must be GeoJSON in EPSG:4326")
    classes = {
        name: Counter(str(features[i][1]) for i in found) if stratify else Counter() for name, found in touching.items()
    }

    def hold_out(seed: int, size: int) -> tuple[list[str], list[str], list[str]]:
        blocks: dict[tuple[int, int, int], list[str]] = {}
        for name, tile in tiles.items():
            blocks.setdefault((tile.x // size, tile.y // size, tile.z), []).append(name)
        keys = sorted(blocks)
        random.Random(seed).shuffle(keys)
        stay = [key for key in keys if len(blocks[key]) < piece]
        keys = [key for key in keys if len(blocks[key]) >= piece]
        test = _take_blocks(keys, blocks, classes, len(tiles) * test_ratio, test_ratio)
        # A block with holes can still hold a test piece under the minimum; it goes back to the pool for val.
        small = {name for group in _pieces(test, tiles) if len(group) < piece for name in group}
        test = [name for name in test if name not in small]
        keys[:0] = sorted({(tiles[n].x // size, tiles[n].y // size, tiles[n].z) for n in small} - set(keys))
        crossing = {i for name in test for i in touching[name]}
        reach = range(-gap_tiles, gap_tiles + 1)
        gap = {(tiles[name].x + dx, tiles[name].y + dy, tiles[name].z) for name in test for dx in reach for dy in reach}
        out = set(test) | {name for name in tiles if tuple(tiles[name]) in gap or crossing.intersection(touching[name])}
        remaining = {key: [name for name in blocks[key] if name not in out] for key in keys + stay}
        # Val's target scales with the chips left after test and its gap, so the gap doesn't come out of train alone.
        share = val_ratio / (1 - test_ratio)
        val = _take_blocks(keys, remaining, classes, sum(map(len, remaining.values())) * share, share)
        small = {name for group in _pieces(val, tiles) if len(group) < piece for name in group}
        train = [name for key in keys + stay for name in remaining[key]] + sorted(small)
        return train, [name for name in val if name not in small], test

    def attempt(seed: int) -> tuple[list[str], list[str], list[str], int] | None:
        size = block_size
        while True:
            train, val, test = hold_out(seed, size)
            kept = len(train) + len(val) + len(test)
            usable = (
                len(train) >= min_train_share * kept
                and len(test) >= max(1, test_ratio * len(tiles) / 2)
                and len(val) >= max(1, val_ratio * kept / 2)
                and sum(len(touching[name]) for name in test) >= test_ratio * pairs / 2
            )
            if (usable and len(test) <= 2 * test_ratio * len(tiles)) or size == 1:
                return (train, val, test, size) if usable else None
            size //= 2

    def imbalance(train: list[str], val: list[str], test: list[str]) -> float:
        kept = len(train) + len(val) + len(test)
        shares = _class_shares(classes, train, val, test).values()
        return max((max(abs(v - len(val) / kept), abs(t - len(test) / kept)) for _, v, t in shares), default=0.0)

    pairs = sum(len(found) for found in touching.values())

    candidates = [(s, c) for s in range(seed, seed + tries) if (c := attempt(s))]
    if not candidates:
        raise ValueError(
            f"{len(chip_names)} chips can't fill train, val and test, with test and val at least half their "
            f"ratios, test holding at least half its ratio of the labels, and train at least {min_train_share:.0%} of "
            "the chips kept, once chips inside the "
            f"{gap_tiles}-tile gap around test, and chips touching a label that reaches into test, are left out; "
            "label a larger area"
        )
    scores = {s: imbalance(*c[:3]) for s, c in candidates}
    best = min(scores.values())
    seed, (train, val, test, size) = max(
        ((s, c) for s, c in candidates if scores[s] <= best + 0.01), key=lambda sc: (len(sc[1][0]), -sc[0])
    )
    left_out = len(tiles) - len(train) - len(val) - len(test)
    balance = ", with each class of label in about its share of the labels" if stratify and features else ""
    return {
        "strategy": "spatial",
        "description": f"Whole blocks of {size} x {size} tiles are held out for testing, then for validation"
        f"{balance}, keeping the best balanced of {tries} seeded tries. Chips inside a {gap_tiles}-tile gap "
        f"around the test tiles, or touching a label that reaches into a test tile, are left out: {left_out} of "
        f"{len(tiles)}.",
        "val_ratio": val_ratio,
        "test_ratio": test_ratio,
        "seed": seed,
        "block_size": size,
        "gap_tiles": gap_tiles,
        "tries": tries,
        "min_piece": piece,
        "train_count": len(train),
        "val_count": len(val),
        "test_count": len(test),
        "left_out_count": left_out,
        "class_shares": _class_shares(classes, train, val, test) if stratify and features else {},
        "train_chip_names": sorted(train),
        "val_chip_names": sorted(val),
        "test_chip_names": sorted(test),
    }


def split_areas(split_info: dict[str, Any]) -> dict[str, Any]:
    """One EPSG:4326 area per split, tagged `ml-aoi:split`, from `split_info["split_areas"]` or merged chip tiles."""
    import mercantile
    from shapely.geometry import box, mapping, shape
    from shapely.ops import unary_union

    areas = split_info.get("split_areas", {})
    features = []
    for key, split in ML_AOI_SPLITS.items():
        if key in areas:
            geometry = shape(areas[key])
            if not geometry.is_valid:
                raise ValueError(f"split_areas[{key!r}] is not a valid geometry")
            west, south, east, north = geometry.bounds
            if not (-180 <= west <= east <= 180 and -90 <= south <= north <= 90):
                raise ValueError(f"split_areas[{key!r}] is outside EPSG:4326 longitude and latitude")
        elif names := split_info.get(f"{key}_chip_names"):
            geometry = unary_union([box(*mercantile.bounds(chip_tile(name))) for name in names])
        else:
            continue
        features.append({"type": "Feature", "properties": {"ml-aoi:split": split}, "geometry": mapping(geometry)})
    if not {"train", "validate"} <= {feature["properties"]["ml-aoi:split"] for feature in features}:
        raise ValueError("split_info needs train and val chip names or split_areas to record where the model trained")
    geometries = {feature["properties"]["ml-aoi:split"]: shape(feature["geometry"]) for feature in features}
    for first, second in combinations(geometries, 2):
        if geometries[first].relate_pattern(geometries[second], "2********"):
            raise ValueError(f"The {first} and {second} areas overlap, so the model was scored on its own data")
    return {"type": "FeatureCollection", "features": features}


def sum_counts(counts: Mapping[str, Mapping[str, float]], names: list[str] | None = None) -> dict[str, float]:
    """The per-chip counts of `names` (all chips when None) added up, in chip order."""
    summed: Counter[str] = Counter()
    for name in counts if names is None else names:
        summed.update(counts[name])
    return dict(summed)


def block_intervals(
    counts: Mapping[str, Mapping[str, float]],
    metrics: Callable[[dict[str, float]], Mapping[str, float]],
    block_size: int,
    baseline_counts: Mapping[str, Mapping[str, float]] | None = None,
) -> dict[str, Any]:
    """95% delete-one-group jackknife t intervals of test metrics, for `fair:metrics_interval`.

    `counts` maps each test chip to the sums its metrics are computed from (such as true positives),
    and `metrics` turns summed counts into the metric values. The `block_size` blocks of test chips
    are grouped where their grid cells touch, corners included, as neighbors are alike; each group
    is left out in turn, the spread of the metrics without it around the whole-split metric gives a
    standard error, and the interval is the metric plus or minus the t quantile on groups - 1
    degrees of freedom times it. With `baseline_counts` for the same chips, `change` holds intervals
    of each metric minus the base model's. With under 2 groups, or when the whole split or the split
    without one group can't be scored, `metrics` and `change` are empty. A baseline with different
    test chip names raises ValueError. On counts it can't score, `metrics` raises ZeroDivisionError
    or ValueError. It never returns NaN.
    """
    from scipy.stats import t

    if baseline_counts is not None and baseline_counts.keys() != counts.keys():
        raise ValueError("counts and baseline_counts must contain the same test chips")

    blocks: dict[tuple[int, int], list[str]] = {}
    for name in counts:
        tile = chip_tile(name)
        blocks.setdefault((tile.x // block_size, tile.y // block_size), []).append(name)
    keys = {f"{x}-{y}": (x, y) for x, y in blocks}
    groups = [
        [name for key in piece for name in blocks[keys[key]]]
        for piece in _pieces(list(keys), {key: (*keys[key], 0) for key in keys})
    ]
    result: dict[str, Any] = {
        "method": "block jackknife",
        "level": 0.95,
        "blocks": len(blocks),
        "groups": len(groups),
        "block_size": block_size,
        "metrics": {},
        "change": {},
    }
    if len(groups) < 2:
        return result
    without = [[name for other in groups if other is not group for name in other] for group in groups]
    try:
        whole = metrics(sum_counts(counts))
        whole_base = metrics(sum_counts(baseline_counts)) if baseline_counts else {}
        fine = [metrics(sum_counts(counts, names)) for names in without]
        base = [metrics(sum_counts(baseline_counts, names)) for names in without] if baseline_counts else []
    except (ZeroDivisionError, ValueError):
        # The whole split or the split without one group can lack the objects a metric needs; no interval then.
        return result
    half = float(t.ppf(0.975, len(groups) - 1))

    def interval(value: float, parts: list[float]) -> list[float]:
        error = math.sqrt((len(parts) - 1) / len(parts) * sum((part - value) ** 2 for part in parts))
        return [round(value - half * error, 4), round(value + half * error, 4)]

    result["metrics"] = {key: interval(value, [part[key] for part in fine]) for key, value in whole.items()}
    result["change"] = {
        key: interval(value - whole_base[key], [part[key] - other[key] for part, other in zip(fine, base, strict=True)])
        for key, value in whole.items()
        if key in whole_base
    }
    return result
