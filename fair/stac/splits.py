import re
from itertools import combinations
from pathlib import Path
from typing import Any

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
