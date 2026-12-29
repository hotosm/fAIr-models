"""OpenStreetMap features by tag, saved as GeoJSON, from HOT's Raw Data API or Postpass.

geomltoolkits runs the query. Both engines return the features that intersect the area, whole. Each keeps
its own `osm_type` spelling (`ways_poly` from the Raw Data API, `W` from Postpass); both carry `osm_id`
and a `tags` object.
"""

import asyncio
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, get_args

from fair.bundle import Bounds

Engine = Literal["raw-data", "postpass"]
ENGINES = get_args(Engine)
DEFAULT_RAW_DATA_API_URL = "https://api-prod.raw-data.hotosm.org/v1"
DEFAULT_POSTPASS_API_URL = "https://postpass.geofabrik.de/api/interpreter"

# OSM keys and values are at most 255 characters (https://wiki.openstreetmap.org/wiki/API_v0.6#Maximum_string_lengths).
_TAG_TEXT = re.compile(r"^[^\x00-\x1f]{1,255}$")
MAX_TAG_KEYS = 20
MAX_TAG_VALUES = 50


class OSMFetchError(RuntimeError):
    """The OSM query or download failed."""


def check_tags(tags: Mapping[str, Sequence[str]]) -> dict[str, list[str]]:
    """`tags` as {key: values}, or ValueError; a `*` among the values asks for every value of that key."""
    if not tags:
        raise ValueError("OSM tags need at least one key")
    if len(tags) > MAX_TAG_KEYS:
        raise ValueError(f"OSM tags take at most {MAX_TAG_KEYS} keys, got {len(tags)}")
    checked: dict[str, list[str]] = {}
    for key, values in tags.items():
        if not _TAG_TEXT.fullmatch(key):
            raise ValueError(f"OSM tag key {key!r} must be 1 to 255 characters, none of them control characters")
        if isinstance(values, str) or not values or len(values) > MAX_TAG_VALUES:
            raise ValueError(f"OSM tag {key!r} needs a list of 1 to {MAX_TAG_VALUES} values")
        for value in values:
            if not isinstance(value, str) or not _TAG_TEXT.fullmatch(value):
                raise ValueError(
                    f"OSM tag value {value!r} must be 1 to 255 characters, none of them control characters"
                )
        checked[key] = ["*"] if "*" in values else list(values)
    return checked


def tag_rules(tags: Mapping[str, Sequence[str]]) -> list[dict[str, bool | str | list[str]]]:
    """geomltoolkits tag rules for `tags`: a feature matching any key is kept, `*` matching any value."""
    return [{key: True if values == ["*"] else values} for key, values in check_tags(tags).items()]


def chips_area(chip_bounds: Iterable[Bounds]) -> dict[str, Any]:
    """The chips' footprint as one GeoJSON geometry, to query OSM once for a whole dataset."""
    from shapely.geometry import box, mapping
    from shapely.ops import unary_union

    boxes = [box(*b) for b in chip_bounds]
    if not boxes:
        raise ValueError("chip_bounds is empty; an OSM query needs at least one chip")
    return dict(mapping(unary_union(boxes)))


def fetch_osm(
    engine: Engine,
    tags: Mapping[str, Sequence[str]],
    geometry_types: list[str],
    area: dict[str, Any],
    target: Path,
    *,
    raw_data_api_url: str = DEFAULT_RAW_DATA_API_URL,
    postpass_api_url: str = DEFAULT_POSTPASS_API_URL,
    timeout_s: float = 600,
) -> Path:
    """Save the features matching `tags` that intersect the GeoJSON geometry `area` to `target`."""
    if engine not in ENGINES:
        raise ValueError(f"engine must be one of {', '.join(ENGINES)}, got {engine!r}")
    rules = tag_rules(tags)
    from geomltoolkits.downloader.osm import OSMDownloadError, download_osm_data

    query = download_osm_data(
        geojson=area,
        source="postpass" if engine == "postpass" else "rawdata",
        api_url=postpass_api_url if engine == "postpass" else raw_data_api_url,
        tags=rules,
        geometry_types=geometry_types,
        use_st_within=False,
        max_wait_seconds=int(timeout_s),
    )
    try:
        collection = asyncio.run(query)
    # Callers handle one error type for every engine failure, timeouts included.
    except (OSMDownloadError, TimeoutError) as error:
        raise OSMFetchError(str(error)) from error
    target.write_text(json.dumps(collection))
    return target


def features_on_chips(features: list[dict[str, Any]], chip_bounds: Iterable[Bounds]) -> list[dict[str, Any]]:
    """The features that intersect at least one chip; features crossing a chip's edge stay whole."""
    from shapely.geometry import box, shape
    from shapely.strtree import STRtree

    tree = STRtree([box(*b) for b in chip_bounds])
    return [f for f in features if len(tree.query(shape(f["geometry"]), predicate="intersects"))]
