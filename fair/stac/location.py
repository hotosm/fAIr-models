"""Derive display-location props from a model item's preview point and footprint."""

import math
import unicodedata
from collections.abc import Mapping, Sequence
from typing import Any

import reverse_geocode

# A bbox this wide spans several regions, so it names no single country.
_GLOBAL_MIN_SPAN_LON = 180.0
_GLOBAL_MIN_SPAN_LAT = 90.0
# A city farther than this from the preview point names some other place.
_MAX_PLACE_DISTANCE_KM = 10.0


def _is_global(bbox: Sequence[float]) -> bool:
    return (bbox[2] - bbox[0]) >= _GLOBAL_MIN_SPAN_LON or (bbox[3] - bbox[1]) >= _GLOBAL_MIN_SPAN_LAT


def coverage_from_bbox(bbox: Sequence[float]) -> str:
    if _is_global(bbox):
        return "global"
    lon = (bbox[0] + bbox[2]) / 2
    lat = (bbox[1] + bbox[3]) / 2
    return reverse_geocode.get((lat, lon))["country"]


def _distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(a))


def _clean_name(name: str) -> str:
    # GeoNames writes some names with combining marks that don't merge into a letter, e.g. "Ki\u0307\u0304rtipur".
    return "".join(c for c in unicodedata.normalize("NFC", name) if not unicodedata.combining(c))


def place_from_center(lon: float, lat: float) -> dict[str, str]:
    place = reverse_geocode.get((lat, lon))
    result = {"country": place["country"], "country_code": place["country_code"]}
    if _distance_km(lat, lon, place["latitude"], place["longitude"]) <= _MAX_PLACE_DISTANCE_KM:
        result["name"] = _clean_name(place["city"])
    return result


def derive_location_props(properties: Mapping[str, Any], bbox: Sequence[float]) -> dict[str, Any]:
    props: dict[str, Any] = {"fair:coverage": coverage_from_bbox(bbox)}
    center = _center_from_properties(properties)
    if center is not None:
        place = place_from_center(*center)
        if "name" in place:
            props["fair:preview_place"] = place["name"]
        props["fair:preview_country"] = place["country"]
        props["fair:preview_country_code"] = place["country_code"]
    return props


def _center_from_properties(properties: Mapping[str, Any]) -> tuple[float, float] | None:
    preview = properties.get("fair:preview")
    if isinstance(preview, dict) and isinstance(preview.get("center"), (list, tuple)):
        lon, lat = preview["center"][:2]
        return lon, lat
    # Fall back to the legacy point for items that predate fair:preview.
    legacy = properties.get("fair:preview_location")
    if isinstance(legacy, dict) and isinstance(legacy.get("coordinates"), (list, tuple)):
        lon, lat = legacy["coordinates"][:2]
        return lon, lat
    return None
