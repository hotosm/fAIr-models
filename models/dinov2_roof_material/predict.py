"""Prediction for dinov2-roof-material. Serving imports this module, so it imports nothing from ZenML."""

import http.client
import json
import shutil
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from fair import osm
from fair.bundle import chip_bounds, index_chips
from fair.stac.inputs import IMAGE_INPUT
from fair.utils.data import resolve_directory

OSM_BUILDINGS = {"building": ["*"]}


def buildings_geojson_uri(params: dict[str, Any]) -> str | None:
    """The `buildings_geojson_uri` parameter, or None when it is empty; raises ValueError unless it is https://."""
    uri = params.get("buildings_geojson_uri") or None
    if uri is not None:
        try:
            parsed = urlparse(uri)
            is_https = parsed.scheme == "https" and bool(parsed.netloc)
        except ValueError:
            is_https = False
        if not is_https:
            # The value stays out: it can hold a password or a signature, and errors reach the answer and the log.
            raise ValueError("buildings_geojson_uri must be an https:// URL")
    return uri


def _without_secrets(url: str) -> str:
    """Scheme, host and path of a URL; its user info, query and fragment can hold a password or a signature."""
    parsed = urlparse(url)
    return f"{parsed.scheme}://{parsed.netloc.rpartition('@')[2]}{parsed.path}"


def _download_failure(error: Exception) -> str:
    """Why a download failed, without the error texts that repeat parts of a URL."""
    if isinstance(error, urllib.error.HTTPError):
        return f"HTTP Error {error.code}: {http.client.responses.get(error.code, 'unknown')}"
    if isinstance(error, (http.client.InvalidURL, UnicodeError)):
        return "not a valid URL; percent-encode spaces and accents, and leave out a user name and password"
    return str(error)


def fetch_buildings(chips_dir: Path, buildings_uri: str | None, work_dir: Path) -> Path:
    """A GeoJSON file in `work_dir` with the footprints at `buildings_uri`, else OpenStreetMap's on the chips."""
    buildings_path = work_dir / "buildings.geojson"
    if buildings_uri is not None:
        # A fixed file name: the URL comes from the request, so its path must not choose where the file goes.
        try:
            with urllib.request.urlopen(buildings_uri, timeout=300) as response, buildings_path.open("wb") as target:
                shutil.copyfileobj(response, target)
        except (OSError, http.client.HTTPException, UnicodeError) as error:
            url, reason = _without_secrets(buildings_uri), _download_failure(error)
            raise RuntimeError(f"could not download buildings_geojson_uri {url}: {reason}") from None
        return buildings_path
    area = osm.chips_area(chip_bounds(index_chips(chips_dir.iterdir())).values())
    return osm.fetch_osm("raw-data", OSM_BUILDINGS, "polygon", area, buildings_path)


def predict(
    session: Any, input_images: dict[str, str], params: dict[str, Any], buildings_path: Path | None = None
) -> dict[str, Any]:
    """Roof material per building footprint over the area the chips cover; the footprints come from
    `buildings_path`, else `buildings_geojson_uri`, else OpenStreetMap."""
    from fair_rooftop.serve import predict_session

    buildings_uri = buildings_geojson_uri(params)
    chips_dir = resolve_directory(input_images[IMAGE_INPUT], "*.tif*")
    with tempfile.TemporaryDirectory() as work_dir:
        if buildings_path is None:
            buildings_path = fetch_buildings(chips_dir, buildings_uri, Path(work_dir))
        try:
            buildings = json.loads(buildings_path.read_bytes())
        except ValueError as error:
            raise ValueError(
                f"buildings_geojson_uri must link to a GeoJSON file, not to a web page or a zip file: {error}"
            ) from error
    return predict_session(session, chips_dir, buildings, float(params["confidence_threshold"]))


def preprocess(image_path: Any) -> Any:
    """One RGB chip as a normalised (1, 3, 224, 224) float32 input; `predict` gives a crop around each roof the
    same transform."""
    import numpy as np
    import rasterio
    from fair_rooftop.preprocess import to_input
    from fair_rooftop.window import check_rgb8

    with rasterio.open(image_path) as src:
        check_rgb8(src, image_path)
        rgb = src.read([1, 2, 3]).transpose(1, 2, 0)
    return to_input(rgb)[np.newaxis, ...]


def postprocess(raw_output: Any) -> Any:
    """(class number, confidence) per image from the model's `cls_logits` and `token_logits`, each patch weighted
    alike; `predict` weights the patches by the roof they cover."""
    import numpy as np
    from fair_rooftop.postprocess import classify, pool_logits, softmax

    cls_logits, token_logits = raw_output
    count, _, *grid = token_logits.shape
    probs = softmax(pool_logits(cls_logits, token_logits, np.ones((count, *grid), dtype=np.float32)))
    return classify(probs, cover=np.ones(count), threshold=0.0)
