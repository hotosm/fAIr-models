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
# Someone waits for a live prediction, so a footprint server that does not answer must fail soon.
LIVE_TIMEOUT_S = 60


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


def _download_failure(uri: str, error: Exception) -> str:
    """What a failed download says: no password, signature or query of the URL, which error texts can repeat."""
    parsed = urlparse(uri)
    # With an @ anywhere, any part can belong to a password: urlparse ends the host at the first / ? or #.
    shown = "" if "@" in uri else f" {parsed.scheme}://{parsed.netloc}{parsed.path}"
    reason = str(error)
    if isinstance(error, urllib.error.HTTPError):
        reason = f"HTTP Error {error.code}"
    elif isinstance(error, (http.client.InvalidURL, ValueError)):
        shown = ""
        reason = "not a valid URL; percent-encode spaces and accents, and leave out a user name and password"
    return f"could not download buildings_geojson_uri{shown}: {reason}"


def fetch_buildings(chips_dir: Path, buildings_uri: str | None, work_dir: Path, timeout_s: float = 600) -> Path:
    """A GeoJSON file in `work_dir` with the footprints at `buildings_uri`, else OpenStreetMap's on the chips.

    `timeout_s` limits the wait for OpenStreetMap, and for each answer of the server at `buildings_uri`."""
    buildings_path = work_dir / "buildings.geojson"
    if buildings_uri is not None:
        # A fixed file name: the URL comes from the request, so its path must not choose where the file goes.
        try:
            with (
                urllib.request.urlopen(buildings_uri, timeout=timeout_s) as response,
                buildings_path.open("wb") as target,
            ):
                shutil.copyfileobj(response, target)
        except (OSError, http.client.HTTPException, ValueError) as error:
            raise RuntimeError(_download_failure(buildings_uri, error)) from None
        return buildings_path
    area = osm.chips_area(chip_bounds(index_chips(chips_dir.iterdir())).values())
    return osm.fetch_osm("raw-data", OSM_BUILDINGS, ["polygon"], area, buildings_path, timeout_s=timeout_s)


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
            buildings_path = fetch_buildings(chips_dir, buildings_uri, Path(work_dir), timeout_s=LIVE_TIMEOUT_S)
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
