"""Prediction for the seagrass UPerNet. Serving imports this module, so it imports nothing from ZenML or MLflow.

Every chip is scaled to the training resolution (`ss_hot.params.MODEL_GSD_M`, 1.84 cm) before the model: a zoom-23
chip is used as it is, a coarser one (zoom 22 or 21) is upscaled and cut into 256 px windows. The ONNX graph returns a
seagrass probability per pixel; `ss_hot.postprocess` thresholds it and traces EPSG:4326 polygons. Chips at zoom 20 or
coarser lose the seagrass texture, so `predict` returns no polygons for them (training refuses them).

The model logic is in the pinned `ss-hot` package, which only the model's images install: its imports stay inside the
functions, so the fAIr client can import this module without it.
"""

from pathlib import Path
from typing import Any

from PIL import Image

from fair.stac.inputs import IMAGE_INPUT
from fair.utils.data import resolve_directory

# fAIr stores OAM chips as JPEG named `.tif`, georeferenced only in an `OAM-x-y-z.tif.aux.xml` sidecar: fetch both.
CHIP_PATTERN = "*.tif*"


def chips_dir(href: str) -> Path:
    """A local folder of the chips at `href` (an s3:// prefix is downloaded to the local cache)."""
    return resolve_directory(href, CHIP_PATTERN)


def preprocess(image_path: Any) -> Any:
    """One chip -> `(N, 3, 256, 256)` float32 windows in [0, 1] at the model resolution.

    1. Read bands 1-3 of the chip as RGB uint8, with its affine transform and CRS.
    2. Get the scale from the tile name `OAM-x-y-z`: the ground size of a chip pixel at that zoom and latitude over the
       model's 1.84 cm (1 at zoom 23 near the equator, then about 2 at zoom 22 and 4 at zoom 21).
    3. Divide by 255 and, when the scale is not 1, upscale once (bilinear).
    4. Pad the bottom and right edges with a reflection of the image to whole 256 px windows and cut them; a zoom-23
       chip is exactly one window.

    ImageNet normalisation is inside the ONNX graph, so it is not done here.
    """
    from ss_hot.preprocess import preprocess_chip

    windows, _ = preprocess_chip(image_path)
    return windows


def postprocess(raw_output: Any, params: dict[str, Any] | None = None) -> dict[str, Any]:
    """`predict_session` output (probability per chip) -> EPSG:4326 seagrass polygons as a FeatureCollection.

    For each chip, with `params` (`confidence_threshold`, `min_area_m2`, `simplify_m`) turned into model pixels:

    1. Keep the pixels whose seagrass probability is at least `confidence_threshold`.
    2. Clean the mask: an opening (3 cm radius) removes specks, then a closing (6 cm) fills narrow gaps.
    3. Trace the outlines with their holes, drop polygons smaller than `min_area_m2`, fill holes under 0.25 m2 and
       simplify the rings with a Douglas-Peucker tolerance of `simplify_m`.
    4. Map the outlines from model pixels to chip pixels, then with the chip's transform to EPSG:4326.
    5. Give each polygon `class` (1), `confidence` (its mean probability) and `area_m2` (geodesic).
    """
    from ss_hot.postprocess import postprocess_outputs

    return postprocess_outputs(raw_output, params)


def too_coarse(chip: Path) -> bool:
    """True when the chip would need more than `MAX_SCALE` upscaling to reach the model resolution."""
    from ss_hot.params import MAX_SCALE, MODEL_GSD_M
    from ss_hot.tiles import tile_gsd_m

    with Image.open(chip) as image:
        width = image.width
    return tile_gsd_m(chip.name, width) / MODEL_GSD_M > MAX_SCALE


def predict(session: Any, input_images: dict[str, str], params: dict[str, Any]) -> dict[str, Any]:
    """Seagrass polygons for every chip of `input_images["image"]`; `params` may set `confidence_threshold`,
    `min_area_m2` and `simplify_m`. A request at zoom 20 or coarser gets an empty FeatureCollection."""
    from ss_hot.serve import list_images, predict_session

    chips = chips_dir(input_images[IMAGE_INPUT])
    if too_coarse(list_images(chips)[0]):  # one request is one zoom
        return postprocess([], params)
    return postprocess(predict_session(session, chips, params), params)
