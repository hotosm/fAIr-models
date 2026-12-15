"""Prediction for dinov3-convnext-buildings. Serving imports this module, so it imports nothing from ZenML."""

from pathlib import Path
from typing import Any

from fair.stac.inputs import IMAGE_INPUT
from fair.utils.data import resolve_directory


def _session_runner(session: Any) -> Any:
    """A `post.Run` on an onnxruntime session. It feeds the windows in batches the graph accepts: the graph's batch
    size if that is fixed, otherwise all at once."""
    import numpy as np

    first = session.get_inputs()[0]
    fixed = first.shape[0] if isinstance(first.shape[0], int) else None

    def run(x: np.ndarray) -> np.ndarray:
        step = fixed or len(x)
        return np.concatenate([session.run(None, {first.name: x[i : i + step]})[0] for i in range(0, len(x), step)])

    return run


def predict(session: Any, input_images: dict[str, str], params: dict[str, Any]) -> dict[str, Any]:
    """The buildings in the chips of `input_images["image"]` as a GeoJSON FeatureCollection in lon/lat. The chips are
    put together into one image first, so a building across chips comes out whole."""
    from . import data, post

    chips = data.chip_paths(Path(resolve_directory(input_images[IMAGE_INPUT], "*.tif*")))
    if not chips:
        return {"type": "FeatureCollection", "features": []}
    image = data.at_model_gsd(data.mosaic(chips))
    features = post.predict_image(_session_runner(session), image, post.Settings.from_params(params))
    return {"type": "FeatureCollection", "features": features}


def preprocess(image_path: Any) -> Any:
    """A chip -> the model's input: the chip at the model's resolution, cut into 256 px windows, ImageNet-normalised
    float32 NCHW."""
    import numpy as np

    from . import data

    image = data.at_model_gsd(data.read(Path(image_path)))
    rgb = data.padded(image.rgb)
    h, w, _ = rgb.shape
    windows = [
        rgb[r : r + data.CHIP, c : c + data.CHIP] for r in data.starts(h, data.CHIP) for c in data.starts(w, data.CHIP)
    ]
    return data.normalise(np.stack(windows))


def postprocess(raw_output: Any, params: dict[str, Any] | None = None) -> Any:
    """The model's maps (4, H, W) as probabilities or uint8 -> [(building polygon in the maps' pixels, score)]."""
    import numpy as np
    from affine import Affine

    from . import post

    maps = np.asarray(raw_output)
    if maps.dtype != np.uint8:
        maps = np.rint(np.clip(maps, 0, 1) * 255).astype(np.uint8)
    return post.vectorise(maps, Affine.identity(), post.Settings.from_params(params))
