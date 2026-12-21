"""Prediction for unet-effb4-buildings. Serving imports this module, so it imports nothing from ZenML or MLflow.

The fAIr client imports pipeline.py, which re-exports these functions, without scipy or scikit-image installed, so the
numeric code lives in decode.py and is loaded when a function runs.
"""

from typing import Any

from fair.stac.inputs import IMAGE_INPUT
from fair.utils.data import resolve_directory


def predict(session: Any, input_images: dict[str, str], params: dict[str, Any]) -> dict[str, Any]:
    """Run ONNX inference and return a GeoJSON FeatureCollection of building instances.

    The chips are stitched into one mosaic at their native resolution, predicted with
    overlapping windows and decoded once, so a building that crosses a chip border
    comes out as one polygon.

    Args:
        session:      ONNX InferenceSession.
        input_images: {"image": path (local or cloud) to a directory of GeoTIFF chips}.
        params:       Must contain "confidence_threshold" (float 0-1). Optional:
                      "seed_h", "min_instance_px", "tta" (d4 test-time augmentation,
                      8 forward passes per window).
    """
    from . import decode

    if "confidence_threshold" not in params:
        raise ValueError("params['confidence_threshold'] is required")
    input_dir = resolve_directory(input_images[IMAGE_INPUT])
    img_paths = sorted(p for pat in ("*.tif", "*.tiff") for p in input_dir.glob(pat))
    if not img_paths:
        raise FileNotFoundError(f"No input GeoTIFF chips found in {input_dir}")
    return decode.predict_chips(
        session,
        img_paths,
        threshold=float(params["confidence_threshold"]),
        h=float(params.get("seed_h", decode.DEFAULT_SEED_H)),
        min_instance_px=int(params.get("min_instance_px", decode.DEFAULT_MIN_INSTANCE_PX)),
        tta=bool(params.get("tta", False)),
    )


def preprocess(chip: Any) -> Any:
    """A uint8 RGB chip (3, 256, 256) -> the model's input: ImageNet-normalised float32 (1, 3, 256, 256)."""
    from . import decode

    return decode.model_input(chip)


def postprocess(raw_output: Any, params: dict[str, Any] | None = None) -> Any:
    """The raw 4-channel output (4, H, W) -> instance ids (H, W), 0 = background, with the inference parameters
    `confidence_threshold`, `seed_h` and `min_instance_px` (their defaults when missing)."""
    from . import decode

    params = params or {}
    return decode.decode_logits(
        raw_output,
        threshold=float(params.get("confidence_threshold", decode.DEFAULT_CONFIDENCE_THRESHOLD)),
        h=float(params.get("seed_h", decode.DEFAULT_SEED_H)),
        min_instance_px=int(params.get("min_instance_px", decode.DEFAULT_MIN_INSTANCE_PX)),
    )
