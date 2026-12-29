"""fAIr serving entry points for the ResNet34 water segmentation model.

Keep this module lightweight: numerical and geospatial inference code is imported
inside functions so the fAIr serving client does not import training dependencies.
"""

from typing import Any


def predict(session: Any, input_images: dict[str, str], params: dict[str, Any]) -> dict[str, Any]:
    """Return water polygons from the OAM GeoTIFF chips in IMAGE_INPUT.

    Required params:
      confidence_threshold: probability threshold in [0, 1]

    Optional params:
      min_polygon_px: minimum connected-component size in pixels (default 4)
      stride: inference window stride (default 128)
      batch_size: ONNX inference batch size (default 8)
    """
    from fair.stac.inputs import IMAGE_INPUT
    from fair.utils.data import resolve_directory

    from . import decode

    if "confidence_threshold" not in params:
        raise ValueError("params['confidence_threshold'] is required")

    input_dir = resolve_directory(input_images[IMAGE_INPUT])
    img_paths = sorted(path for pattern in ("*.tif", "*.tiff") for path in input_dir.glob(pattern))
    if not img_paths:
        raise FileNotFoundError(f"No input GeoTIFF chips found in {input_dir}")

    return decode.predict_chips(
        session,
        img_paths,
        threshold=float(params["confidence_threshold"]),
        min_polygon_px=int(params.get("min_polygon_px", decode.DEFAULT_MIN_POLYGON_PX)),
        stride=int(params.get("stride", decode.MODEL_INPUT_SIZE // 2)),
        batch_size=int(params.get("batch_size", 8)),
    )


def preprocess(chip: Any) -> Any:
    """Convert a uint8 RGB CHW chip into ImageNet-normalised NCHW input."""
    from . import decode

    return decode.model_input(chip)


def postprocess(raw_output: Any, params: dict[str, Any] | None = None) -> Any:
    """Convert one-channel logits into a binary water mask."""
    from . import decode

    params = params or {}
    return decode.decode_logits(
        raw_output,
        threshold=float(params.get("confidence_threshold", decode.DEFAULT_CONFIDENCE_THRESHOLD)),
    )
