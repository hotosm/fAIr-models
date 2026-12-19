"""Prediction for rfdetr-n-solar-panels. Serving imports this module, so it imports nothing from ZenML; the
`fair_solar` serving core it calls needs numpy, rasterio and onnxruntime only (no torch)."""

from typing import Any

from fair.stac.inputs import IMAGE_INPUT
from fair.utils.data import resolve_directory


def predict(session: Any, input_images: dict[str, str], params: dict[str, Any]) -> dict[str, Any]:
    """`fair_solar.inference.predict_directory` over the chips of `input_images["image"]`: a FeatureCollection of
    solar-panel boxes as EPSG:4326 polygons with `class` and `confidence`."""
    from fair_solar.inference import predict_directory

    return predict_directory(session, resolve_directory(input_images[IMAGE_INPUT], "*.tif*"), params)


def preprocess(image_path: Any, params: dict[str, Any] | None = None) -> Any:
    """Chip path -> model input batch `(1, 3, 384, 384)` float32 (`mlm:input[].pre_processing_function`)."""
    from fair_solar.inference import preprocess as preprocess_chip

    return preprocess_chip(image_path)


def postprocess(raw_output: Any, params: dict[str, Any] | None = None) -> Any:
    """ONNX outputs `(dets, labels)` of one chip -> decoded `(N, 5)` boxes (`mlm:output[].post_processing_function`)."""
    from fair_solar.inference import postprocess as postprocess_outputs

    return postprocess_outputs(raw_output, params)
