"""Prediction for the mosquito breeding site model. Serving imports this module, so it imports nothing from ZenML."""

from typing import Any

CLASS_NAMES = ("tires", "waste", "water_tank")


def preprocess(image_path: Any) -> Any:
    raise NotImplementedError("TODO: read a chip and return the model input array")


def postprocess(raw_output: Any) -> Any:
    raise NotImplementedError("TODO: turn the raw ONNX output into boxes, classes and confidences")


def predict(session: Any, input_images: dict[str, str], params: dict[str, Any]) -> dict[str, Any]:
    raise NotImplementedError("TODO: return a GeoJSON FeatureCollection of polygons with class and confidence")
