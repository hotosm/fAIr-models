"""Prediction for retinanet-tree-groups. Serving imports this module, so it imports nothing from ZenML or MLflow;
the `fair_trees` imports stay inside the functions."""

from typing import Any

from fair.stac.inputs import IMAGE_INPUT
from fair.utils.data import resolve_directory

# fAIr serves every model at these settings unless the caller sets an item key, and validation and evaluate_model
# score with them. At window overlap 0.125 the library's edge band (0.05) drops tree boxes lying across a seam;
# 0.02 wins most of them back.
INFERENCE_DEFAULTS = {
    "confidence_threshold": 0.175,
    "window_overlap": 0.125,
    "group_merge": "overlap",
    "edge_band": 0.02,
}
# The item's `inference.*` keys: the only ones a caller can set.
USER_INFERENCE_KEYS = ("confidence_threshold", "window_overlap", "edge_band")
# The base release's windows; validation picks a fine-tune's thresholds there.
WINDOWS_M = {"window_m": 60.0, "group_window_m": 120.0}


def predict(
    session: Any, input_images: dict[str, str], params: dict[str, Any], bbox: list[float] | None = None
) -> dict[str, Any]:
    """`fair_trees.serve.predict_session` over the chip mosaic at `inference_params(params)`, its features renamed
    by `postprocess`.

    The windows come from the model's metadata, and the caller's threshold (or the item's) serves both classes in
    place of the thresholds the model carries. `bbox` ([west, south, east, north] in EPSG:4326, what live serving
    sends) keeps the features whose box centre lies in it: the downloaded tiles reach past the requested area.
    """
    from fair_trees.serve import predict_session

    chips = resolve_directory(input_images[IMAGE_INPUT])
    return postprocess(predict_session(session, chips, inference_params(params), bbox=bbox))


def preprocess(image_path: Any) -> Any:
    """An OAM chip as the network input of one window, the steps of `fair_trees.preprocess.preprocess_window`:

    1. read the chip as uint8 RGB;
    2. scale to [0, 1];
    3. normalise with the ImageNet mean and standard deviation;
    4. resize (bilinear) so the short side is 800 px (the long side at most 1333 px);
    5. zero-pad height and width to a multiple of 32;
    6. return a (1, 3, H, W) float32 array.

    `predict` first cuts the mosaic into windows of a fixed ground size (60 m for trees, 120 m for groups) from the
    chip's GSD, and each window goes through these steps; this function treats one chip as one window.
    """
    from fair_trees.preprocess import preprocess_window, read_chip

    rgb, _, _ = read_chip(image_path)
    return preprocess_window(rgb)[0]


def postprocess(raw_output: Any) -> Any:
    """The FeatureCollection `fair_trees` decodes from the network outputs -> the item's variables.

    `predict` gets that FeatureCollection from `fair_trees.serve.predict_session`, which on the ONNX outputs of each
    window applies a sigmoid to the class logits and decodes the anchors into boxes; keeps the boxes above the
    confidence threshold and runs NMS; drops tree boxes and merges group boxes in the edge band, then merges boxes
    across windows (trees by NMS, groups by the `overlap` rule); and georeferences the boxes to EPSG:4326 with the
    properties `class`, `score` and, on trees, `in_group`. Here `score` becomes `confidence`, and tree groups get
    `in_group` null.
    """

    def variables(props: dict[str, Any]) -> dict[str, Any]:
        return {"class": props["class"], "confidence": props["score"], "in_group": props.get("in_group")}

    features = [{**feature, "properties": variables(feature["properties"])} for feature in raw_output["features"]]
    return {**raw_output, "features": features}


def inference_params(params: dict[str, Any] | None) -> dict[str, Any]:
    """`INFERENCE_DEFAULTS` with the caller's value of each `USER_INFERENCE_KEYS` key; None and "" count as unset,
    0 does not. Other keys are dropped, so live serving decodes and merges as evaluate_model scored (the CI smoke
    test sends `iou_threshold`, which the library would otherwise apply when merging boxes across windows). The
    library's `parse_inference_params` refuses a value out of its range."""
    given = params or {}
    return {
        **INFERENCE_DEFAULTS,
        **{key: given[key] for key in USER_INFERENCE_KEYS if given.get(key) not in (None, "")},
    }
