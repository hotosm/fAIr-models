"""Prediction for retinanet-tree-groups. Serving imports this module, so it imports nothing from ZenML or MLflow;
the `fair_trees` imports stay inside the functions."""

from typing import Any

from fair.stac.inputs import IMAGE_INPUT
from fair.utils.data import resolve_directory

# The base item's `inference.*` defaults and the fixed group merge. `predict` uses them for every key the caller leaves
# out, and evaluate_model scores with them, except a fine-tune's tuned threshold. Validation uses all but the
# threshold: it ranks epochs by their F1 at each class's best one. At window overlap 0.125 the library's edge band
# (0.05) drops tree boxes lying across a seam; 0.02 wins most of them back.
INFERENCE_DEFAULTS: dict[str, Any] = {
    "confidence_threshold": 0.175,
    "window_overlap": 0.125,
    "group_merge": "overlap",
    "edge_band": 0.02,
}
# The item's `inference.*` keys: the only ones a caller can set.
USER_INFERENCE_KEYS = ("confidence_threshold", "window_overlap", "edge_band")
# The base release's windows, in metres. Validation, threshold tuning and evaluate_model run on them, and a fine-tune's
# model file carries them. fAIr doesn't take the threshold from that file: it sends the one in the model's item, 0.175
# or the value `tune_postprocess` kept.
WINDOWS_M = {"window_m": 60.0, "group_window_m": 120.0}


def predict(
    session: Any, input_images: dict[str, str], params: dict[str, Any], bbox: list[float] | None = None
) -> dict[str, Any]:
    """`fair_trees.serve.predict_session` over the chip mosaic, its features renamed by `postprocess`.

    A caller sets only the `USER_INFERENCE_KEYS`, over `INFERENCE_DEFAULTS`; None and "" count as unset, 0 does not.
    Other keys are dropped, so live serving decodes and merges as evaluate_model scored (the CI smoke test sends
    `iou_threshold`, which the library would otherwise apply when merging boxes across windows). The library's
    `parse_inference_params` refuses a value out of its range.

    The windows come from the model's metadata, and the caller's threshold (0.175 without one) serves both classes in
    place of the thresholds the model carries. `bbox` ([west, south, east, north] in EPSG:4326, what live serving
    sends) keeps the features whose box centre lies in it: the downloaded tiles reach past the requested area.
    """
    from fair_trees.serve import predict_session

    given = params or {}
    merged = {
        **INFERENCE_DEFAULTS,
        **{key: given[key] for key in USER_INFERENCE_KEYS if given.get(key) not in (None, "")},
    }
    chips = resolve_directory(input_images[IMAGE_INPUT])
    return postprocess(predict_session(session, chips, merged, bbox=bbox))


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
