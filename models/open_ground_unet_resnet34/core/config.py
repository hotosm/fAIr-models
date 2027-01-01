import json
from pathlib import Path

SCHEMA = json.loads(Path(__file__).with_name("schema.json").read_text(encoding="utf-8"))
CLASS_NAMES = SCHEMA["class_names"]
NUM_CLASSES = len(CLASS_NAMES)
IGNORE = 255
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
TRAINING_DEFAULTS = {
    "epochs": 30,
    "batch_size": 1,
    "learning_rate": 5e-5,
    "val_ratio": 0.2,
    "test_ratio": 0.1,
    "split_seed": 42,
    "samples_per_epoch": 0,
}
INFERENCE_DEFAULTS = {
    "confidence_threshold": 0.0,
    "review_confidence_threshold": 0.0,
    "min_area_m2": 420.0,
    "review_min_area_m2": 420.0,
    "simplify_tolerance_m": 0.16,
    "min_width_m": 15.0,
    "connection_width_m": 0.0,
    "finalize_output": 1,
}


def settings(values, defaults):
    if defaults is INFERENCE_DEFAULTS:
        # fAIr also sends detection controls; raster classes need neither NMS nor class-index filtering.
        values = {key: value for key, value in values.items() if key not in {"iou_threshold", "min_class_value"}}
    unknown = set(values) - set(defaults)
    if unknown:
        raise ValueError(f"Unknown parameters: {sorted(unknown)}")
    result = defaults | values
    for key in ("confidence_threshold", "min_area_m2"):
        review = "review_" + key
        if key in values and review in defaults and review not in values:
            result[review] = values[key]
    for key, value in result.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{key} must be numeric")
        if not float("-inf") < value < float("inf"):
            raise ValueError(f"{key} must be finite")
        if key in ("epochs", "batch_size", "samples_per_epoch", "split_seed"):
            if not isinstance(value, int) or value < (0 if key in ("split_seed", "samples_per_epoch") else 1):
                raise ValueError(f"Invalid {key}: {value}")
        elif "threshold" in key and not 0 <= value <= 1:
            raise ValueError(f"{key} must be between 0 and 1")
        elif key in ("val_ratio", "test_ratio") and not 0 < value < 1:
            raise ValueError(f"{key} must be between 0 and 1, excluding endpoints")
        elif key == "learning_rate" and not 0 < value <= 1:
            raise ValueError("learning_rate must be in (0, 1]")
        elif key == "finalize_output" and value not in (0, 1):
            raise ValueError("finalize_output must be 0 (batch) or 1 (complete area)")
        elif ("area" in key or key in ("simplify_tolerance_m", "min_width_m", "connection_width_m")) and value < 0:
            raise ValueError(f"{key} cannot be negative")
    if "test_ratio" in result and result["val_ratio"] + result["test_ratio"] >= 1:
        raise ValueError("Validation and test ratios must leave a training split")
    return result
