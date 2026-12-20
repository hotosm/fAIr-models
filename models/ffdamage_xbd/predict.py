"""ffdamage-xbd serving: predict, preprocess and postprocess without ZenML or mlflow (live serving imports this module
alone). The model logic is in the pinned `ffdamage` package; heavy imports stay inside functions."""

import json
from pathlib import Path
from typing import Any

from fair.stac.inputs import IMAGE_INPUT
from fair.utils.data import resolve_directory

MODEL_NAME = "ffdamage-xbd"
CHIP_SUFFIXES = {".tif", ".tiff"}
FRAME_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
# Raw (non-georeferenced) images, e.g. drone frames: the image directory holds `images.json` =
# {file name: {"gsd_m": native m/px, optional "split": "train" | "val", optional "corners": [[lon, lat] x 4] of pixel
# corners (0,0), (W,0), (W,H), (0,H)}}; labels are polygons in native pixel coordinates with property "image".
FRAMES_FILE = "images.json"
CLASS_UNDAMAGED, CLASS_DAMAGED = 1, 2
DEFAULT_GSD_M = 0.5
DEFAULT_MEAN = (0.485, 0.456, 0.406)
GSD_METADATA_KEY = "ffdamage_gsd_m"
DEFAULT_INFERENCE_PARAMS: dict[str, Any] = {
    "confidence_threshold": 0.306,
    "damage_threshold": 0.5,
    "window": 1024,
    "overlap": 128,
    "damage_weight": 0.0,
    "saddle_threshold": None,  # None: DRONE_SADDLE_THRESHOLD at drone resolution, else off
    "saddle_radius_cells": 8.0,
}
# At drone resolution a large roof can give several points: merge those the confidence map joins without a dip.
DRONE_GSD_M = 0.2
DRONE_SADDLE_THRESHOLD = 0.5


def saddle_threshold(params: dict[str, Any]) -> float:
    value = params.get("saddle_threshold")
    if value is not None:
        return float(value)
    return DRONE_SADDLE_THRESHOLD if float(params.get("gsd_m", DEFAULT_GSD_M)) <= DRONE_GSD_M else 0.0


def model_meta(params: dict[str, Any]) -> dict[str, Any]:
    return {
        "gsd_m": float(params.get("gsd_m", DEFAULT_GSD_M)),
        "mean": list(DEFAULT_MEAN),
        "stride": 8,
        "source_run": MODEL_NAME,
    }


def resolve_inputs(href: str) -> tuple[Path, dict[str, Any] | None]:
    """(local image directory, frames metadata or None). With `images.json` next to the images the inputs are raw
    frames (any of FRAME_SUFFIXES); otherwise georeferenced GeoTIFF chips."""
    try:
        meta_dir = resolve_directory(href, FRAMES_FILE)
    except FileNotFoundError:
        meta_dir = None
    if meta_dir is not None and (meta_dir / FRAMES_FILE).is_file():
        root = resolve_directory(href, "*")
        return root, json.loads((root / FRAMES_FILE).read_text())
    return resolve_directory(href, "*.tif*"), None


def chip_paths(chips_dir: Path, frames: dict[str, Any] | None = None) -> list[Path]:
    suffixes = FRAME_SUFFIXES if frames is not None else CHIP_SUFFIXES
    return sorted(p for p in chips_dir.iterdir() if p.suffix.lower() in suffixes)


def session_gsd(session: Any) -> float:
    """Model GSD stored in the ONNX metadata by `export_onnx` (local models fine-tuned at another `gsd_m`)."""
    try:
        return float(session.get_modelmeta().custom_metadata_map.get(GSD_METADATA_KEY, DEFAULT_GSD_M))
    except (AttributeError, TypeError, ValueError):
        return DEFAULT_GSD_M


def predict(session: Any, input_images: dict[str, str], params: dict[str, Any]) -> dict[str, Any]:
    """ffdamage predict_geotiffs / predict_frames in the fAIr schema: one Point per building with `class`,
    `confidence` and `p_damaged` (raw frames also `image`, `px`, `py`)."""
    from ffdamage.serve import predict_frames, predict_geotiffs

    p = {**DEFAULT_INFERENCE_PARAMS, **(params or {})}
    chips_dir, frames = resolve_inputs(input_images[IMAGE_INPUT])
    chips = chip_paths(chips_dir, frames)
    if not chips:
        raise FileNotFoundError(f"no input images found at {input_images[IMAGE_INPUT]}")
    if "gsd_m" not in p:
        p["gsd_m"] = session_gsd(session)
    meta = {**model_meta(p), "score_threshold": float(p["confidence_threshold"])}
    run_params = {
        "score_threshold": float(p["confidence_threshold"]),
        "damage_threshold": float(p["damage_threshold"]),
        "window": int(p["window"]),
        "overlap": int(p["overlap"]),
        "saddle_threshold": saddle_threshold(p),
        "saddle_radius_cells": float(p["saddle_radius_cells"]),
        "damage_weight": float(p["damage_weight"]),
    }
    if frames is not None:
        if float(p.get("input_gsd_m") or 0) > 0:
            run_params["input_gsd_m"] = float(p["input_gsd_m"])
        collection = predict_frames(session, [str(c) for c in chips], meta, run_params, frames)
    else:
        collection = predict_geotiffs(session, [str(c) for c in chips], meta, run_params)
    for feature in collection["features"]:
        props = feature["properties"]
        value = CLASS_DAMAGED if props["damaged"] else CLASS_UNDAMAGED
        feature["properties"] = {
            "class": value,
            "confidence": props["score"],
            "p_damaged": props["p_damaged"],
            **{k: props[k] for k in ("image", "px", "py") if k in props},
        }
    return collection


def preprocess(image_path: Any, params: dict[str, Any] | None = None) -> Any:
    """Chip -> float32 (1, 3, H, W) in [0, 1] at the model GSD; normalisation is inside the ONNX graph."""
    import numpy as np
    from ffdamage.geo import gsd_of, read_tile, resample_to_gsd

    img, transform, crs = read_tile(image_path)
    dst = float((params or {}).get("gsd_m", DEFAULT_GSD_M))
    img, _ = resample_to_gsd(img, transform, gsd_of(transform, crs, img.shape[:2]), dst)
    return (img.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]


def postprocess(raw_output: Any, params: dict[str, Any] | None = None) -> Any:
    """ONNX outputs `(heat, offset, damage)` of one window -> points in window pixels (px, py, score, p_damaged)."""
    import numpy as np
    from ffdamage.decode import decode_points

    p = {**DEFAULT_INFERENCE_PARAMS, **(params or {})}
    heat, offset, damage = (np.asarray(a)[0] for a in raw_output[:3])
    return decode_points(
        heat,
        offset,
        damage,
        score_threshold=float(p["confidence_threshold"]),
        saddle_threshold=saddle_threshold(p),
        saddle_radius_cells=float(p["saddle_radius_cells"]),
        damage_weight=float(p["damage_weight"]),
    )
