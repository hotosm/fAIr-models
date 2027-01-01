"""ONNX inference, independent of torch and training infrastructure."""

from pathlib import Path

import numpy as np
import rasterio
from rasterio.features import geometry_mask, shapes
from rasterio.warp import transform_geom

MEAN = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
STD = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]


def preprocess(image_path):
    with rasterio.open(image_path) as f:
        rgb = f.read()
    if rgb.shape != (3, 256, 256) or rgb.dtype != np.uint8:
        raise ValueError("Expected 256x256 three-band uint8 RGB")
    return ((rgb.astype(np.float32) / 255 - MEAN) / STD)[None]


def postprocess(raw_output):
    z = np.asarray(raw_output)
    if z.ndim != 4 or z.shape[1] != 2 or not np.isfinite(z).all():
        raise ValueError("Invalid logits")
    return z.argmax(1).astype(np.uint8)


def _prediction(session, path, threshold=0.5):
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be in [0,1]")
    z = session.run(None, {session.get_inputs()[0].name: preprocess(path)})[0]
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite logits")
    logits = z
    z = z - z.max(1, keepdims=True)
    p = np.exp(z)
    p = (p[:, 1] / p.sum(1))[0]
    mask = postprocess(logits)[0] if threshold == 0.5 else (p > threshold).astype(np.uint8)
    return mask, p


def water_mask(session, path, threshold=0.5):
    return _prediction(session, path, threshold)[0]


def predict(session, input_images, params):
    """Return WGS84 polygons, one per connected water region per chip."""
    threshold = float(params.get("confidence_threshold", 0.5))
    features = []
    for path in sorted(Path(input_images["image"]).glob("*.tif")):
        mask, prob = _prediction(session, path, threshold)
        with rasterio.open(path) as src:
            if src.crs is None:
                raise ValueError(f"Missing CRS: {path}")
            valid = (src.read_masks() > 0).all(0)
            for geom, val in shapes(mask, mask=(mask == 1) & valid, transform=src.transform):
                if val == 1:
                    region = (
                        geometry_mask(
                            [geom],
                            out_shape=mask.shape,
                            transform=src.transform,
                            invert=True,
                        )
                        & valid
                        & (mask == 1)
                    )
                    features.append(
                        {
                            "type": "Feature",
                            "geometry": transform_geom(src.crs, "EPSG:4326", geom),
                            "properties": {
                                "class": 1,
                                "confidence": float(prob[region].mean()),
                            },
                        }
                    )
    return {"type": "FeatureCollection", "features": features}
