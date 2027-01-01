"""Local file inference: GeoTIFF masks and WGS84 GeoJSON polygons."""

import argparse
import json
from pathlib import Path

import onnxruntime as ort
import rasterio

from .predict import predict, water_mask


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "masks").mkdir(exist_ok=True)
    session = ort.InferenceSession(a.model, providers=["CPUExecutionProvider"])
    files = sorted(a.images.glob("*.tif"))
    if not files:
        raise ValueError("No TIFF chips")
    for f in files:
        mask = water_mask(session, f)
        with rasterio.open(f) as src:
            valid = (src.read_masks() > 0).all(0)
            profile = src.profile.copy()
        mask[~valid] = 255
        profile.update(
            count=1,
            dtype="uint8",
            nodata=255,
            compress="deflate",
            photometric="MINISBLACK",
        )
        with rasterio.open(a.out / "masks" / f.name, "w", **profile) as dst:
            dst.write(mask, 1)
    geo = predict(session, {"image": str(a.images)}, {})
    (a.out / "water.geojson").write_text(json.dumps(geo))


if __name__ == "__main__":
    main()
