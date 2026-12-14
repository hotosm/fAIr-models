"""Prediction for the waste grid model. Serving imports this module, so it imports nothing from ZenML."""

import shutil
from typing import Any

from fair.stac.inputs import IMAGE_INPUT

from .grid import build_grid_gdf, build_mosaic, pick_utm_crs, read_cell_array_from_mosaic

MODEL_INPUT_SIZE = 128
CELL_SIZE_M = 5.0
CLASS_NAMES = ("background", "waste")
# 15.9 ms per cell on 2 CPUs (CI step "Benchmark inference image"): about 190 s, leaving time for tile download.
MAX_CELLS = 12_000


def preprocess(image_path: Any, chip_size: int = MODEL_INPUT_SIZE) -> Any:
    import numpy as np
    import rasterio
    import torch
    import torch.nn.functional as F

    with rasterio.open(image_path) as src:
        arr = src.read([1, 2, 3]).astype(np.float32) / 255.0
    tensor = torch.from_numpy(arr).unsqueeze(0)
    if tensor.shape[-2:] != (chip_size, chip_size):
        tensor = F.interpolate(tensor, size=(chip_size, chip_size), mode="bilinear", align_corners=False)
    return tensor


def postprocess(output: Any) -> list[dict[str, Any]]:
    import numpy as np

    probs = np.atleast_2d(np.asarray(output))
    class_ids = probs.argmax(axis=1)
    return [{"class": int(cls), "confidence": round(float(probs[i, int(cls)]), 4)} for i, cls in enumerate(class_ids)]


def predict(
    session: Any, input_images: dict[str, str], params: dict[str, Any], bbox: list[float] | None = None
) -> dict[str, Any]:
    import numpy as np
    import rasterio
    from PIL import Image
    from pyproj import Transformer
    from shapely.geometry import box, mapping
    from shapely.ops import transform as shapely_transform

    from fair.utils.data import resolve_directory

    if "confidence_threshold" not in params:
        raise ValueError("predict requires a 'confidence_threshold' parameter")
    confidence_threshold = float(params["confidence_threshold"])
    cell_size_m = float(params.get("cell_size_m", CELL_SIZE_M))
    input_name = session.get_inputs()[0].name
    waste_idx = CLASS_NAMES.index("waste")

    input_path = resolve_directory(input_images[IMAGE_INPUT])
    chip_paths = (
        [input_path]
        if input_path.is_file()
        else sorted(p for pat in ("*.tif", "*.tiff") for p in input_path.rglob(pat))
    )
    if not chip_paths:
        msg = f"No georeferenced (.tif/.tiff) chips found in {input_path}"
        raise FileNotFoundError(msg)

    mosaic_path = build_mosaic(chip_paths)
    features: list[dict[str, Any]] = []
    try:
        with rasterio.open(mosaic_path) as mosaic:
            mosaic_crs = mosaic.crs
            bounds = mosaic.bounds
            nodata = mosaic.nodata

            centroid_lon = (bounds.left + bounds.right) / 2
            centroid_lat = (bounds.bottom + bounds.top) / 2
            target_crs = pick_utm_crs(centroid_lon, centroid_lat) if mosaic_crs.is_geographic else mosaic_crs

            to_proj = Transformer.from_crs(mosaic_crs, target_crs, always_xy=True)
            xs = [bounds.left, bounds.left, bounds.right, bounds.right]
            ys = [bounds.bottom, bounds.top, bounds.bottom, bounds.top]
            px, py = to_proj.transform(xs, ys)
            bounds_proj = (min(px), min(py), max(px), max(py))

            grid = build_grid_gdf(bounds_proj, cell_size_m, target_crs)
            if bbox is not None:
                to_target = Transformer.from_crs("EPSG:4326", target_crs, always_xy=True)
                west, south, east, north = (float(v) for v in bbox)
                x0, y0 = to_target.transform(west, south)
                x1, y1 = to_target.transform(east, north)
                aoi = box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
                grid = grid[grid.intersects(aoi)]
            if len(grid) > MAX_CELLS:
                max_area_km2 = MAX_CELLS * cell_size_m**2 / 1e6
                msg = (
                    f"The area has {len(grid)} grid cells of {cell_size_m:g} m; the limit is {MAX_CELLS} cells, "
                    f"about {max_area_km2:.2f} km2 at this cell size. Select a smaller area."
                )
                raise ValueError(msg)
            utm_to_mosaic = Transformer.from_crs(target_crs, mosaic_crs, always_xy=True)
            to_wgs84 = Transformer.from_crs(target_crs, "EPSG:4326", always_xy=True)

            cell_ids = grid.index
            if params.get("show_progress"):
                from tqdm.auto import tqdm

                cell_ids = tqdm(cell_ids, desc="Predicting cells", unit="cell")
            for idx in cell_ids:
                cell_geom = grid.loc[idx, "geometry"]
                arr = read_cell_array_from_mosaic(mosaic, cell_geom, utm_to_mosaic, nodata)
                if arr is None or arr.size == 0:
                    continue

                rgb = np.ascontiguousarray(np.transpose(arr, (1, 2, 0)))
                resized = Image.fromarray(rgb, mode="RGB").resize(
                    (MODEL_INPUT_SIZE, MODEL_INPUT_SIZE), Image.Resampling.BILINEAR
                )
                batch = np.asarray(resized).transpose(2, 0, 1)[np.newaxis, ...].astype(np.float32) / 255.0

                probs = np.asarray(session.run(None, {input_name: batch})[0]).reshape(-1)
                waste_confidence = float(probs[waste_idx])
                if waste_confidence < confidence_threshold:
                    continue

                geom_wgs84 = shapely_transform(lambda x, y, _z=None: to_wgs84.transform(x, y), cell_geom)
                features.append(
                    {
                        "type": "Feature",
                        "properties": {"class": 1, "confidence": round(waste_confidence, 4)},
                        "geometry": mapping(geom_wgs84),
                    }
                )
    finally:
        shutil.rmtree(mosaic_path.parent)
    return {"type": "FeatureCollection", "features": features}
