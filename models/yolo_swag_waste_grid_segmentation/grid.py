"""UTM grid cells over a chip mosaic, shared by training and prediction. Imports nothing from ZenML."""

import tempfile
from pathlib import Path
from typing import Any


def pick_utm_crs(lon: float, lat: float) -> Any:
    import geopandas as gpd

    gdf = gpd.GeoSeries(gpd.points_from_xy([lon], [lat]), crs="EPSG:4326")
    return gdf.estimate_utm_crs()


def build_mosaic(chip_paths: list[Path]) -> Path:
    import rasterio
    from rasterio.merge import merge

    out_dir = Path(tempfile.mkdtemp(prefix="yolo_cls_mosaic_"))
    out_path = out_dir / "mosaic.tif"

    with rasterio.open(chip_paths[0]) as ref:
        profile = ref.profile

    merge(
        [str(p) for p in chip_paths],
        indexes=[1, 2, 3],
        dst_path=str(out_path),
        dst_kwds={
            **profile,
            "driver": "GTiff",
            "tiled": True,
            "blockxsize": 512,
            "blockysize": 512,
            "compress": "deflate",
            "photometric": "rgb",
        },
        mem_limit=512,
    )
    return out_path


def build_grid_gdf(bounds_proj, cell_size: float, crs) -> Any:
    import math

    import geopandas as gpd
    from shapely.geometry import box

    minx, miny, maxx, maxy = bounds_proj
    cols = max(1, math.ceil((maxx - minx) / cell_size))
    rows = max(1, math.ceil((maxy - miny) / cell_size))

    cells = []
    cell_id = 0
    for r in range(rows):
        for c in range(cols):
            x = minx + c * cell_size
            y = miny + r * cell_size
            cells.append({"cell_id": cell_id, "geometry": box(x, y, x + cell_size, y + cell_size)})
            cell_id += 1
    return gpd.GeoDataFrame(cells, crs=crs)


def read_cell_array_from_mosaic(mosaic_ds, cell_geom, utm_to_mosaic, nodata) -> Any:
    from rasterio.windows import from_bounds

    minx, miny, maxx, maxy = cell_geom.bounds
    xs = [minx, minx, maxx, maxx]
    ys = [miny, maxy, miny, maxy]
    lons, lats = utm_to_mosaic.transform(xs, ys)
    west, east = min(lons), max(lons)
    south, north = min(lats), max(lats)

    window = from_bounds(west, south, east, north, transform=mosaic_ds.transform)

    arr = mosaic_ds.read(
        [1, 2, 3],
        window=window,
        boundless=True,
        fill_value=0,
        out_dtype="uint8",
    )
    if arr.size == 0:
        return None

    if nodata is not None:
        mask = (arr == nodata).all(axis=0)
        if mask.mean() > 0.8:  # drop cells that are more than 80% nodata
            return None
    return arr
