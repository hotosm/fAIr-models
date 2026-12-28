"""Disjoint regions from reviewed coverage. Keep individual polygons for evaluation."""

import numpy as np
from rasterio.features import rasterize
from scipy.ndimage import binary_dilation, distance_transform_cdt
from shapely.geometry import shape

from .reviewed import require


def assign(row, grid, rgb, y):
    def burn(g):
        return rasterize([(g, 1)], out_shape=(256, 256), transform=grid, dtype="uint8").astype(bool)

    objects = {w["id"]: w for w in row["windows"]}
    known = np.zeros_like(y, dtype=bool)
    units = []
    truth = []
    ids = []
    for s in sorted(row["supports"], key=lambda i: i["id"]):
        area = burn(s["geometry"])
        require(
            int(area.sum()) == s["count"] > 0 and not (known & area).any() and not (y[area] == 255).any(),
            "support drift",
        )
        known |= area
        members = sorted(s["members"])
        if not members:
            require(objects[s["id"]]["kind"] == "confuser" and (y[area] == 0).all(), "negative support")
            ids.append(s["id"])
            units.append(("confuser", area))
            continue
        hits = []
        for key in members:
            g = objects[key]["geometry"]
            t = shape(g)
            hit = burn(g)
            require(
                objects[key]["kind"] == "tent"
                and hit.any()
                and not (hit & ~area).any()
                and t.is_valid
                and shape(s["geometry"]).contains(t)
                and shape(s["geometry"]).boundary.disjoint(t)
                and not hit[[0, -1]].any()
                and not hit[:, [0, -1]].any()
                and not (binary_dilation(hit, np.ones((3, 3))) & (y == 255)).any(),
                "incomplete instance",
            )
            hits.append(hit)
            ids.append(key)
            truth.append(t)
        require(np.array_equal(np.sum(hits, axis=0), (y == 1) & area), "identity or overlap")
        nearest = np.stack([distance_transform_cdt(~hit, metric="chessboard") for hit in hits]).argmin(0)
        for j, hit in enumerate(hits):
            pixels = area & (nearest == j)
            require((y[pixels] == 0).any() and (pixels[hit]).all(), "context missing")
            units.append(("tent", pixels))
    require(set(ids) == set(objects) and len(ids) == len(objects) == len(row["windows"]), "group identity")
    require(
        np.array_equal(known, y != 255) and sum(int(region.sum()) for _, region in units) == int(known.sum()),
        "coverage",
    )
    return dict(uniform_regions=True, site=row["site"], windows=units, truth=truth, grid=grid, epsg=4326, y=y, rgb=rgb)
