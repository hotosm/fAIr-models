"""The training targets of a chip, as v1.1-a was trained with: 4 uint8 maps from the exact distance of each pixel centre
to the building outlines.

    interior  1 inside a building, at least `interior_margin` px from the outline, and not on the perimeter (< 1)
    perimeter 1 on the outline, falling linearly to 0 at `border_radius` px from it, on both sides
    vector    the unit vector from each building pixel towards its building's pixel farthest from the outline,
              stored as (v + 1) / 2; 0.5 outside buildings

A building cut by the image's edge does not really end there, so the part of its outline along the edge does not
count.
"""

from collections.abc import Sequence

import numpy as np
import shapely
from shapely.geometry.base import BaseGeometry

EPS_PX = 1e-3  # an outline segment within this of the image's edge is the edge, not an outline
RING_MARGIN = 2  # px around a building's box that are computed; a larger margin changes nothing with border_radius 1


def targets(
    polygons: Sequence[BaseGeometry], size: int, border_radius: float = 1.0, interior_margin: float = 0.5
) -> np.ndarray:
    """The target maps (4, size, size) uint8 of buildings in pixels of the size x size map (x right, y down). The
    defaults are v1.1-a's, in px of its 256 px maps."""
    sides = np.array([[0, 0, size, 0], [size, 0, size, size], [size, size, 0, size], [0, size, 0, 0]], np.float64)
    edge = shapely.MultiLineString(list(sides.reshape(-1, 2, 2))).buffer(EPS_PX)
    interior = np.zeros((size, size), np.float32)
    border = np.zeros((size, size), np.float32)
    depth = np.zeros((size, size), np.float32)  # how deep the pixel is in the building its vector belongs to
    vector = np.zeros((2, size, size), np.float32)
    for building in _filled_polygons(polygons):
        ring = shapely.get_coordinates(building.exterior)
        (x_lo, y_lo), (x_hi, y_hi) = ring.min(0), ring.max(0)
        cols = slice(max(int(x_lo) - RING_MARGIN, 0), min(int(x_hi) + RING_MARGIN + 1, size))
        rows = slice(max(int(y_lo) - RING_MARGIN, 0), min(int(y_hi) + RING_MARGIN + 1, size))
        if cols.start >= cols.stop or rows.start >= rows.stop:
            continue
        window = rows, cols
        xs, ys = np.meshgrid(np.arange(cols.start, cols.stop) + 0.5, np.arange(rows.start, rows.stop) + 0.5)
        shapely.prepare(building)
        inside = shapely.contains_xy(building, xs.ravel(), ys.ravel())
        distance = _distance(xs.ravel(), ys.ravel(), _segments(building.exterior.difference(edge)))
        border[window] = np.maximum(border[window], np.clip(1 - distance / border_radius, 0, 1).reshape(xs.shape))
        interior[window] = np.maximum(interior[window], (inside & (distance >= interior_margin)).reshape(xs.shape))
        _point_to_centre(depth, vector, window, xs, ys, inside, distance)
    interior *= border < 1
    maps = np.stack([interior, border, (vector[0] + 1) / 2, (vector[1] + 1) / 2])
    return np.rint(maps * 255).astype(np.uint8)


def _filled_polygons(geometries: Sequence[BaseGeometry]) -> list[shapely.Polygon]:
    """The polygons of the geometries without holes, invalid ones mended with buffer(0). Non-polygon or empty parts are
    left out."""
    found = np.array(list(geometries), dtype=object)
    if not len(found):
        return []
    invalid = ~shapely.is_valid(found)
    found[invalid] = shapely.buffer(found[invalid], 0)
    parts = shapely.get_parts(found)
    keep = (shapely.get_type_id(parts) == shapely.GeometryType.POLYGON) & ~shapely.is_empty(parts)
    parts = parts[keep & (shapely.area(parts) > 0)]
    return list(shapely.polygons(shapely.get_exterior_ring(parts)))


def _segments(lines: BaseGeometry) -> np.ndarray:
    """(K, 4) the segments [x0, y0, x1, y1] of a (multi)line string."""
    coords, index = shapely.get_coordinates(shapely.get_parts(lines), return_index=True)
    same = index[:-1] == index[1:]
    return np.concatenate([coords[:-1][same], coords[1:][same]], 1)


def _distance(x: np.ndarray, y: np.ndarray, segments: np.ndarray) -> np.ndarray:
    """Each point's distance to the nearest segment (inf without any), with GEOS's point-to-segment formula."""
    best = np.full(len(x), np.inf)
    step = max(1, (1 << 18) // max(len(x), 1))  # segments at a time, a few MB for a large building
    px, py = x[:, None], y[:, None]
    for first in range(0, len(segments), step):
        ax, ay, bx, by = (segments[first : first + step, k][None] for k in range(4))
        ex, ey = bx - ax, by - ay
        length2 = ex * ex + ey * ey
        to_a = np.sqrt((px - ax) * (px - ax) + (py - ay) * (py - ay))
        to_b = np.sqrt((px - bx) * (px - bx) + (py - by) * (py - by))
        with np.errstate(divide="ignore", invalid="ignore"):
            along = ((px - ax) * ex + (py - ay) * ey) / length2
            across = np.abs(((ay - py) * ex - (ax - px) * ey) / length2) * np.sqrt(length2)
        distance = np.where((length2 == 0) | (along <= 0), to_a, np.where(along >= 1, to_b, across))
        best = np.minimum(best, distance.min(1))
    return best


def _point_to_centre(
    depth: np.ndarray,
    vector: np.ndarray,
    window: tuple[slice, slice],
    xs: np.ndarray,
    ys: np.ndarray,
    inside: np.ndarray,
    distance: np.ndarray,
) -> None:
    """Write the vector towards this building's farthest-from-outline pixel where the pixel is deeper in it than in any
    building before (the centre of a cut building leans towards the cut)."""
    dist = distance.reshape(xs.shape).astype(np.float32)
    inner = inside.reshape(xs.shape) & np.isfinite(dist)
    if not inner.any() or (peak := dist[inner].max()) <= 0:
        return
    relative_depth = np.where(inner, dist / peak, 0).astype(np.float32)
    take = relative_depth > depth[window]
    depth[window] = np.where(take, relative_depth, depth[window])
    far = np.argmax(np.where(inner, dist, -1))
    dx, dy = xs.reshape(-1)[far] - xs, ys.reshape(-1)[far] - ys
    norm = np.hypot(dx, dy)
    norm[norm == 0] = 1
    write = take & inner
    vector[0][window] = np.where(write, dx / norm, vector[0][window])
    vector[1][window] = np.where(write, dy / norm, vector[1][window])
