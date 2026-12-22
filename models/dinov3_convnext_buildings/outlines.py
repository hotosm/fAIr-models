"""The model's maps -> buildings: instances by following the vectors to the building centres, then their outlines.

The instances are found exactly as in the published v1.1-a. That includes how the building pixels are taken from the
interior and perimeter maps, and the keep rule for small instances. The outlines come in one of three modes
(`OUTLINES`, see `regular`):

- `regular` (the default): regular outlines (squared walls, round huts, no overlaps) in one pass.
- `regular-fill`: the same, with the dented corners completed in a second pass. This takes over twice as long, and is
  the mode v1.1-a's polygons were published with.
- `pixel`: the pixel outlines, simplified by one pixel (Douglas-Peucker). The fastest.

Coordinates are pixels of the maps, x right, y down. Lengths and areas are in pixels of the maps.
"""

from dataclasses import replace

import cv2
import numpy as np
import shapely
import shapely.affinity
from affine import Affine
from scipy.ndimage import find_objects
from shapely.geometry import MultiPolygon, Polygon

from . import regular

KEEP_FEATURES = ("ring", "max", "mean", "vector", "perimeter")  # the columns of piece_features, and of keep_weights
OUTLINES: dict[str, regular.Settings | None] = {  # the outline modes: their regular settings, None for pixel outlines
    "regular-fill": regular.DEFAULT,
    "regular": replace(regular.DEFAULT, fill_share=0.0, step_area=0.05),
    "pixel": None,
}
PIXEL_SIMPLIFY_PX = 1.0  # Douglas-Peucker of the pixel outlines: removes their staircase
MIN_HOLE_PX = 120.0  # px² (about 2.7 m2 at the equator): smaller holes are gaps in the interior map, not courtyards
PRECISION_PX = 1e-3  # grid of the regular outlines: sub-pixel vertices that nearly touch can't make them invalid


def instance_map(
    maps: np.ndarray,
    *,
    confidence_threshold: float,
    border_threshold: float,
    flow_steps: int,
    flow_min_px: int,
    min_area_px: int,
    keep_max_area_px: int,
    keep_bias: float,
    keep_weights: tuple[float, ...],
) -> np.ndarray:
    """uint8 maps (4, H, W) -> int32 instance ids (H, W), 0 = background.

    The maps are interior, perimeter, vector x and vector y, each stored as value * 255. The vectors are stored as
    (v + 1) / 2. The parameters are those of `post.Settings` (see `Settings.flow`).

    A building pixel is one whose interior probability is above `confidence_threshold`, or whose perimeter probability
    is above `border_threshold` within 2 px of such a pixel. Each building pixel takes `flow_steps` unit steps along
    the vectors. Wherever at least `flow_min_px` paths end within a 5x5 px box, there is a building centre. A watershed
    from the centres gives the instances.

    Instances under `min_area_px` are dropped. Those up to `keep_max_area_px` are kept only if
    `keep_bias + keep_weights . piece_features >= 0`, a logistic regression. With `keep_max_area_px` 0 they are all
    kept."""
    prob = maps.astype(np.float32) / np.float32(255)
    _, h, w = prob.shape
    out = np.zeros((h, w), np.int32)
    core = prob[0] > confidence_threshold
    near = cv2.dilate(core.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    footprint = core | ((prob[1] > border_threshold) & near)
    ys, xs = np.nonzero(footprint)
    if not len(ys):
        return out
    d = prob[2:4] * 2 - 1
    norm = np.maximum(np.hypot(d[0], d[1]), np.float32(1e-6))
    step = ((d[0] + 1j * d[1]) / norm).astype(np.complex64).ravel()  # x + iy: one gather per step

    def at(z: np.ndarray) -> np.ndarray:  # the pixel a position x + iy falls in, as a flat index
        y, x = np.rint(z.imag), np.rint(z.real)
        return np.clip(y, 0, h - 1).astype(np.intp) * w + np.clip(x, 0, w - 1).astype(np.intp)

    p = (xs + 1j * ys).astype(np.complex64)
    for _ in range(flow_steps):
        p += step.take(at(p))
    ey, ex = np.divmod(at(p), w)
    ended = footprint[ey, ex]  # a path that ends outside the footprint got stuck: no evidence of a centre
    ends = np.zeros((h, w), np.float32)
    np.add.at(ends, (ey[ended], ex[ended]), 1)
    n, centres = cv2.connectedComponents(
        (cv2.boxFilter(ends, -1, (5, 5), normalize=False) >= flow_min_px).astype(np.uint8)
    )
    if n <= 1:
        return out
    markers = np.ones((h, w), np.int32)  # 1 background, 0 unknown, 2.. a centre
    markers[ys, xs] = np.where(ended & (centres[ey, ex] > 0), centres[ey, ex] + 1, 0)
    gray = ((1 - np.clip(prob[0], 0, 1)) * 255).astype(np.uint8)
    cv2.watershed(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), markers)
    cross = cv2.dilate(markers.astype(np.float32), cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)))
    markers = np.where(markers == -1, cross.astype(np.int32), markers)  # the watershed lines join their neighbour
    out = np.where((markers >= 2) & footprint, markers - 1, 0)
    counts = np.bincount(out.ravel())
    keep = counts >= max(min_area_px, 1)
    keep[0] = False
    doubtful = np.nonzero(keep & (counts < keep_max_area_px))[0] if keep_max_area_px > 0 else np.array([], np.intp)
    if len(doubtful):
        features = piece_features(out, prob[0], prob[1], np.hypot(d[0], d[1]), doubtful)
        keep[doubtful] = keep_bias + features @ np.asarray(keep_weights[: len(KEEP_FEATURES)], np.float64) >= 0
    renumber = np.zeros(len(counts), np.int32)
    renumber[keep] = np.arange(1, int(keep.sum()) + 1)
    return renumber[out]


def piece_features(
    labels: np.ndarray, interior: np.ndarray, perimeter: np.ndarray, length: np.ndarray, ids: np.ndarray
) -> np.ndarray:
    """(len(ids), 5) features of the instances `ids`, in the order of KEEP_FEATURES.

    The columns are: the mean interior probability on the 8-connected 1 px ring just outside the instance (0 if there
    is no ring), the highest and the mean interior probability inside, the mean vector length inside, and the mean
    perimeter probability inside."""
    h, w = labels.shape
    boxes = find_objects(labels)
    out = np.zeros((len(ids), len(KEEP_FEATURES)))
    for row, i in enumerate(ids):
        ys, xs = boxes[i - 1]
        win = slice(max(ys.start - 1, 0), min(ys.stop + 1, h)), slice(max(xs.start - 1, 0), min(xs.stop + 1, w))
        me = labels[win] == i
        around = (cv2.dilate(me.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~me
        p = interior[win]
        out[row] = (
            p[around].mean() if around.any() else 0.0,
            p[me].max(),
            p[me].mean(),
            length[win][me].mean(),
            perimeter[win][me].mean(),
        )
    return out


def vectorise(
    labels: np.ndarray, score: np.ndarray, transform: Affine, mode: str = "regular", min_hole_px: float = MIN_HOLE_PX
) -> list[tuple[shapely.Geometry, float]]:
    """Instance ids (H, W) -> (polygon, mean `score` inside the instance) per building.

    `transform` maps the pixels to a CRS, and the polygons are in that CRS. The buildings are outlined in the
    `OUTLINES` mode `mode`, and holes under `min_hole_px` px² are filled. A building is one polygon: of an instance in
    several pieces, only the largest is kept (the others are specks or bits of a neighbour)."""
    if mode not in OUTLINES:
        raise ValueError(f"outlines must be one of {', '.join(OUTLINES)}, not {mode!r}")
    labels = np.asarray(labels, np.int32)
    n = int(labels.max(initial=0))
    if n <= 0:
        return []
    counts = np.bincount(labels.ravel(), minlength=n + 1)
    sums = np.bincount(labels.ravel(), weights=np.asarray(score, np.float64).ravel(), minlength=n + 1)
    settings = OUTLINES[mode]
    if settings is not None:
        found = [(k, shapely.set_precision(g, PRECISION_PX)) for k, g in regular.regular_outlines(labels, settings)]
    else:
        found = regular.pixel_outlines(labels, PIXEL_SIMPLIFY_PX)
    out = []
    for k, g in found:
        parts = [
            Polygon(p.exterior, [r for r in p.interiors if Polygon(r).area >= min_hole_px])
            for p in regular.polygons(g)
            if p.area > 0
        ]
        if not parts:
            continue
        g = shapely.affinity.affine_transform(MultiPolygon(parts), transform.to_shapely())
        if not g.is_valid:  # pieces of one building that touch or overlap after simplifying
            g = MultiPolygon(regular.polygons(shapely.make_valid(g)))
        if g.is_empty:
            continue
        out.append((max(g.geoms, key=lambda p: p.area), float(sums[k] / max(counts[k], 1))))
    return out
