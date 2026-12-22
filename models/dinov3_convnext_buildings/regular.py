"""Regular outlines for a label map: sub-pixel walls, simplified, with edges snapped square to each building's axis.
Round huts stay round. Built on OpenCV, rasterio and Shapely. These are the outlines hot-models v1.1-a was benchmarked
with.

1. Sub-pixel coverage. Each instance's indicator is blurred (`sigma`) and upsampled `up` times. Each sub-pixel goes to
   the instance with the highest value, or to the background if none is above 0.5. This gives an exact sub-pixel
   coverage in which touching neighbours share their walls. Pieces under `min_area` are dropped.
2. Round huts. An instance is round if its circularity is >= `round_circ` and its area divided by that of its minimum
   rotated rectangle is <= `round_rect`. It becomes a `round_n`-gon of the ellipse with its second moments if that
   ellipse has IoU >= `round_fit` with the outline. If the ellipse's minor / major axis is >= `round_aspect`, the circle
   of the same area is used instead. Round instances that fail the IoU test are squared like the rest.
3. Squaring. The rest are simplified together with `shapely.coverage_simplify(tolerance)`. Each polygon then gets an
   axis: that of its minimum rotated rectangle or that of its walls, whichever snap ends up nearer the polygon. Every
   edge within `snap_deg` of the axis or its perpendicular is made parallel to it. Diagonal corners are squared if they
   are short (`chamfer`) or straight cuts (`corner`), and the corners are re-intersected. A snap is not taken if it
   moves a corner more than `max_move` px, changes the area by more than 15%, or changes the shape by more than 30%.
   With `step_area`, a spike between two parallel walls becomes a square step (`square_steps`).
4. Overlaps are removed, round huts first, then larger buildings first.
5. Corner fill. Sometimes two perpendicular walls would meet at a right corner if continued, but the outline dents in
   between (a tree, a shadow). The corner is then completed, as follows:
   - Steps 1-4 run once, to find the outlines that are left alone: round huts, and outlines with `round_n` or more
     vertices.
   - Each other building's pixel outline (Douglas-Peucker, `fill_simplify`) is squared with and without the fill, and
     the difference is burnt into the background of the label map.
   - Steps 1-4 run again on that map.
   - The final outlines are filled once more (`refill_share`, `refill_area`), clipped by the other buildings.
   - Vertices that lie on the straight line between their neighbours are dropped.

   A fill replaces a run of at most FILL_RUN lines between the two walls and only adds area. Each wall may miss at most
   `fill_share` of its length, and the fill may add at most `fill_area` of the building. A clean two-wall step (an L
   shape) is kept as it is.

Lengths are in pixels of a 512 px tile's maps, about 0.15 m at z19. That is the grid of this model's maps (2 px per
image pixel), so the settings are used unchanged.
Coordinates are pixels, x right, y down.
"""

import math
from dataclasses import dataclass, field
from typing import Literal, cast

import cv2
import numpy as np
import shapely
from affine import Affine
from numpy.typing import NDArray
from rasterio.features import rasterize, shapes
from shapely.geometry import MultiPolygon, Polygon, shape
from shapely.geometry.base import BaseGeometry

Outline = tuple[int, BaseGeometry]  # (instance id, its (multi)polygon)
Floats = NDArray[np.float64]
Labels = NDArray[np.integer]
# a line of the snapped ring, in the axis' frame: ("H", y), ("V", x) or ("F", a, b) (free, through points a and b)
Wall = tuple[Literal["H"], float] | tuple[Literal["V"], float]
Free = tuple[Literal["F"], Floats, Floats]
Line = Wall | Free
Fill = tuple[float, float]  # (share, area): the corner fill's limits
FILL_RUN = 6  # lines between the two walls of a corner fill
FILL_TOL = 0.75  # px a corner fill's run may reach past the walls
COLLINEAR = 0.5  # px: a vertex this close to the line between its neighbours is dropped after the fill
SNAP_GRID = 1e-6  # px: precision of the snap-rounded overlay a corner fill is clipped with when GEOS's exact one fails


@dataclass(frozen=True)
class Settings:
    """How the outlines are made regular. Lengths are in pixels of the maps (a 512 px tile's maps, about 0.15 m at
    z19)."""

    sigma: float = 1.0  # blur of each instance before its sub-pixel outline is taken
    up: int = 4  # sub-pixels per pixel of that outline
    tolerance: float = 6.0  # of the coverage simplification (Visvalingam-Whyatt, so an area tolerance of tolerance²)
    snap_deg: float = 25.0  # edges within this of the building's axis or its perpendicular are made parallel to it
    chamfer: float = 6.0  # diagonal edges at a corner shorter than this are dropped (the corner squared)
    corner: float = 0.35  # so are longer straight cuts when the walls need lengthening by at most this share to meet
    max_move: float = 3.0  # a corner that would move further keeps its place
    round_circ: float = 0.85  # round huts: circularity at least this
    round_rect: float = 0.84  # and area / minimum rotated rectangle at most this (a disc 0.785, a box 1)
    round_fit: float = 0.9  # become their moments' ellipse if it has at least this IoU with the outline
    round_aspect: float = 0.8  # and a circle when its minor / major axis is at least this
    round_n: int = 16  # vertices of an ellipse
    min_area: float = 4.0  # px²: smaller pieces are dropped
    fill_share: float = 0.8  # corner fill: each completed wall misses at most this share of it (0: no corner fill)
    fill_area: float = 0.05  # and the completed corner adds at most this share of the building
    refill_share: float = 0.4  # the same on the final outlines
    refill_area: float = 0.05
    fill_simplify: float = 1.5  # Douglas-Peucker of the pixel outlines that the fill is burnt from
    fill_min_area: float = 40.0  # px²: smaller buildings get no fill
    step_area: float = 0.0  # spikes become square steps if that moves at most this share of the building (0: never)


DEFAULT = Settings()


@dataclass
class Memo:
    """Results the second pass of `regular_outlines` can reuse from the first.

    The corner fill changes only a few instances, so most pieces are traced from the same sub-pixels and simplified to
    the same polygon again. The caches are keyed by the input itself, so a hit is exactly what the work would give."""

    # the window's sub-pixels -> its pieces
    traced: dict[bytes, list[Polygon]] = field(default_factory=dict[bytes, list[Polygon]])
    # a simplified piece's WKB -> `snap`
    snapped: dict[bytes, BaseGeometry] = field(default_factory=dict[bytes, BaseGeometry])


def regular_outlines(labels: Labels, s: Settings) -> list[Outline]:
    """Instance ids (H, W) -> regular outlines, ids of instances that vanish left out.

    1. Each instance's indicator is blurred, upsampled and the argmax against a 0.5 background taken: a sub-pixel
       coverage whose touching neighbours share their walls. Pieces under `min_area` are dropped.
    2. Round instances become an ellipse or a circle.
    3. The rest is simplified as one coverage, then each piece is squared to its axis (`snap`).
    4. Overlaps are removed, round huts first, then larger first.
    5. Dented corners are completed (`fill_share` > 0): see the module.
    """
    memo = Memo()
    found, rounds = squared_outlines(labels, s, memo)
    if s.fill_share <= 0:
        return found
    keep = rounds | {k for k, g in found if vertices(g) >= s.round_n}
    found, _ = squared_outlines(burn_fills(labels, s, keep), s, memo)
    found = refill(found, s, keep)
    return straightened(found, s, keep)


def straightened(found: list[Outline], s: Settings, keep: set[int]) -> list[Outline]:
    """The outlines without their collinear vertices, except those of `keep` and outlines with many walls.

    Dropping a vertex can move a shared wall by up to COLLINEAR px, so an outline is only changed where the result does
    not overlap another building's final outline."""
    final = [g for _, g in found]
    tree = shapely.STRtree(final)
    for i, (k, g) in enumerate(found):
        if k in keep or vertices(g) >= s.round_n:
            continue
        q = without_collinear(g)
        # a neighbour's final outline is within COLLINEAR of its first
        near: list[int] = tree.query(q.buffer(2 * COLLINEAR)).tolist()
        if all(q.intersection(final[j]).area <= 1e-9 for j in near if j != i):
            final[i] = q
    return [(k, g) for (k, _), g in zip(found, final, strict=True)]


def squared_outlines(labels: Labels, s: Settings, memo: Memo) -> tuple[list[Outline], set[int]]:
    """Steps 1-4 of `regular_outlines`, and the ids of the instances that are one round piece."""
    pieces: dict[int, list[Polygon]] = {}
    for k, p in cover(labels, s, memo):
        pieces.setdefault(k, []).append(p)
    rounds = {k for k, ps in pieces.items() if len(ps) == 1 and is_round(ps[0], s)}
    ids = sorted(pieces, key=lambda k: (-sum(p.area for p in pieces[k]), k))
    huts: list[tuple[int, BaseGeometry]] = []
    for k in ids:
        if k in rounds and (e := ellipse(pieces[k][0], s)) is not None:
            huts.append((k, e))
    round_ids = {k for k, _ in huts}
    rest = [(k, p) for k in ids if k not in round_ids for p in pieces[k]]
    simple = cast(list[Polygon], list(shapely.coverage_simplify([p for _, p in rest], s.tolerance))) if rest else []
    snapped: dict[int, list[BaseGeometry]] = {}
    for (k, _), p in zip(rest, simple, strict=True):
        key = shapely.to_wkb(p)
        if key not in memo.snapped:
            memo.snapped[key] = snap(p, s)
        snapped.setdefault(k, []).append(memo.snapped[key])
    squared = sorted(((k, shapely.union_all(gs)) for k, gs in snapped.items()), key=lambda kg: (-kg[1].area, kg[0]))
    out: list[Outline] = []
    placed: list[BaseGeometry] = []
    for k, g in huts + squared:
        g = shapely.make_valid(g)
        for q in placed:
            if g.intersects(q):
                g = g.difference(q)
        parts = [p for p in polygons(g) if p.area >= s.min_area]
        if parts:
            placed.append(MultiPolygon(parts))
            out.append((k, placed[-1]))
    return out, rounds


def burn_fills(labels: Labels, s: Settings, keep: set[int]) -> Labels:
    """The label map with each building's corner fill (but those of `keep`) burnt into its background."""
    out = labels.copy()
    for k, g in pixel_outlines(labels, s.fill_simplify):
        if k in keep:
            continue
        for p in polygons(g):
            if p.area < s.fill_min_area:
                continue
            axis = wall_axis(p)
            filled, plain = squared(p, axis, s, (s.fill_share, s.fill_area)), squared(p, axis, s, None)
            if filled is None or plain is None:
                continue
            add = filled.difference(plain)
            if add.area < 1:
                continue
            burn = rasterize([add], (labels.shape[0], labels.shape[1]), dtype="uint8") > 0
            out[burn & (out == 0)] = k
    return out


def refill(found: list[Outline], s: Settings, keep: set[int]) -> list[Outline]:
    """The outlines re-squared with the corner fill, except those of `keep` and round ones. Each fill is clipped by the
    other buildings and the earlier fills."""
    geoms = [g for _, g in found]
    tree = shapely.STRtree(geoms)
    grown: list[BaseGeometry] = []
    out: list[Outline] = []
    for i, (k, g) in enumerate(found):
        if k in keep:
            out.append((k, g))
            continue
        parts: list[BaseGeometry] = []
        for p in polygons(g):
            fill = len(p.exterior.coords) - 1 < s.round_n and p.area >= s.fill_min_area and not p.interiors
            q = squared(p, wall_axis(p), s, (s.refill_share, s.refill_area)) if fill else None
            if q is None or q.area <= p.area + 0.5:
                parts.append(p)
                continue
            add: BaseGeometry = q.difference(p)
            near: list[int] = tree.query(add).tolist()
            add = clipped(add, [geoms[j] for j in near if j != i], grown)
            grown.append(add)
            parts.append(shapely.make_valid(p.union(add)))
        out.append((k, shapely.union_all(parts)))
    return out


def clipped(add: BaseGeometry, others: list[BaseGeometry], grown: list[BaseGeometry]) -> BaseGeometry:
    """`add` without the other buildings and the earlier fills.

    GEOS's floating-point overlay can return an invalid result, or raise, on edges a hair apart (slivers with
    coordinates ~1e-15 off). In that case the overlay is redone with snap rounding."""
    try:
        out = add
        for g in others:
            out = out.difference(g)
        for a in grown:
            if out.intersects(a):
                out = out.difference(a)
        if out.is_valid:
            return out
    except shapely.errors.GEOSException:
        pass
    # snap rounding takes no mixed dimensions (the fills can hold lines from collapsed overlays)
    area = [MultiPolygon(polygons(g)) for g in [add, *others, *grown]]
    return MultiPolygon(
        polygons(shapely.difference(area[0], shapely.union_all(area[1:], grid_size=SNAP_GRID), grid_size=SNAP_GRID))
    )


def squared(p: Polygon, axis: float, s: Settings, fill: Fill | None) -> Polygon | None:
    """The largest part of the piece's outer ring squared to `axis`, with the corner fill when `fill` is given."""
    ring = snap_ring(np.asarray(p.exterior.coords)[:-1], axis, s, fill=fill)
    if ring is None:
        return None
    parts = polygons(shapely.make_valid(Polygon(ring)))
    return max(parts, key=lambda q: q.area) if parts else None


def wall_axis(p: Polygon) -> float:
    e = edge_axis(p)
    return e if e is not None else main_axis(p)


def vertices(g: BaseGeometry) -> int:
    """The most vertices of a piece's outer ring."""
    return max((len(p.exterior.coords) - 1 for p in polygons(g)), default=0)


def without_collinear(g: BaseGeometry) -> BaseGeometry:
    """The outline without the vertices on the straight line between their neighbours (within COLLINEAR px)."""
    out: list[Polygon] = []
    for p in polygons(g):
        rings = [straight_ring(np.asarray(r.coords)[:-1]) for r in (p.exterior, *p.interiors)]
        q = Polygon(rings[0], [r for r in rings[1:] if len(r) >= 3]) if len(rings[0]) >= 3 else p
        out.append(q if q.is_valid and abs(q.area - p.area) < 0.02 * p.area + 1 else p)
    return out[0] if len(out) == 1 else shapely.union_all(out)


def straight_ring(c: Floats) -> Floats:
    """An open ring without the vertices that lie on the segment between their neighbours."""
    i = 0
    while i < len(c) and len(c) > 3:
        a, b, o = c[i - 1], c[(i + 1) % len(c)], c[i]
        d = b - a
        n = math.hypot(float(d[0]), float(d[1]))
        t = float((o - a) @ d) / (n * n) if n > 0 else -1.0
        if 0 <= t <= 1 and abs(float(d[0] * (o[1] - a[1]) - d[1] * (o[0] - a[0]))) / n <= COLLINEAR:
            c = np.delete(c, i, axis=0)
            i = 0
        else:
            i += 1
    return c


def cover(labels: Labels, s: Settings, memo: Memo) -> list[tuple[int, Polygon]]:
    """The sub-pixel coverage: (id, piece) per 4-connected piece of at least max(2 / up, min_area) px²."""
    h, w = labels.shape
    up = max(s.up, 1)
    best = np.full((h * up, w * up), 0.5, np.float32)
    arg = np.zeros((h * up, w * up), np.int32)
    pad = math.ceil(3 * s.sigma) + 2
    ksize = 2 * int(4 * s.sigma + 0.5) + 1  # scipy.ndimage.gaussian_filter's
    rr, cc = np.nonzero(labels)
    kk = labels[rr, cc]
    n = int(labels.max(initial=0)) + 1
    lo_r, lo_c, hi_r, hi_c = np.full(n, h), np.full(n, w), np.zeros(n, int), np.zeros(n, int)
    for at, op, v in (
        (lo_r, np.minimum, rr),
        (lo_c, np.minimum, cc),
        (hi_r, np.maximum, rr + 1),
        (hi_c, np.maximum, cc + 1),
    ):
        op.at(at, kk, v)
    boxes: list[tuple[int, int, int, NDArray[np.int32]]] = []
    for k in np.nonzero(hi_r)[0].tolist():  # each instance in its bounding box with a margin
        r0, r1 = max(lo_r[k] - pad, 0), min(hi_r[k] + pad, h)
        c0, c1 = max(lo_c[k] - pad, 0), min(hi_c[k] + pad, w)
        boxes.append((k, r0, c0, arg[r0 * up : r1 * up, c0 * up : c1 * up]))
        m: NDArray[np.float32] = (labels[r0:r1, c0:c1] == k).astype(np.float32)
        if s.sigma > 0:
            m = cast(NDArray[np.float32], cv2.GaussianBlur(m, (ksize, ksize), s.sigma, borderType=cv2.BORDER_REFLECT))
        # pixel-centre aligned, edges held
        v = cast(NDArray[np.float32], cv2.resize(m, None, fx=up, fy=up, interpolation=cv2.INTER_LINEAR))
        b, a = best[r0 * up : r1 * up, c0 * up : c1 * up], arg[r0 * up : r1 * up, c0 * up : c1 * up]
        win = v > b
        b[win] = v[win]
        a[win] = k
    pieces: list[tuple[int, Polygon]] = []
    # traced where the instance won in its window (it can't win outside it), not in the whole tile
    for k, r0, c0, a in boxes:
        me = a == k
        rows, cols = np.flatnonzero(me.any(axis=1)), np.flatnonzero(me.any(axis=0))
        if not len(rows):
            continue
        me = me[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
        key = np.array([r0 * up + rows[0], c0 * up + cols[0], *me.shape]).tobytes() + me.tobytes()
        if key not in memo.traced:
            x0, y0 = c0 + cols[0] / up, r0 + rows[0] / up
            ring = outer_ring(me)
            if ring is not None:
                traced = [Polygon(np.column_stack([x0 + ring[:, 0] * (1 / up), y0 + ring[:, 1] * (1 / up)]))]
            else:
                at = Affine(1 / up, 0, x0, 0, 1 / up, y0)
                traced = [shape(g) for g, _ in shapes(me.view(np.uint8), mask=me, connectivity=4, transform=at)]
            memo.traced[key] = [p for p in traced if isinstance(p, Polygon) and p.area >= max(2 / up, s.min_area)]
        pieces += [(k, p) for p in memo.traced[key]]
    return pieces


def outer_ring(me: NDArray[np.bool_]) -> NDArray[np.intp] | None:
    """The pixel-edge outline of a mask that is one 4-connected piece without holes, as `rasterio.features.shapes`
    would trace it; None for any other mask, which `shapes` traces instead.

    The result is closed, (n, 2) x, y of pixel corners, starting at the top-left corner and going downwards, with only
    the corners kept. It is found with OpenCV's border following on the mask enlarged twice. That runs half a pixel
    inside the outline and cuts its inner corners, so the corners are put back."""
    h, w = me.shape
    u = cv2.resize(me.view(np.uint8), (2 * w, 2 * h), interpolation=cv2.INTER_NEAREST)
    found, _ = cv2.findContours(
        cv2.copyMakeBorder(u, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )
    if len(found) != 1:  # more pieces or a hole
        return None
    p = np.asarray(found[0], np.intp).reshape(-1, 2) - 1  # x, y of pixels of u along the outline, where it turns
    q = np.roll(p, -1, axis=0)
    cut = np.flatnonzero((p[:, 0] != q[:, 0]) & (p[:, 1] != q[:, 1]))  # diagonal steps across inner corners
    if (np.abs(q[cut] - p[cut]) != 1).any():  # never seen: a diagonal of more than one step
        return None
    if len(cut):
        # the pixels beside a step
        a, b = np.column_stack([q[cut, 0], p[cut, 1]]), np.column_stack([p[cut, 0], q[cut, 1]])
        in_a, in_b = u[a[:, 1], a[:, 0]] > 0, u[b[:, 1], b[:, 0]] > 0
        # both outside: two corners of the piece touch there, which are two pieces with 4-connectivity
        if (in_a == in_b).any():
            return None
        p = np.insert(p, cut + 1, np.where(in_a[:, None], a, b), axis=0)
    # the outline's corner at each of those pixels' centres (the even coordinate of u within half a pixel)
    v = (p + 1) // 2
    v = v[np.any(v != np.roll(v, 1, axis=0), axis=1)]
    before, after = np.roll(v, 1, axis=0), np.roll(v, -1, axis=0)
    straight_through = ((before[:, 0] == v[:, 0]) & (v[:, 0] == after[:, 0])) | (
        (before[:, 1] == v[:, 1]) & (v[:, 1] == after[:, 1])
    )
    v = v[~straight_through]  # the corners
    v = np.roll(v, -int(np.lexsort((v[:, 0], v[:, 1]))[0]), axis=0)
    if v[1, 0] != v[0, 0]:  # shapes leaves the top-left corner downwards
        v = np.concatenate([v[:1], v[:0:-1]])
    return np.concatenate([v, v[:1]])


def polygons(g: BaseGeometry) -> list[Polygon]:
    """The non-empty polygons of a geometry."""
    return [p for p in shapely.get_parts(shapely.get_parts(g)) if isinstance(p, Polygon) and not p.is_empty]


def is_round(g: Polygon, s: Settings) -> bool:
    if g.area < s.min_area:
        return False
    q = shapely.simplify(g, 0.3 * s.up / 4, preserve_topology=False)  # the sub-pixel staircase inflates the perimeter
    circularity = 4 * math.pi * q.area / max(q.length, 1e-9) ** 2
    return circularity >= s.round_circ and g.area / max(min_rect(g).area, 1e-9) <= s.round_rect


def ellipse(g: Polygon, s: Settings) -> Polygon | None:
    """The ellipse with the outline's area and second moments, if it has IoU >= round_fit with the outline. If the
    ellipse is nearly a circle, the circle of the same area instead."""
    pts = np.asarray(g.exterior.coords, np.float64)
    if len(pts) < 6:
        return None
    m = cv2.moments(pts.astype(np.float32))
    if m["m00"] < 1e-9:
        return None
    cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
    mxx, myy, mxy = m["mu20"] / m["m00"], m["mu02"] / m["m00"], m["mu11"] / m["m00"]
    d = math.hypot((mxx - myy) / 2, mxy)
    if (mxx + myy) / 2 - d <= 0:
        return None
    ea, eb = 2 * math.sqrt((mxx + myy) / 2 + d), 2 * math.sqrt((mxx + myy) / 2 - d)  # a solid ellipse's axis² / 4
    e = ngon(cx, cy, ea, eb, 0.5 * math.atan2(2 * mxy, mxx - myy), s.round_n)
    union = e.union(g).area
    if not (e.is_valid and union > 0 and e.intersection(g).area / union >= s.round_fit):
        return None
    return ngon(cx, cy, math.sqrt(ea * eb), math.sqrt(ea * eb), 0, s.round_n) if eb >= s.round_aspect * ea else e


def ngon(cx: float, cy: float, ea: float, eb: float, angle: float, n: int) -> Polygon:
    """The ellipse with centre (cx, cy), semi-axes ea, eb and `angle` as an n-gon."""
    t = 2 * np.pi * np.arange(n) / n
    u, v = ea * np.cos(t), eb * np.sin(t)
    ca, sa = math.cos(angle), math.sin(angle)
    return Polygon(np.column_stack([cx + u * ca - v * sa, cy + u * sa + v * ca]))


def min_rect(g: Polygon) -> BaseGeometry:
    with np.errstate(divide="ignore", invalid="ignore"):  # GEOS's oriented envelope trips numpy's float flags
        return shapely.minimum_rotated_rectangle(g)


def main_axis(p: Polygon) -> float:
    """The direction of the longer side of the minimum rotated rectangle."""
    e = np.diff(shapely.get_coordinates(min_rect(p))[:3], axis=0)
    i = int(np.argmax(np.hypot(e[:, 0], e[:, 1])))
    return math.atan2(e[i, 1], e[i, 0])


def edge_axis(p: Polygon) -> float | None:
    """The axis of the walls: the length-weighted mean edge direction mod 90°, then that of the edges within 15° of it.
    Where steps or a ragged side make the minimum rotated rectangle square to the tile, this still follows the walls."""
    e = np.diff(np.asarray(p.exterior.coords), axis=0)
    length, a = np.hypot(e[:, 0], e[:, 1]), np.arctan2(e[:, 1], e[:, 0])
    sx, sy = np.sum(length * np.cos(4 * a)), np.sum(length * np.sin(4 * a))
    if length.sum() == 0 or math.hypot(sx, sy) < 1e-9 * length.sum():
        return None
    axis = math.atan2(sy, sx) / 4
    dev = (a - axis + np.pi / 4) % (np.pi / 2) - np.pi / 4
    near = np.abs(dev) <= math.radians(15)
    return axis + float(np.sum(length[near] * dev[near]) / length[near].sum()) if near.any() else axis


def snap(p: Polygon, s: Settings) -> BaseGeometry:
    """The piece squared to the axis of its minimum rotated rectangle or of its walls, whichever result is nearer the
    piece. The piece itself when neither snap is taken."""
    if p.area < s.min_area:
        return p
    tried = [t for axis in (main_axis(p), edge_axis(p)) if axis is not None and (t := snap_to(p, axis, s)) is not None]
    if not tried:
        return p
    q = min(tried, key=lambda t: t[1])[0]
    return q.difference(shapely.union_all([Polygon(h) for h in p.interiors])) if p.interiors else q


def snap_to(p: Polygon, axis: float, s: Settings) -> tuple[Polygon, float] | None:
    """The outer ring squared to `axis`, and the area of its difference from the piece. None if the snap changes the
    area by more than 15% or the shape by more than 30%."""
    ring = snap_ring(np.asarray(p.exterior.coords)[:-1], axis, s)
    if ring is None:
        return None
    q = Polygon(ring)
    if not q.is_valid:
        parts = polygons(shapely.make_valid(q))
        if not parts:
            return None
        q = Polygon(max(parts, key=lambda g: g.area).exterior)
    q = shapely.simplify(q, 0.05, preserve_topology=False)  # drop exactly collinear points
    x = q.symmetric_difference(p).area
    if q.is_empty or q.area == 0 or abs(q.area - p.area) > 0.15 * p.area or x > 0.3 * p.area:
        return None
    return q, x


def snap_ring(c: Floats, axis: float, s: Settings, jog: float = 1.5, fill: Fill | None = None) -> Floats | None:
    """An open ring (n, 2) squared to `axis`; None if that can't be done.

    Edges near the axis or its perpendicular are made parallel to it (H, V) and the rest are left free (F). The corners
    are then re-intersected, and the dented corners completed with `fill`."""
    ca, sa = math.cos(axis), math.sin(axis)
    rot = np.array([[ca, sa], [-sa, ca]])  # into the axis' frame
    p = c @ rot.T
    n = len(p)
    if n < 4:
        return None
    d = np.roll(p, -1, 0) - p
    length = np.hypot(d[:, 0], d[:, 1])
    theta = np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 180
    kind = np.where((theta < s.snap_deg) | (theta > 180 - s.snap_deg), 0, np.where(abs(theta - 90) < s.snap_deg, 1, 2))
    starts = [i for i in range(n) if kind[i] != kind[i - 1] or kind[i] == 2]
    if not starts:
        return None
    groups: list[list[int]] = []
    for i in (starts[0] + j for j in range(n)):
        i %= n
        if groups and kind[i] == kind[groups[-1][-1]] and kind[i] != 2:
            groups[-1].append(i)
        else:
            groups.append([i])
    lines: list[Line] = []
    for g in groups:
        a, b, wt = p[g], p[[(i + 1) % n for i in g]], length[g] + 1e-9
        mid = np.sum(wt[:, None] * (a + b) / 2, axis=0) / wt.sum()
        lines.append(
            ("H", float(mid[1])) if kind[g[0]] == 0 else ("V", float(mid[0])) if kind[g[0]] == 1 else ("F", a[0], b[-1])
        )
    origin = [p[g[0]] for g in groups]
    if s.chamfer > 0:
        lines, origin = drop_chamfers(lines, origin, s.chamfer, s.corner, jog)
    if s.step_area > 0 and len(lines) > 4:
        lines, origin = square_steps(lines, origin, s.step_area, s.chamfer, jog)
    if fill is not None:
        lines, origin = fill_corners(lines, origin, fill)
    if len(lines) < 3:
        return None
    out: list[Floats] = []
    for j, o in enumerate(origin):
        l1, l2 = lines[j - 1], lines[j]
        q = intersect(l1, l2)
        if q is None or math.dist(q, o) > s.max_move:
            q = o.copy()  # keep the point, on the snapped line(s) where it has one
            for line in (l1, l2):
                if line[0] != "F":
                    q[1 if line[0] == "H" else 0] = line[1]
        out.append(q)
    return np.asarray(out) @ rot


def drop_chamfers(
    lines: list[Line], origin: list[Floats], chamfer: float, corner: float, jog: float
) -> tuple[list[Line], list[Floats]]:
    """Square off chamfered corners and merge small jogs.

    A run of free edges between an H and a V line is dropped, making the corner square, if it is short (< `chamfer`)
    or if it is a straight cut of a corner whose walls need lengthening by at most `corner` of their length to meet.
    A short run between two parallel lines less than `jog` apart is dropped and the two lines merged."""
    changed = True
    while changed and len(lines) > 4:
        changed = False
        m = len(lines)
        for j in range(m):
            if lines[j][0] == "F" or lines[(j + 1) % m][0] != "F":
                continue
            run: list[int] = []
            k = (j + 1) % m
            while lines[k][0] == "F" and len(run) < m:
                run.append(k)
                k = (k + 1) % m
            if k == j and len(run) >= m - 1:
                break
            total = sum(free_length(lines[r]) for r in run)
            a, b = lines[j], lines[k]
            if a[0] == "F" or b[0] == "F":  # never: the run stops at the first line that is not free
                continue
            merged: Wall | None
            if total < chamfer and a[0] == b[0] and abs(a[1] - b[1]) < jog:
                drop = [*run, k]
                merged = ("H", (a[1] + b[1]) / 2) if a[0] == "H" else ("V", (a[1] + b[1]) / 2)
            elif {a[0], b[0]} == {"H", "V"} and (
                total < chamfer
                or (
                    small_corner(a, b, origin[j], origin[run[0]], origin[k], origin[(k + 1) % m], corner)
                    and straight([*(origin[r] for r in run), origin[k]], jog)
                )
            ):
                drop, merged = run, None
            else:
                continue
            if m - len(drop) < 4:
                continue
            if merged is not None:
                lines[j] = merged
            keep = [t for t in range(m) if t not in drop]
            lines, origin = [lines[t] for t in keep], [origin[t] for t in keep]
            changed = True
            break
    return lines, origin


def square_steps(
    lines: list[Line], origin: list[Floats], share: float, chamfer: float, jog: float
) -> tuple[list[Line], list[Floats]]:
    """Turn spikes into square steps: a slant that runs back between two parallel walls becomes one perpendicular wall,
    placed so that the building's area stays the same.

    The simplification cuts the corners of a small step, which leaves such a zigzag: up a wall, back down a slant, up
    the next wall. The slant may be several free edges, and walls shorter than `chamfer` at its tips. It is kept if the
    walls are less than `jog` apart, or if squaring it could move more than `share` of the area."""
    limit = share * Polygon(origin).area
    for _ in range(len(lines)):
        lines, origin = [*lines[1:], lines[0]], [*origin[1:], origin[0]]  # each line comes first once
        a, ends = lines[0], [*origin, origin[0]]
        k = 1  # the wall after the slant
        while k < len(lines) and (
            lines[k][0] == "F" or (lines[k][0] != a[0] and math.dist(*ends[k : k + 2]) < chamfer)
        ):
            k += 1
        if k == len(lines) or all(line[0] != "F" for line in lines[1:k]):
            continue
        b = lines[k]
        if a[0] == "F" or b[0] != a[0]:
            continue
        along = 0 if a[0] == "H" else 1  # the coordinate the walls run along
        u, v = np.asarray(ends[: k + 2])[:, [along, 1 - along]].T  # wall a, the slant's points 1 to k, wall b
        back = u[k] - u[1]
        if back * (u[1] - u[0]) >= 0 or back * (u[k + 1] - u[k]) >= 0:
            continue  # the slant goes on in the direction of a wall
        u, v = u[1:-1], v[1:-1]
        across = v[-1] - v[0]
        if min(abs(across), abs(b[1] - a[1])) < jog or abs(across) * np.ptp(u) / 4 > limit:
            continue
        at = float(np.diff(v) @ (u[:-1] + u[1:]) / 2 / across)  # where the wall adds as much area as it cuts
        if not u.min() <= at <= u.max():
            continue
        step: Wall = ("V", at) if a[0] == "H" else ("H", at)
        corners = np.full((2, 2), at)  # the corners' origins move along, so max_move keeps them
        corners[:, 1 - along] = a[1], b[1]
        squared: list[Line] = [a, step, *lines[k:]]
        lines, origin = squared, [origin[0], *corners, *origin[k + 1 :]]
    return lines, origin


def fill_corners(lines: list[Line], origin: list[Floats], fill: Fill) -> tuple[list[Line], list[Floats]]:
    """Complete dented corners: drop the run between an H / V wall and a later perpendicular one, and continue both
    walls to meet.

    This is done only when the walls close a convex corner that only adds area, that is, every point of the run lies
    inside both walls. Each wall may miss at most `share` of its length, and the corner may add at most `area` of the
    ring. The largest such corner is filled first, and this repeats until there are none left."""
    share, area = fill
    origin = list(origin)
    while len(lines) > 4:
        m = len(lines)
        pts = np.asarray(origin)
        signed = 0.5 * float(np.sum(pts[:, 0] * np.roll(pts[:, 1], -1) - np.roll(pts[:, 0], -1) * pts[:, 1]))
        if signed == 0:
            break
        best: tuple[float, list[int], int, Floats] | None = None
        for j in range(m):
            a = lines[j]
            if a[0] == "F":
                continue
            a0, a1 = origin[j], origin[(j + 1) % m]
            along = 0 if a[0] == "H" else 1  # the coordinate `a` runs along
            da = np.zeros(2)
            da[along] = np.sign(float(a1[along] - a0[along]))
            if da[along] == 0:
                continue
            for r in range(1, min(FILL_RUN, m - 4) + 1):
                k = (j + r + 1) % m
                b = lines[k]
                run = [(j + 1 + t) % m for t in range(r)]
                if b[0] == "F" or b[0] == a[0] or (r == 2 and all(lines[t][0] != "F" for t in run)):
                    continue  # no corner, or a clean step (an L shape)
                b0, b1 = origin[k], origin[(k + 1) % m]
                db = np.zeros(2)
                db[1 - along] = np.sign(float(b1[1 - along] - b0[1 - along]))
                if db[1 - along] == 0 or np.sign(float(da[0] * db[1] - da[1] * db[0])) != np.sign(signed):
                    continue  # a concave corner: continuing the walls would cut the building
                q = intersect(a, b)
                if q is None:
                    continue
                ext_a, ext_b = float((q - a1) @ da), float((b0 - q) @ db)
                len_a, len_b = float((a1 - a0) @ da), float((b1 - b0) @ db)
                if min(ext_a, ext_b) < -FILL_TOL or len_a <= 0 or len_b <= 0:
                    continue
                if max(ext_a, 0) > share * (len_a + max(ext_a, 0)) or max(ext_b, 0) > share * (len_b + max(ext_b, 0)):
                    continue
                inner = [origin[t] for t in [*run, k]]
                if any(float((p - q) @ db) < -FILL_TOL or float((q - p) @ da) < -FILL_TOL for p in inner):
                    continue  # the run reaches outside the corner: replacing it would also cut
                added = Polygon([q, a1, *inner]).area
                if added <= area * abs(signed) and (best is None or added > best[0]):
                    best = (added, run, k, q)
        if best is None:
            break
        _, run, k, q = best
        origin[k] = q  # the corner's origin, so max_move keeps it
        lines = [line for t, line in enumerate(lines) if t not in run]
        origin = [o for t, o in enumerate(origin) if t not in run]
    return lines, origin


def free_length(line: Line) -> float:
    return math.dist(line[1], line[2]) if line[0] == "F" else 0.0


def small_corner(a: Line, b: Line, a0: Floats, a1: Floats, b0: Floats, b1: Floats, corner: float) -> bool:
    """Whether the corner of the H / V lines `a` (from a0 to a1) and `b` (from b0 to b1) lengthens each of them by at
    most `corner` of its length, beyond the run of free edges from a1 to b0 that cuts it."""
    q = intersect(a, b)
    return (
        q is not None
        and math.dist(q, a1) <= corner * math.dist(a1, a0)
        and math.dist(q, b0) <= corner * math.dist(b1, b0)
    )


def straight(points: list[Floats], jog: float) -> bool:
    """Whether the run through `points` stays within max(`jog`, 15% of its chord) of its chord: a cut corner, not a
    step or a wing (which squaring the corner would erase)."""
    (x0, y0), (x1, y1) = (float(v) for v in points[0]), (float(v) for v in points[-1])
    chord = math.hypot(x1 - x0, y1 - y0)
    tol = max(jog, 0.15 * chord)
    return chord > 0 and all(
        abs((x1 - x0) * (y - y0) - (y1 - y0) * (x - x0)) / chord <= tol
        for x, y in (map(float, q) for q in points[1:-1])
    )


def intersect(l1: Line, l2: Line) -> Floats | None:
    """Where two lines cross, or None if they are within 20° of parallel."""

    def point_direction(line: Line) -> tuple[Floats, Floats]:
        if line[0] == "H":
            return np.array([0.0, line[1]]), np.array([1.0, 0.0])
        if line[0] == "V":
            return np.array([line[1], 0.0]), np.array([0.0, 1.0])
        return line[1], line[2] - line[1]

    (p1, d1), (p2, d2) = point_direction(l1), point_direction(l2)
    den = d1[0] * d2[1] - d1[1] * d2[0]
    n1, n2 = math.hypot(float(d1[0]), float(d1[1])), math.hypot(float(d2[0]), float(d2[1]))
    if n1 == 0 or n2 == 0 or abs(den) / (n1 * n2) < math.sin(math.radians(20)):
        return None
    return p1 + ((p2[0] - p1[0]) * d2[1] - (p2[1] - p1[1]) * d2[0]) / den * d1


def pixel_outlines(labels: Labels, simplify_px: float = 1.0) -> list[Outline]:
    """Instance ids (H, W) -> their pixel-edge outlines, each piece simplified by `simplify_px` (Douglas-Peucker) where
    that keeps it valid."""
    found: dict[int, list[Polygon]] = {}
    for g, k in shapes(labels.astype(np.int32), mask=labels > 0, connectivity=4):
        p = shape(g)
        if not isinstance(p, Polygon):  # never: rasterio traces polygons
            continue
        q = shapely.simplify(p, simplify_px, preserve_topology=False) if simplify_px > 0 else p
        # simplifying without topology can split a piece in two or empty it: keep the traced piece then
        found.setdefault(int(k), []).append(q if q.geom_type == "Polygon" and q.is_valid and q.area > 0 else p)
    return [(k, MultiPolygon(ps)) for k, ps in sorted(found.items())]
