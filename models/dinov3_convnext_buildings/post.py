"""Inference: an image at the model's resolution -> the model's maps -> buildings as GeoJSON polygons in lon/lat.

The model runs on overlapping 256 px windows, which are blended with a Gaussian. It gives maps at twice the image's
resolution: the network predicts them at the image's resolution and then enlarges them.

`outlines` finds the buildings in the maps, with each pixel following the vectors to its building's center, and then
outlines them. The outline modes are in `outlines.OUTLINES`: squared walls and round huts, with or without the dented
corners completed, or the pixel outlines.

A large image is processed in blocks with a margin. A building belongs to the block that contains a point inside it
(its `representative_point`). On a seam the blocks' outlines differ a little, so both blocks or neither may have that
point: `without_repeats` keeps one.
"""

from collections.abc import Callable, Iterator
from dataclasses import dataclass, fields
from typing import Any

import numpy as np
import shapely
from affine import Affine
from rasterio.warp import transform_geom

from . import outlines
from .data import CHIP, WGS84, Image, normalise, padded, starts

Run = Callable[[np.ndarray], np.ndarray]  # normalized float32 (B, 3, 256, 256) -> probabilities (B, 4, 512, 512)

BLOCK = 1024  # px of the image done at once
MARGIN = 64  # px of context around a block
BATCH = 4  # windows per call of the model


@dataclass(frozen=True)
class Settings:
    """The inference parameters (STAC `inference.*`).

    The defaults are the settings the model was published with. They were found by the sweep at the end of its
    training run, and are stored in LundAISociety/hot-models under v1.1-a/postprocess.json. That file gives them in
    pixels of the network's own 256 px maps. Here, lengths are in pixels of the 512 px maps, so they are twice those
    values, and areas are four times.

    The one exception is `outlines`. The default "regular" (no corner fill) takes less than half the outline time of
    the published "regular-fill", and costs 0.005 PQ. The Settings section of the README has benchmarks of the outline
    modes and of fewer `flow_steps`.
    """

    confidence_threshold: float = 0.68  # interior probability that counts as building
    border_threshold: float = 0.01  # perimeter probability that counts as building where it touches the interior
    flow_steps: int = 104  # px a pixel may travel along the vectors to its building's center (48, 24 or 16 are faster)
    flow_min_px: int = 12  # pixels whose paths end in the same place that make a building
    min_area_px: int = 24  # px of the 512 px maps (about 0.022 m2 each at the equator); smaller buildings are dropped
    keep_max_area_px: int = 600  # buildings up to this many px pass the keep rule below; 0 keeps them all
    outlines: str = "regular"  # regular (no corner fill), regular-fill or pixel: outlines.OUTLINES
    sliding_stride: int = 192  # px between the 256 px windows
    # the keep rule: a logistic regression on outlines.KEEP_FEATURES, fitted on the training tiles
    keep_bias: float = -9.0067
    keep_ring: float = -3.0483
    keep_max: float = 3.7087
    keep_mean: float = 6.1729
    keep_vector: float = 2.3779
    keep_perimeter: float = 2.4717

    @classmethod
    def from_params(cls, params: dict[str, Any] | None) -> "Settings":
        """The settings with the known, non-null `params` (STAC values, maybe strings) over the defaults."""
        d = cls()
        params = dict(params or {})
        known: dict[str, Any] = {
            k: str(v).lower() in ("1", "true", "yes") if isinstance(getattr(d, k), bool) else type(getattr(d, k))(v)
            for k, v in params.items()
            if k in {f.name for f in fields(cls)} and v is not None
        }
        settings = cls(**known)
        if settings.outlines not in outlines.OUTLINES:
            raise ValueError(f"outlines must be one of {', '.join(outlines.OUTLINES)}, not {settings.outlines!r}")
        return settings

    def flow(self) -> dict[str, Any]:
        """The keyword arguments of `outlines.instance_map`."""
        return {
            "confidence_threshold": self.confidence_threshold,
            "border_threshold": self.border_threshold,
            "flow_steps": self.flow_steps,
            "flow_min_px": self.flow_min_px,
            "min_area_px": self.min_area_px,
            "keep_max_area_px": self.keep_max_area_px,
            "keep_bias": self.keep_bias,
            "keep_weights": (self.keep_ring, self.keep_max, self.keep_mean, self.keep_vector, self.keep_perimeter),
        }


def predict_maps(run: Run, rgb: np.ndarray, stride: int = 192) -> np.ndarray:
    """RGB image (H, W, 3) of any size -> uint8 maps (4, 2H, 2W): interior, perimeter, vector x, vector y, each
    stored as value * 255."""
    h, w, _ = rgb.shape
    image = padded(rgb)
    ph, pw, _ = image.shape
    g = np.exp(-0.5 * ((np.arange(2 * CHIP) - (2 * CHIP - 1) / 2) / (0.125 * 2 * CHIP)) ** 2)
    kernel = np.outer(g, g).astype(np.float32)
    acc: np.ndarray | None = None  # (maps, 2 * ph, 2 * pw), once the model has said how many maps it gives
    weight = np.zeros((2 * ph, 2 * pw), np.float32)
    corners = [(r, c) for r in starts(ph, stride) for c in starts(pw, stride)]
    for first in range(0, len(corners), BATCH):
        batch = corners[first : first + BATCH]
        probs = run(normalise(np.stack([image[r : r + CHIP, c : c + CHIP] for r, c in batch])))
        if acc is None:
            acc = np.zeros((probs.shape[1], 2 * ph, 2 * pw), np.float32)
        for (r, c), p in zip(batch, probs, strict=True):
            acc[:, 2 * r : 2 * (r + CHIP), 2 * c : 2 * (c + CHIP)] += p * kernel
            weight[2 * r : 2 * (r + CHIP), 2 * c : 2 * (c + CHIP)] += kernel
    assert acc is not None  # there is at least one window
    return np.rint(np.clip(acc / weight, 0, 1) * 255)[:, : 2 * h, : 2 * w].astype(np.uint8)


def vectorise(maps: np.ndarray, transform: Affine, settings: Settings) -> list[tuple[shapely.Geometry, float]]:
    """uint8 maps (4, H, W) -> (polygon, mean interior probability) per building. `transform` maps the maps' pixels
    to a CRS, and the polygons are in that CRS."""
    labels = outlines.instance_map(maps, **settings.flow())
    score = maps[0].astype(np.float32) / 255
    return outlines.vectorise(labels, score, transform, settings.outlines)


def blocks(h: int, w: int) -> Iterator[tuple[tuple[int, int, int, int], tuple[int, int, int, int]]]:
    """(core, region) of each block, each as (row0, col0, row1, col1). The cores tile the image; a region is its core
    plus the margin."""
    for r in range(0, h, BLOCK):
        for c in range(0, w, BLOCK):
            core = (r, c, min(r + BLOCK, h), min(c + BLOCK, w))
            yield core, (max(r - MARGIN, 0), max(c - MARGIN, 0), min(core[2] + MARGIN, h), min(core[3] + MARGIN, w))


def without_repeats(found: list[shapely.Polygon], block: list[int], own: list[bool]) -> list[shapely.Polygon | None]:
    """The polygons without what another block's polygons cover, those that are their block's `own` first and then the
    larger first. None if that is most of the polygon (the same building found twice), else the largest part left."""
    area = shapely.area(found)
    tree = shapely.STRtree(found)
    out: list[shapely.Polygon | None] = list(found)
    done: set[int] = set()
    for i in np.lexsort((-area, ~np.asarray(own, bool))).tolist():
        rest = found[i]
        for j in tree.query(rest, predicate="intersects").tolist():
            if j in done and block[j] != block[i] and out[j] is not None:
                rest = rest.difference(out[j])
        if rest is not found[i]:
            part = max(outlines.regular.polygons(rest), key=lambda p: p.area, default=None)
            out[i] = part if part is not None and part.area > area[i] / 2 else None
        done.add(i)
    return out


def predict_image(run: Run, image: Image, settings: Settings) -> list[dict[str, Any]]:
    """The buildings of an image at the model's resolution, as GeoJSON features in lon/lat."""
    h, w, _ = image.rgb.shape
    found, scores, block, own = [], [], [], []
    for n, ((r0, c0, r1, c1), (rr0, rc0, rr1, rc1)) in enumerate(blocks(h, w)):
        maps = predict_maps(run, image.rgb[rr0:rr1, rc0:rc1], settings.sliding_stride)
        to_crs = image.transform * Affine.translation(rc0, rr0) * Affine.scale(0.5)
        core = shapely.Polygon([image.transform * xy for xy in ((c0, r0), (c1, r0), (c1, r1), (c0, r1))])
        for polygon, score in vectorise(maps, to_crs, settings):
            if polygon.intersects(core):
                found.append(polygon)
                scores.append(score)
                block.append(n)
                own.append(core.covers(polygon.representative_point()))
    return [
        {
            "type": "Feature",
            "geometry": transform_geom(image.crs, WGS84, shapely.geometry.mapping(polygon)),
            "properties": {"class": 1, "confidence": round(float(score), 4)},
        }
        for polygon, score in zip(without_repeats(found, block, own), scores, strict=True)
        if polygon is not None
    ]
