"""Decoding shared by serving and evaluation: the sliding window over a chip mosaic, the centreness-seeded watershed
and the building polygons.

Output channels of the network (dist4 head):
  [0] mask logit        — binary building / background
  [1] normalised EDT    — distance transform (auxiliary, not used at inference)
  [2] boundary logit    — building boundary (auxiliary, not used at inference)
  [3] centreness logit  — instance centres, seeds the watershed

Postprocessing uses marker-controlled watershed:
  seeds  = scipy.ndimage.label(h_maxima(centreness, h) & mask)[0]
  labels = skimage.segmentation.watershed(-edt(mask), markers=seeds, mask=mask)
then drops instances smaller than min_instance_px. Optional d4 TTA averages
sigmoid outputs over the 8 flips/transposes before decoding.
"""

from pathlib import Path
from typing import Any

import numpy as np
import rasterio
import rasterio.features
from pyproj import Transformer
from rasterio.merge import merge
from rasterio.windows import from_bounds
from scipy import ndimage
from scipy.special import expit
from skimage.morphology import h_maxima
from skimage.segmentation import watershed

MODEL_INPUT_SIZE = 256
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

MASK_CHANNEL, CENTRENESS_CHANNEL = 0, 3

# Decode config selected on validation (best_threshold.json["decode"] on HF)
DEFAULT_CONFIDENCE_THRESHOLD = 0.5
DEFAULT_SEED_H = 0.4
DEFAULT_MIN_INSTANCE_PX = 30

# d4 group as (quarter turns, horizontal flip); applied in this order, undone in reverse
D4_TRANSFORMS = tuple((k, flip) for k in range(4) for flip in (False, True))


def normalise(arr: np.ndarray) -> np.ndarray:
    """Apply ImageNet normalisation to a CHW float32 array in [0, 1]."""
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)[:, None, None]
    std = np.array(IMAGENET_STD, dtype=np.float32)[:, None, None]
    return (arr - mean) / std


def model_input(chip: np.ndarray) -> np.ndarray:
    """A uint8 RGB chip (3, H, W) as the model's input: ImageNet-normalised float32 (1, 3, H, W)."""
    return normalise(np.asarray(chip, np.float32) / 255.0)[np.newaxis]


def decode(
    mask_prob: np.ndarray, centreness_prob: np.ndarray, threshold: float, h: float, min_instance_px: int
) -> np.ndarray:
    """Instance ids (H, W) from the mask and centreness probability maps: h-maxima of the centreness inside the mask
    seed a watershed, and instances smaller than min_instance_px are dropped to background."""
    mask = mask_prob > threshold
    if not mask.any():
        return np.zeros(mask.shape, np.int32)

    # Flatten the centreness outside the mask so no maximum is found there
    centreness = centreness_prob.astype(np.float64)
    centreness[~mask] = centreness[mask].min()
    seeds = ndimage.label(h_maxima(centreness, h).astype(bool) & mask)[0]
    if seeds.max() == 0:
        seeds = ndimage.label(mask)[0]

    labels = watershed(-ndimage.distance_transform_edt(mask), markers=seeds, mask=mask)
    sizes = np.bincount(labels.ravel())
    labels[np.isin(labels, np.flatnonzero(sizes < min_instance_px))] = 0
    return labels.astype(np.int32)


def decode_logits(
    logits: np.ndarray,
    threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    h: float = DEFAULT_SEED_H,
    min_instance_px: int = DEFAULT_MIN_INSTANCE_PX,
) -> np.ndarray:
    """`decode` of the raw 4-channel output (4, H, W): 0 = background, 1..N = individual instances."""
    # scipy's expit rather than 1/(1+exp(-x)): the naive form overflows for
    # logits below about -700 and emits a RuntimeWarning on every chip with a
    # confidently empty region, which is most of them.
    prob = expit(logits)
    return decode(prob[MASK_CHANNEL], prob[CENTRENESS_CHANNEL], threshold, h, min_instance_px)


def d4_views(batch: np.ndarray) -> np.ndarray:
    """Stack the 8 d4 views of a (1, C, H, W) batch into (8, C, H, W)."""
    views = []
    for k, flip in D4_TRANSFORMS:
        view = np.rot90(batch, k, axes=(2, 3))
        views.append(view[..., ::-1] if flip else view)
    return np.ascontiguousarray(np.concatenate(views, axis=0))


def d4_mean(outputs: np.ndarray) -> np.ndarray:
    """Undo each d4 view of an (8, C, H, W) output and average to (C, H, W)."""
    restored = []
    for out, (k, flip) in zip(outputs, D4_TRANSFORMS, strict=True):
        out = out[..., ::-1] if flip else out
        restored.append(np.rot90(out, -k, axes=(1, 2)))
    return np.mean(restored, axis=0)


def mosaic(img_paths: list[Path]) -> tuple[np.ndarray, np.ndarray, Any, Any]:
    """Stitch georeferenced chips into one RGB mosaic at their native resolution.

    Returns (uint8 image (3, H, W), boolean map of the pixels a chip covers, transform, crs).
    """
    sources = [rasterio.open(p) for p in img_paths]
    try:
        if len({str(s.crs) for s in sources}) > 1:
            raise ValueError("input chips must share one CRS to be stitched")
        image, transform = merge(sources, indexes=[1, 2, 3])
        covered = np.zeros(image.shape[1:], bool)
        for s in sources:
            window = from_bounds(*s.bounds, transform=transform).round_offsets().round_lengths()
            covered[window.toslices()] = True
        return image.astype(np.uint8), covered, transform, sources[0].crs
    finally:
        for s in sources:
            s.close()


def hann_window(size: int) -> np.ndarray:
    """2-D periodic Hann weights; copies shifted by half the size sum to exactly 1."""
    w = np.sin(np.pi * np.arange(size) / size) ** 2
    return np.outer(w, w).astype(np.float32)


def sliding_probabilities(session: Any, image: np.ndarray, tta: bool) -> tuple[np.ndarray, np.ndarray]:
    """Mask and centreness probabilities of a uint8 (3, H, W) image of any size.

    The model sees MODEL_INPUT_SIZE windows at half-window stride over the image, reflect-padded
    by half a window so every pixel lies inside the windows that cover it. Overlapping windows are
    blended with Hann weights, so a window's edges, where the model lacks context, count least.
    Sums are kept in float64 and returned as float32: where the windows agree, a pixel gets back
    the model's exact value, so a flat centreness peak stays flat instead of splitting into
    several seeds on rounding noise.
    """
    size, step = MODEL_INPUT_SIZE, MODEL_INPUT_SIZE // 2
    height, width = image.shape[1:]
    padded = np.pad(image, ((0, 0), (step, step + (-height) % step), (step, step + (-width) % step)), mode="reflect")
    weight = hann_window(size).astype(np.float64)
    mask = np.zeros(padded.shape[1:], np.float64)
    centreness = np.zeros(padded.shape[1:], np.float64)
    total = np.zeros(padded.shape[1:], np.float64)
    input_name = session.get_inputs()[0].name
    for y in range(0, padded.shape[1] - size + 1, step):
        for x in range(0, padded.shape[2] - size + 1, step):
            batch = model_input(padded[:, y : y + size, x : x + size])
            if tta:
                prob = d4_mean(expit(session.run(None, {input_name: d4_views(batch)})[0]))
            else:
                prob = expit(session.run(None, {input_name: batch})[0][0])  # (4, size, size)
            mask[y : y + size, x : x + size] += prob[MASK_CHANNEL] * weight
            centreness[y : y + size, x : x + size] += prob[CENTRENESS_CHANNEL] * weight
            total[y : y + size, x : x + size] += weight
    inner = (slice(step, step + height), slice(step, step + width))
    total = total[inner]  # every inner pixel lies in two windows per axis, so its weights sum to 1
    return (mask[inner] / total).astype(np.float32), (centreness[inner] / total).astype(np.float32)


def vectorize_instance_labels(
    label_map: np.ndarray, mask_prob: np.ndarray, transform: Any, crs: Any
) -> list[dict[str, Any]]:
    """Convert an integer instance label map to GeoJSON features in EPSG:4326.

    Each feature carries class 1 (building) and its mean mask probability as confidence.
    """
    needs_reproject = crs is not None and str(crs) != "EPSG:4326"
    transformer = Transformer.from_crs(crs, "EPSG:4326", always_xy=True) if needs_reproject else None

    label_map = label_map.astype(np.int32)
    ids = np.unique(label_map[label_map > 0])
    scores = dict(zip(ids.tolist(), ndimage.mean(mask_prob, labels=label_map, index=ids), strict=True))
    features = []
    for geom, value in rasterio.features.shapes(label_map, transform=transform):
        if value < 1:
            continue
        if transformer:
            coords = geom["coordinates"]
            geom["coordinates"] = [[list(transformer.transform(x, y)) for x, y in ring] for ring in coords]
        properties = {"class": 1, "confidence": round(float(scores[int(value)]), 4)}
        features.append({"type": "Feature", "properties": properties, "geometry": geom})
    return features


def predict_chips(
    session: Any, img_paths: list[Path], threshold: float, h: float, min_instance_px: int, tta: bool
) -> dict[str, Any]:
    """The buildings in the chips as a GeoJSON FeatureCollection. The chips are stitched into one mosaic at their
    native resolution, predicted with overlapping windows and decoded once, so a building that crosses a chip border
    comes out as one polygon."""
    image, covered, transform, crs = mosaic(img_paths)
    mask_prob, centreness_prob = sliding_probabilities(session, image, tta)
    mask_prob[~covered] = 0.0  # no buildings in gaps between chips
    label_map = decode(mask_prob, centreness_prob, threshold, h, min_instance_px)
    return {"type": "FeatureCollection", "features": vectorize_instance_labels(label_map, mask_prob, transform, crs)}
