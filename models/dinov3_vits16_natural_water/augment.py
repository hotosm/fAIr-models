"""Training augmentation: the R5 base geometric pipeline only, image, mask and valid moving together.

Every draw: horizontal flip (p 0.5), vertical flip (p 0.5), rotation by k x 90 degrees (k uniform in 0..3), then at
most one scale step: a crop of 50-100% of the side resized back to 256 px (p 0.5) or, when no crop was applied, a
zoom out by 0.75-1.0 reflect-padded back to 256 px (p 0.5). There is no colour, texture or other photometric change.
"""

import numpy as np

HFLIP_P = 0.5
VFLIP_P = 0.5
SCALE_CROP_P = 0.5
SCALE_CROP_SIDE = (0.50, 1.0)
ZOOM_OUT_P = 0.5
ZOOM_OUT_SCALE = (0.75, 1.0)
STEPS = ("hflip", "vflip", "rot90", "scale_crop", "zoom_out")


def _resize_img(img: np.ndarray, h: int, w: int) -> np.ndarray:
    """Float (H, W, 3) image resized with bilinear interpolation (antialiased when shrinking)."""
    import torch
    import torch.nn.functional as F

    t = torch.from_numpy(np.ascontiguousarray(img, dtype=np.float32)).permute(2, 0, 1)[None]
    down = h < img.shape[0] or w < img.shape[1]
    t = F.interpolate(t, size=(h, w), mode="bilinear", align_corners=False, antialias=down)
    return t[0].permute(1, 2, 0).numpy()


def _resize_mask(m: np.ndarray, h: int, w: int) -> np.ndarray:
    """Boolean mask resized with nearest neighbour, so it stays binary."""
    import torch
    import torch.nn.functional as F

    t = torch.from_numpy(np.ascontiguousarray(m).astype(np.float32))[None, None]
    return F.interpolate(t, size=(h, w), mode="nearest")[0, 0].numpy() > 0.5


def _crop_resize(
    img: np.ndarray, mask: np.ndarray, valid: np.ndarray, side: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = mask.shape
    ch, cw = max(8, round(h * side)), max(8, round(w * side))
    if ch >= h and cw >= w:
        return img, mask, valid
    top, left = int(rng.integers(0, h - ch + 1)), int(rng.integers(0, w - cw + 1))
    sl = (slice(top, top + ch), slice(left, left + cw))
    return _resize_img(img[sl], h, w), _resize_mask(mask[sl], h, w), _resize_mask(valid[sl], h, w)


def _zoom_out(
    img: np.ndarray, mask: np.ndarray, valid: np.ndarray, scale: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Downscale by `scale` and reflect-pad back to the original size at a random offset (a coarser GSD)."""
    h, w = mask.shape
    sh, sw = max(8, round(h * scale)), max(8, round(w * scale))
    if sh >= h and sw >= w:
        return img, mask, valid
    img, mask, valid = _resize_img(img, sh, sw), _resize_mask(mask, sh, sw), _resize_mask(valid, sh, sw)
    top, left = int(rng.integers(0, h - sh + 1)), int(rng.integers(0, w - sw + 1))
    pad = ((top, h - sh - top), (left, w - sw - left))
    return (
        np.pad(img, (*pad, (0, 0)), mode="reflect"),
        np.pad(mask, pad, mode="reflect"),
        np.pad(valid, pad, mode="reflect"),
    )


def base_geometric(
    img: np.ndarray, mask: np.ndarray, valid: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """One R5 draw on a float (H, W, 3) image in [0, 1] and its boolean mask and valid mask. Returns the three arrays
    and the names of the steps applied."""
    steps: list[str] = []
    if rng.random() < HFLIP_P:
        img, mask, valid = img[:, ::-1], mask[:, ::-1], valid[:, ::-1]
        steps.append("hflip")
    if rng.random() < VFLIP_P:
        img, mask, valid = img[::-1], mask[::-1], valid[::-1]
        steps.append("vflip")
    k = int(rng.integers(4))
    if k:
        img, mask, valid = (np.rot90(a, k, axes=(0, 1)) for a in (img, mask, valid))
        steps.append("rot90")
    if rng.random() < SCALE_CROP_P:
        img, mask, valid = _crop_resize(img, mask, valid, float(rng.uniform(*SCALE_CROP_SIDE)), rng)
        steps.append("scale_crop")
    elif rng.random() < ZOOM_OUT_P:
        img, mask, valid = _zoom_out(img, mask, valid, float(rng.uniform(*ZOOM_OUT_SCALE)), rng)
        steps.append("zoom_out")
    return np.ascontiguousarray(img), np.ascontiguousarray(mask), np.ascontiguousarray(valid), steps
