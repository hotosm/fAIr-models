"""Training-only RGB degradation and paired crop augmentation.

Scale sampling uses existing chip context only; it never reads neighboring splits.
"""

import math
import random

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

RESOLUTION_AUGMENTATION = {
    "clean_probability": 0.25,
    "scale_probability": 0.35,
    "crop_fraction_min": 0.8,
    "crop_fraction_max": 1.0,
    "blur_probability": 0.2,
    "blur_radius_min": 0.2,
    "blur_radius_max": 0.8,
    "detail_probability": 0.25,
    "detail_fraction_min": 0.65,
    "detail_fraction_max": 1.0,
}


def augmentation_settings(values):
    unknown = set(values) - set(RESOLUTION_AUGMENTATION)
    if unknown:
        raise ValueError(f"Unknown augmentation settings: {sorted(unknown)}")
    settings = dict(RESOLUTION_AUGMENTATION, **values)
    for name, value in settings.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number")
        if name.endswith("probability") and not 0 <= value <= 1:
            raise ValueError(f"{name} must be in [0, 1]")
    for prefix in ("crop_fraction", "detail_fraction"):
        if not 0 < settings[prefix + "_min"] <= settings[prefix + "_max"] <= 1:
            raise ValueError(f"{prefix} must satisfy 0 < min <= max <= 1")
    if not 0 <= settings["blur_radius_min"] <= settings["blur_radius_max"]:
        raise ValueError("Blur radius must satisfy 0 <= min <= max")
    return settings


def augment_training_pair(rgb, target, settings, rng=random):
    """Return HWC uint8 RGB and a categorical mask with the original dimensions.

    Probabilities after the clean gate are conditional on an augmented sample.
    Crop/flip/rotation operations affect both arrays. All other changes affect RGB.
    """
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected uint8 HWC RGB")
    if target.dtype != np.uint8 or target.shape != rgb.shape[:2]:
        raise ValueError("Expected an aligned uint8 categorical mask")
    if rng.random() < settings["clean_probability"]:
        return rgb.copy(), target.copy()

    height, width = target.shape
    if rng.random() < settings["scale_probability"]:
        fraction = rng.uniform(settings["crop_fraction_min"], settings["crop_fraction_max"])
        crop_height = max(1, round(height * fraction))
        crop_width = max(1, round(width * fraction))
        top = rng.randint(0, height - crop_height)
        left = rng.randint(0, width - crop_width)
        rgb_crop = rgb[top : top + crop_height, left : left + crop_width]
        mask_crop = target[top : top + crop_height, left : left + crop_width]
        rgb = np.asarray(Image.fromarray(rgb_crop).resize((width, height), Image.Resampling.BILINEAR))
        target = np.asarray(Image.fromarray(mask_crop).resize((width, height), Image.Resampling.NEAREST))

    if rng.random() < 0.5:
        rgb, target = rgb[:, ::-1], target[:, ::-1]
    if rng.random() < 0.5:
        rgb, target = rgb[::-1], target[::-1]
    # Square training chips permit quarter-turns without changing batch shapes.
    turns = rng.randrange(4) if height == width else rng.choice((0, 2))
    rgb, target = np.rot90(rgb, turns), np.rot90(target, turns)
    image = Image.fromarray(np.ascontiguousarray(rgb))
    image = ImageEnhance.Brightness(image).enhance(rng.uniform(0.9, 1.1))
    image = ImageEnhance.Contrast(image).enhance(rng.uniform(0.9, 1.1))
    image = ImageEnhance.Color(image).enhance(rng.uniform(0.95, 1.05))

    if rng.random() < settings["detail_probability"]:
        fraction = rng.uniform(settings["detail_fraction_min"], settings["detail_fraction_max"])
        reduced_size = (
            max(1, round(width * fraction)),
            max(1, round(height * fraction)),
        )
        image = image.resize(reduced_size, Image.Resampling.BOX)
        image = image.resize((width, height), Image.Resampling.BILINEAR)
    if rng.random() < settings["blur_probability"]:
        radius = rng.uniform(settings["blur_radius_min"], settings["blur_radius_max"])
        image = image.filter(ImageFilter.GaussianBlur(radius))
    return np.asarray(image).copy(), np.ascontiguousarray(target)
