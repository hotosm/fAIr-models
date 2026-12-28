"""Single-pass RGB segmentation for tent footprints."""

from __future__ import annotations

import random

import numpy as np

BACKGROUND = 0
TENT = 1
IGNORE_INDEX = 255
CHANNELS = 3
CLASSES = 2
ENCODER = "resnet18"
IMAGE_MEAN = np.asarray((0.485, 0.456, 0.406), dtype=np.float32)
IMAGE_STD = np.asarray((0.229, 0.224, 0.225), dtype=np.float32)
TRAIN_ZOOM_FACTORS = (1, 2, 4)


def validate_mask(mask: np.ndarray, image_shape: tuple[int, int] | None = None) -> np.ndarray:
    """Check that a mask contains background, tent, or explicit ignore pixels."""
    mask = np.asarray(mask)
    if mask.ndim != 2 or mask.dtype != np.uint8:
        raise ValueError("Mask must be a two-dimensional uint8 array")
    if image_shape is not None and mask.shape != image_shape:
        raise ValueError("Image and mask dimensions differ")
    if not np.isin(mask, (BACKGROUND, TENT, IGNORE_INDEX)).all():
        raise ValueError("Mask contains a value outside 0, 1, and 255")
    return mask


def preprocess_rgb(image: np.ndarray) -> np.ndarray:
    """Normalize uint8 RGB pixels to a float32 CHW tensor without resampling."""
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] != CHANNELS or image.dtype != np.uint8:
        raise ValueError("Image must be a height-by-width-by-3 uint8 RGB array")
    if image.shape[0] == 0 or image.shape[1] == 0:
        raise ValueError("Image dimensions must be positive")
    normalized = (image.astype(np.float32) / 255.0 - IMAGE_MEAN) / IMAGE_STD
    return np.ascontiguousarray(normalized.transpose(2, 0, 1))


def joint_flip_rotate(
    image: np.ndarray,
    mask: np.ndarray,
    *,
    horizontal_flip: bool = False,
    vertical_flip: bool = False,
    quarter_turns: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply only exact pixel permutations to aligned RGB and label arrays."""
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] != CHANNELS or image.dtype != np.uint8:
        raise ValueError("Image must be a height-by-width-by-3 uint8 RGB array")
    mask = validate_mask(mask, image.shape[:2])
    if not isinstance(quarter_turns, int) or not 0 <= quarter_turns <= 3:
        raise ValueError("quarter_turns must be an integer from 0 through 3")
    if horizontal_flip:
        image, mask = np.flip(image, axis=1), np.flip(mask, axis=1)
    if vertical_flip:
        image, mask = np.flip(image, axis=0), np.flip(mask, axis=0)
    if quarter_turns:
        image, mask = np.rot90(image, quarter_turns), np.rot90(mask, quarter_turns)
    return np.ascontiguousarray(image), np.ascontiguousarray(mask)


def zoom_training_pair(
    image: np.ndarray, mask: np.ndarray, *, factor: int, randomizer: random.Random
) -> tuple[np.ndarray, np.ndarray]:
    """Enlarge a training crop with identical image and mask coordinates."""
    from PIL import Image

    if factor not in TRAIN_ZOOM_FACTORS or image.shape != (256, 256, 3) or mask.shape != (256, 256):
        raise ValueError("Invalid training zoom input")
    if factor == 1:
        return image, mask
    width = 256 // factor
    positive = np.argwhere(mask == TENT)
    if len(positive):
        center_y, center_x = positive[randomizer.randrange(len(positive))]
    else:
        center_y, center_x = randomizer.randrange(256), randomizer.randrange(256)
    left = max(0, min(256 - width, int(center_x) - width // 2))
    top = max(0, min(256 - width, int(center_y) - width // 2))
    box = (left, top, left + width, top + width)
    enlarged_image = np.asarray(
        Image.fromarray(image, "RGB").crop(box).resize((256, 256), Image.Resampling.BILINEAR), dtype=np.uint8
    )
    enlarged_mask = np.asarray(
        Image.fromarray(mask, "L").crop(box).resize((256, 256), Image.Resampling.NEAREST), dtype=np.uint8
    )
    if not np.isin(enlarged_mask, (0, TENT, IGNORE_INDEX)).all():
        raise ValueError("Training zoom changed mask classes")
    return enlarged_image, enlarged_mask


def build_model(*, pretrained: bool = True):
    """Build one ResNet18 U-Net with background and tent logits.

    Synthetic checks pass ``pretrained=False``. A future training run can request
    ImageNet encoder weights explicitly through the default setting.
    """
    import segmentation_models_pytorch as smp

    return smp.Unet(
        encoder_name=ENCODER,
        encoder_weights="imagenet" if pretrained else None,
        in_channels=CHANNELS,
        classes=CLASSES,
        activation=None,
        decoder_channels=(128, 64, 32, 16, 8),
    )


def _check_tensors(logits, target) -> None:
    import torch

    if not isinstance(logits, torch.Tensor) or not isinstance(target, torch.Tensor):
        raise TypeError("Logits and mask must be PyTorch tensors")
    if logits.ndim != 4 or logits.shape[1] != CLASSES or target.ndim != 3:
        raise ValueError("Expected logits [N,2,H,W] and masks [N,H,W]")
    if logits.shape[0] != target.shape[0] or logits.shape[2:] != target.shape[1:]:
        raise ValueError("Logits and mask dimensions differ")
    if target.dtype not in (torch.uint8, torch.int16, torch.int32, torch.int64):
        raise ValueError("Mask must use integer labels")
    if not bool(((target == BACKGROUND) | (target == TENT) | (target == IGNORE_INDEX)).all()):
        raise ValueError("Mask contains a value outside 0, 1, and 255")


def segmentation_loss(logits, target):
    """Combine cross-entropy and foreground Dice over known pixels only."""
    import torch
    import torch.nn.functional as functional

    _check_tensors(logits, target)
    known = target != IGNORE_INDEX
    if not bool(known.any()):
        return (logits * 0).sum()
    margin = logits[:, TENT] - logits[:, BACKGROUND]
    per_pixel = torch.where(target == TENT, functional.softplus(-margin), functional.softplus(margin))
    cross_entropy = (per_pixel * known).sum() / known.sum()
    tent_probability = torch.softmax(logits, dim=1)[:, TENT] * known
    tent_target = (target == TENT).to(tent_probability.dtype)
    intersection = (tent_probability * tent_target).sum(dim=(1, 2))
    denominator = (tent_probability + tent_target).sum(dim=(1, 2))
    dice = (2 * intersection + 1) / (denominator + 1)
    dice_loss = (1 - dice)[known.any(dim=(1, 2))].mean()
    return cross_entropy + dice_loss


def logits_to_mask(logits, *, confidence_threshold: float = 0.5):
    """Convert two-class logits into a binary tent mask."""
    import torch

    if not isinstance(logits, torch.Tensor) or logits.ndim != 4 or logits.shape[1] != CLASSES:
        raise ValueError("Expected logits [N,2,H,W]")
    if not 0.0 <= confidence_threshold <= 1.0:
        raise ValueError("confidence_threshold must be between zero and one, inclusive")
    probability = torch.softmax(logits, dim=1)[:, TENT]
    return (probability >= confidence_threshold).to(torch.uint8)


def _boundary_iou(prediction, target, known, radius: int) -> float | None:
    import torch.nn.functional as functional

    if not isinstance(radius, int) or radius < 1:
        raise ValueError("boundary_radius must be a positive integer")

    def erode(mask):
        value = mask.float().unsqueeze(1)
        return (-functional.max_pool2d(-value, 2 * radius + 1, stride=1, padding=radius)).squeeze(1).bool()

    eligible = erode(known)
    actual = (target == TENT) & known
    predicted = (prediction == TENT) & known
    actual_edge = actual & ~erode(actual) & eligible
    predicted_edge = predicted & ~erode(predicted) & eligible
    intersection = int((actual_edge & predicted_edge).sum().item())
    union = int((actual_edge | predicted_edge).sum().item())
    return intersection / union if union else None


def evaluate_pixels(
    logits,
    target,
    *,
    confidence_threshold: float = 0.5,
    boundary_radius: int = 2,
) -> dict[str, int | float | None]:
    """Count pixels and compute tent scores, excluding every ignored pixel."""
    _check_tensors(logits, target)
    prediction = logits_to_mask(logits, confidence_threshold=confidence_threshold)
    known = target != IGNORE_INDEX
    positive = target == TENT
    predicted = prediction == TENT
    tp = int((known & positive & predicted).sum().item())
    fp = int((known & ~positive & predicted).sum().item())
    fn = int((known & positive & ~predicted).sum().item())
    tn = int((known & ~positive & ~predicted).sum().item())
    union = tp + fp + fn
    return {
        "valid_pixels": tp + fp + fn + tn,
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "true_negative": tn,
        "tent_iou": tp / union if union else None,
        "tent_boundary_iou": _boundary_iou(prediction, target, known, boundary_radius),
        "tent_precision": tp / (tp + fp) if tp + fp else None,
        "tent_recall": tp / (tp + fn) if tp + fn else None,
    }
