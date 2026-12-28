"""Fine-tuning of the mosquito breeding site model with RF-DETR's own trainer."""

import csv
from pathlib import Path
from typing import Any

from .predict import CLASS_NAMES, RESOLUTION

# A gentler version of the augmentation the base model was trained with. Zooming in with Affine crops the image.
AUGMENTATIONS = {
    "HorizontalFlip": {"p": 0.5},
    "RandomRotate90": {"p": 0.5},
    "Affine": {
        "scale": (1.0, 1.4),
        "keep_ratio": True,
        "rotate": (-10, 10),
        "rotate_method": "ellipse",
        "fill": 114,
        "p": 0.5,
    },
    "ColorJitter": {"brightness": 0.2, "contrast": 0.2, "saturation": 0.2, "hue": 0.02, "p": 0.5},
    "GaussianBlur": {"blur_limit": (3, 5), "p": 0.1},
    "GaussNoise": {"std_range": (0.01, 0.03), "p": 0.1},
}


def create_model(weights: Path) -> Any:
    """The model on the CPU. Training still uses the GPU if there is one."""
    from rfdetr import RFDETRMedium

    return RFDETRMedium(pretrain_weights=weights, num_classes=len(CLASS_NAMES), resolution=RESOLUTION, device="cpu")


def finetune(weights: Path, dataset_dir: Path, out_dir: Path, hyperparameters: dict[str, Any], seed: int) -> Any:
    """Train on `train` and return the model of the epoch with the best mAP on `valid`."""
    learning_rate = hyperparameters.get("learning_rate", 5e-5)

    model = create_model(weights)
    model.train(
        dataset_dir=str(dataset_dir),
        output_dir=str(out_dir),
        epochs=hyperparameters.get("epochs", 20),
        batch_size=hyperparameters.get("batch_size", 4),
        lr=learning_rate,
        lr_encoder=learning_rate,  # RF-DETR lowers it layer by layer, down to 3 % in the first one
        warmup_epochs=hyperparameters.get("warmup_epochs", 5),
        aug_config=AUGMENTATIONS,
        multi_scale=False,
        scale_jitter=False,
        compute_val_loss=True,
        tensorboard=False,
        seed=seed,
    )
    return model


def read_loss_history(out_dir: Path) -> tuple[list[float], list[float]]:
    """Train and validation loss of each epoch, from the log that RF-DETR writes."""
    with (out_dir / "metrics.csv").open() as file:
        rows = list(csv.DictReader(file))
    train_losses = [float(row["train/loss"]) for row in rows if row["train/loss"]]
    val_losses = [float(row["val/loss"]) for row in rows if row["val/loss"]]
    return train_losses, val_losses
