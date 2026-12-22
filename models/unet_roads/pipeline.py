"""unet-roads: the ZenML pipelines that fine-tune the U-Net road segmenter in fAIr and predict offline.

Training burns road labels into a binary mask (polygons as drawn, centrelines buffered to a
road width) and fits the U-Net on it with BCE plus Dice loss, scoring the validation split
after every epoch and keeping the best weights. `predict.py` holds the prediction code, which
live serving imports without ZenML or MLflow; this module re-exports it.
"""

import io
import json
import os
import re
from pathlib import Path
from typing import Annotated, Any

import mlflow
from zenml import log_metadata, pipeline, step

from fair.stac.inputs import IMAGE_INPUT
from fair.utils.data import resolve_directory, resolve_path
from fair.zenml.instrumentation import log_evaluation_results, mlflow_training_context
from fair.zenml.materializers import CheckpointBytesMaterializer, ONNXMaterializer
from fair.zenml.metrics import log_baseline_metrics, log_loss_history

from .predict import DEFAULT_INFERENCE_PARAMS, MODEL_INPUT_SIZE, chip_paths
from .predict import postprocess as postprocess
from .predict import predict as predict
from .predict import preprocess as preprocess

MODEL_NAME = "unet-roads"
CLASS_NAMES = ("background", "road")
DEFAULT_ENCODER = "resnet34"
CHIP_NAME = re.compile(r"OAM-(\d+)-(\d+)-(\d+)")
# Fixed by the pipeline: users tune the exposed hyperparameters only.
SPLIT_SEED = 42
BLOCK_SIZE = 4
RELAXED_TOLERANCE_PX = 3
DEFAULT_ROAD_WIDTH_M = 6.0


def _label_geometries(dataset_labels: str) -> Any:
    """Road geometries from the dataset GeoJSON (assumed EPSG:4326), spatially indexed."""
    from shapely import STRtree
    from shapely.geometry import shape

    labels = resolve_directory(dataset_labels)
    label_file = labels if labels.is_file() else sorted(labels.rglob("*.geojson"))[0]
    data = json.loads(label_file.read_text())
    return STRtree([shape(f["geometry"]) for f in data.get("features", []) if f.get("geometry")])


def _metres_per_pixel(src: Any) -> float:
    """Ground width of one chip pixel, measured geodesically along the chip's top edge."""
    from pyproj import Geod, Transformer

    to_wgs84 = Transformer.from_crs(src.crs, "EPSG:4326", always_xy=True)
    (lon0, lon1), (lat0, lat1) = to_wgs84.transform([src.bounds.left, src.bounds.right], [src.bounds.top] * 2)
    _, _, distance = Geod(ellps="WGS84").inv(lon0, lat0, lon1, lat1)
    return distance / src.width


def _model_grid(src: Any) -> Any:
    """Geotransform of the chip resampled to the model's MODEL_INPUT_SIZE square grid."""
    from rasterio.transform import Affine

    return src.transform * Affine.scale(src.width / MODEL_INPUT_SIZE, src.height / MODEL_INPUT_SIZE)


def _road_mask(src: Any, roads: Any, road_width_m: float) -> Any:
    """Burn the indexed road labels near the chip into a model-grid uint8 mask.

    Polygon labels are burned as drawn. Line and point labels carry no width, so they
    are buffered to `road_width_m` first.
    """
    import numpy as np
    from pyproj import Transformer
    from rasterio.features import rasterize
    from rasterio.warp import transform_bounds
    from shapely.geometry import box
    from shapely.ops import transform as shapely_transform

    size = (MODEL_INPUT_SIZE, MODEL_INPUT_SIZE)
    # Widen the chip's lon/lat box by the road width (1e-5 degrees is about 1 m) so roads just outside still bleed in.
    margin = road_width_m * 1e-5
    west, south, east, north = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
    labels = roads.geometries.take(roads.query(box(west - margin, south - margin, east + margin, north + margin)))
    if not len(labels):
        return np.zeros(size, dtype=np.uint8)
    to_chip = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
    # Buffer in chip CRS units so the same code serves EPSG:4326 and EPSG:3857 chips.
    half_width = road_width_m / 2 / _metres_per_pixel(src) * abs(src.transform.a)
    shapes = []
    for label in labels:
        geometry = shapely_transform(lambda x, y, _z=None, t=to_chip: t.transform(x, y), label)
        if not geometry.geom_type.endswith("Polygon"):
            geometry = geometry.buffer(half_width)
        if not geometry.is_empty:
            shapes.append((geometry, 1))
    if not shapes:
        return np.zeros(size, dtype=np.uint8)
    return rasterize(shapes, out_shape=size, transform=_model_grid(src), dtype="uint8")


def _build_model(encoder_name: str, encoder_weights: str | None) -> Any:
    import segmentation_models_pytorch as smp

    return smp.Unet(encoder_name=encoder_name, encoder_weights=encoder_weights, in_channels=3, classes=1)


def _load_model(checkpoint: bytes) -> tuple[Any, str]:
    """Rebuild the U-Net from checkpoint bytes; returns the model in eval mode and its encoder name."""
    import torch

    state = torch.load(io.BytesIO(checkpoint), map_location="cpu", weights_only=False)
    model = _build_model(state["encoder_name"], None)
    model.load_state_dict(state["state_dict"])
    return model.eval(), state["encoder_name"]


def _checkpoint_bytes(model: Any, encoder_name: str) -> bytes:
    import torch

    buffer = io.BytesIO()
    torch.save(
        {"encoder_name": encoder_name, "state_dict": {k: v.cpu() for k, v in model.state_dict().items()}}, buffer
    )
    return buffer.getvalue()


def _read_weights(base_model_weights: str) -> bytes | None:
    """Checkpoint bytes from a local path or a remote file (https or s3); None when no base weights are given."""
    if not base_model_weights:
        return None
    return resolve_path(base_model_weights).read_bytes()


def _base_or_new_model(base_model_weights: str, hyperparameters: dict[str, Any]) -> tuple[Any, str]:
    """The base checkpoint when fAIr gives one, else a fresh U-Net (ImageNet encoder unless the tests say otherwise)."""
    weights = _read_weights(base_model_weights)
    if weights is not None:
        return _load_model(weights)
    encoder_name = hyperparameters.get("encoder_name", DEFAULT_ENCODER)
    return _build_model(encoder_name, hyperparameters.get("encoder_weights", "imagenet")).eval(), encoder_name


def _spatial_split(names: list[str], val_ratio: float, seed: int, block_size: int) -> tuple[list[str], list[str]]:
    """Hold out whole blocks of neighbouring tiles; chips with unparsable names form their own block."""
    import random

    blocks: dict[Any, list[str]] = {}
    for name in names:
        match = CHIP_NAME.search(name)
        key = (int(match[1]) // block_size, int(match[2]) // block_size) if match else name
        blocks.setdefault(key, []).append(name)

    keys = sorted(blocks, key=str)
    random.Random(seed).shuffle(keys)
    val_target = max(1, round(len(names) * val_ratio))
    val: list[str] = []
    for key in keys:
        if len(val) >= val_target:
            break
        # Skip a block that would leave nothing to train on, and one that overshoots the target by more than it
        # closes the gap (on a small AOI a single block can hold most of the chips).
        if len(val) + len(blocks[key]) >= len(names):
            continue
        if abs(len(val) + len(blocks[key]) - val_target) <= abs(len(val) - val_target):
            val.extend(blocks[key])
    if not val and block_size > 1:
        # Too few blocks to hold one out (small AOIs): fall back to holding out single chips.
        return _spatial_split(names, val_ratio, seed, 1)
    val_set = set(val)
    return sorted(n for n in names if n not in val_set), sorted(val)


def _load_xy(chips: list[Path], roads: Any, road_width_m: float) -> tuple[Any, Any]:
    """Stack chips into (N, 3, 256, 256) float32 images and (N, 1, 256, 256) float32 road masks."""
    import numpy as np
    import rasterio

    images, masks = [], []
    for chip_path in chips:
        images.append(preprocess(chip_path)[0])
        with rasterio.open(chip_path) as src:
            masks.append(_road_mask(src, roads, road_width_m)[np.newaxis].astype(np.float32))
    if not images:
        size = (0, 1, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE)
        return np.zeros((0, 3, *size[2:]), dtype=np.float32), np.zeros(size, dtype=np.float32)
    return np.stack(images), np.stack(masks)


def _split_chips(dataset_chips: dict[str, str], split_info: dict[str, Any], split: str) -> list[Path]:
    names = set(split_info.get(f"{split}_chip_names", []))
    return [p for p in chip_paths(dataset_chips[IMAGE_INPUT]) if p.name in names]


def _relaxed_scores(pred: Any, truth: Any, tolerance_px: int) -> tuple[float, float]:
    """Precision and recall of the road masks' skeletons, counting matches within `tolerance_px` pixels.

    Comparing centrelines rather than pixels keeps the score independent of road width.
    """
    import numpy as np
    from scipy.ndimage import binary_dilation
    from skimage.morphology import skeletonize

    pred_sk, truth_sk = skeletonize(pred), skeletonize(truth)
    footprint = np.ones((2 * tolerance_px + 1, 2 * tolerance_px + 1), dtype=bool)
    matched_pred = (pred_sk & binary_dilation(truth_sk, footprint)).sum()
    matched_truth = (truth_sk & binary_dilation(pred_sk, footprint)).sum()
    precision = matched_pred / pred_sk.sum() if pred_sk.any() else 0.0
    recall = matched_truth / truth_sk.sum() if truth_sk.any() else 0.0
    return float(precision), float(recall)


def _probabilities(model: Any, x: Any, batch_size: int) -> Any:
    """Road probabilities (N, 256, 256) of the images, run in batches on the CPU."""
    import numpy as np
    import torch

    if not len(x):
        return np.zeros((0, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE), dtype=np.float32)
    model = model.cpu().eval()
    with torch.no_grad():
        return np.concatenate(
            [
                torch.sigmoid(model(torch.from_numpy(x[i : i + batch_size]))).numpy()[:, 0]
                for i in range(0, len(x), batch_size)
            ]
        )


def _score(model: Any, x: Any, y: Any, threshold: float, batch_size: int) -> dict[str, float]:
    """Road pixel IoU and relaxed centreline precision, recall and F1 of the model on (x, y)."""
    import numpy as np

    pred, truth = _probabilities(model, x, batch_size) >= threshold, y[:, 0].astype(bool)
    scores = [_relaxed_scores(p, t, RELAXED_TOLERANCE_PX) for p, t in zip(pred, truth, strict=True)]
    precision = float(np.mean([s[0] for s in scores])) if scores else 0.0
    recall = float(np.mean([s[1] for s in scores])) if scores else 0.0
    union = (pred | truth).sum()
    return {
        "iou_road": float((pred & truth).sum() / union) if union else 0.0,
        "relaxed_precision": precision,
        "relaxed_recall": recall,
        "relaxed_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
    }


@step
def split_dataset(
    dataset_chips: dict[str, str],
    dataset_labels: str,
    hyperparameters: dict[str, Any],
) -> Annotated[dict[str, Any], "split_info"]:
    """Hold out spatial blocks of neighbouring OAM tiles so a road never straddles train and val."""
    names = [p.name for p in chip_paths(dataset_chips[IMAGE_INPUT])]
    val_ratio = float(hyperparameters.get("val_ratio", 0.2))
    seed = int(hyperparameters.get("split_seed", SPLIT_SEED))
    block_size = int(hyperparameters.get("block_size", BLOCK_SIZE))
    train_names, val_names = _spatial_split(names, val_ratio, seed, block_size)
    info = {
        "strategy": "spatial",
        "val_ratio": val_ratio,
        "seed": seed,
        "block_size": block_size,
        "train_count": len(train_names),
        "val_count": len(val_names),
        "train_chip_names": train_names,
        "val_chip_names": val_names,
        "description": f"Blocks of {block_size}x{block_size} neighbouring tiles are held out together.",
    }
    log_metadata(metadata={"fair/split": info})
    return info


def augment_batch(xb: Any, yb: Any, rng: Any, photometric: bool = True) -> tuple[Any, Any]:
    """Random flips, right-angle turns and, with `photometric`, zoom and colour jitter on a (N, 3, H, W) batch.

    Roads have no preferred orientation, so geometry is always augmented. The colour jitter
    (brightness, contrast, saturation, gamma, channel shift, noise) and zoom make the model
    learn road *shape* rather than the colours of one imagery source, which matters when a
    satellite-trained model is applied to drone imagery.
    """
    import torch
    import torch.nn.functional as functional

    if rng.random() < 0.5:
        xb, yb = xb.flip(-1), yb.flip(-1)
    turns = int(rng.integers(4))
    xb, yb = xb.rot90(turns, (-2, -1)).contiguous(), yb.rot90(turns, (-2, -1)).contiguous()
    if not photometric:
        return xb, yb
    n, _, h, w = xb.shape
    if rng.random() < 0.5:
        size = int(h * rng.uniform(0.7, 1.0))
        top, left = int(rng.integers(h - size + 1)), int(rng.integers(w - size + 1))
        window = (slice(None), slice(None), slice(top, top + size), slice(left, left + size))
        xb = functional.interpolate(xb[window], size=(h, w), mode="bilinear", align_corners=False)
        yb = (functional.interpolate(yb[window], size=(h, w), mode="nearest") > 0.5).float()
    device = xb.device
    brightness = torch.empty(n, 1, 1, 1, device=device).uniform_(-0.15, 0.15)
    contrast = torch.empty(n, 1, 1, 1, device=device).uniform_(0.7, 1.3)
    saturation = torch.empty(n, 1, 1, 1, device=device).uniform_(0.6, 1.4)
    gamma = torch.empty(n, 1, 1, 1, device=device).uniform_(0.7, 1.4)
    shift = torch.empty(n, 3, 1, 1, device=device).uniform_(-0.06, 0.06)
    gray = xb.mean(1, keepdim=True)
    xb = gray + (xb - gray) * saturation
    mean = xb.mean((1, 2, 3), keepdim=True)
    xb = ((xb - mean) * contrast + mean + brightness + shift).clamp(0, 1).pow(gamma)
    if rng.random() < 0.3:
        xb = xb + torch.randn_like(xb) * 0.02
    return xb.clamp(0, 1), yb


def _train_mode(model: Any) -> None:
    """Training mode with the encoder's batch norm kept in eval: small fine-tune batches give noisy statistics."""
    import torch

    model.train()
    for layer in model.encoder.modules():
        if isinstance(layer, torch.nn.BatchNorm2d):
            layer.eval()


@step(output_materializers={"trained_model_artifact": CheckpointBytesMaterializer})
def train_model(
    dataset_chips: dict[str, str],
    dataset_labels: str,
    base_model_weights: str,
    hyperparameters: dict[str, Any],
    split_info: dict[str, Any],
    num_classes: int = 2,
    model_name: str | None = None,
    base_model_id: str | None = None,
    dataset_id: str | None = None,
) -> Annotated[bytes, "trained_model_artifact"]:
    """Fine-tune the U-Net on the train split and return the weights that score best on the val split.

    The loss is BCE plus Dice, with geometric and colour augmentation. The encoder learns at a
    tenth of the decoder's rate and keeps its batch norm statistics. The val relaxed F1 is
    scored after every epoch, starting with the base weights, so the returned checkpoint is
    never worse than the base model on the user's validation data.
    """
    import numpy as np
    import segmentation_models_pytorch as smp
    import torch

    seed = int(split_info.get("seed", SPLIT_SEED))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    roads = _label_geometries(dataset_labels)
    road_width_m = float(hyperparameters.get("road_width_m", DEFAULT_ROAD_WIDTH_M))
    x, y = _load_xy(_split_chips(dataset_chips, split_info, "train"), roads, road_width_m)
    x_val, y_val = _load_xy(_split_chips(dataset_chips, split_info, "val"), roads, road_width_m)

    model, encoder_name = _base_or_new_model(base_model_weights, hyperparameters)
    threshold = float(DEFAULT_INFERENCE_PARAMS["confidence_threshold"])
    batch_size = int(hyperparameters.get("batch_size", 8))
    best_score = _score(model, x_val, y_val, threshold, batch_size)["relaxed_f1"]
    best_weights = _checkpoint_bytes(model, encoder_name)

    use_cuda = torch.cuda.is_available() and os.environ.get("FAIR_FORCE_CPU") != "1"
    device = "cuda" if use_cuda else "cpu"
    model = model.to(device)
    learning_rate = float(hyperparameters.get("learning_rate", 5e-5))
    encoder = [p for n, p in model.named_parameters() if n.startswith("encoder.")]
    decoder = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    optimizer = torch.optim.AdamW(
        [{"params": encoder, "lr": learning_rate / 10}, {"params": decoder, "lr": learning_rate}]
    )
    bce, dice = torch.nn.BCEWithLogitsLoss(), smp.losses.DiceLoss(mode="binary")
    photometric = bool(hyperparameters.get("photometric_augment", True))

    def mean_loss(images: Any, masks: Any) -> float:
        total = 0.0
        with torch.no_grad():
            for start in range(0, len(images), batch_size):
                xb = torch.from_numpy(images[start : start + batch_size]).to(device)
                yb = torch.from_numpy(masks[start : start + batch_size]).to(device)
                logits = model(xb)
                total += (bce(logits, yb) + dice(logits, yb)).item() * len(xb)
        return total / max(len(images), 1)

    train_losses: list[float] = []
    val_losses: list[float] = []
    with mlflow_training_context(hyperparameters, model_name, base_model_id, dataset_id):
        for epoch in range(int(hyperparameters.get("epochs", 20))):
            _train_mode(model)
            order, epoch_loss = rng.permutation(len(x)), 0.0
            for start in range(0, len(x), batch_size):
                idx = order[start : start + batch_size]
                xb, yb = torch.from_numpy(x[idx]).to(device), torch.from_numpy(y[idx]).to(device)
                xb, yb = augment_batch(xb, yb, rng, photometric=photometric)
                logits = model(xb)
                loss = bce(logits, yb) + dice(logits, yb)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * len(idx)
            model.eval()
            train_losses.append(epoch_loss / max(len(x), 1))
            val_losses.append(mean_loss(x_val, y_val))
            score = _score(model, x_val, y_val, threshold, batch_size)["relaxed_f1"]
            model = model.to(device)
            mlflow.log_metric("train_loss", train_losses[-1], step=epoch)
            mlflow.log_metric("val_loss", val_losses[-1], step=epoch)
            mlflow.log_metric("val_relaxed_f1", score, step=epoch)
            if score > best_score:
                best_score, best_weights = score, _checkpoint_bytes(model, encoder_name)
    log_loss_history(train_losses, val_losses)
    return best_weights


@step
def evaluate_model(
    trained_model: bytes,
    dataset_chips: dict[str, str],
    dataset_labels: str,
    hyperparameters: dict[str, Any],
    split_info: dict[str, Any],
    base_model_weights: str = "",
    class_names: list[str] | None = None,
) -> Annotated[dict[str, Any], "metrics"]:
    """Road pixel IoU and relaxed centreline precision, recall and F1 of the fine-tuned model, and of the base
    model on the same chips, on the test split when `split_info` has one and otherwise on val."""
    split = "test" if split_info.get("test_chip_names") else "val"
    road_width_m = float(hyperparameters.get("road_width_m", DEFAULT_ROAD_WIDTH_M))
    x, y = _load_xy(_split_chips(dataset_chips, split_info, split), _label_geometries(dataset_labels), road_width_m)
    threshold = float(hyperparameters.get("confidence_threshold", DEFAULT_INFERENCE_PARAMS["confidence_threshold"]))
    batch_size = int(hyperparameters.get("batch_size", 8))

    model, _ = _load_model(trained_model)
    metrics = _score(model, x, y, threshold, batch_size)
    log_evaluation_results(metrics)
    baseline, _ = _base_or_new_model(base_model_weights, hyperparameters)
    log_baseline_metrics(_score(baseline, x, y, threshold, batch_size))
    return metrics


@step(output_materializers={"onnx_model": ONNXMaterializer})
def export_onnx(trained_model: bytes) -> Annotated[bytes, "onnx_model"]:
    """Export the U-Net to single-file ONNX bytes."""
    import tempfile

    import onnx
    import torch

    model, _ = _load_model(trained_model)
    # The serving runtime feeds one chip at a time, so export at batch 1.
    dummy = torch.randn(1, 3, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE)
    with tempfile.TemporaryDirectory() as tmpdir:
        path = str(Path(tmpdir) / "model.onnx")
        torch.onnx.export(model, (dummy,), path, input_names=["image"], output_names=["logits"], dynamo=True)
        # Dynamo writes weights to a sidecar `.onnx.data`; inline so the returned bytes are self-contained.
        onnx.save(onnx.load(path), path, save_as_external_data=False)
        onnx.checker.check_model(path)
        return Path(path).read_bytes()


@step
def run_inference(
    model_uri: str,
    input_images: dict[str, str],
    inference_params: dict[str, Any],
) -> Annotated[dict[str, Any], "predictions"]:
    from fair.serve.base import load_session

    return predict(load_session(model_uri), input_images, inference_params)


@pipeline
def training_pipeline(
    base_model_weights: str,
    dataset_chips: dict[str, str],
    dataset_labels: str,
    num_classes: int,
    hyperparameters: dict[str, Any],
) -> None:
    split_info = split_dataset(
        dataset_chips=dataset_chips,
        dataset_labels=dataset_labels,
        hyperparameters=hyperparameters,
    )
    trained_model = train_model(
        dataset_chips=dataset_chips,
        dataset_labels=dataset_labels,
        base_model_weights=base_model_weights,
        hyperparameters=hyperparameters,
        split_info=split_info,
        num_classes=num_classes,
    )
    evaluate_model(
        trained_model=trained_model,
        dataset_chips=dataset_chips,
        dataset_labels=dataset_labels,
        hyperparameters=hyperparameters,
        split_info=split_info,
        base_model_weights=base_model_weights,
    )
    export_onnx(trained_model=trained_model)


@pipeline
def inference_pipeline(
    model_uri: str,
    input_images: dict[str, str],
    inference_params: dict[str, Any],
) -> None:
    run_inference(model_uri=model_uri, input_images=input_images, inference_params=inference_params)
