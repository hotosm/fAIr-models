"""lundai-convnext-buildings: a frozen DINOv3 ConvNeXt-T and a decoder trained on its features.

The decoder predicts the building interior and perimeter, and a vector field pointing towards each building's centre.
The buildings are found by following the vectors, and outlined with straight, square walls.

The base model is v1.1-a of LundAISociety/hot-models. Fine-tuning trains only the decoder's output head on the user's
chips (`train.py`); see README.md.
"""

import tempfile
from pathlib import Path
from typing import Annotated, Any

from zenml import log_metadata, pipeline, step

from fair.stac.inputs import IMAGE_INPUT
from fair.utils.data import resolve_directory
from fair.zenml.instrumentation import log_evaluation_results, mlflow_training_context
from fair.zenml.materializers import ONNXMaterializer
from fair.zenml.metrics import log_baseline_metrics, log_loss_history

MODEL_NAME = "lundai-convnext-buildings"
DEFAULT_HYPERPARAMETERS: dict[str, Any] = {
    "epochs": 50,
    "early_stop_patience": 10,
    "samples_per_epoch": 48,
    "batch_size": 8,
    "learning_rate": 2e-4,
    "weight_decay": 1e-4,
    "l2_to_base": 3e-3,
    "val_ratio": 0.2,
    "split_seed": 42,
    "block_size": 4,
    "tune_postprocess_trials": 15,
}


def _hp(hyperparameters: dict[str, Any], key: str) -> Any:
    return hyperparameters.get(key, DEFAULT_HYPERPARAMETERS[key])


def _download_checkpoint(url: str) -> Path:
    """The checkpoint at `url` (https, s3 or a local path) as a local file."""
    from upath import UPath

    source = UPath(url)
    if not source.protocol or source.protocol == "file":
        return Path(source.path)
    local = Path(tempfile.mkdtemp()) / (source.name or "checkpoint.pt")
    local.write_bytes(source.read_bytes())
    return local


def _session_runner(session: Any) -> Any:
    """A `post.Run` on an onnxruntime session. It feeds the windows in batches the graph accepts: the graph's batch
    size if that is fixed, otherwise all at once."""
    import numpy as np

    first = session.get_inputs()[0]
    fixed = first.shape[0] if isinstance(first.shape[0], int) else None

    def run(x: np.ndarray) -> np.ndarray:
        step = fixed or len(x)
        return np.concatenate([session.run(None, {first.name: x[i : i + step]})[0] for i in range(0, len(x), step)])

    return run


def predict(session: Any, input_images: dict[str, str], params: dict[str, Any]) -> dict[str, Any]:
    """The buildings in the chips of `input_images["image"]` as a GeoJSON FeatureCollection in lon/lat. The chips are
    put together into one image first, so a building across chips comes out whole."""
    from . import data, post

    chips = data.chip_paths(Path(resolve_directory(input_images[IMAGE_INPUT], "*.tif*")))
    if not chips:
        return {"type": "FeatureCollection", "features": []}
    image = data.at_model_gsd(data.mosaic(chips))
    features = post.predict_image(_session_runner(session), image, post.Settings.from_params(params))
    return {"type": "FeatureCollection", "features": features}


def preprocess(image_path: Any) -> Any:
    """A chip -> the model's input: the chip at the model's resolution, cut into 256 px windows, ImageNet-normalised
    float32 NCHW."""
    import numpy as np

    from . import data

    image = data.at_model_gsd(data.read(Path(image_path)))
    rgb = data.padded(image.rgb)
    h, w, _ = rgb.shape
    windows = [
        rgb[r : r + data.CHIP, c : c + data.CHIP] for r in data.starts(h, data.CHIP) for c in data.starts(w, data.CHIP)
    ]
    return data.normalise(np.stack(windows))


def postprocess(raw_output: Any, params: dict[str, Any] | None = None) -> Any:
    """The model's maps (4, H, W) as probabilities or uint8 -> [(building polygon in the maps' pixels, score)]."""
    import numpy as np
    from affine import Affine

    from . import post

    maps = np.asarray(raw_output)
    if maps.dtype != np.uint8:
        maps = np.rint(np.clip(maps, 0, 1) * 255).astype(np.uint8)
    return post.vectorise(maps, Affine.identity(), post.Settings.from_params(params))


@step
def split_dataset(
    dataset_chips: dict[str, str],
    dataset_labels: str,
    hyperparameters: dict[str, Any],
) -> Annotated[dict[str, Any], "split_info"]:
    """Spatial split: chips named OAM-x-y-z are grouped into blocks of block_size x block_size tiles, and whole blocks
    go to val until val_ratio of the chips are there. Other names, or a single block, fall back to a seeded random split
    of the chips."""
    import random
    import re

    from . import data

    val_ratio = float(_hp(hyperparameters, "val_ratio"))
    seed = int(_hp(hyperparameters, "split_seed"))
    block_size = int(_hp(hyperparameters, "block_size"))
    names = [p.name for p in data.chip_paths(Path(resolve_directory(dataset_chips[IMAGE_INPUT], "*.tif*")))]
    if len(names) < 2:
        raise ValueError(f"need at least 2 chips to split, got {len(names)}")
    want = max(1, round(len(names) * val_ratio))

    blocks: dict[Any, list[str]] = {}
    for name in names:
        m = re.match(r"OAM-(\d+)-(\d+)-(\d+)", name)
        key = (int(m[1]) // block_size, int(m[2]) // block_size, int(m[3])) if m else None
        blocks.setdefault(key, []).append(name)
    rng = random.Random(seed)
    if None not in blocks and len(blocks) > 1:
        strategy = "spatial"
        order = sorted(blocks)
        rng.shuffle(order)
        val: list[str] = []
        for key in order[:-1]:  # the last block stays in train
            if len(val) >= want:
                break
            val += blocks[key]
    else:
        strategy = "random"
        shuffled = sorted(names)
        rng.shuffle(shuffled)
        val = shuffled[: min(want, len(names) - 1)]
    val_set = set(val)
    train = [n for n in names if n not in val_set]

    info = {
        "strategy": strategy,
        "val_ratio": len(val) / len(names),
        "seed": seed,
        "block_size": block_size,
        "train_count": len(train),
        "val_count": len(val),
        "train_chip_names": train,
        "val_chip_names": sorted(val_set),
        "description": (
            "Whole blocks of block_size x block_size OAM tiles go to val until val_ratio of the chips are there"
            if strategy == "spatial"
            else "Seeded random split of the chips (no OAM-x-y-z names, or a single block)"
        ),
    }
    log_metadata(metadata={"fair/split": info})
    return info


@step
def train_model(
    dataset_chips: dict[str, str],
    dataset_labels: str,
    base_model_weights: str,
    hyperparameters: dict[str, Any],
    split_info: dict[str, Any],
    num_classes: int,
    model_name: str | None = None,
    base_model_id: str | None = None,
    dataset_id: str | None = None,
) -> Annotated[Any, "trained_model_artifact"]:
    """Fine-tune the decoder's output head on the train split, keeping the epoch with the lowest val loss."""
    import mlflow

    from . import data, net, train

    chips_dir = Path(resolve_directory(dataset_chips[IMAGE_INPUT], "*.tif*"))
    labels = data.Labels(data.read_labels(data.labels_file(Path(resolve_directory(dataset_labels, "*.geojson")))))
    model = net.load(_download_checkpoint(base_model_weights))
    val_names = split_info["val_chip_names"]

    def on_epoch(epoch: int, train_loss: float, val_loss: float | None) -> None:
        mlflow.log_metric("train_loss", train_loss, step=epoch)  # ty: ignore[possibly-missing-attribute]
        if val_loss is not None:
            mlflow.log_metric("val_loss", val_loss, step=epoch)  # ty: ignore[possibly-missing-attribute]

    with mlflow_training_context(hyperparameters, model_name, base_model_id, dataset_id):
        result = train.fit(
            model,
            train.samples(chips_dir, split_info["train_chip_names"], labels),
            train.samples(chips_dir, val_names, labels) if val_names else None,
            epochs=int(_hp(hyperparameters, "epochs")),
            samples_per_epoch=int(_hp(hyperparameters, "samples_per_epoch")),
            batch_size=int(_hp(hyperparameters, "batch_size")),
            learning_rate=float(_hp(hyperparameters, "learning_rate")),
            weight_decay=float(_hp(hyperparameters, "weight_decay")),
            l2_to_base=float(_hp(hyperparameters, "l2_to_base")),
            patience=int(_hp(hyperparameters, "early_stop_patience")),
            on_epoch=on_epoch,
        )
    log_metadata(metadata={"fair/finetune": {"chosen_epoch": result.chosen, "epochs_run": len(result.losses)}})
    log_loss_history(*train.loss_history(result))
    return model.cpu().eval()


@step
def evaluate_model(
    trained_model: Any,
    dataset_chips: dict[str, str],
    dataset_labels: str,
    hyperparameters: dict[str, Any],
    split_info: dict[str, Any],
    base_model_weights: str,
    num_classes: int = 2,
    class_names: list[str] | None = None,
) -> Annotated[dict[str, Any], "metrics"]:
    """Pixel IoU and instance precision / recall / F1 / panoptic quality on the val split, with the default inference
    parameters, for the fine-tuned model and, as its baseline, the base model."""
    from . import data, net, post, train

    chips_dir = Path(resolve_directory(dataset_chips[IMAGE_INPUT], "*.tif*"))
    labels = data.Labels(data.read_labels(data.labels_file(Path(resolve_directory(dataset_labels, "*.geojson")))))
    val_names = split_info["val_chip_names"]
    metrics = train.evaluate(train.torch_runner(trained_model), chips_dir, val_names, labels, post.Settings())
    log_evaluation_results(metrics)
    base = net.load(_download_checkpoint(base_model_weights))
    log_baseline_metrics(train.evaluate(train.torch_runner(base), chips_dir, val_names, labels, post.Settings()))
    return metrics


@step
def tune_postprocess(
    trained_model: Any,
    dataset_chips: dict[str, str],
    dataset_labels: str,
    hyperparameters: dict[str, Any],
    split_info: dict[str, Any],
) -> Annotated[dict[str, Any], "recommended_inference_params"]:
    """The inference parameters fitted to the train chips with Optuna and kept only if they beat the defaults on val
    (tune.py)."""
    from . import data, train, tune

    chips_dir = Path(resolve_directory(dataset_chips[IMAGE_INPUT], "*.tif*"))
    labels = data.Labels(data.read_labels(data.labels_file(Path(resolve_directory(dataset_labels, "*.geojson")))))
    result = tune.tune(
        train.torch_runner(trained_model),
        chips_dir,
        split_info["train_chip_names"],
        split_info["val_chip_names"],
        labels,
        n_trials=int(_hp(hyperparameters, "tune_postprocess_trials")),
        seed=int(split_info["seed"]),
    )
    log_metadata(metadata={"fair/tune_postprocess": result})
    return result["best_params"]


@step(output_materializers={"onnx_model": ONNXMaterializer})
def export_onnx(
    trained_model: Any,
    hyperparameters: dict[str, Any],
    num_classes: int = 2,
) -> Annotated[bytes, "onnx_model"]:
    """The network with a sigmoid and the enlargement to 512 px as one ONNX graph: `image` float32 (B, 3, 256, 256),
    normalised -> `maps` float32 (B, 4, 512, 512)."""
    from . import net

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "model.onnx"
        net.export_onnx(trained_model, path)
        return path.read_bytes()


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
    trained = train_model(
        dataset_chips=dataset_chips,
        dataset_labels=dataset_labels,
        base_model_weights=base_model_weights,
        hyperparameters=hyperparameters,
        split_info=split_info,
        num_classes=num_classes,
    )
    evaluate_model(
        trained_model=trained,
        dataset_chips=dataset_chips,
        dataset_labels=dataset_labels,
        hyperparameters=hyperparameters,
        split_info=split_info,
        base_model_weights=base_model_weights,
        num_classes=num_classes,
    )
    tune_postprocess(
        trained_model=trained,
        dataset_chips=dataset_chips,
        dataset_labels=dataset_labels,
        hyperparameters=hyperparameters,
        split_info=split_info,
    )
    export_onnx(trained_model=trained, hyperparameters=hyperparameters, num_classes=num_classes)


@pipeline
def inference_pipeline(
    model_uri: str,
    input_images: dict[str, str],
    inference_params: dict[str, Any] | None = None,
) -> None:
    run_inference(
        model_uri=model_uri,
        input_images=input_images,
        inference_params=inference_params or {},
    )
