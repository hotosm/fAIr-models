"""Draft fAIr adapter. Validate against the target upstream checkout before submission.

Local labels must explicitly mark BOTH water and non-water polygons.
Unannotated areas are ignored; overlapping polygons of different classes are errors.
"""

import io
import os
import random
import tempfile
from pathlib import Path
from typing import Annotated, Any

from zenml import log_metadata, pipeline, step

from fair.utils.data import resolve_directory, resolve_path
from fair.zenml.instrumentation import log_evaluation_results, mlflow_training_context
from fair.zenml.materializers import CheckpointBytesMaterializer, ONNXMaterializer
from fair.zenml.metrics import log_baseline_metrics, log_loss_history

from .predict import postprocess as postprocess
from .predict import predict as predict
from .predict import preprocess as preprocess


def paths(dataset_chips):
    return sorted(resolve_directory(dataset_chips["image"]).glob("*.tif"))


@step
def split_dataset(
    dataset_chips: dict[str, str], dataset_labels: str, hyperparameters: dict[str, Any]
) -> Annotated[dict[str, Any], "split_info"]:
    chips = paths(dataset_chips)
    blocks = {}
    for p in chips:
        x, y, z = map(int, p.stem.split("-")[-3:])
        blocks.setdefault((z, x // 4, y // 4), []).append(p.name)
    if len(blocks) < 2:
        raise ValueError("Need chips in at least two spatial blocks")
    keys = sorted(blocks)
    random.Random(42).shuffle(keys)
    ratio = float(hyperparameters.get("val_ratio", 0.2))
    val = []
    while len(keys) > 1 and len(val) < ratio * len(chips):
        val += blocks[keys.pop()]
    train = [n for k in keys for n in blocks[k]]
    result = {
        "strategy": "spatial",
        "val_ratio": ratio,
        "seed": 42,
        "train_count": len(train),
        "val_count": len(val),
        "train_chip_names": train,
        "val_chip_names": val,
        "description": "Whole 4 x 4 XYZ blocks, fixed seed 42.",
    }
    log_metadata(metadata={"fair/split": result})
    return result


def load_model(weights):
    import segmentation_models_pytorch as smp
    import torch

    m = smp.Unet(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=2)
    m.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    return m


def _loader(dataset_chips, dataset_labels, names, batch_size, shuffle=False):
    import geopandas as gpd
    import numpy as np
    import rasterio
    import torch
    from rasterio.features import rasterize
    from torch.utils.data import DataLoader

    from .predict import MEAN, STD

    # fAIr sends an adapted label directory, including for remote object stores.
    label_source = str(dataset_labels)
    label_path = label_source.split("?", 1)[0].split("#", 1)[0].lower()
    if label_path.endswith((".geojson", ".parquet")):
        labels = resolve_path(label_source)
    else:
        labels = resolve_directory(label_source)
    if labels.is_dir():
        candidates = list(labels.glob("*.geojson")) + list(labels.glob("*.parquet"))
        if len(candidates) != 1:
            raise ValueError("Expected one label file")
        labels = candidates[0]
    gdf = gpd.read_parquet(labels) if labels.suffix == ".parquet" else gpd.read_file(labels)
    if gdf.crs is None:
        raise ValueError("Labels require CRS")
    if "label" in gdf:
        values = gdf["label"].map(lambda v: int(v))
    elif "class" in gdf:
        values = gdf["class"].map({"water": 1, "non-water": 0})
    else:
        raise ValueError("Labels must have label/class")
    if not values.isin([0, 1]).all():
        raise ValueError("Unrecognized class")
    folder = resolve_directory(dataset_chips["image"])
    records = []
    for name in names:
        with rasterio.open(folder / name) as src:
            g = gdf.to_crs(src.crs)
            rgb = src.read()
            valid = (src.read_masks() > 0).all(0)
            if rgb.shape != (3, 256, 256) or rgb.dtype != np.uint8:
                raise ValueError(name)
            masks = []
            for k in [0, 1]:
                geoms = [geom for geom in g.geometry[values == k] if geom is not None and not geom.is_empty]
                masks.append(
                    rasterize(
                        [(geom, 1) for geom in geoms],
                        out_shape=(256, 256),
                        transform=src.transform,
                        fill=0,
                        dtype="uint8",
                    ).astype(bool)
                    if geoms
                    else np.zeros((256, 256), bool)
                )
            if (masks[0] & masks[1]).any():
                raise ValueError(f"Overlapping classes: {name}")
            y = np.full((256, 256), 255, np.int64)
            y[masks[0] & valid] = 0
            y[masks[1] & valid] = 1
            if (y != 255).any():
                records.append(
                    (
                        torch.from_numpy((rgb.astype(np.float32) / 255 - MEAN) / STD),
                        torch.from_numpy(y),
                    )
                )
    if not records:
        raise ValueError("No annotated pixels in split")
    return DataLoader(records, batch_size=batch_size, shuffle=shuffle)


def _device():
    import torch

    return torch.device("cuda" if torch.cuda.is_available() and os.environ.get("FAIR_FORCE_CPU") != "1" else "cpu")


def _bytes(m):
    import torch

    b = io.BytesIO()
    torch.save({k: v.detach().cpu() for k, v in m.state_dict().items()}, b)
    return b.getvalue()


def _score(model, loader, device):
    import torch

    from .finetune import loss

    model.eval()
    c = torch.zeros(4, dtype=torch.int64, device=device)
    total = 0.0
    with torch.inference_mode():
        for x, y in loader:
            y = y.to(device)
            z = model(x.to(device))
            v = y != 255
            c += torch.bincount(2 * y[v] + z.argmax(1)[v], minlength=4)
            total += float(loss(z, y))
    tn, fp, fn, tp = c.tolist()

    def div(a, b):
        return a / b if b else 0.0

    return {
        "water_iou": div(tp, tp + fp + fn),
        "water_f1": div(2 * tp, 2 * tp + fp + fn),
        "water_precision": div(tp, tp + fp),
        "water_recall": div(tp, tp + fn),
        "nonwater_iou": div(tn, tn + fp + fn),
        "nonwater_f1": div(2 * tn, 2 * tn + fp + fn),
        "nonwater_precision": div(tn, tn + fn),
        "nonwater_recall": div(tn, tn + fp),
    }, total / len(loader)


@step(output_materializers={"trained_model_artifact": CheckpointBytesMaterializer})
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
) -> Annotated[bytes, "trained_model_artifact"]:
    import mlflow
    import torch

    from .finetune import loss

    if num_classes != 2:
        raise ValueError("Expected two classes")
    torch.manual_seed(42)
    device = _device()
    m = load_model(resolve_path(base_model_weights)).to(device)
    bs = int(hyperparameters.get("batch_size", 8))
    train = _loader(dataset_chips, dataset_labels, split_info["train_chip_names"], bs, True)
    val = _loader(dataset_chips, dataset_labels, split_info["val_chip_names"], bs)
    frozen = bool(hyperparameters.get("freeze_encoder", True))
    lr = float(hyperparameters.get("learning_rate", 1e-4))
    for p in m.encoder.parameters():
        p.requires_grad_(not frozen)
    enc = {id(p) for p in m.encoder.parameters()}
    groups = [{"params": [p for p in m.parameters() if id(p) not in enc], "lr": lr}]
    if not frozen:
        groups.append({"params": list(m.encoder.parameters()), "lr": lr / 10})
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    best = _score(m, val, device)[0]["water_iou"]
    weights = _bytes(m)
    tl = []
    vl = []
    with mlflow_training_context(hyperparameters, model_name, base_model_id, dataset_id):
        for epoch in range(int(hyperparameters.get("epochs", 10))):
            m.train()
            if frozen:
                m.encoder.eval()
            for layer in m.modules():
                if isinstance(layer, torch.nn.BatchNorm2d):
                    layer.eval()
            total = 0.0
            for x, y in train:
                opt.zero_grad(set_to_none=True)
                batch_loss = loss(m(x.to(device)), y.to(device))
                if not torch.isfinite(batch_loss):
                    raise RuntimeError("Nonfinite loss")
                batch_loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
                total += float(batch_loss.item())
            metrics, v = _score(m, val, device)
            tl.append(total / len(train))
            vl.append(v)
            mlflow.log_metric("train_loss", tl[-1], step=epoch)
            mlflow.log_metric("val_loss", v, step=epoch)
            if metrics["water_iou"] > best:
                best = metrics["water_iou"]
                weights = _bytes(m)
        log_loss_history(tl, vl)
    return weights


@step
def evaluate_model(
    trained_model: bytes,
    dataset_chips: dict[str, str],
    dataset_labels: str,
    hyperparameters: dict[str, Any],
    split_info: dict[str, Any],
    base_model_weights: str,
    class_names: list[str] | None = None,
) -> Annotated[dict[str, Any], "metrics"]:
    device = _device()
    names = split_info.get("test_chip_names", split_info["val_chip_names"])
    loader = _loader(dataset_chips, dataset_labels, names, int(hyperparameters.get("batch_size", 8)))
    result = _score(load_model(io.BytesIO(trained_model)).to(device), loader, device)[0]
    base = _score(load_model(resolve_path(base_model_weights)).to(device), loader, device)[0]
    log_evaluation_results(result)
    log_baseline_metrics(base)
    return result


@step(output_materializers={"onnx_model": ONNXMaterializer})
def export_onnx(trained_model: bytes) -> Annotated[bytes, "onnx_model"]:
    import onnx
    import torch

    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "model.onnx"
        torch.onnx.export(
            load_model(io.BytesIO(trained_model)).eval(),
            (torch.zeros(1, 3, 256, 256),),
            str(p),
            input_names=["input"],
            output_names=["logits"],
            dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
            opset_version=18,
            dynamo=False,
        )
        onnx.checker.check_model(str(p))
        return p.read_bytes()


@pipeline
def training_pipeline(
    base_model_weights: str,
    dataset_chips: dict[str, str],
    dataset_labels: str,
    num_classes: int,
    hyperparameters: dict[str, Any],
) -> None:
    split = split_dataset(dataset_chips, dataset_labels, hyperparameters)
    trained = train_model(
        dataset_chips,
        dataset_labels,
        base_model_weights,
        hyperparameters,
        split,
        num_classes,
    )
    evaluate_model(
        trained,
        dataset_chips,
        dataset_labels,
        hyperparameters,
        split,
        base_model_weights,
    )
    export_onnx(trained)


@step
def run_inference(
    model_uri: str, input_images: dict[str, str], inference_params: dict[str, Any]
) -> Annotated[dict[str, Any], "predictions"]:
    from fair.serve.base import load_session

    local = {k: str(resolve_directory(v)) for k, v in input_images.items()}
    return predict(load_session(model_uri), local, inference_params)


@pipeline
def inference_pipeline(model_uri: str, input_images: dict[str, str], inference_params: dict[str, Any]) -> None:
    run_inference(model_uri, input_images, inference_params)
