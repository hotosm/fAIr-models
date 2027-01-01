"""Footprint-guided roof inference and ONNX export."""

import io
import json
import tempfile
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import rasterio
from rasterio.transform import from_bounds
from shapely.geometry import box
from zenml import log_metadata, pipeline, step

from fair.stac.inputs import IMAGE_INPUT
from fair.utils.data import resolve_directory, resolve_path
from fair.zenml.materializers import CheckpointBytesMaterializer, ONNXMaterializer

from .data import IMAGENET_MEAN, IMAGENET_STD, spatial_split_chips
from .predict import CLASS_VALUES as CLASS_VALUES
from .predict import INPUT_SIZE as INPUT_SIZE
from .predict import MODEL_NAME as MODEL_NAME
from .predict import check_model_metadata as check_model_metadata
from .predict import postprocess as postprocess
from .predict import predict as predict
from .predict import preprocess as preprocess
from .vectorize import mask_to_polygons


@step
def split_dataset(
    dataset_chips: dict[str, str],
    dataset_labels: str,
    hyperparameters: dict[str, Any],
) -> Annotated[dict[str, Any], "split_info"]:
    """Split whole spatial tile blocks and log the platform split contract."""
    directory = resolve_directory(dataset_chips[IMAGE_INPUT], "*.tif*")
    names = sorted(p.name for p in directory.glob("*.tif*") if p.suffix.lower() in {".tif", ".tiff"})
    ratio = hyperparameters.get("val_ratio", 0.2)
    seed = hyperparameters.get("split_seed", 42)
    block_size = hyperparameters.get("block_size", 4)
    train, val = spatial_split_chips(names, ratio, seed, block_size)
    info = {
        "strategy": "spatial",
        "val_ratio": ratio,
        "seed": seed,
        "block_size": block_size,
        "train_count": len(train),
        "val_count": len(val),
        "train_chip_names": train,
        "val_chip_names": val,
        "norm_mean": IMAGENET_MEAN.ravel().tolist(),
        "norm_std": IMAGENET_STD.ravel().tolist(),
    }
    log_metadata(metadata={"fair/split": info})
    return info


@step
def run_inference(
    model_uri: str,
    input_images: dict[str, str],
    inference_params: dict[str, Any],
) -> Annotated[dict[str, Any], "predictions"]:
    """Load the serving session and run prediction."""
    from fair.serve.base import load_session

    return predict(load_session(model_uri), input_images, inference_params)


@pipeline
def inference_pipeline(
    model_uri: str,
    input_images: dict[str, str],
    inference_params: dict[str, Any] | None = None,
) -> None:
    run_inference(model_uri=model_uri, input_images=input_images, inference_params=inference_params or {})


def export_onnx_bytes(model: Any, metadata: dict[str, Any]) -> bytes:
    """Export a self-contained batch-one ONNX model with provenance."""
    import onnx
    import torch

    required = {"model_id", "class_set", "weight_provenance"}
    if required - metadata.keys():
        raise ValueError(f"Missing export metadata: {sorted(required - metadata.keys())}")
    model = model.cpu().eval()
    inputs = (torch.zeros(1, 3, INPUT_SIZE, INPUT_SIZE), torch.zeros(1, 1, INPUT_SIZE, INPUT_SIZE), torch.zeros(1))
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "model.onnx"
        torch.onnx.export(
            model,
            inputs,
            str(path),
            input_names=["image", "footprint", "has_footprint"],
            output_names=["logits"],
            dynamo=True,
        )
        exported = onnx.load(path)
        onnx.helper.set_model_props(
            exported, {k: str(v) if k == "model_id" else json.dumps(v) for k, v in metadata.items()}
        )
        onnx.save(exported, path, save_as_external_data=False)
        onnx.checker.check_model(str(path))
        return path.read_bytes()


def _checkpoint_bytes(state: dict[str, Any], metadata: dict[str, Any], summary: dict[str, Any]) -> bytes:
    import torch

    buffer = io.BytesIO()
    torch.save({"state_dict": state, "metadata": metadata, "training_summary": summary}, buffer)
    return buffer.getvalue()


def _load_model(source: Any) -> tuple[Any, dict[str, Any]]:
    """Build the roof model from checkpoint bytes or an href; the checkpoint carries the encoder too."""
    import torch

    from .network import RoofNet

    if not source:
        raise ValueError("A roof checkpoint is required")
    file = io.BytesIO(source) if isinstance(source, bytes) else resolve_path(source)
    checkpoint = torch.load(file, map_location="cpu", weights_only=True)
    metadata = checkpoint.get("metadata") if isinstance(checkpoint, dict) else None
    if not isinstance(metadata, dict) or {"model_id", "class_set", "weight_provenance"} - metadata.keys():
        raise ValueError("Roof checkpoint metadata missing")
    if metadata["model_id"] != MODEL_NAME:
        raise ValueError("Foreign roof checkpoint")
    state = checkpoint["state_dict"]
    if any(not torch.isfinite(value).all() for value in state.values()):
        raise ValueError("Checkpoint contains non-finite weights")
    model = RoofNet(ckpt_path=None, fusion=any(key.startswith("fusion.") for key in state))
    model.load_state_dict(state)
    return model.eval(), checkpoint


@step(output_materializers={"onnx_model": ONNXMaterializer})
def export_onnx(trained_model: bytes) -> Annotated[bytes, "onnx_model"]:
    """Export roof-model weights for serving."""
    model, checkpoint = _load_model(trained_model)
    return export_onnx_bytes(model, checkpoint["metadata"])


def _inside_step() -> bool:
    from zenml import get_step_context

    try:
        get_step_context()
    except RuntimeError:
        return False
    return True


def _score_val(model: Any, dataset: Any, device: str) -> tuple[float, float]:
    """Unweighted cross entropy and roof-class mean IoU on the val chips."""
    import torch
    from torch.utils.data import DataLoader

    from .metrics import confusion_matrix, mean_iou_present

    model.to(device).eval()
    cm = np.zeros((6, 6), dtype=np.int64)
    loss, pixels = 0.0, 0
    with torch.inference_mode():
        for batch in DataLoader(dataset, batch_size=1):
            logits = model(*(batch[k].to(device) for k in ("image", "footprint", "has_footprint")))
            target = batch["target"].to(device)
            loss += torch.nn.functional.cross_entropy(logits, target, ignore_index=255, reduction="sum").item()
            pixels += int((target != 255).sum())
            cm += confusion_matrix(logits.argmax(1).cpu().numpy(), batch["target"].numpy())
    score = mean_iou_present(cm)
    if score is None:
        raise ValueError("Validation chips hold no labelled roof pixels")
    return loss / pixels, score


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
    """Fine-tune on the train split and keep the weights with the best val mean IoU."""
    from contextlib import nullcontext
    from dataclasses import fields

    import torch

    from fair.zenml.instrumentation import mlflow_training_context

    from .data import ChipDirDataset
    from .network import record_provenance
    from .training import TrainingSettings, dependency_versions, model_metadata, seed_everything, train

    if num_classes != 6:
        raise ValueError("Roof models require six classes")
    settings = TrainingSettings(
        **{f.name: hyperparameters[f.name] for f in fields(TrainingSettings) if f.name in hyperparameters}
    )
    seed_everything(settings.seed)
    model, checkpoint = _load_model(base_model_weights)
    metadata = model_metadata(
        [
            *checkpoint["metadata"]["weight_provenance"],
            record_provenance(base_model_weights, "inherited", resolve_path(base_model_weights)),
        ]
    )
    directory = resolve_directory(dataset_chips[IMAGE_INPUT], "*.tif*")
    labels = _labels_file(dataset_labels)
    dataset, val_dataset = (
        ChipDirDataset(
            directory,
            labels,
            split_info[f"{split}_chip_names"],
            train=split == "train",
            seed=settings.seed,
            unlabelled_as_non_roof=settings.unlabelled_as_non_roof,
        )
        for split in ("train", "val")
    )
    context = (
        mlflow_training_context(hyperparameters, model_name, base_model_id, dataset_id)
        if _inside_step()
        else nullcontext()
    )
    device = hyperparameters.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")

    def weights() -> dict[str, Any]:
        return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    best: dict[str, Any] = {"score": _score_val(model, val_dataset, device)[1], "epoch": 0, "state": weights()}
    val_losses: list[float] = []

    def on_epoch(epoch: int, train_loss: float) -> None:
        val_loss, score = _score_val(model, val_dataset, device)
        val_losses.append(val_loss)
        if score > best["score"]:
            best.update(score=score, epoch=epoch, state=weights())
        if _inside_step():
            import mlflow

            mlflow.log_metrics(  # ty: ignore[possibly-missing-attribute]
                {"train_loss": train_loss, "val_loss": val_loss, "val_mean_iou": score}, step=epoch
            )

    with context:
        summary = train(model, dataset, settings, device, on_epoch)
        if _inside_step():
            from fair.zenml.metrics import log_loss_history

            log_loss_history(summary["loss_history"], val_losses)
    summary = {
        **summary,
        "val_loss_history": val_losses,
        "best_epoch": best["epoch"],
        "best_val_mean_iou": best["score"],
        "dependency_versions": dependency_versions(),
        "split_info": split_info,
    }
    if _inside_step():
        log_metadata(metadata={"fair/training_summary": summary})
    return _checkpoint_bytes(best["state"], metadata, summary)


def compute_metrics(trained_model: Any, dataset: Any, device: str = "cpu") -> dict[str, Any]:
    """Pixel scores, plus object scores on the polygons predict would return."""
    import torch
    from shapely.geometry import shape
    from torch.utils.data import DataLoader

    from .data import CLASS_NAMES
    from .metrics import confusion_matrix, match_objects, mean_iou_present, per_class_iou, precision_recall_f1

    cm = np.zeros((6, 6), dtype=np.int64)
    matched = predicted_count = reference_count = 0
    trained_model.to(device).eval()
    with torch.inference_mode():
        for index, batch in enumerate(DataLoader(dataset, batch_size=1)):
            logits = trained_model(*(batch[k].to(device) for k in ("image", "footprint", "has_footprint")))
            cm += confusion_matrix(logits.argmax(1).cpu().numpy(), batch["target"].numpy())
            classes, probs = postprocess(logits.cpu().numpy())
            with rasterio.open(dataset.directory / dataset.names[index]) as src:
                left, bottom, right, top = src.bounds
                transform = from_bounds(left, bottom, right, top, INPUT_SIZE, INPUT_SIZE)
                crs, bounds = src.crs, box(*src.bounds)
            local = dataset.labels.to_crs(crs)
            local = local.iloc[local.sindex.query(bounds, predicate="intersects")].copy()
            local.geometry = local.geometry.intersection(bounds)
            reference = [
                (int(row["class"]), row.geometry)
                for _, row in local[~local.geometry.is_empty]
                .dissolve(by="class", as_index=False)
                .explode(index_parts=False)
                .to_crs(4326)
                .iterrows()
                if row.geometry.geom_type == "Polygon"
            ]
            predicted = [
                (f["properties"]["class"], shape(f["geometry"]))
                for f in mask_to_polygons(classes[0], probs[0], transform, crs, dataset.footprints(crs, bounds))
                if f["properties"]["confidence"] >= 0.5
            ]
            if not dataset.unlabelled_as_non_roof:
                predicted = [p for p in predicted if any(p[1].intersects(r[1]) for r in reference)]
            matched += match_objects(predicted, reference)
            predicted_count += len(predicted)
            reference_count += len(reference)
    iou, absent = per_class_iou(cm)
    scores: dict[str, Any] = {f"iou_{CLASS_NAMES[c].replace('-', '_')}": iou[c] or 0.0 for c in range(6)}
    for c in range(1, 6):
        values = precision_recall_f1(int(cm[c, c]), int(cm[:, c].sum()), int(cm[c].sum()))
        for key, value in zip(("precision", "recall", "f1"), values, strict=True):
            scores[f"{key}_{CLASS_NAMES[c]}"] = value
    objects = precision_recall_f1(matched, predicted_count, reference_count)
    scores.update(zip(("object_precision", "object_recall", "object_f1"), objects, strict=True))
    return {
        **scores,
        "mean_iou": mean_iou_present(cm) or 0.0,
        "pixel_accuracy": float(cm.trace() / cm.sum()) if cm.sum() else 0.0,
        "classes_absent": absent,
    }


@step
def evaluate_model(
    trained_model: bytes,
    dataset_chips: dict[str, str],
    dataset_labels: str,
    hyperparameters: dict[str, Any],
    split_info: dict[str, Any],
    base_model_weights: str,
    num_classes: int = 6,
    class_names: list[str] | None = None,
) -> Annotated[dict[str, Any], "metrics"]:
    """Score the fine-tuned and base models on the same val chips."""
    from .data import ChipDirDataset

    dataset = ChipDirDataset(
        resolve_directory(dataset_chips[IMAGE_INPUT], "*.tif*"),
        _labels_file(dataset_labels),
        split_info["val_chip_names"],
        unlabelled_as_non_roof=hyperparameters.get("unlabelled_as_non_roof", False),
    )
    result = compute_metrics(_load_model(trained_model)[0], dataset)
    baseline = compute_metrics(_load_model(base_model_weights)[0], dataset)
    if _inside_step():
        from fair.zenml.instrumentation import log_evaluation_results
        from fair.zenml.metrics import log_baseline_metrics

        log_evaluation_results(result)
        log_baseline_metrics(baseline)
    return result


def _labels_file(dataset_labels: str) -> Path:
    labels = Path(resolve_directory(dataset_labels, "*.geojson"))
    return next(labels.glob("*.geojson")) if labels.is_dir() else labels


@pipeline
def training_pipeline(
    base_model_weights: str,
    dataset_chips: dict[str, str],
    dataset_labels: str,
    num_classes: int,
    hyperparameters: dict[str, Any],
) -> None:
    split_info = split_dataset(
        dataset_chips=dataset_chips, dataset_labels=dataset_labels, hyperparameters=hyperparameters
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
    export_onnx(trained_model=trained)
