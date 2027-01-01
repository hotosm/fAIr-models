"""retinanet-tree-groups: a RetinaNet that finds trees and tree groups, fine-tuned, scored and exported by the
MIT-licensed `fair_trees` library; this module only adapts fAIr's step contract to it. Library and torch imports
stay inside the functions, so that importing this module needs neither."""

import json
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Any

from zenml import log_metadata, pipeline, step

from fair.inference import predict_in_blocks
from fair.stac.inputs import IMAGE_INPUT
from fair.stac.splits import block_intervals, spatial_split
from fair.utils.data import resolve_directory, resolve_path
from fair.zenml.instrumentation import log_evaluation_results, mlflow_training_context
from fair.zenml.materializers import CheckpointBytesMaterializer, ONNXMaterializer
from fair.zenml.metrics import log_baseline_metrics, log_loss_history, log_metric_intervals

from .predict import INFERENCE_DEFAULTS, WINDOWS_M
from .predict import postprocess as postprocess
from .predict import predict as predict
from .predict import preprocess as preprocess

# Every threshold `tune_postprocess` tries, for both classes at once; the item's default is one of them.
TUNED_THRESHOLDS = tuple(round(0.05 + 0.025 * step, 3) for step in range(19))  # 0.05 to 0.5


def _device() -> str:
    if os.environ.get("FAIR_FORCE_CPU", "").lower() in {"1", "true", "yes", "on"}:
        return "cpu"
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _serving_params(**tuned: float) -> Any:
    """The settings fAIr serves the base model with, or a fine-tune when `tuned` holds its own."""
    from fair_trees.params import InferenceParams

    return InferenceParams(**{**INFERENCE_DEFAULTS, **tuned}, **WINDOWS_M)


def _chips_dir(dataset_chips: dict[str, str]) -> Path:
    return resolve_directory(dataset_chips[IMAGE_INPUT], "*.tif*")


def _chip_names(chips_dir: Path) -> list[str]:
    """The chips the library reads: `.tif`/`.tiff` named `OAM-x-y-z`, so the split counts no other file."""
    from fair_trees.georef import parse_oam_name

    return sorted(
        p.name for p in chips_dir.iterdir() if p.suffix.lower() in (".tif", ".tiff") and parse_oam_name(p.name)
    )


def _labels_file(dataset_labels: str) -> Path:
    if dataset_labels.lower().endswith((".geojson", ".json")):
        return resolve_path(dataset_labels)
    found = sorted(resolve_directory(dataset_labels, "*.geojson").glob("*.geojson"))
    if len(found) != 1:
        raise ValueError(f"expected exactly one labels GeoJSON under {dataset_labels}, found {len(found)}")
    return found[0]


def _start_weights(base_model_weights: str, directory: Path) -> Path:
    """The base checkpoint, alone in `directory`: fine_tune takes thresholds.json and windows.json beside the
    start weights as theirs, and fAIr's download cache could hold stray ones beside the cached file."""
    directory.mkdir()
    weights = directory / "base.pt"
    weights.symlink_to(resolve_path(base_model_weights).resolve())
    return weights


@contextmanager
def _box_labels(dataset_labels: str, point_crowns: dict[str, Any] | None) -> Iterator[tuple[Path, Path | None]]:
    """The labels file that boxes are scored against and its ignore zones: `train_model`'s when it sized the tree
    points, else the dataset's own file and none. Regions read both while they are scored, so score inside."""
    if not point_crowns:
        yield _labels_file(dataset_labels), None
        return
    with tempfile.TemporaryDirectory() as tmp:
        labels, ignore = Path(tmp) / "labels.geojson", Path(tmp) / "ignore.geojson"
        labels.write_text(json.dumps(point_crowns["labels"]))
        ignore.write_text(json.dumps(point_crowns["ignore"]))
        yield labels, ignore


def _match_counts(run_fn: Any, regions: list[Any], points: Path, params: Any) -> dict[str, dict[str, Any]]:
    """What `run_fn` finds, misses and gets wrong at `params`, as `Counts` per group of touching chips, keyed by the
    group's first chip: boxes of each class (`tree`, `tree_group`) and tree boxes against the tree points of the
    `points` file (`point_tree`)."""
    from fair_trees.evaluate import Counts, evaluate_regions
    from fair_trees.params import CLASSES

    first_chip = {region.id: next(iter(region.chips.values()))[0].name for region in regions}
    counts: dict[str, dict[str, Any]] = {}

    def add(score: str, units: list[dict[str, Any]], unit_counts: list[Any]) -> None:
        found = counts.setdefault(score, {})
        for unit, count in zip(units, unit_counts, strict=True):
            chip = first_chip[unit["unit_id"].split("#")[0]]  # a chip that can't be read splits a region in "#" parts
            found[chip] = found.get(chip, Counts(0, 0, 0)) + count

    for label, name in enumerate(CLASSES, start=1):
        report = evaluate_regions(
            run_fn, regions, params, thresholds=(), label=label, point_labels=points if name == "tree" else None
        )
        add(name, report.units, report.unit_counts())
        if name == "tree":
            add("point_tree", report.units, report.point_counts())
    return counts


def _prf(score: str, tp: int, fp: int, fn: int) -> dict[str, float]:
    """Precision, recall and F1 under the item's metric keys, such as `f1_tree` and `point_f1_tree`."""
    from fair_trees.evaluate import Counts, prf

    prefix, name = ("point_", "tree") if score == "point_tree" else ("", score)
    values = prf(Counts(tp, fp, fn))
    return {
        f"{prefix}{key}_{name}": round(float(v), 4)
        for key, v in zip(("precision", "recall", "f1"), values, strict=True)
    }


def _metrics(counts: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The item's metrics from `_match_counts`, pooled over the chips; 0 for a class without labels."""
    metrics: dict[str, Any] = {}
    for score, by_chip in counts.items():
        tp, fp, fn = (sum(getattr(count, key) for count in by_chip.values()) for key in ("tp", "fp", "fn"))
        metrics |= _prf(score, tp, fp, fn)
        if score != "point_tree":
            metrics[f"test_{score}s"] = tp + fn
    return metrics


def _intervals(
    fine: dict[str, dict[str, Any]], base: dict[str, dict[str, Any]], chip_names: list[str], block_size: int
) -> dict[str, Any]:
    """`block_intervals` of every score. Each score gets its own call: one without labels in some group of blocks would
    otherwise leave the others without an interval."""
    from fair_trees.evaluate import Counts

    def by_chip(counts: dict[str, Any]) -> dict[str, dict[str, float]]:
        # Every test chip, so that the blocks are counted right; a group's counts stand on its first chip.
        return {
            name: {key: getattr(counts.get(name, Counts(0, 0, 0)), key) for key in ("tp", "fp", "fn")}
            for name in chip_names
        }

    merged: dict[str, Any] = {}
    for score in fine:

        def values(summed: dict[str, float], score: str = score) -> dict[str, float]:
            if not summed["tp"] + summed["fn"]:
                raise ValueError(f"no {score} label in these chips")
            return _prf(score, **{key: int(value) for key, value in summed.items()})

        found = block_intervals(by_chip(fine[score]), values, block_size, baseline_counts=by_chip(base[score]))
        merged = {**found, **{key: {**merged.get(key, {}), **found[key]} for key in ("metrics", "change")}}
    return merged


@step
def split_dataset(
    dataset_chips: dict[str, str],
    dataset_labels: str,
    hyperparameters: dict[str, Any],
) -> Annotated[dict[str, Any], "split_info"]:
    """Whole blocks of chips held out for testing, then for validation, with a gap around the test blocks
    (`fair.stac.splits.spatial_split`)."""
    chip_names = _chip_names(_chips_dir(dataset_chips))
    if not chip_names:
        raise FileNotFoundError(f"no OAM-x-y-z.tif chips found at {dataset_chips[IMAGE_INPUT]}")
    info = spatial_split(
        chip_names,
        float(hyperparameters.get("val_ratio", 0.2)),
        float(hyperparameters.get("test_ratio", 0.1)),
        int(hyperparameters.get("split_seed", 42)),
        labels=dataset_labels,
    )
    log_metadata(metadata={"fair/split": info})
    return info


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
) -> tuple[
    Annotated[bytes, "trained_model_artifact"],
    Annotated[dict[str, Any], "point_crowns"],
]:
    """Fine-tune on the train chips with `fair_trees.train.fine_tune`, validating on the val chips, and log the
    train and val loss (classification + box regression) of each epoch.

    When fewer than half of the tree points have a usable diameter, the library first sizes the bare points
    by the start model's own detections (per-tree crowns) and trains on those labels, with ignore zones where the
    start model shows a box and no label is. The test chips get crowns and zones too, for `evaluate_model`, and are
    used for nothing else.

    Returns the state dict of the best epoch, or the base weights when no epoch scores above them on the val chips,
    and the sized labels, ignore zones and sizing stats (`labels`, `ignore`, `stats`; empty when no point was sized)
    that the later steps score against: steps run in separate pods, so they travel as artifacts, not as files.
    """
    import mlflow
    from fair_trees.train import fine_tune

    chips_dir = _chips_dir(dataset_chips)

    def log_epoch(metrics: dict[str, float], epoch: int) -> None:
        for key, value in metrics.items():
            mlflow.log_metric(key, value, step=epoch)  # ty: ignore[possibly-missing-attribute]

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        weights = _start_weights(base_model_weights, work / "start")
        with mlflow_training_context(hyperparameters, model_name, base_model_id, dataset_id):
            result = fine_tune(
                [chips_dir / name for name in split_info["train_chip_names"]],
                [chips_dir / name for name in split_info["val_chip_names"]],
                _labels_file(dataset_labels),
                {**hyperparameters, "num_classes": num_classes},
                weights=weights,
                out_dir=work / "run",
                on_epoch_end=log_epoch,
                val_params=_serving_params(),
                num_workers=0,  # DataLoader workers would take the step over its default CPU memory limit
                device=_device(),
                tmp_dir=work / "staging",
                keep_start=True,
                point_crowns=True,  # the library sizes points only when fewer than half have a diameter
                test_chips=[chips_dir / name for name in split_info["test_chip_names"]],
                # A box the mapper sees in the base model's predictions and did not map may be a missed tree.
                crown_ignore_score=INFERENCE_DEFAULTS["confidence_threshold"],
            )
            base_f1 = result.start_metrics["val/f1_max"]
            mlflow.log_metric("base_val_f1_max", base_f1)  # ty: ignore[possibly-missing-attribute]
        log_loss_history(
            [row["train/loss_cls"] + row["train/loss_reg"] for row in result.history],
            [row["val/loss_cls"] + row["val/loss_reg"] for row in result.history],
        )
        if result.best_epoch is None:
            delta = max(row["val/f1_max"] for row in result.history) - base_f1
            log_metadata(metadata={"fair/finetune_reverted_to_baseline": True, "fair/finetune_delta": delta})
        point_crowns: dict[str, Any] = {}
        if result.point_crowns is not None:
            point_crowns = {
                key: json.loads((result.point_crowns / name).read_text())
                for key, name in (("labels", "labels.geojson"), ("ignore", "ignore.geojson"), ("stats", "stats.json"))
            }
        return result.best_checkpoint.read_bytes(), point_crowns


def _best_threshold(f1: dict[float, float]) -> float:
    """The threshold with the best F1; of equal ones, the nearest to the item's default."""
    return max(f1, key=lambda t: (f1[t], -abs(t - INFERENCE_DEFAULTS["confidence_threshold"])))


def _f1_by_threshold(run_fn: Any, regions: list[Any], points: Path | None) -> dict[float, float]:
    """Mean F1 over the labelled classes at each of `TUNED_THRESHOLDS`, from one prediction pass per class. With
    `points`, trees are scored against that file's tree points instead of the regions' boxes."""
    from fair_trees.evaluate import Counts, evaluate_regions, prf
    from fair_trees.params import CLASSES

    by_class = []
    for label, name in enumerate(CLASSES, start=1):
        point_labels = points if name == "tree" else None
        report = evaluate_regions(
            run_fn, regions, _serving_params(), thresholds=TUNED_THRESHOLDS, label=label, point_labels=point_labels
        )
        if not report.units:
            continue  # the labels file has no feature of this class
        if point_labels is None:
            by_class.append([row["f1"] for row in report.sweep])
        else:
            by_class.append([prf(sum(report.point_counts(t), Counts(0, 0, 0)))[2] for t in TUNED_THRESHOLDS])
    return {t: sum(f1s) / len(f1s) for t, *f1s in zip(TUNED_THRESHOLDS, *by_class, strict=True)}


@step
def tune_postprocess(
    trained_model: bytes,
    dataset_chips: dict[str, str],
    dataset_labels: str,
    split_info: dict[str, Any],
    point_crowns: dict[str, Any] | None = None,
) -> Annotated[dict[str, Any], "recommended_inference_params"]:
    """One confidence threshold for both classes: the best mean F1 over the labelled classes on the train chips, kept
    only when it beats the item's default on the val chips.

    When `train_model` sized the tree points, trees are fitted on the point score against the original points: the
    sized boxes and ignore zones come from the base model, so against them its own boxes can't be wrong.
    """
    import torch
    from fair_trees.dataset import load_fair_dataset
    from fair_trees.train import build_model, torch_run_fn

    chips_dir = _chips_dir(dataset_chips)
    run_fn = torch_run_fn(build_model(trained_model, trainable_layers=0).eval(), torch.device(_device()))
    points = _labels_file(dataset_labels) if point_crowns else None
    default = INFERENCE_DEFAULTS["confidence_threshold"]
    with _box_labels(dataset_labels, point_crowns) as (labels_path, ignore_path):

        def f1(split: str) -> dict[float, float]:
            chips = [chips_dir / name for name in split_info[f"{split}_chip_names"]]
            regions = load_fair_dataset(chips, labels_path, split=split, ignore_path=ignore_path)
            return _f1_by_threshold(run_fn, regions, points)

        train_f1 = f1("train")
        best = threshold = _best_threshold(train_f1)
        summary = {"train_best": best, "train_f1": train_f1[best], "train_f1_default": train_f1[default]}
        if best != default:
            val_f1 = f1("val")
            summary |= {"val_f1": val_f1[best], "val_f1_default": val_f1[default]}
            if not val_f1[best] > val_f1[default]:
                threshold = default
    log_metadata(metadata={"fair/tune_postprocess": {**summary, "confidence_threshold": threshold}})
    return {"confidence_threshold": threshold}


@step
def evaluate_model(
    trained_model: bytes,
    dataset_chips: dict[str, str],
    dataset_labels: str,
    hyperparameters: dict[str, Any],
    split_info: dict[str, Any],
    base_model_weights: str,
    recommended_inference_params: dict[str, Any],
    class_names: list[str] | None = None,
    point_crowns: dict[str, Any] | None = None,
) -> Annotated[dict[str, Any], "metrics"]:
    """Precision, recall and F1 on the test chips, each model at the settings fAIr serves it with: the fine-tuned model
    at its own threshold (`recommended_inference_params`) and, as its baseline, the base model at the item's default.

    Boxes are scored per class against the labels training used: `train_model`'s sized labels and ignore zones when it
    sized the tree points, else the dataset's labels file. Tree labels and tree predictions inside a labelled tree
    group are not scored. Tree boxes are also scored against the dataset's own tree points, with nothing left out
    (`fair_trees.evaluate.match_points`).

    The torch models run here, not the exported ONNX, through the module that `export_onnx` exports.
    `fair_trees.evaluate` slides the serving windows over each test mosaic and filters and merges as serving does, then
    matches boxes one-to-one (Hungarian on the pairs with IoU > 0.4) against the labels of that class. Counts are pooled
    over the chips.
    """
    import torch
    from fair_trees.dataset import load_fair_dataset
    from fair_trees.train import build_model, torch_run_fn

    chips_dir = _chips_dir(dataset_chips)
    test_names = split_info["test_chip_names"]
    points = _labels_file(dataset_labels)
    device = torch.device(_device())
    with _box_labels(dataset_labels, point_crowns) as (labels_path, ignore_path):
        chips = [chips_dir / name for name in test_names]
        regions = load_fair_dataset(chips, labels_path, split="test", ignore_path=ignore_path)

        def counts(weights: Any, params: Any) -> dict[str, dict[str, Any]]:
            run_fn = torch_run_fn(build_model(weights, trainable_layers=0).eval(), device)
            return _match_counts(run_fn, regions, points, params)

        fine = counts(trained_model, _serving_params(**recommended_inference_params))
        base = counts(resolve_path(base_model_weights), _serving_params())
    metrics = _metrics(fine)
    log_evaluation_results(metrics)
    log_baseline_metrics(_metrics(base))
    log_metric_intervals(_intervals(fine, base, test_names, split_info["block_size"]))
    return metrics


@step(output_materializers={"onnx_model": ONNXMaterializer})
def export_onnx(
    trained_model: bytes,
    hyperparameters: dict[str, Any],
    recommended_inference_params: dict[str, Any],
) -> Annotated[bytes, "onnx_model"]:
    """The network with box decoding (`image` -> `boxes`, `scores`, `labels`) via `fair_trees.export.export_onnx_bytes`,
    which checks it with `onnx.checker`; the threshold and windows go into the model's metadata."""
    from fair_trees.export import export_onnx_bytes
    from fair_trees.params import CLASSES
    from fair_trees.train import build_model

    return export_onnx_bytes(
        build_model(trained_model, trainable_layers=0).eval(),
        thresholds={name: recommended_inference_params["confidence_threshold"] for name in CLASSES},
        windows=dict(WINDOWS_M),
    )


@step
def run_inference(
    model_uri: str,
    input_images: dict[str, str],
    inference_params: dict[str, Any],
) -> Annotated[dict[str, Any], "predictions"]:
    from fair.serve.base import load_session

    # 16-tile blocks sharing 4 tiles: about 150 m at zoom 20, wider than a 120 m group window; at zoom 21 the overlap
    # (about 75 m) is narrower than that window.
    return predict_in_blocks(predict, load_session(model_uri), input_images, inference_params, block_size=16, stride=12)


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
    trained_model, point_crowns = train_model(
        dataset_chips=dataset_chips,
        dataset_labels=dataset_labels,
        base_model_weights=base_model_weights,
        hyperparameters=hyperparameters,
        split_info=split_info,
        num_classes=num_classes,
    )
    recommended_inference_params = tune_postprocess(
        trained_model=trained_model,
        dataset_chips=dataset_chips,
        dataset_labels=dataset_labels,
        split_info=split_info,
        point_crowns=point_crowns,
    )
    evaluate_model(
        trained_model=trained_model,
        dataset_chips=dataset_chips,
        dataset_labels=dataset_labels,
        hyperparameters=hyperparameters,
        split_info=split_info,
        base_model_weights=base_model_weights,
        recommended_inference_params=recommended_inference_params,
        point_crowns=point_crowns,
    )
    export_onnx(
        trained_model=trained_model,
        hyperparameters=hyperparameters,
        recommended_inference_params=recommended_inference_params,
    )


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
