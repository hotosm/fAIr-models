#!/usr/bin/env python
"""Validate every model STAC item and, for trainable models, the sample dataset each one ships."""

import glob
import json
import sys
import tempfile
from pathlib import Path

import httpx
import pystac
from shapely.geometry import shape
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from fair.sample import unpack_sample
from fair.stac.label_classes import LabelClassError, adapt_features, resolve_classes
from fair.stac.validators import (
    is_trainable,
    validate_compatibility,
    validate_item,
    validate_model_asset_urls,
    validate_model_weight_href,
)

SAMPLE_MAX_BYTES = 5 * 1024 * 1024
SAMPLE_MIN_CHIPS = 25  # CI times predict on 25 sample chips (scripts/benchmark_inference.py)
SPLITS = ("train", "validate", "test")
FINETUNE_EXAMPLE_REL = "fair:finetune-example"
LABEL_EXTENSION = "https://stac-extensions.github.io/label/"
REPO_ROOT = Path(__file__).resolve().parent.parent
# Files this repository serves once merged; a pull request adds them before they exist on develop.
REPO_RAW = "https://raw.githubusercontent.com/hotosm/fAIr-models/refs/heads/develop/"
# Models whose upstream split and held-out scores are not published yet.
FINETUNE_PROOF_PENDING = {"yolo_swag_waste_grid_segmentation"}


def fetch_json(href: str) -> dict:
    if href.startswith(REPO_RAW):
        return json.loads((REPO_ROOT / href.removeprefix(REPO_RAW)).read_text())
    response = httpx.get(href, follow_redirects=True, timeout=60)
    response.raise_for_status()
    return response.json()


def split_areas(model: pystac.Item) -> tuple[dict, list[str]]:
    splits = model.assets.get("splits")
    if splits is None:
        return {}, ["trainable model lacks a splits asset with its train, validate and test areas"]
    try:
        features = fetch_json(splits.href)["features"]
    except (httpx.HTTPError, OSError, ValueError, KeyError) as exc:  # report it beside the other models' results
        return {}, [f"splits asset {splits.href} is not a readable GeoJSON FeatureCollection: {exc}"]
    areas = {
        name: unary_union([shape(f["geometry"]) for f in features if f["properties"].get("ml-aoi:split") == name])
        for name in SPLITS
    }
    return areas, [f"splits asset lacks a {name} area" for name, area in areas.items() if area.is_empty]


def finetune_example_errors(model: pystac.Item, model_dir: Path, train_area: BaseGeometry | None) -> list[str]:
    links = [link for link in model.links if link.rel == FINETUNE_EXAMPLE_REL]
    if len(links) != 1:
        return [f"trainable model needs one {FINETUNE_EXAMPLE_REL} link to an area it can be fine-tuned on"]
    href = links[0].href
    if href.startswith(("http://", "https://")):
        try:
            example_dict = fetch_json(href)
        except (httpx.HTTPError, OSError, ValueError) as exc:  # report it beside the other models' results
            return [f"{FINETUNE_EXAMPLE_REL} link {href} is not a readable STAC item: {exc}"]
    else:
        example_path = (model_dir / href).resolve()
        if not example_path.is_file():
            return [f"{FINETUNE_EXAMPLE_REL} link points to {example_path}, which doesn't exist"]
        example_dict = json.loads(example_path.read_text())
    example = pystac.Item.from_dict(example_dict)
    errors = []
    if not any(uri.startswith(LABEL_EXTENSION) for uri in example.stac_extensions):
        errors.append("fine-tune example doesn't declare the STAC Label extension")
    if not isinstance(example.properties.get("dataset:zoom"), int):
        errors.append("fine-tune example lacks dataset:zoom, the zoom its imagery is read at")
    labels = example.assets.get("labels")
    if labels is None:
        errors.append("fine-tune example lacks a labels asset")
    elif labels.href.startswith(REPO_RAW):
        if not (REPO_ROOT / labels.href.removeprefix(REPO_RAW)).is_file():
            errors.append(f"fine-tune example labels {labels.href} aren't in this repository")
    else:
        errors += [f"fine-tune example: {err}" for err in validate_model_asset_urls(example, required_keys=("labels",))]
    errors += [f"fine-tune example {err}" for err in example_imagery_errors(example_dict, model)]
    try:
        resolve_classes(example.properties, model.properties, links[0].extra_fields.get("fair:class_map"))
    except LabelClassError as exc:  # report it beside the other models' results
        errors.append(f"fine-tune example classes: {exc}")
    if train_area is not None and shape(example.geometry).intersection(train_area).area > 0:
        errors.append("fine-tune example overlaps the base model's train area; pick an area it didn't train on")
    return errors


def example_imagery_errors(example: dict, model: pystac.Item) -> list[str]:
    """Errors in the fine-tune example's xyz imagery: one link for a single input, else one titled with each input."""
    inputs = [model_input["name"] for model_input in model.properties["mlm:input"]]
    links = [link for link in example.get("links", []) if link["rel"] == "xyz"]
    if len(inputs) == 1:
        return [] if len(links) == 1 else ["needs one xyz link to its imagery"]
    titled = {link.get("title") for link in links}
    return [f"lacks an xyz link titled '{name}' for that input" for name in inputs if name not in titled]


def finetune_proof_errors(model: pystac.Item, model_dir: Path) -> list[str]:
    """Errors in a trainable model's scores, split areas, pretraining source and fine-tune example."""
    if model_dir.name in FINETUNE_PROOF_PENDING:
        return []
    properties = model.properties
    errors = []
    if properties.get("mlm:pretrained") and not properties.get("mlm:pretrained_source"):
        errors.append("mlm:pretrained is true, so mlm:pretrained_source must name the pretraining data")
    scores = properties.get("fair:metrics", {})
    if unscored := [entry["key"] for entry in properties.get("fair:metrics_spec", []) if entry["key"] not in scores]:
        errors.append(f"fair:metrics lacks a base model score for {unscored}")
    areas, split_errors = split_areas(model)
    errors += split_errors
    return errors + finetune_example_errors(model, model_dir, areas.get("train"))


def sample_errors(model: pystac.Item, model_dir: Path) -> list[str]:
    sample_path = model_dir / "sample" / "stac-item.json"
    if not sample_path.is_file():
        return [f"trainable model has no sample dataset at {sample_path}"]
    packed = pystac.Item.from_file(str(sample_path))
    if missing := [key for key, asset in packed.assets.items() if not (sample_path.parent / asset.href).is_file()]:
        return [f"sample asset {key} is missing at {sample_path.parent / packed.assets[key].href}" for key in missing]
    with tempfile.TemporaryDirectory() as unpacked:
        try:
            sample = pystac.Item.from_file(str(unpack_sample(sample_path, Path(unpacked))))
        except ValueError as exc:  # report it beside the other models' results
            return [f"sample: {exc}"]
        errors = [f"sample: {err}" for err in validate_item(sample)]
        errors += [f"sample: {err}" for err in validate_compatibility(model, sample)]
        for key, asset in sample.assets.items():
            target = Path(unpacked) / asset.href
            if "data" in (asset.roles or []) and len(list(target.glob("*.tif"))) < SAMPLE_MIN_CHIPS:
                errors.append(f"sample asset {key} has fewer than {SAMPLE_MIN_CHIPS} chips")
            if "labels" in (asset.roles or []):
                features = json.loads(target.read_text())["features"]
                try:
                    adapt_features(features, sample.properties, model.properties)
                except LabelClassError as exc:
                    errors.append(f"sample labels do not fit the model classes: {exc}")
    size = sum(f.stat().st_size for f in sample_path.parent.rglob("*") if f.is_file())
    if size > SAMPLE_MAX_BYTES:
        errors.append(f"sample is {size / 1e6:.1f} MB, over the {SAMPLE_MAX_BYTES / 1e6:.1f} MB limit")
    return errors


def main() -> int:
    paths = sorted(glob.glob("models/*/stac-item.json"))
    if not paths:
        print("No stac-item.json found")
        return 1

    failed = False
    for path in paths:
        item = pystac.Item.from_file(path)
        errors = validate_item(item) + validate_model_weight_href(item)
        if is_trainable(item.assets):
            errors += sample_errors(item, Path(path).parent)
            errors += finetune_proof_errors(item, Path(path).parent)

        if errors:
            failed = True
            print(f"FAIL {path}")
            for err in errors:
                print(f"  {err}")
        else:
            print(f"OK   {path}")

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
