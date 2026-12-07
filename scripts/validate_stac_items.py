#!/usr/bin/env python
"""Validate every model STAC item and, for trainable models, the sample dataset each one ships."""

import glob
import json
import sys
import tempfile
from pathlib import Path

import pystac

from fair.sample import unpack_sample
from fair.stac.label_classes import LabelClassError, adapt_features
from fair.stac.validators import is_trainable, validate_compatibility, validate_item, validate_model_weight_href

SAMPLE_MAX_BYTES = 5 * 1024 * 1024
SAMPLE_MIN_CHIPS = 25  # CI times predict on 25 sample chips (scripts/benchmark_inference.py)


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
