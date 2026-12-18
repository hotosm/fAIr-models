import importlib.util
import json
import shutil
from collections.abc import Callable
from pathlib import Path

import pystac
import pytest
import rasterio
from rasterio.shutil import copy
from rasterio.windows import Window

_spec = importlib.util.spec_from_file_location(
    "validate_stac_items", Path(__file__).parent.parent / "scripts" / "validate_stac_items.py"
)
assert _spec is not None and _spec.loader is not None
validate_stac_items = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(validate_stac_items)

_MODEL = Path(__file__).parent.parent / "models" / "dinov3_convnext_buildings"


@pytest.fixture
def model_dir(tmp_path: Path) -> Path:
    target = tmp_path / "dinov3_convnext_buildings"
    shutil.copytree(_MODEL / "sample", target / "sample")
    shutil.copy(_MODEL / "stac-item.json", target / "stac-item.json")
    return target


def _errors(model_dir: Path) -> list[str]:
    model = pystac.Item.from_file(str(model_dir / "stac-item.json"))
    return validate_stac_items.sample_errors(model, model_dir)


def test_shipped_sample_passes(model_dir: Path) -> None:
    assert _errors(model_dir) == []


def test_missing_sample_fails(model_dir: Path) -> None:
    shutil.rmtree(model_dir / "sample")

    assert any("no sample dataset" in error for error in _errors(model_dir))


def test_sample_with_another_geometry_fails(model_dir: Path) -> None:
    item_path = model_dir / "sample" / "stac-item.json"
    item = json.loads(item_path.read_text())
    item["properties"]["keywords"] = ["building", "semantic-segmentation", "line"]
    item["properties"]["fair:geometry_type"] = "line"
    item_path.write_text(json.dumps(item))

    assert any("Geometry type mismatch" in error for error in _errors(model_dir))


def test_sample_without_imagery_fails(model_dir: Path) -> None:
    (model_dir / "sample" / "image.tif").unlink()

    assert any("sample asset chips-image is missing" in error for error in _errors(model_dir))


def test_sample_without_labels_file_fails(model_dir: Path) -> None:
    (model_dir / "sample" / "labels.parquet").unlink()

    assert any("sample asset labels is missing" in error for error in _errors(model_dir))


def test_sample_with_fewer_than_25_chips_fails(model_dir: Path) -> None:
    imagery = model_dir / "sample" / "image.tif"
    with rasterio.open(imagery) as source:
        size = source.block_shapes[0][0]
        window = Window.from_slices((0, 4 * size), (0, 4 * size))
        profile = source.profile | {"width": 4 * size, "height": 4 * size, "transform": source.window_transform(window)}
        pixels = source.read(window=window)
    imagery.unlink()
    with rasterio.MemoryFile() as memory, memory.open(**(profile | {"driver": "GTiff"})) as cropped:
        cropped.write(pixels)
        copy(cropped, imagery, driver="COG", blocksize=size, overviews="NONE")

    assert any("fewer than 25 chips" in error for error in _errors(model_dir))


def test_oversized_sample_fails(model_dir: Path) -> None:
    (model_dir / "sample" / "padding.bin").write_bytes(b"0" * (validate_stac_items.SAMPLE_MAX_BYTES + 1))

    assert any("over the" in error for error in _errors(model_dir))


def test_sample_label_column_missing_from_label_properties_fails(model_dir: Path) -> None:
    item_path = model_dir / "sample" / "stac-item.json"
    item = json.loads(item_path.read_text())
    item["properties"]["label:properties"] = ["highway"]
    item_path.write_text(json.dumps(item))

    assert any("column building is not JSON text" in error for error in _errors(model_dir))


def test_sample_classes_outside_the_model_fail(model_dir: Path) -> None:
    item_path = model_dir / "sample" / "stac-item.json"
    item = json.loads(item_path.read_text())
    item["properties"]["label:properties"] = ["building", "highway"]
    item["properties"]["label:classes"] = [{"name": "highway", "classes": ["primary"]}]
    item_path.write_text(json.dumps(item))

    assert any("do not fit the model classes" in error and "highway=primary" in error for error in _errors(model_dir))


_DAMAGE = Path(__file__).parent.parent / "models" / "dinov3_damage"
_TRISHULI = [85.13, 27.88, 85.14, 27.9]


def _box(west: float, south: float, east: float, north: float) -> dict:
    ring = [[west, south], [east, south], [east, north], [west, north], [west, south]]
    return {"type": "Polygon", "coordinates": [ring]}


def _splits(train: list[float]) -> dict:
    areas = {"train": train, "validate": [0.0, 0.0, 1.0, 1.0], "test": [2.0, 2.0, 3.0, 3.0]}
    return {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "geometry": _box(*bounds), "properties": {"ml-aoi:split": name}}
            for name, bounds in areas.items()
        ],
    }


@pytest.fixture
def damage_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    target = tmp_path / "dinov3_damage"
    target.mkdir()
    shutil.copy(_DAMAGE / "stac-item.json", target / "stac-item.json")
    shutil.copy(_DAMAGE / "finetune-example.json", target / "finetune-example.json")
    monkeypatch.setattr(validate_stac_items, "fetch_json", lambda href: _splits([10.0, 10.0, 11.0, 11.0]))
    monkeypatch.setattr(validate_stac_items, "validate_model_asset_urls", lambda item, required_keys: [])
    return target


def _edit(path: Path, change: Callable[[dict], object]) -> None:
    item = json.loads(path.read_text())
    change(item)
    path.write_text(json.dumps(item))


def _proof_errors(model_dir: Path) -> list[str]:
    model = pystac.Item.from_file(str(model_dir / "stac-item.json"))
    return validate_stac_items.finetune_proof_errors(model, model_dir)


def test_shipped_damage_model_proves_it_can_be_finetuned(damage_dir: Path) -> None:
    assert _proof_errors(damage_dir) == []


def test_model_without_finetune_example_fails(damage_dir: Path) -> None:
    _edit(damage_dir / "stac-item.json", lambda item: item.update(links=[]))

    assert any("fair:finetune-example link" in error for error in _proof_errors(damage_dir))


def test_finetune_example_missing_an_input_imagery_fails(damage_dir: Path) -> None:
    _edit(damage_dir / "finetune-example.json", lambda item: item["links"].pop())

    assert "fine-tune example lacks a source link titled 'Imagery for input post'" in _proof_errors(damage_dir)


def test_finetune_example_inside_the_train_area_fails(damage_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(validate_stac_items, "fetch_json", lambda href: _splits(_TRISHULI))

    assert any("overlaps the base model's train area" in error for error in _proof_errors(damage_dir))


def test_splits_without_a_test_area_fails(damage_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    splits = _splits([10.0, 10.0, 11.0, 11.0])
    splits["features"].pop()
    monkeypatch.setattr(validate_stac_items, "fetch_json", lambda href: splits)

    assert "splits asset lacks a test area" in _proof_errors(damage_dir)


def test_pretrained_model_without_pretrained_source_fails(damage_dir: Path) -> None:
    _edit(damage_dir / "stac-item.json", lambda item: item["properties"].pop("mlm:pretrained_source"))

    assert any("mlm:pretrained_source" in error for error in _proof_errors(damage_dir))


def test_unscored_metric_fails(damage_dir: Path) -> None:
    _edit(damage_dir / "stac-item.json", lambda item: item["properties"]["fair:metrics"].pop("loc_iou"))

    assert "fair:metrics lacks a base model score for ['loc_iou']" in _proof_errors(damage_dir)


def test_trainable_model_without_splits_asset_fails(damage_dir: Path) -> None:
    _edit(damage_dir / "stac-item.json", lambda item: item["assets"].pop("splits"))

    assert "trainable model lacks a splits asset with its train, validate and test areas" in _proof_errors(damage_dir)


def test_finetune_example_link_to_a_missing_file_fails(damage_dir: Path) -> None:
    (damage_dir / "finetune-example.json").unlink()

    assert any("which doesn't exist" in error for error in _proof_errors(damage_dir))
