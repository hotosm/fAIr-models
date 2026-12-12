import importlib.util
import json
import shutil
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

_MODEL = Path(__file__).parent.parent / "models" / "lundai_convnext_buildings"


@pytest.fixture
def model_dir(tmp_path: Path) -> Path:
    target = tmp_path / "lundai_convnext_buildings"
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
