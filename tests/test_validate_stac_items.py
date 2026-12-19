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


def _checkout_or_splits(train: list[float]) -> Callable[[str], dict]:
    read_checkout = validate_stac_items.fetch_json

    def fetch(href: str) -> dict:
        return read_checkout(href) if href.startswith(validate_stac_items.REPO_RAW) else _splits(train)

    return fetch


@pytest.fixture
def damage_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    target = tmp_path / "models" / "dinov3_damage"
    target.mkdir(parents=True)
    shutil.copy(_DAMAGE / "stac-item.json", target / "stac-item.json")
    shutil.copy(_DAMAGE / "finetune-example.json", target / "finetune-example.json")
    monkeypatch.setattr(validate_stac_items, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(validate_stac_items, "fetch_json", _checkout_or_splits([10.0, 10.0, 11.0, 11.0]))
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


def test_model_pending_its_finetune_proof_skips_the_check(damage_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(validate_stac_items, "FINETUNE_PROOF_PENDING", {"dinov3_damage"})
    _edit(damage_dir / "stac-item.json", lambda item: item.update(links=[]))

    assert _proof_errors(damage_dir) == []


def test_model_without_finetune_example_fails(damage_dir: Path) -> None:
    _edit(damage_dir / "stac-item.json", lambda item: item.update(links=[]))

    assert any("fair:finetune-example link" in error for error in _proof_errors(damage_dir))


def test_finetune_example_missing_an_input_imagery_fails(damage_dir: Path) -> None:
    _edit(damage_dir / "finetune-example.json", lambda item: item["links"].pop())

    assert "fine-tune example lacks an xyz link titled 'post' for that input" in _proof_errors(damage_dir)


def test_finetune_example_without_dataset_zoom_fails(damage_dir: Path) -> None:
    _edit(damage_dir / "finetune-example.json", lambda item: item["properties"].pop("dataset:zoom"))

    assert "fine-tune example lacks dataset:zoom, the zoom its imagery is read at" in _proof_errors(damage_dir)


def test_finetune_example_without_the_label_extension_fails(damage_dir: Path) -> None:
    _edit(damage_dir / "finetune-example.json", lambda item: item.update(stac_extensions=[]))

    assert "fine-tune example doesn't declare the STAC Label extension" in _proof_errors(damage_dir)


def test_finetune_example_without_labels_fails(damage_dir: Path) -> None:
    _edit(damage_dir / "finetune-example.json", lambda item: item.update(assets={}))

    assert "fine-tune example lacks a labels asset" in _proof_errors(damage_dir)


def _guru_example() -> dict:
    example = json.loads((_DAMAGE / "finetune-example.json").read_text())
    example["links"] = [{"rel": "xyz", "href": "https://tiles.example/{z}/{x}/{y}", "title": "OpenAerialMap"}]
    return example


def _single_input(item: dict) -> None:
    item["properties"]["mlm:input"] = item["properties"]["mlm:input"][:1]
    item["links"] = [{"rel": "fair:finetune-example", "href": "https://guru.example/project-1.json"}]


def _serve(monkeypatch: pytest.MonkeyPatch, example: dict) -> None:
    documents = {"https://guru.example/project-1.json": example}
    monkeypatch.setattr(
        validate_stac_items, "fetch_json", lambda href: documents.get(href, _splits([10.0, 10.0, 11.0, 11.0]))
    )


def test_single_input_model_takes_a_remote_guru_item(damage_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _edit(damage_dir / "stac-item.json", _single_input)
    _serve(monkeypatch, _guru_example())

    assert _proof_errors(damage_dir) == []


def test_single_input_model_with_two_imagery_links_fails(damage_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _edit(damage_dir / "stac-item.json", _single_input)
    example = _guru_example()
    example["links"] *= 2
    _serve(monkeypatch, example)

    assert "fine-tune example needs one xyz link to its imagery" in _proof_errors(damage_dir)


def test_develop_urls_into_this_repository_are_read_from_the_checkout(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "models" / "m").mkdir(parents=True)
    (tmp_path / "models" / "m" / "splits.geojson").write_text(json.dumps({"features": []}))
    monkeypatch.setattr(validate_stac_items, "REPO_ROOT", tmp_path)

    assert validate_stac_items.fetch_json(validate_stac_items.REPO_RAW + "models/m/splits.geojson") == {"features": []}


def test_labels_url_into_this_repository_must_exist_in_the_checkout(damage_dir: Path) -> None:
    href = validate_stac_items.REPO_RAW + "models/dinov3_damage/labels.geojson"
    _edit(damage_dir / "finetune-example.json", lambda item: item["assets"]["labels"].update(href=href))

    assert f"fine-tune example labels {href} aren't in this repository" in _proof_errors(damage_dir)


def test_finetune_example_inside_the_train_area_fails(damage_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(validate_stac_items, "fetch_json", _checkout_or_splits(_TRISHULI))

    assert any("overlaps the base model's train area" in error for error in _proof_errors(damage_dir))


def test_splits_without_a_test_area_fails(damage_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    splits = _splits([10.0, 10.0, 11.0, 11.0])
    splits["features"].pop()
    fetch = validate_stac_items.fetch_json
    monkeypatch.setattr(
        validate_stac_items, "fetch_json", lambda href: fetch(href) if "finetune-example" in href else splits
    )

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


def test_finetune_example_beside_the_item_passes(damage_dir: Path) -> None:
    def relative(item: dict) -> None:
        [link] = [link for link in item["links"] if link["rel"] == "fair:finetune-example"]
        link["href"] = "./finetune-example.json"

    _edit(damage_dir / "stac-item.json", relative)

    assert _proof_errors(damage_dir) == []


def test_finetune_example_classes_outside_the_model_fail(damage_dir: Path) -> None:
    _edit(
        damage_dir / "finetune-example.json",
        lambda item: item["properties"].update({"label:classes": [{"name": "class", "classes": ["yes"]}]}),
    )

    assert any("match no model class" in error for error in _proof_errors(damage_dir))


def test_finetune_example_classes_pass_through_the_link_class_map(damage_dir: Path) -> None:
    _edit(
        damage_dir / "finetune-example.json",
        lambda item: item["properties"].update({"label:classes": [{"name": "class", "classes": ["yes"]}]}),
    )

    def class_map(item: dict) -> None:
        [link] = [link for link in item["links"] if link["rel"] == "fair:finetune-example"]
        link["fair:class_map"] = {"class=yes": "destroyed"}

    _edit(damage_dir / "stac-item.json", class_map)

    assert _proof_errors(damage_dir) == []


def test_finetune_example_link_to_a_missing_file_fails(damage_dir: Path) -> None:
    (damage_dir / "finetune-example.json").unlink()

    assert any("is not a readable STAC item" in error for error in _proof_errors(damage_dir))
