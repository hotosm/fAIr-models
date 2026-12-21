import io
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import huggingface_hub
import mercantile
import pyarrow.parquet as pq
import pytest
import yaml
from PIL import Image
from shapely.geometry import box, mapping
from upath import UPath

from fair import hf
from fair.bundle import (
    chip_bounds,
    collect_chips,
    grid_tiles,
    write_imagery_pmtiles,
    write_labels_parquet,
    write_tiles_parquet,
)
from fair.hf import BUNDLE_FILES, DATA_FILE, ITEM_FILE, OSM_ATTRIBUTION, publish_dataset
from fair.stac.builders import build_dataset_item
from tests.test_bundle import X, Y, Z, _chip, _inside


class FakeHub:
    tags: ClassVar[set[str]] = set()
    calls: ClassVar[list[tuple[str, Any]]] = []
    files: ClassVar[dict[str, bytes]] = {}
    public: ClassVar[bool] = False

    def __init__(self, token: str | None = None) -> None:
        self.calls.append(("init", token))

    def create_repo(self, repo_id: str, **kwargs: Any) -> None:
        self.calls.append(("create_repo", (repo_id, kwargs)))

    def repo_info(self, repo_id: str, **kwargs: Any) -> Any:
        return SimpleNamespace(private=self.public is False)

    def list_repo_refs(self, repo_id: str, **kwargs: Any) -> Any:
        return SimpleNamespace(tags=[SimpleNamespace(name=tag) for tag in self.tags])

    def create_commit(self, repo_id: str, operations: list[Any], *, commit_message: str, **kwargs: Any) -> Any:
        self.calls.append(("create_commit", (repo_id, commit_message, kwargs)))
        self.files.update(
            {
                op.path_in_repo: op.path_or_fileobj
                if isinstance(op.path_or_fileobj, bytes)
                else Path(op.path_or_fileobj).read_bytes()
                for op in operations
            }
        )
        return SimpleNamespace(oid="abc")

    def create_tag(self, repo_id: str, *, tag: str, **kwargs: Any) -> None:
        self.calls.append(("create_tag", (repo_id, tag, kwargs)))


@pytest.fixture
def hub(monkeypatch: pytest.MonkeyPatch) -> type[FakeHub]:
    FakeHub.tags, FakeHub.calls, FakeHub.files, FakeHub.public = set(), [], {}, False
    monkeypatch.setattr(huggingface_hub, "HfApi", FakeHub)
    return FakeHub


def _bundle(tmp_path: Path, features: list[dict]) -> dict[str, Path]:
    chips_dir = tmp_path / "chips"
    chips_dir.mkdir()
    _chip(chips_dir, X, Y)
    _chip(chips_dir, X + 1, Y)
    chips = collect_chips([UPath(chips_dir)])
    bundle = {
        "labels_parquet": tmp_path / "labels.parquet",
        "tiles_parquet": tmp_path / "tiles.parquet",
        "imagery_pmtiles": tmp_path / "imagery.pmtiles",
    }
    write_labels_parquet(features, ["class"], bundle["labels_parquet"])
    bounds = chip_bounds(chips)
    write_tiles_parquet(chips, bounds, bundle["labels_parquet"], ["class"], bundle["tiles_parquet"])
    tiles = grid_tiles(bounds)
    assert tiles is not None
    write_imagery_pmtiles({tile: chips[chip_id] for tile, chip_id in tiles.items()}, bundle["imagery_pmtiles"])
    return bundle


def _item(tmp_path: Path, license_id: str | None = "ODbL-1.0") -> Any:
    labels = tmp_path / "labels.geojson"
    labels.write_text(json.dumps({"type": "FeatureCollection", "features": [_inside(X, Y, "building")]}))
    item = build_dataset_item(
        label_type="vector",
        label_tasks=["segmentation"],
        label_classes=[{"name": "class", "classes": ["building"]}],
        keywords=["building"],
        chips_hrefs={"image": "chips/"},
        labels_href=str(labels),
        title="Banepa Buildings",
        description="Buildings mapped over drone imagery.",
        user_id="osm-user-42",
        providers=[{"name": "HOT", "roles": ["producer"], "url": "https://www.hotosm.org"}],
        imagery_hrefs={"image": "https://tiles.example/{z}/{x}/{y}"},
        license_id=license_id,
    )
    return item


def _rows(hub: type[FakeHub]) -> list[dict]:
    return pq.read_table(io.BytesIO(hub.files[DATA_FILE])).to_pylist()


def _front_matter(hub: type[FakeHub]) -> dict:
    return yaml.safe_load(hub.files["README.md"].decode().split("---")[1])


def test_each_tile_becomes_a_row_with_its_image_and_its_labels(tmp_path: Path, hub: type[FakeHub]) -> None:
    bundle = _bundle(tmp_path, [_inside(X, Y, "building"), _inside(X, Y, "school")])

    url = publish_dataset(_item(tmp_path), bundle, "someone/banepa")

    assert url == "https://huggingface.co/datasets/someone/banepa"
    rows = {row["tile_x"]: row for row in _rows(hub)}
    assert sorted(rows) == [X, X + 1]
    labelled, empty = rows[X], rows[X + 1]
    assert (labelled["tile_y"], labelled["tile_z"]) == (Y, Z)
    assert labelled["num_features"] == 2
    assert json.loads(labelled["class_counts"]) == {"class=building": 1, "class=school": 1}
    classes = [feature["properties"] for feature in json.loads(labelled["label_geojson"])["features"]]
    assert sorted(classes, key=str) == [{"class": "building"}, {"class": "school"}]
    assert (empty["num_features"], json.loads(empty["label_geojson"])["features"]) == (0, [])
    image = Image.open(io.BytesIO(labelled["image"]["bytes"]))
    assert (image.format, image.size) == ("WEBP", (64, 64))
    bounds = [labelled[f"bbox_{side}"] for side in ("west", "south", "east", "north")]
    assert bounds == pytest.approx(list(mercantile.bounds(X, Y, Z)))


def test_the_parquet_tells_datasets_that_image_is_an_image(tmp_path: Path, hub: type[FakeHub]) -> None:
    publish_dataset(_item(tmp_path), _bundle(tmp_path, [_inside(X, Y, "building")]), "someone/banepa")

    metadata = pq.read_schema(io.BytesIO(hub.files[DATA_FILE])).metadata[b"huggingface"]
    assert json.loads(metadata)["info"]["features"]["image"] == {"_type": "Image"}


def test_the_repo_is_created_private_tagged_with_the_version_and_holds_the_item(
    tmp_path: Path, hub: type[FakeHub]
) -> None:
    item = _item(tmp_path)

    publish_dataset(item, _bundle(tmp_path, [_inside(X, Y, "building")]), "someone/banepa", token="secret")

    calls = dict(hub.calls)
    assert calls["init"] == "secret"
    assert calls["create_repo"] == ("someone/banepa", {"repo_type": "dataset", "private": True, "exist_ok": True})
    assert calls["create_tag"] == ("someone/banepa", "v1", {"repo_type": "dataset", "revision": "abc"})
    assert calls["create_commit"] == ("someone/banepa", f"Publish {item.id} v1", {"repo_type": "dataset"})
    assert [name for name, _ in hub.calls].index("create_commit") < [name for name, _ in hub.calls].index("create_tag")
    published = json.loads(hub.files[ITEM_FILE])
    assert published["id"] == item.id
    assert published["properties"]["title"] == "Banepa Buildings"
    assert published["properties"]["version"] == "1"
    assert {"rel": "source", "href": "https://tiles.example/{z}/{x}/{y}"}.items() <= next(
        link for link in published["links"] if link["rel"] == "source"
    ).items()
    assert sorted(hub.files) == sorted(["README.md", DATA_FILE, ITEM_FILE, *BUNDLE_FILES.values()])


def test_the_bundle_files_are_uploaded_as_the_build_wrote_them(tmp_path: Path, hub: type[FakeHub]) -> None:
    bundle = _bundle(tmp_path, [_inside(X, Y, "building")])

    publish_dataset(_item(tmp_path), bundle, "someone/banepa")

    assert {name: hub.files[name] for name in BUNDLE_FILES.values()} == {
        BUNDLE_FILES[key]: path.read_bytes() for key, path in bundle.items()
    }


def test_the_tile_copy_is_written_a_row_group_at_a_time(
    tmp_path: Path, hub: type[FakeHub], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(hf, "ROW_GROUP_SIZE", 1)

    publish_dataset(_item(tmp_path), _bundle(tmp_path, [_inside(X, Y, "building")]), "someone/banepa")

    assert pq.ParquetFile(io.BytesIO(hub.files[DATA_FILE])).metadata.num_row_groups == 2
    assert len(_rows(hub)) == 2


def test_a_bad_repo_id_is_refused_before_the_hub_is_called(tmp_path: Path, hub: type[FakeHub]) -> None:
    with pytest.raises(huggingface_hub.errors.HFValidationError):
        publish_dataset(_item(tmp_path), _bundle(tmp_path, [_inside(X, Y, "building")]), "someone/" + "a" * 97)

    assert hub.calls == []


def test_a_repo_id_without_a_namespace_is_refused_before_the_hub_is_called(tmp_path: Path, hub: type[FakeHub]) -> None:
    with pytest.raises(ValueError, match="needs a namespace"):
        publish_dataset(_item(tmp_path), _bundle(tmp_path, [_inside(X, Y, "building")]), "banepa")

    assert hub.calls == []


def test_a_label_property_the_bundle_lacks_is_refused(tmp_path: Path, hub: type[FakeHub]) -> None:
    item = _item(tmp_path)
    item.properties["label:properties"] = ["class", "kind"]

    with pytest.raises(KeyError, match="kind"):
        publish_dataset(item, _bundle(tmp_path, [_inside(X, Y, "building")]), "someone/banepa")

    assert hub.calls == []


def test_no_repo_is_created_when_a_tile_has_no_image(tmp_path: Path, hub: type[FakeHub]) -> None:
    bundle = _bundle(tmp_path, [_inside(X, Y, "building")])
    one_chip = tmp_path / "one"
    one_chip.mkdir()
    _chip(one_chip, X, Y)
    chips = collect_chips([UPath(one_chip)])
    tiles = grid_tiles(chip_bounds(chips))
    assert tiles is not None
    write_imagery_pmtiles({tile: chips[chip_id] for tile, chip_id in tiles.items()}, bundle["imagery_pmtiles"])

    with pytest.raises(ValueError, match="has no tile"):
        publish_dataset(_item(tmp_path), bundle, "someone/banepa")

    assert hub.calls == []


def test_the_card_names_the_license_classes_imagery_and_credit(tmp_path: Path, hub: type[FakeHub]) -> None:
    labels = [_inside(X, Y, "building"), _inside(X + 1, Y, "building"), _inside(X, Y, "school")]

    publish_dataset(_item(tmp_path, "CC-BY-4.0"), _bundle(tmp_path, labels), "someone/banepa")

    card = hub.files["README.md"].decode()
    front = _front_matter(hub)
    assert front["license"] == "cc-by-4.0"
    assert front["pretty_name"] == "Banepa Buildings"
    assert {config["config_name"]: config["data_files"][0]["path"] for config in front["configs"]} == {
        "labels": BUNDLE_FILES["labels_parquet"],
        "tiles": BUNDLE_FILES["tiles_parquet"],
        "tile_images": "data/train-*",
    }
    assert front["configs"][0]["default"] is True
    assert "| Label license | CC-BY-4.0 |" in card
    assert "| `class=building` | 2 |" in card and "| `class=school` | 1 |" in card
    assert "| Tiles | 2 |" in card
    assert "[HOT](https://www.hotosm.org)" in card
    assert "- https://tiles.example/{z}/{x}/{y}\n" in card
    assert 'load_dataset("someone/banepa", "tile_images", split="train")' in card
    assert OSM_ATTRIBUTION not in card


def test_the_card_credits_openstreetmap_and_lists_the_imagery_links_as_given(
    tmp_path: Path, hub: type[FakeHub]
) -> None:
    item = _item(tmp_path, "ODbL-1.0")
    item.links[[link.rel for link in item.links].index("source")].target = "https://t.example/{z}/{x}/{y}?key=secret"

    publish_dataset(item, _bundle(tmp_path, [_inside(X, Y, "building")]), "someone/banepa")

    card = hub.files["README.md"].decode()
    assert OSM_ATTRIBUTION in card
    assert "- https://t.example/{z}/{x}/{y}?key=secret\n" in card


def test_a_label_on_two_tiles_is_counted_once_in_the_card(tmp_path: Path, hub: type[FakeHub]) -> None:
    west, south, _, north = mercantile.bounds(X, Y, Z)
    _, _, east, _ = mercantile.bounds(X + 1, Y, Z)
    road = {"type": "Feature", "properties": {"class": "road"}, "geometry": mapping(box(west, south, east, north))}

    publish_dataset(_item(tmp_path), _bundle(tmp_path, [road]), "someone/banepa")

    assert [row["num_features"] for row in _rows(hub)] == [1, 1]
    assert "| `class=road` | 1 |" in hub.files["README.md"].decode()


@pytest.mark.parametrize(
    ("spdx", "hub_id"),
    [
        ("ODbL-1.0", "odbl"),
        ("ODC-By-1.0", "odc-by"),
        ("PDDL-1.0", "pddl"),
        ("CC-BY-4.0", "cc-by-4.0"),
        ("MIT", "mit"),
    ],
)
def test_licenses_take_the_ids_the_hub_lists(tmp_path: Path, hub: type[FakeHub], spdx: str, hub_id: str) -> None:
    publish_dataset(_item(tmp_path, spdx), _bundle(tmp_path, [_inside(X, Y, "building")]), "someone/banepa")

    assert f"license: {hub_id}\n" in hub.files["README.md"].decode()


def test_a_version_the_repo_already_has_is_not_published_again(tmp_path: Path, hub: type[FakeHub]) -> None:
    hub.tags = {"v1"}

    with pytest.raises(ValueError, match="already has v1"):
        publish_dataset(_item(tmp_path), _bundle(tmp_path, [_inside(X, Y, "building")]), "someone/banepa")

    assert "create_commit" not in dict(hub.calls)


def test_an_item_without_a_license_is_refused(tmp_path: Path, hub: type[FakeHub]) -> None:
    with pytest.raises(ValueError, match="no license"):
        publish_dataset(_item(tmp_path, None), _bundle(tmp_path, [_inside(X, Y, "building")]), "someone/banepa")

    assert hub.calls == []


def test_a_bundle_without_one_imagery_file_is_refused(tmp_path: Path, hub: type[FakeHub]) -> None:
    bundle = _bundle(tmp_path, [_inside(X, Y, "building")])
    bundle["imagery_pmtiles_pre"] = bundle.pop("imagery_pmtiles")

    with pytest.raises(ValueError, match=r"no \['imagery_pmtiles'\]"):
        publish_dataset(_item(tmp_path), bundle, "someone/banepa")

    assert hub.calls == []


def test_an_existing_public_repo_is_not_published_to(tmp_path: Path, hub: type[FakeHub]) -> None:
    hub.public = True

    with pytest.raises(ValueError, match="already exists and is public"):
        publish_dataset(_item(tmp_path), _bundle(tmp_path, [_inside(X, Y, "building")]), "someone/banepa")

    assert "create_commit" not in dict(hub.calls)


def test_raster_labels_are_refused(tmp_path: Path, hub: type[FakeHub]) -> None:
    item = _item(tmp_path)
    item.properties["label:type"] = "raster"

    with pytest.raises(ValueError, match="only vector labels"):
        publish_dataset(item, _bundle(tmp_path, [_inside(X, Y, "building")]), "someone/banepa")

    assert hub.calls == []
