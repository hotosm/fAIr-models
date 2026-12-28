import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

from fair.sample import pack_sample
from fair.stac.inputs import input_imagery_title
from tests.test_sample import ZOOM, write_sample

_spec = importlib.util.spec_from_file_location("try_script", Path(__file__).parent.parent / "scripts" / "try.py")
assert _spec is not None and _spec.loader is not None
try_script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(try_script)

TITILER = "https://titiler.example/cog/tiles/WebMercatorQuad/{z}/{x}/{y}@1x?url=https%3A%2F%2Fexample%2Fpost.tif"


@pytest.mark.parametrize(
    ("settings", "runtimes", "expected"),
    [
        ({}, {"runc": {}, "nvidia": {}}, True),
        ({"PIPELINE_STEP_RUNTIME": ""}, {"runc": {}, "nvidia": {}}, True),
        ({}, {"runc": {}}, False),
        ({"PIPELINE_STEP_RUNTIME": "runc"}, {"runc": {}, "nvidia": {}}, False),
    ],
)
def test_steps_use_the_gpu_only_when_nvidia_is_there_and_unset(settings, runtimes, expected) -> None:
    assert try_script.wants_gpu_steps(settings, runtimes) is expected


def test_bare_imagery_url_goes_to_the_only_input() -> None:
    assert try_script.imagery_by_input([TITILER], ["image"]) == {"image": TITILER}


def test_named_imagery_maps_each_input_in_model_input_order() -> None:
    imagery = try_script.imagery_by_input(["pre=https://pre/{z}/{x}/{y}", f"post={TITILER}"], ["post", "pre"])

    assert imagery == {"post": TITILER, "pre": "https://pre/{z}/{x}/{y}"}
    assert list(imagery) == ["post", "pre"]


@pytest.mark.parametrize(
    "values",
    [
        [TITILER],
        ["post=https://post/{z}/{x}/{y}"],
        ["post=https://a/{z}/{x}/{y}", "post=https://b/{z}/{x}/{y}", "pre=https://pre/{z}/{x}/{y}"],
        ["post=https://post/{z}/{x}/{y}", "before=https://pre/{z}/{x}/{y}"],
    ],
)
def test_imagery_that_does_not_name_every_input_once_is_refused(values: list[str]) -> None:
    with pytest.raises(try_script.StepError):
        try_script.imagery_by_input(values, ["post", "pre"])


def test_sample_imagery_and_zoom_come_from_the_packed_sample(tmp_path: Path) -> None:
    sample = tmp_path / "sample"
    write_sample(sample, columns=2, rows=1)
    pack_sample(sample / "stac-item.json")
    item = json.loads((sample / "stac-item.json").read_text())
    item["bbox"] = [85.1, 27.9, 85.2, 28.0]
    item["properties"].update({"keywords": ["building", "polygon"], "label:properties": ["class"]})
    item["links"] = [
        {"rel": "source", "href": "https://pre/{z}/{x}/{y}", "title": input_imagery_title("pre")},
        {"rel": "source", "href": "https://post/{z}/{x}/{y}", "title": input_imagery_title("post")},
    ]
    (sample / "stac-item.json").write_text(json.dumps(item))

    data = try_script.TrainingData.from_sample(tmp_path, ["post", "pre"])

    assert data.imagery == {"post": "https://post/{z}/{x}/{y}", "pre": "https://pre/{z}/{x}/{y}"}
    assert data.zoom == ZOOM
    assert data.geometry_types == ["polygon"]


def test_own_labels_send_every_geometry_type_they_hold(tmp_path: Path) -> None:
    labels = tmp_path / "trees.geojson"
    tree = {"type": "Feature", "properties": {}, "geometry": {"type": "Point", "coordinates": [0.5, 0.5]}}
    group = {
        "type": "Feature",
        "properties": {},
        "geometry": {"type": "MultiPolygon", "coordinates": [[[[0, 0], [1, 0], [1, 1], [0, 0]]]]},
    }
    labels.write_text(json.dumps({"type": "FeatureCollection", "features": [tree, group, tree]}))

    data = try_script.TrainingData.from_labels(labels, {"image": "https://t/{z}/{x}/{y}"}, 19, None)

    assert data.geometry_types == ["point", "polygon"]


def test_finetune_example_gives_its_imagery_and_downloaded_labels(tmp_path: Path, monkeypatch) -> None:
    model_dir = Path(__file__).parent.parent / "models" / "dinov3_damage"
    item = json.loads((model_dir / "stac-item.json").read_text())
    link = next(link for link in item["links"] if link["rel"] == try_script.FINETUNE_EXAMPLE_REL)
    labels = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"class": "destroyed"},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[85.13, 27.88], [85.14, 27.88], [85.14, 27.9], [85.13, 27.88]]],
                },
            }
        ],
    }
    monkeypatch.setattr(try_script, "CACHE", tmp_path)
    monkeypatch.setattr(try_script.httpx, "get", lambda href, **kwargs: try_script.httpx.Response(200, json=labels))

    data = try_script.TrainingData.from_example(model_dir, link, ["pre", "post"])

    assert data.imagery["pre"].endswith("ids=6a92f09910691da75dd828c3")
    assert data.imagery["post"].endswith("ids=6a9fc8629626406760102f7d")
    assert json.loads(data.labels.read_text()) == labels
    assert data.bounds == (85.13, 27.88, 85.14, 27.9)
    assert data.zoom == 18
    assert data.class_property == "class"


def test_fine_tune_sends_the_example_class_map(tmp_path: Path) -> None:
    trial = _trial("dinov3_convnext_buildings", overrides=None, train_timeout=1)
    trial.base_model_id, trial.dataset_id, trial.class_map = "base", "dataset", {"class=yes": "building"}
    posted = {}

    class Api:
        def post(self, path: str, payload: dict) -> dict:
            posted.update(payload)
            return {"id": 1}

        def wait(self, *args: object) -> dict:
            return {"status": "completed"}

    trial.api = Api()
    trial.fine_tune()

    assert posted["class_map"] == {"class=yes": "building"}


def test_finetune_example_reads_develop_urls_into_this_repository_from_the_checkout(
    tmp_path: Path, monkeypatch
) -> None:
    model_dir = tmp_path / "models" / "m"
    model_dir.mkdir(parents=True)
    line = {"type": "LineString", "coordinates": [[85.5, 27.6], [85.6, 27.7]]}
    labels = {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {}, "geometry": line}]}
    (model_dir / "labels.geojson").write_text(json.dumps(labels))
    example = {
        "id": "local-example",
        "properties": {"dataset:zoom": 19, "label:properties": ["highway"]},
        "links": [{"rel": "xyz", "href": "https://tiles.example/{z}/{x}/{y}"}],
        "assets": {"labels": {"href": try_script.REPO_RAW + "models/m/labels.geojson"}},
    }
    (model_dir / "example.json").write_text(json.dumps(example))
    monkeypatch.setattr(try_script, "CACHE", tmp_path / "cache")

    def no_download(href: str, **kwargs: object) -> None:
        raise AssertionError(f"downloaded {href}")

    monkeypatch.setattr(try_script.httpx, "get", no_download)

    data = try_script.TrainingData.from_example(model_dir, {"href": "example.json"}, ["image"])

    assert data.imagery == {"image": "https://tiles.example/{z}/{x}/{y}"}
    assert data.zoom == 19
    assert data.class_property == "highway"
    assert data.geometry_types == ["line"]


def _trial(model: str, **args: object) -> Any:
    trial = try_script.Trial.__new__(try_script.Trial)
    defaults = {"labels": None, "imagery": None, "zoom": None, "class_property": None, "sample": False}
    trial.args = try_script.argparse.Namespace(**(defaults | args))
    trial.source = try_script.ModelSource.from_checkout(model, Path(__file__).parent.parent)
    return trial


def test_training_data_defaults_to_the_finetune_example(monkeypatch) -> None:
    monkeypatch.setattr(try_script.TrainingData, "from_example", classmethod(lambda cls, *args: "example"))

    assert _trial("dinov3_damage").training_data() == "example"


def test_training_data_uses_the_sample_when_asked(monkeypatch) -> None:
    monkeypatch.setattr(try_script.TrainingData, "from_sample", classmethod(lambda cls, *args: "sample"))

    assert _trial("dinov3_damage", sample=True).training_data() == "sample"


def test_training_data_without_a_finetune_example_stops(tmp_path: Path) -> None:
    model_dir = tmp_path / "models" / "chesapeake_rsc_v2"
    model_dir.mkdir(parents=True)
    item = json.loads((Path(__file__).parent.parent / "models" / "chesapeake_rsc_v2" / "stac-item.json").read_text())
    item["links"] = [link for link in item["links"] if link["rel"] != "fair:finetune-example"]
    (model_dir / "stac-item.json").write_text(json.dumps(item))
    trial = _trial("chesapeake_rsc_v2")
    trial.source = try_script.ModelSource.from_checkout("chesapeake_rsc_v2", tmp_path)

    with pytest.raises(try_script.StepError, match="doesn't link a fair:finetune-example"):
        trial.training_data()
