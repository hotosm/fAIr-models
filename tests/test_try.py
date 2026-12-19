import importlib.util
import json
from pathlib import Path

import pytest

from fair.sample import pack_sample
from fair.stac.inputs import input_imagery_title
from tests.test_sample import ZOOM, write_sample

_spec = importlib.util.spec_from_file_location("try_script", Path(__file__).parent.parent / "scripts" / "try.py")
assert _spec is not None and _spec.loader is not None
try_script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(try_script)

TITILER = "https://titiler.example/cog/tiles/WebMercatorQuad/{z}/{x}/{y}@1x?url=https%3A%2F%2Fexample%2Fpost.tif"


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
    item["properties"].update({"fair:geometry_type": "polygon", "label:properties": ["class"]})
    item["links"] = [
        {"rel": "source", "href": "https://pre/{z}/{x}/{y}", "title": input_imagery_title("pre")},
        {"rel": "source", "href": "https://post/{z}/{x}/{y}", "title": input_imagery_title("post")},
    ]
    (sample / "stac-item.json").write_text(json.dumps(item))

    data = try_script.TrainingData.from_sample(tmp_path, ["post", "pre"])

    assert data.imagery == {"post": "https://post/{z}/{x}/{y}", "pre": "https://pre/{z}/{x}/{y}"}
    assert data.zoom == ZOOM
