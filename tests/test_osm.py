import json

import pytest
from geomltoolkits.downloader import osm as toolkit

from fair.osm import OSMFetchError, check_tags, chips_area, features_on_chips, fetch_osm, tag_rules

FEATURES = {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {"osm_id": 1}}]}
AREA = {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]]}


@pytest.mark.parametrize(
    ("tags", "message"),
    [
        ({}, "at least one key"),
        ({f"k{i}": ["*"] for i in range(21)}, "at most 20 keys"),
        ({"": ["*"]}, "tag key"),
        ({"building": ["yes\nno"]}, "tag value"),
        ({"building": ["x" * 256]}, "tag value"),
        ({"building": []}, "1 to 50 values"),
        ({"building": [f"v{i}" for i in range(51)]}, "1 to 50 values"),
        ({"building": "yes"}, "a list of 1 to 50 values"),
    ],
)
def test_check_tags_rejects_empty_long_or_control_characters(tags, message) -> None:
    with pytest.raises(ValueError, match=message):
        check_tags(tags)


def test_check_tags_accepts_real_osm_values() -> None:
    tags = {"surface": ["concrete;asphalt"], "addr:housenumber": ["12/3"], "name": ["Café"]}
    assert check_tags(tags) == tags


def test_check_tags_collapses_a_wildcard() -> None:
    assert check_tags({"building": ["yes", "*"], "roof:material": ["metal_sheet"]}) == {
        "building": ["*"],
        "roof:material": ["metal_sheet"],
    }


def test_features_on_chips_keeps_edge_crossers_and_drops_the_rest() -> None:
    def square(x0: float, y0: float, x1: float, y1: float) -> dict:
        ring = [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]
        return {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]}}

    inside, crossing, outside = square(0.1, 0.1, 0.2, 0.2), square(0.9, 0.9, 1.1, 1.1), square(2, 2, 3, 3)
    assert features_on_chips([inside, crossing, outside], [(0.0, 0.0, 1.0, 1.0)]) == [inside, crossing]


def test_tag_rules_keep_a_feature_matching_any_key() -> None:
    assert tag_rules({"building": ["yes", "*"], "amenity": ["school", "clinic"]}) == [
        {"building": True},
        {"amenity": ["school", "clinic"]},
    ]


def test_chips_area_merges_touching_chips_and_keeps_far_ones_apart() -> None:
    area = chips_area([(0.0, 0.0, 1.0, 1.0), (1.0, 0.0, 2.0, 1.0), (10.0, 10.0, 11.0, 11.0)])
    assert area["type"] == "MultiPolygon"
    assert len(area["coordinates"]) == 2


def test_chips_area_needs_a_chip() -> None:
    with pytest.raises(ValueError, match="at least one chip"):
        chips_area([])


@pytest.mark.parametrize(
    ("engine", "source", "url"),
    [("raw-data", "rawdata", "https://raw.test/v1"), ("postpass", "postpass", "https://pp.test")],
)
def test_fetch_osm_asks_geomltoolkits_for_the_area_and_saves_the_answer(
    tmp_path, monkeypatch, engine, source, url
) -> None:
    calls = []

    async def download(**kwargs):
        calls.append(kwargs)
        return FEATURES

    monkeypatch.setattr(toolkit, "download_osm_data", download)
    target = fetch_osm(
        engine,
        {"natural": ["tree"]},
        ["point", "polygon"],
        AREA,
        tmp_path / "o.geojson",
        raw_data_api_url="https://raw.test/v1",
        postpass_api_url="https://pp.test",
        timeout_s=42,
    )
    assert json.loads(target.read_bytes()) == FEATURES
    assert calls == [
        {
            "geojson": AREA,
            "source": source,
            "api_url": url,
            "tags": [{"natural": ["tree"]}],
            "geometry_types": ["point", "polygon"],
            "use_st_within": False,
            "max_wait_seconds": 42,
        }
    ]


@pytest.mark.parametrize("error", [toolkit.OSMDownloadError("HTTP 406: Area too large"), TimeoutError("600 seconds")])
def test_fetch_osm_raises_one_error_type(tmp_path, monkeypatch, error) -> None:
    async def download(**kwargs):
        raise error

    monkeypatch.setattr(toolkit, "download_osm_data", download)
    with pytest.raises(OSMFetchError, match=str(error)):
        fetch_osm("raw-data", {"building": ["*"]}, ["polygon"], AREA, tmp_path / "o.geojson")


def test_fetch_osm_rejects_an_unknown_engine(tmp_path) -> None:
    with pytest.raises(ValueError, match="engine"):
        fetch_osm("overpass", {"building": ["*"]}, ["polygon"], AREA, tmp_path / "o.geojson")  # ty: ignore[invalid-argument-type]
