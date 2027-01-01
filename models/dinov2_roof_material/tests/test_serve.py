"""predict on toy chips with a stubbed ONNX session: real crops, roof weights and pooling."""

import http.client
import io
import json
import traceback
import urllib.error
import urllib.request
from email.message import Message
from pathlib import Path
from typing import Any

import mercantile
import numpy as np
import pytest
import rasterio
from shapely.geometry import shape

from models.dinov2_roof_material.predict import postprocess, predict, preprocess

METAL, THATCH = 0, 3
PARAMS = {"confidence_threshold": 0.5, "buildings_geojson_uri": ""}


class _BrightnessSession:
    """Logits that favour metal on a bright crop and thatch on a dark one."""

    def run(self, _outputs: list[str], feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        images = feeds["image"]
        cls_logits = np.zeros((len(images), 6), dtype=np.float32)
        for logits, image in zip(cls_logits, images, strict=True):
            logits[METAL if image.mean() > 0 else THATCH] = 5.0
        return [cls_logits, np.zeros((len(images), 6, 16, 16), dtype=np.float32)]


@pytest.fixture
def input_images(toy_chips: Path) -> dict[str, str]:
    return {"image": str(toy_chips)}


@pytest.fixture
def footprints(toy_labels: Path) -> Path:
    return toy_labels / "labels.geojson"


@pytest.fixture
def no_osm(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("OpenStreetMap was queried although footprints were given")

    monkeypatch.setattr("fair.osm.fetch_osm", fail)


@pytest.mark.usefixtures("no_osm")
def test_predict_uses_given_footprints(input_images: dict[str, str], footprints: Path) -> None:
    params = {**PARAMS, "buildings_geojson_uri": "https://example.com/not-read.geojson"}

    result = predict(_BrightnessSession(), input_images, params, buildings_path=footprints)

    assert result["type"] == "FeatureCollection"
    assert [feature["properties"]["roof_material"] for feature in result["features"]] == [METAL, THATCH]
    assert [feature["properties"]["osm_id"] for feature in result["features"]] == [1000, 1001]
    given = json.loads(footprints.read_text())["features"]
    for feature, building in zip(result["features"], given, strict=True):
        assert set(feature["properties"]) == {"roof_material", "confidence", "osm_id"}
        assert feature["properties"]["confidence"] > 0.9
        assert feature["geometry"] == building["geometry"]


@pytest.fixture
def requested_urls(footprints: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The URLs that `predict` downloads; each answers with the toy footprints."""
    urls = []

    def urlopen(url: str, timeout: float) -> Any:
        urls.append(url)
        return footprints.open("rb")

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    return urls


@pytest.mark.usefixtures("no_osm")
def test_predict_reads_footprints_from_the_url(input_images: dict[str, str], requested_urls: list[str]) -> None:
    url = "https://example.com/footprints.geojson"

    result = predict(_BrightnessSession(), input_images, {**PARAMS, "buildings_geojson_uri": url})

    assert requested_urls == [url]
    assert [feature["properties"]["osm_id"] for feature in result["features"]] == [1000, 1001]


@pytest.mark.usefixtures("no_osm")
def test_predict_waits_a_minute_at_most_for_the_url(
    input_images: dict[str, str], footprints: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    timeouts = []

    def urlopen(_url: str, timeout: float) -> Any:
        timeouts.append(timeout)
        return footprints.open("rb")

    monkeypatch.setattr("urllib.request.urlopen", urlopen)

    predict(_BrightnessSession(), input_images, {**PARAMS, "buildings_geojson_uri": "https://example.com/a.geojson"})

    assert timeouts == [60]


@pytest.mark.usefixtures("no_osm")
def test_footprint_url_with_parent_folders_reaches_no_local_file(
    input_images: dict[str, str], requested_urls: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    local = tmp_path / "local.geojson"
    local.write_text(json.dumps({"type": "FeatureCollection", "features": []}))
    before = local.read_bytes()
    url = "https://example.com/../local.geojson"

    result = predict(_BrightnessSession(), input_images, {**PARAMS, "buildings_geojson_uri": url})

    assert [feature["properties"]["osm_id"] for feature in result["features"]] == [1000, 1001]
    assert requested_urls == [url]
    assert list(tmp_path.iterdir()) == [local]
    assert local.read_bytes() == before


@pytest.mark.usefixtures("no_osm")
def test_footprint_url_without_a_path(input_images: dict[str, str], requested_urls: list[str]) -> None:
    url = "https://example.com/?request=GetFeature"

    result = predict(_BrightnessSession(), input_images, {**PARAMS, "buildings_geojson_uri": url})

    assert requested_urls == [url]
    assert [feature["properties"]["osm_id"] for feature in result["features"]] == [1000, 1001]


def _logged(error: BaseException) -> str:
    """What a log shows of an error, its causes included."""
    return "".join(traceback.format_exception(error))


@pytest.mark.usefixtures("no_osm")
@pytest.mark.parametrize(
    ("failure", "reason"),
    [
        (urllib.error.HTTPError("", 403, "Forbidden", Message(), None), "HTTP Error 403"),
        (
            urllib.error.HTTPError("", 302, "Redirection to url 'ftp://a/?key=SECRET' is not allowed", Message(), None),
            "HTTP Error 302",
        ),
        (urllib.error.URLError(TimeoutError("timed out")), "<urlopen error timed out>"),
        (TimeoutError("The read operation timed out"), "The read operation timed out"),
        (http.client.IncompleteRead(b"{", 9), "IncompleteRead(1 bytes read, 9 more expected)"),
    ],
)
def test_failed_footprint_download_names_the_setting_and_the_url_without_its_secrets(
    input_images: dict[str, str], monkeypatch: pytest.MonkeyPatch, failure: Exception, reason: str
) -> None:
    def urlopen(_url: str, timeout: float) -> Any:
        raise failure

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    url = "https://example.com/roofs.geojson?X-Signature=SECRET#SECRET"

    with pytest.raises(RuntimeError) as caught:
        predict(_BrightnessSession(), input_images, {**PARAMS, "buildings_geojson_uri": url})

    shown = "https://example.com/roofs.geojson"
    assert str(caught.value) == f"could not download buildings_geojson_uri {shown}: {reason}"
    assert "SECRET" not in _logged(caught.value)


@pytest.mark.usefixtures("no_osm")
@pytest.mark.parametrize(
    "url",
    [
        "https://user:12/SECRET@example.com/roofs.geojson",
        "https://user:12?SECRET@example.com/roofs.geojson",
        "https://user:12#SECRET@example.com/roofs.geojson",
        "https://SECRET@example.com/roofs.geojson",
    ],
)
def test_failed_download_from_a_url_with_a_user_name_leaves_the_url_out(
    input_images: dict[str, str], monkeypatch: pytest.MonkeyPatch, url: str
) -> None:
    def urlopen(_url: str, timeout: float) -> Any:
        raise urllib.error.URLError("unknown host")

    monkeypatch.setattr("urllib.request.urlopen", urlopen)

    with pytest.raises(RuntimeError) as caught:
        predict(_BrightnessSession(), input_images, {**PARAMS, "buildings_geojson_uri": url})

    assert str(caught.value) == "could not download buildings_geojson_uri: <urlopen error unknown host>"
    assert "SECRET" not in _logged(caught.value)


@pytest.mark.usefixtures("no_osm")
@pytest.mark.parametrize(
    "url",
    [
        "https://nohost.invalid/my roofs.geojson?key=SECRET",
        "https://nohost.invalid/caf\u00e9.geojson?key=SECRET",
        "https://user:SECRET@nohost.invalid/roofs.geojson",
        "https://user:SECRET/x@nohost.invalid/roofs.geojson",
        "https://user:SECRET?x@nohost.invalid/roofs.geojson",
        "https://user:SECRET#x@nohost.invalid/roofs.geojson",
    ],
)
def test_footprint_url_that_urllib_refuses(input_images: dict[str, str], url: str) -> None:
    with pytest.raises(RuntimeError) as caught:
        predict(_BrightnessSession(), input_images, {**PARAMS, "buildings_geojson_uri": url})

    assert str(caught.value).startswith("could not download buildings_geojson_uri: not a valid URL; ")
    assert "SECRET" not in _logged(caught.value)


class _RedirectToABadHost(urllib.request.BaseHandler):
    """Answers every https request with a redirect that urllib cannot parse."""

    handler_order = 100  # before urllib's own https handler

    def https_open(self, request: urllib.request.Request) -> Any:
        headers = Message()
        headers["Location"] = "https://[SECRET/roofs.geojson"
        return self.parent.error("http", request, io.BytesIO(), 302, "Found", headers)


@pytest.mark.usefixtures("no_osm")
def test_footprint_url_that_redirects_to_a_bad_host(
    input_images: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("urllib.request._opener", urllib.request.build_opener(_RedirectToABadHost))
    params = {**PARAMS, "buildings_geojson_uri": "https://example.com/roofs.geojson?key=SECRET"}

    with pytest.raises(RuntimeError, match="could not download buildings_geojson_uri: not a valid URL; ") as caught:
        predict(_BrightnessSession(), input_images, params)

    assert "SECRET" not in _logged(caught.value)


@pytest.mark.usefixtures("no_osm")
@pytest.mark.parametrize("content", [b"<!DOCTYPE html><title>Sign in</title>", b"PK\x03\x04\xff\xfe"])
def test_footprint_url_that_returns_no_json(
    input_images: dict[str, str], monkeypatch: pytest.MonkeyPatch, content: bytes
) -> None:
    monkeypatch.setattr("urllib.request.urlopen", lambda _url, timeout: io.BytesIO(content))
    params = {**PARAMS, "buildings_geojson_uri": "https://example.com/share/roofs"}

    with pytest.raises(ValueError, match="buildings_geojson_uri must link to a GeoJSON file"):
        predict(_BrightnessSession(), input_images, params)


def test_predict_falls_back_to_osm(
    input_images: dict[str, str], toy_chips: Path, footprints: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    queries = []

    def fetch_osm(
        engine: str,
        tags: dict[str, list[str]],
        geometry_types: list[str],
        area: dict[str, Any],
        target: Path,
        *,
        timeout_s: float,
    ) -> Path:
        queries.append((engine, tags, geometry_types, area, timeout_s))
        target.write_bytes(footprints.read_bytes())
        return target

    monkeypatch.setattr("fair.osm.fetch_osm", fetch_osm)

    result = predict(_BrightnessSession(), input_images, PARAMS)

    assert [feature["properties"]["osm_id"] for feature in result["features"]] == [1000, 1001]
    [(engine, tags, geometry_types, area, timeout_s)] = queries
    assert (engine, tags, geometry_types) == ("raw-data", {"building": ["*"]}, ["polygon"])
    assert timeout_s == 60
    tiles = [mercantile.Tile(*map(int, chip.stem.split("-")[1:])) for chip in toy_chips.glob("OAM-*.tif")]
    bounds = np.array([mercantile.bounds(tile) for tile in tiles])
    np.testing.assert_allclose(shape(area).bounds, [*bounds[:, :2].min(axis=0), *bounds[:, 2:].max(axis=0)])


def test_osm_without_buildings_returns_empty_collection(
    input_images: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def download_osm_data(**_kwargs: Any) -> dict[str, Any]:
        return {"type": "FeatureCollection", "features": []}

    monkeypatch.setattr("geomltoolkits.downloader.osm.download_osm_data", download_osm_data)

    result = predict(_BrightnessSession(), input_images, PARAMS)

    assert result == {"type": "FeatureCollection", "features": []}


def test_no_buildings_returns_empty_collection(input_images: dict[str, str], tmp_path: Path) -> None:
    empty = tmp_path / "empty.geojson"
    empty.write_text(json.dumps({"type": "FeatureCollection", "features": []}))

    result = predict(_BrightnessSession(), input_images, PARAMS, buildings_path=empty)

    assert result == {"type": "FeatureCollection", "features": []}


def test_footprint_without_osm_id(input_images: dict[str, str], footprints: Path, tmp_path: Path) -> None:
    collection = json.loads(footprints.read_text())
    for feature in collection["features"]:
        feature["properties"] = {}
    own = tmp_path / "own.geojson"
    own.write_text(json.dumps(collection))

    result = predict(_BrightnessSession(), input_images, PARAMS, buildings_path=own)

    assert [feature["properties"]["osm_id"] for feature in result["features"]] == [None, None]


def test_predict_drops_buildings_below_the_confidence_threshold(input_images: dict[str, str], footprints: Path) -> None:
    params = {**PARAMS, "confidence_threshold": 0.999}

    assert predict(_BrightnessSession(), input_images, params, buildings_path=footprints)["features"] == []


@pytest.mark.usefixtures("no_osm")
@pytest.mark.parametrize(
    "uri",
    [
        "file://{footprints}",
        "s3://bucket/footprints.geojson",
        "http://example.com/footprints.geojson",
        "{footprints}",
        "https:///footprints.geojson",
        "http://user:SECRET@example.com/footprints.geojson?X-Signature=SECRET",
        "user:SECRET@example.com/footprints.geojson",
        "https://user:SECRET@example\u2100.com/footprints.geojson",
    ],
)
def test_only_https_footprints(input_images: dict[str, str], footprints: Path, uri: str) -> None:
    params = {**PARAMS, "buildings_geojson_uri": uri.format(footprints=footprints)}

    with pytest.raises(ValueError, match="buildings_geojson_uri must be an https:// URL") as caught:
        predict(_BrightnessSession(), input_images, params)
    assert "SECRET" not in _logged(caught.value)


def test_preprocess_and_postprocess_classify_one_chip(toy_chips: Path) -> None:
    from fair_rooftop.params import IMAGENET_MEAN, IMAGENET_STD

    chip = min(toy_chips.glob("OAM-*.tif"))
    with rasterio.open(chip) as src:
        colour = src.read()[:, 0, 0]

    image = preprocess(chip)

    assert image.shape == (1, 3, 224, 224)
    assert image.dtype == np.float32
    for channel, (value, mean, std) in enumerate(zip(colour, IMAGENET_MEAN, IMAGENET_STD, strict=True)):
        np.testing.assert_allclose(image[0, channel], (value / 255 - mean) / std, atol=1e-5)
    [(material, confidence)] = postprocess(_BrightnessSession().run([], {"image": image}))
    assert material == METAL
    assert confidence > 0.9
