"""predict on toy chips with a stubbed ONNX session: real mosaics, sliding window and pooling."""

from typing import Any

import numpy as np
import pytest

from models.dinov3_damage.predict import predict


class _DestroyedSession:
    """Damage logits that favour `destroyed` everywhere."""

    def run(self, _outputs: list[str], feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        _, _, height, width = feeds["post"].shape
        logits = np.zeros((1, 4, height, width), dtype=np.float32)
        logits[:, 3] = 5.0
        return [logits]


def test_predict_grades_every_footprint_with_the_declared_variables(
    predict_images: dict[str, str], predict_params: dict[str, Any]
) -> None:
    result = predict(_DestroyedSession(), predict_images, predict_params)

    assert result["type"] == "FeatureCollection"
    assert len(result["features"]) == 8
    for feature in result["features"]:
        properties = feature["properties"]
        assert set(properties) == {"damage_class", "confidence", "osm_id"}
        assert properties["osm_id"] is None
        assert properties["damage_class"] == 3
        assert properties["confidence"] > 0.9
        assert feature["geometry"]["type"] == "Polygon"


def test_predict_drops_buildings_below_the_confidence_threshold(
    predict_images: dict[str, str], predict_params: dict[str, Any]
) -> None:
    result = predict(_DestroyedSession(), predict_images, {**predict_params, "confidence_threshold": 0.999})

    assert result["features"] == []


class _RecordingSession(_DestroyedSession):
    def __init__(self) -> None:
        self.feeds: list[dict[str, np.ndarray]] = []

    def run(self, _outputs: list[str], feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        self.feeds.append(feeds)
        return super().run(_outputs, feeds)


def test_predict_grades_from_post_event_imagery_alone_with_post_as_pre(
    predict_images: dict[str, str], predict_params: dict[str, Any]
) -> None:
    session = _RecordingSession()

    result = predict(session, {"post": predict_images["post"]}, predict_params)

    assert len(result["features"]) == 8
    assert session.feeds
    assert all(np.array_equal(feeds["post"], feeds["pre"]) for feeds in session.feeds)


def test_predict_requires_post_event_imagery(predict_images: dict[str, str], predict_params: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="'post'"):
        predict(_DestroyedSession(), {"pre": predict_images["pre"]}, predict_params)


@pytest.mark.parametrize(
    "uri",
    [
        "file://{labels}",
        "s3://bucket/footprints.geojson",
        "http://example.com/footprints.geojson",
        "{labels}",
        "https:///footprints.geojson",
    ],
)
def test_predict_rejects_footprints_not_named_by_an_https_url(
    generate_toy_dataset: dict[str, Any], predict_images: dict[str, str], predict_params: dict[str, Any], uri: str
) -> None:
    footprints = uri.format(labels=generate_toy_dataset["labels"] / "labels.geojson")

    with pytest.raises(ValueError, match="buildings_geojson_uri must be an https:// URL"):
        predict(_DestroyedSession(), predict_images, {**predict_params, "buildings_geojson_uri": footprints})
